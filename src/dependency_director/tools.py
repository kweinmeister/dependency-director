"""Agent tool definitions, factories, and CI/workflow helpers for dependency-director."""

import asyncio
import base64
import binascii
import json
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from pathlib import PurePosixPath
from typing import NamedTuple

import httpx

from dependency_director.config import (
    DEFAULT_LOG_LIMITS,
    DEFAULT_OUTPUT_LIMITS,
    LOCKFILE_NAMES,
    BotConfig,
    LogLimits,
    OutputLimits,
)
from dependency_director.github_client import (
    GitHubClient,
    validate_repo_params,
)
from dependency_director.sandbox import truncate_middle
from dependency_director.schemas import (
    BotPrList,
    BranchCiStatus,
    CheckRunsResponse,
    CheckSummary,
    CiStatus,
    CommitResponse,
    CommitStatusResponse,
    FileContents,
    IssueComment,
    MergeStatus,
    OpenPrSummary,
    PrStatus,
    PullRequest,
    PullRequestReview,
    json_payload,
    json_payload_list,
    summarize_checks,
    to_aware_utc,
)
from dependency_director.workflow_tools import (
    ToolFn,
    _make_get_pr_workflow_run_logs,
    _make_rerun_failed_workflow_jobs,
)


def _check_bot_author(author: str, bots: Sequence[BotConfig]) -> BotConfig:
    """Validate that the PR author is an allowed bot.

    Returns the matching BotConfig if allowed, else raises PermissionError.
    """
    allowed = {b.author for b in bots}
    if author not in allowed:
        allowed_str = ", ".join(f"'{a}'" for a in sorted(allowed))
        msg = (
            f"Security Block: Only pull requests authored by {allowed_str} can "
            f"be processed. This PR was authored by '{author}'."
        )
        raise PermissionError(
            msg,
        )
    return next(b for b in bots if b.author == author)


class LegacyTools(NamedTuple):
    """Container for legacy GitHub API tool functions."""

    get_pr_diff: ToolFn
    get_pr_files: ToolFn
    get_file_contents: ToolFn
    list_commits: ToolFn
    get_commit_details: ToolFn
    list_branches: ToolFn


class WriteTools(NamedTuple):
    """Container for the tool functions that change state on GitHub."""

    merge_bot_pr: ToolFn
    rebase_bot_pr: ToolFn
    rerun_failed_workflow_jobs: ToolFn
    wait_for_reviews: ToolFn


class AgentTools(NamedTuple):
    """Every tool function handed to the agent, named rather than positional.

    Alphabetical, so the insertion point for a new tool is obvious. Iterating
    the tuple yields them in that order, which is what the agent config wants.
    """

    create_pr: ToolFn
    find_open_pr_for_branch: ToolFn
    get_branch_ci_status: ToolFn
    get_commit_details: ToolFn
    get_file_contents: ToolFn
    get_pr_body: ToolFn
    get_pr_diff: ToolFn
    get_pr_files: ToolFn
    get_pr_status: ToolFn
    get_pr_workflow_run_logs: ToolFn
    list_bot_prs: ToolFn
    list_branches: ToolFn
    list_commits: ToolFn
    merge_bot_pr: ToolFn
    rebase_bot_pr: ToolFn
    rerun_failed_workflow_jobs: ToolFn
    wait_for_ci: ToolFn
    wait_for_reviews: ToolFn


MERGE_405_MARKER = "(GitHub 405"


async def _resolve_bot_author(
    client: GitHubClient,
    owner: str,
    repo: str,
    pr_number: int,
    verified_authors: Mapping[int, str] | None,
) -> str:
    """Return a pre-verified PR author when provided by the fast path, else fetch from GitHub."""
    if verified_authors is not None and pr_number in verified_authors:
        return verified_authors[pr_number]
    return await client.get_pr_author(owner, repo, pr_number)


def _make_merge_bot_pr(
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    verified_authors: Mapping[int, str] | None = None,
) -> ToolFn:
    async def merge_bot_pr(owner: str, repo: str, pr_number: int) -> str:
        """Merge a pull request authored by a configured bot.

        Uses squash-and-merge.
        """
        author = await _resolve_bot_author(client, owner, repo, pr_number, verified_authors)
        _check_bot_author(author, bots)

        if dry_run:
            return f"[DRY-RUN] Would have merged PR #{pr_number} in {owner}/{repo}."

        try:
            res = await client.merge_pr(owner, repo, pr_number)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == HTTPStatus.METHOD_NOT_ALLOWED:
                return (
                    f"PR #{pr_number} cannot be merged right now {MERGE_405_MARKER} — not mergeable). "
                    "A prior merge likely introduced a conflict. "
                    "Call get_pr_status to confirm, then rebase_bot_pr if CONFLICT."
                )
            raise
        message = res.get("message", "PR merged successfully.")
        return f"Successfully merged PR #{pr_number} in {owner}/{repo}: {message}"

    return merge_bot_pr


def _find_foreign_commit_author(
    commits: Sequence[CommitResponse],
    bots: Sequence[BotConfig],
) -> str | None:
    """Return a description of the first commit on the PR the bot did not author.

    Returns None when every commit is attributable to a configured bot.
    """
    bot_authors = {b.author for b in bots}
    for commit in commits:
        login = commit.github_login
        if not login:
            return "an unattributed commit (no GitHub account on record)"
        if login not in bot_authors:
            return f"a commit by '{login}'"
    return None


def _has_pending_rebase_comment(
    comments: Sequence[IssueComment],
    commits: Sequence[CommitResponse],
    rebase_command: str,
) -> bool:
    """Return True if ``rebase_command`` was already posted at or after the PR's latest commit.

    Uses ``max(author_date, committer_date)`` because rebasing preserves ``author_date``
    while advancing ``committer_date``. Fails open (returns False) when commit timestamps
    are missing so unparseable metadata cannot permanently suppress rebases.
    """
    oldest = to_aware_utc(None)
    commit_dates = [
        dt
        for c in commits
        if (dt := max(to_aware_utc(c.commit.author_date), to_aware_utc(c.commit.committer_date))) > oldest
    ]
    if not commit_dates:
        return False
    latest_commit_at = max(commit_dates)
    target = rebase_command.strip()
    return any(c.body.strip() == target and c.created_at >= latest_commit_at for c in comments)


def _make_rebase_bot_pr(
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    verified_authors: Mapping[int, str] | None = None,
) -> ToolFn:
    async def rebase_bot_pr(owner: str, repo: str, pr_number: int) -> str:
        """Post a rebase comment on a pull request.

        Author must be a configured bot. Refuses when the branch carries
        commits the bot did not author, because a bot rebase force-pushes the
        branch from scratch and would discard them. Skips posting a duplicate
        comment if the same rebase command was already posted after the PR's
        latest commit.
        """
        author = await _resolve_bot_author(client, owner, repo, pr_number, verified_authors)
        bot = _check_bot_author(author, bots)

        parsed_commits = [
            CommitResponse.model_validate(c) for c in await client.list_pr_commits(owner, repo, pr_number)
        ]
        foreign = _find_foreign_commit_author(parsed_commits, bots)
        if foreign:
            return (
                f"Refused to rebase PR #{pr_number} in {owner}/{repo}: its branch contains "
                f"{foreign}. Commenting '{bot.rebase_command}' force-pushes the branch from "
                "scratch and would discard that work. Resolve the conflict locally and push "
                "to the branch instead, or close this PR and open a standalone one."
            )

        parsed_comments = [
            IssueComment.model_validate(c) for c in await client.list_issue_comments(owner, repo, pr_number)
        ]
        if _has_pending_rebase_comment(parsed_comments, parsed_commits, bot.rebase_command):
            return (
                f"Rebase already requested for PR #{pr_number} in {owner}/{repo} "
                f"('{bot.rebase_command}' was already posted after the latest commit). "
                "Skipping duplicate comment."
            )

        if dry_run:
            return f"[DRY-RUN] Would have commented '{bot.rebase_command}' on PR #{pr_number} in {owner}/{repo}."

        await client.comment_on_pr(owner, repo, pr_number, bot.rebase_command)
        return (
            f"Successfully requested rebase for PR #{pr_number} in {owner}/{repo} by commenting '{bot.rebase_command}'."
        )

    return rebase_bot_pr


def _make_create_pr(client: GitHubClient, *, dry_run: bool) -> ToolFn:
    async def create_pr(
        owner: str,
        repo: str,
        title: str,
        head_branch: str,
        body: str,
        base_branch: str = "",
    ) -> str:
        """Open a pull request from an already-pushed branch.

        Args:
            owner: The owner of the repository.
            repo: The repository name.
            title: The pull request title.
            head_branch: The branch holding the fix, already pushed to origin.
            body: The pull request description. Reference the original PR here.
            base_branch: Target branch. When fixing a branch on behalf of a bot
                PR, pass that PR's 'base_ref' — the fix must land on the branch
                the PR actually targets. Only defaults to the repository's
                default branch when omitted.

        """
        validate_repo_params(owner, repo)

        # A branch that already carries a PR is the normal state of a second
        # run over a fix that has not merged yet. Reporting that PR is the
        # correct outcome; asking GitHub to open a duplicate only earns a 422.
        existing = await client.find_open_pr_for_head(owner, repo, head_branch)
        if existing is not None:
            return _existing_pr_message(owner, repo, head_branch, existing)

        base = base_branch or await client.get_default_branch(owner, repo)

        if dry_run:
            return f"[DRY-RUN] Would have opened a PR '{title}' from {head_branch} into {base} in {owner}/{repo}."

        try:
            result = await client.create_pull_request(
                owner,
                repo,
                title=title,
                head=head_branch,
                base=base,
                body=body,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != HTTPStatus.UNPROCESSABLE_ENTITY:
                raise
            # The pre-check can lose a race, and 422 covers several unrelated
            # causes, so re-ask before blaming anything on a duplicate.
            raced = await client.find_open_pr_for_head(owner, repo, head_branch)
            if raced is not None:
                return _existing_pr_message(owner, repo, head_branch, raced)
            return f"GitHub refused (422) to open a PR from {head_branch} into {base} in {owner}/{repo}: {exc}"
        return f"Opened PR #{result.get('number')} in {owner}/{repo}: {result.get('html_url', '')}"

    return create_pr


def _existing_pr_message(owner: str, repo: str, head_branch: str, pr: PullRequest) -> str:
    """Describe the pull request a branch already carries, and what not to do to it."""
    return (
        f"PR #{pr.number} is already open for {head_branch} in {owner}/{repo}: {pr.html_url}. "
        "No new PR was opened. That branch already carries the fix and is waiting on "
        "review — do NOT rebuild, re-push, or force-push it."
    )


def _make_find_open_pr_for_branch(client: GitHubClient) -> ToolFn:
    async def find_open_pr_for_branch(owner: str, repo: str, branch: str) -> str:
        """Report whether a branch already has an open pull request.

        Call this before rebuilding any branch whose name this agent derives
        rather than reads — a base fix branch above all. An open PR from an
        earlier run means the work is done and awaiting review, so redoing it
        wastes a clone and overwrites the branch under review.

        Args:
            owner: The owner of the repository.
            repo: The repository name.
            branch: The head branch to look up, without an 'owner:' prefix.

        """
        found = await client.find_open_pr_for_head(owner, repo, branch)
        if found is None:
            return f"No open pull request has '{branch}' as its head branch in {owner}/{repo}."
        return json_payload(
            OpenPrSummary(
                number=found.number,
                title=found.title,
                html_url=found.html_url,
                base_ref=found.base.ref,
            ),
        )

    return find_open_pr_for_branch


def _make_wait_for_reviews(client: GitHubClient, review_wait: int) -> ToolFn:
    async def wait_for_reviews(owner: str, repo: str, pr_number: int) -> str:
        """Wait for review comments on a pull request, polling every 30 seconds.

        Args:
            owner: The owner of the repository.
            repo: The repository name.
            pr_number: The pull request number.

        """
        if review_wait <= 0:
            return "Review wait is disabled. Skipping."

        interval = 30
        elapsed = 0
        timeout_seconds = review_wait * 60

        baseline_reviews = [
            PullRequestReview.model_validate(r) for r in await client.get_pr_reviews(owner, repo, pr_number)
        ]
        baseline_keys = {r.dedup_key(idx) for idx, r in enumerate(baseline_reviews)}

        while elapsed < timeout_seconds:
            reviews = [PullRequestReview.model_validate(r) for r in await client.get_pr_reviews(owner, repo, pr_number)]
            new_reviews = [r for idx, r in enumerate(reviews) if r.dedup_key(idx) not in baseline_keys]

            if new_reviews:
                lines = []
                for r in new_reviews:
                    body = r.body.strip()
                    if body:
                        lines.append(f"- **{r.author}** ({r.state}): {body}")
                    else:
                        lines.append(f"- **{r.author}** ({r.state})")
                if lines:
                    return f"Review comments found on PR #{pr_number}:\n" + "\n".join(
                        lines,
                    )
            await asyncio.sleep(interval)
            elapsed += interval

        return f"No review comments received on PR #{pr_number} within {review_wait} minute(s)."

    return wait_for_reviews


def _make_write_tools(
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    review_wait: int,
) -> WriteTools:
    """Create agent tool functions with config bound via closure."""
    return WriteTools(
        merge_bot_pr=_make_merge_bot_pr(client, bots, dry_run=dry_run),
        rebase_bot_pr=_make_rebase_bot_pr(client, bots, dry_run=dry_run),
        rerun_failed_workflow_jobs=_make_rerun_failed_workflow_jobs(
            client,
            bots,
            dry_run=dry_run,
            check_bot_author=_check_bot_author,
        ),
        wait_for_reviews=_make_wait_for_reviews(client, review_wait),
    )


def _make_get_pr_status(client: GitHubClient) -> ToolFn:
    async def get_pr_status(owner: str, repo: str, pr_number: int) -> str:
        """Get the mergeability and CI checks status of a pull request.

        Returns a JSON string detailing PR status, mergeable state, and CI results.
        """
        return json_payload(await _check_ci(client, owner, repo, pr_number))

    return get_pr_status


async def _checks_for_ref(client: GitHubClient, owner: str, repo: str, ref: str) -> tuple[CiStatus, list[CheckSummary]]:
    """Fetch and reduce both check APIs for one commit ref."""
    check_runs_data, commit_status_data = await asyncio.gather(
        client.get_commit_check_runs(owner, repo, ref),
        client.get_commit_status(owner, repo, ref),
    )
    return summarize_checks(
        CheckRunsResponse.model_validate(check_runs_data),
        CommitStatusResponse.model_validate(commit_status_data),
    )


DEFAULT_BRANCH_CI_DELAYS: tuple[float, ...] = tuple(float(min(10 * (i + 1), 30)) for i in range(10))


def _make_get_branch_ci_status(
    client: GitHubClient,
    delays: Sequence[float] | None = None,
) -> ToolFn:
    """Create a get_branch_ci_status tool that polls pending checks and caches settled verdicts."""
    # A base branch is checked once and the verdict reused for every red PR
    # sharing it. The cache lives in this closure, which is built once per
    # repository run, so its lifetime is exactly one run and nothing has to
    # invalidate it. In-flight task tracking coalesces concurrent checks for the
    # same branch without blocking checks for other branches or repositories.
    cache: dict[tuple[str, str, str], str] = {}
    in_flight: dict[tuple[str, str, str], asyncio.Task[str]] = {}
    waiters: dict[tuple[str, str, str], int] = {}
    retry_delays = DEFAULT_BRANCH_CI_DELAYS if delays is None else delays

    async def _fetch_and_poll(owner: str, repo: str, target: str, key: tuple[str, str, str]) -> str:
        try:
            # GitHub resolves a branch name as a commit ref, so this needs no SHA lookup.
            # An exception leaves the cache untouched: a transient API failure
            # must not become this run's permanent answer for the branch.
            ci_status, checks = await _checks_for_ref(client, owner, repo, target)
            if ci_status == "PENDING":
                for delay in retry_delays:
                    await asyncio.sleep(delay)
                    ci_status, checks = await _checks_for_ref(client, owner, repo, target)
                    if ci_status != "PENDING":
                        break

            payload = json_payload(BranchCiStatus(branch=target, ci_status=ci_status, checks=checks))
            # Cache settled verdicts only. An in-progress (PENDING) verdict must
            # not become this run's permanent answer if polling timed out.
            if ci_status != "PENDING":
                cache[key] = payload
            return payload
        finally:
            if in_flight.get(key) is asyncio.current_task():
                in_flight.pop(key, None)

    async def get_branch_ci_status(owner: str, repo: str, branch: str = "") -> str:
        """Report CI health for a branch, without cloning it.

        Poll automatically with backoff if CI is still running.

        Use this to tell whether a PR's CI failure is the PR's fault or was
        already broken on the branch it targets.

        Args:
            owner: The owner of the repository.
            repo: The repository name.
            branch: Branch to check. Pass the PR's 'base_ref' — the branch it
                actually targets, reported by 'list_bot_prs' and
                'get_pr_status'. Only defaults to the repository's default
                branch when omitted, which is the wrong branch for any PR
                aimed elsewhere.

        """
        target = branch or await client.get_default_branch(owner, repo)
        key = (owner, repo, target)
        if key in cache:
            return cache[key]
        task = in_flight.get(key)
        if task is None:
            task = asyncio.create_task(_fetch_and_poll(owner, repo, target, key))
            in_flight[key] = task
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())

        waiters[key] = waiters.get(key, 0) + 1
        try:
            return await asyncio.shield(task)
        finally:
            remaining = waiters.get(key, 1) - 1
            if remaining <= 0:
                waiters.pop(key, None)
                if not task.done():
                    if in_flight.get(key) is task:
                        in_flight.pop(key, None)
                    task.cancel()
            else:
                waiters[key] = remaining

    return get_branch_ci_status


MERGEABLE_RETRY_ATTEMPTS = 2
MERGEABLE_RETRY_DELAY_SECONDS = 1.5


def _classify_pr_status(pr: PullRequest) -> MergeStatus:
    """Classify pull request mergeability into CLEAN, CONFLICT, BEHIND, BLOCKED, or UNKNOWN."""
    if pr.mergeable is False or pr.mergeable_state in ("dirty", "conflict"):
        return "CONFLICT"
    if pr.mergeable is True and pr.mergeable_state == "behind":
        return "BEHIND"
    if pr.mergeable is True and pr.mergeable_state == "blocked":
        return "BLOCKED"
    if pr.mergeable is True and pr.mergeable_state in ("clean", "has_hooks", "unstable"):
        return "CLEAN"
    return "UNKNOWN"


async def _fetch_pr_with_mergeability(
    client: GitHubClient,
    owner: str,
    repo: str,
    pr_number: int,
) -> PullRequest:
    """Fetch PR details, retrying briefly if GitHub has not yet computed mergeability."""
    pr = PullRequest.model_validate(await client.get_pr_details(owner, repo, pr_number))
    for _ in range(MERGEABLE_RETRY_ATTEMPTS):
        if pr.mergeable is not None or pr.mergeable_state in ("dirty", "conflict"):
            break
        await asyncio.sleep(MERGEABLE_RETRY_DELAY_SECONDS)
        pr = PullRequest.model_validate(await client.get_pr_details(owner, repo, pr_number))
    return pr


async def _check_ci(
    client: GitHubClient,
    owner: str,
    repo: str,
    pr_number: int,
    *,
    retry_mergeable: bool = True,
) -> PrStatus:
    """Single CI check returning the typed ``PrStatus`` summary.

    ci_status reflects CI pass/fail: GREEN, RED, PENDING, or NONE.
    merge_status reflects mergeability: CLEAN, CONFLICT, BEHIND, BLOCKED, or UNKNOWN.
    These are independent — a PR can be GREEN + CONFLICT (CI passes but
    has merge conflicts from a prior merge).
    """
    pr = (
        await _fetch_pr_with_mergeability(client, owner, repo, pr_number)
        if retry_mergeable
        else PullRequest.model_validate(await client.get_pr_details(owner, repo, pr_number))
    )

    checks_summary: list[CheckSummary] = []
    ci_status: CiStatus = "NONE"
    if pr.head.sha:
        ci_status, checks_summary = await _checks_for_ref(client, owner, repo, pr.head.sha)

    # Merge status is independent of CI status
    merge_status = _classify_pr_status(pr)

    return PrStatus(
        pr_number=pr_number,
        title=pr.title,
        head_sha=pr.head.sha,
        head_ref=pr.head.ref,
        base_ref=pr.base.ref,
        mergeable=pr.mergeable,
        mergeable_state=pr.mergeable_state,
        ci_status=ci_status,
        merge_status=merge_status,
        checks=checks_summary,
    )


def _make_wait_for_ci(client: GitHubClient) -> ToolFn:
    """Create a wait_for_ci tool that polls CI status with backoff."""

    async def _settle_mergeability(
        owner: str,
        repo: str,
        pr_number: int,
        status: PrStatus,
    ) -> str:
        """Retry mergeability once CI settles if GitHub still reports mergeable=None."""
        if (
            status.merge_status == "UNKNOWN"
            and status.ci_status not in ("NONE", "PENDING")
            and status.mergeable is None
        ):
            status = await _check_ci(client, owner, repo, pr_number, retry_mergeable=True)
        return json_payload(status)

    async def wait_for_ci(owner: str, repo: str, pr_number: int) -> str:
        """Poll CI status until it settles (GREEN/RED/CONFLICT) or times out.

        Uses exponential backoff: 10s, 20s, 30s, 30s, … (max 10 retries).
        Returns the full PrStatus JSON (same schema as get_pr_status) when CI resolves.
        """
        validate_repo_params(owner, repo)
        max_retries = 10
        delays = [min(10 * (i + 1), 30) for i in range(max_retries)]

        status = await _check_ci(
            client,
            owner,
            repo,
            pr_number,
            retry_mergeable=False,
        )
        if status.ci_status not in ("NONE", "PENDING") or status.merge_status == "CONFLICT":
            return await _settle_mergeability(owner, repo, pr_number, status)

        for delay in delays:
            await asyncio.sleep(delay)
            status = await _check_ci(
                client,
                owner,
                repo,
                pr_number,
                retry_mergeable=False,
            )
            if status.ci_status not in ("NONE", "PENDING") or status.merge_status == "CONFLICT":
                return await _settle_mergeability(owner, repo, pr_number, status)

        return f"CI still pending for PR #{pr_number} after polling {max_retries} times. " + json_payload(status)

    return wait_for_ci


def _make_list_bot_prs(client: GitHubClient, bots: Sequence[BotConfig]) -> ToolFn:
    async def list_bot_prs(owner: str, repo: str) -> str:
        """List open dependency-bot pull requests for a repository.

        Returns a compact JSON list with only the essential fields: number,
        title, author, created_at, base_ref (the branch the PR targets), and
        head_ref (the remote branch name for checkout/push). Sorted oldest
        first. Only PRs authored by configured bots are included.
        """
        allowed_authors = {b.author for b in bots}
        all_prs = await client.list_open_prs(owner, repo)
        matching_prs = [pr for pr in all_prs if pr.author in allowed_authors]
        return json_payload(BotPrList.from_pull_requests(matching_prs))

    return list_bot_prs


def _make_get_pr_body(
    client: GitHubClient,
    output_limits: OutputLimits = DEFAULT_OUTPUT_LIMITS,
) -> ToolFn:
    async def get_pr_body(owner: str, repo: str, pr_number: int) -> str:
        """Fetch the body/description (changelog and release notes) of a pull request.

        Use this on demand when diagnosing a RED dependency PR to inspect
        breaking changes, migration notes, or changelog entries without
        paying the token cost on every open PR.
        """
        body = await client.get_pr_body(owner, repo, pr_number)
        return truncate_middle(body, output_limits)

    return get_pr_body


_MIN_DIFF_HEADER_PARTS = 4


def _is_lockfile_diff_header(header_line: str) -> bool:
    """Return True if a ``diff --git a/... b/...`` header targets a lockfile."""
    parts = header_line.split()
    if len(parts) < _MIN_DIFF_HEADER_PARTS:
        return False
    target = parts[-1].strip('"')
    return PurePosixPath(target).name in LOCKFILE_NAMES


def _filter_lockfile_diffs(raw_diff: str) -> str:
    """Replace lockfile hunks in a unified diff with compact summaries."""
    if not raw_diff:
        return raw_diff

    sections: list[list[str]] = []
    for line in raw_diff.splitlines():
        if line.startswith("diff --git "):
            sections.append([line])
        elif sections:
            sections[-1].append(line)
        else:
            sections.append([line])

    output: list[str] = []
    for section in sections:
        header = section[0]
        if header.startswith("diff --git ") and _is_lockfile_diff_header(header):
            omitted_lines = max(len(section) - 1, 0)
            output.append(header)
            output.append(f"... [lockfile diff omitted: {omitted_lines} lines] ...")
        else:
            output.extend(section)
    return "\n".join(output)


def _decode_file_contents(file_contents: FileContents) -> FileContents:
    """Decode base64-encoded UTF-8 file contents in place of raw base64.

    Leaves non-base64 payloads, empty content, invalid base64, and non-UTF-8
    binary files untouched so callers always receive a valid ``FileContents``.
    """
    if file_contents.encoding != "base64" or not file_contents.content:
        return file_contents
    compact = "".join(file_contents.content.split())
    try:
        decoded = base64.b64decode(compact, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return file_contents
    return file_contents.model_copy(update={"content": decoded, "encoding": "utf-8"})


def _make_legacy_tools(
    client: GitHubClient,
    output_limits: OutputLimits = DEFAULT_OUTPUT_LIMITS,
) -> LegacyTools:
    async def get_pr_diff(owner: str, repo: str, pr_number: int) -> str:
        """Get the diff of a pull request as plain text.

        Returns the unified diff with lockfile hunks summarized and output
        bounded by ``output_limits`` so giant lockfile bumps do not saturate
        the context window.
        """
        raw_diff = await client.get_pr_diff(owner, repo, pr_number)
        filtered = _filter_lockfile_diffs(raw_diff)
        return truncate_middle(filtered, output_limits)

    async def get_pr_files(owner: str, repo: str, pr_number: int) -> str:
        """Get the list of files changed in a pull request.

        Returns a JSON list with filename, status (added/modified/removed),
        additions count, and deletions count for each file.
        """
        files = await client.get_pr_files(owner, repo, pr_number)
        return json_payload_list(files)

    async def get_file_contents(
        owner: str,
        repo: str,
        path: str,
        ref: str | None = None,
    ) -> str:
        """Get the contents of a file from a GitHub repository.

        Args:
            owner: Repository owner.
            repo: Repository name.
            path: Path to the file within the repository.
            ref: Optional git ref (branch, tag, or SHA) to read from.

        Returns the file content as a JSON object with name, path, size,
        content (decoded UTF-8 text when decodable, otherwise base64-encoded),
        and encoding fields.

        """
        data = await client.get_file_contents(owner, repo, path, ref)
        if isinstance(data, list):
            max_entries = 100
            entries = [
                name
                for entry in data
                if isinstance(entry, dict) and isinstance(name := entry.get("name"), str) and name
            ]
            result: dict[str, object] = {
                "type": "directory",
                "path": path,
                "entries": entries[:max_entries],
                "message": f"'{path}' is a directory, not a file. Specify a file path to read its contents.",
            }
            if len(entries) > max_entries:
                result["total_entries"] = len(entries)
                result["truncated"] = True
            return json.dumps(result)
        return json_payload(_decode_file_contents(FileContents.model_validate(data)))

    async def list_commits(
        owner: str,
        repo: str,
        sha: str | None = None,
        per_page: int = 30,
    ) -> str:
        """List recent commits for a repository or branch.

        Args:
            owner: Repository owner.
            repo: Repository name.
            sha: Optional branch name or SHA to list commits from.
            per_page: Number of commits to return (default 30).

        Returns a JSON list of commits with sha, message, author, and date.

        """
        commits = await client.list_commits(owner, repo, sha, per_page)
        return json_payload_list(commits)

    async def get_commit_details(owner: str, repo: str, sha: str) -> str:
        """Get details of a specific commit including changed files and patches.

        Args:
            owner: Repository owner.
            repo: Repository name.
            sha: The commit SHA to look up.

        Returns a JSON object with sha, message, author, date, and files
        (each with filename, status, and patch).

        """
        return json_payload(await client.get_commit(owner, repo, sha))

    async def list_branches(owner: str, repo: str) -> str:
        """List branch names for a repository.

        Returns a JSON list of branch name strings.
        """
        branches = await client.list_branches(owner, repo)
        return json.dumps(branches)

    return LegacyTools(
        get_pr_diff=get_pr_diff,
        get_pr_files=get_pr_files,
        get_file_contents=get_file_contents,
        list_commits=list_commits,
        get_commit_details=get_commit_details,
        list_branches=list_branches,
    )


def create_agent_tools(
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    review_wait: int,
    log_limits: LogLimits = DEFAULT_LOG_LIMITS,
    output_limits: OutputLimits = DEFAULT_OUTPUT_LIMITS,
    branch_ci_delays: Sequence[float] | None = None,
) -> AgentTools:
    """Create all agent tool functions, including legacy tools, status tools, and workflow log tools."""
    write = _make_write_tools(
        client=client,
        bots=bots,
        dry_run=dry_run,
        review_wait=review_wait,
    )
    legacy = _make_legacy_tools(client, output_limits)

    return AgentTools(
        create_pr=_make_create_pr(client, dry_run=dry_run),
        find_open_pr_for_branch=_make_find_open_pr_for_branch(client),
        get_branch_ci_status=_make_get_branch_ci_status(client, delays=branch_ci_delays),
        get_commit_details=legacy.get_commit_details,
        get_file_contents=legacy.get_file_contents,
        get_pr_body=_make_get_pr_body(client, output_limits),
        get_pr_diff=legacy.get_pr_diff,
        get_pr_files=legacy.get_pr_files,
        get_pr_status=_make_get_pr_status(client),
        get_pr_workflow_run_logs=_make_get_pr_workflow_run_logs(client, log_limits),
        list_bot_prs=_make_list_bot_prs(client, bots),
        list_branches=legacy.list_branches,
        list_commits=legacy.list_commits,
        merge_bot_pr=write.merge_bot_pr,
        rebase_bot_pr=write.rebase_bot_pr,
        rerun_failed_workflow_jobs=write.rerun_failed_workflow_jobs,
        wait_for_ci=_make_wait_for_ci(client),
        wait_for_reviews=write.wait_for_reviews,
    )

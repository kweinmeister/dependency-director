"""Deterministic fast path for merging green and rebasing bot-only PRs without invoking the LLM."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

import httpx
from pydantic import ValidationError
from rich.console import Console
from rich.text import Text

from dependency_director.config import BotConfig
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from dependency_director.metrics import PrOutcome
from dependency_director.render import console as default_console
from dependency_director.render import emit_line, format_error, render_repo_header, safe_https_url, strip_ansi
from dependency_director.schemas import CiStatus, MergeStatus, PrStatus, PullRequest
from dependency_director.tools import (
    MERGE_405_MARKER,
    ToolFn,
    _check_ci,
    _make_merge_bot_pr,
    _make_rebase_bot_pr,
    _make_wait_for_ci,
)

logger = logging.getLogger(__name__)
INITIAL_STATUS_CONCURRENCY = 5
DISCOVERY_CONCURRENCY = 8


def _emit_pr_line(
    active_console: Console,
    prefix: str,
    pr_number: int,
    suffix: str,
    *,
    html_url: str = "",
) -> None:
    """Emit a fast-path PR status line with an optional clickable OSC-8 link on ``#<n>``."""
    safe_url = safe_https_url(html_url)
    if not safe_url:
        emit_line(active_console, f"{prefix}#{pr_number}{suffix}")
        return
    line = Text(strip_ansi(prefix))
    line.append(f"#{pr_number}", style=f"link {safe_url}")
    line.append(strip_ansi(suffix))
    active_console.print(line, markup=False, emoji=False, highlight=False, soft_wrap=True)


def is_green_and_clean(ci_status: CiStatus, merge_status: MergeStatus) -> bool:
    """Return True when a PR's CI is passing (or absent) and its merge state is CLEAN."""
    return ci_status in ("GREEN", "NONE") and merge_status == "CLEAN"


def _needs_rebase(ci_status: CiStatus, merge_status: MergeStatus) -> bool:
    """Return True when a PR became CONFLICT or BEHIND without failing CI."""
    return merge_status in ("CONFLICT", "BEHIND") and ci_status != "RED"


def parse_pr_status(payload: str) -> PrStatus | None:
    """Parse a PrStatus JSON string from wait_for_ci, returning None on timeout or invalid JSON."""
    try:
        return PrStatus.model_validate_json(payload)
    except ValidationError:
        return None


async def list_open_bot_prs(
    client: GitHubClient,
    owner: str,
    repo_name: str,
    bots: Sequence[BotConfig],
) -> list[PullRequest]:
    """List open pull requests authored by the configured dependency bots."""
    open_prs = await client.list_open_prs(owner, repo_name)
    allowed_authors = {b.author for b in bots}
    return [pr for pr in open_prs if pr.author in allowed_authors]


async def discover_open_bot_prs(
    repos: Sequence[str],
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    concurrency: int = DISCOVERY_CONCURRENCY,
    check_open_prs_fn: Callable[
        [str, str, GitHubClient, Sequence[BotConfig]],
        Awaitable[list[PullRequest]],
    ]
    | None = None,
) -> list[tuple[str, list[PullRequest] | None, str | None, float]]:
    """Concurrently check open bot PRs across repositories using a shared GitHubClient."""
    semaphore = asyncio.Semaphore(concurrency)
    probe_fn = check_open_prs_fn or (
        lambda owner, repo_name, gh, configured_bots: list_open_bot_prs(gh, owner, repo_name, configured_bots)
    )

    async def _probe(repo: str) -> tuple[str, list[PullRequest] | None, str | None, float]:
        started = time.perf_counter()
        async with semaphore:
            try:
                owner, repo_name = repo.split("/", 1)
                bot_prs = await probe_fn(owner, repo_name, client, bots)
            except Exception as exc:
                logger.debug("Discovery failed for repository %s", repo, exc_info=True)
                return repo, None, format_error(exc), round(time.perf_counter() - started, 3)
            return repo, bot_prs, None, round(time.perf_counter() - started, 3)

    return list(await asyncio.gather(*(_probe(r) for r in repos)))


async def check_prs_ci(
    client: GitHubClient,
    owner: str,
    repo_name: str,
    pr_numbers: Sequence[int],
) -> list[PrStatus]:
    """Check CI and merge status for multiple PRs with bounded concurrency."""
    semaphore = asyncio.Semaphore(INITIAL_STATUS_CONCURRENCY)

    async def _bounded_check_ci(pr_number: int) -> PrStatus:
        async with semaphore:
            return await _check_ci(client, owner, repo_name, pr_number)

    results = await asyncio.gather(
        *(_bounded_check_ci(pr_number) for pr_number in pr_numbers),
        return_exceptions=True,
    )
    statuses: list[PrStatus] = []
    for pr_number, result in zip(pr_numbers, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception) or isinstance(
                result,
                (GitHubAuthenticationError, GitHubRateLimitError),
            ):
                raise result
            logger.warning(
                "Failed to check CI status for %s/%s#%d: %s",
                owner,
                repo_name,
                pr_number,
                format_error(result),
            )
            statuses.append(
                PrStatus(
                    pr_number=pr_number,
                    title="",
                    head_sha="",
                    head_ref="",
                    base_ref="",
                    mergeable=None,
                    mergeable_state=None,
                    ci_status="NONE",
                    merge_status="UNKNOWN",
                    checks=[],
                ),
            )
        else:
            statuses.append(result)
    return statuses


async def _try_rebase_pr(
    rebase_bot_pr: ToolFn,
    owner: str,
    repo_name: str,
    pr_number: int,
    merge_status: MergeStatus,
    label_prefix: str,
    active_console: Console,
    *,
    dry_run: bool = False,
) -> bool:
    """Request a bot rebase and return True when the PR is handled and can be skipped."""
    reason = merge_status.lower()
    if not dry_run:
        emit_line(active_console, f"  {label_prefix}→ Rebasing #{pr_number} ({reason})")
    try:
        rebase_result = await rebase_bot_pr(owner, repo_name, pr_number)
    except (
        httpx.HTTPStatusError,
        httpx.RequestError,
        PermissionError,
        GitHubNotFoundError,
        ValidationError,
    ) as exc:
        emit_line(
            active_console, f"  {label_prefix}↪ #{pr_number} rebase failed ({format_error(exc)}); handing to agent."
        )
        return False
    if dry_run and rebase_result.startswith("[DRY-RUN]"):
        emit_line(active_console, f"  {label_prefix}→ {rebase_result}")
        return True
    if rebase_result.startswith("Successfully requested rebase"):
        emit_line(active_console, f"  {label_prefix}⏭ #{pr_number} skipped (rebase requested)")
        return True
    if rebase_result.startswith("Rebase already requested"):
        emit_line(active_console, f"  {label_prefix}⏭ #{pr_number} skipped (rebase already requested)")
        return True
    emit_line(active_console, f"  {label_prefix}↪ #{pr_number} rebase refused; handing to agent.")
    return False


async def _precheck_shared_red_bases(
    owner: str,
    repo_name: str,
    green_entries: Sequence[tuple[PullRequest, PrStatus]],
    other_entries: Sequence[tuple[PullRequest, PrStatus]],
    get_branch_ci_status: ToolFn | None,
) -> bool:
    """Warm the base-branch CI cache before merging GREEN PRs that share a base with a RED PR.

    Merging a GREEN PR puts base_ref CI into PENDING, so pre-checking once preserves
    the pre-merge base verdict for the agent. Returns False on transient check error.
    """
    if not green_entries or get_branch_ci_status is None:
        return True
    red_bases = {
        s.base_ref or pr.base.ref for pr, s in other_entries if s.ci_status == "RED" and (s.base_ref or pr.base.ref)
    }
    if not red_bases:
        return True
    green_bases = {s.base_ref or pr.base.ref for pr, s in green_entries if (s.base_ref or pr.base.ref)}
    for base_ref in sorted(red_bases & green_bases):
        try:
            await get_branch_ci_status(owner, repo_name, base_ref)
        except (httpx.HTTPStatusError, httpx.RequestError, GitHubNotFoundError, ValidationError) as exc:
            logger.warning(
                "Failed to pre-check base branch %s/%s@%s before fast-path merge: %s",
                owner,
                repo_name,
                base_ref,
                format_error(exc),
            )
            return False
    return True


_Conflict405Recovery = Literal["rebased", "fallback_one", "fallback_all"]


async def _try_recover_405_conflict(
    client: GitHubClient,
    rebase_bot_pr: ToolFn,
    owner: str,
    repo_name: str,
    pr_number: int,
    label_prefix: str,
    active_console: Console,
) -> _Conflict405Recovery:
    """Re-check a PR after GitHub 405 and rebase if a prior merge introduced a conflict.

    Returns ``'rebased'`` when handled, ``'fallback_one'`` when rebase was refused/failed
    for this PR only, or ``'fallback_all'`` when the 405 was not a conflict/behind state.
    """
    try:
        rechecked = await _check_ci(client, owner, repo_name, pr_number)
    except (httpx.HTTPStatusError, httpx.RequestError, GitHubNotFoundError, ValidationError) as exc:
        logger.warning(
            "Failed to re-check %s/%s#%d after HTTP 405 merge refusal: %s",
            owner,
            repo_name,
            pr_number,
            format_error(exc),
        )
        return "fallback_all"
    if not _needs_rebase(rechecked.ci_status, rechecked.merge_status):
        return "fallback_all"
    handled = await _try_rebase_pr(
        rebase_bot_pr,
        owner,
        repo_name,
        pr_number,
        rechecked.merge_status,
        label_prefix,
        active_console,
    )
    return "rebased" if handled else "fallback_one"


def _collect_remaining_in_order(
    bot_prs: Sequence[PullRequest],
    remaining_nums: set[int],
) -> list[PullRequest]:
    """Return PRs from ``bot_prs`` whose numbers are in ``remaining_nums``, preserving order."""
    return [pr for pr in bot_prs if pr.number in remaining_nums]


async def try_merge_green_prs_fast_path(
    owner: str,
    repo_name: str,
    bot_prs: Sequence[PullRequest],
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    progress_prefix: str = "",
    repo_label: str | None = None,
    console: Console | None = None,
    outcomes: dict[int, PrOutcome] | None = None,
    get_branch_ci_status: ToolFn | None = None,
) -> list[PullRequest]:
    """Deterministically merge green PRs and rebase bot-only conflicts without the LLM.

    Processes GREEN+CLEAN PRs first (advancing base_ref) and bot-only CONFLICT/BEHIND
    PRs second, handing any remaining PRs (RED, PENDING, BLOCKED, human-edited conflicts,
    or PRs that fail mid-sequence) to the LLM agent. An empty return list means every PR
    was handled deterministically with zero LLM tokens.
    """
    if not bot_prs:
        return []

    initial_statuses = await check_prs_ci(client, owner, repo_name, [pr.number for pr in bot_prs])

    green_entries: list[tuple[PullRequest, PrStatus]] = []
    rebase_entries: list[tuple[PullRequest, PrStatus]] = []
    other_entries: list[tuple[PullRequest, PrStatus]] = []
    for pr, status in zip(bot_prs, initial_statuses, strict=True):
        if is_green_and_clean(status.ci_status, status.merge_status):
            green_entries.append((pr, status))
        elif _needs_rebase(status.ci_status, status.merge_status):
            rebase_entries.append((pr, status))
        else:
            other_entries.append((pr, status))

    if not green_entries and not rebase_entries:
        return list(bot_prs)

    if not dry_run and not await _precheck_shared_red_bases(
        owner,
        repo_name,
        green_entries,
        other_entries,
        get_branch_ci_status,
    ):
        return list(bot_prs)

    active_console = console or default_console
    mode_str = "0 LLM tokens · dry-run" if dry_run else "0 LLM tokens"
    render_repo_header(
        active_console,
        f"{owner}/{repo_name}",
        "fast path",
        mode_str,
        progress_prefix=progress_prefix,
    )
    label_prefix = f"[{repo_label}] " if repo_label else ""
    for pr, _status in green_entries:
        _emit_pr_line(active_console, f"  {label_prefix}• ", pr.number, f" {pr.title} — GREEN", html_url=pr.html_url)
    for pr, status in rebase_entries:
        _emit_pr_line(
            active_console,
            f"  {label_prefix}• ",
            pr.number,
            f" {pr.title} — {status.merge_status}",
            html_url=pr.html_url,
        )

    verified_authors = {pr.number: pr.author for pr in bot_prs if pr.author}
    merge_bot_pr = _make_merge_bot_pr(client, bots, dry_run=dry_run, verified_authors=verified_authors)
    rebase_bot_pr = _make_rebase_bot_pr(client, bots, dry_run=dry_run, verified_authors=verified_authors)
    wait_for_ci = _make_wait_for_ci(client)
    remaining_nums: set[int] = {pr.number for pr, _ in other_entries}
    merged_any = False

    def _abort_remaining_from(green_idx: int) -> list[PullRequest]:
        remaining_nums.update(p.number for p, _ in green_entries[green_idx:])
        remaining_nums.update(p.number for p, _ in rebase_entries)
        return _collect_remaining_in_order(bot_prs, remaining_nums)

    for idx, (pr, init_status) in enumerate(green_entries):
        if merged_any and not dry_run:
            if init_status.ci_status == "NONE":
                status = await _check_ci(client, owner, repo_name, pr.number)
                ci_status, merge_status = status.ci_status, status.merge_status
            else:
                status_payload = await wait_for_ci(owner, repo_name, pr.number)
                parsed = parse_pr_status(status_payload)
                if parsed is None:
                    logger.debug(
                        "Unparseable PR status payload for %s/%s#%d: %r",
                        owner,
                        repo_name,
                        pr.number,
                        status_payload,
                    )
                    # Stop early on timeout/unparseable status to avoid hammering a stalled or failing API.
                    emit_line(
                        active_console,
                        f"  {label_prefix}↪ #{pr.number} is no longer green/clean; handing remaining PRs to agent.",
                    )
                    return _abort_remaining_from(idx)
                ci_status, merge_status = parsed.ci_status, parsed.merge_status

            if _needs_rebase(ci_status, merge_status):
                handled = await _try_rebase_pr(
                    rebase_bot_pr,
                    owner,
                    repo_name,
                    pr.number,
                    merge_status,
                    label_prefix,
                    active_console,
                )
                if handled:
                    if outcomes is not None:
                        outcomes[pr.number] = "rebased"
                else:
                    remaining_nums.add(pr.number)
                continue

            if not is_green_and_clean(ci_status, merge_status):
                emit_line(active_console, f"  {label_prefix}↪ #{pr.number} is no longer green/clean; handing to agent.")
                remaining_nums.add(pr.number)
                continue

        if not dry_run:
            _emit_pr_line(active_console, f"  {label_prefix}→ Merging ", pr.number, " (green)", html_url=pr.html_url)

        try:
            merge_result = await merge_bot_pr(owner, repo_name, pr.number)
        except (
            httpx.HTTPStatusError,
            httpx.RequestError,
            PermissionError,
            GitHubNotFoundError,
            ValidationError,
        ) as exc:
            # Stop early on merge failure to preserve merge-order safety and avoid hammering a failing API.
            emit_line(
                active_console,
                f"  {label_prefix}↪ #{pr.number} merge failed ({format_error(exc)}); handing remaining PRs to agent.",
            )
            return _abort_remaining_from(idx)
        if not dry_run and not merge_result.startswith("Successfully merged"):
            if MERGE_405_MARKER in merge_result:
                recovery = await _try_recover_405_conflict(
                    client,
                    rebase_bot_pr,
                    owner,
                    repo_name,
                    pr.number,
                    label_prefix,
                    active_console,
                )
                if recovery == "rebased":
                    if outcomes is not None:
                        outcomes[pr.number] = "rebased"
                    continue
                if recovery == "fallback_one":
                    remaining_nums.add(pr.number)
                    continue
            # Stop early on unexpected non-merge result to preserve merge-order safety.
            emit_line(
                active_console,
                f"  {label_prefix}↪ #{pr.number} could not be merged; handing remaining PRs to agent.",
            )
            return _abort_remaining_from(idx)

        if dry_run:
            if outcomes is not None:
                outcomes[pr.number] = "merged"
            emit_line(active_console, f"  {label_prefix}→ {merge_result}")
        else:
            merged_any = True
            if outcomes is not None:
                outcomes[pr.number] = "merged"
            _emit_pr_line(active_console, f"  {label_prefix}✓ ", pr.number, " merged", html_url=pr.html_url)

    for pr, status in rebase_entries:
        handled = await _try_rebase_pr(
            rebase_bot_pr,
            owner,
            repo_name,
            pr.number,
            status.merge_status,
            label_prefix,
            active_console,
            dry_run=dry_run,
        )
        if handled:
            if outcomes is not None:
                outcomes[pr.number] = "rebased"
        else:
            remaining_nums.add(pr.number)

    remaining = _collect_remaining_in_order(bot_prs, remaining_nums)
    if remaining and other_entries:
        emit_line(
            active_console,
            f"  {label_prefix}↪ Handing {len(remaining)} remaining PR(s) to agent.",
        )
    return remaining

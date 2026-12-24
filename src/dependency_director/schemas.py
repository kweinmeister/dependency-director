"""Schemas for the two boundaries where a payload has a shape worth enforcing.

**Inbound** models parse the slices of GitHub's API this project reads. They
ignore unknown fields, because GitHub keeps adding them and a run must not
break when it does, and they default the fields GitHub legitimately omits
(``mergeable`` is absent while it is being computed). What they buy over
``dict.get("a", {}).get("b", "")`` is that a field we depend on is declared in
one place instead of being re-derived at every call site.

**Outbound** models are the contract with the agent: the JSON its instructions
tell it to read by key name. Declaring them means a payload cannot quietly lose
a field, which is exactly how the base branch of a pull request went missing.

Raw diffs, file contents, and job logs are deliberately absent. They are
strings with no schema, and validating them would be ceremony.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SerializeAsAny, TypeAdapter, model_validator

# Sorts oldest so a run with a missing or malformed timestamp loses ties
# rather than being mistaken for the most recent attempt.
_OLDEST = datetime.min.replace(tzinfo=UTC)

# Check conclusions that mean the check did not pass. 'cancelled' and
# 'timed_out' count because a dependency PR is no more mergeable for them
# having been infrastructure problems rather than test failures.
FAILING_CONCLUSIONS = frozenset({"action_required", "cancelled", "failure", "timed_out"})


def to_aware_utc(value: object) -> datetime:
    """Coerce a GitHub timestamp to an aware UTC datetime.

    GitHub spells its timestamps with a trailing 'Z', but re-runs and older
    payloads have been seen with numeric offsets. Comparing those as strings
    orders them wrongly, so they are normalised here once.
    """
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return _OLDEST
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return _OLDEST


def _empty_if_none(value: object) -> object:
    """Normalize explicit JSON null strings from GitHub to empty strings."""
    return "" if value is None else value


def _default_main_if_blank(value: object) -> object:
    """Return 'main' when GitHub sends explicit null or an empty default branch."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return "main"
    return value


UtcTimestamp = Annotated[datetime, BeforeValidator(to_aware_utc)]
NonNullStr = Annotated[str, BeforeValidator(_empty_if_none)]
DefaultBranchStr = Annotated[str, BeforeValidator(_default_main_if_blank)]
RepoVisibility = Literal["all", "public", "private", "internal"]
CiStatus = Literal["GREEN", "RED", "PENDING", "NONE"]
MergeStatus = Literal["CLEAN", "CONFLICT", "BEHIND", "BLOCKED", "UNKNOWN"]
LogLevel = Literal["debug", "info", "warning", "error"]


class _Inbound(BaseModel):
    """Base for payloads GitHub owns: immutable, read our slice, ignore the rest."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _Outbound(BaseModel):
    """Base for pure agent-facing outbound payloads: immutable and strictly shaped."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Inbound: pull requests ---


class PullRequestRef(_Inbound):
    """One end of a pull request — its branch name and tip commit."""

    ref: str = ""
    sha: str = ""


class GitHubUser(_Inbound):
    """The subset of a user payload used to attribute authorship.

    ``login`` is nullable because GitHub returns a null user for accounts that
    have since been deleted.
    """

    login: str | None = None


class PullRequest(_Inbound):
    """A pull request, as much of it as this project reads.

    Everything defaults, including ``number``. Callers that act on a specific
    pull request already hold its number and pass it in; this model is read
    for the surrounding detail, and a partial payload should degrade rather
    than abort a run.
    """

    number: int = 0
    title: str = ""
    html_url: str = ""
    user: GitHubUser | None = None
    created_at: str = ""
    head: PullRequestRef = Field(default_factory=PullRequestRef)
    base: PullRequestRef = Field(default_factory=PullRequestRef)
    mergeable: bool | None = None
    mergeable_state: str | None = None

    @property
    def author(self) -> str:
        """Return the login that opened the pull request, or empty if absent.

        A deleted account leaves either no user or a null login, and neither
        matches a configured bot, which is the correct outcome.
        """
        return (self.user.login or "") if self.user else ""


class PullRequestBody(_Inbound):
    """The description/changelog body of a single pull request, read on demand."""

    body: NonNullStr = ""


class IssueComment(_Inbound):
    """One comment entry from ``/issues/{number}/comments``."""

    body: NonNullStr = ""
    created_at: UtcTimestamp = _OLDEST


class PullRequestReview(_Inbound):
    """One pull request review entry from ``/pulls/{number}/reviews``."""

    id: int | None = None
    user: GitHubUser | None = None
    state: NonNullStr = ""
    body: NonNullStr = ""

    @property
    def author(self) -> str:
        """Return the reviewer's login, or ``'unknown'`` when null or absent."""
        return (self.user.login or "unknown") if self.user else "unknown"

    def dedup_key(self, index: int) -> int | tuple[str, str, str, int]:
        """Return a stable key so pre-existing reviews can be distinguished from new ones."""
        return self.id if self.id is not None else (self.author, self.state, self.body, index)


# --- Inbound: checks, statuses, and workflow runs ---


class CheckSuiteRef(_Inbound):
    """Minimal reference to the check suite owning a check run."""

    id: int = 0


class CheckRun(_Inbound):
    """One check run reported through the modern checks API."""

    id: int = 0
    name: NonNullStr = ""
    status: str | None = None
    conclusion: str | None = None
    started_at: UtcTimestamp = _OLDEST
    check_suite: CheckSuiteRef | None = None


class CheckRunsResponse(_Inbound):
    """The check-runs listing for a commit ref."""

    check_runs: list[CheckRun] = Field(default_factory=list)


class CommitStatus(_Inbound):
    """One status reported through the legacy commit-status API."""

    context: str = ""
    state: str | None = None


class CommitStatusResponse(_Inbound):
    """The combined legacy commit status for a commit ref."""

    state: str | None = None
    statuses: list[CommitStatus] = Field(default_factory=list)


class WorkflowRun(_Inbound):
    """One GitHub Actions workflow run on a commit."""

    id: int = 0
    name: NonNullStr = ""
    status: str | None = None
    conclusion: str | None = None
    run_attempt: int = 1
    created_at: UtcTimestamp = _OLDEST


class WorkflowRunsResponse(_Inbound):
    """The workflow-run listing for a commit ref."""

    workflow_runs: list[WorkflowRun] = Field(default_factory=list)


class WorkflowStep(_Inbound):
    """One step within a workflow job."""

    name: NonNullStr = ""
    conclusion: str | None = None
    number: int = 0


class WorkflowJob(_Inbound):
    """One job within a workflow run."""

    id: int = 0
    name: NonNullStr = ""
    conclusion: str | None = None
    steps: list[WorkflowStep] = Field(default_factory=list)


class WorkflowJobsResponse(_Inbound):
    """The job listing for a workflow run."""

    jobs: list[WorkflowJob] = Field(default_factory=list)


# --- Inbound: commits and repositories ---


class GitCommitAuthor(_Inbound):
    """The Git-level author metadata inside a commit payload."""

    name: NonNullStr = ""
    date: NonNullStr = ""


class GitCommitPayload(_Inbound):
    """The nested ``commit`` object on a GitHub commit response."""

    message: str = ""
    author: GitCommitAuthor | None = None
    committer: GitCommitAuthor | None = None

    @property
    def author_name(self) -> str:
        """Return the commit author's name, or empty string if null/absent."""
        return self.author.name if self.author else ""

    @property
    def author_date(self) -> str:
        """Return the commit author's date string, or empty string if null/absent."""
        return self.author.date if self.author else ""

    @property
    def committer_date(self) -> str:
        """Return the commit committer's date string, or empty string if null/absent."""
        return self.committer.date if self.committer else ""


class CommitFilePayload(_Inbound):
    """One file entry inside a GitHub commit response."""

    filename: str = ""
    status: str = ""
    patch: NonNullStr = ""


class CommitResponse(_Inbound):
    """One commit payload from ``/commits``, ``/commits/{sha}``, or ``/pulls/{n}/commits``."""

    sha: str = ""
    author: GitHubUser | None = None
    commit: GitCommitPayload = Field(default_factory=GitCommitPayload)
    files: list[CommitFilePayload] = Field(default_factory=list)

    @property
    def github_login(self) -> str:
        """Return the GitHub account login associated with the commit, or empty string."""
        return (self.author.login or "") if self.author else ""


class RepositoryPayload(_Inbound):
    """One repository entry from ``/repos/{o}/{r}``, ``/user/repos``, ``/users/{o}/repos``, or ``/orgs/{o}/repos``."""

    name: str = ""
    default_branch: DefaultBranchStr = "main"
    fork: bool = False
    archived: bool = False
    disabled: bool = False
    private: bool = False
    visibility: NonNullStr = ""

    @model_validator(mode="after")
    def _resolve_visibility(self) -> Self:
        """Normalize visibility at parse time, falling back to the legacy ``private`` bool."""
        normalized = self.visibility.strip().lower()
        object.__setattr__(self, "visibility", normalized or ("private" if self.private else "public"))
        return self

    def matches_visibility(self, visibility: RepoVisibility) -> bool:
        """Return True when this repository satisfies the requested visibility filter."""
        return visibility == "all" or self.visibility == visibility


# --- Sandbox configuration boundary (srt-settings.json) ---


class SrtNetworkConfig(BaseModel):
    """Network section of an ``srt-settings.json`` configuration file."""

    model_config = ConfigDict(extra="allow")

    allowedDomains: list[str] = Field(default_factory=list)
    deniedDomains: list[str] = Field(default_factory=list)
    deniedDomainReasons: dict[str, str] = Field(default_factory=dict)
    allowUnixSockets: list[str] = Field(default_factory=list)


class SrtFilesystemConfig(BaseModel):
    """Filesystem section of an ``srt-settings.json`` configuration file."""

    model_config = ConfigDict(extra="allow")

    allowWrite: list[str] = Field(default_factory=list)
    allowRead: list[str] = Field(default_factory=list)
    denyWrite: list[str] = Field(default_factory=list)
    denyRead: list[str] = Field(default_factory=list)
    allowGitConfig: bool = False


class SrtGitConfig(BaseModel):
    """Git section of an ``srt-settings.json`` configuration file."""

    model_config = ConfigDict(extra="allow")

    safeDirectories: list[str] = Field(default_factory=list)


class SrtSettings(BaseModel):
    """Schema for ``srt-settings.json`` with pass-through for additional ``srt`` keys."""

    model_config = ConfigDict(extra="allow")

    network: SrtNetworkConfig = Field(default_factory=SrtNetworkConfig)
    filesystem: SrtFilesystemConfig = Field(default_factory=SrtFilesystemConfig)
    git: SrtGitConfig = Field(default_factory=SrtGitConfig)
    enableWeakerNetworkIsolation: bool = False


# --- Outbound: the JSON the agent is instructed to read ---


class CheckSummary(_Outbound):
    """One check, reduced to the three fields the agent compares on."""

    name: str
    status: str | None = None
    conclusion: str | None = None


class BotPrSummary(_Outbound):
    """A dependency-bot pull request as the agent first sees it.

    ``base_ref`` is here so the agent can check the branch this PR actually
    targets. Without it the only branch it can name is the repository default,
    which is the wrong one for any PR aimed elsewhere. ``head_ref`` is here so
    the agent knows the exact remote branch name without guessing from prefixes.
    """

    number: int
    title: str
    author: str
    created_at: str
    base_ref: str
    head_ref: str


class BotPrList(_Outbound):
    """The reply to ``list_bot_prs``."""

    bot_prs: list[BotPrSummary]
    count: int

    @classmethod
    def from_pull_requests(cls, prs: Sequence[PullRequest]) -> Self:
        """Build a compact outbound PR list from inbound ``PullRequest`` models."""
        summaries = [
            BotPrSummary(
                number=pr.number,
                title=pr.title,
                author=pr.author,
                created_at=pr.created_at,
                base_ref=pr.base.ref,
                head_ref=pr.head.ref,
            )
            for pr in prs
        ]
        return cls(bot_prs=summaries, count=len(summaries))


PlannedAction = Literal["merge", "verify", "rebase", "fix", "wait", "blocked"]


class PlannedPr(_Outbound):
    """One open dependency-bot PR and its planned triage action in ``--plan`` mode."""

    number: int
    title: str
    author: str
    head_sha: str
    base_ref: str
    ci_status: CiStatus
    merge_status: MergeStatus
    action: PlannedAction


class RepoPlan(_Outbound):
    """Read-only triage plan for a single repository."""

    repo: str
    status: Literal["planned", "no_prs", "failed"]
    prs: list[PlannedPr] = Field(default_factory=list)
    error: str = ""
    duration_seconds: float | None = None


class PlanReport(_Outbound):
    """Serializable report backing ``--plan`` mode terminal output."""

    target: str
    visibility: RepoVisibility = "all"
    repos: list[RepoPlan] = Field(default_factory=list)
    duration_seconds: float | None = None


class DiffSection(_Outbound):
    """Shared stat, patch, lockfile, and truncation fields for diff preview sections."""

    stat: str = ""
    patch: str = ""
    omitted_lockfiles: list[str] = Field(default_factory=list)
    total_patch_lines: int = 0
    truncated: bool = False


class BranchDiffPreview(DiffSection):
    """Simulated git diff preview for one local branch in ``--dry-run`` mode."""

    branch: str
    extra_branches: list[str] = Field(default_factory=list)
    pr_number: int | None = None
    pr_title: str = ""
    commit_subjects: list[str] = Field(default_factory=list)
    has_merge_commits: bool = False


class UncommittedDiffPreview(DiffSection):
    """Uncommitted tracked changes and untracked filenames left in a dry-run workspace."""

    untracked_files: list[str] = Field(default_factory=list)


class WorkspaceDiffPreview(_Outbound):
    """All local edits extracted from a temporary workspace before ``--dry-run`` cleanup."""

    repo: str
    branches: list[BranchDiffPreview] = Field(default_factory=list)
    uncommitted: UncommittedDiffPreview | None = None

    @property
    def is_empty(self) -> bool:
        """Return True when neither committed branch diffs nor uncommitted changes exist."""
        return not self.branches and self.uncommitted is None


class OpenPrSummary(_Outbound):
    """The reply to ``find_open_pr_for_branch`` when a branch already has a PR.

    ``html_url`` is here because the agent's job on finding one is to report it
    to a human, and a bare number is not something a human can open.
    """

    number: int
    title: str
    html_url: str
    base_ref: str


class BranchCiStatus(_Outbound):
    """The reply to ``get_branch_ci_status``."""

    branch: str
    ci_status: CiStatus
    checks: list[CheckSummary]


class PrStatus(_Outbound):
    """The reply to ``get_pr_status`` and ``wait_for_ci``."""

    pr_number: int
    title: str
    head_sha: str
    head_ref: str
    base_ref: str
    mergeable: bool | None
    mergeable_state: str | None
    ci_status: CiStatus
    merge_status: MergeStatus
    checks: list[CheckSummary]


class ChangedFile(_Outbound):
    """One entry in the reply to ``get_pr_files``."""

    filename: str
    status: str
    additions: int
    deletions: int


class PatchedFile(_Outbound):
    """One file in the reply to ``get_commit_details``, with its patch."""

    filename: str
    status: str
    patch: str


class FileContents(BaseModel):
    """The reply to ``get_file_contents``.

    Every field defaults to None: GitHub returns a different shape for a
    directory or a file too large to inline, and reporting that back is more
    useful to the agent than failing the call.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str | None = None
    path: str | None = None
    size: int | None = None
    content: str | None = None
    encoding: str | None = None


class CommitSummary(_Outbound):
    """One entry in the reply to ``list_commits``."""

    sha: str
    message: str
    author: str
    date: str


class CommitDetails(_Outbound):
    """The reply to ``get_commit_details``."""

    sha: str
    message: str
    author: str
    date: str
    files: list[PatchedFile]


def _dedupe_check_runs(runs: Sequence[CheckRun]) -> list[CheckRun]:
    """Keep only the newest check run per ``(name, check_suite.id)`` pair.

    Re-running a failed GitHub Actions job creates a new check run inside the
    same check suite. Keeping the newest entry per ``(name, check_suite.id)``
    prevents a stale attempt-1 failure from poisoning an in-progress or
    passing attempt-2 check while preserving identically named jobs from
    distinct workflows/suites.
    """
    latest_by_key: dict[tuple[str, int], CheckRun] = {}
    passthrough: list[CheckRun] = []

    for run in runs:
        suite_id = run.check_suite.id if run.check_suite else 0
        if not run.name or not suite_id:
            passthrough.append(run)
            continue
        key = (run.name, suite_id)
        existing = latest_by_key.get(key)
        if existing is None or (run.id, run.started_at) >= (existing.id, existing.started_at):
            latest_by_key[key] = run

    return [*latest_by_key.values(), *passthrough]


def summarize_checks(
    check_runs: CheckRunsResponse,
    commit_status: CommitStatusResponse,
) -> tuple[CiStatus, list[CheckSummary]]:
    """Reduce a ref's checks to one verdict and a flat list.

    ci_status is GREEN, RED, PENDING, or NONE. The modern checks API and the
    legacy commit-status API are folded together because a repository may
    report through either, and the caller compares check names across refs.
    """
    deduped = _dedupe_check_runs(check_runs.check_runs)
    checks: list[CheckSummary] = [
        CheckSummary(name=run.name, status=run.status, conclusion=run.conclusion) for run in deduped
    ]

    legacy_state = commit_status.state if commit_status.statuses else None
    checks.extend(
        CheckSummary(
            name=status.context,
            status="completed",
            conclusion="success"
            if status.state == "success"
            else ("failure" if status.state in ("failure", "error") else None),
        )
        for status in commit_status.statuses
    )

    has_failures = any(c.conclusion in FAILING_CONCLUSIONS for c in checks)
    has_pending = any(c.status not in ("completed", "success") for c in checks)

    ci_status: CiStatus = "NONE"
    if has_failures or legacy_state in ("failure", "error"):
        ci_status = "RED"
    elif has_pending or legacy_state == "pending":
        ci_status = "PENDING"
    elif checks or legacy_state == "success":
        ci_status = "GREEN"

    return ci_status, checks


_MODEL_LIST_ADAPTER: TypeAdapter[Sequence[SerializeAsAny[BaseModel]]] = TypeAdapter(
    Sequence[SerializeAsAny[BaseModel]],
)


def json_payload(model: BaseModel) -> str:
    """Render an outbound model as the indented JSON the agent reads."""
    return model.model_dump_json(indent=2)


def json_payload_list(models: Sequence[BaseModel]) -> str:
    """Render a sequence of outbound models as one indented JSON array."""
    return _MODEL_LIST_ADAPTER.dump_json(models, indent=2).decode("utf-8")

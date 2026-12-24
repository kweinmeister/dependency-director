"""Tests for the schemas guarding the GitHub boundary.

Two contracts are pinned here. Inbound models must tolerate a payload GitHub
has grown new fields on, because we read a slice of a large evolving API.
Outbound models must keep emitting exactly the keys the agent's instructions
promise, because the model parses them by name.
"""

import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Literal, get_args

import pytest
from pydantic import BaseModel, ValidationError

from dependency_director import schemas
from dependency_director.schemas import (
    BotPrList,
    BotPrSummary,
    BranchCiStatus,
    BranchDiffPreview,
    ChangedFile,
    CheckRun,
    CheckRunsResponse,
    CheckSummary,
    CiStatus,
    CommitDetails,
    CommitResponse,
    CommitStatusResponse,
    CommitSummary,
    DiffSection,
    FileContents,
    GitCommitAuthor,
    MergeStatus,
    OpenPrSummary,
    PatchedFile,
    PlannedPr,
    PlanReport,
    PrStatus,
    PullRequest,
    PullRequestBody,
    PullRequestRef,
    PullRequestReview,
    RepoPlan,
    RepositoryPayload,
    SrtNetworkConfig,
    SrtSettings,
    UncommittedDiffPreview,
    WorkflowJob,
    WorkflowJobsResponse,
    WorkflowRun,
    WorkflowRunsResponse,
    WorkflowStep,
    WorkspaceDiffPreview,
    json_payload_list,
    summarize_checks,
    to_aware_utc,
)

# --- Inbound: unknown fields are ignored, absent fields default ---


def test_pull_request_reads_the_nested_head_and_base_refs() -> None:
    """Verify base.ref survives parsing, so a PR is diagnosed against its own base."""
    pr = PullRequest.model_validate(
        {
            "number": 7,
            "title": "chore(deps): bump lib",
            "user": {"login": "dependabot[bot]"},
            "created_at": "2026-01-02T03:04:05Z",
            "head": {"ref": "dependabot/pip/lib-2.0", "sha": "deadbeef"},
            "base": {"ref": "develop", "sha": "cafe"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    assert pr.base.ref == "develop"
    assert pr.head.sha == "deadbeef"
    assert pr.author == "dependabot[bot]"


def test_pull_request_tolerates_a_payload_github_has_extended() -> None:
    """Verify unknown fields are ignored, so a GitHub addition cannot break a run."""
    pr = PullRequest.model_validate(
        {"number": 1, "title": "t", "body": "huge changelog", "some_field_added_next_year": {"nested": [1, 2]}},
    )
    assert pr.number == 1
    assert "body" not in pr.model_dump()


def test_pull_request_defaults_the_fields_github_omits() -> None:
    """Verify absent optional fields default instead of raising.

    GitHub omits 'mergeable' while it computes mergeability, and omits 'user'
    on some payloads; neither is a reason to abandon a run.
    """
    pr = PullRequest.model_validate({"number": 1, "title": "t"})
    assert pr.mergeable is None
    assert pr.author == ""
    assert pr.base.ref == ""
    assert pr.head.ref == ""
    assert pr.head.sha == ""


@pytest.mark.parametrize(
    ("raw_body", "expected"),
    [
        ("## Release notes\n- Breaking API change", "## Release notes\n- Breaking API change"),
        (None, ""),
    ],
)
def test_pull_request_body_preserves_body_and_normalizes_null(raw_body: str | None, expected: str) -> None:
    """Verify PullRequestBody preserves the PR body and normalizes null to empty string."""
    parsed = PullRequestBody.model_validate({"number": 1, "title": "t", "body": raw_body})
    assert parsed.body == expected


@pytest.mark.parametrize("user", [None, {}, {"login": None}])
def test_a_deleted_account_reads_as_no_author(user: dict[str, object] | None) -> None:
    """Verify a null user or login yields an empty author rather than raising.

    GitHub nulls these out when an account is deleted. An empty author matches
    no configured bot, which is the right outcome.
    """
    assert PullRequest.model_validate({"number": 1, "user": user}).author == ""


def test_pull_request_rejects_a_number_of_the_wrong_type() -> None:
    """Verify a non-numeric PR number is rejected rather than silently coerced."""
    with pytest.raises(ValidationError):
        PullRequest.model_validate({"number": "not-a-number"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-01-02T03:04:05Z", datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),
        ("2026-01-02T03:04:05+00:00", datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),
        ("2026-01-02T03:04:05", datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),
        ("2026-01-02T00:00:00-05:00", datetime(2026, 1, 2, 5, 0, 0, tzinfo=UTC)),
        (
            datetime(2026, 1, 2, 8, 30, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            datetime(2026, 1, 2, 3, 0, 0, tzinfo=UTC),
        ),
        (datetime(2026, 1, 2, 3, 4, 5), datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),  # noqa: DTZ001
    ],
)
def test_workflow_run_timestamps_are_aware_utc(raw: str | datetime, expected: datetime) -> None:
    """Verify timestamps parse to canonical UTC tzinfo however GitHub spells the offset."""
    converted = to_aware_utc(raw)
    assert converted.tzinfo is UTC
    assert converted == expected
    if isinstance(raw, str):
        runs = WorkflowRunsResponse.model_validate({"workflow_runs": [{"id": 1, "created_at": raw}]})
        created = runs.workflow_runs[0].created_at
        assert created.tzinfo is UTC
        assert created == expected


def test_workflow_run_offsets_are_normalised_for_comparison() -> None:
    """Verify a non-UTC offset compares correctly against a Z timestamp.

    A lexical sort puts '2026-01-02T00:00:00-05:00' before
    '2026-01-02T01:00:00Z' even though it is four hours later.
    """
    runs = WorkflowRunsResponse.model_validate(
        {
            "workflow_runs": [
                {"id": 1, "created_at": "2026-01-02T01:00:00Z"},
                {"id": 2, "created_at": "2026-01-02T00:00:00-05:00"},
            ],
        },
    )
    newest = max(runs.workflow_runs, key=lambda r: r.created_at)
    assert newest.id == 2


@pytest.mark.parametrize("raw", ["", "not-a-timestamp", None])
def test_unparseable_workflow_run_timestamps_sort_oldest(raw: str | None) -> None:
    """Verify a missing or malformed timestamp sorts last rather than raising."""
    runs = WorkflowRunsResponse.model_validate(
        {"workflow_runs": [{"id": 1, "created_at": raw}, {"id": 2, "created_at": "2020-01-01T00:00:00Z"}]},
    )
    newest = max(runs.workflow_runs, key=lambda r: r.created_at)
    assert newest.id == 2


def test_check_runs_response_defaults_to_empty() -> None:
    """Verify a repository with no checks parses rather than raising."""
    assert CheckRunsResponse.model_validate({}).check_runs == []
    assert CommitStatusResponse.model_validate({}).statuses == []
    assert WorkflowJobsResponse.model_validate({}).jobs == []
    assert WorkflowRunsResponse.model_validate({}).workflow_runs == []


# --- summarize_checks: the same reduction, now over models ---


@pytest.mark.parametrize(
    ("check_runs", "statuses", "state", "expected"),
    [
        ([], [], None, "NONE"),
        ([{"name": "lint", "status": "completed", "conclusion": "success"}], [], None, "GREEN"),
        ([{"name": "lint", "status": "completed", "conclusion": "failure"}], [], None, "RED"),
        ([{"name": "lint", "status": "in_progress", "conclusion": None}], [], None, "PENDING"),
        ([], [{"context": "ci/legacy", "state": "failure"}], "failure", "RED"),
        ([], [{"context": "ci/legacy", "state": "success"}], "success", "GREEN"),
        ([], [{"context": "ci/legacy", "state": "pending"}], "pending", "PENDING"),
    ],
)
def test_summarize_checks_folds_both_reporting_apis(
    check_runs: list[dict[str, object]],
    statuses: list[dict[str, object]],
    state: str | None,
    expected: str,
) -> None:
    """Verify modern check runs and legacy statuses reduce to one verdict."""
    ci_status, _checks = summarize_checks(
        CheckRunsResponse.model_validate({"check_runs": check_runs}),
        CommitStatusResponse.model_validate({"statuses": statuses, "state": state}),
    )
    assert ci_status == expected


def test_summarize_checks_labels_legacy_statuses_by_context() -> None:
    """Verify a legacy status is named by its context, so check names compare."""
    _ci, checks = summarize_checks(
        CheckRunsResponse.model_validate({}),
        CommitStatusResponse.model_validate(
            {"state": "failure", "statuses": [{"context": "ci/circleci", "state": "error"}]},
        ),
    )
    assert checks == [CheckSummary(name="ci/circleci", status="completed", conclusion="failure")]


def test_summarize_checks_deduplicates_reruns_within_same_check_suite() -> None:
    """Verify a newer attempt in the same check suite supersedes a stale attempt-1 failure."""
    ci_pending, checks_pending = summarize_checks(
        CheckRunsResponse.model_validate(
            {
                "check_runs": [
                    {
                        "id": 100,
                        "name": "review / review",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-11-27T23:13:37Z",
                        "check_suite": {"id": 500},
                    },
                    {
                        "id": 200,
                        "name": "review / review",
                        "status": "in_progress",
                        "conclusion": None,
                        "started_at": "2026-12-13T07:00:00Z",
                        "check_suite": {"id": 500},
                    },
                ],
            },
        ),
        CommitStatusResponse.model_validate({}),
    )
    assert ci_pending == "PENDING"
    assert checks_pending == [CheckSummary(name="review / review", status="in_progress", conclusion=None)]

    ci_green, checks_green = summarize_checks(
        CheckRunsResponse.model_validate(
            {
                "check_runs": [
                    {
                        "id": 100,
                        "name": "review / review",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-11-27T23:13:37Z",
                        "check_suite": {"id": 500},
                    },
                    {
                        "id": 201,
                        "name": "review / review",
                        "status": "completed",
                        "conclusion": "success",
                        "started_at": "2026-12-13T07:05:00Z",
                        "check_suite": {"id": 500},
                    },
                ],
            },
        ),
        CommitStatusResponse.model_validate({}),
    )
    assert ci_green == "GREEN"
    assert checks_green == [CheckSummary(name="review / review", status="completed", conclusion="success")]


def test_summarize_checks_queued_rerun_with_null_started_at_supersedes_stale_failure() -> None:
    """Verify a queued attempt-2 check (started_at=None) beats a stale attempt-1 failure by id."""
    ci_status, checks = summarize_checks(
        CheckRunsResponse.model_validate(
            {
                "check_runs": [
                    {
                        "id": 200,
                        "name": "review / review",
                        "status": "queued",
                        "conclusion": None,
                        "started_at": None,
                        "check_suite": {"id": 500},
                    },
                    {
                        "id": 100,
                        "name": "review / review",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-11-27T23:13:37Z",
                        "check_suite": {"id": 500},
                    },
                ],
            },
        ),
        CommitStatusResponse.model_validate({}),
    )
    assert ci_status == "PENDING"
    assert checks == [CheckSummary(name="review / review", status="queued", conclusion=None)]


def test_summarize_checks_preserves_same_job_name_across_distinct_check_suites() -> None:
    """Verify identically named jobs from different workflows/suites are not collapsed."""
    ci_status, checks = summarize_checks(
        CheckRunsResponse.model_validate(
            {
                "check_runs": [
                    {
                        "id": 10,
                        "name": "Test",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-11-27T23:13:00Z",
                        "check_suite": {"id": 1},
                    },
                    {
                        "id": 11,
                        "name": "Test",
                        "status": "completed",
                        "conclusion": "success",
                        "started_at": "2026-11-27T23:14:00Z",
                        "check_suite": {"id": 2},
                    },
                ],
            },
        ),
        CommitStatusResponse.model_validate({}),
    )
    assert ci_status == "RED"
    assert len(checks) == 2


def test_workflow_run_parses_run_attempt_and_status_with_defaults() -> None:
    """Verify WorkflowRun parses run_attempt and status, defaulting cleanly when omitted."""
    runs = WorkflowRunsResponse.model_validate(
        {
            "workflow_runs": [
                {"id": 1, "name": "CI"},
                {"id": 2, "name": "Review", "status": "completed", "conclusion": "failure", "run_attempt": 2},
            ],
        },
    ).workflow_runs
    assert runs[0].run_attempt == 1
    assert runs[0].status is None
    assert runs[1].run_attempt == 2
    assert runs[1].status == "completed"


# --- Outbound: the agent-facing key names are the contract ---


def test_bot_pr_list_exposes_the_base_ref_of_every_pr() -> None:
    """Verify the PR listing names each PR's base and head refs.

    Without base_ref the agent has nothing to pass to get_branch_ci_status and
    silently falls back to the repository default branch; without head_ref the
    agent has to guess which remote branch belongs to a multi-dependency PR.
    """
    payload = BotPrList(
        bot_prs=[
            BotPrSummary(
                number=7,
                title="chore(deps): bump lib",
                author="dependabot[bot]",
                created_at="2026-01-02T03:04:05Z",
                base_ref="develop",
                head_ref="dependabot/pip/lib-2.0",
            ),
        ],
        count=1,
    ).model_dump()
    assert payload["bot_prs"][0]["base_ref"] == "develop"
    assert payload["bot_prs"][0]["head_ref"] == "dependabot/pip/lib-2.0"
    assert set(payload["bot_prs"][0]) == {"number", "title", "author", "created_at", "base_ref", "head_ref"}


def test_pr_status_names_the_base_branch() -> None:
    """Verify the PR status payload carries base_ref and head_ref alongside head_sha."""
    payload = PrStatus(
        pr_number=7,
        title="t",
        head_sha="deadbeef",
        head_ref="dependabot/pip/lib-2.0",
        base_ref="develop",
        mergeable=True,
        mergeable_state="clean",
        ci_status="RED",
        merge_status="CLEAN",
        checks=[CheckSummary(name="lint", status="completed", conclusion="failure")],
    ).model_dump()
    assert payload["base_ref"] == "develop"
    assert payload["head_ref"] == "dependabot/pip/lib-2.0"
    assert payload["head_sha"] == "deadbeef"


@pytest.mark.parametrize(
    ("model", "expected_keys"),
    [
        (
            BranchCiStatus(branch="develop", ci_status="GREEN", checks=[]),
            {"branch", "ci_status", "checks"},
        ),
        (
            ChangedFile(filename="a.py", status="modified", additions=1, deletions=2),
            {"filename", "status", "additions", "deletions"},
        ),
        (
            FileContents(name="a.py", path="src/a.py", size=1, content="", encoding="base64"),
            {"name", "path", "size", "content", "encoding"},
        ),
        (
            CommitSummary(sha="abc1234", message="m", author="a", date="2026-01-02T03:04:05Z"),
            {"sha", "message", "author", "date"},
        ),
        (
            CommitDetails(
                sha="abc1234",
                message="m",
                author="a",
                date="2026-01-02T03:04:05Z",
                files=[PatchedFile(filename="a.py", status="modified", patch="@@")],
            ),
            {"sha", "message", "author", "date", "files"},
        ),
    ],
)
def test_outbound_payloads_emit_exactly_their_documented_keys(
    model: BotPrList | BranchCiStatus | ChangedFile | FileContents | CommitSummary | CommitDetails,
    expected_keys: set[str],
) -> None:
    """Verify each agent-facing payload emits the keys its docstring promises.

    The agent reads these by name, so an added or renamed key is a contract
    change and should fail here rather than in a run.
    """
    assert set(model.model_dump()) == expected_keys


def test_pull_request_ref_defaults_are_empty_strings() -> None:
    """Verify a missing ref reads as empty rather than None, so callers can compare."""
    ref = PullRequestRef.model_validate({})
    assert ref.ref == ""
    assert ref.sha == ""


def test_commit_response_tolerates_null_author_and_patch() -> None:
    """Verify CommitResponse handles null commit.author and null file patches gracefully."""
    parsed = CommitResponse.model_validate(
        {
            "sha": "abcdef1234567",
            "commit": {"message": "fix: handle null author\n\ndetails", "author": None},
            "files": [{"filename": "a.py", "status": "modified", "patch": None}],
        },
    )
    assert parsed.sha == "abcdef1234567"
    assert parsed.commit.message.startswith("fix: handle null author")
    assert parsed.commit.author_name == ""
    assert parsed.commit.author_date == ""
    assert parsed.files[0].patch == ""


def test_repository_payload_defaults_flags_to_false() -> None:
    """Verify RepositoryPayload defaults fork, archived, and disabled flags to False."""
    repo = RepositoryPayload.model_validate({"name": "my-repo", "extra_field": 123})
    assert repo.name == "my-repo"
    assert repo.fork is False
    assert repo.archived is False
    assert repo.disabled is False
    assert repo.private is False
    assert repo.visibility == "public"


@pytest.mark.parametrize(
    ("payload", "expected_visibility"),
    [
        ({"name": "r"}, "public"),
        ({"name": "r", "visibility": "public"}, "public"),
        ({"name": "r", "visibility": "private"}, "private"),
        ({"name": "r", "visibility": "internal"}, "internal"),
        ({"name": "r", "visibility": " PRIVATE "}, "private"),
        ({"name": "r", "private": True}, "private"),
        ({"name": "r", "private": True, "visibility": None}, "private"),
        ({"name": "r", "private": True, "visibility": "internal"}, "internal"),
        ({"name": "r", "visibility": "enterprise-only"}, "enterprise-only"),
    ],
)
def test_repository_payload_resolves_visibility(
    payload: dict[str, object],
    expected_visibility: str,
) -> None:
    """RepositoryPayload normalizes visibility at parse time with legacy private fallback."""
    repo = RepositoryPayload.model_validate(payload)
    assert repo.visibility == expected_visibility


@pytest.mark.parametrize(
    ("repo_visibility", "filter_value", "expected"),
    [
        ("public", "all", True),
        ("private", "all", True),
        ("internal", "all", True),
        ("public", "public", True),
        ("private", "public", False),
        ("private", "private", True),
        ("internal", "private", False),
        ("internal", "internal", True),
        ("public", "internal", False),
    ],
)
def test_repository_payload_matches_visibility(
    repo_visibility: str,
    filter_value: Literal["all", "public", "private", "internal"],
    *,
    expected: bool,
) -> None:
    """Verify matches_visibility handles 'all' and exact visibility matches."""
    repo = RepositoryPayload.model_validate({"name": "r", "visibility": repo_visibility})
    assert repo.matches_visibility(filter_value) is expected


def test_srt_settings_preserves_extra_fields() -> None:
    """Verify SrtSettings types network fields, preserves pass-through keys, and applies defaults."""
    cfg = SrtSettings.model_validate(
        {
            "network": {
                "allowedDomains": ["pypi.org"],
                "deniedDomains": ["*.ngrok.io"],
                "deniedDomainReasons": {"*.ngrok.io": "blocked"},
                "allowUnixSockets": ["/tmp/dd-workspace"],
                "customNetworkFlag": True,
            },
            "filesystem": {"allowWrite": []},
            "enableWeakerNetworkIsolation": True,
            "extraTopLevel": "keep-me",
        },
    )
    assert isinstance(cfg.network, SrtNetworkConfig)
    assert cfg.network.allowedDomains == ["pypi.org"]
    assert cfg.network.deniedDomains == ["*.ngrok.io"]
    assert cfg.network.deniedDomainReasons == {"*.ngrok.io": "blocked"}
    assert cfg.network.allowUnixSockets == ["/tmp/dd-workspace"]
    assert cfg.enableWeakerNetworkIsolation is True
    dumped = cfg.model_dump()
    assert dumped["network"]["customNetworkFlag"] is True
    assert dumped["extraTopLevel"] == "keep-me"
    assert cfg.filesystem.allowWrite == []
    assert cfg.filesystem.allowGitConfig is False


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {"network": None},
        {"network": {"allowedDomains": "pypi.org"}},
        {"network": {"deniedDomains": 123}},
        {"network": {"deniedDomainReasons": ["bad"]}},
        {"enableWeakerNetworkIsolation": "not-a-bool"},
        {"filesystem": None},
        {"filesystem": {"allowWrite": "not-a-list"}},
        {"git": {"safeDirectories": "not-a-list"}},
    ],
)
def test_srt_settings_rejects_malformed_fields(invalid_payload: dict[str, object]) -> None:
    """Verify SrtSettings raises ValidationError when network, filesystem, or git fields are malformed."""
    with pytest.raises(ValidationError):
        SrtSettings.model_validate(invalid_payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (
            BotPrSummary,
            {
                "number": 7,
                "title": "chore(deps): bump lib",
                "author": "dependabot[bot]",
                "created_at": "2026-01-02T03:04:05Z",
                "base_ref": "develop",
            },
        ),
        (
            PrStatus,
            {
                "pr_number": 7,
                "title": "t",
                "head_sha": "deadbeef",
                "base_ref": "develop",
                "mergeable": True,
                "mergeable_state": "clean",
                "ci_status": "RED",
                "merge_status": "CLEAN",
                "checks": [],
            },
        ),
    ],
)
def test_outbound_pr_models_require_head_ref(
    model_cls: type[BotPrSummary | PrStatus],
    payload: dict[str, object],
) -> None:
    """Verify BotPrSummary and PrStatus reject payloads that omit head_ref."""
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("raw_review", "expected_author", "expected_state", "expected_body"),
    [
        (
            {"id": 10, "user": {"login": "reviewer"}, "state": "APPROVED", "body": None},
            "reviewer",
            "APPROVED",
            "",
        ),
        (
            {"id": None, "user": None, "state": None, "body": "Needs work"},
            "unknown",
            "",
            "Needs work",
        ),
        (
            {"user": {"login": None}, "state": "COMMENTED"},
            "unknown",
            "COMMENTED",
            "",
        ),
    ],
)
def test_pull_request_review_normalizes_null_fields(
    raw_review: dict[str, object],
    expected_author: str,
    expected_state: str,
    expected_body: str,
) -> None:
    """Verify PullRequestReview normalizes null user, state, and body values cleanly."""
    review = PullRequestReview.model_validate(raw_review)
    assert review.author == expected_author
    assert review.state == expected_state
    assert review.body == expected_body


@pytest.mark.parametrize(
    ("raw_commit", "expected_login"),
    [
        ({"sha": "abc", "author": {"login": "dependabot[bot]"}}, "dependabot[bot]"),
        ({"sha": "abc", "author": None}, ""),
        ({"sha": "abc", "author": {"login": None}}, ""),
        ({"sha": "abc"}, ""),
    ],
)
def test_commit_response_github_login(raw_commit: dict[str, object], expected_login: str) -> None:
    """Verify CommitResponse.github_login extracts top-level GitHub login or defaults to empty string."""
    parsed = CommitResponse.model_validate(raw_commit)
    assert parsed.github_login == expected_login


def test_bot_pr_list_from_pull_requests() -> None:
    """Verify BotPrList.from_pull_requests projects inbound PullRequest models to compact summaries."""
    prs = [
        PullRequest.model_validate(
            {
                "number": 7,
                "title": "Bump pytest from 9.1.0 to 9.2.0",
                "user": {"login": "dependabot[bot]"},
                "created_at": "2026-06-08T00:00:00Z",
                "base": {"ref": "develop"},
                "head": {"ref": "dependabot/pip/pytest-9.2.0"},
            },
        ),
    ]

    result = BotPrList.from_pull_requests(prs)

    assert result.count == 1
    assert result.bot_prs == [
        BotPrSummary(
            number=7,
            title="Bump pytest from 9.1.0 to 9.2.0",
            author="dependabot[bot]",
            created_at="2026-06-08T00:00:00Z",
            base_ref="develop",
            head_ref="dependabot/pip/pytest-9.2.0",
        ),
    ]


# --- Hardening contracts: nullable strings, defaults, literals, immutability, serialization ---


@pytest.mark.parametrize(
    ("model_cls", "payload", "field_name"),
    [
        (WorkflowRun, {"id": 1, "name": None}, "name"),
        (WorkflowJob, {"id": 1, "name": None}, "name"),
        (WorkflowStep, {"number": 1, "name": None}, "name"),
        (CheckRun, {"id": 1, "name": None}, "name"),
        (GitCommitAuthor, {"name": None, "date": "2026-01-01T00:00:00Z"}, "name"),
        (GitCommitAuthor, {"name": "bot", "date": None}, "date"),
    ],
)
def test_nullable_inbound_string_fields_normalize_to_empty(
    model_cls: type[BaseModel],
    payload: dict[str, object],
    field_name: str,
) -> None:
    """Verify nullable GitHub string fields normalize explicit JSON null to empty string."""
    parsed = model_cls.model_validate(payload)
    assert getattr(parsed, field_name) == ""


@pytest.mark.parametrize(
    ("raw_branch", "expected"),
    [
        (None, "main"),
        ("", "main"),
        ("   ", "main"),
        ("develop", "develop"),
    ],
)
def test_repository_payload_default_branch_preserves_main_on_null_or_blank(
    raw_branch: str | None,
    expected: str,
) -> None:
    """Verify RepositoryPayload.default_branch falls back to 'main' on null or blank values."""
    repo = RepositoryPayload.model_validate({"name": "r", "default_branch": raw_branch})
    assert repo.default_branch == expected


@pytest.mark.parametrize(
    ("model_cls", "kwargs", "bad_field", "bad_value"),
    [
        (
            PrStatus,
            {
                "pr_number": 1,
                "title": "t",
                "head_sha": "abc",
                "head_ref": "h",
                "base_ref": "main",
                "mergeable": True,
                "mergeable_state": "clean",
                "ci_status": "GREEN",
                "merge_status": "CLEAN",
                "checks": [],
            },
            "ci_status",
            "INVALID",
        ),
        (
            PrStatus,
            {
                "pr_number": 1,
                "title": "t",
                "head_sha": "abc",
                "head_ref": "h",
                "base_ref": "main",
                "mergeable": True,
                "mergeable_state": "clean",
                "ci_status": "GREEN",
                "merge_status": "CLEAN",
                "checks": [],
            },
            "merge_status",
            "INVALID",
        ),
        (BranchCiStatus, {"branch": "main", "ci_status": "GREEN", "checks": []}, "ci_status", "UNKNOWN"),
        (
            PlannedPr,
            {
                "number": 1,
                "title": "t",
                "author": "bot",
                "head_sha": "abc",
                "base_ref": "main",
                "ci_status": "GREEN",
                "merge_status": "CLEAN",
                "action": "merge",
            },
            "ci_status",
            "BLUE",
        ),
        (
            PlannedPr,
            {
                "number": 1,
                "title": "t",
                "author": "bot",
                "head_sha": "abc",
                "base_ref": "main",
                "ci_status": "GREEN",
                "merge_status": "CLEAN",
                "action": "merge",
            },
            "merge_status",
            "DIRTY",
        ),
    ],
)
def test_status_models_reject_invalid_ci_and_merge_literals(
    model_cls: type[BaseModel],
    kwargs: dict[str, object],
    bad_field: str,
    bad_value: str,
) -> None:
    """Verify CiStatus and MergeStatus Literal constraints reject unknown status strings."""
    invalid = {**kwargs, bad_field: bad_value}
    with pytest.raises(ValidationError):
        model_cls.model_validate(invalid)


def test_ci_and_merge_status_aliases_are_exported() -> None:
    """Verify CiStatus and MergeStatus Literal aliases are defined on schemas."""
    assert get_args(CiStatus) == ("GREEN", "RED", "PENDING", "NONE")
    assert get_args(MergeStatus) == ("CLEAN", "CONFLICT", "BEHIND", "BLOCKED", "UNKNOWN")


_PURE_OUTBOUND_MODELS = (
    CheckSummary,
    BotPrSummary,
    BotPrList,
    PlannedPr,
    RepoPlan,
    PlanReport,
    DiffSection,
    BranchDiffPreview,
    UncommittedDiffPreview,
    WorkspaceDiffPreview,
    OpenPrSummary,
    BranchCiStatus,
    PrStatus,
    ChangedFile,
    PatchedFile,
    CommitSummary,
    CommitDetails,
)


def test_inbound_models_are_frozen_and_ignore_extras() -> None:
    """Verify every _Inbound schema subclass enforces frozen=True and extra='ignore'."""
    inbound_cls = schemas._Inbound
    subclasses = inbound_cls.__subclasses__()
    assert subclasses
    for cls in subclasses:
        assert cls.model_config.get("frozen") is True, f"{cls.__name__} must be frozen"
        assert cls.model_config.get("extra") == "ignore", f"{cls.__name__} must ignore extras"

    repo = RepositoryPayload.model_validate({"name": "demo", "private": True})
    assert repo.visibility == "private"
    with pytest.raises(ValidationError):
        setattr(repo, "visibility", "public")  # noqa: B010


@pytest.mark.parametrize("model_cls", _PURE_OUTBOUND_MODELS)
def test_pure_outbound_models_are_frozen_and_forbid_extras(model_cls: type[BaseModel]) -> None:
    """Verify pure outbound schemas enforce frozen=True and extra='forbid'."""
    assert model_cls.model_config.get("frozen") is True, f"{model_cls.__name__} must be frozen"
    assert model_cls.model_config.get("extra") == "forbid", f"{model_cls.__name__} must forbid extras"


def test_outbound_models_reject_extras_and_mutation_at_runtime() -> None:
    """Verify _Outbound rejects unexpected keys and prevents mutation at runtime."""
    with pytest.raises(ValidationError):
        CheckSummary.model_validate({"name": "lint", "unexpected": True})

    summary = CheckSummary(name="lint", status="completed", conclusion="success")
    with pytest.raises(ValidationError):
        setattr(summary, "name", "other")  # noqa: B010


def test_file_contents_keeps_extra_ignore_and_frozen_contract() -> None:
    """Verify FileContents ignores extra GitHub payload keys and rejects mutation."""
    parsed = FileContents.model_validate({"name": "a.py", "path": "a.py", "sha": "deadbeef", "type": "file"})
    assert parsed.name == "a.py"
    assert "sha" not in parsed.model_dump()
    with pytest.raises(ValidationError):
        setattr(parsed, "name", "b.py")  # noqa: B010


def test_json_payload_list_serializes_models_and_non_json_native_fields() -> None:
    """Verify json_payload_list uses Pydantic JSON serialization without losing subclass or datetime fields."""

    class _TimestampedItem(BaseModel):
        name: str
        created_at: datetime

    assert json.loads(json_payload_list([])) == []

    models: list[BaseModel] = [
        CheckSummary(name="lint", status="completed", conclusion="success"),
        _TimestampedItem(name="ts", created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),
    ]
    parsed = json.loads(json_payload_list(models))
    assert parsed == [
        {"name": "lint", "status": "completed", "conclusion": "success"},
        {"name": "ts", "created_at": "2026-01-02T03:04:05Z"},
    ]

"""Unit tests for read-only ``--plan`` mode."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from dependency_director.config import DEFAULT_BOTS
from dependency_director.github_client import GitHubClient, GitHubNotFoundError
from dependency_director.plan import classify_planned_action, format_planned_pr_line, plan_repo, run_plan
from dependency_director.render import THEME
from dependency_director.schemas import (
    CiStatus,
    MergeStatus,
    PlannedAction,
    PlannedPr,
    PlanReport,
    PrStatus,
    PullRequest,
    RepositoryPayload,
    RepoVisibility,
)

from .conftest import make_settings


def _make_status(
    number: int,
    *,
    ci_status: CiStatus = "GREEN",
    merge_status: MergeStatus = "CLEAN",
    head_sha: str | None = None,
    base_ref: str = "main",
) -> PrStatus:
    return PrStatus(
        pr_number=number,
        title=f"bump pkg-{number}",
        head_sha=f"sha-{number}" if head_sha is None else head_sha,
        head_ref=f"dependabot/pkg-{number}",
        base_ref=base_ref,
        mergeable=merge_status != "CONFLICT",
        mergeable_state="clean" if merge_status == "CLEAN" else merge_status.lower(),
        ci_status=ci_status,
        merge_status=merge_status,
        checks=[],
    )


def _make_pr(number: int, author: str = "dependabot[bot]") -> PullRequest:
    return PullRequest.model_validate(
        {
            "number": number,
            "title": f"bump pkg-{number}",
            "user": {"login": author},
            "created_at": f"2026-06-0{number}T00:00:00Z",
            "base": {"ref": "main"},
            "head": {"ref": f"dependabot/pkg-{number}", "sha": f"sha-{number}"},
        },
    )


def _recording_console(width: int = 80) -> Console:
    """Create a deterministic, uncolored recording Console configured with THEME."""
    return Console(width=width, record=True, no_color=True, highlight=False, theme=THEME)


def _make_mock_client() -> MagicMock:
    client = MagicMock(spec=GitHubClient)
    client.close = AsyncMock()
    client.check_repo_accessible = AsyncMock(
        return_value=RepositoryPayload.model_validate({"name": "repo", "visibility": "public"}),
    )
    client.get_repositories = AsyncMock(return_value=[])
    client.list_open_prs = AsyncMock(return_value=[])
    return client


@pytest.mark.parametrize(
    ("ci_status", "merge_status", "verify_all", "expected"),
    [
        ("GREEN", "CLEAN", False, "merge"),
        ("NONE", "CLEAN", False, "merge"),
        ("GREEN", "CLEAN", True, "verify"),
        ("NONE", "CLEAN", True, "verify"),
        ("RED", "CLEAN", False, "fix"),
        ("RED", "CONFLICT", False, "rebase"),
        ("RED", "CONFLICT", True, "rebase"),
        ("RED", "BEHIND", True, "fix"),
        ("RED", "BLOCKED", False, "fix"),
        ("GREEN", "CONFLICT", False, "rebase"),
        ("GREEN", "BEHIND", False, "rebase"),
        ("NONE", "BEHIND", False, "rebase"),
        ("PENDING", "CONFLICT", False, "rebase"),
        ("PENDING", "BEHIND", False, "wait"),
        ("PENDING", "BLOCKED", False, "wait"),
        ("PENDING", "CLEAN", False, "wait"),
        ("GREEN", "BLOCKED", False, "blocked"),
        ("GREEN", "UNKNOWN", False, "blocked"),
    ],
)
def test_classify_planned_action(
    ci_status: CiStatus,
    merge_status: MergeStatus,
    *,
    verify_all: bool,
    expected: PlannedAction,
) -> None:
    """Classify every (ci_status, merge_status, verify_all) combination consistently."""
    assert classify_planned_action(ci_status, merge_status, verify_all=verify_all) == expected


@pytest.mark.parametrize(
    ("merge_status", "label_prefix", "expected"),
    [
        ("CLEAN", "", "  • #1 bump foo — GREEN → merge"),
        ("CONFLICT", "", "  • #1 bump foo — GREEN (conflict) → rebase"),
        ("BEHIND", "[repo] ", "  [repo] • #1 bump foo — GREEN (behind) → rebase"),
    ],
)
def test_format_planned_pr_line(merge_status: MergeStatus, label_prefix: str, expected: str) -> None:
    """Format planned PR lines compactly with merge state shown only when non-CLEAN."""
    action = classify_planned_action("GREEN", merge_status)
    item = PlannedPr(
        number=1,
        title="bump foo",
        author="dependabot[bot]",
        head_sha="sha-1",
        base_ref="main",
        ci_status="GREEN",
        merge_status=merge_status,
        action=action,
    )
    assert format_planned_pr_line(item, label_prefix=label_prefix) == expected


@pytest.mark.asyncio
async def test_plan_repo_no_bot_prs_quiet_vs_verbose(capsys: pytest.CaptureFixture[str]) -> None:
    """Filter out human PRs and honor quiet_no_prs."""
    client = _make_mock_client()
    client.list_open_prs = AsyncMock(return_value=[_make_pr(1, author="human-dev")])

    quiet = await plan_repo("owner/repo", client, DEFAULT_BOTS, quiet_no_prs=True)
    assert quiet.status == "no_prs"
    assert quiet.prs == []
    assert quiet.duration_seconds is not None and quiet.duration_seconds >= 0.0
    assert capsys.readouterr().out == ""

    verbose = await plan_repo("owner/repo", client, DEFAULT_BOTS, quiet_no_prs=False)
    assert verbose.status == "no_prs"
    assert "No open dependency update PRs were found for owner/repo." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_plan_repo_classifies_mixed_prs(capsys: pytest.CaptureFixture[str]) -> None:
    """Classify mixed GREEN/RED/CONFLICT/PENDING/BLOCKED bot PRs with 0 LLM tokens."""
    client = _make_mock_client()
    prs = [_make_pr(i) for i in range(1, 6)] + [_make_pr(99, author="human")]
    client.list_open_prs = AsyncMock(return_value=prs)
    recording_console = _recording_console(100)

    mock_check = AsyncMock(
        return_value=[
            _make_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _make_status(2, ci_status="RED", merge_status="CLEAN"),
            _make_status(3, ci_status="GREEN", merge_status="CONFLICT"),
            _make_status(4, ci_status="PENDING", merge_status="CLEAN"),
            _make_status(5, ci_status="GREEN", merge_status="BLOCKED"),
        ],
    )
    with patch("dependency_director.plan.check_prs_ci", mock_check):
        repo_plan = await plan_repo(
            "owner/repo",
            client,
            DEFAULT_BOTS,
            progress_prefix="[1/2]",
            repo_label="repo",
            console=recording_console,
        )

    assert repo_plan.status == "planned"
    assert repo_plan.duration_seconds is not None and repo_plan.duration_seconds >= 0.0
    assert [p.number for p in repo_plan.prs] == [1, 2, 3, 4, 5]
    assert [p.action for p in repo_plan.prs] == ["merge", "fix", "rebase", "wait", "blocked"]
    assert "plan · 0 LLM tokens" in recording_console.export_text()
    stdout = capsys.readouterr().out
    assert "  [repo] • #1 bump pkg-1 — GREEN → merge" in stdout
    assert "  [repo] • #2 bump pkg-2 — RED → fix" in stdout
    assert "  [repo] • #3 bump pkg-3 — GREEN (conflict) → rebase" in stdout


@pytest.mark.asyncio
async def test_plan_repo_uses_head_sha_and_base_ref_from_pr_status() -> None:
    """Prefer fresh head_sha/base_ref from PrStatus JSON over the earlier list_open_prs snapshot."""
    client = _make_mock_client()
    client.list_open_prs = AsyncMock(return_value=[_make_pr(10)])
    fresh_status = _make_status(10, head_sha="fresh-sha-10", base_ref="release/v2")
    recording_console = _recording_console(100)

    with patch(
        "dependency_director.plan.check_prs_ci",
        AsyncMock(return_value=[fresh_status]),
    ):
        repo_plan = await plan_repo("owner/repo", client, DEFAULT_BOTS, console=recording_console)

    assert repo_plan.prs[0].head_sha == "fresh-sha-10"
    assert repo_plan.prs[0].base_ref == "release/v2"


@pytest.mark.asyncio
async def test_plan_repo_falls_back_to_pr_head_sha_and_base_ref_when_status_blank() -> None:
    """Fall back to list_open_prs head_sha/base_ref when PrStatus carries empty strings."""
    client = _make_mock_client()
    client.list_open_prs = AsyncMock(return_value=[_make_pr(10)])
    blank_status = _make_status(10, head_sha="", base_ref="")
    recording_console = Console(width=100, record=True, no_color=True, highlight=False)

    with patch("dependency_director.plan.check_prs_ci", AsyncMock(return_value=[blank_status])):
        repo_plan = await plan_repo("owner/repo", client, DEFAULT_BOTS, console=recording_console)

    assert repo_plan.prs[0].head_sha == "sha-10"
    assert repo_plan.prs[0].base_ref == "main"


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["private", "internal"])
async def test_run_plan_missing_token_fails_fast_for_non_public(visibility: RepoVisibility) -> None:
    """Filtering for private or internal repos without GITHUB_TOKEN exits with code 1."""
    settings = make_settings(gemini_api_key="", github_token="", visibility=visibility)
    with pytest.raises(SystemExit) as exc_info:
        await run_plan("owner", concurrency=1, settings=settings)
    assert exc_info.value.code == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["all", "public"])
async def test_run_plan_missing_token_warns_and_continues_for_public_or_all(
    visibility: RepoVisibility,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing GITHUB_TOKEN with all/public visibility warns and continues."""
    client = _make_mock_client()
    client.get_repositories = AsyncMock(return_value=[])
    settings = make_settings(gemini_api_key="", github_token="", visibility=visibility)
    with patch("dependency_director.plan.GitHubClient", return_value=client):
        report = await run_plan("owner", concurrency=1, settings=settings)

    assert report.repos == []
    assert "GITHUB_TOKEN is not set" in capsys.readouterr().err
    client.get_repositories.assert_awaited_once_with("owner", visibility=visibility)
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_plan_skips_vertex_validation() -> None:
    """--plan succeeds when vertex=True with unset project, location, and API key."""
    client = _make_mock_client()
    client.get_repositories = AsyncMock(return_value=[])
    settings = make_settings(
        gemini_api_key="",
        vertex=True,
        google_cloud_project="",
        google_cloud_location="",
    )
    with patch("dependency_director.plan.GitHubClient", return_value=client):
        report = await run_plan("owner", concurrency=1, settings=settings)

    assert report.target == "owner"
    assert report.repos == []
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_plan_single_repo_skips_mismatch_and_runs_match(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-repo --plan works without GEMINI_API_KEY/srt and enforces visibility guard."""
    client = _make_mock_client()
    client.check_repo_accessible = AsyncMock(
        return_value=RepositoryPayload.model_validate({"name": "repo", "visibility": "private"}),
    )
    client.list_open_prs = AsyncMock(return_value=[_make_pr(42)])
    recording_console = _recording_console(80)

    with (
        patch("dependency_director.plan.GitHubClient", return_value=client),
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("dependency_director.plan.check_prs_ci", AsyncMock(return_value=[_make_status(42)])),
    ):
        mismatch_report = await run_plan(
            "owner",
            concurrency=1,
            repo="owner/repo",
            visibility="public",
            settings=make_settings(gemini_api_key=""),
            console=recording_console,
        )
        assert mismatch_report.repos == []
        assert "Skipping owner/repo — visibility is 'private' (filter: 'public')" in capsys.readouterr().out

        match_report = await run_plan(
            "owner",
            concurrency=1,
            repo="owner/repo",
            visibility="private",
            settings=make_settings(gemini_api_key=""),
            console=recording_console,
        )

    assert len(match_report.repos) == 1
    assert match_report.target == "owner/repo"
    assert match_report.repos[0].prs[0].action == "merge"
    assert client.close.await_count == 2
    assert "Plan Summary — owner/repo (private)" in recording_console.export_text()
    # PlanReport round-trips cleanly through Pydantic JSON serialization.
    assert PlanReport.model_validate_json(match_report.model_dump_json()) == match_report


@pytest.mark.asyncio
async def test_run_plan_single_repo_handles_plan_repo_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-repo errors during plan_repo record a failed RepoPlan and render a yellow summary."""
    client = _make_mock_client()
    client.list_open_prs = AsyncMock(side_effect=RuntimeError("rate limited"))
    recording_console = _recording_console(80)

    with patch("dependency_director.plan.GitHubClient", return_value=client):
        report = await run_plan(
            "owner",
            concurrency=1,
            repo="owner/repo",
            settings=make_settings(gemini_api_key=""),
            console=recording_console,
        )

    assert report.target == "owner/repo"
    assert len(report.repos) == 1
    assert report.repos[0].status == "failed"
    assert report.repos[0].error == "RuntimeError: rate limited"
    assert report.repos[0].duration_seconds is not None and report.repos[0].duration_seconds >= 0.0
    assert report.duration_seconds is not None and report.duration_seconds >= 0.0
    assert "❌ Failed planning repository: owner/repo: RuntimeError: rate limited" in capsys.readouterr().out
    rendered = recording_console.export_text()
    assert "Plan Summary — owner/repo" in rendered
    assert "1 scanned, 0 with PRs, 0 idle, 1 failed" in rendered
    assert "Duration" in rendered
    assert "Failed" in rendered
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_plan_single_repo_inaccessible_exits() -> None:
    """Inaccessible single-repo target exits with code 1 and closes the client."""
    client = _make_mock_client()
    client.check_repo_accessible = AsyncMock(side_effect=GitHubNotFoundError("404"))
    with (
        patch("dependency_director.plan.GitHubClient", return_value=client),
        pytest.raises(SystemExit) as exc_info,
    ):
        await run_plan("owner", concurrency=1, repo="owner/missing", settings=make_settings(gemini_api_key=""))
    assert exc_info.value.code == 1
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_plan_owner_scan_isolates_errors_and_honors_override(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Owner scan reuses one GitHubClient, isolates per-repo failures, and overrides settings.visibility."""
    client = _make_mock_client()
    client.get_repositories = AsyncMock(return_value=["org/ok", "org/idle", "org/boom"])

    async def list_prs_side_effect(_owner: str, repo_name: str) -> list[PullRequest]:
        if repo_name == "ok":
            return [_make_pr(7)]
        if repo_name == "idle":
            return []
        msg = "boom"
        raise RuntimeError(msg)

    client.list_open_prs = AsyncMock(side_effect=list_prs_side_effect)
    recording_console = _recording_console(80)

    with (
        patch("dependency_director.plan.GitHubClient", return_value=client),
        patch("dependency_director.plan.check_prs_ci", AsyncMock(return_value=[_make_status(7, ci_status="RED")])),
    ):
        report = await run_plan(
            "org",
            concurrency=2,
            visibility="private",
            settings=make_settings(gemini_api_key="", visibility="public"),
            console=recording_console,
        )

    client.get_repositories.assert_awaited_once_with("org", visibility="private")
    client.close.assert_awaited_once()
    assert [r.status for r in report.repos] == ["planned", "no_prs", "failed"]
    assert all(r.duration_seconds is not None and r.duration_seconds >= 0.0 for r in report.repos)
    assert report.duration_seconds is not None and report.duration_seconds >= 0.0
    stdout = capsys.readouterr().out
    assert "Fetching private repositories for owner 'org'" in stdout
    assert "⏭ [2/3] org/idle — no open bot PRs" in stdout
    assert "❌ [3/3] Failed planning repository: org/boom: RuntimeError: boom" in stdout
    rendered = recording_console.export_text()
    assert "Plan Summary — org (private)" in rendered
    assert "3 scanned, 1 with PRs, 1 idle, 1 failed" in rendered
    assert "1 fix" in rendered
    assert "Duration" in rendered


@pytest.mark.asyncio
async def test_run_plan_owner_scan_no_repos_and_fetch_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Handle empty repository lists cleanly and exit 1 on fetch failure."""
    client = _make_mock_client()
    client.get_repositories = AsyncMock(return_value=[])
    with patch("dependency_director.plan.GitHubClient", return_value=client):
        report = await run_plan("org", concurrency=1, settings=make_settings(gemini_api_key=""))
    assert report.repos == []
    assert "No active repositories found for owner 'org'" in capsys.readouterr().out

    client.get_repositories = AsyncMock(side_effect=RuntimeError("API down"))
    capsys.readouterr()
    with (
        patch("dependency_director.plan.GitHubClient", return_value=client),
        pytest.raises(SystemExit) as exc_info,
    ):
        await run_plan("org", concurrency=1, settings=make_settings(gemini_api_key=""))
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Failed to fetch repositories for owner 'org'" in captured.err
    assert "API down" in captured.err
    assert "Failed to fetch repositories" not in captured.out
    assert client.close.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_concurrency", [0, -1])
async def test_run_plan_rejects_non_positive_concurrency(bad_concurrency: int) -> None:
    """run_plan fails fast before opening a GitHubClient when concurrency < 1."""
    with (
        patch("dependency_director.plan.GitHubClient") as mock_client_cls,
        pytest.raises(ValueError, match="concurrency must be at least 1"),
    ):
        await run_plan("owner", concurrency=bad_concurrency, settings=make_settings(gemini_api_key=""))
    mock_client_cls.assert_not_called()


@pytest.mark.asyncio
async def test_plan_repo_resets_current_repo_context() -> None:
    """current_repo ContextVar is restored after plan_repo finishes."""
    from dependency_director.logging_config import current_repo

    client = _make_mock_client()
    client.list_open_prs = AsyncMock(return_value=[])
    assert current_repo.get() == ""
    await plan_repo("owner/repo", client, DEFAULT_BOTS, quiet_no_prs=True)
    assert current_repo.get() == ""


@pytest.mark.asyncio
async def test_run_plan_failed_worker_duration_excludes_semaphore_wait() -> None:
    """A queued repo that fails after acquiring the semaphore must not include wait time."""
    import asyncio

    clock = [10.0]
    entered_first = asyncio.Event()
    release_first = asyncio.Event()
    client = _make_mock_client()
    client.get_repositories = AsyncMock(return_value=["org/r1", "org/r2"])

    async def fake_plan_repo(repo: str, *_args: object, **_kwargs: object) -> object:
        from dependency_director.schemas import RepoPlan

        if repo.endswith("/r1"):
            entered_first.set()
            await release_first.wait()
            return RepoPlan(repo=repo, status="no_prs", duration_seconds=50.0)
        clock[0] += 0.25
        msg = "boom"
        raise RuntimeError(msg)

    async def advance_clock_once_blocked() -> None:
        await entered_first.wait()
        clock[0] = 60.0
        release_first.set()

    with (
        patch("dependency_director.plan.GitHubClient", return_value=client),
        patch("dependency_director.plan.plan_repo", side_effect=fake_plan_repo),
        patch("dependency_director.plan.time.perf_counter", side_effect=lambda: clock[0]),
    ):
        report, _ = await asyncio.gather(
            run_plan(
                "org",
                concurrency=1,
                settings=make_settings(gemini_api_key=""),
                console=Console(quiet=True, theme=THEME),
            ),
            advance_clock_once_blocked(),
        )

    failed = next(r for r in report.repos if r.repo == "org/r2")
    assert failed.status == "failed"
    assert failed.duration_seconds == pytest.approx(0.25)

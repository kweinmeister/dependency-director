"""Unit tests for the deterministic pure-green PR fast path."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from rich.console import Console

from dependency_director.config import DEFAULT_BOTS
from dependency_director.fast_path import try_merge_green_prs_fast_path
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from dependency_director.render import THEME
from dependency_director.render import console as default_render_console
from dependency_director.schemas import CiStatus, MergeStatus, PrStatus, PullRequest, json_payload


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


def _pr_status(
    pr_number: int,
    *,
    ci_status: CiStatus = "GREEN",
    merge_status: MergeStatus = "CLEAN",
) -> PrStatus:
    return PrStatus(
        pr_number=pr_number,
        title=f"bump pkg-{pr_number}",
        head_sha=f"sha-{pr_number}",
        head_ref=f"dependabot/pkg-{pr_number}",
        base_ref="main",
        mergeable=merge_status != "CONFLICT",
        mergeable_state="clean" if merge_status == "CLEAN" else merge_status.lower(),
        ci_status=ci_status,
        merge_status=merge_status,
        checks=[],
    )


def _pr_status_json(
    pr_number: int,
    *,
    ci_status: CiStatus = "GREEN",
    merge_status: MergeStatus = "CLEAN",
) -> str:
    return json_payload(_pr_status(pr_number, ci_status=ci_status, merge_status=merge_status))


def _make_mock_client() -> MagicMock:
    client = MagicMock(spec=GitHubClient)
    client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    client.merge_pr = AsyncMock(return_value={"message": "Pull Request successfully merged"})
    client.list_pr_commits = AsyncMock(
        return_value=[
            {
                "sha": "bot-sha",
                "author": {"login": "dependabot[bot]"},
                "commit": {"author": {"date": "2026-06-02T00:00:00Z"}, "committer": {"date": "2026-06-02T00:00:00Z"}},
            },
        ],
    )
    client.list_issue_comments = AsyncMock(return_value=[])
    client.comment_on_pr = AsyncMock(return_value={"id": 1})
    client.get_pr_details = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_fast_path_empty_prs_returns_empty() -> None:
    """Empty PR list returns immediately without calling GitHub."""
    client = _make_mock_client()
    remaining = await try_merge_green_prs_fast_path("owner", "repo", [], client, DEFAULT_BOTS, dry_run=False)
    assert remaining == []
    client.merge_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_merges_all_green_prs_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    """Pure-GREEN repo merges all PRs oldest-to-newest and returns empty list."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[_pr_status_json(2), _pr_status_json(3)],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert remaining == []
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
        ("owner", "repo", 3),
    ]
    # First PR was just checked; subsequent PRs are re-checked via wait_for_ci.
    assert [call.args for call in mock_wait_for_ci.await_args_list] == [
        ("owner", "repo", 2),
        ("owner", "repo", 3),
    ]
    stdout = capsys.readouterr().out
    assert "owner/repo" in stdout
    assert "fast path" in stdout
    assert "0 LLM tokens" in stdout
    assert "• #1 bump pkg-1 — GREEN" in stdout
    assert "• #2 bump pkg-2 — GREEN" in stdout
    assert "• #3 bump pkg-3 — GREEN" in stdout
    assert stdout.index("• #1 bump pkg-1 — GREEN") < stdout.index("→ Merging #1 (green)")
    assert "→ Merging #1 (green)" in stdout
    assert "✓ #1 merged" in stdout
    assert "✓ #3 merged" in stdout


@pytest.mark.asyncio
async def test_fast_path_uses_themed_default_console_when_console_omitted() -> None:
    """Pass dependency_director.render.console to render_repo_header when console=None."""
    prs = [_make_pr(1)]
    client = _make_mock_client()
    mock_check_ci = AsyncMock(return_value=_pr_status(1))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path.render_repo_header") as mock_header,
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=True,
            console=None,
        )

    assert remaining == []
    mock_header.assert_called_once()
    assert mock_header.call_args.args[0] is default_render_console


@pytest.mark.asyncio
async def test_fast_path_prints_progress_prefix_and_repo_label(capsys: pytest.CaptureFixture[str]) -> None:
    """Fast path renders progress prefix in header and prefixes PR lines with [repo_label]."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    mock_check_ci = AsyncMock(side_effect=[_pr_status(1), _pr_status(2)])
    mock_wait_for_ci = AsyncMock(side_effect=[_pr_status_json(2)])

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "my-repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            progress_prefix="[2/5]",
            repo_label="my-repo",
        )

    assert remaining == []
    stdout = capsys.readouterr().out
    assert "[2/5] owner/my-repo" in stdout
    assert "fast path · 0 LLM tokens" in stdout
    assert "  [my-repo] • #1 bump pkg-1 — GREEN" in stdout
    assert "  [my-repo] • #2 bump pkg-2 — GREEN" in stdout
    assert "  [my-repo] → Merging #1 (green)" in stdout
    assert "  [my-repo] ✓ #1 merged" in stdout


@pytest.mark.asyncio
async def test_fast_path_none_ci_clean_prs_do_not_stall_in_wait_for_ci() -> None:
    """PRs with ci_status='NONE' and merge_status='CLEAN' re-check via _check_ci instead of polling wait_for_ci."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="NONE", merge_status="CLEAN"),
            _pr_status(2, ci_status="NONE", merge_status="CLEAN"),
            # Re-check of PR #2 after PR #1 merges
            _pr_status(2, ci_status="NONE", merge_status="CLEAN"),
        ],
    )
    mock_wait_for_ci = AsyncMock()

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert remaining == []
    mock_wait_for_ci.assert_not_awaited()
    assert mock_check_ci.await_count == 3
    assert client.merge_pr.await_count == 2


@pytest.mark.asyncio
async def test_fast_path_dry_run_skips_wait_and_mutations(capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run simulates merges without calling wait_for_ci or mutating GitHub."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    recording_console = Console(width=120, record=True, no_color=True, highlight=False, theme=THEME)

    mock_check_ci = AsyncMock(side_effect=[_pr_status(1), _pr_status(2)])
    mock_wait_for_ci = AsyncMock()

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=True,
            console=recording_console,
        )

    assert remaining == []
    client.merge_pr.assert_not_awaited()
    mock_wait_for_ci.assert_not_awaited()
    # Fast path verifies authors from already-fetched PR payloads without extra GET /pulls calls.
    assert client.get_pr_author.await_count == 0
    assert "0 LLM tokens · dry-run" in recording_console.export_text()
    stdout = capsys.readouterr().out
    assert "→ [DRY-RUN] Would have merged PR #1 in owner/repo." in stdout
    assert "→ [DRY-RUN] Would have merged PR #2 in owner/repo." in stdout
    assert "→ [DRY-RUN] Merging" not in stdout


@pytest.mark.asyncio
async def test_fast_path_emits_clickable_links_on_rebase_and_fallback_lines() -> None:
    """Fast-path rebase and fallback lines attach OSC-8 link spans when PR html_url is valid https."""
    pr_rebase = PullRequest.model_validate(
        {
            "number": 7,
            "title": "bump pkg",
            "html_url": "https://github.com/owner/repo/pull/7",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    client = _make_mock_client()
    client.list_pr_commits = AsyncMock(return_value=[])
    client.list_issue_comments = AsyncMock(return_value=[])
    client.comment_on_pr = AsyncMock(return_value={})
    recording_console = Console(width=120, record=True, force_terminal=True, highlight=False, theme=THEME)

    with patch(
        "dependency_director.fast_path._check_ci",
        AsyncMock(return_value=_pr_status(7, ci_status="GREEN", merge_status="CONFLICT")),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            [pr_rebase],
            client,
            DEFAULT_BOTS,
            dry_run=False,
            console=recording_console,
        )

    assert remaining == []
    ansi_output = recording_console.export_text(styles=True)
    # Link should appear on bullet line, "Rebasing #7", and "skipped (rebase requested)" line.
    assert ansi_output.count("https://github.com/owner/repo/pull/7") >= 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_ci", "bad_merge"),
    [
        ("RED", "CLEAN"),
        ("PENDING", "CLEAN"),
        ("GREEN", "BLOCKED"),
        ("GREEN", "UNKNOWN"),
        ("RED", "CONFLICT"),
    ],
)
async def test_fast_path_no_fast_pathable_prs_returns_all_untouched(
    bad_ci: CiStatus,
    bad_merge: MergeStatus,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When no PR is green/clean or bot-rebaseable, return all PRs untouched without printing a fast-path header."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status=bad_ci, merge_status=bad_merge),
            _pr_status(2, ci_status=bad_ci, merge_status=bad_merge),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert remaining == prs
    client.merge_pr.assert_not_awaited()
    client.comment_on_pr.assert_not_awaited()
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_ci", "bad_merge"),
    [
        ("RED", "CLEAN"),
        ("PENDING", "CLEAN"),
        ("GREEN", "BLOCKED"),
        ("GREEN", "UNKNOWN"),
    ],
)
async def test_fast_path_mixed_green_and_other_drains_green_and_hands_off_rest(
    bad_ci: CiStatus,
    bad_merge: MergeStatus,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In mixed repos, merge GREEN PRs on the fast path and hand only non-fast-path PRs to the agent."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    outcomes: dict[int, Any] = {}

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status=bad_ci, merge_status=bad_merge),
        ],
    )
    mock_branch_ci = AsyncMock()

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            outcomes=outcomes,
            get_branch_ci_status=mock_branch_ci,
        )

    assert [pr.number for pr in remaining] == [2]
    assert outcomes == {1: "merged"}
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)
    if bad_ci == "RED":
        mock_branch_ci.assert_awaited_once_with("owner", "repo", "main")
    else:
        mock_branch_ci.assert_not_awaited()
    assert "Handing 1 remaining PR(s) to agent." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_fast_path_mixed_green_and_red_prechecks_shared_base_before_merge() -> None:
    """Pre-warm get_branch_ci_status on shared RED base_refs before merging any GREEN PR into them."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    call_order: list[str] = []

    async def fake_branch_ci(_owner: str, _repo: str, branch: str) -> str:
        call_order.append(f"branch_ci:{branch}")
        return '{"branch":"main","ci_status":"GREEN","checks":[]}'

    async def fake_merge(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        call_order.append(f"merge:{pr_number}")
        return {"message": "merged"}

    client.merge_pr = AsyncMock(side_effect=fake_merge)
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status="RED", merge_status="CLEAN"),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            get_branch_ci_status=fake_branch_ci,
        )

    assert [pr.number for pr in remaining] == [2]
    assert call_order == ["branch_ci:main", "merge:1"]


@pytest.mark.asyncio
async def test_fast_path_mixed_green_and_red_disjoint_bases_skips_base_precheck() -> None:
    """Do not pre-check base branches when GREEN and RED PRs target different base_refs."""
    pr_green = PullRequest.model_validate(
        {
            "number": 1,
            "title": "bump pkg-1",
            "user": {"login": "dependabot[bot]"},
            "created_at": "2026-06-01T00:00:00Z",
            "base": {"ref": "main"},
            "head": {"ref": "dependabot/pkg-1", "sha": "sha-1"},
        },
    )
    pr_red = PullRequest.model_validate(
        {
            "number": 2,
            "title": "bump pkg-2",
            "user": {"login": "dependabot[bot]"},
            "created_at": "2026-06-02T00:00:00Z",
            "base": {"ref": "release"},
            "head": {"ref": "dependabot/pkg-2", "sha": "sha-2"},
        },
    )
    client = _make_mock_client()
    mock_branch_ci = AsyncMock()
    red_status = _pr_status(2, ci_status="RED", merge_status="CLEAN").model_copy(update={"base_ref": "release"})
    mock_check_ci = AsyncMock(side_effect=[_pr_status(1, ci_status="GREEN", merge_status="CLEAN"), red_status])

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            [pr_green, pr_red],
            client,
            DEFAULT_BOTS,
            dry_run=False,
            get_branch_ci_status=mock_branch_ci,
        )

    assert [pr.number for pr in remaining] == [2]
    mock_branch_ci.assert_not_awaited()
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_fast_path_mixed_green_and_red_dry_run_skips_base_precheck() -> None:
    """In dry-run mode, no real merge advances base_ref, so base CI pre-check is skipped."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    mock_branch_ci = AsyncMock()
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status="RED", merge_status="CLEAN"),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=True,
            get_branch_ci_status=mock_branch_ci,
        )

    assert [pr.number for pr in remaining] == [2]
    mock_branch_ci.assert_not_awaited()
    client.merge_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mixed_precheck_transient_error_hands_all_prs_to_agent() -> None:
    """If pre-checking a shared RED base fails transiently, hand all PRs untouched to the agent."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    failing_branch_ci = AsyncMock(side_effect=httpx.ReadTimeout("timeout"))
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status="RED", merge_status="CLEAN"),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            get_branch_ci_status=failing_branch_ci,
        )

    assert remaining == prs
    client.merge_pr.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("merge_status", ["CONFLICT", "BEHIND"])
async def test_fast_path_mixed_green_and_conflict_merges_then_rebases_at_zero_tokens(
    merge_status: MergeStatus,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GREEN + initial CONFLICT/BEHIND (bot-only) merges GREEN first, then rebases with 0 LLM tokens."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    outcomes: dict[int, Any] = {}

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status="GREEN", merge_status=merge_status),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            outcomes=outcomes,
        )

    assert remaining == []
    assert outcomes == {1: "merged", 2: "rebased"}
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)
    client.comment_on_pr.assert_awaited_once_with("owner", "repo", 2, "@dependabot rebase")
    stdout = capsys.readouterr().out
    assert f"• #2 bump pkg-2 — {merge_status}" in stdout
    assert f"→ Rebasing #2 ({merge_status.lower()})" in stdout
    assert "⏭ #2 skipped (rebase requested)" in stdout


@pytest.mark.asyncio
async def test_fast_path_initial_conflict_dry_run_simulates_rebase(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dry-run simulates bot-only rebase without commenting on GitHub."""
    prs = [_make_pr(1)]
    client = _make_mock_client()
    mock_check_ci = AsyncMock(return_value=_pr_status(1, ci_status="GREEN", merge_status="CONFLICT"))

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=True,
        )

    assert remaining == []
    client.comment_on_pr.assert_not_awaited()
    assert "[DRY-RUN] Would have commented '@dependabot rebase'" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_fast_path_initial_conflict_human_commit_hands_off_to_agent() -> None:
    """An initial CONFLICT PR carrying a human commit is refused for bot rebase and handed to the agent."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    client.list_pr_commits = AsyncMock(
        return_value=[
            {
                "sha": "human-sha",
                "author": {"login": "human-dev"},
                "commit": {"author": {"date": "2026-06-02T00:00:00Z"}, "committer": {"date": "2026-06-02T00:00:00Z"}},
            },
        ],
    )
    outcomes: dict[int, Any] = {}
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status(2, ci_status="GREEN", merge_status="CONFLICT"),
        ],
    )

    with patch("dependency_director.fast_path._check_ci", mock_check_ci):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            outcomes=outcomes,
        )

    assert [pr.number for pr in remaining] == [2]
    assert outcomes == {1: "merged"}
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_conflict_rebases_and_merges_later_prs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When PR #2 becomes CONFLICT (bot-only) after PR #1 merges, request rebase and still merge PR #3."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    outcomes: dict[int, Any] = {}

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            outcomes=outcomes,
        )

    assert remaining == []
    assert outcomes == {1: "merged", 2: "rebased", 3: "merged"}
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_awaited_once_with("owner", "repo", 2, "@dependabot rebase")
    client.get_pr_details.assert_not_awaited()
    stdout = capsys.readouterr().out
    assert "→ Rebasing #2 (conflict)" in stdout
    assert "⏭ #2 skipped (rebase requested)" in stdout
    assert "✓ #3 merged" in stdout


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_behind_rebases_and_merges_later_prs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When PR #2 becomes BEHIND (bot-only) after PR #1 merges, request rebase and still merge PR #3."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="BEHIND"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert remaining == []
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_awaited_once_with("owner", "repo", 2, "@dependabot rebase")
    stdout = capsys.readouterr().out
    assert "→ Rebasing #2 (behind)" in stdout
    assert "⏭ #2 skipped (rebase requested)" in stdout


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_red_hands_pr_to_agent_and_continues() -> None:
    """When PR #2 turns RED after PR #1 merges, hand #2 to the agent while still merging #3."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="RED", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_refused_rebase_human_commit_falls_back_to_agent() -> None:
    """When a conflicting PR carries a human commit, rebase is refused and the PR falls back to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    client.list_pr_commits = AsyncMock(
        return_value=[
            {
                "sha": "human-sha",
                "author": {"login": "human-dev"},
                "commit": {"author": {"date": "2026-06-02T00:00:00Z"}, "committer": {"date": "2026-06-02T00:00:00Z"}},
            },
        ],
    )

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_already_requested_rebase_skips_without_comment(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When a rebase comment was already posted after the latest commit, skip cleanly without re-commenting."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    client.list_issue_comments = AsyncMock(
        return_value=[
            {
                "id": 10,
                "body": "@dependabot rebase",
                "created_at": "2026-06-02T01:00:00Z",
                "user": {"login": "bot-runner"},
            },
        ],
    )

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert remaining == []
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_not_awaited()
    stdout = capsys.readouterr().out
    assert "⏭ #2 skipped (rebase already requested)" in stdout


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_rebase_error_falls_back_to_agent() -> None:
    """When rebase_bot_pr raises an HTTP error, fall back that PR to the agent and continue."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    request = httpx.Request("POST", "https://api.github.com/repos/owner/repo/issues/2/comments")
    response = httpx.Response(500, request=request)
    client.comment_on_pr = AsyncMock(
        side_effect=httpx.HTTPStatusError("500 Server Error", request=request, response=response),
    )

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_rebase_timeout_falls_back_to_agent() -> None:
    """When rebase_bot_pr raises httpx.TimeoutException, fall back that PR to the agent and continue."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    client.comment_on_pr = AsyncMock(side_effect=httpx.TimeoutException("timed out"))

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CONFLICT"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 3),
    ]


@pytest.mark.asyncio
async def test_fast_path_preserves_earlier_remaining_on_subsequent_timeout() -> None:
    """When #2 is appended to remaining and #3 times out in wait_for_ci, return [#2, #3, #4]."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3), _make_pr(4)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3), _pr_status(4)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="RED", merge_status="CLEAN"),
            "CI still pending for PR #3 after polling 10 times. {}",
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3, 4]
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_wait_timeout_hands_off_remaining() -> None:
    """When wait_for_ci returns a non-JSON timeout string, stop and hand remaining PRs to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(
        return_value="CI still pending for PR #2 after polling 10 times. {}",
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_405_conflict_rebases_and_merges_later_prs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When merging PR #2 hits GitHub 405 from a stale-mergeability conflict race, rebase #2 and still merge #3."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    outcomes: dict[int, Any] = {}

    request = httpx.Request("PUT", "https://api.github.com/repos/owner/repo/pulls/2/merge")
    response_405 = httpx.Response(405, request=request)
    http_405 = httpx.HTTPStatusError("405 Method Not Allowed", request=request, response=response_405)

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            raise http_405
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1),
            _pr_status(2),
            _pr_status(3),
            # Re-check after 405 reveals PR #2 is now CONFLICT.
            _pr_status(2, ci_status="GREEN", merge_status="CONFLICT"),
        ],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            outcomes=outcomes,
        )

    assert remaining == []
    assert outcomes == {1: "merged", 2: "rebased", 3: "merged"}
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_awaited_once_with("owner", "repo", 2, "@dependabot rebase")
    stdout = capsys.readouterr().out
    assert "→ Rebasing #2 (conflict)" in stdout
    assert "⏭ #2 skipped (rebase requested)" in stdout
    assert "✓ #3 merged" in stdout


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_405_non_conflict_hands_off_remaining() -> None:
    """When merging PR #2 hits GitHub 405 and re-check is not CONFLICT/BEHIND, hand [#2, #3] to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    request = httpx.Request("PUT", "https://api.github.com/repos/owner/repo/pulls/2/merge")
    response_405 = httpx.Response(405, request=request)
    http_405 = httpx.HTTPStatusError("405 Method Not Allowed", request=request, response=response_405)

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            raise http_405
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)

    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1),
            _pr_status(2),
            _pr_status(3),
            # Re-check after 405 shows BLOCKED (not rebaseable).
            _pr_status(2, ci_status="GREEN", merge_status="BLOCKED"),
        ],
    )
    mock_wait_for_ci = AsyncMock(return_value=_pr_status_json(2))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
    ]
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_405_human_commit_hands_off_only_conflicting_pr() -> None:
    """When 405 re-check shows CONFLICT on a human-edited branch, hand #2 to the agent and still merge #3."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    client.list_pr_commits = AsyncMock(
        return_value=[
            {
                "sha": "human-sha",
                "author": {"login": "human-dev"},
                "commit": {"author": {"date": "2026-06-02T00:00:00Z"}, "committer": {"date": "2026-06-02T00:00:00Z"}},
            },
        ],
    )

    request = httpx.Request("PUT", "https://api.github.com/repos/owner/repo/pulls/2/merge")
    response_405 = httpx.Response(405, request=request)
    http_405 = httpx.HTTPStatusError("405 Method Not Allowed", request=request, response=response_405)

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            raise http_405
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1),
            _pr_status(2),
            _pr_status(3),
            _pr_status(2, ci_status="GREEN", merge_status="CONFLICT"),
        ],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[
            _pr_status_json(2, ci_status="GREEN", merge_status="CLEAN"),
            _pr_status_json(3, ci_status="GREEN", merge_status="CLEAN"),
        ],
    )

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
        ("owner", "repo", 3),
    ]
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_405_recheck_error_hands_off_remaining() -> None:
    """If re-checking PR status after HTTP 405 fails transiently, hand [#2, #3] safely to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    request = httpx.Request("PUT", "https://api.github.com/repos/owner/repo/pulls/2/merge")
    response_405 = httpx.Response(405, request=request)
    http_405 = httpx.HTTPStatusError("405 Method Not Allowed", request=request, response=response_405)

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            raise http_405
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)
    mock_check_ci = AsyncMock(
        side_effect=[
            _pr_status(1),
            _pr_status(2),
            _pr_status(3),
            httpx.ReadTimeout("recheck timed out"),
        ],
    )
    mock_wait_for_ci = AsyncMock(return_value=_pr_status_json(2))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_409_conflict_hands_off_remaining() -> None:
    """When merging PR #2 raises HTTP 409 Conflict, stop fast-path and hand [#2, #3] to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    request = httpx.Request("PUT", "https://api.github.com/repos/owner/repo/pulls/2/merge")
    response_409 = httpx.Response(409, request=request)
    http_409 = httpx.HTTPStatusError("409 Conflict", request=request, response=response_409)

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            raise http_409
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_pr_status_json(2))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
    ]


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_permission_error_hands_off_remaining() -> None:
    """When merge_bot_pr raises PermissionError (e.g. author mismatch), hand remaining PRs to the agent."""
    prs = [_make_pr(1), _make_pr(2, author="human-user"), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_pr_status_json(2))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    client.merge_pr.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_not_found_error_hands_off_remaining() -> None:
    """When merging PR #2 raises GitHubNotFoundError (deleted/closed externally), hand off [#2, #3]."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    async def merge_side_effect(_owner: str, _repo: str, pr_number: int) -> dict[str, Any]:
        if pr_number == 2:
            msg = "PR #2 not found"
            raise GitHubNotFoundError(msg)
        return {"message": "Pull Request successfully merged"}

    client.merge_pr = AsyncMock(side_effect=merge_side_effect)

    mock_check_ci = AsyncMock(
        side_effect=[_pr_status(1), _pr_status(2), _pr_status(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_pr_status_json(2))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        patch("dependency_director.fast_path._make_wait_for_ci", return_value=mock_wait_for_ci),
    ):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )

    assert [pr.number for pr in remaining] == [2, 3]
    assert [call.args for call in client.merge_pr.await_args_list] == [
        ("owner", "repo", 1),
        ("owner", "repo", 2),
    ]


@pytest.mark.asyncio
async def test_fast_path_auth_error_propagates() -> None:
    """GitHubAuthenticationError during merge must propagate rather than handing off."""
    prs = [_make_pr(1)]
    client = _make_mock_client()
    client.merge_pr = AsyncMock(side_effect=GitHubAuthenticationError("bad token"))

    mock_check_ci = AsyncMock(return_value=_pr_status(1))

    with (
        patch("dependency_director.fast_path._check_ci", mock_check_ci),
        pytest.raises(GitHubAuthenticationError, match="bad token"),
    ):
        await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
        )


@pytest.mark.asyncio
async def test_fast_path_merge_request_error_uses_format_error_and_hands_off() -> None:
    """Empty-message httpx.ReadTimeout during merge hands off to agent with class name."""
    prs = [_make_pr(1)]
    client = _make_mock_client()
    client.merge_pr = AsyncMock(side_effect=httpx.ReadTimeout(""))
    buf_console = Console(width=120, record=True, no_color=True, highlight=False, theme=THEME)

    with patch("dependency_director.fast_path._check_ci", AsyncMock(return_value=_pr_status(1))):
        remaining = await try_merge_green_prs_fast_path(
            "owner",
            "repo",
            prs,
            client,
            DEFAULT_BOTS,
            dry_run=False,
            console=buf_console,
        )

    assert remaining == prs
    assert "merge failed (ReadTimeout)" in buf_console.export_text()


@pytest.mark.asyncio
async def test_check_prs_ci_isolates_single_pr_failure_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failure on one PR returns PrStatus(NONE, UNKNOWN) without aborting sibling PR checks."""
    import logging

    from dependency_director.fast_path import check_prs_ci

    client = _make_mock_client()

    async def _side_effect(_client: Any, _owner: str, _repo: str, pr_number: int) -> PrStatus:
        if pr_number == 2:
            raise httpx.ReadTimeout("")
        return _pr_status(pr_number)

    with (
        caplog.at_level(logging.WARNING, logger="dependency_director.fast_path"),
        patch("dependency_director.fast_path._check_ci", side_effect=_side_effect),
    ):
        statuses = await check_prs_ci(client, "owner", "repo", [1, 2, 3])

    assert statuses[0].ci_status == "GREEN"
    assert statuses[1] == PrStatus(
        pr_number=2,
        title="",
        head_sha="",
        head_ref="",
        base_ref="",
        mergeable=None,
        mergeable_state=None,
        ci_status="NONE",
        merge_status="UNKNOWN",
        checks=[],
    )
    assert statuses[2].ci_status == "GREEN"
    assert any("owner/repo#2" in rec.message and "ReadTimeout" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    ("exc_factory", "match"),
    [
        (lambda: GitHubAuthenticationError("401 Unauthorized"), "401 Unauthorized"),
        (lambda: GitHubRateLimitError("429 Rate limited", retry_after=60.0), "429 Rate limited"),
    ],
    ids=["auth-error", "rate-limit-error"],
)
@pytest.mark.asyncio
async def test_check_prs_ci_propagates_fatal_github_errors(
    exc_factory: Any,
    match: str,
) -> None:
    """GitHubAuthenticationError and GitHubRateLimitError inside check_prs_ci propagate instead of degrading."""
    from dependency_director.fast_path import check_prs_ci

    client = _make_mock_client()
    exc = exc_factory()

    async def _side_effect(_client: Any, _owner: str, _repo: str, pr_number: int) -> PrStatus:
        if pr_number == 2:
            raise exc
        return _pr_status(pr_number)

    with (
        patch("dependency_director.fast_path._check_ci", side_effect=_side_effect),
        pytest.raises(type(exc), match=match),
    ):
        await check_prs_ci(client, "owner", "repo", [1, 2, 3])

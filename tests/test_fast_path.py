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
)
from dependency_director.schemas import PrStatus, PullRequest, json_payload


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


def _status_tuple(
    pr_number: int,
    *,
    ci_status: str = "GREEN",
    merge_status: str = "CLEAN",
) -> tuple[str, str, str]:
    summary = PrStatus(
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
    return ci_status, merge_status, json_payload(summary)


def _make_mock_client() -> MagicMock:
    client = MagicMock(spec=GitHubClient)
    client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    client.merge_pr = AsyncMock(return_value={"message": "Pull Request successfully merged"})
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
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(
        side_effect=[_status_tuple(2)[2], _status_tuple(3)[2]],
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
async def test_fast_path_prints_progress_prefix_and_repo_label(capsys: pytest.CaptureFixture[str]) -> None:
    """Fast path renders progress prefix in header and prefixes PR lines with [repo_label]."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()
    mock_check_ci = AsyncMock(side_effect=[_status_tuple(1), _status_tuple(2)])
    mock_wait_for_ci = AsyncMock(side_effect=[_status_tuple(2)[2]])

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
            _status_tuple(1, ci_status="NONE", merge_status="CLEAN"),
            _status_tuple(2, ci_status="NONE", merge_status="CLEAN"),
            # Re-check of PR #2 after PR #1 merges
            _status_tuple(2, ci_status="NONE", merge_status="CLEAN"),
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
    recording_console = Console(width=120, record=True, no_color=True, highlight=False)

    mock_check_ci = AsyncMock(side_effect=[_status_tuple(1), _status_tuple(2)])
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
    assert client.get_pr_author.await_count == 2
    assert "0 LLM tokens · dry-run" in recording_console.export_text()
    stdout = capsys.readouterr().out
    assert "[DRY-RUN] Would have merged PR #1 in owner/repo." in stdout
    assert "[DRY-RUN] Would have merged PR #2 in owner/repo." in stdout


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_ci", "bad_merge"),
    [
        ("RED", "CLEAN"),
        ("PENDING", "CLEAN"),
        ("GREEN", "CONFLICT"),
        ("GREEN", "BEHIND"),
        ("GREEN", "BLOCKED"),
        ("GREEN", "UNKNOWN"),
    ],
)
async def test_fast_path_mixed_repo_returns_all_prs_untouched(bad_ci: str, bad_merge: str) -> None:
    """If ANY PR is not immediately green & clean, return all PRs untouched to the LLM agent."""
    prs = [_make_pr(1), _make_pr(2)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[
            _status_tuple(1, ci_status="GREEN", merge_status="CLEAN"),
            _status_tuple(2, ci_status=bad_ci, merge_status=bad_merge),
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


@pytest.mark.asyncio
async def test_fast_path_mid_sequence_conflict_on_wait_for_ci_hands_off_remaining() -> None:
    """When PR #2 becomes CONFLICT after PR #1 merges, stop and hand [#2, #3] to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(
        return_value=_status_tuple(2, ci_status="GREEN", merge_status="CONFLICT")[2],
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
async def test_fast_path_mid_sequence_wait_timeout_hands_off_remaining() -> None:
    """When wait_for_ci returns a non-JSON timeout string, stop and hand remaining PRs to the agent."""
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()

    mock_check_ci = AsyncMock(
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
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
async def test_fast_path_mid_sequence_405_on_merge_hands_off_remaining() -> None:
    """When merging PR #2 hits GitHub 405, stop fast-path and hand [#2, #3] to the agent."""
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
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_status_tuple(2)[2])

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
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_status_tuple(2)[2])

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
    prs = [_make_pr(1), _make_pr(2), _make_pr(3)]
    client = _make_mock_client()
    client.get_pr_author = AsyncMock(side_effect=["dependabot[bot]", "human-user"])

    mock_check_ci = AsyncMock(
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_status_tuple(2)[2])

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
        side_effect=[_status_tuple(1), _status_tuple(2), _status_tuple(3)],
    )
    mock_wait_for_ci = AsyncMock(return_value=_status_tuple(2)[2])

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

    mock_check_ci = AsyncMock(return_value=_status_tuple(1))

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

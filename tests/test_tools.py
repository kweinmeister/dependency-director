"""Tests for repository client and git command tools in dependency-director."""

import base64
import json
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import httpx as httpx_mod
import pytest

from dependency_director.config import (
    DEFAULT_BOTS,
    RATE_LIMIT_BASE_DELAY_SECONDS,
    RATE_LIMIT_MAX_ATTEMPTS,
    RATE_LIMIT_MAX_DELAY_SECONDS,
    BotConfig,
    OutputLimits,
)
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
    validate_repo_params,
)
from dependency_director.schemas import PullRequest, PullRequestReview, RepoVisibility
from dependency_director.tools import (
    AgentTools,
    ToolFn,
    WriteTools,
    _check_bot_author,
    _make_create_pr,
    _make_find_open_pr_for_branch,
    _make_wait_for_ci,
    _make_write_tools,
    create_agent_tools,
)

from .conftest import make_client_with_responses, make_client_with_status


@pytest.fixture
def tools(mock_client: MagicMock) -> WriteTools:
    """Fixture to set up write tools for status checking tests."""
    return _make_write_tools(client=mock_client, bots=DEFAULT_BOTS, dry_run=False, review_wait=0)


@pytest.fixture
def agent_tools(mock_client: MagicMock) -> AgentTools:
    """Fixture to set up the full AgentTools bundle with default settings."""
    return create_agent_tools(mock_client, DEFAULT_BOTS, dry_run=False, review_wait=0)


@pytest.fixture
def dry_run_tools(mock_client: MagicMock) -> WriteTools:
    """Fixture to set up write tools in dry-run mode."""
    return _make_write_tools(client=mock_client, bots=DEFAULT_BOTS, dry_run=True, review_wait=0)


@pytest.mark.asyncio
async def test_merge_bot_pr_success(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify bot PR merge command succeeds when all requirements are met."""
    merge = tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.merge_pr = AsyncMock(return_value={"message": "Merge successful"})
    result = await merge("owner", "repo", 42)
    assert "Successfully merged PR #42" in result
    mock_client.merge_pr.assert_called_once_with("owner", "repo", 42)


@pytest.mark.asyncio
async def test_merge_bot_pr_dry_run(mock_client: MagicMock, dry_run_tools: WriteTools) -> None:
    """Verify bot PR merge is simulated correctly in dry-run mode."""
    merge = dry_run_tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.merge_pr = AsyncMock()
    result = await merge("owner", "repo", 42)
    assert "[DRY-RUN]" in result
    mock_client.merge_pr.assert_not_called()


@pytest.mark.asyncio
async def test_merge_bot_pr_blocked(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify bot PR merge is blocked when requirements are not met."""
    merge = tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="malicious_user")
    with pytest.raises(PermissionError) as exc_info:
        await merge("owner", "repo", 42)
    assert "malicious_user" in str(exc_info.value)


@pytest.mark.asyncio
async def test_merge_bot_pr_api_error(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify bot PR merge handles GitHub API errors gracefully."""
    merge = tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(side_effect=Exception("GitHub API down"))
    with pytest.raises(Exception, match="GitHub API down"):
        await merge("owner", "repo", 42)


@pytest.mark.asyncio
async def test_merge_api_error_on_merge_call(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify PR merge handles API error during merge call."""
    merge = tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.merge_pr = AsyncMock(side_effect=Exception("Merge conflict"))
    with pytest.raises(Exception, match="Merge conflict"):
        await merge("owner", "repo", 42)
    mock_client.merge_pr.assert_called_once()


@pytest.mark.asyncio
async def test_merge_empty_author_blocked(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify PR merge is blocked if the author name is empty."""
    merge = tools.merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="")
    with pytest.raises(PermissionError):
        await merge("owner", "repo", 42)


@pytest.mark.asyncio
async def test_rebase_bot_pr_success(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify bot PR rebase command succeeds when all requirements are met."""
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.comment_on_pr = AsyncMock()
    result = await rebase("owner", "repo", 42)
    assert "Successfully requested rebase" in result
    mock_client.comment_on_pr.assert_called_once_with("owner", "repo", 42, "@dependabot rebase")


@pytest.mark.asyncio
async def test_rebase_bot_pr_dry_run(mock_client: MagicMock, dry_run_tools: WriteTools) -> None:
    """Verify bot PR rebase is simulated correctly in dry-run mode."""
    rebase = dry_run_tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.comment_on_pr = AsyncMock()
    result = await rebase("owner", "repo", 42)
    assert "[DRY-RUN]" in result
    mock_client.comment_on_pr.assert_not_called()


@pytest.mark.asyncio
async def test_rebase_bot_pr_blocked(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify bot PR rebase is blocked when requirements are not met."""
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="malicious_user")
    with pytest.raises(PermissionError):
        await rebase("owner", "repo", 42)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("commit_author_date", "commit_committer_date", "comments", "expect_comment_posted"),
    [
        (
            "2026-10-01T10:00:00Z",
            "",
            [{"body": "@dependabot rebase", "created_at": "2026-10-01T10:05:00Z"}],
            False,
        ),
        (
            "2026-10-01T12:00:00Z",
            "",
            [{"body": "@dependabot rebase", "created_at": "2026-10-01T10:05:00Z"}],
            True,
        ),
        (
            "2026-10-01T10:00:00Z",
            "2026-10-01T11:00:00Z",
            [{"body": "@dependabot rebase", "created_at": "2026-10-01T10:05:00Z"}],
            True,
        ),
        (
            "",
            "",
            [{"body": "@dependabot rebase", "created_at": "2026-10-01T10:05:00Z"}],
            True,
        ),
        (
            "2026-10-01T10:00:00Z",
            "",
            [{"body": "LGTM!", "created_at": "2026-10-01T10:05:00Z"}],
            True,
        ),
        (
            "2026-10-01T10:00:00Z",
            "",
            [{"body": "  @dependabot rebase\n", "created_at": "2026-10-01T10:05:00Z"}],
            False,
        ),
        (
            "2026-10-01T10:00:00Z",
            "",
            [{"body": "@dependabot rebase", "created_at": "2026-10-01T11:30:00+02:00"}],
            True,
        ),
    ],
    ids=[
        "skip-duplicate-after-latest-commit",
        "allow-after-newer-author-date",
        "allow-after-rebased-committer-date",
        "fail-open-on-missing-commit-dates",
        "ignore-unrelated-comment",
        "skip-whitespace-padded-duplicate",
        "allow-when-offset-comment-predates-commit",
    ],
)
async def test_rebase_bot_pr_deduplicates_pending_rebase_comments(
    mock_client: MagicMock,
    tools: WriteTools,
    commit_author_date: str,
    commit_committer_date: str,
    comments: list[dict[str, str]],
    expect_comment_posted: bool,
) -> None:
    """Verify rebase_bot_pr skips duplicate rebase comments when no newer commit has landed."""
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    commit_payload: dict[str, object] = {
        "message": "bump",
        "author": {"name": "dependabot", "date": commit_author_date},
    }
    if commit_committer_date:
        commit_payload["committer"] = {"name": "GitHub", "date": commit_committer_date}
    mock_client.list_pr_commits = AsyncMock(
        return_value=[{"sha": "abc123", "author": {"login": "dependabot[bot]"}, "commit": commit_payload}],
    )
    mock_client.list_issue_comments = AsyncMock(return_value=comments)
    mock_client.comment_on_pr = AsyncMock()

    result = await tools.rebase_bot_pr("owner", "repo", 42)

    if expect_comment_posted:
        assert "Successfully requested rebase" in result
        mock_client.comment_on_pr.assert_awaited_once_with("owner", "repo", 42, "@dependabot rebase")
    else:
        assert "already requested" in result.lower()
        mock_client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_github_client_list_issue_comments_paginates(github_token: str) -> None:
    """Verify GitHubClient.list_issue_comments hits issues/{n}/comments and collects all pages."""
    responses = [
        httpx_mod.Response(200, json=[{"body": "first", "created_at": "2026-10-01T10:00:00Z"}]),
        httpx_mod.Response(200, json=[{"body": "second", "created_at": "2026-10-01T11:00:00Z"}]),
        httpx_mod.Response(200, json=[]),
    ]
    client, transport = make_client_with_responses(responses, token=github_token)
    try:
        with patch("dependency_director.github_client._LIST_PAGE_SIZE", 1):
            comments = await client.list_issue_comments("owner", "repo", 42)
    finally:
        await client.close()

    assert [c["body"] for c in comments] == ["first", "second"]
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert all(req.url.path == "/repos/owner/repo/issues/42/comments" for req in requests)
    assert [req.url.params["page"] for req in requests] == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_github_client_pagination_stops_early_on_partial_page(github_token: str) -> None:
    """Both _list_paginated and get_repositories stop without requesting a trailing empty page."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json=[{"id": 1, "state": "APPROVED"}]),
        ],
        token=github_token,
    )
    try:
        reviews = await client.get_pr_reviews("owner", "repo", 42)
    finally:
        await client.close()

    assert len(reviews) == 1
    assert transport.handle_async_request.await_count == 1

    repo_client, repo_transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "owner"}),
            httpx_mod.Response(200, json=[{"name": "r1", "fork": False}, {"name": "r2", "fork": False}]),
        ],
        token=github_token,
    )
    try:
        repos = await repo_client.get_repositories("owner")
    finally:
        await repo_client.close()

    assert repos == ["owner/r1", "owner/r2"]
    assert repo_transport.handle_async_request.await_count == 2


@pytest.mark.asyncio
async def test_fetch_repos_page_uses_list_page_size_in_url(github_token: str) -> None:
    """_fetch_repos_page interpolates _LIST_PAGE_SIZE into per_page so request and stop threshold match."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "owner"}),
            httpx_mod.Response(200, json=[{"name": "r1", "fork": False}]),
        ],
        token=github_token,
    )
    try:
        with patch("dependency_director.github_client._LIST_PAGE_SIZE", 2):
            repos = await client.get_repositories("owner")
    finally:
        await client.close()

    assert repos == ["owner/r1"]
    repo_req = transport.handle_async_request.call_args_list[1].args[0]
    assert repo_req.url.params["per_page"] == "2"


@pytest.mark.asyncio
async def test_rebase_api_error_on_comment(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify PR rebase handles API error during commenting."""
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.comment_on_pr = AsyncMock(side_effect=Exception("Forbidden"))
    with pytest.raises(Exception, match="Forbidden"):
        await rebase("owner", "repo", 42)


@pytest.mark.asyncio
async def test_merge_renovate_success(mock_client: MagicMock) -> None:
    """Verify PR merge succeeds for Renovate bot."""
    merge = _make_write_tools(client=mock_client, bots=DEFAULT_BOTS, dry_run=False, review_wait=0).merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="renovate[bot]")
    mock_client.merge_pr = AsyncMock(return_value={"message": "OK"})
    result = await merge("owner", "repo", 42)
    assert "Successfully merged" in result


@pytest.mark.asyncio
async def test_merge_bot_pr_405_returns_actionable_message(
    mock_client: MagicMock,
) -> None:
    """Verify PR merge 405 error returns an actionable message."""
    merge = _make_write_tools(client=mock_client, bots=DEFAULT_BOTS, dry_run=False, review_wait=0).merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_response = MagicMock()
    mock_response.status_code = 405
    mock_client.merge_pr = AsyncMock(
        side_effect=httpx_mod.HTTPStatusError("405", request=MagicMock(), response=mock_response),
    )
    result = await merge("owner", "repo", 99)
    assert "405" in result
    assert "get_pr_status" in result
    assert "rebase_bot_pr" in result


@pytest.mark.asyncio
async def test_rebase_renovate_uses_correct_command(mock_client: MagicMock) -> None:
    """Verify Renovate bot rebase uses the correct CLI command."""
    rebase = _make_write_tools(client=mock_client, bots=DEFAULT_BOTS, dry_run=False, review_wait=0).rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="renovate[bot]")
    mock_client.comment_on_pr = AsyncMock()
    await rebase("owner", "repo", 42)
    mock_client.comment_on_pr.assert_called_once_with("owner", "repo", 42, "@renovatebot rebase")


@pytest.mark.asyncio
async def test_custom_bot_accepted(mock_client: MagicMock) -> None:
    """Verify custom bot configuration is accepted."""
    custom = [BotConfig(author="custom[bot]", rebase_command="@custom rebase")]
    merge = _make_write_tools(client=mock_client, bots=custom, dry_run=False, review_wait=0).merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="custom[bot]")
    mock_client.merge_pr = AsyncMock(return_value={"message": "OK"})
    result = await merge("owner", "repo", 1)
    assert "Successfully merged" in result


@pytest.mark.asyncio
async def test_custom_bot_rejects_default(mock_client: MagicMock) -> None:
    """Verify custom bot configuration rejects default bot commands."""
    custom = [BotConfig(author="custom[bot]", rebase_command="@custom rebase")]
    merge = _make_write_tools(client=mock_client, bots=custom, dry_run=False, review_wait=0).merge_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    with pytest.raises(PermissionError):
        await merge("owner", "repo", 1)


def test_check_bot_author_valid() -> None:
    """Verify check_bot_author permits a valid configured bot author."""
    bot = _check_bot_author("dependabot[bot]", DEFAULT_BOTS)
    assert bot.rebase_command == "@dependabot rebase"


def test_check_bot_author_invalid() -> None:
    """Verify check_bot_author raises PermissionError for invalid authors."""
    with pytest.raises(PermissionError):
        _check_bot_author("malicious_user", DEFAULT_BOTS)


@pytest.mark.asyncio
async def test_wait_for_reviews_disabled(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews exits immediately when disabled."""
    _ = mock_client
    wait = wait_tool(review_wait=0)
    result = await wait("owner", "repo", 42)
    assert "disabled" in result.lower()


@pytest.mark.asyncio
async def test_wait_for_reviews_finds_comments(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews stops waiting when approvals are found in comments."""
    wait = wait_tool(review_wait=5)
    mock_client.get_pr_reviews = AsyncMock(
        side_effect=[
            [],
            [
                {
                    "user": {"login": "bot"},
                    "body": "Use typing.cast",
                    "state": "COMMENTED",
                },
            ],
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "typing.cast" in result
    assert mock_client.get_pr_reviews.call_count == 2


@pytest.mark.asyncio
async def test_wait_for_reviews_polls_until_timeout(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews polls until timeout when no reviews are found."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(return_value=[])
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        result = await wait("owner", "repo", 42)
    assert "no review comments" in result.lower()
    assert mock_client.get_pr_reviews.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.asyncio
async def test_wait_for_reviews_ignores_stale(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews ignores reviews that are older than specified."""
    wait = wait_tool(review_wait=5)
    stale = [{"user": {"login": "old"}, "body": "LGTM", "state": "APPROVED"}]
    new = [
        *stale,
        {"user": {"login": "new"}, "body": "Fix types", "state": "CHANGES_REQUESTED"},
    ]
    mock_client.get_pr_reviews = AsyncMock(side_effect=[stale, stale, new])
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "new" in result
    assert "Fix types" in result


@pytest.mark.asyncio
async def test_wait_for_reviews_empty_body_not_ignored(
    mock_client: MagicMock,
    wait_tool: Callable[..., ToolFn],
) -> None:
    """Verify wait_for_reviews does not ignore empty-bodied comments."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(
        side_effect=[
            [],
            [{"id": 100, "user": {"login": "tester"}, "body": "", "state": "APPROVED"}],
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "Review comments found" in result
    assert "tester" in result
    assert "APPROVED" in result


@pytest.mark.asyncio
async def test_wait_for_reviews_handles_dismissed_reviews(
    mock_client: MagicMock,
    wait_tool: Callable[..., ToolFn],
) -> None:
    """Verify wait_for_reviews handles dismissed reviews correctly."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(
        side_effect=[
            [
                {"id": 1, "user": {"login": "u1"}, "body": "ok", "state": "COMMENTED"},
                {"id": 2, "user": {"login": "u2"}, "body": "ok", "state": "COMMENTED"},
                {"id": 3, "user": {"login": "u3"}, "body": "ok", "state": "COMMENTED"},
            ],
            [
                {"id": 1, "user": {"login": "u1"}, "body": "ok", "state": "COMMENTED"},
                {"id": 3, "user": {"login": "u3"}, "body": "ok", "state": "COMMENTED"},
                {
                    "id": 4,
                    "user": {"login": "u4"},
                    "body": "new feedback",
                    "state": "CHANGES_REQUESTED",
                },
            ],
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "Review comments found" in result
    assert "u4" in result
    assert "new feedback" in result


@pytest.mark.asyncio
async def test_wait_for_reviews_missing_user_key(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews handles comments missing user metadata."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(side_effect=[[], [{"body": "Needs fix", "state": "CHANGES_REQUESTED"}]])
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "unknown" in result
    assert "Needs fix" in result


@pytest.mark.asyncio
async def test_wait_for_reviews_tolerates_null_body_and_user(
    mock_client: MagicMock,
    wait_tool: Callable[..., ToolFn],
) -> None:
    """Verify wait_for_reviews handles explicit JSON null body and user payloads without crashing."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(
        side_effect=[
            [],
            [{"id": 99, "user": None, "body": None, "state": "APPROVED"}],
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await wait("owner", "repo", 42)
    assert "Review comments found" in result
    assert "unknown" in result
    assert "APPROVED" in result


@pytest.mark.asyncio
async def test_wait_for_reviews_negative_timeout(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews raises error for negative timeout values."""
    _ = mock_client
    wait = wait_tool(review_wait=-1)
    result = await wait("owner", "repo", 42)
    assert "disabled" in result.lower()


@pytest.mark.asyncio
async def test_wait_for_reviews_api_error(mock_client: MagicMock, wait_tool: Callable[..., ToolFn]) -> None:
    """Verify wait_for_reviews handles API errors gracefully during polling."""
    wait = wait_tool(review_wait=1)
    mock_client.get_pr_reviews = AsyncMock(side_effect=Exception("API down"))
    with (
        pytest.raises(Exception, match="API down"),
        patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock),
    ):
        await wait("owner", "repo", 42)


@pytest.mark.asyncio
async def test_github_client_get_pr_author(github_token: str) -> None:
    """Verify GitHub client retrieves PR author username correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"user": {"login": "dependabot[bot]"}}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_pr_author("o", "r", 1) == "dependabot[bot]"
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_pr_author_missing(github_token: str) -> None:
    """Verify GitHub client returns empty string if PR author info is missing."""
    mock_response = MagicMock()
    mock_response.json.return_value = {}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_pr_author("o", "r", 1) == ""
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_pr_author_user_none(github_token: str) -> None:
    """Verify GitHub client returns empty string if author user is None."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"user": None}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_pr_author("o", "r", 1) == ""
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_pr_author_login_none(github_token: str) -> None:
    """Verify GitHub client returns empty string if author login is None."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"user": {"login": None}}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_pr_author("o", "r", 1) == ""
        await c.close()


@pytest.mark.asyncio
async def test_github_client_merge_pr(github_token: str) -> None:
    """Verify GitHub client sends merge request correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"message": "Merged"}
    with patch("httpx.AsyncClient.put", new_callable=AsyncMock) as mock_put:
        mock_put.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.merge_pr("o", "r", 1)
        assert result["message"] == "Merged"
        await c.close()


@pytest.mark.asyncio
async def test_github_client_comment_on_pr(github_token: str) -> None:
    """Verify GitHub client comments on PR correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"id": 1, "body": "test"}
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.comment_on_pr("o", "r", 1, "test")
        assert result["body"] == "test"
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_pr_reviews(github_token: str) -> None:
    """Verify GitHub client retrieves PR reviews correctly."""
    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(200, json=[{"state": "APPROVED"}]),
            httpx_mod.Response(200, json=[]),
        ],
        token=github_token,
    )
    try:
        reviews = await client.get_pr_reviews("o", "r", 1)
    finally:
        await client.close()
    assert len(reviews) == 1
    assert reviews[0]["state"] == "APPROVED"


@pytest.mark.asyncio
async def test_github_client_get_pr_reviews_paginates(github_token: str) -> None:
    """Verify GitHubClient.get_pr_reviews hits pulls/{n}/reviews and collects all pages."""
    responses = [
        httpx_mod.Response(200, json=[{"id": 1, "state": "COMMENTED"}]),
        httpx_mod.Response(200, json=[{"id": 2, "state": "APPROVED"}]),
        httpx_mod.Response(200, json=[]),
    ]
    client, transport = make_client_with_responses(responses, token=github_token)
    try:
        with patch("dependency_director.github_client._LIST_PAGE_SIZE", 1):
            reviews = await client.get_pr_reviews("owner", "repo", 42)
    finally:
        await client.close()

    assert [r["id"] for r in reviews] == [1, 2]
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert all(req.url.path == "/repos/owner/repo/pulls/42/reviews" for req in requests)
    assert [req.url.params["page"] for req in requests] == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_github_client_check_repo_accessible(github_token: str) -> None:
    """Verify check_repo_accessible validates params, hits /repos/{owner}/{repo}, returns payload, and retries."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(429, headers={"Retry-After": "1"}),
            httpx_mod.Response(200, json={"name": "repo", "full_name": "owner/repo", "visibility": "internal"}),
        ],
        token=github_token,
    )
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            payload = await client.check_repo_accessible("owner", "repo")
    finally:
        await client.close()

    assert payload.name == "repo"
    assert payload.visibility == "internal"
    mock_sleep.assert_awaited_once_with(1.0)
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert len(requests) == 2
    assert all(req.url.path == "/repos/owner/repo" for req in requests)


@pytest.mark.asyncio
async def test_github_client_check_repo_accessible_invalid_params(github_token: str) -> None:
    """Verify check_repo_accessible rejects invalid owner or repo names before issuing a request."""
    client = GitHubClient(token=github_token)
    try:
        with pytest.raises(ValueError, match="Invalid owner name"):
            await client.check_repo_accessible("../bad", "repo")
        with pytest.raises(ValueError, match="Invalid repository name"):
            await client.check_repo_accessible("owner", "bad/repo")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_github_client_empty_token() -> None:
    """Verify GitHub client initializes headers correctly with an empty token."""
    c = GitHubClient(token="")
    assert "Authorization" not in c.headers
    await c.close()


@pytest.mark.asyncio
async def test_github_client_with_token(github_token: str) -> None:
    """Verify GitHub client initializes headers correctly with a valid token."""
    c = GitHubClient(token=github_token)
    assert c.headers["Authorization"] == f"Bearer {github_token}"
    await c.close()


@pytest.mark.asyncio
async def test_github_client_double_close(github_token: str) -> None:
    """Verify GitHub client can be closed multiple times safely."""
    c = GitHubClient(token=github_token)
    await c.close()
    await c.close()


@pytest.mark.asyncio
async def test_github_client_http_errors(github_token: str) -> None:
    """Verify GitHub client propagates HTTP client errors correctly."""
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.raise_for_status.side_effect = httpx_mod.HTTPStatusError(
        message="Not Found",
        request=MagicMock(),
        response=mock_response,
    )
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        with pytest.raises(httpx_mod.HTTPStatusError):
            await c.get_pr_author("o", "r", 999)
        await c.close()


@pytest.mark.asyncio
async def test_github_client_parameter_validation_denied(github_token: str) -> None:
    """Verify GitHub client rejects invalid parameters in owner/repo names."""
    c = GitHubClient(token=github_token)
    with pytest.raises(ValueError, match="Invalid owner name"):
        await c.get_pr_author("owner/../../something", "repo", 42)
    with pytest.raises(ValueError, match="Invalid repository name"):
        await c.get_pr_author("owner", "repo/../../something", 42)
    with pytest.raises(ValueError, match="Invalid owner name"):
        await c.get_pr_author("owner$", "repo", 42)
    with pytest.raises(ValueError, match="Invalid repository name"):
        await c.get_pr_author("owner", "repo$", 42)
    await c.close()


@pytest.mark.asyncio
async def test_github_client_fail_fast_401() -> None:
    """Verify GitHub client fails fast on authentication errors and references GITHUB_TOKEN."""
    c = make_client_with_status(401, "https://api.github.com/repos/owner/repo/pulls/1")
    with pytest.raises(GitHubAuthenticationError) as exc_info:
        await c.get_pr_author("owner", "repo", 1)
    msg = str(exc_info.value)
    assert "GitHub API error 401" in msg
    assert "GITHUB_TOKEN" in msg
    assert "DEPDIRECTOR_GITHUB_TOKEN" not in msg
    await c.close()


@pytest.mark.asyncio
async def test_github_client_get_file_contents_404_raises_not_found() -> None:
    """Verify get_file_contents raises FileNotFoundError on 404."""
    c = make_client_with_status(404, "https://api.github.com/repos/owner/repo/contents/path")
    with pytest.raises(GitHubNotFoundError) as exc_info:
        await c.get_file_contents("owner", "repo", "path")
    assert "GitHub API error 404" in str(exc_info.value)
    await c.close()


# --- rate-limit backoff tests ---


def _pr_payload(author: str = "dependabot[bot]") -> dict[str, object]:
    return {"number": 1, "title": "bump foo", "user": {"login": author}}


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (429, {"Retry-After": "7"}),
        (403, {"Retry-After": "7"}),
        (403, {"Retry-After": "7", "x-ratelimit-remaining": "0"}),
    ],
    ids=["too-many-requests", "secondary-limit-403", "primary-limit-403"],
)
@pytest.mark.asyncio
async def test_github_client_retries_a_rate_limited_request(
    status: int,
    headers: dict[str, str],
    github_token: str,
) -> None:
    """A rate-limited response is retried after the delay GitHub asked for."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(status, headers=headers),
            httpx_mod.Response(200, json=_pr_payload()),
        ],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        author = await client.get_pr_author("owner", "repo", 1)

    assert author == "dependabot[bot]"
    assert transport.handle_async_request.await_count == 2
    mock_sleep.assert_awaited_once_with(7.0)
    await client.close()


@pytest.mark.asyncio
async def test_github_client_backs_off_exponentially_without_retry_after(github_token: str) -> None:
    """A rate limit with no Retry-After header falls back to exponential backoff."""
    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(429),
            httpx_mod.Response(429),
            httpx_mod.Response(200, json=_pr_payload()),
        ],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        await client.get_pr_author("owner", "repo", 1)

    assert [call.args[0] for call in mock_sleep.await_args_list] == [
        RATE_LIMIT_BASE_DELAY_SECONDS,
        RATE_LIMIT_BASE_DELAY_SECONDS * 2,
    ]
    await client.close()


@pytest.mark.asyncio
async def test_github_client_bounds_rate_limit_retries(github_token: str) -> None:
    """Retries stop at the attempt cap instead of hammering a limited endpoint."""
    client, transport = make_client_with_responses(
        [httpx_mod.Response(429) for _ in range(RATE_LIMIT_MAX_ATTEMPTS)],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock), pytest.raises(GitHubRateLimitError):
        await client.get_pr_author("owner", "repo", 1)

    assert transport.handle_async_request.await_count == RATE_LIMIT_MAX_ATTEMPTS
    await client.close()


@pytest.mark.asyncio
async def test_github_client_gives_up_when_retry_after_exceeds_the_cap(github_token: str) -> None:
    """A wait longer than the ceiling is reported, not slept through."""
    client, transport = make_client_with_responses(
        [httpx_mod.Response(429, headers={"Retry-After": str(int(RATE_LIMIT_MAX_DELAY_SECONDS) + 1)})],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep, pytest.raises(GitHubRateLimitError):
        await client.get_pr_author("owner", "repo", 1)

    mock_sleep.assert_not_awaited()
    assert transport.handle_async_request.await_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_github_client_does_not_retry_a_permission_403(github_token: str) -> None:
    """A 403 with no rate-limit headers is a scope problem; retrying only stalls."""
    client, transport = make_client_with_responses(
        [httpx_mod.Response(403)],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep, pytest.raises(GitHubAuthenticationError):
        await client.get_pr_author("owner", "repo", 1)

    mock_sleep.assert_not_awaited()
    assert transport.handle_async_request.await_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_repository_listing_retries_a_rate_limited_page(github_token: str) -> None:
    """The repository listing calls the transport directly and must back off too."""
    client, transport = make_client_with_responses(
        [
            # Identity probe, then a rate-limited first page, its retry, and the
            # empty page that ends pagination.
            httpx_mod.Response(200, json={"login": "somebody-else"}),
            httpx_mod.Response(429, headers={"Retry-After": "3"}),
            httpx_mod.Response(200, json=[{"name": "repo-a"}]),
        ],
        token=github_token,
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        repos = await client.get_repositories("owner")

    assert repos == ["owner/repo-a"]
    mock_sleep.assert_awaited_once_with(3.0)
    assert transport.handle_async_request.await_count == 3
    await client.close()


@pytest.mark.parametrize(
    "error_cls",
    [httpx_mod.ReadTimeout, httpx_mod.ReadError],
    ids=["read-timeout", "read-error"],
)
@pytest.mark.asyncio
async def test_github_client_get_retries_on_read_failure_and_succeeds(
    error_cls: type[httpx_mod.TransportError],
    github_token: str,
) -> None:
    """GET requests retry transient ReadTimeout and ReadError failures with exponential backoff."""
    client, transport = make_client_with_responses(
        [
            error_cls("first read failure"),
            error_cls("second read failure"),
            httpx_mod.Response(200, json=_pr_payload()),
        ],
        token=github_token,
    )
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            author = await client.get_pr_author("owner", "repo", 1)
    finally:
        await client.close()

    assert author == "dependabot[bot]"
    assert transport.handle_async_request.await_count == 3
    assert [call.args[0] for call in mock_sleep.await_args_list] == [
        RATE_LIMIT_BASE_DELAY_SECONDS,
        RATE_LIMIT_BASE_DELAY_SECONDS * 2,
    ]


@pytest.mark.asyncio
async def test_github_client_get_retries_connect_error_until_exhausted(github_token: str) -> None:
    """GET requests retry ConnectError up to RATE_LIMIT_MAX_ATTEMPTS and then propagate it."""
    client, transport = make_client_with_responses(
        [httpx_mod.ConnectError("connection reset")],
        token=github_token,
    )
    try:
        with (
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(httpx_mod.ConnectError, match="connection reset"),
        ):
            await client.get_pr_author("owner", "repo", 1)
    finally:
        await client.close()

    assert transport.handle_async_request.await_count == RATE_LIMIT_MAX_ATTEMPTS
    assert mock_sleep.await_count == RATE_LIMIT_MAX_ATTEMPTS - 1


@pytest.mark.parametrize(
    "error",
    [
        httpx_mod.ConnectError("tls handshake failed"),
        httpx_mod.ConnectTimeout("connect timed out"),
        httpx_mod.PoolTimeout("connection pool exhausted"),
    ],
    ids=["connect-error", "connect-timeout", "pool-timeout"],
)
@pytest.mark.asyncio
async def test_github_client_post_retries_connect_failures(
    error: Exception,
    github_token: str,
) -> None:
    """POST requests retry pre-send transport failures since no request reached the server."""
    client, transport = make_client_with_responses(
        [
            error,
            httpx_mod.Response(201, json={"id": 99, "body": "hello"}),
        ],
        token=github_token,
    )
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await client.comment_on_pr("owner", "repo", 1, "hello")
    finally:
        await client.close()

    assert result["id"] == 99
    assert transport.handle_async_request.await_count == 2
    mock_sleep.assert_awaited_once_with(RATE_LIMIT_BASE_DELAY_SECONDS)


@pytest.mark.parametrize(
    "error_cls",
    [httpx_mod.ReadTimeout, httpx_mod.ReadError],
    ids=["read-timeout", "read-error"],
)
@pytest.mark.asyncio
async def test_github_client_post_does_not_retry_read_failure(
    error_cls: type[httpx_mod.TransportError],
    github_token: str,
) -> None:
    """POST requests do not retry ReadTimeout or ReadError to avoid duplicate PRs or comments."""
    client, transport = make_client_with_responses(
        [error_cls("failed while reading response")],
        token=github_token,
    )
    try:
        with (
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(error_cls, match="failed while reading response"),
        ):
            await client.comment_on_pr("owner", "repo", 1, "hello")
    finally:
        await client.close()

    assert transport.handle_async_request.await_count == 1
    mock_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_github_client_org_repositories_pagination_uses_type_sources(github_token: str) -> None:
    """Verify org repo listing probes /orgs/{owner}/repos directly with type=sources on all pages."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "not-my-org"}),
            httpx_mod.Response(200, json=[{"name": "org-repo-1", "fork": False}]),
            httpx_mod.Response(200, json=[{"name": "org-repo-2", "fork": False}]),
            httpx_mod.Response(200, json=[]),
        ],
        token=github_token,
    )
    try:
        with patch("dependency_director.github_client._LIST_PAGE_SIZE", 1):
            repos = await client.get_repositories("my-org")
    finally:
        await client.close()

    assert repos == ["my-org/org-repo-1", "my-org/org-repo-2"]
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    org_requests = [req for req in requests if req.url.path == "/orgs/my-org/repos"]
    assert len(org_requests) == 3
    assert [req.url.params["page"] for req in org_requests] == ["1", "2", "3"]
    assert all(req.url.params["type"] == "sources" for req in org_requests)


@pytest.mark.asyncio
async def test_github_client_owner_named_orgs_uses_type_owner(github_token: str) -> None:
    """Verify an owner literally named 'orgs' falls back to type=owner on /users/orgs/repos after org 404."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "someone-else"}),
            httpx_mod.Response(404, json={"message": "Not Found"}),
            httpx_mod.Response(200, json=[{"name": "repo-1", "fork": False}]),
        ],
        token=github_token,
    )
    try:
        repos = await client.get_repositories("orgs")
    finally:
        await client.close()

    assert repos == ["orgs/repo-1"]
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert [req.url.path for req in requests] == [
        "/user",
        "/orgs/orgs/repos",
        "/users/orgs/repos",
    ]
    user_requests = [req for req in requests if req.url.path == "/users/orgs/repos"]
    assert all(req.url.params["type"] == "owner" for req in user_requests)


@pytest.mark.asyncio
async def test_github_client_owner_named_users_404_does_not_recurse(github_token: str) -> None:
    """Verify an owner literally named 'users' raises 404 cleanly when both /orgs and /users 404."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "someone-else"}),
            httpx_mod.Response(404, json={"message": "Not Found"}),
            httpx_mod.Response(404, json={"message": "Not Found"}),
        ],
        token=github_token,
    )
    try:
        with pytest.raises(GitHubNotFoundError):
            await client.get_repositories("users")
    finally:
        await client.close()

    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert [req.url.path for req in requests] == [
        "/user",
        "/orgs/users/repos",
        "/users/users/repos",
    ]
    assert requests[1].url.params["type"] == "sources"
    assert requests[2].url.params["type"] == "owner"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "expected"),
    [
        ("all", ["my-org/pub", "my-org/priv", "my-org/legacy-priv", "my-org/int"]),
        ("public", ["my-org/pub"]),
        ("private", ["my-org/priv", "my-org/legacy-priv"]),
        ("internal", ["my-org/int"]),
    ],
)
async def test_github_client_get_repositories_filters_org_by_visibility(
    github_token: str,
    visibility: RepoVisibility,
    expected: list[str],
) -> None:
    """Verify org repo listing filters public, private, legacy private, and internal repos client-side."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "someone-else"}),
            httpx_mod.Response(
                200,
                json=[
                    {"name": "pub", "visibility": "public", "private": False},
                    {"name": "priv", "visibility": "private", "private": True},
                    {"name": "legacy-priv", "private": True},
                    {"name": "int", "visibility": "internal", "private": True},
                    {"name": "forked", "visibility": "public", "fork": True},
                ],
            ),
            httpx_mod.Response(200, json=[]),
        ],
        token=github_token,
    )
    try:
        repos = await client.get_repositories("my-org", visibility=visibility)
    finally:
        await client.close()

    assert repos == expected
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    org_requests = [req for req in requests if req.url.path == "/orgs/my-org/repos"]
    assert all("visibility" not in req.url.params for req in org_requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "expected"),
    [
        ("public", ["me/pub"]),
        ("private", ["me/priv"]),
        ("internal", ["me/int"]),
    ],
)
async def test_github_client_get_repositories_filters_authenticated_user_client_side(
    github_token: str,
    visibility: RepoVisibility,
    expected: list[str],
) -> None:
    """Verify /user/repos uses the single client-side filter without adding a visibility query param."""
    client, transport = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "me"}),
            httpx_mod.Response(
                200,
                json=[
                    {"name": "pub", "visibility": "public"},
                    {"name": "priv", "visibility": "private"},
                    {"name": "int", "visibility": "internal", "private": True},
                ],
            ),
            httpx_mod.Response(200, json=[]),
        ],
        token=github_token,
    )
    try:
        repos = await client.get_repositories("me", visibility=visibility)
    finally:
        await client.close()

    assert repos == expected
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    user_repo_requests = [req for req in requests if req.url.path == "/user/repos"]
    assert all("visibility" not in req.url.params for req in user_repo_requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "expected"),
    [
        ("public", ["some-user/pub"]),
        ("private", []),
    ],
)
async def test_github_client_get_repositories_filters_other_user_fallback(
    github_token: str,
    visibility: RepoVisibility,
    expected: list[str],
) -> None:
    """Verify fallback to /users/{owner}/repos still applies visibility filtering."""
    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(200, json={"login": "me"}),
            httpx_mod.Response(404, json={"message": "Not Found"}),
            httpx_mod.Response(200, json=[{"name": "pub", "visibility": "public"}]),
            httpx_mod.Response(200, json=[]),
        ],
        token=github_token,
    )
    try:
        repos = await client.get_repositories("some-user", visibility=visibility)
    finally:
        await client.close()

    assert repos == expected


# --- wait_for_ci tests (TDD) ---


@pytest.fixture
def ci_tool(mock_client: MagicMock) -> ToolFn:
    """Create a wait_for_ci tool bound to a mock client."""
    return _make_wait_for_ci(mock_client)


@pytest.mark.asyncio
async def test_wait_for_ci_returns_on_green(mock_client: MagicMock, ci_tool: ToolFn) -> None:
    """wait_for_ci returns immediately when CI is already GREEN."""
    mock_client.get_pr_details = AsyncMock(
        return_value={"head": {"sha": "abc123"}, "mergeable": True, "mergeable_state": "clean", "title": "bump foo"},
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]},
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = await ci_tool("owner", "repo", 42)
    assert "GREEN" in result
    # Should not need to poll — one call is enough
    assert mock_client.get_pr_details.call_count == 1


@pytest.mark.asyncio
async def test_wait_for_ci_returns_on_red(mock_client: MagicMock, ci_tool: ToolFn) -> None:
    """wait_for_ci returns immediately when CI has failed."""
    mock_client.get_pr_details = AsyncMock(
        return_value={"head": {"sha": "abc123"}, "mergeable": True, "mergeable_state": "clean", "title": "bump foo"},
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={"check_runs": [{"name": "ci", "status": "completed", "conclusion": "failure"}]},
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = await ci_tool("owner", "repo", 42)
    assert "RED" in result
    assert mock_client.get_pr_details.call_count == 1


@pytest.mark.asyncio
async def test_wait_for_ci_none_then_green(mock_client: MagicMock, ci_tool: ToolFn) -> None:
    """wait_for_ci polls through NONE → PENDING → GREEN."""
    pr_details = {"head": {"sha": "abc123"}, "mergeable": True, "mergeable_state": "clean", "title": "bump foo"}
    mock_client.get_pr_details = AsyncMock(return_value=pr_details)
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    # 1st call: no checks (NONE), 2nd: pending, 3rd: green
    mock_client.get_commit_check_runs = AsyncMock(
        side_effect=[
            {"check_runs": []},
            {"check_runs": [{"name": "ci", "status": "in_progress", "conclusion": None}]},
            {"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]},
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await ci_tool("owner", "repo", 42)
    assert "GREEN" in result
    assert mock_client.get_pr_details.call_count == 3


@pytest.mark.asyncio
async def test_wait_for_ci_timeout(mock_client: MagicMock, ci_tool: ToolFn) -> None:
    """wait_for_ci gives up after max retries and reports timeout."""
    pr_details = {"head": {"sha": "abc123"}, "mergeable": True, "mergeable_state": "clean", "title": "bump foo"}
    mock_client.get_pr_details = AsyncMock(return_value=pr_details)
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={"check_runs": [{"name": "ci", "status": "in_progress", "conclusion": None}]},
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = await ci_tool("owner", "repo", 42)
    assert "pending" in result.lower() or "timeout" in result.lower()
    # Should have polled max retries + 1 initial call
    assert mock_client.get_pr_details.call_count >= 10


# --- create_pr tool ---


@pytest.fixture
def create_pr(mock_client: MagicMock) -> ToolFn:
    """Fixture for the standalone-PR creation tool.

    The branch starts unclaimed, which is the ordinary case; tests about a
    branch that already carries a PR override the lookup.
    """
    mock_client.find_open_pr_for_head = AsyncMock(return_value=None)
    return _make_create_pr(mock_client, dry_run=False)


@pytest.mark.asyncio
async def test_create_pr_opens_pull_request(mock_client: MagicMock, create_pr: ToolFn) -> None:
    """Verify create_pr opens a PR and reports its URL.

    The standalone fix strategy pushes to its own branch, which is useless
    without a way to open the PR that carries it.
    """
    mock_client.get_default_branch = AsyncMock(return_value="main")
    mock_client.create_pull_request = AsyncMock(
        return_value={"number": 101, "html_url": "https://github.com/owner/repo/pull/101"},
    )
    result = await create_pr("owner", "repo", "fix: bump ty", "dependency-director/fix-90", "Fixes #90", "")
    assert "#101" in result
    assert "https://github.com/owner/repo/pull/101" in result
    mock_client.create_pull_request.assert_awaited_once_with(
        "owner",
        "repo",
        title="fix: bump ty",
        head="dependency-director/fix-90",
        base="main",
        body="Fixes #90",
    )


@pytest.mark.asyncio
async def test_create_pr_uses_explicit_base_without_lookup(mock_client: MagicMock, create_pr: ToolFn) -> None:
    """Verify an explicit base branch is honoured and skips the default-branch lookup."""
    mock_client.get_default_branch = AsyncMock(return_value="main")
    mock_client.create_pull_request = AsyncMock(return_value={"number": 7, "html_url": "u"})
    await create_pr("owner", "repo", "t", "head", "b", "develop")
    mock_client.create_pull_request.assert_awaited_once_with(
        "owner",
        "repo",
        title="t",
        head="head",
        base="develop",
        body="b",
    )
    mock_client.get_default_branch.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_pr_dry_run_does_not_write(mock_client: MagicMock) -> None:
    """Verify dry-run reports the intended PR without creating one."""
    mock_client.find_open_pr_for_head = AsyncMock(return_value=None)
    mock_client.create_pull_request = AsyncMock()
    tool = _make_create_pr(mock_client, dry_run=True)
    result = await tool("owner", "repo", "fix: bump ty", "dependency-director/fix-90", "body", "main")
    assert "[DRY-RUN]" in result
    mock_client.create_pull_request.assert_not_awaited()


def _http_error(status: int, message: str = "") -> httpx_mod.HTTPStatusError:
    """Build an HTTPStatusError carrying the given status, as the client raises it."""
    response = MagicMock()
    response.status_code = status
    return httpx_mod.HTTPStatusError(message or str(status), request=MagicMock(), response=response)


def _open_pr(number: int, url: str) -> PullRequest:
    """Build the PR payload find_open_pr_for_head returns."""
    return PullRequest.model_validate({"number": number, "html_url": url})


@pytest.mark.asyncio
async def test_create_pr_returns_the_pr_already_open_for_that_branch(
    mock_client: MagicMock,
    create_pr: ToolFn,
) -> None:
    """A branch that already carries an open PR must report that PR, not fail.

    The base fix branch name is derived from the base ref, so a second run over
    a base whose fix PR has not merged yet rebuilds the same branch and asks
    GitHub for a PR that exists. GitHub answers 422, which told the agent
    nothing and left it looping.
    """
    mock_client.find_open_pr_for_head = AsyncMock(
        return_value=_open_pr(58, "https://github.com/owner/repo/pull/58"),
    )
    mock_client.create_pull_request = AsyncMock()

    result = await create_pr("owner", "repo", "t", "dependency-director/fix-base-main", "b", "main")

    assert "#58" in result
    assert "https://github.com/owner/repo/pull/58" in result
    mock_client.find_open_pr_for_head.assert_awaited_once_with(
        "owner",
        "repo",
        "dependency-director/fix-base-main",
    )
    mock_client.create_pull_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_pr_recovers_when_the_pr_appears_mid_flight(
    mock_client: MagicMock,
    create_pr: ToolFn,
) -> None:
    """A PR opened between the check and the post must resolve to that PR.

    The pre-check closes the common case but not the race, and a 422 the agent
    cannot act on is the failure being fixed here.
    """
    mock_client.find_open_pr_for_head = AsyncMock(
        side_effect=[None, _open_pr(58, "https://github.com/owner/repo/pull/58")],
    )
    mock_client.create_pull_request = AsyncMock(side_effect=_http_error(422, "Validation Failed"))

    result = await create_pr("owner", "repo", "t", "dependency-director/fix-base-main", "b", "main")

    assert "#58" in result


@pytest.mark.asyncio
async def test_create_pr_surfaces_the_validation_reason(mock_client: MagicMock, create_pr: ToolFn) -> None:
    """A 422 with no PR behind it must hand the agent GitHub's own words.

    'No commits between' and 'already exists' need opposite responses, and the
    bare status code distinguishes neither.
    """
    mock_client.find_open_pr_for_head = AsyncMock(return_value=None)
    mock_client.create_pull_request = AsyncMock(
        side_effect=_http_error(422, "Validation Failed: No commits between main and fix-base-main"),
    )

    result = await create_pr("owner", "repo", "t", "dependency-director/fix-base-main", "b", "main")

    assert "No commits between" in result
    assert "422" in result


@pytest.mark.asyncio
async def test_create_pr_propagates_errors_it_cannot_explain(mock_client: MagicMock, create_pr: ToolFn) -> None:
    """Only 422 is interpreted; a 500 must not be reported as a handled outcome."""
    mock_client.find_open_pr_for_head = AsyncMock(return_value=None)
    mock_client.create_pull_request = AsyncMock(side_effect=_http_error(500, "Server Error"))

    with pytest.raises(httpx_mod.HTTPStatusError):
        await create_pr("owner", "repo", "t", "head", "b", "main")


@pytest.mark.asyncio
async def test_create_pr_dry_run_reports_the_existing_pr(mock_client: MagicMock) -> None:
    """Dry-run must not promise a PR that the real run would refuse to open."""
    mock_client.find_open_pr_for_head = AsyncMock(
        return_value=_open_pr(58, "https://github.com/owner/repo/pull/58"),
    )
    mock_client.create_pull_request = AsyncMock()
    tool = _make_create_pr(mock_client, dry_run=True)

    result = await tool("owner", "repo", "t", "dependency-director/fix-base-main", "b", "main")

    assert "#58" in result
    mock_client.create_pull_request.assert_not_awaited()


# --- find_open_pr_for_branch tool ---


@pytest.mark.asyncio
async def test_find_open_pr_for_branch_reports_the_open_pr(mock_client: MagicMock) -> None:
    """The agent needs this answer before cloning, not after pushing.

    Re-doing a base fix that is already awaiting review costs a clone, a
    rebuild, and a force-push over the branch a human is reviewing.
    """
    tool = _make_find_open_pr_for_branch(mock_client)
    mock_client.find_open_pr_for_head = AsyncMock(
        return_value=_open_pr(58, "https://github.com/owner/repo/pull/58"),
    )

    result = await tool("owner", "repo", "dependency-director/fix-base-main")

    assert "58" in result
    assert "https://github.com/owner/repo/pull/58" in result


@pytest.mark.asyncio
async def test_find_open_pr_for_branch_reports_no_pr(mock_client: MagicMock) -> None:
    """An absent PR must read as a clear negative, not an empty string."""
    tool = _make_find_open_pr_for_branch(mock_client)
    mock_client.find_open_pr_for_head = AsyncMock(return_value=None)

    result = await tool("owner", "repo", "dependency-director/fix-base-main")

    assert "no open pull request" in result.lower()


def test_find_open_pr_for_branch_is_handed_to_the_agent(mock_client: MagicMock) -> None:
    """A tool the instructions tell the agent to call must be in the bundle."""
    tools = create_agent_tools(mock_client, DEFAULT_BOTS, dry_run=False, review_wait=0)
    assert tools.find_open_pr_for_branch is not None


# --- rebase clobber guard ---


def _commit(login: str | None) -> dict[str, object]:
    """Build a minimal PR-commit payload attributed to the given login."""
    return {"sha": "s", "author": {"login": login} if login else None}


@pytest.mark.asyncio
async def test_rebase_refuses_to_clobber_agent_commits(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify a rebase is refused once the branch carries non-bot commits.

    Asking Dependabot to rebase force-pushes the branch from scratch, which
    silently discards any fix already pushed to it.
    """
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.list_pr_commits = AsyncMock(return_value=[_commit("dependabot[bot]"), _commit("someone-else")])
    mock_client.comment_on_pr = AsyncMock()

    result = await rebase("owner", "repo", 90)

    assert "someone-else" in result
    mock_client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_rebase_refuses_when_commit_author_is_unattributed(
    mock_client: MagicMock,
    tools: WriteTools,
) -> None:
    """Verify an unattributed commit blocks the rebase.

    A commit GitHub cannot map to an account is not demonstrably the bot's,
    and wrongly discarding a fix costs more than a rebase the agent has to
    request another way.
    """
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.list_pr_commits = AsyncMock(return_value=[_commit(None)])
    mock_client.comment_on_pr = AsyncMock()

    result = await rebase("owner", "repo", 90)

    assert "unattributed" in result.lower()
    mock_client.comment_on_pr.assert_not_awaited()


@pytest.mark.asyncio
async def test_rebase_proceeds_on_untouched_bot_branch(mock_client: MagicMock, tools: WriteTools) -> None:
    """Verify the guard leaves an untouched bot branch rebaseable."""
    rebase = tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.list_pr_commits = AsyncMock(return_value=[_commit("dependabot[bot]")])
    mock_client.comment_on_pr = AsyncMock(return_value={})

    result = await rebase("owner", "repo", 90)

    assert "Successfully requested rebase" in result
    mock_client.comment_on_pr.assert_awaited_once()


@pytest.mark.asyncio
async def test_rebase_dry_run_still_reports_the_clobber(
    mock_client: MagicMock,
    dry_run_tools: WriteTools,
) -> None:
    """Verify dry-run surfaces the refusal rather than promising a rebase it would not do."""
    rebase = dry_run_tools.rebase_bot_pr
    mock_client.get_pr_author = AsyncMock(return_value="dependabot[bot]")
    mock_client.list_pr_commits = AsyncMock(return_value=[_commit("someone-else")])

    result = await rebase("owner", "repo", 90)

    assert "[DRY-RUN]" not in result
    assert "someone-else" in result


# --- client methods backing create_pr ---


@pytest.mark.asyncio
async def test_github_client_get_default_branch(github_token: str) -> None:
    """Verify the client reads the repository's default branch."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"default_branch": "trunk"}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_default_branch("owner", "repo") == "trunk"
        mock_get.assert_called_once_with("https://api.github.com/repos/owner/repo", headers=c.headers)
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_default_branch_falls_back(github_token: str) -> None:
    """Verify a repository with no reported default branch falls back to main."""
    mock_response = MagicMock()
    mock_response.json.return_value = {}
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.get_default_branch("owner", "repo") == "main"
        await c.close()


@pytest.mark.asyncio
async def test_api_error_carries_githubs_explanation() -> None:
    """A refusal must reach the caller with GitHub's reason attached.

    httpx names only the status code, so a 422 arrived as "Client error '422
    Unprocessable Entity'" with the body — the only part that says which of the
    several 422 causes applied — discarded.
    """
    body = {
        "message": "Validation Failed",
        "errors": [{"message": "A pull request already exists for owner:fix-base-main."}],
    }
    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(
                422,
                json=body,
                request=httpx_mod.Request("POST", "https://api.github.com/repos/owner/repo/pulls"),
            ),
        ],
    )

    with pytest.raises(httpx_mod.HTTPStatusError) as excinfo:
        await client.create_pull_request("owner", "repo", title="t", head="h", base="b", body="d")

    assert "Validation Failed" in str(excinfo.value)
    assert "A pull request already exists" in str(excinfo.value)
    # The response must survive enrichment; callers branch on its status code.
    assert excinfo.value.response.status_code == 422
    await client.close()


@pytest.mark.asyncio
async def test_api_error_survives_an_unreadable_body() -> None:
    """A non-JSON error body must degrade to the plain status, not crash."""
    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(
                500,
                text="<html>upstream is down</html>",
                request=httpx_mod.Request("POST", "https://api.github.com/repos/owner/repo/pulls"),
            ),
        ],
    )

    with pytest.raises(httpx_mod.HTTPStatusError) as excinfo:
        await client.create_pull_request("owner", "repo", title="t", head="h", base="b", body="d")

    assert "500" in str(excinfo.value)
    await client.close()


@pytest.mark.asyncio
async def test_github_client_find_open_pr_for_head(github_token: str) -> None:
    """Verify the client asks GitHub for the open PR on one head branch."""
    mock_response = MagicMock()
    mock_response.json.return_value = [
        {"number": 58, "html_url": "https://github.com/owner/repo/pull/58", "head": {"ref": "fix-base-main"}},
    ]
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        found = await c.find_open_pr_for_head("owner", "repo", "fix-base-main")
        assert found is not None
        assert found.number == 58
        assert found.html_url == "https://github.com/owner/repo/pull/58"
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/pulls",
            headers=c.headers,
            params={"head": "owner:fix-base-main", "state": "open"},
        )
        await c.close()


@pytest.mark.asyncio
async def test_github_client_find_open_pr_for_head_accepts_a_qualified_head(github_token: str) -> None:
    """A head already spelled 'owner:branch' must not be qualified twice.

    Faced with an unexplained 422 the agent guessed that head_branch wanted an
    owner prefix, so the qualified spelling is one it will actually pass.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = []
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        await c.find_open_pr_for_head("owner", "repo", "owner:fix-base-main")
        assert mock_get.call_args.kwargs["params"] == {"head": "owner:fix-base-main", "state": "open"}
        await c.close()


@pytest.mark.asyncio
async def test_github_client_find_open_pr_for_head_returns_none(github_token: str) -> None:
    """Verify an unclaimed branch reports None rather than an empty model."""
    mock_response = MagicMock()
    mock_response.json.return_value = []
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        assert await c.find_open_pr_for_head("owner", "repo", "fix-base-main") is None
        await c.close()


@pytest.mark.asyncio
async def test_github_client_create_pull_request(github_token: str) -> None:
    """Verify the client posts a pull request to the correct endpoint."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"number": 5}
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.create_pull_request("owner", "repo", title="t", head="h", base="b", body="d")
        assert result["number"] == 5
        mock_post.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/pulls",
            headers=c.headers,
            json={"title": "t", "head": "h", "base": "b", "body": "d"},
        )
        await c.close()


@pytest.mark.asyncio
async def test_github_client_list_commits_tolerates_null_author(github_token: str) -> None:
    """Verify list_commits handles null commit.author gracefully via Pydantic."""
    commit_payload = {
        "sha": "abcdef1234567",
        "commit": {"message": "fix: null author\n\nextra", "author": None},
    }
    client, _ = make_client_with_responses(
        [httpx_mod.Response(200, json=[commit_payload])],
        token=github_token,
    )
    try:
        summaries = await client.list_commits("owner", "repo")
        assert len(summaries) == 1
        assert summaries[0].sha == "abcdef1"
        assert summaries[0].message == "fix: null author"
        assert summaries[0].author == ""
        assert summaries[0].date == ""
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_github_client_get_commit_tolerates_null_author_and_patch(github_token: str) -> None:
    """Verify get_commit handles null commit.author and null file patches via Pydantic."""
    commit_payload = {
        "sha": "abcdef1234567",
        "commit": {"message": "fix: null author\n\nextra", "author": None},
        "files": [{"filename": "src/a.py", "status": "modified", "patch": None}],
    }
    client, _ = make_client_with_responses(
        [httpx_mod.Response(200, json=commit_payload)],
        token=github_token,
    )
    try:
        details = await client.get_commit("owner", "repo", "abcdef1234567")
        assert details.sha == "abcdef1234567"
        assert details.author == ""
        assert details.date == ""
        assert len(details.files) == 1
        assert details.files[0].patch == ""
    finally:
        await client.close()


# --- get_pr_body and list_open_prs body stripping ---


@pytest.mark.asyncio
async def test_list_bot_prs_excludes_body_to_save_tokens(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Verify list_bot_prs omits PR bodies from serialized output while preserving head/base refs."""
    mock_client.list_open_prs = AsyncMock(
        return_value=[
            PullRequest.model_validate(
                {
                    "number": 12,
                    "title": "Bump lib from 1.0 to 2.0",
                    "body": "## Huge release notes\n" + ("changelog line\n" * 500),
                    "user": {"login": "dependabot[bot]"},
                    "created_at": "2026-08-01T00:00:00Z",
                    "head": {"ref": "dependabot/pip/lib-2.0", "sha": "abc1234"},
                    "base": {"ref": "develop", "sha": "def5678"},
                },
            ),
        ],
    )
    raw_json = await agent_tools.list_bot_prs("owner", "repo")
    parsed = json.loads(raw_json)
    assert len(parsed["bot_prs"]) == 1
    assert parsed["bot_prs"][0]["number"] == 12
    assert parsed["bot_prs"][0]["head_ref"] == "dependabot/pip/lib-2.0"
    assert parsed["bot_prs"][0]["base_ref"] == "develop"
    assert "body" not in parsed["bot_prs"][0]
    assert "Huge release notes" not in raw_json


@pytest.mark.asyncio
async def test_get_pr_body_fetches_and_returns_body(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Verify get_pr_body fetches PR release notes/changelog on demand."""
    mock_client.get_pr_body = AsyncMock(
        return_value="### Release notes\n- Breaking: renamed `foo` to `bar`.",
    )

    body = await agent_tools.get_pr_body("owner", "repo", 42)

    assert "Breaking: renamed `foo` to `bar`." in body
    mock_client.get_pr_body.assert_awaited_once_with("owner", "repo", 42)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_body", [None, ""])
async def test_github_client_get_pr_body_handles_null_or_empty_body(
    github_token: str,
    raw_body: str | None,
) -> None:
    """Verify GitHubClient.get_pr_body normalizes None or empty PR body to an empty string."""
    client, _ = make_client_with_responses(
        [httpx_mod.Response(200, json={"number": 42, "title": "bump pkg", "body": raw_body})],
        token=github_token,
    )
    try:
        assert await client.get_pr_body("owner", "repo", 42) == ""
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_get_pr_body_truncates_oversized_body(mock_client: MagicMock) -> None:
    """Verify get_pr_body bounds giant Dependabot bodies using output_limits."""
    agent_tools = create_agent_tools(
        mock_client,
        DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        output_limits=OutputLimits(max_lines=10, max_chars=200),
    )
    giant_body = "\n".join(f"Release note line {i}" for i in range(100))
    mock_client.get_pr_body = AsyncMock(return_value=giant_body)

    body = await agent_tools.get_pr_body("owner", "repo", 42)

    assert "Release note line 0" in body
    assert "Release note line 99" in body
    assert "omitted] ..." in body
    assert len(body) < len(giant_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lockfile_path",
    [
        "uv.lock",
        "frontend/package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "Cargo.lock",
        "poetry.lock",
        "go.sum",
        "Gemfile.lock",
        "composer.lock",
    ],
)
async def test_get_pr_diff_omits_lockfile_hunks_and_preserves_manifests(
    mock_client: MagicMock,
    agent_tools: AgentTools,
    lockfile_path: str,
) -> None:
    """Verify get_pr_diff replaces noisy lockfile diffs with a compact summary while keeping manifest diffs."""
    lockfile_body = "\n".join(f"+hash-entry-{i}" for i in range(50))
    raw_diff = (
        "diff --git a/pyproject.toml b/pyproject.toml\n"
        "--- a/pyproject.toml\n"
        "+++ b/pyproject.toml\n"
        "@@ -1,3 +1,3 @@\n"
        '-"httpx==0.27.0"\n'
        '+"httpx==0.28.0"\n'
        f"diff --git a/{lockfile_path} b/{lockfile_path}\n"
        f"--- a/{lockfile_path}\n"
        f"+++ b/{lockfile_path}\n"
        "@@ -1,50 +1,50 @@\n"
        f"{lockfile_body}\n"
    )
    mock_client.get_pr_diff = AsyncMock(return_value=raw_diff)

    diff = await agent_tools.get_pr_diff("owner", "repo", 42)

    assert '"httpx==0.28.0"' in diff
    assert f"diff --git a/{lockfile_path} b/{lockfile_path}" in diff
    assert "lockfile diff omitted" in diff
    assert "+hash-entry-0" not in diff
    assert "+hash-entry-49" not in diff


@pytest.mark.asyncio
async def test_get_pr_diff_truncates_oversized_non_lockfile_diff(mock_client: MagicMock) -> None:
    """Verify get_pr_diff bounds large non-lockfile diffs using output_limits."""
    agent_tools = create_agent_tools(
        mock_client,
        DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        output_limits=OutputLimits(max_lines=10, max_chars=250),
    )
    giant_diff = "diff --git a/src/app.py b/src/app.py\n" + "\n".join(f"+updated_line_{i} = {i}" for i in range(100))
    mock_client.get_pr_diff = AsyncMock(return_value=giant_diff)

    diff = await agent_tools.get_pr_diff("owner", "repo", 42)

    assert "diff --git a/src/app.py b/src/app.py" in diff
    assert "+updated_line_99 = 99" in diff
    assert "omitted] ..." in diff
    assert len(diff) < len(giant_diff)


@pytest.mark.asyncio
async def test_get_pr_diff_handles_empty_diff(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Verify get_pr_diff returns empty string untouched."""
    mock_client.get_pr_diff = AsyncMock(return_value="")
    assert await agent_tools.get_pr_diff("owner", "repo", 42) == ""


# --- Module decomposition & public interface ---


@pytest.mark.parametrize(
    "mod_name",
    [
        "argv",
        "cli",
        "config",
        "diff_preview",
        "fast_path",
        "github_client",
        "instructions",
        "logging_config",
        "main",
        "metrics",
        "plan",
        "prereqs",
        "render",
        "render.base",
        "render.diff",
        "render.panels",
        "render.stream",
        "render.tool_calls",
        "sandbox",
        "scan",
        "schemas",
        "target",
        "tools",
        "workflow_tools",
    ],
)
def test_decomposed_modules_exist_and_stay_under_1000_lines(mod_name: str) -> None:
    """Verify every package module in dependency_director stays under the 1,000-line ceiling."""
    import importlib
    from pathlib import Path

    mod = importlib.import_module(f"dependency_director.{mod_name}")
    assert mod.__file__ is not None
    mod_path = Path(mod.__file__)
    line_count = len(mod_path.read_text(encoding="utf-8").splitlines())
    rel_path = mod_path.relative_to(Path(__file__).resolve().parent.parent)
    assert line_count < 1000, f"{rel_path} has {line_count} lines (must be < 1,000)"


def test_validate_repo_params_rejects_invalid_identifiers() -> None:
    """Verify validate_repo_params accepts valid GitHub owner/repo names and rejects traversal or spaces."""
    validate_repo_params("octocat", "hello-world.py_1")
    with pytest.raises(ValueError, match="Invalid owner name"):
        validate_repo_params("../etc", "repo")
    with pytest.raises(ValueError, match="Invalid repository name"):
        validate_repo_params("octocat", "bad/repo")


def test_pull_request_review_dedup_key_prefers_id_and_falls_back() -> None:
    """Verify PullRequestReview.dedup_key uses review id when present and falls back to author/state/body/index."""
    with_id = PullRequestReview.model_validate(
        {"id": 42, "user": {"login": "bot"}, "state": "COMMENTED", "body": "lgtm"},
    )
    without_id = PullRequestReview.model_validate(
        {"user": {"login": "bot"}, "state": "COMMENTED", "body": "lgtm"},
    )
    assert with_id.dedup_key(0) == 42
    assert without_id.dedup_key(3) == ("bot", "COMMENTED", "lgtm", 3)


# --- rerun_failed_workflow_jobs ---


@pytest.mark.asyncio
async def test_github_client_rerun_workflow_run_failed_jobs(github_token: str) -> None:
    """Verify rerun_workflow_run_failed_jobs POSTs to the rerun-failed-jobs endpoint without parsing JSON."""
    mock_response = MagicMock()
    mock_response.status_code = 201
    mock_response.json.side_effect = AssertionError("201 empty body must not be JSON-decoded")
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response
        c = GitHubClient(token=github_token)
        try:
            await c.rerun_workflow_run_failed_jobs("owner", "repo", 46081265893)
        finally:
            await c.close()
        mock_post.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/actions/runs/46081265893/rerun-failed-jobs",
            headers=c.headers,
        )


@pytest.mark.asyncio
async def test_rerun_failed_workflow_jobs_triggers_eligible_and_skips_ineligible() -> None:
    """Verify rerun_failed_workflow_jobs enforces attempt, age, and active-status guardrails."""
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    recent = (now - timedelta(days=2)).isoformat()
    stale = (now - timedelta(days=31)).isoformat()

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "user": {"login": "dependabot[bot]"},
            "head": {"sha": "abc123", "ref": "dependabot/actions/token"},
            "base": {"ref": "main"},
        },
    )
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                {
                    "id": 101,
                    "name": "Review",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": recent,
                },
                {
                    "id": 102,
                    "name": "AlreadyRetried",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 2,
                    "created_at": recent,
                },
                {
                    "id": 103,
                    "name": "TooOld",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": stale,
                },
                {
                    "id": 104,
                    "name": "InFlight",
                    "status": "in_progress",
                    "conclusion": None,
                    "run_attempt": 1,
                    "created_at": recent,
                },
                {
                    "id": 105,
                    "name": "Tests",
                    "status": "completed",
                    "conclusion": "success",
                    "run_attempt": 1,
                    "created_at": recent,
                },
            ],
        },
    )
    mock_client.rerun_workflow_run_failed_jobs = AsyncMock(return_value=None)

    tools = _make_write_tools(mock_client, DEFAULT_BOTS, dry_run=False, review_wait=0)
    result = await tools.rerun_failed_workflow_jobs("owner", "repo", 141)

    mock_client.rerun_workflow_run_failed_jobs.assert_awaited_once_with("owner", "repo", 101)
    assert "Requested re-run of failed jobs for PR #141" in result
    assert "Review (run 101)" in result
    assert "AlreadyRetried (run 102): already re-run (attempt 2)" in result
    assert "TooOld (run 103): older than GitHub's 30-day re-run limit" in result
    assert "InFlight (run 104): already in_progress" in result
    assert "Tests" not in result


@pytest.mark.asyncio
async def test_rerun_failed_workflow_jobs_dry_run_and_non_bot_block() -> None:
    """Verify dry-run simulates without POSTing and non-bot PRs raise PermissionError."""
    from datetime import UTC, datetime

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "user": {"login": "dependabot[bot]"},
            "head": {"sha": "abc123"},
        },
    )
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                {
                    "id": 201,
                    "name": "Review",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": datetime.now(UTC).isoformat(),
                },
            ],
        },
    )
    mock_client.rerun_workflow_run_failed_jobs = AsyncMock(return_value=None)

    dry_tools = _make_write_tools(mock_client, DEFAULT_BOTS, dry_run=True, review_wait=0)
    dry_result = await dry_tools.rerun_failed_workflow_jobs("owner", "repo", 141)
    assert dry_result.startswith("[DRY-RUN] Would have requested re-run of failed jobs")
    mock_client.rerun_workflow_run_failed_jobs.assert_not_awaited()

    mock_client.get_pr_details = AsyncMock(return_value={"user": {"login": "human"}, "head": {"sha": "abc123"}})
    live_tools = _make_write_tools(mock_client, DEFAULT_BOTS, dry_run=False, review_wait=0)
    with pytest.raises(PermissionError, match="Security Block"):
        await live_tools.rerun_failed_workflow_jobs("owner", "repo", 141)


@pytest.mark.asyncio
async def test_rerun_failed_workflow_jobs_degrades_gracefully_on_403_404_and_422_but_raises_401() -> None:
    """Verify 403/404/422 degrade gracefully while 401 Unauthorized still fails fast."""
    from datetime import UTC, datetime

    import httpx

    from dependency_director.github_client import GitHubForbiddenError, GitHubNotFoundError

    recent = datetime.now(UTC).isoformat()
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={"user": {"login": "dependabot[bot]"}, "head": {"sha": "abc123"}},
    )
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                {
                    "id": 301,
                    "name": "ForbiddenRun",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": recent,
                },
                {
                    "id": 302,
                    "name": "UnprocessableRun",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": recent,
                },
                {
                    "id": 303,
                    "name": "",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": recent,
                },
            ],
        },
    )
    req = httpx.Request("POST", "https://api.github.com/repos/owner/repo/actions/runs/302/rerun-failed-jobs")
    resp_422 = httpx.Response(422, request=req)
    errors_by_run: dict[int, Exception] = {
        301: GitHubForbiddenError("403 Forbidden"),
        302: httpx.HTTPStatusError("422: Run is older than 30 days", request=req, response=resp_422),
        303: GitHubNotFoundError("404 Not Found"),
    }

    async def _fail_by_run(_owner: str, _repo: str, run_id: int) -> None:
        raise errors_by_run[run_id]

    mock_client.rerun_workflow_run_failed_jobs = AsyncMock(side_effect=_fail_by_run)

    tools = _make_write_tools(mock_client, DEFAULT_BOTS, dry_run=False, review_wait=0)
    result = await tools.rerun_failed_workflow_jobs("owner", "repo", 141)
    assert "ForbiddenRun (run 301): forbidden" in result
    assert "actions: write" in result
    assert "UnprocessableRun (run 302): refused by GitHub (422)" in result
    assert "Run is older than 30 days" in result
    assert "run 303: workflow run not found" in result

    # 401 Unauthorized must propagate rather than being misreported as a missing-scope 403.
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                {
                    "id": 304,
                    "name": "UnauthorizedRun",
                    "status": "completed",
                    "conclusion": "failure",
                    "run_attempt": 1,
                    "created_at": recent,
                },
            ],
        },
    )
    mock_client.rerun_workflow_run_failed_jobs = AsyncMock(side_effect=GitHubAuthenticationError("401 Unauthorized"))
    with pytest.raises(GitHubAuthenticationError, match="401 Unauthorized"):
        await tools.rerun_failed_workflow_jobs("owner", "repo", 141)


@pytest.mark.asyncio
async def test_github_client_maps_403_to_forbidden_and_401_to_auth_error(github_token: str) -> None:
    """Verify 403 raises GitHubForbiddenError while 401 raises GitHubAuthenticationError."""
    from dependency_director.github_client import GitHubForbiddenError

    client, _ = make_client_with_responses(
        [httpx_mod.Response(403), httpx_mod.Response(401)],
        token=github_token,
    )
    try:
        with pytest.raises(GitHubForbiddenError):
            await client.rerun_workflow_run_failed_jobs("owner", "repo", 101)
        with pytest.raises(GitHubAuthenticationError) as exc_info:
            await client.rerun_workflow_run_failed_jobs("owner", "repo", 102)
        assert not isinstance(exc_info.value, GitHubForbiddenError)
    finally:
        await client.close()


# --- get_file_contents base64 decoding ---


@pytest.mark.asyncio
async def test_get_file_contents_decodes_base64_utf8(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Verify get_file_contents decodes GitHub's line-wrapped base64 UTF-8 payloads."""
    text = "requests>=2.31.0\nhttpx>=0.27.0\npydantic>=2.0.0\npytest>=8.0.0\nruff>=0.6.0\n"
    encoded = base64.encodebytes(text.encode("utf-8")).decode("ascii")
    assert "\n" in encoded.rstrip("\n")
    mock_client.get_file_contents = AsyncMock(
        return_value={
            "name": "requirements.txt",
            "path": "requirements.txt",
            "size": len(text),
            "content": encoded,
            "encoding": "base64",
        },
    )

    payload = json.loads(await agent_tools.get_file_contents("owner", "repo", "requirements.txt"))

    assert set(payload) == {"name", "path", "size", "content", "encoding"}
    assert payload["encoding"] == "utf-8"
    assert payload["content"] == text
    mock_client.get_file_contents.assert_awaited_once_with("owner", "repo", "requirements.txt", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "encoding"),
    [
        ("iVBORw0KGgo=", "base64"),  # non-UTF-8 PNG header bytes
        ("!!!not-valid-base64!!!", "base64"),
        ("", "base64"),
        (None, "base64"),
        ("already plain text", "utf-8"),
    ],
    ids=["binary-non-utf8", "invalid-base64", "empty-content", "null-content", "already-utf8"],
)
async def test_get_file_contents_leaves_non_decodable_payloads_untouched(
    mock_client: MagicMock,
    agent_tools: AgentTools,
    content: str | None,
    encoding: str,
) -> None:
    """Verify binary, malformed, empty, null, and non-base64 payloads are preserved safely."""
    mock_client.get_file_contents = AsyncMock(
        return_value={
            "name": "file.bin",
            "path": "file.bin",
            "size": 8,
            "content": content,
            "encoding": encoding,
        },
    )

    payload = json.loads(await agent_tools.get_file_contents("owner", "repo", "file.bin"))

    assert payload["encoding"] == encoding
    assert payload["content"] == content


@pytest.mark.asyncio
async def test_github_client_logs_retry_warning_without_token(caplog: pytest.LogCaptureFixture) -> None:
    """_send_with_backoff logs a warning on retry without leaking authorization headers."""
    import logging

    secret_token = "ghp_super_secret_test_value_12345"
    client = GitHubClient(token=secret_token)
    try:
        call_count = 0

        async def flaky_send() -> httpx_mod.Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx_mod.ConnectError("transient network error")
            return httpx_mod.Response(200, json={"ok": True})

        with (
            caplog.at_level(logging.WARNING, logger="dependency_director.github_client"),
            patch("dependency_director.github_client.asyncio.sleep", new_callable=AsyncMock),
        ):
            resp = await client._send_with_backoff(flaky_send, retry_on_read_timeout=True)
        assert resp.status_code == 200
        assert any("ConnectError" in rec.message and "retrying in" in rec.message for rec in caplog.records)
        assert all(secret_token not in rec.message for rec in caplog.records)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_get_file_contents_directory_returns_structured_message(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Directory listings from GitHub Contents API return structured JSON instead of ValidationError."""
    mock_client.get_file_contents = AsyncMock(
        return_value=[
            {"name": "README.md", "type": "file"},
            {"name": "src", "type": "dir"},
        ],
    )
    payload = json.loads(await agent_tools.get_file_contents("owner", "repo", "docs"))
    assert payload == {
        "type": "directory",
        "path": "docs",
        "entries": ["README.md", "src"],
        "message": "'docs' is a directory, not a file. Specify a file path to read its contents.",
    }


@pytest.mark.asyncio
async def test_get_file_contents_directory_caps_entries_at_100(
    mock_client: MagicMock,
    agent_tools: AgentTools,
) -> None:
    """Large directory listings cap entries at 100 and report total_entries and truncated."""
    mock_client.get_file_contents = AsyncMock(
        return_value=[{"name": f"file-{i:03d}.py", "type": "file"} for i in range(120)],
    )
    payload = json.loads(await agent_tools.get_file_contents("owner", "repo", "src"))
    assert payload["type"] == "directory"
    assert payload["path"] == "src"
    assert len(payload["entries"]) == 100
    assert payload["entries"][0] == "file-000.py"
    assert payload["entries"][-1] == "file-099.py"
    assert payload["total_entries"] == 120
    assert payload["truncated"] is True


@pytest.mark.asyncio
async def test_github_client_forbidden_message_and_invalid_json_and_missing_keys(
    github_token: str,
) -> None:
    """Verify Forbidden wording, JSON parse wrapping, and missing-key guards on GitHub responses."""
    from dependency_director.github_client import GitHubClientError, GitHubForbiddenError

    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(403),
            httpx_mod.Response(200, content=b"not-json"),
            httpx_mod.Response(200, json=[{"status": "modified"}]),
            httpx_mod.Response(200, json=[{"protected": False}]),
            httpx_mod.Response(200, json={"unexpected": "dict"}),
        ],
        token=github_token,
    )
    try:
        with pytest.raises(GitHubForbiddenError) as forbidden_exc:
            await client.get_pr_details("owner", "repo", 1)
        assert "Rate Limited" not in str(forbidden_exc.value)
        assert "Forbidden" in str(forbidden_exc.value)

        with pytest.raises(GitHubClientError, match="invalid JSON"):
            await client.get_pr_details("owner", "repo", 2)

        with pytest.raises(GitHubClientError, match="missing 'filename'"):
            await client.get_pr_files("owner", "repo", 3)

        with pytest.raises(GitHubClientError, match="missing 'name'"):
            await client.list_branches("owner", "repo")

        with pytest.raises(GitHubClientError, match="expected list"):
            await client.list_commits("owner", "repo")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_github_client_fetch_repos_page_and_user_probe_preserve_error_detail(github_token: str) -> None:
    """_fetch_repos_page and _check_is_authenticated_user use _raise_for_status to preserve error details."""
    from dependency_director.github_client import _raise_for_status

    client, _ = make_client_with_responses(
        [
            httpx_mod.Response(500, json={"message": "Backend overloaded"}),
            httpx_mod.Response(502, json={"message": "Upstream gateway error"}),
        ],
        token=github_token,
    )
    try:
        with pytest.raises(httpx_mod.HTTPStatusError, match="Backend overloaded"):
            await client._fetch_repos_page(
                "owner",
                "https://api.github.com/orgs/owner/repos",
                1,
                is_authenticated_user=False,
            )

        with (
            patch(
                "dependency_director.github_client._raise_for_status",
                wraps=_raise_for_status,
            ) as mock_raise,
        ):
            assert await client._check_is_authenticated_user("owner") is False
            mock_raise.assert_called_once()
    finally:
        await client.close()


@pytest.mark.parametrize(
    ("method_name", "args", "bad_payload", "expected_msg"),
    [
        ("list_branches", ("owner", "repo"), {"not": "a-list"}, "expected list"),
        ("get_commit_check_runs", ("owner", "repo", "sha"), ["not", "a-dict"], "expected object"),
        ("get_repositories", ("owner",), {"not": "a-list"}, "expected list"),
    ],
    ids=["list-paginated", "paginated-envelope", "fetch-repos-page"],
)
@pytest.mark.asyncio
async def test_github_client_rejects_unexpected_json_shapes(
    github_token: str,
    method_name: str,
    args: tuple[str, ...],
    bad_payload: object,
    expected_msg: str,
) -> None:
    """Paginated GitHub helpers raise GitHubClientError when response JSON has the wrong container type."""
    from dependency_director.github_client import GitHubClientError

    responses = (
        [httpx_mod.Response(200, json={"login": "other"}), httpx_mod.Response(200, json=bad_payload)]
        if method_name == "get_repositories"
        else [httpx_mod.Response(200, json=bad_payload)]
    )
    client, _ = make_client_with_responses(responses, token=github_token)
    try:
        with pytest.raises(GitHubClientError, match=expected_msg):
            await getattr(client, method_name)(*args)
    finally:
        await client.close()

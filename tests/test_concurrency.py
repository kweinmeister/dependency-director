"""Tests for concurrent operations and lock management in dependency-director."""

import asyncio
import logging
import shutil
import tempfile
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from typing import Any, Never
from unittest.mock import AsyncMock, MagicMock, patch

import httpx as httpx_mod
import pytest
from google.antigravity import types

from dependency_director.config import Settings
from dependency_director.github_client import GitHubAuthenticationError, GitHubClient
from dependency_director.main import (
    _prepare_agent_environment,
    get_repositories,
    run_agent,
    run_agent_for_repo,
)
from dependency_director.metrics import HandledPr, PrCounts, RepoRunResult, TokenUsage
from dependency_director.schemas import RepositoryPayload, RepoVisibility

from .conftest import make_settings


@pytest.fixture(autouse=True)
def mock_srt() -> Generator[None]:
    """Mock SRT availability by default; tests checking missing SRT override locally."""
    with patch("dependency_director.main.is_srt_available", return_value=True):
        yield


@pytest.mark.asyncio
async def test_get_repositories_filters_forks(github_token: str) -> None:
    """Verify that get_repositories filters out forked repositories."""
    mock_repos_page1 = [
        {"name": "repo-1", "fork": False},
        {"name": "repo-2", "fork": True},
        {"name": "repo-3", "fork": False},
    ]
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_user = MagicMock()
        mock_user.status_code = 200
        mock_user.json.return_value = {"login": "not-test-owner"}
        mock_response1 = MagicMock()
        mock_response1.status_code = 200
        mock_response1.json.return_value = mock_repos_page1
        mock_get.side_effect = [mock_user, mock_response1]
        repos = await get_repositories(owner="test-owner", token=github_token)
        assert repos == ["test-owner/repo-1", "test-owner/repo-3"]
        assert mock_get.call_count == 2
        _, kwargs = mock_get.call_args_list[1]
        assert "Authorization" in kwargs["headers"]
        assert kwargs["headers"]["Authorization"] == f"Bearer {github_token}"


@pytest.mark.asyncio
async def test_get_repositories_filters_archived_and_disabled(github_token: str) -> None:
    """Verify that get_repositories skips archived and disabled repositories."""
    mock_repos_page1 = [
        {"name": "repo-1", "fork": False},
        {"name": "repo-archived", "fork": False, "archived": True},
        {"name": "repo-disabled", "fork": False, "disabled": True},
        {"name": "repo-2", "fork": False, "archived": False, "disabled": False},
    ]
    mock_repos_page2: list[dict[str, Any]] = []
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_user = MagicMock()
        mock_user.status_code = 200
        mock_user.json.return_value = {"login": "not-test-owner"}
        mock_response1 = MagicMock()
        mock_response1.status_code = 200
        mock_response1.json.return_value = mock_repos_page1
        mock_response2 = MagicMock()
        mock_response2.status_code = 200
        mock_response2.json.return_value = mock_repos_page2
        mock_get.side_effect = [mock_user, mock_response1, mock_response2]
        repos = await get_repositories(owner="test-owner", token=github_token)
        assert repos == ["test-owner/repo-1", "test-owner/repo-2"]


@pytest.mark.asyncio
async def test_get_repositories_pagination(github_token: str) -> None:
    """Verify that get_repositories correctly handles paginated repository results."""
    page_1_data = [{"name": "repo-1", "fork": False}]
    page_2_data = [{"name": "repo-2", "fork": False}]
    page_3_data: list[dict[str, Any]] = []
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_user = MagicMock()
        mock_user.status_code = 200
        mock_user.json.return_value = {"login": "not-test-owner"}
        response_1 = MagicMock()
        response_1.status_code = 200
        response_1.json.return_value = page_1_data
        response_2 = MagicMock()
        response_2.status_code = 200
        response_2.json.return_value = page_2_data
        response_3 = MagicMock()
        response_3.status_code = 200
        response_3.json.return_value = page_3_data
        mock_get.side_effect = [mock_user, response_1, response_2, response_3]
        with patch("dependency_director.github_client._LIST_PAGE_SIZE", 1):
            repos = await get_repositories(owner="test-owner", token=github_token)
        assert repos == ["test-owner/repo-1", "test-owner/repo-2"]
        assert mock_get.call_count == 4


@pytest.mark.asyncio
@patch("dependency_director.main.is_srt_available", return_value=True)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_concurrency(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    _mock_srt: MagicMock,
    github_token: str,
) -> None:
    """Verify that run_agent limits concurrent executions to the configured value."""
    mock_get_repos.return_value = ["test-owner/repo-1", "test-owner/repo-2", "test-owner/repo-3"]
    mock_run_agent_for_repo.side_effect = lambda r, *_args, **_kwargs: RepoRunResult(repo=r, status="completed")
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=2,
            max_attempts=3,
            repo=None,
            dry_run=True,
            auto_merge=True,
            verify_all=True,
            standalone_fix=False,
            fix_base=False,
            review_wait=5,
        )
        mock_get_repos.assert_called_once_with("test-owner", "placeholder", visibility="all")
        assert mock_run_agent_for_repo.call_count == 3
        shared_clients = {call.kwargs["client"] for call in mock_run_agent_for_repo.call_args_list}
        assert len(shared_clients) == 1
        shared_client = next(iter(shared_clients))
        assert isinstance(shared_client, GitHubClient)
        for idx, repo_name in enumerate(("test-owner/repo-1", "test-owner/repo-2", "test-owner/repo-3"), start=1):
            call = mock_run_agent_for_repo.call_args_list[idx - 1]
            assert call.args == (repo_name, settings, 3)
            assert call.kwargs["quiet_no_prs"] is True
            assert call.kwargs["progress_prefix"] == f"[{idx}/3]"
            assert call.kwargs["repo_label"] == f"repo-{idx}"
            assert call.kwargs["dry_run"] is True
            assert call.kwargs["auto_merge"] is True
            assert call.kwargs["verify_all"] is True
            assert call.kwargs["standalone_fix"] is False
            assert call.kwargs["fix_base"] is False
            assert call.kwargs["review_wait"] == 5
            assert call.kwargs["hint"] is None
            assert call.kwargs["prefetched_bot_prs"] is not None


@pytest.mark.asyncio
async def test_get_repositories_http_error(github_token: str) -> None:
    """Verify that get_repositories handles HTTP errors gracefully by raising an exception."""
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_user = MagicMock()
        mock_user.status_code = 200
        mock_user.json.return_value = {"login": "not-test-owner"}
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.raise_for_status.side_effect = httpx_mod.HTTPStatusError(
            message="Unauthorized",
            request=MagicMock(),
            response=mock_response,
        )
        mock_get.side_effect = [mock_user, mock_response]
        with pytest.raises(httpx_mod.HTTPStatusError):
            await get_repositories(owner="test-owner", token=github_token)


@pytest.mark.asyncio
async def test_get_repositories_empty_token() -> None:
    """Verify that get_repositories executes without authentication when token is empty."""
    mock_repos = [{"name": "repo-1", "fork": False}]
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_response1 = MagicMock()
        mock_response1.json.return_value = mock_repos
        mock_response2 = MagicMock()
        mock_response2.json.return_value = []
        mock_get.side_effect = [mock_response1, mock_response2]
        repos = await get_repositories(owner="test-owner", token="")
        assert len(repos) == 1
        _, kwargs = mock_get.call_args_list[0]
        assert "Authorization" not in kwargs["headers"]


@pytest.mark.asyncio
async def test_get_repositories_no_repos(github_token: str) -> None:
    """Verify that get_repositories returns an empty list if no repositories are found."""
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_user = MagicMock()
        mock_user.status_code = 200
        mock_user.json.return_value = {"login": "not-test-owner"}
        mock_response = MagicMock()
        mock_response.json.return_value = []
        mock_get.side_effect = [mock_user, mock_response]
        repos = await get_repositories(owner="test-owner", token=github_token)
        assert repos == []


@pytest.mark.asyncio
async def test_get_repositories_falls_back_to_users_on_org_404(github_token: str) -> None:
    """Verify get_repositories probes /orgs/{owner}/repos first and falls back to /users/{owner}/repos on 404."""
    mock_user = MagicMock()
    mock_user.status_code = 200
    mock_user.json.return_value = {"login": "not-my-user"}
    mock_404 = MagicMock()
    mock_404.status_code = 404
    mock_404.raise_for_status.side_effect = httpx_mod.HTTPStatusError(
        message="Not Found",
        request=MagicMock(),
        response=mock_404,
    )
    mock_user_page1 = MagicMock()
    mock_user_page1.json.return_value = [{"name": "user-repo-1", "fork": False}, {"name": "user-repo-2", "fork": True}]
    mock_user_page2 = MagicMock()
    mock_user_page2.json.return_value = []
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_get.side_effect = [mock_user, mock_404, mock_user_page1, mock_user_page2]
        repos = await get_repositories(owner="my-user", token=github_token)
        assert repos == ["my-user/user-repo-1"]
        calls = mock_get.call_args_list
        assert "/orgs/my-user/repos?type=sources" in calls[1][0][0]
        assert "/users/my-user/repos?type=owner" in calls[2][0][0]


@pytest.mark.asyncio
async def test_get_repositories_invalid_owner(github_token: str) -> None:
    """Verify that get_repositories raises a ValueError for malformed owner names."""
    with pytest.raises(ValueError, match="Invalid owner name"):
        await get_repositories(owner="../invalid-owner", token=github_token)


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_worker_error_isolates(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    github_token: str,
) -> None:
    """Verify that a worker failure on one repository does not abort execution for others."""
    mock_get_repos.return_value = ["test-owner/repo-1", "test-owner/repo-2"]
    mock_run_agent_for_repo.side_effect = [
        Exception("repo-1 failed"),
        RepoRunResult(repo="test-owner/repo-2", status="completed"),
    ]
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=2,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )
        assert mock_run_agent_for_repo.call_count == 2


async def _no_chunks() -> AsyncGenerator[None]:
    """Yield nothing, as a turn whose only output was a log record does."""
    return
    yield


@pytest.mark.asyncio
async def test_sdk_issues_are_reported_under_the_repo_that_caused_them(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An SDK error logged during one repo's run must not be blamed on another's.

    The collector attaches to the root logger, which is process-wide, so with
    concurrency > 1 every in-flight repo used to collect every other repo's
    warnings. The barrier holds both runs inside 'chat' at once, which is the
    only arrangement in which the interleaving happens.
    """
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    both_inside_chat = asyncio.Barrier(2)

    async def _chat_that_logs_for_its_own_repo(prompt: str) -> MagicMock:
        repo = "repo-a" if "repo-a" in prompt else "repo-b"
        # Both collectors are attached before either record is emitted, and
        # neither run finishes before both have emitted.
        await both_inside_chat.wait()
        logging.getLogger().warning("System step error in %s", repo)
        await both_inside_chat.wait()
        response = MagicMock()
        response.chunks = _no_chunks()
        return response

    mock_agent_class.return_value.chat = AsyncMock(side_effect=_chat_that_logs_for_its_own_repo)

    await asyncio.gather(
        *(
            run_agent_for_repo(repo=f"test-owner/{name}", settings=settings, max_attempts=3, dry_run=True)
            for name in ("repo-a", "repo-b")
        ),
    )

    output = " ".join(capsys.readouterr().out.split())
    for name in ("repo-a", "repo-b"):
        assert f"Agent execution for test-owner/{name} ended with 1 error(s)" in output
        # Reported once, by the run that caused it — not echoed under the other.
        assert output.count(f"System step error in {name}") == 1


@pytest.mark.asyncio
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_no_repos_found(mock_get_repos: MagicMock, github_token: str) -> None:
    """Verify that run_agent exits cleanly with a warning when no repositories are found."""
    mock_get_repos.return_value = []
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
async def test_run_agent_single_repo_checks_accessibility_before_spawning(
    mock_run_agent_for_repo: MagicMock,
    github_token: str,
) -> None:
    """An unreachable repository must fail the pre-check in any process, tests included."""
    request = httpx_mod.Request("GET", "https://api.github.com/repos/test-owner/missing")
    settings = make_settings(gemini_api_key="placeholder-key", github_token=github_token)
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("httpx.AsyncClient.get") as mock_get,
    ):
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx_mod.HTTPStatusError(
            "404 Not Found",
            request=request,
            response=httpx_mod.Response(404, request=request),
        )
        mock_get.return_value = mock_response
        with pytest.raises(SystemExit):
            await run_agent(
                "test-owner",
                concurrency=1,
                max_attempts=3,
                repo="test-owner/missing",
                dry_run=True,
            )
    mock_run_agent_for_repo.assert_not_called()


@pytest.mark.asyncio
@patch("dependency_director.main._validate_repo_accessibility", new_callable=AsyncMock)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
async def test_run_agent_vertex_no_api_key_succeeds(
    mock_run_agent_for_repo: MagicMock,
    mock_validate_repo: MagicMock,
    github_token: str,
) -> None:
    """Vertex AI mode with project+location should not require GEMINI_API_KEY."""
    _ = mock_validate_repo
    mock_validate_repo.return_value = RepositoryPayload.model_validate({"name": "repo", "visibility": "public"})
    settings = make_settings(
        gemini_api_key="",
        github_token=github_token,
        vertex=True,
        google_cloud_project="my-project",
        google_cloud_location="us-central1",
    )
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo="test-owner/repo",
            dry_run=True,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )
        mock_run_agent_for_repo.assert_called_once()


@pytest.mark.asyncio
async def test_run_agent_no_api_key_no_vertex_exits(github_token: str) -> None:
    """Without Vertex and without API key, eager agent mode (--verify-all) should exit."""
    settings = make_settings(gemini_api_key="", github_token=github_token, vertex=False)
    with patch("dependency_director.main.Settings", return_value=settings), pytest.raises(SystemExit):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=True,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )


@pytest.mark.asyncio
async def test_run_agent_vertex_missing_project_exits(github_token: str) -> None:
    """Vertex AI without project+location should exit in eager agent mode."""
    settings = make_settings(
        gemini_api_key="",
        github_token=github_token,
        vertex=True,
        google_cloud_project="",
        google_cloud_location="",
    )
    with patch("dependency_director.main.Settings", return_value=settings), pytest.raises(SystemExit):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=True,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_no_github_token_warns(mock_get_repos: MagicMock, mock_run_agent_for_repo: MagicMock) -> None:
    """Missing GITHUB_TOKEN should warn but not exit."""
    mock_get_repos.return_value = ["test-owner/repo-1"]
    mock_run_agent_for_repo.return_value = RepoRunResult(repo="test-owner/repo-1", status="completed")
    settings = make_settings(github_token="")
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )
        mock_run_agent_for_repo.assert_called_once()


@pytest.mark.asyncio
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_get_repos_exception(mock_get_repos: MagicMock, github_token: str) -> None:
    """When get_repositories raises an exception, run_agent should print error and exit."""
    mock_get_repos.side_effect = Exception("GitHub API down")
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings), pytest.raises(SystemExit) as exc_info:
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
        )
    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_run_agent_verify_all_no_sandbox_incompatible(github_token: str) -> None:
    """run_agent should raise SystemExit(1) if both verify_all and no_sandbox are True."""
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings), pytest.raises(SystemExit) as exc_info:
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=False,
            auto_merge=False,
            verify_all=True,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            no_sandbox=True,
        )
    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_get_repositories_authenticated_owner(github_token: str) -> None:
    """Verify that get_repositories fetches repositories for the authenticated user."""
    owner = "test-owner"
    token = github_token
    mock_user_response = MagicMock()
    mock_user_response.status_code = 200
    mock_user_response.json.return_value = {"login": "TeSt-OwNeR"}
    mock_repos_response = MagicMock()
    mock_repos_response.status_code = 200
    mock_repos_response.json.return_value = [{"name": "repo-priv", "fork": False}, {"name": "repo-fork", "fork": True}]
    mock_repos_empty = MagicMock()
    mock_repos_empty.status_code = 200
    mock_repos_empty.json.return_value = []
    calls: list[Any] = []

    def side_effect(url: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(url)
        if "api.github.com/user" in str(url) and "repos" not in str(url):
            return mock_user_response
        if "api.github.com/user/repos" in str(url):
            if len(calls) == 2:
                return mock_repos_response
            return mock_repos_empty
        msg = f"Unexpected URL: {url}"
        raise ValueError(msg)

    with patch("httpx.AsyncClient.get", side_effect=side_effect):
        repos = await get_repositories(owner=owner, token=token)
        assert repos == ["test-owner/repo-priv"]
        assert len(calls) == 2
        assert "user/repos?affiliation=owner" in str(calls[1])


@pytest.mark.asyncio
async def test_get_repositories_other_owner(github_token: str) -> None:
    """Verify that get_repositories probes /orgs/{owner}/repos first for other target owners."""
    owner = "other-owner"
    token = github_token
    mock_user_response = MagicMock()
    mock_user_response.status_code = 200
    mock_user_response.json.return_value = {"login": "test-owner"}
    mock_repos_response = MagicMock()
    mock_repos_response.status_code = 200
    mock_repos_response.json.return_value = [{"name": "repo-pub", "fork": False}]
    mock_repos_empty = MagicMock()
    mock_repos_empty.status_code = 200
    mock_repos_empty.json.return_value = []
    calls: list[Any] = []

    def side_effect(url: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(url)
        if "api.github.com/user" in str(url) and "repos" not in str(url):
            return mock_user_response
        if f"api.github.com/orgs/{owner}/repos" in str(url):
            if len(calls) == 2:
                return mock_repos_response
            return mock_repos_empty
        msg = f"Unexpected URL: {url}"
        raise ValueError(msg)

    with patch("httpx.AsyncClient.get", side_effect=side_effect):
        repos = await get_repositories(owner=owner, token=token)
        assert repos == [f"{owner}/repo-pub"]
        assert len(calls) == 2
        assert f"orgs/{owner}/repos?type=sources" in str(calls[1])


@pytest.mark.asyncio
async def test_get_repositories_user_endpoint_fails(github_token: str) -> None:
    """Verify get_repositories probes /orgs/{owner}/repos if /user identity probe fails with HTTP error."""
    owner = "test-owner"
    token = github_token
    mock_user_response = MagicMock()
    mock_user_response.status_code = 401
    mock_repos_response = MagicMock()
    mock_repos_response.status_code = 200
    mock_repos_response.json.return_value = [{"name": "repo-pub", "fork": False}]
    mock_repos_empty = MagicMock()
    mock_repos_empty.status_code = 200
    mock_repos_empty.json.return_value = []
    calls: list[Any] = []

    def side_effect(url: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(url)
        if "api.github.com/user" in str(url) and "repos" not in str(url):
            raise httpx_mod.HTTPStatusError(message="Unauthorized", request=MagicMock(), response=mock_user_response)
        if f"api.github.com/orgs/{owner}/repos" in str(url):
            if len(calls) == 2:
                return mock_repos_response
            return mock_repos_empty
        msg = f"Unexpected URL: {url}"
        raise ValueError(msg)

    with patch("httpx.AsyncClient.get", side_effect=side_effect):
        repos = await get_repositories(owner=owner, token=token)
        assert repos == [f"{owner}/repo-pub"]
        assert len(calls) == 2
        assert f"orgs/{owner}/repos?type=sources" in str(calls[1])


@pytest.mark.asyncio
async def test_get_repositories_scope_error_propagates(github_token: str) -> None:
    """Verify token scope errors (such as HTTP 403) are propagated up correctly."""
    owner = "test-owner"
    token = github_token

    def side_effect(_url: Any, *_args: Any, **_kwargs: Any) -> Never:
        msg = "Unauthorized/Bad Scope"
        raise GitHubAuthenticationError(msg)

    with (
        patch("httpx.AsyncClient.get", side_effect=side_effect),
        pytest.raises(GitHubAuthenticationError, match="Unauthorized/Bad Scope"),
    ):
        await get_repositories(owner=owner, token=token)


@pytest.mark.asyncio
async def test_get_repositories_user_repos_404_fallback(github_token: str) -> None:
    """Verify fallback behavior when fetching user repos results in 404."""
    owner = "test-owner"
    token = github_token
    mock_user_response = MagicMock()
    mock_user_response.status_code = 200
    mock_user_response.json.return_value = {"login": "test-owner"}
    mock_user_repos_404 = MagicMock()
    mock_user_repos_404.status_code = 404
    mock_user_repos_404.raise_for_status.side_effect = httpx_mod.HTTPStatusError(
        message="Not Found",
        request=MagicMock(),
        response=mock_user_repos_404,
    )
    mock_public_repos = MagicMock()
    mock_public_repos.status_code = 200
    mock_public_repos.json.return_value = [{"name": "public-repo", "fork": False}]
    mock_empty = MagicMock()
    mock_empty.status_code = 200
    mock_empty.json.return_value = []
    calls: list[Any] = []

    def side_effect(url: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(str(url))
        if "api.github.com/user" in str(url) and "repos" not in str(url):
            return mock_user_response
        if "api.github.com/user/repos" in str(url):
            raise httpx_mod.HTTPStatusError(message="Not Found", request=MagicMock(), response=mock_user_repos_404)
        if f"api.github.com/users/{owner}/repos" in str(url):
            if len(calls) == 3:
                return mock_public_repos
            return mock_empty
        msg = f"Unexpected URL: {url}"
        raise ValueError(msg)

    with patch("httpx.AsyncClient.get", side_effect=side_effect):
        repos = await get_repositories(owner=owner, token=token)
        assert repos == ["test-owner/public-repo"]
        assert len(calls) == 3
        assert "user/repos" in calls[1]
        assert "users/test-owner/repos" in calls[2]


@pytest.mark.asyncio
async def test_get_repositories_token_caching(github_token: str) -> None:
    """Verify that GitHubClient caches and reuses client headers based on the token."""
    owner = "test-owner"
    token = github_token
    mock_user_response = MagicMock()
    mock_user_response.status_code = 200
    mock_user_response.json.return_value = {"login": "test-owner"}
    mock_repos_response = MagicMock()
    mock_repos_response.status_code = 200
    mock_repos_response.json.return_value = [{"name": "repo-1", "fork": False}]
    calls: list[Any] = []

    def side_effect(url: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(str(url))
        if "api.github.com/user" in str(url) and "repos" not in str(url):
            return mock_user_response
        if "api.github.com/user/repos" in str(url):
            return mock_repos_response
        msg = f"Unexpected URL: {url}"
        raise ValueError(msg)

    with patch("httpx.AsyncClient.get", side_effect=side_effect):
        client = GitHubClient(token=token)
        try:
            repos_1 = await client.get_repositories(owner=owner)
            assert repos_1 == ["test-owner/repo-1"]
            assert len(calls) == 2
            assert "user" in calls[0]
            assert "user/repos" in calls[1]
            repos_2 = await client.get_repositories(owner=owner)
            assert repos_2 == ["test-owner/repo-1"]
            assert len(calls) == 3
            assert "user/repos" in calls[2]
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_run_agent_without_settings_validates_sandbox_requirements(github_token: str) -> None:
    """Direct run_agent() calls without pre-built settings must validate sandbox requirements in eager mode."""
    settings = make_settings(github_token=github_token)
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False) as mock_srt,
        patch("shutil.which", return_value=None),
    ):
        with pytest.raises(SystemExit) as exc_info:
            await run_agent(
                "test-owner",
                concurrency=1,
                max_attempts=3,
                repo="test-owner/repo",
                dry_run=True,
                verify_all=True,
            )
        assert exc_info.value.code == 1
        mock_srt.assert_called_once()


@pytest.mark.asyncio
async def test_run_agent_with_settings_and_no_sandbox_does_not_mutate_or_bypass(
    github_token: str,
) -> None:
    """Passing settings with no_sandbox=True + verify_all=True must exit(1) without mutating settings."""
    caller_settings = Settings(
        no_sandbox=False,
        gemini_api_key="placeholder",
        github_token=github_token,
    )
    with pytest.raises(SystemExit) as exc_info:
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo="test-owner/repo",
            verify_all=True,
            no_sandbox=True,
            settings=caller_settings,
        )
    assert exc_info.value.code == 1
    assert caller_settings.no_sandbox is False


@pytest.mark.asyncio
async def test_prepare_agent_environment_isolates_concurrent_workspaces(github_token: str) -> None:
    """Two runs for the same repo must get distinct workspaces without deleting each other."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder",
        no_sandbox=True,
    )

    ws1: str | None = None
    ws2: str | None = None
    try:
        ws1, _, _ = await _prepare_agent_environment("test-owner/same-repo", settings, dry_run=True)
        sentinel = Path(ws1) / "in-flight.txt"
        await asyncio.to_thread(sentinel.write_text, "run-1")

        ws2, _, _ = await _prepare_agent_environment("test-owner/same-repo", settings, dry_run=True)

        assert ws1 != ws2
        assert await asyncio.to_thread(Path(ws1).is_dir)
        assert await asyncio.to_thread(Path(ws2).is_dir)
        assert await asyncio.to_thread(sentinel.read_text) == "run-1"
    finally:
        for ws in (ws1, ws2):
            if ws:
                await asyncio.to_thread(shutil.rmtree, ws, True)


@pytest.mark.asyncio
async def test_prepare_agent_environment_cleans_up_workspace_on_setup_failure(
    github_token: str,
) -> None:
    """If create_run_command_tool fails, _prepare_agent_environment must remove the temp dir."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder",
        no_sandbox=False,
    )

    created: list[str] = []
    real_mkdtemp = tempfile.mkdtemp

    def tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        ws = str(real_mkdtemp(*args, **kwargs))
        created.append(ws)
        return ws

    with (
        patch("dependency_director.main.tempfile.mkdtemp", side_effect=tracking_mkdtemp),
        patch(
            "dependency_director.main.create_run_command_tool",
            side_effect=OSError("sandbox init failed"),
        ),
        pytest.raises(OSError, match="sandbox init failed"),
    ):
        await _prepare_agent_environment("test-owner/failing-repo", settings, dry_run=True)

    assert len(created) == 1
    assert not await asyncio.to_thread(Path(created[0]).exists)


@pytest.mark.asyncio
async def test_run_agent_for_repo_seeds_bot_prs_into_chat_prompt(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_agent_for_repo passes the pre-fetched bot PRs into the initial agent prompt."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )

    mock_agent_class.return_value.chat.assert_awaited_once()
    prompt_arg = mock_agent_class.return_value.chat.call_args[0][0]
    assert "Initial open bot PRs (JSON):\n```json\n" in prompt_arg
    assert '"number": 12' in prompt_arg
    assert '"base_ref": "main"' in prompt_arg

    stdout = capsys.readouterr().out
    assert "Agent Prompt:" not in stdout
    assert "dry-run" in stdout
    assert "Initial open bot PRs" not in stdout


@pytest.mark.asyncio
async def test_run_agent_for_repo_omits_prompt_boilerplate_and_dry_run_by_default(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default run_agent_for_repo omits Agent Prompt boilerplate and dry-run tag in header."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=False,
    )

    mock_agent_class.return_value.chat.assert_awaited_once()
    stdout = capsys.readouterr().out
    assert "test-owner/test-repo" in stdout
    assert "Agent Prompt:" not in stdout
    assert "dry-run" not in stdout
    assert "Hint:" not in stdout


@pytest.mark.asyncio
async def test_run_agent_for_repo_preserves_multiparagraph_hint_in_console_log(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-default hint is printed cleanly with multi-paragraph text intact and no prompt boilerplate."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        hint="First paragraph.\n\nSecond paragraph.",
    )

    mock_agent_class.return_value.chat.assert_awaited_once()
    stdout = capsys.readouterr().out
    assert "Agent Prompt:" not in stdout
    assert "💡 Hint: First paragraph.\n\nSecond paragraph." in stdout
    assert "Initial open bot PRs" not in stdout


@pytest.mark.asyncio
@patch("dependency_director.main.is_srt_available", return_value=True)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_worker_does_not_print_finished_on_failed_result(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    _mock_srt: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When run_agent_for_repo returns status='failed', worker must not print 'Finished'."""
    mock_get_repos.return_value = ["test-owner/broken-repo"]
    mock_run_agent_for_repo.return_value = RepoRunResult(
        repo="test-owner/broken-repo",
        status="failed",
        error="RuntimeError: model failed",
    )
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=True,
        )

    output = capsys.readouterr().out
    assert "✅" not in output
    assert "Finished processing" not in output
    assert "❌ [1/1] Failed processing repository: test-owner/broken-repo: RuntimeError: model failed" in output


@pytest.mark.asyncio
@patch("dependency_director.main.is_srt_available", return_value=True)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_multi_repo_progress_compact_skip_and_summary_panel(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    _mock_srt: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify [i/N] prefixes, compact idle-repo lines, empty-message errors, and rollup summary."""
    mock_get_repos.return_value = [
        "test-owner/repo-ok",
        "test-owner/repo-idle",
        "test-owner/repo-partial-fail",
        "test-owner/repo-timeout",
    ]
    mock_run_agent_for_repo.side_effect = [
        RepoRunResult(
            repo="test-owner/repo-ok",
            status="completed",
            usage=TokenUsage(
                input_tokens=1_000,
                cached_tokens=400,
                output_tokens=250,
                thinking_tokens=100,
                total_tokens=1_250,
            ),
            used_agent=True,
        ),
        RepoRunResult(repo="test-owner/repo-idle", status="no_prs"),
        RepoRunResult(
            repo="test-owner/repo-partial-fail",
            status="failed",
            usage=TokenUsage(
                input_tokens=300,
                cached_tokens=100,
                output_tokens=75,
                thinking_tokens=25,
                total_tokens=375,
            ),
            error="RuntimeError: mid-run failure",
            used_agent=True,
        ),
        httpx_mod.ReadTimeout(""),
    ]
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=True,
        )

    output = capsys.readouterr().out
    assert "Starting processing for repository" not in output
    assert "✅ [1/4] Finished processing for repository: test-owner/repo-ok" in output
    assert "⏭ [2/4] test-owner/repo-idle — no open bot PRs" in output
    assert "Open Pull Requests (Initial List)" not in output
    assert (
        "❌ [3/4] Failed processing repository: test-owner/repo-partial-fail: RuntimeError: mid-run failure" in output
    )
    assert "❌ [4/4] Error processing repository test-owner/repo-timeout: ReadTimeout" in output

    # Final rollup summary panel (sums both completed and partial-fail token spend)
    assert "Run Summary — test-owner" in output
    assert "4 scanned, 1 completed, 1 idle, 2 failed" in output
    assert "Input: 1,300 (Cached: 500)" in output
    assert "Output: 325 (Thinking: 125)" in output
    assert "Total: 1,625" in output
    assert "Duration" in output
    assert "test-owner/repo-partial-fail, test-owner/repo-timeout" in output


def _assert_repo_result_matches(actual: RepoRunResult, expected: RepoRunResult) -> None:
    """Assert RepoRunResult matches expected fields and carries a non-negative duration."""
    assert actual.duration_seconds is not None and actual.duration_seconds >= 0.0
    assert actual._replace(duration_seconds=None) == expected


@pytest.mark.asyncio
async def test_run_agent_failed_worker_duration_excludes_semaphore_wait() -> None:
    """A queued repo that raises after acquiring the semaphore must not include wait time."""
    clock = [10.0]
    captured_results: list[RepoRunResult] = []
    entered_first = asyncio.Event()
    release_first = asyncio.Event()

    async def fake_run_repo(repo: str, *_args: Any, **_kwargs: Any) -> RepoRunResult:
        if repo.endswith("/r1"):
            entered_first.set()
            await release_first.wait()
            return RepoRunResult(repo=repo, status="completed", duration_seconds=50.0)
        clock[0] += 0.2
        msg = "boom"
        raise RuntimeError(msg)

    async def advance_clock_once_blocked() -> None:
        await entered_first.wait()
        clock[0] = 60.0
        release_first.set()

    def capture_summary(_console: Any, _owner: str, results: list[RepoRunResult], **_kwargs: Any) -> None:
        captured_results.extend(results)

    with (
        patch("dependency_director.main.get_repositories", AsyncMock(return_value=["org/r1", "org/r2"])),
        patch("dependency_director.main.run_agent_for_repo", side_effect=fake_run_repo),
        patch("dependency_director.main.render_run_summary", side_effect=capture_summary),
        patch("dependency_director.main.time.perf_counter", side_effect=lambda: clock[0]),
    ):
        await asyncio.gather(
            run_agent(
                "org",
                concurrency=1,
                max_attempts=3,
                settings=make_settings(),
                sandbox_validated=True,
            ),
            advance_clock_once_blocked(),
        )

    failed = next(r for r in captured_results if r.repo == "org/r2")
    assert failed.status == "failed"
    assert failed.duration_seconds == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_run_agent_for_repo_returns_structured_results(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify run_agent_for_repo returns RepoRunResult for no_prs, failed, and completed runs."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    # 1. no_prs with quiet_no_prs=True suppresses verbose header
    with patch("dependency_director.github_client.GitHubClient.list_open_prs", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = []
        res_idle = await run_agent_for_repo(
            repo="test-owner/idle",
            settings=settings,
            max_attempts=3,
            quiet_no_prs=True,
        )
    _assert_repo_result_matches(res_idle, RepoRunResult(repo="test-owner/idle", status="no_prs"))
    assert "Open Pull Requests (Initial List)" not in capsys.readouterr().out

    # 2. failed when agent.chat raises (preserving partial token spend)
    usage = mock_agent_class.return_value.conversation.total_usage
    usage.prompt_token_count = 120
    usage.cached_content_token_count = 40
    usage.candidates_token_count = 30
    usage.thoughts_token_count = 10
    usage.total_token_count = 150
    mock_agent_class.return_value.chat = AsyncMock(side_effect=httpx_mod.ReadTimeout(""))
    res_failed = await run_agent_for_repo(
        repo="test-owner/fail",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    _assert_repo_result_matches(
        res_failed,
        RepoRunResult(
            repo="test-owner/fail",
            status="failed",
            usage=TokenUsage(
                input_tokens=120,
                cached_tokens=40,
                output_tokens=30,
                thinking_tokens=10,
                total_tokens=150,
            ),
            error="ReadTimeout",
            used_agent=True,
        ),
    )

    # 3. completed with token counts
    response = MagicMock()
    response.chunks = _no_chunks()
    mock_agent_class.return_value.chat = AsyncMock(return_value=response)
    usage.prompt_token_count = 500
    usage.cached_content_token_count = 200
    usage.candidates_token_count = 150
    usage.thoughts_token_count = 50
    usage.total_token_count = 650

    res_ok = await run_agent_for_repo(
        repo="test-owner/ok",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    _assert_repo_result_matches(
        res_ok,
        RepoRunResult(
            repo="test-owner/ok",
            status="completed",
            usage=TokenUsage(
                input_tokens=500,
                cached_tokens=200,
                output_tokens=150,
                thinking_tokens=50,
                total_tokens=650,
            ),
            used_agent=True,
        ),
    )


@pytest.mark.asyncio
async def test_run_agent_for_repo_returns_incomplete_on_early_stop_or_sdk_issues(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """Verify run_agent_for_repo returns status='incomplete' when stopped early or SDK issues occur."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    # 1. Early stop_reason
    early_response = MagicMock()
    early_response.chunks = _no_chunks()
    early_response.stop_reason = types.StopReason.MAX_TOOL_CALLS_EXCEEDED
    mock_agent_class.return_value.chat = AsyncMock(return_value=early_response)

    res_early = await run_agent_for_repo(
        repo="test-owner/early-stop",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    assert res_early.status == "incomplete"

    # 2. SDK-logged warning without early stop_reason
    async def _chat_with_sdk_warning(_prompt: str) -> MagicMock:
        logging.getLogger().warning("System step error (HTTP 0): loop detected")
        resp = MagicMock()
        resp.chunks = _no_chunks()
        resp.stop_reason = types.StopReason.UNSPECIFIED
        return resp

    mock_agent_class.return_value.chat = AsyncMock(side_effect=_chat_with_sdk_warning)
    res_logged = await run_agent_for_repo(
        repo="test-owner/sdk-warn",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    assert res_logged.status == "incomplete"


@pytest.mark.asyncio
@patch("dependency_director.main.is_srt_available", return_value=True)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_worker_and_summary_report_incomplete_runs(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    _mock_srt: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Incomplete runs must print a yellow warning instead of 'Finished' and appear in the summary."""
    mock_get_repos.return_value = ["test-owner/repo-partial"]
    mock_run_agent_for_repo.return_value = RepoRunResult(
        repo="test-owner/repo-partial",
        status="incomplete",
        usage=TokenUsage(input_tokens=400, cached_tokens=100, output_tokens=80, thinking_tokens=20, total_tokens=480),
    )
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=True,
        )

    output = capsys.readouterr().out
    assert "✅" not in output
    assert "⚠️  [1/1] Finished with warnings (incomplete): test-owner/repo-partial" in output
    assert "1 incomplete" in output
    assert "Incomplete" in output
    assert "test-owner/repo-partial" in output
    assert "Input: 400 (Cached: 100)" in output
    assert "Total: 480" in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_skips_agent_and_workspace(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Pure-GREEN fast path merges all PRs with 0 Agent instantiations and 0 workspace creation."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    with (
        patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock, return_value=[]),
        patch("dependency_director.main._prepare_agent_environment", new_callable=AsyncMock) as mock_prepare,
    ):
        result = await run_agent_for_repo(
            repo="test-owner/green-repo",
            settings=settings,
            max_attempts=3,
            dry_run=False,
        )

    _assert_repo_result_matches(
        result,
        RepoRunResult(
            repo="test-owner/green-repo",
            status="completed",
            usage=TokenUsage(),
            pr_counts=PrCounts(merged=len(settings.bots)),
            handled_prs=tuple(
                HandledPr(repo="test-owner/green-repo", number=12 + i, outcome="merged")
                for i in range(len(settings.bots))
            ),
            used_agent=False,
        ),
    )
    mock_agent_class.assert_not_called()
    mock_prepare.assert_not_awaited()
    output = capsys.readouterr().out
    assert "Fast-path merged all green PRs for test-owner/green-repo (0 LLM tokens)." in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_counts_rebased_prs_separately_from_merged(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real fast-path execution through run_agent_for_repo tallies rebased PRs separately from merged."""
    from dependency_director.fast_path import try_merge_green_prs_fast_path as real_fast_path
    from dependency_director.schemas import PrStatus, PullRequest

    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    pr1 = PullRequest.model_validate(
        {"number": 1, "title": "bump a", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )
    pr2 = PullRequest.model_validate(
        {"number": 2, "title": "bump b", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )
    status1 = PrStatus(
        pr_number=1,
        title="bump a",
        head_sha="sha-1",
        head_ref="dependabot/a",
        base_ref="main",
        mergeable=True,
        mergeable_state="clean",
        ci_status="GREEN",
        merge_status="CLEAN",
        checks=[],
    )
    status2 = PrStatus(
        pr_number=2,
        title="bump b",
        head_sha="sha-2",
        head_ref="dependabot/b",
        base_ref="main",
        mergeable=False,
        mergeable_state="dirty",
        ci_status="GREEN",
        merge_status="CONFLICT",
        checks=[],
    )
    bot_commits = [
        {
            "sha": "bot-sha",
            "author": {"login": "dependabot[bot]"},
            "commit": {"author": {"date": "2026-06-02T00:00:00Z"}, "committer": {"date": "2026-06-02T00:00:00Z"}},
        },
    ]

    with (
        patch("dependency_director.main.try_merge_green_prs_fast_path", side_effect=real_fast_path),
        patch("dependency_director.github_client.GitHubClient.list_open_prs", AsyncMock(return_value=[pr1, pr2])),
        patch("dependency_director.fast_path._check_ci", AsyncMock(side_effect=[status1, status2])),
        patch(
            "dependency_director.github_client.GitHubClient.get_pr_author", AsyncMock(return_value="dependabot[bot]")
        ),
        patch("dependency_director.github_client.GitHubClient.merge_pr", AsyncMock(return_value={"message": "ok"})),
        patch("dependency_director.github_client.GitHubClient.list_pr_commits", AsyncMock(return_value=bot_commits)),
        patch("dependency_director.github_client.GitHubClient.list_issue_comments", AsyncMock(return_value=[])),
        patch("dependency_director.github_client.GitHubClient.comment_on_pr", AsyncMock(return_value={"id": 1})),
    ):
        result = await run_agent_for_repo(
            repo="test-owner/rebased-repo",
            settings=settings,
            max_attempts=3,
            dry_run=False,
        )

    assert result.status == "completed"
    assert result.pr_counts == PrCounts(merged=1, rebased=1)
    mock_agent_class.assert_not_called()
    output = capsys.readouterr().out
    assert "Fast-path handled all PRs for test-owner/rebased-repo (0 LLM tokens)." in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_dry_run_rebase_completion_message(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dry-run fast path that simulates a rebase reports handling all PRs without counting outcomes."""
    from dependency_director.schemas import PullRequest

    settings = make_settings(github_token=github_token, gemini_api_key="placeholder-key")
    pr1 = PullRequest.model_validate(
        {"number": 1, "title": "bump a", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )

    async def fake_fast_path(*_args: Any, outcomes: dict[int, Any] | None = None, **_kwargs: Any) -> list[Any]:
        if outcomes is not None:
            outcomes[1] = "rebased"
        return []

    with (
        patch("dependency_director.github_client.GitHubClient.list_open_prs", AsyncMock(return_value=[pr1])),
        patch("dependency_director.main.try_merge_green_prs_fast_path", side_effect=fake_fast_path),
    ):
        result = await run_agent_for_repo(
            repo="test-owner/conflict-repo",
            settings=settings,
            max_attempts=3,
            dry_run=True,
        )

    assert result.status == "completed"
    assert result.pr_counts == PrCounts()
    mock_agent_class.assert_not_called()
    output = capsys.readouterr().out
    assert "[DRY-RUN] Fast-path simulated handling all PRs for test-owner/conflict-repo (0 LLM tokens)." in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_dry_run_completion_message(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dry-run fast path reports simulated merge completion rather than claiming PRs were merged."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    with patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock, return_value=[]):
        result = await run_agent_for_repo(
            repo="test-owner/green-repo",
            settings=settings,
            max_attempts=3,
            dry_run=True,
        )

    _assert_repo_result_matches(
        result,
        RepoRunResult(
            repo="test-owner/green-repo",
            status="completed",
            usage=TokenUsage(),
            pr_counts=PrCounts(),
        ),
    )
    mock_agent_class.assert_not_called()
    output = capsys.readouterr().out
    assert "[DRY-RUN] Fast-path simulated merging all green PRs for test-owner/green-repo (0 LLM tokens)." in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_suppresses_banner_in_multi_repo_scan(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In multi-repo scans (progress_prefix set), omit the redundant ✨ banner before the worker line."""
    settings = make_settings(github_token=github_token)

    with patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock, return_value=[]):
        result = await run_agent_for_repo(
            repo="test-owner/green-repo",
            settings=settings,
            max_attempts=3,
            dry_run=True,
            progress_prefix="[1/3]",
        )

    assert result.status == "completed"
    mock_agent_class.assert_not_called()
    output = capsys.readouterr().out
    assert "✨" not in output
    assert "Fast-path" not in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_fast_path_partial_handoff_seeds_only_remaining_prs(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """When fast path stops mid-sequence, only remaining PRs are seeded into the LLM agent prompt."""
    from dependency_director.schemas import PullRequest

    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    pr1 = PullRequest.model_validate(
        {"number": 1, "title": "bump a", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )
    pr2 = PullRequest.model_validate(
        {"number": 2, "title": "bump b", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )
    pr3 = PullRequest.model_validate(
        {"number": 3, "title": "bump c", "user": {"login": "dependabot[bot]"}, "base": {"ref": "main"}},
    )

    async def _agent_chunks() -> AsyncGenerator[Any]:
        yield types.Text(text="✓ #2 fixed and pushed\n⏭ #3 skipped (rebase requested)\n", step_index=0)

    mock_response = MagicMock()
    mock_response.chunks = _agent_chunks()
    mock_response.stop_reason = types.StopReason.UNSPECIFIED
    mock_agent_class.return_value.chat.return_value = mock_response

    with (
        patch("dependency_director.github_client.GitHubClient.list_open_prs", new_callable=AsyncMock) as mock_list,
        patch(
            "dependency_director.main.try_merge_green_prs_fast_path",
            new_callable=AsyncMock,
            return_value=[pr2, pr3],
        ),
    ):
        mock_list.return_value = [pr1, pr2, pr3]
        result = await run_agent_for_repo(
            repo="test-owner/partial-repo",
            settings=settings,
            max_attempts=3,
            dry_run=False,
        )

    mock_agent_class.return_value.chat.assert_awaited_once()
    prompt_arg = mock_agent_class.return_value.chat.call_args[0][0]
    assert '"number": 1' not in prompt_arg
    assert '"number": 2' in prompt_arg
    assert '"number": 3' in prompt_arg
    assert result.pr_counts == PrCounts(merged=1, fixed=1, rebased=1, skipped=0)


@pytest.mark.asyncio
async def test_run_agent_for_repo_dry_run_does_not_count_agent_outcomes(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """In dry-run mode, simulated agent completion lines are excluded from pr_counts."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    async def _agent_chunks() -> AsyncGenerator[Any]:
        yield types.Text(text="✓ #2 merged\n", step_index=0)

    mock_response = MagicMock()
    mock_response.chunks = _agent_chunks()
    mock_response.stop_reason = types.StopReason.UNSPECIFIED
    mock_agent_class.return_value.chat.return_value = mock_response

    result = await run_agent_for_repo(
        repo="test-owner/dry-run-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )

    assert result.status == "completed"
    assert result.pr_counts == PrCounts()


@pytest.mark.asyncio
async def test_run_agent_for_repo_preserves_partial_agent_outcomes_on_stream_error(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """Agent PR outcomes flushed before a mid-stream error are preserved in the failed result."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    async def _failing_chunks() -> AsyncGenerator[Any]:
        yield types.Text(text="✓ #2 fixed and pushed\n", step_index=0)
        yield types.ToolCall(name="get_pr_status", args={"pr_number": 3.0})
        msg = "stream interrupted"
        raise RuntimeError(msg)

    mock_response = MagicMock()
    mock_response.chunks = _failing_chunks()
    mock_response.stop_reason = types.StopReason.UNSPECIFIED
    mock_agent_class.return_value.chat.return_value = mock_response

    result = await run_agent_for_repo(
        repo="test-owner/error-repo",
        settings=settings,
        max_attempts=3,
        dry_run=False,
    )

    assert result.status == "failed"
    assert result.pr_counts.fixed == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {"verify_all": True},
        {"hint": "skip PR #5"},
    ],
)
async def test_run_agent_for_repo_bypasses_fast_path_for_verify_all_and_hint(
    mock_agent_class: MagicMock,
    github_token: str,
    extra_kwargs: dict[str, Any],
) -> None:
    """--verify-all and --hint must bypass the deterministic fast path and spawn the LLM agent."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
        no_sandbox=True,
    )

    with patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock) as mock_fast:
        await run_agent_for_repo(
            repo="test-owner/bypass-repo",
            settings=settings,
            max_attempts=3,
            dry_run=True,
            **extra_kwargs,
        )

    mock_fast.assert_not_awaited()
    mock_agent_class.return_value.chat.assert_awaited_once()


@pytest.mark.asyncio
@patch("dependency_director.main.is_srt_available", return_value=True)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_pads_progress_indices_and_skips_idle_repos_in_one_line(
    mock_get_repos: MagicMock,
    mock_run_agent_for_repo: MagicMock,
    _mock_srt: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-repo worker right-aligns [ 1/12] indices and emits a single line for idle repos."""
    repos = [f"test-owner/repo-{i}" for i in range(1, 13)]
    mock_get_repos.return_value = repos
    mock_run_agent_for_repo.side_effect = lambda r, *_args, **_kwargs: RepoRunResult(repo=r, status="no_prs")
    settings = make_settings(github_token=github_token)
    with patch("dependency_director.main.Settings", return_value=settings):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo=None,
            dry_run=True,
        )

    output = capsys.readouterr().out
    assert "Starting processing" not in output
    assert "⏭ [ 1/12] test-owner/repo-1 — no open bot PRs" in output
    assert "⏭ [ 9/12] test-owner/repo-9 — no open bot PRs" in output
    assert "⏭ [10/12] test-owner/repo-10 — no open bot PRs" in output
    assert "⏭ [12/12] test-owner/repo-12 — no open bot PRs" in output
    first_call_kwargs = mock_run_agent_for_repo.call_args_list[0].kwargs
    assert first_call_kwargs["progress_prefix"] == "[ 1/12]"
    assert first_call_kwargs["repo_label"] is None


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock)
async def test_run_agent_echoes_visibility_and_dry_run_in_summary(
    mock_get_repos: MagicMock,
    mock_run_repo: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-repo output echoes active visibility in the count line and Run Summary title."""
    mock_get_repos.return_value = ["test-owner/priv-a"]
    mock_run_repo.return_value = RepoRunResult(repo="test-owner/priv-a", status="completed")
    settings = make_settings(visibility="private")
    await run_agent(
        "test-owner",
        concurrency=1,
        max_attempts=3,
        dry_run=True,
        settings=settings,
        sandbox_validated=True,
    )
    output = capsys.readouterr().out
    assert "Found 1 private repositories to process with concurrency=1." in output
    assert "Run Summary — test-owner (private · dry-run)" in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings_visibility", "cli_visibility", "expected"),
    [
        ("public", None, "public"),
        ("public", "all", "all"),
        ("all", "private", "private"),
    ],
)
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock, return_value=[])
async def test_run_agent_visibility_precedence(
    mock_get_repos: MagicMock,
    _mock_run_repo: MagicMock,
    settings_visibility: RepoVisibility,
    cli_visibility: RepoVisibility | None,
    expected: RepoVisibility,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --visibility overrides settings.visibility, including --visibility all."""
    settings = make_settings(visibility=settings_visibility)
    await run_agent(
        "test-owner",
        concurrency=1,
        max_attempts=3,
        visibility=cli_visibility,
        settings=settings,
        sandbox_validated=True,
    )
    mock_get_repos.assert_called_once_with("test-owner", "placeholder", visibility=expected)
    output = capsys.readouterr().out
    if expected == "all":
        assert "Fetching repositories for owner 'test-owner'" in output
        assert "No active repositories found" in output
    else:
        assert f"Fetching {expected} repositories for owner 'test-owner'" in output
        assert f"No active {expected} repositories found" in output


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["private", "internal"])
async def test_run_agent_missing_token_fails_fast_for_non_public_visibility(
    visibility: RepoVisibility,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Filtering for private or internal repos without GITHUB_TOKEN exits with code 1."""
    settings = make_settings(github_token="")
    with pytest.raises(SystemExit) as exc_info:
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            visibility=visibility,
            settings=settings,
            sandbox_validated=True,
        )
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert f"GITHUB_TOKEN is required when filtering for '{visibility}' repositories" in captured.err
    assert captured.out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["all", "public"])
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main.get_repositories", new_callable=AsyncMock, return_value=[])
async def test_run_agent_missing_token_warns_for_all_and_public(
    mock_get_repos: MagicMock,
    _mock_run_repo: MagicMock,
    visibility: RepoVisibility,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing GITHUB_TOKEN only warns when filtering for all or public repos."""
    settings = make_settings(github_token="")
    await run_agent(
        "test-owner",
        concurrency=1,
        max_attempts=3,
        visibility=visibility,
        settings=settings,
        sandbox_validated=True,
    )
    mock_get_repos.assert_called_once_with("test-owner", "", visibility=visibility)
    assert "GITHUB_TOKEN is not set" in capsys.readouterr().err


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main._validate_repo_accessibility", new_callable=AsyncMock)
async def test_run_agent_single_repo_skips_on_visibility_mismatch(
    mock_validate_repo: MagicMock,
    mock_run_repo: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-repo target is skipped cleanly when its visibility does not match the filter."""
    mock_validate_repo.return_value = RepositoryPayload.model_validate({"name": "repo", "visibility": "private"})
    settings = make_settings(visibility="public")
    await run_agent(
        "test-owner",
        concurrency=1,
        max_attempts=3,
        repo="test-owner/repo",
        settings=settings,
        sandbox_validated=True,
    )
    mock_run_repo.assert_not_awaited()
    assert "Skipping test-owner/repo — visibility is 'private' (filter: 'public')" in capsys.readouterr().out


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main._validate_repo_accessibility", new_callable=AsyncMock)
async def test_run_agent_single_repo_runs_on_visibility_match(
    mock_validate_repo: MagicMock,
    mock_run_repo: MagicMock,
) -> None:
    """Single-repo target proceeds when its visibility matches the filter."""
    mock_validate_repo.return_value = RepositoryPayload.model_validate({"name": "repo", "visibility": "private"})
    settings = make_settings(visibility="private")
    await run_agent(
        "test-owner",
        concurrency=1,
        max_attempts=3,
        repo="test-owner/repo",
        settings=settings,
        sandbox_validated=True,
    )
    mock_run_repo.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_concurrency", [0, -1])
async def test_run_agent_rejects_non_positive_concurrency(bad_concurrency: int) -> None:
    """run_agent fails fast when concurrency < 1."""
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        await run_agent(
            "test-owner",
            concurrency=bad_concurrency,
            max_attempts=3,
            settings=make_settings(),
            sandbox_validated=True,
        )


@pytest.mark.asyncio
@patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock)
@patch("dependency_director.main._validate_repo_accessibility", new_callable=AsyncMock)
async def test_run_agent_single_repo_unhandled_error_exits_cleanly(
    mock_validate_repo: MagicMock,
    mock_run_repo: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unhandled error in single-repo run_agent prints concisely on stderr and exits 1."""
    mock_validate_repo.return_value = RepositoryPayload.model_validate({"name": "repo", "visibility": "public"})
    mock_run_repo.side_effect = RuntimeError("boom")
    with pytest.raises(SystemExit) as exc_info:
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            repo="test-owner/repo",
            settings=make_settings(),
            sandbox_validated=True,
        )
    assert exc_info.value.code == 1
    assert "RuntimeError: boom" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_run_agent_for_repo_resets_current_repo_context(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """current_repo ContextVar is restored after run_agent_for_repo completes."""
    from dependency_director.logging_config import current_repo

    _ = mock_agent_class
    assert current_repo.get() == ""
    settings = make_settings(github_token=github_token, gemini_api_key="placeholder-key")
    await run_agent_for_repo(repo="test-owner/test-repo", settings=settings, max_attempts=1, dry_run=True)
    assert current_repo.get() == ""


@pytest.mark.asyncio
async def test_run_agent_collapses_idle_repos_and_shares_single_github_client(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-repo discovery shares one GitHubClient, collapses idle repos, and omits redundant fast-path footers."""
    from dependency_director.schemas import PullRequest

    pr_active = PullRequest.model_validate(
        {
            "number": 206,
            "title": "bump deps",
            "html_url": "https://github.com/test-owner/active/pull/206",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    mock_client = MagicMock(spec=GitHubClient)

    async def fake_list_open_prs(_owner: str, repo_name: str) -> list[PullRequest]:
        return [pr_active] if repo_name == "active" else []

    mock_client.list_open_prs = AsyncMock(side_effect=fake_list_open_prs)
    mock_client.close = AsyncMock()

    settings = make_settings(github_token=github_token, gemini_api_key="")
    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client) as mock_cls,
        patch(
            "dependency_director.main.get_repositories",
            new_callable=AsyncMock,
            return_value=["test-owner/idle-1", "test-owner/active", "test-owner/idle-2"],
        ),
        patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock, return_value=[]),
        patch("dependency_director.main.is_srt_available", return_value=False) as mock_srt,
    ):
        results = await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            dry_run=False,
            settings=settings,
            sandbox_validated=True,
        )

    assert [r.status for r in results] == ["no_prs", "completed", "no_prs"]
    assert mock_cls.call_count == 1
    mock_client.close.assert_awaited_once()
    mock_srt.assert_not_called()

    output = capsys.readouterr().out
    assert "Initializing dependency-director (live · auto-merge: off)" in output
    assert "Found 1 repositories with open bot PRs (2 idle of 3) — processing with concurrency=1." in output
    assert "— no open bot PRs" not in output
    assert "Finished processing for repository: test-owner/active" not in output
    assert "3 scanned, 1 completed, 2 idle, 0 failed" in output
    assert "active#206" in output
    assert "0 (fast path only)" in output


@pytest.mark.asyncio
async def test_run_agent_all_repos_idle_prints_concise_summary(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When discovery finds zero open bot PRs across all repos, print one concise message and summary."""
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.list_open_prs = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()
    settings = make_settings(github_token=github_token, gemini_api_key="")
    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch(
            "dependency_director.main.get_repositories",
            new_callable=AsyncMock,
            return_value=["test-owner/a", "test-owner/b"],
        ),
    ):
        results = await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            visibility="public",
            settings=settings,
            sandbox_validated=True,
        )

    assert [r.status for r in results] == ["no_prs", "no_prs"]
    mock_client.close.assert_awaited_once()
    output = capsys.readouterr().out
    assert "No open bot PRs found across 2 public repositories." in output
    assert "2 scanned, 0 completed, 2 idle, 0 failed" in output
    assert "(fast path only)" not in output


@pytest.mark.asyncio
async def test_run_agent_lazy_prereqs_isolate_failure_on_agent_fallback(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fast-path repos still succeed while an agent-fallback repo fails cleanly when GEMINI_API_KEY is missing."""
    from dependency_director.schemas import PullRequest

    pr_green = PullRequest.model_validate(
        {
            "number": 10,
            "title": "green bump",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    pr_red = PullRequest.model_validate(
        {
            "number": 20,
            "title": "red bump",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.list_open_prs = AsyncMock(
        side_effect=lambda _o, r: [pr_green] if r == "green-repo" else [pr_red],
    )
    mock_client.close = AsyncMock()

    async def fast_path_side_effect(
        _owner: str,
        repo_name: str,
        bot_prs: list[PullRequest],
        *_args: Any,
        **_kwargs: Any,
    ) -> list[PullRequest]:
        return [] if repo_name == "green-repo" else list(bot_prs)

    settings = make_settings(github_token=github_token, gemini_api_key="")
    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch(
            "dependency_director.main.get_repositories",
            new_callable=AsyncMock,
            return_value=["test-owner/green-repo", "test-owner/red-repo"],
        ),
        patch("dependency_director.main.try_merge_green_prs_fast_path", side_effect=fast_path_side_effect),
    ):
        results = await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            settings=settings,
            sandbox_validated=True,
        )

    assert [r.status for r in results] == ["completed", "failed"]
    assert "GEMINI_API_KEY is required" in results[1].error
    captured = capsys.readouterr()
    assert "GEMINI_API_KEY is required" in captured.err
    assert "2 scanned, 1 completed, 0 idle, 1 failed" in captured.out


@pytest.mark.asyncio
async def test_run_agent_eager_mode_validates_api_keys_even_when_sandbox_validated(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Direct run_agent(..., verify_all=True, sandbox_validated=True) must still validate API keys before GitHub."""
    settings = make_settings(github_token=github_token, gemini_api_key="")
    with (
        patch("dependency_director.main.get_repositories", new_callable=AsyncMock) as mock_get_repos,
        pytest.raises(SystemExit) as exc_info,
    ):
        await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            verify_all=True,
            settings=settings,
            sandbox_validated=True,
        )
    assert exc_info.value.code == 1
    assert "GEMINI_API_KEY is required" in capsys.readouterr().err
    mock_get_repos.assert_not_awaited()


@pytest.mark.asyncio
async def test_discover_open_bot_prs_returns_named_records_and_excludes_semaphore_wait() -> None:
    """discover_open_bot_prs returns RepoDiscovery NamedTuples whose duration excludes semaphore wait."""
    from dependency_director.scan import RepoDiscovery, discover_open_bot_prs

    clock = [10.0]
    entered_first = asyncio.Event()
    release_first = asyncio.Event()

    async def fake_check(owner: str, repo_name: str, _client: GitHubClient, _bots: Any) -> list[Any]:
        _ = owner
        if repo_name == "r1":
            entered_first.set()
            await release_first.wait()
            return []
        clock[0] += 0.25
        return []

    async def advance_clock() -> None:
        await entered_first.wait()
        clock[0] = 60.0
        release_first.set()

    mock_client = MagicMock(spec=GitHubClient)
    with patch("dependency_director.scan.time.perf_counter", side_effect=lambda: clock[0]):
        discovered, _ = await asyncio.gather(
            discover_open_bot_prs(
                ["org/r1", "org/r2"],
                mock_client,
                make_settings().bots,
                concurrency=1,
                check_open_prs_fn=fake_check,
            ),
            advance_clock(),
        )

    assert all(isinstance(item, RepoDiscovery) for item in discovered)
    r2 = next(item for item in discovered if item.repo == "org/r2")
    assert r2.bot_prs == []
    assert r2.error is None
    assert r2.duration_seconds == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_run_agent_isolates_discovery_error_and_reports_in_summary(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A discovery exception on one repo is isolated while sibling repos succeed and summary records it as failed."""
    from dependency_director.schemas import PullRequest

    pr_ok = PullRequest.model_validate(
        {
            "number": 5,
            "title": "bump deps",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    mock_client = MagicMock(spec=GitHubClient)

    async def list_prs_side_effect(_owner: str, repo_name: str) -> list[PullRequest]:
        if repo_name == "ok-repo":
            return [pr_ok]
        if repo_name == "broken-repo":
            msg = "403 forbidden"
            raise RuntimeError(msg)
        return []

    mock_client.list_open_prs = AsyncMock(side_effect=list_prs_side_effect)
    mock_client.close = AsyncMock()
    settings = make_settings(github_token=github_token, gemini_api_key="")

    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch(
            "dependency_director.main.get_repositories",
            new_callable=AsyncMock,
            return_value=["test-owner/ok-repo", "test-owner/broken-repo", "test-owner/idle-repo"],
        ),
        patch("dependency_director.main.try_merge_green_prs_fast_path", new_callable=AsyncMock, return_value=[]),
    ):
        results = await run_agent(
            "test-owner",
            concurrency=1,
            max_attempts=3,
            settings=settings,
            sandbox_validated=True,
        )

    assert [r.status for r in results] == ["completed", "failed", "no_prs"]
    assert results[1].error == "RuntimeError: 403 forbidden"
    output = capsys.readouterr().out
    assert "❌ Error scanning repository test-owner/broken-repo: RuntimeError: 403 forbidden" in output
    assert "3 scanned, 1 completed, 1 idle, 1 failed" in output
    assert "test-owner/broken-repo" in output
    assert "(fast path only)" not in output


@pytest.mark.asyncio
async def test_run_agent_concurrent_lazy_srt_failure_probes_and_reports_once(
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under concurrency > 1, lazy srt validation probes and prints its diagnostic error only once."""
    from dependency_director.schemas import PullRequest

    both_ready = asyncio.Barrier(2)

    async def synchronized_fast_path(
        _owner: str,
        _repo: str,
        bot_prs: list[PullRequest],
        *_args: Any,
        **_kwargs: Any,
    ) -> list[PullRequest]:
        await both_ready.wait()
        return list(bot_prs)

    pr_red = PullRequest.model_validate(
        {
            "number": 9,
            "title": "red bump",
            "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"},
        },
    )
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.list_open_prs = AsyncMock(return_value=[pr_red])
    mock_client.close = AsyncMock()
    settings = make_settings(github_token=github_token, gemini_api_key="placeholder-key")

    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch(
            "dependency_director.main.get_repositories",
            new_callable=AsyncMock,
            return_value=["test-owner/red-a", "test-owner/red-b"],
        ),
        patch("dependency_director.main.try_merge_green_prs_fast_path", side_effect=synchronized_fast_path),
        patch("dependency_director.main.is_srt_available", return_value=False) as mock_srt,
        patch("shutil.which", return_value=None),
    ):
        results = await run_agent(
            "test-owner",
            concurrency=2,
            max_attempts=3,
            settings=settings,
            sandbox_validated=True,
        )

    assert [r.status for r in results] == ["failed", "failed"]
    assert all("sandbox-runtime (srt) is not available" in r.error for r in results)
    mock_srt.assert_called_once()
    captured = capsys.readouterr()
    assert captured.err.count("sandbox-runtime (srt) is not available") == 1
    assert "2 scanned, 0 completed, 0 idle, 2 failed" in captured.out

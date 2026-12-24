"""Tests for PR status tools and check suites in dependency-director."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx as httpx_mod
import pytest

from dependency_director.config import DEFAULT_BOTS, DEFAULT_MAX_FAILED_JOBS, LogLimits
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from dependency_director.schemas import FAILING_CONCLUSIONS, PullRequest
from dependency_director.tools import (
    AgentTools,
    ToolFn,
    _check_ci,
    _make_get_branch_ci_status,
    create_agent_tools,
)

from .conftest import make_client_with_responses


@pytest.mark.asyncio
async def test_github_client_get_pr_details(github_token: str) -> None:
    """Verify GitHub client fetches PR details correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "number": 22,
        "state": "open",
        "title": "chore(deps): bump hono",
        "head": {"sha": "sha123"},
        "mergeable": True,
        "mergeable_state": "clean",
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_pr_details("owner", "repo", 22)
        assert result["number"] == 22
        assert result["head"]["sha"] == "sha123"
        assert result["mergeable"] is True
        assert result["mergeable_state"] == "clean"
        mock_get.assert_called_once_with("https://api.github.com/repos/owner/repo/pulls/22", headers=c.headers)
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_commit_check_runs(github_token: str) -> None:
    """Verify GitHub client fetches check runs for a commit correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "total_count": 1,
        "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}],
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_commit_check_runs("owner", "repo", "sha123")
        assert result["total_count"] == 1
        assert result["check_runs"][0]["conclusion"] == "success"
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/commits/sha123/check-runs",
            headers=c.headers,
            params={"filter": "latest", "per_page": 100, "page": 1},
        )
        await c.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pages", "expected_total", "expected_names", "expected_requests"),
    [
        (
            [{"total_count": 100, "check_runs": [{"name": f"c{i}"} for i in range(100)]}],
            100,
            [f"c{i}" for i in range(100)],
            1,
        ),
        (
            [
                {"total_count": 102, "check_runs": [{"name": f"c{i}"} for i in range(100)]},
                {"total_count": 102, "check_runs": [{"name": "c100"}, {"name": "failing-late-job"}]},
            ],
            102,
            [*(f"c{i}" for i in range(100)), "c100", "failing-late-job"],
            2,
        ),
        (
            [{"total_count": None, "check_runs": [{"name": "only-check"}]}],
            1,
            ["only-check"],
            1,
        ),
    ],
    ids=["exact-single-page-no-extra-fetch", "multi-page-collects-late-checks", "explicit-null-total-count"],
)
async def test_github_client_get_commit_check_runs_pagination(
    pages: list[dict[str, Any]],
    expected_total: int,
    expected_names: list[str],
    expected_requests: int,
) -> None:
    """Verify check-runs pagination fetches all pages without redundant trailing requests."""
    responses = [httpx_mod.Response(status_code=200, json=page) for page in pages]
    client, transport = make_client_with_responses(responses)
    try:
        result = await client.get_commit_check_runs("owner", "repo", "sha123")
    finally:
        await client.close()

    assert result["total_count"] == expected_total
    assert [r["name"] for r in result["check_runs"]] == expected_names
    assert transport.handle_async_request.call_count == expected_requests
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert [req.url.params["per_page"] for req in requests] == ["100"] * expected_requests
    assert [req.url.params["page"] for req in requests] == [str(p) for p in range(1, expected_requests + 1)]


@pytest.mark.asyncio
async def test_github_client_get_commit_status(github_token: str) -> None:
    """Verify GitHub client fetches commit status correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "state": "success",
        "statuses": [{"context": "ci/circleci", "state": "success"}],
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_commit_status("owner", "repo", "sha123")
        assert result["state"] == "success"
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/commits/sha123/status",
            headers=c.headers,
        )
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_workflow_runs_for_commit(github_token: str) -> None:
    """Verify GitHub client fetches workflow runs for a commit correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "total_count": 1,
        "workflow_runs": [{"id": 98765, "status": "completed", "conclusion": "success"}],
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_workflow_runs_for_commit("owner", "repo", "sha123")
        assert result["total_count"] == 1
        assert result["workflow_runs"][0]["id"] == 98765
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/actions/runs",
            headers=c.headers,
            params={"head_sha": "sha123", "per_page": 100, "page": 1},
        )
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_workflow_run_jobs(github_token: str) -> None:
    """Verify GitHub client fetches jobs for a workflow run correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "total_count": 1,
        "jobs": [{"id": 111, "name": "build", "status": "completed", "conclusion": "failure"}],
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_workflow_run_jobs("owner", "repo", 98765)
        assert result["jobs"][0]["id"] == 111
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/actions/runs/98765/jobs",
            headers=c.headers,
            params={"filter": "latest", "per_page": 100, "page": 1},
        )
        await c.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "arg", "items_key"),
    [
        ("get_workflow_runs_for_commit", "sha123", "workflow_runs"),
        ("get_workflow_run_jobs", 98765, "jobs"),
    ],
    ids=["workflow-runs", "workflow-jobs"],
)
async def test_github_client_actions_endpoints_paginate(
    method_name: str,
    arg: str | int,
    items_key: str,
) -> None:
    """Verify workflow runs and jobs endpoints collect all pages at per_page=100."""
    pages = [
        {"total_count": 101, items_key: [{"id": i} for i in range(100)]},
        {"total_count": 101, items_key: [{"id": 100}]},
    ]
    client, transport = make_client_with_responses([httpx_mod.Response(200, json=p) for p in pages])
    try:
        result = await getattr(client, method_name)("owner", "repo", arg)
    finally:
        await client.close()

    assert result["total_count"] == 101
    assert [item["id"] for item in result[items_key]] == list(range(101))
    requests = [call.args[0] for call in transport.handle_async_request.call_args_list]
    assert [req.url.params["per_page"] for req in requests] == ["100", "100"]
    assert [req.url.params["page"] for req in requests] == ["1", "2"]


@pytest.mark.asyncio
async def test_github_client_get_job_logs(github_token: str) -> None:
    """Verify GitHub client fetches job logs correctly."""
    mock_response = MagicMock()
    mock_response.text = "line1\nline2\nline3"
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        c = GitHubClient(token=github_token)
        result = await c.get_job_logs("owner", "repo", 111)
        assert result == "line1\nline2\nline3"
        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/actions/jobs/111/logs",
            headers=c.headers,
            follow_redirects=True,
        )
        await c.close()


@pytest.mark.asyncio
async def test_github_client_get_job_logs_redirect_handling(github_token: str) -> None:
    """Verify GitHub client handles redirects when fetching job logs."""
    c = GitHubClient(token=github_token)

    async def mock_handle_request(request: httpx_mod.Request) -> httpx_mod.Response:
        url_str = str(request.url)
        if url_str == "https://api.github.com/repos/owner/repo/actions/jobs/111/logs":
            return httpx_mod.Response(
                status_code=302,
                headers={"Location": "https://azure-blob-storage.com/logs-xyz"},
                request=request,
            )
        if url_str == "https://azure-blob-storage.com/logs-xyz":
            return httpx_mod.Response(status_code=200, text="actual log contents", request=request)
        return httpx_mod.Response(status_code=404, request=request)

    mock_transport = MagicMock()
    mock_transport.aclose = AsyncMock()
    mock_transport.handle_async_request = AsyncMock(side_effect=mock_handle_request)
    c.client._mounts.clear()
    c.client._transport = mock_transport
    result = await c.get_job_logs("owner", "repo", 111)
    assert result == "actual log contents"
    assert mock_transport.handle_async_request.call_count == 2
    await c.close()


@pytest.fixture
def tools(mock_client: MagicMock) -> AgentTools:
    """Fixture to set up write tools for status checking tests."""
    return create_agent_tools(
        client=mock_client,
        bots=DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        branch_ci_delays=(),
    )


@pytest.fixture
def get_pr_status(tools: AgentTools) -> ToolFn:
    """Fixture to retrieve the PR status checking tool."""
    return tools.get_pr_status


@pytest.fixture
def get_pr_workflow_run_logs(tools: AgentTools) -> ToolFn:
    """Fixture to retrieve the PR workflow run log fetching tool."""
    return tools.get_pr_workflow_run_logs


@pytest.mark.asyncio
async def test_tool_get_pr_status_green(mock_client: MagicMock, get_pr_status: ToolFn) -> None:
    """Verify get_pr_status tool returns success when checks are passing."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 22,
            "title": "bump",
            "head": {"sha": "sha123"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "total_count": 1,
            "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})
    result_str = await get_pr_status("owner", "repo", 22)
    result = json.loads(result_str)
    assert result["pr_number"] == 22
    assert result["mergeable"] is True
    assert result["mergeable_state"] == "clean"
    assert result["ci_status"] == "GREEN"
    assert len(result["checks"]) == 1
    assert result["checks"][0]["name"] == "test"


@pytest.mark.asyncio
async def test_tool_get_pr_status_red_failing_check_run(mock_client: MagicMock, get_pr_status: ToolFn) -> None:
    """Verify get_pr_status tool returns failure when a check run is failing."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 22,
            "title": "bump",
            "head": {"sha": "sha123"},
            "mergeable": True,
            "mergeable_state": "unstable",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "total_count": 1,
            "check_runs": [{"name": "test", "status": "completed", "conclusion": "failure"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})
    result_str = await get_pr_status("owner", "repo", 22)
    result = json.loads(result_str)
    assert result["ci_status"] == "RED"


@pytest.mark.asyncio
async def test_tool_get_pr_status_pending(mock_client: MagicMock, get_pr_status: ToolFn) -> None:
    """Verify get_pr_status tool returns pending when checks are still running."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 22,
            "title": "bump",
            "head": {"sha": "sha123"},
            "mergeable": True,
            "mergeable_state": "blocked",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "total_count": 1,
            "check_runs": [{"name": "test", "status": "in_progress", "conclusion": None}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})
    result_str = await get_pr_status("owner", "repo", 22)
    result = json.loads(result_str)
    assert result["ci_status"] == "PENDING"


@pytest.mark.asyncio
async def test_tool_get_pr_status_conflict(mock_client: MagicMock, get_pr_status: ToolFn) -> None:
    """Verify get_pr_status tool reports merge conflicts."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 22,
            "title": "bump",
            "head": {"sha": "sha123"},
            "mergeable": False,
            "mergeable_state": "dirty",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(return_value={"total_count": 0, "check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})
    result_str = await get_pr_status("owner", "repo", 22)
    result = json.loads(result_str)
    assert result["mergeable"] is False
    assert result["mergeable_state"] == "dirty"
    assert result["merge_status"] == "CONFLICT"
    assert result["ci_status"] == "NONE"  # No checks ran, CI is unknown


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mergeable", "mergeable_state", "expected_merge_status"),
    [
        (True, "clean", "CLEAN"),
        (True, "has_hooks", "CLEAN"),
        (True, "unstable", "CLEAN"),
        (False, "dirty", "CONFLICT"),
        (True, "conflict", "CONFLICT"),
        (True, "behind", "BEHIND"),
        (True, "blocked", "BLOCKED"),
        (True, "draft", "UNKNOWN"),
        (None, "unknown", "UNKNOWN"),
    ],
    ids=[
        "clean",
        "has-hooks",
        "unstable",
        "dirty",
        "conflict",
        "behind",
        "blocked",
        "draft",
        "uncomputed",
    ],
)
async def test_tool_get_pr_status_merge_status_classification(
    mock_client: MagicMock,
    get_pr_status: ToolFn,
    mergeable: bool | None,
    mergeable_state: str,
    expected_merge_status: str,
) -> None:
    """Verify get_pr_status maps GitHub mergeable/mergeable_state into explicit merge statuses."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 22,
            "title": "bump",
            "head": {"sha": "sha123"},
            "mergeable": mergeable,
            "mergeable_state": mergeable_state,
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "total_count": 1,
            "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})

    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = json.loads(await get_pr_status("owner", "repo", 22))

    assert result["merge_status"] == expected_merge_status


@pytest.mark.asyncio
async def test_tool_get_pr_status_retries_when_mergeable_is_none(
    mock_client: MagicMock,
    get_pr_status: ToolFn,
) -> None:
    """Verify get_pr_status retries briefly when GitHub has not computed mergeability yet."""
    mock_client.get_pr_details = AsyncMock(
        side_effect=[
            {
                "number": 22,
                "title": "bump",
                "head": {"sha": "sha123"},
                "mergeable": None,
                "mergeable_state": "unknown",
            },
            {
                "number": 22,
                "title": "bump",
                "head": {"sha": "sha123"},
                "mergeable": True,
                "mergeable_state": "clean",
            },
        ],
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "total_count": 1,
            "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})

    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        result = json.loads(await get_pr_status("owner", "repo", 22))

    assert result["mergeable"] is True
    assert result["merge_status"] == "CLEAN"
    assert mock_client.get_pr_details.await_count == 2
    mock_sleep.assert_awaited_once()


@pytest.mark.asyncio
async def test_wait_for_ci_skips_inner_mergeability_retries(
    mock_client: MagicMock,
    tools: AgentTools,
) -> None:
    """Verify wait_for_ci does not perform inner mergeable=None retries on every poll tick."""
    mock_client.get_pr_details = AsyncMock(
        side_effect=[
            {"number": 22, "title": "bump", "head": {"sha": "sha123"}, "mergeable": None, "mergeable_state": "unknown"},
            {"number": 22, "title": "bump", "head": {"sha": "sha123"}, "mergeable": True, "mergeable_state": "clean"},
        ],
    )
    mock_client.get_commit_check_runs = AsyncMock(
        side_effect=[
            {"total_count": 1, "check_runs": [{"name": "test", "status": "in_progress", "conclusion": None}]},
            {"total_count": 1, "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]},
        ],
    )
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})

    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        result = json.loads(await tools.wait_for_ci("owner", "repo", 22))

    assert result["ci_status"] == "GREEN"
    assert result["merge_status"] == "CLEAN"
    assert mock_client.get_pr_details.await_count == 2
    mock_sleep.assert_awaited_once_with(10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial_pending", "expected_pr_detail_calls"),
    [
        (False, 2),
        (True, 3),
    ],
    ids=["immediate-green", "pending-then-green"],
)
async def test_wait_for_ci_resolves_unknown_mergeability_once_ci_settles(
    mock_client: MagicMock,
    tools: AgentTools,
    initial_pending: bool,
    expected_pr_detail_calls: int,
) -> None:
    """Verify wait_for_ci settles mergeable=None once CI completes on both immediate and post-poll paths."""
    unknown_pr = {
        "number": 22,
        "title": "bump",
        "head": {"sha": "sha123"},
        "mergeable": None,
        "mergeable_state": "unknown",
    }
    clean_pr = {"number": 22, "title": "bump", "head": {"sha": "sha123"}, "mergeable": True, "mergeable_state": "clean"}
    pending_checks = {"total_count": 1, "check_runs": [{"name": "test", "status": "in_progress", "conclusion": None}]}
    green_checks = {"total_count": 1, "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]}

    if initial_pending:
        mock_client.get_pr_details = AsyncMock(side_effect=[unknown_pr, unknown_pr, clean_pr])
        mock_client.get_commit_check_runs = AsyncMock(side_effect=[pending_checks, green_checks, green_checks])
    else:
        mock_client.get_pr_details = AsyncMock(side_effect=[unknown_pr, clean_pr])
        mock_client.get_commit_check_runs = AsyncMock(return_value=green_checks)
    mock_client.get_commit_status = AsyncMock(return_value={"state": "pending", "statuses": []})

    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        result = json.loads(await tools.wait_for_ci("owner", "repo", 22))

    assert result["ci_status"] == "GREEN"
    assert result["merge_status"] == "CLEAN"
    assert mock_client.get_pr_details.await_count == expected_pr_detail_calls


@pytest.mark.asyncio
async def test_tool_get_pr_workflow_run_logs(mock_client: MagicMock, get_pr_workflow_run_logs: ToolFn) -> None:
    """Verify get_pr_workflow_run_logs tool retrieves logs correctly."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"total_count": 1, "workflow_runs": [{"id": 98765, "name": "CI", "conclusion": "failure"}]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={
            "jobs": [
                {
                    "id": 111,
                    "name": "build",
                    "status": "completed",
                    "conclusion": "failure",
                },
                {
                    "id": 222,
                    "name": "lint",
                    "status": "completed",
                    "conclusion": "success",
                },
            ],
        },
    )
    large_log = "\n".join(f"log line {i}" for i in range(1, 100))
    mock_client.get_job_logs = AsyncMock(return_value=large_log)
    result = await get_pr_workflow_run_logs("owner", "repo", 22)
    assert "--- FAILED JOB: CI / build (ID: 111) ---" in result
    assert "log line 99" in result
    assert "log line 1" not in result
    assert "log line 50" in result


@pytest.mark.asyncio
async def test_tool_get_pr_workflow_run_logs_api_error_on_logs(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify get_pr_workflow_run_logs handles API errors gracefully."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"total_count": 1, "workflow_runs": [{"id": 98765, "name": "CI", "conclusion": "failure"}]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={
            "jobs": [
                {
                    "id": 111,
                    "name": "build",
                    "status": "completed",
                    "conclusion": "failure",
                },
            ],
        },
    )
    mock_client.get_job_logs = AsyncMock(side_effect=GitHubNotFoundError("GitHub API error 404"))
    result = await get_pr_workflow_run_logs("owner", "repo", 22)
    assert "--- FAILED JOB: CI / build (ID: 111) ---" in result
    assert "Failed to retrieve log: GitHubNotFoundError: GitHub API error 404" in result


def _run(run_id: int, name: str, conclusion: str = "failure", created_at: str = "") -> dict[str, object]:
    """Build a minimal workflow-run payload for the log-fetching tests."""
    return {"id": run_id, "name": name, "conclusion": conclusion, "created_at": created_at}


def _job(job_id: int, name: str, conclusion: str = "failure") -> dict[str, object]:
    """Build a minimal job payload for the log-fetching tests."""
    return {"id": job_id, "name": name, "status": "completed", "conclusion": conclusion}


@pytest.mark.asyncio
async def test_workflow_run_logs_covers_every_failing_workflow(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify logs are read from all failing workflow runs, not only the first.

    A commit routinely triggers several workflows. Reading only runs[0] means
    the agent sees one failure, fixes it, and is surprised when CI is still
    red for a reason it was never shown.
    """
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                _run(1, "CI"),
                _run(2, "CodeQL"),
            ],
        },
    )
    jobs_by_run = {1: {"jobs": [_job(111, "pytest")]}, 2: {"jobs": [_job(222, "analyze")]}}
    mock_client.get_workflow_run_jobs = AsyncMock(side_effect=lambda _o, _r, run_id: jobs_by_run[run_id])
    mock_client.get_job_logs = AsyncMock(return_value="boom")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert "CI / pytest" in result
    assert "CodeQL / analyze" in result


@pytest.mark.asyncio
async def test_workflow_run_logs_keeps_newest_run_per_workflow(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify a re-run supersedes its earlier attempt instead of being shown twice.

    Re-running a failed workflow produces a second run with the same name on
    the same SHA. Only the newest one reflects reality.
    """
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                _run(9, "CI", created_at="2026-08-17T10:00:00Z"),
                _run(1, "CI", created_at="2026-08-17T09:00:00Z"),
            ],
        },
    )
    jobs_by_run = {9: {"jobs": [_job(999, "newest")]}, 1: {"jobs": [_job(111, "stale")]}}
    mock_client.get_workflow_run_jobs = AsyncMock(side_effect=lambda _o, _r, run_id: jobs_by_run[run_id])
    mock_client.get_job_logs = AsyncMock(return_value="boom")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert "newest" in result
    assert "stale" not in result


@pytest.mark.asyncio
async def test_workflow_run_logs_skips_successful_runs(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify a passing run is not fetched, so the extra API calls are not spent."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "workflow_runs": [
                _run(1, "CI", conclusion="success"),
                _run(2, "Lint", conclusion="failure"),
            ],
        },
    )
    mock_client.get_workflow_run_jobs = AsyncMock(return_value={"jobs": [_job(222, "ruff")]})
    mock_client.get_job_logs = AsyncMock(return_value="boom")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert "Lint / ruff" in result
    mock_client.get_workflow_run_jobs.assert_awaited_once_with("owner", "repo", 2)


@pytest.mark.asyncio
async def test_workflow_run_logs_caps_jobs_and_reports_the_cap(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify the job cap holds and says what it dropped.

    A silent cap reads as 'these are all the failures', which is exactly the
    wrong impression when the agent is deciding whether its fix is complete.
    """
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(return_value={"workflow_runs": [_run(1, "CI")]})
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={"jobs": [_job(100 + i, f"job{i}") for i in range(5)]},
    )
    mock_client.get_job_logs = AsyncMock(return_value="boom")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert result.count("--- FAILED JOB:") == DEFAULT_MAX_FAILED_JOBS
    assert "job0" in result
    assert f"{5 - DEFAULT_MAX_FAILED_JOBS} more failed job" in result


@pytest.mark.asyncio
async def test_workflow_run_logs_honour_configured_caps(mock_client: MagicMock) -> None:
    """Verify both CI-log caps come from configuration, not from constants.

    A repo whose failure only makes sense with more jobs or a longer tail has
    no way to say so while the caps are baked in.
    """
    tools = create_agent_tools(
        client=mock_client,
        bots=DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        log_limits=LogLimits(max_failed_jobs=1, tail_lines=2),
    )
    get_logs = tools.get_pr_workflow_run_logs
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(return_value={"workflow_runs": [_run(1, "CI")]})
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={"jobs": [_job(100 + i, f"job{i}") for i in range(3)]},
    )
    mock_client.get_job_logs = AsyncMock(return_value="setup\nline1\nline2")

    result = await get_logs("owner", "repo", 22)

    assert result.count("--- FAILED JOB:") == 1
    assert "2 more failed job" in result
    assert "setup" not in result
    assert "line1\nline2" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("conclusion", sorted(FAILING_CONCLUSIONS))
async def test_workflow_run_logs_fetches_all_failing_conclusions(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
    conclusion: str,
) -> None:
    """Verify timed_out, cancelled, and action_required jobs are fetched alongside failure."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"workflow_runs": [_run(1, "CI", conclusion=conclusion)]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={"jobs": [_job(111, "runner-job", conclusion=conclusion), _job(222, "ok", conclusion="success")]},
    )
    mock_client.get_job_logs = AsyncMock(return_value=f"job ended with {conclusion}")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert "--- FAILED JOB: CI / runner-job (ID: 111) ---" in result
    assert f"job ended with {conclusion}" in result
    assert "ok" not in result


@pytest.mark.asyncio
async def test_workflow_run_logs_includes_failing_step_and_anchors_on_error_past_post_cleanup(
    mock_client: MagicMock,
) -> None:
    """Verify failing step names appear in the header and ##[error] is kept even when followed by long cleanup."""
    tools = create_agent_tools(
        client=mock_client,
        bots=DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        log_limits=LogLimits(max_failed_jobs=3, tail_lines=10),
    )
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"workflow_runs": [_run(1, "CI", conclusion="failure")]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(
        return_value={
            "jobs": [
                {
                    "id": 111,
                    "name": "pytest",
                    "status": "completed",
                    "conclusion": "failure",
                    "steps": [
                        {"number": 1, "name": "Checkout", "conclusion": "success"},
                        {"number": 2, "name": "Run tests", "conclusion": "failure"},
                        {"number": 3, "name": "Post Checkout", "conclusion": "success"},
                    ],
                },
            ],
        },
    )
    log_lines = [
        "setup line 1",
        "FAILED tests/test_app.py::test_parse - AttributeError: renamed API",
        "##[error]Process completed with exit code 1.",
        *[f"Post Checkout cleanup line {i}" for i in range(40)],
    ]
    mock_client.get_job_logs = AsyncMock(return_value="\n".join(log_lines))

    result = await tools.get_pr_workflow_run_logs("owner", "repo", 22)

    assert "failed step: Run tests" in result
    assert "FAILED tests/test_app.py::test_parse - AttributeError: renamed API" in result
    assert "##[error]Process completed with exit code 1." in result
    assert "Post Checkout cleanup line 39" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tail_lines", "cleanup_count", "expected_lines"),
    [
        (10, 9, ["traceback context line", "##[error]boom"]),
        (1, 5, ["##[error]boom"]),
    ],
    ids=["error-at-tail-boundary-keeps-context", "single-line-cap-keeps-error-line"],
)
async def test_workflow_run_logs_error_anchor_boundaries(
    mock_client: MagicMock,
    tail_lines: int,
    cleanup_count: int,
    expected_lines: list[str],
) -> None:
    """Verify ##[error] anchoring preserves preceding context at tail boundaries and never drops the error line."""
    tools = create_agent_tools(
        client=mock_client,
        bots=DEFAULT_BOTS,
        dry_run=False,
        review_wait=0,
        log_limits=LogLimits(max_failed_jobs=3, tail_lines=tail_lines),
    )
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"workflow_runs": [_run(1, "CI", conclusion="failure")]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(return_value={"jobs": [_job(111, "pytest")]})
    log_lines = [
        "traceback context line",
        "##[error]boom",
        *[f"cleanup {i}" for i in range(cleanup_count)],
    ]
    mock_client.get_job_logs = AsyncMock(return_value="\n".join(log_lines))

    result = await tools.get_pr_workflow_run_logs("owner", "repo", 22)

    for expected in expected_lines:
        assert expected in result


@pytest.mark.asyncio
async def test_workflow_run_logs_reports_no_failures_across_all_runs(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """Verify the empty case names every run examined, not just the latest one."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"workflow_runs": [_run(1, "CI", conclusion="success")]},
    )

    result = await get_pr_workflow_run_logs("owner", "repo", 22)

    assert "No failed jobs" in result


@pytest.mark.asyncio
async def test_check_ci_legacy_error_state_is_red() -> None:
    """Legacy commit status with state='error' must produce ci_status='RED'.

    GitHub uses 'error' for checks that fail structurally (e.g. infrastructure
    issues). This must not be classified as PENDING.
    """
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "chore(deps): bump something",
            "head": {"sha": "abc123"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={"check_runs": []},
    )
    mock_client.get_commit_status = AsyncMock(
        return_value={
            "state": "error",
            "statuses": [{"context": "ci/deploy", "state": "error"}],
        },
    )

    status = await _check_ci(mock_client, "owner", "repo", 42)
    assert status.ci_status == "RED", f"Expected RED but got {status.ci_status}"
    assert status.merge_status == "CLEAN"


# --- Issue #1: CONFLICT must not overwrite ci_status ---


@pytest.mark.asyncio
async def test_check_ci_conflict_preserves_green_ci() -> None:
    """When PR has merge conflict but CI is green, ci_status must remain GREEN.

    Previously, CONFLICT unconditionally overwrote ci_status. Now ci_status
    and merge_status are separate: ci_status reflects CI pass/fail while
    merge_status reflects mergeability.
    """
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "bump something",
            "head": {"sha": "abc123"},
            "mergeable": False,
            "mergeable_state": "dirty",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    status = await _check_ci(mock_client, "owner", "repo", 42)
    assert status.ci_status == "GREEN", f"Expected GREEN but got {status.ci_status}"
    assert status.merge_status == "CONFLICT"


@pytest.mark.asyncio
async def test_check_ci_conflict_preserves_red_ci() -> None:
    """When PR has merge conflict AND CI is red, both statuses must reflect their state."""
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "bump something",
            "head": {"sha": "abc123"},
            "mergeable": False,
            "mergeable_state": "dirty",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "check_runs": [{"name": "ci", "status": "completed", "conclusion": "failure"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    status = await _check_ci(mock_client, "owner", "repo", 42)
    assert status.ci_status == "RED"
    assert status.merge_status == "CONFLICT"


# --- Issue #2: completed + null conclusion must NOT be PENDING ---


@pytest.mark.asyncio
async def test_check_ci_completed_null_conclusion_not_pending() -> None:
    """A check run with status=completed and conclusion=None must not be PENDING.

    GitHub returns this for skipped/neutral checks. Previously, the
    'or conclusion is None' clause classified these as pending, causing
    wait_for_ci to poll all 10 retries pointlessly.
    """
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "bump something",
            "head": {"sha": "abc123"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "check_runs": [
                {"name": "ci", "status": "completed", "conclusion": "success"},
                {"name": "skipped-check", "status": "completed", "conclusion": None},
            ],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    status = await _check_ci(mock_client, "owner", "repo", 42)
    assert status.ci_status == "GREEN", (
        f"Expected GREEN but got {status.ci_status} (null conclusion treated as pending)"
    )
    assert status.merge_status == "CLEAN"


# --- Issue #6: head_sha must be included in _check_ci response ---


@pytest.mark.asyncio
async def test_check_ci_includes_head_sha() -> None:
    """The _check_ci JSON response must include head_sha for debugging."""
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "bump something",
            "head": {"sha": "deadbeef123"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    status = await _check_ci(mock_client, "owner", "repo", 42)
    assert status.head_sha == "deadbeef123"


@pytest.fixture
def get_branch_ci_status(tools: AgentTools) -> ToolFn:
    """Fixture to retrieve the branch CI status tool."""
    return tools.get_branch_ci_status


@pytest.mark.parametrize(
    ("check_runs", "expected"),
    [
        ([{"name": "ci", "status": "completed", "conclusion": "success"}], "GREEN"),
        ([{"name": "ci", "status": "completed", "conclusion": "failure"}], "RED"),
        ([{"name": "ci", "status": "in_progress", "conclusion": None}], "PENDING"),
        ([], "NONE"),
    ],
)
@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_verdicts(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
    check_runs: list[dict[str, object]],
    expected: str,
) -> None:
    """Verify branch health is classified with the same verdicts used for PRs."""
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": check_runs})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = json.loads(await get_branch_ci_status("owner", "repo", "main"))
    assert result["branch"] == "main"
    assert result["ci_status"] == expected


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_costs_one_round_of_calls(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """The whole point is answering before a clone, so it must not resolve a SHA first.

    GitHub accepts a branch name as a commit ref, so the branch is queried directly.
    """
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    await get_branch_ci_status("owner", "repo", "main")
    mock_client.get_commit_check_runs.assert_awaited_once_with("owner", "repo", "main")
    mock_client.get_commit_status.assert_awaited_once_with("owner", "repo", "main")
    mock_client.get_commit.assert_not_called()


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_is_checked_once_per_branch(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """Every red PR on a base asks about it, but the answer is fetched once.

    Instructions alone cannot stop the model re-checking, and a repo with a
    dozen red PRs would otherwise pay for a dozen identical round trips.
    """
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    first, second = await asyncio.gather(
        get_branch_ci_status("owner", "repo", "main"),
        get_branch_ci_status("owner", "repo", "main"),
    )

    assert first == second
    mock_client.get_commit_check_runs.assert_awaited_once_with("owner", "repo", "main")


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_caches_each_branch_separately(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """A second base branch is a different question and must be asked."""
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    await get_branch_ci_status("owner", "repo", "main")
    await get_branch_ci_status("owner", "repo", "develop")

    assert mock_client.get_commit_check_runs.await_count == 2


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_does_not_cache_failures(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """A transient API error must not become this run's permanent answer."""
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(
        side_effect=[GitHubNotFoundError("boom"), {"check_runs": []}],
    )

    with pytest.raises(GitHubNotFoundError):
        await get_branch_ci_status("owner", "repo", "main")
    result = json.loads(await get_branch_ci_status("owner", "repo", "main"))

    assert result["ci_status"] == "NONE"
    assert mock_client.get_commit_check_runs.await_count == 2


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_defaults_to_the_default_branch(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """Callers asking 'is the base broken?' should not have to know the base's name."""
    mock_client.get_default_branch = AsyncMock(return_value="trunk")
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = json.loads(await get_branch_ci_status("owner", "repo"))
    assert result["branch"] == "trunk"
    mock_client.get_commit_check_runs.assert_awaited_once_with("owner", "repo", "trunk")


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_reports_which_checks_failed(
    mock_client: MagicMock,
    get_branch_ci_status: ToolFn,
) -> None:
    """A bare RED is not actionable; the agent needs to know what to go fix."""
    mock_client.get_commit_check_runs = AsyncMock(
        return_value={
            "check_runs": [
                {"name": "lint", "status": "completed", "conclusion": "failure"},
                {"name": "test", "status": "completed", "conclusion": "success"},
            ],
        },
    )
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = json.loads(await get_branch_ci_status("owner", "repo", "main"))
    assert result["ci_status"] == "RED"
    failed = [c["name"] for c in result["checks"] if c["conclusion"] == "failure"]
    assert failed == ["lint"]


async def _invoke_branch_ci_twice_with_sleep_mock(
    mock_client: MagicMock,
    check_runs_returns: list[Any] | Any,
    delays: list[float],
) -> tuple[dict[str, Any], dict[str, Any], AsyncMock]:
    """Invoke get_branch_ci_status twice under a sleep patch and return results and mock."""
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    if isinstance(check_runs_returns, list):
        mock_client.get_commit_check_runs = AsyncMock(side_effect=check_runs_returns)
    else:
        mock_client.get_commit_check_runs = AsyncMock(return_value=check_runs_returns)
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        tool = _make_get_branch_ci_status(mock_client, delays=delays)
        first = json.loads(await tool("owner", "repo", "main"))
        second = json.loads(await tool("owner", "repo", "main"))
    return first, second, mock_sleep


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_polls_pending_until_settled(
    mock_client: MagicMock,
) -> None:
    """Verify get_branch_ci_status polls when checks are pending and caches settled result."""
    check_runs = [
        {"check_runs": [{"name": "ci", "status": "in_progress", "conclusion": None}]},
        {"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]},
    ]
    first, second, mock_sleep = await _invoke_branch_ci_twice_with_sleep_mock(
        mock_client,
        check_runs,
        delays=[0.1, 0.2],
    )

    assert first["ci_status"] == "GREEN"
    assert second["ci_status"] == "GREEN"
    mock_sleep.assert_awaited_once_with(0.1)
    # 2 calls during polling on the first invocation, 0 on the second
    assert mock_client.get_commit_check_runs.await_count == 2


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_does_not_cache_pending_on_timeout(
    mock_client: MagicMock,
) -> None:
    """Verify get_branch_ci_status does not cache PENDING status when polling times out."""
    check_runs = {"check_runs": [{"name": "ci", "status": "in_progress", "conclusion": None}]}
    first, second, mock_sleep = await _invoke_branch_ci_twice_with_sleep_mock(
        mock_client,
        check_runs,
        delays=[0.1],
    )

    assert first["ci_status"] == "PENDING"
    assert second["ci_status"] == "PENDING"
    assert mock_sleep.await_count == 2
    # 2 calls per invocation (1 initial + 1 retry) = 4 total calls
    assert mock_client.get_commit_check_runs.await_count == 4


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_coalesces_in_flight_requests(
    mock_client: MagicMock,
) -> None:
    """Coalesce simultaneous requests for the same branch into a single in-flight task."""
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(
        side_effect=[
            {"check_runs": [{"name": "ci", "status": "in_progress", "conclusion": None}]},
            {"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]},
        ],
    )
    with patch("dependency_director.tools.asyncio.sleep", new_callable=AsyncMock):
        tool = _make_get_branch_ci_status(mock_client, delays=[0.1])
        res1, res2 = await asyncio.gather(
            tool("owner", "repo", "main"),
            tool("owner", "repo", "main"),
        )

    assert json.loads(res1)["ci_status"] == "GREEN"
    assert json.loads(res2)["ci_status"] == "GREEN"
    # Exactly one polling loop ran despite two concurrent calls
    assert mock_client.get_commit_check_runs.await_count == 2


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_runs_different_branches_concurrently(
    mock_client: MagicMock,
) -> None:
    """Execute status queries on different branches concurrently without blocking."""
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})

    async def mock_check_runs(_owner: str, _repo: str, ref: str) -> dict[str, Any]:
        return {
            "check_runs": [
                {
                    "name": f"ci-{ref}",
                    "status": "completed",
                    "conclusion": "success" if ref == "main" else "failure",
                }
            ]
        }

    mock_client.get_commit_check_runs = AsyncMock(side_effect=mock_check_runs)
    tool = _make_get_branch_ci_status(mock_client)

    res_main, res_dev = await asyncio.gather(
        tool("owner", "repo", "main"),
        tool("owner", "repo", "dev"),
    )

    assert json.loads(res_main)["ci_status"] == "GREEN"
    assert json.loads(res_dev)["ci_status"] == "RED"


# --- The base branch the agent is told about must be the PR's own ---


@pytest.fixture
def list_bot_prs(tools: AgentTools) -> ToolFn:
    """Fixture to retrieve the bot PR listing tool."""
    return tools.list_bot_prs


@pytest.mark.asyncio
async def test_list_bot_prs_reports_the_branch_each_pr_targets(
    mock_client: MagicMock,
    list_bot_prs: ToolFn,
) -> None:
    """The listing must name each PR's base, so the agent can check the right branch.

    Without it the agent has nothing to pass to 'get_branch_ci_status' and
    silently falls back to the repository default, diagnosing a branch the PR
    does not target.
    """
    mock_client.list_open_prs = AsyncMock(
        return_value=[
            PullRequest.model_validate(
                {
                    "number": 5,
                    "title": "bump lib",
                    "user": {"login": DEFAULT_BOTS[0].author},
                    "created_at": "2026-08-01T00:00:00Z",
                    "head": {"ref": "dependabot/pip/lib-2.0"},
                    "base": {"ref": "develop"},
                },
            ),
        ],
    )
    result = json.loads(await list_bot_prs("owner", "repo"))
    assert result["bot_prs"][0]["base_ref"] == "develop"
    assert result["bot_prs"][0]["head_ref"] == "dependabot/pip/lib-2.0"


@pytest.mark.asyncio
async def test_pr_status_reports_the_branch_the_pr_targets(
    mock_client: MagicMock,
    get_pr_status: ToolFn,
) -> None:
    """A PR's status must carry its base and head refs, so a RED verdict can be attributed and pushed."""
    mock_client.get_pr_details = AsyncMock(
        return_value={
            "number": 42,
            "title": "bump",
            "head": {"sha": "sha123", "ref": "dependabot/npm_and_yarn/byam-b929d93a17"},
            "base": {"ref": "release/2.0"},
            "mergeable": True,
            "mergeable_state": "clean",
        },
    )
    mock_client.get_commit_check_runs = AsyncMock(return_value={"check_runs": []})
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    result = json.loads(await get_pr_status("owner", "repo", 42))
    assert result["base_ref"] == "release/2.0"
    assert result["head_ref"] == "dependabot/npm_and_yarn/byam-b929d93a17"


@pytest.mark.asyncio
async def test_workflow_run_logs_isolates_failing_get_workflow_run_jobs(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """A failing get_workflow_run_jobs call does not abort log retrieval for other runs or skew cap math."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={
            "total_count": 2,
            "workflow_runs": [
                _run(101, "Expired"),
                _run(102, "CI"),
            ],
        },
    )

    async def _jobs_side_effect(_owner: str, _repo: str, run_id: int) -> dict[str, object]:
        if run_id == 101:
            raise GitHubNotFoundError("404 expired")
        return {"jobs": [_job(202, "test")]}

    mock_client.get_workflow_run_jobs = AsyncMock(side_effect=_jobs_side_effect)
    mock_client.get_job_logs = AsyncMock(return_value="pytest failed\n")

    result = await get_pr_workflow_run_logs("owner", "repo", 22)
    assert "--- FAILED JOB: CI / test (ID: 202) ---" in result
    assert "pytest failed" in result
    assert "Failed to retrieve jobs: GitHubNotFoundError: 404 expired" in result
    assert "omitted" not in result


@pytest.mark.asyncio
async def test_workflow_run_logs_all_runs_failed_returns_run_errors(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
) -> None:
    """When the sole candidate run fails get_workflow_run_jobs, return the run error instead of 'No failed jobs'."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"total_count": 1, "workflow_runs": [_run(101, "Expired")]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(side_effect=GitHubNotFoundError("404 expired"))

    result = await get_pr_workflow_run_logs("owner", "repo", 22)
    assert "Failed to retrieve jobs: GitHubNotFoundError: 404 expired" in result
    assert "No failed jobs found" not in result


@pytest.mark.parametrize(
    "fatal_error",
    [
        GitHubAuthenticationError("401 bad credentials"),
        GitHubRateLimitError("429 rate limited"),
    ],
)
@pytest.mark.asyncio
async def test_workflow_run_logs_propagates_fatal_github_errors(
    mock_client: MagicMock,
    get_pr_workflow_run_logs: ToolFn,
    fatal_error: Exception,
) -> None:
    """Fatal auth and rate-limit errors propagate immediately without querying later workflow runs."""
    mock_client.get_pr_details = AsyncMock(return_value={"number": 22, "head": {"sha": "sha123"}})
    mock_client.get_workflow_runs_for_commit = AsyncMock(
        return_value={"total_count": 2, "workflow_runs": [_run(101, "First"), _run(102, "Second")]},
    )
    mock_client.get_workflow_run_jobs = AsyncMock(side_effect=fatal_error)

    with pytest.raises(type(fatal_error)):
        await get_pr_workflow_run_logs("owner", "repo", 22)
    assert mock_client.get_workflow_run_jobs.await_count == 1


@pytest.mark.parametrize("cancel_waiter", ["creator", "joiner"])
@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_shields_in_flight_poll_from_cancellation(
    mock_client: MagicMock,
    cancel_waiter: str,
) -> None:
    """Cancelling either waiter on a shared in-flight branch poll does not cancel the other."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def _check_runs(_owner: str, _repo: str, _ref: str) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]}

    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(side_effect=_check_runs)
    tool = _make_get_branch_ci_status(mock_client, delays=[0.0])

    task1 = asyncio.create_task(tool("owner", "repo", "main"))
    await started.wait()
    task2 = asyncio.create_task(tool("owner", "repo", "main"))
    await asyncio.sleep(0)

    cancelled, survivor = (task1, task2) if cancel_waiter == "creator" else (task2, task1)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    release.set()
    res = json.loads(await survivor)
    assert res["ci_status"] == "GREEN"
    assert mock_client.get_commit_check_runs.await_count == 1


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_cancels_poll_when_all_waiters_cancel(
    mock_client: MagicMock,
) -> None:
    """Cancelling all waiters cancels the underlying poll task and clears in_flight for future calls."""
    started = asyncio.Event()
    poll_cancelled = asyncio.Event()
    call_count = 0

    async def _check_runs(_owner: str, _repo: str, _ref: str) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                poll_cancelled.set()
                raise
        return {"check_runs": [{"name": "ci", "status": "completed", "conclusion": "success"}]}

    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(side_effect=_check_runs)
    tool = _make_get_branch_ci_status(mock_client, delays=[0.0])

    task1 = asyncio.create_task(tool("owner", "repo", "main"))
    await started.wait()
    task2 = asyncio.create_task(tool("owner", "repo", "main"))
    await asyncio.sleep(0)

    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1
    assert not poll_cancelled.is_set()

    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    await asyncio.wait_for(poll_cancelled.wait(), timeout=1.0)

    # A subsequent call starts a fresh poll cleanly rather than reusing the cancelled task.
    res = json.loads(await tool("owner", "repo", "main"))
    assert res["ci_status"] == "GREEN"
    assert call_count == 2


@pytest.mark.asyncio
async def test_tool_get_branch_ci_status_live_waiter_receives_exception(
    mock_client: MagicMock,
) -> None:
    """A live waiter still receives an exception raised by _fetch_and_poll despite the done callback."""
    mock_client.get_commit_status = AsyncMock(return_value={"statuses": []})
    mock_client.get_commit_check_runs = AsyncMock(side_effect=RuntimeError("poll boom"))
    tool = _make_get_branch_ci_status(mock_client, delays=[0.0])

    with pytest.raises(RuntimeError, match="poll boom"):
        await tool("owner", "repo", "main")

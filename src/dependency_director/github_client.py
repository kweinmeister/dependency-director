"""GitHub API client and HTTP error handling for dependency bot PR management."""

import asyncio
import functools
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from http import HTTPStatus
from typing import Any, cast

import httpx
from pydantic import ValidationError

from dependency_director.config import (
    RATE_LIMIT_BASE_DELAY_SECONDS,
    RATE_LIMIT_MAX_ATTEMPTS,
    RATE_LIMIT_MAX_DELAY_SECONDS,
)
from dependency_director.schemas import (
    ChangedFile,
    CommitDetails,
    CommitResponse,
    CommitSummary,
    GitHubUser,
    PatchedFile,
    PullRequest,
    PullRequestBody,
    RepositoryPayload,
    RepoVisibility,
)

logger = logging.getLogger(__name__)
OWNER_RE = re.compile(r"^[a-zA-Z0-9-]{1,39}$")
REPO_RE = re.compile(r"^[a-zA-Z0-9._-]{1,100}$")
_LIST_PAGE_SIZE = 100


class GitHubClientError(Exception):
    """Base exception for GitHubClient errors."""


class GitHubAuthenticationError(GitHubClientError):
    """Exception raised for 401/403 errors."""


class GitHubForbiddenError(GitHubAuthenticationError):
    """Exception raised specifically for 403 Forbidden (non-rate-limit) errors."""


class GitHubNotFoundError(GitHubClientError):
    """Exception raised for 404 errors."""


class GitHubRateLimitError(GitHubClientError):
    """Exception raised when GitHub refuses a request for rate-limit reasons.

    Attributes:
        retry_after: Seconds GitHub asked the caller to wait, or None when it
            gave no advice and the caller should back off on its own schedule.

    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        """Record the message and the pause GitHub requested, if any."""
        super().__init__(message)
        self.retry_after = retry_after


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Return the pause GitHub asked for, or None if it named none."""
    raw = response.headers.get("retry-after", "")
    try:
        return max(float(raw), 0.0)
    except ValueError:
        # GitHub may spell Retry-After as an HTTP date. Treat that the same as
        # an absent header and let exponential backoff pick the delay.
        return None


def _retry_delay(attempt: int, retry_after: float | None = None) -> float:
    """Return the backoff delay in seconds for a retry attempt."""
    if retry_after is not None:
        return retry_after
    return float(RATE_LIMIT_BASE_DELAY_SECONDS * 2 ** (attempt - 1))


def _is_rate_limited(response: httpx.Response) -> bool:
    """Report whether a refusal is a rate limit rather than a permission problem.

    A 429 always is. A 403 only counts when GitHub says so — a secondary limit
    sends 'Retry-After' and an exhausted primary limit sends
    'x-ratelimit-remaining: 0'. A missing-scope 403 sends neither, and retrying
    it would stall the run without ever succeeding.
    """
    if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
        return True
    if response.status_code != HTTPStatus.FORBIDDEN:
        return False
    return "retry-after" in response.headers or response.headers.get("x-ratelimit-remaining") == "0"


def _github_error_detail(response: httpx.Response) -> str:
    """Summarize GitHub's own explanation of a refusal, or '' when it gave none.

    GitHub puts the actionable part of a 4xx in the body: 'message' names the
    class of problem and 'errors' names the specific one. A 422 on the pulls
    endpoint means 'a pull request already exists', 'no commits between', or
    an invalid head, and the status code alone distinguishes none of them.
    """
    try:
        payload = response.json()
    except (ValueError, httpx.ResponseNotRead):
        return ""
    if not isinstance(payload, dict):
        return ""

    parts: list[str] = []
    message = payload.get("message")
    if isinstance(message, str) and message:
        parts.append(message)

    errors = payload.get("errors")
    if isinstance(errors, list):
        for error in errors:
            detail = error.get("message") or error.get("code") if isinstance(error, dict) else error
            if isinstance(detail, str) and detail:
                parts.append(detail)
    return " — ".join(parts)


def _parse_json(response: httpx.Response) -> Any:
    """Decode a JSON response body, raising GitHubClientError on invalid JSON."""
    try:
        return response.json()
    except ValueError as exc:
        msg = f"GitHub API returned invalid JSON on {response.url}: {exc}"
        raise GitHubClientError(msg) from exc


def _raise_for_status(response: httpx.Response) -> None:
    """Raise on a 4xx/5xx, folding GitHub's explanation into the message.

    Re-raises the same exception type so callers that branch on
    ``exc.response.status_code`` keep working; only the message grows.
    """
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = _github_error_detail(response)
        if not detail:
            raise
        msg = f"{exc}\nGitHub said: {detail}"
        raise httpx.HTTPStatusError(msg, request=exc.request, response=response) from exc


def validate_repo_params(owner: str, repo: str) -> None:
    """Validate GitHub owner and repository names against allowed identifier patterns."""
    if not OWNER_RE.match(owner):
        msg = f"Invalid owner name: {owner!r}"
        raise ValueError(msg)
    if not REPO_RE.match(repo):
        msg = f"Invalid repository name: {repo!r}"
        raise ValueError(msg)


class GitHubClient:
    """Shared HTTP client for GitHub API calls. Created once per agent run."""

    def __init__(self, token: str | None = None) -> None:
        """Initialize GitHub API client with optional auth token."""
        self._user_cache: dict[str, str] = {}
        self.headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "dependency-director-agent",
        }
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

        async def check_api_errors(response: httpx.Response) -> None:
            if _is_rate_limited(response):
                msg = f"GitHub API error {response.status_code} on {response.url} - Rate limited."
                raise GitHubRateLimitError(msg, _retry_after_seconds(response))

            if response.status_code in (
                HTTPStatus.UNAUTHORIZED,
                HTTPStatus.FORBIDDEN,
                HTTPStatus.NOT_FOUND,
            ):
                # Don't fail-fast on the organization-first probe in get_repositories;
                # a 404 on /orgs/{owner}/repos means 'owner' may be a user account.
                if (
                    response.status_code == HTTPStatus.NOT_FOUND
                    and str(response.url).startswith("https://api.github.com/orgs/")
                    and "/repos" in str(response.url)
                ):
                    return

                msg = f"GitHub API error {response.status_code} on {response.url}"
                if response.status_code == HTTPStatus.UNAUTHORIZED:
                    msg += " - Unauthorized. Please verify your GITHUB_TOKEN."
                    raise GitHubAuthenticationError(msg)
                if response.status_code == HTTPStatus.FORBIDDEN:
                    msg += " - Forbidden. Please verify your token scopes and repository permissions."
                    raise GitHubForbiddenError(msg)
                if response.status_code == HTTPStatus.NOT_FOUND:
                    msg += " - Not Found. Please verify the owner/repository names exist and your token has access."
                    raise GitHubNotFoundError(msg)

        self.client = httpx.AsyncClient(event_hooks={"response": [check_api_errors]})

    async def _send_with_backoff(
        self,
        send: Callable[[], Awaitable[httpx.Response]],
        *,
        retry_on_read_timeout: bool = False,
    ) -> httpx.Response:
        """Issue a request, retrying rate limits and transient transport errors.

        Honours the pause GitHub asks for on rate limits and otherwise uses
        bounded exponential backoff, giving up once the attempts run out or the
        requested wait exceeds the ceiling. Always retries ``ConnectError``,
        ``ConnectTimeout``, and ``PoolTimeout`` (failed before any bytes left
        the client, so safe for all HTTP methods), and retries mid-response
        ``ReadError`` and all ``TimeoutException`` subclasses only when
        ``retry_on_read_timeout`` is True so mutating requests are not
        duplicated. Every other failure propagates untouched on the first
        attempt.
        """
        retryable: tuple[type[Exception], ...] = (
            (GitHubRateLimitError, httpx.ConnectError, httpx.ReadError, httpx.TimeoutException)
            if retry_on_read_timeout
            else (GitHubRateLimitError, httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
        )
        attempt = 0
        while True:
            try:
                return await send()
            except retryable as exc:
                attempt += 1
                retry_after = exc.retry_after if isinstance(exc, GitHubRateLimitError) else None
                wait = _retry_delay(attempt, retry_after)
                if attempt >= RATE_LIMIT_MAX_ATTEMPTS or wait > RATE_LIMIT_MAX_DELAY_SECONDS:
                    raise
                logger.warning(
                    "GitHub API %s; retrying in %.1fs (attempt %d/%d)",
                    type(exc).__name__,
                    wait,
                    attempt,
                    RATE_LIMIT_MAX_ATTEMPTS,
                )
                await asyncio.sleep(wait)

    async def _request(
        self,
        method: str,
        path: str,
        owner: str,
        repo: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        json_data: Any = None,
        follow_redirects: bool = False,
    ) -> httpx.Response:
        validate_repo_params(owner, repo)
        # rstrip so an empty path addresses the repository itself rather than
        # a trailing-slash URL.
        url = f"https://api.github.com/repos/{owner}/{repo}/{path.lstrip('/')}".rstrip("/")
        req_headers = {**self.headers, **(headers or {})}

        method_upper = method.upper()
        kwargs: dict[str, Any] = {"headers": req_headers}
        if follow_redirects:
            kwargs["follow_redirects"] = True

        send: Callable[[], Awaitable[httpx.Response]]
        if method_upper == "GET":
            if params is not None:
                kwargs["params"] = params
            send = functools.partial(self.client.get, url, **kwargs)
        elif method_upper == "PUT":
            if json_data is not None:
                kwargs["json"] = json_data
            send = functools.partial(self.client.put, url, **kwargs)
        elif method_upper == "POST":
            if json_data is not None:
                kwargs["json"] = json_data
            send = functools.partial(self.client.post, url, **kwargs)
        else:
            if params is not None:
                kwargs["params"] = params
            if json_data is not None:
                kwargs["json"] = json_data
            send = functools.partial(self.client.request, method, url, **kwargs)

        response = await self._send_with_backoff(send, retry_on_read_timeout=method_upper in ("GET", "HEAD"))
        _raise_for_status(response)
        return response

    async def _get(
        self,
        path: str,
        owner: str,
        repo: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        follow_redirects: bool = False,
    ) -> httpx.Response:
        return await self._request(
            "GET",
            path,
            owner,
            repo,
            params=params,
            headers=headers,
            follow_redirects=follow_redirects,
        )

    async def _put(
        self,
        path: str,
        owner: str,
        repo: str,
        json_data: Any = None,
    ) -> httpx.Response:
        return await self._request(
            "PUT",
            path,
            owner,
            repo,
            json_data=json_data,
        )

    async def _post(
        self,
        path: str,
        owner: str,
        repo: str,
        json_data: Any = None,
    ) -> httpx.Response:
        return await self._request(
            "POST",
            path,
            owner,
            repo,
            json_data=json_data,
        )

    async def _list_paginated(
        self,
        path: str,
        owner: str,
        repo: str,
        params: dict[str, Any] | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        page = 1
        req_params = dict(params or {})
        req_params["per_page"] = _LIST_PAGE_SIZE
        while True:
            req_params["page"] = page
            response = await self._get(path, owner, repo, params=req_params)
            data = _parse_json(response)
            if not isinstance(data, list):
                msg = f"GitHub API returned unexpected payload on {response.url}: expected list"
                raise GitHubClientError(msg)
            if not data:
                break
            for item in data:
                yield item
            if len(data) < _LIST_PAGE_SIZE:
                break
            page += 1

    async def get_pr_author(self, owner: str, repo: str, pr_number: int) -> str:
        """Get the GitHub username/login of a pull request author."""
        data = await self.get_pr_details(owner, repo, pr_number)
        return PullRequest.model_validate(data).author

    async def get_pr_body(self, owner: str, repo: str, pr_number: int) -> str:
        """Get the description/changelog body of a pull request."""
        data = await self.get_pr_details(owner, repo, pr_number)
        return PullRequestBody.model_validate(data).body

    async def merge_pr(self, owner: str, repo: str, pr_number: int) -> dict[str, Any]:
        """Merge a pull request using the squash-and-merge method."""
        response = await self._put(
            f"pulls/{pr_number}/merge",
            owner,
            repo,
            json_data={"merge_method": "squash"},
        )
        return cast("dict[str, Any]", _parse_json(response))

    async def comment_on_pr(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        body: str,
    ) -> dict[str, Any]:
        """Create a comment on the specified pull request/issue."""
        response = await self._post(
            f"issues/{pr_number}/comments",
            owner,
            repo,
            json_data={"body": body},
        )
        return cast("dict[str, Any]", _parse_json(response))

    async def create_pull_request(
        self,
        owner: str,
        repo: str,
        *,
        title: str,
        head: str,
        base: str,
        body: str,
    ) -> dict[str, Any]:
        """Open a pull request from ``head`` into ``base``."""
        response = await self._post(
            "pulls",
            owner,
            repo,
            json_data={"title": title, "head": head, "base": base, "body": body},
        )
        return cast("dict[str, Any]", _parse_json(response))

    async def find_open_pr_for_head(
        self,
        owner: str,
        repo: str,
        head_branch: str,
    ) -> PullRequest | None:
        """Return the open pull request whose head is ``head_branch``, if any.

        GitHub permits only one open pull request per head branch, so this
        answers the question a duplicate 'create' would otherwise answer with
        an unexplained 422. A branch name may arrive already qualified as
        'owner:branch'; a git ref cannot contain a colon, so the last segment
        is the branch either way.
        """
        branch = head_branch.rsplit(":", 1)[-1]
        response = await self._get(
            "pulls",
            owner,
            repo,
            params={"head": f"{owner}:{branch}", "state": "open"},
        )
        data = _parse_json(response)
        if not isinstance(data, list) or not data:
            return None
        return PullRequest.model_validate(data[0])

    async def check_repo_accessible(self, owner: str, repo: str) -> RepositoryPayload:
        """Verify that a repository exists and is accessible with the current token."""
        response = await self._get("", owner, repo)
        return RepositoryPayload.model_validate(_parse_json(response))

    async def get_default_branch(self, owner: str, repo: str) -> str:
        """Fetch the repository's default branch, falling back to ``main``."""
        return (await self.check_repo_accessible(owner, repo)).default_branch or "main"

    async def list_pr_commits(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> list[dict[str, Any]]:
        """Fetch the commits on a pull request's head branch."""
        return [c async for c in self._list_paginated(f"pulls/{pr_number}/commits", owner, repo)]

    async def list_issue_comments(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> list[dict[str, Any]]:
        """Fetch issue/PR comments on a pull request."""
        return [c async for c in self._list_paginated(f"issues/{pr_number}/comments", owner, repo)]

    async def get_pr_reviews(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> list[dict[str, Any]]:
        """Fetch all reviews and comments on a pull request."""
        return [r async for r in self._list_paginated(f"pulls/{pr_number}/reviews", owner, repo)]

    async def get_pr_details(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> dict[str, Any]:
        """Fetch general details of a specific pull request."""
        response = await self._get(f"pulls/{pr_number}", owner, repo)
        return cast("dict[str, Any]", _parse_json(response))

    async def _get_paginated_envelope(
        self,
        path: str,
        owner: str,
        repo: str,
        items_key: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Collect all pages from a GitHub envelope endpoint (``{total_count, <items_key>}``)."""
        per_page = 100
        page = 1
        all_items: list[Any] = []
        total_count = 0

        while True:
            req_params = {**(params or {}), "per_page": per_page, "page": page}
            response = await self._get(path, owner, repo, params=req_params)
            data = _parse_json(response)
            if not isinstance(data, dict):
                msg = f"GitHub API returned unexpected payload on {response.url}: expected object"
                raise GitHubClientError(msg)
            page_items = data.get(items_key) or []
            all_items.extend(page_items)
            raw_total = data.get("total_count")
            total_count = len(all_items) if raw_total is None else raw_total
            if not page_items or len(page_items) < per_page or len(all_items) >= total_count:
                break
            page += 1

        return {"total_count": total_count, items_key: all_items}

    async def get_commit_check_runs(
        self,
        owner: str,
        repo: str,
        ref: str,
    ) -> dict[str, Any]:
        """Fetch the latest check runs for a commit reference across pages."""
        return await self._get_paginated_envelope(
            f"commits/{ref}/check-runs",
            owner,
            repo,
            "check_runs",
            params={"filter": "latest"},
        )

    async def get_commit_status(
        self,
        owner: str,
        repo: str,
        ref: str,
    ) -> dict[str, Any]:
        """Fetch combined legacy commit status for a commit reference."""
        response = await self._get(f"commits/{ref}/status", owner, repo)
        return cast("dict[str, Any]", _parse_json(response))

    async def get_workflow_runs_for_commit(
        self,
        owner: str,
        repo: str,
        ref: str,
    ) -> dict[str, Any]:
        """Fetch all workflow runs associated with a commit reference across pages."""
        return await self._get_paginated_envelope(
            "actions/runs",
            owner,
            repo,
            "workflow_runs",
            params={"head_sha": ref},
        )

    async def get_workflow_run_jobs(
        self,
        owner: str,
        repo: str,
        run_id: int,
    ) -> dict[str, Any]:
        """Fetch the latest jobs for a workflow run across pages."""
        return await self._get_paginated_envelope(
            f"actions/runs/{run_id}/jobs",
            owner,
            repo,
            "jobs",
            params={"filter": "latest"},
        )

    async def rerun_workflow_run_failed_jobs(self, owner: str, repo: str, run_id: int) -> None:
        """Re-run only the failed jobs of an existing workflow run.

        GitHub returns ``201 Created`` with an empty body; the response is not
        JSON-decoded.
        """
        await self._post(f"actions/runs/{run_id}/rerun-failed-jobs", owner, repo)

    async def get_job_logs(self, owner: str, repo: str, job_id: int) -> str:
        """Fetch raw log text for a workflow run job."""
        response = await self._get(
            f"actions/jobs/{job_id}/logs",
            owner,
            repo,
            follow_redirects=True,
        )
        return response.text

    async def list_open_prs(
        self,
        owner: str,
        repo: str,
    ) -> list[PullRequest]:
        """Fetch all open pull requests, parsed into the slice we read.

        Validating here rather than passing raw dicts on keeps the fields this
        project depends on — the base ref above all — declared in one place
        instead of re-derived at every call site. The huge body/changelog
        payloads dependency bots produce are dropped by the model.
        """
        params = {
            "state": "open",
            "sort": "created",
            "direction": "asc",
        }
        return [
            PullRequest.model_validate(pr) async for pr in self._list_paginated("pulls", owner, repo, params=params)
        ]

    async def get_pr_diff(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> str:
        """Fetch the diff of a pull request as plain text."""
        response = await self._get(
            f"pulls/{pr_number}",
            owner,
            repo,
            headers={"Accept": "application/vnd.github.v3.diff"},
        )
        return response.text

    async def get_pr_files(
        self,
        owner: str,
        repo: str,
        pr_number: int,
    ) -> list[ChangedFile]:
        """Fetch the list of files changed in a pull request."""
        files: list[ChangedFile] = []
        async for f in self._list_paginated(f"pulls/{pr_number}/files", owner, repo):
            if not isinstance(f, dict) or not isinstance(f.get("filename"), str):
                msg = f"GitHub API returned malformed PR file entry for {owner}/{repo}#{pr_number}: missing 'filename'"
                raise GitHubClientError(msg)
            files.append(
                ChangedFile(
                    filename=f["filename"],
                    status=f.get("status", ""),
                    additions=f.get("additions", 0),
                    deletions=f.get("deletions", 0),
                ),
            )
        return files

    async def get_file_contents(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: str | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Fetch file contents (or a directory listing) from a repository.

        Returns a dict with 'name', 'path', 'size', 'content' (base64), and 'encoding'
        for files, or a list of entry dicts when ``path`` refers to a directory.
        """
        params = {"ref": ref} if ref else None
        response = await self._get(f"contents/{path}", owner, repo, params=params)
        return cast("dict[str, Any] | list[Any]", _parse_json(response))

    async def list_commits(
        self,
        owner: str,
        repo: str,
        sha: str | None = None,
        per_page: int = 30,
    ) -> list[CommitSummary]:
        """Fetch recent commits for a repository or branch."""
        params: dict[str, Any] = {"per_page": per_page}
        if sha:
            params["sha"] = sha
        response = await self._get("commits", owner, repo, params=params)
        data = _parse_json(response)
        if not isinstance(data, list):
            msg = f"GitHub API returned unexpected payload on {response.url}: expected list"
            raise GitHubClientError(msg)
        parsed = [CommitResponse.model_validate(item) for item in data]
        return [
            CommitSummary(
                sha=c.sha[:7],
                message=c.commit.message.split("\n")[0],
                author=c.commit.author_name,
                date=c.commit.author_date,
            )
            for c in parsed
        ]

    async def get_commit(
        self,
        owner: str,
        repo: str,
        sha: str,
    ) -> CommitDetails:
        """Fetch details of a specific commit."""
        response = await self._get(f"commits/{sha}", owner, repo)
        parsed = CommitResponse.model_validate(_parse_json(response))
        return CommitDetails(
            sha=parsed.sha,
            message=parsed.commit.message,
            author=parsed.commit.author_name,
            date=parsed.commit.author_date,
            files=[
                PatchedFile(
                    filename=f.filename,
                    status=f.status,
                    patch=f.patch,
                )
                for f in parsed.files
            ],
        )

    async def list_branches(
        self,
        owner: str,
        repo: str,
    ) -> list[str]:
        """Fetch branch names for a repository."""
        branches: list[str] = []
        async for b in self._list_paginated("branches", owner, repo):
            if not isinstance(b, dict) or not isinstance(b.get("name"), str):
                msg = f"GitHub API returned malformed branch entry for {owner}/{repo}: missing 'name'"
                raise GitHubClientError(msg)
            branches.append(b["name"])
        return branches

    async def _check_is_authenticated_user(self, owner: str) -> bool:
        if "Authorization" not in self.headers:
            return False

        token = self.headers["Authorization"]
        if token in self._user_cache:
            cached_login = self._user_cache[token]
            return bool(cached_login and cached_login.lower() == owner.lower())

        try:
            response = await self._send_with_backoff(
                functools.partial(
                    self.client.get,
                    "https://api.github.com/user",
                    headers=self.headers,
                ),
                retry_on_read_timeout=True,
            )
            _raise_for_status(response)
            user_data = _parse_json(response)
            if isinstance(user_data, dict):
                user = GitHubUser.model_validate(user_data)
                login = user.login or ""
                self._user_cache[token] = login
                return login.lower() == owner.lower()
        except (GitHubAuthenticationError, GitHubRateLimitError):
            # A rate limit says nothing about who the token belongs to.
            # Swallowing it here would silently fall back to the public
            # endpoint and hide half the owner's repositories.
            raise
        except (httpx.HTTPError, GitHubClientError, ValidationError) as exc:
            logger.debug("Falling back from /user probe for %s: %s", owner, type(exc).__name__)
        return False

    async def _fetch_repos_page(
        self,
        owner: str,
        endpoint_prefix: str,
        page: int,
        *,
        is_authenticated_user: bool,
    ) -> tuple[bool, str, list[dict[str, Any]]]:
        if is_authenticated_user:
            url = f"{endpoint_prefix}?affiliation=owner&per_page={_LIST_PAGE_SIZE}&page={page}"
        elif endpoint_prefix.startswith("https://api.github.com/orgs/"):
            url = f"{endpoint_prefix}?type=sources&per_page={_LIST_PAGE_SIZE}&page={page}"
        else:
            url = f"{endpoint_prefix}?type=owner&per_page={_LIST_PAGE_SIZE}&page={page}"

        try:
            response = await self._send_with_backoff(
                functools.partial(self.client.get, url, headers=self.headers),
                retry_on_read_timeout=True,
            )
            _raise_for_status(response)
            data = _parse_json(response)
            if not isinstance(data, list):
                msg = f"GitHub API returned unexpected payload on {response.url}: expected list"
                raise GitHubClientError(msg)
        except (httpx.HTTPStatusError, GitHubNotFoundError) as e:
            is_404 = isinstance(e, GitHubNotFoundError) or (
                isinstance(e, httpx.HTTPStatusError) and e.response.status_code == HTTPStatus.NOT_FOUND
            )
            # /user/repos (authenticated owner) or /orgs/{owner}/repos (org-first
            # probe) both fall back to /users/{owner}/repos on a page-1 404.
            if (
                page == 1
                and is_404
                and (is_authenticated_user or endpoint_prefix.startswith("https://api.github.com/orgs/"))
            ):
                endpoint_prefix = f"https://api.github.com/users/{owner}/repos"
                return await self._fetch_repos_page(owner, endpoint_prefix, page, is_authenticated_user=False)
            raise
        else:
            return is_authenticated_user, endpoint_prefix, data

    async def get_repositories(self, owner: str, *, visibility: RepoVisibility = "all") -> list[str]:
        """Fetch active, non-forked repositories from GitHub API.

        Forks are skipped because their dependency PRs belong upstream.
        Archived and disabled repositories are skipped because they reject
        pushes and merges, so scanning them can only waste a run.

        Uses pagination to get all repositories for the given owner.
        """
        validate_repo_params(owner, "placeholder-repo")

        is_authenticated_user = await self._check_is_authenticated_user(owner)

        if is_authenticated_user:
            endpoint_prefix = "https://api.github.com/user/repos"
        else:
            endpoint_prefix = f"https://api.github.com/orgs/{owner}/repos"

        repos: list[str] = []
        page = 1
        while True:
            is_authenticated_user, endpoint_prefix, repos_data = await self._fetch_repos_page(
                owner,
                endpoint_prefix,
                page,
                is_authenticated_user=is_authenticated_user,
            )
            if not repos_data:
                break

            parsed_repos = [RepositoryPayload.model_validate(raw) for raw in repos_data]
            repos.extend(
                f"{owner}/{repo.name}"
                for repo in parsed_repos
                if repo.name
                and not (repo.fork or repo.archived or repo.disabled)
                and repo.matches_visibility(visibility)
            )
            if len(repos_data) < _LIST_PAGE_SIZE:
                break
            page += 1

        return repos

    async def close(self) -> None:
        """Close the underlying HTTP client session."""
        await self.client.aclose()

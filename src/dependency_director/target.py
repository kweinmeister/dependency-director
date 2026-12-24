"""Parsing and validation for GitHub CLI target specifications."""

import sys
from urllib.parse import urlparse

import click
import httpx
from rich.console import Console

from dependency_director.github_client import GitHubClient, GitHubClientError, validate_repo_params
from dependency_director.render import console as default_console
from dependency_director.render import emit_line, err_console, format_error
from dependency_director.schemas import RepositoryPayload, RepoVisibility

# The hosts a target may name. Everything we do runs against api.github.com,
# so a target pointing anywhere else is a mistake, not a destination.
GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
_GITHUB_TOKEN_HELP = "   Get a token: run 'gh auth token' or visit https://github.com/settings/tokens"  # noqa: S105


def _require_github_host(host: str, target: str) -> None:
    """Reject a target that names a host we do not talk to.

    Only the path is ever read out of a target, and it is then looked up on
    api.github.com. Without this a clone URL for another forge, or a lookalike
    host, would quietly resolve to whatever github.com carries at that path.
    """
    if host.lower() not in GITHUB_HOSTS:
        msg = f"Invalid target '{target}'. Only {', '.join(sorted(GITHUB_HOSTS))} targets are supported."
        raise click.UsageError(msg)


def _parse_target_string(s: str, target: str) -> tuple[str, str | None]:
    """Parse a cleaned target string into (owner, full_repo | None).

    Handles SSH (git@), URL (https://), bare github.com/, and plain owner/repo formats.
    A trailing slash is tolerated on the host-qualified forms only.
    Raises click.UsageError on invalid input.
    """
    if "git@" in s and ":" in s:
        # e.g., git@github.com:owner/repo
        location, _, path = s.partition(":")
        _require_github_host(location.rpartition("@")[2], target)
        target_path = path.rstrip("/")
    elif "://" in s:
        # e.g., https://github.com/owner/repo. Read the host off the parse, not
        # the raw string: in https://github.com@evil.com/o/r it is the userinfo.
        parsed = urlparse(s)
        _require_github_host(parsed.hostname or "", target)
        target_path = parsed.path.strip("/")
    elif (host := s.partition("/")[0]).lower() in GITHUB_HOSTS:
        # e.g., github.com/owner/repo
        target_path = s[len(host) :].strip("/")
    else:
        target_path = s

    if "/" in target_path:
        owner, repo_part = target_path.split("/", 1)
        if not repo_part:
            msg = f"Invalid target '{target}'. Use 'owner/repo' format or just 'owner' to scan all repos."
            raise click.UsageError(msg)
        # Strip trailing slash but reject further nested paths
        repo_part = repo_part.rstrip("/")
        if not repo_part or "/" in repo_part:
            msg = f"Invalid target '{target}'. Use 'owner/repo' format or just 'owner' to scan all repos."
            raise click.UsageError(msg)
        return owner, f"{owner}/{repo_part}"

    if not target_path:
        msg = f"Invalid target '{target}'."
        raise click.UsageError(msg)

    return target_path, None


def resolve_target(target: str | None, default_owner: str | None) -> tuple[str, str | None]:
    """Resolve the owner and repository targets from the input string."""
    cleaned_default_owner = default_owner.strip() if default_owner else None
    if target is None:
        if cleaned_default_owner:
            owner, repo = cleaned_default_owner, None
            target_label = cleaned_default_owner
        else:
            msg = (
                "No target specified. Provide a GitHub user/org or owner/repo "
                "as an argument, or set DEPDIRECTOR_OWNER in your environment."
            )
            raise click.UsageError(msg)
    else:
        # Clean target string (remove .git suffix). Trailing slashes are left to
        # the parser: they are noise on a URL, but 'owner/' is a malformed repo.
        s = target.strip()
        s = s.removesuffix(".git")
        owner, repo = _parse_target_string(s, target)
        target_label = target

    repo_name = repo.split("/", 1)[1] if repo is not None else "placeholder"
    try:
        validate_repo_params(owner, repo_name)
    except ValueError as exc:
        msg = f"Invalid target '{target_label}': {exc}"
        raise click.UsageError(msg) from exc

    return owner, repo


def require_github_token_for_visibility(token: str, visibility: RepoVisibility) -> None:
    """Exit 1 when filtering for private/internal repositories without GITHUB_TOKEN."""
    if not token and visibility in ("private", "internal"):
        emit_line(
            err_console,
            f"❌ GITHUB_TOKEN is required when filtering for '{visibility}' repositories.\n{_GITHUB_TOKEN_HELP}",
            style="error",
        )
        sys.exit(1)


def check_github_token(token: str, visibility: RepoVisibility) -> None:
    """Validate GITHUB_TOKEN presence, failing fast for private/internal filters."""
    require_github_token_for_visibility(token, visibility)
    if not token:
        emit_line(
            err_console,
            f"⚠️ GITHUB_TOKEN is not set. API calls to private repos will fail.\n{_GITHUB_TOKEN_HELP}",
            style="warning.detail",
        )


async def check_repo_accessible_or_exit(client: GitHubClient, repo: str) -> RepositoryPayload:
    """Verify a single ``owner/repo`` target is accessible, exiting on failure."""
    owner_name, repo_name = repo.split("/", 1)
    try:
        return await client.check_repo_accessible(owner_name, repo_name)
    except (httpx.HTTPError, GitHubClientError, ValueError) as e:
        emit_line(
            err_console,
            f"❌ Failed to access repository '{repo}': {format_error(e)}",
            style="error",
        )
        sys.exit(1)


def check_repo_visibility(
    repo: str,
    repo_info: RepositoryPayload,
    visibility: RepoVisibility,
    *,
    console: Console | None = None,
) -> bool:
    """Return True if ``repo_info`` matches ``visibility``, else print a skip line.

    Custom ``console`` instances should be configured with ``dependency_director.render.THEME``.
    """
    if not repo_info.matches_visibility(visibility):
        active_console = console or default_console
        emit_line(
            active_console,
            f"⏭ Skipping {repo} — visibility is '{repo_info.visibility}' (filter: '{visibility}').",
            style="warning.detail",
        )
        return False
    return True

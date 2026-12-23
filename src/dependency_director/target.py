"""Parsing and validation for GitHub CLI target specifications."""

from urllib.parse import urlparse

import click

# The hosts a target may name. Everything we do runs against api.github.com,
# so a target pointing anywhere else is a mistake, not a destination.
GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})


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
    if not target:
        if default_owner:
            return default_owner, None
        msg = (
            "No target specified. Provide a GitHub user/org or owner/repo "
            "as an argument, or set DEPDIRECTOR_OWNER in your environment."
        )
        raise click.UsageError(msg)

    # Clean target string (remove .git suffix). Trailing slashes are left to
    # the parser: they are noise on a URL, but 'owner/' is a malformed repo.
    s = target.strip()
    s = s.removesuffix(".git")

    return _parse_target_string(s, target)

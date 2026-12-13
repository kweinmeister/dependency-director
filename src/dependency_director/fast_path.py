"""Deterministic fast path for merging pure-green dependency PRs without invoking the LLM."""

import asyncio
from collections.abc import Sequence

import click
import httpx
from pydantic import ValidationError
from rich.console import Console

from dependency_director.config import BotConfig
from dependency_director.github_client import GitHubClient, GitHubNotFoundError
from dependency_director.render import render_repo_header
from dependency_director.schemas import PrStatus, PullRequest
from dependency_director.tools import _check_ci, _make_merge_bot_pr, _make_wait_for_ci

_INITIAL_STATUS_CONCURRENCY = 5


def _is_green_and_clean(ci_status: str, merge_status: str) -> bool:
    """Return True when a PR's CI is passing (or absent) and its merge state is CLEAN."""
    return ci_status in ("GREEN", "NONE") and merge_status == "CLEAN"


def _parse_pr_status(payload: str) -> PrStatus | None:
    """Parse a PrStatus JSON string from wait_for_ci, returning None on timeout or invalid JSON."""
    try:
        return PrStatus.model_validate_json(payload)
    except ValidationError:
        return None


async def try_merge_green_prs_fast_path(
    owner: str,
    repo_name: str,
    bot_prs: Sequence[PullRequest],
    client: GitHubClient,
    bots: list[BotConfig],
    *,
    dry_run: bool,
    progress_prefix: str = "",
    repo_label: str | None = None,
    console: Console | None = None,
) -> list[PullRequest]:
    """Deterministically merge open bot PRs when every PR is immediately green and clean.

    Returns the remaining PRs that still require the LLM agent. An empty list means
    every PR was handled deterministically with zero LLM tokens.
    """
    if not bot_prs:
        return []

    semaphore = asyncio.Semaphore(_INITIAL_STATUS_CONCURRENCY)

    async def _bounded_check_ci(pr_number: int) -> tuple[str, str, str]:
        async with semaphore:
            return await _check_ci(client, owner, repo_name, pr_number)

    initial_statuses = await asyncio.gather(*(_bounded_check_ci(pr.number) for pr in bot_prs))

    if not all(_is_green_and_clean(ci_status, merge_status) for ci_status, merge_status, _ in initial_statuses):
        return list(bot_prs)

    active_console = console or Console(highlight=False)
    mode_str = "0 LLM tokens · dry-run" if dry_run else "0 LLM tokens"
    render_repo_header(
        active_console,
        f"{owner}/{repo_name}",
        "fast path",
        mode_str,
        progress_prefix=progress_prefix,
    )
    label_prefix = f"[{repo_label}] " if repo_label else ""
    for pr in bot_prs:
        click.echo(f"  {label_prefix}• #{pr.number} {pr.title} — GREEN")

    merge_bot_pr = _make_merge_bot_pr(client, bots, dry_run=dry_run)
    wait_for_ci = _make_wait_for_ci(client)

    for idx, pr in enumerate(bot_prs):
        if idx > 0 and not dry_run:
            initial_ci = initial_statuses[idx][0]
            if initial_ci == "NONE":
                ci_status, merge_status, _ = await _check_ci(client, owner, repo_name, pr.number)
                is_ready = _is_green_and_clean(ci_status, merge_status)
            else:
                status_payload = await wait_for_ci(owner, repo_name, pr.number)
                parsed = _parse_pr_status(status_payload)
                is_ready = parsed is not None and _is_green_and_clean(parsed.ci_status, parsed.merge_status)
            if not is_ready:
                click.echo(f"  {label_prefix}↪ #{pr.number} is no longer green/clean; handing remaining PRs to agent.")
                return list(bot_prs[idx:])

        if dry_run:
            click.echo(f"  {label_prefix}→ [DRY-RUN] Merging #{pr.number} (green)")
        else:
            click.echo(f"  {label_prefix}→ Merging #{pr.number} (green)")

        try:
            merge_result = await merge_bot_pr(owner, repo_name, pr.number)
        except (httpx.HTTPStatusError, PermissionError, GitHubNotFoundError) as exc:
            click.echo(f"  {label_prefix}↪ #{pr.number} merge failed ({exc}); handing remaining PRs to agent.")
            return list(bot_prs[idx:])
        if not dry_run and not merge_result.startswith("Successfully merged"):
            click.echo(f"  {label_prefix}↪ #{pr.number} could not be merged; handing remaining PRs to agent.")
            return list(bot_prs[idx:])

        if dry_run:
            click.echo(f"  {label_prefix}{merge_result}")
        else:
            click.echo(f"  {label_prefix}✓ #{pr.number} merged")

    return []

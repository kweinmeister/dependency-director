"""Deterministic fast path for merging pure-green dependency PRs without invoking the LLM."""

import asyncio
import logging
from collections.abc import Sequence

import httpx
from pydantic import ValidationError
from rich.console import Console

from dependency_director.config import BotConfig
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from dependency_director.render import console as default_console
from dependency_director.render import emit_line, format_error, render_repo_header
from dependency_director.schemas import CiStatus, MergeStatus, PrStatus, PullRequest
from dependency_director.tools import ToolFn, _check_ci, _make_merge_bot_pr, _make_rebase_bot_pr, _make_wait_for_ci

logger = logging.getLogger(__name__)
INITIAL_STATUS_CONCURRENCY = 5


def is_green_and_clean(ci_status: CiStatus, merge_status: MergeStatus) -> bool:
    """Return True when a PR's CI is passing (or absent) and its merge state is CLEAN."""
    return ci_status in ("GREEN", "NONE") and merge_status == "CLEAN"


def _needs_rebase(ci_status: CiStatus, merge_status: MergeStatus) -> bool:
    """Return True when a PR became CONFLICT or BEHIND without failing CI."""
    return merge_status in ("CONFLICT", "BEHIND") and ci_status != "RED"


def parse_pr_status(payload: str) -> PrStatus | None:
    """Parse a PrStatus JSON string from wait_for_ci, returning None on timeout or invalid JSON."""
    try:
        return PrStatus.model_validate_json(payload)
    except ValidationError:
        return None


async def list_open_bot_prs(
    client: GitHubClient,
    owner: str,
    repo_name: str,
    bots: Sequence[BotConfig],
) -> list[PullRequest]:
    """List open pull requests authored by the configured dependency bots."""
    open_prs = await client.list_open_prs(owner, repo_name)
    allowed_authors = {b.author for b in bots}
    return [pr for pr in open_prs if pr.author in allowed_authors]


async def check_prs_ci(
    client: GitHubClient,
    owner: str,
    repo_name: str,
    pr_numbers: Sequence[int],
) -> list[PrStatus]:
    """Check CI and merge status for multiple PRs with bounded concurrency."""
    semaphore = asyncio.Semaphore(INITIAL_STATUS_CONCURRENCY)

    async def _bounded_check_ci(pr_number: int) -> PrStatus:
        async with semaphore:
            return await _check_ci(client, owner, repo_name, pr_number)

    results = await asyncio.gather(
        *(_bounded_check_ci(pr_number) for pr_number in pr_numbers),
        return_exceptions=True,
    )
    statuses: list[PrStatus] = []
    for pr_number, result in zip(pr_numbers, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception) or isinstance(
                result,
                (GitHubAuthenticationError, GitHubRateLimitError),
            ):
                raise result
            logger.warning(
                "Failed to check CI status for %s/%s#%d: %s",
                owner,
                repo_name,
                pr_number,
                format_error(result),
            )
            statuses.append(
                PrStatus(
                    pr_number=pr_number,
                    title="",
                    head_sha="",
                    head_ref="",
                    base_ref="",
                    mergeable=None,
                    mergeable_state=None,
                    ci_status="NONE",
                    merge_status="UNKNOWN",
                    checks=[],
                ),
            )
        else:
            statuses.append(result)
    return statuses


async def _try_rebase_pr(
    rebase_bot_pr: ToolFn,
    owner: str,
    repo_name: str,
    pr_number: int,
    merge_status: MergeStatus,
    label_prefix: str,
    active_console: Console,
) -> bool:
    """Request a bot rebase and return True when the PR is handled and can be skipped."""
    reason = merge_status.lower()
    emit_line(active_console, f"  {label_prefix}→ Rebasing #{pr_number} ({reason})")
    try:
        rebase_result = await rebase_bot_pr(owner, repo_name, pr_number)
    except (
        httpx.HTTPStatusError,
        httpx.RequestError,
        PermissionError,
        GitHubNotFoundError,
        ValidationError,
    ) as exc:
        emit_line(
            active_console, f"  {label_prefix}↪ #{pr_number} rebase failed ({format_error(exc)}); handing to agent."
        )
        return False
    if rebase_result.startswith("Successfully requested rebase"):
        emit_line(active_console, f"  {label_prefix}⏭ #{pr_number} skipped (rebase requested)")
        return True
    if rebase_result.startswith("Rebase already requested"):
        emit_line(active_console, f"  {label_prefix}⏭ #{pr_number} skipped (rebase already requested)")
        return True
    emit_line(active_console, f"  {label_prefix}↪ #{pr_number} rebase refused; handing to agent.")
    return False


async def try_merge_green_prs_fast_path(
    owner: str,
    repo_name: str,
    bot_prs: Sequence[PullRequest],
    client: GitHubClient,
    bots: Sequence[BotConfig],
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

    initial_statuses = await check_prs_ci(client, owner, repo_name, [pr.number for pr in bot_prs])

    if not all(is_green_and_clean(s.ci_status, s.merge_status) for s in initial_statuses):
        return list(bot_prs)

    active_console = console or default_console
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
        emit_line(active_console, f"  {label_prefix}• #{pr.number} {pr.title} — GREEN")

    merge_bot_pr = _make_merge_bot_pr(client, bots, dry_run=dry_run)
    rebase_bot_pr = None if dry_run else _make_rebase_bot_pr(client, bots, dry_run=False)
    wait_for_ci = _make_wait_for_ci(client)
    remaining: list[PullRequest] = []

    for idx, pr in enumerate(bot_prs):
        if idx > 0 and not dry_run:
            assert rebase_bot_pr is not None
            initial_ci = initial_statuses[idx].ci_status
            if initial_ci == "NONE":
                status = await _check_ci(client, owner, repo_name, pr.number)
                ci_status, merge_status = status.ci_status, status.merge_status
            else:
                status_payload = await wait_for_ci(owner, repo_name, pr.number)
                parsed = parse_pr_status(status_payload)
                if parsed is None:
                    logger.debug(
                        "Unparseable PR status payload for %s/%s#%d: %r",
                        owner,
                        repo_name,
                        pr.number,
                        status_payload,
                    )
                    # Stop early on timeout/unparseable status to avoid hammering a stalled or failing API.
                    emit_line(
                        active_console,
                        f"  {label_prefix}↪ #{pr.number} is no longer green/clean; handing remaining PRs to agent.",
                    )
                    remaining.extend(bot_prs[idx:])
                    return remaining
                ci_status, merge_status = parsed.ci_status, parsed.merge_status

            if _needs_rebase(ci_status, merge_status):
                handled = await _try_rebase_pr(
                    rebase_bot_pr,
                    owner,
                    repo_name,
                    pr.number,
                    merge_status,
                    label_prefix,
                    active_console,
                )
                if not handled:
                    remaining.append(pr)
                continue

            if not is_green_and_clean(ci_status, merge_status):
                emit_line(active_console, f"  {label_prefix}↪ #{pr.number} is no longer green/clean; handing to agent.")
                remaining.append(pr)
                continue

        if not dry_run:
            emit_line(active_console, f"  {label_prefix}→ Merging #{pr.number} (green)")

        try:
            merge_result = await merge_bot_pr(owner, repo_name, pr.number)
        except (
            httpx.HTTPStatusError,
            httpx.RequestError,
            PermissionError,
            GitHubNotFoundError,
            ValidationError,
        ) as exc:
            # Stop early on merge failure to preserve merge-order safety and avoid hammering a failing API.
            emit_line(
                active_console,
                f"  {label_prefix}↪ #{pr.number} merge failed ({format_error(exc)}); handing remaining PRs to agent.",
            )
            remaining.extend(bot_prs[idx:])
            return remaining
        if not dry_run and not merge_result.startswith("Successfully merged"):
            # Stop early on unexpected non-merge result to preserve merge-order safety.
            emit_line(
                active_console,
                f"  {label_prefix}↪ #{pr.number} could not be merged; handing remaining PRs to agent.",
            )
            remaining.extend(bot_prs[idx:])
            return remaining

        if dry_run:
            emit_line(active_console, f"  {label_prefix}→ {merge_result}")
        else:
            emit_line(active_console, f"  {label_prefix}✓ #{pr.number} merged")

    return remaining

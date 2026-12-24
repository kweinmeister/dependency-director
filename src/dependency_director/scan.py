"""Multi-repo PR discovery and bounded concurrent repository orchestration."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from typing import Any, NamedTuple

from rich.console import Console

from dependency_director.config import BotConfig
from dependency_director.fast_path import list_open_bot_prs
from dependency_director.github_client import GitHubClient
from dependency_director.metrics import RepoRunResult
from dependency_director.render import emit_line, format_error
from dependency_director.schemas import PullRequest, RepoVisibility

logger = logging.getLogger(__name__)
DISCOVERY_CONCURRENCY = 8


class RepoDiscovery(NamedTuple):
    """Result of probing a single repository for open dependency-bot PRs."""

    repo: str
    bot_prs: list[PullRequest] | None
    error: str | None
    duration_seconds: float


async def discover_open_bot_prs(
    repos: Sequence[str],
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    concurrency: int = DISCOVERY_CONCURRENCY,
    check_open_prs_fn: Callable[
        [str, str, GitHubClient, Sequence[BotConfig]],
        Awaitable[list[PullRequest]],
    ]
    | None = None,
) -> list[RepoDiscovery]:
    """Concurrently check open bot PRs across repositories using a shared GitHubClient."""
    semaphore = asyncio.Semaphore(concurrency)
    probe_fn = check_open_prs_fn or (
        lambda owner, repo_name, gh, configured_bots: list_open_bot_prs(gh, owner, repo_name, configured_bots)
    )

    async def _probe(repo: str) -> RepoDiscovery:
        async with semaphore:
            started = time.perf_counter()
            try:
                owner, repo_name = repo.split("/", 1)
                bot_prs = await probe_fn(owner, repo_name, client, bots)
            except Exception as exc:
                logger.debug("Discovery failed for repository %s", repo, exc_info=True)
                return RepoDiscovery(
                    repo=repo,
                    bot_prs=None,
                    error=format_error(exc),
                    duration_seconds=round(time.perf_counter() - started, 3),
                )
            return RepoDiscovery(
                repo=repo,
                bot_prs=bot_prs,
                error=None,
                duration_seconds=round(time.perf_counter() - started, 3),
            )

    return list(await asyncio.gather(*(_probe(r) for r in repos)))


async def run_multi_repo_scan(
    owner: str,
    repos: Sequence[str],
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    concurrency: int,
    visibility: RepoVisibility,
    dry_run: bool,
    auto_merge: bool,
    active_console: Console,
    run_repo_fn: Callable[..., Awaitable[RepoRunResult]],
    check_open_prs_fn: Callable[
        [str, str, GitHubClient, Sequence[BotConfig]],
        Awaitable[list[PullRequest]],
    ],
    status_spinner_fn: Callable[..., AbstractContextManager[None]],
    render_summary_fn: Callable[..., None],
    repo_kwargs: dict[str, Any],
) -> list[RepoRunResult]:
    """Discover open bot PRs concurrently, process active repos under ``concurrency``, and render rollup."""
    vis_label = f"{visibility} " if visibility != "all" else ""
    scan_started = time.perf_counter()
    discovery_concurrency = max(concurrency, DISCOVERY_CONCURRENCY)
    scan_msg = f"Scanning {len(repos)} {vis_label}repositories for open bot PRs..."
    with status_spinner_fn(scan_msg, fallback_console=active_console):
        discovered = await discover_open_bot_prs(
            repos,
            client,
            bots,
            concurrency=discovery_concurrency,
            check_open_prs_fn=check_open_prs_fn,
        )

    active_entries: list[tuple[int, str, list[PullRequest]]] = []
    results_by_idx: dict[int, RepoRunResult] = {}
    for pos, item in enumerate(discovered):
        if item.error is not None:
            emit_line(active_console, f"❌ Error scanning repository {item.repo}: {item.error}", style="error")
            results_by_idx[pos] = RepoRunResult(
                repo=item.repo,
                status="failed",
                error=item.error,
                duration_seconds=item.duration_seconds,
            )
        elif not item.bot_prs:
            results_by_idx[pos] = RepoRunResult(
                repo=item.repo,
                status="no_prs",
                duration_seconds=item.duration_seconds,
            )
        else:
            active_entries.append((pos, item.repo, item.bot_prs))

    idle_count = sum(1 for res in results_by_idx.values() if res.status == "no_prs")
    if not active_entries:
        if not any(res.status == "failed" for res in results_by_idx.values()):
            emit_line(
                active_console,
                f"ℹ️  No open bot PRs found across {len(repos)} {vis_label}repositories.",  # noqa: RUF001
                style="info",
            )
        ordered_results = [results_by_idx[i] for i in range(len(repos))]
        render_summary_fn(
            active_console,
            owner,
            ordered_results,
            visibility=visibility,
            dry_run=dry_run,
            auto_merge=auto_merge,
            duration_seconds=round(time.perf_counter() - scan_started, 3),
        )
        return ordered_results

    if idle_count:
        emit_line(
            active_console,
            (
                f"📚 Found {len(active_entries)} {vis_label}repositories with open bot PRs "
                f"({idle_count} idle of {len(repos)}) — processing with concurrency={concurrency}."
            ),
            style="success",
        )
    else:
        emit_line(
            active_console,
            f"📚 Found {len(active_entries)} {vis_label}repositories to process with concurrency={concurrency}.",
            style="success",
        )

    semaphore = asyncio.Semaphore(concurrency)
    total_active = len(active_entries)
    idx_width = len(str(total_active))

    async def worker(
        display_idx: int,
        orig_pos: int,
        r: str,
        bot_prs: list[PullRequest],
    ) -> tuple[int, RepoRunResult]:
        progress = f"[{display_idx:>{idx_width}}/{total_active}]"
        repo_label = r.rsplit("/", 1)[-1] if concurrency > 1 else None
        async with semaphore:
            worker_started = time.perf_counter()
            try:
                result = await run_repo_fn(
                    r,
                    quiet_no_prs=True,
                    progress_prefix=progress,
                    repo_label=repo_label,
                    client=client,
                    prefetched_bot_prs=bot_prs,
                    **repo_kwargs,
                )
            except Exception as e:
                logger.debug("Unhandled error processing repository %s", r, exc_info=True)
                err_msg = format_error(e)
                emit_line(
                    active_console,
                    f"❌ {progress} Error processing repository {r}: {err_msg}",
                    style="error",
                )
                return orig_pos, RepoRunResult(
                    repo=r,
                    status="failed",
                    error=err_msg,
                    duration_seconds=round(time.perf_counter() - worker_started, 3),
                )

            if result.status == "no_prs":
                emit_line(active_console, f"⏭ {progress} {r} — no open bot PRs", style="muted")
            elif result.status == "failed":
                err_suffix = f": {result.error}" if result.error else ""
                emit_line(
                    active_console,
                    f"❌ {progress} Failed processing repository: {r}{err_suffix}",
                    style="error",
                )
            elif result.status == "incomplete":
                emit_line(
                    active_console,
                    f"⚠️  {progress} Finished with warnings (incomplete): {r}",
                    style="warning",
                )
            elif result.used_agent:
                emit_line(
                    active_console,
                    f"✅ {progress} Finished processing for repository: {r}",
                    style="success",
                )
            return orig_pos, result

    completed_active = await asyncio.gather(
        *(
            worker(display_idx, orig_pos, r, bot_prs)
            for display_idx, (orig_pos, r, bot_prs) in enumerate(active_entries, start=1)
        ),
    )
    results_by_idx.update(completed_active)
    ordered_results = [results_by_idx[i] for i in range(len(repos))]
    render_summary_fn(
        active_console,
        owner,
        ordered_results,
        visibility=visibility,
        dry_run=dry_run,
        auto_merge=auto_merge,
        duration_seconds=round(time.perf_counter() - scan_started, 3),
    )
    return ordered_results

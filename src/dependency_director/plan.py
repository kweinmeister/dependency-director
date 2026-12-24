"""Read-only ``--plan`` mode: preview open bot PRs and planned actions with 0 LLM tokens."""

import asyncio
import logging
import sys
import time
from collections.abc import Sequence

from rich.console import Console

from dependency_director.config import BotConfig, Settings
from dependency_director.fast_path import check_prs_ci, is_green_and_clean, list_open_bot_prs
from dependency_director.github_client import GitHubClient
from dependency_director.logging_config import current_repo
from dependency_director.render import console as default_console
from dependency_director.render import (
    emit_line,
    err_console,
    format_error,
    render_no_open_prs,
    render_plan_summary,
    render_repo_header,
    status_spinner,
)
from dependency_director.schemas import (
    CiStatus,
    MergeStatus,
    PlannedAction,
    PlannedPr,
    PlanReport,
    RepoPlan,
    RepoVisibility,
)
from dependency_director.target import check_github_token, check_repo_accessible_or_exit, check_repo_visibility

logger = logging.getLogger(__name__)


def classify_planned_action(
    ci_status: CiStatus,
    merge_status: MergeStatus,
    *,
    verify_all: bool = False,
) -> PlannedAction:
    """Classify the initial triage action matching agent instructions precedence."""
    if is_green_and_clean(ci_status, merge_status):
        return "verify" if verify_all else "merge"
    if merge_status == "CONFLICT":
        return "rebase"
    if ci_status == "RED":
        return "fix"
    if ci_status == "PENDING":
        return "wait"
    if merge_status == "BEHIND":
        return "rebase"
    return "blocked"


def format_planned_pr_line(pr: PlannedPr, *, label_prefix: str = "") -> str:
    """Format a single planned PR line for terminal display."""
    status = pr.ci_status if pr.merge_status == "CLEAN" else f"{pr.ci_status} ({pr.merge_status.lower()})"
    return f"  {label_prefix}• #{pr.number} {pr.title} — {status} → {pr.action}"


async def plan_repo(
    repo: str,
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    verify_all: bool = False,
    quiet_no_prs: bool = False,
    progress_prefix: str | None = None,
    repo_label: str | None = None,
    console: Console | None = None,
) -> RepoPlan:
    """Inspect a single repository read-only and classify its open dependency-bot PRs."""
    started = time.perf_counter()
    active_console = console or default_console
    repo_ctx_token = current_repo.set(repo)
    try:
        owner, repo_name = repo.split("/", 1)
        bot_prs = await list_open_bot_prs(client, owner, repo_name, bots)

        if not bot_prs:
            if not quiet_no_prs:
                render_no_open_prs(active_console, repo)
            return RepoPlan(
                repo=repo,
                status="no_prs",
                duration_seconds=round(time.perf_counter() - started, 3),
            )

        statuses = await check_prs_ci(client, owner, repo_name, [pr.number for pr in bot_prs])

        planned_prs: list[PlannedPr] = []
        for pr, status in zip(bot_prs, statuses, strict=True):
            planned_prs.append(
                PlannedPr(
                    number=pr.number,
                    title=pr.title,
                    author=pr.author,
                    head_sha=status.head_sha or pr.head.sha,
                    base_ref=status.base_ref or pr.base.ref,
                    ci_status=status.ci_status,
                    merge_status=status.merge_status,
                    action=classify_planned_action(status.ci_status, status.merge_status, verify_all=verify_all),
                ),
            )

        render_repo_header(active_console, repo, "plan", "0 LLM tokens", progress_prefix=progress_prefix)
        label_prefix = f"[{repo_label}] " if repo_label else ""
        for item in planned_prs:
            emit_line(active_console, format_planned_pr_line(item, label_prefix=label_prefix))

        return RepoPlan(
            repo=repo,
            status="planned",
            prs=planned_prs,
            duration_seconds=round(time.perf_counter() - started, 3),
        )
    finally:
        current_repo.reset(repo_ctx_token)


async def run_plan(
    owner: str,
    concurrency: int,
    repo: str | None = None,
    *,
    verify_all: bool = False,
    visibility: RepoVisibility | None = None,
    settings: Settings | None = None,
    console: Console | None = None,
) -> PlanReport:
    """Run a read-only GitHub-only triage preview (0 LLM tokens, 0 clones, 0 writes).

    Custom ``console`` instances should be configured with ``dependency_director.render.THEME``.
    """
    if concurrency < 1:
        msg = f"concurrency must be at least 1, got {concurrency}"
        raise ValueError(msg)
    active_settings = settings if settings is not None else Settings()
    effective_visibility: RepoVisibility = visibility if visibility is not None else active_settings.visibility
    check_github_token(active_settings.github_token.get_secret_value(), effective_visibility)

    active_console = console or default_console
    client = GitHubClient(token=active_settings.github_token.get_secret_value())
    try:
        if repo:
            emit_line(active_console, f"📦 Planning triage for repository: {repo}", style="accent")
            repo_info = await check_repo_accessible_or_exit(client, repo)

            if not check_repo_visibility(repo, repo_info, effective_visibility, console=active_console):
                return PlanReport(target=repo, visibility=effective_visibility)

            scan_started = time.perf_counter()
            try:
                repo_plan = await plan_repo(
                    repo,
                    client,
                    active_settings.bots,
                    verify_all=verify_all,
                    console=active_console,
                )
            except Exception as e:
                logger.debug("Failed planning repository %s", repo, exc_info=True)
                err_msg = format_error(e)
                emit_line(
                    active_console,
                    f"❌ Failed planning repository: {repo}: {err_msg}",
                    style="error",
                )
                repo_plan = RepoPlan(
                    repo=repo,
                    status="failed",
                    error=err_msg,
                    duration_seconds=round(time.perf_counter() - scan_started, 3),
                )

            total_duration = round(time.perf_counter() - scan_started, 3)
            report = PlanReport(
                target=repo,
                visibility=effective_visibility,
                repos=[repo_plan],
                duration_seconds=total_duration,
            )
            render_plan_summary(active_console, report, duration_seconds=total_duration)
            return report

        vis_label = f"{effective_visibility} " if effective_visibility != "all" else ""
        fetch_msg = f"Fetching {vis_label}repositories for owner '{owner}'..."
        try:
            with status_spinner(fetch_msg, fallback_console=active_console):
                repos = await client.get_repositories(owner, visibility=effective_visibility)
        except Exception as e:  # noqa: BLE001
            emit_line(
                err_console,
                f"❌ Failed to fetch repositories for owner '{owner}': {format_error(e)}",
                style="error",
            )
            sys.exit(1)

        if not repos:
            emit_line(
                active_console,
                f"ℹ️  No active {vis_label}repositories found for owner '{owner}'.",  # noqa: RUF001
                style="warning.detail",
            )
            return PlanReport(target=owner, visibility=effective_visibility)

        emit_line(
            active_console,
            f"📚 Planning {len(repos)} {vis_label}repositories with concurrency={concurrency}...",
            style="success",
        )

        semaphore = asyncio.Semaphore(concurrency)
        total_repos = len(repos)
        idx_width = len(str(total_repos))

        async def worker(idx: int, r: str) -> RepoPlan:
            progress = f"[{idx:>{idx_width}}/{total_repos}]"
            repo_label = r.rsplit("/", 1)[-1] if concurrency > 1 else None
            async with semaphore:
                worker_started = time.perf_counter()
                try:
                    repo_plan = await plan_repo(
                        r,
                        client,
                        active_settings.bots,
                        verify_all=verify_all,
                        quiet_no_prs=True,
                        progress_prefix=progress,
                        repo_label=repo_label,
                        console=active_console,
                    )
                except Exception as e:
                    logger.debug("Failed planning repository %s", r, exc_info=True)
                    err_msg = format_error(e)
                    emit_line(
                        active_console,
                        f"❌ {progress} Failed planning repository: {r}: {err_msg}",
                        style="error",
                    )
                    return RepoPlan(
                        repo=r,
                        status="failed",
                        error=err_msg,
                        duration_seconds=round(time.perf_counter() - worker_started, 3),
                    )

                if repo_plan.status == "no_prs":
                    emit_line(active_console, f"⏭ {progress} {r} — no open bot PRs", style="muted")
                return repo_plan

        scan_started = time.perf_counter()
        results = await asyncio.gather(*(worker(i, r) for i, r in enumerate(repos, start=1)))
        total_duration = round(time.perf_counter() - scan_started, 3)
        report = PlanReport(
            target=owner,
            visibility=effective_visibility,
            repos=list(results),
            duration_seconds=total_duration,
        )
        render_plan_summary(active_console, report, duration_seconds=total_duration)
        return report
    finally:
        await client.close()

"""Read-only ``--plan`` mode: preview open bot PRs and planned actions with 0 LLM tokens."""

import asyncio
import sys
from collections.abc import Sequence

import click
from rich.console import Console

from dependency_director.config import BotConfig, Settings
from dependency_director.fast_path import check_prs_ci, is_green_and_clean, list_open_bot_prs, parse_pr_status
from dependency_director.github_client import GitHubClient
from dependency_director.render import (
    _format_error,
    render_plan_summary,
    render_repo_header,
)
from dependency_director.render import console as default_console
from dependency_director.schemas import PlannedAction, PlannedPr, PlanReport, RepoPlan, RepoVisibility
from dependency_director.target import check_github_token, check_repo_accessible_or_exit, check_repo_visibility


def classify_planned_action(
    ci_status: str,
    merge_status: str,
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
    owner, repo_name = repo.split("/", 1)
    bot_prs = await list_open_bot_prs(client, owner, repo_name, bots)

    if not bot_prs:
        if not quiet_no_prs:
            click.echo("Open Pull Requests (Initial List)\n")
            click.echo(f" • No open dependency update PRs were found for {repo}.\n")
        return RepoPlan(repo=repo, status="no_prs")

    statuses = await check_prs_ci(client, owner, repo_name, [pr.number for pr in bot_prs])

    planned_prs: list[PlannedPr] = []
    for pr, (ci_status, merge_status, status_payload) in zip(bot_prs, statuses, strict=True):
        parsed = parse_pr_status(status_payload)
        planned_prs.append(
            PlannedPr(
                number=pr.number,
                title=pr.title,
                author=pr.author,
                head_sha=parsed.head_sha if parsed else pr.head.sha,
                base_ref=parsed.base_ref if parsed else pr.base.ref,
                ci_status=ci_status,
                merge_status=merge_status,
                action=classify_planned_action(ci_status, merge_status, verify_all=verify_all),
            ),
        )

    active_console = console or default_console
    render_repo_header(active_console, repo, "plan", "0 LLM tokens", progress_prefix=progress_prefix)
    label_prefix = f"[{repo_label}] " if repo_label else ""
    for item in planned_prs:
        click.echo(format_planned_pr_line(item, label_prefix=label_prefix))

    return RepoPlan(repo=repo, status="planned", prs=planned_prs)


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
    """Run a read-only GitHub-only triage preview (0 LLM tokens, 0 clones, 0 writes)."""
    if concurrency < 1:
        msg = f"concurrency must be at least 1, got {concurrency}"
        raise ValueError(msg)
    active_settings = settings if settings is not None else Settings()
    effective_visibility: RepoVisibility = visibility if visibility is not None else active_settings.visibility
    check_github_token(active_settings.github_token, effective_visibility)

    active_console = console or default_console
    client = GitHubClient(token=active_settings.github_token)
    try:
        if repo:
            click.secho(f"📦 Planning triage for repository: {repo}", fg="magenta", bold=True)
            repo_info = await check_repo_accessible_or_exit(client, repo)

            if not check_repo_visibility(repo, repo_info, effective_visibility):
                return PlanReport(target=repo, visibility=effective_visibility)

            try:
                repo_plan = await plan_repo(
                    repo,
                    client,
                    active_settings.bots,
                    verify_all=verify_all,
                    console=active_console,
                )
            except Exception as e:  # noqa: BLE001
                err_msg = _format_error(e)
                click.secho(
                    f"❌ Failed planning repository: {repo}: {err_msg}",
                    fg="red",
                    bold=True,
                )
                repo_plan = RepoPlan(repo=repo, status="failed", error=err_msg)

            report = PlanReport(target=repo, visibility=effective_visibility, repos=[repo_plan])
            render_plan_summary(active_console, report)
            return report

        vis_label = f"{effective_visibility} " if effective_visibility != "all" else ""
        click.secho(f"🔍 Fetching {vis_label}repositories for owner '{owner}'...", fg="cyan")
        try:
            repos = await client.get_repositories(owner, visibility=effective_visibility)
        except Exception as e:  # noqa: BLE001
            click.secho(
                f"❌ Failed to fetch repositories for owner '{owner}': {_format_error(e)}",
                fg="red",
                bold=True,
            )
            sys.exit(1)

        if not repos:
            click.secho(f"ℹ️  No active {vis_label}repositories found for owner '{owner}'.", fg="yellow")
            return PlanReport(target=owner, visibility=effective_visibility)

        click.secho(
            f"📚 Planning {len(repos)} {vis_label}repositories with concurrency={concurrency}...",
            fg="green",
        )

        semaphore = asyncio.Semaphore(concurrency)
        total_repos = len(repos)
        idx_width = len(str(total_repos))

        async def worker(idx: int, r: str) -> RepoPlan:
            progress = f"[{idx:>{idx_width}}/{total_repos}]"
            repo_label = r.rsplit("/", 1)[-1] if concurrency > 1 else None
            async with semaphore:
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
                except Exception as e:  # noqa: BLE001
                    err_msg = _format_error(e)
                    click.secho(
                        f"❌ {progress} Failed planning repository: {r}: {err_msg}",
                        fg="red",
                        bold=True,
                    )
                    return RepoPlan(repo=r, status="failed", error=err_msg)

                if repo_plan.status == "no_prs":
                    click.secho(f"⏭ {progress} {r} — no open bot PRs", dim=True)
                return repo_plan

        results = await asyncio.gather(*(worker(i, r) for i, r in enumerate(repos, start=1)))
        report = PlanReport(target=owner, visibility=effective_visibility, repos=list(results))
        render_plan_summary(active_console, report)
        return report
    finally:
        await client.close()

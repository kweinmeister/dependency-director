"""Rich summary panels for token usage, multi-repo runs, and ``--plan`` reports."""

import math
from collections.abc import Sequence
from typing import get_args

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from dependency_director.metrics import HandledPr, PrCounts, RepoRunResult, TokenUsage
from dependency_director.render.base import append_safe_link, strip_ansi
from dependency_director.schemas import PlannedAction, PlanReport, RepoVisibility

_SECONDS_PER_MINUTE = 60
_MAX_SUMMARY_PR_DETAILS = 10


def _format_handled_prs(owner: str, handled_prs: Sequence[HandledPr]) -> Text:
    """Format handled PR references compactly, stripping redundant ``owner/`` prefixes."""
    multi_outcome = len({hp.outcome for hp in handled_prs}) > 1
    owner_prefix = f"{owner}/"
    text = Text()
    shown = handled_prs[:_MAX_SUMMARY_PR_DETAILS]
    for idx, hp in enumerate(shown):
        if idx:
            text.append(", ")
        repo_label = hp.repo.removeprefix(owner_prefix) if hp.repo.startswith(owner_prefix) else hp.repo
        append_safe_link(text, f"{repo_label}#{hp.number}", hp.html_url)
        if multi_outcome:
            text.append(f" ({hp.outcome})", style="muted")
    overflow = len(handled_prs) - len(shown)
    if overflow > 0:
        text.append(f", +{overflow} more", style="muted")
    return text


def format_duration(seconds: float) -> str:
    """Format an elapsed duration in seconds into a compact human-readable string."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "0.0s"
    if round(seconds, 1) < _SECONDS_PER_MINUTE:
        return f"{seconds:.1f}s"
    total_seconds = round(seconds)
    minutes, secs = divmod(total_seconds, _SECONDS_PER_MINUTE)
    if minutes < _SECONDS_PER_MINUTE:
        return f"{minutes}m {secs}s"
    hours, mins = divmod(minutes, _SECONDS_PER_MINUTE)
    return f"{hours}h {mins}m"


def build_token_usage_panel(
    repo: str,
    usage: TokenUsage,
    *,
    duration_seconds: float | None = None,
) -> Panel:
    """Build a compact, 80-col-safe token usage panel for a single repository run."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column()
    grid.add_column()
    grid.add_row(
        f"Input: {usage.input_tokens:,} (Cached: {usage.cached_tokens:,})",
        f"Duration: {format_duration(duration_seconds)}" if duration_seconds is not None else "",
    )
    grid.add_row(
        f"Output: {usage.output_tokens:,} (Thinking: {usage.thinking_tokens:,})",
        f"Total: {usage.total_tokens:,}",
    )
    return Panel(
        grid,
        title=Text(f"Token Usage — {strip_ansi(repo)}"),
        border_style="border.muted",
    )


def build_run_summary_panel(
    owner: str,
    *,
    scanned: int,
    completed: int,
    incomplete: Sequence[str],
    idle: int = 0,
    failed: Sequence[str],
    total_usage: TokenUsage,
    pr_counts: PrCounts | None = None,
    handled_prs: Sequence[HandledPr] = (),
    visibility: RepoVisibility = "all",
    dry_run: bool = False,
    auto_merge: bool | None = None,
    fast_path_only: bool = False,
    duration_seconds: float | None = None,
) -> Panel:
    """Build an 80-col-safe rollup summary panel for a multi-repo scan."""
    counts = [f"{scanned} scanned", f"{completed} completed"]
    if incomplete:
        counts.append(f"{len(incomplete)} incomplete")
    counts.extend([f"{idle} idle", f"{len(failed)} failed"])

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    if auto_merge is not None:
        mode_label = "dry-run" if dry_run else "live"
        auto_merge_label = "on" if auto_merge else "off"
        grid.add_row("Mode", f"{mode_label} · auto-merge: {auto_merge_label}")
    grid.add_row("Repositories", ", ".join(counts))
    effective_pr_counts = pr_counts if pr_counts is not None else PrCounts()
    if effective_pr_counts.total:
        pr_parts = [
            f"{count} {label}"
            for count, label in (
                (effective_pr_counts.merged, "merged"),
                (effective_pr_counts.fixed, "fixed"),
                (effective_pr_counts.rebased, "rebase requested"),
                (effective_pr_counts.skipped, "skipped"),
            )
            if count
        ]
        grid.add_row("PRs", ", ".join(pr_parts))
    if handled_prs:
        grid.add_row("Details", _format_handled_prs(owner, handled_prs))
    if total_usage == TokenUsage():
        grid.add_row("Tokens", "0 (fast path only)" if fast_path_only else "0")
    else:
        grid.add_row(
            "Tokens",
            (
                f"Input: {total_usage.input_tokens:,} (Cached: {total_usage.cached_tokens:,})\n"
                f"Output: {total_usage.output_tokens:,} (Thinking: {total_usage.thinking_tokens:,})\n"
                f"Total: {total_usage.total_tokens:,}"
            ),
        )
    if duration_seconds is not None:
        grid.add_row("Duration", format_duration(duration_seconds))
    if incomplete:
        grid.add_row("Incomplete", Text(", ".join(strip_ansi(r) for r in incomplete)))
    if failed:
        grid.add_row("Failed", Text(", ".join(strip_ansi(r) for r in failed)))

    scope_parts: list[str] = []
    if visibility != "all":
        scope_parts.append(visibility)
    if dry_run:
        scope_parts.append("dry-run")
    scope_suffix = f" ({' · '.join(scope_parts)})" if scope_parts else ""

    return Panel(
        grid,
        title=Text(f"Run Summary — {strip_ansi(owner)}{scope_suffix}"),
        border_style="info" if not (failed or incomplete) else "warning",
    )


def render_run_summary(
    target_console: Console,
    owner: str,
    results: list[RepoRunResult],
    *,
    visibility: RepoVisibility = "all",
    dry_run: bool = False,
    auto_merge: bool | None = None,
    duration_seconds: float | None = None,
) -> None:
    """Print a rollup summary panel after a multi-repo scan completes."""
    completed = sum(1 for r in results if r.status == "completed")
    incomplete = [r.repo for r in results if r.status == "incomplete"]
    idle = sum(1 for r in results if r.status == "no_prs")
    failed = [r.repo for r in results if r.status == "failed"]
    handled_prs = [hp for r in results for hp in r.handled_prs]
    fast_path_only = completed > 0 and not failed and not incomplete and not any(r.used_agent for r in results)

    target_console.print(
        build_run_summary_panel(
            owner,
            scanned=len(results),
            completed=completed,
            incomplete=incomplete,
            idle=idle,
            failed=failed,
            total_usage=TokenUsage.sum(r.usage for r in results),
            pr_counts=PrCounts.sum(r.pr_counts for r in results),
            handled_prs=handled_prs,
            visibility=visibility,
            dry_run=dry_run,
            auto_merge=auto_merge,
            fast_path_only=fast_path_only,
            duration_seconds=duration_seconds,
        ),
    )


_PLANNED_ACTION_ORDER: tuple[PlannedAction, ...] = get_args(PlannedAction)


def build_plan_summary_panel(
    report: PlanReport,
    *,
    duration_seconds: float | None = None,
) -> Panel:
    """Build an 80-col-safe summary panel for a read-only ``--plan`` report."""
    scanned = len(report.repos)
    with_prs = sum(1 for r in report.repos if r.status == "planned")
    idle = sum(1 for r in report.repos if r.status == "no_prs")
    failed = [r.repo for r in report.repos if r.status == "failed"]

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row(
        "Repositories",
        f"{scanned} scanned, {with_prs} with PRs, {idle} idle, {len(failed)} failed",
    )

    action_counts: dict[PlannedAction, int] = dict.fromkeys(_PLANNED_ACTION_ORDER, 0)
    for repo_plan in report.repos:
        for pr in repo_plan.prs:
            action_counts[pr.action] += 1
    if sum(action_counts.values()):
        parts = [f"{action_counts[action]} {action}" for action in _PLANNED_ACTION_ORDER if action_counts[action]]
        grid.add_row("Planned PRs", ", ".join(parts))

    effective_duration = duration_seconds if duration_seconds is not None else report.duration_seconds
    if effective_duration is not None:
        grid.add_row("Duration", format_duration(effective_duration))

    if failed:
        grid.add_row("Failed", Text(", ".join(strip_ansi(r) for r in failed)))

    scope_suffix = f" ({report.visibility})" if report.visibility != "all" else ""
    return Panel(
        grid,
        title=Text(f"Plan Summary — {strip_ansi(report.target)}{scope_suffix}"),
        border_style="info" if not failed else "warning",
    )


def render_plan_summary(
    target_console: Console,
    report: PlanReport,
    *,
    duration_seconds: float | None = None,
) -> None:
    """Print the rollup summary panel for a read-only ``--plan`` scan."""
    target_console.print(build_plan_summary_panel(report, duration_seconds=duration_seconds))

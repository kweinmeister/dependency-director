"""Command-line entrypoint for dependency-director."""

import asyncio
import contextlib
import logging
import sys
import tempfile
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypedDict

import click
from pydantic import ValidationError
from rich.console import Console

from dependency_director import main
from dependency_director import plan as plan_mod
from dependency_director.config import (
    DEFAULT_MODEL,
    LOG_LEVEL_CHOICES,
    REPO_VISIBILITY_CHOICES,
    Settings,
    format_validation_error,
)
from dependency_director.logging_config import configure_logging
from dependency_director.prereqs import requires_eager_agent
from dependency_director.render import THEME, console, emit_line, err_console, format_error
from dependency_director.schemas import LogLevel, PlanReport, RepoVisibility
from dependency_director.target import require_github_token_for_visibility, resolve_target


def _resolve_log_level(level_name: str) -> int:
    """Resolve a case-insensitive log level name to its logging integer value."""
    return logging.getLevelNamesMapping()[level_name.upper()]


def _write_plan_report(report: PlanReport, output: str) -> None:
    """Write a serialized PlanReport to stdout ('-') or atomically to a UTF-8 file path."""
    payload = report.model_dump_json(indent=2)
    if output == "-":
        click.echo(payload)
        return
    path = Path(output)
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(f"{payload}\n")
        tmp_path.replace(path)
    except OSError as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        emit_line(
            err_console,
            f"❌ Failed to write plan report to {output}: {format_error(exc)}",
            style="error",
        )
        sys.exit(1)
    emit_line(console, f"📝 Wrote plan report to {output}", style="info")


def _run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async entrypoint, handling Ctrl+C cleanly with exit code 130."""
    try:
        return asyncio.run(coro)
    except* KeyboardInterrupt:
        emit_line(
            err_console,
            "\n🛑 Execution interrupted by user. Shutting down...",
            style="warning",
        )
        sys.exit(130)


class _RunPlanKwargs(TypedDict, total=False):
    verify_all: bool
    visibility: RepoVisibility | None
    settings: Settings
    console: Console


class _RunAgentKwargs(TypedDict, total=False):
    dry_run: bool
    auto_merge: bool
    verify_all: bool
    standalone_fix: bool
    fix_base: bool
    review_wait: int
    hint: str | None
    no_sandbox: bool
    model: str
    visibility: RepoVisibility
    settings: Settings
    sandbox_validated: bool


_OPTION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Run",
        ("--plan", "--output", "--dry-run", "--visibility", "--concurrency"),
    ),
    (
        "Pull requests",
        ("--auto-merge", "--verify-all", "--standalone-fix", "--fix-base", "--review-wait"),
    ),
    (
        "Agent",
        ("--model", "--hint", "--max-attempts", "--no-sandbox"),
    ),
    (
        "General",
        ("--log-level", "--version", "--help"),
    ),
)


class _GroupedCommand(click.Command):
    """Click Command that renders options in named sections."""

    option_groups: tuple[tuple[str, tuple[str, ...]], ...] = _OPTION_GROUPS

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """Write help options grouped into named sections, with fallback for ungrouped flags."""
        entries_by_flag: dict[str, tuple[int, tuple[str, str]]] = {}
        all_entries: list[tuple[int, tuple[str, str]]] = []
        for param in self.get_params(ctx):
            if isinstance(param, click.Argument):
                continue
            record = param.get_help_record(ctx)
            if record is None:
                continue
            entry = (len(all_entries), record)
            all_entries.append(entry)
            for opt in param.opts:
                entries_by_flag[opt] = entry

        placed: set[int] = set()
        for section_name, flags in self.option_groups:
            rows: list[tuple[str, str]] = []
            for flag in flags:
                found = entries_by_flag.get(flag)
                if found is not None and found[0] not in placed:
                    rows.append(found[1])
                    placed.add(found[0])
            if rows:
                with formatter.section(section_name):
                    formatter.write_dl(rows)

        ungrouped = [record for entry_idx, record in all_entries if entry_idx not in placed]
        if ungrouped:
            with formatter.section("Options"):
                formatter.write_dl(ungrouped)


@click.command(
    cls=_GroupedCommand,
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100},
)
@click.argument("target", required=False)
@click.option(
    "--plan",
    is_flag=True,
    help=(
        "Preview matched repositories, open bot PRs, and planned actions without cloning, writing, or calling the LLM."
    ),
)
@click.option(
    "--output",
    "-o",
    type=str,
    default=None,
    help="Write --plan JSON report to PATH (or '-' for stdout).",
)
@click.option(
    "--dry-run",
    "-d",
    is_flag=True,
    help="Enable dry-run mode (skip writing pull requests or merging).",
)
@click.option(
    "--visibility",
    type=click.Choice(REPO_VISIBILITY_CHOICES, case_sensitive=False),
    default=None,
    show_default="DEPDIRECTOR_VISIBILITY or all",
    help="Filter repositories by visibility (private and org-internal require GITHUB_TOKEN).",
)
@click.option(
    "--concurrency",
    "-c",
    type=click.IntRange(min=1),
    default=None,
    show_default="DEPDIRECTOR_CONCURRENCY or 1",
    help="Number of repository tasks to run concurrently.",
)
@click.option(
    "--auto-merge",
    "-a",
    is_flag=True,
    help=(
        "Also squash-merge agent-fixed PRs once CI is green "
        "(untouched green PRs merge by default unless --dry-run is set)."
    ),
)
@click.option(
    "--verify-all",
    "-v",
    is_flag=True,
    help="Force local test verification of all PRs, including green ones, before merging.",
)
@click.option(
    "--standalone-fix",
    is_flag=True,
    help=(
        "Create fixes on a new branch with a separate PR instead of pushing to the original dependency update branch."
    ),
)
@click.option(
    "--fix-base",
    is_flag=True,
    help=(
        "When the base branch is already failing CI, fix it in a separate PR "
        "against the base instead of only reporting it. Never merged automatically."
    ),
)
@click.option(
    "--review-wait",
    "-w",
    type=click.IntRange(min=0),
    default=None,
    show_default="DEPDIRECTOR_REVIEW_WAIT or 0",
    help="Number of minutes to wait for PR review approval checks to pass.",
)
@click.option(
    "--model",
    type=str,
    default=None,
    show_default=f"DEPDIRECTOR_MODEL or {DEFAULT_MODEL}",
    help="Gemini model identifier.",
)
@click.option(
    "--hint",
    "-H",
    type=str,
    default=None,
    help=("Extra context appended to the agent prompt (e.g., 'skip PR #5, known upstream issue')."),
)
@click.option(
    "--max-attempts",
    "-m",
    type=click.IntRange(min=1),
    default=None,
    show_default="DEPDIRECTOR_MAX_FIX_ATTEMPTS or 3",
    help="Maximum fix-and-test attempts per failing PR before it is skipped.",
)
@click.option(
    "--no-sandbox",
    is_flag=True,
    show_default="DEPDIRECTOR_NO_SANDBOX or false",
    help="Disable sandbox-runtime (srt) sandboxing (restricts to GitHub-only API operations, no shell access).",
)
@click.option(
    "--log-level",
    type=click.Choice(LOG_LEVEL_CHOICES, case_sensitive=False),
    default=None,
    show_default="DEPDIRECTOR_LOG_LEVEL or warning",
    help="Set logging verbosity.",
)
@click.version_option(package_name="dependency-director")
def cli(
    target: str | None,
    concurrency: int | None,
    max_attempts: int | None,
    *,
    dry_run: bool,
    plan: bool,
    auto_merge: bool,
    verify_all: bool,
    standalone_fix: bool,
    fix_base: bool,
    review_wait: int | None,
    hint: str | None,
    no_sandbox: bool,
    model: str | None = None,
    visibility: RepoVisibility | None = None,
    log_level: LogLevel | None = None,
    output: str | None = None,
) -> None:
    """dependency-director: Autonomous dependency triage and patching agent.

    TARGET is a GitHub user/org (scan all repos) or owner/repo (scan one repo).
    If omitted, uses DEPDIRECTOR_OWNER from env.
    """
    configure_logging(level=_resolve_log_level(log_level) if log_level is not None else logging.WARNING)
    if output is not None:
        if not plan:
            msg = "--output is only supported with --plan."
            raise click.UsageError(msg)
        if not output.strip():
            msg = "--output path must not be empty."
            raise click.UsageError(msg)
    resolved = resolve_target(target, None) if target is not None else None
    if plan:
        try:
            settings = Settings()
        except ValidationError as exc:
            emit_line(err_console, format_validation_error(exc), style="error")
            sys.exit(1)
        if log_level is None:
            configure_logging(level=_resolve_log_level(settings.log_level))
        owner, repo = resolved if resolved is not None else resolve_target(None, settings.owner)
        effective_visibility: RepoVisibility = visibility if visibility is not None else settings.visibility
        require_github_token_for_visibility(settings.github_token.get_secret_value(), effective_visibility)
        if output != "-":
            main.print_banner()
        concurrency_val = concurrency if concurrency is not None else settings.concurrency
        plan_kwargs: _RunPlanKwargs = {
            "verify_all": verify_all,
            "visibility": visibility,
            "settings": settings,
        }
        if output == "-":
            plan_kwargs["console"] = Console(quiet=True, theme=THEME)
        report = _run_async(
            plan_mod.run_plan(
                owner,
                concurrency_val,
                repo,
                **plan_kwargs,
            ),
        )
        if output is not None:
            _write_plan_report(report, output)
        if isinstance(report, PlanReport) and any(r.status == "failed" for r in report.repos):
            sys.exit(1)
        return

    eager_agent_checks = requires_eager_agent(verify_all=verify_all, hint=hint)
    settings = main.load_and_validate_settings(
        verify_all=verify_all,
        no_sandbox=no_sandbox,
        check_runtime=eager_agent_checks,
    )
    if log_level is None:
        configure_logging(level=_resolve_log_level(settings.log_level))
    owner, repo = resolved if resolved is not None else resolve_target(None, settings.owner)
    effective_visibility = visibility if visibility is not None else settings.visibility
    if eager_agent_checks:
        main.check_api_keys(settings)
    require_github_token_for_visibility(settings.github_token.get_secret_value(), effective_visibility)
    main.print_banner()

    concurrency_val = concurrency if concurrency is not None else settings.concurrency
    max_attempts_val = max_attempts if max_attempts is not None else settings.max_fix_attempts
    review_wait_val = review_wait if review_wait is not None else settings.review_wait

    run_kwargs: _RunAgentKwargs = {
        "dry_run": dry_run,
        "auto_merge": auto_merge,
        "verify_all": verify_all,
        "standalone_fix": standalone_fix,
        "fix_base": fix_base,
        "review_wait": review_wait_val,
        "hint": hint,
        "no_sandbox": settings.no_sandbox,
        "settings": settings,
        "sandbox_validated": True,
    }
    if model is not None:
        run_kwargs["model"] = model
    if visibility is not None:
        run_kwargs["visibility"] = visibility

    results = _run_async(
        main.run_agent(
            owner,
            concurrency_val,
            max_attempts_val,
            repo,
            **run_kwargs,
        ),
    )
    if isinstance(results, list) and any(r.status in ("failed", "incomplete") for r in results):
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    cli()

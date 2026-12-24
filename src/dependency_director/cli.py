"""Command-line entrypoint for dependency-director."""

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any, TypedDict

import click
from pydantic import ValidationError

from dependency_director import main
from dependency_director import plan as plan_mod
from dependency_director.config import DEFAULT_MODEL, REPO_VISIBILITY_CHOICES, Settings, format_validation_error
from dependency_director.logging_config import configure_logging
from dependency_director.render import emit_line, err_console
from dependency_director.schemas import PlanReport, RepoVisibility
from dependency_director.target import require_github_token_for_visibility, resolve_target


def _run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async entrypoint, handling Ctrl+C cleanly with exit code 130."""
    try:
        return asyncio.run(coro)
    except* KeyboardInterrupt:
        emit_line(
            err_console,
            "\n🛑 Execution interrupted by user. Shutting down...",
            style="bold yellow",
        )
        sys.exit(130)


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


@click.command()
@click.argument("target", required=False)
@click.option(
    "--concurrency",
    "-c",
    type=click.IntRange(min=1),
    default=None,
    help="Number of repository tasks to run concurrently.",
)
@click.option(
    "--max-attempts",
    "-m",
    type=click.IntRange(min=1),
    default=None,
    help="Maximum fix-and-test attempts per failing PR before it is skipped.",
)
@click.option(
    "--dry-run",
    "-d",
    is_flag=True,
    help="Enable dry-run mode (skip writing pull requests or merging).",
)
@click.option(
    "--plan",
    is_flag=True,
    help="Preview matched repositories, open bot PRs, and planned actions without cloning, writing, or calling the LLM.",
)
@click.option(
    "--auto-merge",
    "-a",
    is_flag=True,
    help="Automatically merge successful PRs (if verified and all status checks pass).",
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
    help="Number of minutes to wait for PR review approval checks to pass.",
)
@click.option(
    "--hint",
    "-H",
    type=str,
    default=None,
    help=("Extra context appended to the agent prompt (e.g., 'skip PR #5, known upstream issue')."),
)
@click.option(
    "--no-sandbox",
    is_flag=True,
    help="Disable sandbox-runtime (srt) sandboxing (restricts to GitHub-only API operations, no shell access).",
)
@click.option(
    "--model",
    type=str,
    default=None,
    help=f"Gemini model identifier (defaults to {DEFAULT_MODEL}).",
)
@click.option(
    "--visibility",
    type=click.Choice(REPO_VISIBILITY_CHOICES, case_sensitive=False),
    default=None,
    help="Filter repositories by visibility (defaults to DEPDIRECTOR_VISIBILITY or all).",
)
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
) -> None:
    """dependency-director: Autonomous dependency triage and patching agent.

    TARGET is a GitHub user/org (scan all repos) or owner/repo (scan one repo).
    If omitted, uses DEPDIRECTOR_OWNER from env.
    """
    configure_logging()
    resolved = resolve_target(target, None) if target is not None else None
    if plan:
        try:
            settings = Settings()
        except ValidationError as exc:
            emit_line(err_console, format_validation_error(exc), style="bold red")
            sys.exit(1)
        owner, repo = resolved if resolved is not None else resolve_target(None, settings.owner)
        effective_visibility: RepoVisibility = visibility if visibility is not None else settings.visibility
        require_github_token_for_visibility(settings.github_token.get_secret_value(), effective_visibility)
        main.print_banner()
        concurrency_val = concurrency if concurrency is not None else settings.concurrency
        report = _run_async(
            plan_mod.run_plan(
                owner,
                concurrency_val,
                repo,
                verify_all=verify_all,
                visibility=visibility,
                settings=settings,
            ),
        )
        if isinstance(report, PlanReport) and any(r.status == "failed" for r in report.repos):
            sys.exit(1)
        return

    settings = main.load_and_validate_settings(verify_all=verify_all, no_sandbox=no_sandbox)
    owner, repo = resolved if resolved is not None else resolve_target(None, settings.owner)
    effective_visibility = visibility if visibility is not None else settings.visibility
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

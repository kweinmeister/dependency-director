"""Workflow run log extraction and failed-job re-run tools for dependency-director."""

from collections.abc import Callable, Coroutine, Sequence
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from typing import Any

import httpx
from pydantic import ValidationError

from dependency_director.config import (
    PASSING_RUN_CONCLUSIONS,
    BotConfig,
    LogLimits,
)
from dependency_director.github_client import (
    GitHubAuthenticationError,
    GitHubClient,
    GitHubClientError,
    GitHubForbiddenError,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from dependency_director.render import format_error
from dependency_director.schemas import (
    FAILING_CONCLUSIONS,
    PullRequest,
    WorkflowJob,
    WorkflowJobsResponse,
    WorkflowRun,
    WorkflowRunsResponse,
    to_aware_utc,
)

ToolFn = Callable[..., Coroutine[Any, Any, str]]
BotAuthorChecker = Callable[[str, Sequence[BotConfig]], BotConfig]

_MAX_RERUN_AGE_DAYS = 29
_ACTIVE_RUN_STATUSES = frozenset({"queued", "in_progress", "requested", "waiting", "pending"})
_OLDEST_UTC = to_aware_utc(None)


def _select_candidate_runs(runs: list[WorkflowRun]) -> list[WorkflowRun]:
    """Pick the newest non-passing run for each distinct workflow.

    A commit usually triggers several workflows, and re-running one adds
    another run with the same name on the same SHA. Keep one run per workflow
    name so every failing workflow is represented exactly once, by its most
    recent attempt. Timestamps are aware UTC by the time they arrive here, so
    a re-run recorded with a numeric offset still orders against a 'Z' one.
    """
    ordered = sorted(runs, key=lambda r: (r.created_at, r.id), reverse=True)

    selected: list[WorkflowRun] = []
    seen_workflows: set[str] = set()
    for run in ordered:
        # Fall back to the run id so unnamed runs are never merged together.
        workflow = run.name or str(run.id)
        if workflow in seen_workflows:
            continue
        seen_workflows.add(workflow)
        if (run.conclusion or "").lower() in PASSING_RUN_CONCLUSIONS:
            continue
        selected.append(run)
    return selected


def _extract_failure_log(text: str, max_lines: int) -> str:
    """Return up to ``max_lines`` anchored on the last ``##[error]`` when present."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)

    error_idx = next((i for i in range(len(lines) - 1, -1, -1) if "##[error]" in lines[i]), None)
    if error_idx is not None:
        trailing = min(max(max_lines // 5, 1), max_lines - 1)
        end = min(len(lines), error_idx + 1 + trailing)
        start = max(0, end - max_lines)
        return "\n".join(lines[start:end])

    return "\n".join(lines[-max_lines:])


async def _format_failed_job(
    client: GitHubClient,
    owner: str,
    repo: str,
    workflow: str,
    job: WorkflowJob,
    tail_lines: int,
) -> str:
    """Render one failed job as a labelled tail of its log.

    The workflow name is part of the label because job names collide across
    workflows ("build" in CI and in Release are different failures).
    """
    failed_steps = [s.name for s in job.steps if s.conclusion in FAILING_CONCLUSIONS and s.name]
    step_suffix = f", failed step: {', '.join(failed_steps)}" if failed_steps else ""
    header = f"--- FAILED JOB: {workflow} / {job.name} (ID: {job.id}{step_suffix}) ---"
    try:
        log_text = await client.get_job_logs(owner, repo, job.id)
    except (httpx.HTTPError, GitHubClientError) as e:
        return f"{header}\nFailed to retrieve log: {format_error(e)}\n"
    snippet = _extract_failure_log(log_text, tail_lines)
    return f"{header}\n{snippet}\n"


async def _fetch_failed_logs(
    client: GitHubClient,
    owner: str,
    repo: str,
    runs: list[WorkflowRun],
    log_limits: LogLimits,
) -> tuple[list[str], int, list[str]]:
    """Fetch formatted log tails for failed jobs across candidate workflow runs."""
    failed_jobs_logs: list[str] = []
    run_errors: list[str] = []
    total_failed = 0

    for run in _select_candidate_runs(runs):
        workflow = run.name or f"run {run.id}"
        try:
            jobs_data = WorkflowJobsResponse.model_validate(
                await client.get_workflow_run_jobs(owner, repo, run.id),
            )
        except (GitHubAuthenticationError, GitHubRateLimitError):
            raise
        except (httpx.HTTPError, GitHubClientError, ValidationError) as e:
            run_errors.append(
                f"--- WORKFLOW RUN: {workflow} (ID: {run.id}) ---\nFailed to retrieve jobs: {format_error(e)}\n",
            )
            continue
        for job in jobs_data.jobs:
            if job.conclusion not in FAILING_CONCLUSIONS:
                continue
            total_failed += 1
            if len(failed_jobs_logs) >= log_limits.max_failed_jobs:
                continue
            failed_jobs_logs.append(
                await _format_failed_job(client, owner, repo, workflow, job, log_limits.tail_lines),
            )

    return failed_jobs_logs, total_failed, run_errors


def _make_get_pr_workflow_run_logs(client: GitHubClient, log_limits: LogLimits) -> ToolFn:
    async def get_pr_workflow_run_logs(owner: str, repo: str, pr_number: int) -> str:
        """Fetch raw logs for failed GitHub Actions workflow runs on a pull request.

        Covers every failing workflow on the PR's head commit, not just one.
        Returns the tail of each failed job's log, capped at a few jobs; the
        cap is stated in the output when it is reached.
        """
        pr = PullRequest.model_validate(await client.get_pr_details(owner, repo, pr_number))
        head_sha = pr.head.sha
        if not head_sha:
            return f"Error: No head SHA found for PR #{pr_number}."

        runs_data = WorkflowRunsResponse.model_validate(
            await client.get_workflow_runs_for_commit(owner, repo, head_sha),
        )
        runs = runs_data.workflow_runs
        if not runs:
            return f"No workflow runs found for commit {head_sha}."

        failed_jobs_logs, total_failed, run_errors = await _fetch_failed_logs(client, owner, repo, runs, log_limits)

        if not failed_jobs_logs and not run_errors:
            return f"No failed jobs found across {len(runs)} workflow run(s) for commit {head_sha}."

        output = "\n".join([*failed_jobs_logs, *run_errors])
        omitted = total_failed - len(failed_jobs_logs)
        if omitted > 0:
            output += f"\n--- {omitted} more failed job(s) omitted (cap: {log_limits.max_failed_jobs}) ---\n"
        return output

    return get_pr_workflow_run_logs


def _rerun_skip_reason(run: WorkflowRun, now: datetime) -> str | None:
    """Return a human-readable reason why ``run`` must not be re-run, or None if eligible."""
    if (run.status or "").lower() in _ACTIVE_RUN_STATUSES:
        return f"already {run.status}"
    if run.run_attempt > 1:
        return f"already re-run (attempt {run.run_attempt})"
    if run.created_at > _OLDEST_UTC and (now - run.created_at) > timedelta(days=_MAX_RERUN_AGE_DAYS):
        return "older than GitHub's 30-day re-run limit"
    return None


def _make_rerun_failed_workflow_jobs(
    client: GitHubClient,
    bots: Sequence[BotConfig],
    *,
    dry_run: bool,
    check_bot_author: BotAuthorChecker,
) -> ToolFn:
    async def rerun_failed_workflow_jobs(owner: str, repo: str, pr_number: int) -> str:
        """Re-run failed jobs on eligible failing GitHub Actions runs for a bot PR.

        Only call this after reading logs via 'get_pr_workflow_run_logs' and
        confirming a transient or runner/action failure unrelated to the
        dependency update. Enforces a single re-run cap (skips runs with
        ``run_attempt > 1``), skips runs older than GitHub's 30-day limit, and
        degrades gracefully if the token lacks ``actions: write``.
        """
        pr = PullRequest.model_validate(await client.get_pr_details(owner, repo, pr_number))
        check_bot_author(pr.author, bots)

        if not pr.head.sha:
            return f"Error: No head SHA found for PR #{pr_number}."

        runs_data = WorkflowRunsResponse.model_validate(
            await client.get_workflow_runs_for_commit(owner, repo, pr.head.sha),
        )
        candidates = _select_candidate_runs(runs_data.workflow_runs)
        if not candidates:
            return f"No failed workflow runs found for PR #{pr_number} in {owner}/{repo}."

        now = datetime.now(UTC)
        restarted: list[str] = []
        skipped: list[str] = []

        for run in candidates:
            label = f"{run.name} (run {run.id})" if run.name else f"run {run.id}"
            reason = _rerun_skip_reason(run, now)
            if reason is not None:
                skipped.append(f"{label}: {reason}")
                continue

            if dry_run:
                restarted.append(label)
                continue

            try:
                await client.rerun_workflow_run_failed_jobs(owner, repo, run.id)
            except GitHubForbiddenError:
                skipped.append(f"{label}: forbidden (token lacks 'actions: write' permission or workflow disabled)")
            except GitHubNotFoundError:
                skipped.append(f"{label}: workflow run not found")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY:
                    skipped.append(f"{label}: refused by GitHub (422): {exc}")
                else:
                    raise
            else:
                restarted.append(label)

        parts: list[str] = []
        if restarted:
            prefix = (
                "[DRY-RUN] Would have requested re-run of failed jobs" if dry_run else "Requested re-run of failed jobs"
            )
            parts.append(f"{prefix} for PR #{pr_number} in {owner}/{repo}: {', '.join(restarted)}.")
        if skipped:
            parts.append(f"Skipped: {'; '.join(skipped)}.")
        return " ".join(parts)

    return rerun_failed_workflow_jobs

"""dependency-director: Autonomous dependency triage and patching agent."""

import asyncio
import logging
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from google.antigravity import Agent, LocalAgentConfig, types
from google.antigravity.hooks import hooks, policy
from pydantic import ValidationError
from rich.markdown import Markdown
from rich.text import Text

from dependency_director.config import (
    BotConfig,
    Settings,
    format_validation_error,
    get_dry_run_policies,
    get_safety_policies,
)
from dependency_director.diff_preview import extract_workspace_diff_preview
from dependency_director.fast_path import (
    DISCOVERY_CONCURRENCY,
    discover_open_bot_prs,
    list_open_bot_prs,
    try_merge_green_prs_fast_path,
)
from dependency_director.github_client import GitHubClient
from dependency_director.instructions import get_system_instructions
from dependency_director.logging_config import _SdkIssueCollector, current_repo
from dependency_director.metrics import (
    PrCounts,
    PrOutcome,
    RepoRunResult,
    TokenUsage,
    build_handled_prs,
    extract_token_usage,
    parse_pr_outcomes,
)
from dependency_director.prereqs import (
    AgentPrerequisitesState,
    api_key_error_message,
    check_sandbox_requirements,
    ensure_agent_prerequisites,
)
from dependency_director.render import (
    build_display_path_prefixes,
    build_token_usage_panel,
    emit_line,
    err_console,
    format_error,
    render_banner,
    render_cleaned_text,
    render_diff_preview,
    render_no_open_prs,
    render_policy_denial,
    render_repo_header,
    render_run_summary,
    render_tool_call,
    split_policy_denial,
    status_spinner,
    strip_ansi,
    strip_ephemeral_file_links,
)
from dependency_director.render import console as console  # noqa: PLC0414
from dependency_director.sandbox import (
    create_run_command_tool,
    is_ripgrep_available,
    is_srt_available,
)
from dependency_director.schemas import BotPrList, PullRequest, RepositoryPayload, RepoVisibility, json_payload
from dependency_director.target import GITHUB_HOSTS as GITHUB_HOSTS  # noqa: PLC0414
from dependency_director.target import (
    check_github_token,
    check_repo_accessible_or_exit,
    check_repo_visibility,
)
from dependency_director.tools import create_agent_tools

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_BUNDLED_SKILLS_PATH = Path(__file__).resolve().parent / "_bundled_skills"


def _resolve_skills_path() -> Path:
    """Locate agent skills in a repo checkout first, falling back to wheel-bundled skills."""
    checkout_skills = PROJECT_ROOT / ".agents" / "skills"
    if checkout_skills.is_dir():
        return checkout_skills
    if _BUNDLED_SKILLS_PATH.is_dir():
        return _BUNDLED_SKILLS_PATH
    return checkout_skills


SKILLS_PATH = _resolve_skills_path()


logger = logging.getLogger(__name__)


def _handled_prs_for(
    repo: str,
    bot_prs: Sequence[PullRequest],
    outcomes: dict[int, PrOutcome],
) -> tuple[Any, ...]:
    return build_handled_prs(
        repo,
        {pr.number: pr.html_url for pr in bot_prs},
        outcomes,
        [pr.number for pr in bot_prs],
    )


async def get_repositories(
    owner: str,
    token: str,
    *,
    visibility: RepoVisibility = "all",
) -> list[str]:
    """Fetch active, non-forked repositories from GitHub API."""
    client = GitHubClient(token=token)
    try:
        return await client.get_repositories(owner, visibility=visibility)
    finally:
        await client.close()


def _cleanup_workspace(workspace_dir: str) -> None:
    """Clean up a workspace directory synchronously."""
    path = Path(workspace_dir)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


async def _maybe_render_dry_run_diff(
    workspace_tmp: str | None,
    repo: str,
    settings: Settings,
    bot_prs: Sequence[PullRequest],
) -> None:
    """Extract and print local ``--dry-run`` diffs inside ``srt`` before cleanup."""
    if not workspace_tmp or settings.no_sandbox:
        return
    stat_width = max(40, min(console.width - 6, 74))
    try:
        preview = await extract_workspace_diff_preview(
            workspace_tmp,
            repo,
            bot_prs,
            stat_width=stat_width,
            redact_secrets=(
                settings.github_token.get_secret_value(),
                settings.gemini_api_key.get_secret_value(),
                settings.google_api_key.get_secret_value(),
            ),
            use_sandbox=True,
        )
        if preview is not None:
            render_diff_preview(console, preview)
    except Exception:
        logger.warning("Failed to render dry-run diff preview for %s", repo, exc_info=True)


async def _check_open_bot_prs(
    owner: str,
    repo_name: str,
    client: GitHubClient,
    bots: Sequence[BotConfig],
) -> list[PullRequest]:
    return await list_open_bot_prs(client, owner, repo_name, bots)


class ToolErrorHook(hooks.OnToolErrorHook):  # type: ignore[misc]
    """Print the tool errors the SDK would otherwise only pass to the model."""

    def __init__(self, *, repo_label: str | None = None) -> None:
        """Bind an optional short repository label for concurrent run attribution."""
        self._repo_label = repo_label

    async def run(self, context: hooks.HookContext | None, data: Exception) -> None:
        """Report the failure to the console safely without markup parsing."""
        _ = context
        line = Text("  ", overflow="fold")
        if self._repo_label:
            line.append(f"[{strip_ansi(self._repo_label)}] ", style="muted")
        line.append(f"Tool error: {strip_ansi(format_error(data))}", style="tool.fail")
        console.print(line)

    async def __call__(self, error: Exception) -> None:
        """Accept the bare-callable form the SDK also invokes hooks through."""
        await self.run(None, error)


async def _render_agent_response(
    response: types.ChatResponse,
    *,
    workspace_tmp: str | None = None,
    repo_label: str | None = None,
    outcomes: dict[int, PrOutcome] | None = None,
) -> dict[int, PrOutcome]:
    text_buffer: list[str] = []
    pr_outcomes = outcomes if outcomes is not None else {}
    path_prefixes = build_display_path_prefixes(workspace_tmp, SKILLS_PATH)

    def _flush_text() -> None:
        if not text_buffer:
            return
        text = strip_ansi("".join(text_buffer))
        text_buffer.clear()
        # A refusal is an outcome of the tool call above it, so it reads as one
        # of those lines rather than as the model having said something.
        policy, text = split_policy_denial(text)
        if policy:
            render_policy_denial(console, policy, repo_label=repo_label)
        if text.strip():
            pr_outcomes.update(parse_pr_outcomes(text))
            cleaned = strip_ephemeral_file_links(text)
            render_cleaned_text(console, cleaned, repo_label=repo_label)

    # The Antigravity SDK streams Thought, Text, and ToolCall chunks only;
    # tool execution exceptions are surfaced via ToolErrorHook.
    try:
        async for chunk in response.chunks:
            match chunk:
                case types.Thought(text=text) if thought := strip_ansi(text).strip():
                    _flush_text()
                    console.print(
                        Markdown(thought),
                        style="thinking",
                        width=100,
                    )
                case types.Text(text=text):
                    text_buffer.append(text)
                case types.ToolCall(name=name, args=args):
                    _flush_text()
                    render_tool_call(
                        console,
                        name,
                        args,
                        path_prefixes=path_prefixes,
                        omit_keys=("owner", "repo"),
                        repo_label=repo_label,
                    )
    finally:
        _flush_text()
    return pr_outcomes


def _agent_workspaces(workspace_tmp: str) -> list[str]:
    """Return the only directories the agent's file tools may touch.

    workspace_only() marks the file tools as workspace-bounded; the boundary
    itself is the config's workspace list, so both have to be built from here.
    """
    return [str(SKILLS_PATH), workspace_tmp]


async def _prepare_agent_environment(
    repo: str,
    settings: Settings,
    *,
    dry_run: bool,
) -> tuple[str, list[Any], Any]:
    _ = repo
    policies = get_safety_policies()
    if dry_run:
        dry_run_policies = get_dry_run_policies()
        for p in reversed(dry_run_policies):
            policies.insert(0, p)

    # Keep the prefix short so macOS TMPDIR (<workspace>/.tmp) stays under the
    # 104-byte Unix domain socket (sun_path) limit used by tools such as tsx.
    workspace_tmp = str(await asyncio.to_thread(tempfile.mkdtemp, prefix="dd-"))

    try:
        # srt only sandboxes run_command_sandboxed. The SDK's own view/edit/create
        # file tools bypass it, so under allow("*") they can reach any path on the
        # host. This policy puts them under workspace containment, which the
        # harness enforces against the config's workspace list.
        policies = [*policy.workspace_only(_agent_workspaces(workspace_tmp)), *policies]

        if settings.no_sandbox:
            run_command = None
        else:
            run_command = create_run_command_tool(
                workspace_tmp,
                srt_settings_path=settings.srt_settings,
                github_token=settings.github_token.get_secret_value(),
                command_timeout=settings.command_timeout,
                output_limits=settings.output_limits,
                cache_dir=settings.cache_dir,
            )
    except BaseException:
        await asyncio.to_thread(_cleanup_workspace, workspace_tmp)
        raise
    return workspace_tmp, policies, run_command


_SEEDED_BOT_PRS_HEADER = "\n\nInitial open bot PRs (JSON):"


def _build_agent_prompt(
    owner: str,
    repo_name: str,
    settings: Settings,
    workspace_tmp: str,
    *,
    dry_run: bool,
    hint: str | None,
    bot_prs: Sequence[PullRequest] | None = None,
) -> str:
    """Build the prompt string to send to the agent."""
    bot_names = ", ".join(b.author for b in settings.bots)
    prompt = f"Process all open dependency update PRs (authored by {bot_names}) for '{owner}/{repo_name}'."
    if not settings.no_sandbox:
        prompt += f" Workspace directory: {workspace_tmp}"
    if dry_run:
        prompt += " Perform this run in DRY-RUN mode (simulate all merge and push actions)."
    if hint:
        prompt += f" Additional context: {hint}"
    if bot_prs is not None:
        payload = json_payload(BotPrList.from_pull_requests(bot_prs))
        prompt += f"{_SEEDED_BOT_PRS_HEADER}\n```json\n{payload}\n```"
    return prompt


async def run_agent_for_repo(
    repo: str,
    settings: Settings,
    max_attempts: int,
    *,
    dry_run: bool = False,
    auto_merge: bool = False,
    verify_all: bool = False,
    standalone_fix: bool = False,
    fix_base: bool = False,
    review_wait: int = 0,
    hint: str | None = None,
    model: str | None = None,
    quiet_no_prs: bool = False,
    progress_prefix: str | None = None,
    repo_label: str | None = None,
    client: GitHubClient | None = None,
    prefetched_bot_prs: Sequence[PullRequest] | None = None,
    agent_prereqs: AgentPrerequisitesState | None = None,
) -> RepoRunResult:
    """Run the triage agent for a single GitHub repository."""
    started = time.perf_counter()
    # Claims the root-logger records raised by this run; see _SdkIssueCollector.
    repo_ctx_token = current_repo.set(repo)
    owned_client = client is None
    active_client: GitHubClient | None = client
    workspace_tmp: str | None = None
    bot_prs: list[PullRequest] = []
    run_command: Any | None = None
    try:
        if active_client is None:
            active_client = GitHubClient(token=settings.github_token.get_secret_value())
        tools = create_agent_tools(
            client=active_client,
            bots=settings.bots,
            dry_run=dry_run,
            review_wait=review_wait,
            log_limits=settings.log_limits,
            output_limits=settings.output_limits,
        )
        # Check for work before building anything: a repo with no bot PRs should
        # cost one API call, not a workspace and a sandbox configuration.
        owner, repo_name = repo.split("/", 1)
        if prefetched_bot_prs is not None:
            bot_prs = list(prefetched_bot_prs)
        else:
            bot_prs = await _check_open_bot_prs(owner, repo_name, active_client, settings.bots)

        if not bot_prs:
            if not quiet_no_prs:
                render_no_open_prs(console, repo)
            return RepoRunResult(
                repo=repo,
                status="no_prs",
                duration_seconds=round(time.perf_counter() - started, 3),
            )

        remaining_prs = bot_prs
        pr_outcomes: dict[int, PrOutcome] = {}
        if not verify_all and not hint:
            fast_path_outcomes: dict[int, PrOutcome] = {}
            remaining_prs = await try_merge_green_prs_fast_path(
                owner,
                repo_name,
                bot_prs,
                active_client,
                settings.bots,
                dry_run=dry_run,
                progress_prefix=progress_prefix or "",
                repo_label=repo_label,
                console=console,
                outcomes=fast_path_outcomes,
                get_branch_ci_status=getattr(tools, "get_branch_ci_status", None),
            )
            if not dry_run:
                # Prefer the exact outcome reported by fast path (merged vs rebased);
                # fall back to "merged" only if a mock omits populating outcomes.
                remaining_nums = {pr.number for pr in remaining_prs}
                for pr in bot_prs:
                    if pr.number not in remaining_nums:
                        pr_outcomes[pr.number] = fast_path_outcomes.get(pr.number, "merged")
            if not remaining_prs:
                if not progress_prefix:
                    had_rebase = "rebased" in fast_path_outcomes.values()
                    if dry_run:
                        msg = (
                            f"[DRY-RUN] Fast-path simulated handling all PRs for {repo} (0 LLM tokens)."
                            if had_rebase
                            else f"[DRY-RUN] Fast-path simulated merging all green PRs for {repo} (0 LLM tokens)."
                        )
                    elif had_rebase:
                        msg = f"Fast-path handled all PRs for {repo} (0 LLM tokens)."
                    else:
                        msg = f"Fast-path merged all green PRs for {repo} (0 LLM tokens)."
                    emit_line(console, f"\n✨ {msg}", style="success")
                return RepoRunResult(
                    repo=repo,
                    status="completed",
                    pr_counts=PrCounts.from_outcomes(pr_outcomes),
                    duration_seconds=round(time.perf_counter() - started, 3),
                    handled_prs=_handled_prs_for(repo, bot_prs, pr_outcomes),
                    used_agent=False,
                )

        if agent_prereqs is not None:
            prereq_error = await ensure_agent_prerequisites(
                settings,
                agent_prereqs,
                is_srt_available_fn=is_srt_available,
                is_ripgrep_available_fn=is_ripgrep_available,
            )
            if prereq_error is not None:
                short_error = prereq_error.splitlines()[0].lstrip("❌ ").strip()
                return RepoRunResult(
                    repo=repo,
                    status="failed",
                    error=short_error,
                    pr_counts=PrCounts.from_outcomes(pr_outcomes),
                    duration_seconds=round(time.perf_counter() - started, 3),
                    handled_prs=_handled_prs_for(repo, bot_prs, pr_outcomes),
                    used_agent=False,
                )

        workspace_tmp, policies, run_command = await _prepare_agent_environment(
            repo,
            settings,
            dry_run=dry_run,
        )

        # Get agent system instructions
        system_instructions = get_system_instructions(
            max_attempts=max_attempts,
            verify_all=verify_all,
            auto_merge=auto_merge,
            dry_run=dry_run,
            standalone_fix=standalone_fix,
            fix_base=fix_base,
            review_wait=review_wait,
            bots=settings.bots,
            no_sandbox=settings.no_sandbox,
        )

        skills_path = str(SKILLS_PATH)

        agent_tools: list[Any] = [*tools]
        if run_command is not None:
            agent_tools.append(run_command)

        effective_model = model or settings.model
        auth = settings.resolve_model_auth()
        config = LocalAgentConfig(
            model=effective_model,
            vertex=auth.vertex,
            api_key=auth.api_key.get_secret_value() if auth.api_key else None,
            project=auth.project,
            location=auth.location,
            system_instructions=system_instructions,
            policies=policies,
            hooks=[ToolErrorHook(repo_label=repo_label)],
            tools=agent_tools,
            skills_paths=[skills_path],
            # Workspaces are what file tools may touch. Grant the clone and the
            # skill, not PROJECT_ROOT: our checkout holds this project's source
            # and the .env our template puts there, and the skill is loaded via
            # skills_paths regardless.
            workspaces=_agent_workspaces(workspace_tmp),
            capabilities=types.CapabilitiesConfig(
                enable_subagents=False,
                disabled_tools=[
                    types.BuiltinTools.RUN_COMMAND,
                    types.BuiltinTools.READ_URL_CONTENT,
                    types.BuiltinTools.SEARCH_WEB,
                    types.BuiltinTools.ASK_QUESTION,
                    types.BuiltinTools.GENERATE_IMAGE,
                ],
            ),
            budget_config=settings.budget_config,
            compaction_config=settings.compaction_config,
        )

        mode_str = auth.mode_label
        if dry_run:
            mode_str = f"{mode_str} · dry-run"
        render_repo_header(console, repo, effective_model, mode_str, progress_prefix=progress_prefix)
        if hint:
            emit_line(console, f"💡 Hint: {hint}", style="info")
        agent: Agent | None = None
        issues = _SdkIssueCollector(repo)
        root_logger = logging.getLogger()
        try:
            async with Agent(config=config) as active_agent:
                agent = active_agent
                prompt = _build_agent_prompt(
                    owner,
                    repo_name,
                    settings,
                    workspace_tmp,
                    dry_run=dry_run,
                    hint=hint,
                    bot_prs=remaining_prs,
                )

                root_logger.addHandler(issues)
                try:
                    response = await agent.chat(prompt)
                    await _render_agent_response(
                        response,
                        workspace_tmp=workspace_tmp,
                        repo_label=repo_label,
                        outcomes=None if dry_run else pr_outcomes,
                    )
                finally:
                    root_logger.removeHandler(issues)

                stop_reason = getattr(response, "stop_reason", None)
                stopped_early = False
                if isinstance(stop_reason, types.StopReason) and stop_reason is not types.StopReason.UNSPECIFIED:
                    stopped_early = True
                    emit_line(
                        console,
                        f"\n⚠ Agent execution for {repo} stopped early ({stop_reason.value}); "
                        "the run may be incomplete.",
                        style="warning",
                    )
                if issues.messages:
                    emit_line(
                        console,
                        f"\n⚠ Agent execution for {repo} ended with {len(issues.messages)} error(s) "
                        "the SDK only logged; the run may be incomplete.",
                        style="warning",
                    )
                    for message in issues.messages:
                        emit_line(console, f"  {message}", style="warning.detail")
                elif not stopped_early:
                    emit_line(
                        console,
                        f"\n✨ Agent execution completed for {repo}.",
                        style="success",
                    )

                token_usage = extract_token_usage(agent)
                elapsed = round(time.perf_counter() - started, 3)
                console.print(build_token_usage_panel(repo, token_usage, duration_seconds=elapsed))
                run_status: Literal["completed", "incomplete"] = (
                    "incomplete" if (stopped_early or issues.messages) else "completed"
                )
                return RepoRunResult(
                    repo=repo,
                    status=run_status,
                    usage=token_usage,
                    pr_counts=PrCounts.from_outcomes(pr_outcomes),
                    duration_seconds=elapsed,
                    handled_prs=_handled_prs_for(repo, bot_prs, pr_outcomes),
                    used_agent=True,
                )
        except Exception as e:
            logger.exception("Agent execution failed for %s", repo)
            err_text = format_error(e)
            emit_line(
                console,
                f"\n❌ Agent execution failed for {repo}: {err_text} (see stderr for traceback).",
                style="error",
            )
            return RepoRunResult(
                repo=repo,
                status="failed",
                usage=extract_token_usage(agent) if agent is not None else TokenUsage(),
                error=err_text,
                pr_counts=PrCounts.from_outcomes(pr_outcomes),
                duration_seconds=round(time.perf_counter() - started, 3),
                handled_prs=_handled_prs_for(repo, bot_prs, pr_outcomes),
                used_agent=True,
            )
    finally:
        try:
            if owned_client and active_client is not None:
                await active_client.close()
            cleanup_sandbox = getattr(run_command, "cleanup", None)
            if cleanup_sandbox:
                cleanup_sandbox()
            if workspace_tmp:
                try:
                    if dry_run:
                        await _maybe_render_dry_run_diff(workspace_tmp, repo, settings, bot_prs)
                finally:
                    await asyncio.to_thread(_cleanup_workspace, workspace_tmp)
        finally:
            current_repo.reset(repo_ctx_token)


def check_api_keys(settings: Settings) -> None:
    """Verify required Gemini Developer API or Gemini platform (Vertex AI) credentials are configured."""
    error = api_key_error_message(settings)
    if error is not None:
        emit_line(err_console, error, style="error")
        sys.exit(1)


async def _validate_repo_accessibility(repo: str, token: str | None) -> RepositoryPayload:
    client = GitHubClient(token=token)
    try:
        return await check_repo_accessible_or_exit(client, repo)
    finally:
        await client.close()


def load_and_validate_settings(
    *,
    verify_all: bool,
    no_sandbox: bool,
    check_runtime: bool = True,
) -> Settings:
    """Load settings, apply the --no-sandbox override, and validate sandbox requirements."""
    try:
        settings = Settings()
    except ValidationError as exc:
        emit_line(err_console, format_validation_error(exc), style="error")
        sys.exit(1)
    if no_sandbox:
        settings.no_sandbox = True
    _check_sandbox_requirements(
        verify_all=verify_all,
        no_sandbox=settings.no_sandbox,
        srt_settings=settings.srt_settings,
        check_runtime=check_runtime,
    )
    return settings


async def run_agent(
    owner: str,
    concurrency: int,
    max_attempts: int,
    repo: str | None = None,
    *,
    dry_run: bool = False,
    auto_merge: bool = False,
    verify_all: bool = False,
    standalone_fix: bool = False,
    fix_base: bool = False,
    review_wait: int = 0,
    hint: str | None = None,
    no_sandbox: bool = False,
    model: str | None = None,
    visibility: RepoVisibility | None = None,
    settings: Settings | None = None,
    sandbox_validated: bool = False,
) -> list[RepoRunResult]:
    """Run dependency-director triage and patch execution across repositories."""
    if concurrency < 1:
        msg = f"concurrency must be >= 1, got {concurrency}"
        raise ValueError(msg)

    eager_agent_checks = verify_all or bool(hint)
    agent_prereqs_validated = sandbox_validated and eager_agent_checks

    if settings is None:
        settings = load_and_validate_settings(
            verify_all=verify_all,
            no_sandbox=no_sandbox,
            check_runtime=eager_agent_checks,
        )
        sandbox_validated = True
        if eager_agent_checks:
            check_api_keys(settings)
            agent_prereqs_validated = True
    else:
        if no_sandbox and not settings.no_sandbox:
            settings = settings.model_copy(update={"no_sandbox": True})
            sandbox_validated = False
            agent_prereqs_validated = False
        if not sandbox_validated:
            _check_sandbox_requirements(
                verify_all=verify_all,
                no_sandbox=settings.no_sandbox,
                srt_settings=settings.srt_settings,
                check_runtime=eager_agent_checks,
            )
            sandbox_validated = True
        if eager_agent_checks and not agent_prereqs_validated:
            check_api_keys(settings)
            agent_prereqs_validated = True

    effective_visibility: RepoVisibility = visibility if visibility is not None else settings.visibility

    check_github_token(settings.github_token.get_secret_value(), effective_visibility)
    mode_label = "dry-run" if dry_run else "live"
    auto_merge_label = "on" if auto_merge else "off"
    emit_line(
        console,
        f"⚙️  Initializing dependency-director ({mode_label} · auto-merge: {auto_merge_label})...",
        style="info",
    )

    prereqs_state = AgentPrerequisitesState(validated=agent_prereqs_validated)

    # Built once: the single-repo and per-owner paths must not be able to
    # disagree about what a run means, which is what two copies invite.
    repo_kwargs: dict[str, Any] = {
        "dry_run": dry_run,
        "auto_merge": auto_merge,
        "verify_all": verify_all,
        "standalone_fix": standalone_fix,
        "fix_base": fix_base,
        "review_wait": review_wait,
        "hint": hint,
        "agent_prereqs": prereqs_state,
    }
    # Absent rather than None, so run_agent_for_repo's own default applies.
    if model is not None:
        repo_kwargs["model"] = model

    if repo:
        emit_line(
            console,
            f"📦 Restricting triage run to repository: {repo}",
            style="accent",
        )
        repo_info = await _validate_repo_accessibility(repo, settings.github_token.get_secret_value())
        if not check_repo_visibility(repo, repo_info, effective_visibility, console=console):
            return []

        try:
            result = await run_agent_for_repo(
                repo,
                settings,
                max_attempts,
                **repo_kwargs,
            )
        except Exception as e:
            logger.exception("Unhandled error processing repository %s", repo)
            emit_line(
                err_console,
                f"❌ Error processing repository {repo}: {format_error(e)}",
                style="error",
            )
            sys.exit(1)
        return [result]

    vis_label = f"{effective_visibility} " if effective_visibility != "all" else ""
    fetch_msg = f"Fetching {vis_label}repositories for owner '{owner}'..."
    try:
        with status_spinner(fetch_msg, fallback_console=console):
            repos = await get_repositories(
                owner,
                settings.github_token.get_secret_value(),
                visibility=effective_visibility,
            )
    except Exception as e:  # noqa: BLE001
        emit_line(
            err_console,
            f"❌ Failed to fetch repositories for owner '{owner}': {format_error(e)}",
            style="error",
        )
        sys.exit(1)

    if not repos:
        emit_line(
            console,
            f"ℹ️  No active {vis_label}repositories found for owner '{owner}'.",  # noqa: RUF001
            style="warning.detail",
        )
        return []

    scan_started = time.perf_counter()
    shared_client = GitHubClient(token=settings.github_token.get_secret_value())
    try:
        discovery_concurrency = max(concurrency, DISCOVERY_CONCURRENCY)
        scan_msg = f"Scanning {len(repos)} {vis_label}repositories for open bot PRs..."
        with status_spinner(scan_msg, fallback_console=console):
            discovered = await discover_open_bot_prs(
                repos,
                shared_client,
                settings.bots,
                concurrency=discovery_concurrency,
                check_open_prs_fn=_check_open_bot_prs,
            )

        active_entries: list[tuple[int, str, list[PullRequest]]] = []
        results_by_idx: dict[int, RepoRunResult] = {}
        for pos, (r, bot_prs, err_msg, elapsed) in enumerate(discovered):
            if err_msg is not None:
                emit_line(console, f"❌ Error scanning repository {r}: {err_msg}", style="error")
                results_by_idx[pos] = RepoRunResult(
                    repo=r,
                    status="failed",
                    error=err_msg,
                    duration_seconds=elapsed,
                )
            elif not bot_prs:
                results_by_idx[pos] = RepoRunResult(
                    repo=r,
                    status="no_prs",
                    duration_seconds=elapsed,
                )
            else:
                active_entries.append((pos, r, bot_prs))

        idle_count = sum(1 for res in results_by_idx.values() if res.status == "no_prs")
        if not active_entries:
            if not any(res.status == "failed" for res in results_by_idx.values()):
                emit_line(
                    console,
                    f"ℹ️  No open bot PRs found across {len(repos)} {vis_label}repositories.",  # noqa: RUF001
                    style="info",
                )
            ordered_results = [results_by_idx[i] for i in range(len(repos))]
            render_run_summary(
                console,
                owner,
                ordered_results,
                visibility=effective_visibility,
                dry_run=dry_run,
                duration_seconds=round(time.perf_counter() - scan_started, 3),
            )
            return ordered_results

        if idle_count:
            emit_line(
                console,
                (
                    f"📚 Found {len(active_entries)} {vis_label}repositories with open bot PRs "
                    f"({idle_count} idle of {len(repos)}) — processing with concurrency={concurrency}."
                ),
                style="success",
            )
        else:
            emit_line(
                console,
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
                    result = await run_agent_for_repo(
                        r,
                        settings,
                        max_attempts,
                        quiet_no_prs=True,
                        progress_prefix=progress,
                        repo_label=repo_label,
                        client=shared_client,
                        prefetched_bot_prs=bot_prs,
                        **repo_kwargs,
                    )
                except Exception as e:
                    logger.debug("Unhandled error processing repository %s", r, exc_info=True)
                    err_msg = format_error(e)
                    emit_line(
                        console,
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
                    emit_line(console, f"⏭ {progress} {r} — no open bot PRs", style="muted")
                elif result.status == "failed":
                    err_suffix = f": {result.error}" if result.error else ""
                    emit_line(
                        console,
                        f"❌ {progress} Failed processing repository: {r}{err_suffix}",
                        style="error",
                    )
                elif result.status == "incomplete":
                    emit_line(
                        console,
                        f"⚠️  {progress} Finished with warnings (incomplete): {r}",
                        style="warning",
                    )
                elif result.used_agent:
                    emit_line(
                        console,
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
        render_run_summary(
            console,
            owner,
            ordered_results,
            visibility=effective_visibility,
            dry_run=dry_run,
            duration_seconds=round(time.perf_counter() - scan_started, 3),
        )
        return ordered_results
    finally:
        await shared_client.close()


def print_banner() -> None:
    """Print the dependency-director ascii banner and initialization messages."""
    render_banner(console)


def _check_sandbox_requirements(
    *,
    verify_all: bool,
    no_sandbox: bool,
    srt_settings: str = "",
    check_runtime: bool = True,
    emit_no_sandbox_warning: bool = True,
) -> None:
    check_sandbox_requirements(
        verify_all=verify_all,
        no_sandbox=no_sandbox,
        srt_settings=srt_settings,
        check_runtime=check_runtime,
        emit_no_sandbox_warning=emit_no_sandbox_warning,
        is_srt_available_fn=is_srt_available,
        is_ripgrep_available_fn=is_ripgrep_available,
    )

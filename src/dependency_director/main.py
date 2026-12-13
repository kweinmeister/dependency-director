"""dependency-director: Autonomous dependency triage and patching agent."""

import asyncio
import contextvars
import hashlib
import logging
import shutil
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple
from urllib.parse import urlparse

import click
import httpx
from google.antigravity import Agent, LocalAgentConfig, types
from google.antigravity.hooks import hooks, policy
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.theme import Theme

from dependency_director.config import (
    BotConfig,
    Settings,
    get_dry_run_policies,
    get_safety_policies,
)
from dependency_director.github_client import (
    GitHubClient,
    GitHubClientError,
)
from dependency_director.instructions import get_system_instructions
from dependency_director.render import (
    TokenUsage,
    _build_display_path_prefixes,
    _format_error,
    _format_tool_args,
    _preserve_status_line_breaks,
    _split_policy_denial,
    _strip_ephemeral_file_links,
)
from dependency_director.sandbox import (
    create_run_command_tool,
    is_ripgrep_available,
    is_srt_available,
)
from dependency_director.schemas import BotPrList, PullRequest, json_payload
from dependency_director.tools import create_agent_tools

# The hosts a target may name. Everything we do runs against api.github.com,
# so a target pointing anywhere else is a mistake, not a destination.
GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKILLS_PATH = PROJECT_ROOT / ".agents" / "skills"

console = Console(
    theme=Theme(
        {
            "thinking": "dim",
            "tool.name": "bold yellow",
            "tool.args": "dim",
            "tool.ok": "green",
            "tool.fail": "bold red",
            "banner": "bold cyan",
            "status": "cyan",
        },
    ),
    highlight=False,
)


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("dependency_director")
logger.setLevel(logging.INFO)


async def get_repositories(owner: str, token: str) -> list[str]:
    """Fetch non-forked repositories from GitHub API."""
    client = GitHubClient(token=token)
    try:
        return await client.get_repositories(owner)
    finally:
        await client.close()


def _cleanup_workspace(workspace_dir: str) -> None:
    """Clean up a workspace directory synchronously."""
    path = Path(workspace_dir)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


async def _check_open_bot_prs(
    owner: str,
    repo_name: str,
    client: GitHubClient,
    bots: list[BotConfig],
) -> list[PullRequest]:
    open_prs = await client.list_open_prs(owner, repo_name)
    allowed_authors = {b.author for b in bots}
    return [pr for pr in open_prs if pr.author in allowed_authors]


# The repository whose run the current task belongs to. Each repo runs in its
# own asyncio task, which copies the context, so a set() inside one run is
# invisible to the others and needs no locking.
_current_repo: contextvars.ContextVar[str] = contextvars.ContextVar("current_repo", default="")


class _SdkIssueCollector(logging.Handler):
    """Collect warning-or-worse log records emitted by anything but us.

    The SDK reports some terminal conditions by logging rather than raising or
    yielding a chunk — a loop detected in the model's output arrives as
    'System step error (HTTP 0): ...' on the root logger. The turn then ends
    quietly with truncated output, and the caller has no way to tell it apart
    from a clean run.

    The root logger is process-wide, so with concurrency > 1 several collectors
    are attached at once. Each keeps only the records raised while its own
    repository was the one in context.
    """

    def __init__(self, repo: str) -> None:
        """Collect at WARNING and above, for one repository's run."""
        super().__init__(level=logging.WARNING)
        self.repo = repo
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Record the message unless we logged it or another repo caused it."""
        if record.name.startswith("dependency_director"):
            return
        emitting_repo = _current_repo.get()
        # A record from a thread or callback that never inherited the context
        # reaches every collector. Duplicating a warning is better than
        # dropping one, which is the failure this handler exists to prevent.
        if emitting_repo and emitting_repo != self.repo:
            return
        self.messages.append(record.getMessage())


class ToolErrorHook(hooks.OnToolErrorHook):  # type: ignore[misc]
    """Print the tool errors the SDK would otherwise only pass to the model.

    Holds no per-run state — the repository is not part of the message — so
    one class serves every run rather than being rebuilt inside each.
    """

    async def run(self, context: hooks.HookContext | None, data: Exception) -> None:
        """Report the failure to the console, ignoring the hook context."""
        _ = context
        console.print(f"  [tool.fail]Tool error: {data!r}[/tool.fail]")

    async def __call__(self, error: Exception) -> None:
        """Accept the bare-callable form the SDK also invokes hooks through."""
        await self.run(None, error)


async def _render_agent_response(
    response: types.ChatResponse,
    *,
    workspace_tmp: str | None = None,
) -> None:
    text_buffer: list[str] = []
    path_prefixes = _build_display_path_prefixes(workspace_tmp, SKILLS_PATH)

    def _flush_text() -> None:
        if not text_buffer:
            return
        text = "".join(text_buffer)
        text_buffer.clear()
        # A refusal is an outcome of the tool call above it, so it reads as one
        # of those lines rather than as the model having said something.
        policy, text = _split_policy_denial(text)
        if policy:
            console.print(f"  ⏭ [tool.args]blocked by policy '{policy}'[/tool.args]")
        if text.strip():
            cleaned = _strip_ephemeral_file_links(_preserve_status_line_breaks(text))
            console.print(Markdown(cleaned))

    # The Antigravity SDK streams Thought, Text, and ToolCall chunks only;
    # tool execution exceptions are surfaced via ToolErrorHook.
    async for chunk in response.chunks:
        match chunk:
            case types.Thought(text=text) if text.strip():
                _flush_text()
                console.print(
                    Markdown(text.strip()),
                    style="thinking",
                    width=100,
                )
            case types.Text(text=text):
                text_buffer.append(text)
            case types.ToolCall(name=name, args=args):
                _flush_text()
                args_str = _format_tool_args(args, path_prefixes=path_prefixes)
                console.print(
                    f"  🔧 [tool.name]{name}[/tool.name]([tool.args]{args_str}[/tool.args])",
                )
    _flush_text()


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
    policies = get_safety_policies()
    if dry_run:
        dry_run_policies = get_dry_run_policies()
        for p in reversed(dry_run_policies):
            policies.insert(0, p)

    repo_hash = hashlib.sha256(repo.encode()).hexdigest()[:8]
    workspace_tmp = str(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix=f"dependency-director-{repo_hash}-",
        ),
    )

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
                github_token=settings.github_token,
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


class RepoRunResult(NamedTuple):
    """Outcome and token accounting for a single repository run."""

    repo: str
    status: Literal["completed", "incomplete", "no_prs", "failed"]
    usage: TokenUsage = TokenUsage()
    error: str = ""


def _extract_token_usage(agent: Any) -> TokenUsage:
    """Read token counts from an agent conversation into a TokenUsage."""
    usage = getattr(getattr(agent, "conversation", None), "total_usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = getattr(usage, "prompt_token_count", None) or 0
    cached = getattr(usage, "cached_content_token_count", None) or 0
    output_tokens = getattr(usage, "candidates_token_count", None) or 0
    thinking = getattr(usage, "thoughts_token_count", None) or 0
    total = getattr(usage, "total_token_count", None) or (input_tokens + output_tokens)
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        output_tokens=output_tokens,
        thinking_tokens=thinking,
        total_tokens=total,
    )


def _print_run_summary(owner: str, results: list[RepoRunResult]) -> None:
    """Print a rollup summary panel after a multi-repo scan completes."""
    completed = [r for r in results if r.status == "completed"]
    incomplete = [r for r in results if r.status == "incomplete"]
    skipped = [r for r in results if r.status == "no_prs"]
    failed = [r for r in results if r.status == "failed"]

    total_usage = TokenUsage.sum(r.usage for r in results)

    counts = [f"Repositories scanned: {len(results)}", f"Completed: {len(completed)}"]
    if incomplete:
        counts.append(f"Incomplete: {len(incomplete)}")
    counts.extend([f"Skipped (no open bot PRs): {len(skipped)}", f"Failed: {len(failed)}"])

    lines = ["  |  ".join(counts), f"Total tokens — {total_usage.format()}"]
    if incomplete:
        lines.append(f"Incomplete repositories: {', '.join(r.repo for r in incomplete)}")
    if failed:
        lines.append(f"Failed repositories: {', '.join(r.repo for r in failed)}")

    console.print(
        Panel(
            "\n".join(lines),
            title=f"Run Summary — {escape_markup(owner)}",
            style="bold cyan" if not (failed or incomplete) else "bold yellow",
        ),
    )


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
) -> RepoRunResult:
    """Run the triage agent for a single GitHub repository."""
    # Claims the root-logger records raised by this run; see _SdkIssueCollector.
    _current_repo.set(repo)
    client = GitHubClient(token=settings.github_token)
    tools = create_agent_tools(
        client=client,
        bots=settings.bots,
        dry_run=dry_run,
        review_wait=review_wait,
        log_limits=settings.log_limits,
        output_limits=settings.output_limits,
    )

    workspace_tmp: str | None = None
    run_command: Any | None = None
    try:
        # Check for work before building anything: a repo with no bot PRs should
        # cost one API call, not a workspace and a sandbox configuration.
        owner, repo_name = repo.split("/", 1)
        bot_prs = await _check_open_bot_prs(owner, repo_name, client, settings.bots)

        if not bot_prs:
            if not quiet_no_prs:
                click.echo("Open Pull Requests (Initial List)\n")
                click.echo(f" • No open dependency update PRs were found for {repo}.\n")
            return RepoRunResult(repo=repo, status="no_prs")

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
        config = LocalAgentConfig(
            model=effective_model,
            vertex=settings.vertex or None,
            project=(settings.google_cloud_project or None) if settings.vertex else None,
            location=(settings.google_cloud_location or None) if settings.vertex else None,
            system_instructions=system_instructions,
            policies=policies,
            hooks=[ToolErrorHook()],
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

        mode_str = "Vertex AI" if settings.vertex else "Developer API"
        click.secho(
            f"🚀 Spawning Agent for {repo} [model: {effective_model} | mode: {mode_str}]...",
            fg="cyan",
            bold=True,
        )
        async with Agent(config=config) as agent:
            prompt = _build_agent_prompt(
                owner,
                repo_name,
                settings,
                workspace_tmp,
                dry_run=dry_run,
                hint=hint,
                bot_prs=bot_prs,
            )
            prompt_display = prompt.split(_SEEDED_BOT_PRS_HEADER, 1)[0]
            wrapped_prompt = textwrap.fill(
                prompt_display,
                width=100,
                initial_indent="💬 Agent Prompt: ",
                subsequent_indent="                 ",
            )
            click.secho(wrapped_prompt, fg="blue")

            issues = _SdkIssueCollector(repo)
            root_logger = logging.getLogger()
            root_logger.addHandler(issues)
            try:
                response = await agent.chat(prompt)
                await _render_agent_response(response, workspace_tmp=workspace_tmp)
            except Exception as e:
                logger.exception("Agent execution failed for %s", repo)
                console.print(
                    f"\n[bold red]❌ Agent execution failed for {repo} (see log above).[/bold red]",
                )
                return RepoRunResult(
                    repo=repo,
                    status="failed",
                    usage=_extract_token_usage(agent),
                    error=_format_error(e),
                )
            finally:
                root_logger.removeHandler(issues)

            stop_reason = getattr(response, "stop_reason", None)
            stopped_early = False
            if isinstance(stop_reason, types.StopReason) and stop_reason is not types.StopReason.UNSPECIFIED:
                stopped_early = True
                console.print(
                    f"\n[bold yellow]⚠ Agent execution for {repo} stopped early "
                    f"({stop_reason.value}); the run may be incomplete.[/bold yellow]",
                )
            if issues.messages:
                console.print(
                    f"\n[bold yellow]⚠ Agent execution for {repo} ended with "
                    f"{len(issues.messages)} error(s) the SDK only logged; "
                    f"the run may be incomplete.[/bold yellow]",
                )
                for message in issues.messages:
                    console.print(f"  [yellow]{message}[/yellow]")
            elif not stopped_early:
                console.print(
                    f"\n[bold green]✨ Agent execution completed for {repo}.[/bold green]",
                )

            token_usage = _extract_token_usage(agent)
            console.print(
                Panel(
                    token_usage.format(),
                    title=f"Token Usage — {repo}",
                    style="dim cyan",
                ),
            )
            run_status: Literal["completed", "incomplete"] = (
                "incomplete" if (stopped_early or issues.messages) else "completed"
            )
            return RepoRunResult(repo=repo, status=run_status, usage=token_usage)
    finally:
        await client.close()
        cleanup_sandbox = getattr(run_command, "cleanup", None)
        if cleanup_sandbox:
            cleanup_sandbox()
        if workspace_tmp:
            await asyncio.to_thread(_cleanup_workspace, workspace_tmp)


def _check_api_keys(settings: Settings) -> None:
    if settings.vertex:
        if not settings.gemini_api_key and not (settings.google_cloud_project and settings.google_cloud_location):
            click.secho(
                "❌ Vertex AI mode requires GOOGLE_CLOUD_PROJECT and "
                "GOOGLE_CLOUD_LOCATION (or a GEMINI_API_KEY for Express Mode).",
                fg="red",
                bold=True,
            )
            sys.exit(1)
    elif not settings.gemini_api_key:
        click.secho(
            "❌ GEMINI_API_KEY is required. Get one at "
            "https://aistudio.google.com/app/api-keys\n"
            "   Or set GOOGLE_GENAI_USE_VERTEXAI=TRUE to use Vertex AI "
            "with Application Default Credentials.",
            fg="red",
            bold=True,
        )
        sys.exit(1)


async def _validate_repo_accessibility(repo: str, token: str | None) -> None:
    owner_name, repo_name = repo.split("/", 1)
    client = GitHubClient(token=token)
    try:
        await client.check_repo_accessible(owner_name, repo_name)
    except (httpx.HTTPError, GitHubClientError, ValueError) as e:
        click.secho(
            f"❌ Failed to access repository '{repo}': {_format_error(e)}",
            fg="red",
            bold=True,
        )
        sys.exit(1)
    finally:
        await client.close()


def _load_and_validate_settings(*, verify_all: bool, no_sandbox: bool) -> Settings:
    """Load settings, apply the --no-sandbox override, and validate sandbox requirements."""
    settings = Settings()
    if no_sandbox:
        settings.no_sandbox = True
    _check_sandbox_requirements(verify_all=verify_all, no_sandbox=settings.no_sandbox)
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
    settings: Settings | None = None,
    _sandbox_validated: bool = False,
) -> None:
    """Run dependency-director triage and patch execution across repositories."""
    click.secho("⚙️  Initializing dependency-director configuration...", fg="cyan")
    if settings is None:
        settings = _load_and_validate_settings(verify_all=verify_all, no_sandbox=no_sandbox)
    else:
        if no_sandbox and not settings.no_sandbox:
            settings = settings.model_copy(update={"no_sandbox": True})
            _sandbox_validated = False
        if not _sandbox_validated:
            _check_sandbox_requirements(verify_all=verify_all, no_sandbox=settings.no_sandbox)

    _check_api_keys(settings)

    if not settings.github_token:
        click.secho(
            "⚠️ GITHUB_TOKEN is not set. API calls to private repos will fail.\n"
            "   Get a token: run 'gh auth token' or visit https://github.com/settings/tokens",
            fg="yellow",
        )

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
    }
    # Absent rather than None, so run_agent_for_repo's own default applies.
    if model is not None:
        repo_kwargs["model"] = model

    if repo:
        click.secho(
            f"📦 Restricting triage run to repository: {repo}",
            fg="magenta",
            bold=True,
        )
        await _validate_repo_accessibility(repo, settings.github_token)

        await run_agent_for_repo(
            repo,
            settings,
            max_attempts,
            **repo_kwargs,
        )
    else:
        click.secho(f"🔍 Fetching repositories for owner '{owner}'...", fg="cyan")
        try:
            repos = await get_repositories(owner, settings.github_token)
        except Exception as e:  # noqa: BLE001
            click.secho(
                f"❌ Failed to fetch repositories for owner '{owner}': {_format_error(e)}",
                fg="red",
                bold=True,
            )
            sys.exit(1)

        if not repos:
            click.secho(
                f"ℹ️  No active repositories found for owner '{owner}'.",
                fg="yellow",
            )
            return

        click.secho(
            f"📚 Found {len(repos)} repositories to process with concurrency={concurrency}.",
            fg="green",
        )

        semaphore = asyncio.Semaphore(concurrency)
        total_repos = len(repos)

        async def worker(idx: int, r: str) -> RepoRunResult:
            async with semaphore:
                click.secho(f"▶️  [{idx}/{total_repos}] Starting processing for repository: {r}", fg="yellow")
                try:
                    result = await run_agent_for_repo(
                        r,
                        settings,
                        max_attempts,
                        quiet_no_prs=True,
                        **repo_kwargs,
                    )
                except Exception as e:  # noqa: BLE001
                    err_msg = _format_error(e)
                    click.secho(
                        f"❌ [{idx}/{total_repos}] Error processing repository {r}: {err_msg}",
                        fg="red",
                        bold=True,
                    )
                    return RepoRunResult(repo=r, status="failed", error=err_msg)

                if result.status == "no_prs":
                    click.secho(f"⏭ [{idx}/{total_repos}] {r} — no open bot PRs", dim=True)
                elif result.status == "failed":
                    err_suffix = f": {result.error}" if result.error else ""
                    click.secho(
                        f"❌ [{idx}/{total_repos}] Failed processing repository: {r}{err_suffix}",
                        fg="red",
                        bold=True,
                    )
                elif result.status == "incomplete":
                    click.secho(
                        f"⚠️  [{idx}/{total_repos}] Finished with warnings (incomplete): {r}",
                        fg="yellow",
                        bold=True,
                    )
                else:
                    click.secho(
                        f"✅ [{idx}/{total_repos}] Finished processing for repository: {r}",
                        fg="green",
                        bold=True,
                    )
                return result

        results = await asyncio.gather(*(worker(i, r) for i, r in enumerate(repos, start=1)))
        _print_run_summary(owner, list(results))


def print_banner() -> None:
    """Print the dependency-director ascii banner and initialization messages."""
    banner = r"""
    ____                            __                      ____  _                __
   / __ \___  ____  ___  ____  ____/ /__  ____  _______  __/ __ \(_)_______  _____/ /_____  _____
  / / / / _ \/ __ \/ _ \/ __ \/ __  / _ \/ __ \/ ___/ / / / / / / / ___/ _ \/ ___/ __/ __ \/ ___/
 / /_/ /  __/ /_/ /  __/ / / / /_/ /  __/ / / / /__/ /_/ / /_/ / / /  /  __/ /__/ /_/ /_/ / /
/_____/\___/ .___/\___/_/ /_/\__,_/\___/_/ /_/\___/\__, /_____/_/_/   \___/\___/\__/\____/_/
          /_/                                     /____/
"""
    console.print(banner, style="banner", highlight=False)
    console.print("Autonomous Dependency Triage Agent", style="status")
    console.rule(style="dim")


def _check_sandbox_requirements(*, verify_all: bool, no_sandbox: bool) -> None:
    if verify_all and no_sandbox:
        click.secho(
            "❌ Error: --verify-all is not allowed in --no-sandbox mode.\n"
            "   Local test verification requires OS-level sandboxing (sandbox-runtime) "
            "to safely execute untrusted package dependencies.",
            fg="red",
            bold=True,
        )
        sys.exit(1)

    if not no_sandbox and not is_srt_available():
        srt_installed = shutil.which("srt") is not None
        if srt_installed:
            if sys.platform == "linux" and not is_ripgrep_available():
                click.secho(
                    "❌ Error: sandbox-runtime (srt) is installed, but ripgrep (rg) is missing.\n"
                    "   srt requires ripgrep on Linux to enforce write restrictions.\n"
                    "   Please install ripgrep (e.g. sudo apt-get install ripgrep).",
                    fg="red",
                    bold=True,
                )
            else:
                click.secho(
                    "❌ Error: sandbox-runtime (srt) is installed but not functioning properly.\n"
                    "   Ensure bubblewrap and socat are installed on Linux.",
                    fg="red",
                    bold=True,
                )
        else:
            click.secho(
                "❌ Error: sandbox-runtime (srt) is not available.\n"
                "   Install it with: npm install -g @anthropic-ai/sandbox-runtime\n"
                "   Or pass --no-sandbox to run without sandboxing (run cautiously).",
                fg="red",
                bold=True,
            )
        sys.exit(1)

    if no_sandbox:
        click.secho(
            "⚠️ Warning: Running in --no-sandbox mode. "
            "Restricted to GitHub-only API operations (no shell command execution).",
            fg="yellow",
        )


def _require_github_host(host: str, target: str) -> None:
    """Reject a target that names a host we do not talk to.

    Only the path is ever read out of a target, and it is then looked up on
    api.github.com. Without this a clone URL for another forge, or a lookalike
    host, would quietly resolve to whatever github.com carries at that path.
    """
    if host.lower() not in GITHUB_HOSTS:
        msg = f"Invalid target '{target}'. Only {', '.join(sorted(GITHUB_HOSTS))} targets are supported."
        raise click.UsageError(msg)


def _parse_target_string(s: str, target: str) -> tuple[str, str | None]:
    """Parse a cleaned target string into (owner, full_repo | None).

    Handles SSH (git@), URL (https://), bare github.com/, and plain owner/repo formats.
    A trailing slash is tolerated on the host-qualified forms only.
    Raises click.UsageError on invalid input.
    """
    if "git@" in s and ":" in s:
        # e.g., git@github.com:owner/repo
        location, _, path = s.partition(":")
        _require_github_host(location.rpartition("@")[2], target)
        target_path = path.rstrip("/")
    elif "://" in s:
        # e.g., https://github.com/owner/repo. Read the host off the parse, not
        # the raw string: in https://github.com@evil.com/o/r it is the userinfo.
        parsed = urlparse(s)
        _require_github_host(parsed.hostname or "", target)
        target_path = parsed.path.strip("/")
    elif (host := s.partition("/")[0]).lower() in GITHUB_HOSTS:
        # e.g., github.com/owner/repo
        target_path = s[len(host) :].strip("/")
    else:
        target_path = s

    if "/" in target_path:
        owner, repo_part = target_path.split("/", 1)
        if not repo_part:
            msg = f"Invalid target '{target}'. Use 'owner/repo' format or just 'owner' to scan all repos."
            raise click.UsageError(msg)
        # Strip trailing slash but reject further nested paths
        repo_part = repo_part.rstrip("/")
        if not repo_part or "/" in repo_part:
            msg = f"Invalid target '{target}'. Use 'owner/repo' format or just 'owner' to scan all repos."
            raise click.UsageError(msg)
        return owner, f"{owner}/{repo_part}"

    if not target_path:
        msg = f"Invalid target '{target}'."
        raise click.UsageError(msg)

    return target_path, None


def _resolve_target(target: str | None, default_owner: str | None) -> tuple[str, str | None]:
    """Resolve the owner and repository targets from the input string."""
    if not target:
        if default_owner:
            return default_owner, None
        msg = (
            "No target specified. Provide a GitHub user/org or owner/repo "
            "as an argument, or set DEPDIRECTOR_OWNER in your environment."
        )
        raise click.UsageError(msg)

    # Clean target string (remove .git suffix). Trailing slashes are left to
    # the parser: they are noise on a URL, but 'owner/' is a malformed repo.
    s = target.strip()
    s = s.removesuffix(".git")

    return _parse_target_string(s, target)


@click.command()
@click.argument("target", required=False)
@click.option(
    "--concurrency",
    "-c",
    type=int,
    default=None,
    help="Number of repository tasks to run concurrently.",
)
@click.option(
    "--max-attempts",
    "-m",
    type=int,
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
    type=int,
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
    help="Gemini model identifier (defaults to gemini-4-hydrogen).",
)
def cli(
    target: str | None,
    concurrency: int | None,
    max_attempts: int | None,
    *,
    dry_run: bool,
    auto_merge: bool,
    verify_all: bool,
    standalone_fix: bool,
    fix_base: bool,
    review_wait: int | None,
    hint: str | None,
    no_sandbox: bool,
    model: str | None = None,
) -> None:
    """dependency-director: Autonomous dependency triage and patching agent.

    TARGET is a GitHub user/org (scan all repos) or owner/repo (scan one repo).
    If omitted, uses DEPDIRECTOR_OWNER from env.
    """
    print_banner()
    settings = _load_and_validate_settings(verify_all=verify_all, no_sandbox=no_sandbox)
    owner, repo = _resolve_target(target, settings.owner)

    concurrency_val = concurrency if concurrency is not None else settings.concurrency
    max_attempts_val = max_attempts if max_attempts is not None else settings.max_fix_attempts
    review_wait_val = review_wait if review_wait is not None else settings.review_wait

    try:
        run_kwargs: dict[str, Any] = {
            "dry_run": dry_run,
            "auto_merge": auto_merge,
            "verify_all": verify_all,
            "standalone_fix": standalone_fix,
            "fix_base": fix_base,
            "review_wait": review_wait_val,
            "hint": hint,
            "no_sandbox": settings.no_sandbox,
            "settings": settings,
            "_sandbox_validated": True,
        }
        if model is not None:
            run_kwargs["model"] = model

        asyncio.run(
            run_agent(
                owner,
                concurrency_val,
                max_attempts_val,
                repo,
                **run_kwargs,
            ),
        )
    except* KeyboardInterrupt:
        click.secho(
            "\n🛑 Execution interrupted by user. Shutting down...",
            fg="yellow",
            bold=True,
        )
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    cli()

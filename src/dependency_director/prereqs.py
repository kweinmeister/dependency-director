"""Lazy and eager prerequisite validation for model credentials and sandbox runtime."""

import asyncio
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

from dependency_director.config import Settings
from dependency_director.render import emit_line, err_console
from dependency_director.sandbox import is_ripgrep_available, is_srt_available, load_srt_settings


class PrereqError(NamedTuple):
    """Structured prerequisite failure separating one-line summary from full guidance."""

    summary: str
    detail: str = ""

    def format_for_terminal(self) -> str:
        """Format with a leading error marker and optional multi-line guidance."""
        return f"❌ {self.summary}\n{self.detail}" if self.detail else f"❌ {self.summary}"


def requires_eager_agent(*, verify_all: bool, hint: str | None) -> bool:
    """Return True when CLI flags bypass the deterministic fast path so the LLM agent will run."""
    return verify_all or bool(hint)


@dataclass
class AgentPrerequisitesState:
    """Run-scoped cache for lazy LLM credential and sandbox runtime checks."""

    validated: bool = False
    error: PrereqError | None = None
    reported: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def api_key_error(settings: Settings) -> PrereqError | None:
    """Return an actionable PrereqError if model credentials are missing, or None when valid."""
    auth = settings.resolve_model_auth()
    if auth.vertex:
        if bool(auth.project) != bool(auth.location):
            missing = "GOOGLE_CLOUD_LOCATION" if auth.project else "GOOGLE_CLOUD_PROJECT"
            present = "GOOGLE_CLOUD_PROJECT" if auth.project else "GOOGLE_CLOUD_LOCATION"
            return PrereqError(
                summary=f"Partial Vertex AI ADC configuration: {present} is set without {missing}.",
                detail=(
                    "   Set both GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION "
                    "(e.g. GOOGLE_CLOUD_LOCATION=global) for ADC, or unset both to use an API key."
                ),
            )
        if not auth.api_key and not (auth.project and auth.location):
            return PrereqError(
                summary=(
                    "Vertex AI / Gemini platform mode requires GOOGLE_CLOUD_PROJECT and "
                    "GOOGLE_CLOUD_LOCATION (e.g. GOOGLE_CLOUD_LOCATION=global with ADC), "
                    "or a GOOGLE_API_KEY / GEMINI_API_KEY."
                ),
            )
    elif not auth.api_key:
        return PrereqError(
            summary=(
                "GEMINI_API_KEY is required (or GOOGLE_API_KEY). Get one at https://aistudio.google.com/app/api-keys"
            ),
            detail=(
                "   Or set GOOGLE_GENAI_USE_ENTERPRISE=TRUE (or GOOGLE_GENAI_USE_VERTEXAI=TRUE) "
                "with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION to use ADC."
            ),
        )
    return None


def srt_runtime_error(
    *,
    no_sandbox: bool,
    is_srt_available_fn: Callable[[], bool] = is_srt_available,
    is_ripgrep_available_fn: Callable[[], bool] = is_ripgrep_available,
) -> PrereqError | None:
    """Return an actionable PrereqError if srt is required but unavailable, or None when ready."""
    if no_sandbox or is_srt_available_fn():
        return None
    srt_installed = shutil.which("srt") is not None
    if srt_installed:
        if sys.platform == "linux" and not is_ripgrep_available_fn():
            return PrereqError(
                summary="Error: sandbox-runtime (srt) is installed, but ripgrep (rg) is missing.",
                detail=(
                    "   srt requires ripgrep on Linux to enforce write restrictions.\n"
                    "   Please install ripgrep (e.g. sudo apt-get install ripgrep)."
                ),
            )
        return PrereqError(
            summary="Error: sandbox-runtime (srt) is installed but not functioning properly.",
            detail="   Ensure bubblewrap and socat are installed on Linux.",
        )
    return PrereqError(
        summary="Error: sandbox-runtime (srt) is not available.",
        detail=(
            "   Install it with: npm install -g @anthropic-ai/sandbox-runtime\n"
            "   Or pass --no-sandbox to run without sandboxing (run cautiously)."
        ),
    )


async def ensure_agent_prerequisites(
    settings: Settings,
    state: AgentPrerequisitesState,
    *,
    is_srt_available_fn: Callable[[], bool] = is_srt_available,
    is_ripgrep_available_fn: Callable[[], bool] = is_ripgrep_available,
) -> PrereqError | None:
    """Lazily verify LLM credentials and sandbox runtime once per run when the agent is needed."""
    async with state.lock:
        if not state.validated:
            error = api_key_error(settings)
            if error is None and not settings.no_sandbox:
                error = await asyncio.to_thread(
                    srt_runtime_error,
                    no_sandbox=settings.no_sandbox,
                    is_srt_available_fn=is_srt_available_fn,
                    is_ripgrep_available_fn=is_ripgrep_available_fn,
                )
            state.error = error
            state.validated = True
        if state.error is not None and not state.reported:
            state.reported = True
            emit_line(err_console, state.error.format_for_terminal(), style="error")
        return state.error


def check_sandbox_requirements(
    *,
    verify_all: bool,
    no_sandbox: bool,
    srt_settings: str = "",
    check_runtime: bool = True,
    is_srt_available_fn: Callable[[], bool] = is_srt_available,
    is_ripgrep_available_fn: Callable[[], bool] = is_ripgrep_available,
) -> None:
    """Validate sandbox flags, custom srt settings JSON, and optionally srt runtime availability."""
    if verify_all and no_sandbox:
        emit_line(
            err_console,
            "❌ Error: --verify-all is not allowed in --no-sandbox mode.\n"
            "   Local test verification requires OS-level sandboxing (sandbox-runtime) "
            "to safely execute untrusted package dependencies.",
            style="error",
        )
        sys.exit(1)

    if not no_sandbox and srt_settings:
        _, srt_err = load_srt_settings(srt_settings)
        if srt_err is not None:
            emit_line(err_console, f"❌ {srt_err}", style="error")
            sys.exit(1)

    if check_runtime and not no_sandbox:
        runtime_err = srt_runtime_error(
            no_sandbox=no_sandbox,
            is_srt_available_fn=is_srt_available_fn,
            is_ripgrep_available_fn=is_ripgrep_available_fn,
        )
        if runtime_err is not None:
            emit_line(err_console, runtime_err.format_for_terminal(), style="error")
            sys.exit(1)

    if no_sandbox:
        emit_line(
            err_console,
            "⚠️ Warning: Running in --no-sandbox mode. "
            "Restricted to GitHub-only API operations (no shell command execution).",
            style="warning",
        )

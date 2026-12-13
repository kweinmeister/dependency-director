"""Terminal text and tool-argument formatting helpers for dependency-director."""

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Self

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel

MAX_ARGS_DISPLAY_LEN = 80

# The glyphs the agent is told to open a per-PR status line with. A line
# starting with one is a log entry, not prose, and belongs on its own line.
STATUS_GLYPHS = ("✓", "⚠", "✗", "⏭", "→", "✅", "❌", "•")

# A tool refused by a safety policy comes back as an ordinary text chunk
# reading "Denied by policy 'name'." — usually with the harness's own restating
# of it in parentheses, which holds no nested parens of its own. Anchored at the
# start only: a sentence that merely quotes a denial stays prose, while a denial
# the model's next sentence ran into is still recognised.
POLICY_WORKSPACE_ONLY: Final[str] = "workspace_only"
_POLICY_DENIAL_RE = re.compile(r"Denied by policy '(?P<name>[^']+)'\.[ \t]*(\([^)]*\))?")
_WORKSPACE_DENIAL_RE = re.compile(
    r"Access to path (?:\"[^\"]+\"|\S+) is denied\.\s*"
    r"It is outside the allowed workspace directories:\s*\[[^\]]*\]\s*"
    r"(?:\([^)]*\))?"
)
_FILE_LINK_RE = re.compile(r"\[([^\]]+)\]\(file://[^)]+\)")


def _preserve_status_line_breaks(text: str) -> str:
    """End each status log line with a markdown hard break so it keeps its own line.

    Markdown reads a lone newline as a soft break, so the agent's per-PR
    outcomes ('⚠ #51 not fixed: ...') arrive as one run-on paragraph. Two
    trailing spaces make the break hard without touching prose, tables, or the
    contents of a fenced block, where trailing whitespace would be content.
    """
    lines = text.split("\n")
    in_fence = False
    for index, line in enumerate(lines[:-1]):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped.startswith(STATUS_GLYPHS) or line.endswith("  "):
            continue
        lines[index] = line + "  "
    return "\n".join(lines)


def _strip_ephemeral_file_links(text: str) -> str:
    """Replace ``[label](file://...)`` links with inline code outside code fences.

    The agent's workspace is a temporary directory that is deleted as soon as
    the run finishes, so any ``file://`` link in its summary is immediately
    broken and renders as raw URL clutter in terminal markdown.
    """
    lines = text.split("\n")
    in_fence = False
    for index, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or "](file://" not in line:
            continue
        lines[index] = _FILE_LINK_RE.sub(
            lambda m: m.group(1) if m.group(1).startswith("`") and m.group(1).endswith("`") else f"`{m.group(1)}`",
            line,
        )
    return "\n".join(lines)


def _split_policy_denial(text: str) -> tuple[str | None, str]:
    """Split a leading policy refusal off ``text``, returning it and the remainder.

    The refusal is a plain text chunk, so whatever the model says next joins it
    in the same flush whenever no tool call falls between them. Taking only the
    leading match keeps that trailing output instead of discarding it with the
    denial.
    """
    leading = text.lstrip()
    match = _POLICY_DENIAL_RE.match(leading)
    if match:
        return match.group("name"), leading[match.end() :]
    ws_match = _WORKSPACE_DENIAL_RE.match(leading)
    if ws_match:
        return POLICY_WORKSPACE_ONLY, leading[ws_match.end() :]
    return None, text


def _build_display_path_prefixes(
    workspace_tmp: str | None = None,
    skills_path: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Build (prefix, replacement) pairs to shorten verbose local paths in CLI logs."""
    prefixes: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(raw_path: str | Path, replacement: str) -> None:
        raw_str = str(raw_path).rstrip("/")
        if raw_str and raw_str not in seen:
            seen.add(raw_str)
            prefixes.append((raw_str, replacement))
        resolved_str = str(Path(raw_path).resolve()).rstrip("/")
        if resolved_str and resolved_str not in seen:
            seen.add(resolved_str)
            prefixes.append((resolved_str, replacement))

    if workspace_tmp:
        _add(workspace_tmp, "")
    if skills_path:
        _add(skills_path, "skills/")
    return prefixes


def _shorten_path_str(val: str, path_prefixes: Sequence[tuple[str, str]]) -> str:
    """Shorten a string starting with any configured workspace/skill directory prefix."""
    for prefix, replacement in path_prefixes:
        if val == prefix:
            return replacement.rstrip("/") or "."
        prefix_with_sep = prefix if prefix.endswith("/") else f"{prefix}/"
        if val.startswith(prefix_with_sep):
            remainder = val[len(prefix_with_sep) :]
            return replacement + remainder if remainder else (replacement.rstrip("/") or ".")
    return val


def _normalize_tool_arg(
    val: Any,
    path_prefixes: Sequence[tuple[str, str]] = (),
) -> Any:
    """Normalize tool argument values for display, converting whole-number floats to ints."""
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str) and path_prefixes:
        return _shorten_path_str(val, path_prefixes)
    if isinstance(val, list):
        return [_normalize_tool_arg(item, path_prefixes) for item in val]
    if isinstance(val, dict):
        return {k: _normalize_tool_arg(v, path_prefixes) for k, v in val.items()}
    return val


def _format_tool_args(
    args: dict[str, Any],
    max_len: int = MAX_ARGS_DISPLAY_LEN,
    *,
    path_prefixes: Sequence[tuple[str, str]] = (),
) -> str:
    """Format tool argument dict for console display, normalizing whole floats to ints."""
    args_str = ", ".join(f"{k}={_normalize_tool_arg(v, path_prefixes)!r}" for k, v in args.items())
    if len(args_str) > max_len:
        return args_str[: max_len - 3] + "..."
    return args_str


def _format_error(exc: Exception) -> str:
    """Format an exception with its class name so empty-message errors stay readable."""
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


class TokenUsage(NamedTuple):
    """Token accounting breakdown for one or more agent runs."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0

    def format(self) -> str:
        """Format token counts into the standard single-line breakdown."""
        return (
            f"Input: {self.input_tokens:,} (Cached: {self.cached_tokens:,})  |  "
            f"Output: {self.output_tokens:,} (Thinking: {self.thinking_tokens:,})  |  "
            f"Total: {self.total_tokens:,}"
        )

    @classmethod
    def sum(cls, usages: Iterable[Self]) -> Self:
        """Sum an iterable of TokenUsage records into a single rollup."""
        items = list(usages)
        return cls(
            input_tokens=sum(u.input_tokens for u in items),
            cached_tokens=sum(u.cached_tokens for u in items),
            output_tokens=sum(u.output_tokens for u in items),
            thinking_tokens=sum(u.thinking_tokens for u in items),
            total_tokens=sum(u.total_tokens for u in items),
        )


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


def _print_run_summary(console: Console, owner: str, results: list[RepoRunResult]) -> None:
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

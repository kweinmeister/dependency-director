"""Streaming text cleanup, policy-denial parsing, and status line rendering."""

import re
from typing import Final

from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from dependency_director.render.base import prefixed_line, strip_ansi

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


def preserve_status_line_breaks(text: str) -> str:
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


def strip_ephemeral_file_links(text: str) -> str:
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


def split_policy_denial(text: str) -> tuple[str | None, str]:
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


def build_policy_denial_line(policy_name: str, *, repo_label: str | None = None) -> Text:
    """Build a single-line Rich Text renderable for a policy refusal."""
    denial_line = prefixed_line(repo_label)
    denial_line.append("⏭ ")
    denial_line.append(f"blocked by policy '{strip_ansi(policy_name)}'", style="tool.args")
    return denial_line


def render_policy_denial(
    target_console: Console,
    policy_name: str,
    *,
    repo_label: str | None = None,
) -> None:
    """Print a single-line policy denial with ellipsis truncation."""
    target_console.print(
        build_policy_denial_line(policy_name, repo_label=repo_label),
        overflow="ellipsis",
        no_wrap=True,
    )


def render_cleaned_text(target_console: Console, cleaned: str, *, repo_label: str | None = None) -> None:
    """Render cleaned agent output, prefixing status lines when ``repo_label`` is set."""
    cleaned = strip_ansi(cleaned)
    if not repo_label:
        target_console.print(Markdown(cleaned))
        return
    md_lines: list[str] = []
    in_fence = False

    def _flush_md() -> None:
        if md_lines:
            block = "\n".join(md_lines)
            md_lines.clear()
            if block.strip():
                target_console.print(Markdown(block))

    for line in cleaned.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            md_lines.append(line)
            continue
        if not in_fence and stripped.startswith(STATUS_GLYPHS):
            _flush_md()
            status_line = Text()
            status_line.append(f"[{strip_ansi(repo_label)}] ", style="muted")
            status_line.append(stripped)
            target_console.print(status_line)
        else:
            md_lines.append(line)
    _flush_md()

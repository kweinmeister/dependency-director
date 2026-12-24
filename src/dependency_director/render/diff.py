"""Unified git diff styling and dry-run diff preview panel rendering."""

from collections.abc import Sequence
from typing import Final

from rich.console import Console, Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.text import Text

from dependency_director.render.base import strip_ansi
from dependency_director.schemas import BranchDiffPreview, DiffSection, WorkspaceDiffPreview

_DIFF_META_PREFIXES: Final[tuple[str, ...]] = (
    "+++ ",
    "--- ",
    "index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "Binary files ",
)
_MAX_COMMIT_SUBJECTS_DISPLAYED: Final[int] = 5
_MAX_UNTRACKED_FILES_DISPLAYED: Final[int] = 20


def format_unified_diff(patch: str, *, max_line_chars: int = 500) -> Text:
    """Style a unified git diff as a Rich ``Text`` object without Pygments theme quirks."""
    text = Text(overflow="fold")
    lines = strip_ansi(patch).splitlines()
    for idx, raw_line in enumerate(lines):
        line = f"{raw_line[:max_line_chars]} … [line truncated]" if len(raw_line) > max_line_chars else raw_line
        if line.startswith(("diff --git ", "diff --cc ")):
            style = "diff.header"
        elif line.startswith("@@"):
            style = "diff.hunk"
        elif line.startswith(_DIFF_META_PREFIXES):
            style = "diff.meta"
        elif line.startswith("+"):
            style = "diff.add"
        elif line.startswith("-"):
            style = "diff.del"
        else:
            style = ""
        text.append(line, style=style)
        if idx < len(lines) - 1:
            text.append("\n")
    return text


def _append_patch_section(parts: list[RenderableType], section: DiffSection) -> None:
    """Append stat, unified patch, lockfile omission note, and truncation footer."""
    if section.stat.strip():
        parts.append(Text(strip_ansi(section.stat), overflow="fold"))
    if section.patch:
        parts.append(format_unified_diff(section.patch))
    if section.omitted_lockfiles:
        names = ", ".join(strip_ansi(name) for name in section.omitted_lockfiles)
        note = (
            f"(only lockfile changes — shown in stat above: {names})"
            if not section.patch and not section.truncated
            else f"(lockfile patch omitted: {names})"
        )
        parts.append(Text(note, style="diff.note", overflow="fold"))
    if section.truncated:
        shown = len(section.patch.splitlines()) if section.patch else 0
        parts.append(
            Text(
                f"… (truncated: showing {shown} of {section.total_patch_lines} lines; "
                "all changed files listed in stat above)",
                style="diff.note",
                overflow="fold",
            ),
        )


def _append_capped_lines(
    parts: list[RenderableType],
    items: Sequence[str],
    *,
    max_items: int,
    prefix: str,
    style: str,
    header: str | None = None,
) -> None:
    """Append a capped bulleted/prefixed list of lines with an overflow count."""
    if not items:
        return
    block = Text(overflow="fold")
    if header is not None:
        block.append(f"{header}\n", style=style)
    shown = items[:max_items]
    for idx, item in enumerate(shown):
        if idx > 0:
            block.append("\n")
        block.append(f"{prefix}{strip_ansi(item)}", style=style)
    extra = len(items) - len(shown)
    if extra > 0:
        block.append(f"\n  … (+{extra} more)", style="diff.note")
    parts.append(block)


def _branch_header_text(branch: BranchDiffPreview) -> Text:
    """Build the styled header line for one branch inside a dry-run diff panel."""
    header = Text(overflow="fold")
    header.append(f"Branch {strip_ansi(branch.branch)}", style="bold")
    if branch.extra_branches:
        safe_extra = ", ".join(strip_ansi(name) for name in branch.extra_branches)
        header.append(f" (also: {safe_extra})", style="dim")
    if branch.pr_number is not None:
        title_suffix = f": {strip_ansi(branch.pr_title)}" if branch.pr_title else ""
        header.append(f" — PR #{branch.pr_number}{title_suffix}", style="bold")
    commit_count = len(branch.commit_subjects)
    if commit_count:
        noun = "commit" if commit_count == 1 else "commits"
        header.append(f" ({commit_count} {noun})", style="dim")
    if branch.has_merge_commits:
        header.append(" [includes merge]", style="yellow")
    return header


def build_diff_preview_panel(preview: WorkspaceDiffPreview) -> Panel:
    """Build an atomic, 80-col-safe panel showing simulated ``--dry-run`` diffs."""
    parts: list[RenderableType] = []

    for idx, branch in enumerate(preview.branches):
        if idx > 0:
            parts.append(Text(""))
        parts.append(_branch_header_text(branch))
        _append_capped_lines(
            parts,
            branch.commit_subjects,
            max_items=_MAX_COMMIT_SUBJECTS_DISPLAYED,
            prefix="  • ",
            style="dim",
        )
        _append_patch_section(parts, branch)

    if preview.uncommitted is not None:
        if parts:
            parts.append(Text(""))
        parts.append(Text("Uncommitted working tree changes", style="bold yellow", overflow="fold"))
        _append_patch_section(parts, preview.uncommitted)
        _append_capped_lines(
            parts,
            preview.uncommitted.untracked_files,
            max_items=_MAX_UNTRACKED_FILES_DISPLAYED,
            prefix="  ? ",
            style="diff.meta",
            header="Untracked files:",
        )

    return Panel(
        Group(*parts),
        title=f"Dry-Run Diff Preview — {escape_markup(strip_ansi(preview.repo))}",
        border_style="cyan",
        expand=True,
    )


def render_diff_preview(target_console: Console, preview: WorkspaceDiffPreview) -> None:
    """Print the dry-run diff preview panel atomically for concurrency safety."""
    target_console.print(build_diff_preview_panel(preview))

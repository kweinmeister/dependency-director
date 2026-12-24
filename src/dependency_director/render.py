"""Terminal text and tool-argument formatting helpers for dependency-director."""

import re
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Self, get_args

from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from dependency_director.argv import COMPOUND_OPERATORS, ENV_FLAGS_WITH_ARG
from dependency_director.schemas import (
    BranchDiffPreview,
    DiffSection,
    PlannedAction,
    PlanReport,
    RepoVisibility,
    WorkspaceDiffPreview,
)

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
            "diff.header": "bold cyan",
            "diff.meta": "dim",
            "diff.hunk": "cyan",
            "diff.add": "green",
            "diff.del": "red",
            "diff.note": "dim italic",
        },
    ),
    highlight=False,
)

MAX_ARGS_DISPLAY_LEN = 80
_MAX_ENV_VALUE_DISPLAY_LEN: Final[int] = 24
_SHELL_TOKEN_RE = re.compile(r"""(?:"[^"]*(?:"|$)|'[^']*(?:'|$)|[^\s"'])+""")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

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
PrOutcome = Literal["merged", "fixed", "rebased", "skipped"]
_PR_STATUS_RE = re.compile(r"^\s*(?P<glyph>[✓⚠✗⏭✅❌])\s+#(?P<pr>\d+)\b(?P<rest>.*)$")
_SKIPPED_KEYWORDS = ("not fixed", "skipped", "failed", "could not be fixed", "cannot be fixed")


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


def _shorten_embedded_paths(text: str, path_prefixes: Sequence[tuple[str, str]]) -> str:
    """Shorten configured directory prefixes wherever they appear in a command string."""
    if not path_prefixes:
        return text
    result = text
    for prefix, replacement in sorted(path_prefixes, key=lambda pair: len(pair[0]), reverse=True):
        base = prefix.rstrip("/")
        if not base:
            continue
        bare_replacement = replacement.rstrip("/") or "."
        pattern = re.compile(
            rf"(?<![/\w.-]){re.escape(base)}(?:(?P<sep>/)(?=[^\s:'\";|&)])|/?(?=$|[\s:'\";|&)]))",
        )

        def _replace(
            match: re.Match[str],
            repl: str = replacement,
            bare: str = bare_replacement,
        ) -> str:
            return repl if match.group("sep") else bare

        result = pattern.sub(_replace, result)
    return result


def _shorten_env_value(value: str) -> str:
    """Compact an oversized env assignment value while keeping its informative tail."""
    max_len = _MAX_ENV_VALUE_DISPLAY_LEN
    quote = ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        quote = value[0]
        inner = value[1:-1]
    else:
        inner = value
    if len(inner) <= max_len:
        return value
    if "/" in inner:
        parts = [p for p in inner.split("/") if p]
        if len(parts) >= 2:
            tail_two = f"…/{parts[-2]}/{parts[-1]}"
            if len(tail_two) <= max_len:
                return f"{quote}{tail_two}{quote}"
        if parts:
            tail_one = f"…/{parts[-1]}"
            if len(tail_one) <= max_len:
                return f"{quote}{tail_one}{quote}"
        return f"{quote}…{inner[-(max_len - 1) :]}{quote}"
    return f"{quote}{inner[: max_len - 1]}…{quote}"


def _compact_env_assignments(cmd: str) -> str:
    """Compact oversized leading env values per compound segment so the command stays visible."""
    in_env = False
    in_cmd = False
    skip_next = False
    out: list[str] = []
    last_end = 0

    for match in _SHELL_TOKEN_RE.finditer(cmd):
        token = match.group(0)
        if token in COMPOUND_OPERATORS:
            in_env = False
            in_cmd = False
            skip_next = False
            continue
        if in_cmd:
            continue
        if skip_next:
            skip_next = False
            continue
        if _ENV_KEY_RE.match(token):
            key, _, val = token.partition("=")
            shortened = _shorten_env_value(val)
            if shortened != val:
                out.append(cmd[last_end : match.start()])
                out.append(f"{key}={shortened}")
                last_end = match.end()
            continue
        if Path(token).name.lower() == "env":
            in_env = True
            continue
        if in_env and token == "--":
            in_cmd = True
            continue
        if in_env and token in ENV_FLAGS_WITH_ARG:
            skip_next = True
            continue
        if in_env and token.startswith("-"):
            continue
        in_cmd = True

    if last_end == 0:
        return cmd
    out.append(cmd[last_end:])
    return "".join(out)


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
    omit_keys: Collection[str] = (),
) -> str:
    """Format tool argument dict for console display, normalizing whole floats to ints."""
    args_str = ", ".join(
        f"{k}={_normalize_tool_arg(v, path_prefixes)!r}" for k, v in args.items() if k not in omit_keys
    )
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


class PrCounts(NamedTuple):
    """Per-PR outcome counts for one or more repository runs."""

    merged: int = 0
    fixed: int = 0
    rebased: int = 0
    skipped: int = 0

    @property
    def total(self) -> int:
        """Return total PR outcomes counted across all buckets."""
        return self.merged + self.fixed + self.rebased + self.skipped

    @classmethod
    def sum(cls, counts: Iterable[Self]) -> Self:
        """Sum an iterable of PrCounts records into a single rollup."""
        items = list(counts)
        return cls(
            merged=sum(c.merged for c in items),
            fixed=sum(c.fixed for c in items),
            rebased=sum(c.rebased for c in items),
            skipped=sum(c.skipped for c in items),
        )

    @classmethod
    def from_outcomes(cls, outcomes: dict[int, PrOutcome]) -> Self:
        """Count PR outcomes from a deduplicated {pr_number: outcome} mapping."""
        merged = fixed = rebased = skipped = 0
        for outcome in outcomes.values():
            if outcome == "merged":
                merged += 1
            elif outcome == "fixed":
                fixed += 1
            elif outcome == "rebased":
                rebased += 1
            else:
                skipped += 1
        return cls(merged=merged, fixed=fixed, rebased=rebased, skipped=skipped)


def extract_pr_outcome(line: str) -> tuple[int, PrOutcome] | None:
    """Parse a single per-PR status line into ``(pr_number, outcome)``, if recognized."""
    match = _PR_STATUS_RE.match(line)
    if not match:
        return None
    glyph = match.group("glyph")
    pr_number = int(match.group("pr"))
    rest_lower = match.group("rest").lower()

    if glyph in ("✓", "✅"):
        if any(tok in rest_lower for tok in ("fixed", "fix pushed", "conflict resolved", "pushed")):
            return pr_number, "fixed"
        if "not merged" in rest_lower:
            return pr_number, "skipped"
        if "merged" in rest_lower:
            return pr_number, "merged"
        return None
    if glyph == "⏭":
        return pr_number, "rebased" if "rebase" in rest_lower else "skipped"
    if glyph in ("⚠", "✗", "❌") and any(tok in rest_lower for tok in _SKIPPED_KEYWORDS):
        return pr_number, "skipped"
    return None


def parse_pr_outcomes(text: str) -> dict[int, PrOutcome]:
    """Extract per-PR outcomes from agent output outside fenced code blocks."""
    outcomes: dict[int, PrOutcome] = {}
    in_fence = False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        parsed = extract_pr_outcome(line)
        if parsed is not None:
            pr_number, outcome = parsed
            outcomes[pr_number] = outcome
    return outcomes


class RepoRunResult(NamedTuple):
    """Outcome and token accounting for a single repository run."""

    repo: str
    status: Literal["completed", "incomplete", "no_prs", "failed"]
    usage: TokenUsage = TokenUsage()
    error: str = ""
    pr_counts: PrCounts = PrCounts()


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


def build_token_usage_panel(repo: str, usage: TokenUsage) -> Panel:
    """Build a compact, 80-col-safe token usage panel for a single repository run."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column()
    grid.add_column()
    grid.add_row(
        f"Input: {usage.input_tokens:,} (Cached: {usage.cached_tokens:,})",
        "",
    )
    grid.add_row(
        f"Output: {usage.output_tokens:,} (Thinking: {usage.thinking_tokens:,})",
        f"Total: {usage.total_tokens:,}",
    )
    return Panel(
        grid,
        title=f"Token Usage — {escape_markup(repo)}",
        style="dim cyan",
    )


def build_run_summary_panel(
    owner: str,
    *,
    scanned: int,
    completed: int,
    incomplete: Sequence[str],
    skipped: int,
    failed: Sequence[str],
    total_usage: TokenUsage,
    pr_counts: PrCounts | None = None,
    visibility: RepoVisibility = "all",
    dry_run: bool = False,
) -> Panel:
    """Build an 80-col-safe rollup summary panel for a multi-repo scan."""
    counts = [f"{scanned} scanned", f"{completed} completed"]
    if incomplete:
        counts.append(f"{len(incomplete)} incomplete")
    counts.extend([f"{skipped} skipped", f"{len(failed)} failed"])

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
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
    grid.add_row(
        "Tokens",
        (
            f"Input: {total_usage.input_tokens:,} (Cached: {total_usage.cached_tokens:,})\n"
            f"Output: {total_usage.output_tokens:,} (Thinking: {total_usage.thinking_tokens:,})\n"
            f"Total: {total_usage.total_tokens:,}"
        ),
    )
    if incomplete:
        grid.add_row("Incomplete", ", ".join(escape_markup(r) for r in incomplete))
    if failed:
        grid.add_row("Failed", ", ".join(escape_markup(r) for r in failed))

    scope_parts: list[str] = []
    if visibility != "all":
        scope_parts.append(visibility)
    if dry_run:
        scope_parts.append("dry-run")
    scope_suffix = f" ({' · '.join(scope_parts)})" if scope_parts else ""

    return Panel(
        grid,
        title=f"Run Summary — {escape_markup(owner)}{scope_suffix}",
        style="bold cyan" if not (failed or incomplete) else "bold yellow",
    )


def _print_run_summary(
    target_console: Console,
    owner: str,
    results: list[RepoRunResult],
    *,
    visibility: RepoVisibility = "all",
    dry_run: bool = False,
) -> None:
    """Print a rollup summary panel after a multi-repo scan completes."""
    completed = sum(1 for r in results if r.status == "completed")
    incomplete = [r.repo for r in results if r.status == "incomplete"]
    skipped = sum(1 for r in results if r.status == "no_prs")
    failed = [r.repo for r in results if r.status == "failed"]

    target_console.print(
        build_run_summary_panel(
            owner,
            scanned=len(results),
            completed=completed,
            incomplete=incomplete,
            skipped=skipped,
            failed=failed,
            total_usage=TokenUsage.sum(r.usage for r in results),
            pr_counts=PrCounts.sum(r.pr_counts for r in results),
            visibility=visibility,
            dry_run=dry_run,
        ),
    )


_PLANNED_ACTION_ORDER: tuple[PlannedAction, ...] = get_args(PlannedAction)


def build_plan_summary_panel(report: PlanReport) -> Panel:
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

    if failed:
        grid.add_row("Failed", ", ".join(escape_markup(r) for r in failed))

    scope_suffix = f" ({report.visibility})" if report.visibility != "all" else ""
    return Panel(
        grid,
        title=f"Plan Summary — {escape_markup(report.target)}{scope_suffix}",
        style="bold cyan" if not failed else "bold yellow",
    )


def render_plan_summary(target_console: Console, report: PlanReport) -> None:
    """Print the rollup summary panel for a read-only ``--plan`` scan."""
    target_console.print(build_plan_summary_panel(report))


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
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])|\x9b[0-?]*[ -/]*[@-~]"
)


def _strip_ansi(text: str) -> str:
    """Strip ANSI/OSC/C1 terminal control sequences from untrusted diff text."""
    return _ANSI_ESCAPE_RE.sub("", text)


def format_unified_diff(patch: str, *, max_line_chars: int = 500) -> Text:
    """Style a unified git diff as a Rich ``Text`` object without Pygments theme quirks."""
    text = Text(overflow="fold")
    lines = _strip_ansi(patch).splitlines()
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
        parts.append(Text(_strip_ansi(section.stat), overflow="fold"))
    if section.patch:
        parts.append(format_unified_diff(section.patch))
    if section.omitted_lockfiles:
        names = ", ".join(_strip_ansi(name) for name in section.omitted_lockfiles)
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
        block.append(f"{prefix}{_strip_ansi(item)}", style=style)
    extra = len(items) - len(shown)
    if extra > 0:
        block.append(f"\n  … (+{extra} more)", style="diff.note")
    parts.append(block)


def _branch_header_text(branch: BranchDiffPreview) -> Text:
    """Build the styled header line for one branch inside a dry-run diff panel."""
    header = Text(overflow="fold")
    header.append(f"Branch {_strip_ansi(branch.branch)}", style="bold")
    if branch.extra_branches:
        safe_extra = ", ".join(_strip_ansi(name) for name in branch.extra_branches)
        header.append(f" (also: {safe_extra})", style="dim")
    if branch.pr_number is not None:
        title_suffix = f": {_strip_ansi(branch.pr_title)}" if branch.pr_title else ""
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
        title=f"Dry-Run Diff Preview — {escape_markup(_strip_ansi(preview.repo))}",
        border_style="cyan",
        expand=True,
    )


def render_diff_preview(target_console: Console, preview: WorkspaceDiffPreview) -> None:
    """Print the dry-run diff preview panel atomically for concurrency safety."""
    target_console.print(build_diff_preview_panel(preview))


_BANNER_ART = r"""
    ____                            __                      ____  _                __
   / __ \___  ____  ___  ____  ____/ /__  ____  _______  __/ __ \(_)_______  _____/ /_____  _____
  / / / / _ \/ __ \/ _ \/ __ \/ __  / _ \/ __ \/ ___/ / / / / / / / ___/ _ \/ ___/ __/ __ \/ ___/
 / /_/ /  __/ /_/ /  __/ / / / /_/ /  __/ / / / /__/ /_/ / /_/ / / /  /  __/ /__/ /_/ /_/ / /
/_____/\___/ .___/\___/_/ /_/\__,_/\___/_/ /_/\___/\__, /_____/_/_/   \___/\___/\__/\____/_/
          /_/                                     /____/
"""
_BANNER_MIN_WIDTH: Final[int] = max(len(line) for line in _BANNER_ART.splitlines())


def render_banner(target_console: Console) -> None:
    """Render the responsive startup banner onto ``target_console``."""
    if target_console.width >= _BANNER_MIN_WIDTH:
        target_console.print(_BANNER_ART, style="banner", highlight=False)
        target_console.print("Autonomous Dependency Triage Agent", style="status")
    else:
        target_console.print(
            "[banner]dependency-director[/banner] — [status]Autonomous Dependency Triage Agent[/status]",
        )
    target_console.rule(style="dim")


_RULE_LEFT_PADDING: Final[int] = 2


def render_repo_header(
    target_console: Console,
    repo: str,
    model: str,
    mode_str: str,
    *,
    progress_prefix: str | None = None,
) -> None:
    """Render the opening rule header for an active repository run."""
    prefix = f"{progress_prefix} " if progress_prefix else ""
    title_text = Text(f"{prefix}{repo}", style="bold cyan")
    meta_text = Text(f"({model} · {mode_str})", style="dim")
    single_line_width = cell_len(title_text.plain) + 2 + cell_len(meta_text.plain) + _RULE_LEFT_PADDING
    if single_line_width <= target_console.width:
        target_console.print(Rule(Text.assemble(title_text, "  ", meta_text), align="left", style="dim cyan"))
        return
    target_console.print(Group(Rule(title_text, align="left", style="dim cyan"), Text.assemble("  ", meta_text)))


def _prefixed_line(repo_label: str | None = None) -> Text:
    """Create a single-line Rich Text with indent and optional ``[repo_label]`` prefix."""
    line = Text("  ", overflow="ellipsis", no_wrap=True)
    if repo_label:
        line.append(f"[{repo_label}] ", style="dim")
    return line


def build_tool_call_line(name: str, args_str: str, *, repo_label: str | None = None) -> Text:
    """Build a single-line Rich Text renderable for a generic tool invocation."""
    tool_line = _prefixed_line(repo_label)
    tool_line.append("🔧 ")
    tool_line.append(name, style="tool.name")
    tool_line.append("(")
    tool_line.append(args_str, style="tool.args")
    tool_line.append(")")
    return tool_line


def format_tool_call(
    name: str,
    args: dict[str, Any],
    *,
    path_prefixes: Sequence[tuple[str, str]] = (),
    omit_keys: Collection[str] = (),
    repo_label: str | None = None,
) -> Text:
    """Build a compact single-line Rich Text renderable for a tool invocation."""
    if name == "run_command_sandboxed":
        cmd = args.get("command_line")
        if isinstance(cmd, str) and cmd.strip():
            single_line_cmd = " ".join(part.strip() for part in cmd.splitlines() if part.strip())
            if path_prefixes:
                single_line_cmd = _shorten_embedded_paths(single_line_cmd, path_prefixes)
            single_line_cmd = _compact_env_assignments(single_line_cmd)
            tool_line = _prefixed_line(repo_label)
            tool_line.append("$", style="tool.name")
            tool_line.append(" ")
            tool_line.append(single_line_cmd, style="tool.args")
            return tool_line

    if name == "view_file":
        file_path = args.get("file_path")
        if isinstance(file_path, str) and file_path.strip():
            short_path = _shorten_path_str(file_path, path_prefixes) if path_prefixes else file_path
            tool_line = _prefixed_line(repo_label)
            tool_line.append("📄 ")
            tool_line.append(short_path, style="tool.args")
            return tool_line

    args_str = _format_tool_args(args, path_prefixes=path_prefixes, omit_keys=omit_keys)
    return build_tool_call_line(name, args_str, repo_label=repo_label)


def render_tool_call(
    target_console: Console,
    name: str,
    args: dict[str, Any],
    *,
    path_prefixes: Sequence[tuple[str, str]] = (),
    omit_keys: Collection[str] = (),
    repo_label: str | None = None,
) -> None:
    """Print a single-line tool call with ellipsis truncation."""
    target_console.print(
        format_tool_call(
            name,
            args,
            path_prefixes=path_prefixes,
            omit_keys=omit_keys,
            repo_label=repo_label,
        ),
        overflow="ellipsis",
        no_wrap=True,
    )


def build_policy_denial_line(policy_name: str, *, repo_label: str | None = None) -> Text:
    """Build a single-line Rich Text renderable for a policy refusal."""
    denial_line = _prefixed_line(repo_label)
    denial_line.append("⏭ ")
    denial_line.append(f"blocked by policy '{policy_name}'", style="tool.args")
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
            status_line.append(f"[{repo_label}] ", style="dim")
            status_line.append(stripped)
            target_console.print(status_line)
        else:
            md_lines.append(line)
    _flush_md()

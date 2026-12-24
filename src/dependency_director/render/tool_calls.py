"""Tool-call display formatting, path shortening, and env-value compaction."""

import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, Final

from rich.console import Console
from rich.text import Text

from dependency_director.argv import COMPOUND_OPERATORS, ENV_FLAGS_WITH_ARG
from dependency_director.render.base import prefixed_line, strip_ansi

MAX_ARGS_DISPLAY_LEN = 80
_MAX_ENV_VALUE_DISPLAY_LEN: Final[int] = 24
_SHELL_TOKEN_RE = re.compile(r"""(?:"(?:\\.|[^"\\])*(?:"|$)|'[^']*(?:'|$)|[^\s"'])+""")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def build_display_path_prefixes(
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
    min_quoted_len = 2
    min_tail_parts = 2
    quote = ""
    if len(value) >= min_quoted_len and value[0] == value[-1] and value[0] in ("'", '"'):
        quote = value[0]
        inner = value[1:-1]
    else:
        inner = value
    if len(inner) <= max_len:
        return value
    if "/" in inner:
        parts = [p for p in inner.split("/") if p]
        if len(parts) >= min_tail_parts:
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
        part = match.group(0)
        if part in COMPOUND_OPERATORS:
            in_env = False
            in_cmd = False
            skip_next = False
            continue
        if in_cmd:
            continue
        if skip_next:
            skip_next = False
            continue
        if _ENV_KEY_RE.match(part):
            key, _, val = part.partition("=")
            shortened = _shorten_env_value(val)
            if shortened != val:
                out.append(cmd[last_end : match.start()])
                out.append(f"{key}={shortened}")
                last_end = match.end()
            continue
        if Path(part).name.lower() == "env":
            in_env = True
            continue
        if in_env and part == "--":
            in_cmd = True
            continue
        if in_env and part in ENV_FLAGS_WITH_ARG:
            skip_next = True
            continue
        if in_env and part.startswith("-"):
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


def format_tool_args(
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


def build_tool_call_line(name: str, args_str: str, *, repo_label: str | None = None) -> Text:
    """Build a single-line Rich Text renderable for a generic tool invocation."""
    tool_line = prefixed_line(repo_label)
    tool_line.append("🔧 ")
    tool_line.append(strip_ansi(name), style="tool.name")
    tool_line.append("(")
    tool_line.append(strip_ansi(args_str), style="tool.args")
    tool_line.append(")")
    return tool_line


def _split_compound_command(cmd: str) -> list[tuple[str | None, str]]:
    """Split a shell command string into ``(operator, segment)`` pairs on unquoted ``&&``/``||``."""
    segments: list[tuple[str | None, str]] = []
    current_op: str | None = None
    segment_start = 0

    for match in _SHELL_TOKEN_RE.finditer(cmd):
        token = match.group(0)
        if token in COMPOUND_OPERATORS:
            part = cmd[segment_start : match.start()].strip()
            if part:
                segments.append((current_op, part))
            current_op = token
            segment_start = match.end()

    tail = cmd[segment_start:].strip()
    if tail:
        segments.append((current_op, tail))
    return segments


def _prepare_command_display(cmd: str, path_prefixes: Sequence[tuple[str, str]]) -> str:
    """Normalize whitespace, shorten embedded workspace/skill paths, and compact env values."""
    single_line_cmd = " ".join(part.strip() for part in strip_ansi(cmd).splitlines() if part.strip())
    if path_prefixes:
        single_line_cmd = _shorten_embedded_paths(single_line_cmd, path_prefixes)
    return _compact_env_assignments(single_line_cmd)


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
        if isinstance(cmd, str):
            single_line_cmd = _prepare_command_display(cmd, path_prefixes)
            if single_line_cmd:
                tool_line = prefixed_line(repo_label)
                tool_line.append("$", style="tool.name")
                tool_line.append(" ")
                tool_line.append(single_line_cmd, style="tool.args")
                return tool_line

    if name == "view_file":
        file_path = args.get("file_path")
        if isinstance(file_path, str):
            clean_path = strip_ansi(file_path)
            if clean_path.strip():
                short_path = _shorten_path_str(clean_path, path_prefixes) if path_prefixes else clean_path
                tool_line = prefixed_line(repo_label)
                tool_line.append("📄 ")
                tool_line.append(short_path, style="tool.args")
                return tool_line

    args_str = format_tool_args(args, path_prefixes=path_prefixes, omit_keys=omit_keys)
    return build_tool_call_line(name, args_str, repo_label=repo_label)


def format_tool_call_lines(
    name: str,
    args: dict[str, Any],
    *,
    path_prefixes: Sequence[tuple[str, str]] = (),
    omit_keys: Collection[str] = (),
    repo_label: str | None = None,
) -> list[Text]:
    """Build one or more Rich Text lines for a tool invocation.

    Compound ``run_command_sandboxed`` commands joined by ``&&``/``||`` are split
    across indented continuation lines so trailing steps like ``git push`` are
    not hidden by single-line terminal truncation.
    """
    if name == "run_command_sandboxed":
        cmd = args.get("command_line")
        if isinstance(cmd, str):
            single_line_cmd = _prepare_command_display(cmd, path_prefixes)
            if single_line_cmd:
                segments = _split_compound_command(single_line_cmd)
                if len(segments) > 1:
                    lines: list[Text] = []
                    for op, segment in segments:
                        line = prefixed_line(repo_label)
                        if op is None:
                            line.append("$", style="tool.name")
                            line.append(" ")
                        else:
                            line.append("  ")
                            line.append(op, style="tool.name")
                            line.append(" ")
                        line.append(segment, style="tool.args")
                        lines.append(line)
                    return lines
    return [
        format_tool_call(
            name,
            args,
            path_prefixes=path_prefixes,
            omit_keys=omit_keys,
            repo_label=repo_label,
        ),
    ]


def render_tool_call(
    target_console: Console,
    name: str,
    args: dict[str, Any],
    *,
    path_prefixes: Sequence[tuple[str, str]] = (),
    omit_keys: Collection[str] = (),
    repo_label: str | None = None,
) -> None:
    """Print tool call line(s) with per-line ellipsis truncation."""
    for line in format_tool_call_lines(
        name,
        args,
        path_prefixes=path_prefixes,
        omit_keys=omit_keys,
        repo_label=repo_label,
    ):
        target_console.print(
            line,
            overflow="ellipsis",
            no_wrap=True,
        )

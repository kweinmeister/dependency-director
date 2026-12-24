"""Shared Rich consoles, theme, banner, headers, and low-level text primitives."""

import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final
from urllib.parse import urlsplit

from rich.cells import cell_len
from rich.console import Console, Group
from rich.live import Live
from rich.rule import Rule
from rich.spinner import Spinner
from rich.style import Style
from rich.text import Text
from rich.theme import Theme

THEME = Theme(
    {
        "thinking": "dim",
        "tool.name": "bold yellow",
        "tool.args": "dim",
        "tool.fail": "bold red",
        "banner": "bold cyan",
        "status": "cyan",
        "error": "bold red",
        "warning": "bold yellow",
        "warning.detail": "yellow",
        "success": "bold green",
        "info": "cyan",
        "accent": "bold magenta",
        "muted": "dim",
        "border.muted": "dim cyan",
        "diff.header": "bold cyan",
        "diff.meta": "dim",
        "diff.hunk": "cyan",
        "diff.add": "green",
        "diff.del": "red",
        "diff.note": "dim italic",
    },
)

console = Console(theme=THEME, highlight=False, emoji=False)
err_console = Console(stderr=True, theme=THEME, highlight=False, emoji=False)

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])|\x9b[0-?]*[ -/]*[@-~]"
)


def strip_ansi(text: str) -> str:
    """Strip ANSI/OSC/C1 terminal control sequences from untrusted text."""
    return _ANSI_ESCAPE_RE.sub("", text)


_ASCII_URL_MIN: Final[int] = 0x21
_ASCII_URL_MAX: Final[int] = 0x7E


def safe_https_url(url: str) -> str:
    """Return a sanitized ``https://`` URL safe for OSC-8 terminal links, or ``''``."""
    cleaned = url.strip()
    if not cleaned or any(not (_ASCII_URL_MIN <= ord(ch) <= _ASCII_URL_MAX) for ch in cleaned):
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme != "https" or not parsed.netloc:
        return ""
    return cleaned


def append_safe_link(text: Text, label: str, url: str) -> None:
    """Append ``label`` to ``text``, applying ``Style(link=...)`` when ``url`` is a safe HTTPS URL."""
    safe_label = strip_ansi(label)
    safe_url = safe_https_url(url)
    if safe_url:
        text.append(safe_label, style=Style(link=safe_url))
    else:
        text.append(safe_label)


def emit_pr_line(
    target_console: Console,
    prefix: str,
    pr_number: int,
    suffix: str,
    *,
    html_url: str = "",
) -> None:
    """Emit a PR status line with an optional clickable OSC-8 link on ``#<n>``."""
    if not safe_https_url(html_url):
        emit_line(target_console, f"{prefix}#{pr_number}{suffix}")
        return
    line = Text(strip_ansi(prefix))
    append_safe_link(line, f"#{pr_number}", html_url)
    line.append(strip_ansi(suffix))
    target_console.print(line, markup=False, emoji=False, highlight=False, soft_wrap=True)


def emit_line(target_console: Console, message: str, *, style: str | None = None) -> None:
    """Print untrusted or dynamic text literally without markup, emoji, highlight, or hard wrapping.

    Custom ``target_console`` instances passing semantic styles should be created with ``theme=THEME``.
    """
    target_console.print(
        strip_ansi(message),
        style=style,
        markup=False,
        emoji=False,
        highlight=False,
        soft_wrap=True,
    )


def render_no_open_prs(target_console: Console, repo: str) -> None:
    """Print the standard empty-PR-list block for a single repository run or plan."""
    emit_line(target_console, "Open Pull Requests (Initial List)\n")
    emit_line(target_console, f" • No open dependency update PRs were found for {repo}.\n")


def format_error(exc: Exception) -> str:
    """Format an exception with its class name so empty-message errors stay readable."""
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


@contextmanager
def status_spinner(message: str, *, fallback_console: Console | None = None) -> Generator[None]:
    """Show a transient TTY-only spinner on ``err_console`` for sequential setup calls.

    When either ``err_console`` or ``fallback_console`` is not a terminal, emits the
    message once to ``fallback_console`` instead of rendering a spinner, avoiding
    duplicate status lines on interactive TTYs while preserving non-TTY log output.
    """
    if fallback_console is not None and fallback_console.quiet:
        yield
        return
    if err_console.is_terminal and (fallback_console is None or fallback_console.is_terminal):
        with Live(
            Spinner("dots", text=Text(strip_ansi(message), style="status")),
            console=err_console,
            transient=True,
            redirect_stdout=False,
            redirect_stderr=False,
        ):
            yield
        return
    if fallback_console is not None:
        emit_line(fallback_console, f"🔍 {message}", style="info")
    yield


def prefixed_line(repo_label: str | None = None) -> Text:
    """Create a single-line Rich Text with indent and optional ``[repo_label]`` prefix."""
    line = Text("  ", overflow="ellipsis", no_wrap=True)
    if repo_label:
        line.append(f"[{strip_ansi(repo_label)}] ", style="muted")
    return line


_BANNER_ART = r"""
    ____                            __                      ____  _                __
   / __ \___  ____  ___  ____  ____/ /__  ____  _______  __/ __ \(_)_______  _____/ /_____  _____
  / / / / _ \/ __ \/ _ \/ __ \/ __  / _ \/ __ \/ ___/ / / / / / / / ___/ _ \/ ___/ __/ __ \/ ___/
 / /_/ /  __/ /_/ /  __/ / / / /_/ /  __/ / / / /__/ /_/ / /_/ / / /  /  __/ /__/ /_/ /_/ / /
/_____/\___/ .___/\___/_/ /_/\__,_/\___/_/ /_/\___/\__, /_____/_/_/   \___/\___/\__/\____/_/
          /_/                                     /____/
"""
BANNER_MIN_WIDTH: Final[int] = max(len(line) for line in _BANNER_ART.splitlines())


def render_banner(target_console: Console) -> None:
    """Render the responsive startup banner onto ``target_console``."""
    if target_console.width >= BANNER_MIN_WIDTH:
        target_console.print(_BANNER_ART, style="banner", highlight=False)
        target_console.print("Autonomous Dependency Triage Agent", style="status")
    else:
        target_console.print(
            Text.assemble(
                ("dependency-director", "banner"),
                " — ",
                ("Autonomous Dependency Triage Agent", "status"),
            ),
        )
    target_console.rule(style="muted")


_RULE_RIGHT_PADDING: Final[int] = 2


def render_repo_header(
    target_console: Console,
    repo: str,
    model: str,
    mode_str: str,
    *,
    progress_prefix: str | None = None,
) -> None:
    """Render the opening rule header for an active repository run."""
    prefix = f"{strip_ansi(progress_prefix)} " if progress_prefix else ""
    title_text = Text(f"{prefix}{strip_ansi(repo)}", style="banner")
    meta_text = Text(f"({strip_ansi(model)} · {strip_ansi(mode_str)})", style="muted")
    single_line_width = cell_len(title_text.plain) + 2 + cell_len(meta_text.plain) + _RULE_RIGHT_PADDING
    if single_line_width <= target_console.width:
        target_console.print(Rule(Text.assemble(title_text, "  ", meta_text), align="left", style="border.muted"))
        return
    target_console.print(Group(Rule(title_text, align="left", style="border.muted"), Text.assemble("  ", meta_text)))

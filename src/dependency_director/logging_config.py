"""Runtime logging configuration and repository correlation context."""

import contextvars
import logging
from typing import Final

from rich.highlighter import NullHighlighter
from rich.logging import RichHandler

from dependency_director.render.base import err_console, strip_ansi

# Repository currently executing in this asyncio task context. Each repo runs
# in its own task, copying the context so concurrent runs never collide.
current_repo: contextvars.ContextVar[str] = contextvars.ContextVar("current_repo", default="")

_DD_HANDLER_ATTR: Final[str] = "_dd_handler"


class _RepoContextFormatter(logging.Formatter):
    """Strip ANSI/OSC escapes and prefix ``[repo]`` without mutating ``record.msg``."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = strip_ansi(super().format(record))
        repo = current_repo.get()
        return f"[{repo}] {formatted}" if repo else formatted


def configure_logging(level: int = logging.WARNING) -> None:
    """Idempotently attach a stderr RichHandler with repo context correlation."""
    root_logger = logging.getLogger()
    handler = next((h for h in root_logger.handlers if getattr(h, _DD_HANDLER_ATTR, False)), None)
    if handler is None:
        handler = RichHandler(
            console=err_console,
            show_path=False,
            markup=False,
            rich_tracebacks=False,
            highlighter=NullHighlighter(),
            keywords=[],
            log_time_format="[%X]",
        )
        handler.setFormatter(_RepoContextFormatter("%(message)s"))
        setattr(handler, _DD_HANDLER_ATTR, True)
        root_logger.addHandler(handler)
    # Filter stderr output on the handler rather than raising root_logger above
    # WARNING, so SDK warning records still reach _SdkIssueCollector even under
    # --log-level error while third-party INFO/DEBUG noise stays suppressed.
    handler.setLevel(level)
    root_logger.setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(max(level, logging.WARNING))
    logging.getLogger("httpcore").setLevel(max(level, logging.WARNING))
    logging.getLogger("dependency_director").setLevel(level)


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
        emitting_repo = current_repo.get()
        # A record from a thread or callback that never inherited the context
        # reaches every collector. Duplicating a warning is better than
        # dropping one, which is the failure this handler exists to prevent.
        if emitting_repo and emitting_repo != self.repo:
            return
        self.messages.append(record.getMessage())

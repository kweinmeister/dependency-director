"""Runtime logging configuration and repository correlation context."""

import contextvars
import logging
from typing import Final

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
    if not any(getattr(handler, _DD_HANDLER_ATTR, False) for handler in root_logger.handlers):
        from rich.logging import RichHandler

        handler = RichHandler(
            console=err_console,
            show_path=False,
            markup=False,
            rich_tracebacks=False,
        )
        handler.setFormatter(_RepoContextFormatter("%(message)s"))
        setattr(handler, _DD_HANDLER_ATTR, True)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)
    logging.getLogger("httpx").setLevel(max(level, logging.WARNING))
    logging.getLogger("dependency_director").setLevel(level)

"""Pytest fixtures and configuration for dependency-director tests."""

import asyncio
import inspect
import logging
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx as httpx_mod
import pytest

from dependency_director.config import DEFAULT_BOTS, BotConfig, Settings
from dependency_director.github_client import GitHubClient
from dependency_director.schemas import PullRequest
from dependency_director.tools import ToolFn, _make_write_tools


def make_settings(**overrides: Any) -> Settings:
    """Build a real validated Settings instance with safe test defaults without reading env or .env."""
    unknown = set(overrides) - set(Settings.model_fields)
    if unknown:
        msg = f"Unknown Settings field(s): {', '.join(sorted(unknown))}"
        raise TypeError(msg)
    defaults: dict[str, Any] = {
        name: field.get_default(call_default_factory=True) for name, field in Settings.model_fields.items()
    }
    defaults["gemini_api_key"] = "placeholder"
    defaults["github_token"] = "placeholder"
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def mock_client() -> MagicMock:
    """Shared MagicMock for GitHubClient."""
    return MagicMock(spec=GitHubClient)


@pytest.fixture
def wait_tool(mock_client: MagicMock) -> Callable[..., ToolFn]:
    """Create a factory fixture for wait_for_reviews with configurable review_wait.

    Usage::

        async def test_something(wait_tool):
            wait = wait_tool()           # default review_wait=1
            wait = wait_tool(review_wait=5)
            wait = wait_tool(bots=[...], dry_run=True)
    """

    def _make(
        *,
        review_wait: int = 1,
        bots: Sequence[BotConfig] = DEFAULT_BOTS,
        dry_run: bool = False,
    ) -> ToolFn:
        return _make_write_tools(
            client=mock_client,
            bots=bots,
            dry_run=dry_run,
            review_wait=review_wait,
        ).wait_for_reviews

    return _make


def make_client_with_responses(
    responses: Sequence[httpx_mod.Response | Exception],
    token: str | None = None,
) -> tuple[GitHubClient, MagicMock]:
    """Create a GitHubClient whose transport replays the given responses or exceptions in order.

    The final item repeats once the script is exhausted, so a test only has
    to spell out the turns it cares about. The transport mock is returned
    alongside the client so callers can assert how many requests were made.
    """
    c = GitHubClient(token=token or "placeholder")
    queued = list(responses)

    async def handle(request: httpx_mod.Request) -> httpx_mod.Response:
        item = queued.pop(0) if len(queued) > 1 else queued[0]
        if isinstance(item, Exception):
            raise item
        item.request = request
        return item

    mock_transport = MagicMock()
    mock_transport.aclose = AsyncMock()
    mock_transport.handle_async_request = AsyncMock(side_effect=handle)
    c.client._mounts.clear()
    c.client._transport = mock_transport
    return c, mock_transport


def make_client_with_status(status_code: int, url: str, token: str | None = None) -> GitHubClient:
    """Create a GitHubClient whose transport always returns the given HTTP status.

    Useful for testing the event-hook error-classification logic without
    making real network calls.
    """
    client, _ = make_client_with_responses(
        [httpx_mod.Response(status_code=status_code, request=httpx_mod.Request("GET", url))],
        token,
    )
    return client


async def _mock_chunks_async_generator() -> AsyncGenerator[None]:
    return
    yield


@pytest.fixture
def mock_agent_class() -> Generator[MagicMock]:
    """Shared fixture that patches main Agent and sets up generic mocks/defaults."""
    with patch("dependency_director.main.Agent") as mock_cls:
        mock_agent_instance = mock_cls.return_value
        mock_agent_instance.__aenter__.return_value = mock_agent_instance

        # Default mock response with empty chunks and Done text
        mock_response = MagicMock()
        mock_response.chunks = _mock_chunks_async_generator()
        mock_response.text = AsyncMock(return_value="Done.")
        mock_agent_instance.chat = AsyncMock(return_value=mock_response)

        # Default mock usage metrics
        mock_usage = MagicMock()
        mock_usage.prompt_token_count = 0
        mock_usage.cached_content_token_count = 0
        mock_usage.candidates_token_count = 0
        mock_usage.thoughts_token_count = 0
        mock_usage.total_token_count = 0
        mock_agent_instance.conversation.total_usage = mock_usage

        yield mock_cls


@pytest.fixture(autouse=True)
def reset_rich_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Rich console output uncolored and width-stable across terminal environments."""
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TTY_COMPATIBLE", raising=False)
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.setattr("dependency_director.render.base.console._color_system", None)
    monkeypatch.setattr("dependency_director.render.base.console._width", 120)
    monkeypatch.setattr("dependency_director.render.base.err_console._color_system", None)
    monkeypatch.setattr("dependency_director.render.base.err_console._width", 120)


@pytest.fixture(autouse=True)
def reset_logging() -> Generator[None]:
    """Isolate root, dependency_director, httpx, and httpcore logger state across tests."""
    root_logger = logging.getLogger()
    dd_logger = logging.getLogger("dependency_director")
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    saved_root_level = root_logger.level
    saved_dd_level = dd_logger.level
    saved_httpx_level = httpx_logger.level
    saved_httpcore_level = httpcore_logger.level
    for handler in list(root_logger.handlers):
        if getattr(handler, "_dd_handler", False):
            root_logger.removeHandler(handler)
    try:
        yield
    finally:
        for handler in list(root_logger.handlers):
            if getattr(handler, "_dd_handler", False):
                root_logger.removeHandler(handler)
        root_logger.setLevel(saved_root_level)
        dd_logger.setLevel(saved_dd_level)
        httpx_logger.setLevel(saved_httpx_level)
        httpcore_logger.setLevel(saved_httpcore_level)


@pytest.fixture(autouse=True)
def mock_list_open_prs() -> Generator[MagicMock]:
    """Mock list_open_prs globally to return a placeholder bot PR in tests."""
    with patch(
        "dependency_director.github_client.GitHubClient.list_open_prs",
        new_callable=AsyncMock,
    ) as mock:

        async def side_effect(_owner: str, _repo: str) -> list[PullRequest]:
            allowed_authors = ["dependabot[bot]"]
            frame = inspect.currentframe()
            while frame:
                if frame.f_code.co_name == "run_agent_for_repo":
                    settings = frame.f_locals.get("settings")
                    if settings and hasattr(settings, "bots"):
                        allowed_authors = [b.author for b in settings.bots]
                    break
                frame = frame.f_back

            return [
                PullRequest.model_validate(
                    {
                        "number": 12 + i,
                        "title": f"bump foo for {author}",
                        "user": {"login": author},
                        "created_at": "2026-06-08T00:00:00Z",
                        "base": {"ref": "main"},
                    },
                )
                for i, author in enumerate(allowed_authors)
            ]

        mock.side_effect = side_effect
        yield mock


@pytest.fixture(autouse=True)
def mock_fast_path() -> Generator[AsyncMock]:
    """Pass bot PRs through to the agent by default so existing agent tests do not hit GitHub."""
    with patch(
        "dependency_director.main.try_merge_green_prs_fast_path",
        new_callable=AsyncMock,
    ) as mock:
        mock.side_effect = lambda _owner, _repo, bot_prs, *_args, **_kwargs: list(bot_prs)
        yield mock


@pytest.fixture
def github_token() -> str:
    """Return a placeholder token to satisfy S106 security checks."""
    return "placeholder"


class AsyncFSHelper:
    """Helper class providing async wrappers for blocking filesystem operations."""

    @staticmethod
    async def exists(path: Path | str) -> bool:
        """Check if a path exists asynchronously."""
        return await asyncio.to_thread(Path(path).exists)

    @staticmethod
    async def unlink(path: Path | str) -> None:
        """Remove a file asynchronously."""
        await asyncio.to_thread(Path(path).unlink, missing_ok=True)

    @staticmethod
    async def mkdir(path: Path | str) -> None:
        """Create a directory asynchronously."""
        await asyncio.to_thread(Path(path).mkdir, parents=True, exist_ok=True)

    @staticmethod
    async def write_text(path: Path | str, content: str) -> None:
        """Write text to a file asynchronously."""

        def _write() -> None:
            Path(path).write_text(content)

        await asyncio.to_thread(_write)

    @staticmethod
    async def read_text(path: Path | str) -> str:
        """Read text from a file asynchronously."""
        return await asyncio.to_thread(Path(path).read_text)

    @staticmethod
    async def is_symlink(path: Path | str) -> bool:
        """Check if path is a symlink asynchronously."""
        return await asyncio.to_thread(Path(path).is_symlink)

    @staticmethod
    async def rmdir(path: Path | str) -> None:
        """Remove a directory asynchronously."""
        await asyncio.to_thread(Path(path).rmdir)

    @staticmethod
    async def expanduser(path: str) -> str:
        """Expand user home directory symbol in path asynchronously."""
        return await asyncio.to_thread(lambda: str(Path(path).expanduser()))


@pytest.fixture
def async_fs() -> type[AsyncFSHelper]:
    """Fixture providing async filesystem helpers to avoid blocking event loop."""
    return AsyncFSHelper

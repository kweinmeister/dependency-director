"""Tests for the dependency-director command-line interface."""

import importlib.metadata
import json
import logging
from collections.abc import Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from click.testing import CliRunner
from rich.console import Console

from dependency_director.cli import cli
from dependency_director.config import DEFAULT_MODEL, Settings
from dependency_director.github_client import GitHubClient, GitHubNotFoundError
from dependency_director.main import (
    GITHUB_HOSTS,
    _build_agent_prompt,
    _check_sandbox_requirements,
    _validate_repo_accessibility,
    print_banner,
)
from dependency_director.metrics import RepoRunResult
from dependency_director.render import BANNER_MIN_WIDTH, THEME, format_error
from dependency_director.schemas import PlannedPr, PlanReport, PrStatus, PullRequest, RepoPlan, RepositoryPayload

from .conftest import make_settings


@pytest.fixture(autouse=True)
def mock_srt() -> Generator[None]:
    """Fixture to mock SRT availability for testing."""
    with patch("dependency_director.main.is_srt_available", return_value=True):
        yield


def test_cli_help() -> None:
    """Verify that the CLI --help option prints usage instructions."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "dependency-director" in result.output


def test_cli_max_attempts_help_describes_the_unit_it_counts() -> None:
    """--max-attempts bounds fix attempts per failing PR; 'repository chunk' is not a thing."""
    result = CliRunner().invoke(cli, ["--help"])
    assert "repository chunk" not in result.output
    assert "per failing PR" in result.output


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_owner_repo(mock_run_agent: MagicMock) -> None:
    """Verify CLI execution when provided with an owner/repository target."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, ["test-owner/some-repo", "--dry-run"])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            1,
            3,
            "test-owner/some-repo",
            dry_run=True,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_model_option(mock_run_agent: MagicMock) -> None:
    """Verify CLI execution with explicit --model flag."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, ["test-owner/some-repo", "--model", "gemini-3.6-pro"])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            1,
            3,
            "test-owner/some-repo",
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            hint=None,
            no_sandbox=False,
            model="gemini-3.6-pro",
            settings=settings,
            sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_owner_only(mock_run_agent: MagicMock) -> None:
    """Verify CLI execution when provided with an owner-only target."""
    runner = CliRunner()
    settings = make_settings(concurrency=2)
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, ["some-org"])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "some-org",
            2,
            3,
            None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@pytest.mark.parametrize(
    ("target_input", "expected_owner", "expected_repo"),
    [
        ("https://github.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("https://github.com/test-owner/some-repo.git", "test-owner", "test-owner/some-repo"),
        ("http://github.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("git@github.com:test-owner/some-repo.git", "test-owner", "test-owner/some-repo"),
        ("github.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("https://www.github.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        # Hostnames are case-insensitive, in every form we accept one.
        ("https://GitHub.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("git@GitHub.com:test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("GitHub.com/test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("test-owner/some-repo", "test-owner", "test-owner/some-repo"),
        ("https://github.com/test-owner", "test-owner", None),
        ("https://github.com/test-owner/", "test-owner", None),
        ("test-owner", "test-owner", None),
    ],
)
@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_formats(
    mock_run_agent: MagicMock,
    target_input: str,
    expected_owner: str,
    expected_repo: str | None,
) -> None:
    """Verify CLI parses and normalizes various target formats correctly."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [target_input])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            expected_owner,
            1,
            3,
            expected_repo,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@pytest.mark.parametrize(
    "invalid_target",
    [
        "owner/",
        "https://github.com/",
        "https://github.com/owner/repo/extra",
        # A bare host names no owner; it used to be read as an org called
        # "github.com" and scanned.
        "github.com",
        "github.com/",
        "",
    ],
)
@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_invalid_target_formats_rejected(
    mock_run_agent: MagicMock,
    invalid_target: str,
) -> None:
    """Verify CLI rejects invalid target formats with a non-zero exit code."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [invalid_target] if invalid_target else [])

        assert result.exit_code != 0
        mock_run_agent.assert_not_called()


@pytest.mark.parametrize(
    "foreign_target",
    [
        "https://evil.com/test-owner/some-repo",
        "http://github.com.evil.com/test-owner/some-repo",
        # github.com is the userinfo here; the host is evil.com.
        "https://github.com@evil.com/test-owner/some-repo",
        "git@gitlab.com:test-owner/some-repo",
    ],
)
@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_rejects_targets_hosted_elsewhere(
    mock_run_agent: MagicMock,
    foreign_target: str,
) -> None:
    """A URL naming another host must be refused, not resolved against GitHub anyway.

    Only the path was ever read out of these, so a GitLab clone URL or a
    lookalike host silently operated on whatever github.com/<same-path>
    happened to be — a different repo than the one that was asked for.
    """
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [foreign_target])

        assert result.exit_code != 0
        assert result.stdout == ""
        # Say which hosts would have worked, rather than just "invalid".
        assert all(host in result.stderr for host in GITHUB_HOSTS)
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_no_target_uses_env(mock_run_agent: MagicMock) -> None:
    """Verify CLI falls back to the owner environment variable if target is omitted."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            1,
            3,
            None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=0,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_no_target_no_env_errors(mock_run_agent: MagicMock) -> None:
    """Verify CLI returns an error when neither target nor environment owner is set."""
    runner = CliRunner()
    settings = make_settings(owner="")
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [])

        assert result.exit_code != 0
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_all_overrides(mock_run_agent: MagicMock) -> None:
    """Verify CLI successfully overrides default configuration with command-line flags."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(
            cli,
            [
                "test-owner/test-repo",
                "--concurrency",
                "4",
                "--max-attempts",
                "5",
                "--dry-run",
                "--auto-merge",
                "--verify-all",
                "--standalone-fix",
                "--review-wait",
                "5",
            ],
        )

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            4,
            5,
            "test-owner/test-repo",
            dry_run=True,
            auto_merge=True,
            verify_all=True,
            standalone_fix=True,
            fix_base=False,
            review_wait=5,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_short_flags_overrides(mock_run_agent: MagicMock) -> None:
    """Verify CLI successfully overrides default configuration with short command-line flags."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(
            cli,
            [
                "test-owner/test-repo",
                "-c",
                "4",
                "-m",
                "5",
                "-d",
                "-a",
                "-v",
                "-w",
                "5",
            ],
        )

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            4,
            5,
            "test-owner/test-repo",
            dry_run=True,
            auto_merge=True,
            verify_all=True,
            standalone_fix=False,
            fix_base=False,
            review_wait=5,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


# ============================================================
# CLI edge cases
# ============================================================


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_trailing_slash_rejected(mock_run_agent: MagicMock) -> None:
    """Verify CLI rejects target strings containing a trailing slash."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, ["owner/"])

        assert result.exit_code != 0
        mock_run_agent.assert_not_called()


def test_cli_help_contains_target_description() -> None:
    """Verify CLI help text includes a description of the target argument."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert "TARGET" in result.output
    assert "user/org" in result.output.lower() or "owner/repo" in result.output.lower()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_review_wait_default_from_env(mock_run_agent: MagicMock) -> None:
    """Verify CLI review wait time defaults to the environment variable if not specified."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner", review_wait=7)
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once_with(
            "test-owner",
            1,
            3,
            None,
            dry_run=False,
            auto_merge=False,
            verify_all=False,
            standalone_fix=False,
            fix_base=False,
            review_wait=7,
            hint=None,
            no_sandbox=False,
            settings=settings,
            sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_print_banner(_mock_run_agent: MagicMock) -> None:
    """Verify CLI prints the startup banner as part of its execution."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        assert "Autonomous Dependency Triage Agent" in result.output


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_hint_passed_to_run_agent(mock_run_agent: MagicMock) -> None:
    """Verify CLI passes a user-provided hint directly to the agent run function."""
    runner = CliRunner()
    settings = make_settings()
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(
            cli,
            ["test-owner/test-repo", "--hint", "PR #42 needs google-adk>=2.0"],
        )

        assert result.exit_code == 0
        mock_run_agent.assert_called_once()
        call_kwargs = mock_run_agent.call_args
        assert "PR #42 needs google-adk>=2.0" in str(call_kwargs)


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_no_hint_passes_none(mock_run_agent: MagicMock) -> None:
    """Verify CLI passes None for hints when the option is not specified."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once()
        call_args = mock_run_agent.call_args[0]
        # hint should not be in positional args (it's passed as keyword or last positional)
        assert call_args[-1] is None or call_args[-1] == 0


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_not_available_exits(mock_run_agent: MagicMock) -> None:
    """Verify CLI exits with an error when srt is missing and eager agent mode (--verify-all) is active."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value=None),
    ):
        result = runner.invoke(cli, ["--verify-all"])

        assert result.exit_code != 0
        assert result.stdout == ""
        assert "sandbox-runtime (srt) is not available" in result.stderr
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_not_available_but_no_sandbox_allowed(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI runs successfully when srt is missing but sandboxing is bypassed."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False),
    ):
        result = runner.invoke(cli, ["--no-sandbox"])

        assert result.exit_code == 0
        assert "Running in --no-sandbox mode" in result.stderr
        mock_run_agent.assert_called_once()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_installed_but_missing_ripgrep_on_linux(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI exits when running on Linux with srt but missing ripgrep in eager agent mode."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value="/path/to/srt"),
        patch("sys.platform", "linux"),
        patch("dependency_director.main.is_ripgrep_available", return_value=False),
    ):
        result = runner.invoke(cli, ["--verify-all"])

        assert result.exit_code != 0
        assert result.stdout == ""
        assert "ripgrep (rg) is missing" in result.stderr
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_installed_but_not_functioning(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI exits when srt is installed but fails to execute commands in eager agent mode."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value="/path/to/srt"),
        patch("sys.platform", "darwin"),
    ):
        result = runner.invoke(cli, ["--verify-all"])

        assert result.exit_code != 0
        assert result.stdout == ""
        assert "installed but not functioning properly" in result.stderr
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_verify_all_with_no_sandbox_rejected(mock_run_agent: MagicMock) -> None:
    """Verify CLI rejects running in verify-all mode if sandboxing is disabled."""
    runner = CliRunner()
    settings = make_settings(owner="test-owner")
    with patch("dependency_director.main.Settings", return_value=settings):
        result = runner.invoke(cli, ["--verify-all", "--no-sandbox"])

        assert result.exit_code != 0
        assert result.stdout == ""
        assert "verify-all is not allowed in --no-sandbox mode" in result.stderr.lower()
        mock_run_agent.assert_not_called()


def test_cli_exposes_fix_base_flag() -> None:
    """--fix-base must be discoverable and describe its blast radius."""
    result = CliRunner().invoke(cli, ["--help"])
    assert "--fix-base" in result.output
    assert "separate PR" in result.output


def test_cli_fix_base_defaults_to_off() -> None:
    """An agent opening PRs unrelated to any dependency update must be opted into."""
    settings = make_settings()
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run,
    ):
        result = CliRunner().invoke(cli, ["owner/repo", "--dry-run"])
    assert result.exit_code == 0
    assert mock_run.call_args.kwargs["fix_base"] is False


def test_cli_fix_base_reaches_run_agent() -> None:
    """The flag must actually thread through, not just exist in --help."""
    settings = make_settings()
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run,
    ):
        result = CliRunner().invoke(cli, ["owner/repo", "--dry-run", "--fix-base"])
    assert result.exit_code == 0
    assert mock_run.call_args.kwargs["fix_base"] is True


@pytest.mark.asyncio
async def test_validate_repo_accessibility_uses_github_client(github_token: str) -> None:
    """Verify _validate_repo_accessibility delegates to GitHubClient.check_repo_accessible."""
    mock_client = MagicMock()
    mock_client.check_repo_accessible = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("dependency_director.main.GitHubClient", return_value=mock_client) as mock_cls:
        await _validate_repo_accessibility("owner/repo", github_token)

    mock_cls.assert_called_once_with(token=github_token)
    mock_client.check_repo_accessible.assert_awaited_once_with("owner", "repo")
    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        GitHubNotFoundError("GitHub API error 404"),
        httpx.ConnectError("network down"),
        ValueError("Invalid owner name: '../bad'"),
    ],
    ids=["github-client-error", "httpx-error", "value-error"],
)
async def test_validate_repo_accessibility_exits_on_errors(
    error: Exception,
    github_token: str,
) -> None:
    """Verify _validate_repo_accessibility exits cleanly and closes the client on failure."""
    mock_client = MagicMock()
    mock_client.check_repo_accessible = AsyncMock(side_effect=error)
    mock_client.close = AsyncMock()
    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        pytest.raises(SystemExit) as exc_info,
    ):
        await _validate_repo_accessibility("owner/repo", github_token)

    assert exc_info.value.code == 1
    mock_client.close.assert_awaited_once()


@pytest.mark.parametrize(
    ("extra_args", "expected_srt_calls", "expected_no_sandbox_warnings"),
    [
        ([], 0, 0),
        (["--verify-all"], 1, 0),
        (["--no-sandbox"], 0, 1),
    ],
    ids=["fast-path-lazy", "verify-all-eager", "no-sandbox"],
)
def test_cli_runs_startup_checks_once(
    github_token: str,
    extra_args: list[str],
    expected_srt_calls: int,
    expected_no_sandbox_warnings: int,
) -> None:
    """Verify invoking cli loads Settings and runs sandbox checks (and warnings) only once."""
    runner = CliRunner()
    settings = make_settings(gemini_api_key="placeholder-key", github_token=github_token)
    with (
        patch("dependency_director.main.Settings", return_value=settings) as mock_settings_cls,
        patch(
            "dependency_director.main._check_sandbox_requirements",
            wraps=_check_sandbox_requirements,
        ) as mock_check_sandbox,
        patch("dependency_director.main.is_srt_available", return_value=True) as mock_srt,
        patch(
            "dependency_director.main._validate_repo_accessibility",
            new_callable=AsyncMock,
            return_value=RepositoryPayload.model_validate({"name": "some-repo"}),
        ),
        patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock) as mock_run_repo,
    ):
        result = runner.invoke(cli, ["test-owner/some-repo", "--dry-run", *extra_args])

        assert result.exit_code == 0
        assert mock_settings_cls.call_count == 1
        assert mock_check_sandbox.call_count == 1
        assert mock_srt.call_count == expected_srt_calls
        assert result.stderr.count("Running in --no-sandbox mode") == expected_no_sandbox_warnings
        assert settings.no_sandbox is bool(expected_no_sandbox_warnings)
        mock_run_repo.assert_awaited_once()


def test_build_agent_prompt_seeds_bot_prs_json() -> None:
    """_build_agent_prompt embeds serialized BotPrList JSON when bot_prs is provided."""
    settings = Settings()
    prs = [
        PullRequest.model_validate(
            {
                "number": 42,
                "title": "Bump ruff from 0.8.0 to 0.9.0",
                "user": {"login": "dependabot[bot]"},
                "created_at": "2026-06-08T00:00:00Z",
                "base": {"ref": "main"},
                "head": {"ref": "dependabot/pip/ruff-0.9.0"},
            },
        ),
    ]

    prompt = _build_agent_prompt(
        "test-owner",
        "test-repo",
        settings,
        "/tmp/ws",
        dry_run=False,
        hint=None,
        bot_prs=prs,
    )

    assert "Initial open bot PRs (JSON):\n```json\n" in prompt
    fenced_body = prompt.split("Initial open bot PRs (JSON):\n```json\n", 1)[1]
    assert fenced_body.endswith("\n```")
    json_blob = fenced_body.removesuffix("\n```")
    parsed = json.loads(json_blob)
    assert parsed == {
        "bot_prs": [
            {
                "number": 42,
                "title": "Bump ruff from 0.8.0 to 0.9.0",
                "author": "dependabot[bot]",
                "created_at": "2026-06-08T00:00:00Z",
                "base_ref": "main",
                "head_ref": "dependabot/pip/ruff-0.9.0",
            },
        ],
        "count": 1,
    }


def test_build_agent_prompt_omits_bot_prs_when_none() -> None:
    """_build_agent_prompt omits the initial bot PRs block when bot_prs is None."""
    settings = Settings()
    prompt = _build_agent_prompt(
        "test-owner",
        "test-repo",
        settings,
        "/tmp/ws",
        dry_run=False,
        hint=None,
    )

    assert "Initial open bot PRs" not in prompt
    assert '"bot_prs"' not in prompt


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (httpx.ReadTimeout(""), "ReadTimeout"),
        (ValueError("   "), "ValueError"),
        (httpx.ReadTimeout("timed out after 30s"), "ReadTimeout: timed out after 30s"),
        (RuntimeError("agent crashed"), "RuntimeError: agent crashed"),
    ],
    ids=["empty-read-timeout", "whitespace-only", "non-empty-timeout", "runtime-error"],
)
def test_format_error(exc: Exception, expected: str) -> None:
    """Verify format_error includes the exception class and avoids blank trailing colons."""
    assert format_error(exc) == expected


def test_print_banner_responsive_width() -> None:
    """Use compact header below BANNER_MIN_WIDTH and full ASCII art at or above it."""
    for width in (80, BANNER_MIN_WIDTH - 1):
        narrow = Console(width=width, record=True, no_color=True, highlight=False, markup=False, theme=THEME)
        with patch("dependency_director.main.console", narrow):
            print_banner()
        narrow_out = narrow.export_text()
        assert "dependency-director — Autonomous Dependency Triage Agent" in narrow_out
        assert "/_____/" not in narrow_out
        assert all(len(line) <= width for line in narrow_out.splitlines())

    for width in (BANNER_MIN_WIDTH, 120):
        wide = Console(width=width, record=True, no_color=True, highlight=False, markup=False, theme=THEME)
        with patch("dependency_director.main.console", wide):
            print_banner()
        wide_out = wide.export_text()
        assert "/_____/" in wide_out
        assert "Autonomous Dependency Triage Agent" in wide_out
        assert all(len(line) <= width for line in wide_out.splitlines())


def test_cli_exposes_visibility_flag() -> None:
    """--visibility must appear in --help without claiming -v."""
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--visibility" in result.output
    assert "public" in result.output
    assert "private" in result.output
    assert "internal" in result.output
    assert "-v, --verify-all" in result.output
    assert "-v, --visibility" not in result.output


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("public", "public"),
        ("PRIVATE", "private"),
        ("internal", "internal"),
        ("all", "all"),
    ],
)
def test_cli_visibility_forwards_normalized_choice(raw_value: str, expected: str) -> None:
    """--visibility accepts case-insensitive choices and forwards the lowercased value."""
    settings = make_settings()
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run,
    ):
        result = CliRunner().invoke(cli, ["owner", "--visibility", raw_value])
    assert result.exit_code == 0
    assert mock_run.call_args.kwargs["visibility"] == expected


def test_cli_visibility_rejects_invalid_choice() -> None:
    """Invalid --visibility values exit with a Click usage error (code 2)."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        result = CliRunner().invoke(cli, ["owner", "--visibility", "bogus"])
    assert result.exit_code == 2
    mock_run.assert_not_called()


def test_cli_exposes_plan_flag() -> None:
    """--plan appears in --help describing read-only preview."""
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--plan" in result.output


@pytest.mark.parametrize(
    (
        "args",
        "default_owner",
        "expected_owner",
        "expected_concurrency",
        "expected_repo",
        "expected_verify",
        "expected_vis",
    ),
    [
        (["my-org", "--plan", "--visibility", "private", "--verify-all"], "", "my-org", 1, None, True, "private"),
        (["my-org", "--plan", "-c", "4"], "", "my-org", 4, None, False, None),
        (["my-org/my-repo", "--plan", "--concurrency", "2"], "", "my-org", 2, "my-org/my-repo", False, None),
        (["--plan"], "env-org", "env-org", 1, None, False, None),
    ],
)
def test_cli_plan_skips_sandbox_and_invokes_run_plan(
    args: list[str],
    default_owner: str,
    expected_owner: str,
    expected_concurrency: int,
    expected_repo: str | None,
    *,
    expected_verify: bool,
    expected_vis: str | None,
) -> None:
    """--plan skips srt/agent validation and forwards target, concurrency, verify-all, and visibility."""
    settings = make_settings(gemini_api_key="", github_token="placeholder", owner=default_owner)
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False) as mock_srt,
        patch("dependency_director.main.load_and_validate_settings") as mock_validate,
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent,
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock) as mock_run_plan,
    ):
        result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0
    mock_srt.assert_not_called()
    mock_validate.assert_not_called()
    mock_run_agent.assert_not_awaited()
    mock_run_plan.assert_awaited_once_with(
        expected_owner,
        expected_concurrency,
        expected_repo,
        verify_all=expected_verify,
        visibility=expected_vis,
        settings=settings,
    )


@pytest.mark.parametrize("bad_concurrency", ["0", "-1"])
def test_cli_concurrency_rejects_non_positive_values(bad_concurrency: str) -> None:
    """--concurrency < 1 exits with a Click usage error (code 2) before running plan or agent."""
    with (
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock) as mock_run_plan,
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent,
    ):
        result = CliRunner().invoke(cli, ["owner", "--plan", "--concurrency", bad_concurrency])
    assert result.exit_code == 2
    mock_run_plan.assert_not_awaited()
    mock_run_agent.assert_not_awaited()


@pytest.mark.parametrize(
    ("flag", "bad_value"),
    [
        ("--max-attempts", "0"),
        ("--max-attempts", "-1"),
        ("--review-wait", "-1"),
    ],
)
def test_cli_numeric_flags_reject_out_of_range_values(flag: str, bad_value: str) -> None:
    """Reject out-of-range --max-attempts (<1) and --review-wait (<0) before running."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent:
        result = CliRunner().invoke(cli, ["owner", flag, bad_value])
    assert result.exit_code == 2
    assert result.stdout == ""
    mock_run_agent.assert_not_awaited()


def test_cli_invalid_target_fails_fast_without_banner_or_srt() -> None:
    """Invalid targets exit 2 on stderr with empty stdout (no banner) and skip srt checks."""
    with (
        patch("dependency_director.main.is_srt_available") as mock_srt,
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent,
    ):
        result = CliRunner().invoke(cli, ["owner/bad$repo"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Invalid target" in result.stderr
    mock_srt.assert_not_called()
    mock_run_agent.assert_not_awaited()


def test_cli_plan_formats_settings_validation_error_cleanly() -> None:
    """Invalid Settings under --plan prints a concise error on stderr without leaking input values."""
    from pydantic import ValidationError

    secret_input = "super-secret-invalid-token-value"
    err = ValidationError.from_exception_data(
        "Settings",
        [{"type": "greater_than_equal", "loc": ("concurrency",), "input": secret_input, "ctx": {"ge": 1}}],
    )
    with patch("dependency_director.cli.Settings", side_effect=err):
        result = CliRunner().invoke(cli, ["owner", "--plan"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Invalid configuration" in result.stderr
    assert "concurrency" in result.stderr
    assert secret_input not in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_default_formats_settings_validation_error_cleanly() -> None:
    """Invalid Settings in load_and_validate_settings prints concisely on stderr and exits 1."""
    from pydantic import ValidationError

    err = ValidationError.from_exception_data(
        "Settings",
        [{"type": "greater_than_equal", "loc": ("max_fix_attempts",), "input": 0, "ctx": {"ge": 1}}],
    )
    with patch("dependency_director.main.Settings", side_effect=err):
        result = CliRunner().invoke(cli, ["owner"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Invalid configuration" in result.stderr
    assert "max_fix_attempts" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("blank_target", ["", "   "])
@pytest.mark.parametrize("extra_args", [[], ["--plan"]])
def test_cli_explicit_blank_target_fails_fast_without_banner(
    blank_target: str,
    extra_args: list[str],
) -> None:
    """Explicit empty or whitespace target fails fast with exit 2 and empty stdout."""
    with (
        patch("dependency_director.cli.Settings") as mock_plan_settings,
        patch("dependency_director.main.load_and_validate_settings") as mock_load_settings,
    ):
        result = CliRunner().invoke(cli, [blank_target, *extra_args])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Invalid target" in result.stderr
    mock_plan_settings.assert_not_called()
    mock_load_settings.assert_not_called()


def test_cli_plan_validates_explicit_target_before_settings() -> None:
    """Invalid explicit target under --plan exits 2 before loading Settings."""
    with patch("dependency_director.cli.Settings") as mock_plan_settings:
        result = CliRunner().invoke(cli, ["owner/bad$repo", "--plan"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Invalid target" in result.stderr
    mock_plan_settings.assert_not_called()


def test_run_async_keyboard_interrupt_exits_130_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """_run_async writes KeyboardInterrupt message to stderr with empty stdout and exit code 130."""
    from dependency_director.cli import _run_async

    async def boom() -> None:
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc_info:
        _run_async(boom())
    assert exc_info.value.code == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "interrupted by user" in captured.err


def test_cli_missing_api_key_exits_without_printing_banner() -> None:
    """Missing GEMINI_API_KEY fails on stderr with empty stdout when agent mode is required eagerly."""
    settings = make_settings(gemini_api_key="")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent,
    ):
        result = CliRunner().invoke(cli, ["owner", "--verify-all"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "GEMINI_API_KEY is required" in result.stderr
    mock_run_agent.assert_not_awaited()


def test_cli_fast_path_run_defers_srt_and_api_key_checks() -> None:
    """Default CLI invocation without --verify-all/--hint skips eager srt and GEMINI_API_KEY checks."""
    settings = make_settings(gemini_api_key="")
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.is_srt_available", return_value=False) as mock_srt,
        patch("dependency_director.main.run_agent", new_callable=AsyncMock, return_value=[]) as mock_run_agent,
    ):
        result = CliRunner().invoke(cli, ["owner"])
    assert result.exit_code == 0
    mock_srt.assert_not_called()
    mock_run_agent.assert_awaited_once()


@pytest.mark.parametrize("extra_args", [[], ["--plan"]])
def test_cli_private_visibility_without_token_exits_without_banner(extra_args: list[str]) -> None:
    """Missing GITHUB_TOKEN with --visibility private exits 1 on stderr with empty stdout."""
    settings = make_settings(github_token="")
    settings_target = (
        "dependency_director.cli.Settings" if "--plan" in extra_args else "dependency_director.main.Settings"
    )
    with (
        patch(settings_target, return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run_agent,
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock) as mock_run_plan,
    ):
        result = CliRunner().invoke(cli, ["owner", "--visibility", "private", *extra_args])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "GITHUB_TOKEN is required when filtering for 'private' repositories" in result.stderr
    mock_run_agent.assert_not_awaited()
    mock_run_plan.assert_not_awaited()


def test_resolve_target_validates_identifiers_and_strips_default_owner() -> None:
    """resolve_target chains ValueError into UsageError and ignores whitespace DEPDIRECTOR_OWNER."""
    import click

    from dependency_director.target import resolve_target

    with pytest.raises(click.UsageError, match="No target specified"):
        resolve_target(None, "   ")

    with pytest.raises(click.UsageError, match="Invalid target") as exc_info:
        resolve_target("owner/bad$repo", None)
    assert isinstance(exc_info.value.__cause__, ValueError)

    with pytest.raises(click.UsageError, match="Invalid target") as exc_info_owner:
        resolve_target(None, "bad owner")
    assert isinstance(exc_info_owner.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("results", "expected_exit"),
    [
        ([], 0),
        ([RepoRunResult(repo="o/r", status="no_prs")], 0),
        ([RepoRunResult(repo="o/r", status="completed")], 0),
        ([RepoRunResult(repo="o/r", status="failed", error="boom")], 1),
        ([RepoRunResult(repo="o/r", status="incomplete")], 1),
        (
            [
                RepoRunResult(repo="o/ok", status="completed"),
                RepoRunResult(repo="o/bad", status="failed", error="boom"),
            ],
            1,
        ),
    ],
    ids=["empty", "no-prs", "completed", "failed", "incomplete", "mixed-with-failed"],
)
def test_cli_run_agent_exit_codes(
    github_token: str,
    results: list[RepoRunResult],
    expected_exit: int,
) -> None:
    """CLI exits 1 when any repo run is failed or incomplete, and 0 otherwise."""
    settings = make_settings(gemini_api_key="placeholder-key", github_token=github_token, no_sandbox=True)
    with (
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock, return_value=results),
    ):
        result = CliRunner().invoke(cli, ["owner"])
    assert result.exit_code == expected_exit


@pytest.mark.parametrize(
    ("repo_plans", "expected_exit"),
    [
        ([], 0),
        ([{"repo": "o/r", "status": "no_prs"}], 0),
        ([{"repo": "o/r", "status": "planned"}], 0),
        ([{"repo": "o/r", "status": "failed", "error": "boom"}], 1),
    ],
    ids=["empty", "no-prs", "planned", "failed"],
)
def test_cli_plan_exit_codes(
    github_token: str,
    repo_plans: list[dict[str, str]],
    expected_exit: int,
) -> None:
    """CLI --plan exits 1 when any repo plan failed, and 0 otherwise."""
    from dependency_director.schemas import PlanReport, RepoPlan

    settings = make_settings(gemini_api_key="", github_token=github_token)
    report = PlanReport(
        target="owner",
        repos=[RepoPlan.model_validate(item) for item in repo_plans],
    )
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock, return_value=report),
    ):
        result = CliRunner().invoke(cli, ["owner", "--plan"])
    assert result.exit_code == expected_exit


@pytest.mark.asyncio
async def test_run_agent_returns_structured_results_single_and_multi(github_token: str) -> None:
    """run_agent returns list[RepoRunResult] across single-repo, visibility-skip, empty, and multi-repo paths."""
    from dependency_director.main import run_agent

    settings = make_settings(gemini_api_key="placeholder-key", github_token=github_token, no_sandbox=True)
    single_res = RepoRunResult(repo="owner/repo", status="failed", error="agent boom")

    with (
        patch(
            "dependency_director.main._validate_repo_accessibility",
            new_callable=AsyncMock,
            return_value=RepositoryPayload.model_validate({"name": "repo", "private": False}),
        ),
        patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock, return_value=single_res),
    ):
        assert await run_agent("owner", 1, 1, "owner/repo", settings=settings, sandbox_validated=True) == [single_res]

    with (
        patch(
            "dependency_director.main._validate_repo_accessibility",
            new_callable=AsyncMock,
            return_value=RepositoryPayload.model_validate({"name": "repo", "private": True}),
        ),
        patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock) as mock_single,
    ):
        assert (
            await run_agent(
                "owner",
                1,
                1,
                "owner/repo",
                visibility="public",
                settings=settings,
                sandbox_validated=True,
            )
            == []
        )
        mock_single.assert_not_awaited()

    with patch("dependency_director.main.get_repositories", new_callable=AsyncMock, return_value=[]):
        assert await run_agent("owner", 1, 1, settings=settings, sandbox_validated=True) == []

    multi_res = RepoRunResult(repo="owner/repo-a", status="completed")
    with (
        patch("dependency_director.main.get_repositories", new_callable=AsyncMock, return_value=["owner/repo-a"]),
        patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock, return_value=multi_res),
    ):
        assert await run_agent("owner", 1, 1, settings=settings, sandbox_validated=True) == [multi_res]


def test_check_sandbox_requirements_validates_custom_srt_settings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_check_sandbox_requirements rejects missing or malformed custom srt_settings eagerly."""
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as exc_info:
        _check_sandbox_requirements(verify_all=False, no_sandbox=False, srt_settings=str(missing))
    assert exc_info.value.code == 1
    assert "not found" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{\n  bad\n}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        _check_sandbox_requirements(verify_all=False, no_sandbox=False, srt_settings=str(bad_json))
    assert exc_info.value.code == 1
    err_out = capsys.readouterr().err
    assert "not valid JSON" in err_out
    assert "line 2" in err_out

    # --no-sandbox bypasses custom srt_settings validation.
    _check_sandbox_requirements(verify_all=False, no_sandbox=True, srt_settings=str(missing))


@pytest.mark.asyncio
async def test_run_agent_for_repo_agent_aenter_failure_returns_failed_result(github_token: str) -> None:
    """Startup errors raised by Agent.__aenter__ return RepoRunResult(status='failed')."""
    from dependency_director.main import run_agent_for_repo

    settings = make_settings(gemini_api_key="placeholder-key", github_token=github_token, no_sandbox=True)
    pr = PullRequest.model_validate(
        {
            "number": 1,
            "title": "Bump foo",
            "user": {"login": "dependabot[bot]"},
            "head": {"ref": "dependabot/foo", "sha": "abc123"},
            "base": {"ref": "main"},
        },
    )
    mock_client = MagicMock()
    mock_client.close = AsyncMock()
    mock_agent = MagicMock()
    mock_agent.__aenter__ = AsyncMock(side_effect=RuntimeError("startup failed"))
    mock_agent.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch("dependency_director.main._check_open_bot_prs", new_callable=AsyncMock, return_value=[pr]),
        patch("dependency_director.main.Agent", return_value=mock_agent),
    ):
        result = await run_agent_for_repo("owner/repo", settings, 1, hint="force agent")

    assert result.repo == "owner/repo"
    assert result.status == "failed"
    assert "RuntimeError: startup failed" in result.error
    mock_client.close.assert_awaited_once()


def _make_sample_plan_report(*, duration_seconds: float | None = 0.5) -> PlanReport:
    """Build a representative PlanReport for CLI export tests."""
    return PlanReport(
        target="my-org",
        visibility="public",
        repos=[
            RepoPlan(
                repo="my-org/app",
                status="planned",
                duration_seconds=0.42,
                prs=[
                    PlannedPr(
                        number=7,
                        title="bump ruff",
                        author="dependabot[bot]",
                        head_sha="abc123",
                        base_ref="main",
                        ci_status="GREEN",
                        merge_status="CLEAN",
                        action="merge",
                    ),
                ],
            ),
        ],
        duration_seconds=duration_seconds,
    )


def _make_bot_pr(number: int, title: str = "bump httpx") -> PullRequest:
    """Build a minimal open dependency-bot PullRequest for CLI plan tests."""
    return PullRequest.model_validate(
        {
            "number": number,
            "title": title,
            "user": {"login": "dependabot[bot]"},
            "created_at": "2026-06-08T00:00:00Z",
            "base": {"ref": "main"},
            "head": {"ref": f"dependabot/pkg-{number}", "sha": f"sha-{number}"},
        },
    )


def test_cli_exposes_log_level_and_output_flags() -> None:
    """--log-level and --output/-o must appear in --help with concise descriptions."""
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--log-level" in result.output
    assert "DEPDIRECTOR_LOG_LEVEL" in result.output
    assert "-o, --output" in result.output
    assert "--plan" in result.output


@pytest.mark.parametrize(
    ("extra_args", "env_log_level", "expected_level"),
    [
        (["--log-level", "DEBUG"], "error", "DEBUG"),
        ([], "info", "INFO"),
        (["--plan", "--log-level", "ERROR"], "debug", "ERROR"),
        (["--plan"], "debug", "DEBUG"),
    ],
)
def test_cli_log_level_configures_logging(
    extra_args: list[str],
    env_log_level: str,
    expected_level: str,
) -> None:
    """--log-level overrides DEPDIRECTOR_LOG_LEVEL on both default and --plan paths."""
    settings = make_settings(log_level=env_log_level)
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.main.Settings", return_value=settings),
        patch("dependency_director.main.run_agent", new_callable=AsyncMock),
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock),
    ):
        result = CliRunner().invoke(cli, ["owner", *extra_args])

    assert result.exit_code == 0
    expected_num = logging.getLevelNamesMapping()[expected_level]
    dd_handlers = [h for h in logging.getLogger().handlers if getattr(h, "_dd_handler", False)]
    assert len(dd_handlers) == 1
    assert dd_handlers[0].level == expected_num
    assert logging.getLogger().level == logging.WARNING
    assert logging.getLogger("dependency_director").level == expected_num
    assert logging.getLogger("httpx").level == max(expected_num, logging.WARNING)
    assert logging.getLogger("httpcore").level == max(expected_num, logging.WARNING)


def test_cli_log_level_rejects_invalid_choice() -> None:
    """Invalid --log-level exits 2 with empty stdout."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        result = CliRunner().invoke(cli, ["owner", "--log-level", "verbose"])
    assert result.exit_code == 2
    assert result.stdout == ""
    mock_run.assert_not_awaited()


@pytest.mark.parametrize(
    ("args", "expected_error"),
    [
        (["owner", "--output", "plan.json"], "--output is only supported with --plan."),
        (["owner", "-o", "-"], "--output is only supported with --plan."),
        (["owner", "--plan", "--output", ""], "--output path must not be empty."),
        (["owner", "--plan", "-o", "   "], "--output path must not be empty."),
    ],
    ids=["long-without-plan", "stdout-without-plan", "empty-path", "whitespace-path"],
)
def test_cli_output_validation_errors(args: list[str], expected_error: str) -> None:
    """Invalid --output invocations exit 2 on stderr with empty stdout."""
    with (
        patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run,
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock) as mock_plan,
    ):
        result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2
    assert result.stdout == ""
    assert expected_error in result.stderr
    mock_run.assert_not_awaited()
    mock_plan.assert_not_awaited()


@pytest.mark.parametrize(
    ("extra_repos", "expected_exit_code"),
    [
        ([], 0),
        (
            [
                RepoPlan(
                    repo="my-org/boom",
                    status="failed",
                    error="RuntimeError: boom",
                    duration_seconds=0.11,
                ),
            ],
            1,
        ),
    ],
    ids=["success", "partial-failure"],
)
def test_cli_plan_output_to_file_writes_json_and_keeps_transcript(
    tmp_path: Path,
    extra_repos: list[RepoPlan],
    expected_exit_code: int,
) -> None:
    """--plan -o PATH prints transcript + confirmation and persists indented UTF-8 JSON even on failure."""
    out_file = tmp_path / "nested" / "report.json"
    base_report = _make_sample_plan_report()
    sample_report = base_report.model_copy(update={"repos": [*base_report.repos, *extra_repos]})
    settings = make_settings(gemini_api_key="", github_token="placeholder")
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock, return_value=sample_report),
    ):
        result = CliRunner().invoke(cli, ["my-org", "--plan", "-o", str(out_file)])

    assert result.exit_code == expected_exit_code
    assert "Autonomous Dependency Triage Agent" in result.stdout
    assert f"Wrote plan report to {out_file}" in result.stdout
    raw = out_file.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert PlanReport.model_validate_json(raw) == sample_report


def test_cli_plan_output_to_file_handles_os_error(tmp_path: Path) -> None:
    """OSError while writing --plan JSON prints a concise error on stderr, cleans temp files, and exits 1."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    bad_path = blocker / "plan.json"
    settings = make_settings(gemini_api_key="", github_token="placeholder")
    sample_report = PlanReport(target="my-org")
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock, return_value=sample_report),
    ):
        result = CliRunner().invoke(cli, ["my-org", "--plan", "--output", str(bad_path)])

    assert result.exit_code == 1
    assert "Failed to write plan report" in result.stderr

    # If atomic Path.replace fails after writing the sibling temp file, the temp file is removed.
    target_path = tmp_path / "atomic.json"
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.plan.run_plan", new_callable=AsyncMock, return_value=sample_report),
        patch.object(Path, "replace", side_effect=OSError("disk full")),
    ):
        replace_result = CliRunner().invoke(cli, ["my-org", "--plan", "--output", str(target_path)])

    assert replace_result.exit_code == 1
    assert "disk full" in replace_result.stderr
    assert not target_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("target", "extra_args", "repos", "fail_repo", "repo_visibility", "no_prs_repo", "expected_statuses"),
    [
        ("my-org", [], ["my-org/app"], None, "public", None, ["planned"]),
        ("my-org/app", [], ["my-org/app"], None, "public", None, ["planned"]),
        ("my-org/app", [], ["my-org/app"], None, "public", "my-org/app", ["no_prs"]),
        ("my-org/app", ["--visibility", "private"], ["my-org/app"], None, "public", None, []),
        (
            "my-org",
            ["--log-level", "debug"],
            ["my-org/app", "my-org/boom"],
            "my-org/boom",
            "public",
            None,
            ["planned", "failed"],
        ),
        ("my-org", [], [], None, "public", None, []),
    ],
    ids=[
        "org-scan",
        "single-repo",
        "single-repo-no-prs",
        "single-repo-visibility-mismatch",
        "org-partial-failure-with-debug-logs",
        "empty-org",
    ],
)
def test_cli_plan_output_to_stdout_emits_only_valid_json(
    target: str,
    extra_args: list[str],
    repos: list[str],
    fail_repo: str | None,
    repo_visibility: str,
    no_prs_repo: str | None,
    expected_statuses: list[str],
) -> None:
    """--plan -o - emits strictly valid PlanReport JSON on stdout even with failures and debug logs."""
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.close = AsyncMock()
    mock_client.get_repositories = AsyncMock(return_value=repos)
    mock_client.check_repo_accessible = AsyncMock(
        return_value=RepositoryPayload.model_validate({"name": "app", "visibility": repo_visibility}),
    )

    async def list_prs_side_effect(owner: str, repo_name: str) -> list[PullRequest]:
        full = f"{owner}/{repo_name}"
        if fail_repo == full:
            msg = "rate limited"
            raise RuntimeError(msg)
        if no_prs_repo == full:
            return []
        return [_make_bot_pr(12)]

    mock_client.list_open_prs = AsyncMock(side_effect=list_prs_side_effect)
    # Use a token when filtering by private visibility so pre-flight passes.
    token = "placeholder" if "private" in extra_args else ""
    settings = make_settings(gemini_api_key="", github_token=token)
    mock_status = PrStatus(
        pr_number=12,
        title="bump httpx",
        head_sha="sha-12",
        head_ref="dependabot/pkg-12",
        base_ref="main",
        mergeable=True,
        mergeable_state="clean",
        ci_status="GREEN",
        merge_status="CLEAN",
        checks=[],
    )
    with (
        patch("dependency_director.cli.Settings", return_value=settings),
        patch("dependency_director.plan.GitHubClient", return_value=mock_client),
        patch("dependency_director.plan.check_prs_ci", AsyncMock(return_value=[mock_status])),
    ):
        result = CliRunner().invoke(cli, [target, "--plan", "-o", "-", *extra_args])

    assert result.exit_code == (1 if "failed" in expected_statuses else 0)
    assert "Autonomous Dependency Triage Agent" not in result.stdout
    assert "Plan Summary" not in result.stdout
    assert "Failed planning repository" not in result.stdout
    assert "Skipping" not in result.stdout
    if not token:
        assert "GITHUB_TOKEN is not set" in result.stderr
    report = PlanReport.model_validate(json.loads(result.stdout))
    assert report.target == target
    assert [r.status for r in report.repos] == expected_statuses
    if expected_statuses:
        assert report.duration_seconds is not None and report.duration_seconds >= 0.0
        assert all(r.duration_seconds is not None and r.duration_seconds >= 0.0 for r in report.repos)


@pytest.mark.parametrize("help_flag", ["-h", "--help"])
def test_cli_help_flags_and_context_settings(help_flag: str) -> None:
    """Support -h and --help with max_content_width=100."""
    assert cli.context_settings.get("max_content_width") == 100
    assert "-h" in cli.context_settings.get("help_option_names", ())
    result = CliRunner().invoke(cli, [help_flag])
    assert result.exit_code == 0
    assert "Usage:" in result.stdout
    assert all(len(line) <= 100 for line in result.stdout.splitlines())


def test_cli_version_option() -> None:
    """--version prints the installed dependency-director version and exits 0."""
    expected_version = importlib.metadata.version("dependency-director")
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert f"version {expected_version}" in result.stdout


@pytest.mark.parametrize(
    ("flag", "expected_default_fragment"),
    [
        ("--concurrency", "DEPDIRECTOR_CONCURRENCY or 1"),
        ("--max-attempts", "DEPDIRECTOR_MAX_FIX_ATTEMPTS or 3"),
        ("--review-wait", "DEPDIRECTOR_REVIEW_WAIT or 0"),
        ("--model", f"DEPDIRECTOR_MODEL or {DEFAULT_MODEL}"),
        ("--visibility", "DEPDIRECTOR_VISIBILITY or all"),
        ("--no-sandbox", "DEPDIRECTOR_NO_SANDBOX or false"),
        ("--log-level", "DEPDIRECTOR_LOG_LEVEL or warning"),
    ],
)
def test_cli_settings_backed_options_document_defaults_without_envvar(
    flag: str,
    expected_default_fragment: str,
) -> None:
    """Settings-backed flags document env-var fallbacks via show_default without wiring Click envvar."""
    import click

    param = next(p for p in cli.params if isinstance(p, click.Option) and flag in p.opts)
    assert param.envvar is None
    assert param.show_default == expected_default_fragment
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert expected_default_fragment in result.stdout


def test_cli_help_groups_and_orders_options() -> None:
    """--help renders options in four named sections without an ungrouped Options fallback."""
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    output = result.stdout

    assert "\nOptions:\n" not in output

    expected_markers = [
        "\nRun:\n",
        "  --plan",
        "  -o, --output",
        "  -d, --dry-run",
        "  --visibility",
        "  -c, --concurrency",
        "\nPull requests:\n",
        "  -a, --auto-merge",
        "  -v, --verify-all",
        "  --standalone-fix",
        "  --fix-base",
        "  -w, --review-wait",
        "\nAgent:\n",
        "  --model",
        "  -H, --hint",
        "  -m, --max-attempts",
        "  --no-sandbox",
        "\nGeneral:\n",
        "  --log-level",
        "  --version",
        "  -h, --help",
    ]
    positions = [output.index(marker) for marker in expected_markers]
    assert positions == sorted(positions)
    normalized = " ".join(output.split())
    assert "private and org-internal require GITHUB_TOKEN" in normalized
    assert "untouched green PRs merge by default unless --dry-run is set" in normalized


def test_cli_all_options_assigned_to_help_group() -> None:
    """Every Click option on the root CLI must belong to an explicit section in _OPTION_GROUPS."""
    import click

    from dependency_director.cli import _OPTION_GROUPS

    grouped_flags = {flag for _, flags in _OPTION_GROUPS for flag in flags}
    with click.Context(cli) as ctx:
        for param in cli.get_params(ctx):
            if isinstance(param, click.Argument):
                continue
            assert any(opt in grouped_flags for opt in param.opts), f"Ungrouped CLI option: {param.opts}"


def test_grouped_command_fallback_renders_ungrouped_options() -> None:
    """Options omitted from option_groups appear in fallback Options while hidden flags stay hidden."""
    import click

    from dependency_director.cli import _GroupedCommand

    class _PartialGroupedCommand(_GroupedCommand):
        option_groups = (("Run", ("--alpha",)),)

    @click.command(cls=_PartialGroupedCommand)
    @click.option("--alpha", is_flag=True, help="Alpha flag.")
    @click.option("--beta", is_flag=True, help="Beta flag.")
    @click.option("--secret", is_flag=True, hidden=True, help="Hidden flag.")
    def _sample(alpha: bool, beta: bool, secret: bool) -> None:
        del alpha, beta, secret

    result = CliRunner().invoke(_sample, ["--help"])
    assert result.exit_code == 0
    assert "\nRun:\n" in result.stdout
    assert "\nOptions:\n" in result.stdout
    assert "--alpha" in result.stdout
    assert "--beta" in result.stdout
    assert "--secret" not in result.stdout
    assert result.stdout.index("--alpha") < result.stdout.index("\nOptions:\n") < result.stdout.index("--beta")

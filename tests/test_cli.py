"""Tests for the dependency-director command-line interface."""

import json
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from click.testing import CliRunner
from rich.console import Console
from rich.theme import Theme

from dependency_director.config import Settings
from dependency_director.github_client import GitHubNotFoundError
from dependency_director.main import (
    GITHUB_HOSTS,
    _build_agent_prompt,
    _check_sandbox_requirements,
    _validate_repo_accessibility,
    cli,
    print_banner,
)
from dependency_director.render import _BANNER_MIN_WIDTH, _format_error
from dependency_director.schemas import PullRequest, RepositoryPayload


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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_model_option(mock_run_agent: MagicMock) -> None:
    """Verify CLI execution with explicit --model flag."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False
        mock_settings.model = "gemini-helium"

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_owner_only(mock_run_agent: MagicMock) -> None:
    """Verify CLI execution when provided with an owner-only target."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 2
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        mock_settings.owner = None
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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False
        mock_settings.owner = None

        result = runner.invoke(cli, [foreign_target])

        assert result.exit_code != 0
        # Say which hosts would have worked, rather than just "invalid".
        assert all(host in result.output for host in GITHUB_HOSTS)
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_no_target_uses_env(mock_run_agent: MagicMock) -> None:
    """Verify CLI falls back to the owner environment variable if target is omitted."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_no_target_no_env_errors(mock_run_agent: MagicMock) -> None:
    """Verify CLI returns an error when neither target nor environment owner is set."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = ""
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0

        result = runner.invoke(cli, [])

        assert result.exit_code != 0
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_all_overrides(mock_run_agent: MagicMock) -> None:
    """Verify CLI successfully overrides default configuration with command-line flags."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_short_flags_overrides(mock_run_agent: MagicMock) -> None:
    """Verify CLI successfully overrides default configuration with short command-line flags."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


# ============================================================
# CLI edge cases
# ============================================================


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_target_trailing_slash_rejected(mock_run_agent: MagicMock) -> None:
    """Verify CLI rejects target strings containing a trailing slash."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0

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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 7
        mock_settings.no_sandbox = False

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
            settings=mock_settings,
            _sandbox_validated=True,
        )


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_print_banner(_mock_run_agent: MagicMock) -> None:
    """Verify CLI prints the startup banner as part of its execution."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0

        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        assert "Autonomous Dependency Triage Agent" in result.output


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_hint_passed_to_run_agent(mock_run_agent: MagicMock) -> None:
    """Verify CLI passes a user-provided hint directly to the agent run function."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0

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
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0

        result = runner.invoke(cli, [])

        assert result.exit_code == 0
        mock_run_agent.assert_called_once()
        call_args = mock_run_agent.call_args[0]
        # hint should not be in positional args (it's passed as keyword or last positional)
        assert call_args[-1] is None or call_args[-1] == 0


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_not_available_exits(mock_run_agent: MagicMock) -> None:
    """Verify CLI exits with an error when srt is missing and sandboxing is active."""
    runner = CliRunner()
    with (
        patch("dependency_director.main.Settings") as mock_settings_cls,
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value=None),
    ):
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        result = runner.invoke(cli, [])

        assert result.exit_code != 0
        assert "sandbox-runtime (srt) is not available" in result.output
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_not_available_but_no_sandbox_allowed(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI runs successfully when srt is missing but sandboxing is bypassed."""
    runner = CliRunner()
    with (
        patch("dependency_director.main.Settings") as mock_settings_cls,
        patch("dependency_director.main.is_srt_available", return_value=False),
    ):
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        result = runner.invoke(cli, ["--no-sandbox"])

        assert result.exit_code == 0
        assert "Running in --no-sandbox mode" in result.output
        mock_run_agent.assert_called_once()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_installed_but_missing_ripgrep_on_linux(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI exits when running on Linux with srt but missing ripgrep."""
    runner = CliRunner()
    with (
        patch("dependency_director.main.Settings") as mock_settings_cls,
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value="/path/to/srt"),
        patch("sys.platform", "linux"),
        patch("dependency_director.main.is_ripgrep_available", return_value=False),
    ):
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        result = runner.invoke(cli, [])

        assert result.exit_code != 0
        assert "ripgrep (rg) is missing" in result.output
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_srt_installed_but_not_functioning(
    mock_run_agent: MagicMock,
) -> None:
    """Verify CLI exits when srt is installed but fails to execute commands."""
    runner = CliRunner()
    with (
        patch("dependency_director.main.Settings") as mock_settings_cls,
        patch("dependency_director.main.is_srt_available", return_value=False),
        patch("shutil.which", return_value="/path/to/srt"),
        patch("sys.platform", "darwin"),
    ):
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        result = runner.invoke(cli, [])

        assert result.exit_code != 0
        assert "installed but not functioning properly" in result.output
        mock_run_agent.assert_not_called()


@patch("dependency_director.main.run_agent", new_callable=AsyncMock)
def test_cli_verify_all_with_no_sandbox_rejected(mock_run_agent: MagicMock) -> None:
    """Verify CLI rejects running in verify-all mode if sandboxing is disabled."""
    runner = CliRunner()
    with patch("dependency_director.main.Settings") as mock_settings_cls:
        mock_settings = mock_settings_cls.return_value
        mock_settings.owner = "test-owner"
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False

        result = runner.invoke(cli, ["--verify-all", "--no-sandbox"])

        assert result.exit_code != 0
        assert "verify-all is not allowed in --no-sandbox mode" in result.output.lower()
        mock_run_agent.assert_not_called()


def test_cli_exposes_fix_base_flag() -> None:
    """--fix-base must be discoverable and describe its blast radius."""
    result = CliRunner().invoke(cli, ["--help"])
    assert "--fix-base" in result.output
    assert "separate PR" in result.output


def test_cli_fix_base_defaults_to_off() -> None:
    """An agent opening PRs unrelated to any dependency update must be opted into."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        CliRunner().invoke(cli, ["owner/repo", "--dry-run"])
    assert mock_run.call_args.kwargs["fix_base"] is False


def test_cli_fix_base_reaches_run_agent() -> None:
    """The flag must actually thread through, not just exist in --help."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        CliRunner().invoke(cli, ["owner/repo", "--dry-run", "--fix-base"])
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
        ([], 1, 0),
        (["--no-sandbox"], 0, 1),
    ],
    ids=["sandboxed", "no-sandbox"],
)
def test_cli_runs_startup_checks_once(
    github_token: str,
    extra_args: list[str],
    expected_srt_calls: int,
    expected_no_sandbox_warnings: int,
) -> None:
    """Verify invoking cli loads Settings and runs sandbox checks (and warnings) only once."""
    runner = CliRunner()
    with (
        patch("dependency_director.main.Settings") as mock_settings_cls,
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
        mock_settings = mock_settings_cls.return_value
        mock_settings.concurrency = 1
        mock_settings.max_fix_attempts = 3
        mock_settings.review_wait = 0
        mock_settings.no_sandbox = False
        mock_settings.vertex = False
        mock_settings.gemini_api_key = "placeholder-key"
        mock_settings.github_token = github_token
        mock_settings.visibility = "all"

        result = runner.invoke(cli, ["test-owner/some-repo", "--dry-run", *extra_args])

        assert result.exit_code == 0
        assert mock_settings_cls.call_count == 1
        assert mock_check_sandbox.call_count == 1
        assert mock_srt.call_count == expected_srt_calls
        assert result.output.count("Running in --no-sandbox mode") == expected_no_sandbox_warnings
        assert mock_settings.no_sandbox is bool(expected_no_sandbox_warnings)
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
    """Verify _format_error includes the exception class and avoids blank trailing colons."""
    assert _format_error(exc) == expected


def test_print_banner_responsive_width() -> None:
    """Use compact header below _BANNER_MIN_WIDTH and full ASCII art at or above it."""
    theme = Theme({"banner": "bold cyan", "status": "cyan"})
    for width in (80, _BANNER_MIN_WIDTH - 1):
        narrow = Console(width=width, record=True, no_color=True, highlight=False, theme=theme)
        with patch("dependency_director.main.console", narrow):
            print_banner()
        narrow_out = narrow.export_text()
        assert "dependency-director — Autonomous Dependency Triage Agent" in narrow_out
        assert "/_____/" not in narrow_out
        assert all(len(line) <= width for line in narrow_out.splitlines())

    for width in (_BANNER_MIN_WIDTH, 120):
        wide = Console(width=width, record=True, no_color=True, highlight=False, theme=theme)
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
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        result = CliRunner().invoke(cli, ["owner", "--visibility", raw_value])
    assert result.exit_code == 0
    assert mock_run.call_args.kwargs["visibility"] == expected


def test_cli_visibility_rejects_invalid_choice() -> None:
    """Invalid --visibility values exit with a Click usage error (code 2)."""
    with patch("dependency_director.main.run_agent", new_callable=AsyncMock) as mock_run:
        result = CliRunner().invoke(cli, ["owner", "--visibility", "bogus"])
    assert result.exit_code == 2
    mock_run.assert_not_called()

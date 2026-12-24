"""Tests for settings and repository configurations in dependency-director."""

import json
import logging
import tempfile
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.antigravity import types
from google.antigravity.hooks import hooks, policy
from google.antigravity.types import BuiltinTools
from pydantic import SecretStr, ValidationError

from dependency_director import main
from dependency_director.config import (
    DEFAULT_BOTS,
    DEFAULT_CACHE_DIR,
    BotConfig,
    LogLimits,
    OutputLimits,
    Settings,
    format_validation_error,
    get_dry_run_policies,
    get_safety_policies,
)
from dependency_director.github_client import GitHubClient
from dependency_director.main import (
    PROJECT_ROOT,
    SKILLS_PATH,
    _check_open_bot_prs,
    run_agent_for_repo,
)
from dependency_director.schemas import PullRequest

from .conftest import AsyncFSHelper, make_settings


def _load_settings(**overrides: Any) -> Settings:
    """Instantiate Settings strictly from process env/overrides without reading local .env."""
    return Settings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    (
        "env_vars",
        "expected_concurrency",
        "expected_max_attempts",
        "expected_gemini_key",
        "expected_github_token",
        "expected_srt_settings",
        "expected_model",
    ),
    [
        (
            {
                "DEPDIRECTOR_CONCURRENCY": "4",
                "DEPDIRECTOR_MAX_FIX_ATTEMPTS": "5",
                "GEMINI_API_KEY": "test-gemini-key",
                "GITHUB_TOKEN": "test-github-key",
                "DEPDIRECTOR_SRT_SETTINGS": "/path/to/custom.json",
                "DEPDIRECTOR_MODEL": "gemini-3.6-pro",
            },
            4,
            5,
            "test-gemini-key",
            "test-github-key",
            "/path/to/custom.json",
            "gemini-3.6-pro",
        ),
        ({}, 1, 3, "", "", "", "gemini-helium"),
    ],
)
def test_settings_loading(
    monkeypatch: pytest.MonkeyPatch,
    env_vars: dict[str, str],
    expected_concurrency: int,
    expected_max_attempts: int,
    expected_gemini_key: str,
    expected_github_token: str,
    expected_srt_settings: str,
    expected_model: str,
) -> None:
    """Verify configuration settings load correctly from default values and file."""
    monkeypatch.delenv("DEPDIRECTOR_CONCURRENCY", raising=False)
    monkeypatch.delenv("DEPDIRECTOR_MAX_FIX_ATTEMPTS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("DEPDIRECTOR_SRT_SETTINGS", raising=False)
    monkeypatch.delenv("DEPDIRECTOR_MODEL", raising=False)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    settings = _load_settings()
    assert settings.concurrency == expected_concurrency
    assert settings.max_fix_attempts == expected_max_attempts
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert isinstance(settings.github_token, SecretStr)
    assert settings.gemini_api_key.get_secret_value() == expected_gemini_key
    assert settings.github_token.get_secret_value() == expected_github_token
    assert settings.srt_settings == expected_srt_settings
    assert settings.model == expected_model


def test_settings_invalid_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify validation errors are raised for incorrect configuration value types."""
    monkeypatch.setenv("DEPDIRECTOR_CONCURRENCY", "not-an-int")

    with pytest.raises(ValidationError):
        _load_settings()


@pytest.mark.parametrize("value", ["0", "-1", "-100"])
def test_settings_concurrency_rejects_non_positive(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """Concurrency=0 would deadlock asyncio.Semaphore; negative values are also invalid."""
    monkeypatch.setenv("DEPDIRECTOR_CONCURRENCY", value)
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_concurrency_accepts_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrency=1 (the minimum) must be accepted."""
    monkeypatch.setenv("DEPDIRECTOR_CONCURRENCY", "1")
    assert _load_settings().concurrency == 1


@pytest.mark.parametrize(
    ("env_var", "invalid_value"),
    [
        ("DEPDIRECTOR_MAX_FIX_ATTEMPTS", "0"),
        ("DEPDIRECTOR_MAX_FIX_ATTEMPTS", "-1"),
        ("DEPDIRECTOR_REVIEW_WAIT", "-1"),
    ],
)
def test_settings_rejects_out_of_bounds_attempts_and_review_wait(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    invalid_value: str,
) -> None:
    """Verify max_fix_attempts >= 1 and review_wait >= 0 constraints are enforced."""
    monkeypatch.setenv(env_var, invalid_value)
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_empty_bots_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty bots list silently disables all PR processing; reject it early."""
    monkeypatch.setenv("DEPDIRECTOR_BOTS", "[]")
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_output_limits_default_to_the_documented_values() -> None:
    """Verify the output caps default to what the README and .env.template state."""
    assert _load_settings().output_limits == OutputLimits(max_lines=200, max_chars=24000)


def test_settings_output_limits_are_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both caps can be overridden from the environment, including to 0."""
    monkeypatch.setenv("DEPDIRECTOR_MAX_OUTPUT_LINES", "0")
    monkeypatch.setenv("DEPDIRECTOR_MAX_OUTPUT_CHARS", "5000")
    assert _load_settings().output_limits == OutputLimits(max_lines=0, max_chars=5000)


@pytest.mark.parametrize("var", ["DEPDIRECTOR_MAX_OUTPUT_LINES", "DEPDIRECTOR_MAX_OUTPUT_CHARS"])
def test_settings_output_limits_reject_negative(monkeypatch: pytest.MonkeyPatch, var: str) -> None:
    """Verify a negative cap is rejected rather than silently slicing backwards."""
    monkeypatch.setenv(var, "-1")
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_log_limits_default_to_the_documented_values() -> None:
    """Verify the CI-log caps default to what the README and .env.template state."""
    assert _load_settings().log_limits == LogLimits(max_failed_jobs=3, tail_lines=50)


def test_settings_log_limits_are_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a repo whose failures need more context can raise both caps."""
    monkeypatch.setenv("DEPDIRECTOR_MAX_FAILED_JOBS", "8")
    monkeypatch.setenv("DEPDIRECTOR_WORKFLOW_LOG_TAIL_LINES", "200")
    assert _load_settings().log_limits == LogLimits(max_failed_jobs=8, tail_lines=200)


@pytest.mark.parametrize(
    "var",
    ["DEPDIRECTOR_MAX_FAILED_JOBS", "DEPDIRECTOR_WORKFLOW_LOG_TAIL_LINES"],
)
def test_settings_log_limits_reject_zero_and_below(monkeypatch: pytest.MonkeyPatch, var: str) -> None:
    """Verify a cap of 0 is rejected: it would fetch logs and then return none of them."""
    monkeypatch.setenv(var, "0")
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_cache_dir_defaults_outside_any_workspace() -> None:
    """Verify the package cache defaults to a shared path the workspace cleanup cannot reach."""
    cache_dir = _load_settings().cache_dir
    assert cache_dir == DEFAULT_CACHE_DIR
    assert not Path(cache_dir).name.startswith("dependency-director-workspace")
    assert Path(cache_dir).parent == Path(tempfile.gettempdir())


def test_settings_cache_dir_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the shared package cache location can be overridden from the environment."""
    monkeypatch.setenv("DEPDIRECTOR_CACHE_DIR", "/tmp/custom-depdirector-cache")
    assert _load_settings().cache_dir == "/tmp/custom-depdirector-cache"


@pytest.mark.parametrize(
    ("env_var", "field_name"),
    [
        ("DEPDIRECTOR_CACHE_DIR", "cache_dir"),
        ("DEPDIRECTOR_MODEL", "model"),
    ],
)
@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
def test_settings_rejects_blank_cache_dir_and_model(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    field_name: str,
    blank_value: str,
) -> None:
    """Verify blank or whitespace-only cache_dir and model values fail validation."""
    settings = _load_settings()
    with pytest.raises(ValidationError):
        setattr(settings, field_name, blank_value)

    monkeypatch.setenv(env_var, blank_value)
    with pytest.raises(ValidationError):
        _load_settings()


@pytest.mark.parametrize(
    ("env_var", "field_name", "raw", "expected"),
    [
        ("DEPDIRECTOR_CACHE_DIR", "cache_dir", "  /tmp/cache-dir  ", "/tmp/cache-dir"),
        ("DEPDIRECTOR_MODEL", "model", "  gemini-3.6-pro  ", "gemini-3.6-pro"),
    ],
)
def test_settings_strips_cache_dir_and_model(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    field_name: str,
    raw: str,
    expected: str,
) -> None:
    """Verify cache_dir and model strip surrounding whitespace."""
    monkeypatch.setenv(env_var, raw)
    assert getattr(_load_settings(), field_name) == expected


@pytest.mark.parametrize(
    ("author", "rebase_command"),
    [
        ("", "@bot rebase"),
        ("   ", "@bot rebase"),
        ("bot[bot]", ""),
        ("bot[bot]", "   "),
    ],
)
def test_bot_config_rejects_blank_fields(author: str, rebase_command: str) -> None:
    """Verify BotConfig rejects empty or whitespace-only author and rebase_command."""
    with pytest.raises(ValidationError):
        BotConfig(author=author, rebase_command=rebase_command)


def test_bot_config_strips_whitespace_and_is_frozen() -> None:
    """Verify BotConfig strips surrounding whitespace and prevents mutation."""
    bot = BotConfig(author="  custom[bot]  ", rebase_command="  @custom rebase  ")
    assert bot.author == "custom[bot]"
    assert bot.rebase_command == "@custom rebase"
    with pytest.raises(ValidationError):
        setattr(bot, "author", "other[bot]")  # noqa: B010


def test_make_settings_ignores_ambient_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify make_settings isolates tests from ambient env vars while still validating."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("DEPDIRECTOR_NO_SANDBOX", "true")
    monkeypatch.setenv("DEPDIRECTOR_VISIBILITY", "private")
    monkeypatch.setenv("DEPDIRECTOR_MODEL", "custom-model")

    settings = make_settings()
    assert settings.vertex is False
    assert settings.no_sandbox is False
    assert settings.visibility == "all"
    assert settings.model == "gemini-helium"

    with pytest.raises(ValidationError):
        make_settings(concurrency=0)


def test_default_bots_is_immutable_tuple_and_settings_gets_fresh_list() -> None:
    """Verify DEFAULT_BOTS cannot be mutated and Settings.bots receives an independent copy."""
    assert isinstance(DEFAULT_BOTS, tuple)
    s1 = _load_settings()
    s2 = _load_settings()
    assert isinstance(s1.bots, list)
    assert s1.bots is not s2.bots
    s1.bots.append(BotConfig(author="extra[bot]", rebase_command="@extra rebase"))
    assert len(s2.bots) == 2


def test_settings_secrets_mask_and_truthiness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SecretStr fields mask values in repr/str and preserve bool truthiness."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    secret_gemini = "super-secret-gemini-value"
    secret_github = "super-secret-github-value"
    empty = _load_settings()
    assert not empty.gemini_api_key
    assert not empty.github_token

    populated = make_settings(gemini_api_key=secret_gemini, github_token=secret_github)
    assert populated.gemini_api_key
    assert populated.github_token
    assert secret_gemini not in repr(populated)
    assert secret_github not in repr(populated)
    assert secret_gemini not in str(populated.gemini_api_key)
    assert secret_github not in str(populated.github_token)


def test_settings_config_hardening_and_error_redaction() -> None:
    """Verify SettingsConfigDict hardening flags and that validation errors hide input values."""
    cfg = Settings.model_config
    assert cfg.get("validate_by_name") is True
    assert cfg.get("validate_assignment") is True
    assert cfg.get("hide_input_in_errors") is True
    assert cfg.get("env_prefix") == "DEPDIRECTOR_"

    bad_secret_value = "secret-token-never-print-me"
    with pytest.raises(ValidationError) as exc_info:
        _load_settings(concurrency=bad_secret_value)
    assert bad_secret_value not in str(exc_info.value)
    assert bad_secret_value not in format_validation_error(exc_info.value)

    settings = _load_settings()
    with pytest.raises(ValidationError):
        settings.concurrency = 0


def test_settings_visibility_defaults_to_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DEPDIRECTOR_VISIBILITY defaults to 'all' when unset."""
    monkeypatch.delenv("DEPDIRECTOR_VISIBILITY", raising=False)
    assert _load_settings().visibility == "all"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("all", "all"),
        (" PUBLIC ", "public"),
        ("Private", "private"),
        ("INTERNAL", "internal"),
    ],
)
def test_settings_visibility_normalizes_env_value(
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    expected: str,
) -> None:
    """Verify DEPDIRECTOR_VISIBILITY strips whitespace and lowercases values."""
    monkeypatch.setenv("DEPDIRECTOR_VISIBILITY", raw)
    assert _load_settings().visibility == expected


@pytest.mark.parametrize("invalid_value", ["", "   ", "secret"])
def test_settings_visibility_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: str,
) -> None:
    """Verify blank and unknown DEPDIRECTOR_VISIBILITY values fail loudly."""
    monkeypatch.setenv("DEPDIRECTOR_VISIBILITY", invalid_value)
    with pytest.raises(ValidationError):
        _load_settings()


def test_settings_log_level_defaults_to_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DEPDIRECTOR_LOG_LEVEL defaults to 'warning' when unset."""
    monkeypatch.delenv("DEPDIRECTOR_LOG_LEVEL", raising=False)
    assert Settings(_env_file=None).log_level == "warning"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("debug", "debug"),
        (" INFO ", "info"),
        ("Warning", "warning"),
        ("ERROR", "error"),
    ],
)
def test_settings_log_level_normalizes_env_value(
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    expected: str,
) -> None:
    """Verify DEPDIRECTOR_LOG_LEVEL strips whitespace and lowercases values."""
    monkeypatch.setenv("DEPDIRECTOR_LOG_LEVEL", raw)
    assert Settings(_env_file=None).log_level == expected


@pytest.mark.parametrize("invalid_value", ["", "   ", "verbose"])
def test_settings_log_level_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: str,
) -> None:
    """Verify blank and unknown DEPDIRECTOR_LOG_LEVEL values fail loudly."""
    monkeypatch.setenv("DEPDIRECTOR_LOG_LEVEL", invalid_value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.asyncio
async def test_repo_without_bot_prs_skips_workspace_and_sandbox_setup(
    mock_agent_class: MagicMock,
    mock_list_open_prs: MagicMock,
    github_token: str,
) -> None:
    """Verify a repo with no bot PRs costs no workspace, no sandbox, and no agent spawn."""
    mock_list_open_prs.side_effect = None
    mock_list_open_prs.return_value = []
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    with (
        patch("dependency_director.main.create_run_command_tool") as mock_run_command_tool,
        patch("dependency_director.main.tempfile.mkdtemp") as mock_mkdtemp,
    ):
        await run_agent_for_repo(
            repo="test-owner/test-repo",
            settings=settings,
            max_attempts=3,
        )
    mock_mkdtemp.assert_not_called()
    mock_run_command_tool.assert_not_called()
    mock_agent_class.assert_not_called()


@pytest.mark.asyncio
async def test_run_agent_for_repo_passes_cache_dir_to_sandbox(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """Verify the configured shared cache directory reaches the sandboxed command tool."""
    _ = mock_agent_class
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    settings.cache_dir = "/tmp/custom-depdirector-cache"
    with patch("dependency_director.main.create_run_command_tool") as mock_run_command_tool:
        await run_agent_for_repo(
            repo="test-owner/test-repo",
            settings=settings,
            max_attempts=3,
            dry_run=True,
        )
    mock_run_command_tool.assert_called_once()
    assert mock_run_command_tool.call_args.kwargs["cache_dir"] == "/tmp/custom-depdirector-cache"


def test_safety_policy_structure() -> None:
    """Verify that the safety policy configuration conforms to the required schema."""
    policies = get_safety_policies()
    assert len(policies) == 1
    assert policies[0].tool == "*"


@pytest.mark.asyncio
async def test_safety_policies_enforcement() -> None:
    """Integration test: compiled policies correctly evaluate ToolCall objects."""
    policies = get_safety_policies()
    hook = policy.enforce(policies)
    ctx = hooks.HookContext()
    safe = types.ToolCall(name="run_command", args={"command_line": "uv run pytest"})
    assert (await hook.run(ctx, safe)).allow is True
    injected = types.ToolCall(name="run_command", args={"command_line": "npm test; rm -rf /"})
    assert (await hook.run(ctx, injected)).allow is True
    allowed = types.ToolCall(name="run_command", args={"command_line": "echo hello"})
    assert (await hook.run(ctx, allowed)).allow is True


def test_dry_run_policies_enforcement() -> None:
    """Verify that dry-run configuration policies are correctly enforced."""
    policies = get_dry_run_policies()
    names = [p.name for p in policies]
    assert "dry_run_block_push" in names
    block_push = next(p for p in policies if p.name == "dry_run_block_push")
    assert block_push.when({"CommandLine": "git push origin main"}) is True
    assert block_push.when({"command_line": "git push origin main"}) is True
    assert block_push.when({"CommandLine": "git status"}) is False
    assert block_push.when({"command_line": "git status"}) is False


@pytest.mark.asyncio
async def test_agent_config_includes_skills_path(
    mock_agent_class: MagicMock,
    async_fs: type[AsyncFSHelper],
    github_token: str,
) -> None:
    """Verify that the generated agent configuration contains the correct skills path."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    mock_agent_instance = mock_agent_class.return_value
    mock_response = AsyncMock()
    mock_response.text.return_value = "Triage completed successfully."
    mock_agent_instance.chat = AsyncMock(return_value=mock_response)
    mock_usage = mock_agent_instance.conversation.total_usage
    mock_usage.prompt_token_count = 100
    mock_usage.cached_content_token_count = 0
    mock_usage.candidates_token_count = 50
    mock_usage.thoughts_token_count = 10
    mock_usage.total_token_count = 160
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    mock_agent_class.assert_called_once()
    config_passed = mock_agent_class.call_args[1]["config"]
    assert hasattr(config_passed, "skills_paths")
    assert len(config_passed.skills_paths) == 1
    skills_dir = config_passed.skills_paths[0]
    assert ".agents/skills" in skills_dir
    assert await async_fs.exists(skills_dir), f"Skills directory {skills_dir} does not exist"
    skill_folder = Path(skills_dir) / "code-review-and-quality"
    assert skill_folder.exists(), f"Skill folder {skill_folder} does not exist"
    skill_file = skill_folder / "SKILL.md"
    assert skill_file.exists(), f"Skill definition file {skill_file} does not exist"


@pytest.mark.asyncio
async def test_agent_spawn_status_output(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify that agent spawning status output includes model and mode info."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    mock_agent_instance = mock_agent_class.return_value
    mock_response = AsyncMock()
    mock_response.text.return_value = "Done."
    mock_agent_instance.chat = AsyncMock(return_value=mock_response)

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        model="gemini-helium",
    )
    captured = capsys.readouterr()
    assert "test-owner/test-repo  (gemini-helium · Developer API · dry-run)" in captured.out


@pytest.mark.parametrize(
    ("env_var", "value", "expected_attr", "expected_val"),
    [
        ("DEPDIRECTOR_OWNER", "my-org", "owner", "my-org"),
        ("DEPDIRECTOR_REVIEW_WAIT", "10", "review_wait", 10),
        ("DEPDIRECTOR_MODEL", "gemini-3.6-pro", "model", "gemini-3.6-pro"),
    ],
)
def test_settings_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    value: str,
    expected_attr: str,
    expected_val: Any,
) -> None:
    """Verify configuration settings can be overridden by environment variables."""
    monkeypatch.setenv(env_var, value)
    settings = _load_settings()
    assert getattr(settings, expected_attr) == expected_val


def test_dry_run_git_push_substring() -> None:
    """Verify dry-run policy allows git push dry-run sub-commands."""
    policies = get_dry_run_policies()
    block_push = next(p for p in policies if p.name == "dry_run_block_push")
    assert block_push.when({"command_line": "git push origin main"}) is True
    assert block_push.when({"command_line": "git pushup"}) is False
    assert block_push.when({"command_line": "git pull"}) is False
    assert block_push.when({"command_line": "git -C dir push"}) is True


@pytest.mark.parametrize(
    ("command_line", "blocked"),
    [
        # --- Plain invocations ---
        ("git push origin main", True),
        ("git push origin pr-90:dependabot/pip/ty-0.0.64", True),
        ("/usr/bin/git push origin main", True),
        ("git -C dir push", True),
        ("git -c user.name=x push origin main", True),
        # --- env(1) wrappers: the form the system instructions tell the agent to use ---
        ("env GIT_TERMINAL_PROMPT=0 git push origin main", True),
        ("env -u SSH_AUTH_SOCK git push origin main", True),
        ("env -- git push origin main", True),
        ("/usr/bin/env GIT_TERMINAL_PROMPT=0 git push origin main", True),
        ("env env git push origin main", True),
        ("env FOO=1 env BAR=2 git push origin main", True),
        # --- Bare KEY=val prefixes ---
        ("GIT_AUTHOR_NAME=x git push origin main", True),
        ("A=1 B=2 git push origin main", True),
        # --- Compound commands where git is not the leading token ---
        ("ls && git push origin main", True),
        ("git status && git push origin main", True),
        ("uv run pytest || git push origin main", True),
        ("git add -A && env FOO=1 git push origin main", True),
        # --- Must stay allowed ---
        ("git status", False),
        ("git pull", False),
        ("git pushup", False),
        ("git fetch origin pull/90/head:pr-90", False),
        ("git merge origin/main", False),
        ("echo push", False),
        ("env FOO=bar uv sync", False),
        ("uv run pytest && ruff check .", False),
        ("git commit -m push", False),
        ("env FOO=push git status", False),
        ("", False),
    ],
)
def test_dry_run_push_guard_resists_wrappers(command_line: str, *, blocked: bool) -> None:
    """Verify the dry-run push guard cannot be evaded by env or compound wrappers.

    The agent is instructed to prefix commands with ``env KEY=val`` (see
    ``get_system_instructions``), so a guard that only inspects ``argv[0]``
    would let real pushes through during a dry run.
    """
    block_push = next(p for p in get_dry_run_policies() if p.name == "dry_run_block_push")
    assert block_push.when({"command_line": command_line}) is blocked


def test_dry_run_push_guard_covers_both_arg_spellings() -> None:
    """Verify the guard reads both 'command_line' and legacy 'CommandLine' args."""
    block_push = next(p for p in get_dry_run_policies() if p.name == "dry_run_block_push")
    assert block_push.when({"CommandLine": "env FOO=1 git push origin main"}) is True
    assert block_push.when({}) is False


def test_dry_run_push_guard_applies_to_sandboxed_tool() -> None:
    """Verify the sandboxed runner is guarded identically to the builtin runner."""
    policies = get_dry_run_policies()
    sandboxed = next(p for p in policies if p.name == "dry_run_block_push_sandboxed")
    assert sandboxed.when({"command_line": "env FOO=1 git push origin main"}) is True
    assert sandboxed.when({"command_line": "git status"}) is False


def test_dry_run_push_guard_handles_unparseable_quoting() -> None:
    """Verify an unbalanced quote fails closed when it mentions a push."""
    block_push = next(p for p in get_dry_run_policies() if p.name == "dry_run_block_push")
    assert block_push.when({"command_line": 'git push origin "unclosed'}) is True


@pytest.mark.asyncio
async def test_workspace_isolated_and_cleaned_up(
    mock_agent_class: MagicMock,
    async_fs: type[AsyncFSHelper],
    github_token: str,
) -> None:
    """Verify run_agent_for_repo uses a unique workspace, preserves siblings, and cleans up on exit."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    repo = "test-owner/test-repo"
    other_workspace = tempfile.mkdtemp(prefix="dd-")
    sibling_file = str(Path(other_workspace) / "in-use.txt")
    await async_fs.write_text(sibling_file, "active run")
    created_workspaces: list[str] = []
    real_mkdtemp = tempfile.mkdtemp

    def tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        ws = str(real_mkdtemp(*args, **kwargs))
        created_workspaces.append(ws)
        return ws

    try:
        with patch("dependency_director.main.tempfile.mkdtemp", side_effect=tracking_mkdtemp):
            await run_agent_for_repo(
                repo=repo,
                settings=settings,
                max_attempts=3,
                dry_run=False,
                auto_merge=False,
                verify_all=False,
                standalone_fix=False,
                review_wait=0,
            )
        _ = mock_agent_class
        assert len(created_workspaces) == 1
        assert created_workspaces[0] != other_workspace
        assert not await async_fs.exists(created_workspaces[0])
        assert await async_fs.exists(sibling_file)
    finally:
        await async_fs.unlink(sibling_file)
        await async_fs.rmdir(other_workspace)


def test_bot_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default configuration values for automated bot setups."""
    monkeypatch.delenv("DEPDIRECTOR_BOTS", raising=False)
    settings = _load_settings()
    assert len(settings.bots) == 2
    authors = [b.author for b in settings.bots]
    assert "dependabot[bot]" in authors
    assert "renovate[bot]" in authors
    rebase_cmds = {b.author: b.rebase_command for b in settings.bots}
    assert rebase_cmds["dependabot[bot]"] == "@dependabot rebase"
    assert rebase_cmds["renovate[bot]"] == "@renovatebot rebase"


def test_bot_config_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bot settings can be overridden using environment variables."""
    custom = [{"author": "custom[bot]", "rebase_command": "@custom rebase"}]
    monkeypatch.setenv("DEPDIRECTOR_BOTS", json.dumps(custom))
    settings = _load_settings()
    assert len(settings.bots) == 1
    assert settings.bots[0].author == "custom[bot]"
    assert settings.bots[0].rebase_command == "@custom rebase"


def test_default_bots_constant() -> None:
    """Verify the predefined list of default bot configurations is correct."""
    assert len(DEFAULT_BOTS) == 2
    assert DEFAULT_BOTS[0].author == "dependabot[bot]"
    assert DEFAULT_BOTS[1].author == "renovate[bot]"


@pytest.mark.asyncio
async def test_agent_config_vertex_fields(mock_agent_class: MagicMock, github_token: str) -> None:
    """Verify that Vertex AI settings are passed through to LocalAgentConfig."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="",
        vertex=True,
        google_cloud_project="my-project",
        google_cloud_location="us-central1",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.vertex is True
    assert config_passed.project == "my-project"
    assert config_passed.location == "us-central1"


@pytest.mark.asyncio
async def test_agent_config_no_vertex_excludes_project(mock_agent_class: MagicMock, github_token: str) -> None:
    """When vertex=False, project/location must NOT be passed even if env vars are set."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    settings.vertex = False
    settings.google_cloud_project = "stale-project-from-env"
    settings.google_cloud_location = "us-central1"
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.vertex is not True
    assert config_passed.project is None
    assert config_passed.location is None


@pytest.mark.asyncio
async def test_agent_workspaces_exclude_our_own_source_tree(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """The workspace list bounds the file tools, so our checkout must not be in it.

    PROJECT_ROOT holds this project's own source and the .env our template tells
    users to create there, holding GITHUB_TOKEN and GEMINI_API_KEY. The skill
    loads from skills_paths, a separate mechanism, so listing the whole root
    buys nothing and exposes credentials to read and the source to rewrite.
    """
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    workspaces = mock_agent_class.call_args[1]["config"].workspaces
    assert str(PROJECT_ROOT) not in workspaces
    assert str(SKILLS_PATH) in workspaces
    # Nothing listed may contain our own source, however it is spelled.
    our_source = Path(main.__file__).resolve()
    assert not any(our_source.is_relative_to(Path(ws).resolve()) for ws in workspaces)


@pytest.mark.asyncio
async def test_file_tools_are_denied_outside_the_workspace(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """The file tools need both halves: the opt-in policy and the workspace list.

    srt sandboxes run_command_sandboxed, but the SDK's built-in view/edit/create
    file tools do not go through it. Under a bare allow("*") they reach any path
    on the host — ~/.ssh, ~/.aws/credentials, our own .env. Only
    policy.workspace_only() puts them under containment, and the harness
    enforces that containment against the config's workspace list, so both
    have to be right.
    """
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    guarded = {p.tool: p for p in config_passed.policies if p.name == policy.WORKSPACE_ONLY_POLICY_NAME}
    assert {t.value for t in BuiltinTools.file_tools()} <= guarded.keys()
    for tool_policy in guarded.values():
        assert tool_policy.decision is policy.Decision.DENY

    # The boundary the harness applies to those tools: the clone and the skill,
    # and nothing that would put a host path or our own source inside it.
    workspaces = [Path(ws).resolve() for ws in config_passed.workspaces]
    workspace = next(ws for ws in workspaces if ws.name.startswith("dd-"))
    assert len(workspace.name) <= 15
    assert any((workspace / "repo" / "setup.py").is_relative_to(ws) for ws in workspaces)
    for outside in (Path("/etc/passwd"), Path(main.__file__).resolve()):
        assert not any(outside.is_relative_to(ws) for ws in workspaces)


@pytest.mark.parametrize(
    ("env_vars", "expected_vertex", "expected_project", "expected_location"),
    [
        (
            {
                "GOOGLE_GENAI_USE_VERTEXAI": "TRUE",
                "GOOGLE_CLOUD_PROJECT": "my-project",
                "GOOGLE_CLOUD_LOCATION": "us-central1",
            },
            True,
            "my-project",
            "us-central1",
        ),
        (
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "true",
                "GOOGLE_CLOUD_PROJECT": "my-enterprise-project",
                "GOOGLE_CLOUD_LOCATION": "global",
            },
            True,
            "my-enterprise-project",
            "global",
        ),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "true"}, True, "", ""),
        ({"GOOGLE_GENAI_USE_ENTERPRISE": "1"}, True, "", ""),
        ({}, False, "", ""),
    ],
)
def test_settings_vertex_loading(
    monkeypatch: pytest.MonkeyPatch,
    env_vars: dict[str, str],
    *,
    expected_vertex: bool,
    expected_project: str,
    expected_location: str,
) -> None:
    """Verify configuration settings for Gemini platform / Vertex AI are loaded correctly."""
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    settings = _load_settings()
    assert settings.vertex is expected_vertex
    assert settings.google_cloud_project == expected_project
    assert settings.google_cloud_location == expected_location


@pytest.mark.asyncio
async def test_agent_config_disables_builtin_run_command(mock_agent_class: MagicMock, github_token: str) -> None:
    """Verify that the agent config disables non-file built-in tools and registers the custom command runner."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    settings.vertex = False
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]

    expected_disabled = {
        BuiltinTools.RUN_COMMAND,
        BuiltinTools.READ_URL_CONTENT,
        BuiltinTools.SEARCH_WEB,
        BuiltinTools.ASK_QUESTION,
        BuiltinTools.GENERATE_IMAGE,
    }
    assert expected_disabled <= set(config_passed.capabilities.disabled_tools)
    registered_tool_names = [getattr(t, "__name__", "") for t in config_passed.tools]
    assert "run_command_sandboxed" in registered_tool_names


@pytest.mark.asyncio
async def test_run_agent_for_repo_with_hint(mock_agent_class: MagicMock, github_token: str) -> None:
    """Verify the agent runs with the provided custom user hint."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    mock_agent_instance = mock_agent_class.return_value
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
        hint="Some test hint",
    )
    mock_agent_instance.chat.assert_called_once()
    prompt_arg = mock_agent_instance.chat.call_args[0][0]
    assert "Additional context: Some test hint" in prompt_arg


@pytest.mark.asyncio
async def test_run_agent_for_repo_processes_chunks(mock_agent_class: MagicMock, github_token: str) -> None:
    """Verify the agent correctly processes repository work chunks in order."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    async def _mock_chunks() -> AsyncGenerator[types.Text | types.Thought | types.ToolCall]:
        yield types.Text(text="Starting triage...", step_index=0)
        yield types.Thought(text="I need to check the PR status.", step_index=0)
        yield types.ToolCall(name="get_pull_request", args={"pr_number": 42})
        yield types.ToolCall(
            name="rebase_bot_pr",
            args={
                "pr_number": 42,
                "extremely_long_arg_to_test_truncation_logic_here_so_it_exceeds_eighty_characters": True,
            },
        )
        yield types.Text(text="Done!", step_index=1)

    mock_agent_instance = mock_agent_class.return_value
    mock_response = MagicMock()
    mock_response.chunks = _mock_chunks()
    mock_agent_instance.chat = AsyncMock(return_value=mock_response)
    mock_usage = mock_agent_instance.conversation.total_usage
    mock_usage.prompt_token_count = 10
    mock_usage.cached_content_token_count = 0
    mock_usage.candidates_token_count = 5
    mock_usage.thoughts_token_count = 2
    mock_usage.total_token_count = 17
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )


async def _empty_chunks() -> AsyncGenerator[types.Text]:
    """Yield no chunks, as a turn that produced nothing renderable does."""
    return
    yield types.Text(text="", step_index=0)


def _chat_that_logs(logger: logging.Logger, message: str, *args: object) -> AsyncMock:
    """Build a chat stub whose turn logs one warning and renders nothing.

    The %-style args are forwarded unformatted, so the stub exercises the same
    lazy-interpolation path the SDK's own records take.
    """

    async def chat(_prompt: str) -> MagicMock:
        logger.warning(message, *args)
        response = MagicMock()
        response.chunks = _empty_chunks()
        return response

    return AsyncMock(side_effect=chat)


@pytest.mark.asyncio
async def test_run_agent_for_repo_reports_a_clean_turn_as_completed(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify a turn that logs nothing is still reported as a clean completion."""
    _ = mock_agent_class
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    assert "Agent execution completed for test-owner/test-repo" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_run_agent_for_repo_surfaces_errors_the_sdk_only_logged(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The SDK reports some terminal failures by logging, not raising or yielding a chunk.

    A model-output loop is the case seen in practice: the turn ends early with
    truncated output while the run still claims to have completed.
    """
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    mock_agent_class.return_value.chat = _chat_that_logs(
        logging.getLogger(),
        "System step error (HTTP %s): %s",
        0,
        "Detected a loop in the model's output.",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    output = capsys.readouterr().out
    assert "Detected a loop in the model's output." in output
    assert "Agent execution completed" not in output


@pytest.mark.asyncio
async def test_run_agent_for_repo_ignores_its_own_log_records(
    mock_agent_class: MagicMock,
    github_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Our own warnings are already on screen; re-reporting them would double up."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    mock_agent_class.return_value.chat = _chat_that_logs(
        logging.getLogger("dependency_director.main"),
        "A warning we emitted ourselves",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    assert "Agent execution completed for test-owner/test-repo" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_run_agent_for_repo_tool_error_hook(mock_agent_class: MagicMock, github_token: str) -> None:
    """Verify the agent triggers the error hook callback when a tool fails."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert len(config_passed.hooks) == 1
    hook_fn = config_passed.hooks[0]
    await hook_fn(Exception("Test tool failure exception"))


@pytest.mark.asyncio
async def test_agent_config_no_mcp_servers(mock_agent_class: MagicMock, github_token: str) -> None:
    """Agent should not use any MCP servers — all GitHub API access is via host tools."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert not config_passed.mcp_servers


@pytest.mark.asyncio
async def test_agent_config_registers_all_host_tools(mock_agent_class: MagicMock, github_token: str) -> None:
    """All 18 host tools (+ optional run_command) should be registered."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    tool_names = {t.__name__ for t in config_passed.tools}
    expected = {
        "create_pr",
        "find_open_pr_for_branch",
        "get_branch_ci_status",
        "get_commit_details",
        "get_file_contents",
        "get_pr_body",
        "get_pr_diff",
        "get_pr_files",
        "get_pr_status",
        "get_pr_workflow_run_logs",
        "list_bot_prs",
        "list_branches",
        "list_commits",
        "merge_bot_pr",
        "rebase_bot_pr",
        "rerun_failed_workflow_jobs",
        "run_command_sandboxed",
        "wait_for_ci",
        "wait_for_reviews",
    }
    assert tool_names == expected


@pytest.mark.asyncio
async def test_run_agent_for_repo_early_halt(
    mock_agent_class: MagicMock,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
) -> None:
    """Verify run_agent_for_repo exits early when no matching PRs are open."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )
    with patch("dependency_director.github_client.GitHubClient.list_open_prs", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = []
        await run_agent_for_repo(repo="test-owner/test-repo", settings=settings, max_attempts=3)
        mock_agent_class.assert_not_called()
        captured = capsys.readouterr()
        assert "Open Pull Requests (Initial List)" in captured.out
        assert "No open dependency update PRs were found for test-owner/test-repo" in captured.out
        assert "Final Summary" not in captured.out
        assert "No dependency update PRs were processed." not in captured.out


# --- Issue #7: _check_open_bot_prs uses provided client ---


def _pr(number: int, title: str, author: str) -> PullRequest:
    """Build the parsed pull request that list_open_prs now returns."""
    return PullRequest.model_validate(
        {"number": number, "title": title, "user": {"login": author}, "created_at": "2026-01-01"},
    )


@pytest.mark.asyncio
async def test_check_open_bot_prs_uses_provided_client() -> None:
    """_check_open_bot_prs must use the provided GitHubClient, not create its own.

    This eliminates the redundant client creation that happened on every repo.
    """
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.list_open_prs = AsyncMock(
        return_value=[
            _pr(1, "bump foo", "dependabot[bot]"),
            _pr(2, "bump bar", "human-user"),
            _pr(3, "bump baz", "renovate[bot]"),
        ],
    )

    result = await _check_open_bot_prs("owner", "repo", mock_client, DEFAULT_BOTS)

    mock_client.list_open_prs.assert_called_once_with("owner", "repo")
    assert len(result) == 2
    assert result[0].number == 1
    assert result[1].number == 3


@pytest.mark.asyncio
async def test_check_open_bot_prs_filters_by_custom_bots() -> None:
    """_check_open_bot_prs must respect the provided bots list for filtering."""
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.list_open_prs = AsyncMock(
        return_value=[
            _pr(1, "bump foo", "dependabot[bot]"),
            _pr(2, "bump bar", "custom[bot]"),
        ],
    )
    custom_bots = [BotConfig(author="custom[bot]", rebase_command="@custom rebase")]

    result = await _check_open_bot_prs("owner", "repo", mock_client, custom_bots)

    assert len(result) == 1
    assert result[0].number == 2


# --- Issue #3: agent.chat error does not crash multi-repo sweep ---


@pytest.mark.asyncio
async def test_run_agent_for_repo_chat_error_does_not_crash(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """A transient error from agent.chat() must not crash the entire run.

    It should log the error and complete gracefully so multi-repo sweeps
    continue processing the remaining repositories.
    """
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    mock_agent_instance = mock_agent_class.return_value
    mock_agent_instance.chat = AsyncMock(side_effect=RuntimeError("Model produced invalid output"))

    # Must not raise — the error should be caught and logged
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )


# --- SDK Guardrails: BudgetConfig, CompactionConfig, StopReason ---


def test_sdk_guardrail_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default values and constants for max_model_calls, max_tool_calls, and compaction_tokens."""
    from dependency_director.config import (
        DEFAULT_COMPACTION_TOKENS,
        DEFAULT_MAX_MODEL_CALLS,
        DEFAULT_MAX_TOOL_CALLS,
    )

    assert DEFAULT_MAX_MODEL_CALLS == 100
    assert DEFAULT_MAX_TOOL_CALLS == 150
    assert DEFAULT_COMPACTION_TOKENS == 200_000

    for var in (
        "DEPDIRECTOR_MAX_MODEL_CALLS",
        "DEPDIRECTOR_MAX_TOOL_CALLS",
        "DEPDIRECTOR_COMPACTION_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)

    s = _load_settings()
    assert s.max_model_calls == 100
    assert s.max_tool_calls == 150
    assert s.compaction_tokens == 200_000


@pytest.mark.parametrize(
    ("max_model_calls", "max_tool_calls", "compaction_tokens"),
    [
        (40, 60, 50_000),
        (0, 0, 0),
    ],
)
def test_sdk_guardrail_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
    max_model_calls: int,
    max_tool_calls: int,
    compaction_tokens: int,
) -> None:
    """Verify env var overrides for positive and zero (disabled) SDK guardrail settings."""
    monkeypatch.setenv("DEPDIRECTOR_MAX_MODEL_CALLS", str(max_model_calls))
    monkeypatch.setenv("DEPDIRECTOR_MAX_TOOL_CALLS", str(max_tool_calls))
    monkeypatch.setenv("DEPDIRECTOR_COMPACTION_TOKENS", str(compaction_tokens))

    s = _load_settings()
    assert s.max_model_calls == max_model_calls
    assert s.max_tool_calls == max_tool_calls
    assert s.compaction_tokens == compaction_tokens


@pytest.mark.parametrize(
    ("env_var", "invalid_value"),
    [
        ("DEPDIRECTOR_MAX_MODEL_CALLS", "-1"),
        ("DEPDIRECTOR_MAX_TOOL_CALLS", "-1"),
        ("DEPDIRECTOR_COMPACTION_TOKENS", "-1"),
        ("DEPDIRECTOR_MAX_MODEL_CALLS", "2147483648"),
        ("DEPDIRECTOR_MAX_TOOL_CALLS", "2147483648"),
    ],
)
def test_sdk_guardrail_rejects_out_of_range_values(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    invalid_value: str,
) -> None:
    """Verify Settings raises ValidationError when guardrail env vars are negative or exceed MAX_SDK_CALL_LIMIT."""
    monkeypatch.setenv(env_var, invalid_value)
    with pytest.raises(ValidationError):
        _load_settings()


@pytest.mark.asyncio
async def test_agent_config_wires_default_budget_and_compaction(
    mock_agent_class: MagicMock,
    github_token: str,
) -> None:
    """Verify LocalAgentConfig receives BudgetConfig and CompactionConfig by default."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )

    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.budget_config == types.BudgetConfig(max_model_calls=100, max_tool_calls=150)
    assert config_passed.compaction_config == types.CompactionConfig(token_threshold=200_000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_model_calls", "max_tool_calls", "compaction_tokens", "expected_budget", "expected_compaction"),
    [
        (0, 0, 0, None, None),
        (
            0,
            75,
            50_000,
            types.BudgetConfig(max_model_calls=None, max_tool_calls=75),
            types.CompactionConfig(token_threshold=50_000),
        ),
        (
            25,
            0,
            0,
            types.BudgetConfig(max_model_calls=25, max_tool_calls=None),
            None,
        ),
    ],
)
async def test_agent_config_disables_budget_and_compaction_when_zero(
    mock_agent_class: MagicMock,
    github_token: str,
    max_model_calls: int,
    max_tool_calls: int,
    compaction_tokens: int,
    expected_budget: types.BudgetConfig | None,
    expected_compaction: types.CompactionConfig | None,
) -> None:
    """Verify setting guardrail caps to 0 passes None to LocalAgentConfig."""
    settings = make_settings(
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
        compaction_tokens=compaction_tokens,
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )

    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.budget_config == expected_budget
    assert config_passed.compaction_config == expected_compaction


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason",
    [
        types.StopReason.MAX_TOOL_CALLS_EXCEEDED,
        types.StopReason.QUOTA_EXHAUSTED,
    ],
)
async def test_run_agent_for_repo_warns_on_early_stop_reason(
    mock_agent_class: MagicMock,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
    stop_reason: types.StopReason,
) -> None:
    """Verify run_agent_for_repo prints a warning and omits completion message when stopped early."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    mock_response = MagicMock()
    mock_response.chunks = _empty_chunks()
    mock_response.stop_reason = stop_reason
    mock_agent_class.return_value.chat = AsyncMock(return_value=mock_response)

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )

    captured = capsys.readouterr()
    normalized = " ".join(captured.out.split())
    assert (
        f"⚠ Agent execution for test-owner/test-repo stopped early ({stop_reason.value}); the run may be incomplete."
    ) in normalized
    assert "✨ Agent execution completed" not in normalized


@pytest.mark.asyncio
async def test_run_agent_for_repo_surfaces_both_stop_reason_and_logged_sdk_issues(
    mock_agent_class: MagicMock,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
) -> None:
    """Verify both stop_reason and logged SDK warnings are printed when both occur on the same turn."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    async def chat_with_warning_and_stop(_prompt: str) -> MagicMock:
        logging.getLogger().warning("SDK budget exhausted mid-step")
        response = MagicMock()
        response.chunks = _empty_chunks()
        response.stop_reason = types.StopReason.MAX_MODEL_CALLS_EXCEEDED
        return response

    mock_agent_class.return_value.chat = AsyncMock(side_effect=chat_with_warning_and_stop)

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )

    normalized = " ".join(capsys.readouterr().out.split())
    assert "stopped early (MAX_MODEL_CALLS_EXCEEDED)" in normalized
    assert "SDK budget exhausted mid-step" in normalized
    assert "✨ Agent execution completed" not in normalized


@pytest.mark.asyncio
async def test_run_agent_for_repo_prints_completion_when_stop_reason_unspecified(
    mock_agent_class: MagicMock,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
) -> None:
    """Verify run_agent_for_repo prints the normal completion message when stop_reason is UNSPECIFIED."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="placeholder-key",
    )

    mock_response = MagicMock()
    mock_response.chunks = _empty_chunks()
    mock_response.stop_reason = types.StopReason.UNSPECIFIED
    mock_agent_class.return_value.chat = AsyncMock(return_value=mock_response)

    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
        auto_merge=False,
        verify_all=False,
        standalone_fix=False,
        review_wait=0,
    )

    captured = capsys.readouterr()
    assert "✨ Agent execution completed for test-owner/test-repo." in captured.out
    assert "stopped early" not in captured.out


def test_resolve_skills_path_falls_back_to_bundled_wheel_skills(tmp_path: Path) -> None:
    """When running from an installed wheel without a repo checkout, resolve bundled skills."""
    from dependency_director import main as main_mod

    missing_root = tmp_path / "site-packages"
    bundled = tmp_path / "pkg" / "_bundled_skills"
    bundled.mkdir(parents=True)

    with (
        patch.object(main_mod, "PROJECT_ROOT", missing_root),
        patch.object(main_mod, "_BUNDLED_SKILLS_PATH", bundled),
    ):
        assert main_mod._resolve_skills_path() == bundled

    checkout_skills = missing_root / ".agents" / "skills"
    checkout_skills.mkdir(parents=True)
    with (
        patch.object(main_mod, "PROJECT_ROOT", missing_root),
        patch.object(main_mod, "_BUNDLED_SKILLS_PATH", bundled),
    ):
        assert main_mod._resolve_skills_path() == checkout_skills


@pytest.mark.asyncio
async def test_agent_config_forwards_dotenv_api_key_and_explicit_vertex_false(
    mock_agent_class: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    github_token: str,
) -> None:
    """Developer API forwards api_key explicitly (supporting .env-only keys) and sets vertex=False."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Even if ambient enterprise env var is set, explicit vertex=False keeps Developer API.
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="dotenv-only-key",
        google_api_key="",
        vertex=False,
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.vertex is False
    assert config_passed.api_key == "dotenv-only-key"
    assert config_passed.project is None
    assert config_passed.location is None
    for target in config_passed.models:
        target.endpoint.validate_endpoint()


@pytest.mark.asyncio
async def test_agent_config_vertex_adc_omits_api_key_even_when_keys_present(
    mock_agent_class: MagicMock,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
) -> None:
    """Vertex ADC mode omits api_key so VertexEndpoint validation succeeds even when keys exist in env."""
    settings = make_settings(
        github_token=github_token,
        gemini_api_key="ambient-gemini-key",
        google_api_key="ambient-google-key",
        vertex=True,
        google_cloud_project="my-project",
        google_cloud_location="global",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.vertex is True
    assert config_passed.project == "my-project"
    assert config_passed.location == "global"
    assert config_passed.api_key is None
    for target in config_passed.models:
        target.endpoint.validate_endpoint()
    assert "Vertex AI (ADC)" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gemini_key", "google_key", "expected_key"),
    [
        ("", "vertex-google-key", "vertex-google-key"),
        ("vertex-gemini-key", "", "vertex-gemini-key"),
        ("vertex-gemini-key", "vertex-google-key", "vertex-google-key"),
    ],
    ids=["google-api-key", "gemini-api-key-fallback", "google-api-key-preferred"],
)
async def test_agent_config_vertex_api_key_mode_validates_without_project_location(
    mock_agent_class: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    github_token: str,
    gemini_key: str,
    google_key: str,
    expected_key: str,
) -> None:
    """Vertex API key mode passes api_key with project/location omitted and validates cleanly."""
    # Ambient shell project/location must not conflict with explicit Vertex API key mode.
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    settings = make_settings(
        github_token=github_token,
        gemini_api_key=gemini_key,
        google_api_key=google_key,
        vertex=True,
        google_cloud_project="",
        google_cloud_location="",
    )
    await run_agent_for_repo(
        repo="test-owner/test-repo",
        settings=settings,
        max_attempts=3,
        dry_run=True,
    )
    config_passed = mock_agent_class.call_args[1]["config"]
    assert config_passed.vertex is True
    assert config_passed.api_key == expected_key
    assert config_passed.project is None
    assert config_passed.location is None
    for target in config_passed.models:
        target.endpoint.validate_endpoint()
    assert "Vertex AI (API Key)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "overrides",
    [
        {"vertex": False, "gemini_api_key": "k", "google_api_key": ""},
        {"vertex": False, "gemini_api_key": "", "google_api_key": "k"},
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "k",
            "google_cloud_project": "",
            "google_cloud_location": "",
        },
        {
            "vertex": True,
            "gemini_api_key": "k",
            "google_api_key": "",
            "google_cloud_project": "",
            "google_cloud_location": "",
        },
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "",
            "google_cloud_project": "p",
            "google_cloud_location": "global",
        },
    ],
)
def test_check_api_keys_accepts_all_supported_gemini_surfaces(overrides: dict[str, Any]) -> None:
    """check_api_keys accepts Developer API keys, Vertex ADC (project+location), and Vertex API keys."""
    main.check_api_keys(make_settings(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"vertex": False, "gemini_api_key": "", "google_api_key": ""},
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "",
            "google_cloud_project": "",
            "google_cloud_location": "",
        },
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "",
            "google_cloud_project": "p",
            "google_cloud_location": "",
        },
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "",
            "google_cloud_project": "",
            "google_cloud_location": "global",
        },
    ],
)
def test_check_api_keys_rejects_incomplete_credentials(overrides: dict[str, Any]) -> None:
    """check_api_keys exits with code 1 when required credentials for the selected surface are missing."""
    with pytest.raises(SystemExit) as exc_info:
        main.check_api_keys(make_settings(**overrides))
    assert exc_info.value.code == 1


def test_settings_reads_google_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings loads GOOGLE_API_KEY into a SecretStr and masks it in repr."""
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-cloud-key")
    settings = _load_settings()
    assert settings.google_api_key.get_secret_value() == "super-secret-cloud-key"
    assert "super-secret-cloud-key" not in repr(settings)


def test_model_auth_config_masks_api_key_in_repr() -> None:
    """ModelAuthConfig keeps api_key as SecretStr so repr/str never leak plaintext keys."""
    secret = "super-secret-model-api-key"
    dev_auth = make_settings(vertex=False, gemini_api_key=secret, google_api_key="").resolve_model_auth()
    assert isinstance(dev_auth.api_key, SecretStr)
    assert dev_auth.api_key.get_secret_value() == secret
    assert secret not in repr(dev_auth)
    assert secret not in str(dev_auth)

    vertex_key_auth = make_settings(
        vertex=True,
        gemini_api_key="",
        google_api_key=secret,
        google_cloud_project="",
        google_cloud_location="",
    ).resolve_model_auth()
    assert isinstance(vertex_key_auth.api_key, SecretStr)
    assert vertex_key_auth.api_key.get_secret_value() == secret
    assert secret not in repr(vertex_key_auth)


@pytest.mark.parametrize(
    ("project", "location", "expected_missing"),
    [
        ("my-project", "", "GOOGLE_CLOUD_LOCATION"),
        ("", "global", "GOOGLE_CLOUD_PROJECT"),
    ],
    ids=["missing-location", "missing-project"],
)
def test_partial_vertex_adc_does_not_downgrade_to_ambient_api_key(
    capsys: pytest.CaptureFixture[str],
    project: str,
    location: str,
    expected_missing: str,
) -> None:
    """Partial Vertex ADC config fails fast instead of silently downgrading to an ambient API key."""
    settings = make_settings(
        vertex=True,
        gemini_api_key="ambient-gemini-key",
        google_api_key="ambient-google-key",
        google_cloud_project=project,
        google_cloud_location=location,
    )
    auth = settings.resolve_model_auth()
    assert auth.vertex is True
    assert auth.api_key is None
    assert auth.project == (project or None)
    assert auth.location == (location or None)

    with pytest.raises(SystemExit) as exc_info:
        main.check_api_keys(settings)
    assert exc_info.value.code == 1
    assert expected_missing in capsys.readouterr().err


@pytest.mark.parametrize(
    "overrides",
    [
        {"vertex": False, "gemini_api_key": "   ", "google_api_key": "\t\n"},
        {
            "vertex": True,
            "gemini_api_key": "   ",
            "google_api_key": "   ",
            "google_cloud_project": "   ",
            "google_cloud_location": "   ",
        },
        {
            "vertex": True,
            "gemini_api_key": "",
            "google_api_key": "",
            "google_cloud_project": "my-project",
            "google_cloud_location": "   ",
        },
    ],
    ids=["blank-dev-keys", "blank-vertex-all", "blank-vertex-location"],
)
def test_whitespace_only_credentials_are_rejected(overrides: dict[str, Any]) -> None:
    """Whitespace-only API keys, project IDs, or locations cannot bypass credential checks."""
    settings = make_settings(**overrides)
    assert settings.gemini_api_key.get_secret_value() == ""
    assert settings.google_api_key.get_secret_value() == ""
    with pytest.raises(SystemExit) as exc_info:
        main.check_api_keys(settings)
    assert exc_info.value.code == 1


def test_settings_strips_valid_keys_project_and_location() -> None:
    """Surrounding whitespace on valid keys, project IDs, and locations is stripped."""
    settings = make_settings(
        gemini_api_key="  dev-key  ",
        google_api_key=SecretStr("  cloud-key  "),
        github_token="  ghp_tok  ",
        vertex=True,
        google_cloud_project="  example.com:my-proj-123  ",
        google_cloud_location="  us-central1  ",
    )
    assert settings.gemini_api_key.get_secret_value() == "dev-key"
    assert settings.google_api_key.get_secret_value() == "cloud-key"
    assert settings.github_token.get_secret_value() == "ghp_tok"
    assert settings.google_cloud_project == "example.com:my-proj-123"
    assert settings.google_cloud_location == "us-central1"


@pytest.mark.parametrize(
    "bad_project",
    [
        "../other-project",
        "my-proj/locations/evil",
        "my-proj?key=leak",
        "my-proj#frag",
        "user@evil.com",
        "my proj",
        "my-proj\nInjected",
        "my-proj-",
        "-my-proj",
        "foo..bar",
    ],
)
def test_settings_rejects_unsafe_google_cloud_project(bad_project: str) -> None:
    """Unsafe GCP project IDs that could inject URL paths, queries, or hosts are rejected."""
    with pytest.raises(ValidationError):
        make_settings(google_cloud_project=bad_project)


@pytest.mark.parametrize(
    "bad_location",
    [
        "us-central1.evil.com",
        "us-central1/foo",
        "us-central1?x=1",
        "us-central1#frag",
        "user@evil",
        "us central1",
        "US-CENTRAL1",
        "-us-central1",
        "us-central1-",
        "a",
    ],
)
def test_settings_rejects_unsafe_google_cloud_location(bad_location: str) -> None:
    """Unsafe GCP locations that could inject endpoint hosts, URL paths, or queries are rejected."""
    with pytest.raises(ValidationError):
        make_settings(google_cloud_location=bad_location)

"""Configuration settings and command filtering logic for dependency-director."""

import importlib.resources
import re
import shlex
import tempfile
from pathlib import Path
from typing import Annotated, Any, NamedTuple, get_args

from google.antigravity import types
from google.antigravity.hooks import policy
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from dependency_director.argv import is_git_push_argv
from dependency_director.schemas import LogLevel, RepoVisibility

REPO_VISIBILITY_CHOICES: tuple[str, ...] = get_args(RepoVisibility)
LOG_LEVEL_CHOICES: tuple[str, ...] = get_args(LogLevel)


def _normalize_choice(value: object) -> object:
    """Strip and lowercase string enum choices from env vars."""
    return value.strip().lower() if isinstance(value, str) else value


def _strip_secret(value: object) -> object:
    """Strip surrounding whitespace from secrets so blank values evaluate empty."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, SecretStr):
        return SecretStr(value.get_secret_value().strip())
    return value


# Google Cloud project IDs and locations are interpolated directly into
# Vertex/Gemini platform REST hosts and URL paths; reject path, query, host,
# whitespace, and traversal characters at the config boundary.
_GCP_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9:.-]*[A-Za-z0-9])?$")
_GCP_LOCATION_RE = re.compile(r"^[a-z][a-z0-9-]*[a-z0-9]$")

StrippedSecretStr = Annotated[SecretStr, BeforeValidator(_strip_secret)]


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BotConfig(BaseModel):
    """Configuration for an allowed dependency bot.

    Defines its author name and rebase command.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    author: str = Field(min_length=1)
    rebase_command: str = Field(min_length=1)


DEFAULT_BOTS: tuple[BotConfig, ...] = (
    BotConfig(author="dependabot[bot]", rebase_command="@dependabot rebase"),
    BotConfig(author="renovate[bot]", rebase_command="@renovatebot rebase"),
)
DEFAULT_COMMAND_TIMEOUT = 300

# Caps on the command output handed back to the model. A dependency install
# can emit tens of thousands of lines whose middle says nothing; the head names
# what ran and the tail carries the failure. Either cap may be set to 0 to
# disable it.
DEFAULT_MAX_OUTPUT_LINES = 200
DEFAULT_MAX_OUTPUT_CHARS = 24000

# Share of each cap spent on the head. The tail gets the rest, because that is
# where errors land.
OUTPUT_HEAD_FRACTION = 0.2


class OutputLimits(NamedTuple):
    """Caps applied to a single command's stdout and stderr.

    Each cap applies per stream, so a command that floods both can return
    twice ``max_chars`` in total. That is deliberate: halving the budget would
    cost a stdout-only failure half its output to guard against a case that
    only arises when both streams are already saturated.

    Attributes:
        max_lines: Maximum lines kept per stream; 0 disables the line cap.
        max_chars: Maximum characters kept per stream; 0 disables the char cap.

    """

    max_lines: int = DEFAULT_MAX_OUTPUT_LINES
    max_chars: int = DEFAULT_MAX_OUTPUT_CHARS


DEFAULT_OUTPUT_LIMITS = OutputLimits()

# Failed CI jobs whose logs are returned for a single PR. Several workflows can
# fail on one commit, and they usually fail for the same underlying reason, so
# a handful of tails is enough to diagnose without flooding the context window.
DEFAULT_MAX_FAILED_JOBS = 3

# Lines kept from the end of each failed job's log. Failures report at the
# bottom; the setup output above it is noise.
DEFAULT_WORKFLOW_LOG_TAIL_LINES = 50


class LogLimits(NamedTuple):
    """Caps applied to the CI logs fetched for one pull request.

    Neither may be 0: a run that fetches logs and then returns none of them is
    a wasted round trip, and 'no failures found' would be a lie.

    Attributes:
        max_failed_jobs: Failed jobs whose logs are returned; the rest are
            counted and reported, never dropped silently.
        tail_lines: Lines kept from the end of each job's log.

    """

    max_failed_jobs: int = DEFAULT_MAX_FAILED_JOBS
    tail_lines: int = DEFAULT_WORKFLOW_LOG_TAIL_LINES


DEFAULT_LOG_LIMITS = LogLimits()

# Bounded retry for GitHub's rate limiters. A scan of a large owner issues
# hundreds of requests, and GitHub answers a tripped limit with 429 or 403 plus
# a Retry-After header. Waiting the requested pause is nearly always cheaper
# than failing the repository, but only within limits: a run that sleeps
# unboundedly is indistinguishable from one that has hung, so a wait longer
# than the ceiling is reported instead of slept through.
RATE_LIMIT_MAX_ATTEMPTS = 4
RATE_LIMIT_BASE_DELAY_SECONDS = 1.0
RATE_LIMIT_MAX_DELAY_SECONDS = 60.0

# Workflow run conclusions that cannot contain a failed job, so the run's jobs
# are never fetched. Everything else — including an unset conclusion on a run
# still in progress — is examined, since the per-job conclusion is the real
# filter and an extra API call is cheaper than a missed failure.
PASSING_RUN_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})

LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "Cargo.lock",
        "Gemfile.lock",
        "Pipfile.lock",
        "bun.lock",
        "bun.lockb",
        "composer.lock",
        "flake.lock",
        "go.sum",
        "package-lock.json",
        "pdm.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "yarn.lock",
    },
)

# Shared package cache for every sandboxed command. It deliberately sits outside
# the per-repo workspace, which is deleted before and after each repository —
# a cache inside it would make every repo re-download every dependency.
DEFAULT_CACHE_DIR: str = str(Path(tempfile.gettempdir()) / "dependency-director-cache")

# Per-repository SDK guardrails. A stuck agent loop or a large repository with
# dozens of open PRs can otherwise churn through turns or exhaust the context
# window. Setting any of these to 0 disables that specific cap.
DEFAULT_MAX_MODEL_CALLS = 100
DEFAULT_MAX_TOOL_CALLS = 150
DEFAULT_COMPACTION_TOKENS = 200_000
DEFAULT_MODEL = "gemini-helium"
MAX_SDK_CALL_LIMIT = 2_147_483_647

DEFAULT_SRT_SETTINGS_PATH: str = str(
    importlib.resources.files("dependency_director") / "srt-settings.json",
)

SAFE_ENV_ALLOWLIST: set[str] = {
    "BUNDLE_PATH",
    "CC",
    "CFLAGS",
    "CI",
    "CLAUDE_CODE_TMPDIR",
    "CLAUDE_TMPDIR",
    "CONDA_PREFIX",
    "CXX",
    "CXXFLAGS",
    "DOTNET_ROOT",
    "GIT_AUTHOR_EMAIL",
    "GIT_AUTHOR_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_COMMITTER_NAME",
    "GIT_TERMINAL_PROMPT",
    "GITHUB_ACTIONS",
    "GITHUB_REF",
    "GITHUB_REPOSITORY",
    "GITHUB_RUN_ID",
    "GITHUB_SHA",
    "GOBIN",
    "GOPATH",
    "GOROOT",
    "HOME",
    "JAVA_HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LDFLAGS",
    "LOGNAME",
    "M2_HOME",
    "MAKEFLAGS",
    "MAVEN_HOME",
    "NODE_PATH",
    "NVM_DIR",
    "OLDPWD",
    "PATH",
    "PIP_EXTRA_INDEX_URL",
    "PIP_INDEX_URL",
    "PKG_CONFIG_PATH",
    "PWD",
    "PYENV_ROOT",
    "RBENV_ROOT",
    "RUNNER_ARCH",
    "RUNNER_OS",
    "RUSTUP_HOME",
    "SHELL",
    "SSL_CERT_FILE",
    "TERM",
    "TMPDIR",
    "TZ",
    "USER",
    "UV_EXTRA_INDEX_URL",
    "UV_INDEX_URL",
    "XDG_RUNTIME_DIR",
}


class ModelAuthConfig(NamedTuple):
    """Resolved, mutually exclusive authentication kwargs for ``LocalAgentConfig``."""

    vertex: bool
    api_key: SecretStr | None = None
    project: str | None = None
    location: str | None = None

    @property
    def mode_label(self) -> str:
        """Return a human-readable backend label for terminal headers."""
        if not self.vertex:
            return "Developer API"
        return "Vertex AI (ADC)" if (self.project or self.location) else "Vertex AI (API Key)"


class Settings(BaseSettings):
    """Global configuration settings for dependency-director.

    Loaded from environment variables.
    """

    gemini_api_key: StrippedSecretStr = Field(default=SecretStr(""), validation_alias="gemini_api_key")
    google_api_key: StrippedSecretStr = Field(default=SecretStr(""), validation_alias="google_api_key")
    github_token: StrippedSecretStr = Field(default=SecretStr(""), validation_alias="github_token")
    max_fix_attempts: int = Field(default=3, ge=1)
    owner: str = ""
    concurrency: int = Field(default=1, ge=1)
    review_wait: int = Field(default=0, ge=0)
    bots: list[BotConfig] = Field(
        default_factory=lambda: list(DEFAULT_BOTS),
        min_length=1,
    )
    vertex: bool = Field(
        default=False,
        validation_alias=AliasChoices("google_genai_use_enterprise", "google_genai_use_vertexai"),
    )
    google_cloud_project: str = Field(
        default="",
        validation_alias="google_cloud_project",
    )
    google_cloud_location: str = Field(
        default="",
        validation_alias="google_cloud_location",
    )
    no_sandbox: bool = False
    srt_settings: str = ""
    visibility: Annotated[RepoVisibility, BeforeValidator(_normalize_choice)] = "all"
    log_level: Annotated[LogLevel, BeforeValidator(_normalize_choice)] = "warning"
    command_timeout: int = Field(default=DEFAULT_COMMAND_TIMEOUT, ge=10)
    model: NonEmptyStr = DEFAULT_MODEL
    max_output_lines: int = Field(default=DEFAULT_MAX_OUTPUT_LINES, ge=0)
    max_output_chars: int = Field(default=DEFAULT_MAX_OUTPUT_CHARS, ge=0)
    max_failed_jobs: int = Field(default=DEFAULT_MAX_FAILED_JOBS, ge=1)
    workflow_log_tail_lines: int = Field(default=DEFAULT_WORKFLOW_LOG_TAIL_LINES, ge=1)
    cache_dir: NonEmptyStr = DEFAULT_CACHE_DIR
    max_model_calls: int = Field(default=DEFAULT_MAX_MODEL_CALLS, ge=0, le=MAX_SDK_CALL_LIMIT)
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, ge=0, le=MAX_SDK_CALL_LIMIT)
    compaction_tokens: int = Field(default=DEFAULT_COMPACTION_TOKENS, ge=0)

    @property
    def output_limits(self) -> OutputLimits:
        """Return the configured command output caps."""
        return OutputLimits(max_lines=self.max_output_lines, max_chars=self.max_output_chars)

    @property
    def log_limits(self) -> LogLimits:
        """Return the configured CI-log caps."""
        return LogLimits(max_failed_jobs=self.max_failed_jobs, tail_lines=self.workflow_log_tail_lines)

    @property
    def budget_config(self) -> types.BudgetConfig | None:
        """Return the SDK BudgetConfig, or None when both call caps are disabled (0)."""
        if not (self.max_model_calls or self.max_tool_calls):
            return None
        return types.BudgetConfig(
            max_model_calls=self.max_model_calls or None,
            max_tool_calls=self.max_tool_calls or None,
        )

    @property
    def compaction_config(self) -> types.CompactionConfig | None:
        """Return the SDK CompactionConfig, or None when compaction is disabled (0)."""
        if self.compaction_tokens <= 0:
            return None
        return types.CompactionConfig(token_threshold=self.compaction_tokens)

    @field_validator("google_cloud_project", mode="after")
    @classmethod
    def _validate_google_cloud_project(cls, value: str) -> str:
        """Strip and reject unsafe characters in GCP project IDs interpolated into REST URLs."""
        cleaned = value.strip()
        if not cleaned:
            return ""
        if ".." in cleaned or not _GCP_PROJECT_ID_RE.fullmatch(cleaned):
            msg = "must be a valid Google Cloud project ID (e.g. 'my-project-123')"
            raise ValueError(msg)
        return cleaned

    @field_validator("google_cloud_location", mode="after")
    @classmethod
    def _validate_google_cloud_location(cls, value: str) -> str:
        """Strip and reject unsafe characters in GCP locations interpolated into endpoint hosts/URLs."""
        cleaned = value.strip()
        if not cleaned:
            return ""
        if not _GCP_LOCATION_RE.fullmatch(cleaned):
            msg = "must be a valid lowercase Google Cloud location (e.g. 'global' or 'us-central1')"
            raise ValueError(msg)
        return cleaned

    def resolve_model_auth(self) -> ModelAuthConfig:
        """Resolve mutually exclusive ``LocalAgentConfig`` auth kwargs for the active Gemini surface.

        - Gemini platform / Vertex AI (``vertex=True``): prefers Standard Mode (ADC) when both
          ``google_cloud_project`` and ``google_cloud_location`` are set (omitting ``api_key``
          so ``VertexEndpoint`` never raises a mutual-exclusivity error if a key is also in env);
          preserves partial ADC config without silently downgrading to an ambient API key so
          validation fails fast; otherwise uses API key auth (``GOOGLE_API_KEY`` then
          ``GEMINI_API_KEY``).
        - Gemini Developer API (``vertex=False``): passes explicit ``vertex=False`` and
          ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) so ``.env``-only keys work and ambient
          ``GOOGLE_GENAI_USE_*`` env vars cannot hijack the backend.
        """
        gemini_key = self.gemini_api_key.get_secret_value()
        google_key = self.google_api_key.get_secret_value()
        if self.vertex:
            if self.google_cloud_project and self.google_cloud_location:
                return ModelAuthConfig(
                    vertex=True,
                    project=self.google_cloud_project,
                    location=self.google_cloud_location,
                )
            if self.google_cloud_project or self.google_cloud_location:
                # Partial ADC config: fail closed instead of silently downgrading to an ambient API key.
                return ModelAuthConfig(
                    vertex=True,
                    project=self.google_cloud_project or None,
                    location=self.google_cloud_location or None,
                )
            key = google_key or gemini_key
            return ModelAuthConfig(
                vertex=True,
                api_key=SecretStr(key) if key else None,
            )
        key = gemini_key or google_key
        return ModelAuthConfig(
            vertex=False,
            api_key=SecretStr(key) if key else None,
        )

    model_config = SettingsConfigDict(
        env_prefix="DEPDIRECTOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_by_name=True,
        validate_assignment=True,
        hide_input_in_errors=True,
    )


def get_safety_policies() -> list[Any]:
    """Define the SDK safety policies for run_command and file edits."""
    return [
        policy.allow("*"),
    ]


def get_dry_run_policies() -> list[Any]:
    """Define the extra safety policies inserted when running in dry-run mode."""

    def is_git_push(args: dict[str, Any]) -> bool:
        cmd = args.get("command_line") or args.get("CommandLine") or ""
        cmd_stripped = cmd.strip()
        if not cmd_stripped:
            return False
        try:
            tokens = shlex.split(cmd_stripped)
        except ValueError:
            # Unparseable quoting: fail closed rather than guess.
            return "git" in cmd_stripped and "push" in cmd_stripped
        return is_git_push_argv(tokens)

    return [
        policy.deny("run_command", when=is_git_push, name="dry_run_block_push"),
        policy.deny(
            "run_command_sandboxed",
            when=is_git_push,
            name="dry_run_block_push_sandboxed",
        ),
    ]


def format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ValidationError into concise, user-facing lines without input values."""
    lines = ["❌ Invalid configuration:"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        lines.append(f"  • {loc}: {msg}" if loc else f"  • {msg}")
    return "\n".join(lines)

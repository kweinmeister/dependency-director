"""Tests for how an agent turn's text reaches the terminal.

The agent reports its per-PR outcome as a run of status lines ('⚠ #51 not
fixed: ...'). Markdown treats a plain newline as a soft break, so rendering
those lines verbatim folds five separate outcomes into one run-on paragraph
and the reader has to parse the glyphs apart by eye.
"""

import ast
import importlib
import inspect
from collections.abc import AsyncGenerator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.antigravity import types
from rich.console import Console
from rich.highlighter import NullHighlighter
from rich.logging import RichHandler

from dependency_director import render as render_pkg
from dependency_director.main import (
    SKILLS_PATH,
    _render_agent_response,
    run_agent,
)
from dependency_director.metrics import (
    PrCounts,
    RepoRunResult,
    TokenUsage,
)
from dependency_director.plan import run_plan
from dependency_director.render import (
    THEME,
    build_diff_preview_panel,
    build_plan_summary_panel,
    build_run_summary_panel,
    build_token_usage_panel,
    format_duration,
    format_tool_args,
    format_tool_call,
    format_unified_diff,
    render_diff_preview,
    render_plan_summary,
    render_policy_denial,
    render_repo_header,
    render_run_summary,
    status_spinner,
    strip_ephemeral_file_links,
)
from dependency_director.render.tool_calls import build_tool_call_line
from dependency_director.schemas import (
    BranchDiffPreview,
    PlannedPr,
    PlanReport,
    RepoPlan,
    RepoVisibility,
    UncommittedDiffPreview,
    WorkspaceDiffPreview,
)

from .conftest import make_settings

STATUS_LINES = (
    "⚠ #51 not fixed: blocked on base fix PR #58\n"
    "⚠ #52 not fixed: blocked on base fix PR #58\n"
    "⚠ #54 not fixed: blocked on base fix PR #58"
)


def _response(*chunks: Any) -> MagicMock:
    """Build a stand-in chat response that streams ``chunks`` as model output."""

    async def stream() -> AsyncGenerator[Any]:
        for index, chunk in enumerate(chunks):
            if isinstance(chunk, str):
                yield types.Text(text=chunk, step_index=index)
            else:
                yield chunk

    response = MagicMock()
    response.chunks = stream()
    return response


def _recording_console(width: int = 80, *, highlight: bool = False) -> Console:
    """Create a deterministic, uncolored recording Console configured with the package THEME."""
    return Console(width=width, record=True, no_color=True, highlight=highlight, theme=THEME)


async def _render(
    *chunks: Any,
    console_width: int = 80,
    workspace_tmp: str | None = None,
    repo_label: str | None = None,
) -> str:
    """Render ``chunks`` the way a real turn would, and return what the terminal got."""
    console = Console(width=console_width, no_color=True, highlight=False, theme=THEME)
    with patch("dependency_director.main.console", console), console.capture() as capture:
        await _render_agent_response(
            _response(*chunks),
            workspace_tmp=workspace_tmp,
            repo_label=repo_label,
        )
    return capture.get()


@pytest.mark.asyncio
async def test_status_lines_each_get_their_own_line() -> None:
    """Ensure three outcomes render as three separate lines, not one paragraph."""
    output = await _render(STATUS_LINES)
    assert sum("not fixed" in line for line in output.splitlines()) == 3


@pytest.mark.asyncio
async def test_status_lines_survive_arriving_in_separate_chunks() -> None:
    """Preserve status lines when text arrives in separate stream chunks."""
    output = await _render(*(f"{part}\n" for part in STATUS_LINES.split("\n")))
    assert sum("not fixed" in line for line in output.splitlines()) == 3


@pytest.mark.asyncio
async def test_ordinary_prose_is_still_reflowed() -> None:
    """Verify ordinary prose reflows without status-line break preservation."""
    output = await _render("The base branch is red.\nEvery PR on it inherits the failure.")
    assert "red. Every PR" in output


@pytest.mark.asyncio
async def test_tables_still_render_as_tables() -> None:
    """Verify markdown tables render as tables without status-line modifications."""
    output = await _render("| PR | Result |\n| --- | --- |\n| #51 | ⚠ blocked |\n")
    assert "─" in output
    assert "| PR | Result |" not in output


POLICY_DENIAL = (
    "Denied by policy 'dry_run_block_push_sandboxed'. "
    "(\"denied by pre-tool hook: Denied by policy 'dry_run_block_push_sandboxed'.\")"
)

WORKSPACE_DENIAL = (
    'Access to path "/Users/kweinmeister/Projects/dependency-director" is denied. '
    "It is outside the allowed workspace directories: [/tmp/ws1 /tmp/ws2] "
    '("denied by pre-tool hook: Access to path '
    '"/Users/kweinmeister/Projects/dependency-director" is denied. '
    'It is outside the allowed workspace directories: [/tmp/ws1 /tmp/ws2]")'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("denial_text", "expected_policy"),
    [
        (POLICY_DENIAL, "dry_run_block_push_sandboxed"),
        (WORKSPACE_DENIAL, "workspace_only"),
    ],
    ids=["policy_rule", "workspace_confinement"],
)
async def test_denial_renders_as_one_labelled_line(denial_text: str, expected_policy: str) -> None:
    """Render policy denial as a single labelled line without raw hook prose."""
    output = (await _render(denial_text)).strip()
    assert output.count("\n") == 0, f"denial spilled across lines: {output!r}"
    assert expected_policy in output
    assert "denied by pre-tool hook" not in output


@pytest.mark.asyncio
async def test_prose_about_a_denial_is_left_as_prose() -> None:
    """Preserve model prose discussing a denial without stripping it."""
    said = "I saw Denied by policy 'x' and treated it as the expected simulated push."
    output = await _render(said)
    assert "treated it as the expected simulated push" in output


@pytest.mark.asyncio
async def test_a_denial_does_not_swallow_text_around_it() -> None:
    """Ensure a policy denial preserves preceding and succeeding text."""
    output = await _render(f"{POLICY_DENIAL}\n\nThe fix is verified and ready.")
    assert "The fix is verified and ready." in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("denial_text", "expected_policy", "trailing"),
    [
        (POLICY_DENIAL, "dry_run_block_push_sandboxed", "✓ #57 fix pushed"),
        (WORKSPACE_DENIAL, "workspace_only", "✓ #43 conflict resolved"),
    ],
    ids=["policy_rule", "workspace_confinement"],
)
async def test_denial_preserves_trailing_text(denial_text: str, expected_policy: str, trailing: str) -> None:
    """Preserve trailing output in the same chunk following a policy denial."""
    output = await _render(f"{denial_text}{trailing}")
    assert "denied by pre-tool hook" not in output
    assert f"blocked by policy '{expected_policy}'" in output
    assert trailing in output


@pytest.mark.asyncio
async def test_code_fences_are_left_alone() -> None:
    """Fenced lines starting with status glyphs stay inside the markdown code block."""
    output = await _render("```\n✓ example output\n```\n", repo_label="demo")
    assert "✓ example output" in output
    assert "[demo] ✓ example output" not in output


@pytest.mark.parametrize(
    ("raw_args", "expected_str"),
    [
        (
            {"pr_number": 154.0, "owner": "kweinmeister", "ratio": 1.5, "flag": True},
            "pr_number=154, owner='kweinmeister', ratio=1.5, flag=True",
        ),
        (
            {"ids": [154.0, 156.0], "nested": {"target": 42.0, "ratio": 2.5}},
            "ids=[154, 156], nested={'target': 42, 'ratio': 2.5}",
        ),
    ],
    ids=["flat_primitives", "nested_containers"],
)
def test_format_tool_args_normalizes_floats(
    raw_args: dict[str, Any],
    expected_str: str,
) -> None:
    """Format whole-number floats from protobuf structs as ints."""
    assert format_tool_args(raw_args) == expected_str


def test_format_tool_args_truncates_long_strings() -> None:
    """Truncate long argument strings with an ellipsis."""
    args = {"data": "x" * 200}
    formatted = format_tool_args(args, max_len=30)
    assert len(formatted) == 30
    assert formatted.endswith("...")


@pytest.mark.asyncio
async def test_render_tool_call_formats_pr_number_as_int() -> None:
    """Render tool calls with whole-number float arguments without decimal points."""
    call = types.ToolCall(
        name="get_pr_status",
        args={"owner": "kweinmeister", "pr_number": 154.0, "repo": "agent-design-patterns"},
    )
    output = await _render(call, console_width=120)
    assert "pr_number=154" in output
    assert "154.0" not in output


@pytest.mark.asyncio
async def test_render_tool_call_shortens_workspace_and_skill_paths() -> None:
    """Strip long temp workspace and skills prefixes so filenames stay visible."""
    workspace = "/var/folders/4x/9jqqft7d09z48y65tc6snnwc00l9wv/T/dependency-director-3e18d59a"
    calls = [
        types.ToolCall(
            name="edit_file",
            args={"file_path": f"{workspace}/voting-agent/frontend/main.py"},
        ),
        types.ToolCall(
            name="run_command_sandboxed",
            args={"command_line": "uv run ty check", "working_dir": f"{workspace}/voting-agent"},
        ),
        types.ToolCall(
            name="view_file",
            args={"file_path": f"{SKILLS_PATH}/code-review-and-quality/SKILL.md"},
        ),
        types.ToolCall(
            name="list_dir",
            args={"working_dir": workspace},
        ),
        types.ToolCall(
            name="list_dir",
            args={"working_dir": f"{workspace}/"},
        ),
    ]
    output = await _render(*calls, console_width=140, workspace_tmp=workspace)
    assert "voting-agent/frontend/main.py" in output
    assert "  $ uv run ty check" in output
    assert "  📄 skills/code-review-and-quality/SKILL.md" in output
    assert output.count("working_dir='.'") == 2
    assert "/var/folders/" not in output


@pytest.mark.asyncio
async def test_render_compact_run_command_and_view_file_with_and_without_repo_label() -> None:
    """Render run_command_sandboxed as '$ cmd' and view_file as '📄 path', falling back to 🔧."""
    workspace = "/tmp/ws-demo"
    calls = [
        types.ToolCall(
            name="run_command_sandboxed",
            args={"command_line": "uv run pytest tests/", "working_dir": f"{workspace}/demo"},
        ),
        types.ToolCall(
            name="view_file",
            args={"file_path": f"{workspace}/demo/pyproject.toml"},
        ),
        types.ToolCall(
            name="merge_bot_pr",
            args={"owner": "org", "repo": "demo", "pr_number": 42.0},
        ),
    ]

    plain = await _render(*calls, console_width=120, workspace_tmp=workspace)
    assert "  $ uv run pytest tests/" in plain
    assert "run_command_sandboxed" not in plain
    assert "  📄 demo/pyproject.toml" in plain
    assert "view_file" not in plain
    assert "  🔧 merge_bot_pr(pr_number=42)" in plain

    labeled = await _render(*calls, console_width=120, workspace_tmp=workspace, repo_label="demo")
    assert "  [demo] $ uv run pytest tests/" in labeled
    assert "  [demo] 📄 demo/pyproject.toml" in labeled
    assert "  [demo] 🔧 merge_bot_pr(pr_number=42)" in labeled


def test_format_tool_call_falls_back_to_generic_when_expected_key_missing() -> None:
    """Fall back to generic 🔧 rendering if run_command_sandboxed/view_file lack a non-empty primary key."""
    cmd_text = format_tool_call("run_command_sandboxed", {"working_dir": "."})
    assert cmd_text.plain == "  🔧 run_command_sandboxed(working_dir='.')"
    empty_cmd_text = format_tool_call("run_command_sandboxed", {"command_line": "   "})
    assert empty_cmd_text.plain == "  🔧 run_command_sandboxed(command_line='   ')"
    view_text = format_tool_call("view_file", {"start_line": 1})
    assert view_text.plain == "  🔧 view_file(start_line=1)"
    empty_view_text = format_tool_call("view_file", {"file_path": ""})
    assert empty_view_text.plain == "  🔧 view_file(file_path='')"


def test_format_tool_call_normalizes_multiline_command_line() -> None:
    """Collapse embedded newlines, blank lines, and indentation in run_command_sandboxed commands."""
    text = format_tool_call(
        "run_command_sandboxed",
        {"command_line": "\n  uv sync  \n\n  uv run pytest tests/\n  "},
        repo_label="demo",
    )
    assert text.plain == "  [demo] $ uv sync uv run pytest tests/"
    assert "\n" not in text.plain


@pytest.mark.asyncio
async def test_ephemeral_file_links_are_stripped_from_summary() -> None:
    """Replace dead workspace file:// links with inline code while keeping https links."""
    summary = (
        "Guarded [ModelArmorClient](file:///var/folders/4x/tmp/voting-agent/frontend/main.py#L32-L38) "
        "in [`frontend/main.py`](file:///var/folders/4x/tmp/voting-agent/frontend/main.py) "
        "and opened [PR #121](https://github.com/owner/repo/pull/121)."
    )
    output = await _render(summary, console_width=140)
    assert "ModelArmorClient" in output
    assert "frontend/main.py" in output
    assert "file://" not in output
    assert "/var/folders/" not in output
    assert "PR #121" in output
    assert "[PR #121](https://github.com/owner/repo/pull/121)" in strip_ephemeral_file_links(summary)


def test_strip_ephemeral_file_links_leaves_code_fences_alone() -> None:
    """Leave markdown inside fenced code blocks untouched."""
    fenced = "```\n[example](file:///tmp/example.py)\n```\n"
    assert strip_ephemeral_file_links(fenced) == fenced


@pytest.mark.asyncio
async def test_bullet_status_lines_each_get_their_own_line() -> None:
    """Ensure consecutive '•' status bullets render on separate lines, not one paragraph."""
    bullets = (
        "• #39: bump ruff from 0.8 to 0.9\n• #40: bump pytest from 8.2 to 8.3\n• #41: bump httpx from 0.27 to 0.28"
    )
    output = await _render(bullets)
    assert sum("bump " in line for line in output.splitlines()) == 3


def test_format_tool_args_omits_requested_keys() -> None:
    """Omit specified keys while leaving default behavior unchanged."""
    args = {"owner": "kweinmeister", "repo": "demo", "pr_number": 155.0}
    assert format_tool_args(args, omit_keys=("owner", "repo")) == "pr_number=155"
    assert "owner='kweinmeister'" in format_tool_args(args)


@pytest.mark.asyncio
async def test_render_agent_response_omits_owner_repo_and_never_wraps_long_tool_calls() -> None:
    """Tool calls omit repetitive owner/repo kwargs and truncate cleanly inside 80 cols."""
    calls = [
        types.ToolCall(
            name="get_pr_status",
            args={"owner": "kweinmeister", "repo": "my-repo", "pr_number": 155.0},
        ),
        types.ToolCall(
            name="run_command_sandboxed",
            args={"command_line": "uv run pytest " + "a" * 120, "working_dir": "my-repo"},
        ),
    ]
    output = await _render(*calls, console_width=80)
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 2
    assert "get_pr_status(pr_number=155)" in lines[0]
    assert "owner=" not in lines[0]
    assert "repo=" not in lines[0]
    assert all(line.startswith("  ") for line in lines)
    assert all(len(line) <= 80 for line in lines)


@pytest.mark.asyncio
async def test_render_agent_response_with_repo_label_prefixes_tools_denials_and_status() -> None:
    """Concurrent runs tag tool calls, policy denials, and status lines with [repo_label]."""
    chunks: list[Any] = [
        types.ToolCall(name="get_pr_status", args={"owner": "org", "repo": "my-repo", "pr_number": 7.0}),
        f"{POLICY_DENIAL}✓ #7 fix pushed\n⚠ #8 not fixed: red base\n\nPlain prose line.\n```\n✓ fenced\n```\n",
    ]
    output = await _render(*chunks, console_width=100, repo_label="my-repo")
    assert "[my-repo] 🔧 get_pr_status(pr_number=7)" in output
    assert "[my-repo] ⏭ blocked by policy 'dry_run_block_push_sandboxed'" in output
    assert "[my-repo] ✓ #7 fix pushed" in output
    assert "[my-repo] ⚠ #8 not fixed: red base" in output
    assert "Plain prose line." in output
    assert "[my-repo] ✓ fenced" not in output


def test_build_token_usage_panel_fits_80_columns_without_pipes() -> None:
    """Token usage panel renders two aligned rows at 80 cols with no '|' separators."""
    usage = TokenUsage(
        input_tokens=12_345_678,
        cached_tokens=9_876_543,
        output_tokens=1_234_567,
        thinking_tokens=654_321,
        total_tokens=13_580_245,
    )
    console = _recording_console(80)
    console.print(build_token_usage_panel("kweinmeister/narrative-analyzer", usage))
    rendered = console.export_text()

    assert "|" not in rendered
    assert "Token Usage — kweinmeister/narrative-analyzer" in rendered
    assert "Input: 12,345,678 (Cached: 9,876,543)" in rendered
    assert "Output: 1,234,567 (Thinking: 654,321)" in rendered
    assert "Total: 13,580,245" in rendered
    body_lines = [line for line in rendered.splitlines() if line.startswith("│")]
    assert len(body_lines) == 2
    assert all(len(line) <= 80 for line in rendered.splitlines())


def test_build_run_summary_panel_fits_80_columns_and_escapes_owner() -> None:
    """Run summary panel renders cleanly at 80 cols, escapes owner markup, and omits empty rows."""
    usage = TokenUsage(
        input_tokens=1_300,
        cached_tokens=500,
        output_tokens=325,
        thinking_tokens=125,
        total_tokens=1_625,
    )
    console = _recording_console(80)
    console.print(
        build_run_summary_panel(
            "[bold]org",
            scanned=48,
            completed=5,
            incomplete=[],
            idle=41,
            failed=["org/repo-a", "org/repo-b"],
            total_usage=usage,
        ),
    )
    rendered = console.export_text()

    assert "|" not in rendered
    assert "Run Summary — [bold]org" in rendered
    assert "48 scanned, 5 completed, 41 idle, 2 failed" in rendered
    assert "Input: 1,300 (Cached: 500)" in rendered
    assert "Output: 325 (Thinking: 125)" in rendered
    assert "Total: 1,625" in rendered
    assert "Failed" in rendered
    assert "org/repo-a, org/repo-b" in rendered
    assert "Incomplete" not in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())


def test_build_run_summary_panel_handles_large_token_totals_at_80_columns() -> None:
    """Nine-digit multi-repo token totals stay unwrapped on their own lines at 80 cols."""
    usage = TokenUsage(
        input_tokens=123_456_789,
        cached_tokens=98_765_432,
        output_tokens=12_345_678,
        thinking_tokens=9_876_543,
        total_tokens=135_802_467,
    )
    console = _recording_console(80)
    console.print(
        build_run_summary_panel(
            "large-org",
            scanned=100,
            completed=42,
            incomplete=[],
            idle=58,
            failed=[],
            total_usage=usage,
        ),
    )
    rendered = console.export_text()

    assert "|" not in rendered
    assert "Input: 123,456,789 (Cached: 98,765,432)" in rendered
    assert "Output: 12,345,678 (Thinking: 9,876,543)" in rendered
    assert "Total: 135,802,467" in rendered
    assert "PRs" not in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())


def test_format_tool_call_shortens_embedded_paths_in_run_command() -> None:
    """Shorten workspace and skill prefixes embedded in shell commands and env assignments."""
    workspace = "/var/folders/4x/9jqqft7d09z48y65tc6snnwc00l9wv/T/dependency-director-3e18d59a"
    prefixes = [(workspace, ""), (str(SKILLS_PATH), "skills/")]

    env_cmd = format_tool_call(
        "run_command_sandboxed",
        {
            "command_line": (f"env GOCACHE={workspace}/cache XDG_CONFIG_HOME={workspace}/.config go vet ./..."),
        },
        path_prefixes=prefixes,
    )
    assert env_cmd.plain == "  $ env GOCACHE=cache XDG_CONFIG_HOME=.config go vet ./..."

    bare_cmd = format_tool_call(
        "run_command_sandboxed",
        {"command_line": f'cd {workspace} && cat "{workspace}/repo/main.py" && ls {workspace}/'},
        path_prefixes=prefixes,
    )
    assert bare_cmd.plain == '  $ cd . && cat "repo/main.py" && ls .'

    sibling_cmd = format_tool_call(
        "run_command_sandboxed",
        {"command_line": f"ls {workspace}-other/file.py"},
        path_prefixes=prefixes,
    )
    assert sibling_cmd.plain == f"  $ ls {workspace}-other/file.py"

    skill_cmd = format_tool_call(
        "run_command_sandboxed",
        {"command_line": f"cat {SKILLS_PATH}/code-review-and-quality/SKILL.md"},
        path_prefixes=prefixes,
    )
    assert skill_cmd.plain == "  $ cat skills/code-review-and-quality/SKILL.md"


def test_build_run_summary_panel_renders_prs_row_omitting_zero_buckets() -> None:
    """Show the PRs row with non-zero buckets only, and omit it when all counts are zero."""
    usage = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)

    console = _recording_console(80)
    console.print(
        build_run_summary_panel(
            "org",
            scanned=5,
            completed=3,
            incomplete=[],
            idle=2,
            failed=[],
            total_usage=usage,
            pr_counts=PrCounts(merged=12, fixed=2, rebased=4, skipped=1),
        ),
    )
    rendered = console.export_text()
    assert "PRs" in rendered
    assert "12 merged, 2 fixed, 4 rebase requested, 1 skipped" in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())

    partial_console = _recording_console(80)
    partial_console.print(
        build_run_summary_panel(
            "org",
            scanned=2,
            completed=1,
            incomplete=[],
            idle=1,
            failed=[],
            total_usage=usage,
            pr_counts=PrCounts(merged=3),
        ),
    )
    partial_rendered = partial_console.export_text()
    assert "3 merged" in partial_rendered
    assert "fixed" not in partial_rendered
    assert "rebase requested" not in partial_rendered

    empty_console = _recording_console(80)
    empty_console.print(
        build_run_summary_panel(
            "org",
            scanned=2,
            completed=1,
            incomplete=[],
            idle=1,
            failed=[],
            total_usage=usage,
            pr_counts=PrCounts(),
        ),
    )
    empty_rendered = empty_console.export_text()
    assert "PRs" not in empty_rendered


def test_render_run_summary_rolls_up_pr_counts() -> None:
    """render_run_summary sums PrCounts from every RepoRunResult into the PRs row."""
    console = _recording_console(80)
    render_run_summary(
        console,
        "my-org",
        [
            RepoRunResult(
                repo="my-org/a",
                status="completed",
                usage=TokenUsage(total_tokens=10),
                pr_counts=PrCounts(merged=2, fixed=1),
            ),
            RepoRunResult(
                repo="my-org/b",
                status="completed",
                usage=TokenUsage(total_tokens=20),
                pr_counts=PrCounts(merged=1, rebased=2, skipped=1),
            ),
        ],
    )
    rendered = console.export_text()
    assert "PRs" in rendered
    assert "3 merged, 1 fixed, 2 rebase requested, 1 skipped" in rendered


@pytest.mark.parametrize(
    ("visibility", "dry_run", "expected_title"),
    [
        ("all", False, "Run Summary — org"),
        ("all", True, "Run Summary — org (dry-run)"),
        ("private", False, "Run Summary — org (private)"),
        ("private", True, "Run Summary — org (private · dry-run)"),
    ],
)
def test_build_run_summary_panel_title_includes_scope(
    visibility: RepoVisibility,
    *,
    dry_run: bool,
    expected_title: str,
) -> None:
    """Include active visibility and dry-run scope in the Run Summary panel title."""
    console = _recording_console(80)
    console.print(
        build_run_summary_panel(
            "org",
            scanned=2,
            completed=1,
            incomplete=[],
            idle=1,
            failed=[],
            total_usage=TokenUsage(),
            visibility=visibility,
            dry_run=dry_run,
        ),
    )
    rendered = console.export_text()
    assert expected_title in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())


_LONG_GO_CACHE = "/var/folders/4x/9jqgft7d09z48y65tc6snnwc00l9wv/T/dependency-director-cache/go/build"
_LONG_PARENT_SHORT_LEAF = "/very/long/parent-directory-name/cache"
_LONG_LEAF = "/tmp/extremely-long-single-filename-bundle.pem"


@pytest.mark.parametrize(
    ("command_line", "expected"),
    [
        # Path compaction tiers: tail_two, tail_one, and last-resort tail slice
        (f"env GOCACHE={_LONG_GO_CACHE} go test ./...", "  $ env GOCACHE=…/go/build go test ./..."),
        (f"env CACHE={_LONG_PARENT_SHORT_LEAF} pytest", "  $ env CACHE=…/cache pytest"),
        (
            f"env CERT={_LONG_LEAF} curl https://example.com",
            "  $ env CERT=…gle-filename-bundle.pem curl https://example.com",
        ),
        # Short values and non-env commands untouched
        (
            "env SSL_CERT_FILE=/etc/ssl/cert.pem go mod download",
            "  $ env SSL_CERT_FILE=/etc/ssl/cert.pem go mod download",
        ),
        (f"ls {_LONG_GO_CACHE}", f"  $ ls {_LONG_GO_CACHE}"),
        # Quoted values (double, single, and containing &&)
        (f'env FOO="{_LONG_GO_CACHE}" pytest -q', '  $ env FOO="…/go/build" pytest -q'),
        (f"env FOO='{_LONG_GO_CACHE}' pytest -q", "  $ env FOO='…/go/build' pytest -q"),
        (
            'env MSG="hello && BAR=abcdefghijklmnopqrstuvwxyz123456" pytest',
            '  $ env MSG="hello && BAR=abcdefghij…" pytest',
        ),
        # Non-path long value
        (
            "env FLAGS=abcdefghijklmnopqrstuvwxyz123456 pytest",
            "  $ env FLAGS=abcdefghijklmnopqrstuvw… pytest",
        ),
        # Bare leading KEY=val, path-prefixed env, nested env, and case-insensitive Env
        (f"GOCACHE={_LONG_GO_CACHE} go test ./...", "  $ GOCACHE=…/go/build go test ./..."),
        (f"/usr/bin/env GOCACHE={_LONG_GO_CACHE} go test ./...", "  $ /usr/bin/env GOCACHE=…/go/build go test ./..."),
        (f"Env GOCACHE={_LONG_GO_CACHE} go test ./...", "  $ Env GOCACHE=…/go/build go test ./..."),
        (f"env -i env GOCACHE={_LONG_GO_CACHE} go test", "  $ env -i env GOCACHE=…/go/build go test"),
        # env flags, quoted flag arguments with spaces, and -- terminator
        (f"env -i -u OLD GOCACHE={_LONG_GO_CACHE} go test", "  $ env -i -u OLD GOCACHE=…/go/build go test"),
        (
            f'env -C "/tmp/my repo" GOCACHE={_LONG_GO_CACHE} go test',
            '  $ env -C "/tmp/my repo" GOCACHE=…/go/build go test',
        ),
        (f"env -- FOO={_LONG_GO_CACHE}", f"  $ env -- FOO={_LONG_GO_CACHE}"),
        # Empty unquoted env assignment does not abort compaction
        (
            f"env GOFLAGS= GOCACHE={_LONG_GO_CACHE} go test ./...",
            "  $ env GOFLAGS= GOCACHE=…/go/build go test ./...",
        ),
        # Compound separators (&& and ||)
        (
            f"cd repo && env GOCACHE={_LONG_GO_CACHE} go test ./...",
            "  $ cd repo && env GOCACHE=…/go/build go test ./...",
        ),
        (
            f"false || env GOCACHE={_LONG_GO_CACHE} go test ./...",
            "  $ false || env GOCACHE=…/go/build go test ./...",
        ),
        # Post-executable KEY=val args and quoted && inside non-env commands stay untouched
        (f"pytest FOO={_LONG_GO_CACHE}", f"  $ pytest FOO={_LONG_GO_CACHE}"),
        (
            'git commit -m "fix a && BAR=abcdefghijklmnopqrstuvwxyz123456"',
            '  $ git commit -m "fix a && BAR=abcdefghijklmnopqrstuvwxyz123456"',
        ),
        (
            'echo "a || env BAR=abcdefghijklmnopqrstuvwxyz123456 baz"',
            '  $ echo "a || env BAR=abcdefghijklmnopqrstuvwxyz123456 baz"',
        ),
    ],
)
def test_format_tool_call_compacts_long_env_values(command_line: str, expected: str) -> None:
    """Compact oversized leading env values while leaving commands and quoted args intact."""
    rendered = format_tool_call("run_command_sandboxed", {"command_line": command_line})
    assert rendered.plain == expected


def test_build_plan_summary_panel_and_render_plan_summary() -> None:
    """Render Plan Summary with non-zero action counts, visibility scope, failures, and 80-col safety."""
    report = PlanReport(
        target="my-org",
        visibility="private",
        repos=[
            RepoPlan(
                repo="my-org/a",
                status="planned",
                prs=[
                    PlannedPr(
                        number=1,
                        title="bump foo",
                        author="dependabot[bot]",
                        head_sha="abc",
                        base_ref="main",
                        ci_status="GREEN",
                        merge_status="CLEAN",
                        action="merge",
                    ),
                    PlannedPr(
                        number=2,
                        title="bump bar",
                        author="dependabot[bot]",
                        head_sha="def",
                        base_ref="main",
                        ci_status="RED",
                        merge_status="CLEAN",
                        action="fix",
                    ),
                ],
            ),
            RepoPlan(repo="my-org/b", status="no_prs"),
            RepoPlan(repo="my-org/c", status="failed", error="boom"),
        ],
    )
    console = _recording_console(80)
    render_plan_summary(console, report)
    rendered = console.export_text()
    assert "Plan Summary — my-org (private)" in rendered
    assert "3 scanned, 1 with PRs, 1 idle, 1 failed" in rendered
    assert "Planned PRs" in rendered
    assert "1 merge, 1 fix" in rendered
    assert "Failed" in rendered
    assert "my-org/c" in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())
    panel = build_plan_summary_panel(report)
    assert panel.style == "none"
    assert panel.border_style == "warning"

    empty_report = PlanReport(target="my-org", repos=[RepoPlan(repo="my-org/b", status="no_prs")])
    empty_console = _recording_console(80)
    render_plan_summary(empty_console, empty_report)
    empty_rendered = empty_console.export_text()
    assert "Plan Summary — my-org" in empty_rendered
    assert "(all)" not in empty_rendered
    assert "Planned PRs" not in empty_rendered
    assert "Failed" not in empty_rendered
    empty_panel = build_plan_summary_panel(empty_report)
    assert empty_panel.style == "none"
    assert empty_panel.border_style == "info"


def test_format_unified_diff_styles_and_preserves_markup_literals() -> None:
    """Style unified diff prefixes, combined diffs, long lines, and literal Rich markup."""
    long_line = "+" + ("x" * 520)
    patch = (
        "diff --git a/app.py b/app.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,3 +1,3 @@\n"
        " context [bold red]literal[/bold red]\n"
        "-old = 1\n"
        "+new = 2 \x1b[31mred\x1b[0m \x1b]52;c;YWJj\x07\n"
        "--combined_del = 1\n"
        "++combined_add = 2\n"
        f"{long_line}"
    )
    rendered = format_unified_diff(patch)
    styles = [span.style for span in rendered.spans]
    assert "diff.header" in styles
    assert "diff.meta" in styles
    assert "diff.hunk" in styles
    assert "diff.del" in styles
    assert "diff.add" in styles
    assert "[bold red]literal[/bold red]" in rendered.plain
    assert "\x1b" not in rendered.plain
    assert "… [line truncated]" in rendered.plain


def test_build_diff_preview_panel_and_render_diff_preview() -> None:
    """Render branch + uncommitted dry-run diffs, lockfile notes, and truncation within 80 cols."""
    preview = WorkspaceDiffPreview(
        repo="org/demo",
        branches=[
            BranchDiffPreview(
                branch="pr-12",
                extra_branches=["dependency-director/fix-12"],
                pr_number=12,
                pr_title="bump pkg",
                commit_subjects=["fix test failure"],
                stat=" app.py | 2 +-\n uv.lock | 100 ++++----",
                patch="diff --git a/app.py b/app.py\n-old = 1\n+new = 2",
                omitted_lockfiles=["\x1b[31muv.lock\x1b[0m"],
                total_patch_lines=20,
                truncated=True,
                has_merge_commits=True,
            ),
        ],
        uncommitted=UncommittedDiffPreview(
            stat=" README.md | 1 +",
            patch="diff --git a/README.md b/README.md\n+note",
            untracked_files=[".env"],
        ),
    )
    console = _recording_console(80)
    render_diff_preview(console, preview)
    output = console.export_text()

    assert "Dry-Run Diff Preview — org/demo" in output
    assert "Branch pr-12 (also: dependency-director/fix-12)" in output
    assert "PR #12: bump pkg" in output
    assert "[includes merge]" in output
    assert "fix test failure" in output
    assert "(lockfile patch omitted: uv.lock)" in output
    assert "truncated: showing 3 of 20 lines" in output
    assert "Uncommitted working tree changes" in output
    assert "? .env" in output
    assert all(len(line) <= 80 for line in output.splitlines())
    assert build_diff_preview_panel(preview).border_style == "info"


def test_render_repo_header_wraps_long_dry_run_metadata_at_80_cols() -> None:
    """Wrap model/mode metadata below the rule when it would truncate at 80 cols."""
    narrow = _recording_console(80)
    render_repo_header(
        narrow,
        "kweinmeister/markdown-table-to-image-mcp",
        "gemini-helium",
        "Developer API · dry-run",
    )
    narrow_text = narrow.export_text()
    narrow_lines = [line for line in narrow_text.splitlines() if line.strip()]
    assert len(narrow_lines) == 2
    assert "kweinmeister/markdown-table-to-image-mcp" in narrow_lines[0]
    assert "(gemini-helium · Developer API · dry-run)" in narrow_lines[1]
    assert all(len(line) <= 80 for line in narrow_lines)

    wide = _recording_console(120)
    render_repo_header(
        wide,
        "kweinmeister/markdown-table-to-image-mcp",
        "gemini-helium",
        "Developer API · dry-run",
    )
    wide_lines = [line for line in wide.export_text().splitlines() if line.strip()]
    assert len(wide_lines) == 1
    assert "dry-run" in wide_lines[0]

    literal_console = _recording_console(120)
    render_repo_header(literal_console, "org/repo", "gemini-helium", "[dry-run]")
    assert "(gemini-helium · [dry-run])" in literal_console.export_text()


def test_render_facade_all_and_no_metrics_reexports() -> None:
    """Ensure render.__all__ is complete, unshadowed, and excludes metrics symbols."""
    assert render_pkg.__all__ == sorted(render_pkg.__all__)
    for name in render_pkg.__all__:
        assert hasattr(render_pkg, name), f"Missing exported symbol {name!r} on dependency_director.render"

    assert isinstance(render_pkg.console, Console)
    base_mod = importlib.import_module("dependency_director.render.base")
    assert inspect.ismodule(base_mod)

    metrics_symbols = {
        "TokenUsage",
        "PrCounts",
        "RepoRunResult",
        "PrOutcome",
        "extract_pr_outcome",
        "parse_pr_outcomes",
        "extract_token_usage",
    }
    assert metrics_symbols.isdisjoint(dir(render_pkg))


@pytest.mark.asyncio
async def test_emit_line_and_tool_error_hook_escape_markup_and_strip_ansi() -> None:
    """Dynamic brackets, emoji shortcodes, and ANSI sequences render literally."""
    from dependency_director.main import ToolErrorHook
    from dependency_director.render import emit_line

    buf_console = _recording_console(120, highlight=True)
    emit_line(buf_console, "\x1b[31m[red] [deps] [/tool.fail] :package: :bug: bump foo 123\x1b[0m")
    rendered = buf_console.export_text()
    assert "[red] [deps] [/tool.fail] :package: :bug: bump foo 123" in rendered
    assert "📦" not in rendered
    assert "🐛" not in rendered
    assert "\x1b[" not in rendered

    hook = ToolErrorHook(repo_label="red")
    with patch("dependency_director.main.console", buf_console):
        await hook.run(None, RuntimeError("\x1b[33mboom [deps] [/tool.fail]\x1b[0m"))
    hook_out = buf_console.export_text()
    assert "[red] Tool error: RuntimeError: boom [deps] [/tool.fail]" in hook_out
    assert "\x1b[" not in hook_out


def test_configure_logging_idempotent_stderr_and_repo_context(capsys: pytest.CaptureFixture[str]) -> None:
    """configure_logging attaches once, strips ANSI, formats tracebacks, and prefixes repo on stderr."""
    import logging

    from dependency_director.logging_config import configure_logging, current_repo

    root_logger = logging.getLogger()
    configure_logging()
    configure_logging()
    dd_handlers = [h for h in root_logger.handlers if getattr(h, "_dd_handler", False)]
    assert len(dd_handlers) == 1

    test_logger = logging.getLogger("dependency_director.test_ctx")
    token = current_repo.set("org/demo")
    try:
        test_logger.warning("\x1b[31mrate limit hit\x1b[0m")
    finally:
        current_repo.reset(token)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[org/demo]" in captured.err
    assert "rate limit hit" in captured.err
    assert "\x1b[" not in captured.err

    token = current_repo.set("org/demo")
    try:
        try:
            raise RuntimeError("boom inside log")
        except RuntimeError:
            test_logger.exception("repo failed")
    finally:
        current_repo.reset(token)
    exc_captured = capsys.readouterr()
    assert exc_captured.out == ""
    assert "[org/demo]" in exc_captured.err
    assert "RuntimeError: boom inside log" in exc_captured.err

    # Direct formatter check ensures record.msg itself is never mutated.
    record = logging.LogRecord("dependency_director.test", logging.WARNING, "", 0, "raw message", (), None)
    formatter = dd_handlers[0].formatter
    assert formatter is not None
    token = current_repo.set("org/other")
    try:
        formatted = formatter.format(record)
    finally:
        current_repo.reset(token)
    assert formatted == "[org/other] raw message"
    assert record.msg == "raw message"

    dd_logger = logging.getLogger("dependency_director")
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    configure_logging(level=logging.DEBUG)
    assert dd_handlers[0].level == logging.DEBUG
    assert root_logger.level == logging.WARNING
    assert dd_logger.level == logging.DEBUG
    assert httpx_logger.level == logging.WARNING
    assert httpcore_logger.level == logging.WARNING

    configure_logging(level=logging.ERROR)
    assert dd_handlers[0].level == logging.ERROR
    assert root_logger.level == logging.WARNING
    assert dd_logger.level == logging.ERROR
    assert httpx_logger.level == logging.ERROR
    assert httpcore_logger.level == logging.ERROR


def test_configure_logging_error_level_keeps_sdk_warnings_for_collector(capsys: pytest.CaptureFixture[str]) -> None:
    """Under --log-level error, root WARNING records stay off stderr yet reach SdkIssueCollector."""
    import logging

    from dependency_director.logging_config import SdkIssueCollector, configure_logging

    configure_logging(level=logging.ERROR)
    collector = SdkIssueCollector("org/demo")
    root_logger = logging.getLogger()
    root_logger.addHandler(collector)
    try:
        logging.getLogger("google.antigravity.sdk").warning("System step error: loop detected")
    finally:
        root_logger.removeHandler(collector)

    assert capsys.readouterr().err == ""
    assert collector.messages == ["System step error: loop detected"]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (float("nan"), "0.0s"),
        (float("inf"), "0.0s"),
        (float("-inf"), "0.0s"),
        (-1.0, "0.0s"),
        (0.0, "0.0s"),
        (0.42, "0.4s"),
        (12.34, "12.3s"),
        (59.94, "59.9s"),
        (59.96, "1m 0s"),
        (74.2, "1m 14s"),
        (3599.6, "1h 0m"),
        (3720.0, "1h 2m"),
    ],
)
def test_format_duration(seconds: float, expected: str) -> None:
    """Format elapsed seconds across sub-minute, minute, hour, and rounding boundaries."""
    assert format_duration(seconds) == expected


def test_panels_display_duration_only_when_provided_and_fit_80_columns() -> None:
    """Token Usage, Run Summary, and Plan Summary show Duration only when set and stay <= 80 cols."""
    usage = TokenUsage(
        input_tokens=123_456_789,
        cached_tokens=98_765_432,
        output_tokens=12_345_678,
        thinking_tokens=9_876_543,
        total_tokens=135_802_467,
    )
    tok_console = _recording_console(80)
    tok_console.print(build_token_usage_panel("kweinmeister/narrative-analyzer", usage, duration_seconds=45_240.0))
    tok_out = tok_console.export_text()
    assert "Duration: 12h 34m" in tok_out
    assert len([line for line in tok_out.splitlines() if line.startswith("│")]) == 2
    assert all(len(line) <= 80 for line in tok_out.splitlines())

    run_console = _recording_console(80)
    render_run_summary(
        run_console,
        "org",
        [RepoRunResult(repo="org/a", status="completed", usage=usage)],
        duration_seconds=12.3,
    )
    run_out = run_console.export_text()
    assert "Duration" in run_out
    assert "12.3s" in run_out
    assert all(len(line) <= 80 for line in run_out.splitlines())

    run_no_dur = _recording_console(80)
    render_run_summary(run_no_dur, "org", [RepoRunResult(repo="org/a", status="completed")])
    assert "Duration" not in run_no_dur.export_text()

    report_with_dur = PlanReport(target="org", duration_seconds=0.4)
    plan_console = _recording_console(80)
    render_plan_summary(plan_console, report_with_dur)
    plan_out = plan_console.export_text()
    assert "Duration" in plan_out
    assert "0.4s" in plan_out
    assert all(len(line) <= 80 for line in plan_out.splitlines())

    plan_override = _recording_console(80)
    render_plan_summary(plan_override, report_with_dur, duration_seconds=3720.0)
    assert "1h 2m" in plan_override.export_text()

    plan_no_dur = _recording_console(80)
    render_plan_summary(plan_no_dur, PlanReport(target="org"))
    assert "Duration" not in plan_no_dur.export_text()


def test_configure_logging_disables_repr_highlighter_and_keywords() -> None:
    """RichHandler disables ReprHighlighter, HTTP keyword highlighting, and uses [%X] timestamps."""
    import logging

    from dependency_director.logging_config import configure_logging

    configure_logging()
    handler = next(h for h in logging.getLogger().handlers if getattr(h, "_dd_handler", False))
    assert isinstance(handler, RichHandler)
    assert isinstance(handler.highlighter, NullHighlighter)
    assert handler.keywords == []
    assert handler._log_render.time_format == "[%X]"


def test_theme_exports_semantic_tokens_and_shared_consoles_disable_emoji() -> None:
    """THEME exports all semantic tokens without unused tool.ok; shared consoles disable emoji."""
    expected_tokens = {
        "error",
        "warning",
        "warning.detail",
        "success",
        "info",
        "accent",
        "muted",
        "border.muted",
        "status",
        "banner",
        "thinking",
        "tool.name",
        "tool.args",
        "tool.fail",
        "diff.header",
        "diff.meta",
        "diff.hunk",
        "diff.add",
        "diff.del",
        "diff.note",
    }
    assert expected_tokens.issubset(THEME.styles)
    assert "tool.ok" not in THEME.styles

    for shared_console in (render_pkg.console, render_pkg.err_console):
        assert shared_console._emoji is False
        assert shared_console._highlight is False
        with shared_console.capture() as capture:
            shared_console.print(":package: :bug:")
        assert ":package: :bug:" in capture.get()
        assert "📦" not in capture.get()


def test_panels_use_border_style_and_never_force_interior_style() -> None:
    """Summary and token usage panels set border_style rather than style."""
    usage = TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    token_panel = build_token_usage_panel("org/repo", usage)
    assert token_panel.style == "none"
    assert token_panel.border_style == "border.muted"

    ok_summary = build_run_summary_panel(
        "org",
        scanned=1,
        completed=1,
        incomplete=[],
        idle=0,
        failed=[],
        total_usage=usage,
    )
    assert ok_summary.style == "none"
    assert ok_summary.border_style == "info"

    warn_summary = build_run_summary_panel(
        "org",
        scanned=1,
        completed=0,
        incomplete=["org/a"],
        idle=0,
        failed=[],
        total_usage=usage,
    )
    assert warn_summary.style == "none"
    assert warn_summary.border_style == "warning"

    fail_summary = build_run_summary_panel(
        "org",
        scanned=1,
        completed=0,
        incomplete=[],
        idle=0,
        failed=["org/b"],
        total_usage=usage,
    )
    assert fail_summary.style == "none"
    assert fail_summary.border_style == "warning"


def test_all_render_panels_and_diff_neutralize_ansi_markup_and_emoji() -> None:
    """Untrusted titles and cell strings render literally without ANSI, markup, or emoji parsing."""
    poison = "\x1b[31m\x1b]52;c;YWJj\x07[bold]org/pkg[/bold] :bug:"
    literal = "[bold]org/pkg[/bold] :bug:"

    panels = [
        build_token_usage_panel(poison, TokenUsage(total_tokens=1)),
        build_run_summary_panel(
            poison,
            scanned=2,
            completed=0,
            incomplete=[poison],
            idle=0,
            failed=[poison],
            total_usage=TokenUsage(),
        ),
        build_plan_summary_panel(
            PlanReport(
                target=poison,
                repos=[RepoPlan(repo=poison, status="failed", error="boom")],
            ),
        ),
        build_diff_preview_panel(
            WorkspaceDiffPreview(
                repo=poison,
                branches=[
                    BranchDiffPreview(
                        branch=poison,
                        extra_branches=[poison],
                        pr_number=1,
                        pr_title=poison,
                        commit_subjects=[poison],
                        omitted_lockfiles=[poison],
                    ),
                ],
                uncommitted=UncommittedDiffPreview(untracked_files=[poison]),
            ),
        ),
    ]
    for panel in panels:
        out_console = _recording_console(120)
        out_console.print(panel)
        rendered = out_console.export_text()
        assert literal in rendered
        assert "\x1b" not in rendered
        assert "\x9b" not in rendered
        assert "🐛" not in rendered


@pytest.mark.asyncio
async def test_thought_stream_tool_call_and_policy_denial_strip_ansi_and_osc() -> None:
    """ANSI/OSC sequences are stripped from Thought, stream text, tool calls, policy denials, and headers."""
    poison = "\x1b[31m\x1b]52;c;YWJj\x07payload\x1b[0m"

    thought_output = await _render(types.Thought(text=f"Thinking about {poison}", step_index=0))
    assert "Thinking about payload" in thought_output
    assert "\x1b" not in thought_output

    empty_thought = await _render(types.Thought(text="\x1b[31m\x1b[0m", step_index=0))
    assert empty_thought == ""

    stream_output = await _render(f"✓ #1 {poison}\n\nProse {poison}", repo_label=poison)
    assert "[payload] ✓ #1 payload" in stream_output
    assert "Prose payload" in stream_output
    assert "\x1b" not in stream_output

    cmd_text = format_tool_call(
        "run_command_sandboxed",
        {"command_line": f"echo {poison}"},
        repo_label=poison,
    )
    assert cmd_text.plain == "  [payload] $ echo payload"
    assert "\x1b" not in cmd_text.plain

    view_text = format_tool_call("view_file", {"file_path": f"src/{poison}.py"}, repo_label=poison)
    assert view_text.plain == "  [payload] 📄 src/payload.py"
    assert "\x1b" not in view_text.plain

    generic_text = build_tool_call_line(poison, poison, repo_label=poison)
    assert generic_text.plain == "  [payload] 🔧 payload(payload)"
    assert "\x1b" not in generic_text.plain

    denial_console = _recording_console(120)
    render_policy_denial(denial_console, poison, repo_label=poison)
    denial_out = denial_console.export_text()
    assert "[payload] ⏭ blocked by policy 'payload'" in denial_out
    assert "\x1b" not in denial_out

    header_console = _recording_console(120)
    render_repo_header(header_console, poison, poison, poison, progress_prefix=poison)
    header_out = header_console.export_text()
    assert "payload" in header_out
    assert "\x1b" not in header_out


@pytest.mark.asyncio
async def test_thought_markdown_uses_fixed_width_100() -> None:
    """Thought Markdown rendering caps width at 100 directly without min(console.width, 100)."""
    mock_console = MagicMock(spec=Console)
    mock_console.width = 160
    with patch("dependency_director.main.console", mock_console):
        await _render_agent_response(_response(types.Thought(text="Short thought", step_index=0)))
    assert mock_console.print.call_count == 1
    assert mock_console.print.call_args.kwargs["width"] == 100
    assert mock_console.print.call_args.kwargs["style"] == "thinking"


@pytest.mark.asyncio
async def test_ansi_wrapped_status_lines_preserve_breaks_and_outcomes() -> None:
    """ANSI escapes are stripped at ingress so status line breaks and outcome parsing both work."""
    raw = "\x1b[32m✓ #42 merged\x1b[0m\n\x1b[32m✓ #43 merged\x1b[0m"
    console = Console(width=80, no_color=True, highlight=False, theme=THEME)
    with patch("dependency_director.main.console", console), console.capture() as capture:
        outcomes = await _render_agent_response(_response(raw), repo_label=None)
    output = capture.get()
    assert sum("merged" in line for line in output.splitlines()) == 2
    assert "\x1b" not in output
    assert outcomes == {42: "merged", 43: "merged"}


def test_source_panel_calls_use_border_style() -> None:
    """Structural contract: every Panel(...) call uses border_style= rather than style=."""
    src_root = Path(__file__).resolve().parent.parent / "src" / "dependency_director"
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Panel":
                kw_names = {kw.arg for kw in node.keywords}
                assert "style" not in kw_names, f"{py_file}:{node.lineno} passes style= to Panel()"


def _extract_style_strings(node: ast.expr) -> list[str]:
    """Recursively collect string literal branches from a style/border_style AST expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return [*_extract_style_strings(node.body), *_extract_style_strings(node.orelse)]
    return []


def test_source_styles_resolve_in_theme_without_hardcoded_palette_strings() -> None:
    """Structural contract: Rich/render call style arguments resolve in THEME (or 'bold'/empty)."""
    style_calls = {"Panel", "Rule", "Text", "emit_line", "append", "print", "rule", "add_column"}
    src_root = Path(__file__).resolve().parent.parent / "src" / "dependency_director"
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            call_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else None
            )
            if call_name not in style_calls:
                continue
            for kw in node.keywords:
                if kw.arg not in {"style", "border_style"}:
                    continue
                for val in _extract_style_strings(kw.value):
                    if val and val != "bold":
                        assert val in THEME.styles, f"{py_file}:{node.lineno} uses unknown theme token {val!r}"


def test_status_spinner_is_noop_when_non_tty_and_transient_live_when_tty() -> None:
    """status_spinner skips Live on quiet/non-TTY consoles and uses transient Live on TTYs."""
    non_tty_err = Console(stderr=True, force_terminal=False, theme=THEME)
    tty_err = Console(stderr=True, force_terminal=True, theme=THEME)

    quiet_tty = Console(quiet=True, force_terminal=True, theme=THEME)
    with (
        patch("dependency_director.render.base.err_console", tty_err),
        patch("dependency_director.render.base.Live") as mock_live,
    ):
        with status_spinner("Fetching repos...", fallback_console=quiet_tty):
            pass
        mock_live.assert_not_called()

    fallback = _recording_console(120)
    with (
        patch("dependency_director.render.base.err_console", non_tty_err),
        patch("dependency_director.render.base.Live") as mock_live,
    ):
        with status_spinner("Fetching repos...", fallback_console=fallback):
            pass
        mock_live.assert_not_called()
    assert "Fetching repos..." in fallback.export_text()

    stdout_only_non_tty = Console(
        width=120, record=True, no_color=True, highlight=False, force_terminal=False, theme=THEME
    )
    with (
        patch("dependency_director.render.base.err_console", tty_err),
        patch("dependency_director.render.base.Live") as mock_live,
    ):
        with status_spinner("Fetching repos...", fallback_console=stdout_only_non_tty):
            pass
        mock_live.assert_not_called()
    assert "Fetching repos..." in stdout_only_non_tty.export_text()

    tty_fallback = Console(width=120, record=True, no_color=True, highlight=False, force_terminal=True, theme=THEME)
    mock_live_instance = MagicMock()
    with (
        patch("dependency_director.render.base.err_console", tty_err),
        patch("dependency_director.render.base.Live", return_value=mock_live_instance) as mock_live,
    ):
        with status_spinner("\x1b[31mFetching repos...\x1b[0m", fallback_console=tty_fallback):
            mock_live_instance.__enter__.assert_called_once()
        mock_live_instance.__exit__.assert_called_once()
    assert tty_fallback.export_text() == ""
    kwargs = mock_live.call_args.kwargs
    assert kwargs["console"] is tty_err
    assert kwargs["transient"] is True
    assert kwargs["redirect_stdout"] is False
    assert kwargs["redirect_stderr"] is False
    spinner = mock_live.call_args.args[0]
    assert "\x1b" not in spinner.text.plain
    assert "Fetching repos..." in spinner.text.plain


@pytest.mark.asyncio
async def test_run_agent_and_run_plan_wrap_get_repositories_with_status_spinner() -> None:
    """status_spinner wraps only sequential pre-concurrency get_repositories calls."""
    active_events: list[str] = []

    @contextmanager
    def fake_spinner(message: str, *, fallback_console: Console | None = None) -> Any:
        assert fallback_console is not None
        active_events.append(f"enter:{message}")
        try:
            yield
        finally:
            active_events.append("exit")

    async def fake_worker(*_a: Any, **_kw: Any) -> RepoRunResult:
        active_events.append("worker")
        return RepoRunResult(repo="org/a", status="completed")

    settings = make_settings()
    with (
        patch("dependency_director.main.status_spinner", side_effect=fake_spinner),
        patch("dependency_director.main.get_repositories", new_callable=AsyncMock, return_value=["org/a"]),
        patch("dependency_director.main.run_agent_for_repo", new_callable=AsyncMock, side_effect=fake_worker),
        patch("dependency_director.main.is_srt_available", return_value=True),
    ):
        await run_agent("org", concurrency=2, max_attempts=1, settings=settings, sandbox_validated=True)

    assert len(active_events) == 5
    assert active_events[0].startswith("enter:Fetching repositories for owner 'org'")
    assert active_events[1] == "exit"
    assert active_events[2].startswith("enter:Scanning 1 repositories for open bot PRs")
    assert active_events[3] == "exit"
    assert active_events[4] == "worker"

    plan_events: list[str] = []

    @contextmanager
    def fake_plan_spinner(message: str, *, fallback_console: Console | None = None) -> Any:
        assert fallback_console is not None
        plan_events.append(f"enter:{message}")
        try:
            yield
        finally:
            plan_events.append("exit")

    async def fake_plan_worker(*_a: Any, **_kw: Any) -> RepoPlan:
        plan_events.append("plan_worker")
        return RepoPlan(repo="org/a", status="no_prs")

    mock_client = MagicMock()
    mock_client.get_repositories = AsyncMock(return_value=["org/a"])
    mock_client.close = AsyncMock()
    with (
        patch("dependency_director.plan.status_spinner", side_effect=fake_plan_spinner),
        patch("dependency_director.plan.GitHubClient", return_value=mock_client),
        patch("dependency_director.plan.plan_repo", new_callable=AsyncMock, side_effect=fake_plan_worker),
    ):
        await run_plan("org", concurrency=2, settings=settings, console=_recording_console(80))

    assert len(plan_events) == 3
    assert plan_events[0].startswith("enter:Fetching repositories for owner 'org'")
    assert plan_events[1] == "exit"
    assert plan_events[2] == "plan_worker"


@pytest.mark.asyncio
async def test_agent_status_lines_align_with_two_space_indent_without_repo_label() -> None:
    """Agent-path status lines without repo_label align on the same 2-space indent as fast path."""
    output = await _render("• #8 bump go-deps — RED\n\n→ Fixing #8 (failing CI)\n✓ #8 fixed and pushed\n")
    lines = output.splitlines()
    assert lines == [
        "  • #8 bump go-deps — RED",
        "  → Fixing #8 (failing CI)",
        "  ✓ #8 fixed and pushed",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("repo_label", [None, "demo"], ids=["plain", "labeled"])
async def test_agent_status_lines_wrap_instead_of_truncating_on_narrow_console(
    repo_label: str | None,
) -> None:
    """Long status explanations wrap across lines rather than silently truncating with an ellipsis."""
    reason = "upstream package foo>=2.0 constrains bar<1.5 and cannot be co-upgraded cleanly"
    output = await _render(f"⚠ #51 not fixed: {reason}\n", console_width=40, repo_label=repo_label)
    assert "…" not in output
    assert "co-upgraded cleanly" in " ".join(output.split())


@pytest.mark.asyncio
async def test_render_tool_call_splits_compound_shell_commands_onto_indented_lines() -> None:
    """Compound run_command_sandboxed calls render one segment per line so git push stays visible."""
    call = types.ToolCall(
        name="run_command_sandboxed",
        args={
            "command_line": (
                "git add database/factories/ticket.go tests/feature/tickets_test.go "
                '&& git commit -m "fix: update For && preserve API" '
                "&& git push origin pr-8:dependabot/go"
            ),
        },
    )
    output = await _render(call, console_width=80)
    lines = output.splitlines()
    assert len(lines) == 3
    assert lines[0] == "  $ git add database/factories/ticket.go tests/feature/tickets_test.go"
    assert lines[1] == '    && git commit -m "fix: update For && preserve API"'
    assert lines[2] == "    && git push origin pr-8:dependabot/go"

    labeled = await _render(call, console_width=90, repo_label="demo")
    labeled_lines = labeled.splitlines()
    assert labeled_lines[0].startswith("  [demo] $ git add ")
    assert labeled_lines[1].startswith("  [demo]   && git commit ")
    assert labeled_lines[2] == "  [demo]   && git push origin pr-8:dependabot/go"

    or_call = types.ToolCall(
        name="run_command_sandboxed",
        args={"command_line": "npm test || echo fallback"},
    )
    or_lines = (await _render(or_call, console_width=80)).splitlines()
    assert or_lines == ["  $ npm test", "    || echo fallback"]

    escaped_quote_call = types.ToolCall(
        name="run_command_sandboxed",
        args={"command_line": 'git commit -m "fix \\"a\\" && b" && git push origin main'},
    )
    escaped_lines = (await _render(escaped_quote_call, console_width=80)).splitlines()
    assert escaped_lines == [
        '  $ git commit -m "fix \\"a\\" && b"',
        "    && git push origin main",
    ]


def test_build_run_summary_panel_collapses_zero_tokens_and_renders_pr_details() -> None:
    """Zero-token runs collapse Tokens to one line and render compact PR details with overflow."""
    from dependency_director.metrics import HandledPr

    single_outcome_prs = [
        HandledPr(repo="org/alpha", number=10, outcome="merged", html_url="https://github.com/org/alpha/pull/10"),
        HandledPr(repo="org/beta", number=20, outcome="merged", html_url="https://github.com/org/beta/pull/20"),
    ]
    console = _recording_console(80)
    console.print(
        build_run_summary_panel(
            "org",
            scanned=5,
            completed=2,
            incomplete=[],
            idle=3,
            failed=[],
            total_usage=TokenUsage(),
            pr_counts=PrCounts(merged=2),
            handled_prs=single_outcome_prs,
            fast_path_only=True,
        ),
    )
    rendered = console.export_text()
    assert "5 scanned, 2 completed, 3 idle, 0 failed" in rendered
    assert "0 (fast path only)" in rendered
    assert "Input:" not in rendered
    assert "Details" in rendered
    assert "alpha#10, beta#20" in rendered
    assert "(merged)" not in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())

    mixed_prs = [
        HandledPr(repo=f"org/r{i}", number=i, outcome="merged" if i % 2 == 0 else "rebased") for i in range(1, 13)
    ]
    overflow_console = _recording_console(80)
    overflow_console.print(
        build_run_summary_panel(
            "org",
            scanned=12,
            completed=12,
            incomplete=[],
            idle=0,
            failed=[],
            total_usage=TokenUsage(),
            pr_counts=PrCounts(merged=6, rebased=6),
            handled_prs=mixed_prs,
        ),
    )
    overflow_rendered = overflow_console.export_text()
    assert "r1#1 (rebased)" in overflow_rendered
    assert "r2#2 (merged)" in overflow_rendered
    assert "+2 more" in overflow_rendered
    assert all(len(line) <= 80 for line in overflow_rendered.splitlines())


def test_safe_https_url_rejects_non_https_and_control_chars() -> None:
    """safe_https_url allows clean HTTPS URLs and rejects unsafe schemes, hostless URLs, and non-ASCII."""
    from dependency_director.render import safe_https_url

    assert safe_https_url("https://github.com/org/repo/pull/42") == "https://github.com/org/repo/pull/42"
    assert safe_https_url("http://github.com/org/repo/pull/42") == ""
    assert safe_https_url("javascript:alert(1)") == ""
    assert safe_https_url("https://") == ""
    assert safe_https_url("https:///org/repo/pull/42") == ""
    assert safe_https_url("https://github.com/org/répo/pull/42") == ""
    assert safe_https_url("https://github.com/org/repo\x1b]8;;evil\x07") == ""
    assert safe_https_url("https://github.com/org/repo/pull/42 extra") == ""


def test_append_safe_link_uses_rich_style_object() -> None:
    """append_safe_link attaches a Style(link=...) span without Rich style-DSL string interpolation."""
    from rich.style import Style
    from rich.text import Text

    from dependency_director.render import append_safe_link

    text = Text()
    append_safe_link(text, "#42", "https://github.com/org/repo/pull/42")
    assert text.plain == "#42"
    assert len(text.spans) == 1
    assert isinstance(text.spans[0].style, Style)
    assert text.spans[0].style.link == "https://github.com/org/repo/pull/42"

    unsafe = Text()
    append_safe_link(unsafe, "#42", "https://")
    assert unsafe.plain == "#42"
    assert unsafe.spans == []


def test_build_run_summary_panel_distinguishes_fast_path_only_and_shows_mode() -> None:
    """Zero-token rows only say '(fast path only)' when fast path ran, and Mode row shows live/auto-merge."""
    idle_console = _recording_console(80)
    idle_console.print(
        build_run_summary_panel(
            "org",
            scanned=5,
            completed=0,
            incomplete=[],
            idle=5,
            failed=[],
            total_usage=TokenUsage(),
            auto_merge=False,
        ),
    )
    idle_rendered = idle_console.export_text()
    assert "Tokens" in idle_rendered
    assert "(fast path only)" not in idle_rendered
    assert "Mode" in idle_rendered
    assert "live · auto-merge: off" in idle_rendered
    assert all(len(line) <= 80 for line in idle_rendered.splitlines())

    fp_console = _recording_console(80)
    fp_console.print(
        build_run_summary_panel(
            "org",
            scanned=5,
            completed=2,
            incomplete=[],
            idle=3,
            failed=[],
            total_usage=TokenUsage(),
            fast_path_only=True,
            dry_run=True,
            auto_merge=True,
        ),
    )
    fp_rendered = fp_console.export_text()
    assert "0 (fast path only)" in fp_rendered
    assert "dry-run · auto-merge: on" in fp_rendered
    assert all(len(line) <= 80 for line in fp_rendered.splitlines())

"""Tests for how an agent turn's text reaches the terminal.

The agent reports its per-PR outcome as a run of status lines ('⚠ #51 not
fixed: ...'). Markdown treats a plain newline as a soft break, so rendering
those lines verbatim folds five separate outcomes into one run-on paragraph
and the reader has to parse the glyphs apart by eye.
"""

from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.antigravity import types
from rich.console import Console

from dependency_director.main import (
    SKILLS_PATH,
    _render_agent_response,
)
from dependency_director.render import (
    _format_tool_args,
    _preserve_status_line_breaks,
    _strip_ephemeral_file_links,
)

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


async def _render(*chunks: Any, console_width: int = 80, workspace_tmp: str | None = None) -> str:
    """Render ``chunks`` the way a real turn would, and return what the terminal got."""
    console = Console(width=console_width, no_color=True, highlight=False)
    with patch("dependency_director.main.console", console), console.capture() as capture:
        await _render_agent_response(_response(*chunks), workspace_tmp=workspace_tmp)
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


def test_code_fences_are_left_alone() -> None:
    """Preserve code fence contents without modifying trailing whitespace."""
    fenced = "```\n✓ example output\n```\n"
    assert _preserve_status_line_breaks(fenced) == fenced


def test_a_status_line_that_already_hard_breaks_is_untouched() -> None:
    """Leave status lines ending with existing hard breaks untouched."""
    already = "✓ #51 merged  \n✓ #52 merged"
    assert _preserve_status_line_breaks(already) == "✓ #51 merged  \n✓ #52 merged"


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
    assert _format_tool_args(raw_args) == expected_str


def test_format_tool_args_truncates_long_strings() -> None:
    """Truncate long argument strings with an ellipsis."""
    args = {"data": "x" * 200}
    formatted = _format_tool_args(args, max_len=30)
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
            name="run_command_sandboxed",
            args={"command_line": "git clone ...", "working_dir": workspace},
        ),
        types.ToolCall(
            name="run_command_sandboxed",
            args={"command_line": "ls", "working_dir": f"{workspace}/"},
        ),
    ]
    output = await _render(*calls, console_width=140, workspace_tmp=workspace)
    assert "voting-agent/frontend/main.py" in output
    assert "working_dir='voting-agent'" in output
    assert "skills/code-review-and-quality/SKILL.md" in output
    assert output.count("working_dir='.'") == 2
    assert "/var/folders/" not in output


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
    assert "[PR #121](https://github.com/owner/repo/pull/121)" in _strip_ephemeral_file_links(summary)


def test_strip_ephemeral_file_links_leaves_code_fences_alone() -> None:
    """Leave markdown inside fenced code blocks untouched."""
    fenced = "```\n[example](file:///tmp/example.py)\n```\n"
    assert _strip_ephemeral_file_links(fenced) == fenced


@pytest.mark.asyncio
async def test_bullet_status_lines_each_get_their_own_line() -> None:
    """Ensure consecutive '•' status bullets render on separate lines, not one paragraph."""
    bullets = (
        "• #39: bump ruff from 0.8 to 0.9\n• #40: bump pytest from 8.2 to 8.3\n• #41: bump httpx from 0.27 to 0.28"
    )
    output = await _render(bullets)
    assert sum("bump " in line for line in output.splitlines()) == 3

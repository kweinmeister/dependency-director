"""Terminal rendering package for dependency-director."""

from dependency_director.render.base import (
    BANNER_MIN_WIDTH,
    THEME,
    append_safe_link,
    console,
    emit_line,
    emit_pr_line,
    err_console,
    format_error,
    render_banner,
    render_no_open_prs,
    render_repo_header,
    safe_https_url,
    status_spinner,
    strip_ansi,
)
from dependency_director.render.diff import (
    build_diff_preview_panel,
    format_unified_diff,
    render_diff_preview,
)
from dependency_director.render.panels import (
    build_plan_summary_panel,
    build_run_summary_panel,
    build_token_usage_panel,
    format_duration,
    render_plan_summary,
    render_run_summary,
)
from dependency_director.render.stream import (
    render_cleaned_text,
    render_policy_denial,
    split_policy_denial,
    strip_ephemeral_file_links,
)
from dependency_director.render.tool_calls import (
    build_display_path_prefixes,
    format_tool_args,
    format_tool_call,
    render_tool_call,
)

__all__ = [
    "BANNER_MIN_WIDTH",
    "THEME",
    "append_safe_link",
    "build_diff_preview_panel",
    "build_display_path_prefixes",
    "build_plan_summary_panel",
    "build_run_summary_panel",
    "build_token_usage_panel",
    "console",
    "emit_line",
    "emit_pr_line",
    "err_console",
    "format_duration",
    "format_error",
    "format_tool_args",
    "format_tool_call",
    "format_unified_diff",
    "render_banner",
    "render_cleaned_text",
    "render_diff_preview",
    "render_no_open_prs",
    "render_plan_summary",
    "render_policy_denial",
    "render_repo_header",
    "render_run_summary",
    "render_tool_call",
    "safe_https_url",
    "split_policy_denial",
    "status_spinner",
    "strip_ansi",
    "strip_ephemeral_file_links",
]

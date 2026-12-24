"""Unit tests for pure run-accounting models, parsers, and UI-free boundaries."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from dependency_director import metrics
from dependency_director.metrics import (
    PrCounts,
    TokenUsage,
    extract_pr_outcome,
    extract_token_usage,
    parse_pr_outcomes,
)


def test_pr_counts_sum_and_from_outcomes() -> None:
    """Sum PrCounts across repos and compute counts from a deduplicated outcomes dict."""
    total = PrCounts.sum(
        [
            PrCounts(merged=3, fixed=1),
            PrCounts(merged=2, rebased=4, skipped=1),
            PrCounts(),
        ],
    )
    assert total == PrCounts(merged=5, fixed=1, rebased=4, skipped=1)
    assert total.total == 11
    assert PrCounts.from_outcomes({1: "merged", 2: "fixed", 3: "rebased", 4: "skipped", 5: "merged"}) == PrCounts(
        merged=2,
        fixed=1,
        rebased=1,
        skipped=1,
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("✓ #12 merged", (12, "merged")),
        ("✓ #12 fixed (not merged)", (12, "fixed")),
        ("✓ #12 not merged", (12, "skipped")),
        ("✓ #13 fixed and pushed", (13, "fixed")),
        ("✓ #14 fix pushed", (14, "fixed")),
        ("⏭ #23 skipped (rebase requested)", (23, "rebased")),
        ("⏭ #24 skipped (CI re-run requested)", (24, "skipped")),
        ("⚠ #15 not fixed: base branch main is red", (15, "skipped")),
        ("✗ #16 skipped: dependency registry unavailable in sandbox", (16, "skipped")),
        ("✗ #17 failed after 3 attempts", (17, "skipped")),
        ("• #18 bump foo — GREEN", None),
        ("Plain prose mentioning #19 merged", None),
    ],
)
def test_extract_pr_outcome(line: str, expected: tuple[int, str] | None) -> None:
    """Recognize per-PR completion status lines and ignore non-status text."""
    assert extract_pr_outcome(line) == expected


def test_parse_pr_outcomes_deduplicates_updates_and_ignores_fences() -> None:
    """Deduplicate repeated PR lines, let later outcomes win, and skip fenced code blocks."""
    text = (
        "⏭ #10 skipped (rebase requested)\n"
        "✓ #11 fixed and pushed\n"
        "⚠ #12 not fixed: upstream constraint\n"
        "```\n"
        "✓ #99 merged\n"
        "```\n"
        "✓ #10 merged\n"
        "✓ #11 fixed and pushed\n"
    )
    assert parse_pr_outcomes(text) == {
        10: "merged",
        11: "fixed",
        12: "skipped",
    }


def test_token_usage_sum() -> None:
    """Sum empty and multi-record TokenUsage iterables field by field."""
    assert TokenUsage.sum([]) == TokenUsage()
    total = TokenUsage.sum(
        [
            TokenUsage(input_tokens=10, cached_tokens=2, output_tokens=5, thinking_tokens=1, total_tokens=15),
            TokenUsage(input_tokens=20, cached_tokens=3, output_tokens=7, thinking_tokens=4, total_tokens=27),
        ],
    )
    assert total == TokenUsage(input_tokens=30, cached_tokens=5, output_tokens=12, thinking_tokens=5, total_tokens=42)


def test_extract_token_usage() -> None:
    """Extract token counts safely across missing, partial, and complete agent usage objects."""
    assert extract_token_usage(SimpleNamespace()) == TokenUsage()
    assert extract_token_usage(SimpleNamespace(conversation=SimpleNamespace(total_usage=None))) == TokenUsage()

    partial = SimpleNamespace(
        conversation=SimpleNamespace(
            total_usage=SimpleNamespace(
                prompt_token_count=100,
                cached_content_token_count=None,
                candidates_token_count=25,
                thoughts_token_count=None,
                total_token_count=None,
            ),
        ),
    )
    assert extract_token_usage(partial) == TokenUsage(
        input_tokens=100,
        cached_tokens=0,
        output_tokens=25,
        thinking_tokens=0,
        total_tokens=125,
    )

    complete = SimpleNamespace(
        conversation=SimpleNamespace(
            total_usage=SimpleNamespace(
                prompt_token_count=100,
                cached_content_token_count=40,
                candidates_token_count=25,
                thoughts_token_count=10,
                total_token_count=135,
            ),
        ),
    )
    assert extract_token_usage(complete) == TokenUsage(
        input_tokens=100,
        cached_tokens=40,
        output_tokens=25,
        thinking_tokens=10,
        total_tokens=135,
    )


def test_metrics_has_zero_terminal_ui_imports() -> None:
    """Keep dependency_director.metrics free of Rich and Click imports."""
    assert metrics.__file__ is not None
    tree = ast.parse(Path(metrics.__file__).read_text(encoding="utf-8"), filename=metrics.__file__)
    forbidden = ("rich", "click")
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == forbidden[0] or alias.name.startswith(f"{forbidden[0]}."):
                    offenders.append(alias.name)
                if alias.name == forbidden[1] or alias.name.startswith(f"{forbidden[1]}."):
                    offenders.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for pkg in forbidden:
                if node.module == pkg or node.module.startswith(f"{pkg}."):
                    offenders.append(node.module)
    assert offenders == []

"""Run-accounting models and outcome parsing with zero terminal/UI dependencies."""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, Self

PrOutcome = Literal["merged", "fixed", "rebased", "skipped"]
_PR_STATUS_RE = re.compile(r"^\s*(?P<glyph>[✓⚠✗⏭✅❌])\s+#(?P<pr>\d+)\b(?P<rest>.*)$")
_SKIPPED_KEYWORDS = ("not fixed", "skipped", "failed", "could not be fixed", "cannot be fixed")


class TokenUsage(NamedTuple):
    """Token accounting breakdown for one or more agent runs."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def sum(cls, usages: Iterable[Self]) -> Self:
        """Sum an iterable of TokenUsage records into a single rollup."""
        items = list(usages)
        return cls(
            input_tokens=sum(u.input_tokens for u in items),
            cached_tokens=sum(u.cached_tokens for u in items),
            output_tokens=sum(u.output_tokens for u in items),
            thinking_tokens=sum(u.thinking_tokens for u in items),
            total_tokens=sum(u.total_tokens for u in items),
        )


class PrCounts(NamedTuple):
    """Per-PR outcome counts for one or more repository runs."""

    merged: int = 0
    fixed: int = 0
    rebased: int = 0
    skipped: int = 0

    @property
    def total(self) -> int:
        """Return total PR outcomes counted across all buckets."""
        return self.merged + self.fixed + self.rebased + self.skipped

    @classmethod
    def sum(cls, counts: Iterable[Self]) -> Self:
        """Sum an iterable of PrCounts records into a single rollup."""
        items = list(counts)
        return cls(
            merged=sum(c.merged for c in items),
            fixed=sum(c.fixed for c in items),
            rebased=sum(c.rebased for c in items),
            skipped=sum(c.skipped for c in items),
        )

    @classmethod
    def from_outcomes(cls, outcomes: dict[int, PrOutcome]) -> Self:
        """Count PR outcomes from a deduplicated {pr_number: outcome} mapping."""
        merged = fixed = rebased = skipped = 0
        for outcome in outcomes.values():
            if outcome == "merged":
                merged += 1
            elif outcome == "fixed":
                fixed += 1
            elif outcome == "rebased":
                rebased += 1
            else:
                skipped += 1
        return cls(merged=merged, fixed=fixed, rebased=rebased, skipped=skipped)


def extract_pr_outcome(line: str) -> tuple[int, PrOutcome] | None:
    """Parse a single per-PR status line into ``(pr_number, outcome)``, if recognized."""
    match = _PR_STATUS_RE.match(line)
    if not match:
        return None
    glyph = match.group("glyph")
    pr_number = int(match.group("pr"))
    rest_lower = match.group("rest").lower()

    if glyph in ("✓", "✅"):
        if any(tok in rest_lower for tok in ("fixed", "fix pushed", "conflict resolved", "pushed")):
            return pr_number, "fixed"
        if "not merged" in rest_lower:
            return pr_number, "skipped"
        if "merged" in rest_lower:
            return pr_number, "merged"
        return None
    if glyph == "⏭":
        return pr_number, "rebased" if "rebase" in rest_lower else "skipped"
    if glyph in ("⚠", "✗", "❌") and any(tok in rest_lower for tok in _SKIPPED_KEYWORDS):
        return pr_number, "skipped"
    return None


def parse_pr_outcomes(text: str) -> dict[int, PrOutcome]:
    """Extract per-PR outcomes from agent output outside fenced code blocks."""
    outcomes: dict[int, PrOutcome] = {}
    in_fence = False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        parsed = extract_pr_outcome(line)
        if parsed is not None:
            pr_number, outcome = parsed
            outcomes[pr_number] = outcome
    return outcomes


class HandledPr(NamedTuple):
    """A single pull request outcome recorded during a repository run."""

    repo: str
    number: int
    outcome: PrOutcome
    html_url: str = ""


def build_handled_prs(
    repo: str,
    pr_urls: Mapping[int, str],
    outcomes: Mapping[int, PrOutcome],
    ordered_numbers: Sequence[int] = (),
) -> tuple[HandledPr, ...]:
    """Build ordered HandledPr records from per-PR outcomes and PR URLs."""
    if not outcomes:
        return ()
    ordered: list[int] = [num for num in ordered_numbers if num in outcomes]
    seen = set(ordered)
    ordered.extend(num for num in outcomes if num not in seen)
    return tuple(
        HandledPr(repo=repo, number=num, outcome=outcomes[num], html_url=pr_urls.get(num, "")) for num in ordered
    )


class RepoRunResult(NamedTuple):
    """Outcome and token accounting for a single repository run."""

    repo: str
    status: Literal["completed", "incomplete", "no_prs", "failed"]
    usage: TokenUsage = TokenUsage()
    error: str = ""
    pr_counts: PrCounts = PrCounts()
    duration_seconds: float | None = None
    handled_prs: tuple[HandledPr, ...] = ()
    used_agent: bool = False


def extract_token_usage(agent: Any) -> TokenUsage:
    """Read token counts from an agent conversation into a TokenUsage."""
    usage = getattr(getattr(agent, "conversation", None), "total_usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = getattr(usage, "prompt_token_count", None) or 0
    cached = getattr(usage, "cached_content_token_count", None) or 0
    output_tokens = getattr(usage, "candidates_token_count", None) or 0
    thinking = getattr(usage, "thoughts_token_count", None) or 0
    total = getattr(usage, "total_token_count", None) or (input_tokens + output_tokens)
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        output_tokens=output_tokens,
        thinking_tokens=thinking,
        total_tokens=total,
    )

"""Unit, security, and integration tests for hardened ``--dry-run`` git diff previews."""

import asyncio
import json
import os
import subprocess
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dependency_director.diff_preview import (
    GitResult,
    _build_readonly_srt_settings,
    _clear_dangerous_config,
    _redact_preview,
    extract_workspace_diff_preview,
)
from dependency_director.main import _maybe_render_dry_run_diff, run_agent_for_repo
from dependency_director.sandbox import is_srt_available
from dependency_director.schemas import BranchDiffPreview, PullRequest, WorkspaceDiffPreview

from .conftest import make_settings


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a local git command with isolated config for deterministic tests."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "LC_ALL": "C.UTF-8",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_TERMINAL_PROMPT": "0",
    }
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )


def _make_pr(number: int, title: str, head_sha: str, base_ref: str = "main") -> PullRequest:
    return PullRequest.model_validate(
        {
            "number": number,
            "title": title,
            "user": {"login": "dependabot[bot]"},
            "created_at": "2026-06-01T00:00:00Z",
            "base": {"ref": base_ref},
            "head": {"ref": f"dependabot/pkg-{number}", "sha": head_sha},
        },
    )


def _init_bare_remote_and_clone(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    """Create ``origin.git``, seed repo, and a workspace clone returning ``(origin, workspace, clone, base_sha)``."""
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    workspace = tmp_path / "workspace"
    origin.mkdir()
    seed.mkdir()
    workspace.mkdir()

    _git(origin, "init", "--bare", "--initial-branch=main")
    _git(seed, "init", "--initial-branch=main")
    (seed / "app.py").write_text("value = 1\n", encoding="utf-8")
    (seed / "deadlock.py").write_text("lock = False\n", encoding="utf-8")
    (seed / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "initial commit")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-u", "origin", "main")
    base_sha = _git(seed, "rev-parse", "HEAD").stdout.strip()

    _git(workspace, "clone", str(origin), "demo")
    return origin, workspace, workspace / "demo", base_sha


def _push_pr_ref(tmp_path: Path, origin: Path, pr_number: int, filename: str, content: str, message: str) -> str:
    """Create a commit off ``main`` and publish it as ``refs/pull/<pr_number>/head``."""
    bot_work = tmp_path / f"bot-pr-{pr_number}"
    _git(tmp_path, "clone", str(origin), bot_work.name)
    _git(bot_work, "checkout", "-b", f"dependabot/pr-{pr_number}")
    (bot_work / filename).write_text(content, encoding="utf-8")
    _git(bot_work, "add", filename)
    _git(bot_work, "commit", "-m", message)
    sha = _git(bot_work, "rev-parse", "HEAD").stdout.strip()
    _git(bot_work, "push", "origin", f"HEAD:refs/pull/{pr_number}/head")
    return sha


@pytest.mark.asyncio
async def test_single_pr_branch_isolates_agent_commit_and_matches_pr(tmp_path: Path) -> None:
    """Only the agent's fix commit appears on ``pr-12``, enriched with PR metadata."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 12, "app.py", "value = 2\n", "bot bump pkg")

    _git(clone, "fetch", "origin", "pull/12/head:pr-12")
    _git(clone, "checkout", "pr-12")
    (clone / "app.py").write_text("value = 42\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "fix breaking API")

    pr = _make_pr(12, "bump pkg from 1 to 2", bot_sha)
    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", [pr], use_sandbox=False)

    assert preview is not None
    assert preview.uncommitted is None
    assert len(preview.branches) == 1
    branch = preview.branches[0]
    assert branch.branch == "pr-12"
    assert branch.pr_number == 12
    assert branch.pr_title == "bump pkg from 1 to 2"
    assert branch.commit_subjects == ["fix breaking API"]
    assert "-value = 2" in branch.patch
    assert "+value = 42" in branch.patch
    assert "value = 1" not in branch.patch
    assert "app.py" in branch.stat


@pytest.mark.asyncio
async def test_multi_pr_branches_captured_and_same_tip_deduplicated(tmp_path: Path) -> None:
    """Capture both ``pr-12`` and ``pr-14`` even though HEAD is on ``pr-14``; deduplicate aliases."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    sha12 = _push_pr_ref(tmp_path, origin, 12, "app.py", "value = 2\n", "bot bump 12")
    sha14 = _push_pr_ref(tmp_path, origin, 14, "deadlock.py", "lock = True\n", "bot bump 14")

    _git(clone, "fetch", "origin", "pull/12/head:pr-12")
    _git(clone, "checkout", "pr-12")
    (clone / "app.py").write_text("value = 12\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "fix 12")
    _git(clone, "branch", "dependency-director/fix-12")

    _git(clone, "fetch", "origin", "pull/14/head:pr-14")
    _git(clone, "checkout", "pr-14")
    (clone / "deadlock.py").write_text("lock = 'fixed'\n", encoding="utf-8")
    _git(clone, "add", "deadlock.py")
    _git(clone, "commit", "-m", "fix 14")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(12, "bump 12", sha12), _make_pr(14, "bump 14", sha14)],
        use_sandbox=False,
    )

    assert preview is not None
    assert [b.branch for b in preview.branches] == ["pr-12", "pr-14"]
    assert preview.branches[0].extra_branches == ["dependency-director/fix-12"]
    assert "+value = 12" in preview.branches[0].patch
    assert "+lock = 'fixed'" in preview.branches[1].patch


@pytest.mark.asyncio
async def test_standalone_fix_off_pr_excludes_bot_commits_with_external_tips(tmp_path: Path) -> None:
    """A ``checkout -b`` branch off ``pr-12`` excludes bot SHAs even when other bot PRs exist."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    sha12 = _push_pr_ref(tmp_path, origin, 12, "app.py", "value = 2\n", "bot bump 12")
    sha99 = _push_pr_ref(tmp_path, origin, 99, "deadlock.py", "lock = True\n", "unrelated bot bump 99")

    _git(clone, "fetch", "origin", "pull/12/head:pr-12")
    _git(clone, "fetch", "origin", "pull/99/head")
    _git(clone, "checkout", "pr-12")
    _git(clone, "checkout", "-b", "dependency-director/fix-12")
    (clone / "app.py").write_text("value = 99\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "standalone fix")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(12, "bump 12", sha12), _make_pr(99, "bump 99", sha99)],
        use_sandbox=False,
    )

    assert preview is not None
    assert len(preview.branches) == 1
    branch = preview.branches[0]
    assert branch.branch == "dependency-director/fix-12"
    assert branch.commit_subjects == ["standalone fix"]
    assert "-value = 2" in branch.patch
    assert "+value = 99" in branch.patch
    assert "bot bump 12" not in branch.commit_subjects
    assert "deadlock.py" not in branch.patch


@pytest.mark.asyncio
async def test_merge_commit_combined_diff_excludes_upstream_stat_and_lockfiles(tmp_path: Path) -> None:
    """Conflict merges emit ``diff --cc`` and keep upstream files/lockfiles out of stat and omitted list."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 21, "app.py", "value = 200\n", "bot conflicting bump")

    upstream = tmp_path / "upstream"
    _git(tmp_path, "clone", str(origin), upstream.name)
    (upstream / "unrelated.py").write_text("unrelated = 123\n", encoding="utf-8")
    (upstream / "uv.lock").write_text("version = 99\n", encoding="utf-8")
    (upstream / "app.py").write_text("value = 100\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "upstream advance")
    _git(upstream, "push", "origin", "main")

    _git(clone, "fetch", "origin")
    _git(clone, "fetch", "origin", "pull/21/head:pr-21")
    _git(clone, "checkout", "pr-21")
    merge_result = _git(clone, "merge", "origin/main", check=False)
    assert merge_result.returncode != 0
    (clone / "app.py").write_text("value = 300\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "resolve conflict")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(21, "conflict", bot_sha)],
        use_sandbox=False,
    )

    assert preview is not None
    branch = preview.branches[0]
    assert branch.has_merge_commits is True
    assert "diff --cc app.py" in branch.patch
    assert "value = 300" in branch.patch
    assert "unrelated = 123" not in branch.patch
    assert "unrelated.py" not in branch.stat
    assert branch.omitted_lockfiles == []


@pytest.mark.asyncio
async def test_amended_commit_and_amended_then_merged_isolate_agent_delta(tmp_path: Path) -> None:
    """Amending a bot commit (with or without a later merge) shows only the agent's delta."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 30, "app.py", "value = 10\n", "bot initial bump")

    upstream = tmp_path / "upstream"
    _git(tmp_path, "clone", str(origin), upstream.name)
    (upstream / "unrelated.py").write_text("other = 1\n", encoding="utf-8")
    _git(upstream, "add", "unrelated.py")
    _git(upstream, "commit", "-m", "upstream unrelated")
    _git(upstream, "push", "origin", "main")

    _git(clone, "fetch", "origin")
    _git(clone, "fetch", "origin", "pull/30/head:pr-30")
    _git(clone, "checkout", "pr-30")
    (clone / "app.py").write_text("value = 11\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "--amend", "--no-edit")

    # Plain amend case: diff against reflog origin (value=10 -> value=11, not value=1 -> value=11).
    amended_preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(30, "bump 30", bot_sha)],
        use_sandbox=False,
    )
    assert amended_preview is not None
    assert "-value = 10" in amended_preview.branches[0].patch
    assert "+value = 11" in amended_preview.branches[0].patch
    assert "value = 1\n" not in amended_preview.branches[0].patch

    # Amended commit followed by a clean merge: first commit must still diff against base_sha.
    _git(clone, "merge", "--no-edit", "origin/main")
    merged_preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(30, "bump 30", bot_sha)],
        use_sandbox=False,
    )
    assert merged_preview is not None
    merged_branch = merged_preview.branches[0]
    assert merged_branch.has_merge_commits is True
    assert "-value = 10" in merged_branch.patch
    assert "+value = 11" in merged_branch.patch
    assert "unrelated.py" not in merged_branch.stat


@pytest.mark.asyncio
async def test_lockfile_excluded_from_patch_but_not_deadlock_py(tmp_path: Path) -> None:
    """Exclude ``uv.lock`` from patch body (keeping it in stat), never ``deadlock.py``."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    (clone / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    (clone / "deadlock.py").write_text("lock = True\n", encoding="utf-8")
    _git(clone, "add", "uv.lock", "deadlock.py")
    _git(clone, "commit", "-m", "update lockfile and code")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)

    assert preview is not None
    branch = preview.branches[0]
    assert branch.omitted_lockfiles == ["uv.lock"]
    assert "uv.lock" in branch.stat
    assert "deadlock.py" in branch.patch
    assert "version = 2" not in branch.patch


@pytest.mark.asyncio
async def test_truncation_enforces_per_branch_and_total_caps(tmp_path: Path) -> None:
    """Enforce ``max_lines_per_branch`` and ``max_lines_total`` with accurate line counts."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    _push_pr_ref(tmp_path, origin, 1, "app.py", "a = 0\n", "bot 1")
    _push_pr_ref(tmp_path, origin, 2, "deadlock.py", "b = 0\n", "bot 2")

    big_content = "".join(f"line_{i} = {i}\n" for i in range(40))
    _git(clone, "fetch", "origin", "pull/1/head:pr-1")
    _git(clone, "checkout", "pr-1")
    (clone / "app.py").write_text(big_content, encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "big 1")

    _git(clone, "fetch", "origin", "pull/2/head:pr-2")
    _git(clone, "checkout", "pr-2")
    (clone / "deadlock.py").write_text(big_content, encoding="utf-8")
    _git(clone, "add", "deadlock.py")
    _git(clone, "commit", "-m", "big 2")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        max_lines_per_branch=10,
        max_lines_total=14,
        use_sandbox=False,
    )

    assert preview is not None
    first, second = preview.branches
    assert first.truncated is True
    assert len(first.patch.splitlines()) == 10
    assert first.total_patch_lines > 10
    assert second.truncated is True
    assert len(second.patch.splitlines()) == 4
    assert second.total_patch_lines > 4


@pytest.mark.asyncio
async def test_uncommitted_changes_and_untracked_filtering(tmp_path: Path) -> None:
    """Capture staged + unstaged edits and untracked filenames only (skipping env/cache dirs)."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    (clone / "app.py").write_text("value = 55\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    (clone / "deadlock.py").write_text("lock = 'dirty'\n", encoding="utf-8")
    (clone / "uv.lock").write_text("version = 9\n", encoding="utf-8")
    (clone / ".env").write_text("SECRET_VALUE=should_never_appear\n", encoding="utf-8")
    (clone / ".venv").mkdir()
    (clone / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)

    assert preview is not None
    assert preview.branches == []
    assert preview.uncommitted is not None
    dirty = preview.uncommitted
    assert "+value = 55" in dirty.patch
    assert "+lock = 'dirty'" in dirty.patch
    assert dirty.omitted_lockfiles == ["uv.lock"]
    assert dirty.untracked_files == [".env"]
    assert "should_never_appear" not in dirty.patch
    assert "should_never_appear" not in dirty.stat


@pytest.mark.asyncio
async def test_unborn_head_captures_staged_changes(tmp_path: Path) -> None:
    """Staged files on an unborn orphan branch appear in ``uncommitted`` instead of vanishing."""
    workspace = tmp_path / "ws"
    repo = workspace / "demo"
    repo.mkdir(parents=True)
    _git(repo, "init", "--initial-branch=main")
    (repo / "new_file.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "new_file.py")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)

    assert preview is not None
    assert preview.uncommitted is not None
    assert "+x = 1" in preview.uncommitted.patch
    assert "new_file.py" in preview.uncommitted.stat


@pytest.mark.asyncio
async def test_detached_head_excluded_when_unmodified_and_sorted_last(tmp_path: Path) -> None:
    """Unmodified detached ``HEAD`` on ``pr.head.sha`` returns None; named branch beats ``HEAD``."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 40, "app.py", "value = 40\n", "bot 40")

    _git(clone, "fetch", "origin", "pull/40/head")
    _git(clone, "checkout", "--detach", bot_sha)
    assert (
        await extract_workspace_diff_preview(
            str(workspace),
            "org/demo",
            [_make_pr(40, "bump 40", bot_sha)],
            use_sandbox=False,
        )
        is None
    )

    _git(clone, "checkout", "-b", "dependency-director/fix-40")
    (clone / "app.py").write_text("value = 41\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "fix 40")
    tip_sha = _git(clone, "rev-parse", "HEAD").stdout.strip()
    _git(clone, "checkout", "--detach", tip_sha)

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(40, "bump 40", bot_sha)],
        use_sandbox=False,
    )
    assert preview is not None
    assert preview.branches[0].branch == "dependency-director/fix-40"
    assert preview.branches[0].extra_branches == ["HEAD"]


@pytest.mark.asyncio
async def test_clean_or_missing_workspace_returns_none(tmp_path: Path) -> None:
    """Return None when there are no local edits/commits or no clone directory."""
    empty_ws = tmp_path / "empty-ws"
    empty_ws.mkdir()
    assert await extract_workspace_diff_preview(str(empty_ws), "org/demo", use_sandbox=False) is None

    _, workspace, _, _ = _init_bare_remote_and_clone(tmp_path)
    assert await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False) is None


@pytest.mark.asyncio
async def test_security_rejects_symlinks_gitfile_neutralizes_filters_textconv_worktree_and_redacts(
    tmp_path: Path,
) -> None:
    """Verify Layer-2 git hardening against symlinks, gitfiles, clean filters, textconv, worktree, and secrets."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)

    # 1. Symlinked repo dir rejected.
    symlink_ws = tmp_path / "symlink-ws"
    symlink_ws.mkdir()
    (symlink_ws / "demo").symlink_to(clone)
    assert await extract_workspace_diff_preview(str(symlink_ws), "org/demo", use_sandbox=False) is None

    # 2. .git file (gitfile pointer) rejected.
    gitfile_ws = tmp_path / "gitfile-ws"
    gitfile_repo = gitfile_ws / "demo"
    gitfile_repo.mkdir(parents=True)
    (gitfile_repo / ".git").write_text(f"gitdir: {clone / '.git'}\n", encoding="utf-8")
    assert await extract_workspace_diff_preview(str(gitfile_ws), "org/demo", use_sandbox=False) is None

    # 3. Symlinked .git/config rejected.
    evil_cfg = tmp_path / "evil-config"
    evil_cfg.write_text('[filter "evil"]\n\tclean = touch /tmp/should-not-exist\n', encoding="utf-8")
    orig_cfg = (clone / ".git" / "config").read_text(encoding="utf-8")
    (clone / ".git" / "config").unlink()
    (clone / ".git" / "config").symlink_to(evil_cfg)
    assert await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False) is None
    (clone / ".git" / "config").unlink()
    (clone / ".git" / "config").write_text(orig_cfg, encoding="utf-8")

    # 4. Repo-local clean filter & diff textconv must NOT execute (even on --stat).
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "host-secret.txt").write_text("TOP_SECRET_HOST_FILE\n", encoding="utf-8")
    filter_sentinel = tmp_path / "filter-executed"
    textconv_sentinel = tmp_path / "textconv-executed"

    (clone / "app.py").write_text("value = ghp_SUPERSECRETTOKEN\n", encoding="utf-8")
    _git(clone, "checkout", "-b", "branch-ghp_SUPERSECRETTOKEN")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "commit with ghp_SUPERSECRETTOKEN")

    # Configure hostile clean filter, textconv, and core.worktree AFTER committing so
    # test setup's own `git add` does not trigger the clean filter before extraction.
    (clone / ".gitattributes").write_text("app.py filter=evil diff=evil\n", encoding="utf-8")
    _git(clone, "config", "filter.evil.clean", f"touch {filter_sentinel}")
    _git(clone, "config", "filter.evil.required", "true")
    _git(clone, "config", "diff.evil.textconv", f"touch {textconv_sentinel}; cat")
    _git(clone, "config", "core.worktree", str(outside_dir))
    # Also dirty app.py in working tree so `git diff HEAD` actively evaluates clean filter.
    (clone / "app.py").write_text("value = ghp_SUPERSECRETTOKEN_DIRTY\n", encoding="utf-8")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(1, "bump ghp_SUPERSECRETTOKEN", "sha-1")],
        redact_secrets=("ghp_SUPERSECRETTOKEN",),
        use_sandbox=False,
    )

    assert not filter_sentinel.exists()
    assert not textconv_sentinel.exists()
    assert preview is not None
    # core.worktree pointing outside workspace_tmp must NOT leak host-secret.txt.
    if preview.uncommitted is not None:
        assert "host-secret.txt" not in preview.uncommitted.untracked_files
        assert "TOP_SECRET_HOST_FILE" not in preview.uncommitted.patch
    assert preview.branches
    branch = preview.branches[0]
    assert "ghp_SUPERSECRETTOKEN" not in branch.branch
    assert "[REDACTED]" in branch.branch
    assert "ghp_SUPERSECRETTOKEN" not in branch.patch
    assert "[REDACTED]" in branch.patch
    assert "ghp_SUPERSECRETTOKEN" not in " ".join(branch.commit_subjects)


@pytest.mark.asyncio
async def test_pr_title_redacts_secrets(tmp_path: Path) -> None:
    """Secrets inside matched ``pr-<N>`` titles are redacted before rendering."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 1, "app.py", "value = 2\n", "bot bump")
    _git(clone, "fetch", "origin", "pull/1/head:pr-1")
    _git(clone, "checkout", "pr-1")
    (clone / "app.py").write_text("value = 3\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "fix")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(1, "bump ghp_TITLE_SECRET", bot_sha)],
        redact_secrets=("ghp_TITLE_SECRET",),
        use_sandbox=False,
    )
    assert preview is not None
    assert "ghp_TITLE_SECRET" not in preview.branches[0].pr_title
    assert "[REDACTED]" in preview.branches[0].pr_title


@pytest.mark.asyncio
async def test_large_diff_overflow_kills_git_promptly_and_preserves_truncated_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflowing git stdout kills the child promptly (no pipe deadlock) and keeps a truncated patch."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    (clone / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    (clone / "app.py").write_text("".join(f"line_{i} = {'x' * 80}\n" for i in range(1800)), encoding="utf-8")
    _git(clone, "add", "uv.lock", "app.py")
    _git(clone, "commit", "-m", "huge diff")

    monkeypatch.setattr("dependency_director.diff_preview._MAX_GIT_OUTPUT_BYTES", 4096)
    preview = await asyncio.wait_for(
        extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False),
        timeout=5.0,
    )
    assert preview is not None
    branch = preview.branches[0]
    assert branch.patch != ""
    assert branch.truncated is True
    assert branch.omitted_lockfiles == ["uv.lock"]


@pytest.mark.asyncio
async def test_benign_repo_diff_config_does_not_break_preview(tmp_path: Path) -> None:
    """Benign repo-local ``diff.*`` keys (algorithm/context/renameLimit/submodule) keep previews working."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    _git(clone, "config", "diff.algorithm", "histogram")
    _git(clone, "config", "diff.context", "5")
    _git(clone, "config", "diff.renameLimit", "1000")
    _git(clone, "config", "diff.submodule", "log")
    (clone / "app.py").write_text("value = 123\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "benign diff config change")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)
    assert preview is not None
    assert "+value = 123" in preview.branches[0].patch


@pytest.mark.asyncio
async def test_worktree_config_and_equals_subsection_filters_neutralized(tmp_path: Path) -> None:
    """Neutralize filters in ``.git/config.worktree`` and subsections containing ``=``."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    sentinel_wt = tmp_path / "wt-filter-executed"
    sentinel_eq = tmp_path / "eq-filter-executed"

    # Enable extensions.worktreeConfig and place a malicious filter in .git/config.worktree.
    _git(clone, "config", "core.repositoryformatversion", "1")
    _git(clone, "config", "extensions.worktreeConfig", "true")
    (clone / ".git" / "config.worktree").write_text(
        f'[filter "wt"]\n\tclean = touch {sentinel_wt}\n\trequired = true\n',
        encoding="utf-8",
    )
    # Place a filter whose subsection name contains '=' inside .git/config.
    (clone / ".git" / "config").write_text(
        (clone / ".git" / "config").read_text(encoding="utf-8")
        + f'\n[filter "a=b"]\n\tclean = touch {sentinel_eq}\n\trequired = true\n',
        encoding="utf-8",
    )
    (clone / ".gitattributes").write_text("app.py filter=wt\ndeadlock.py filter=a=b\n", encoding="utf-8")
    (clone / "app.py").write_text("value = 999\n", encoding="utf-8")
    (clone / "deadlock.py").write_text("lock = 'eq'\n", encoding="utf-8")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)
    assert not sentinel_wt.exists()
    assert not sentinel_eq.exists()
    assert preview is not None
    assert preview.uncommitted is not None


@pytest.mark.asyncio
async def test_log_show_signature_disabled_and_commondir_rejected(tmp_path: Path) -> None:
    """Disable ``log.showSignature`` (no ``gpg.program`` execution) and reject ``.git/commondir``."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    gpg_sentinel = tmp_path / "gpg-executed"
    gpg_script = tmp_path / "fake-gpg"
    gpg_script.write_text(f"#!/bin/sh\ntouch {gpg_sentinel}\nexit 0\n", encoding="utf-8")
    gpg_script.chmod(0o755)

    # Create a commit carrying a fake gpgsig header so git log invokes gpg.program if enabled.
    (clone / "app.py").write_text("value = 77\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "signed commit subject")
    raw_commit = _git(clone, "cat-file", "commit", "HEAD").stdout
    header, body = raw_commit.split("\n\n", 1)
    signed_commit = f"{header}\ngpgsig -----BEGIN PGP SIGNATURE-----\n fake\n -----END PGP SIGNATURE-----\n\n{body}"
    signed_file = tmp_path / "signed-commit"
    signed_file.write_text(signed_commit, encoding="utf-8")
    signed_sha = _git(clone, "hash-object", "-t", "commit", "-w", str(signed_file)).stdout.strip()
    _git(clone, "update-ref", "refs/heads/signed-branch", signed_sha)
    _git(clone, "config", "log.showSignature", "true")
    _git(clone, "config", "gpg.program", str(gpg_script))

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)
    assert not gpg_sentinel.exists()
    assert preview is not None
    assert any(b.commit_subjects == ["signed commit subject"] for b in preview.branches)

    # A regular .git/commondir file must be rejected.
    outside_dir = tmp_path / "outside-common"
    outside_dir.mkdir()
    (clone / ".git" / "commondir").write_text(str(outside_dir), encoding="utf-8")
    assert await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False) is None


@pytest.mark.asyncio
async def test_committed_orphan_root_branch_uses_empty_tree_fallback(tmp_path: Path) -> None:
    """A committed orphan root branch diffs against the empty tree SHA."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    _git(clone, "checkout", "--orphan", "orphan-fix")
    _git(clone, "rm", "-rf", ".")
    (clone / "orphan.py").write_text("orphan = 1\n", encoding="utf-8")
    _git(clone, "add", "orphan.py")
    _git(clone, "commit", "-m", "initial orphan commit")

    preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=False)
    assert preview is not None
    assert len(preview.branches) == 1
    assert preview.branches[0].branch == "orphan-fix"
    assert "+orphan = 1" in preview.branches[0].patch


def test_build_readonly_srt_settings_locks_down_network_and_writes(tmp_path: Path) -> None:
    """Generated ``srt`` settings deny network, writes, home reads, and git config writes."""
    raw = _build_readonly_srt_settings(str(tmp_path))
    data = json.loads(raw)
    assert data["network"]["allowedDomains"] == []
    assert data["network"]["deniedDomains"] == []
    assert data["network"]["deniedDomainReasons"] == {}
    assert data["filesystem"]["allowWrite"] == []
    assert data["filesystem"]["denyRead"] == ["~"]
    assert data["filesystem"]["allowGitConfig"] is False
    assert data["enableWeakerNetworkIsolation"] is False


@pytest.mark.asyncio
async def test_use_sandbox_fails_closed_when_srt_unavailable(tmp_path: Path) -> None:
    """When ``use_sandbox=True`` and ``srt`` is unavailable, fail closed without running host git."""
    _, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    (clone / "app.py").write_text("value = 77\n", encoding="utf-8")

    with patch("dependency_director.diff_preview.is_srt_available", return_value=False):
        preview = await extract_workspace_diff_preview(str(workspace), "org/demo", use_sandbox=True)

    assert preview is None


@pytest.mark.asyncio
@pytest.mark.skipif(not is_srt_available(), reason="srt sandbox not available")
async def test_extract_workspace_diff_preview_inside_real_srt_sandbox(tmp_path: Path) -> None:
    """Real read-only zero-network ``srt`` sandbox extracts committed diffs cleanly."""
    origin, workspace, clone, _ = _init_bare_remote_and_clone(tmp_path)
    bot_sha = _push_pr_ref(tmp_path, origin, 7, "app.py", "value = 7\n", "bot bump 7")
    _git(clone, "fetch", "origin", "pull/7/head:pr-7")
    _git(clone, "checkout", "pr-7")
    (clone / "app.py").write_text("value = 70\n", encoding="utf-8")
    _git(clone, "add", "app.py")
    _git(clone, "commit", "-m", "sandboxed diff test")

    preview = await extract_workspace_diff_preview(
        str(workspace),
        "org/demo",
        [_make_pr(7, "bump 7", bot_sha)],
        use_sandbox=True,
    )

    assert preview is not None
    assert len(preview.branches) == 1
    assert "-value = 7" in preview.branches[0].patch
    assert "+value = 70" in preview.branches[0].patch


@pytest.mark.asyncio
async def test_maybe_render_dry_run_diff_swallows_errors_and_skips_no_sandbox(tmp_path: Path) -> None:
    """Diff extraction and rendering errors never fail a dry-run, and ``no_sandbox=True`` skips extraction."""
    with patch("dependency_director.main.extract_workspace_diff_preview", AsyncMock(side_effect=RuntimeError("boom"))):
        await _maybe_render_dry_run_diff(str(tmp_path), "org/demo", make_settings(no_sandbox=False), [])

    fake_preview = WorkspaceDiffPreview(repo="org/demo")
    with (
        patch("dependency_director.main.extract_workspace_diff_preview", AsyncMock(return_value=fake_preview)),
        patch("dependency_director.main.render_diff_preview", side_effect=OSError("broken pipe")),
    ):
        await _maybe_render_dry_run_diff(str(tmp_path), "org/demo", make_settings(no_sandbox=False), [])

    with patch("dependency_director.main.extract_workspace_diff_preview", AsyncMock()) as mock_extract:
        await _maybe_render_dry_run_diff(str(tmp_path), "org/demo", make_settings(no_sandbox=True), [])
    mock_extract.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("dry_run", "raise_in_chat"), [(True, False), (True, True), (False, False)])
async def test_run_agent_for_repo_renders_dry_run_diff_before_cleanup(
    tmp_path: Path,
    *,
    dry_run: bool,
    raise_in_chat: bool,
) -> None:
    """Call ``_maybe_render_dry_run_diff`` before ``_cleanup_workspace`` only in dry-run (even on exceptions)."""
    events: list[str] = []
    workspace_dir = str(tmp_path / "ws")

    async def fake_diff(*_args: object, **_kwargs: object) -> None:
        events.append("diff")

    def fake_cleanup(_dir: str) -> None:
        events.append("cleanup")

    async def empty_stream() -> AsyncGenerator[object]:
        if False:
            yield None

    mock_agent = MagicMock()
    mock_agent.chat = (
        AsyncMock(side_effect=RuntimeError("chat failed")) if raise_in_chat else AsyncMock(return_value=empty_stream())
    )

    @asynccontextmanager
    async def fake_agent_cm(config: object) -> AsyncGenerator[MagicMock]:
        _ = config
        yield mock_agent

    mock_client = MagicMock()
    mock_client.close = AsyncMock()
    pr_green = _make_pr(4, "bump green", "sha-4")
    pr_red = _make_pr(5, "bump red", "sha-5")

    with (
        patch("dependency_director.main.GitHubClient", return_value=mock_client),
        patch("dependency_director.main.create_agent_tools", return_value=[]),
        patch("dependency_director.main._check_open_bot_prs", AsyncMock(return_value=[pr_green, pr_red])),
        patch("dependency_director.main.try_merge_green_prs_fast_path", AsyncMock(return_value=[pr_red])),
        patch(
            "dependency_director.main._prepare_agent_environment",
            AsyncMock(return_value=(workspace_dir, [], None)),
        ),
        patch("dependency_director.main.Agent", side_effect=fake_agent_cm),
        patch("dependency_director.main.extract_token_usage", return_value=MagicMock()),
        patch("dependency_director.main.build_token_usage_panel", return_value="usage"),
        patch("dependency_director.main._maybe_render_dry_run_diff", side_effect=fake_diff) as mock_diff,
        patch("dependency_director.main._cleanup_workspace", side_effect=fake_cleanup),
    ):
        await run_agent_for_repo(
            "org/demo",
            make_settings(no_sandbox=False, github_token="tok"),
            max_attempts=1,
            dry_run=dry_run,
        )

    if dry_run:
        mock_diff.assert_awaited_once()
        # Must pass full bot_prs list (not filtered remaining_prs).
        assert mock_diff.call_args.args[3] == [pr_green, pr_red]
        assert events == ["diff", "cleanup"]
    else:
        mock_diff.assert_not_awaited()
        assert events == ["cleanup"]


@pytest.mark.asyncio
async def test_clear_dangerous_config_preserves_required_false_override(tmp_path: Path) -> None:
    """Keep ``filter.<name>.required=false`` even when ``clean`` precedes ``required`` in git config."""
    fake_output = "filter.evil.clean\0filter.evil.required\0diff.evil.textconv\0"
    with patch(
        "dependency_director.diff_preview._run_git",
        AsyncMock(return_value=GitResult(0, fake_output, "")),
    ):
        overrides = await _clear_dangerous_config(tmp_path, srt_config_path=None)

    assert overrides == [
        ("filter.evil.clean", ""),
        ("filter.evil.required", "false"),
        ("diff.evil.textconv", ""),
    ]


def test_redact_preview_replaces_longest_secret_first() -> None:
    """Shorter prefix tokens must not leave the remainder of a longer secret unredacted."""
    preview = WorkspaceDiffPreview(
        repo="org/demo",
        branches=[
            BranchDiffPreview(
                branch="pr-1",
                patch="+val = tok_longer_secret\n+short = tok",
                commit_subjects=["leak tok_longer_secret"],
            ),
        ],
    )
    redacted = _redact_preview(preview, ("tok", "tok_longer_secret"))
    branch = redacted.branches[0]
    assert "longer_secret" not in branch.patch
    assert "longer_secret" not in branch.commit_subjects[0]
    assert branch.patch == "+val = [REDACTED]\n+short = [REDACTED]"
    assert branch.commit_subjects == ["leak [REDACTED]"]

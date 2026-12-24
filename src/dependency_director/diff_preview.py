"""Extract hardened, lockfile-aware ``git diff`` previews before ``--dry-run`` cleanup."""

import asyncio
import contextlib
import logging
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from dependency_director.config import LOCKFILE_NAMES
from dependency_director.sandbox import is_srt_available
from dependency_director.schemas import (
    BranchDiffPreview,
    DiffSection,
    PullRequest,
    SrtFilesystemConfig,
    SrtGitConfig,
    SrtNetworkConfig,
    SrtSettings,
    UncommittedDiffPreview,
    WorkspaceDiffPreview,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_DIFF_LINES_PER_BRANCH = 120
DEFAULT_MAX_DIFF_LINES_TOTAL = 300
_GIT_TIMEOUT_SECONDS = 15.0
_MAX_CONCURRENT_GIT_CALLS = 4
_MAX_GIT_OUTPUT_BYTES = 2 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_SAFE_DIFF_FLAGS: tuple[str, ...] = ("--no-color", "--no-ext-diff", "--no-textconv")
_DANGEROUS_CONFIG_PATTERN = r"^(filter\.|diff\.external$|diff\..+\.(command|textconv|cachetextconv)$)"
_PR_BRANCH_RE = re.compile(r"^pr-(\d+)$")
_IGNORED_UNTRACKED_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "target",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    },
)


class GitResult(NamedTuple):
    """Result of a hardened, bounded ``git`` subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    overflowed: bool = False


class _RepoDiffContext(NamedTuple):
    """Shared context for git diff extraction calls against a single repository."""

    repo_dir: Path
    srt_config_path: str | None
    config_overrides: Sequence[tuple[str, str]]
    stat_width: int
    semaphore: asyncio.Semaphore


def _sanitized_git_env(config_overrides: Sequence[tuple[str, str]] = ()) -> dict[str, str]:
    """Build a minimal environment for ``git`` calls on agent-edited repos."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "LC_ALL": "C.UTF-8",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat",
    }
    if config_overrides:
        env["GIT_CONFIG_COUNT"] = str(len(config_overrides))
        for idx, (key, value) in enumerate(config_overrides):
            env[f"GIT_CONFIG_KEY_{idx}"] = key
            env[f"GIT_CONFIG_VALUE_{idx}"] = value
    return env


def _build_readonly_srt_settings(workspace_dir: str) -> str:
    """Serialize a read-only, zero-network ``srt`` settings config for ``workspace_dir``."""
    resolved = str(Path(workspace_dir).resolve())
    allowed_paths = list(dict.fromkeys([workspace_dir, resolved]))
    settings = SrtSettings(
        network=SrtNetworkConfig(allowedDomains=[], deniedDomains=[]),
        filesystem=SrtFilesystemConfig(
            denyRead=["~"],
            allowRead=allowed_paths,
            allowWrite=[],
            denyWrite=[".env", ".git/hooks"],
            allowGitConfig=False,
        ),
        git=SrtGitConfig(safeDirectories=allowed_paths),
        enableWeakerNetworkIsolation=False,
    )
    return settings.model_dump_json()


async def _read_stream_bounded(
    stream: asyncio.StreamReader | None,
    limit: int,
    *,
    on_overflow: Callable[[], None] | None = None,
) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes from ``stream``, invoking ``on_overflow`` immediately."""
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await stream.read(_READ_CHUNK_BYTES)
        if not chunk:
            return b"".join(chunks), False
        remaining = limit - total
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            if on_overflow is not None:
                on_overflow()
            return b"".join(chunks), True
        chunks.append(chunk)
        total += len(chunk)


async def _kill_and_wait(proc: asyncio.subprocess.Process) -> None:
    """Terminate and reap a subprocess without raising if it already exited."""
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    await proc.wait()


async def _run_git(
    repo_dir: Path,
    args: Sequence[str],
    *,
    config_overrides: Sequence[tuple[str, str]] = (),
    srt_config_path: str | None = None,
    semaphore: asyncio.Semaphore | None = None,
    timeout: float = _GIT_TIMEOUT_SECONDS,  # noqa: ASYNC109
    log_failures: bool = True,
) -> GitResult:
    """Run a hardened, bounded, non-interactive ``git`` command."""
    if semaphore is not None:
        async with semaphore:
            return await _run_git(
                repo_dir,
                args,
                config_overrides=config_overrides,
                srt_config_path=srt_config_path,
                timeout=timeout,
                log_failures=log_failures,
            )

    resolved_dir = await asyncio.to_thread(repo_dir.resolve)
    git_cmd = [
        "git",
        "--no-pager",
        "--no-optional-locks",
        f"--git-dir={resolved_dir / '.git'}",
        f"--work-tree={resolved_dir}",
        "-c",
        "core.bare=false",
        "-c",
        f"core.worktree={resolved_dir}",
        "-c",
        "core.excludesFile=/dev/null",
        "-c",
        "core.quotepath=false",
        "-c",
        "color.ui=never",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.attributesFile=/dev/null",
        "-c",
        "diff.external=",
        "-c",
        "log.showSignature=false",
        "-c",
        "safe.bareRepository=explicit",
        "-c",
        f"safe.directory={resolved_dir}",
        *args,
    ]
    cmd = ["srt", "--settings", srt_config_path, "--", *git_cmd] if srt_config_path else git_cmd
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(resolved_dir),
        env=_sanitized_git_env(config_overrides),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    def _abort_on_overflow() -> None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()

    async def _collect() -> tuple[bytes, bool, bytes, bool]:
        async with asyncio.TaskGroup() as tg:
            out_task = tg.create_task(
                _read_stream_bounded(proc.stdout, _MAX_GIT_OUTPUT_BYTES, on_overflow=_abort_on_overflow),
            )
            err_task = tg.create_task(
                _read_stream_bounded(proc.stderr, _MAX_GIT_OUTPUT_BYTES, on_overflow=_abort_on_overflow),
            )
        stdout_bytes, stdout_over = out_task.result()
        stderr_bytes, stderr_over = err_task.result()
        return stdout_bytes, stdout_over, stderr_bytes, stderr_over

    try:
        stdout_bytes, stdout_over, stderr_bytes, stderr_over = await asyncio.wait_for(_collect(), timeout=timeout)
    except TimeoutError:
        await _kill_and_wait(proc)
        logger.warning("Timed out running git %s in %s", args[0] if args else "", resolved_dir)
        return GitResult(124, "", "timeout", timed_out=True)
    except BaseException:
        await _kill_and_wait(proc)
        raise

    if stdout_over or stderr_over:
        await _kill_and_wait(proc)
        logger.warning(
            "git %s output exceeded %d bytes in %s",
            args[0] if args else "",
            _MAX_GIT_OUTPUT_BYTES,
            resolved_dir,
        )
        return GitResult(
            125,
            stdout_bytes.decode("utf-8", errors="replace"),
            "output limit exceeded",
            overflowed=True,
        )

    rc = await proc.wait()
    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    if rc != 0 and log_failures:
        logger.debug("git %s exited %d in %s: %s", args[0] if args else "", rc, resolved_dir, stderr.strip()[:300])
    return GitResult(rc, stdout, stderr)


async def _clear_dangerous_config(
    repo_dir: Path,
    *,
    srt_config_path: str | None,
) -> list[tuple[str, str]] | None:
    """Return ``(key, value)`` env overrides neutralizing executable ``filter.*`` and ``diff.*`` keys.

    Omits ``--local`` so both ``.git/config`` and ``.git/config.worktree`` (plus includes)
    are inspected (global/system configs are already disabled via env). Returns ``None``
    (fail closed) if reading config fails unexpectedly.
    """
    result = await _run_git(
        repo_dir,
        ["config", "--includes", "--null", "--name-only", "--get-regexp", _DANGEROUS_CONFIG_PATTERN],
        srt_config_path=srt_config_path,
        log_failures=False,
    )
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        logger.warning(
            "Skipping dry-run diff preview for %s: failed reading local git config (rc=%d)",
            repo_dir,
            result.returncode,
        )
        return None

    overrides: list[tuple[str, str]] = []
    seen_filters: set[str] = set()
    for raw_key in result.stdout.split("\0"):
        key = raw_key.strip()
        if not key:
            continue
        if "\n" in key:
            logger.warning("Skipping dry-run diff preview for %s: unsafe newline in git config key", repo_dir)
            return None
        parts = key.split(".")
        min_filter_key_parts = 3
        if len(parts) >= min_filter_key_parts and parts[0].lower() == "filter":
            filter_name = ".".join(parts[1:-1])
            if parts[-1].lower() != "required":
                overrides.append((key, ""))
            if filter_name not in seen_filters:
                seen_filters.add(filter_name)
                overrides.append((f"filter.{filter_name}.required", "false"))
        else:
            overrides.append((key, ""))
    return overrides


def _is_safe_git_dir(candidate: Path, workspace_root: Path) -> bool:
    """Return True if ``candidate`` is a real repo directory confined to ``workspace_root``."""
    if candidate.is_symlink() or not candidate.is_dir():
        return False
    if not candidate.resolve().is_relative_to(workspace_root):
        return False
    git_dir = candidate / ".git"
    if git_dir.is_symlink() or not git_dir.is_dir():
        return False
    commondir = git_dir / "commondir"
    if commondir.exists() or commondir.is_symlink():
        return False
    return not any((git_dir / name).is_symlink() for name in ("config", "config.worktree", "HEAD"))


def _discover_repo_dirs(workspace_tmp: str, repo_name: str) -> list[Path]:
    """Discover safe cloned git repositories inside ``workspace_tmp``."""
    root = Path(workspace_tmp)
    if not root.is_dir():
        return []
    resolved_root = root.resolve()
    preferred = root / repo_name
    if _is_safe_git_dir(preferred, resolved_root):
        return [preferred]
    return [
        child for child in sorted(root.iterdir()) if child.name != ".tmp" and _is_safe_git_dir(child, resolved_root)
    ]


def _lockfile_exclude_pathspecs() -> list[str]:
    """Build git pathspecs that keep positive root matching while excluding known lockfiles."""
    return ["--", ".", *(f":(glob,exclude)**/{name}" for name in sorted(LOCKFILE_NAMES))]


def _redact(text: str, secrets: Sequence[str]) -> str:
    """Replace any non-empty secret value in ``text`` with ``[REDACTED]``."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def _strip_partial_last_line(text: str) -> str:
    """Drop a potentially truncated trailing line from an overflowed stream read."""
    return text.rsplit("\n", 1)[0] if "\n" in text else text


def _truncate_patch(patch: str, max_lines: int, *, force_truncated: bool = False) -> tuple[str, int, bool]:
    """Head-truncate a unified patch to ``max_lines``, returning ``(text, total_lines, truncated)``."""
    if not patch.strip():
        return "", 0, force_truncated
    lines = patch.splitlines()
    total = len(lines)
    if max_lines <= 0:
        return "", total, True
    if total > max_lines:
        return "\n".join(lines[:max_lines]), total, True
    return "\n".join(lines), total, force_truncated


def _branch_sort_key(name: str) -> tuple[int, int, str]:
    """Sort ``pr-<N>`` numerically first, other named branches next, detached ``HEAD`` last."""
    match = _PR_BRANCH_RE.match(name)
    if match:
        return (0, int(match.group(1)), name)
    if name == "HEAD":
        return (2, 0, name)
    return (1, 0, name)


def _match_pr(names: Sequence[str], pr_map: dict[int, PullRequest]) -> PullRequest | None:
    """Match a ``pr-<N>`` branch name against known open bot PRs."""
    for name in names:
        match = _PR_BRANCH_RE.match(name)
        if match:
            pr = pr_map.get(int(match.group(1)))
            if pr is not None:
                return pr
    return None


def _split_nul_paths(output: str) -> list[str]:
    """Split NUL-delimited git path output into non-empty strings."""
    return [entry for entry in output.split("\0") if entry]


def _extract_lockfiles(paths: Sequence[str]) -> list[str]:
    """Return sorted relative paths whose basename is in ``LOCKFILE_NAMES``."""
    return sorted({p for p in paths if PurePosixPath(p).name in LOCKFILE_NAMES})


async def _run_ctx_git(
    ctx: _RepoDiffContext,
    args: Sequence[str],
    *,
    with_overrides: bool = False,
    log_failures: bool = True,
) -> GitResult:
    """Run a git command scoped to ``ctx`` with its shared concurrency semaphore."""
    return await _run_git(
        ctx.repo_dir,
        args,
        config_overrides=ctx.config_overrides if with_overrides else (),
        srt_config_path=ctx.srt_config_path,
        semaphore=ctx.semaphore,
        log_failures=log_failures,
    )


async def _list_branch_tips(ctx: _RepoDiffContext) -> list[tuple[str, str]]:
    """Return ``(branch_name, tip_sha)`` for all local branches plus detached ``HEAD``."""
    async with asyncio.TaskGroup() as tg:
        refs_task = tg.create_task(
            _run_ctx_git(ctx, ["for-each-ref", "--format=%(refname:short)%09%(objectname)", "refs/heads"]),
        )
        sym_task = tg.create_task(_run_ctx_git(ctx, ["symbolic-ref", "-q", "HEAD"], log_failures=False))
    refs = refs_task.result()
    sym = sym_task.result()
    branch_tips: list[tuple[str, str]] = []
    if refs.returncode == 0:
        for line in refs.stdout.splitlines():
            name, sep, sha = line.partition("\t")
            if sep and name and sha:
                branch_tips.append((name.strip(), sha.strip()))

    if sym.returncode != 0:
        head = await _run_ctx_git(ctx, ["rev-parse", "--verify", "HEAD"], log_failures=False)
        if head.returncode == 0 and head.stdout.strip():
            branch_tips.append(("HEAD", head.stdout.strip()))
    return branch_tips


async def _find_reflog_origin(ctx: _RepoDiffContext, branch: str) -> str | None:
    """Return the most recent ``fetch `` or ``clone:`` SHA from a local branch's reflog."""
    result = await _run_ctx_git(
        ctx,
        ["log", "--no-show-signature", "-g", "--format=%H%x09%gs", f"refs/heads/{branch}"],
        log_failures=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    for line in result.stdout.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and sha and subject.startswith(("fetch ", "clone:")):
            return sha.strip()
    return None


async def _collect_external_tips(
    ctx: _RepoDiffContext,
    branch_tips: Sequence[tuple[str, str]],
    bot_prs: Sequence[PullRequest],
) -> tuple[dict[str, str], set[str]]:
    """Collect branch reflog origins and known pre-agent commit SHAs."""
    pr_shas = list(dict.fromkeys(pr.head.sha for pr in bot_prs if pr.head.sha))
    branch_names = [name for name, _ in branch_tips if name != "HEAD"]

    async with asyncio.TaskGroup() as tg:
        cat_tasks = [
            tg.create_task(_run_ctx_git(ctx, ["cat-file", "-e", f"{sha}^{{commit}}"], log_failures=False))
            for sha in pr_shas
        ]
        origin_tasks = [tg.create_task(_find_reflog_origin(ctx, name)) for name in branch_names]

    external_tips = {sha for sha, task in zip(pr_shas, cat_tasks, strict=True) if task.result().returncode == 0}
    reflog_origins: dict[str, str] = {}
    for name, task in zip(branch_names, origin_tasks, strict=True):
        origin = task.result()
        if origin is not None:
            reflog_origins[name] = origin
            external_tips.add(origin)
    return reflog_origins, external_tips


async def _resolve_branch_range(
    ctx: _RepoDiffContext,
    tip_sha: str,
    names: Sequence[str],
    reflog_origins: dict[str, str],
    external_tips: set[str],
) -> tuple[str, list[str]] | None:
    """Resolve ``(base_sha, first_parent_commits)`` for agent-authored commits on one tip."""
    reflog_origin = next((reflog_origins[n] for n in names if n in reflog_origins), None)
    if reflog_origin is not None:
        if tip_sha == reflog_origin:
            return None
        rev = await _run_ctx_git(ctx, ["rev-list", "--reverse", "--first-parent", f"{reflog_origin}..{tip_sha}"])
        commits = [c.strip() for c in rev.stdout.splitlines() if c.strip()] if rev.returncode == 0 else []
        return (reflog_origin, commits) if commits else None

    rev_args = [
        "rev-list",
        "--reverse",
        "--first-parent",
        tip_sha,
        "--not",
        "--remotes",
        *sorted(external_tips),
    ]
    rev = await _run_ctx_git(ctx, rev_args)
    commits = [c.strip() for c in rev.stdout.splitlines() if c.strip()] if rev.returncode == 0 else []
    if not commits:
        return None
    parent = await _run_ctx_git(ctx, ["rev-parse", "--verify", f"{commits[0]}^1"], log_failures=False)
    base_sha = parent.stdout.strip() if parent.returncode == 0 and parent.stdout.strip() else _EMPTY_TREE_SHA
    return base_sha, commits


async def _extract_diff_triplet(
    ctx: _RepoDiffContext,
    diff_refs: Sequence[str],
) -> tuple[str, str, list[str], bool]:
    """Extract ``(stat, raw_patch, omitted_lockfiles, overflowed)`` for ``git diff <diff_refs>``."""
    lockfile_excludes = _lockfile_exclude_pathspecs()
    async with asyncio.TaskGroup() as tg:
        stat_task = tg.create_task(
            _run_ctx_git(
                ctx,
                ["diff", *_SAFE_DIFF_FLAGS, "--stat", f"--stat-width={ctx.stat_width}", *diff_refs],
                with_overrides=True,
            ),
        )
        names_task = tg.create_task(
            _run_ctx_git(ctx, ["diff", *_SAFE_DIFF_FLAGS, "--name-only", "-z", *diff_refs], with_overrides=True),
        )
        patch_task = tg.create_task(
            _run_ctx_git(ctx, ["diff", *_SAFE_DIFF_FLAGS, *diff_refs, *lockfile_excludes], with_overrides=True),
        )
    stat_res = stat_task.result()
    names_res = names_task.result()
    patch_res = patch_task.result()
    stat = stat_res.stdout.rstrip("\n") if stat_res.returncode == 0 else ""
    lockfiles = _extract_lockfiles(_split_nul_paths(names_res.stdout)) if names_res.returncode == 0 else []
    if patch_res.returncode == 0:
        return stat, patch_res.stdout, lockfiles, False
    if patch_res.overflowed:
        return stat, _strip_partial_last_line(patch_res.stdout), lockfiles, True
    return stat, "", lockfiles, False


async def _extract_merge_series_diff(
    ctx: _RepoDiffContext,
    base_sha: str,
    commits: Sequence[str],
    merge_shas: set[str],
) -> tuple[str, str, list[str], bool]:
    """Extract combined diffs for merge commits and linear deltas for non-merge commits."""
    lockfile_excludes = _lockfile_exclude_pathspecs()
    stat_chunks: list[str] = []
    patch_chunks: list[str] = []
    changed_paths: list[str] = []
    any_overflow = False

    for idx, sha in enumerate(commits):
        if sha in merge_shas:
            names_res = await _run_ctx_git(
                ctx,
                ["diff-tree", "--cc", "-r", "--no-commit-id", "--name-only", "-z", *_SAFE_DIFF_FLAGS, sha],
                with_overrides=True,
            )
            combined_paths = _split_nul_paths(names_res.stdout) if names_res.returncode == 0 else []
            if not combined_paths:
                continue
            changed_paths.extend(combined_paths)

            async with asyncio.TaskGroup() as tg:
                stat_task = tg.create_task(
                    _run_ctx_git(
                        ctx,
                        [
                            "diff",
                            *_SAFE_DIFF_FLAGS,
                            "--stat",
                            f"--stat-width={ctx.stat_width}",
                            f"{sha}^1",
                            sha,
                            "--",
                            *combined_paths,
                        ],
                        with_overrides=True,
                    ),
                )
                patch_task = tg.create_task(
                    _run_ctx_git(
                        ctx,
                        ["diff-tree", "--cc", "-p", "--no-commit-id", *_SAFE_DIFF_FLAGS, sha, *lockfile_excludes],
                        with_overrides=True,
                    ),
                )
            stat_res = stat_task.result()
            patch_res = patch_task.result()
            if stat_res.returncode == 0 and stat_res.stdout.strip():
                stat_chunks.append(stat_res.stdout.rstrip("\n"))
            if patch_res.returncode == 0 and patch_res.stdout.strip():
                patch_chunks.append(patch_res.stdout.rstrip("\n"))
            elif patch_res.overflowed:
                any_overflow = True
                partial = _strip_partial_last_line(patch_res.stdout).rstrip("\n")
                if partial.strip():
                    patch_chunks.append(partial)
        else:
            step_base = base_sha if idx == 0 else commits[idx - 1]
            stat, patch, lockfiles, overflowed = await _extract_diff_triplet(ctx, (step_base, sha))
            if stat.strip():
                stat_chunks.append(stat)
            if patch.strip():
                patch_chunks.append(patch.rstrip("\n"))
            changed_paths.extend(lockfiles)
            any_overflow = any_overflow or overflowed

    return "\n".join(stat_chunks), "\n".join(patch_chunks), _extract_lockfiles(changed_paths), any_overflow


async def _extract_branch_diffs(
    ctx: _RepoDiffContext,
    bot_prs: Sequence[PullRequest],
    *,
    max_lines_per_branch: int,
    remaining_budget: int,
) -> tuple[list[BranchDiffPreview], int]:
    """Extract committed agent diffs across all local branches (and detached HEAD)."""
    branch_tips = await _list_branch_tips(ctx)
    if not branch_tips:
        return [], remaining_budget

    reflog_origins, external_tips = await _collect_external_tips(ctx, branch_tips, bot_prs)

    grouped: dict[str, list[str]] = {}
    for name, sha in branch_tips:
        grouped.setdefault(sha, []).append(name)

    sorted_groups = sorted(
        ((sha, sorted(names, key=_branch_sort_key)) for sha, names in grouped.items()),
        key=lambda item: _branch_sort_key(item[1][0]),
    )
    pr_map = {pr.number: pr for pr in bot_prs}
    previews: list[BranchDiffPreview] = []

    for tip_sha, names in sorted_groups:
        resolved = await _resolve_branch_range(ctx, tip_sha, names, reflog_origins, external_tips)
        if resolved is None:
            continue
        base_sha, commits = resolved

        log_range = tip_sha if base_sha == _EMPTY_TREE_SHA else f"{base_sha}..{tip_sha}"
        async with asyncio.TaskGroup() as tg:
            subjects_task = tg.create_task(
                _run_ctx_git(
                    ctx,
                    ["log", "--no-show-signature", "--reverse", "--first-parent", "--format=%s", log_range],
                ),
            )
            merges_task = tg.create_task(
                _run_ctx_git(ctx, ["rev-list", "--first-parent", "--merges", log_range]),
            )
        subjects_res = subjects_task.result()
        merges_res = merges_task.result()
        commit_subjects = (
            [s for s in subjects_res.stdout.splitlines() if s.strip()] if subjects_res.returncode == 0 else []
        )
        merge_shas = (
            {line.strip() for line in merges_res.stdout.splitlines() if line.strip()}
            if merges_res.returncode == 0
            else set()
        )

        if not merge_shas:
            stat, raw_patch, omitted_lockfiles, overflowed = await _extract_diff_triplet(ctx, (base_sha, tip_sha))
        else:
            stat, raw_patch, omitted_lockfiles, overflowed = await _extract_merge_series_diff(
                ctx,
                base_sha,
                commits,
                merge_shas,
            )

        if not stat.strip() and not raw_patch.strip() and not overflowed:
            continue

        branch_limit = min(max_lines_per_branch, remaining_budget)
        patch, total_lines, truncated = _truncate_patch(raw_patch, branch_limit, force_truncated=overflowed)
        if patch:
            remaining_budget = max(0, remaining_budget - len(patch.splitlines()))

        matched_pr = _match_pr(names, pr_map)
        previews.append(
            BranchDiffPreview(
                branch=names[0],
                extra_branches=names[1:],
                pr_number=matched_pr.number if matched_pr else None,
                pr_title=matched_pr.title if matched_pr else "",
                commit_subjects=commit_subjects,
                stat=stat,
                patch=patch,
                omitted_lockfiles=omitted_lockfiles,
                total_patch_lines=total_lines,
                truncated=truncated,
                has_merge_commits=bool(merge_shas),
            ),
        )

    return previews, remaining_budget


async def _extract_uncommitted_diff(
    ctx: _RepoDiffContext,
    *,
    max_lines: int,
    remaining_budget: int,
) -> UncommittedDiffPreview | None:
    """Extract staged/unstaged edits and untracked filenames from the working tree."""
    head_res = await _run_ctx_git(ctx, ["rev-parse", "--verify", "HEAD"], log_failures=False)
    diff_target = "HEAD" if head_res.returncode == 0 else _EMPTY_TREE_SHA
    async with asyncio.TaskGroup() as tg:
        triplet_task = tg.create_task(_extract_diff_triplet(ctx, (diff_target,)))
        untracked_task = tg.create_task(
            _run_ctx_git(ctx, ["ls-files", "--others", "--exclude-standard", "-z"]),
        )
    stat, raw_patch, omitted_lockfiles, overflowed = triplet_task.result()
    untracked_res = untracked_task.result()
    untracked_files = (
        sorted(
            path
            for path in _split_nul_paths(untracked_res.stdout)
            if not any(part in _IGNORED_UNTRACKED_DIRS for part in PurePosixPath(path).parts)
        )
        if untracked_res.returncode == 0
        else []
    )

    if not stat.strip() and not raw_patch.strip() and not untracked_files and not overflowed:
        return None

    limit = min(max_lines, remaining_budget)
    patch, total_lines, truncated = _truncate_patch(raw_patch, limit, force_truncated=overflowed)
    return UncommittedDiffPreview(
        stat=stat,
        patch=patch,
        omitted_lockfiles=omitted_lockfiles,
        untracked_files=untracked_files,
        total_patch_lines=total_lines,
        truncated=truncated,
    )


def _redact_section_fields(section: DiffSection, secrets: Sequence[str]) -> dict[str, object]:
    """Return redacted updates for the shared ``DiffSection`` fields."""
    return {
        "stat": _redact(section.stat, secrets),
        "patch": _redact(section.patch, secrets),
        "omitted_lockfiles": [_redact(p, secrets) for p in section.omitted_lockfiles],
    }


def _redact_preview(preview: WorkspaceDiffPreview, secrets: Sequence[str]) -> WorkspaceDiffPreview:
    """Apply secret redaction across every text field of a ``WorkspaceDiffPreview``."""
    non_empty = sorted({s for s in secrets if s}, key=len, reverse=True)
    if not non_empty:
        return preview
    branches = [
        branch.model_copy(
            update={
                "branch": _redact(branch.branch, non_empty),
                "extra_branches": [_redact(name, non_empty) for name in branch.extra_branches],
                "pr_title": _redact(branch.pr_title, non_empty),
                "commit_subjects": [_redact(s, non_empty) for s in branch.commit_subjects],
                **_redact_section_fields(branch, non_empty),
            },
        )
        for branch in preview.branches
    ]
    uncommitted = None
    if preview.uncommitted is not None:
        u = preview.uncommitted
        uncommitted = u.model_copy(
            update={
                **_redact_section_fields(u, non_empty),
                "untracked_files": [_redact(p, non_empty) for p in u.untracked_files],
            },
        )
    return preview.model_copy(update={"branches": branches, "uncommitted": uncommitted})


async def extract_workspace_diff_preview(
    workspace_tmp: str,
    repo: str,
    bot_prs: Sequence[PullRequest] = (),
    *,
    stat_width: int = 74,
    max_lines_per_branch: int = DEFAULT_MAX_DIFF_LINES_PER_BRANCH,
    max_lines_total: int = DEFAULT_MAX_DIFF_LINES_TOTAL,
    redact_secrets: Sequence[str] = (),
    use_sandbox: bool = True,
) -> WorkspaceDiffPreview | None:
    """Extract committed and uncommitted local changes from a dry-run workspace."""
    repo_name = repo.split("/", 1)[-1]
    repo_dirs = _discover_repo_dirs(workspace_tmp, repo_name)
    if not repo_dirs:
        return None

    srt_config_path: str | None = None
    try:
        if use_sandbox:
            if not await asyncio.to_thread(is_srt_available):
                logger.warning("Skipping dry-run diff preview for %s: srt sandbox is unavailable", repo)
                return None
            srt_json = _build_readonly_srt_settings(workspace_tmp)
            with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as temp_f:
                srt_config_path = temp_f.name
                temp_f.write(srt_json)

        remaining_budget = max_lines_total
        all_branches: list[BranchDiffPreview] = []
        uncommitted: UncommittedDiffPreview | None = None

        for repo_dir in repo_dirs:
            config_overrides = await _clear_dangerous_config(repo_dir, srt_config_path=srt_config_path)
            if config_overrides is None:
                continue

            ctx = _RepoDiffContext(
                repo_dir=repo_dir,
                srt_config_path=srt_config_path,
                config_overrides=config_overrides,
                stat_width=stat_width,
                semaphore=asyncio.Semaphore(_MAX_CONCURRENT_GIT_CALLS),
            )
            branches, remaining_budget = await _extract_branch_diffs(
                ctx,
                bot_prs,
                max_lines_per_branch=max_lines_per_branch,
                remaining_budget=remaining_budget,
            )
            all_branches.extend(branches)

            if uncommitted is None:
                dirty = await _extract_uncommitted_diff(
                    ctx,
                    max_lines=max_lines_per_branch,
                    remaining_budget=remaining_budget,
                )
                if dirty is not None:
                    if dirty.patch:
                        remaining_budget = max(0, remaining_budget - len(dirty.patch.splitlines()))
                    uncommitted = dirty
    finally:
        if srt_config_path:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(Path(srt_config_path).unlink, missing_ok=True)

    preview = WorkspaceDiffPreview(repo=repo, branches=all_branches, uncommitted=uncommitted)
    if preview.is_empty:
        return None
    return _redact_preview(preview, redact_secrets)

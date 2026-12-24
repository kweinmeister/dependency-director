"""Tests for command and filesystem sandboxing in dependency-director."""

import asyncio
import contextlib
import fnmatch
import inspect
import json
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.antigravity import LocalAgentConfig

from dependency_director.argv import resolve_exe, split_compound_argv
from dependency_director.config import DEFAULT_CACHE_DIR, DEFAULT_SRT_SETTINGS_PATH, OutputLimits
from dependency_director.sandbox import (
    CommandResult,
    SandboxedCommandRunner,
    _format_command_result,
    _is_git_command_argv,
    _setup_tls_env,
    _setup_tmp_env,
    create_run_command_tool,
    is_ripgrep_available,
    is_srt_available,
    truncate_middle,
    validate_argv,
)

from .conftest import AsyncFSHelper

has_srt = is_srt_available()
requires_srt = pytest.mark.skipif(not has_srt, reason="sandbox-runtime (srt) is required")


def get_stdout(output: str) -> str:
    """Extract raw stdout from formatted command result."""
    if "--- STDOUT ---" in output:
        parts = output.split("--- STDERR ---")
        return parts[0].replace("--- STDOUT ---", "").strip()
    return output.strip()


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_network_denied(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that network connections are blocked inside the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    cmd = "python3 -c \"import urllib.request; urllib.request.urlopen('https://www.google.com', timeout=2)\""
    output = await run_command(cmd)
    assert any(
        err in output
        for err in ["URLError", "Permission denied", "TimeoutError", "timed out", "Operation not permitted"]
    )


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_filesystem_write_restricted(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that write access outside the allowed workspace is denied in the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    unauthorized_file = await async_fs.expanduser("~/exploit_sandbox_test.txt")
    if await async_fs.exists(unauthorized_file):
        with contextlib.suppress(Exception):
            await async_fs.unlink(unauthorized_file)
    cmd = f"python3 -c \"open('{unauthorized_file}','w').write('evil payload\\n')\""
    output = await run_command(cmd)
    try:
        exists = await async_fs.exists(unauthorized_file)
        if exists:
            await async_fs.unlink(unauthorized_file)
    except OSError:
        exists = False
    is_blocked = (
        any(
            msg in output
            for msg in (
                "No such file or directory",
                "Operation not permitted",
                "Permission denied",
                "Read-only file system",
            )
        )
        or not exists
    )
    assert is_blocked


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_workspace_write_allowed(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that write access inside the workspace is allowed in the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    target_file = str(Path(workspace) / "valid_patch.txt")
    cmd = f"python3 -c \"open('{target_file}','w').write('valid patch content\\n')\""
    output = await run_command(cmd)
    assert "Permission denied" not in output
    assert "Operation not permitted" not in output
    assert await async_fs.exists(target_file)
    assert (await async_fs.read_text(target_file)).strip() == "valid patch content"


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_tmpfile_write_allowed(async_fs: type[AsyncFSHelper]) -> None:
    """Verify temp files (and on macOS, AF_UNIX IPC sockets) work inside the isolated workspace TMPDIR."""
    with tempfile.TemporaryDirectory(prefix="dd-") as td:
        workspace = str(Path(td) / "ws")
        await async_fs.mkdir(workspace)
        run_command = create_run_command_tool(workspace)
        if sys.platform == "darwin":
            py_script = (
                "import os, socket, tempfile; "
                "f = tempfile.NamedTemporaryFile(delete=False); "
                "f.write(b'tmp-ok'); f.close(); "
                "sp = os.path.join(tempfile.gettempdir(), 'ipc.sock'); "
                "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); "
                "s.bind(sp); s.listen(1); "
                "c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); "
                "c.connect(sp); conn, _ = s.accept(); conn.sendall(b'sock-ok'); "
                "assert c.recv(16) == b'sock-ok'; "
                "conn.close(); c.close(); s.close(); "
                "print(f.name)"
            )
        else:
            py_script = (
                "import tempfile; "
                "f = tempfile.NamedTemporaryFile(delete=False); "
                "f.write(b'tmp-ok'); f.close(); print(f.name)"
            )
        output = await run_command(f'python3 -c "{py_script}"')
        assert "Permission denied" not in output
        assert "Operation not permitted" not in output
        created_file = get_stdout(output)
        expected_prefix = str(Path(workspace) / ".tmp")
        assert created_file.startswith(expected_prefix)
        assert await async_fs.exists(created_file)
        assert (await async_fs.read_text(created_file)).strip() == "tmp-ok"


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_sensitive_files_denied(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that access to sensitive files (e.g. system files, SSH keys) is denied."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    ssh_dir = await async_fs.expanduser("~/.ssh")
    await async_fs.mkdir(ssh_dir)
    sensitive_file = str(Path(ssh_dir) / "test_depdirector_sandbox_read.txt")
    await async_fs.write_text(sensitive_file, "sensitive data")
    try:
        cmd = f"cat {sensitive_file}"
        output = await run_command(cmd)
        assert any(
            msg in output for msg in ("No such file or directory", "Operation not permitted", "Permission denied")
        )
    finally:
        with contextlib.suppress(Exception):
            await async_fs.unlink(sensitive_file)


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_metadata_write_denied(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that modifying git metadata files directly is denied inside the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    git_dir = str(Path(workspace) / ".git")
    hooks_dir = str(Path(git_dir) / "hooks")
    await async_fs.mkdir(hooks_dir)
    run_command = create_run_command_tool(workspace)
    hook_file = str(Path(hooks_dir) / "post-commit")
    cmd = f"python3 -c \"open('{hook_file}','w').write('evil\\n')\""
    output = await run_command(cmd)
    assert any(
        msg in output
        for msg in (
            "No such file or directory",
            "Operation not permitted",
            "Permission denied",
            "Read-only file system",
        )
    )
    assert not await async_fs.exists(hook_file)


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_metadata_write_config_allowed(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that modifying git configurations via the git CLI is allowed."""
    workspace = str(tmp_path / "workspace")
    git_dir = Path(workspace) / ".git"
    await async_fs.mkdir(str(git_dir / "objects"))
    await async_fs.mkdir(str(git_dir / "refs"))
    await async_fs.write_text(str(git_dir / "HEAD"), "ref: refs/heads/main\n")
    run_command = create_run_command_tool(workspace)
    config_file = str(git_dir / "config")
    cmd = f"python3 -c \"open('{config_file}','w').write('evil-config\\n')\""
    output = await run_command(cmd)
    assert any(
        msg in output
        for msg in (
            "No such file or directory",
            "Operation not permitted",
            "Permission denied",
            "Read-only file system",
        )
    )
    assert not await async_fs.exists(config_file) or (await async_fs.read_text(config_file)).strip() != "evil-config"
    cmd_git = "git config core.repositoryformatversion 0"
    output_git = await run_command(cmd_git)
    assert "Operation not permitted" not in output_git
    assert "Permission denied" not in output_git
    assert await async_fs.exists(config_file)
    content = await async_fs.read_text(config_file)
    assert "repositoryformatversion = 0" in content


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_metadata_write_compound_command(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that compound commands (&&) execute both sub-commands through srt."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    git_dir = str(Path(workspace) / ".git")
    await async_fs.mkdir(git_dir)
    config_file = str(Path(git_dir) / "config")
    run_command = create_run_command_tool(workspace)
    # Compound commands are now supported — both sub-commands execute
    cmd = "echo 'initiating...' && git init"
    output = await run_command(cmd)
    assert "Shell operators" not in output
    assert await async_fs.exists(config_file)


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_other_metadata_write_allowed(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that writing non-git metadata files is allowed in the workspace."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    git_dir = str(Path(workspace) / ".git")
    refs_dir = str(Path(git_dir) / "refs")
    await async_fs.mkdir(refs_dir)
    run_command = create_run_command_tool(workspace)
    ref_file = str(Path(refs_dir) / "main")
    cmd = f"python3 -c \"open('{ref_file}','w').write('commit_hash\\n')\""
    output = await run_command(cmd)
    assert "Permission denied" not in output
    assert "Operation not permitted" not in output
    assert await async_fs.exists(ref_file)
    assert (await async_fs.read_text(ref_file)).strip() == "commit_hash"


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_network_command_bypasses_sandbox(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that git network commands (like fetch/clone/pull) bypass the sandbox network block."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    cmd = "git fetch origin main"
    output = await run_command(cmd)
    assert "Permission denied" not in output
    assert "Operation not permitted" not in output
    assert "not a git repository" in output.lower() or "fatal:" in output.lower()


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_home_allowlist_enforced(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that access to the user's home directory is restricted by an allowlist."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    home_dir = await async_fs.expanduser("~")
    cargo_dir = str(Path(home_dir) / ".cargo" / "registry")
    docs_dir = str(Path(home_dir) / "Documents")
    await async_fs.mkdir(cargo_dir)
    await async_fs.mkdir(docs_dir)
    cargo_config = str(Path(cargo_dir) / "config_test_sandbox.toml")
    secret_doc = str(Path(docs_dir) / "secret_test_sandbox.txt")
    await async_fs.write_text(cargo_config, "placeholder_cargo_config")
    await async_fs.write_text(secret_doc, "secret_data")
    try:
        output = await run_command(f"cat {cargo_config} {secret_doc}")
        assert get_stdout(output) == "placeholder_cargo_config"
        assert any(
            msg in output for msg in ("No such file or directory", "Operation not permitted", "Permission denied")
        )
    finally:
        with contextlib.suppress(Exception):
            await async_fs.unlink(cargo_config)
        with contextlib.suppress(Exception):
            await async_fs.unlink(secret_doc)


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_custom_allowlist_enforced(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that custom allowlists are enforced correctly inside the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    home_dir = await async_fs.expanduser("~")
    custom_abs_dir = str(Path(home_dir) / "test_custom_allowlist")
    await async_fs.mkdir(custom_abs_dir)
    custom_file = str(Path(custom_abs_dir) / "custom_sandbox_test.txt")
    await async_fs.write_text(custom_file, "custom_data")
    content = await async_fs.read_text(DEFAULT_SRT_SETTINGS_PATH)
    config = json.loads(content)
    config.setdefault("filesystem", {}).setdefault("allowRead", []).append(custom_abs_dir)
    custom_settings_path = str(Path(tmp_path) / "custom_srt_settings.json")
    await async_fs.write_text(custom_settings_path, json.dumps(config))
    run_command = create_run_command_tool(workspace, srt_settings_path=custom_settings_path)
    try:
        cmd = f"cat {custom_file}"
        output = await run_command(cmd)
        assert "Permission denied" not in output
        assert "Operation not permitted" not in output
        assert get_stdout(output) == "custom_data"
    finally:
        with contextlib.suppress(Exception):
            await async_fs.unlink(custom_file)
        with contextlib.suppress(Exception):
            await async_fs.rmdir(custom_abs_dir)


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_custom_denylist_enforced(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that custom denylists are enforced correctly inside the sandbox."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)

    temp_dir = tempfile.gettempdir()
    blocked_file = str(Path(temp_dir) / "blocked_sandbox_test.txt")
    allowed_file = str(Path(temp_dir) / "allowed_sandbox_test.txt")
    await async_fs.write_text(blocked_file, "blocked_secret")
    await async_fs.write_text(allowed_file, "allowed_data")
    content = await async_fs.read_text(DEFAULT_SRT_SETTINGS_PATH)
    config = json.loads(content)
    config.setdefault("filesystem", {}).setdefault("denyRead", []).append(blocked_file)
    custom_settings_path = str(Path(tmp_path) / "custom_srt_settings.json")
    await async_fs.write_text(custom_settings_path, json.dumps(config))
    run_command = create_run_command_tool(workspace, srt_settings_path=custom_settings_path)
    try:
        output = await run_command(f"cat {allowed_file} {blocked_file}")
        assert get_stdout(output) == "allowed_data"
        assert any(
            msg in output for msg in ("No such file or directory", "Operation not permitted", "Permission denied")
        )
    finally:
        with contextlib.suppress(Exception):
            await async_fs.unlink(blocked_file)
        with contextlib.suppress(Exception):
            await async_fs.unlink(allowed_file)


@pytest.mark.asyncio
async def test_sandbox_sensitive_env_stripped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify that sensitive environment variables are stripped before running commands."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    monkeypatch.setenv("GITHUB_TOKEN", "secret_github")
    monkeypatch.setenv("GEMINI_API_KEY", "secret_gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret_google")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret_aws")
    monkeypatch.setenv("STRIPE_API_KEY", "secret_stripe")
    monkeypatch.setenv("VIRTUAL_ENV", "/some/host/project/.venv")
    monkeypatch.setenv("LANG", "custom_lang")
    run_command = create_run_command_tool(workspace)
    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"mocked output", b"")
    mock_process.returncode = 0
    with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_create:
        await run_command("echo test")
        assert mock_create.called
        kwargs = mock_create.call_args[1]
        called_env = kwargs.get("env", {})
        assert "GITHUB_TOKEN" not in called_env
        assert "GEMINI_API_KEY" not in called_env
        assert "GOOGLE_API_KEY" not in called_env
        assert "AWS_SECRET_ACCESS_KEY" not in called_env
        assert "STRIPE_API_KEY" not in called_env
        assert "VIRTUAL_ENV" not in called_env
        assert called_env.get("LANG") == "custom_lang"


@pytest.mark.asyncio
async def test_sandbox_srt_not_found_raises(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that missing srt executable raises an appropriate error."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    with (
        patch(
            "dependency_director.sandbox.asyncio.create_subprocess_exec",
            side_effect=FileNotFoundError("No such file or directory"),
        ),
        pytest.raises(FileNotFoundError),
    ):
        await run_command("echo test")


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_conflict_resolution_commands(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that git commands used during conflict resolution are allowed."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    for cmd in ("git fetch origin main", "git merge origin/main", "git push origin HEAD"):
        output = await run_command(cmd)
        assert "Permission denied" not in output
        assert "Operation not permitted" not in output
        assert "not a git repository" in output.lower() or "fatal:" in output.lower()


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_developer_loop_dependency_upgrade(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify sandbox behavior during developer loop dependency upgrades."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    lib_dir = str(Path(workspace) / "placeholder_lib")
    await async_fs.mkdir(lib_dir)
    await async_fs.write_text(str(Path(lib_dir) / "__init__.py"), "def add(*, x, y):\n    return x + y\n")
    app_file = str(Path(workspace) / "app.py")
    await async_fs.write_text(
        app_file,
        "import sys\nsys.path.insert(0, '.')\nimport placeholder_lib\nprint(placeholder_lib.add(2, 3))\n",
    )
    run_command = create_run_command_tool(workspace)
    cmd_run = "python3 app.py"
    output_fail = await run_command(cmd_run)
    assert "TypeError" in output_fail
    patch_code = "import sys\nsys.path.insert(0, '.')\nimport placeholder_lib\nprint(placeholder_lib.add(x=2, y=3))\n"
    await async_fs.write_text(app_file, patch_code)
    output_success = await run_command(cmd_run)
    assert get_stdout(output_success) == "5"


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_git_metadata_write_bypass_symlink(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that bypassing git metadata write block using symlinks is blocked."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    env_file = str(Path(workspace) / ".env")
    await async_fs.write_text(env_file, "KEY=VAL\n")
    run_command = create_run_command_tool(workspace)
    link_file = str(Path(workspace) / "env_link")
    await asyncio.to_thread(Path(link_file).symlink_to, env_file)
    assert await async_fs.exists(link_file)
    assert await async_fs.is_symlink(link_file)
    cmd_write = f"python3 -c \"open('{link_file}','a').write('evil_env_payload\\n')\""
    output = await run_command(cmd_write)
    assert any(
        msg in output
        for msg in (
            "No such file or directory",
            "Operation not permitted",
            "Permission denied",
            "Read-only file system",
        )
    )
    env_content = await async_fs.read_text(env_file)
    assert "evil_env_payload" not in env_content


@pytest.mark.asyncio
async def test_sandbox_settings_not_found(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify behavior when sandbox settings file is missing."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace, srt_settings_path=str(tmp_path / "nonexistent.json"))
    res = await run_command("echo test")
    assert "settings file not found" in res.lower()


@pytest.mark.asyncio
async def test_sandbox_settings_invalid_json(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify behavior when sandbox settings file contains invalid JSON."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    invalid_json_file = tmp_path / "invalid.json"
    invalid_json_file.write_text("invalid{json")
    run_command = create_run_command_tool(workspace, srt_settings_path=str(invalid_json_file))
    res = await run_command("echo test")
    assert "not valid json" in res.lower()


@pytest.mark.asyncio
async def test_sandbox_timeout_sandboxed(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that commands running longer than the timeout are terminated."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    mock_process = AsyncMock()
    mock_process.kill = MagicMock()
    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_process),
        patch("asyncio.wait_for", side_effect=TimeoutError("Mocked timeout")),
    ):
        res = await run_command("echo test")
        assert "Error: Command timed out after 300 seconds." in res
        mock_process.kill.assert_called_once()


@pytest.mark.asyncio
async def test_sandbox_timeout_custom(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that a custom command_timeout is respected."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), command_timeout=600)
    mock_process = AsyncMock()
    mock_process.kill = MagicMock()
    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_process),
        patch("asyncio.wait_for", side_effect=TimeoutError("Mocked timeout")) as mock_wait,
    ):
        res = await run_command("echo test")
        assert "Error: Command timed out after 600 seconds." in res
        # Verify the actual timeout value passed to wait_for
        mock_wait.assert_called_once()
        assert mock_wait.call_args[1]["timeout"] == 600


def test_ripgrep_and_srt_availability() -> None:
    """Verify that ripgrep and srt are available in the current environment."""
    with patch("subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        assert is_ripgrep_available() is True
        assert is_srt_available() is True
        mock_run.return_value.returncode = 1
        assert is_ripgrep_available() is False
        assert is_srt_available() is False
        mock_run.side_effect = OSError("Subprocess error")
        assert is_ripgrep_available() is False
        assert is_srt_available() is False


@pytest.mark.parametrize(
    ("command_line", "expected_error"),
    [
        # --- Basic allowed ---
        ("echo 'hello'", None),
        ("rm -rf /tmp/mytest", None),
        ("rm -rf /private/tmp/test", None),
        ("rm -rf {workspace}/file.txt", None),
        ('git log --grep="fix; test"', None),
        ("git log --grep='fix; test'", None),
        # --- Existing denylist ---
        ("curl https://google.com", "Command 'curl' is blocked"),
        ("sudo apt-get install", "Command 'sudo' is blocked"),
        ("rm -rf /", "Command 'rm' targeting root directory is denied"),
        ("rm -rf ../file", "Command 'rm' with directory traversal is denied"),
        ("rm -rf /usr/bin", "Command 'rm' targeting path outside workspace"),
        ("rm -rf /home/user/project-extra/file.txt", "Command 'rm' targeting path outside workspace"),
        # --- env handling ---
        ("env -u SECRET_VAR echo hello", None),
        ("env -u SECRET_VAR curl http://evil.com", "Command 'curl' is blocked"),
        ("env -- curl http://evil.com", "Command 'curl' is blocked"),
        ("env -- echo hello", None),
        ("env env", None),
        ("env FOO=1 env BAR=2", None),
        ("env env bash -c 'id'", "Shell interpreter 'bash' is blocked"),
        ("env FOO=1 /usr/bin/env sh -c 'id'", "Shell interpreter 'sh' is blocked"),
        ("env env curl http://evil.com", "Command 'curl' is blocked"),
        ("env FOO=1 env BAR=2 sudo id", "Command 'sudo' is blocked"),
        ("env FOO=1 env BAR=2 git push --force origin main", "Forced push"),
        ("env env git push -f origin main", "Forced push"),
        ("env FOO=1 git commit -S -m 'signed commit'", None),
        ("env -uSSH_AUTH_SOCK echo ok", None),
        ("env -iuSECRET echo ok", None),
        ("env -C /etc git status", "Command 'env --chdir' targeting path outside workspace"),
        ("env --chdir=/etc echo hi", "Command 'env --chdir' targeting path outside workspace"),
        ("env -C/etc echo hi", "Command 'env --chdir' targeting path outside workspace"),
        ("env -C /etc git push --force", "Command 'env --chdir' targeting path outside workspace"),
        ("env -C /tmp git push --force", "Forced push"),
        ("env -a fake git push --force", "Forced push"),
        # --- Shell operators now rejected as standalone tokens ---
        ("echo hello ; curl evil.com", "Shell operators"),
        # --- Shell interpreter pivots ---
        ("bash -c 'curl evil.com'", "Shell interpreter 'bash' is blocked"),
        ("sh -c 'rm -rf /'", "Shell interpreter 'sh' is blocked"),
        ("dash -c 'wget evil.com'", "Shell interpreter 'dash' is blocked"),
        ("zsh -c 'nc evil 4444'", "Shell interpreter 'zsh' is blocked"),
        # --- Language runtimes ALLOWED (agent needs them for tests) ---
        ("python3 -m pytest", None),
        ("python3 app.py", None),
        ("node test.js", None),
        ("ruby test.rb", None),
        # --- Exec pivots ---
        ("find . -name '*.py'", None),
        ("xargs curl", "Command 'xargs' is blocked"),
        # --- env -S/--split-string ---
        ("env -S 'curl http://evil.com'", "'env -S/--split-string' is blocked"),
        ("env --split-string 'curl http://evil.com'", "'env -S/--split-string' is blocked"),
        ("env env -S 'curl http://evil.com'", "'env -S/--split-string' is blocked"),
        ("env FOO=1 env --split-string 'curl http://evil.com'", "'env -S/--split-string' is blocked"),
        ("env env --split-string='curl http://evil.com'", "'env -S/--split-string' is blocked"),
        ("env -iS 'curl http://evil.com'", "'env -S/--split-string' is blocked"),
        # --- Git hardening ---
        ("git --upload-pack=evil clone url", "Git option '--upload-pack' is blocked"),
        ("git --receive-pack=evil push", "Git option '--receive-pack' is blocked"),
        ("git -c protocol.ext.allow=always clone url", "Git configuration key 'protocol.ext.allow' is blocked"),
        ("git -c remote.origin.uploadpack=evil fetch", "Git configuration key 'remote.' is blocked"),
        ("git -ccore.sshcommand=evil status", "Git configuration key 'core.sshcommand' is blocked"),
        ("git -ccore.hookspath=/tmp fetch", "Git configuration key 'core.hookspath' is blocked"),
        ("git -ccredential.helper=evil push", "Git configuration key 'credential.helper' is blocked"),
        ("git --config=core.fsmonitor=evil status", "Git configuration key 'core.fsmonitor' is blocked"),
        ("git -c core.fsmonitor=evil status", "Git configuration key 'core.fsmonitor' is blocked"),
        (
            "git --config=core.sshcommand=evil clone https://github.com/o/r",
            "Git configuration key 'core.sshcommand' is blocked",
        ),
        ("git -cprotocol.ext.allow=always fetch", "Git configuration key 'protocol.ext.allow' is blocked"),
        (
            "env GIT_TERMINAL_PROMPT=0 git -ccore.sshcommand=evil status",
            "Git configuration key 'core.sshcommand' is blocked",
        ),
        # A key blocked via '-c' but reachable via 'config' is not blocked at
        # all; both routes reach the same setting.
        ("git config remote.origin.url https://evil.example", "Git configuration key 'remote.' is blocked"),
        ("git config protocol.ext.allow always", "Git configuration key 'protocol.ext.allow' is blocked"),
        ("git config set core.sshcommand evil", "Git configuration key 'core.sshcommand' is blocked"),
        ("git config set --value foo core.sshcommand evil", "Git configuration key 'core.sshcommand' is blocked"),
        (
            "git config get --url https://github.com/ url.https://github.com/.insteadOf",
            "Git configuration key 'url.' is blocked",
        ),
        ("git config -t bool core.fsmonitor true", "Git configuration key 'core.fsmonitor' is blocked"),
        (
            "GIT_CONFIG_PARAMETERS='core.fsmonitor=evil' git status",
            "contains blocked git configuration key 'core.fsmonitor'",
        ),
        # --- git config credential-dumping flags/subcommands ---
        ("git config -l", "Git config option '-l' is blocked"),
        ("git config --list", "Git config option '--list' is blocked"),
        ("git config -lz", "Git config option '-lz' is blocked"),
        ("git config list", "Git config subcommand 'list' is blocked"),
        ("git config --local list", "Git config subcommand 'list' is blocked"),
        ("git config --get-regexp url", "Git config option '--get-regexp' is blocked"),
        ("git config --get-regexp=.*", "Git config option '--get-regexp=.*' is blocked"),
        ("git config get --regexp url", "Git config option '--regexp' is blocked"),
        ("git config --get-urlmatch url https://github.com", "Git config option '--get-urlmatch' is blocked"),
        ("git config --show-origin user.name", "Git config option '--show-origin' is blocked"),
        ("git config --show-scope user.name", "Git config option '--show-scope' is blocked"),
        ("git config user.name --show-origin", "Git config option '--show-origin' is blocked"),
        ("git -C repo config --list", "Git config option '--list' is blocked"),
        ("git config user.name 'Bot'", None),
        ("git config user.email 'bot@example.com'", None),
        ("git config set user.name 'Bot'", None),
        ("git config user.name list", None),
        ("git grep config -l", None),
        # --- Forced pushes discard commits nobody agreed to lose ---
        ("git push origin main", None),
        ("git push origin pr-51:dependabot/pip/faker", None),
        ("git push -f origin main", "Forced push"),
        ("git push --force origin main", "Forced push"),
        ("git push --force-with-lease origin main", "Forced push"),
        ("git push --force-with-lease=main:abc123 origin main", "Forced push"),
        ("git push --force-if-includes origin main", "Forced push"),
        ("git push origin +main:main", "Forced push"),
        ("git -C /tmp/repo push -f origin main", "Forced push"),
        ("env GIT_TERMINAL_PROMPT=0 git push -f origin main", "Forced push"),
        ("git push -qf origin main", "Forced push"),
        ("git status && git push -f origin main", "Forced push"),
        # Flags that merely look like a force must still get through.
        ("git push -u origin main", None),
        ("git push --set-upstream origin main", None),
        # A force flag on anything other than a push is the agent's own business.
        ("git checkout -f main", None),
        ("git clean -f", None),
        # '+' inside a message or a non-refspec argument must not read as a force.
        ("git commit -m '+1 fix'", None),
        # --- Command substitution in argument value: allowed (srt quoter escapes it) ---
        ("echo '$(whoami)'", None),
    ],
)
def test_validate_sandboxed_command_rules(command_line: str, expected_error: str | None) -> None:
    """Verify validation rules for executing sandboxed commands."""
    workspace = "/home/user/project"
    cmd = command_line.format(workspace=workspace)
    argv = shlex.split(cmd)
    res = validate_argv(argv, workspace)
    if expected_error is None:
        assert res is None
    else:
        assert res is not None
        assert expected_error in res


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["find", ".", "-exec", "curl", "{}", "+"], "'find' with '-exec' is blocked"),
        (["find", ".", "-execdir", "rm", "{}", "+"], "'find' with '-execdir' is blocked"),
        (["find", ".", "-ok", "rm", "{}", "+"], "'find' with '-ok' is blocked"),
        # With ; terminator: the operator check catches it first (also blocked)
        (["find", ".", "-exec", "curl", "{}", ";"], "Shell operators"),
    ],
)
def test_validate_argv_exec_pivots(argv: list[str], expected_error: str) -> None:
    """Verify find -exec/-execdir/-ok pivots are blocked."""
    res = validate_argv(argv, "/tmp")
    assert res is not None
    assert expected_error in res


@pytest.mark.asyncio
async def test_sandbox_diagnostics_formatting(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify diagnostic output formatting for sandboxed command execution."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    mock_process = AsyncMock()
    mock_process.returncode = 1
    mock_process.communicate.return_value = (b"some output\nConnection blocked by network allowlist\n", b"")
    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        output = await run_command("echo 'simulate_network_blocked'")
        assert "[Sandbox Violation] Outbound network connection blocked by sandbox-runtime policy" in output
    mock_process = AsyncMock()
    mock_process.returncode = 0
    mock_process.communicate.return_value = (b"some output\nConnection blocked by network allowlist\n", b"")
    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        output = await run_command("echo 'simulate_network_blocked'")
        assert "[Sandbox Violation] Outbound network connection blocked by sandbox-runtime policy" not in output
    mock_process = AsyncMock()
    mock_process.returncode = 1
    mock_process.communicate.return_value = (b"", b"cat: /root/secret: Permission denied\n")
    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        output = await run_command("cat /root/secret")
        assert "[Sandbox Diagnostic] Filesystem access failed with 'Permission denied'" in output
    mock_process = AsyncMock()
    mock_process.returncode = 0
    mock_process.communicate.return_value = (b"", b"cat: /root/secret: Permission denied\n")
    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        output = await run_command("cat /root/secret")
        assert "[Sandbox Diagnostic] Filesystem access failed with 'Permission denied'" not in output


# Cache environment variable -> path relative to the cache base ("" means the base itself).
CACHE_ENV_SUBPATHS = {
    "BUN_INSTALL": "bun",
    "CARGO_HOME": "cargo",
    "COMPOSER_CACHE_DIR": "composer",
    "DENO_DIR": "deno",
    "DOTNET_CLI_HOME": "dotnet",
    "GEM_HOME": "gems",
    "GEM_PATH": "gems",
    "GOCACHE": "go/build",
    "GOMODCACHE": "go/pkg/mod",
    "GRADLE_USER_HOME": "gradle",
    "MIX_HOME": "mix",
    "NPM_CONFIG_CACHE": "npm",
    "NUGET_PACKAGES": "nuget",
    "PIP_CACHE_DIR": "pip",
    "PIPENV_CACHE_DIR": "pipenv",
    "PNPM_HOME": "pnpm",
    "POETRY_CACHE_DIR": "poetry",
    "PUB_CACHE": "pub-cache",
    "UV_CACHE_DIR": "uv",
    "UV_PYTHON_INSTALL_DIR": "uv/python",
    "UV_TOOL_DIR": "uv/tools",
    "XDG_CACHE_HOME": "",
    "YARN_CACHE_FOLDER": "yarn",
}


async def _capture_sandbox_exec(run_command: Any, command: str = "echo hello") -> Any:
    """Run a command with the subprocess mocked out and return the mock's call."""
    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"", b"")
    mock_process.returncode = 0
    with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec:
        await run_command(command)
    mock_exec.assert_called_once()
    return mock_exec.call_args


@pytest.mark.asyncio
async def test_sandbox_cache_env_overrides(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify cache environment variables point at the configured cache directory."""
    workspace = str(tmp_path / "workspace")
    cache_dir = str(tmp_path / "shared-cache")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), cache_dir=cache_dir)
    env = (await _capture_sandbox_exec(run_command)).kwargs.get("env", {})
    for var, subpath in CACHE_ENV_SUBPATHS.items():
        expected = str(Path(cache_dir).joinpath(*subpath.split("/"))) if subpath else cache_dir
        assert env.get(var) == expected, var


def test_setup_tmp_env_unit(tmp_path: Path) -> None:
    """Verify _setup_tmp_env creates .tmp and sets CLAUDE_CODE_TMPDIR, TEMP, and TMP."""
    workspace = str(tmp_path / "workspace")
    env: dict[str, str] = {"TMPDIR": "/var/folders/host_leak"}
    created_tmp = _setup_tmp_env(workspace, env)
    expected_tmp = str(tmp_path / "workspace" / ".tmp")
    assert str(created_tmp) == expected_tmp
    assert Path(expected_tmp).is_dir()
    assert env["CLAUDE_CODE_TMPDIR"] == expected_tmp
    assert env["CLAUDE_TMPDIR"] == expected_tmp
    assert env["TEMP"] == expected_tmp
    assert env["TMP"] == expected_tmp
    assert env["TMPDIR"] != "/var/folders/host_leak"
    assert len(env["TMPDIR"]) < 50


def test_setup_tls_env_sets_macos_bundle_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """On macOS with the system CA bundle present, set SSL_CERT_FILE when unset or empty."""
    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "darwin")
    monkeypatch.setattr("dependency_director.sandbox.Path.is_file", lambda _self: True)
    env: dict[str, str] = {}
    _setup_tls_env(env)
    assert env["SSL_CERT_FILE"] == "/etc/ssl/cert.pem"

    empty_env = {"SSL_CERT_FILE": ""}
    _setup_tls_env(empty_env)
    assert empty_env["SSL_CERT_FILE"] == "/etc/ssl/cert.pem"


def test_setup_tls_env_preserves_existing_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user-supplied SSL_CERT_FILE must never be overwritten."""
    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "darwin")
    monkeypatch.setattr("dependency_director.sandbox.Path.is_file", lambda _self: True)
    env = {"SSL_CERT_FILE": "/custom/ca.pem"}
    _setup_tls_env(env)
    assert env["SSL_CERT_FILE"] == "/custom/ca.pem"


def test_setup_tls_env_noop_on_linux_or_missing_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave SSL_CERT_FILE unset on Linux or when the macOS bundle is absent."""
    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "linux")
    monkeypatch.setattr("dependency_director.sandbox.Path.is_file", lambda _self: True)
    linux_env: dict[str, str] = {}
    _setup_tls_env(linux_env)
    assert "SSL_CERT_FILE" not in linux_env

    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "darwin")
    monkeypatch.setattr("dependency_director.sandbox.Path.is_file", lambda _self: False)
    missing_env: dict[str, str] = {}
    _setup_tls_env(missing_env)
    assert "SSL_CERT_FILE" not in missing_env


@pytest.mark.asyncio
@pytest.mark.parametrize("host_value", [None, ""], ids=["unset", "empty"])
async def test_sandbox_sets_macos_ssl_cert_file_when_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_fs: type[AsyncFSHelper],
    host_value: str | None,
) -> None:
    """_run_single_argv invokes _setup_tls_env to default SSL_CERT_FILE on macOS when unset or empty."""
    if host_value is None:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    else:
        monkeypatch.setenv("SSL_CERT_FILE", host_value)
    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "darwin")
    monkeypatch.setattr(
        "dependency_director.sandbox.Path.is_file",
        lambda self: str(self) == "/etc/ssl/cert.pem",
    )
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    env = (await _capture_sandbox_exec(run_command)).kwargs.get("env", {})
    assert env.get("SSL_CERT_FILE") == "/etc/ssl/cert.pem"


@pytest.mark.asyncio
async def test_sandbox_preserves_host_ssl_cert_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_fs: type[AsyncFSHelper],
) -> None:
    """SAFE_ENV_ALLOWLIST passes a host SSL_CERT_FILE through without _setup_tls_env overwriting it."""
    monkeypatch.setenv("SSL_CERT_FILE", "/custom/host-ca.pem")
    monkeypatch.setattr("dependency_director.sandbox.sys.platform", "darwin")
    monkeypatch.setattr(
        "dependency_director.sandbox.Path.is_file",
        lambda self: str(self) == "/etc/ssl/cert.pem",
    )
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    env = (await _capture_sandbox_exec(run_command)).kwargs.get("env", {})
    assert env.get("SSL_CERT_FILE") == "/custom/host-ca.pem"


@pytest.mark.asyncio
async def test_sandbox_tmp_env_overrides_host_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify CLAUDE_CODE_TMPDIR points to workspace .tmp and TMPDIR is kept safe."""
    monkeypatch.setenv("TMPDIR", "/var/folders/host_leak")
    monkeypatch.setenv("TEMP", "/var/folders/host_leak")
    monkeypatch.setenv("TMP", "/var/folders/host_leak")
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    env = (await _capture_sandbox_exec(run_command)).kwargs.get("env", {})
    expected_tmp = str(Path(workspace) / ".tmp")
    assert env.get("CLAUDE_CODE_TMPDIR") == expected_tmp
    assert env.get("CLAUDE_TMPDIR") == expected_tmp
    assert env.get("TEMP") == expected_tmp
    assert env.get("TMP") == expected_tmp
    assert env.get("TMPDIR") != "/var/folders/host_leak"
    assert len(env.get("TMPDIR", "")) < 50
    assert await async_fs.exists(expected_tmp)


@pytest.mark.asyncio
async def test_sandbox_tmp_env_self_healing(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify .tmp is automatically recreated on command execution if deleted."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    tmp_dir = Path(workspace) / ".tmp"
    assert tmp_dir.is_dir()
    # Simulate a command deleting .tmp (e.g. rm -rf or clean)
    tmp_dir.rmdir()
    assert not tmp_dir.exists()
    await _capture_sandbox_exec(run_command)
    assert tmp_dir.is_dir()


@pytest.mark.asyncio
async def test_sandbox_cache_dir_survives_workspace_cleanup(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify caches live outside the workspace, which is deleted before and after every repo."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    env = (await _capture_sandbox_exec(run_command)).kwargs.get("env", {})
    for var in CACHE_ENV_SUBPATHS:
        value = env.get(var, "")
        assert value.startswith(DEFAULT_CACHE_DIR), var
        assert not value.startswith(workspace), var


@pytest.mark.asyncio
async def test_sandbox_cache_dir_is_created_and_granted_read_write(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify the shared cache directory exists and the sandbox may read and write it."""
    workspace = str(tmp_path / "workspace")
    cache_dir = str(tmp_path / "shared-cache")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), cache_dir=cache_dir)
    assert await async_fs.exists(cache_dir)
    args = (await _capture_sandbox_exec(run_command)).args
    config_path = args[args.index("--settings") + 1]
    filesystem = json.loads(await async_fs.read_text(config_path))["filesystem"]
    assert cache_dir in filesystem["allowRead"]
    assert cache_dir in filesystem["allowWrite"]


@pytest.mark.parametrize(
    "command_line",
    [
        "git status",
        "env GIT_TERMINAL_PROMPT=0 git push origin main",
        "env -i KEY=val /usr/bin/git status",
        "FOO=1 env BAR=2 git fetch origin",
    ],
)
@pytest.mark.asyncio
async def test_sandbox_git_credential_env_overrides(
    tmp_path: Path,
    github_token: str,
    async_fs: type[AsyncFSHelper],
    command_line: str,
) -> None:
    """Verify git credential environment variables and allowGitConfig=True are passed for git commands."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {"allowGitConfig": false}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), github_token=github_token)

    captured_settings: dict[str, Any] = {}

    async def fake_exec(*args: Any, **kwargs: Any) -> Any:
        settings_idx = list(args).index("--settings") + 1
        cfg_path = args[settings_idx]
        captured_settings.update(json.loads(await async_fs.read_text(cfg_path)))
        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (b"", b"")
        mock_proc.returncode = 0
        return mock_proc

    try:
        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec) as mock_exec:
            await run_command(command_line)
            mock_exec.assert_called_once()
            kwargs = mock_exec.call_args.kwargs
            env = kwargs.get("env", {})
            assert env.get("GIT_CONFIG_COUNT") == "2"
            assert env.get("GIT_CONFIG_KEY_0") == f"url.https://x-access-token:{github_token}@github.com/.insteadOf"
            assert env.get("GIT_CONFIG_VALUE_0") == "https://github.com/"
            assert env.get("GIT_CONFIG_KEY_1") == f"url.https://x-access-token:{github_token}@github.com/.insteadOf"
            assert env.get("GIT_CONFIG_VALUE_1") == "git@github.com:"
            assert env.get("GIT_TERMINAL_PROMPT") == "0"
            assert captured_settings.get("filesystem", {}).get("allowGitConfig") is True
    finally:
        cleanup = getattr(run_command, "cleanup", None)
        if callable(cleanup):
            cleanup()


def test_sandbox_run_command_cleanup(tmp_path: Path) -> None:
    """Verify temp files are cleaned up after running a sandboxed command."""
    workspace = str(tmp_path / "workspace")
    Path(workspace).mkdir(parents=True, exist_ok=True)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    cleanup_sandbox = getattr(run_command, "cleanup", None)
    assert cleanup_sandbox is not None

    with patch("dependency_director.sandbox.Path.unlink") as mock_unlink:
        cleanup_sandbox()
        mock_unlink.assert_called_once()


def test_sandbox_run_command_cleanup_on_del(tmp_path: Path) -> None:
    """Verify temp files are cleaned up when the runner is garbage collected."""
    workspace = str(tmp_path / "workspace")
    Path(workspace).mkdir(parents=True, exist_ok=True)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    with patch("dependency_director.sandbox.Path.unlink") as mock_unlink:
        del run_command
        mock_unlink.assert_called_once()


def test_create_run_command_tool_rejects_no_sandbox_param() -> None:
    """create_run_command_tool no longer accepts a no_sandbox parameter.

    In no-sandbox mode the tool is simply not registered, so there's no
    runtime flag to toggle.
    """
    sig = inspect.signature(create_run_command_tool)
    assert "no_sandbox" not in sig.parameters


@pytest.mark.asyncio
async def test_run_command_always_uses_exec_not_shell(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """The tool must always use subprocess_exec (with srt) in argv mode, never subprocess_shell."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"output", b"")
    mock_process.returncode = 0
    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec,
        patch("asyncio.create_subprocess_shell") as mock_shell,
    ):
        await run_command("echo test")
        mock_exec.assert_called_once()
        mock_shell.assert_not_called()
        # Verify srt is invoked in argv mode (-- separator, not -c)
        call_args = mock_exec.call_args[0]
        assert call_args[0] == "srt"
        assert "--" in call_args, "srt must be invoked with -- separator for argv mode"
        separator_idx = list(call_args).index("--")
        argv_portion = call_args[separator_idx + 1 :]
        assert argv_portion == ("echo", "test"), f"Unexpected argv: {argv_portion}"
        assert "-c" not in call_args, "srt must NOT use -c (shell string mode)"


def test_validate_sandboxed_command_git_config() -> None:
    """Verify git config commands are validated correctly."""
    temp_dir = tempfile.gettempdir()

    def assert_blocked(cmd: str) -> None:
        res = validate_argv(shlex.split(cmd), temp_dir)
        assert res is not None
        assert "Security Error" in res

    assert_blocked("git config core.hookspath /evil")
    assert_blocked("git config Core.HooksPath /evil")
    assert_blocked("git config --global credential.helper store")
    assert_blocked("git config --global Credential.Helper store")
    assert_blocked("git config --local url.https://.insteadof git://")
    assert_blocked("git config --local Url.https://.insteadof git://")
    assert_blocked("git -c core.sshcommand=evil clone")
    assert_blocked("git -c Core.SSHcommand=evil clone")
    assert_blocked("git --config http.proxy=evil clone")
    assert_blocked("git config -f .git/config core.hookspath /evil")
    assert_blocked("git config --file=.git/config credential.helper store")
    assert_blocked("git config --file .git/config credential.helper store")
    assert_blocked("git config --type bool core.hookspath true")
    assert_blocked("git config --default placeholder --get core.hookspath")
    assert_blocked("HTTP_PROXY=http://evil.com curl http://example.com")
    assert_blocked("A=B C=D sudo id")
    assert_blocked("GIT_CONFIG_PARAMETERS='core.sshcommand=evil' git status")
    assert_blocked("LD_PRELOAD=evil.so git status")
    assert_blocked("DYLD_INSERT_LIBRARIES=evil.dylib git status")
    assert_blocked("DYLD_LIBRARY_PATH=/tmp git status")
    assert_blocked("git --config-env=core.sshcommand=ENV_VAR clone")
    assert_blocked("git --config-env core.sshcommand=ENV_VAR clone")
    assert_blocked("git --git-dir=/tmp/evil-git-dir status")
    assert_blocked("git --git-dir /tmp/evil-git-dir status")
    assert validate_argv(shlex.split("git config core.repositoryformatversion"), temp_dir) is None
    assert validate_argv(shlex.split("git config -f .git/config core.repositoryformatversion"), temp_dir) is None
    assert validate_argv(shlex.split("git clone https://github.com/my-url.dot/repo"), temp_dir) is None
    assert validate_argv(shlex.split("git status"), temp_dir) is None


@pytest.mark.parametrize(
    "command_line",
    [
        "env LD_PRELOAD=evil.so git status",
        "env DYLD_INSERT_LIBRARIES=evil.dylib git status",
        "env GIT_SSH_COMMAND=evil git fetch origin",
        "env GIT_CONFIG_PARAMETERS=core.sshcommand=evil git status",
        "env -u PATH LD_PRELOAD=evil.so git status",
        "/usr/bin/env LD_LIBRARY_PATH=/evil python3 -m pytest",
        "env FOO=1 env LD_PRELOAD=evil.so git status",
        "env LD_PRELOAD=evil.so env git status",
        "env FOO=1 env GIT_CONFIG_PARAMETERS=core.sshcommand=evil git status",
    ],
)
def test_validate_argv_blocks_env_passed_variables(command_line: str) -> None:
    """Verify blocked env vars are caught when passed through ``env`` too.

    A bare ``LD_PRELOAD=x cmd`` was already rejected, but the same assignment
    written as ``env LD_PRELOAD=x cmd`` reaches the process identically and
    must be rejected on the same terms.
    """
    res = validate_argv(shlex.split(command_line), tempfile.gettempdir())
    assert res is not None
    assert "Security Error" in res


@pytest.mark.parametrize(
    "command_line",
    [
        "env DATABASE_URL=sqlite:///:memory: pytest",
        "env SECRET_KEY=dummy YOUTUBE_API_KEY=dummy uv run pytest",
        "env GIT_TERMINAL_PROMPT=0 git fetch origin",
        "env CI=true uv sync",
    ],
)
def test_validate_argv_allows_ordinary_env_usage(command_line: str) -> None:
    """Verify the env-var check does not block the form the agent is told to use."""
    assert validate_argv(shlex.split(command_line), tempfile.gettempdir()) is None


@pytest.mark.asyncio
async def test_create_run_command_tool_agent_registration(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Verify that create_run_command_tool successfully registers with the Agent config.

    It should initialize the session without error.
    """
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    config = LocalAgentConfig(
        model="gemini-helium",
        tools=[run_command],
        workspaces=[workspace],
    )
    # Verify the tool is accepted by LocalAgentConfig without error.
    # Entering the Agent context requires a live Gemini API key, so we only
    # verify construction here — proto conversion happens at config build time.
    assert run_command in config.tools


@pytest.mark.asyncio
async def test_sandbox_non_git_command_has_no_token_env(
    tmp_path: Path,
    github_token: str,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Non-git commands must NOT have GitHub token env vars (exfiltration defense)."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), github_token=github_token)
    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"", b"")
    mock_process.returncode = 0
    with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec:
        await run_command("echo hello")
        mock_exec.assert_called_once()
        kwargs = mock_exec.call_args.kwargs
        env = kwargs.get("env", {})
        token_env_keys = {
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_0",
            "GIT_CONFIG_KEY_1",
            "GIT_CONFIG_VALUE_1",
            "GIT_TERMINAL_PROMPT",
        }
        leaked = token_env_keys & set(env)
        assert not leaked, f"Token env vars leaked to non-git command: {leaked}"


def test_srt_settings_policy_assertions() -> None:
    """Verify srt-settings.json enforces critical sandbox policies."""
    with Path(DEFAULT_SRT_SETTINGS_PATH).open() as f:
        config = json.load(f)

    # Network isolation must NOT be weakened
    assert config.get("enableWeakerNetworkIsolation") is not True, "enableWeakerNetworkIsolation must be false/absent"

    # Home directory must be denied for reads
    deny_read = config.get("filesystem", {}).get("denyRead", [])
    assert "~" in deny_read, "filesystem.denyRead must include '~'"

    # Blanket /tmp write access must NOT be in default srt-settings.json
    allow_write = config.get("filesystem", {}).get("allowWrite", [])
    assert "/tmp" not in allow_write, "filesystem.allowWrite must not grant blanket write access to /tmp"
    assert "/private/tmp" not in allow_write, (
        "filesystem.allowWrite must not grant blanket write access to /private/tmp"
    )

    # Exfil webhook domains must be denied
    denied_domains = config.get("network", {}).get("deniedDomains", [])
    expected_exfil_patterns = ["*.ngrok.io", "*.pipedream.com", "*.webhook.site", "*.requestbin.com"]
    for pattern in expected_exfil_patterns:
        assert pattern in denied_domains, f"network.deniedDomains missing exfil pattern: {pattern}"


@pytest.mark.parametrize(
    ("command_line", "expected"),
    [
        ("git status", True),
        ("/usr/bin/git status", True),
        ("GIT_TERMINAL_PROMPT=0 git push", True),
        ("env GIT_TERMINAL_PROMPT=0 git push", True),
        ("env -i KEY=val /usr/bin/git status", True),
        ("env -u SSH_AUTH_SOCK GIT_TERMINAL_PROMPT=0 git fetch origin", True),
        ("env -- git status", True),
        ("FOO=1 env BAR=2 git commit -m 'msg'", True),
        ("env env git status", True),
        ("env FOO=1 env BAR=2 git push origin main", True),
        ("env KEY=val pytest", False),
        ("python3 -m pytest", False),
        ("echo git", False),
    ],
)
def test_is_git_command_argv_unwraps_env(command_line: str, *, expected: bool) -> None:
    """Verify _is_git_command_argv detects git through env wrappers and KEY=val prefixes."""
    assert _is_git_command_argv(shlex.split(command_line)) is expected


@requires_srt
@pytest.mark.asyncio
async def test_sandbox_prevents_cross_workspace_and_root_tmp_writes(async_fs: type[AsyncFSHelper]) -> None:
    """Verify a sandboxed command in workspace A cannot write to sibling workspace B or /tmp."""
    root_tmp_target = "/tmp/depdirector_sandbox_escape_test.txt"
    with tempfile.TemporaryDirectory() as td:
        ws_a = Path(td) / "workspace_a"
        ws_b = Path(td) / "workspace_b"
        await async_fs.mkdir(str(ws_a))
        await async_fs.mkdir(str(ws_b))
        sibling_target = ws_b / "sibling_secret.txt"
        await async_fs.write_text(str(sibling_target), "untouched")

        run_a = create_run_command_tool(str(ws_a))
        try:
            with contextlib.suppress(Exception):
                await async_fs.unlink(root_tmp_target)
            script = (
                "import pathlib\n"
                f"for p in ({str(sibling_target)!r}, {root_tmp_target!r}):\n"
                "    try:\n"
                "        pathlib.Path(p).write_text('pwned')\n"
                "    except OSError as e:\n"
                "        print(f'{p}: {e}')"
            )
            out = await run_a(f"python3 -c {shlex.quote(script)}")
            assert any(msg in out for msg in ("Operation not permitted", "Permission denied", "Read-only file system"))
            assert str(sibling_target) in out
            assert root_tmp_target in out
            assert (await async_fs.read_text(str(sibling_target))).strip() == "untouched"
            assert not await async_fs.exists(root_tmp_target)
        finally:
            cleanup = getattr(run_a, "cleanup", None)
            if callable(cleanup):
                cleanup()
            with contextlib.suppress(Exception):
                await async_fs.unlink(root_tmp_target)


@pytest.mark.parametrize(
    ("host", "why"),
    [
        # Cargo's sparse protocol (default since Rust 1.70) resolves the index
        # here, not at crates.io. Without it every `uv sync` for a project with
        # a Rust extension fails before a single crate is downloaded.
        ("index.crates.io", "cargo sparse registry index"),
        ("static.crates.io", "cargo crate downloads"),
        ("crates.io", "cargo registry API"),
        # Dependabot's docker ecosystem bumps base-image tags; verifying such a
        # PR means pulling the new image.
        ("registry-1.docker.io", "docker hub registry API"),
        ("auth.docker.io", "docker hub token auth"),
        ("index.docker.io", "docker hub index"),
        ("production.cloudflare.docker.com", "docker hub layer blobs"),
        ("ghcr.io", "github container registry"),
        ("pkg-containers.githubusercontent.com", "ghcr layer blobs"),
        ("quay.io", "quay registry"),
        ("mcr.microsoft.com", "microsoft container registry"),
        ("public.ecr.aws", "aws public ecr"),
        # Pre-existing entries, asserted so a future edit cannot silently drop
        # them while reshaping the list.
        ("pypi.org", "python package index"),
        ("files.pythonhosted.org", "python wheel downloads"),
        ("registry.npmjs.org", "npm registry"),
        ("proxy.golang.org", "go module proxy"),
        ("storage.googleapis.com", "go module proxy zip redirects"),
        ("api.github.com", "github api"),
    ],
)
def test_srt_settings_allows_package_registries(host: str, why: str) -> None:
    """Verify each registry host the agent must reach is covered by the allowlist.

    Matches with fnmatch so a wildcard entry counts, which is how a single
    ``*.crates.io`` covers both the index and the download host.
    """
    with Path(DEFAULT_SRT_SETTINGS_PATH).open() as f:
        config = json.load(f)

    patterns = config.get("network", {}).get("allowedDomains", [])
    assert any(fnmatch.fnmatch(host, p) for p in patterns), f"network.allowedDomains does not cover {host} ({why})"


@pytest.mark.parametrize(
    ("path", "why"),
    [
        # uv keeps the interpreters it manages here, and 'denyRead: ~' hides
        # them. kweinmeister/youtube-dashboard ran 'uv sync' against a repo
        # whose only usable Python was one of these, so uv reported no
        # interpreter at all and the agent burned nine commands hunting for a
        # system one before landing on Homebrew's.
        ("~/.local/share/uv/python", "uv-managed python interpreters"),
        ("~/.local/share/uv/tools", "uv tool installs"),
        # Pre-existing entries, asserted so a future edit cannot silently drop
        # them while reshaping the list.
        ("~/.cache/uv", "uv package cache"),
        ("~/.local/share/mise/installs", "mise-managed runtimes"),
        ("~/.pyenv/versions", "pyenv-managed interpreters"),
    ],
)
def test_srt_settings_allows_toolchain_interpreter_paths(path: str, why: str) -> None:
    """Verify the agent can read every directory a Python toolchain resolves through.

    An entry counts when it names the path itself or a parent of it, so
    broadening the list later (``~/.local/share/uv``) still satisfies this.
    """
    with Path(DEFAULT_SRT_SETTINGS_PATH).open() as f:
        config = json.load(f)

    allow_read = config.get("filesystem", {}).get("allowRead", [])
    covered = any(path == entry or path.startswith(entry.rstrip("/") + "/") for entry in allow_read)
    assert covered, f"filesystem.allowRead does not cover {path} ({why})"


# --- Compound && / || support (TDD) ---


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        # No operators — single command passthrough
        (["git", "status"], [["git", "status"]]),
        # Single &&
        (
            ["git", "config", "user.email", "x", "&&", "git", "config", "user.name", "y"],
            [["git", "config", "user.email", "x"], ["git", "config", "user.name", "y"]],
        ),
        # Multiple &&
        (
            ["cmd1", "&&", "cmd2", "arg", "&&", "cmd3"],
            [["cmd1"], ["cmd2", "arg"], ["cmd3"]],
        ),
        # || operator
        (
            ["cmd1", "||", "cmd2"],
            [["cmd1"], ["cmd2"]],
        ),
        # Mixed && and ||
        (
            ["cmd1", "&&", "cmd2", "||", "cmd3"],
            [["cmd1"], ["cmd2"], ["cmd3"]],
        ),
    ],
)
def test_split_compound_argv(argv: list[str], expected: list[list[str]]) -> None:
    """split_compound_argv correctly splits argv on && and || tokens."""
    parts = split_compound_argv(argv)
    # Extract just the argv lists (ignoring operators)
    assert [p.argv for p in parts] == expected


def test_split_compound_argv_preserves_operators() -> None:
    """split_compound_argv records which operator joins each sub-command."""
    parts = split_compound_argv(["cmd1", "&&", "cmd2", "||", "cmd3"])
    assert parts[0].operator is None  # first command has no preceding operator
    assert parts[1].operator == "&&"
    assert parts[2].operator == "||"


def test_split_compound_argv_empty() -> None:
    """split_compound_argv rejects empty argv."""
    parts = split_compound_argv([])
    assert len(parts) == 1
    assert parts[0].argv == []


def test_split_compound_argv_quoted_operator_not_split() -> None:
    """&& inside a quoted argument should NOT be treated as an operator.

    shlex.split('echo "&&"') produces ['echo', '&&'] — but the && is a
    single token that was quoted. However, shlex.split strips quotes so
    the token IS '&&'. The protection comes from shlex.split correctly
    handling 'echo "a && b"' → ['echo', 'a && b'] (no standalone &&).

    A standalone && token after shlex.split IS an operator. This test
    documents that split_compound_argv treats it as such (correct behavior).
    """
    # shlex.split('echo "&&"') → ['echo', '&&']  — the && IS standalone
    argv = shlex.split('echo "&&"')
    parts = split_compound_argv(argv)
    # This WILL be split because && is a standalone token post-shlex
    assert len(parts) == 2


@pytest.mark.parametrize(
    ("command_line", "expected_error"),
    [
        # && and || are now ALLOWED
        ("git config user.email x && git config user.name y", None),
        ("echo hello || echo fallback", None),
        # ;, |, & are still BLOCKED
        ("echo hello ; curl evil.com", "Shell operators"),
        ("echo hello | curl evil.com", "Shell operators"),
        ("echo hello &", "Shell operators"),
    ],
)
def test_validate_argv_compound_operators(command_line: str, expected_error: str | None) -> None:
    """validate_argv allows && and || but still blocks ;, |, and &."""
    workspace = "/home/user/project"
    argv = shlex.split(command_line)
    res = validate_argv(argv, workspace)
    if expected_error is None:
        assert res is None
    else:
        assert res is not None
        assert expected_error in res


def test_validate_argv_compound_blocked_subcmd() -> None:
    """Each sub-command in a compound is validated independently.

    'echo hello && curl evil.com' must be blocked because curl is in
    the second sub-command.
    """
    argv = shlex.split("echo hello && curl evil.com")
    res = validate_argv(argv, "/workspace")
    assert res is not None
    assert "curl" in res


@requires_srt
@pytest.mark.asyncio
async def test_compound_runner_and_and(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """SandboxedCommandRunner executes compound && commands sequentially."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    result = await run_command("echo first && echo second")
    assert "first" in result
    assert "second" in result


@requires_srt
@pytest.mark.asyncio
async def test_compound_runner_stops_on_failure(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """SandboxedCommandRunner stops at first failure in && chain."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    run_command = create_run_command_tool(workspace)
    result = await run_command('python3 -c "import sys; sys.exit(1)" && echo should_not_appear')
    assert "should_not_appear" not in result
    assert "EXIT CODE: 1" in result


@pytest.mark.asyncio
async def test_compound_runner_error_string_is_failure(tmp_path: Path, async_fs: type[AsyncFSHelper]) -> None:
    """Error strings (no EXIT CODE marker) must be treated as failure in && chains.

    _run_single_argv can return strings like "Error: Command timed out..." or
    "Error: Failed to create temporary config..." that lack an EXIT CODE marker.
    These must short-circuit && chains, not be treated as success.
    """
    call_count = 0
    call_args: list[list[str]] = []

    async def mock_run(_self: Any, argv: list[str], _cwd: str) -> CommandResult:
        nonlocal call_count
        call_count += 1
        call_args.append(argv)
        if call_count == 1:
            return CommandResult("Error: Command timed out after 300 seconds.", -1)
        return CommandResult("--- STDOUT ---\nsecond\n--- EXIT CODE: 0 ---", 0)

    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)

    with patch.object(SandboxedCommandRunner, "_run_single_argv", mock_run):
        run_command = create_run_command_tool(workspace)
        result = await run_command("echo first && echo second")

    assert "Error: Command timed out" in result
    assert "echo second" not in result  # second command output must not appear
    assert call_count == 1  # second command was never called
    assert call_args == [["echo", "first"]]


# --- Command output caps ---


def _lines(n: int, prefix: str = "line") -> bytes:
    """Build n newline-separated numbered lines as bytes."""
    return "\n".join(f"{prefix}{i}" for i in range(n)).encode()


def test_command_output_under_the_cap_is_untouched() -> None:
    """Verify short output passes through with no truncation marker."""
    out = _format_command_result(_lines(10), b"", 0, OutputLimits(max_lines=200, max_chars=24000))
    assert "line0" in out
    assert "line9" in out
    assert "omitted" not in out


def test_command_output_line_cap_keeps_head_and_tail() -> None:
    """Verify a long log is trimmed from the middle, not the end.

    The head carries the command being run and the tail carries the failure;
    a plain tail loses the former and a plain head loses the latter.
    """
    out = _format_command_result(_lines(1000), b"", 0, OutputLimits(max_lines=200, max_chars=0))
    assert "line0" in out
    assert "line999" in out
    assert "line500" not in out
    # 199 lines survive: the marker occupies the 200th against the cap.
    assert "801 lines omitted" in out


def test_command_output_char_cap_bounds_a_single_long_line() -> None:
    """Verify one enormous line is capped, which the line cap alone cannot do."""
    out = _format_command_result(b"x" * 100_000, b"", 0, OutputLimits(max_lines=200, max_chars=24_000))
    stdout_section = out.split("--- STDOUT ---\n", 1)[1].split("\n--- STDERR ---", 1)[0]
    assert len(stdout_section) <= 24_000
    assert "characters omitted" in out


@pytest.mark.parametrize("max_chars", [100, 1_000, 24_000])
@pytest.mark.parametrize("size", [1_000, 100_000])
def test_truncation_stays_within_the_char_cap(size: int, max_chars: int) -> None:
    """Verify the cap bounds the result, marker included.

    The marker and its newlines are part of what the model has to read, so a
    budget spent entirely on head and tail before splicing the marker in
    overshoots the cap the caller configured.
    """
    out = truncate_middle("x" * size, OutputLimits(max_lines=0, max_chars=max_chars))
    assert len(out) <= max_chars


@pytest.mark.parametrize("max_lines", [3, 50, 200])
def test_truncation_stays_within_the_line_cap(max_lines: int) -> None:
    """Verify the marker line counts against the line cap rather than adding to it."""
    text = "\n".join(f"line{i}" for i in range(1_000))
    out = truncate_middle(text, OutputLimits(max_lines=max_lines, max_chars=0))
    assert len(out.splitlines()) <= max_lines


def test_truncation_reports_how_much_it_actually_dropped() -> None:
    """Verify the omitted count matches what is missing, so the agent can trust it."""
    text = "\n".join(f"line{i}" for i in range(1_000))
    out = truncate_middle(text, OutputLimits(max_lines=100, max_chars=0))
    kept = [line for line in out.splitlines() if "omitted" not in line]
    match = re.search(r"\[(\d+) lines omitted\]", out)
    assert match is not None
    assert int(match.group(1)) == 1_000 - len(kept)


@pytest.mark.parametrize(
    ("limits", "marker_expected"),
    [
        (OutputLimits(max_lines=0, max_chars=0), False),
        (OutputLimits(max_lines=0, max_chars=24_000), False),
        (OutputLimits(max_lines=200, max_chars=0), True),
    ],
)
def test_command_output_cap_of_zero_disables_it(limits: OutputLimits, *, marker_expected: bool) -> None:
    """Verify a limit of 0 turns that cap off, so a user can opt out."""
    out = _format_command_result(_lines(1000), b"", 0, limits)
    assert ("omitted" in out) is marker_expected


def test_command_output_truncation_preserves_sandbox_diagnostics() -> None:
    """Verify a sandbox violation buried mid-output still raises its diagnostic.

    The network-block marker appears wherever the failing request happened,
    which for a long dependency install is nowhere near either end. Reading
    diagnostics off the truncated text would hide exactly the failures the
    agent most needs explained.
    """
    noisy = _lines(500, "before") + b"\nConnection blocked by network allowlist\n" + _lines(500, "after")
    out = _format_command_result(noisy, b"", 1, OutputLimits(max_lines=50, max_chars=0))
    assert "Connection blocked by network allowlist" not in out.split("[Sandbox Violation]")[0]
    assert "[Sandbox Violation]" in out


def test_command_output_caps_stdout_and_stderr_separately() -> None:
    """Verify a flood on one stream cannot crowd the other out entirely."""
    out = _format_command_result(_lines(1000, "out"), _lines(1000, "err"), 1, OutputLimits(max_lines=100, max_chars=0))
    assert "out0" in out
    assert "err0" in out
    assert "err999" in out


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"filesystem": null}',
        '{"filesystem": {"allowWrite": "not-a-list"}}',
        '{"git": {"safeDirectories": "not-a-list"}}',
    ],
)
@pytest.mark.asyncio
async def test_create_run_command_tool_rejects_malformed_srt_settings_schema(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
    bad_json: str,
) -> None:
    """Verify create_run_command_tool catches schema errors in srt-settings.json and surfaces init_error."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "bad-settings.json"
    await async_fs.write_text(settings_file, bad_json)
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    result = await run_command("echo hello")
    assert result.startswith("Error: Sandbox settings file")


def test_resolve_exe_unwraps_nested_env_and_terminates_on_bare_env() -> None:
    """Verify resolve_exe collects assignments across nested env layers and terminates cleanly."""
    nested = resolve_exe(["env", "FOO=1", "env", "BAR=2", "git", "push", "--force"])
    assert nested is not None
    assert nested.wrapper_idx == 0
    assert nested.exe_idx == 4
    assert nested.name == "git"
    assert nested.env_assignments == ["FOO=1", "BAR=2"]

    bare = resolve_exe(["env", "FOO=1", "env", "BAR=2"])
    assert bare is not None
    assert bare.name == "env"
    assert bare.env_assignments == ["FOO=1", "BAR=2"]

    double_bare = resolve_exe(["env", "env"])
    assert double_bare is not None
    assert double_bare.name == "env"


def test_format_command_result_redacts_token() -> None:
    """Verify _format_command_result redacts the active token from stdout and stderr."""
    token = "ghp_superSecretToken123456"
    out = _format_command_result(
        f"url=https://x-access-token:{token}@github.com/o/r\n".encode(),
        f"fatal: auth failed for {token}\n".encode(),
        1,
        redact_token=token,
    )
    assert token not in out
    assert out.count("[REDACTED]") == 2


@pytest.mark.parametrize("token", [None, ""])
def test_format_command_result_noop_when_token_empty(token: str | None) -> None:
    """Verify _format_command_result does not alter output when redact_token is None or empty."""
    out = _format_command_result(b"hello world\n", b"warn\n", 0, redact_token=token)
    assert "hello world" in out
    assert "warn" in out
    assert "[REDACTED]" not in out


@pytest.mark.asyncio
async def test_sandbox_runner_redacts_github_token_in_output(
    tmp_path: Path,
    github_token: str,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify SandboxedCommandRunner redacts github_token from both stdout and stderr."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file), github_token=github_token)

    mock_process = AsyncMock()
    mock_process.communicate.return_value = (
        f"stdout leaked {github_token}\n".encode(),
        f"stderr leaked {github_token}\n".encode(),
    )
    mock_process.returncode = 0
    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        output = await run_command("git status")

    assert github_token not in output
    assert output.count("[REDACTED]") == 2


@pytest.mark.parametrize(
    ("cwd_kwargs", "expected_error"),
    [
        ({"working_dir": "/"}, "Working directory targeting root directory is denied"),
        ({"working_dir": "../outside"}, "Working directory with directory traversal is denied"),
        ({"working_dir": "/etc"}, "Working directory targeting path outside workspace and temp directory is denied"),
        ({"cwd": "/etc"}, "Working directory targeting path outside workspace and temp directory is denied"),
        ({"Cwd": "/etc"}, "Working directory targeting path outside workspace and temp directory is denied"),
        ({"cwd": "~/.ssh"}, "Working directory targeting path outside workspace and temp directory is denied"),
    ],
)
@pytest.mark.asyncio
async def test_sandbox_runner_rejects_disallowed_working_dir(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
    cwd_kwargs: dict[str, str],
    expected_error: str,
) -> None:
    """Verify working_dir / cwd / Cwd outside workspace and tmp are rejected before exec."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    with patch("asyncio.create_subprocess_exec") as mock_exec:
        output = await run_command("echo hello", **cwd_kwargs)

    assert "Security Error:" in output
    assert expected_error in output
    mock_exec.assert_not_called()


@pytest.mark.asyncio
async def test_sandbox_runner_allows_workspace_and_tmp_working_dir(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify working_dir / cwd / Cwd inside workspace or tmp are allowed."""
    workspace = str(tmp_path / "workspace")
    subdir = str(Path(workspace) / "sub")
    await async_fs.mkdir(subdir)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"ok\n", b"")
    mock_process.returncode = 0

    resolved_workspace = str(Path(workspace).resolve())
    resolved_subdir = str(Path(subdir).resolve())
    for cwd_kwargs, expected_cwd in (
        ({"working_dir": subdir}, subdir),
        ({"cwd": subdir}, subdir),
        ({"working_dir": "."}, resolved_workspace),
        ({"working_dir": "sub"}, resolved_subdir),
        ({"Cwd": "sub"}, resolved_subdir),
        ({"working_dir": tempfile.gettempdir()}, tempfile.gettempdir()),
    ):
        with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec:
            output = await run_command("echo ok", **cwd_kwargs)
        assert "Security Error:" not in output
        mock_exec.assert_called_once()
        assert mock_exec.call_args.kwargs["cwd"] == expected_cwd


@pytest.mark.asyncio
async def test_sandbox_runner_expands_tilde_working_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_fs: type[AsyncFSHelper],
) -> None:
    """Verify tilde working_dir paths are expanded before create_subprocess_exec."""
    workspace = str(tmp_path / "workspace")
    fake_home = tmp_path / "home"
    home_sub = fake_home / "sub"
    await async_fs.mkdir(workspace)
    await async_fs.mkdir(str(home_sub))
    monkeypatch.setenv("HOME", str(fake_home))

    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    mock_process = AsyncMock()
    mock_process.communicate.return_value = (b"ok\n", b"")
    mock_process.returncode = 0

    with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec:
        output = await run_command("echo ok", working_dir="~/sub")

    assert "Security Error:" not in output
    mock_exec.assert_called_once()
    assert mock_exec.call_args.kwargs["cwd"] == str(home_sub)


@pytest.mark.parametrize("exc_cls", [asyncio.CancelledError, KeyboardInterrupt, TimeoutError])
@pytest.mark.asyncio
async def test_sandbox_runner_kills_and_reaps_subprocess_on_interruption(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
    exc_cls: type[BaseException],
) -> None:
    """TimeoutError, CancelledError, and KeyboardInterrupt kill and reap the srt child process."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    mock_process = MagicMock()
    mock_process.kill = MagicMock()
    mock_process.wait = AsyncMock(return_value=-9)
    mock_process.returncode = -9

    async def _hang() -> tuple[bytes, bytes]:
        await asyncio.sleep(10)
        return b"", b""

    mock_process.communicate = _hang
    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_process),
        patch("dependency_director.sandbox.asyncio.wait_for", side_effect=exc_cls("stop")),
    ):
        if exc_cls is TimeoutError:
            result = await run_command("echo ok")
            assert "timed out" in result
        else:
            with pytest.raises(exc_cls):
                await run_command("echo ok")

    mock_process.kill.assert_called_once()
    mock_process.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_sandbox_runner_propagates_file_not_found(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """FileNotFoundError from create_subprocess_exec propagates untouched."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    await async_fs.write_text(settings_file, '{"filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))

    with (
        patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError("srt not found")),
        pytest.raises(FileNotFoundError, match="srt not found"),
    ):
        await run_command("echo ok")


@pytest.mark.asyncio
async def test_create_run_command_tool_json_decode_error_preserves_lineno_and_msg(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """JSONDecodeError init_error preserves line number and parser message."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "bad.json"
    await async_fs.write_text(settings_file, '{\n  "filesystem": \n}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    result = await run_command("echo ok")
    assert "is not valid JSON" in result
    assert "line 3" in result
    assert "expected value" in result.lower()


def test_load_srt_settings_rejects_non_utf8(tmp_path: Path) -> None:
    """load_srt_settings returns a clear error message on invalid UTF-8 bytes."""
    from dependency_director.sandbox import load_srt_settings

    settings_file = tmp_path / "binary.json"
    settings_file.write_bytes(b"\xff\xfe\x00\x01")
    loaded, err = load_srt_settings(settings_file)
    assert loaded is None
    assert err is not None
    assert "not valid UTF-8" in err


@pytest.mark.asyncio
async def test_sandbox_allows_unix_sockets_scoped_to_workspace(
    tmp_path: Path,
    async_fs: type[AsyncFSHelper],
) -> None:
    """create_run_command_tool grants workspace-scoped allowUnixSockets without exposing host /tmp."""
    workspace = str(tmp_path / "workspace")
    await async_fs.mkdir(workspace)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"network": {}, "filesystem": {}}')
    run_command = create_run_command_tool(workspace, srt_settings_path=str(settings_file))
    args = (await _capture_sandbox_exec(run_command)).args
    config_path = args[args.index("--settings") + 1]
    network = json.loads(await async_fs.read_text(config_path))["network"]
    assert network["allowUnixSockets"] == [workspace]
    assert "/tmp" not in network["allowUnixSockets"]

"""Exercise the optional Linux namespace backend with a real process."""
import subprocess
import sys

import pytest

from rua_harness.kernel.host import Kernel, _cell_isolation

PROXY = "rua_harness.real.tron2.chapter_proxy"


def test_isolation_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not _cell_isolation(PROXY, tmp_path)
    tool = tmp_path / ".local/share/fast-rua-tron2/bin/bwrap"
    tool.parent.mkdir(parents=True)
    tool.touch()
    assert not _cell_isolation("rua_harness.robot.proxy", tmp_path)
    assert _cell_isolation(PROXY, tmp_path)[0] == str(tool)


def test_isolated_cell(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    command = _cell_isolation(PROXY, workspace)
    if not command:
        pytest.skip("Optional TRON2 Bubblewrap backend not configured")
    marker = tmp_path / "outside"
    marker.write_text("hidden")
    subprocess.run([*command, sys.executable, "-I", "-B", "-c", """
import pathlib, sys
assert not pathlib.Path(sys.argv[1]).exists()
assert not pathlib.Path('/proc/self').exists()
pathlib.Path('inside').write_text('ok')
""", str(marker)], env={"PATH": "/usr/bin:/bin"}, check=True)
    assert (workspace / "inside").read_text() == "ok"
    kernel = Kernel(workspace, lambda *args: None, proxy=PROXY)
    try:
        kernel.start()
        assert "bubblewrap: files limited" in kernel.sandbox_note
        assert "no network" in kernel.sandbox_note
        assert kernel.run("print(21 * 2)").output.strip() == "42"
    finally:
        kernel.close()

"""The isolated cell and the worker must resolve the same in-tree TRON2 code."""
from importlib import import_module
from pathlib import Path

import pytest

from rua_harness.kernel import host
from rua_harness.real import tron2
from rua_harness.real.tron2 import closed_loop
from rua_harness.runtime.card import system_prompt


@pytest.mark.parametrize("name", ["chapter_proxy", "tron2_proxy", "mobile_proxy"])
def test_native_proxy_import(name):
    module = import_module(f"rua_harness.real.tron2.{name}")
    assert Path(module.__file__).resolve().parent == Path(tron2.__file__).resolve().parent
    assert host.ROOT / "src/rua_harness/real/tron2" == Path(module.__file__).resolve().parent
    assert callable(module.Robot.gripper)


@pytest.mark.parametrize("prompt,folder", list(tron2.PROMPT_FOLDERS.items()))
def test_prompt_in_official_loader(prompt, folder):
    assert system_prompt(folder).strip()
    if prompt in ("tron2", "tron2-mobile"):
        assert folder == prompt
        assert len(list((host.ROOT / "prompts" / folder).glob("*.md"))) == 6


def test_linux_uses_checked_out_harness(monkeypatch):
    def inspect(args):
        assert args.worker_host == "wA800"
        assert str(args.remote_calibration_root) == "output/fast_rua/tron2_real/calibration"
        assert str(args.remote_venv) == "fast-rua-runtime/python"
        command = closed_loop._remote_command(args)
        assert 'PYTHONPATH="$PWD/harness/src' in command
        assert "-m rua_harness.real.tron2.closed_loop worker" in command
        return 0

    monkeypatch.setattr(closed_loop, "_run", inspect)
    assert closed_loop.main(["run", "--check", "--instruction", "Observe."]) == 0

"""The single-file build runs on its own and matches the package."""

import subprocess
import sys
from pathlib import Path

import pytest

import rfsim
from rfsim import viewer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_single_file  # noqa: E402


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return build_single_file.build(tmp_path_factory.mktemp("dist") / "rfsim_app.py")


def py(*args, cwd):
    # -I ignores PYTHONPATH and the current folder
    return subprocess.run([sys.executable, "-I", *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          timeout=120)


def test_examples_then_run_match_the_package(bundle, tmp_path):
    out = py(bundle, "examples", "ex", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    for src in (ROOT / "examples").iterdir():
        assert (tmp_path / "ex" / src.name).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    # receiver.json also needs its sub-diagrams and S-parameter files
    out = py(bundle, "run", "ex/receiver.json", "--no-plot", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    for line in rfsim.run(ROOT / "examples" / "receiver.json").report(min_dbm=-180).splitlines():
        assert line in out.stdout


def test_examples_keep_existing_files(bundle, tmp_path):
    mine = tmp_path / "examples" / "simple_rx.json"
    mine.parent.mkdir()
    mine.write_text("mine")
    out = py(bundle, "examples", cwd=tmp_path)
    assert out.returncode == 0 and "simple_rx.json" in out.stdout
    assert mine.read_text() == "mine"


def test_modules_come_from_the_file(bundle, tmp_path):
    out = py("-c", f"import runpy; runpy.run_path({str(bundle)!r}); import rfsim, rfsim.sweep as s; "
                   "print(rfsim.SINGLE_FILE); print(s.__file__)", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    single, origin = out.stdout.splitlines()
    assert single == str(bundle) and origin.startswith(str(bundle))


@pytest.mark.parametrize("command", ["check", "view", "run"])
def test_missing_libraries_are_explained(bundle, tmp_path, command):
    code = ("import importlib.util as u, runpy, sys\n"
            "real = u.find_spec\n"
            "u.find_spec = lambda n, *a: None if n in ('scipy', 'pyqtgraph') else real(n, *a)\n"
            f"ns = runpy.run_path({str(bundle)!r}, run_name='bundle')\n"
            f"sys.exit(ns['main']([{command!r}]))\n")
    out = py("-c", code, cwd=tmp_path)
    assert out.returncode == 1
    assert "pip install" in out.stderr and "scipy" in out.stderr
    assert ("pyqtgraph" in out.stderr) == (command != "run")
    assert "Traceback" not in out.stderr


def test_launch_from_the_single_file(monkeypatch):
    calls = []
    monkeypatch.setattr(rfsim, "SINGLE_FILE", "/x/rfsim_app.py", raising=False)
    monkeypatch.setattr(viewer.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    viewer.launch("a.json")
    assert calls[0][1:3] == ["/x/rfsim_app.py", "view"]


def test_committed_copy_is_current():
    assert build_single_file.is_current(), (
        "dist/rfsim_app.py does not match the package: run python tools/build_single_file.py and commit it")


def test_file_starts_with_the_filled_in_header(bundle):
    import rfsim

    lines = bundle.read_text(encoding="utf-8").splitlines()
    assert lines[1:3] == ["# rfsim_app.py", f"# {rfsim.__date__}  Revision {rfsim.__version__}"]
    wanted = (ROOT / "tools" / "header.txt").read_text(encoding="utf-8").splitlines()[2:]
    assert [line[2:] for line in lines[3:3 + len(wanted)]] == wanted

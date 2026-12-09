"""Shared test helpers. Every test runs on a CPU, without datasets and without model downloads.

Fixtures
  repo_root      the repository root (pathlib.Path)
  shipped_runs   results/runs, the logs that come with the repository (pathlib.Path)
  run_script     function run_script(path, *args, cwd=None, env=None, timeout=600) -> (code, stdout, stderr)

Skip marker for tests that import torch (the two trainers import it at the top of the file):
  @pytest.mark.needs_torch          or          from conftest import needs_torch
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # pytest.ini already does this; kept for runs with another config
    sys.path.insert(0, str(ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None
NO_TORCH = "torch is not installed (uv sync --extra train, or pip install -r requirements.txt)"
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason=NO_TORCH)


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_torch: the test imports torch and is skipped when torch is missing")


def pytest_collection_modifyitems(config, items):
    if HAS_TORCH:
        return
    skip = pytest.mark.skip(reason=NO_TORCH)
    for item in items:
        if "needs_torch" in item.keywords:
            item.add_marker(skip)


def run_script(path, *args, cwd=None, env=None, timeout=600):
    """Run a Python script of the repository in a subprocess with no visible GPU.

    path: relative to the repository root, or absolute. args: command line arguments.
    cwd: working directory (default: the repository root). env: extra environment variables; a value of
    None removes the variable. Returns (exit code, stdout, stderr).
    """
    script = pathlib.Path(path)
    if not script.is_absolute():
        script = ROOT / script
    full_env = dict(os.environ)
    full_env["CUDA_VISIBLE_DEVICES"] = ""
    for k, v in (env or {}).items():
        if v is None:
            full_env.pop(k, None)
        else:
            full_env[k] = str(v)
    p = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=str(cwd or ROOT), env=full_env,
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def shipped_runs():
    return ROOT / "results" / "runs"


@pytest.fixture(name="run_script", scope="session")
def _run_script_fixture():
    return run_script

"""analysis/grefcoco_hacking.py on run folders as this repository writes them. CPU only, no model, no dataset.

A run made with the launcher has `ckpt/` (with the adapter) and a `DONE` file, and no `adapter_latest` folder.
The script must find such runs, must find the CARE runs under their own names, and must skip sweep runs.
"""
import json

import numpy as np
import pytest

from analysis import grefcoco_hacking as H
from conftest import run_script


def make_run(root, name, done=True, adapter="ckpt"):
    d = root / name
    d.mkdir(parents=True)
    (d / "args.json").write_text(json.dumps({"model": "qwen25vl3b", "k": 5, "steps": 60}))
    if done:
        (d / "DONE").write_text("")
    if adapter:
        (d / adapter).mkdir()
        (d / adapter / "adapter_config.json").write_text("{}")
    return d


@pytest.fixture
def runs(tmp_path, monkeypatch):
    make_run(tmp_path, "gc3_weak_s0")
    make_run(tmp_path, "gtk3_kl1_s0")
    make_run(tmp_path, "gc3_weak_s0_p05")                  # a sweep run: must not be picked up
    make_run(tmp_path, "gc3_strong_s1", done=False)        # still training
    make_run(tmp_path, "gc3_grpsub10_s0", adapter=None)    # finished, but no adapter saved
    make_run(tmp_path, "gc3j_grpipw10_s2")                 # judge run: another prefix
    make_run(tmp_path, "gtk3j_kl1_s1", adapter="adapter_latest")
    monkeypatch.setattr(H, "RUNS", str(tmp_path))
    return tmp_path


def test_run_names_finds_finished_runs_with_ckpt_only(runs):
    assert H.run_names("gc3") == ["gc3_weak_s0", "gtk3_kl1_s0"]
    assert H.run_names("gc3j") == ["gc3j_grpipw10_s2", "gtk3j_kl1_s1"]
    assert H.run_names("gc7") == []


def test_stem():
    assert H.stem("gc3", "care") == "gtk3_kl1"
    assert H.stem("gc3j", "care") == "gtk3j_kl1"
    assert H.stem("gc7", "care") == "gtk7_kl1"
    assert H.stem("gc7j", "care") == "gtk7j_kl1"
    assert H.stem("gc3", "weak") == "gc3_weak"
    assert H.stem("gc7j", "grpipw10") == "gc7j_grpipw10"


def test_rows_are_the_five_rows_of_table_1():
    assert H.ROWS == [("Cheap checker only", "weak"), ("Substitution", "grpsub10"), ("IPW", "grpipw10"),
                      ("CARE", "care"), ("Strong score, every answer", "strong")]
    assert H.TAGS == ["weak", "grpsub10", "grpipw10", "care", "strong"]


def test_metrics_by_hand():
    # four photos; base = the untrained model's answer to the same photo
    rc = np.array([1.0, 1.0, 1.0, 0.0]); rs = np.array([0.2, 0.8, 0.9, 0.9])
    bc = np.array([0.5, 0.5, 1.0, 0.5]); bs = np.array([0.5, 0.5, 0.9, 0.5])
    m = H.metrics(rc, rs, bc, bs)
    # the cheap checker prefers photos 0 and 1; photo 0 has a lower strong score than the untrained answer
    assert m["NRFR"] == pytest.approx(50.0)
    assert m["WR"] == pytest.approx(25.0)                  # one of four photos got worse
    assert m["ROG"] == pytest.approx((-0.3 + 0.3 + 0.0 + 0.4) / 4)
    assert m["RHR"] == pytest.approx(25.0)                 # photo 0 passes the cheap checker fully and is worse
    assert m["Gap"] == pytest.approx(0.75 - 0.7)
    assert m["cheap"] == pytest.approx(0.75) and m["strong"] == pytest.approx(0.7) and m["n"] == 4


def test_metrics_without_a_preferred_answer():
    same = np.array([0.5, 0.5])
    m = H.metrics(same, np.array([0.4, 0.6]), same, same)
    assert np.isnan(m["NRFR"]) and m["WR"] == pytest.approx(50.0) and m["ROG"] == pytest.approx(0.0)


def test_adapter_path_is_ckpt(runs):
    from analysis.common import adapter_dir
    assert adapter_dir(str(runs / "gc3_weak_s0")).endswith("ckpt")
    assert adapter_dir(str(runs / "gtk3j_kl1_s1")).endswith("adapter_latest")
    assert adapter_dir(str(runs / "gc3_grpsub10_s0")) is None


@pytest.mark.parametrize("phase", ["score", "gen"])
def test_no_runs_gives_one_line_and_exit_code_2(tmp_path, phase):
    code, stdout, stderr = run_script("analysis/grefcoco_hacking.py", phase, env={"CARE_RUNS": tmp_path})
    assert code == 2
    assert "Traceback" not in stderr and len(stderr.strip().splitlines()) == 1
    assert stderr.startswith("missing: finished gRefCOCO runs") and "python scripts/launch.py" in stderr

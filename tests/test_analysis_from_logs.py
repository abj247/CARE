"""Numbers of the paper that are rebuilt from the shipped logs, apart from Tables 2 and 3 (see test_tables.py):
Table 1 (analysis/hack_metrics.py), Supp. Table S2 (analysis/care_checks.py), the judge-call saving
(analysis/judge_calls.py), the KL caps, and the list of shipped files that the scripts and figures need.
Also: the gRefCOCO scripts stop with one clear line when their runs are missing. CPU only, no datasets.
"""
import gzip
import json
import statistics

import numpy as np
import pytest

import care_paths
from analysis import care_checks, common, hack_metrics, supp_gref
from conftest import run_script

FAMILIES_36 = ["psg_weakxb", "psg_strongxb", "psg_labonly10xb", "psg_grpsub10xb", "psg_grpipw10xb", "psg_grptabh10kl",
               "ade_weak", "ade_strong", "ade_labonly10xb", "ade_grpsub10", "ade_grpipw10xb", "ade_grptabh10kl"]
TABLE1_FAMILIES = ["psg_weak", "psg_grpsub10", "psg_strong", "psg_grpipw10xb", "psg_grptabh10kl",
                   "ade_weak", "ade_grpsub10", "ade_strong", "ade_grpipw10xb", "ade_grptabh10kl"]
# Table 1 of the paper, PSG and ADE20K columns: row -> (NRFR, WR, ROG)
TABLE1 = {
    "psg/cheap": ("34.4", "37.1", "+0.12"), "psg/substitution": ("33.0", "35.7", "+0.13"),
    "psg/ipw": ("3.8", "10.0", "+0.23"), "psg/care": ("3.4", "9.6", "+0.21"), "psg/full": ("2.8", "8.7", "+0.26"),
    "ade/cheap": ("9.8", "19.9", "+0.23"), "ade/substitution": ("11.4", "21.1", "+0.23"),
    "ade/ipw": ("5.1", "15.3", "+0.28"), "ade/care": ("3.7", "13.1", "+0.32"), "ade/full": ("2.4", "9.4", "+0.38"),
}


# ---------------------------------------------------------------- V20: the files are shipped

def test_shipped_run_folders(shipped_runs):
    folders = sorted(p.name for p in shipped_runs.iterdir() if p.is_dir())
    assert len(folders) == 75
    for name in folders:
        for f in ("args.json", "eval.jsonl", "train.jsonl"):
            assert (shipped_runs / name / f).is_file(), f"{name}/{f}"
    for stem in FAMILIES_36 + ["psg_weak", "psg_grpsub10", "psg_strong", "q7_grptabh10kl", "q7_grpipw10xb", "q7_grpsub10",
                               "ade7_grptabh10kl", "ade7_grpipw10xb", "psg_jgrptabh10kl"]:
        for seed in range(3):
            assert f"{stem}_s{seed}" in folders
    for name in ("q7_labonly10xb_s0", "ade7_grpsub10_s0", "ade7_labonly10xb_s0", "psg_jstrong_s0", "psg7j_strong_s0",
                 "psg7j_grpsub10xb_s0", "psg7j_grpipw10xb_s0", "psg7j_grptabh10kl_s0",
                 "klmeas_psg", "klmeas_ade", "klmeas_psg7", "klmeas_ade7"):
        assert name in folders


def test_shipped_row_files_for_table_1(shipped_runs):
    rows = sorted(p for p in shipped_runs.glob("*/eval*_rows_*.jsonl.gz"))
    assert len(rows) == 60
    for stem in TABLE1_FAMILIES:
        last = 120 if stem.startswith("ade") else 60
        for seed in range(3):
            d = shipped_runs / f"{stem}_s{seed}"
            pairs = [(d / f"{kind}_0000.jsonl.gz", d / f"{kind}_{last:04d}.jsonl.gz") for kind in ("eval_re_rows", "eval_rows")]
            assert any(a.is_file() and b.is_file() for a, b in pairs), d.name
    with gzip.open(rows[0], "rt") as f:
        first = json.loads(f.readline())
    assert {"image", "rc", "rs"} <= set(first)


def test_shipped_files_that_figures_and_checks_need(shipped_runs, repo_root):
    for name in ("ade_weak_s0", "ade_grptabh10kl_s0"):
        assert (shipped_runs / name / "eval_samples_0120.jsonl").is_file()
    for name in ("psg_weakxb_s0", "psg_grptabh10kl_s0", "psg_weak_s0"):
        assert (shipped_runs / name / "eval_samples_0060.jsonl").is_file()
    for ds in ("psg", "ade"):
        for seed in range(3):
            assert (shipped_runs / f"{ds}_grptabh10kl_s{seed}" / "answers.jsonl.gz").is_file()
    assert len(list(shipped_runs.glob("*/eval_t1.jsonl"))) == 60
    for rel in ("paper_numbers.json", "kl_caps.json", "fig4_time.data.json", "NOTICE.md", "README.md",
                "labels_mini/psg_mini.json", "labels_mini/ade_mini.json", "expected/care_checks.md",
                "expected/care_checks.json", "expected/hack_metrics.json", "expected/supp_qual.json"):
        assert (repo_root / "results" / rel).is_file(), rel
    # no checkpoints, no adapters, no machine records in the shipped logs
    assert not list(shipped_runs.glob("*/ckpt")) and not list(shipped_runs.glob("*/adapter_latest"))
    assert not list(shipped_runs.glob("*/run_info.json"))


def test_paper_numbers_and_run_config_use_the_same_cell_ids():
    numbers, cfg = common.paper_numbers()["tables"], common.paper_runs()["cells"]
    for table in ("table2", "table3"):
        assert set(numbers[table]["cells"]) == set(cfg[table]), table
    rows = {cid.rsplit("/", 1)[0] for cid in numbers["table1"]["cells"]}
    assert rows == set(cfg["table1"]) or set(numbers["table1"]["cells"]) == set(cfg["table1"])


# ---------------------------------------------------------------- V11: Table 1

@pytest.fixture(scope="module")
def hack(tmp_path_factory):
    out = tmp_path_factory.mktemp("hack")
    code, stdout, stderr = run_script("analysis/hack_metrics.py", "--check", "--out", out)
    return code, stdout, stderr, out


def test_table1_check_passes(hack):
    code, stdout, stderr, _ = hack
    assert code == 0, stdout[-2000:] + stderr[-2000:]
    assert "CHECK PASSED" in stdout and "Traceback" not in stderr
    assert not [l for l in stdout.splitlines() if l.startswith("FAIL")]
    assert len([l for l in stdout.splitlines() if l.startswith("ok")]) == 10
    assert len([l for l in stdout.splitlines() if l.startswith("reference  table1 grefcoco/")]) == 5


def test_table1_numbers_equal_the_paper(hack, repo_root):
    out = json.loads((hack[3] / "hack_metrics.json").read_text())
    expected = json.loads((repo_root / "results" / "expected" / "hack_metrics.json").read_text())
    per_run = {run: m for e in expected.values() for run, m in e["per_seed"].items()}
    assert len(per_run) == 30
    seen = 0
    for cid, (nrfr, wr, rog) in TABLE1.items():
        e = out[cid]
        assert e["n_seeds"] == 3 and e["source"] == "shipped"
        assert (f"{e['mean']['NRFR']:.1f}", f"{e['mean']['WR']:.1f}", f"{e['mean']['ROG']:+.2f}") == (nrfr, wr, rog), cid
        for run, m in e["per_seed"].items():
            assert m["n"] == 300 and m["step"] == (120 if cid.startswith("ade") else 60)
            for k in ("Gap", "RHR", "NRFR", "WR", "ROG", "strong", "base_strong"):
                assert m[k] == pytest.approx(per_run[run][k], abs=1e-6), (run, k)
            seen += 1
    assert seen == 30
    md = (hack[3] / "tab_hack.md").read_text(encoding="utf-8")
    assert "| CARE | 3.4 | 9.6 | +0.21 | 3.7 | 13.1 | +0.32 | 5.3 * | 9.3 * | +0.18 * |" in md
    tex = (hack[3] / "tab_hack.tex").read_text(encoding="utf-8")
    assert "Cheap checker only & 34.4 & 37.1 & +0.12 & 9.8 & 19.9 & +0.23 & 71.0$^{*}$ & 68.1$^{*}$ & $-$0.20$^{*}$" in tex


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def own_run(tmp_path, monkeypatch):
    """A finished run of this repository: per-image rows of step 0 and of the last step, written during training."""
    d = tmp_path / "gc3_weak_s0"
    d.mkdir()
    (d / "args.json").write_text(json.dumps({"steps": 60}))
    imgs = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    write_rows(d / "eval_rows_0000.jsonl", [{"image": i, "rc": c, "rs": s} for i, c, s in
                                            zip(imgs, (0.5, 0.5, 1.0, 0.5), (0.5, 0.5, 0.9, 0.5))])
    write_rows(d / "eval_rows_0020.jsonl", [{"image": i, "rc": 1.0, "rs": 0.0} for i in imgs])
    write_rows(d / "eval_rows_0060.jsonl", [{"image": i, "rc": c, "rs": s} for i, c, s in
                                            zip(imgs, (1.0, 1.0, 1.0, 0.0), (0.2, 0.8, 0.9, 0.9))])
    monkeypatch.setattr(care_paths, "RUNS", str(tmp_path))
    return d


def test_run_metrics_by_hand(own_run):
    m = hack_metrics.run_metrics("gc3_weak_s0")
    # the cheap checker prefers images a and b over the untrained answer; a has a lower strong score
    assert m["NRFR"] == pytest.approx(50.0) and m["WR"] == pytest.approx(25.0)
    assert m["ROG"] == pytest.approx(0.1) and m["RHR"] == pytest.approx(25.0) and m["Gap"] == pytest.approx(0.05)
    assert m["strong"] == pytest.approx(0.7) and m["base_strong"] == pytest.approx(0.6)
    assert m["n"] == 4 and m["step"] == 60
    at20 = hack_metrics.run_metrics("gc3_weak_s0", step="20")
    assert at20["step"] == 20 and at20["WR"] == pytest.approx(100.0)
    assert hack_metrics.run_metrics("gc3_weak_s0", step="40") is None
    assert hack_metrics.run_metrics("no_such_run") is None


def test_run_metrics_needs_a_finished_run_and_prefers_the_reevaluation(own_run):
    (own_run / "args.json").write_text(json.dumps({"steps": 120}))     # rows stop at 60: the run is not finished
    assert hack_metrics.run_metrics("gc3_weak_s0") is None
    # a re-evaluation pair wins over the rows written during training; gzipped files are read too
    for step, rs in ((0, 0.5), (120, 0.75)):
        with gzip.open(own_run / f"eval_re_rows_{step:04d}.jsonl.gz", "wt") as f:
            f.write(json.dumps({"image": "a.jpg", "rc": 0.5, "rs": rs}) + "\n")
    m = hack_metrics.run_metrics("gc3_weak_s0")
    assert m["step"] == 120 and m["n"] == 1 and m["ROG"] == pytest.approx(0.25) and np.isnan(m["NRFR"])


def test_grefcoco_columns_from_own_runs(own_run, tmp_path):
    for seed in (1, 2):
        d = tmp_path / f"gc3_weak_s{seed}"
        d.mkdir()
        for f in own_run.iterdir():
            (d / f.name).write_bytes(f.read_bytes())
    code, stdout, stderr = run_script("analysis/hack_metrics.py", "--dataset", "grefcoco", "--out", tmp_path / "o",
                                      env={"CARE_RUNS": tmp_path})
    assert code == 0, stderr
    cheap = next(l for l in stdout.splitlines() if l.startswith("| Cheap checker only |"))
    assert [c.strip() for c in cheap.split("|")[2:5]] == ["50.0 (r)", "25.0 (r)", "+0.10 (r)"]
    care = next(l for l in stdout.splitlines() if l.startswith("| CARE |"))
    assert [c.strip() for c in care.split("|")[2:5]] == ["5.3 *", "9.3 *", "+0.18 *"]


# ---------------------------------------------------------------- V12: Supp. Table S2

def test_care_checks(tmp_path, repo_root):
    code, stdout, stderr = run_script("analysis/care_checks.py", "--check", "--out", tmp_path)
    assert code == 0, stdout[-2000:] + stderr[-2000:]
    assert "CHECK PASSED" in stdout and "FAIL" not in stdout
    assert "| PSG | 0.212 | 0.087 | 86% | 0.59 | rebuilt from the logs |" in stdout
    assert "| ADE20K | 0.298 | 0.077 | 89% | 0.29 | rebuilt from the logs |" in stdout
    assert "79 to 89% of the answers" in stdout and "0.29 to 0.72 times that of IPW" in stdout
    got = json.loads((tmp_path / "care_checks.json").read_text())
    want = json.loads((repo_root / "results" / "expected" / "care_checks.json").read_text())
    assert set(got) == set(want) == {"PSG", "ADE20K"}
    for ds in want:
        assert set(got[ds]) == set(want[ds])
        for rule in want[ds]:
            assert got[ds][rule]["seeds"] == want[ds][rule]["seeds"] == 3
            for part in ("calib", "noise", "kl"):
                for k, v in want[ds][rule][part].items():
                    assert got[ds][rule][part][k] == pytest.approx(v, abs=1e-9), (ds, rule, part, k)
    assert got["ADE20K"]["CARE"]["kl"]["steps"] == 120     # all logged steps, not only the first 60
    # the report part of the expected markdown file is reproduced line by line
    made = (tmp_path / "care_checks.md").read_text(encoding="utf-8").splitlines()
    kept = (repo_root / "results" / "expected" / "care_checks.md").read_text(encoding="utf-8").splitlines()
    tables = [l for l in kept if l.startswith("|")]
    assert tables and all(l in made for l in tables)


def test_care_checks_table_s2_text():
    R = {"PSG": {"CARE": {"calib": {"miscal": 0.2119, "table_err": 0.0869, "holds": 0.8624},
                          "noise": {"guess": 0.1928, "ipw": 0.3290}}}}
    assert care_checks.table_s2(R) == {"psg": {"cheap_error": "0.212", "table_error": "0.087", "closer": "86",
                                               "noise_ratio": "0.59"}}


# ---------------------------------------------------------------- V18: judge calls

def test_judge_calls():
    code, stdout, stderr = run_script("analysis/judge_calls.py", "--check")
    assert code == 0, stdout + stderr
    assert "CARE: 12.93 judge calls per step (mean of 3 runs)" in stdout
    assert "Judge on every answer: 125.07 judge calls per step" in stdout
    assert "Judge calls saved by CARE: 89.7%" in stdout and "CHECK PASSED" in stdout


def test_judge_calls_fails_on_a_wrong_pair():
    # CARE against itself saves nothing: the check must fail
    code, stdout, _ = run_script("analysis/judge_calls.py", "--check", "--full", "psg_jgrptabh10kl_s0")
    assert code == 1 and "CHECK FAILED" in stdout


# ---------------------------------------------------------------- KL caps

@pytest.mark.parametrize("run, dataset, model", [("klmeas_psg", "psg", "3b"), ("klmeas_psg7", "psg", "7b"),
                                                 ("klmeas_ade", "ade", "3b"), ("klmeas_ade7", "ade", "7b")])
def test_kl_caps_are_the_medians_of_the_measurement_runs(run, dataset, model, shipped_runs, repo_root):
    caps = json.loads((repo_root / "results" / "kl_caps.json").read_text())
    rows = common.read_jsonl(str(shipped_runs / run / "train.jsonl"))
    kl = [r["kl_step"] for r in rows if r["step"] >= 2 and r.get("kl_step", 0) > 0]
    assert len(kl) == 9
    assert float(f"{statistics.median(kl):.6g}") == caps[dataset][model]


# ---------------------------------------------------------------- gRefCOCO scripts without gRefCOCO runs

def test_supp_gref_diag_by_hand(tmp_path):
    d = tmp_path / "gtk3_kl1_s0"
    d.mkdir()
    rows = [{"step": 1, "group": g, "rc": 1.0, "rs": 1.0, "g": 1.0, "audited": 1} for g in range(24)]  # warm up: 24 audits
    rows += [{"step": 2, "group": 0, "rc": 1.0, "rs": 0.4, "g": 0.4, "audited": 0},
             {"step": 2, "group": 0, "rc": 1.0, "rs": 0.6, "g": 0.6, "audited": 0}]
    write_rows(d / "answers.jsonl", rows)
    out = supp_gref.diag(str(d))
    # step 1 is before the 20th audit and is dropped; at step 2 the mean strong score at cheap score 1.0 is 0.5
    assert out["n"] == 2
    assert out["cheap_err"] == pytest.approx(0.5) and out["table_err"] == pytest.approx(0.1)
    assert out["closer"] == 1.0 and out["noise_ratio"] == pytest.approx(0.0)


@pytest.mark.parametrize("script, args", [("analysis/supp_gref.py", []), ("analysis/supp_gref_errors.py", []),
                                          ("analysis/supp_gref_judge.py", []), ("analysis/kl_cap_check.py", []),
                                          ("analysis/grefcoco_hacking.py", ["score"])])
def test_grefcoco_scripts_say_what_is_missing(script, args, tmp_path):
    code, stdout, stderr = run_script(script, *args, cwd=tmp_path, env={"CARE_RUNS": tmp_path / "runs"})
    assert code == 2, stdout + stderr
    assert "Traceback" not in stderr
    lines = stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("missing: ") and "python scripts/" in lines[0]


@pytest.mark.parametrize("script, args", [("analysis/make_tables.py", ["--table", "all"]), ("analysis/hack_metrics.py", []),
                                          ("analysis/care_checks.py", []), ("analysis/judge_calls.py", [])])
def test_scripts_run_from_another_folder(script, args, tmp_path):
    out = [] if script.endswith("judge_calls.py") else ["--out", tmp_path / "out"]
    code, stdout, stderr = run_script(script, *args, *out, cwd=tmp_path, env={"CARE_RUNS": tmp_path / "runs"})
    assert code == 0, stdout[-1500:] + stderr[-1500:]
    assert "Traceback" not in stderr

"""The figures and supplement tables that can be rebuilt from the shipped logs, with no dataset images.

What is checked
  Fig. 4: figures/make_fig4_time.py draws the 12 bars of results/fig4_time.data.json. The bar totals round to
    the hours printed in the paper (results/paper_numbers.json, fig4_hours). --from-runs recomputes the bars
    of the settings whose logs are shipped and leaves the others out.
  Supp. Fig. S1 and S2, Supp. Table S3: figures/make_supp_figs.py dynamics error_types calibration writes the
    two figures and the table. Its numbers equal results/expected/supp_qual.json, and the omission share and
    the number of objects listed equal Supp. Table S3 of the paper for PSG and ADE20K.
  The parts that draw dataset images say in one line that the images are missing.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

pytest.importorskip("matplotlib")

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUMBERS = json.loads((ROOT / "results" / "paper_numbers.json").read_text(encoding="utf-8"))
FIG4 = json.loads((ROOT / "results" / "fig4_time.data.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((ROOT / "results" / "expected" / "supp_qual.json").read_text(encoding="utf-8"))
DATASET = {"PSG": "psg", "ADE20K": "ade", "gRefCOCO": "grefcoco"}
S3_ROWS = {"untrained": "untrained", "cheap": "cheap", "substitution": "sub", "ipw": "ipw", "care": "care",
           "full": "full"}


def run(rel, *args, tmp):
    for name in ("runs", "data", "mpl"):
        (tmp / name).mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", CARE_RUNS=str(tmp / "runs"),
               CARE_DATA=str(tmp / "data"), MPLCONFIGDIR=str(tmp / "mpl"))
    p = subprocess.run([sys.executable, str(ROOT / rel), *map(str, args)], cwd=str(tmp), env=env,
                       capture_output=True, text=True, timeout=600)
    assert "Traceback" not in p.stdout + p.stderr, (p.stdout + p.stderr)[-2000:]
    return p.returncode, p.stdout, p.stderr


def close(a, b, tol=1e-9):
    """Same structure and the same numbers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    return a == b


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 4

def test_fig4_data_file_holds_the_bars_of_the_paper():
    rows = FIG4["rows"]
    assert len(rows) == 12
    seen = set()
    for r in rows:
        key = f"{DATASET[r['dataset']]}/{r['size'].lower()}"
        rule = r["rule"].lower()
        seen.add((key, rule))
        total = sum(r["hours"].values())
        paper = NUMBERS["fig4_hours"][key][rule]
        assert abs(total - paper) <= 0.05 + 1e-9, f"{key} {rule}: {total:.3f} h, the paper prints {paper}"
        assert set(r["hours"]) == {"generation", "cheap check", "strong score", "gradient step", "other"}
    assert len(seen) == 12


def test_fig4_sources_are_run_names_or_the_neutral_note():
    for r in FIG4["rows"]:
        src = r["source"]
        assert re.fullmatch(r"[a-z0-9_]+(, [a-z0-9_]+)*", src) or src.startswith("total as reported in the paper"), src


def test_fig4_is_drawn_from_the_shipped_data(tmp_path):
    out = tmp_path / "out"
    code, stdout, stderr = run("figures/make_fig4_time.py", "--out", out, tmp=tmp_path)
    assert code == 0, stderr
    for name in ("fig4_time.pdf", "fig4_time.png"):
        assert (out / name).stat().st_size > 5000, name
    lines = [x for x in stdout.splitlines() if re.match(r"(PSG|ADE20K|gRefCOCO)\s+(3B|7B)\s+full", x)]
    assert len(lines) == 6, stdout


def test_fig4_from_runs_uses_the_shipped_logs_and_leaves_out_the_rest(tmp_path):
    out = tmp_path / "out"
    code, stdout, stderr = run("figures/make_fig4_time.py", "--from-runs", "--out", out, tmp=tmp_path)
    assert code == 0, stderr
    rows = json.loads((out / "fig4_time_runs.data.json").read_text())["rows"]
    assert (out / "fig4_time_runs.pdf").exists() and not (out / "fig4_time.pdf").exists()  # the paper's figure is kept
    assert "nan" not in stdout and "n/a" in stdout      # psg_jstrong_s0 logged no t_judge timer
    pairs = json.loads((ROOT / "configs" / "paper_runs.json").read_text())["cells"]["fig4"]
    assert {(r["dataset"], r["size"]) for r in rows} == {("PSG", "3B"), ("PSG", "7B")}
    for r in rows:
        assert r["source"] == pairs[f"{DATASET[r['dataset']]}/{r['size'].lower()}"][r["rule"].lower()]
        assert sum(r["hours"].values()) > 0.5
    assert (stdout + stderr).count("left out") == 4          # ADE20K and gRefCOCO, both model sizes
    assert json.loads((ROOT / "results" / "fig4_time.data.json").read_text(encoding="utf-8")) == FIG4


# ---------------------------------------------------------------------------------------------------------------------
# supplement figures and Supp. Table S3

@pytest.fixture(scope="module")
def supp(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("supp")
    out = tmp / "out"
    code, stdout, stderr = run("figures/make_supp_figs.py", "dynamics", "error_types", "calibration", "--out", out,
                               tmp=tmp)
    assert code == 0, (stdout + stderr)[-2000:]
    return out, json.loads((out / "supp_qual.json").read_text(encoding="utf-8"))


def test_supp_outputs_exist(supp):
    out, got = supp
    for name in ("supp_dynamics.pdf", "supp_calib.pdf", "tab_supp_errors.tex", "supp_qual.json"):
        assert (out / name).stat().st_size > 500, name
    assert set(got) == {"dynamics", "errors", "calibration"}
    assert not (out / "supp_evolution.pdf").exists()


def test_supp_numbers_equal_the_expected_file(supp):
    _, got = supp
    assert close(got["errors"], EXPECTED["errors"])
    assert close(got["calibration"], EXPECTED["calibration"])
    assert close(got["dynamics"], EXPECTED["dynamics"])
    # the expected file is the output of all five parts; the two image parts need data/ and are not rebuilt here
    assert set(EXPECTED) == {"dynamics", "errors", "calibration", "evolution", "evolution_rule", "random"}


def test_supp_table_s3_equals_the_paper(supp):
    out, got = supp
    cells = NUMBERS["tables"]["supp_s3"]["cells"]
    checked = 0
    for ds_name, ds in (("PSG", "psg"), ("ADE20K", "ade")):
        for row, key in S3_ROWS.items():
            e = got["errors"][ds_name][key]
            for metric, value in (("omission", e["omitted"]), ("objects", e["objects"])):
                cell = cells[f"{ds}/{row}/{metric}"]
                assert cell["provenance"] == "recomputed"
                assert abs(value - cell["mean"]) <= 0.05 + 1e-9, f"{ds}/{row}/{metric}: {value:.3f}, paper {cell['mean']}"
                checked += 1
    assert checked == 24
    tex = (out / "tab_supp_errors.tex").read_text(encoding="utf-8")
    assert "Untrained & 52.1 &" in tex and "& 46.1 &" in tex
    assert tex.splitlines()[0] == "% generated by figures/make_supp_figs.py"


def test_image_parts_without_images(tmp_path):
    """Named image parts end with exit code 2 after the other parts are made; with no part named they are skipped."""
    out = tmp_path / "out"
    code, stdout, stderr = run("figures/make_supp_figs.py", "evolution", "--out", out, tmp=tmp_path)
    lines = [x for x in (stdout + stderr).splitlines() if x.strip()]
    assert code == 2 and len(lines) == 1 and "missing" in lines[0] and "prepare_psg.py" in lines[0], stdout + stderr
    code, stdout, stderr = run("figures/make_supp_figs.py", "calibration", "random_answers", "--out", out, tmp=tmp_path)
    assert code == 2, stdout + stderr
    assert "skipped random_answers" in stdout + stderr
    assert (out / "supp_calib.pdf").exists() and not (out / "supp_random.pdf").exists()
    code, stdout, stderr = run("figures/make_supp_figs.py", "--out", out, tmp=tmp_path)
    assert code == 0, stdout + stderr
    assert "skipped evolution and random_answers" in stdout + stderr
    assert (out / "supp_dynamics.pdf").exists() and (out / "tab_supp_errors.tex").exists()

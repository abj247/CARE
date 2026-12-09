"""Tables 2 and 3 from the shipped logs (analysis/make_tables.py). CPU only, no datasets.

The script is run as a user would run it, and its functions are also called directly. The expected numbers
below are the ones printed in the paper.
"""
import copy
import json
import re
from fractions import Fraction

import pytest

from analysis import common, make_tables
from conftest import run_script

SCRIPT = "analysis/make_tables.py"

# Cells of the paper that the shipped logs rebuild: cell id -> text in the paper
TABLE2 = {
    "psg/3b/untrained": "0.575", "psg/3b/cheap": "0.703 ± 0.004", "psg/3b/full": "0.829 ± 0.006",
    "psg/3b/audited_only": "0.761 ± 0.031", "psg/3b/substitution": "0.706 ± 0.008", "psg/3b/ipw": "0.799 ± 0.015",
    "psg/3b/care": "0.791 ± 0.003",
    "ade/3b/untrained": "0.296", "ade/3b/cheap": "0.522 ± 0.006", "ade/3b/full": "0.631 ± 0.013",
    "ade/3b/audited_only": "0.501 ± 0.041", "ade/3b/substitution": "0.524 ± 0.003", "ade/3b/ipw": "0.459 ± 0.064",
    "ade/3b/care": "0.532 ± 0.040",
    "psg/7b/care": "0.844 ± 0.004", "ade/7b/ipw": "0.642 ± 0.017", "ade/7b/care": "0.645 ± 0.010",
}
TABLE3 = {"psg/3b/care": "0.790 ± 0.007"}
# Shipped single seeds of cells whose other seeds are not part of the release: run -> value
SEEDS = {"q7_labonly10xb_s0": "0.831", "ade7_labonly10xb_s0": "0.616", "psg7j_strong_s0": "0.832",
         "psg7j_grpsub10xb_s0": "0.725", "psg7j_grpipw10xb_s0": "0.839", "psg7j_grptabh10kl_s0": "0.840"}


@pytest.fixture(scope="module")
def checked(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables")
    code, stdout, stderr = run_script(SCRIPT, "--table", "all", "--check", "--out", out)
    return code, stdout, stderr, out


def ok_cells(stdout, table):
    """{cell id: value text} of the lines "ok  <table> <cell id> <value> paper <value> ..."."""
    found = {}
    for line in stdout.splitlines():
        m = re.match(rf"ok\s+{table} (\S+)\s+(\d\.\d{{3}}(?: ± \d\.\d{{3}})?)\s+paper\s+(\d\.\d{{3}}(?: ± \d\.\d{{3}})?)", line)
        if m:
            assert m.group(2) == m.group(3), line
            found[m.group(1)] = m.group(2)
    return found


def test_check_passes(checked):
    code, stdout, stderr, _ = checked
    assert code == 0, stdout[-2000:] + stderr[-2000:]
    assert "CHECK PASSED" in stdout
    assert not [line for line in stdout.splitlines() if line.startswith("FAIL")]
    assert "Traceback" not in stderr


def test_table2_cells_equal_the_paper(checked):
    assert ok_cells(checked[1], "table2") == TABLE2


def test_table3_cells_equal_the_paper(checked):
    assert ok_cells(checked[1], "table3") == TABLE3


def test_shipped_single_seeds_equal_the_paper(checked):
    found = dict(re.findall(r"^ok seed\s+table\d \S+\s+(\S+) (\d\.\d{3})  paper seed value", checked[1], flags=re.M))
    assert found == SEEDS


def test_gains_equal_the_paper(checked):
    got = {(t, k): int(v) for t, k, v in
           re.findall(r"^ok\s+(table\d) gain recovered,? (\S+)\s+(-?\d+)%", checked[1], flags=re.M)}
    assert got == {("table2", "psg/3b"): 70, ("table2", "psg/7b"): 95, ("table2", "ade/3b"): 9,
                   ("table2", "ade/7b"): 82, ("table2", "grefcoco/3b"): 81, ("table2", "grefcoco/7b"): 89,
                   ("table2", "average"): 69, ("table3", "psg/3b"): 65, ("table3", "ade/3b"): 63}


def test_gains_the_paper_does_not_print_are_labelled(checked):
    stdout = checked[1]
    line = [x for x in stdout.splitlines() if "gain recovered ade/7b" in x]
    assert len(line) == 1 and line[0].endswith("82%  expected 82% (from the table cells, not quoted in the paper)")
    assert "The paper quotes the gain of PSG 3B, ADE20K 3B. The other entries of the gain row" in stdout
    # the two gRefCOCO cells whose run family is inferred say so next to their rerun command
    for stem in ("gc3j_strong", "gc7j_strong"):
        ref = [x for x in stdout.splitlines() if x.startswith("reference") and stem + "_s0" in x]
        assert len(ref) == 1 and "run family inferred" in ref[0]


def test_reference_cells_are_named_with_a_rerun_command(checked):
    stdout = checked[1]
    line = next(l for l in stdout.splitlines() if l.startswith("reference  table2 grefcoco/3b/care"))
    assert "0.525 ± 0.026" in line and "not recomputed" in line
    assert "python scripts/launch.py name $r" in line and "gtk3_kl1_s0 gtk3_kl1_s1 gtk3_kl1_s2" in line
    # every cell that is not rebuilt is listed, none silently
    numbers = common.paper_numbers()["tables"]
    for table in ("table2", "table3"):
        for cid, cell in numbers[table]["cells"].items():
            if cell["provenance"] != "recomputed":
                assert re.search(rf"^(reference|partly)\s+{table} {re.escape(cid)} ", stdout, flags=re.M), (table, cid)


def test_every_recomputed_cell_of_the_paper_is_checked(checked):
    numbers = common.paper_numbers()["tables"]
    for table, want in (("table2", TABLE2), ("table3", TABLE3)):
        recomputed = {cid for cid, c in numbers[table]["cells"].items() if c["provenance"] == "recomputed"}
        assert recomputed == set(want)


def test_output_files(checked):
    out = checked[3]
    for name in ("tab_main.md", "tab_main.tex", "tab_judge.md", "tab_judge.tex"):
        assert (out / name).stat().st_size > 0
    tex = (out / "tab_main.tex").read_text(encoding="utf-8")
    rows = [l.split(" & ")[0] for l in tex.splitlines() if " & " in l and l.rstrip().endswith("\\\\")]
    assert rows[2:] == ["Untrained model", "Cheap checker only", "Strong score, every answer",
                        "Strong score, audited only", "Substitution", "IPW", "\\textbf{CARE}",
                        "Gain recovered by CARE (\\%)"]
    assert "0.791\\,{\\scriptsize$\\pm$\\,0.003}" in tex
    md = (out / "tab_judge.md").read_text(encoding="utf-8")
    assert "| CARE | 0.790 ± 0.007 |" in md


def test_gain_is_rounded_half_up_from_rounded_cells():
    # ADE20K 3B with the judge: (0.587 - 0.522) / (0.626 - 0.522) is exactly 62.5 percent, printed as 63
    g = make_tables.gain(0.522, 0.626, 0.587)
    assert g == Fraction(125, 2) and make_tables.half_up(g) == 63
    assert make_tables.half_up(make_tables.gain(0.703, 0.837, 0.790)) == 65
    assert make_tables.half_up(make_tables.gain(0.5, 0.6, 0.45)) == -50
    assert make_tables.gain(0.5, 0.5, 0.6) is None and make_tables.gain(None, 0.5, 0.6) is None
    assert make_tables.half_up(None) is None


def test_check_fails_when_a_number_differs():
    cfg, numbers = common.paper_runs(), copy.deepcopy(common.paper_numbers())
    numbers["tables"]["table2"]["cells"]["psg/3b/care"]["mean"] = 0.792
    _, cells, gains, average = make_tables.build_table("main", cfg, numbers, own=False, shipped=True, any_seeds=False)
    lines, bad = make_tables.check_cells(cells)
    assert bad == 1 and [l for l in lines if l.startswith("FAIL")][0].split()[2] == "psg/3b/care"
    numbers = copy.deepcopy(common.paper_numbers())
    numbers["gains"]["table2"]["psg/3b"] = 71
    _, cells, gains, average = make_tables.build_table("main", cfg, numbers, own=False, shipped=True, any_seeds=False)
    assert make_tables.check_gains("table2", gains, average, numbers)[1] == 1


def fake_run(folder, rs60, rs0=0.3):
    folder.mkdir(parents=True)
    (folder / "eval.jsonl").write_text(json.dumps({"step": 0, "rs": rs0}) + "\n" + json.dumps({"step": 60, "rs": rs60}) + "\n")


def test_own_runs_replace_reference_cells(tmp_path):
    runs = tmp_path / "runs"
    for seed, rs in enumerate((0.5, 0.6, 0.7)):
        fake_run(runs / f"gtk3_kl1_s{seed}", rs)
    fake_run(runs / "gc7_weak_s1", 0.4)            # one of three seeds: not enough for the cell
    env = {"CARE_RUNS": runs}
    code, stdout, stderr = run_script(SCRIPT, "--table", "main", "--format", "md", "--out", tmp_path / "o", env=env)
    assert code == 0, stderr
    care = next(l for l in stdout.splitlines() if l.startswith("| CARE |"))
    cheap = next(l for l in stdout.splitlines() if l.startswith("| Cheap checker only |"))
    assert care.split("|")[6].strip() == "0.600 ± 0.100 (r)"
    assert cheap.split("|")[7].strip() == "0.395 ± 0.021 *"
    assert not (tmp_path / "o" / "tab_main.tex").exists()
    # --any-seeds builds the cell from the one seed and says so
    code, stdout, _ = run_script(SCRIPT, "--table", "main", "--any-seeds", "--out", tmp_path / "o", env=env)
    cheap = next(l for l in stdout.splitlines() if l.startswith("| Cheap checker only |"))
    assert code == 0 and cheap.split("|")[7].strip() == "0.400 (r) (1/3 seeds)"
    # --check ignores own runs: it verifies the release
    code, stdout, _ = run_script(SCRIPT, "--table", "main", "--check", "--out", tmp_path / "o", env=env)
    care = next(l for l in stdout.splitlines() if l.startswith("| CARE |"))
    assert code == 0 and care.split("|")[6].strip() == "0.525 ± 0.026 *"


def test_shipped_runs_of_reference_cells_are_not_used_as_the_paper_value():
    # logs of q7_grpsub10_s0-2 are shipped, but they are other runs than the ones behind the paper's 0.714
    cfg, numbers = common.paper_runs(), common.paper_numbers()
    cell = make_tables.build_cell("table2", "psg/7b/substitution", cfg, numbers, own=False, shipped=True, any_seeds=False)
    assert cell["source"] == "paper" and cell["mean"] == 0.714
    assert len(cell["side"]) == 3 and f"{sum(v for _, _, v in cell['side']) / 3:.3f}" == "0.721"


def test_per_seed_listing(tmp_path):
    code, stdout, _ = run_script(SCRIPT, "--table", "judge", "--per-seed", "--format", "md", "--out", tmp_path)
    assert code == 0
    assert re.search(r"psg_jgrptabh10kl_s1\s+step 60\s+0\.797\s+shipped", stdout)
    assert re.search(r"psg7j_strong_s0\s+step 60\s+0\.832\s+shipped\s+paper seed value 0\.832", stdout)
    assert re.search(r"psg7j_strong_s1\s+step 60\s+-\s+no log\s+paper seed value 0\.833", stdout)

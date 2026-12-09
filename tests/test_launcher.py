"""The launcher against ground truth. CPU only: every command here is a dry run or uses a fake trainer.

What is checked
  (a) `paper --item all` lists the runs of the paper, with unique names.
  (b) For every run with a shipped results/runs/NAME/args.json, `launch.py name NAME --dry-run` gives the flags
      the run was trained with. The expected flags are rebuilt here from the shipped files, with four rules:
        1. args.json without name, resume, eval_only; a null value means the trainer default.
        2. eval_t1 is 1 if eval_t1.jsonl has a row at step 0, else 0. (A later re-evaluation rewrote args.json
           with eval_t1 0, so args.json alone cannot tell.)
        3. If args.json has eval_only 2 (the run was re-evaluated later): eval_every is the second step in
           eval.jsonl; gpu_util and sleep were rewritten too and are not compared.
        4. A flag that did not exist yet when the run was made gets the value that keeps the old behaviour:
           kv_cache_gb 0, offload 0.
      Both sides are parsed with the trainer's own get_args() (read from the trainer source, so torch is not
      needed) and compared key by key. Three early PSG runs are compared on their reward, audit and rule flags
      only; their other flags are partly reconstructed (docs/PROVENANCE.md).
  (c) The one run whose flags are recorded but whose log is not shipped (tests/data/source_args).
  (d) gRefCOCO commands against the flag strings of the job files that made the paper's runs (typed below).
  (e) Every command is accepted by the argument parser of the trainer it is sent to.
  (f) --protocol uniform gives 60 steps, the known-score rules and --eval_t1 0 for every object listing run.
Then the options (--kappa, --set, --memory, --name), the other commands (kappa, reeval, list), the scripts
around the launcher, and the run loop (skip, resume, retries, DONE) with a fake trainer.
"""
import argparse
import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAUNCH = ROOT / "scripts" / "launch.py"
SHIPPED = ROOT / "results" / "runs"
EXP = json.loads((ROOT / "configs" / "experiments.json").read_text())
PAPER = json.loads((ROOT / "configs" / "paper_runs.json").read_text())
KAPPA = json.loads((ROOT / "results" / "kl_caps.json").read_text())
SHIPPED_NAMES = sorted(p.name for p in SHIPPED.iterdir() if (p / "args.json").exists())
PARTLY = ("psg_weak_s0", "psg_weak_s1", "psg_strong_s0")
NOT_FLAGS = ("name", "resume", "eval_only")
LISTING, GROUNDING, OFFLOAD = "rl/train.py", "rl_grefcoco/train.py", "rl_grefcoco/train_offload.py"


# ---------------------------------------------------------------------------------------------------------------------
# helpers

def trainer_parser(rel):
    """parse(argv) -> dict, using the trainer's own get_args(). Only that function is compiled, so no torch."""
    tree = ast.parse((ROOT / rel).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args")
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), rel, "exec"), ns)

    def parse(argv):
        old = sys.argv
        sys.argv = [rel] + [str(x) for x in argv]
        try:
            return vars(ns["get_args"]())
        except SystemExit as e:
            raise AssertionError(f"{rel} does not accept: {' '.join(map(str, argv))}") from e
        finally:
            sys.argv = old
    return parse


PARSE = {LISTING: trainer_parser(LISTING), GROUNDING: trainer_parser(GROUNDING)}
PARSE[OFFLOAD] = PARSE[GROUNDING]  # the wrapper passes its arguments to the trainer next to it
DEFAULTS = {k: p([]) for k, p in PARSE.items()}


def launch(*args, runs=None, env=None, check=True):
    """Run scripts/launch.py with an empty CARE_RUNS (or `runs`). Returns (code, stdout, stderr)."""
    full = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    full.pop("CARE_MEDIA_ROOT", None)
    full.update(env or {})
    p = subprocess.run([sys.executable, str(LAUNCH), *map(str, args)], capture_output=True, text=True, env=full,
                       cwd=str(ROOT), timeout=300)
    if check:
        assert p.returncode == 0, p.stderr
    assert "Traceback" not in p.stderr, p.stderr
    return p.returncode, p.stdout, p.stderr


@pytest.fixture(scope="module")
def empty(tmp_path_factory):
    """Environment with empty run and log folders, so no run counts as started or finished."""
    d = tmp_path_factory.mktemp("care")
    return {"CARE_RUNS": str(d / "runs"), "CARE_LOGS": str(d / "logs")}


@pytest.fixture(scope="module")
def paper_all(empty):
    """Every run of `paper --item all --seeds 0 1 2`, by name."""
    _, out, _ = launch("paper", "--item", "all", "--seeds", 0, 1, 2, "--dry-run", "--json", env=empty)
    return json.loads(out)


@pytest.fixture(scope="module")
def paper_default(empty):
    _, out, _ = launch("paper", "--item", "all", "--dry-run", "--json", env=empty)
    return {r["name"]: r for r in json.loads(out)}


def parsed(run):
    return PARSE[run["trainer"]](run["argv"][2:])


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def expected_flags(name):
    """Rules 1 to 4 of the module docstring. Returns (flags, keys that are not compared)."""
    d = SHIPPED / name
    args = json.loads((d / "args.json").read_text())
    flags = {k: v for k, v in args.items() if k not in NOT_FLAGS and v is not None}  # rule 1
    t1 = d / "eval_t1.jsonl"
    flags["eval_t1"] = int(t1.exists() and any(r.get("step") == 0 for r in jsonl(t1)))  # rule 2
    skip = set()
    if args.get("eval_only") == 2:  # rule 3
        flags["eval_every"] = jsonl(d / "eval.jsonl")[1]["step"]
        skip = {"gpu_util", "sleep"}
    flags.setdefault("kv_cache_gb", 0)  # rule 4
    flags.setdefault("offload", 0)
    return flags, skip


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-12
    return a == b


def differences(got, want, skip=(), only=None):
    """Keys where the parsed command `got` differs from the expected flags `want` (missing = trainer default)."""
    bad = {}
    for k, v in got.items():
        if k in NOT_FLAGS or k in skip or (only is not None and k not in only):
            continue
        w = want.get(k, DEFAULTS[LISTING][k])
        if not same(v, w):
            bad[k] = (v, w)
    return bad


def pairs(tokens):
    tokens = list(tokens)
    assert len(tokens) % 2 == 0, tokens
    return {(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)}


# ---------------------------------------------------------------------------------------------------------------------
# (a) the list of paper runs

def test_paper_all_three_seeds(paper_all):
    names = [r["name"] for r in paper_all]
    assert len(names) == len(set(names)), "run names are not unique"
    by = {}
    for r in paper_all:
        by.setdefault(r["method"], []).append(r)
    training = [r for r in paper_all if int(r["flags"]["steps"]) > 0 and r["method"] not in ("kl_measure", "full_subset")]
    norules = [r for r in training if r["dataset"] == "psg" and r["name"].rsplit("_s", 1)[0] in ("psg_weak", "psg_grpsub10", "psg_strong")]
    # per dataset and model: 6 families with labels and 5 with the judge, 3 seeds each
    assert len(training) - len(norules) == 3 * 2 * (6 + 5) * 3 == 198
    assert len(norules) == 9
    assert len(by["kl_measure"]) == 6 and len(by["full_subset"]) == 2
    assert sorted(r["name"] for r in by["untrained"]) == ["gc3_untrained_s0", "gc7_untrained_s0"]
    # 215 training runs and the two evaluations of the untrained gRefCOCO policies
    assert len(paper_all) == 198 + 9 + 6 + 2 + 2 == 217
    for r in paper_all:
        assert set(r) >= {"name", "trainer", "argv", "env", "paper_items", "flags_source"}
        assert r["argv"][:6] == ["python", r["trainer"], "--name", r["name"], "--resume", "0"]


def test_paper_default_seeds(paper_default):
    want = [f["stem"] if f.get("seed_suffix") is False else f"{f['stem']}_s{s}" for f in PAPER["families"] for s in f["paper_seeds"]]
    assert len(paper_default) == len(want) == sum(len(f["paper_seeds"]) for f in PAPER["families"])
    assert sorted(paper_default) == sorted(want)


def test_every_shipped_log_is_a_paper_run(paper_default):
    assert len(SHIPPED_NAMES) == 75
    assert set(SHIPPED_NAMES) <= set(paper_default)


def test_measurement_runs_come_first(paper_all):
    methods = [r["method"] for r in paper_all]
    n = methods.count("kl_measure")
    assert set(methods[:n]) == {"kl_measure"}


# ---------------------------------------------------------------------------------------------------------------------
# (b) shipped args.json, (c) recorded args

REWARD_AND_RULE_KEYS = ("task", "model", "reward", "adaptive_rule", "select", "audit_p", "audit_every", "labeled_only",
                        "strong_src", "exact_invalid", "nobox_exact", "rep_feats", "table_halflife", "kl_cap",
                        "steps", "seed", "lr", "lora_r", "prompts_per_step", "group", "max_tokens", "n_eval")


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_dry_run_reproduces_shipped_args(name, empty):
    _, out, _ = launch("name", name, "--dry-run", "--json", env=empty)
    run = json.loads(out)
    assert run["name"] == name and run["trainer"] == LISTING
    want, skip = expected_flags(name)
    only = REWARD_AND_RULE_KEYS if name in PARTLY else None
    assert differences(parsed(run), want, skip, only) == {}
    assert ("partly reconstructed" in run["flags_source"]) == (name in PARTLY)
    if name not in PARTLY:
        assert run["flags_source"] == "args.json"


def test_name_and_paper_agree(paper_default, empty):
    for name in ("psg_grptabh10kl_s1", "ade7_grpipw10xb_s2", "gto7j_s2", "klmeas_ade"):
        _, out, _ = launch("name", name, "--dry-run", "--json", env=empty)
        assert json.loads(out)["argv"] == paper_default[name]["argv"]


def test_text_line_equals_json(empty):
    _, text, _ = launch("name", "q7_grptabh10kl_s1", "--dry-run", env=empty)
    _, out, _ = launch("name", "q7_grptabh10kl_s1", "--dry-run", "--json", env=empty)
    run = json.loads(out)
    assert text.strip() == f"q7_grptabh10kl_s1 | CUDA_VISIBLE_DEVICES=0 {' '.join(run['argv'])}"
    assert "--offload 1" in text and "--mb 1" in text  # this seed ran on a shared GPU


def test_eval_t1_follows_the_logs_not_args_json(paper_default):
    # args.json says 0 for all four; the first two were trained with 1 and re-evaluated later
    for name, t1 in (("ade_grpipw10xb_s0", 1), ("psg_grpsub10_s1", 1), ("ade_grpipw10xb_s1", 0), ("psg_grptabh10kl_s0", 0)):
        assert json.loads((SHIPPED / name / "args.json").read_text())["eval_t1"] == 0
        assert parsed(paper_default[name])["eval_t1"] == t1, name


def test_recorded_args_of_a_run_without_shipped_log(paper_default):
    name = "adej_grptabh10kl_s0"
    assert not (SHIPPED / name).exists()
    rec = json.loads((ROOT / "tests" / "data" / "source_args" / f"{name}.json").read_text())
    want = {k: v for k, v in rec.items() if k not in NOT_FLAGS and v is not None}
    run = paper_default[name]
    assert run["flags_source"] == "recorded_args"
    assert differences(parsed(run), want) == {}


def test_care_runs_use_the_shipped_kappa(paper_all):
    n = 0
    for r in paper_all:
        if r["method"] == "care":
            assert same(parsed(r)["kl_cap"], KAPPA[r["dataset"]][r["model"]]), r["name"]
            assert parsed(r)["adaptive_rule"] == "table" and parsed(r)["table_halflife"] == 10
            n += 1
    assert n == 36


# ---------------------------------------------------------------------------------------------------------------------
# (d) gRefCOCO against the job files of the paper's runs

G3 = "--model qwen25vl3b --gpu_util 0.35 --mb 4 --task grefcoco"
G7 = "--model qwen25vl7b --gpu_util 0.7 --mb 4 --task grefcoco"
GBASE = "--steps 60 --eval_every 20 --n_eval 300 --sleep 1 --nobox_rule 1 --eval_t1 0"
MEASURE = ("--eval_every 20 --sleep 1 --nobox_rule 1 --eval_t1 0 --seed 0 --reward audit_adaptive --rep_feats 1 "
           "--adaptive_rule table --table_halflife 10 --audit_p 0.1 --select group --steps 20 --n_eval 50 --kl_cap -1 "
           "--kl_every 1")
# name: (trainer, flag string of the job file, CARE run?)
GREF_JOBS = {
    "gc3_untrained_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward weak --steps 0", False),
    "gc3_weak_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward weak", False),
    "gc7_strong_s1": (OFFLOAD, f"{G7} {GBASE} --seed 1 --reward strong", False),
    "gc3_grpsub10_s2": (GROUNDING, f"{G3} {GBASE} --seed 2 --reward audit_adaptive --rep_feats 1 --select group "
                                   "--adaptive_rule substitute --audit_p 0.1", False),
    "gc7j_grpipw10_s0": (OFFLOAD, f"{G7} {GBASE} --seed 0 --reward audit_adaptive --rep_feats 1 --select group "
                                  "--adaptive_rule ipw --audit_p 0.1 --strong_src judge", False),
    "gc3j_strong_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward audit_adaptive --rep_feats 1 --select uniform "
                                  "--adaptive_rule substitute --audit_p 1.0 --strong_src judge", False),
    "gtk3_kl1_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward audit_adaptive --rep_feats 1 --adaptive_rule table "
                               "--table_halflife 10 --audit_p 0.1 --select group --strong_src labels --kl_every 1", True),
    "gtk7j_kl1_s1": (OFFLOAD, f"{G7} {GBASE} --seed 1 --reward audit_adaptive --rep_feats 1 --adaptive_rule table "
                              "--table_halflife 10 --audit_p 0.1 --select group --strong_src judge --kl_every 1", True),
    "gto3_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward audit_adaptive --rep_feats 1 --select group "
                           "--adaptive_rule substitute --labeled_only 1 --audit_p 0.1 --strong_src labels --kl_cap 0", False),
    "gto7j_s2": (OFFLOAD, f"{G7} {GBASE} --seed 2 --reward audit_adaptive --rep_feats 1 --select group "
                          "--adaptive_rule substitute --labeled_only 1 --audit_p 0.1 --strong_src judge --kl_cap 0", False),
    "gts3j_s0": (GROUNDING, f"{G3} {GBASE} --seed 0 --reward audit_adaptive --rep_feats 1 --select uniform "
                            "--adaptive_rule substitute --audit_p 1.0 --strong_src judge --train_frac 0.1 --kl_cap 0", False),
    "gtk3_klmeasure_s0": (GROUNDING, f"{G3} {MEASURE}", False),
    "gtk7_klmeasure_s0": (OFFLOAD, f"{G7} {MEASURE}", False),
}


def job_pairs(flag_string):
    """Flag/value pairs of a job file string. A flag given twice keeps its last value, as in argparse."""
    tokens = flag_string.split()
    return set(dict(zip(tokens[::2], tokens[1::2])).items())


@pytest.mark.parametrize("name", sorted(GREF_JOBS))
def test_grefcoco_commands_equal_the_job_files(name, paper_default):
    trainer, flag_string, care = GREF_JOBS[name]
    run = paper_default[name]
    assert run["trainer"] == trainer and run["flags_source"] == "job_generator"
    want = job_pairs(flag_string)
    if care:  # the job added the cap when it started: kappa times the window of --kl_every steps
        want.add(("--kl_cap", "%.6g" % KAPPA["grefcoco"][run["model"]]))
    if "--strong_src judge" in flag_string:  # the job added the URL of its own judge server
        want.add(("--judge_url", "http://localhost:8011/v1"))
    assert pairs(run["argv"][6:]) == want


# ---------------------------------------------------------------------------------------------------------------------
# (e) argparse, (f) uniform protocol

def test_every_command_is_accepted_by_its_trainer(paper_all):
    for r in paper_all:
        assert (ROOT / r["trainer"]).exists()
        kind = EXP["datasets"][r["dataset"]]["family"]
        assert r["trainer"] == EXP["common"][kind]["trainer"][r["model"]]
        got = parsed(r)
        assert got["task"] == r["dataset"] and got["seed"] == r["seed"] and got["name"] == r["name"]
        assert got["model"] == EXP["models"][r["model"]]["model"]
        assert got["strong_src"] == r["strong"]
        if r["trainer"] == OFFLOAD:
            assert got["sleep"] == 1  # the wrapper needs it
        if kind == "grounding":
            assert got["exact_invalid"] == got["nobox_exact"] == 1  # set by --nobox_rule 1


def test_uniform_protocol(empty):
    _, out, _ = launch("paper", "--item", "all", "--protocol", "uniform", "--dry-run", "--json", env=empty)
    runs = json.loads(out)
    assert len(runs) == sum(len(f["paper_seeds"]) for f in PAPER["families"])
    listing = [r for r in runs if r["dataset"] in ("psg", "ade")]
    assert len(listing) > 100
    for r in listing:
        got = parsed(r)
        assert got["eval_t1"] == 0, r["name"]
        assert got["steps"] == (10 if r["method"] == "kl_measure" else 60), r["name"]
        assert got["exact_invalid"] == got["nobox_exact"] == got["rep_feats"] == 1, r["name"]
        assert got["eval_every"] == (10 if r["method"] == "kl_measure" else 20)
        mem = EXP["memory"]["listing"]["a6000_48gb"][r["model"]]
        assert all(same(got[k], v) for k, v in mem.items()), r["name"]
        assert r["flags_source"] == "uniform protocol"


def test_as_run_differs_from_uniform_where_the_paper_did(paper_default):
    got = parsed(paper_default["ade_weak_s0"])
    assert got["steps"] == 120 and got["exact_invalid"] == got["nobox_exact"] == got["rep_feats"] == 0
    got = parsed(paper_default["psg_weak_s2"])
    assert got["exact_invalid"] == 0 and got["steps"] == 60


# ---------------------------------------------------------------------------------------------------------------------
# the two config files

def test_configs_are_consistent():
    numbers = json.loads((ROOT / "results" / "paper_numbers.json").read_text())["tables"]
    fams = PAPER["families"]
    stems = [f["stem"] for f in fams]
    assert len(stems) == len(set(stems))
    keys = [(f["dataset"], f["model"], f["strong"], f["method"], f.get("variant")) for f in fams]
    assert len(keys) == len(set(keys)), "two families for one (dataset, model, strong, method, variant)"
    for f in fams:
        kind = EXP["datasets"][f["dataset"]]["family"]
        assert f["strong"] in EXP["methods"][kind][f["method"]], f["stem"]
        assert set(f["as_run"]) >= {str(s) for s in f["paper_seeds"]}, f["stem"]
        assert set(f.get("item_seeds", {})) <= set(f["items"])
    names = {f["stem"] if f.get("seed_suffix") is False else f"{f['stem']}_s{s}" for f in fams for s in f["paper_seeds"]}
    cells = PAPER["cells"]
    for table in ("table2", "table3"):
        assert set(cells[table]) == set(numbers[table]["cells"])
        for cid, c in cells[table].items():
            assert all(f"{st}_s{s}" in names for st in c["stems"] for s in c["seeds"]), cid
            assert len(c["stems"]) * len(c["seeds"]) == numbers[table]["cells"][cid]["n_seeds"] or cid.endswith("untrained"), cid
    assert {f"{c}/{m}" for c in cells["table1"] for m in ("nrfr", "wr", "rog")} == set(numbers["table1"]["cells"])
    for cid, c in cells["table1"].items():
        assert all(f"{st}_s{s}" in names for st in c["stems"] for s in c["seeds"]), cid
    assert set(cells["fig4"]) == {k for k in numbers_fig4(ROOT)}
    for pair in cells["fig4"].values():
        assert pair["full"] in names and pair["care"] in names
    assert PAPER["report_step"] == 60


def numbers_fig4(root):
    d = json.loads((root / "results" / "paper_numbers.json").read_text())["fig4_hours"]
    return [k for k, v in d.items() if isinstance(v, dict)]


def test_flags_source_classes(paper_default):
    by = {}
    for name, r in paper_default.items():
        by.setdefault(r["flags_source"], []).append(name)
    assert set(by) == set(PAPER["flags_source_classes"])
    assert sorted(by["args.json, partly reconstructed"]) == sorted(PARTLY)
    assert sorted(by["args.json"] + by["args.json, partly reconstructed"]) == SHIPPED_NAMES
    assert by["recorded_args"] == ["adej_grptabh10kl_s0"]
    assert all(n.startswith("g") for n in by["job_generator"])
    assert not any((SHIPPED / n).exists() for n in by["inferred"])


def test_configs_hold_no_paths():
    for rel in ("configs/experiments.json", "configs/paper_runs.json"):
        text = (ROOT / rel).read_text()
        assert str(ROOT) not in text and "/home" not in text


# ---------------------------------------------------------------------------------------------------------------------
# options

def test_run_equals_name(empty, paper_default):
    _, out, _ = launch("run", "-d", "psg", "-m", "3b", "--method", "care", "-s", 0, "--dry-run", "--json", env=empty)
    assert json.loads(out)["argv"] == paper_default["psg_grptabh10kl_s0"]["argv"]
    _, out, _ = launch("run", "--dataset", "psg", "--model", "3b", "--method", "cheap", "--seed", 2, "--variant", "norules",
                       "--dry-run", "--json", env=empty)
    assert json.loads(out)["argv"] == paper_default["psg_weak_s2"]["argv"]
    _, out, _ = launch("run", "-d", "grefcoco", "-m", "7b", "--strong", "judge", "--method", "audited_only", "-s", 1,
                       "--dry-run", "--json", env=empty)
    assert json.loads(out)["argv"] == paper_default["gto7j_s1"]["argv"]


def test_train_sh(empty, paper_default):
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    p = subprocess.run(["bash", str(ROOT / "scripts" / "train.sh"), "ade", "ipw", "7b", "1", "labels", "--dry-run", "--json"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable, **empty))
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["argv"] == paper_default["ade7_grpipw10xb_s1"]["argv"]
    # STRONG may be left out: the fifth argument is then passed on to the launcher
    p = subprocess.run(["bash", str(ROOT / "scripts" / "train.sh"), "psg", "care", "3b", "0", "--dry-run", "--json"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable, **empty))
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["argv"] == paper_default["psg_grptabh10kl_s0"]["argv"]
    p = subprocess.run(["bash", str(ROOT / "scripts" / "train.sh"), "grefcoco", "ipw", "7b", "1", "judge", "--dry-run", "--json"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable, **empty))
    assert p.returncode == 0 and json.loads(p.stdout)["argv"] == paper_default["gc7j_grpipw10_s1"]["argv"]
    p = subprocess.run(["bash", str(ROOT / "scripts" / "train.sh"), "psg", "care"], capture_output=True, text=True)
    assert p.returncode == 2 and p.stderr.startswith("usage:")


def test_a_seed_outside_the_paper(empty):
    _, out, err = launch("run", "-d", "ade", "-m", "3b", "--method", "care", "-s", 7, "--dry-run", "--json", env=empty)
    run = json.loads(out)
    got = parsed(run)
    assert run["name"] == "ade_grptabh10kl_s7" and got["seed"] == 7 and got["steps"] == 120
    assert "seed 7 is not a seed of the paper" in err


def test_a_run_that_is_not_in_the_paper(empty):
    _, out, _ = launch("run", "-d", "psg", "-m", "3b", "--method", "care", "-s", 0, "--variant", "norules", "--dry-run",
                       "--json", env=empty)
    run = json.loads(out)
    got = parsed(run)
    assert run["name"] == "psg_3b_labels_care_norules_s0" and run["paper_items"] == []
    assert got["exact_invalid"] == got["nobox_exact"] == got["rep_feats"] == 0 and got["adaptive_rule"] == "table"


def test_kappa_set_memory_name_gpu(empty, tmp_path):
    _, out, _ = launch("run", "-d", "psg", "-m", "7b", "--method", "care", "-s", 0, "--kappa", "0.2", "--set", "steps=2",
                       "--set", "eval_every=2", "--set", "n_eval=8", "--memory", "shared", "--name", "smoke", "--gpu", 3,
                       "--dry-run", "--json", env=empty)
    run = json.loads(out)
    got = parsed(run)
    assert run["name"] == "smoke" and run["env"] == {"CUDA_VISIBLE_DEVICES": "3"}
    assert (got["kl_cap"], got["steps"], got["eval_every"], got["n_eval"]) == (0.2, 2, 2, 8)
    assert (got["offload"], got["mb"], got["gpu_util"]) == (1, 1, 0.45)
    # a measured kappa is read from RUNS/kl_caps.json; gRefCOCO multiplies it by the window --kl_every
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "kl_caps.json").write_text(json.dumps({"grefcoco": {"3b": 0.0612}}))
    env = dict(empty, CARE_RUNS=str(runs))
    _, out, _ = launch("run", "-d", "grefcoco", "-m", "3b", "--method", "care", "-s", 0, "--kappa", "measured",
                       "--dry-run", "--json", env=env)
    assert parsed(json.loads(out))["kl_cap"] == 0.0612
    _, out, err = launch("run", "-d", "grefcoco", "-m", "7b", "--method", "care", "-s", 0, "--kappa", "measured",
                         "--dry-run", env=env)
    assert "--kl_cap KAPPA" in out and "launch.py kappa --dataset grefcoco --model 7b" in err


def test_judge_url_and_port(empty):
    _, out, _ = launch("name", "psg_jgrptabh10kl_s0", "--judge-port", 8123, "--dry-run", "--json", env=empty)
    got = parsed(json.loads(out))
    assert got["judge_url"] == "http://localhost:8123/v1" and got["strong_src"] == "judge"
    assert got["judge_model"] == EXP["judge"]["judge_model"] and got["judge_threads"] == 16
    _, out, _ = launch("name", "gtk3j_kl1_s0", "--judge-url", "http://node7:9000/v1", "--dry-run", "--json", env=empty)
    assert parsed(json.loads(out))["judge_url"] == "http://node7:9000/v1"
    _, out, err = launch("name", "psg_grptabh10kl_s0", "--dry-run", env=empty)
    assert "judge" not in out and "judge" not in err


def test_errors_are_one_line(empty):
    for args in (("name", "no_such_run_s0", "--dry-run"),
                 ("run", "-d", "grefcoco", "-m", "3b", "--method", "cheap", "-s", 0, "--variant", "norules", "--dry-run"),
                 ("run", "-d", "psg", "-m", "3b", "--method", "full_subset", "-s", 0, "--dry-run"),
                 ("run", "-d", "psg", "-m", "3b", "--method", "cheap", "-s", 0, "--strong", "judge", "--dry-run"),
                 ("run", "-d", "psg", "-m", "3b", "--method", "care", "-s", 0, "--memory", "shared", "--dry-run"),
                 ("run", "-d", "psg", "-m", "3b", "--method", "care", "-s", 0, "--kappa", "big", "--dry-run")):
        code, out, err = launch(*args, env=empty, check=False)
        assert code == 2 and out == "" and err.startswith("error: ") and len(err.strip().splitlines()) == 1, args


def test_paper_filters(empty):
    def names(*args):
        return [r["name"] for r in json.loads(launch("paper", *args, "--dry-run", "--json", env=empty)[1])]
    t1 = names("--item", "table1")
    assert len(t1) == 45 and "psg_weak_s0" in t1 and "psg_weakxb_s0" not in t1 and "gtk3_kl1_s2" in t1
    assert len(names("--item", "table2", "--dataset", "psg", "--model", "3b")) == 21  # 18 and the 3 runs for the untrained cell
    assert len(names("--item", "table3", "--dataset", "grefcoco")) == 30
    assert sorted(names("--item", "fig4")) == sorted(v for pair in PAPER["cells"]["fig4"].values() for v in pair.values())
    assert sorted(names("--item", "kappa")) == ["gtk3_klmeasure_s0", "gtk7_klmeasure_s0", "klmeas_ade", "klmeas_ade7",
                                                "klmeas_psg", "klmeas_psg7"]
    assert names("--item", "table2", "--dataset", "ade", "--model", "3b", "--seeds", 5)[0].endswith("_s5")
    missing = names("--item", "table2", "--dataset", "psg", "--only-missing")
    assert missing and not any((SHIPPED / n).exists() for n in missing)
    assert names("--item", "table2", "--dataset", "psg", "--model", "3b", "--only-missing") == []


# ---------------------------------------------------------------------------------------------------------------------
# kappa, reeval, list

def test_kappa_dry_run(empty, paper_default):
    _, out, err = launch("kappa", "--dataset", "psg", "--model", "3b", "--dry-run", "--json", env=empty)
    assert json.loads(out)["argv"] == paper_default["klmeas_psg"]["argv"]
    assert "--min_step 2" in err and "kl_caps.json" in err
    _, out, err = launch("kappa", "-d", "grefcoco", "-m", "7b", "--dry-run", env=empty)
    assert out.startswith("gtk7_klmeasure_s0 | ") and "--kl_cap -1" in out and "--min_step 0" in err


def test_kl_median_gives_the_shipped_kappa():
    script = ROOT / "scripts" / "kl_median.py"
    for run, dataset, model in (("klmeas_psg", "psg", "3b"), ("klmeas_ade", "ade", "3b"), ("klmeas_psg7", "psg", "7b"),
                                ("klmeas_ade7", "ade", "7b")):
        p = subprocess.run([sys.executable, str(script), str(SHIPPED / run / "train.jsonl"), "--min_step", "2"],
                           capture_output=True, text=True)
        assert p.returncode == 0 and float(p.stdout) == KAPPA[dataset][model], (run, p.stdout, p.stderr)


def test_kl_median_needs_five_values(tmp_path):
    f = tmp_path / "train.jsonl"
    f.write_text("".join(json.dumps({"step": i, "kl_step": 0.1 * i}) + "\n" for i in range(1, 7)))
    script = ROOT / "scripts" / "kl_median.py"
    p = subprocess.run([sys.executable, str(script), str(f)], capture_output=True, text=True)
    assert p.returncode == 0 and float(p.stdout) == 0.35
    p = subprocess.run([sys.executable, str(script), str(f), "--min_step", "3"], capture_output=True, text=True)
    assert p.returncode == 2 and "only 4 steps" in p.stderr and "Traceback" not in p.stderr


def test_reeval_dry_run(empty, tmp_path):
    runs = tmp_path / "runs"
    (runs / "mine_s0").mkdir(parents=True)
    args = json.loads((SHIPPED / "psg_grptabh10kl_s0" / "args.json").read_text())
    args.update(name="mine_s0", eval_t1=1)
    (runs / "mine_s0" / "args.json").write_text(json.dumps(args))
    _, out, _ = launch("reeval", "mine_s0", "--dry-run", "--json", env=dict(empty, CARE_RUNS=str(runs)))
    run = json.loads(out)
    assert run["argv"][:6] == ["python", LISTING, "--name", "mine_s0", "--resume", "1"]
    assert "--eval_t1" not in run["argv"] and run["argv"].count("--name") == 1 and run["argv"].count("--resume") == 1
    got = PARSE[LISTING](run["argv"][2:])
    assert got["eval_only"] == 2 and got["resume"] == 1 and got["eval_t1"] == 0
    want = {k: v for k, v in args.items() if k not in NOT_FLAGS + ("eval_t1",) and v is not None}
    assert differences(got, want, skip={"eval_t1"}) == {}
    assert not (runs / "mine_s0" / "args.train.json").exists()  # a dry run writes nothing
    # a paper run you have not trained: the flags of the paper's run, and a note
    _, out, err = launch("reeval", "psg_weak_s2", "--dry-run", env=empty)
    assert "--resume 1" in out and "--eval_only 2" in out and "--eval_t1" not in out and "checkpoint" in err
    code, out, err = launch("reeval", "psg_weak_s2", env=empty, check=False)
    assert code == 2 and "missing:" in err and "launch.py name psg_weak_s2" in err


def test_list(empty):
    _, out, _ = launch("list", "--json", env=empty)
    rows = json.loads(out)
    assert len(rows) == sum(len(f["paper_seeds"]) for f in PAPER["families"])
    assert sum(r["log_shipped"] for r in rows) == 75
    _, md, _ = launch("list", "--markdown", env=empty)
    assert str(ROOT) not in md and "/home" not in md
    for r in rows:
        assert f"| `{r['name']}` |" in md and f"--name {r['name']} --resume 0" in md
    assert md.count("| shipped |") == 75
    _, txt, _ = launch("list", "--item", "table3", "--dataset", "psg", env=empty)
    assert "psg_jgrptabh10kl_s0" in txt and "psg_grptabh10kl_s0" not in txt


# ---------------------------------------------------------------------------------------------------------------------
# scripts around the launcher

def test_shell_scripts_parse():
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    for rel in ("scripts/train.sh", "scripts/serve_judge.sh", "scripts/slurm/care_job.sbatch"):
        p = subprocess.run(["bash", "-n", str(ROOT / rel)], capture_output=True, text=True)
        assert p.returncode == 0, (rel, p.stderr)
    sbatch = (ROOT / "scripts" / "slurm" / "care_job.sbatch").read_text()
    assert "--account=YOUR_ACCOUNT" in sbatch and "--requeue" in sbatch and "scripts/launch.py ${CARE_LAUNCH_ARGS" in sbatch


def test_serve_judge_command(tmp_path):
    """The judge script with a stand-in for vllm that prints its arguments. No server is started."""
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    fake = tmp_path / "fake_vllm"
    fake.write_text("#!/bin/bash\necho \"ARGS $@\"\necho \"GPU $CUDA_VISIBLE_DEVICES\"\n")
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARE_") and k not in ("HOST", "PORT", "UTIL", "EXTRA", "MAXLEN")}
    env.update(VLLM=str(fake), PYTHON=sys.executable, GPU="-1")
    script = str(ROOT / "scripts" / "serve_judge.sh")
    p = subprocess.run(["bash", script], capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr
    assert "serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ --host 127.0.0.1 --port 8011" in p.stdout
    assert "--gpu-memory-utilization 0.6" in p.stdout and "--max-model-len 4096" in p.stdout
    assert f"--allowed-local-media-path {os.path.realpath(ROOT)} " in p.stdout and "GPU -1" in p.stdout
    p = subprocess.run(["bash", script], capture_output=True, text=True, cwd=str(tmp_path),
                       env=dict(env, UTIL="0.9", PORT="8123", HOST="0.0.0.0", EXTRA="--enforce-eager"))
    assert "--host 0.0.0.0 --port 8123" in p.stdout and "--gpu-memory-utilization 0.9" in p.stdout
    assert p.stdout.splitlines()[0].endswith("--seed 0 --enforce-eager")
    # a media root that would open the whole file system stops the script before vllm is started
    p = subprocess.run(["bash", script], capture_output=True, text=True, cwd=str(tmp_path), env=dict(env, CARE_DATA="/"))
    assert p.returncode != 0 and "ARGS" not in p.stdout and "Refusing" in p.stderr and "Traceback" not in p.stderr


def test_script_help_and_checks_without_data(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CARE_DATA=str(tmp_path / "data"), CARE_RUNS=str(tmp_path / "runs"))

    def run(rel, *args):
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / rel), *args], capture_output=True, text=True, env=env,
                           cwd=str(tmp_path), timeout=300)
        assert "Traceback" not in p.stderr + p.stdout, (rel, p.stderr)
        return p
    for rel in ("launch.py", "kl_median.py", "prepare_psg.py", "prepare_grefcoco.py", "download_models.py", "check_setup.py"):
        assert run(rel, "--help").returncode == 0, rel
    for cmd in ("run", "paper", "name", "reeval", "kappa", "list"):
        assert run("launch.py", cmd, "--help").returncode == 0, cmd
    p = run("prepare_psg.py", "--check")
    assert p.returncode == 2 and p.stdout.startswith("missing: ") and "prepare_psg.py" in p.stdout
    p = run("prepare_grefcoco.py", "--check")
    assert p.returncode == 2 and p.stdout.startswith("missing: ")
    assert not (tmp_path / "data").exists(), "a check must not create the data folder"
    p = run("download_models.py", "--list", "--no-7b", "--no-judge")
    assert p.stdout.split() == ["Qwen/Qwen2.5-VL-3B-Instruct", "(policy,", "3B)", "google/owlv2-base-patch16-ensemble",
                                "(cheap", "checker,", "OWLv2)"]
    p = run("check_setup.py", "--no-checksum")
    assert p.returncode == 0 and "missing  psg: psg/psg.json | to create: python scripts/prepare_psg.py" in p.stdout
    assert "logs of 75 runs" in p.stdout
    assert run("check_setup.py", "--no-checksum", "--strict").returncode == 1
    # a refused media root is reported as text
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_setup.py"), "--no-checksum"], capture_output=True,
                       text=True, env=dict(env, CARE_DATA="/"), cwd=str(tmp_path), timeout=300)
    assert p.returncode == 0 and "Refusing" in p.stdout and "Traceback" not in p.stderr


def test_prepare_ade_help_and_missing_files(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    env = dict(os.environ, CARE_DATA=str(tmp_path / "data"))
    script = str(ROOT / "scripts" / "prepare_ade.py")
    assert subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, env=env).returncode == 0
    p = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env)
    assert p.returncode != 0 and p.stderr.startswith("missing: ") and "--download" in p.stderr and "Traceback" not in p.stderr
    # a file with the wrong content is refused before anything is unpacked
    d = tmp_path / "data" / "ade"
    for sub in ("ADEChallengeData2016/images", "annotations_instance"):
        (d / sub).mkdir(parents=True)
    (d / "instanceInfo100_train.txt").write_text("x" * 3313)
    p = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env)
    assert p.returncode != 0 and "wrong sha256" in p.stderr and "Traceback" not in p.stderr
    assert not (d / "ade.json").exists()


# ---------------------------------------------------------------------------------------------------------------------
# the run loop, with a fake trainer

FAKE_TRAINER = r'''
import json, os, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = os.path.join(os.environ["CARE_RUNS"], a["--name"])
os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
with open(os.path.join(os.environ["CARE_RUNS"], "calls.jsonl"), "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
print("fake trainer", a["--name"], "resume", a["--resume"], flush=True)
steps = int(a["--steps"])
flag = os.path.join(os.environ["CARE_RUNS"], "fail_once")
if os.path.exists(flag) and a["--resume"] == "0":  # stop after the first checkpoint
    open(os.path.join(out, "ckpt", "state.pt"), "w").write("x")
    open(os.path.join(out, "eval.jsonl"), "a").write(json.dumps({"step": 0, "rs": 0.1}) + "\n")
    sys.exit(3)
with open(os.path.join(out, "answers.jsonl"), "a") as f:  # the trainers append to this file
    f.write(json.dumps({"step": 1, "resume": a["--resume"]}) + "\n")
early = os.path.join(os.environ["CARE_RUNS"], "fail_early")
if os.path.exists(early):  # stop once, before the first checkpoint
    os.remove(early)
    sys.exit(5)
if os.path.exists(os.path.join(os.environ["CARE_RUNS"], "fail_always")):
    sys.exit(4)
with open(os.path.join(out, "eval.jsonl"), "a") as f:
    f.write(json.dumps({"step": steps, "rs": 0.5}) + "\n")
with open(os.path.join(out, "train.jsonl"), "a") as f:
    for i in range(1, steps + 1):
        f.write(json.dumps({"step": i, "kl_step": 0.01 * i}) + "\n")
'''
DRIVER = r'''
import os
import sys
sys.path.insert(0, sys.argv[1])
import launch
real = launch.argv_of
def argv_of(run, resume, python="python", absolute=False):
    argv = real(run, resume, python, absolute)
    if absolute:
        argv[1] = sys.argv[2]
    return argv
launch.argv_of = argv_of
launch.time.sleep = lambda s: None
if not os.environ.get("REAL_PREFLIGHT"):  # the fake trainer needs neither torch nor a dataset
    launch.preflight = lambda runs: None
if os.environ.get("FAKE_SHIPPED_RUNS"):
    launch.care_paths.SHIPPED_RUNS = os.environ["FAKE_SHIPPED_RUNS"]
sys.exit(launch.main(sys.argv[3:]))
'''


@pytest.fixture()
def fake(tmp_path):
    """drive(*launch args) runs the launcher for real, with the trainer replaced by a small script."""
    (tmp_path / "fake_trainer.py").write_text(FAKE_TRAINER)
    (tmp_path / "driver.py").write_text(DRIVER)
    runs, logs = tmp_path / "runs", tmp_path / "logs"
    # data and runs below one folder, named as the media root on purpose (it is outside the repository)
    env = dict(os.environ, CARE_RUNS=str(runs), CARE_LOGS=str(logs), CARE_DATA=str(tmp_path / "data"),
               CARE_MEDIA_ROOT=str(tmp_path), CUDA_VISIBLE_DEVICES="")

    def drive(*args, more=None):
        p = subprocess.run([sys.executable, str(tmp_path / "driver.py"), str(ROOT / "scripts"), str(tmp_path / "fake_trainer.py"),
                            *map(str, args)], capture_output=True, text=True, env=dict(env, **(more or {})), cwd=str(ROOT),
                           timeout=300)
        assert "Traceback" not in p.stderr, p.stderr
        return p

    def calls():
        f = runs / "calls.jsonl"
        return jsonl(f) if f.exists() else []
    drive.runs, drive.logs, drive.calls = runs, logs, calls
    return drive


def test_run_loop_skip_resume_and_done(fake):
    # a media root that would open the whole file system is refused before anything starts
    p = fake("name", "psg_weakxb_s0", more={"CARE_DATA": os.sep, "CARE_MEDIA_ROOT": ""})
    assert p.returncode == 2 and "Refusing" in p.stderr and fake.calls() == []
    fake.runs.mkdir(exist_ok=True)
    (fake.runs / "fail_once").write_text("")
    p = fake("name", "psg_weakxb_s0", "--gpu", 5)
    assert p.returncode == 0, p.stderr
    c = fake.calls()
    assert len(c) == 2 and c[0]["gpu"] == "5"
    assert c[0]["argv"][:4] == ["--name", "psg_weakxb_s0", "--resume", "0"]
    assert c[1]["argv"][:4] == ["--name", "psg_weakxb_s0", "--resume", "1"]  # the retry resumes from the checkpoint
    assert c[0]["argv"][4:] == c[1]["argv"][4:]
    assert (fake.runs / "psg_weakxb_s0" / "DONE").exists()
    log = (fake.logs / "psg_weakxb_s0.log").read_text()
    assert log.count("fake trainer psg_weakxb_s0") == 2 and "attempt 1 failed" in (fake.logs / "psg_weakxb_s0.retries").read_text()
    # a finished run is skipped
    p = fake("name", "psg_weakxb_s0")
    assert p.returncode == 0 and "finished, skipped" in p.stderr and len(fake.calls()) == 2
    # --fresh starts again from step 0 in a clean folder
    (fake.runs / "fail_once").unlink()
    p = fake("name", "psg_weakxb_s0", "--fresh")
    assert p.returncode == 0 and len(fake.calls()) == 3 and fake.calls()[-1]["argv"][3] == "0"
    assert len(jsonl(fake.runs / "psg_weakxb_s0" / "eval.jsonl")) == 1
    # a run that keeps failing: --retries attempts, exit code 1, no DONE
    (fake.runs / "fail_always").write_text("")
    p = fake("name", "psg_strongxb_s0", "--retries", 2)
    assert p.returncode == 1 and len(fake.calls()) == 5 and not (fake.runs / "psg_strongxb_s0" / "DONE").exists()


def test_a_run_that_cannot_start_stops_before_the_first_attempt(fake):
    # no dataset below CARE_DATA (and, in the CPU environment, no training packages): one line, exit code 2,
    # no trainer process and no retries
    p = fake("name", "psg_weakxb_s0", more={"REAL_PREFLIGHT": "1"})
    assert p.returncode == 2 and "missing: " in p.stderr and " | to create: " in p.stderr, p.stderr
    assert fake.calls() == [] and not (fake.logs / "psg_weakxb_s0.retries").exists()
    assert "attempt 1" not in p.stderr
    # a dry run needs neither
    p = fake("name", "psg_weakxb_s0", "--dry-run", more={"REAL_PREFLIGHT": "1"})
    assert p.returncode == 0 and p.stdout.startswith("psg_weakxb_s0 | ")


def test_dry_run_into_a_closed_pipe_ends_quietly():
    cmd = f"{sys.executable} {ROOT / 'scripts' / 'launch.py'} paper --item table2 --dry-run | head -1"
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, cwd=str(ROOT), timeout=120,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert len(p.stdout.splitlines()) == 1 and "Traceback" not in p.stderr and "BrokenPipe" not in p.stderr, p.stderr


def test_a_start_from_step_0_uses_a_clean_folder(fake):
    # the first attempt stops before its first checkpoint; the retry must not append to its answers.jsonl
    fake.runs.mkdir(exist_ok=True)
    (fake.runs / "fail_early").write_text("")
    p = fake("name", "psg_grptabh10kl_s0")
    assert p.returncode == 0, p.stderr
    c = fake.calls()
    assert [x["argv"][3] for x in c] == ["0", "0"] and "clean folder" in p.stderr
    assert len(jsonl(fake.runs / "psg_grptabh10kl_s0" / "answers.jsonl")) == 1
    assert (fake.logs / "psg_grptabh10kl_s0.log").read_text().count("fake trainer") == 2  # the log keeps both attempts
    # the same when the broken attempt is from an earlier call of the launcher
    (fake.runs / "fail_early").write_text("")
    assert fake("name", "psg_grptabh10kl_s1", "--retries", 1).returncode == 1
    p = fake("name", "psg_grptabh10kl_s1")
    assert p.returncode == 0 and len(jsonl(fake.runs / "psg_grptabh10kl_s1" / "answers.jsonl")) == 1


def test_own_runs_never_go_into_the_shipped_logs(fake):
    # CARE_RUNS set to the folder of the shipped logs (a stand-in here): the launcher refuses and touches nothing
    run = fake.runs / "ade_weak_s0"
    run.mkdir(parents=True)
    (run / "eval.jsonl").write_text(json.dumps({"step": 120, "rs": 0.5}) + "\n")
    p = fake("name", "ade_weak_s0", "--protocol", "uniform", more={"FAKE_SHIPPED_RUNS": str(fake.runs)})
    assert p.returncode == 2 and "shipped logs" in p.stderr
    assert (run / "eval.jsonl").exists() and fake.calls() == []


def test_kappa_command_stores_the_median(fake):
    p = fake("kappa", "--dataset", "psg", "--model", "3b")
    assert p.returncode == 0, p.stderr
    # fake kl_step is 0.01 * step for steps 1 to 10; the median over steps >= 2 is 0.06
    assert float(p.stdout) == 0.06
    assert json.loads((fake.runs / "kl_caps.json").read_text())["psg"]["3b"] == 0.06
    p = fake("run", "-d", "psg", "-m", "3b", "--method", "care", "-s", 0, "--kappa", "measured", "--dry-run")
    assert "--kl_cap 0.06 " in p.stdout
    # paper --item kappa stores the value of each measurement run it makes
    p = fake("paper", "--item", "kappa", "--dataset", "grefcoco", "--model", "3b")
    assert p.returncode == 0, p.stderr
    assert json.loads((fake.runs / "kl_caps.json").read_text())["grefcoco"]["3b"] == 0.105  # steps 1 to 20, all of them


def test_reeval_keeps_the_training_flags(fake):
    out = fake.runs / "mine_s0"
    (out / "ckpt").mkdir(parents=True)
    (out / "ckpt" / "state.pt").write_text("x")
    args = json.loads((SHIPPED / "ade_grptabh10kl_s0" / "args.json").read_text())
    args.update(name="mine_s0", eval_t1=1)
    (out / "args.json").write_text(json.dumps(args))
    p = fake("reeval", "mine_s0")
    assert p.returncode == 0, p.stderr
    assert json.loads((out / "args.train.json").read_text()) == args
    argv = fake.calls()[-1]["argv"]
    assert argv[:4] == ["--name", "mine_s0", "--resume", "1"] and argv[-2:] == ["--eval_only", "2"] and "--eval_t1" not in argv
    assert (fake.logs / "reeval_mine_s0.log").exists() and not (out / "DONE").exists()

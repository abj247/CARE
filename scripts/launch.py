#!/usr/bin/env python3
"""Launch the experiments of the paper. One entry for the three datasets and both trainers.

  python scripts/launch.py run    --dataset psg --model 3b --method care --seed 0     one run, by what it is
  python scripts/launch.py name   psg_grptabh10kl_s0                                  one run, by its paper name
  python scripts/launch.py paper  --item table2 --dataset psg --model 3b              every run behind a table
  python scripts/launch.py kappa  --dataset psg --model 3b                            measure the KL cap
  python scripts/launch.py reeval psg_weak_s0                                         per-image rows for Table 1
  python scripts/launch.py list   --item table3                                       the paper's runs and commands

Add --dry-run to print the trainer command and run nothing. A dry run needs no GPU, no torch and no data.

How a command is built. configs/experiments.json holds the flag blocks (common flags, model and memory block,
known-score rules, method block). configs/paper_runs.json holds, for every run of the paper, what that run
differs in from the blocks (steps, rules, --eval_t1, memory flags). Two protocols:
  --protocol as_run    (default) replay the flags the paper's run was made with
  --protocol uniform   the blocks only: 60 steps, known-score rules on, --eval_t1 0, one memory profile
--eval_t1 and --eval_every change the random stream of training (each evaluation draws from the same generator
as the training samples), so an exact rerun of a paper run needs them as they were. That is what as_run does.

What a real run does. It starts the trainer with --name NAME --resume R, where R is 1 if a checkpoint exists.
A finished run (last evaluation step equals --steps) is skipped; --fresh deletes it first. A failed attempt is
retried with resume, up to --retries times. An unfinished run folder without a checkpoint is emptied, so a
start from step 0 never mixes with older log lines. Output goes to logs/NAME.log, and runs/NAME/DONE is written
at the end. Runs of `paper` are made one after another on one GPU. Folders come from care_paths.py.

Judge runs (--strong judge) need the 32B judge server. Either start it yourself (scripts/serve_judge.sh) and
pass --judge-url, or pass --start-judge --judge-gpu N and the launcher starts and stops it.

Standard library only.
"""
import argparse
import atexit
import datetime
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import care_paths  # noqa: E402
from kl_median import kl_median  # noqa: E402

DATASETS = ("psg", "ade", "grefcoco")
MODELS = ("3b", "7b")
STRONG = ("labels", "judge")
METHODS = ("untrained", "cheap", "full", "audited_only", "substitution", "ipw", "care", "kl_measure", "full_subset")
ITEMS = ("table1", "table2", "table3", "fig1", "fig3", "fig4", "supp", "kappa", "all")
MEMORY_KEYS = ("gpu_util", "mb", "kv_cache_gb", "offload")
_CACHE = {}
_CHILD = {"proc": None, "judge": None}


def say(*parts):
    """Notes go to stderr, so stdout holds only commands or JSON."""
    print(*parts, file=sys.stderr, flush=True)


def die(msg, code=2):
    say("error: " + msg)
    sys.exit(code)


def load(*parts):
    path = os.path.join(ROOT, *parts)
    if path not in _CACHE:
        if not os.path.exists(path):
            die(f"missing: {os.path.join(*parts)} (part of the repository; restore it from git)")
        with open(path, encoding="utf-8") as f:
            _CACHE[path] = json.load(f)
    return _CACHE[path]


def experiments():
    return load("configs", "experiments.json")


def paper_runs():
    return load("configs", "paper_runs.json")


def show(path):
    """A path for messages: relative to the repository when it is inside it."""
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


# ---------------------------------------------------------------------------------------------------------------------
# Families and names

def run_name(fam, seed):
    return fam["stem"] if fam.get("seed_suffix") is False else f"{fam['stem']}_s{seed}"


def find_family(dataset, model, strong, method, variant=None):
    for f in paper_runs()["families"]:
        if (f["dataset"], f["model"], f["strong"], f["method"], f.get("variant")) == (dataset, model, strong, method, variant):
            return f
    return None


def split_name(name):
    """(family, seed) of a paper run name, or (None, None)."""
    for f in paper_runs()["families"]:
        if f.get("seed_suffix") is False:
            if name == f["stem"]:
                return f, f["paper_seeds"][0]
        else:
            m = re.fullmatch(re.escape(f["stem"]) + r"_s(\d+)", name)
            if m:
                return f, int(m.group(1))
    return None, None


def source_of(fam, seed):
    src = fam["flags_source"]
    return src if isinstance(src, str) else src.get(str(seed), "inferred")


# ---------------------------------------------------------------------------------------------------------------------
# Flags

def kappa_value(dataset, model, choice):
    """The KL cap: 'paper' (results/kl_caps.json), 'measured' (your own, written by `launch.py kappa`) or a number."""
    if choice == "paper":
        return float(load(*experiments()["kappa"].split("/"))[dataset][model])
    if choice == "measured":
        path = os.path.join(care_paths.RUNS, "kl_caps.json")
        try:
            with open(path, encoding="utf-8") as f:
                return float(json.load(f)[dataset][model])
        except (OSError, KeyError, ValueError):
            return None
    try:
        return float(choice)
    except ValueError:
        die(f"--kappa takes paper, measured or a number, not {choice!r}")


def fmt_value(key, v):
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return "%.6g" % v if key == "kl_cap" else repr(v)
    return str(v)


def build_flags(dataset, model, strong, method, seed, rules=True, record=None, memory=None, kappa="paper",
                judge_url=None, sets=None):
    """The trainer flags of one run as an ordered dict, and a list of notes."""
    exp = experiments()
    kind = exp["datasets"][dataset]["family"]
    methods = exp["methods"][kind]
    notes = []
    if method not in methods:
        die(f"method {method} is not defined for {dataset}. Choose from: {', '.join(methods)}")
    if strong not in methods[method]:
        die(f"method {method} on {dataset} has no --strong {strong} version. Choose from: {', '.join(methods[method])}")
    profile = memory or exp["memory"]["default"][kind]
    mem = exp["memory"][kind].get(profile, {}).get(model)
    if mem is None:
        have = [f"{p} ({', '.join(v)})" for p, v in exp["memory"][kind].items() if isinstance(v, dict)]
        die(f"no memory profile {profile} for {dataset} at {model}. Profiles: {'; '.join(have)}. "
            "Any flag can also be set with --set, for example --set gpu_util=0.4")
    flags = {"model": exp["models"][model]["model"]}
    flags.update(mem)
    flags["task"] = exp["datasets"][dataset]["task"]
    flags.update(exp["common"][kind]["flags"])
    flags["seed"] = seed
    if rules:
        flags.update(exp["rules"].get(kind, {}))
    flags.update(methods[method][strong])
    if record:
        rec = dict(record)
        if rec.pop("rules", True) is False:
            for k in exp["rules"].get(kind, {}):
                flags.pop(k, None)
        if memory:  # a profile named on the command line replaces the recorded memory flags
            for k in MEMORY_KEYS:
                rec.pop(k, None)
        flags.update(rec)
    if flags.get("kl_cap") == "kappa":
        k = kappa_value(dataset, model, kappa)
        if k is None:
            notes.append(f"no measured kappa for {dataset} {model} yet: run `python scripts/launch.py kappa "
                         f"--dataset {dataset} --model {model}` first (or use --kappa paper)")
            flags["kl_cap"] = "KAPPA"
        else:
            flags["kl_cap"] = k * flags.get("kl_every", 1)
    if str(flags.get("strong_src", "labels")).startswith("judge"):
        j = exp["judge"]
        values = {"judge_url": judge_url or f"http://localhost:{j['port']}/v1", "judge_model": j["judge_model"],
                  "judge_threads": j["judge_threads"]}
        for k in j["flags"][kind]:
            flags[k] = values[k]
    for item in sets or []:
        if "=" not in item:
            die(f"--set takes key=value, not {item!r}")
        k, v = item.split("=", 1)
        k = k.lstrip("-")
        if v == "":
            flags.pop(k, None)
        else:
            flags[k] = v
    order = exp["common"][kind]["flag_order"]
    keys = [k for k in order if k in flags] + sorted(k for k in flags if k not in order)
    return {k: flags[k] for k in keys}, notes


def flag_list(flags):
    out = []
    for k, v in flags.items():
        out += [f"--{k}", fmt_value(k, v)]
    return out


def make_run(dataset, model, strong, method, seed, a, variant=None, name=None):
    """Everything about one run: name, trainer, flags, where the flags come from."""
    exp = experiments()
    kind = exp["datasets"][dataset]["family"]
    if variant == "norules" and kind != "listing":
        die("--variant norules exists for the object listing datasets (psg, ade) only")
    fam = find_family(dataset, model, strong, method, variant)
    notes, record, rules = [], None, variant != "norules"
    if fam is not None:
        auto = run_name(fam, seed)
        if a.protocol == "as_run":
            rec_seed = str(seed) if str(seed) in fam["as_run"] else sorted(fam["as_run"], key=int)[0]
            record = fam["as_run"][rec_seed]
            source = source_of(fam, int(rec_seed))
            if rec_seed != str(seed):
                notes.append(f"{auto}: seed {seed} is not a seed of the paper; using the flags of seed {rec_seed}")
                source = f"as seed {rec_seed} ({source})"
            rules = True  # the record decides
        else:
            source = "uniform protocol"
            if variant == "norules":
                rules = True
                notes.append(f"{auto}: the uniform protocol keeps the known-score rules on; the paper's run had them off")
        items = list(fam["items"])
    else:
        auto = "_".join([dataset, model, strong, method] + (["norules"] if variant else [])) + f"_s{seed}"
        source = "uniform protocol" if a.protocol == "uniform" else "flag blocks (not a run of the paper)"
        items = []
    flags, more = build_flags(dataset, model, strong, method, seed, rules=rules, record=record, memory=a.memory,
                              kappa=a.kappa, judge_url=judge_url(a), sets=a.set)
    name = name or auto
    trainer = exp["common"][kind]["trainer"][model]
    return {"name": name, "dataset": dataset, "model": model, "strong": strong, "method": method, "seed": seed,
            "variant": variant, "protocol": a.protocol, "trainer": trainer, "flags": flags, "paper_items": items,
            "flags_source": source, "judge": str(flags.get("strong_src", "labels")).startswith("judge"),
            "notes": notes + more}


def judge_url(a):
    if getattr(a, "judge_url", None):
        return a.judge_url
    port = getattr(a, "judge_port", None) or experiments()["judge"]["port"]
    return f"http://localhost:{port}/v1"


def gpu_of(a):
    if a.gpu is not None:
        return str(a.gpu)
    visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    return visible[0] if visible else "0"


def resume_of(name):
    return int(os.path.exists(os.path.join(care_paths.RUNS, name, "ckpt", "state.pt")))


def argv_of(run, resume, python="python", absolute=False):
    trainer = os.path.join(ROOT, run["trainer"]) if absolute else run["trainer"]
    return [python, trainer, "--name", run["name"], "--resume", str(resume)] + flag_list(run["flags"])


def describe(run, a, resume=0):
    """The JSON form of a run."""
    return {"name": run["name"], "trainer": run["trainer"], "argv": argv_of(run, resume),
            "env": {"CUDA_VISIBLE_DEVICES": gpu_of(a)}, "paper_items": run["paper_items"],
            "flags_source": run["flags_source"], "protocol": run["protocol"], "dataset": run["dataset"],
            "model": run["model"], "strong": run["strong"], "method": run["method"], "seed": run["seed"],
            "flags": run["flags"]}


def line_of(run, a, resume=0):
    return f"{run['name']} | CUDA_VISIBLE_DEVICES={gpu_of(a)} {shlex.join(argv_of(run, resume))}"


def say_notes(runs, limit=6):
    notes = [n for r in runs for n in r["notes"]]
    for n in notes[:limit]:
        say("note: " + n)
    if len(notes) > limit:
        say(f"note: and {len(notes) - limit} more notes of the same kind")


def print_runs(runs, a, as_list):
    say_notes(runs)
    if a.json:
        out = [describe(r, a, resume_of(r["name"])) for r in runs]
        print(json.dumps(out if as_list else out[0], indent=1))
    else:
        for r in runs:
            print(line_of(r, a, resume_of(r["name"])))


# ---------------------------------------------------------------------------------------------------------------------
# Running

def last_eval_step(name):
    path = os.path.join(care_paths.RUNS, name, "eval.jsonl")
    step = None
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    step = json.loads(line).get("step", step)
    except (OSError, ValueError):
        return None
    return step


def is_finished(run):
    try:
        return last_eval_step(run["name"]) == int(run["flags"]["steps"])
    except (KeyError, ValueError):
        return False


def run_folder(name):
    out = os.path.join(care_paths.RUNS, name)
    if not name or os.path.dirname(os.path.abspath(out)) != os.path.abspath(care_paths.RUNS):
        die(f"refusing to touch {out}: not a folder directly below {care_paths.RUNS}")
    if os.path.realpath(care_paths.RUNS) == os.path.realpath(care_paths.SHIPPED_RUNS):
        die("CARE_RUNS points at the shipped logs (results/runs). Your own runs need another folder; "
            "unset CARE_RUNS to use runs/ in the repository")
    return out


def remove_run(name):
    shutil.rmtree(run_folder(name), ignore_errors=True)
    for ext in (".log", ".retries"):
        try:
            os.remove(os.path.join(care_paths.LOGS, name + ext))
        except OSError:
            pass


DATA_FILES = {"psg": (("psg", "psg.json"), "python scripts/prepare_psg.py"),
              "ade": (("ade", "ade.json"), "python scripts/prepare_ade.py --download"),
              "grefcoco": (("grefcoco", "grefcoco.json"), "python scripts/prepare_grefcoco.py")}


def preflight(runs):
    """Stop before the first attempt when no run can start: the training packages or a dataset file are missing.
    Without this check a trainer that stops at its first import is started again --retries times, a minute apart,
    and the reason is only in the log file."""
    absent = [m for m in ("torch", "vllm") if importlib.util.find_spec(m) is None]
    if absent:
        die(f"missing: the training packages ({', '.join(absent)}) in this Python environment | "
            "to create: uv sync --extra train --extra dev (or pip install -r requirements.txt)")
    for task in sorted({str(r["flags"].get("task")) for r in runs}):
        if task in DATA_FILES:
            parts, fix = DATA_FILES[task]
            path = os.path.join(care_paths.DATA, *parts)
            if not os.path.exists(path):
                die(f"missing: {show(path)} | to create: {fix}")


def check_media_root():
    try:
        return care_paths.MEDIA_ROOT
    except care_paths.MediaRootError as e:
        die(str(e))


def _stop_child(sig=signal.SIGTERM):
    p = _CHILD["proc"]
    if p is not None and p.poll() is None:
        p.send_signal(sig)


def _on_signal(signum, _frame):
    _stop_child()
    sys.exit(128 + signum)


def attempt(argv, env, log):
    """One trainer process; its output is appended to the log file. Returns the exit code."""
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"# {datetime.datetime.now().isoformat(timespec='seconds')} {shlex.join(argv)}\n")
        f.flush()
        p = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        _CHILD["proc"] = p
        try:
            return p.wait()
        finally:
            _stop_child()
            _CHILD["proc"] = None


def execute(run, a):
    """Train one run with retries. Returns 0 when the run is finished."""
    name = run["name"]
    out = run_folder(name)
    if a.fresh:
        remove_run(name)
    if is_finished(run):
        if os.path.isdir(out) and not os.path.exists(os.path.join(out, "DONE")):
            with open(os.path.join(out, "DONE"), "w") as f:
                f.write(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
        say(f"{name}: finished, skipped (use --fresh to run it again)")
        return 0
    if run["flags"].get("kl_cap") == "KAPPA":
        die(run["notes"][-1])
    os.makedirs(care_paths.LOGS, exist_ok=True)
    os.makedirs(care_paths.RUNS, exist_ok=True)
    log = os.path.join(care_paths.LOGS, name + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_of(a))
    for n in range(1, a.retries + 1):
        resume = resume_of(name)
        if not resume and os.path.isdir(out):
            # The trainer appends to answers.jsonl and eval_t1.jsonl. A start from step 0 must not find the
            # files of an attempt that stopped before its first checkpoint. The log in LOGS is kept.
            say(f"{name}: no checkpoint in {show(out)}, starting from step 0 in a clean folder")
            shutil.rmtree(out, ignore_errors=True)
        argv = argv_of(run, resume, python=sys.executable, absolute=True)
        say(f"{name}: attempt {n} of {a.retries} on GPU {gpu_of(a)}, log {show(log)}")
        code = attempt(argv, env, log)
        if code == 0:
            with open(os.path.join(out, "DONE"), "w") as f:
                f.write(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
            say(f"{name}: finished")
            return 0
        with open(os.path.join(care_paths.LOGS, name + ".retries"), "a") as f:
            f.write(f"attempt {n} failed with code {code} at {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        if n < a.retries:
            time.sleep(60)
    say(f"{name}: failed {a.retries} times, see {show(log)}")
    return 1


def start_judge(a):
    """Start scripts/serve_judge.sh on its own GPU, wait until it answers, stop it when the launcher exits."""
    visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    gpu = a.judge_gpu if a.judge_gpu is not None else (visible[1] if len(visible) > 1 else None)
    if gpu is None:
        die("--start-judge needs --judge-gpu N (a GPU other than the trainer's)")
    j = experiments()["judge"]
    port = a.judge_port or j["port"]
    util = a.judge_util if a.judge_util is not None else j["util"]["own_gpu"]
    os.makedirs(care_paths.LOGS, exist_ok=True)
    log = os.path.join(care_paths.LOGS, f"judge_{port}.log")
    env = dict(os.environ, GPU=str(gpu), PORT=str(port), UTIL=str(util), HOST="127.0.0.1", PYTHON=sys.executable)
    f = open(log, "a", encoding="utf-8")
    p = subprocess.Popen(["bash", os.path.join(ROOT, "scripts", "serve_judge.sh")], cwd=ROOT, env=env, stdout=f,
                         stderr=subprocess.STDOUT, start_new_session=True)
    _CHILD["judge"] = p

    def stop():
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
    atexit.register(stop)
    say(f"judge: starting on GPU {gpu}, port {port}, memory share {util}, log {show(log)}")
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
            break
        except Exception:  # noqa: BLE001  not up yet
            pass
        if p.poll() is not None:
            die(f"the judge server stopped, see {show(log)}", 1)
        if time.time() - t0 > 2400:
            die(f"the judge server was not ready after 40 minutes, see {show(log)}", 1)
        time.sleep(15)
    say(f"judge: ready after {int(time.time() - t0)} s")


def store_kappa(run):
    """After a measurement run: the median KL of its steps goes to RUNS/kl_caps.json. Returns the value."""
    kind = experiments()["datasets"][run["dataset"]]["family"]
    min_step = experiments()["kl_measure"][kind]["min_step"]
    train = os.path.join(care_paths.RUNS, run["name"], "train.jsonl")
    try:
        value = kl_median(train, min_step)
    except (OSError, ValueError) as e:
        die(f"cannot compute kappa from {show(train)}: {e}", 1)
    path = os.path.join(care_paths.RUNS, "kl_caps.json")
    caps = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            caps = json.load(f)
    caps.setdefault(run["dataset"], {})[run["model"]] = float("%.6g" % value)
    caps.setdefault("source", {}).setdefault(run["dataset"], {})[run["model"]] = (
        f"median of kl_step over steps >= {min_step} of the measurement run {run['name']}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(caps, f, indent=1)
    say(f"kappa {run['dataset']} {run['model']} = {value:.6g}, stored in {show(path)} (use it with --kappa measured)")
    return value


def run_all(runs, a, as_list):
    """Dry run or real run of a list of runs. Returns the exit code."""
    if a.dry_run or a.json:
        print_runs(runs, a, as_list)
        if not a.dry_run:
            say("note: --json prints the commands and runs nothing")
        elif any(r["judge"] for r in runs) and not (a.start_judge or a.judge_url):
            say(f"note: judge runs expect the judge server at {judge_url(a)} (bash scripts/serve_judge.sh, "
                "or add --start-judge --judge-gpu N)")
        return 0
    say_notes(runs)
    check_media_root()
    signal.signal(signal.SIGTERM, _on_signal)
    todo = [r for r in runs if not is_finished(r) or a.fresh]
    if todo:
        preflight(todo)
    if any(r["judge"] for r in todo):
        if a.start_judge:
            start_judge(a)
        elif not a.judge_url:
            say(f"note: using the judge server at {judge_url(a)}; start it with scripts/serve_judge.sh or add --start-judge")
    failed = []
    for i, r in enumerate(runs, 1):
        if len(runs) > 1:
            say(f"[{i}/{len(runs)}] {r['name']}")
        if r["flags"].get("kl_cap") == "KAPPA":  # a measurement run earlier in this list may have stored it
            r = make_run(r["dataset"], r["model"], r["strong"], r["method"], r["seed"], a, r["variant"], r["name"])
        code = execute(r, a)
        if code == 0 and r["method"] == "kl_measure":
            store_kappa(r)
        if code != 0:
            failed.append(r["name"])
    if failed:
        say(f"failed: {' '.join(failed)}")
        return 1
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Commands

def cmd_run(a):
    run = make_run(a.dataset, a.model, a.strong, a.method, a.seed, a, a.variant, a.name)
    return run_all([run], a, as_list=False)


def cmd_name(a):
    fam, seed = split_name(a.run_name)
    if fam is None:
        die(f"{a.run_name} is not a run of the paper. `python scripts/launch.py list` prints the names; "
            "`python scripts/launch.py run` starts any other run")
    run = make_run(fam["dataset"], fam["model"], fam["strong"], fam["method"], seed, a, fam.get("variant"))
    return run_all([run], a, as_list=False)


def has_log(name):
    """shipped: the log comes with the repository. own: a finished run of yours."""
    shipped = os.path.isdir(os.path.join(care_paths.SHIPPED_RUNS, name))
    own = os.path.exists(os.path.join(care_paths.RUNS, name, "DONE"))
    return shipped, own


def select(a, measure_first=True):
    """(family, seed) pairs of the paper item, in the order of configs/paper_runs.json. With measure_first the
    KL cap measurement runs come first, so that --kappa measured finds their result."""
    pairs = []
    for f in paper_runs()["families"]:
        if a.item != "all" and a.item not in f["items"]:
            continue
        if (a.dataset and f["dataset"] != a.dataset) or (a.model and f["model"] != a.model) or \
                (getattr(a, "strong", None) and f["strong"] != a.strong):
            continue
        seeds = f.get("item_seeds", {}).get(a.item, f["paper_seeds"])
        if getattr(a, "seeds", None) is not None and not f.get("fixed_seeds"):
            seeds = a.seeds
        pairs += [(f, s) for s in seeds]
    if measure_first:
        pairs.sort(key=lambda p: p[0]["method"] != "kl_measure")
    return pairs


def cmd_paper(a):
    runs = []
    for f, s in select(a):
        if a.only_missing and any(has_log(run_name(f, s))):
            continue
        runs.append(make_run(f["dataset"], f["model"], f["strong"], f["method"], s, a, f.get("variant")))
    if not runs:
        say("nothing to run for this selection")
        if a.json:
            print("[]")
        return 0
    say(f"{len(runs)} runs")
    return run_all(runs, a, as_list=True)


def cmd_kappa(a):
    run = make_run(a.dataset, a.model, "labels", "kl_measure", 0, a)
    kind = experiments()["datasets"][a.dataset]["family"]
    min_step = experiments()["kl_measure"][kind]["min_step"]
    if a.dry_run or a.json:
        print_runs([run], a, as_list=False)
        say(f"then: python scripts/kl_median.py {show(os.path.join(care_paths.RUNS, run['name'], 'train.jsonl'))} "
            f"--min_step {min_step}, stored in {show(os.path.join(care_paths.RUNS, 'kl_caps.json'))}")
        return 0
    code = run_all([run], a, as_list=False)
    if code == 0:
        print("%.6g" % kappa_value(a.dataset, a.model, "measured"))
    return code


def cmd_reeval(a):
    """Greedy evaluation of the untrained and of the final policy with per-image rows (eval_re_rows_*.jsonl)."""
    name = a.run_name
    out = os.path.join(care_paths.RUNS, name)
    saved = os.path.join(out, "args.train.json")
    args_path = saved if os.path.exists(saved) else os.path.join(out, "args.json")
    notes = []
    if os.path.exists(args_path):
        with open(args_path, encoding="utf-8") as f:
            args = json.load(f)
        flags = {k: v for k, v in args.items() if k not in ("name", "resume", "eval_only", "eval_t1") and v is not None}
        task, model = args.get("task"), "7b" if "7b" in str(args.get("model")) else "3b"
        kind = "grounding" if task == "grefcoco" else "listing"
        trainer = experiments()["common"][kind]["trainer"][model]
    else:
        fam, seed = split_name(name)
        if fam is None or not (a.dry_run or a.json):
            die(f"missing: {show(os.path.join(out, 'args.json'))} | to create: python scripts/launch.py name {name}")
        base = make_run(fam["dataset"], fam["model"], fam["strong"], fam["method"], seed, a, fam.get("variant"))
        flags = {k: v for k, v in base["flags"].items() if k != "eval_t1"}
        trainer = base["trainer"]
        notes.append(f"{name}: no run folder in {show(care_paths.RUNS)} yet; showing the flags of the paper's run. "
                     "A re-evaluation needs the run's checkpoint")
    for item in a.set or []:
        k, _, v = item.partition("=")
        flags[k.lstrip("-")] = v
    flags["eval_only"] = 2
    run = {"name": name, "trainer": trainer, "flags": flags, "paper_items": [], "flags_source": "the run's own args.json",
           "protocol": "reeval", "dataset": None, "model": None, "strong": None, "method": "reeval", "seed": flags.get("seed"),
           "variant": None, "judge": False, "notes": notes}
    if a.dry_run or a.json:
        for n in notes:
            say("note: " + n)
        if a.json:
            print(json.dumps(describe(run, a, 1), indent=1))
        else:
            print(line_of(run, a, 1))
        return 0
    if not resume_of(name):
        die(f"missing: {show(os.path.join(out, 'ckpt', 'state.pt'))} | to create: python scripts/launch.py name {name}")
    run_folder(name)
    rows =[f for f in os.listdir(out) if f.startswith("eval_re_rows_") and f.endswith(".jsonl")]
    if "eval_re_rows_0000.jsonl" in rows and len(rows) >= 2 and not a.fresh:
        say(f"{name}: already re-evaluated, skipped (use --fresh to do it again)")
        return 0
    check_media_root()
    preflight([run])
    signal.signal(signal.SIGTERM, _on_signal)
    if not os.path.exists(saved):  # the trainer overwrites args.json; keep the flags the run was trained with
        shutil.copyfile(os.path.join(out, "args.json"), saved)
    os.makedirs(care_paths.LOGS, exist_ok=True)
    log = os.path.join(care_paths.LOGS, f"reeval_{name}.log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_of(a))
    for n in range(1, a.retries + 1):
        say(f"{name}: re-evaluation, attempt {n} of {a.retries} on GPU {gpu_of(a)}, log {show(log)}")
        if attempt(argv_of(run, 1, python=sys.executable, absolute=True), env, log) == 0:
            say(f"{name}: wrote eval_re_rows_*.jsonl")
            return 0
        if n < a.retries:
            time.sleep(60)
    say(f"{name}: re-evaluation failed, see {show(log)}")
    return 1


NAMING = """\
## Run names

A name is `<setting>_<rule>_s<seed>`. Example: `psg_grptabh10kl_s0` is PSG, the 3B policy, human labels,
whole-image audits (`grp`), the calibration table (`tab`) with half-life 10 (`h10`), the KL cap (`kl`), seed 0.

| Setting prefix | Meaning |
|---|---|
| `psg`, `ade` | PSG or ADE20K, Qwen2.5-VL-3B, human labels as the strong checker |
| `q7`, `ade7` | PSG or ADE20K, Qwen2.5-VL-7B, human labels |
| `psg_j<rule>` | PSG, 3B, the 32B judge as the strong checker (the `j` is joined to the rule) |
| `psg7j`, `adej`, `ade7j` | the judge as the strong checker: PSG 7B, ADE20K 3B, ADE20K 7B |
| `klmeas_<tag>` | KL cap measurement run (10 steps, no cap), tag `psg`, `ade`, `psg7`, `ade7` |
| `gc3`, `gc7` | gRefCOCO, 3B or 7B, human labels; `gc3j`, `gc7j` with the judge |
| `gto3`, `gto7` (`j`) | gRefCOCO, strong score on audited images only |
| `gtk3_kl1`, `gtk7_kl1` (`j`) | gRefCOCO, CARE, KL cap checked every step |
| `gtk3_klmeasure`, `gtk7_klmeasure` | gRefCOCO, KL cap measurement run (20 steps, no cap) |
| `gts3j`, `gts7j` | gRefCOCO, judge on every answer of a fixed random 10% of the training images (Fig. 4 timing) |

| Rule token | Meaning | Launcher method |
|---|---|---|
| `untrained` | evaluation of the untrained model, no training | `untrained` |
| `weak` | cheap checker only | `cheap` |
| `strong` | strong score on every answer | `full` |
| `labonly10` | strong score on the audited images only, 10% audits | `audited_only` |
| `grpsub10` | whole-image audits at 10%, substitution | `substitution` |
| `grpipw10` | whole-image audits at 10%, inverse probability weighting | `ipw` |
| `grptabh10kl` | whole-image audits at 10%, calibration table, half-life 10, KL cap: CARE | `care` |
| `xb` at the end | the known-score rules are on. Without it they are off, except in `q7_grpsub10`, `ade7_grpsub10` and every `grptabh10kl` run, where they are on |
"""


def cmd_list(a):
    a.protocol, a.kappa, a.memory, a.set = "as_run", "paper", None, None
    a.judge_url = a.judge_port = None
    rows = []
    for f, s in select(a, measure_first=False):
        run = make_run(f["dataset"], f["model"], f["strong"], f["method"], s, a, f.get("variant"))
        shipped, own = has_log(run["name"])
        rows.append((run, f, shipped, own))
    if a.json:
        out = []
        for run, f, shipped, own in rows:
            d = describe(run, a)
            d.pop("env")
            d.update(log_shipped=shipped, own_run_finished=own, launch=f"python scripts/launch.py name {run['name']}")
            out.append(d)
        print(json.dumps(out, indent=1))
        return 0
    exp = experiments()
    if a.markdown:
        print("# Runs of the paper\n")
        print("Generated by `python scripts/launch.py list --markdown`. Do not edit by hand.\n")
        print(f"{len(rows)} runs. Start one with the command in the last column; add `--dry-run` to see the trainer")
        print("command without running it. \"Flags from\" says where the flags of the command come from:")
        for k, v in paper_runs()["flags_source_classes"].items():
            print(f"- `{k}`: {v}.")
        print("\n\"Log\" says whether the log of the run comes with the repository in `results/runs`.\n")
        print("| Run | Dataset | Model | Strong checker | Method | Seed | Paper items | Flags from | Log | Launch |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for run, f, shipped, own in rows:
            print(f"| `{run['name']}` | {exp['datasets'][run['dataset']]['title']} | {run['model']} | {run['strong']} | "
                  f"{run['method']} | {run['seed']} | {', '.join(run['paper_items'])} | {run['flags_source']} | "
                  f"{'shipped' if shipped else 'not shipped'} | `python scripts/launch.py name {run['name']}` |")
        print("\n## Trainer commands\n")
        print("The command each launcher call runs (`--protocol as_run`, `--kappa paper`). `--resume` becomes 1 when a")
        print("checkpoint exists. Judge runs expect the judge server at the URL shown.\n")
        print("```")
        for run, f, shipped, own in rows:
            print(shlex.join(argv_of(run, 0)))
        print("```\n")
        notes = [(f["stem"], f["note"]) for f in paper_runs()["families"] if f.get("note") and
                 any(f is g for _, g, _, _ in rows)]
        if notes:
            print("## Notes on run families\n")
            for stem, note in notes:
                print(f"- `{stem}`: {note}")
            print()
        print(NAMING)
        return 0
    width = max([len(r[0]["name"]) for r in rows] + [4])
    print(f"{'run':{width}}  dataset   model strong method        seed log          flags from")
    for run, f, shipped, own in rows:
        log = "shipped" if shipped else "own" if own else "-"
        print(f"{run['name']:{width}}  {run['dataset']:9} {run['model']:5} {run['strong']:6} {run['method']:13} "
              f"{run['seed']:<4} {log:12} {run['flags_source']}")
    say(f"{len(rows)} runs. Command of one run: python scripts/launch.py name NAME --dry-run")
    return 0


# ---------------------------------------------------------------------------------------------------------------------

def common(p, judge=True):
    p.add_argument("--protocol", choices=("as_run", "uniform"), default="as_run",
                   help="as_run: the flags the paper's run was made with (default). uniform: the flag blocks only")
    p.add_argument("--kappa", default="paper", metavar="paper|measured|VALUE",
                   help="KL cap of CARE: the paper's value (results/kl_caps.json), your measured one, or a number")
    p.add_argument("--memory", default=None, metavar="PROFILE",
                   help="memory profile of configs/experiments.json (a6000_48gb, shared, a100_40gb); "
                        "default: the run's recorded memory flags, or the default profile")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="set one trainer flag, for example --set steps=60. KEY= removes the flag. Can be repeated")
    p.add_argument("--gpu", default=None, help="GPU of the trainer (default: the first visible one, else 0)")
    if judge:
        p.add_argument("--judge-url", default=None, help="URL of a running judge server, for example http://localhost:8011/v1")
        p.add_argument("--start-judge", action="store_true", help="start the judge server for the judge runs and stop it at the end")
        p.add_argument("--judge-gpu", default=None, help="GPU of the judge server started by --start-judge")
        p.add_argument("--judge-port", type=int, default=None, help="port of the judge server (default 8011)")
        p.add_argument("--judge-util", type=float, default=None,
                       help="share of GPU memory for the judge started by --start-judge (default 0.9, its own GPU)")
    else:
        p.set_defaults(judge_url=None, start_judge=False, judge_gpu=None, judge_port=None, judge_util=None)
    p.add_argument("--retries", type=int, default=5, help="attempts per run; a failed attempt resumes from the last checkpoint")
    p.add_argument("--fresh", action="store_true", help="delete the run folder first and start from step 0")
    p.add_argument("--dry-run", action="store_true", help="print the trainer command, run nothing")
    p.add_argument("--json", action="store_true", help="print the command as JSON, run nothing")


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="one run, chosen by dataset, model, method and seed")
    p.add_argument("--dataset", "-d", required=True, choices=DATASETS)
    p.add_argument("--model", "-m", required=True, choices=MODELS)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--seed", "-s", type=int, required=True)
    p.add_argument("--strong", choices=STRONG, default="labels", help="strong checker: human labels or the 32B judge")
    p.add_argument("--variant", choices=("norules",), default=None,
                   help="norules: without the known-score rules (the PSG runs of Table 1)")
    p.add_argument("--name", default=None, help="run name (default: the paper's name for this run)")
    common(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("paper", help="every run behind a table or figure of the paper, one after another")
    p.add_argument("--item", required=True, choices=ITEMS)
    p.add_argument("--dataset", "-d", choices=DATASETS)
    p.add_argument("--model", "-m", choices=MODELS)
    p.add_argument("--strong", choices=STRONG)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the seeds the paper used for each run family")
    p.add_argument("--only-missing", action="store_true",
                   help="leave out runs whose log is shipped in results/runs or that you have finished")
    common(p)
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("name", help="one run of the paper, by its name")
    p.add_argument("run_name", metavar="RUN_NAME", help="for example psg_grptabh10kl_s0")
    common(p)
    p.set_defaults(func=cmd_name)

    p = sub.add_parser("reeval", help="evaluate the untrained and the final policy of a finished run again, with "
                                      "per-image rows (needed for Table 1 only when the run has no eval_rows files)")
    p.add_argument("run_name", metavar="RUN_NAME")
    common(p, judge=False)
    p.set_defaults(func=cmd_reeval)

    p = sub.add_parser("kappa", help="run the KL cap measurement of a dataset and model, print and store the median")
    p.add_argument("--dataset", "-d", required=True, choices=DATASETS)
    p.add_argument("--model", "-m", required=True, choices=MODELS)
    common(p, judge=False)
    p.set_defaults(func=cmd_kappa)

    p = sub.add_parser("list", help="every run of the paper with its command and whether its log is shipped")
    p.add_argument("--item", default="all", choices=ITEMS)
    p.add_argument("--dataset", "-d", choices=DATASETS)
    p.add_argument("--model", "-m", choices=MODELS)
    p.add_argument("--strong", choices=STRONG)
    p.add_argument("--markdown", action="store_true", help="the table of docs/RUNS.md")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list, gpu=None)
    return ap


def main(argv=None):
    if hasattr(signal, "SIGPIPE"):  # `launch.py ... --dry-run | head` ends quietly
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    a = parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())

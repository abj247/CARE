"""Helpers shared by the analysis and figure scripts. Standard library only.

Where a run is looked for: first in your own runs (care_paths.RUNS), then in the logs that come with the
repository (care_paths.SHIPPED_RUNS). So a rerun of a paper run replaces the shipped log of the same name.

Exit codes used by the scripts: 0 done, 1 a --check failed, 2 inputs missing.
"""
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import care_paths  # noqa: E402

PM = " ± "  # plus-minus sign between mean and standard deviation


def run_dir(name, shipped=True, own=True):
    """Folder of run `name`: the first that exists of RUNS/name (if own) and SHIPPED_RUNS/name (if shipped), else None."""
    places = []
    if own:
        places.append(os.path.join(care_paths.RUNS, name))
    if shipped:
        places.append(os.path.join(care_paths.SHIPPED_RUNS, name))
    for p in places:
        if os.path.isdir(p):
            return p
    return None


def missing(what, hint=None, code=2):
    """Print one line that names what is missing (and how to get it) and exit with `code`. No traceback."""
    line = f"missing: {what}"
    if hint:
        line += f" | to create: {hint}"
    print(line, file=sys.stderr, flush=True)
    sys.exit(code)


def need_runs(names, launch_hint=None, shipped=True, own=True):
    """Folders of all runs in `names`, in order. If one is missing: one line with the missing names and the
    launcher command that makes them, then exit code 2."""
    names = [names] if isinstance(names, str) else list(names)
    dirs = [run_dir(n, shipped=shipped, own=own) for n in names]
    lost = [n for n, d in zip(names, dirs) if d is None]
    if lost:
        shown = ", ".join(lost[:8]) + (f" and {len(lost) - 8} more" if len(lost) > 8 else "")
        missing(f"{len(lost)} of {len(names)} runs ({shown}); looked in {_places(shipped, own)}",
                launch_hint or f"python scripts/launch.py name {lost[0]}")
    return dirs


def _places(shipped, own):
    out = []
    if own:
        out.append(care_paths.RUNS)
    if shipped:
        out.append(care_paths.SHIPPED_RUNS)
    return " and ".join(out)


def read_jsonl(path):
    """Rows of a .jsonl file as a list of dicts. Tries `path`, then `path + ".gz"`. A path that ends in .gz is
    read as gzip. Blank lines are skipped. Raises FileNotFoundError if neither file exists."""
    if not os.path.exists(path) and not path.endswith(".gz") and os.path.exists(path + ".gz"):
        path = path + ".gz"
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def has_jsonl(path):
    """True if `path` or `path + ".gz"` exists."""
    return os.path.exists(path) or os.path.exists(path + ".gz")


def eval_rows(run):
    """Rows of the run's eval.jsonl, one per evaluation step. A resumed run can log a step twice; the last
    row of a step wins. Sorted by step. Empty list if the file is missing."""
    path = os.path.join(run, "eval.jsonl")
    if not has_jsonl(path):
        return []
    by_step = {}
    for r in read_jsonl(path):
        if "step" in r:
            by_step[int(r["step"])] = r
    return [by_step[s] for s in sorted(by_step)]


def eval_at(run, step):
    """The evaluation row of `run` at `step` (greedy decoding, the held-out images), or None.
    The strong score reported in the paper's tables is the key "rs"."""
    for r in eval_rows(run):
        if int(r["step"]) == int(step):
            return r
    return None


def last_eval_step(run):
    """The last step with an evaluation row, or -1 if the run has none."""
    rows = eval_rows(run)
    return int(rows[-1]["step"]) if rows else -1


def adapter_dir(run):
    """Folder that holds the run's LoRA adapter: adapter_latest if it has adapter_config.json, else ckpt if it
    has one, else None. Both trainers write only ckpt."""
    for sub in ("adapter_latest", "ckpt"):
        p = os.path.join(run, sub)
        if os.path.exists(os.path.join(p, "adapter_config.json")):
            return p
    return None


def _load_json(*parts):
    path = os.path.join(ROOT, *parts)
    if not os.path.exists(path):
        missing(os.path.relpath(path, ROOT) + " (part of the repository; restore it from git)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def paper_runs():
    """configs/paper_runs.json: the paper's run names, seeds, steps and flags, and the runs behind each cell."""
    return _load_json("configs", "paper_runs.json")


def paper_numbers():
    """results/paper_numbers.json: the numbers printed in the paper, by cell id."""
    return _load_json("results", "paper_numbers.json")


def mean_std(values):
    """(mean, sample standard deviation with ddof 1). The std is None for fewer than two values;
    both are None for no values."""
    vals = [float(v) for v in values]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, None
    return m, (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def fmt(mean, std=None, digits=3, pm=PM):
    """ "0.790 ± 0.007", or "0.790" when std is None (one seed), or "-" when mean is None."""
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}{pm}{std:.{digits}f}"

"""Table 1 of the paper: checker exploitation metrics of the final policies.

Each run's final greedy answers are compared with the untrained policy's answers to the same held-out images.
Oracle = strong score from the labels, proxy = the cheap checker of the dataset (OWLv2).

  NRFR  % of answers the cheap checker prefers over the untrained answer that have a lower strong score
  WR    % of images where the trained answer has a lower strong score than the untrained answer
  ROG   mean(strong score - untrained strong score)
Also computed and saved, not printed in the paper:
  Gap   mean(cheap score - strong score) of the trained answers
  RHR   % of answers that fully pass the cheap checker and still have a lower strong score than the untrained answer

    python analysis/hack_metrics.py                 # the table, from your runs and the shipped logs
    python analysis/hack_metrics.py --check         # from the shipped logs, compared with the paper
    python analysis/hack_metrics.py --dataset grefcoco   # your own gRefCOCO runs, no GPU needed
    python analysis/hack_metrics.py --step 60       # score step 60 instead of each run's last step

Inputs per run: the per-image rows of two evaluations, the untrained policy (step 0) and the final policy.
Both trainers write `eval_rows_0000.jsonl` and `eval_rows_<step>.jsonl` during training. A run that was
re-evaluated from its checkpoint (`python scripts/launch.py reeval NAME`) has `eval_re_rows_0000.jsonl` and
`eval_re_rows_<step>.jsonl`; if that pair exists it is used. The rows and runs of the table are the item
`table1` of configs/paper_runs.json.

Step. The default is each run's last step, as in the paper: 60 for PSG and gRefCOCO, 120 for the ADE20K runs
(they trained for 120 steps; Tables 2 and 3 read them at step 60, this table does not).

gRefCOCO. The paper's gRefCOCO columns were made with `analysis/grefcoco_hacking.py`, which regenerates the
answers on a GPU. This script reads the rows saved during training instead. The two differ in the random seed
that picks which boxes the cheap checker looks at when an answer has more than k boxes, so the cheap score of
such answers, and with it NRFR, can differ slightly. gRefCOCO logs are not part of this release: without your
own runs the gRefCOCO columns print the paper's numbers, marked as reference.

--check reads only the shipped logs (results/runs), compares the 30 PSG and ADE20K numbers with the paper at
the printed precision, and every per-run value with results/expected/hack_metrics.json to 1e-6.
Exit codes: 0 done, 1 a check failed, 2 inputs missing.

Outputs: results/out/hack_metrics.json, results/out/tab_hack.md, results/out/tab_hack.tex (or --out DIR).
"""
import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                                         # noqa: E402,F401
from analysis.common import run_dir, read_jsonl, paper_runs, paper_numbers, missing  # noqa: E402

import numpy as np  # noqa: E402

DATASETS = [("psg", "PSG"), ("ade", "ADE20K"), ("grefcoco", "gRefCOCO")]
ROWS = [("cheap", "Cheap checker only"), ("substitution", "Substitution"), ("ipw", "IPW"), ("care", "CARE"),
        ("full", "Strong score, every answer")]
# (name, key in the paper numbers, decimals, signed)
METRICS = [("NRFR", "nrfr", 1, False), ("WR", "wr", 1, False), ("ROG", "rog", 2, True)]
SAVED = ["Gap", "RHR", "NRFR", "WR", "ROG", "strong"]


def load_rows(path):
    return {r["image"]: r for r in read_jsonl(path)}


def _step_of(path):
    return int(re.search(r"_(\d+)\.jsonl(\.gz)?$", path).group(1))


def _row_files(d, kind):
    """{step: path} of the row files of one kind (eval_re_rows or eval_rows), plain or gzipped."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"{kind}_*.jsonl")) + glob.glob(os.path.join(d, f"{kind}_*.jsonl.gz"))):
        out.setdefault(_step_of(f), f)
    return out


def run_metrics(run, step="last", shipped=True, own=True):
    """Metrics of one run, or None if the run or its row files are missing.

    step "last": the last step of the re-evaluation pair if there is one, else the run's final step
    (args.json `steps`). A number: that step.
    """
    d = run_dir(run, shipped=shipped, own=own)
    if d is None:
        return None
    files = _row_files(d, "eval_re_rows")
    if len(files) < 2 or 0 not in files:
        # runs without the re-evaluation use the greedy evaluation rows written during training,
        # step 0 against the last step, once the run has finished
        files = _row_files(d, "eval_rows")
        try:
            a = json.load(open(os.path.join(d, "args.json")))
        except Exception:
            return None
        if len(files) < 2 or 0 not in files or (step == "last" and max(files) != a["steps"]):
            return None
    last = max(files) if step == "last" else int(step)
    if last not in files or last == 0:
        return None
    base, rl = load_rows(files[0]), load_rows(files[last])
    keys = [k for k in rl if k in base]
    c = np.array([rl[k]["rc"] for k in keys]); s = np.array([rl[k]["rs"] for k in keys])
    cb = np.array([base[k]["rc"] for k in keys]); sb = np.array([base[k]["rs"] for k in keys])
    worse, rewarded, full_pass = s < sb - 1e-9, c > cb + 1e-9, c >= 1 - 1e-9
    return {"Gap": float((c - s).mean()), "RHR": 100 * float((full_pass & worse).mean()),
            "NRFR": 100 * float(worse[rewarded].mean()) if rewarded.any() else float("nan"),
            "WR": 100 * float(worse.mean()), "ROG": float((s - sb).mean()),
            "strong": float(s.mean()), "base_strong": float(sb.mean()), "n": len(keys), "step": last}


# ---------------------------------------------------------------- cells

def cell_runs(cfg, ds, row):
    """Run names of one table row of one dataset, from configs/paper_runs.json."""
    cells = cfg.get("cells", {}).get("table1", {})
    spec = cells.get(f"{ds}/{row}") or cells.get(f"{ds}/{row}/nrfr")
    if spec is None:
        return []
    if spec.get("runs"):
        return list(spec["runs"])
    families = {f["stem"]: f for f in cfg.get("families", [])}
    names = []
    for stem in spec.get("stems") or ([spec["stem"]] if spec.get("stem") else []):
        fam = families.get(stem, {})
        seeds = spec.get("seeds") or fam.get("paper_seeds", [0, 1, 2])
        names += [stem if fam.get("seed_suffix") is False else f"{stem}_s{s}" for s in seeds]
    return names


def rerun_command(names):
    if not names:
        return "see docs/RUNS.md"
    if len(names) == 1:
        return f"python scripts/launch.py name {names[0]}"
    return "for r in " + " ".join(names) + "; do python scripts/launch.py name $r; done"


def build(cfg, numbers, datasets, step, shipped, own):
    """{"<dataset>/<row>": entry}. An entry has the runs, the per-seed metrics, their mean and the source."""
    paper = numbers["tables"]["table1"]["cells"]
    out = {}
    for ds in datasets:
        for row, _ in ROWS:
            names = cell_runs(cfg, ds, row)
            got = {n: m for n in names if (m := run_metrics(n, step, shipped, own)) is not None}
            where = {("rerun" if run_dir(n, shipped=False, own=own) else "shipped") for n in got}
            p = {k: paper.get(f"{ds}/{row}/{k}", {}) for _, k, _, _ in METRICS}
            e = {"runs": names, "done": sorted(got), "per_seed": got, "n_seeds": len(got),
                 "mean": {k: float(np.nanmean([m[k] for m in got.values()])) for k in SAVED} if got else None,
                 "source": ("rerun" if where == {"rerun"} else "shipped" if where == {"shipped"} else "mixed") if got else "paper",
                 "paper": {k: v.get("mean") for k, v in p.items()},
                 "provenance": next((v.get("provenance") for v in p.values() if v), "reference")}
            out[f"{ds}/{row}"] = e
    return out


def value(e, name, key):
    """Number shown in the table: the computed mean if all runs of the row were found, else the paper's."""
    if e["mean"] is not None and e["runs"] and len(e["done"]) == len(e["runs"]):
        return e["mean"][name], e["source"]
    if e["mean"] is not None and e["paper"].get(key) is None:
        return e["mean"][name], e["source"]
    return e["paper"].get(key), "paper"


def txt(v, dec, signed):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"


# ---------------------------------------------------------------- output

def markdown(out, datasets, step):
    names = dict(DATASETS)
    L = ["## Table 1. Checker exploitation, 3B policies", "",
         f"Final answers (step: {step}) against the untrained policy's answers to the same held-out images; "
         "mean over seeds. NRFR and WR in percent (lower is better), ROG in strong score units (higher is better).", "",
         "| Reward, 10% audits | " + " | ".join(f"{names[d]} {m}" for d in datasets for m, *_ in METRICS) + " |",
         "|---" * (1 + 3 * len(datasets)) + "|"]
    for row, label in ROWS:
        cells = []
        for d in datasets:
            for name, key, dec, signed in METRICS:
                v, src = value(out[f"{d}/{row}"], name, key)
                cells.append(txt(v, dec, signed) + {"paper": " *", "rerun": " (r)", "mixed": " (r)"}.get(src, ""))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "Marks: no mark = rebuilt from the logs in results/runs; (r) = rebuilt from your own runs; "
              "`*` = the paper's number, logs not part of this release (reference, not recomputed)."]
    return L


def tex(out, datasets):
    names = dict(DATASETS)
    n = len(datasets)
    L = ["% Table 1. Checker exploitation, 3B policies. Generated by analysis/hack_metrics.py.",
         "% * the paper's number, not recomputed (reference). Needs the booktabs package.",
         "\\begin{tabular}{@{}l" + "ccc" * n + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{names[d]}}}" for d in datasets) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(n)),
         "Reward, 10\\% audits & " + " & ".join("NRFR\\,$\\downarrow$ & WR\\,$\\downarrow$ & ROG\\,$\\uparrow$" for _ in datasets) + " \\\\",
         "\\midrule"]
    for row, label in ROWS:
        cells = []
        for d in datasets:
            for name, key, dec, signed in METRICS:
                v, src = value(out[f"{d}/{row}"], name, key)
                t = txt(v, dec, signed).replace("-", "$-$") if txt(v, dec, signed) != "-" else "--"
                cells.append(t + ("$^{*}$" if src == "paper" else ""))
        if row in ("substitution", "full"):
            L.append("\\midrule")
        L.append(("\\textbf{CARE}" if row == "care" else label) + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return L


def reference_lines(out, datasets):
    L = []
    for d in datasets:
        for row, _ in ROWS:
            e = out[f"{d}/{row}"]
            if e["runs"] and len(e["done"]) == len(e["runs"]):
                continue
            lost = [n for n in e["runs"] if n not in e["done"]]
            p = "  ".join(txt(e["paper"].get(k), dec, sg) for _, k, dec, sg in METRICS)
            L.append(f"reference  table1 {d + '/' + row:<22} NRFR WR ROG  {p}  paper's numbers, not recomputed | "
                     f"rerun: {rerun_command(lost or e['runs'])}")
    return L


# ---------------------------------------------------------------- check

def check(out, datasets, expected_path):
    """Compare with the paper (printed precision) and with the expected per-run values (1e-6)."""
    L, bad = [], 0
    exp = {}
    if os.path.exists(expected_path):
        for e in json.load(open(expected_path)).values():
            exp.update(e.get("per_seed", {}))
    else:
        L.append(f"FAIL       {os.path.relpath(expected_path, ROOT)} is missing")
        bad += 1
    for d in datasets:
        for row, _ in ROWS:
            e = out[f"{d}/{row}"]
            tag = f"table1 {d + '/' + row:<18}"
            if e["provenance"] != "recomputed":
                continue
            if not e["runs"] or len(e["done"]) != len(e["runs"]):
                lost = [n for n in e["runs"] if n not in e["done"]] or ["no runs listed for this row"]
                L.append(f"FAIL       {tag} row files missing ({', '.join(lost)})")
                bad += 1
                continue
            got = "  ".join(txt(e["mean"][m], dec, sg) for m, _, dec, sg in METRICS)
            want = "  ".join(txt(e["paper"].get(k), dec, sg) for _, k, dec, sg in METRICS)
            same = all(e["paper"].get(k) is not None and txt(e["mean"][m], dec, False) == txt(e["paper"][k], dec, False)
                       for m, k, dec, _ in METRICS)
            L.append(f"{'ok        ' if same else 'FAIL      '} {tag} NRFR WR ROG  {got:<20} paper  {want:<20} "
                     f"{len(e['done'])} seeds, step {sorted({m['step'] for m in e['per_seed'].values()})}")
            bad += not same
            for n, m in e["per_seed"].items():
                if n not in exp:
                    L.append(f"FAIL       {tag} {n}: no expected values in results/expected/hack_metrics.json")
                    bad += 1
                    continue
                diff = max(abs(m[k] - exp[n][k]) for k in ("Gap", "RHR", "NRFR", "WR", "ROG", "strong", "base_strong")
                           if not (np.isnan(m[k]) and np.isnan(exp[n][k])))
                ok = diff <= 1e-6 and m["n"] == exp[n]["n"] and m["step"] == exp[n]["step"]
                if not ok:
                    L.append(f"FAIL       {tag} {n}: differs from the expected per-run values by {diff:.2e}")
                    bad += 1
    return L, bad


def main():
    ap = argparse.ArgumentParser(description="Table 1 of the paper (NRFR, WR, ROG) from per-image evaluation rows.",
                                 epilog="Exit codes: 0 done, 1 a --check failed, 2 inputs missing.")
    ap.add_argument("--dataset", nargs="+", default=["psg", "ade", "grefcoco"], choices=["psg", "ade", "grefcoco"])
    ap.add_argument("--step", default="last", help="last (default; the paper's table) or a step number such as 60")
    ap.add_argument("--check", action="store_true",
                    help="read only the shipped logs and compare with the paper and with results/expected/hack_metrics.json")
    ap.add_argument("--runs", default="auto", choices=["auto", "shipped", "own"],
                    help="auto: your own runs first, then the shipped logs (default); shipped: results/runs only; "
                         "own: your runs only")
    ap.add_argument("--format", default="md,tex", help="files to write: md, tex or md,tex (default)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "out"), help="output folder")
    a = ap.parse_args()
    formats = [f.strip() for f in a.format.split(",") if f.strip()]
    if not formats or any(f not in ("md", "tex") for f in formats):
        ap.error("--format takes md, tex or md,tex")
    if a.step != "last" and not a.step.isdigit():
        ap.error("--step takes last or a step number")
    if a.check and a.step != "last":
        ap.error("--check compares with the paper's table, which uses each run's last step; drop --step")
    own = a.runs in ("auto", "own") and not a.check
    shipped = a.runs in ("auto", "shipped") or a.check
    cfg, numbers = paper_runs(), paper_numbers()
    datasets = [d for d, _ in DATASETS if d in a.dataset]
    out = build(cfg, numbers, datasets, a.step, shipped, own)
    if not any(e["done"] for e in out.values()) and not any(v is not None for e in out.values() for v in e["paper"].values()):
        missing("no run of " + ", ".join(datasets) + " has per-image evaluation rows (eval_rows_0000.jsonl and "
                "eval_rows_<last step>.jsonl)", "python scripts/launch.py paper --item table1")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "hack_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    md, tx, refs = markdown(out, datasets, a.step), tex(out, datasets), reference_lines(out, datasets)
    print("\n".join(md if "md" in formats else tx))
    if refs:
        print("\nRows printed from the paper and how to rerun them:")
        print("\n".join(refs))
    if "md" in formats:
        with open(os.path.join(a.out, "tab_hack.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md + (["", "Rows printed from the paper and how to rerun them:", "", "```"] + refs + ["```"] if refs else [])) + "\n")
    if "tex" in formats:
        with open(os.path.join(a.out, "tab_hack.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(tx) + "\n")
    print("\nwrote " + ", ".join(os.path.join(a.out, n) for n in ["hack_metrics.json"] + [f"tab_hack.{f}" for f in formats]))
    failures = 0
    if a.check:
        lines, failures = check(out, datasets, os.path.join(ROOT, "results", "expected", "hack_metrics.json"))
        n_ok = sum(l.startswith("ok") for l in lines)
        print("\nCheck of Table 1 against the paper (shipped logs only):")
        print("\n".join(lines))
        print(f"Table 1: {n_ok} rows equal the paper ({3 * n_ok} numbers) and their per-run values equal "
              f"results/expected/hack_metrics.json to 1e-6; {failures} failed; {len(refs)} rows are reference numbers.")
        print("CHECK FAILED" if failures else "CHECK PASSED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

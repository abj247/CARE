"""Tables 2 and 3 of the paper: held-out strong score of each reward rule, per dataset and model size.

    python analysis/make_tables.py --table all             # both tables, from your runs and the shipped logs
    python analysis/make_tables.py --table main --check    # Table 2 from the shipped logs, compared with the paper
    python analysis/make_tables.py --table judge --check   # Table 3 (32B judge as the strong checker in training)
    python analysis/make_tables.py --table all --per-seed  # also list every run behind every cell

What a cell is. The greedy strong score `rs` on the held-out images at the report step (60), read from
`eval.jsonl` of each seed, then mean and sample standard deviation (ddof 1) over the seeds. The untrained row
is the step 0 evaluation of the runs named in configs/paper_runs.json. Which runs belong to a cell is written
only in configs/paper_runs.json; the paper's numbers are in results/paper_numbers.json.

Where a cell comes from. Each cell of the paper has a provenance class in results/paper_numbers.json:
  recomputed          every seed is in results/runs: the cell is rebuilt from the logs
  partly_recomputed   some seeds are in results/runs: the table prints the paper's number, and the shipped
                      seeds are compared one by one with the paper's value of that seed
  reference           the logs are not part of this release: the table prints the paper's number, marked,
                      together with the command that reruns the cell
A cell is rebuilt from your own runs (care_paths.RUNS) as soon as all of its seeds are there. Use
--any-seeds to build cells from fewer seeds than the paper used.

Gain recovered = (CARE - cheap only) / (strong score on every answer - cheap only), in percent, computed from
the table cells rounded to three decimals and rounded half up.

--check reads only the shipped logs (results/runs). It fails (exit code 1) if a rebuilt cell, a shipped seed
or a gain differs from the paper. Cells that cannot be rebuilt are listed as "reference" with their rerun
command. Exit codes: 0 done, 1 a check failed, 2 inputs missing.

Outputs: results/out/tab_main.{md,tex} and results/out/tab_judge.{md,tex} (or --out DIR).
"""
import argparse
import math
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                                     # noqa: E402,F401
from analysis.common import run_dir, eval_at, last_eval_step, mean_std, paper_runs, paper_numbers  # noqa: E402

TABLES = {  # --table value: (key in the two json files, output file stem, title)
    "main": ("table2", "tab_main", "Table 2. Human labels as the strong checker"),
    "judge": ("table3", "tab_judge", "Table 3. The 32B judge as the strong checker in training"),
}
SETTINGS = [("psg", "3b"), ("psg", "7b"), ("ade", "3b"), ("ade", "7b"), ("grefcoco", "3b"), ("grefcoco", "7b")]
DATASET = {"psg": "PSG", "ade": "ADE20K", "grefcoco": "gRefCOCO"}
ROWS = [("untrained", "Untrained model"), ("cheap", "Cheap checker only"), ("full", "Strong score, every answer"),
        ("audited_only", "Strong score, audited only"), ("substitution", "Substitution"), ("ipw", "IPW"),
        ("care", "CARE")]
SHARED_ROWS = ("untrained", "cheap")                   # Table 3 takes these two rows from Table 2
MARK = {"shipped": "", "rerun": " (r)", "mixed": " (r)", "paper": " *", "paper_partly": " +"}
TEX_MARK = {"shipped": "", "rerun": "", "mixed": "", "paper": "$^{*}$", "paper_partly": "$^{\\dagger}$"}
PM = " ± "


def partial(c):
    """True for a cell built from fewer seeds than the paper used (only with --any-seeds)."""
    return c["source"] in ("shipped", "rerun", "mixed") and c["n"] < c["of"]


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def show(mean, std, pm=PM):
    """ "0.790 ± 0.007", or "0.790" without a spread, or "-"."""
    if mean is None:
        return "-"
    return f3(mean) if std is None else f"{f3(mean)}{pm}{f3(std)}"


# ---------------------------------------------------------------- which runs make a cell

def cell_source(table_key, row):
    """Table 3 has no untrained and no cheap-only runs of its own: those rows are the Table 2 cells."""
    return "table2" if row in SHARED_ROWS else table_key


def run_names(spec, families, n_paper):
    """[(seed, run name, family)] of a cell of configs/paper_runs.json.

    A cell names one or more run stems. The seeds are the cell's own `seeds` if given, else the `paper_seeds`
    of the family, cut to the number of seeds the paper used for the cell. A cell may also list `runs`.
    """
    if spec.get("runs"):
        return [(i, name, None) for i, name in enumerate(spec["runs"])]
    stems = spec.get("stems") or ([spec["stem"]] if spec.get("stem") else [])
    out, seen = [], set()
    for stem in stems:
        fam = families.get(stem, {})
        seeds = spec.get("seeds")
        if seeds is None:
            seeds = list(fam.get("paper_seeds", [0, 1, 2]))
            if n_paper and len(seeds) > n_paper:
                seeds = seeds[:n_paper]
        for s in seeds:
            name = stem if fam.get("seed_suffix") is False else f"{stem}_s{s}"
            if (s, stem) in seen:
                continue
            seen.add((s, stem))
            out.append((int(s), name, fam))
    # two stems in one cell are two names of the same family: keep, per seed, the one that has a log
    by_seed = {}
    for s, name, fam in out:
        if s not in by_seed or (run_dir(by_seed[s][1]) is None and run_dir(name) is not None):
            by_seed[s] = (s, name, fam)
    return [by_seed[s] for s in sorted(by_seed)]


def rerun_command(names):
    """Shell line that launches the runs of a cell by their paper names."""
    names = list(names)
    if not names:
        return "see docs/RUNS.md"
    if len(names) == 1:
        return f"python scripts/launch.py name {names[0]}"
    return "for r in " + " ".join(names) + "; do python scripts/launch.py name $r; done"


# ---------------------------------------------------------------- one cell

def build_cell(table_key, cid, cfg, numbers, own, shipped, any_seeds):
    """Value of one cell and where it comes from.

    Returns a dict: mean, std, n (seeds used), source (shipped | rerun | mixed | paper | paper_partly),
    paper (the entry of paper_numbers.json), runs [(seed, name, value or None, where)], step, names.
    """
    paper = numbers["tables"][table_key]["cells"].get(cid, {})
    prov = paper.get("provenance", "reference")
    spec = cfg.get("cells", {}).get(table_key, {}).get(cid)
    families = {f["stem"]: f for f in cfg.get("families", [])}
    step = cfg.get("report_step", 60)
    names = []
    if spec is not None:
        step = spec.get("step", step)
        names = run_names(spec, families, paper.get("n_seeds"))
    # A reference cell is never built from shipped logs: where logs of its run names are shipped, they are
    # other runs of the same setting than the ones behind the paper's number (`reference_only` in the config).
    reference_only = prov == "reference" or bool((spec or {}).get("reference_only"))
    runs, side = [], []          # side: such shipped logs, shown for information
    for seed, name, _ in names:
        d_own = run_dir(name, shipped=False, own=True) if own else None
        d_ship = run_dir(name, shipped=True, own=False) if shipped else None
        value, where = None, None
        for d, tag in ((d_own, "rerun"), (d_ship, "shipped")):
            if d is None:
                continue
            if tag == "shipped" and reference_only:        # shipped, but not the run behind the paper's cell
                v = _rs(d, step)
                if v is not None:
                    side.append((seed, name, v))
                continue
            v = _rs(d, step)
            if v is not None:
                value, where = v, tag
                break
        runs.append((seed, name, value, where))
    got = [r for r in runs if r[2] is not None]
    complete = bool(names) and len(got) == len(names)
    out = {"cid": cid, "table": table_key, "paper": paper, "provenance": prov, "runs": runs, "side": side,
           "step": step, "names": [n for _, n, _ in names], "of": len(names), "config_note": (spec or {}).get("note"),
           "show_std": paper.get("std") is not None or not paper}
    if complete or (any_seeds and got):
        m, s = mean_std([r[2] for r in got])
        tags = {r[3] for r in got}
        out.update(mean=m, std=s if out["show_std"] else None, n=len(got),
                   source="shipped" if tags == {"shipped"} else "rerun" if tags == {"rerun"} else "mixed")
    else:
        out.update(mean=paper.get("mean"), std=paper.get("std"), n=paper.get("n_seeds"),
                   source="paper_partly" if prov == "partly_recomputed" else "paper")
    return out


def _rs(run, step):
    """Strong score of a run at `step` ("last": its last evaluation), or None if that evaluation is not logged."""
    if step == "last":
        step = last_eval_step(run)
    row = eval_at(run, step)
    return None if row is None or row.get("rs") is None else float(row["rs"])


# ---------------------------------------------------------------- gains

def gain(cheap, full, care):
    """Gain recovered in percent as an exact fraction, from cells rounded to three decimals. None if undefined."""
    if None in (cheap, full, care):
        return None
    c, f, x = (int(round(v * 1000)) for v in (cheap, full, care))
    if f == c:
        return None
    return Fraction(100 * (x - c), f - c)


def half_up(q):
    return None if q is None else math.floor(q + Fraction(1, 2))


def table_gains(cells):
    """{"psg/3b": Fraction or None, ...} for the six settings."""
    return {f"{d}/{m}": gain(cells[(d, m, "cheap")]["mean"], cells[(d, m, "full")]["mean"],
                             cells[(d, m, "care")]["mean"]) for d, m in SETTINGS}


# ---------------------------------------------------------------- output

def legend():
    return ["Marks: no mark = rebuilt from the logs in results/runs; (r) = rebuilt from your own runs; "
            "`*` = the paper's number, logs not part of this release (reference, not recomputed); "
            "`+` = the paper's number, some of its seeds are shipped (see --per-seed); "
            "(n/N seeds) = built from n of the paper's N seeds (--any-seeds)."]


def quoted_gains(gains, numbers_gains):
    """(quoted, derived): the settings whose gain the paper quotes, and those whose gain only follows from the cells."""
    skip = set(numbers_gains.get("not_quoted", []))
    keys = [f"{d}/{m}" for d, m in SETTINGS if gains.get(f"{d}/{m}") is not None]
    quoted = [k for k in keys if k in numbers_gains and k not in skip]
    return quoted, [k for k in keys if k not in quoted]


def markdown(title, cells, gains, average, numbers_gains):
    L = [f"## {title}", "",
         "Held-out strong score at step 60 (greedy answers), mean ± sample std over seeds.", "",
         "| Reward rule | " + " | ".join(f"{DATASET[d]} {m.upper()}" for d, m in SETTINGS) + " |",
         "|---" * (len(SETTINGS) + 1) + "|"]
    for row, label in ROWS:
        if row == "audited_only":
            L.append("| *10% image audits* |" + " |" * len(SETTINGS))
        vals = []
        for d, m in SETTINGS:
            c = cells[(d, m, row)]
            vals.append(show(c["mean"], c["std"]) + MARK[c["source"]] + (f" ({c['n']}/{c['of']} seeds)" if partial(c) else ""))
        L.append(f"| {label} | " + " | ".join(vals) + " |")
    L.append("| Gain recovered by CARE, % | " +
             " | ".join("-" if gains[f"{d}/{m}"] is None else str(half_up(gains[f"{d}/{m}"])) for d, m in SETTINGS) + " |")
    L += [""] + legend()
    L.append("Gain recovered = (CARE - cheap only) / (strong score on every answer - cheap only).")
    quoted, derived = quoted_gains(gains, numbers_gains)
    if quoted and derived:
        name = lambda k: f"{DATASET[k.split('/')[0]]} {k.split('/')[1].upper()}"
        L.append(f"The paper quotes the gain of {', '.join(name(k) for k in quoted)}. The other entries of the gain row "
                 f"({', '.join(name(k) for k in derived)}) are derived from the table cells and are not printed in the paper.")
    if average is not None:
        over = ", ".join(f"{DATASET[k.split('/')[0]]} {k.split('/')[1].upper()}" for k in numbers_gains.get("average_over", []))
        L.append(f"Average gain recovered over {over}: {half_up(average)}%.")
    return L


def reference_list(cells):
    """Lines that name every cell printed from the paper, with the command that reruns it."""
    L = []
    seen = set()
    for c in cells.values():
        if c["source"] not in ("paper", "paper_partly") or (c["table"], c["cid"]) in seen:
            continue
        seen.add((c["table"], c["cid"]))
        missing = [n for _, n, v, _ in c["runs"] if v is None]
        have = [n for _, n, v, _ in c["runs"] if v is not None]
        value = show(c["paper"].get("mean"), c["paper"].get("std"))
        if c["source"] == "paper_partly":
            line = (f"partly     {c['table']} {c['cid']:<26} {value:<15} paper's number; {len(have)} of "
                    f"{len(c['runs'])} seeds found ({', '.join(have) or 'none'}) | rerun the others: "
                    f"{rerun_command(missing or c['names'])}")
        else:
            line = (f"reference  {c['table']} {c['cid']:<26} {value:<15} paper's number, not recomputed | rerun: "
                    f"{rerun_command(missing or c['names'])}")
        if c["side"]:
            m_, s_ = mean_std([v for _, _, v in c["side"]])
            line += (f" | shipped logs of the same setting ({', '.join(n for _, n, _ in c['side'])}) are other runs "
                     f"than the paper's and give {show(m_, s_)}")
        if c.get("config_note"):
            line += f" | note: {c['config_note']}"
        L.append(line)
    return L


def tex(title, cells, gains):
    def cell(c):
        if c["mean"] is None:
            return "--"
        t = f3(c["mean"]) if c["std"] is None else f"{f3(c['mean'])}\\,{{\\scriptsize$\\pm$\\,{f3(c['std'])}}}"
        return t + TEX_MARK[c["source"]] + (f"$^{{({c['n']}/{c['of']})}}$" if partial(c) else "")
    L = [f"% {title}. Generated by analysis/make_tables.py.",
         "% Held-out strong score at step 60, mean and sample std over seeds. Needs the booktabs package.",
         "% * the paper's number, not recomputed (reference). dagger: the paper's number, some seeds are shipped.",
         "% (n/N): built from n of the paper's N seeds (--any-seeds).",
         "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         " & \\multicolumn{2}{c}{PSG} & \\multicolumn{2}{c}{ADE20K} & \\multicolumn{2}{c}{gRefCOCO} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Reward rule & 3B & 7B & 3B & 7B & 3B & 7B \\\\", "\\midrule"]
    for row, label in ROWS:
        if row == "audited_only":
            L += ["\\midrule", "\\multicolumn{7}{@{}l}{\\emph{10\\% image audits}} \\\\"]
        name = "\\textbf{CARE}" if row == "care" else label
        L.append(f"{name} & " + " & ".join(cell(cells[(d, m, row)]) for d, m in SETTINGS) + " \\\\")
    L += ["\\midrule",
          "Gain recovered by CARE (\\%) & " +
          " & ".join("--" if gains[f"{d}/{m}"] is None else str(half_up(gains[f"{d}/{m}"])) for d, m in SETTINGS) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
    return L


def per_seed_lines(cells):
    L = ["", "Runs behind each cell (step, strong score, where the log was found):"]
    seen = set()
    for c in cells.values():
        if (c["table"], c["cid"]) in seen:
            continue
        seen.add((c["table"], c["cid"]))
        want = c["paper"].get("per_seed", {})
        L.append(f"  {c['table']} {c['cid']}  [{c['provenance']}]  paper {show(c['paper'].get('mean'), c['paper'].get('std'))}")
        if not c["runs"]:
            L.append("      no runs listed in configs/paper_runs.json")
        for seed, name, value, where in c["runs"]:
            extra = f"  paper seed value {f3(want[str(seed)])}" if str(seed) in want else ""
            L.append(f"      {name:<24} step {c['step']!s:<4} {f3(value):<6} {where or 'no log'}{extra}")
        for seed, name, value in c["side"]:
            L.append(f"      {name:<24} step {c['step']!s:<4} {f3(value):<6} shipped, another run than the paper's")
    return L


# ---------------------------------------------------------------- check

def check_cells(cells):
    """Compare with the paper. Returns (lines, number of failures)."""
    L, bad, seen = [], 0, set()
    for c in cells.values():
        key = (c["table"], c["cid"])
        if key in seen:
            continue
        seen.add(key)
        p, tag = c["paper"], f"{c['table']} {c['cid']:<26}"
        paper_txt = show(p.get("mean"), p.get("std"))
        if c["provenance"] == "recomputed":
            if c["source"] != "shipped":
                lost = [n for _, n, v, _ in c["runs"] if v is None] or ["no runs listed for this cell"]
                L.append(f"FAIL       {tag} paper {paper_txt}: logs missing ({', '.join(lost)})")
                bad += 1
                continue
            same = f3(c["mean"]) == f3(p.get("mean")) and (p.get("std") is None or f3(c["std"]) == f3(p["std"]))
            same = same and c["n"] == p.get("n_seeds", c["n"])
            L.append(f"{'ok        ' if same else 'FAIL      '} {tag} {show(c['mean'], c['std']):<15} paper {paper_txt:<15} "
                     f"{c['n']} seed{'s' if c['n'] != 1 else ''}, shipped logs")
            bad += not same
        elif c["provenance"] == "partly_recomputed":
            want = p.get("per_seed", {})
            got = [(s, n, v) for s, n, v, w in c["runs"] if v is not None]
            if not got:
                L.append(f"FAIL       {tag} paper {paper_txt}: no shipped seed found")
                bad += 1
                continue
            for s, n, v in got:
                same = str(s) in want and f3(v) == f3(want[str(s)])
                L.append(f"{'ok seed   ' if same else 'FAIL seed '} {tag} {n} {f3(v)}  paper seed value "
                         f"{f3(want.get(str(s)))}  (cell {paper_txt} over {p.get('n_seeds')} seeds is a reference)")
                bad += not same
    return L, bad


def check_gains(table_key, gains, average, numbers):
    want = numbers.get("gains", {}).get(table_key, {})
    L, bad = [], 0
    for k, v in want.items():
        if k in gains:
            got = half_up(gains[k])
            ref = (f"expected {v}% (from the table cells, not quoted in the paper)" if k in want.get("not_quoted", [])
                   else f"paper {v}%")
            L.append(f"{'ok        ' if got == v else 'FAIL      '} {table_key} gain recovered {k:<12} {got}%  {ref}")
            bad += got != v
    if "average" in want and average is not None:
        got = half_up(average)
        L.append(f"{'ok        ' if got == want['average'] else 'FAIL      '} {table_key} gain recovered, average  "
                 f"{got}%  paper {want['average']}%")
        bad += got != want["average"]
    return L, bad


# ---------------------------------------------------------------- main

def build_table(which, cfg, numbers, own, shipped, any_seeds):
    table_key = TABLES[which][0]
    cells = {}
    for d, m in SETTINGS:
        for row, _ in ROWS:
            cells[(d, m, row)] = build_cell(cell_source(table_key, row), f"{d}/{m}/{row}", cfg, numbers,
                                            own, shipped, any_seeds)
    gains = table_gains(cells)
    want = numbers.get("gains", {}).get(table_key, {})
    over = [k for k in want.get("average_over", []) if gains.get(k) is not None]
    average = sum(gains[k] for k in over) / len(over) if over and len(over) == len(want.get("average_over", [])) else None
    return table_key, cells, gains, average


def main():
    ap = argparse.ArgumentParser(description="Tables 2 and 3 of the paper from run logs.",
                                 epilog="Exit codes: 0 done, 1 a --check failed, 2 inputs missing.")
    ap.add_argument("--table", default="all", choices=["main", "judge", "all"],
                    help="main = Table 2 (human labels), judge = Table 3 (32B judge in training)")
    ap.add_argument("--format", default="md,tex", help="files to write: md, tex or md,tex (default)")
    ap.add_argument("--check", action="store_true",
                    help="read only the shipped logs and compare every rebuilt cell and the gains with the paper")
    ap.add_argument("--per-seed", action="store_true", help="also list every run behind every cell")
    ap.add_argument("--runs", default="auto", choices=["auto", "shipped", "own"],
                    help="auto: your own runs first, then the shipped logs (default); shipped: results/runs only; "
                         "own: your runs only")
    ap.add_argument("--any-seeds", action="store_true",
                    help="build a cell from the seeds that exist, even if the paper used more")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "out"), help="output folder")
    a = ap.parse_args()
    formats = [f.strip() for f in a.format.split(",") if f.strip()]
    if not formats or any(f not in ("md", "tex") for f in formats):
        ap.error("--format takes md, tex or md,tex")
    own = a.runs in ("auto", "own") and not a.check
    shipped = a.runs in ("auto", "shipped") or a.check
    cfg, numbers = paper_runs(), paper_numbers()
    os.makedirs(a.out, exist_ok=True)
    failures = 0
    for which in (["main", "judge"] if a.table == "all" else [a.table]):
        table_key, cells, gains, average = build_table(which, cfg, numbers, own, shipped, a.any_seeds and not a.check)
        _, stem, title = TABLES[which]
        md = markdown(title, cells, gains, average, numbers.get("gains", {}).get(table_key, {}))
        refs = reference_list(cells)
        seeds = per_seed_lines(cells) if a.per_seed else []
        tx = tex(title, cells, gains)
        print("\n".join(md if "md" in formats else tx))
        if seeds:
            print("\n".join(seeds))
        if refs:
            print("\nCells printed from the paper and how to rerun them:")
            print("\n".join(refs))
        if "md" in formats:
            extra = ["", "Cells printed from the paper and how to rerun them:", "", "```"] + refs + ["```"] if refs else []
            with open(os.path.join(a.out, stem + ".md"), "w", encoding="utf-8") as f:
                f.write("\n".join(md + extra + seeds) + "\n")
        if "tex" in formats:
            with open(os.path.join(a.out, stem + ".tex"), "w", encoding="utf-8") as f:
                f.write("\n".join(tx) + "\n")
        print("\nwrote " + ", ".join(os.path.join(a.out, f"{stem}.{f}") for f in formats))
        if a.check:
            lines, bad = check_cells(cells)
            glines, gbad = check_gains(table_key, gains, average, numbers)
            n_ok = sum(l.startswith("ok") for l in lines + glines)
            print(f"\nCheck of {title.split('.')[0]} against the paper (shipped logs only):")
            print("\n".join(lines + glines))
            n_ref = sum(r.startswith("reference") for r in refs)
            other = sum(r.startswith("reference") and not r.split()[1] == table_key for r in refs)
            print(f"{title.split('.')[0]}: {n_ok} checks passed, {bad + gbad} failed; {n_ref} cells are reference "
                  f"numbers" + (f" ({other} of them are rows of Table 2 printed above this table)" if other else "") +
                  f", {len(refs) - n_ref} are checked on their shipped seeds only.")
            failures += bad + gbad
        print()
    if a.check:
        print("CHECK FAILED" if failures else "CHECK PASSED: every rebuilt cell and every gain equals the paper.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

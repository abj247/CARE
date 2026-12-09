"""Figure 4: where the wall-clock time of 60 training steps goes, full judging vs CARE, on PSG, ADE20K and gRefCOCO,
Qwen2.5-VL-3B (left) and 7B (right), with the 32B judge as the strong checker.

Components per step: generation (t_gen), cheap check (t_owl, or t_owl_s in the gRefCOCO logs), strong score (t_judge),
other (vLLM sleep and wake, weight sync and the audit estimator), gradient step = the rest of t_step (backward passes,
optimizer step and, for CARE, the KL cap passes; it matches t_grad_total in the gRefCOCO logs).

Two modes.

  python figures/make_fig4_time.py [--out DIR]
      Draws the 12 bars of the paper from results/fig4_time.data.json. Each row of that file names its source.
      Needs no runs and no data.

  python figures/make_fig4_time.py --from-runs [--out DIR]
      Recomputes the bars from train.jsonl of runs: your own runs first, then the logs that come with the
      repository. The run pairs are item "fig4" of configs/paper_runs.json. A pair is drawn when both of its runs
      have 60 logged training steps; the other pairs are listed and left out. Wall-clock time depends on the GPU and
      on who else uses it, so these are the times of the machine that made the runs, not the paper's.

The default mode writes fig4_time.pdf, fig4_time.png and fig4_time.data.json (the numbers behind the bars) to the
output folder (default figures/out). --from-runs writes fig4_time_runs.pdf, fig4_time_runs.png and
fig4_time_runs.data.json, so the paper's figure is never overwritten by your own times.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import has_jsonl, missing, paper_runs, read_jsonl, run_dir  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_FILE = Path(ROOT) / "results" / "fig4_time.data.json"
STEPS = 60
COMP = ["generation", "cheap check", "strong score", "gradient step", "other"]
COL = {"generation": "#4C72B0", "cheap check": "#DD8452", "strong score": "#C44E52", "gradient step": "#8172B3", "other": "#937860"}
INK, GRID = "#222222", "#E8E8E8"
DATASETS = ("PSG", "ADE20K", "gRefCOCO")
DS_NAME = {"psg": "PSG", "ade": "ADE20K", "grefcoco": "gRefCOCO"}
# timers that are part of t_step and belong to none of the first three components. t_swap = t_sleep + t_wake in the
# gRefCOCO logs, so it is not added again. t_guess is the audit estimator in the PSG and ADE20K logs.
OTHER = ("t_sleep", "t_wake", "t_sync", "t_label", "t_audit", "t_select", "t_feat", "t_update", "t_guess")


def run_parts(run):
    """Mean seconds per step of each component over the first 60 logged steps of the run folder `run`.
    Returns None when the run has fewer than 60 logged steps."""
    path = os.path.join(run, "train.jsonl")
    L = read_jsonl(path)[:STEPS] if has_jsonl(path) else []
    if len(L) < STEPS:
        return None
    s = lambda k: float(np.mean([d.get(k, 0) or 0 for d in L]))
    other = sum(s(k) for k in OTHER)
    p = {"generation": s("t_gen"), "cheap check": s("t_owl") or s("t_owl_s"), "strong score": s("t_judge"), "other": other}
    p["gradient step"] = s("t_step") - sum(p.values())
    return p, dict(t_grad_total=s("t_grad_total"), judge_calls=s("n_judge_calls")), not any("t_judge" in d for d in L)


def collect_from_runs():
    """Rows for draw() from the run pairs of configs/paper_runs.json, item fig4."""
    pairs = paper_runs().get("cells", {}).get("fig4", {})
    if not pairs:
        missing("item fig4 in configs/paper_runs.json (part of the repository; restore it from git)")
    rows, left_out = [], []
    for cell, pair in pairs.items():
        ds, size = cell.split("/")
        got = {}
        for rule, key in (("Full", "full"), ("CARE", "care")):
            d = run_dir(pair[key])
            got[rule] = (pair[key], run_parts(d) if d else None)
        lost = [name for name, parts in got.values() if parts is None]
        if lost:
            left_out.append(f"{DS_NAME[ds]} {size.upper()}: no 60 logged steps for {', '.join(lost)}")
            continue
        for rule, (name, (per, chk, coarse)) in got.items():
            if coarse:
                print(f"note: {name} logged no t_judge timer, so its strong score time is inside 'gradient step'")
            rows.append(dict(size=size.upper(), dataset=DS_NAME[ds], rule=rule, source=name, check=chk,
                             hours={k: per[k] * STEPS / 3600 for k in COMP}))
    for line in left_out:
        print("left out:", line)
    if not rows:
        missing("runs with 60 logged training steps for any pair of Fig. 4", "python scripts/launch.py paper --item fig4")
    return dict(steps=STEPS, unit="wall-clock hours for 60 training steps, evaluation not counted", rows=rows)


def draw(data, out, stem="fig4_time"):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.8, "ytick.labelsize": 7,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.45), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.92, bottom=0.26, wspace=0.08)
    ypos, centers = {}, {}
    for i, ds in enumerate(reversed(DATASETS)):
        base = 2.2 * i
        ypos[(ds, "CARE")], ypos[(ds, "Full")] = base + 0.2, base + 1.0
        centers[ds] = base + 0.6
    xmax = max(sum(r["hours"].values()) for r in data["rows"])
    for ax, size in zip(axes, ("3B", "7B")):
        for r in [r for r in data["rows"] if r["size"] == size]:
            y, left = ypos[(r["dataset"], r["rule"])], 0.0
            for k in COMP:
                ax.barh(y, r["hours"][k], left=left, height=0.68, color=COL[k], edgecolor="white", linewidth=0.3, zorder=3)
                left += r["hours"][k]
            ax.annotate(f"{left:.1f} h", (left, y), xytext=(2, 0), textcoords="offset points", va="center", ha="left", fontsize=6.3)
        ax.set_title(f"Qwen2.5-VL-{size}", pad=3)
        ax.set_xlim(0, xmax * 1.22); ax.set_ylim(-0.35, max(ypos.values()) + 0.55)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, linewidth=0.45)
        ax.tick_params(axis="both", length=2, width=0.5, pad=2); ax.tick_params(axis="y", length=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    keys = list(ypos)
    axes[0].set_yticks([ypos[k] for k in keys], [k[1] for k in keys])
    for ds, yc in centers.items():
        axes[0].annotate(ds, (0, yc), xytext=(-27, 0), textcoords="offset points", rotation=90, va="center", ha="center",
                         fontsize=6.6 if ds == "gRefCOCO" else 7, fontweight="bold", annotation_clip=False)
    fig.text(0.59, 0.135, "Wall-clock hours, 60 training steps", ha="center", va="center", fontsize=7.5)
    fig.legend(handles=[Patch(facecolor=COL[k], label=k) for k in COMP], loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=5,
               frameon=False, fontsize=6.0, handlelength=0.8, handletextpad=0.3, columnspacing=0.6)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", metadata={"Title": "CARE: wall-clock time by component"})
    fig.savefig(out / f"{stem}.png", dpi=300); plt.close(fig)
    (out / f"{stem}.data.json").write_text(json.dumps(data, indent=2) + "\n")
    tot = lambda r: sum(r["hours"].values())
    cut = lambda a, b: f"-{100 * (1 - b / a):.0f}%" if a > 0 else "n/a"  # a run without a t_judge timer has a = 0
    for size in ("3B", "7B"):
        for ds in DATASETS:
            f, c = [next((r for r in data["rows"] if (r["size"], r["dataset"], r["rule"]) == (size, ds, k)), None) for k in ("Full", "CARE")]
            if f is None or c is None:  # --from-runs draws only the pairs whose runs were found
                continue
            print(f"{ds:9s}{size}  full {tot(f):.2f} h  care {tot(c):.2f} h  total {cut(tot(f), tot(c))}  "
                  f"strong {f['hours']['strong score']:.2f}->{c['hours']['strong score']:.2f} h "
                  f"{cut(f['hours']['strong score'], c['hours']['strong score'])}  "
                  f"grad {f['hours']['gradient step']:.2f}->{c['hours']['gradient step']:.2f}  {c.get('check', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-runs", action="store_true",
                    help="recompute the bars from train.jsonl of runs instead of drawing the paper's values")
    ap.add_argument("--out", default=str(HERE / "out"), help="output folder (default: figures/out)")
    a = ap.parse_args()
    if a.from_runs:
        data = collect_from_runs()
    else:
        if not DATA_FILE.is_file():
            missing("results/fig4_time.data.json (part of the repository; restore it from git)")
        data = json.loads(DATA_FILE.read_text())
    stem = "fig4_time_runs" if a.from_runs else "fig4_time"
    draw(data, Path(a.out), stem)
    print("wrote", Path(a.out) / f"{stem}.pdf")


if __name__ == "__main__":
    main()

"""gRefCOCO strip for Fig. S1 (supp_calib.pdf of make_supp_figs.py): the calibration table against the mean strong score.

Training answers of the three 3B CARE runs (answers.jsonl of gtk3_kl1_s0, gtk3_kl1_s1, gtk3_kl1_s2), pooled over
steps 21-30 and 51-60. For each cheap score v (rounded to three decimals, as the table does) with at least 20
answers: the mean strong score (open circle, area by number of answers), the mean table entry g used in the rewards (blue line) and v itself
(dashed). Answers with a known score are left out.

Geometry, fonts, colours and line styles are read off supp_calib.pdf so the strip can sit under it: page width
496.8 pt, panels 109.356 x 84.399 pt with bottom at 25.1 pt, placed at the x of the two middle PSG/ADE20K panels.
The legend of the original figure serves both, so the strip has none.

The logs of the gRefCOCO runs are not part of the repository, so this script needs your own runs (the launcher
command is printed when they are missing). It needs no dataset files. The figure uses the font Liberation Sans; if
it is not installed, set CARE_FONT_DIR to a folder with its .ttf files.

  python figures/make_supp_calib_gref.py [--out DIR]      ->  supp_calib_gref.pdf, supp_calib_gref.png
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import has_jsonl, missing, need_runs, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
RUN_NAMES = [f"gtk3_kl1_s{s}" for s in range(3)]
LAUNCH = "python scripts/launch.py paper --item supp --dataset grefcoco --model 3b"
FONT_DIR = os.environ.get("CARE_FONT_DIR", "")
for f in glob.glob(os.path.join(FONT_DIR, "*.ttf")) if FONT_DIR else []:
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})

PT = 1 / 72
W, PANEL_W, PANEL_H, BOTTOM = 496.8, 109.3557074392, 84.3987372656, 25.1003376563
XS = (5.0, 123.8)  # the original panels are 118.8 pt apart; these continue that spacing to the right
W = 2 * 118.8  # two panel slots; the right margin (4.44 pt) matches the original
H = 140.4  # the height of the original, so the two images line up when set side by side
INK, BLUE, DASH, GRID = "#222222", "#2F64B0", "#8A8A8A", "#E8E8E8"
WINDOWS = ((21, 30), (51, 60))
MIN_N = 20


def load():
    rows = []
    for name, run in zip(RUN_NAMES, need_runs(RUN_NAMES, LAUNCH)):
        f = os.path.join(run, "answers.jsonl")
        if not has_jsonl(f):
            missing(f"answers.jsonl of run {name} (the training answers)", LAUNCH)
        for r in read_jsonl(f):
            if r.get("exact"):
                continue
            rows.append((r["step"], round(r["rc"], 3), r["rs"], r["g"]))
    return rows


def stats(rows, lo, hi):
    by = defaultdict(list)
    for st, v, s, g in rows:
        if lo <= st <= hi:
            by[v].append((s, g))
    out = []
    for v in sorted(by):
        xs = by[v]
        if len(xs) >= MIN_N:
            out.append((v, sum(s for s, _ in xs) / len(xs), sum(g for _, g in xs) / len(xs), len(xs)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="output folder (default: figures/out)")
    out = ap.parse_args().out
    rows = load()
    fig = plt.figure(figsize=(W * PT, H * PT), facecolor="white")
    data = [stats(rows, lo, hi) for lo, hi in WINDOWS]
    nmax = max(n for d in data for *_, n in d)
    for k, ((lo, hi), d) in enumerate(zip(WINDOWS, data)):
        ax = fig.add_axes([XS[k] / W, BOTTOM / H, PANEL_W / W, PANEL_H / H])
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
        for y in (0.0, 0.5, 1.0):
            ax.axhline(y, color=GRID, lw=0.45, zorder=0)
        ax.plot([0, 1], [0, 1], ls=(0, (3.0, 2.0)), color=DASH, lw=0.9, zorder=1)
        v = [x[0] for x in d]
        ax.plot(v, [x[2] for x in d], color=BLUE, lw=1.4, marker="o", ms=3.6, mfc=BLUE, mec=BLUE, zorder=2)
        ax.scatter(v, [x[1] for x in d], s=[6 + 46 * x[3] / nmax for x in d], facecolor="white", edgecolor=INK,
                   lw=0.8, zorder=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.8); ax.spines[sp].set_color(INK)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=6.5, width=0.5, length=2, colors=INK, pad=1.5)
        ax.set_xlabel("Cheap score $v$", fontsize=7, color=INK, labelpad=2)
        ax.set_yticklabels([])  # continues the row of supp_calib.pdf, whose first panel carries the y labels
        ax.set_title(f"gRefCOCO, steps {lo}-{hi}", fontsize=7.5, color=INK, loc="left", pad=3)
        print(f"steps {lo}-{hi}: " + ", ".join(f"v={a:.3f} s={b:.2f} T={c:.2f} n={n}" for a, b, c, n in d))
        err_c = sum(n * abs(b - a) for a, b, c, n in d) / sum(n for *_, n in d)
        err_t = sum(n * abs(b - c) for a, b, c, n in d) / sum(n for *_, n in d)
        print(f"  pooled error: cheap {err_c:.3f}, table {err_t:.3f}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "supp_calib_gref.pdf"))
    fig.savefig(os.path.join(out, "supp_calib_gref.png"), dpi=220)
    print("wrote", os.path.join(out, "supp_calib_gref.pdf"), f"{W} x {H:.1f} pt")


if __name__ == "__main__":
    main()

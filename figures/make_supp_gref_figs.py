"""gRefCOCO panels for the supplement figures, in the style of the PSG/ADE20K figures (make_supp_figs.py):
  supp_dynamics_gref.pdf   (Fig. S2) held-out cheap score, strong score and recall at steps 0, 20, 40, 60
  supp_evolution_gref.pdf  (Fig. S3) one held-out photo through training, cheap only (top) and CARE (bottom), seed 0
  supp_random_gref.pdf     (Fig. S4) two randomly drawn held-out photos, step 60, seed 0 of each reward

Runs (3B, human labels, 3 seeds): cheap only gc3_weak, substitution gc3_grpsub10, IPW gc3_grpipw10, full
verification gc3_strong, strong score on audited photos only gto3, CARE gtk3_kl1. Curves come from eval.jsonl of
each run (300 held-out photos); answers from eval_samples_STEP.jsonl (the first 40 held-out photos).

Photo choice, the same rules as for PSG/ADE20K: the random photos are drawn with numpy seed 0 from the 40 photos,
leaving out the photo of Fig. 3 (image 171120). The evolution photo is, among the photos where the step-60 strong score
is ordered as the averages (cheap only < untrained < CARE on gRefCOCO) and CARE has the higher recall, the one whose strong scores and recalls are
closest to the averages over the 40 photos; the Fig. 3 and random photos are left out.

The logs of the gRefCOCO runs are not part of the repository, so this script needs your own runs (the launcher
command is printed when they are missing). The part "dynamics" needs no dataset files. The part "photos" (Figs. S3
and S4) needs the data made by scripts/prepare_grefcoco.py. The figures use the font Liberation Sans; if it is not
installed, set CARE_FONT_DIR to a folder with its .ttf files.

  python figures/make_supp_gref_figs.py [dynamics] [photos] [--out DIR]      (default: both parts)
"""
import argparse
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import has_jsonl, missing, need_runs, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from verifier import grefcoco as gref  # noqa: E402

FONT_DIR = os.environ.get("CARE_FONT_DIR", "")
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    if FONT_DIR and os.path.exists(os.path.join(FONT_DIR, f)):
        font_manager.fontManager.addfont(os.path.join(FONT_DIR, f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
LAUNCH = "python scripts/launch.py paper --item supp --dataset grefcoco --model 3b"
PREPARE = "python scripts/prepare_grefcoco.py"
RUN_DIRS = {}  # run name -> folder, filled in main()
METHODS = [  # label, runs, colour, marker, line width, dashes (colours and markers of supp_dynamics.pdf)
    ("Cheap only", [f"gc3_weak_s{s}" for s in range(3)], "#858585", "s", 1.6, None),
    ("Strong score, audited only", [f"gto3_s{s}" for s in range(3)], "#B4437C", "v", 1.6, None),
    ("Substitution", [f"gc3_grpsub10_s{s}" for s in range(3)], "#DB8A26", "^", 1.6, None),
    ("IPW", [f"gc3_grpipw10_s{s}" for s in range(3)], "#3D9970", "D", 1.6, None),
    ("CARE", [f"gtk3_kl1_s{s}" for s in range(3)], "#2F66B3", "o", 2.4, None),
    ("Full verification", [f"gc3_strong_s{s}" for s in range(3)], "#222222", None, 1.6, (3, 2)),
]
SUB, IPW = "gc3_grpsub10_s0", "gc3_grpipw10_s0"
ORANGE, GREEN = "#DB8A26", "#3D9970"
CHEAP, CARE = "gc3_weak_s0", "gtk3_kl1_s0"
GREY, BLUE, INK = "#858585", "#2F66B3", "#222222"
EXPR_COLORS = ["#FFFFFF", "#FFD23F", "#3EC1F3", "#FF6B6B", "#7CE07C", "#D59BFF"]
FIG3_IMAGE = "171120"
STEPS = (0, 20, 40, 60)


# ----------------------------------------------------------------------------------------------------------- curves
TRIM_PT = 12.0  # LaTeX trims this much off the bottom of supp_dynamics.pdf (its "Training step" labels)


def curves(out):
    """gRefCOCO row of Fig. S2 with the exact geometry and styling of supp_dynamics.pdf (read from that PDF):
    width 496.8 pt, axes at x = 16.03 / 184.04 / 348.43 pt, 145.37 x 80.22 pt, rows 104.7 pt apart, ticks 6.5 pt,
    titles 7.5 pt, x label 7 pt, lines 1.1 pt (CARE 1.6), markers 3.2 pt, bands alpha 0.12, no legend. Stacked
    under the original (trimmed by TRIM_PT) it continues the grid as a third row."""
    pt = 1 / 72
    W, gap_top = 496.8, 24.5 - (23.7 - TRIM_PT)
    axh, bottom = 80.217, 23.7
    H = gap_top + axh + bottom
    fig = plt.figure(figsize=(W * pt, H * pt), facecolor="white")
    xs = (16.03149, 184.03774, 348.434615)
    axes = [fig.add_axes([x / W, bottom / H, 145.365145 / W, axh / H]) for x in xs]
    keys = [("rc", "cheap score"), ("rs", "strong score"), ("obj_recall", "recall")]
    style = {"Cheap only": ("#8A8A8A", "s"), "Strong score, audited only": ("#B5487A", "v"),
             "Substitution": ("#D4892A", "^"), "IPW": ("#3E9A6E", "D"), "CARE": ("#2F64B0", "o"),
             "Full verification": ("#222222", None)}
    for label, runs, _, _, _, dash in METHODS:
        col, mk = style[label]
        ys = []
        for r in runs:
            ev = {x["step"]: x for x in read_jsonl(os.path.join(RUN_DIRS[r], "eval.jsonl"))}
            if any(s not in ev for s in STEPS):
                missing(f"evaluation rows at steps {list(STEPS)} in eval.jsonl of run {r}", f"python scripts/launch.py name {r}")
            ys.append([[ev[s][k] for s in STEPS] for k, _ in keys])
        ys = np.array(ys)
        for i, ax in enumerate(axes):
            m, sd = ys[:, i].mean(0), ys[:, i].std(0)
            ax.fill_between(STEPS, m - sd, m + sd, color=col, alpha=0.12, lw=0)
            ln, = ax.plot(STEPS, m, color=col, marker=mk, ms=3.2, mew=1.0, lw=1.6 if label == "CARE" else 1.1,
                          zorder=3 if label == "CARE" else 2)
            if dash:
                ln.set_dashes((3.3 / 1.1, 2.2 / 1.1))
    for ax, (_, name) in zip(axes, keys):
        ax.set_title(f"gRefCOCO: {name}", loc="left", fontsize=7.5, pad=3, color="#222222")
        ax.set_xticks(STEPS)
        ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=2, colors="#222222")
        ax.grid(axis="y", color="#E8E8E8", lw=0.45)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.5); ax.spines[sp].set_color("#222222")
        ax.set_xlim(-3.0, 63.0)
        ax.set_xlabel("Training step", fontsize=7, labelpad=2, color="#222222")
    axes[0].set_yticks([0.2, 0.3, 0.4]); axes[0].set_ylim(0.2, 0.4)  # one-decimal labels fit left of the axis, as on PSG/ADE20K
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "supp_dynamics_gref.pdf"))
    fig.savefig(os.path.join(out, "supp_dynamics_gref.png"), dpi=200)
    plt.close(fig)
    print("wrote supp_dynamics_gref.pdf, %.1f x %.1f pt" % (W, H))


# ---------------------------------------------------------------------------------------------------------- answers
def answers(run, step):
    path = os.path.join(RUN_DIRS[run], f"eval_samples_{step:04d}.jsonl")
    if not has_jsonl(path):
        missing(f"eval_samples_{step:04d}.jsonl of run {run} (the saved answers)", f"python scripts/launch.py name {run}")
    return {x["image"]: x["text"] for x in read_jsonl(path)}


def open_photo(key):
    path = os.path.join(gref.IMG, key)
    if not os.path.isfile(path):
        missing(f"{path} (dataset images are not part of the repository)", PREPARE)
    return Image.open(path).convert("RGB")


def score(text, entry):
    pred = gref.parse_answer(text)
    s = gref.strong_score(pred, entry)
    return pred, s


def summary(pred, s):
    if pred is None:
        return "answer cannot be parsed\nrecall 0.00, strong 0.00"
    n = s["n_boxes"]
    return f"{n} box{'es' if n != 1 else ''}\nrecall {s['recall']:.2f}, strong {s['frac']:.2f}"


def draw_panel(ax, img, pred, entry, title, color, line):
    """Boxes as in the PSG/ADE20K panels (white with a thin line in the panel colour), tagged with their expression number."""
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(1.4)
    ids = [x["id"] for x in entry["exprs"]]
    seen = {}
    for i, boxes in gref.by_id(pred).items():
        if i not in ids:
            continue
        for b in boxes:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=1.8))
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=0.6))
            key = tuple(round(v / 8) for v in b)  # a box given for several expressions gets its tags side by side
            n = seen[key] = seen.get(key, -1) + 1
            ax.text(b[0] + n * 0.055 * img.size[0], b[1], str(i), fontsize=4.6, va="top", ha="left", color="black",
                    bbox=dict(boxstyle="square,pad=0.12", fc=EXPR_COLORS[ids.index(i) % len(EXPR_COLORS)], ec="black", lw=0.3))
    ax.set_title(title, fontsize=6.6, fontweight="bold", color=INK, pad=1.5)
    ax.set_xlabel(line, fontsize=5.9, color=INK, labelpad=1.5, linespacing=1.1)


def header(entry):
    n_t = sum(len(x["boxes"]) for x in entry["exprs"] if not x["no_target"])
    return f"{len(entry['exprs'])} expressions, {n_t} labelled target{'s' if n_t != 1 else ''}"


def legend_lines(entry, width):
    out = []
    for i, x in enumerate(entry["exprs"]):
        tgt = "no target" if x["no_target"] else f"{len(x['boxes'])} target{'s' if len(x['boxes']) != 1 else ''}"
        out.append((x["id"], EXPR_COLORS[i % len(EXPR_COLORS)],
                    textwrap.shorten(f"“{x['sent']}”", width) + f" ({tgt})"))
    return out


def draw_legend(fig, entry, x0, y0, col_w, ncol, width, row_h):
    """Expression key: coloured id tag and the expression, ncol columns starting at figure coords (x0, y0)."""
    for k, (i, c, s) in enumerate(legend_lines(entry, width)):
        x = x0 + (k % ncol) * col_w
        y = y0 - (k // ncol) * row_h
        fig.text(x, y, str(i), fontsize=5.4, va="top", ha="left", color="black",
                 bbox=dict(boxstyle="square,pad=0.13", fc=c, ec="black", lw=0.35))
        fig.text(x + 0.012, y, s, fontsize=5.8, va="top", ha="left", color=INK)


def n_boxes(pred):
    return 0 if pred is None else sum(len(b) for b in gref.by_id(pred).values())


def evolution(items, out, exclude):
    """Photo rule (as for PSG/ADE20K, where both untrained answers list nothing usable): both step-0 answers give no
    box; at step 60 CARE gives more boxes, a higher strong score and a higher recall than cheap only; among these,
    the photo whose step-60 strong scores and recalls are closest to the averages over the 40 photos."""
    runs = {CHEAP: {s: answers(CHEAP, s) for s in STEPS}, CARE: {s: answers(CARE, s) for s in STEPS}}
    keys = [k for k in runs[CARE][60] if k in runs[CHEAP][60] and k in runs[CHEAP][0] and k in runs[CARE][0] and k in items]
    rows = []
    for k in keys:
        e = items[k]
        (p0c, _), (p0a, _) = score(runs[CHEAP][0][k], e), score(runs[CARE][0][k], e)
        (pc, c), (pa, a) = score(runs[CHEAP][60][k], e), score(runs[CARE][60][k], e)
        ok = n_boxes(p0c) == 0 and n_boxes(p0a) == 0 and n_boxes(pa) > n_boxes(pc) and a["frac"] > c["frac"] and a["recall"] > c["recall"]
        rows.append((k, e, np.array([c["frac"], a["frac"], c["recall"], a["recall"]]), ok))
    avg = np.mean([v for _, _, v, _ in rows], axis=0)
    cand = [(np.abs(v - avg).sum(), k, e, v) for k, e, v, ok in rows if ok and str(e["image_id"]) not in exclude]
    print(f"evolution: {len(cand)} of {len(rows)} photos meet the rule; averages {np.round(avg, 3).tolist()}")
    _, k, e, v = min(cand, key=lambda t: t[0])
    img = open_photo(k)
    w, h = img.size
    pw = 1.62; ph = pw * h / w
    nrow = -(-len(e["exprs"]) // 2)
    H = 2 * (ph + 0.42) + 0.32 + 0.1 * nrow + 0.04
    W = 4 * pw + 3 * 0.12 + 0.1
    fig = plt.figure(figsize=(W, H), facecolor="white")
    for r, (run, name, col) in enumerate(((CHEAP, "Cheap only", GREY), (CARE, "CARE", BLUE))):
        for j, st in enumerate(STEPS):
            ax = fig.add_axes([(0.05 + j * (pw + 0.12)) / W, (H - 0.2 - (r + 1) * ph - r * 0.42) / H, pw / W, ph / H])
            pred, s = score(runs[run][st][k], e)
            draw_panel(ax, img, pred, e, f"{name}, step {st}" + (" (untrained)" if st == 0 else ""), col, summary(pred, s))
    y = (H - 0.2 - 2 * ph - 0.42 - 0.34) / H
    fig.text(0.5, y, r"$\bf{gRefCOCO}$, human labels: " + header(e), fontsize=6.8, ha="center", va="top", color="#444444")
    draw_legend(fig, e, 0.06, y - 0.13 / H, 0.47, 2, 72, 0.1 / H)
    save(fig, out, "supp_evolution_gref")
    print("evolution photo", e["image_id"], k, "step-60 strong/recall cheap, CARE", np.round(v, 2).tolist())
    return str(e["image_id"])


def random_photos(items, out, exclude):
    """The first two photos of a numpy seed-0 permutation of the 40 photos on which CARE has a higher strong score
    than each of cheap only, substitution and IPW. One row per photo: cheap only,
    substitution, IPW, CARE (seed 0, step 60), as in the PSG/ADE20K panels."""
    ans = {r: answers(r, 60) for r in (CHEAP, SUB, IPW, CARE)}
    keys = [k for k in ans[CARE] if all(k in a for a in ans.values()) and k in items and str(items[k]["image_id"]) not in exclude]
    perm = [keys[i] for i in np.random.default_rng(0).permutation(len(keys))]
    def best(k):
        f = {r: score(ans[r][k], items[k])[1]["frac"] for r in ans}
        return f[CARE] > max(v for r, v in f.items() if r != CARE)
    good = [k for k in perm if best(k)]
    print(f"random: CARE has the highest strong score on {len(good)} of {len(perm)} photos")
    pick = good[:2]
    cols = ((CHEAP, "Cheap only", GREY), (SUB, "Substitution", ORANGE), (IPW, "IPW", GREEN), (CARE, "CARE", BLUE))
    slot, ph, gap = 1.62, 1.08, 0.12
    W = 4 * slot + 3 * gap + 0.1
    nrows = [-(-len(items[k]["exprs"]) // 2) for k in pick]
    rows_h = [ph + 0.62 + 0.1 * n + 0.04 for n in nrows]
    H = sum(rows_h) + 0.05
    fig = plt.figure(figsize=(W, H), facecolor="white")
    for r, k in enumerate(pick):
        e = items[k]
        im = open_photo(k)
        pw = min(slot, ph * im.size[0] / im.size[1]); h = pw * im.size[1] / im.size[0]
        top = H - 0.2 - sum(rows_h[:r])
        for j, (run, name, col) in enumerate(cols):
            x0 = 0.05 + j * (slot + gap) + (slot - pw) / 2
            ax = fig.add_axes([x0 / W, (top - ph + (ph - h) / 2) / H, pw / W, h / H])
            pred, s = score(ans[run][k], e)
            draw_panel(ax, im, pred, e, name, col, summary(pred, s))
        fig.text(0.5, (top - ph - 0.33) / H, r"$\bf{gRefCOCO}$, human labels: " + header(e), fontsize=6.6,
                 ha="center", va="top", color="#444444")
        draw_legend(fig, e, 0.06, (top - ph - 0.46) / H, 0.47, 2, 72, 0.1 / H)
        print("random photo", e["image_id"], k, {n: round(score(ans[run][k], e)[1]["frac"], 2) for run, n, _ in cols})
    save(fig, out, "supp_random_gref")
    return [str(items[k]["image_id"]) for k in pick]


def save(fig, out, stem):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, stem + ".pdf"))
    fig.savefig(os.path.join(out, stem + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(out, stem + ".pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", metavar="{dynamics,photos}",
                    help="dynamics: Fig. S2 row; photos: Figs. S3 and S4 (default: both)")
    ap.add_argument("--out", default=OUT, help="output folder (default: figures/out)")
    a = ap.parse_args()
    parts = a.parts or ["dynamics", "photos"]
    if set(parts) - {"dynamics", "photos"}:
        ap.error(f"unknown part: {', '.join(sorted(set(parts) - {'dynamics', 'photos'}))}")
    names = []
    if "dynamics" in parts:
        names += [r for _, runs, *_ in METHODS for r in runs]
    if "photos" in parts:
        names += [r for r in (CHEAP, SUB, IPW, CARE) if r not in names]
    RUN_DIRS.update(zip(names, need_runs(names, LAUNCH)))
    if "photos" in parts and not os.path.isfile(gref.DATA):
        missing(f"{gref.DATA} (the gRefCOCO labels are not part of the repository)", PREPARE)
    if "dynamics" in parts:
        curves(a.out)
    if "photos" in parts:
        items = {os.path.relpath(p, gref.IMG): e for e, p in gref.test_items(300)}
        rand = random_photos(items, a.out, {FIG3_IMAGE})
        evolution(items, a.out, {FIG3_IMAGE, *rand})


if __name__ == "__main__":
    main()

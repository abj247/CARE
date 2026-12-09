"""gRefCOCO panel of Figure 3 (qualitative comparison): cheap only next to CARE on one held out photo.

Uses the greedy answers each run saved at step 60 (eval_samples_0060.jsonl in the run folder, the first 40 held out
photos), so nothing is regenerated. Style follows the PSG and ADE20K panels (make_fig3_qual.py): dataset header,
"Cheap only" in grey and "CARE" in blue above each photo, boxes in white, a one line summary under each photo. Boxes
of every expression are drawn; the legend on the right gives the expressions and their labelled targets.

The logs of the gRefCOCO runs are not part of the repository, so this script needs your own runs (the launcher
command is printed when they are missing) and the data made by scripts/prepare_grefcoco.py.

  python figures/make_fig3_gref.py --list                      # rank candidate photos
  python figures/make_fig3_gref.py [--cheap gc3_weak_s0 --care gtk3_kl1_s0 --image 171120] [--out DIR]
      ->  fig3_qual_gref.pdf, fig3_qual_gref.png
"""
import argparse
import json
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import missing, need_runs, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from verifier import grefcoco as gref  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
PREPARE = "python scripts/prepare_grefcoco.py"
CARE_BLUE, GREY, INK = "#2A62B0", "#7A7A7A", "#222222"
EXPR_COLORS = ["#FFFFFF", "#FFD23F", "#3EC1F3", "#FF6B6B", "#7CE07C", "#D59BFF"]


def answers(run_dir, step=60):
    path = os.path.join(run_dir, f"eval_samples_{step:04d}.jsonl")
    return {x["image"]: x["text"] for x in read_jsonl(path)}


def summary(pred, entry):
    s = gref.strong_score(pred, entry)
    return s, sum(len(o["boxes"] or []) for o in pred or [])


def candidates(cheap, care, items):
    rows = []
    for e, p in items:
        key = os.path.relpath(p, gref.IMG)
        if key not in cheap or key not in care:
            continue
        pc, pa = gref.parse_answer(cheap[key]), gref.parse_answer(care[key])
        sc, nc = summary(pc, e)
        sa, na = summary(pa, e)
        n_t = sum(len(x["boxes"]) for x in e["exprs"] if not x["no_target"])
        rows.append(dict(image_id=e["image_id"], n_expr=len(e["exprs"]), n_targets=n_t,
                         cheap_strong=sc["frac"], care_strong=sa["frac"], cheap_recall=sc["recall"],
                         care_recall=sa["recall"], cheap_boxes=nc, care_boxes=na, gain=sa["frac"] - sc["frac"]))
    return sorted(rows, key=lambda r: -r["gain"])


def draw_answer(ax, img, pred, entry, title, color, line):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color); s.set_linewidth(1.6 if color == CARE_BLUE else 0.6)
    ids = [x["id"] for x in entry["exprs"]]
    for o in pred or []:
        if o["id"] not in ids:
            continue
        c = EXPR_COLORS[ids.index(o["id"]) % len(EXPR_COLORS)]
        for b in o["boxes"] or []:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="black", lw=2.2))
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.1))
            ax.text(b[0] + 4, b[1] + 4, str(o["id"]), fontsize=5.2, color="black", va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.12", fc=c, ec="none"))
    ax.set_title(title, fontsize=7, color=color, fontweight="bold", pad=2)
    ax.set_xlabel(line, fontsize=6.3, color=INK, labelpad=2, linespacing=1.15)


def draw(cheap, care, items, image_id, out):
    found = [(e, p) for e, p in items if str(e["image_id"]) == str(image_id)]
    if not found:
        missing(f"image {image_id} among the held out photos (see --list)")
    entry, path = found[0]
    key = os.path.relpath(path, gref.IMG)
    if key not in cheap or key not in care:
        missing(f"saved answers for image {image_id} in both runs (see --list)")
    if not os.path.isfile(path):
        missing(f"{path} (dataset images are not part of the repository)", PREPARE)
    img = Image.open(path).convert("RGB")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    w, h = img.size
    ph = 1.06  # photo height in inches, matching the photo row of the PSG and ADE20K panels
    pw = ph * w / h
    legend_w = 2.35
    fig = plt.figure(figsize=(2 * pw + legend_w + 0.25, ph + 0.62), facecolor="white")
    W, H = fig.get_size_inches()
    y0, hh = 0.30 / H, ph / H
    axes = [fig.add_axes([0.03 / W, y0, pw / W, hh]), fig.add_axes([(0.08 + pw) / W, y0, pw / W, hh])]
    for ax, run_text, title, color in ((axes[0], cheap[key], "Cheap only", GREY), (axes[1], care[key], "CARE", CARE_BLUE)):
        pred = gref.parse_answer(run_text)
        s, n = summary(pred, entry)
        draw_answer(ax, img, pred, entry, title, color,
                    f"{n} box{'es' if n != 1 else ''}\nrecall {s['recall']:.2f}, strong {s['frac']:.2f}")
    # header over the two photos, as in the other datasets of the figure
    n_t = sum(len(x["boxes"]) for x in entry["exprs"] if not x["no_target"])
    fig.text((0.05 + pw) / W, 1 - 0.07 / H, "gRefCOCO", fontsize=7.5, fontweight="bold", ha="right", va="top", color=INK)
    fig.text((0.09 + pw) / W, 1 - 0.07 / H, f"labels: {n_t} target{'s' if n_t != 1 else ''}, "
             f"{len(entry['exprs'])} expressions", fontsize=7, ha="left", va="top", color=INK)
    # expression legend
    lx = (0.18 + 2 * pw) / W
    y = 1 - 0.30 / H
    for i, x in enumerate(entry["exprs"]):
        c = EXPR_COLORS[i % len(EXPR_COLORS)]
        tgt = "no target" if x["no_target"] else f"{len(x['boxes'])} target{'s' if len(x['boxes']) != 1 else ''}"
        lines = textwrap.wrap(f"“{x['sent']}” ({tgt})", 44)
        if len(lines) > 2:  # keep two lines, and keep the target count visible
            lines = [lines[0], textwrap.shorten(" ".join(lines[1:-1]), 44 - len(tgt) - 6, placeholder="…") + f"” ({tgt})"]
        fig.text(lx, y, str(x["id"]), fontsize=5.6, va="top", ha="left", color="black",
                 bbox=dict(boxstyle="square,pad=0.15", fc=c, ec="black", lw=0.4))
        fig.text(lx + 0.14 / W, y, "\n".join(lines[:2]), fontsize=6.0, va="top", ha="left", color=INK, linespacing=1.1)
        y -= (0.13 + 0.10 * (min(len(lines), 2) - 1)) / H
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, "fig3_qual_gref")
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=300)
    plt.close(fig)
    print("wrote", stem + ".pdf", "image", image_id, key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cheap", default="gc3_weak_s0", help="cheap only run")
    ap.add_argument("--care", default="gtk3_kl1_s0", help="CARE run")
    ap.add_argument("--cheap_step", type=int, default=60, help="step of the cheap only run's saved answers")
    ap.add_argument("--image", default="171120", help="COCO image id of the photo (default: the paper's photo)")
    ap.add_argument("--list", action="store_true", help="print the 15 photos with the largest gain and draw nothing")
    ap.add_argument("--out", default=OUT, help="output folder (default: figures/out)")
    a = ap.parse_args()
    cheap_dir, care_dir = need_runs([a.cheap, a.care],
                                    "python scripts/launch.py paper --item fig3 --dataset grefcoco")
    if not os.path.isfile(gref.DATA):
        missing(f"{gref.DATA} (the gRefCOCO labels are not part of the repository)", PREPARE)
    items = gref.test_items(300)
    cheap, care = answers(cheap_dir, a.cheap_step), answers(care_dir)
    if a.list:
        for r in candidates(cheap, care, items)[:15]:
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
        return
    draw(cheap, care, items, a.image, a.out)


if __name__ == "__main__":
    main()

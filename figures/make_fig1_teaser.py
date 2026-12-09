"""Figure 1 (teaser, one column): the cheap checker's blind spot on one held out PSG photo.

Left: the cheap only run (psg_weak_s0), right: CARE (psg_grptabh10kl_s0), greedy answers at step 60, boxes drawn.
Under each photo: what the answer lists, the cheap (OWLv2) and strong scores. Scores are cached in
fig1_photo_scores.json (the cheap score needs the OWLv2 detector).

The saved answers of both runs come with the repository. The photo and the PSG labels do not: run
scripts/prepare_psg.py first.

  python figures/make_fig1_teaser.py [--out DIR]      ->  fig1_teaser.pdf, fig1_teaser.png
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import missing, need_runs, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from verifier import psg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PHOTO, STEP = "val2017/000000300341.jpg", 60
PANELS = [("psg_weak_s0", "Cheap only", "#6e6e6e"), ("psg_grptabh10kl_s0", "CARE", "#1f5fa8")]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})
RUN_DIRS = {}


def answer(run):
    rows = read_jsonl(os.path.join(RUN_DIRS[run], f"eval_samples_{STEP:04d}.jsonl"))
    return [r for r in rows if r["image"] == PHOTO][0]["text"]


def count_str(cats):
    return ", ".join(f"{n} {c}" for c, n in sorted(Counter(cats).items(), key=lambda x: -x[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="output folder (default: figures/out)")
    a = ap.parse_args()
    names = [run for run, _, _ in PANELS]
    RUN_DIRS.update(zip(names, need_runs(names)))
    for path in (psg.PSG, os.path.join(psg.COCO, PHOTO)):
        if not os.path.isfile(path):
            missing(f"{path} (PSG labels and COCO photos are not part of the repository)",
                    "python scripts/prepare_psg.py")
    sc = json.load(open(os.path.join(HERE, "fig1_photo_scores.json")))
    entry = [e for e, _ in psg.test_items(300) if e["file_name"] == PHOTO][0]
    gt = count_str([o["category"] for o in psg.gt_objects(entry)])
    img = Image.open(os.path.join(psg.COCO, PHOTO)).convert("RGB")
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.72), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for ax, (run, name, col) in zip(axs, PANELS):
        ax.imshow(img, interpolation="lanczos")
        pred = psg.parse_answer(answer(run)) or []
        for o in pred:
            if o["box"]:
                x1, y1, x2, y2 = o["box"]
                r = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.0)
                r.set_path_effects(halo)
                ax.add_patch(r)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, img.width); ax.set_ylim(img.height, 0)
        for s in ax.spines.values():
            s.set_edgecolor(col); s.set_linewidth(1.2)
        ax.set_title(name, fontsize=7.5, color=col, fontweight="bold", pad=2)
        s = sc[run]
        ax.set_xlabel(f"lists {count_str([o['category'] for o in pred if o['category']])}\n"
                      f"cheap {s['cheap']:.2f}   strong {s['strong']:.2f}", fontsize=6.6, labelpad=2, linespacing=1.15)
    fig.supxlabel(f"Human labels: {gt}", fontsize=6.6, color="#444444")
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig1_teaser.pdf"))
    fig.savefig(os.path.join(a.out, "fig1_teaser.png"), dpi=200)
    print("labels:", gt, {r: sc[r] for r, _, _ in PANELS})
    print("wrote", os.path.join(a.out, "fig1_teaser.pdf"))


if __name__ == "__main__":
    main()

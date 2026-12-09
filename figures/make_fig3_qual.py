"""Figure 3 (qualitative), PSG and ADE20K panels: the cheap only policy names a few safe objects, CARE names the scene.

One held out image per dataset, the saved greedy answers of seed 0, boxes drawn. Each image is the one of the 40
saved test images with the largest gap in strong score plus recall between the two runs (PSG: the image of Figure 1
excluded). Under each panel: what the answer lists, object recall and the strong score.

Step of the answers: PSG 60, ADE20K 120 (the ADE20K 3B runs trained 120 steps), as in the paper. --step N uses step N
for both datasets. If a run has no saved answers at the chosen step (a rerun that stopped at 60), the last evaluation
step of the two runs is used and printed.

The saved answers come with the repository. The images and labels do not: run scripts/prepare_psg.py and
scripts/prepare_ade.py first. The gRefCOCO panel is made by make_fig3_gref.py. The paper's figure places the three
panels by hand; this script rebuilds the panels, not that layout.

  python figures/make_fig3_qual.py [--step N] [--out DIR]      ->  fig3_qual.pdf, fig3_qual.png
"""
import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import has_jsonl, last_eval_step, missing, need_runs, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from PIL import Image  # noqa: E402

from verifier import psg  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
FIG1_PHOTO = "val2017/000000300341.jpg"
# panel name, dataset, cheap only run, CARE run, step of the saved answers, images left out
CASES = [("PSG", "psg", "psg_weakxb_s0", "psg_grptabh10kl_s0", 60, (FIG1_PHOTO,)),
         ("ADE20K", "ade", "ade_weak_s0", "ade_grptabh10kl_s0", 120, ())]
PREPARE = {"psg": "python scripts/prepare_psg.py", "ade": "python scripts/prepare_ade.py --download"}
C = {"cheap": "#6e6e6e", "care": "#1f5fa8"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42})
RUN_DIRS = {}


def samples_path(run, step):
    return os.path.join(RUN_DIRS[run], f"eval_samples_{step:04d}.jsonl")


def samples(run, step):
    return {r["image"]: r["text"] for r in read_jsonl(samples_path(run, step))}


def pick_step(runs, step):
    """`step` if both runs saved answers there, else the last evaluation step both runs reached."""
    if all(has_jsonl(samples_path(r, step)) for r in runs):
        return step
    last = min(last_eval_step(RUN_DIRS[r]) for r in runs)
    if last < 0 or not all(has_jsonl(samples_path(r, last)) for r in runs):
        missing(f"saved answers (eval_samples_{step:04d}.jsonl) of {' and '.join(runs)}",
                f"python scripts/launch.py name {runs[0]}")
    print(f"{' and '.join(runs)}: no saved answers at step {step}, using step {last}")
    return last


def count_str(cats):
    return ", ".join(f"{n} {c}" for c, n in Counter(cats).most_common())


def photo_case(name, ds, cheap_run, ours_run, step, exclude=()):
    psg.use(ds)
    items = {e["file_name"]: (e, p) for e, p in psg.test_items(300)}
    a, b = samples(cheap_run, step), samples(ours_run, step)
    rows = []
    for img in (a.keys() & b.keys()) - set(exclude):
        e, p = items[img]
        out = {}
        for k, t in (("cheap", a[img]), ("care", b[img])):
            pred = psg.parse_answer(t) or []
            an = psg.annotation_score(pred, e)
            out[k] = (pred, an["recall"], an["frac"])
        rows.append((out["care"][2] - out["cheap"][2] + out["care"][1] - out["cheap"][1], img, e, p, out))
    _, img, e, p, out = max(rows, key=lambda r: r[0])
    gt = count_str([o["category"] for o in psg.gt_objects(e)])
    panels = {k: dict(boxes=[o["box"] for o in pred if o["box"]], lists=count_str([o["category"] for o in pred if o["category"]]),
                      recall=rec, strong=st) for k, (pred, rec, st) in out.items()}
    psg.use("psg")
    return name, p, gt, panels


def short(s, n=34):
    return s if len(s) <= n else s[:n - 1].rsplit(", ", 1)[0] + ", ..."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=None,
                    help="step of the saved answers for both datasets (default: PSG 60, ADE20K 120, as in the paper)")
    ap.add_argument("--out", default=OUT, help="output folder (default: figures/out)")
    a = ap.parse_args()
    names = [r for c in CASES for r in c[2:4]]
    RUN_DIRS.update(zip(names, need_runs(names)))
    for ds, labels, images in (("psg", psg.PSG, os.path.join(psg.COCO, "val2017")), ("ade", psg.ADE, psg.ADE_IMG)):
        if not os.path.isfile(labels) or not os.path.isdir(images):
            missing(f"{labels if not os.path.isfile(labels) else images} "
                    "(dataset labels and images are not part of the repository)", PREPARE[ds])
    cases = []
    for name, ds, cheap_run, ours_run, step, exclude in CASES:
        step = pick_step((cheap_run, ours_run), a.step if a.step is not None else step)
        cases.append(photo_case(name, ds, cheap_run, ours_run, step, exclude=exclude))
    fig = plt.figure(figsize=(6.875, 1.95), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.0, wspace=0.015, hspace=0.0)
    subs = fig.subfigures(1, len(cases), wspace=0.0)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for sf, (name, path, gt, panels) in zip(subs, cases):
        axs = sf.subplots(1, 2)
        if not os.path.isfile(path):
            missing(f"{path} (dataset images are not part of the repository)", PREPARE["ade" if name == "ADE20K" else "psg"])
        img = Image.open(path).convert("RGB")
        for ax, (k, title) in zip(axs, (("cheap", "Cheap only"), ("care", "CARE"))):
            pnl = panels[k]
            ax.imshow(img, interpolation="lanczos")
            for x1, y1, x2, y2 in pnl["boxes"]:
                r = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=C[k], lw=0.9)
                r.set_path_effects(halo)
                ax.add_patch(r)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlim(0, img.width); ax.set_ylim(img.height, 0)
            for s in ax.spines.values():
                s.set_edgecolor(C[k]); s.set_linewidth(1.1)
            ax.set_title(title, fontsize=6.3, color=C[k], fontweight="bold", pad=1.5)
            ax.set_xlabel(f"{short(pnl['lists'])}\nrecall {pnl['recall']:.2f}, strong {pnl['strong']:.2f}", fontsize=5.8,
                          labelpad=1.5, linespacing=1.1)
        sf.suptitle(f"$\\bf{{{name}}}$   labels: {short(gt, 40)}", fontsize=6.4, color="#333333", y=1.0)
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig3_qual.pdf"))
    fig.savefig(os.path.join(a.out, "fig3_qual.png"), dpi=200)
    for name, path, gt, panels in cases:
        print(name, os.path.basename(path), gt, {k: (v["lists"], round(v["recall"], 2), round(v["strong"], 2)) for k, v in panels.items()})
    print("wrote", os.path.join(a.out, "fig3_qual.pdf"))


if __name__ == "__main__":
    main()

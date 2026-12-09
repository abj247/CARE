"""Supplement: qualitative analyses of the 3B runs on PSG and ADE20K, all at step 60.

Parts and their outputs (in figures/out, or the folder given with --out):
  dynamics        supp_dynamics.pdf    held-out cheap score, strong score and recall over training, each reward (3 seeds, mean and std)
  error_types     tab_supp_errors.tex  error types of the final answers on the saved held-out images (3 seeds)
  calibration     supp_calib.pdf       training answers of CARE: mean strong score per cheap score against the table's estimate
  evolution       supp_evolution.pdf   one held-out image per dataset: the cheap-only run and the CARE run at steps 0, 20, 40, 60
  random_answers  supp_random.pdf      randomly drawn held-out images (fixed seed): the four audited rewards and cheap only, step 60
  supp_qual.json  every number behind the parts that were run (parts made earlier in the same folder are kept)

  python figures/make_supp_figs.py [dynamics error_types calibration evolution random_answers] [--out DIR]

Data. The logs of the 36 runs used here come with the repository (results/runs); your own runs of the same name are
used first. dynamics, error_types and calibration need nothing else: without data/ the labels of the 40 saved
held-out images per dataset are read from results/labels_mini. evolution and random_answers draw on the dataset
images, so they need scripts/prepare_psg.py and scripts/prepare_ade.py. With no part named, every part is made and
the two image parts are skipped with a message when the images are missing. A part named on the command line that
cannot be made ends the script with exit code 2.
"""
import argparse
import collections
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402, F401
from analysis.common import has_jsonl, missing, need_runs, read_jsonl  # noqa: E402
from verifier import psg  # noqa: E402

LABELS_MINI = os.path.join(ROOT, "results", "labels_mini")
# without the prepared datasets: the labels of the saved held-out images only (enough for the parts without images)
if not os.path.isfile(psg.PSG):
    psg.PSG = os.path.join(LABELS_MINI, "psg_mini.json")
if not os.path.isfile(psg.ADE):
    psg.ADE = os.path.join(LABELS_MINI, "ade_mini.json")
FIGS = GEN = os.path.join(HERE, "out")  # figures and the generated table; set by --out
RUN_DIRS = {}  # run name -> folder, filled in main()
IMAGE_PARTS = ("evolution", "random_answers")
PREPARE = {"psg": "python scripts/prepare_psg.py", "ade": "python scripts/prepare_ade.py --download"}
STEP = 60
SEEDS = (0, 1, 2)
# the runs behind the rows of the main tables (3B, human labels)
RUNSETS = {
    "PSG": dict(ds="psg", cheap="psg_weakxb", sub="psg_grpsub10xb", ipw="psg_grpipw10xb", care="psg_grptabh10kl",
                full="psg_strongxb", lab="psg_labonly10xb"),
    "ADE20K": dict(ds="ade", cheap="ade_weak", sub="ade_grpsub10", ipw="ade_grpipw10xb", care="ade_grptabh10kl",
                   full="ade_strong", lab="ade_labonly10xb"),
}
NAMES = dict(cheap="Cheap only", sub="Substitution", ipw="IPW", care="CARE", full="Full verification",
             lab="Strong score, audited only")
# validated categorical order (gray marks the cheap-only reference, as in Figures 1 and 3 of the main paper);
# every series also has its own marker and line style, so identity never rests on color alone
COL = dict(cheap="#8a8a8a", sub="#D4892A", ipw="#3E9A6E", care="#2F64B0", full="#222222", lab="#B5487A")
MARK = dict(cheap="s", sub="^", ipw="D", care="o", full=None, lab="v")
LS = dict(cheap="-", sub="-", ipw="-", care="-", full=(0, (3, 2)), lab="-")
EXCLUDE = {"val2017/000000300341.jpg"}  # the image of Figure 1; Figure 3 images added below at run time
INK, GRID = "#222222", "#E8E8E8"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
                     "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
OUT = {}


def rd(run, name):
    """Rows of file `name` (or name.gz) in the folder of `run`."""
    path = os.path.join(RUN_DIRS[run], name)
    if not has_jsonl(path):
        missing(f"{name} of run {run}", f"python scripts/launch.py name {run}")
    return read_jsonl(path)


def evals(run):
    return {e["step"]: e for e in rd(run, "eval.jsonl")}


def samples(run, step):
    return {r["image"]: r["text"] for r in rd(run, f"eval_samples_{step:04d}.jsonl")}


def open_image(path, ds):
    if not os.path.isfile(path):
        missing(f"{path} (dataset images are not part of the repository)", PREPARE[ds])
    return Image.open(path).convert("RGB")


def images_missing():
    """None if the image folders of both datasets exist, else (folder, prepare command) of the first missing one."""
    for ds, folder in (("psg", os.path.join(psg.COCO, "val2017")), ("ade", psg.ADE_IMG)):
        if not os.path.isdir(folder):
            return folder, PREPARE[ds]
    return None


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.45)
    ax.tick_params(length=2, width=0.5, pad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- 1. held-out metrics over training
def dynamics():
    keys = [("rc", "Cheap score"), ("rs", "Strong score"), ("obj_recall", "Recall")]
    steps = [0, 20, 40, 60]
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 3.3), layout="constrained")
    res = {}
    for i, (dname, rs) in enumerate(RUNSETS.items()):
        res[dname] = {}
        for m in ("cheap", "lab", "sub", "ipw", "care", "full"):
            E = [evals(f"{rs[m]}_s{s}") for s in SEEDS]
            res[dname][m] = {}
            for j, (k, lab) in enumerate(keys):
                Y = np.array([[e[t][k] for t in steps] for e in E])
                mu, sd = Y.mean(0), Y.std(0, ddof=1)
                res[dname][m][k] = dict(mean=mu.round(4).tolist(), std=sd.round(4).tolist())
                ax = axs[i, j]
                ax.plot(steps, mu, color=COL[m], ls=LS[m], lw=1.6 if m == "care" else 1.1, marker=MARK[m], ms=3.2,
                        label=NAMES[m], zorder=4 if m == "care" else 3)
                ax.fill_between(steps, mu - sd, mu + sd, color=COL[m], alpha=0.12, lw=0)
        for j, (k, lab) in enumerate(keys):
            ax = axs[i, j]
            style(ax)
            ax.set_xticks(steps)
            ax.set_title(f"{dname}: {lab.lower()}", loc="left", pad=3)
            if i == 1:
                ax.set_xlabel("Training step")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=6, frameon=False, fontsize=6.6, handlelength=2.0,
               columnspacing=1.2)
    fig.savefig(os.path.join(FIGS, "supp_dynamics.pdf"))
    fig.savefig(os.path.join(FIGS, "supp_dynamics.png"), dpi=200)
    plt.close(fig)
    OUT["dynamics"] = dict(steps=steps, values=res)


# ---------------------------------------------------------------- 2. error types of the final answers
def error_types():
    rows = {}
    for dname, rs in RUNSETS.items():
        psg.use(rs["ds"])
        items = {e["file_name"]: e for e, _ in psg.test_items(300)}
        rows[dname] = {}
        for m in ("untrained", "cheap", "sub", "ipw", "care", "full"):
            run, step = (rs["cheap"], 0) if m == "untrained" else (rs[m], STEP)
            per_seed = []
            for s in SEEDS:
                acc = collections.Counter()
                for img, text in samples(f"{run}_s{s}", step).items():
                    e = items[img]
                    pred = psg.parse_answer(text)
                    an = psg.annotation_score(pred, e)
                    gt = collections.Counter(o["category"] for o in psg.gt_objects(e))
                    pc = an.get("pred_counts", {})
                    acc["answers"] += 1
                    acc["gt_cats"] += len(gt)
                    acc["omitted"] += sum(1 for c in gt if pc.get(c, 0) == 0)
                    acc["listed_ok"] += sum(1 for c in gt if pc.get(c, 0) > 0)
                    acc["miscount"] += sum(1 for c, n in gt.items() if pc.get(c, 0) > 0 and pc[c] != n)
                    acc["undercount"] += sum(1 for c, n in gt.items() if 0 < pc.get(c, 0) < n)
                    acc["halluc_cats"] += sum(1 for c in pc if c not in gt)
                    acc["objects"] += an.get("n_pred", 0)
                    acc["strong"] += an["frac"]
                    acc["recall"] += an["recall"]
                per_seed.append(dict(
                    omitted=100 * acc["omitted"] / acc["gt_cats"],
                    miscount=100 * acc["miscount"] / max(1, acc["listed_ok"]),
                    undercount=100 * acc["undercount"] / max(1, acc["listed_ok"]),
                    halluc=acc["halluc_cats"] / acc["answers"], objects=acc["objects"] / acc["answers"],
                    strong=acc["strong"] / acc["answers"], recall=acc["recall"] / acc["answers"], n=acc["answers"]))
            rows[dname][m] = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]}
        psg.use("psg")
    OUT["errors"] = rows
    names = dict(NAMES, untrained="Untrained")
    L = ["% generated by figures/make_supp_figs.py",
         "\\begin{table*}[t]", "\\centering",
         "\\caption{\\textbf{What goes wrong in the final answers.} 3B policies, step 60, the 40 held-out images whose "
         "answers are saved at every evaluation, mean over three seeds. Omitted: share of labelled categories the answer "
         "does not list; miscounted: share of listed labelled categories whose count is wrong; extra: listed categories "
         "that are not in the image, per answer; objects: objects listed per answer.}",
         "\\label{tab:supp-errors}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}lcccc@{\\hspace{14pt}}cccc@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{PSG} & \\multicolumn{4}{c}{ADE20K} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "Reward & Omitted (\\%) & Miscounted (\\%) & Extra & Objects & Omitted (\\%) & Miscounted (\\%) & Extra & Objects \\\\",
         "\\midrule"]
    for m in ("untrained", "cheap", "sub", "ipw", "care", "full"):
        cells = []
        for d in RUNSETS:
            r = rows[d][m]
            cells += [f"{r['omitted']:.1f}", f"{r['miscount']:.1f}", f"{r['halluc']:.2f}", f"{r['objects']:.1f}"]
        lab = "\\textbf{CARE}" if m == "care" else names[m]
        if m == "full":
            L.append("\\midrule")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(GEN, "tab_supp_errors.tex"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- 3 and 4. answers drawn on images
def count_str(cats):
    return ", ".join(f"{n} {c}" for c, n in collections.Counter(cats).most_common())


def short(s, n):
    return s if len(s) <= n else s[:n - 1].rsplit(", ", 1)[0] + ", ..."


def panel(ax, img, pred, col, title, an, width):
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    ax.imshow(img, interpolation="lanczos")
    for o in pred or []:
        if o["box"]:
            x1, y1, x2, y2 = o["box"]
            r = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=0.9)
            r.set_path_effects(halo)
            ax.add_patch(r)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, img.width); ax.set_ylim(img.height, 0)
    for s in ax.spines.values():
        s.set_edgecolor(col); s.set_linewidth(1.1)
    ax.set_title(title, fontsize=6.4, color=INK, fontweight="bold", pad=1.5)
    lists = "answer cannot be parsed" if pred is None else (count_str([o["category"] for o in pred if o["category"]]) or "nothing")
    ax.set_xlabel(f"{short(lists, width)}\nrecall {an['recall']:.2f}, strong {an['frac']:.2f}", fontsize=5.6,
                  labelpad=1.5, linespacing=1.1)


def random_picks(rs, n_per=2):
    """The held-out images of the random figure: drawn with random.Random(0) from the saved images."""
    order = ("cheap", "sub", "ipw", "care")
    pool = sorted(set.intersection(*[set(samples(f"{rs[m]}_s0", STEP)) for m in order]) - EXCLUDE)
    return random.Random(0).sample(pool, n_per)


def evolution():
    """Per dataset, a typical held-out image on which CARE at step 60 has both the highest strong score and the highest
    recall of the three answers (untrained, cheap-only at step 60, CARE at step 60), the cheap-only answer scores at
    least as high as the untrained one (the order of the averages), and the untrained answer parses (so it can be shown). The untrained answer is the step-0 answer of the cheap-only run; it
    is shown in both rows (the CARE run's own step-0 evaluation of the same untrained policy can differ slightly,
    because evaluation generates in batches). Seeds are tried in order 0, 1, 2 and
    the first seed with such images is used; among them, the image with the largest recall gain of CARE over cheap only
    (ties broken by closeness to the averages). The figure is chosen to illustrate the gain; the random figure shows
    typical answers. Images of Figure 1 and of
    the random figure excluded. Shown: two rows per image, the cheap-only run and the CARE run of that seed, each at
    steps 0 (the untrained policy), 20, 40 and 60."""
    fig = plt.figure(figsize=(6.9, 7.4), layout="constrained")
    subs = fig.subfigures(2, 1, hspace=0.02)
    OUT["evolution"] = {}
    for sf, (dname, rs) in zip(subs, RUNSETS.items()):
        psg.use(rs["ds"])
        items = {e["file_name"]: (e, p) for e, p in psg.test_items(300)}
        rnd = set(random_picks(rs))  # images of the random figure are not repeated here
        pick = None
        for seed in SEEDS:
            S = {t: samples(f"{rs['cheap']}_s{seed}", t) for t in (0, 20, 40, 60)}
            CS = {t: samples(f"{rs['care']}_s{seed}", t) for t in (0, 20, 40, 60)}
            sc = {}
            for img in set(S[0]) & set(S[60]) & set(CS[60]) & set(CS[0]):
                e = items[img][0]
                sc[img] = [psg.annotation_score(psg.parse_answer(t[img]), e) for t in (S[0], S[60], CS[60])]
            vec = lambda v: np.array([v[k][m] for m in ("frac", "recall") for k in range(3)])
            mean = np.mean([vec(v) for v in sc.values()], axis=0)
            cand = []
            for img, (u, ch, ca) in sc.items():
                if img in EXCLUDE or img in rnd or not (u["frac"] <= ch["frac"] < ca["frac"]
                                                        and ca["recall"] > max(u["recall"], ch["recall"])):
                    continue
                if psg.parse_answer(S[0][img]) is None:
                    continue
                # chosen to illustrate the gain: largest recall gain of CARE over cheap only (ties: closest to the averages)
                cand.append((-(ca["recall"] - ch["recall"]), float(((vec((u, ch, ca)) - mean) ** 2).sum()), img))
            if cand:
                pick = (seed, min(cand)[2], S, CS, len(cand), len(sc), sc)
                break
        seed, img, S, CS, ncand, nimg, sc = pick
        OUT.setdefault("evolution_rule", {})[dname] = dict(seed=seed, candidates=ncand, of=nimg)
        print(dname, "seed", seed, img, "candidates", ncand, "of", nimg, [(round(v["frac"], 2), round(v["recall"], 2)) for v in sc[img]])
        e, path = items[img]
        im = open_image(path, rs["ds"])
        axs = sf.subplots(2, 4).ravel()
        rec = {}
        # step 0 is the untrained policy: the same answer (the cheap-only run's step-0 evaluation) in both rows
        rows = [(m, t, (S if m == "cheap" or t == 0 else CS)[t][img]) for m in ("cheap", "care") for t in (0, 20, 40, 60)]
        for ax, (m, t, text) in zip(axs, rows):
            lab, col = f"{NAMES[m]}, step {t}" + (" (untrained)" if t == 0 else ""), COL[m]
            pred = psg.parse_answer(text)
            an = psg.annotation_score(pred, e)
            panel(ax, im, pred, col, lab, an, 30)
            rec[lab] = dict(lists=count_str([o["category"] for o in pred or [] if o["category"]]),
                            recall=an["recall"], strong=an["frac"])
        gt = count_str([o["category"] for o in psg.gt_objects(e)])
        sf.supxlabel(f"$\\bf{{{dname}}}$ (seed {seed}), human labels: {short(gt, 110)}", fontsize=6.4, color="#444444")
        OUT["evolution"][dname] = dict(image=img, seed=seed, labels=gt, panels=rec)
        psg.use("psg")
    fig.savefig(os.path.join(FIGS, "supp_evolution.pdf"))
    fig.savefig(os.path.join(FIGS, "supp_evolution.png"), dpi=200)
    plt.close(fig)


def random_answers(n_per=2):
    """n_per held-out images per dataset drawn with random.Random(0) from the saved images (Figure 1 image
    excluded); seed 0 run of each reward at step 60."""
    order = ("cheap", "sub", "ipw", "care")
    fig = plt.figure(figsize=(6.9, 7.6), layout="constrained")
    subs = fig.subfigures(len(RUNSETS) * n_per, 1, hspace=0.015)
    OUT["random"] = {}
    k = 0
    for dname, rs in RUNSETS.items():
        psg.use(rs["ds"])
        items = {e["file_name"]: (e, p) for e, p in psg.test_items(300)}
        A = {m: samples(f"{rs[m]}_s0", STEP) for m in order}
        picks = random_picks(rs, n_per)
        OUT["random"][dname] = {}
        for img in picks:
            e, path = items[img]
            im = open_image(path, rs["ds"])
            axs = subs[k].subplots(1, 4)
            k += 1
            rec = {}
            for ax, m in zip(axs, order):
                pred = psg.parse_answer(A[m][img])
                an = psg.annotation_score(pred, e)
                panel(ax, im, pred, COL[m], NAMES[m], an, 42)
                rec[m] = dict(lists=count_str([o["category"] for o in pred or [] if o["category"]]),
                              recall=an["recall"], strong=an["frac"])
            gt = count_str([o["category"] for o in psg.gt_objects(e)])
            subs[k - 1].supxlabel(f"$\\bf{{{dname}}}$, human labels: {short(gt, 120)}", fontsize=6.4, color="#444444")
            OUT["random"][dname][img] = dict(labels=gt, panels=rec)
        psg.use("psg")
    fig.savefig(os.path.join(FIGS, "supp_random.pdf"))
    fig.savefig(os.path.join(FIGS, "supp_random.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 5. the calibration table against the true mean
def calibration(windows=((21, 30), (51, 60))):
    """Training answers of the three CARE seeds (strong score logged for analysis only). Per cheap score v (answers
    with a known score excluded): the mean strong score m(v), the mean table estimate g(v) the run used, and v."""
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 1.95), layout="constrained", sharey=True)
    OUT["calibration"] = {}
    a = 0
    for dname, rs in RUNSETS.items():
        rows = []
        for s in SEEDS:
            for x in rd(f"{rs['care']}_s{s}", "answers.jsonl"):
                if x["step"] <= STEP and not x.get("exact") and x.get("g") is not None:
                    rows.append((x["step"], round(x["rc"], 2), x["rs"], x["g"]))
        OUT["calibration"][dname] = {}
        for lo, hi in windows:
            by = collections.defaultdict(list)
            for t, v, s_, g in rows:
                if lo <= t <= hi:
                    by[v].append((s_, g))
            vs = sorted(v for v in by if len(by[v]) >= 20)
            n = np.array([len(by[v]) for v in vs])
            m = np.array([np.mean([z[0] for z in by[v]]) for v in vs])
            g = np.array([np.mean([z[1] for z in by[v]]) for v in vs])
            ax = axs[a]; a += 1
            ax.plot([0, 1], [0, 1], color=COL["cheap"], ls=(0, (3, 2)), lw=0.9, label="Cheap score (IPW's estimate)")
            ax.plot(vs, g, color=COL["care"], lw=1.4, marker="o", ms=2.8, label="Table estimate $T_t(v)$")
            ax.scatter(vs, m, s=6 + 40 * n / n.max(), facecolor="white", edgecolor=INK, lw=0.8, zorder=5,
                       label="Mean strong score $m_t(v)$")
            ax.set_title(f"{dname}, steps {lo}-{hi}", loc="left", pad=3)
            ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            ax.set_xlabel("Cheap score $v$")
            style(ax)
            w = n / n.sum()
            OUT["calibration"][dname][f"{lo}-{hi}"] = dict(
                v=[float(x) for x in vs], n=n.tolist(), m=m.round(4).tolist(), g=g.round(4).tolist(),
                cheap_err=float((w * np.abs(m - np.array(vs))).sum()), table_err=float((w * np.abs(m - g)).sum()))
    axs[0].set_ylabel("Strong score")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=6.8)
    fig.savefig(os.path.join(FIGS, "supp_calib.pdf"))
    fig.savefig(os.path.join(FIGS, "supp_calib.png"), dpi=200)
    plt.close(fig)


PARTS = ("dynamics", "error_types", "calibration", "evolution", "random_answers")


def runs_for(parts):
    """Names of the runs the chosen parts read."""
    names = []
    for rs in RUNSETS.values():
        for part, methods, seeds in (("dynamics", ("cheap", "lab", "sub", "ipw", "care", "full"), SEEDS),
                                     ("error_types", ("cheap", "sub", "ipw", "care", "full"), SEEDS),
                                     ("calibration", ("care",), SEEDS),
                                     ("evolution", ("cheap", "care"), SEEDS),
                                     ("evolution", ("sub", "ipw"), (0,)),
                                     ("random_answers", ("cheap", "sub", "ipw", "care"), (0,))):
            if part in parts:
                names += [f"{rs[m]}_s{s}" for m in methods for s in seeds]
    return list(dict.fromkeys(names))


def main():
    global FIGS, GEN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", metavar="PART", help="any of: " + " ".join(PARTS) + " (default: all)")
    ap.add_argument("--out", default=FIGS, help="output folder (default: figures/out)")
    a = ap.parse_args()
    if set(a.parts) - set(PARTS):
        ap.error(f"unknown part: {', '.join(sorted(set(a.parts) - set(PARTS)))}")
    parts = list(a.parts or PARTS)
    no_images = images_missing() if any(p in IMAGE_PARTS for p in parts) else None
    if no_images:
        folder, prepare = no_images
        skipped = [p for p in parts if p in IMAGE_PARTS]
        if len(skipped) == len(parts):  # nothing else to make: one line, exit code 2
            missing(f"{folder} (dataset images, needed by {' and '.join(skipped)}, are not part of the repository)", prepare)
        print(f"skipped {' and '.join(skipped)}: missing {folder} "
              f"(dataset images are not part of the repository) | to create: {prepare}", file=sys.stderr, flush=True)
        parts = [p for p in parts if p not in IMAGE_PARTS]
    names = runs_for(parts)
    RUN_DIRS.update(zip(names, need_runs(names)))
    FIGS = GEN = a.out
    os.makedirs(a.out, exist_ok=True)
    for p in parts:
        globals()[p]()
        print("done", p, flush=True)
    # every number behind the parts made now; parts made earlier in the same folder are kept
    path = os.path.join(a.out, "supp_qual.json")
    done = json.load(open(path)) if os.path.isfile(path) else {}
    done.update(OUT)
    json.dump(done, open(path, "w"), indent=1)
    for d, w in OUT.get("calibration", {}).items():
        for k, r in w.items():
            print(d, k, "cheap err %.3f table err %.3f" % (r["cheap_err"], r["table_err"]))
    for d, r in OUT.get("evolution", {}).items():
        print(d, r["image"], r["labels"], {k: (v["lists"], round(v["recall"], 2), round(v["strong"], 2)) for k, v in r["panels"].items()})
    print("wrote", a.out)
    if no_images and any(p in IMAGE_PARTS for p in a.parts):
        sys.exit(2)


if __name__ == "__main__":
    main()

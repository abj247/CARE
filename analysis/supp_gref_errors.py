"""gRefCOCO columns of Supp. Table S3: errors of the final answers, 3B, step 60, the 40 held-out photos whose
answers are saved (runs/NAME/eval_samples_0060.jsonl; untrained = step 0 of the CARE run).

Omitted: share of labelled target boxes not matched (IoU 0.5); miscounted: share of answered expressions with targets
whose number of boxes differs from the labels; extra: boxes per answer that match no labelled box; objects: boxes per answer.
The paper prints the omitted share and the objects per answer.

    python analysis/supp_gref_errors.py

Needs the gRefCOCO data (scripts/prepare_grefcoco.py) and your own gRefCOCO runs; their logs are not part of this
release. The paper's numbers are in results/paper_numbers.json (supp_s3, grefcoco).
Exit codes: 0 done, 2 inputs missing.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                           # noqa: E402,F401
from analysis.common import need_runs, read_jsonl, has_jsonl, missing  # noqa: E402

import numpy as np  # noqa: E402

from verifier import grefcoco as gref  # noqa: E402

ITEMS = {}  # image path relative to the image folder -> dataset entry; filled by main()


def errs(run, step):
    """`run` is the folder of a run."""
    gt_n = gt_hit = n_ans_t = n_mis = boxes = extra = 0; n = 0
    for x in read_jsonl(os.path.join(run, f"eval_samples_{step:04d}.jsonl")):
        e = ITEMS[x["image"]]; B = gref.by_id(gref.parse_answer(x["text"])); n += 1
        for ex in e["exprs"]:
            P = B.get(ex["id"]) or []
            boxes += len(P)
            if ex["no_target"]:
                extra += len(P); continue
            tp = gref.matches(P, ex["boxes"])
            gt_n += len(ex["boxes"]); gt_hit += tp; extra += len(P) - tp
            if P:
                n_ans_t += 1; n_mis += len(P) != len(ex["boxes"])
    return np.array([100 * (1 - gt_hit / gt_n), 100 * n_mis / max(1, n_ans_t), extra / n, boxes / n])


S3 = lambda tag: [(f"gc3_{tag}_s{s}", 60) for s in range(3)]
ROWS = {"Untrained": [("gtk3_kl1_s0", 0)], "Cheap only": S3("weak"), "Substitution": S3("grpsub10"),
        "IPW": S3("grpipw10"), "CARE": [(f"gtk3_kl1_s{s}", 60) for s in range(3)], "Full verification": S3("strong")}


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        return
    hint = "python scripts/launch.py paper --item table2 --dataset grefcoco --model 3b"
    names = sorted({r for rs in ROWS.values() for r, _ in rs})
    dirs = dict(zip(names, need_runs(names, hint)))
    lost = sorted({f"{r}/eval_samples_{step:04d}.jsonl" for rs in ROWS.values() for r, step in rs
                   if not has_jsonl(os.path.join(dirs[r], f"eval_samples_{step:04d}.jsonl"))})
    if lost:
        missing("saved answers " + ", ".join(lost[:6]) + (f" and {len(lost) - 6} more" if len(lost) > 6 else ""), hint)
    if not os.path.exists(gref.DATA):
        missing(gref.DATA, "python scripts/prepare_grefcoco.py")
    ITEMS.update({os.path.relpath(p, gref.IMG): e for e, p in gref.test_items(300)})
    for k, rs in ROWS.items():
        v = np.mean([errs(dirs[r], step) for r, step in rs], axis=0)
        print(f"{k:14s} omitted {v[0]:.1f} miscounted {v[1]:.1f} extra {v[2]:.2f} objects {v[3]:.1f}  ({len(rs)} seeds)")


if __name__ == "__main__":
    main()

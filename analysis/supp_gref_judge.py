"""Judge against labels on gRefCOCO (Supp. C.2 text): on the audited training answers of the CARE runs that were
trained with the 32B judge, the judge's score (rs_used) next to the label strong score (rs).

Per model size it prints the number of judged answers, failed judge calls, the mean judge score, the mean label
score, their mean difference, the mean absolute difference and the correlation.

    python analysis/supp_gref_judge.py

Reads answers.jsonl of gtk3j_kl1_s<seed> and gtk7j_kl1_s<seed> in your own runs; their logs are not part of this
release. Answers whose score is known without the judge (`exact`) are left out.
The paper's numbers (results/paper_numbers.json, block supp_judge_vs_labels) are printed below each line:
2325 answers (3B) and 2344 (7B), judge higher by 0.18 and 0.09, mean absolute difference 0.28 and 0.26,
correlation 0.33 and 0.11.
Exit codes: 0 done, 2 inputs missing.
"""
import glob, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                   # noqa: E402
from analysis.common import read_jsonl, missing, paper_numbers     # noqa: E402

import numpy as np  # noqa: E402


def files(pol):
    """answers.jsonl of the judge CARE runs of one model size ("3" or "7"), seeds 0 to 9 only (no sweep runs)."""
    return sorted(glob.glob(os.path.join(care_paths.RUNS, f"gtk{pol}j_kl1_s[0-9]", "answers.jsonl")))


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        return
    if not files("3") and not files("7"):
        missing(f"answers.jsonl of the runs gtk3j_kl1_s* and gtk7j_kl1_s* in {care_paths.RUNS}",
                "python scripts/launch.py paper --item supp --dataset grefcoco --strong judge")
    paper = paper_numbers().get("supp_judge_vs_labels", {})
    for pol in ("3", "7"):
        J, L, fail = [], [], 0
        for f in files(pol):
            for r in read_jsonl(f):
                if not r.get("audited") or r.get("exact"): continue
                j = r.get("rs_used")
                if j is None or (isinstance(j, float) and math.isnan(j)): fail += 1; continue
                J.append(j); L.append(r["rs"])
        if not J:
            print(pol + "B: no judged answers found"); continue
        J, L = np.array(J), np.array(L)
        print(pol, "B n", len(J), "fail", fail, "judge", J.mean().round(3), "labels", L.mean().round(3), "diff", (J - L).mean().round(3), "mad", np.abs(J - L).mean().round(3), "corr", np.corrcoef(J, L)[0, 1].round(3))
        ref = paper.get(f"grefcoco/{pol}b")
        if ref:
            print(f"   paper: n {ref['answers']} diff {ref['judge_minus_labels']} mad {ref['mean_abs_difference']} corr {ref['correlation']}")


if __name__ == "__main__":
    main()

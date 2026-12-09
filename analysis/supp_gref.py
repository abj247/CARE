"""gRefCOCO row of Supp. Table S2: calibration table against the cheap score on the training answers of the 3B CARE runs.

Every training answer has its label strong score logged (rs), cheap score (rc), the estimate used (g) and audit flag.
m_t(v): mean strong score of the step's answers with cheap score v (rounded to 3 decimals). Steps before the table has
20 audits (estimate = cheap score) are dropped. Noise ratio: sum over answers of the advantage variance of Eq. (adv_var)
with e = s - g (CARE) over the same with e = s - c (IPW); beta_p cancels.

    python analysis/supp_gref.py                      # the paper's runs: gtk3_kl1_s0 gtk3_kl1_s1 gtk3_kl1_s2
    python analysis/supp_gref.py RUN [RUN ...]        # other CARE runs

Needs your own gRefCOCO CARE runs (answers.jsonl); their logs are not part of this release. The paper's row is
cheap error 0.256, table error 0.114, table closer 79%, noise ratio 0.72 (results/paper_numbers.json, supp_s2).
The PSG and ADE20K rows of the table come from analysis/care_checks.py.
Exit codes: 0 done, 2 inputs missing.
"""
import os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                                    # noqa: E402,F401
from analysis.common import need_runs, read_jsonl, has_jsonl, missing  # noqa: E402

import numpy as np  # noqa: E402

PAPER_RUNS = ["gtk3_kl1_s0", "gtk3_kl1_s1", "gtk3_kl1_s2"]
HINT = "python scripts/launch.py paper --item supp --dataset grefcoco --model 3b"


def diag(run):
    """`run` is the folder of a CARE run."""
    rows = read_jsonl(os.path.join(run, "answers.jsonl"))
    by_step = defaultdict(list)
    for r in rows: by_step[r["step"]].append(r)
    n_aud, ce, te, closer, vt, vc, n = 0, [], [], [], 0.0, 0.0, 0
    for t in sorted(by_step):
        R = by_step[t]
        if n_aud >= 20:
            m = defaultdict(list)
            for r in R: m[round(r["rc"], 3)].append(r["rs"])
            m = {k: np.mean(v) for k, v in m.items()}
            for r in R:
                mt = m[round(r["rc"], 3)]
                a, b = abs(mt - r["rc"]), abs(mt - r["g"])
                ce.append(a); te.append(b); closer.append(b < a)
            groups = defaultdict(list)
            for r in R: groups[r["group"]].append(r)
            for G in groups.values():
                K = len(G)
                if K < 2: continue
                for key, acc in (("g", "t"), ("rc", "c")):
                    e = np.array([x["rs"] - x[key] for x in G])
                    d = e - (e.sum() - e) / (K - 1)
                    if acc == "t": vt += float((d ** 2).sum())
                    else: vc += float((d ** 2).sum())
        n_aud += sum(1 for r in R if r["audited"]) // 1
    return dict(cheap_err=float(np.mean(ce)), table_err=float(np.mean(te)), closer=float(np.mean(closer)),
                noise_ratio=vt / vc, n=len(ce))


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        return
    runs = sys.argv[1:] or PAPER_RUNS
    dirs = need_runs(runs, HINT if runs == PAPER_RUNS else None)
    lost = [r for r, d in zip(runs, dirs) if not has_jsonl(os.path.join(d, "answers.jsonl"))]
    if lost:
        missing(f"answers.jsonl of {', '.join(lost)} (written during training by CARE runs)", HINT)
    per = {r: diag(d) for r, d in zip(runs, dirs)}
    for r, d in per.items(): print(r, d)
    tot = sum(d["n"] for d in per.values())
    agg = {k: sum(d[k] * d["n"] for d in per.values()) / tot for k in ("cheap_err", "table_err", "closer")}
    print("pooled", agg, "noise ratio mean", np.mean([d["noise_ratio"] for d in per.values()]))
    print(f"Supp. Table S2, gRefCOCO: cheap error {agg['cheap_err']:.3f}, table error {agg['table_err']:.3f}, "
          f"table closer {100 * agg['closer']:.0f}%, noise ratio {np.mean([d['noise_ratio'] for d in per.values()]):.2f}")


if __name__ == "__main__":
    main()

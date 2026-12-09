"""KL cap audit on gRefCOCO: the uncapped per-step KL of the measurement runs, the cap each CARE run used, and how
often it bound.

    python analysis/kl_cap_check.py

Reads train.jsonl of the measurement runs gtk3_klmeasure_s0 and gtk7_klmeasure_s0 (made by
`python scripts/launch.py kappa --dataset grefcoco --model 3b`, and `--model 7b`) and train.jsonl and args.json of
every CARE run gtk{3,7}[j]_kl1_s<seed> in your own runs. Their logs are not part of this release; the rounded caps
of the paper are in results/kl_caps.json. For PSG and ADE20K the cap statistics are part 3 of analysis/care_checks.py.
Exit codes: 0 done, 2 inputs missing.
"""
import glob, json, math, os, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                             # noqa: E402
from analysis.common import run_dir, need_runs, read_jsonl    # noqa: E402

RUNS = care_paths.RUNS


def rows(r): return read_jsonl(os.path.join(run_dir(r, shipped=False), "train.jsonl"))


def med(values): return st.median(values) if values else float("nan")


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        return
    need_runs(["gtk3_klmeasure_s0", "gtk7_klmeasure_s0"],
              "python scripts/launch.py kappa --dataset grefcoco --model 3b  (and --model 7b)", shipped=False)
    for size in "37":
        m = rows(f"gtk{size}_klmeasure_s0")
        ks = [x.get("kl_step") for x in m]
        ok = [k for k in ks if isinstance(k, (int, float)) and math.isfinite(k) and k > 0]
        print(f"== {size}B measurement run: {len(m)} steps, {len(ok)} with KL; median all {med(ok):.4g}; "
              f"median steps 1-10 {med(ok[:10]):.4g}; steps 11-20 {med(ok[10:]):.4g}")
        print("   per-step KL:", " ".join(f"{k:.3f}" for k in ok))
    for r in sorted(glob.glob(os.path.join(RUNS, "gtk[37]*_kl1_s[0-9]"))):
        r = os.path.basename(r)
        if not os.path.exists(os.path.join(RUNS, r, "train.jsonl")): continue
        a = json.load(open(os.path.join(RUNS, r, "args.json"))); t = rows(r)
        chk = [x for x in t if isinstance(x.get("kl_step"), (int, float)) and math.isfinite(x["kl_step"])]
        bound = [x for x in chk if x.get("kl_tries", 0) > 0]
        hit4 = [x for x in chk if x.get("kl_tries", 0) >= a.get("kl_halvings", 4)]
        over = [x for x in chk if x["kl_step"] > a["kl_cap"] * 1.0001]
        print(f"{r:18s} steps {len(t):3d} cap {a['kl_cap']:.4g} every {a.get('kl_every',1):2d} audit_p {a['audit_p']}: "
              f"checks {len(chk)}, cap bound {len(bound)} ({100*len(bound)/max(1,len(chk)):.0f}%), "
              f"4 halvings {len(hit4)}, final KL > cap {len(over)}, "
              f"mean alpha {st.mean([x.get('kl_alpha',1) for x in chk] or [float('nan')]):.2f}, "
              f"median final KL {med([x['kl_step'] for x in chk]):.4g}")


if __name__ == "__main__":
    main()

"""Checks of the CARE method section from the training logs (no new runs). Supp. Table S2 for PSG and ADE20K.

1. Proposition 1 (sec:guarantee): per step t and cheap value v, the checker's miscalibration |m_t(v) - v| against the
   table's error |m_t(v) - T_t(v)|, where m_t(v) is the mean strong score of the step's answers with cheap score v and
   T_t(v) the guess the run used (logged g). Weighted by answers. The condition holds for an answer when the table error
   is below the miscalibration.
2. Noise (eq:adv_var): advantage noise of whole photo audits, (1-p)/p * mean over answers of the centred error
   d~_ij = d_ij - mean_{k != j} d_ik, with d = s - g for the run's guess and d = s - c for IPW, on the same answers.
   Also the per answer (uncentred) noise (1-p)/p * mean d^2.
3. KL cap: share of steps where the cap pulled back, the logged per step KL against the cap.

Supp. Table S2 (cheap error, table error, share of answers where the table is closer, noise ratio) is built from
ALL logged training steps of the three 3B CARE runs of a dataset: 60 steps on PSG, 120 on ADE20K. Run the script
without --max_step to get the paper's numbers. The script also prints the two ranges that the supplement text
quotes (share of answers where the table is closer, and the noise ratio against IPW); the gRefCOCO end of both
ranges comes from `analysis/supp_gref.py` and is printed here as a reference number.

usage: python analysis/care_checks.py [--max_step 60] [--check]
  --max_step N   use training steps 1..N only (the ADE20K runs trained 120 steps)
  --check        read only the shipped logs and compare with results/expected/care_checks.json and with the
                 paper's Supp. Table S2
Data: the runs `{psg,ade}_grptabh10kl_s{0,1,2}` (and `{psg,ade}_grpipw10xb_s*` if they have saved answers), first in
your own runs, then in the shipped logs (results/runs, CARE runs only, answers.jsonl.gz). KL caps: results/kl_caps.json.
Outputs: results/out/care_checks.md and results/out/care_checks.json (with --max_step N: care_checks_stepN.*).
Exit codes: 0 done, 1 a --check failed, 2 inputs missing.
"""
import argparse, collections, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                                             # noqa: E402,F401
from analysis.common import run_dir, need_runs, read_jsonl, has_jsonl, paper_numbers  # noqa: E402

MAX_STEP = None  # set by --max_step
OWN = True       # False with --check: read only the shipped logs
SETS = {  # dataset: {label: run prefix}
    "PSG": {"CARE": "psg_grptabh10kl", "IPW": "psg_grpipw10xb"},
    "ADE20K": {"CARE": "ade_grptabh10kl", "IPW": "ade_grpipw10xb"},
}
KLCAP = {"PSG": "psg", "ADE20K": "ade"}
SEEDS = (0, 1, 2)


def done(d):
    try:
        a = json.load(open(os.path.join(d, "args.json")))
        ev = read_jsonl(os.path.join(d, "eval.jsonl"))
        if MAX_STEP and any(e["step"] == MAX_STEP for e in ev):
            return True
        return ev and ev[-1]["step"] == a["steps"]
    except Exception:
        return False


def seeds(prefix):
    dirs = [d for d in (run_dir(f"{prefix}_s{s}", own=OWN) for s in range(10)) if d is not None]
    return [d for d in dirs if done(d) and has_jsonl(os.path.join(d, "answers.jsonl"))]


def load_answers(d):
    by = collections.defaultdict(list)
    for x in read_jsonl(os.path.join(d, "answers.jsonl")):
        if MAX_STEP and x["step"] > MAX_STEP:
            continue
        if x.get("g") is None:  # IPW logs no guess: its guess is the cheap score
            x["g"] = x["rc"]
        by[x["step"]].append(x)
    return by


def calib(d):
    """Per (step, value): n, m, guess; skips steps where the guess is still the cheap score (warm up)."""
    out = []
    for t, xs in sorted(load_answers(d).items()):
        g = collections.defaultdict(list)
        for x in xs:
            g[round(x["rc"], 4)].append(x)
        for v, ys in g.items():
            m = float(np.mean([y["rs"] for y in ys]))
            gu = float(np.mean([y["g"] for y in ys]))
            out.append(dict(t=t, v=v, n=len(ys), m=m, g=gu, miscal=abs(m - v), err=abs(m - gu)))
    return out


def noise(d):
    """Advantage noise of whole photo audits for the run's guess and for IPW's guess (the cheap score), same answers."""
    res = {"guess": [], "ipw": [], "guess_ans": [], "ipw_ans": []}
    p = None
    for t, xs in load_answers(d).items():
        grp = collections.defaultdict(list)
        for x in xs:
            grp[x["group"]].append(x)
            p = x["p"]
        for ys in grp.values():
            K = len(ys)
            if K < 2:
                continue
            for key, gk in (("guess", "g"), ("ipw", "rc")):
                dd = np.array([y["rs"] - y[gk] for y in ys])
                cen = dd - (dd.sum() - dd) / (K - 1)
                res[key] += list(cen ** 2)
                res[key + "_ans"] += list(dd ** 2)
    f = (1 - p) / p if p else float("nan")
    return {k: f * float(np.mean(v)) for k, v in res.items() if v}


def kl_stats(d, cap):
    t = read_jsonl(os.path.join(d, "train.jsonl"))
    t = [x for x in t if not MAX_STEP or x.get("step", 0) <= MAX_STEP]
    kl = [x["kl_step"] for x in t if "kl_step" in x]
    tries = [x.get("kl_tries", 0) for x in t if "kl_step" in x]
    if not kl or max(kl) == 0:  # runs without the cap do not measure KL
        return None
    return dict(steps=len(kl), capped=float(np.mean([k > 0 for k in tries])), kl_med=float(np.median(kl)),
                kl_p90=float(np.percentile(kl, 90)), cap=cap, pullbacks=float(np.mean(tries)))


def compute():
    """(R, L): the numbers per dataset and rule, and the lines of the markdown report."""
    with open(os.path.join(ROOT, "results", "kl_caps.json"), encoding="utf-8") as f:
        caps = json.load(f)
    R = {}
    L = ["# CARE checks from the training logs", "",
         "Generated by analysis/care_checks.py. Finished seeds only; answers after the table's warm up (guess differs from the",
         "cheap score) for the calibration check. Weighted by answers.", ""]
    for ds, runs in SETS.items():
        cap = float(caps[KLCAP[ds]]["3b"])
        R[ds] = {}
        for lab, pre in runs.items():
            ss = seeds(pre)
            if not ss:
                continue
            rows = [r for d in ss for r in calib(d)]
            warm = [r for r in rows if abs(r["g"] - r["v"]) > 1e-9] if lab != "IPW" else []
            n = np.array([r["n"] for r in warm], float)
            c = {}
            if len(n):
                mis = np.array([r["miscal"] for r in warm]); err = np.array([r["err"] for r in warm])
                c = dict(miscal=float((n * mis).sum() / n.sum()), table_err=float((n * err).sum() / n.sum()),
                         holds=float(n[err < mis].sum() / n.sum()), answers=int(n.sum()))
                # table error early vs late (drift shows as error that stays high while audits accumulate)
                tt = np.array([r["t"] for r in warm]); T = tt.max()
                for nm, sel in (("err_first_third", tt <= T / 3), ("err_last_third", tt > 2 * T / 3)):
                    c[nm] = float((n[sel] * err[sel]).sum() / n[sel].sum()) if sel.any() else None
            nz = [noise(d) for d in ss]
            nzm = {k: float(np.mean([z[k] for z in nz if k in z])) for k in nz[0]} if nz else {}
            kls = [k for k in (kl_stats(d, cap) for d in ss) if k]
            klm = {k: float(np.mean([z[k] for z in kls])) for k in kls[0]} if kls else {}
            R[ds][lab] = dict(seeds=len(ss), calib=c, noise=nzm, kl=klm)

    L += ["## 1. Proposition 1: checker miscalibration against the table's error", "",
          "| dataset | rule | seeds | miscalibration mean abs(m - v) | table error mean abs(m - T) | answers where table error < miscalibration | table error, first third of training | last third |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in R:
        for lab, r in R[ds].items():
            c = r["calib"]
            if c:
                L.append(f"| {ds} | {lab} | {r['seeds']} | {c['miscal']:.3f} | {c['table_err']:.3f} | {100 * c['holds']:.0f}% | "
                         f"{c['err_first_third']:.3f} | {c['err_last_third']:.3f} |")
    L += ["", "## 2. Advantage noise of whole photo audits (eq:adv_var), the run's guess against IPW on the same answers", "",
          "| dataset | answers from | seeds | noise, guess | noise, IPW | ratio | per answer noise, guess | per answer, IPW | ratio |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ds in R:
        for lab, r in R[ds].items():
            z = r["noise"]
            if z and lab != "IPW":
                L.append(f"| {ds} | {lab} | {r['seeds']} | {z['guess']:.4f} | {z['ipw']:.4f} | {z['guess'] / z['ipw']:.2f} | "
                         f"{z['guess_ans']:.4f} | {z['ipw_ans']:.4f} | {z['guess_ans'] / z['ipw_ans']:.2f} |")
    L += ["", "## 3. KL cap", "",
          "| dataset | rule | seeds | cap | median per step KL (after the cap) | 90th percentile | steps pulled back | mean halvings |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in R:
        for lab, r in R[ds].items():
            k = r["kl"]
            if k:
                L.append(f"| {ds} | {lab} | {r['seeds']} | {k['cap']:.4f} | {k['kl_med']:.4f} | {k['kl_p90']:.4f} | "
                         f"{100 * k['capped']:.0f}% | {k['pullbacks']:.2f} |")
    return R, L


def table_s2(R):
    """Rows of Supp. Table S2 from the CARE entries: {dataset key: {metric: text as printed in the paper}}."""
    out = {}
    for ds, key in KLCAP.items():
        r = R.get(ds, {}).get("CARE")
        if not r or not r["calib"] or not r["noise"]:
            continue
        c, z = r["calib"], r["noise"]
        out[key] = {"cheap_error": f"{c['miscal']:.3f}", "table_error": f"{c['table_err']:.3f}",
                    "closer": f"{100 * c['holds']:.0f}", "noise_ratio": f"{z['guess'] / z['ipw']:.2f}"}
    return out


def s2_lines(s2, paper):
    """Supp. Table S2 as markdown, with the gRefCOCO row and the two ranges quoted in the supplement text."""
    name = {"psg": "PSG", "ade": "ADE20K", "grefcoco": "gRefCOCO"}
    L = ["", "## Supp. Table S2: calibration table against the cheap score (3B CARE runs, all logged steps)", "",
         "| dataset | cheap error | table error | table closer | noise ratio, CARE / IPW | source |", "|---|---|---|---|---|---|"]
    closer, ratio = [], []
    for key in ("psg", "ade", "grefcoco"):
        if key in s2:
            v, src = s2[key], "rebuilt from the logs"
        else:
            p = {m: paper.get(f"{key}/{m}", {}).get("mean") for m in ("cheap_error", "table_error", "closer", "noise_ratio")}
            if None in p.values():
                continue
            v = {"cheap_error": f"{p['cheap_error']:.3f}", "table_error": f"{p['table_error']:.3f}",
                 "closer": f"{p['closer']:.0f}", "noise_ratio": f"{p['noise_ratio']:.2f}"}
            src = "paper's number, not recomputed" + (" (rebuild: python analysis/supp_gref.py)" if key == "grefcoco" else "")
        closer.append(float(v["closer"])); ratio.append(float(v["noise_ratio"]))
        L.append(f"| {name[key]} | {v['cheap_error']} | {v['table_error']} | {v['closer']}% | {v['noise_ratio']} | {src} |")
    if closer:
        L += ["", f"Quoted in the supplement text: the table is closer for {min(closer):.0f} to {max(closer):.0f}% of the answers; "
                  f"the advantage variance of CARE is {min(ratio):.2f} to {max(ratio):.2f} times that of IPW."]
    return L


def check(R, s2, paper):
    """Compare with the expected output and with the paper. Returns (lines, number of failures)."""
    L, bad = [], 0
    path = os.path.join(ROOT, "results", "expected", f"care_checks{'_step%d' % MAX_STEP if MAX_STEP else ''}.json")
    if MAX_STEP:
        return ["FAIL       --check compares the run over all logged steps; drop --max_step"], 1
    if not os.path.exists(path):
        return [f"FAIL       {os.path.relpath(path, ROOT)} is missing"], 1
    exp = json.load(open(path))
    for ds in exp:
        for lab in exp[ds]:
            worst, n = 0.0, 0
            for part in ("calib", "noise", "kl"):
                for k, v in exp[ds][lab][part].items():
                    got = R.get(ds, {}).get(lab, {}).get(part, {}).get(k)
                    worst = max(worst, float("inf") if got is None else abs(got - v))
                    n += 1
            ok = worst <= 1e-9 and R.get(ds, {}).get(lab, {}).get("seeds") == exp[ds][lab]["seeds"]
            L.append(f"{'ok        ' if ok else 'FAIL      '} {ds} {lab}: {n} values against results/expected/care_checks.json, "
                     f"largest difference {worst:.1e}")
            bad += not ok
    fmt = {"cheap_error": "{:.3f}", "table_error": "{:.3f}", "closer": "{:.0f}", "noise_ratio": "{:.2f}"}
    for cid, p in paper.items():
        key, metric = cid.split("/")
        if p.get("provenance") != "recomputed":
            L.append(f"reference  supp_s2 {cid:<22} {fmt[metric].format(p['mean'])}  paper's number, not recomputed | "
                     f"rebuild from your runs: python analysis/supp_gref.py")
            continue
        got, want = s2.get(key, {}).get(metric), fmt[metric].format(p["mean"])
        L.append(f"{'ok        ' if got == want else 'FAIL      '} supp_s2 {cid:<22} {got}  paper {want}")
        bad += got != want
    return L, bad


def main():
    global MAX_STEP, OWN
    ap = argparse.ArgumentParser(description="Calibration, noise and KL cap checks of CARE from the training logs "
                                             "(Supp. Table S2, PSG and ADE20K).",
                                 epilog="Exit codes: 0 done, 1 a --check failed, 2 inputs missing.")
    ap.add_argument("--max_step", type=int, default=None,
                    help="use training steps 1..N only (default: all logged steps, as in Supp. Table S2)")
    ap.add_argument("--check", action="store_true",
                    help="read only the shipped logs and compare with results/expected/care_checks.json and with "
                         "the paper's Supp. Table S2")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "out"), help="output folder")
    a = ap.parse_args()
    MAX_STEP, OWN = a.max_step, not a.check
    need_runs([f"{pre}_s{s}" for runs in SETS.values() for pre in [runs["CARE"]] for s in SEEDS],
              "python scripts/launch.py paper --item table2 --model 3b  (the CARE runs of PSG and ADE20K)", own=OWN)
    R, L = compute()
    paper = paper_numbers()["tables"].get("supp_s2", {}).get("cells", {})
    s2 = table_s2(R)
    L += s2_lines(s2, paper)
    os.makedirs(a.out, exist_ok=True)
    tag = "_step%d" % MAX_STEP if MAX_STEP else ""
    with open(os.path.join(a.out, f"care_checks{tag}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.out, f"care_checks{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))
    print("\nwrote " + os.path.join(a.out, f"care_checks{tag}.md") + ", " + os.path.join(a.out, f"care_checks{tag}.json"))
    if a.check:
        lines, bad = check(R, s2, paper)
        print("\nCheck against results/expected/care_checks.json and Supp. Table S2 of the paper:")
        print("\n".join(lines))
        print("CHECK FAILED" if bad else "CHECK PASSED")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

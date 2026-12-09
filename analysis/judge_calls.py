"""Judge calls per training step: CARE against the judge on every answer (PSG, 3B, 32B judge).

    python analysis/judge_calls.py            # prints both call counts and the saving
    python analysis/judge_calls.py --check    # also compares the saving with the paper (89.7%)

CARE calls = mean over the CARE runs of the mean `n_judge_calls` per training step (train.jsonl).
Full calls = the same for the run that sends every answer to the judge. If that run does not log
`n_judge_calls` (the shipped one was made before the trainer counted calls), the count is
mean `audited` x `prompts_per_step` x `group` from its args.json. `audited` is below 1 there because an
answer whose score is known without the judge (it cannot be parsed, or it has no box) needs no call.
Saving = 1 - CARE calls / Full calls.

Expected on the shipped logs: 12.93 calls, 125.07 calls, 89.7%.
Exit codes: 0 done, 1 the check failed, 2 inputs missing.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths                                                 # noqa: E402,F401
from analysis.common import need_runs, read_jsonl, paper_numbers  # noqa: E402


def calls_per_step(run):
    """(mean judge calls per training step, how it was obtained)."""
    rows = read_jsonl(os.path.join(run, "train.jsonl"))
    counted = [r["n_judge_calls"] for r in rows if r.get("n_judge_calls") is not None]
    if counted and len(counted) == len(rows):
        return sum(counted) / len(counted), "n_judge_calls"
    with open(os.path.join(run, "args.json"), encoding="utf-8") as f:
        a = json.load(f)
    answers = a["prompts_per_step"] * a["group"]
    return sum(r["audited"] for r in rows) / len(rows) * answers, f"audited x {answers} answers per step"


def main():
    ap = argparse.ArgumentParser(description="Judge calls per training step, CARE against the judge on every answer.",
                                 epilog="Exit codes: 0 done, 1 the check failed, 2 inputs missing.")
    default_care = ["psg_jgrptabh10kl_s0", "psg_jgrptabh10kl_s1", "psg_jgrptabh10kl_s2"]
    ap.add_argument("--care", nargs="+", default=default_care, help="CARE runs trained with the judge")
    ap.add_argument("--full", default="psg_jstrong_s0", help="run with the judge on every answer")
    ap.add_argument("--check", action="store_true",
                    help="read only the shipped logs and compare the saving with the paper")
    a = ap.parse_args()
    own = not a.check
    hint = "python scripts/launch.py paper --item table3 --dataset psg --model 3b" if a.care == default_care else None
    care_dirs = need_runs(a.care, hint, own=own)
    full_dir = need_runs([a.full], f"python scripts/launch.py name {a.full}", own=own)[0]
    per_run = [calls_per_step(d) for d in care_dirs]
    care = sum(c for c, _ in per_run) / len(per_run)
    full, how = calls_per_step(full_dir)
    saving = 100 * (1 - care / full)
    for name, (c, h) in zip(a.care, per_run):
        print(f"  {name:<24} {c:7.2f} judge calls per step ({h})")
    print(f"  {a.full:<24} {full:7.2f} judge calls per step ({how})")
    print(f"CARE: {care:.2f} judge calls per step (mean of {len(per_run)} runs)")
    print(f"Judge on every answer: {full:.2f} judge calls per step")
    print(f"Judge calls saved by CARE: {saving:.1f}%")
    if a.check:
        want = paper_numbers().get("judge_calls", {}).get("saving_percent", 89.7)
        ok = f"{saving:.1f}" == f"{want:.1f}"
        print(f"{'ok        ' if ok else 'FAIL      '} judge-call saving {saving:.1f}%  paper {want:.1f}%")
        print("CHECK PASSED" if ok else "CHECK FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

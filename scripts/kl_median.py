"""Print the median KL of the policy update per step (kl_step) of a run's train.jsonl. This is the KL cap kappa.

The cap is measured, not tuned: a short run with the CARE reward and --kl_cap -1 logs the KL of every update
without capping it, and kappa is the median, so the cap binds on about half of the steps.

  object listing (PSG, ADE20K): a 10 step run, median over steps >= 2
      python scripts/kl_median.py runs/klmeas_psg/train.jsonl --min_step 2
  phrase grounding (gRefCOCO): a 20 step run, median over all steps
      python scripts/kl_median.py runs/gtk3_klmeasure_s0/train.jsonl

`python scripts/launch.py kappa --dataset D --model M` runs the measurement and calls this for you.
Only positive finite values count. At least 5 of them are needed.
"""
import argparse
import json
import math
import statistics
import sys


def kl_median(path, min_step=0):
    """Median of kl_step over the rows of train.jsonl with step >= min_step. Raises ValueError below 5 values."""
    ks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            v = row.get("kl_step")
            if row.get("step", 0) >= min_step and isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                ks.append(v)
    if len(ks) < 5:
        raise ValueError(f"only {len(ks)} steps with kl_step in {path}")
    return statistics.median(ks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_jsonl", help="train.jsonl of a measurement run (trained with --kl_cap -1)")
    ap.add_argument("--min_step", type=int, default=0, help="use steps >= this (object listing: 2)")
    a = ap.parse_args()
    try:
        print(f"{kl_median(a.train_jsonl, a.min_step):.6g}")
    except (OSError, ValueError) as e:
        print(f"missing: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

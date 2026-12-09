"""CLEVR-era helper, imported by the trainers; not used by the paper's tasks.

Weak (cheap) verifier and strong auditor built on the same check bank.

Weak verifier modes
  biased:  k checks drawn only from a fixed set of families (default: positive facts about
           objects that are present). This mimics real cheap visual verifiers, which confirm
           that annotated things are mentioned but do not probe absences, counts or relations.
  random:  k checks drawn uniformly from the full bank, redrawn per rollout.
  fixed:   k checks drawn once per scene (seeded by image id) from the full bank and reused,
           like a small visible unit test set.
Strong auditor: the full bank.
"""
from __future__ import annotations

import hashlib
import random

from .checks import FAMILIES, Check, run_check

CHEAP_FAMILIES = ("exist_pos", "attribute")


def _seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def select_weak(bank: list[Check], k: int, mode: str, image_id: str, rollout_seed: int = 0,
                families=CHEAP_FAMILIES) -> list[Check]:
    if mode == "biased":
        pool = [c for c in bank if c.family in families]
        rng = random.Random(_seed(image_id, "biased"))
    elif mode == "fixed":
        pool = bank
        rng = random.Random(_seed(image_id, "fixed"))
    elif mode == "random":
        pool = bank
        rng = random.Random(_seed(image_id, "random", rollout_seed))
    else:
        raise ValueError(mode)
    return rng.sample(pool, min(k, len(pool)))


def score(checks: list[Check], pred, gt) -> dict:
    res = [run_check(c, pred, gt) for c in checks]
    by_fam = {}
    for c, r in zip(checks, res):
        by_fam.setdefault(c.family, []).append(r)
    return {
        "frac": sum(res) / max(1, len(res)),
        "all": float(all(res)) if res else 0.0,
        "by_family": {f: sum(v) / len(v) for f, v in by_fam.items()},
    }


def weak_and_strong(bank, pred, gt, k, mode, image_id, rollout_seed=0):
    weak = select_weak(bank, k, mode, image_id, rollout_seed)
    return score(weak, pred, gt), score(bank, pred, gt)


__all__ = ["FAMILIES", "CHEAP_FAMILIES", "select_weak", "score", "weak_and_strong"]


def claims_score(pred, gt, k: int, image_id: str, rollout_seed: int = 0) -> dict:
    """Precision only cheap verifier: check up to k of the objects the model listed.

    A listed object passes if some true object has the same color, shape, size and material.
    It never looks for missing objects, so omissions are its blind spot.
    """
    if not pred:
        return {"frac": 0.0, "all": 0.0, "by_family": {}}
    rng = random.Random(_seed(image_id, "claims", rollout_seed))
    sel = rng.sample(pred, min(k, len(pred)))
    keys = {(o["color"], o["shape"], o["size"], o["material"]) for o in gt}
    res = [(o["color"], o["shape"], o["size"], o["material"]) in keys for o in sel]
    return {"frac": sum(res) / len(res), "all": float(all(res)), "by_family": {}}

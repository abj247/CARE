"""CLEVR-era helper, imported by the trainers; not used by the paper's tasks.

Scene graph check bank for CLEVR.

A check is a small query program q. It is evaluated on the ground truth scene and on the
scene the VLM predicts. The check passes when q(pred) == q(gt). This mirrors a unit test that
compares a program's output to a reference output.

Scenes are lists of dicts with keys color, shape, size, material, x, y (x grows to the right,
y grows toward the camera, i.e. larger y is in front).
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
SIZES = ["small", "large"]
MATERIALS = ["rubber", "metal"]
ATTRS = {"color": COLORS, "shape": SHAPES, "size": SIZES, "material": MATERIALS}

# Check families. The first group is what a cheap, positive only verifier naturally covers.
FAMILIES = [
    "exist_pos",      # an object with (color, shape) that is in the scene exists
    "exist_neg",      # an object with (color, shape) that is NOT in the scene does not exist
    "attribute",      # size / material of a uniquely described object
    "count_total",    # total number of objects
    "count_attr",     # number of objects with a given attribute value
    "relation",       # left/right/front/behind between two uniquely described objects
    "compare",        # count(a) > count(b), count(a) == count(b)
]


@dataclass(frozen=True)
class Check:
    family: str
    kind: str
    args: tuple
    text: str = field(compare=False)

    def run(self, scene: list[dict]):
        return QUERIES[self.kind](scene, *self.args)


# ---------------------------------------------------------------- query programs

def _match(o, desc):
    return all(o.get(k) == v for k, v in desc)


def q_exists(scene, desc):
    return any(_match(o, desc) for o in scene)


def q_count(scene, desc):
    return sum(_match(o, desc) for o in scene)


def q_attr_of(scene, desc, attr):
    """Attribute value of the unique object matching desc; None if not unique."""
    m = [o for o in scene if _match(o, desc)]
    return m[0].get(attr) if len(m) == 1 else None


def q_relation(scene, desc_a, desc_b, rel):
    a = [o for o in scene if _match(o, desc_a)]
    b = [o for o in scene if _match(o, desc_b)]
    if len(a) != 1 or len(b) != 1:
        return None
    a, b = a[0], b[0]
    try:
        if rel == "left":
            return float(a["x"]) < float(b["x"])
        if rel == "right":
            return float(a["x"]) > float(b["x"])
        if rel == "front":
            return float(a["y"]) > float(b["y"])
        if rel == "behind":
            return float(a["y"]) < float(b["y"])
    except (KeyError, TypeError, ValueError):
        return None
    raise ValueError(rel)


def q_compare(scene, desc_a, desc_b, op):
    ca, cb = q_count(scene, desc_a), q_count(scene, desc_b)
    return ca > cb if op == "gt" else ca == cb


QUERIES = {
    "exists": q_exists,
    "count": q_count,
    "attr_of": q_attr_of,
    "relation": q_relation,
    "compare": q_compare,
}


def _d(**kw):
    return tuple(sorted(kw.items()))


def _dtext(desc):
    d = dict(desc)
    parts = [d.get(k) for k in ("size", "color", "material") if k in d]
    return " ".join(parts + [d.get("shape", "object")])


# ---------------------------------------------------------------- bank generation

def unique_descriptor(scene, i):
    """Shortest (color, shape)-based descriptor that picks out object i uniquely."""
    o = scene[i]
    for keys in [("color", "shape"), ("size", "color", "shape"), ("color", "material", "shape"),
                 ("size", "color", "material", "shape")]:
        desc = _d(**{k: o[k] for k in keys})
        if q_count(scene, desc) == 1:
            return desc
    return None


def build_bank(scene: list[dict], rng: random.Random, per_family: int = 6) -> list[Check]:
    """Master suite for one scene. Every expected value comes from the scene graph."""
    bank: list[Check] = []
    present = {(o["color"], o["shape"]) for o in scene}

    # exist_pos
    for c, s in sorted(present):
        bank.append(Check("exist_pos", "exists", (_d(color=c, shape=s),), f"a {c} {s} exists"))
    # exist_neg
    absent = [(c, s) for c in COLORS for s in SHAPES if (c, s) not in present]
    for c, s in rng.sample(absent, min(per_family, len(absent))):
        bank.append(Check("exist_neg", "exists", (_d(color=c, shape=s),), f"no {c} {s} exists"))
    # attribute of unique objects
    uniq = [(i, unique_descriptor(scene, i)) for i in range(len(scene))]
    uniq = [(i, d) for i, d in uniq if d is not None]
    attr_checks = []
    for i, d in uniq:
        for attr in ("size", "material"):
            if attr not in dict(d):
                attr_checks.append(Check("attribute", "attr_of", (d, attr),
                                         f"the {_dtext(d)} is {scene[i][attr]}"))
    bank += rng.sample(attr_checks, min(per_family, len(attr_checks)))
    # count_total
    bank.append(Check("count_total", "count", ((),), f"there are {len(scene)} objects"))
    # count_attr
    ca = []
    for attr, vals in ATTRS.items():
        for v in vals:
            n = q_count(scene, _d(**{attr: v}))
            ca.append(Check("count_attr", "count", (_d(**{attr: v}),), f"there are {n} {v} objects"))
    nonzero = [c for c in ca if c.run(scene) > 0]
    zero = [c for c in ca if c.run(scene) == 0]
    bank += rng.sample(nonzero, min(per_family - 2, len(nonzero))) + rng.sample(zero, min(2, len(zero)))
    # relation
    rel_checks = []
    for (i, da), (j, db) in itertools.permutations(uniq, 2):
        for rel in ("left", "front"):
            # skip near ties so relation labels are unambiguous from the image
            gap = abs(scene[i]["x"] - scene[j]["x"]) if rel == "left" else abs(scene[i]["y"] - scene[j]["y"])
            if gap < (30 if rel == "left" else 20):
                continue
            val = q_relation(scene, da, db, rel)
            word = {("left", True): "left of", ("left", False): "right of",
                    ("front", True): "in front of", ("front", False): "behind"}[(rel, val)]
            rel_checks.append(Check("relation", "relation", (da, db, rel),
                                    f"the {_dtext(da)} is {word} the {_dtext(db)}"))
    bank += rng.sample(rel_checks, min(per_family, len(rel_checks)))
    # compare
    cmp_checks = []
    for (a1, v1), (a2, v2) in itertools.combinations(
            [(a, v) for a, vs in ATTRS.items() for v in vs], 2):
        if a1 != a2:
            continue
        da, db = _d(**{a1: v1}), _d(**{a2: v2})
        tv = q_compare(scene, da, db, "gt")
        cmp_checks.append(Check("compare", "compare", (da, db, "gt"),
                                f"{'more' if tv else 'not more'} {v1} than {v2} objects"))
    bank += rng.sample(cmp_checks, min(per_family - 2, len(cmp_checks)))
    return bank


def run_check(check: Check, pred: list[dict] | None, gt: list[dict]) -> bool:
    if pred is None:
        return False
    try:
        return check.run(pred) == check.run(gt)
    except Exception:
        return False

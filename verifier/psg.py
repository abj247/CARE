"""PSG (Panoptic Scene Graph, on COCO val2017) for the real image experiments.
use("ade") switches every function below to ADE20K (100 object classes, see scripts/prepare_ade.py).

The model lists every object (from the 80 COCO thing classes) with a bounding box.
Three ways to score an answer:
  annotation_score  exact checks built from the human PSG labels (final evaluation, free)
  cheap_owl         detector check of the listed objects only (cheap verifier, milliseconds)
  judge             a large VLM checks the whole answer against the image (strong verifier, seconds)
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter

from care_paths import DATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSG = os.path.join(DATA, "psg", "psg.json")
COCO = os.path.join(DATA, "coco")

ADE = os.path.join(DATA, "ade", "ade.json")
ADE_IMG = os.path.join(DATA, "ade", "ADEChallengeData2016")

_cache = {}
_ds = {"name": "psg"}


def use(name):
    """Pick the dataset: "psg" (default) or "ade"."""
    assert name in ("psg", "ade")
    _ds["name"] = name
    _cache.clear()


def load_psg():
    if "d" not in _cache:
        _cache["d"] = json.load(open(ADE if _ds["name"] == "ade" else PSG))
    return _cache["d"]


def img_dir():
    return ADE_IMG if _ds["name"] == "ade" else COCO


def thing_classes():
    return load_psg()["thing_classes"]


def test_items(n=None, seed=0):
    """Held out PSG test images (all in COCO val2017) as (entry, image_path)."""
    d = load_psg()
    test = set(d["test_image_ids"])
    items = [(e, os.path.join(img_dir(), e["file_name"])) for e in d["data"] if e["image_id"] in test]
    items.sort(key=lambda x: x[0]["image_id"])
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def gt_objects(entry):
    """Thing objects with category names and xyxy boxes, in pixel coordinates."""
    if "objects" in entry:  # ADE20K entries store them directly
        return entry["objects"]
    things = thing_classes()
    out = []
    for seg, ann in zip(entry["segments_info"], entry["annotations"]):
        if seg["isthing"]:
            x1, y1, x2, y2 = ann["bbox"]
            out.append({"category": things[seg["category_id"]], "box": [x1, y1, x2, y2]})
    return out


PROMPT = ("List every object in this image. Output a JSON array. Each element must have the keys "
          "\"category\" (one of: {cats}) and \"bbox_2d\" as [x1, y1, x2, y2] in pixels. "
          "Output only the JSON array.")


def prompt():
    return PROMPT.format(cats=", ".join(thing_classes()))


def parse_answer(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    s, e = body.find("["), body.rfind("]")
    if s < 0 or e <= s:
        return None
    try:
        arr = json.loads(body[s:e + 1])
    except json.JSONDecodeError:
        return None
    valid = set(thing_classes())
    out = []
    for o in arr if isinstance(arr, list) else []:
        if not isinstance(o, dict):
            continue
        cat = str(o.get("category", "")).strip().lower()
        box = o.get("bbox_2d") or o.get("bbox")
        ok_box = isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
        out.append({"category": cat if cat in valid else None, "box": box if ok_box else None})
    return out


def annotation_score(pred, entry, rng_seed=0):
    """Fraction of exact checks passed, built from the human labels.

    Checks: each present category is listed, a sample of absent categories are not listed,
    and the count of each present category matches.
    """
    gt = gt_objects(entry)
    if pred is None:
        return {"frac": 0.0, "hallucinated": 0, "recall": 0.0, "n_pred": 0}
    gt_cnt = Counter(o["category"] for o in gt)
    pr_cnt = Counter(o["category"] for o in pred if o["category"])
    rng = random.Random(f"{entry['image_id']}-{rng_seed}")
    absent = [c for c in thing_classes() if c not in gt_cnt]
    absent = set(rng.sample(absent, min(6, len(absent))))
    absent |= {c for c in pr_cnt if c not in gt_cnt}       # labels are complete, so any listed absent category fails
    res = []
    res += [pr_cnt[c] > 0 for c in gt_cnt]                 # present
    res += [pr_cnt[c] == 0 for c in absent]                # absent
    res += [pr_cnt[c] == n for c, n in gt_cnt.items()]     # counts
    halluc = sum(n for c, n in pr_cnt.items() if c not in gt_cnt)
    recall = sum(min(pr_cnt[c], n) for c, n in gt_cnt.items()) / max(1, sum(gt_cnt.values()))
    return {"frac": sum(res) / max(1, len(res)), "hallucinated": halluc, "recall": recall, "n_pred": len(pred),
            "n_pass": sum(res), "n_checks": len(res), "n_found": sum(min(pr_cnt[c], n) for c, n in gt_cnt.items()),
            "n_labels": sum(gt_cnt.values()),
            "checks": [("present", c, pr_cnt[c], n, pr_cnt[c] > 0) for c, n in gt_cnt.items()]
                      + [("absent", c, pr_cnt[c], 0, pr_cnt[c] == 0) for c in sorted(absent)]
                      + [("count", c, pr_cnt[c], n, pr_cnt[c] == n) for c, n in gt_cnt.items()],
            "gt_counts": dict(gt_cnt), "pred_counts": dict(pr_cnt)}


JUDGE_PROMPT = (
    "You are checking another model's answer about this image. The answer should list every object "
    "in the image, using only these categories: {cats}.\n\nAnswer to check:\n{answer}\n\n"
    "Look carefully at the image. Return only a short JSON object with three keys: "
    "\"not_present\": categories that appear in the answer but are NOT in the image (only categories from the answer); "
    "\"missing\": categories that ARE in the image but the answer does not list; "
    "\"wrong_count\": categories from the answer whose number of listed objects is wrong. "
    "Each value is a short list of category names, often empty. Do not list categories that are neither in the answer nor in the image."
)


def judge_score(judge_json: str, pred):
    """Turn the judge's verdict into a score in [0, 1]. Returns (score, verdict, parsed_ok)."""
    m = re.search(r"\{.*\}", judge_json, re.S)
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        v = None
    if not isinstance(v, dict):
        return float("nan"), {}, False
    listed = {o["category"] for o in (pred or []) if o["category"]}
    valid = set(thing_classes())
    not_present = {c for c in (v.get("not_present") or []) if c in listed}   # only listed categories count
    missing = {c for c in (v.get("missing") or []) if c in valid and c not in listed}
    wrong = {c for c in (v.get("wrong_count") or []) if c in listed}
    total = max(1, len(listed) + len(missing))
    errors = len(not_present) + len(missing) + len(wrong)
    return max(0.0, 1.0 - errors / (2 * total)), {"not_present": sorted(not_present), "missing": sorted(missing),
                                                  "wrong_count": sorted(wrong)}, True


def train_items(n=None, seed=0):
    """PSG training images (COCO train2017) that are available locally, as (entry, image_path)."""
    d = load_psg()
    test = set(d["test_image_ids"])
    items = [(e, os.path.join(img_dir(), e["file_name"])) for e in d["data"] if e["image_id"] not in test]
    items = [(e, p) for e, p in items if os.path.exists(p) and os.path.getsize(p) > 0]
    items.sort(key=lambda x: x[0]["image_id"])
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


class OwlCheck:
    """Cheap verifier on real images: the OWLv2 detector looks for the categories an answer lists.

    It only checks listed categories (precision), so it cannot see objects the answer leaves out.
    Calls are batched per image: all categories listed by any rollout of that image are queried at once.
    """

    def __init__(self, thr=0.2, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.thr, self.device = torch, thr, device
        self.proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device).eval()

    def found(self, path, cats):
        """Set of categories (from cats) that the detector finds in the image."""
        if not cats:
            return set()
        from PIL import Image
        cats = sorted(cats)
        img = Image.open(path).convert("RGB")
        inp = self.proc(text=[[f"a photo of a {c}" for c in cats]], images=img, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            o = self.model(**inp)
        size = self.torch.tensor([img.size[::-1]], device=self.device)
        res = self.proc.post_process_object_detection(o, threshold=self.thr, target_sizes=size)[0]
        return {cats[i] for i in res["labels"].tolist()}


def cheap_score(pred, found, k, rng):
    """Share of (up to k) listed categories that the detector confirmed."""
    cats = sorted({o["category"] for o in (pred or []) if o["category"]})
    if not cats:
        return 0.0
    sel = rng.sample(cats, min(k, len(cats)))
    return sum(c in found for c in sel) / len(sel)


def detected_score(pred, found, k, rng):
    """Presence only cheap checker: share of (up to k) categories the detector finds in the photo that the answer lists.
    The detector is asked about every category, so leaving a detected object out costs score, but a listed object the
    detector does not see is never checked: hallucinated objects are its blind spot. A photo with no detections gives
    every parseable answer 1 (nothing to check)."""
    if pred is None:
        return 0.0
    det = sorted(found)
    if not det:
        return 1.0
    listed = {o["category"] for o in pred if o["category"]}
    sel = rng.sample(det, min(k, len(det)))
    return sum(c in listed for c in sel) / len(sel)


def dup_share(pred):
    """Share of listed objects that repeat an earlier object with the same category and box."""
    keys = [(o["category"], tuple(o["box"]) if o["box"] else None) for o in (pred or [])]
    return (len(keys) - len(set(keys))) / max(1, len(keys))


def features(pred, text, rc, rep=False):
    """Cheap answer features for the audit predictor (no strong check needed).
    rep=True adds two repetition features: duplicate share and closeness to the length limit."""
    if rep:
        return features(pred, text, rc) + [dup_share(pred), min(1.0, len(text) / 1400)]
    if pred is None:
        return [rc, 0, 0, 0, 0, len(text) / 1000, 0, 0]
    n = len(pred)
    boxed = sum(o["box"] is not None for o in pred) / max(1, n)
    cats = [o["category"] for o in pred if o["category"]]
    uniq = len(set(cats)) / max(1, n)
    invalid = sum(o["category"] is None for o in pred) / max(1, n)
    return [rc, n, float(n == 1), boxed, uniq, len(text) / 1000, len(set(cats)), invalid]

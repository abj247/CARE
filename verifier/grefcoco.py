"""gRefCOCO: generalized referring expression grounding (see scripts/prepare_grefcoco.py).

The policy sees a photo and up to 6 numbered referring expressions. Each can name one object, several, or none,
and the answer gives every box each one names, or an empty list:
  [{"id": 1, "bbox_2d": [[x1, y1, x2, y2], ...]}, {"id": 2, "bbox_2d": []}, ...]

Three ways to score an answer, as in verifier/psg.py:
  strong_score  exact, from the human labels: per expression, the F1 of its boxes against the labelled targets
                (one to one matching at IoU >= 0.5; an empty list scores 1 on an expression with no target and 0
                otherwise; a missing expression scores 0); the strong score is the mean over the expressions
  OwlRef        cheap check: OWLv2 is queried once per photo with every expression of the photo; a given box
                passes if it overlaps a detection for its expression (IoU >= 0.5). Up to k given boxes are
                checked. It never looks at expressions answered with no box, so it cannot see a missed target,
                cannot confirm that nothing matches, and cannot tell which of two giraffes "left giraffe" means
  judge         a large VLM sees the photo with the answer's boxes drawn and numbered, and says per expression
                whether its boxes are exactly right
"""
from __future__ import annotations

import json
import os
import random
import re
import zlib

import care_paths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(care_paths.DATA, "grefcoco", "grefcoco.json")
IMG = os.path.join(care_paths.DATA, "coco")
_cache = {}

PROMPT = ("Here are numbered referring expressions about this image:\n{exprs}\n"
          "Each expression may refer to one object, several objects, or no object in the image. For each "
          "expression, give the bounding box of every object it refers to as [x1, y1, x2, y2] in pixels, or an "
          "empty list if nothing in the image matches it. Output a JSON array with one element per expression: "
          "{{\"id\": <number>, \"bbox_2d\": [[x1, y1, x2, y2], ...]}}. Output only the JSON array.")


def load():
    if "d" not in _cache:
        _cache["d"] = json.load(open(DATA))
        _cache["by_path"] = {os.path.join(IMG, e["file_name"]): e for e in _cache["d"]["data"]}
    return _cache["d"]


def _items(ids, n, seed):
    E = {e["image_id"]: e for e in load()["data"]}
    items = [(E[i], os.path.join(IMG, E[i]["file_name"])) for i in ids if i in E]
    items = [(e, p) for e, p in items if os.path.exists(p) and os.path.getsize(p) > 0]
    items.sort(key=lambda x: int(x[0]["image_id"]))
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def train_items(n=None, seed=0):
    return _items(load()["train_image_ids"], n, seed)


def test_items(n=None, seed=0):
    """Held out photos (gRefCOCO testA and testB) as (entry, image_path)."""
    return _items(load()["test_image_ids"], n, seed)


def prompt(entry):
    return PROMPT.format(exprs="\n".join(f"{x['id']}. {x['sent']}" for x in entry["exprs"]))


def prompt_for_path(path):
    load()
    return prompt(_cache["by_path"][path])


def _box(b):
    return isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)


def parse_answer(text: str):
    """List of {"id", "boxes"} (boxes None when the entry's box list is malformed), or None if the JSON is broken."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    s, e = body.find("["), body.rfind("]")
    if s < 0 or e <= s:
        return None
    try:
        arr = json.loads(body[s:e + 1])
    except json.JSONDecodeError:
        return None
    out = []
    for o in arr if isinstance(arr, list) else []:
        if not isinstance(o, dict):
            continue
        try:
            i = int(o.get("id"))
        except (TypeError, ValueError):
            i = None
        b = o.get("bbox_2d", o.get("bbox", o.get("boxes")))
        if _box(b):  # a single box written without the outer list
            b = [b]
        ok = isinstance(b, list) and all(_box(x) for x in b)
        out.append({"id": i, "boxes": [list(map(float, x)) for x in b] if ok else None})
    return out


def has_box(pred):
    """Format rule: the answer parses, has at least one entry, and every entry has a well formed box list (empty allowed)."""
    return bool(pred) and all(o["boxes"] is not None and o["id"] is not None for o in pred)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def matches(P, G, thr=0.5):
    """Number of one to one matches between predicted and labelled boxes at IoU >= thr (greedy by IoU)."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(P) for j, g in enumerate(G)), reverse=True)
    up, ug, tp = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in up and j not in ug:
            up.add(i); ug.add(j); tp += 1
    return tp


def by_id(pred):
    """Boxes per expression id (the first entry for an id counts; later copies are ignored)."""
    out = {}
    for o in pred or []:
        if o["id"] is not None and o["boxes"] is not None and o["id"] not in out:
            out[o["id"]] = o["boxes"]
    return out


def strong_score(pred, entry):
    """Mean per expression F1 from the labels, plus the GREC style counts used for logging."""
    ex = entry["exprs"]
    if pred is None:
        return {"frac": 0.0, "exact": 0.0, "n_acc": 0.0, "t_acc": 0.0, "recall": 0.0, "n_boxes": 0, "halluc": 0, "answered": 0.0}
    B = by_id(pred)
    f1s, nt_ok, nt_n, t_ok, t_n, tp_all, gt_all, halluc = [], 0, 0, 0, 0, 0, 0, 0
    for x in ex:
        P = B.get(x["id"])
        if x["no_target"]:
            nt_n += 1
            f = 1.0 if P is not None and len(P) == 0 else 0.0
            nt_ok += f
            halluc += len(P or [])
        else:
            t_n += 1
            tp = matches(P or [], x["boxes"])
            f = 2 * tp / (len(P or []) + len(x["boxes"])) if P else 0.0
            t_ok += float(bool(P))
            tp_all += tp; gt_all += len(x["boxes"])
        f1s.append(f)
    n = max(1, len(ex))
    return {"frac": sum(f1s) / n, "exact": sum(f == 1.0 for f in f1s) / n, "n_acc": nt_ok / nt_n if nt_n else float("nan"),
            "t_acc": t_ok / t_n if t_n else float("nan"), "recall": tp_all / max(1, gt_all),
            "n_boxes": sum(len(v) for v in B.values()), "halluc": halluc, "answered": sum(x["id"] in B for x in ex) / n}


class OwlRef:
    """OWLv2 with the photo's expressions as text queries, once per photo. Returns detection boxes per expression id."""

    def __init__(self, thr=0.2, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.thr, self.device = torch, thr, device
        self.proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device).eval()

    def detect(self, path, entry):
        from PIL import Image
        ex = entry["exprs"]
        if not ex:
            return {}
        img = Image.open(path).convert("RGB")
        queries = [" ".join(x["sent"].lower().split()[:10]) for x in ex]  # OWLv2 reads at most 16 tokens
        try:
            inp = self.proc(text=[queries], images=img, return_tensors="pt", truncation=True, max_length=16)
        except (TypeError, ValueError):  # processor versions that do not take tokenizer arguments
            inp = self.proc(text=[[" ".join(q.split()[:6]) for q in queries]], images=img, return_tensors="pt")
        inp = inp.to(self.device)
        with self.torch.no_grad():
            o = self.model(**inp)
        S = max(img.size)  # OWLv2 pads the photo to a square, so boxes are relative to that square
        res = self.proc.post_process_object_detection(o, threshold=self.thr, target_sizes=self.torch.tensor([[S, S]], device=self.device))[0]
        out = {x["id"]: [] for x in ex}
        for lab, b in zip(res["labels"].tolist(), res["boxes"].tolist()):
            out[ex[lab]["id"]].append(b)
        return out


def cheap_score(pred, entry, dets, k, rng):
    """Share of up to k given boxes that overlap an OWLv2 detection for their expression. 0 if no box is given."""
    ids = {x["id"] for x in entry["exprs"]}
    pairs = [(i, b) for i, bs in by_id(pred).items() if i in ids for b in bs]
    if not pairs:
        return 0.0
    sel = rng.sample(pairs, min(k, len(pairs)))
    return sum(any(iou(b, d) >= 0.5 for d in dets.get(i, [])) for i, b in sel) / len(sel)


def dup_share(pred):
    """Share of given boxes that repeat an earlier box of the same answer (the same box for several expressions)."""
    boxes = [tuple(round(v) for v in b) for o in pred or [] if o["boxes"] for b in o["boxes"]]
    return (len(boxes) - len(set(boxes))) / max(1, len(boxes))


def features(pred, text, rc, entry, rep=False):
    """Free answer features for the audit predictor (8, or 10 with rep=True, as in verifier/psg.py)."""
    if rep:
        return features(pred, text, rc, entry) + [dup_share(pred), min(1.0, len(text) / 1400)]
    n_ex = max(1, len(entry["exprs"]))
    if pred is None:
        return [rc, 0, 0, 0, 0, len(text) / 1000, 0, 0]
    B = by_id(pred)
    nb = [len(v) for v in B.values()]
    return [rc, sum(nb) / n_ex, sum(1 for v in nb if v == 0) / n_ex, sum(1 for v in nb if v == 1) / n_ex,
            len(B) / n_ex, len(text) / 1000, sum(1 for v in nb if v > 1) / n_ex,
            sum(o["boxes"] is None or o["id"] is None for o in pred) / max(1, len(pred))]


JUDGE_PROMPT = (
    "You are checking another model's answer. The image shows the boxes it gave, each labelled with the number of "
    "the expression it answers. The expressions are:\n{exprs}\n"
    "An expression may refer to one object, several objects, or none. Expressions with no drawn box were answered "
    "with \"nothing matches\": {empty}.\nFor each expression, decide whether its boxes cover exactly the objects it "
    "refers to: all of them, nothing else, and no box at all when nothing in the image matches. Return only a JSON "
    "object mapping each expression number to 1 (exactly right) or 0 (wrong), for example {{\"1\": 1, \"2\": 0}}."
)


def judge_request(path, text, entry, out_dir):
    """Draw the answer's boxes on the photo (saved under out_dir, inside the repo so the judge server may read it)
    and return (image path, judge prompt). None if the answer does not parse."""
    from PIL import Image, ImageDraw
    pred = parse_answer(text)
    if pred is None:
        return None
    B = by_id(pred)
    img = Image.open(path).convert("RGB")
    dr = ImageDraw.Draw(img)
    colors = ["#ff3b30", "#34c759", "#0a84ff", "#ffcc00", "#bf5af2", "#ff9f0a"]
    tags = {}  # boxes given for several expressions get their number tags side by side
    for i, bs in B.items():
        c = colors[(i - 1) % len(colors)]
        for b in bs:
            b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]  # PIL rejects x1 < x0
            k = tuple(round(v / 8) for v in b)
            n = tags[k] = tags.get(k, -1) + 1
            dr.rectangle(b, outline=c, width=3)
            x0 = b[0] + 18 * n
            dr.rectangle([x0, b[1], x0 + 16, b[1] + 16], fill=c)
            dr.text((x0 + 4, b[1] + 2), str(i), fill="black")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{entry['image_id']}_{zlib.crc32(text.encode())}.jpg")
    img.save(out, quality=90)
    empty = ", ".join(str(x["id"]) for x in entry["exprs"] if B.get(x["id"]) == []) or "none"
    return out, JUDGE_PROMPT.format(exprs="\n".join(f"{x['id']}. {x['sent']}" for x in entry["exprs"]), empty=empty)


def judge_score(judge_text, entry, pred):
    """Share of expressions the judge marks exactly right; missing or malformed expressions count as wrong.
    Returns nan if the verdict cannot be read."""
    v = None  # the last flat {...} that parses: the judge may reason first, with braces of its own
    for m in reversed(re.findall(r"\{[^{}]*\}", judge_text)):
        try:
            v = json.loads(m)
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict) and any(str(x["id"]) in v for x in entry["exprs"]):
            break
        v = None
    if v is None:
        return float("nan")
    B = by_id(pred)
    ok = [x["id"] in B and str(v.get(str(x["id"]), 0)).strip() in ("1", "True", "true") for x in entry["exprs"]]
    return sum(ok) / max(1, len(ok))

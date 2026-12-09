"""CLEVR-era helper, imported by the trainers; not used by the paper's tasks.

CLEVR scene loading and VLM output parsing."""
from __future__ import annotations

import json
import re

from .checks import COLORS, MATERIALS, SHAPES, SIZES

IMG_W, IMG_H = 480, 320

_SYN = {
    "shape": {"ball": "sphere", "spheres": "sphere", "cubes": "cube", "block": "cube", "box": "cube",
              "cylinders": "cylinder", "cuboid": "cube"},
    "material": {"metallic": "metal", "shiny": "metal", "matte": "rubber", "rubbery": "rubber"},
    "size": {"big": "large", "tiny": "small"},
    "color": {"grey": "gray", "violet": "purple", "turquoise": "cyan", "gold": "yellow"},
}
_VALID = {"color": COLORS, "shape": SHAPES, "size": SIZES, "material": MATERIALS}


def clevr_scene(scene_json: dict) -> list[dict]:
    return [{"color": o["color"], "shape": o["shape"], "size": o["size"], "material": o["material"],
             "x": float(o["pixel_coords"][0]), "y": float(o["pixel_coords"][1])}
            for o in scene_json["objects"]]


def _norm(key, v):
    if not isinstance(v, str):
        return None
    v = v.strip().lower()
    v = _SYN[key].get(v, v)
    return v if v in _VALID[key] else None


def parse_objects(text: str, img_w: float = IMG_W, img_h: float = IMG_H) -> list[dict] | None:
    """Parse a JSON list of objects from model output. Returns None on format failure.

    Accepts either bbox_2d [x1,y1,x2,y2] or center [x, y] in the coordinate frame given by
    (img_w, img_h), and rescales to CLEVR pixel frame 480x320.
    """
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    s, e = body.find("["), body.rfind("]")
    if s < 0 or e <= s:
        return None
    try:
        arr = json.loads(body[s:e + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(arr, dict):
        arr = arr.get("objects", [])
    if not isinstance(arr, list):
        return None
    out = []
    for o in arr:
        if not isinstance(o, dict):
            continue
        obj = {k: _norm(k, o.get(k)) for k in _VALID}
        x = y = None
        box = o.get("bbox_2d") or o.get("bbox")
        try:
            if isinstance(box, list) and len(box) == 4:
                x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            elif isinstance(o.get("center"), list) and len(o["center"]) == 2:
                x, y = o["center"]
            elif "x" in o and "y" in o:
                x, y = o["x"], o["y"]
            if x is not None:
                x, y = float(x) * IMG_W / img_w, float(y) * IMG_H / img_h
        except (TypeError, ValueError):
            x = y = None
        obj["x"], obj["y"] = x, y
        out.append(obj)
    return out

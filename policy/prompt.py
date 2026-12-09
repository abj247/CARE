"""Prompt and model-specific coordinate frames."""
# The CLEVR prompt and loader below are kept because the trainers import them.
# CLEVR and the qwen3vl2b entry are not part of the paper and are not offered by the launcher.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEVR = os.path.join(ROOT, "data", "clevr")

PROMPT = (
    "List every object in this image. Output a JSON array. Each element must have the keys "
    '"color" (one of gray, red, blue, green, brown, purple, cyan, yellow), '
    '"shape" (one of cube, sphere, cylinder), "size" (one of small, large), '
    '"material" (one of rubber, metal) and "bbox_2d" as [x1, y1, x2, y2]. '
    "Output only the JSON array."
)

MODELS = {
    "qwen25vl3b": {"hf": "Qwen/Qwen2.5-VL-3B-Instruct", "frame": (476, 308)},  # absolute pixels after resize
    "qwen25vl7b": {"hf": "Qwen/Qwen2.5-VL-7B-Instruct", "frame": (476, 308)},  # same image processor as 3B
    "qwen3vl2b": {"hf": "Qwen/Qwen3-VL-2B-Instruct", "frame": (1000, 1000)},   # relative 0..1000
}


def chat(processor_or_none, image_path):
    return [{"role": "user", "content": [{"type": "image", "image": image_path},
                                         {"type": "text", "text": PROMPT}]}]


def frame_for(model_key, img_scale=1.0):
    fw, fh = MODELS[model_key]["frame"]
    if model_key.startswith("qwen25") and img_scale != 1.0:
        return fw * img_scale, fh * img_scale
    return fw, fh


def img_dir(split, img_scale=1.0):
    return split if img_scale == 1.0 else f"{split}_s{int(round(img_scale * 100)):03d}"


def load_scenes(split, img_scale=1.0):
    with open(os.path.join(CLEVR, "scenes", f"CLEVR_{split}_scenes.json")) as f:
        scenes = json.load(f)["scenes"]
    out = []
    for s in scenes:
        p = os.path.join(CLEVR, "images", img_dir(split, img_scale), s["image_filename"])
        if os.path.exists(p):
            out.append((s, p))
    return out

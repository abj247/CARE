"""Build data/grefcoco/grefcoco.json and fetch its COCO train2014 photos (the generalized grounding task).

gRefCOCO (GRES, CVPR 2023; huggingface.co/datasets/FudanCVL/gRefCOCO) extends RefCOCO so that a referring
expression can name one object, several objects ("left giraffe and right giraffe") or none ("giraffe in
orange" when no giraffe is orange). Every target of every expression is labelled by people, so the strong
score of a grounding answer is exact, as the PSG labels are for listing objects.

Each photo becomes one prompt: up to --max_exprs of its expressions, numbered, one phrasing per expression
(picked with a fixed seed per ref), duplicate phrasings dropped. The model gives the boxes of every object each
expression names, or an empty list (see verifier/grefcoco.py).

What it fetches
  data/grefcoco/grefs(unc).json, instances.json   the gRefCOCO labels (about 180 MB)
  data/coco/train2014/COCO_train2014_*.jpg        the photos used: every testA and testB photo (held out)
                                                  and --n_train training photos (seed 0)
Splits: training photos from gRefCOCO train, held out photos from testA and testB, val kept for development.
Downloads resume, every file is checked, and the script prints COMPLETE only when all files are valid.

Usage: python scripts/prepare_grefcoco.py [--n_train 6000] [--max_minutes 25];  python scripts/prepare_grefcoco.py --check
The data folder is care_paths.DATA (data/ in the repository, or CARE_DATA).
"""
import argparse
import json
import os
import random
import signal
import sys
import threading
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_psg import STOP, fetch, fetch_images, jpeg_ok  # noqa: E402  same resumable, checked downloads

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402

HF = "https://huggingface.co/datasets/FudanCVL/gRefCOCO/resolve/main/"
FILES = {"grefs(unc).json": "grefs%28unc%29.json", "instances.json": "instances.json"}


def json_ok(path):
    try:
        json.load(open(path))
        return True
    except (OSError, ValueError):
        return False


def build(gdir, max_exprs):
    refs = json.load(open(os.path.join(gdir, "grefs(unc).json")))
    ins = json.load(open(os.path.join(gdir, "instances.json")))
    anns = {a["id"]: a for a in ins["annotations"]}
    names = {c["id"]: c["name"] for c in ins["categories"]}
    imgs = {i["id"]: i for i in ins["images"]}
    by_img = defaultdict(list)
    for r in refs:
        by_img[r["image_id"]].append(r)
    data = []
    for iid in sorted(by_img):
        rs = sorted(by_img[iid], key=lambda r: r["ref_id"])
        split = Counter(r["split"] for r in rs).most_common(1)[0][0]  # one photo has refs in two splits
        rs = [r for r in rs if r["split"] == split]
        random.Random(iid).shuffle(rs)
        exprs, seen = [], set()
        for r in rs:
            sent = random.Random(r["ref_id"]).choice(r["sentences"])["sent"].strip()
            if not sent or sent.lower() in seen:
                continue
            seen.add(sent.lower())
            boxes, cats = [], []
            if not r["no_target"]:
                for a in r["ann_id"]:
                    x, y, w, h = anns[a]["bbox"]
                    boxes.append([round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)])
                    cats.append(names[anns[a]["category_id"]])
            exprs.append({"ref_id": r["ref_id"], "sent": sent, "no_target": bool(r["no_target"]), "boxes": boxes, "categories": cats})
            if len(exprs) == max_exprs:
                break
        for k, e in enumerate(exprs, 1):
            e["id"] = k
        im = imgs[iid]
        data.append({"image_id": str(iid), "file_name": f"train2014/{im['file_name']}", "width": im["width"],
                     "height": im["height"], "split": split, "exprs": exprs})
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_train", type=int, default=6000, help="training photos to fetch (60 steps use 960)")
    ap.add_argument("--max_exprs", type=int, default=6, help="expressions per photo in one prompt")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max_minutes", type=float, default=None, help="stop cleanly after this many minutes")
    ap.add_argument("--check", action="store_true", help="only report, download nothing")
    a = ap.parse_args()
    gdir, coco = os.path.join(care_paths.DATA, "grefcoco"), os.path.join(care_paths.DATA, "coco")
    if not a.check:  # a check creates nothing
        os.makedirs(gdir, exist_ok=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: STOP.set())
    if a.max_minutes:
        threading.Timer(a.max_minutes * 60, STOP.set).start()

    out = os.path.join(gdir, "grefcoco.json")
    if not a.check:
        for name, url in FILES.items():
            if not fetch(HF + url, os.path.join(gdir, name), check=json_ok):
                print(f"could not download {name}, run again"); os._exit(2)
        if not json_ok(out):
            data = build(gdir, a.max_exprs)
            test = [e["image_id"] for e in data if e["split"] in ("testA", "testB")]
            train = sorted((e for e in data if e["split"] == "train"), key=lambda e: int(e["image_id"]))
            random.Random(0).shuffle(train)
            keep = {e["image_id"] for e in train[:a.n_train]} | set(test)
            d = {"data": [e for e in data if e["image_id"] in keep or e["split"] == "val"], "test_image_ids": test,
                 "train_image_ids": [e["image_id"] for e in train[:a.n_train]]}
            json.dump(d, open(out + ".part", "w"))
            os.replace(out + ".part", out)
    if not json_ok(out):
        print(f"missing: {out} | to create: python scripts/prepare_grefcoco.py", flush=True); os._exit(2)
    d = json.load(open(out))
    E = {e["image_id"]: e for e in d["data"]}
    test_files = [E[i]["file_name"] for i in d["test_image_ids"]]
    train_files = [E[i]["file_name"] for i in d["train_image_ids"]]
    if not a.check:
        fetch_images(test_files, coco, a.workers, "held out (testA, testB)")
        if not STOP.is_set():
            fetch_images(train_files, coco, a.workers, "train")
    bad = [f for f in test_files + train_files if not jpeg_ok(os.path.join(coco, f))]
    for s in ("train", "testA", "testB"):
        es = [x for e in d["data"] if e["split"] == s and (e["image_id"] in d["train_image_ids"] or s != "train") for x in e["exprs"]]
        n = sum(1 for e in d["data"] if e["split"] == s and (e["image_id"] in d["train_image_ids"] or s != "train"))
        print(f"{s}: {n} photos, {len(es) / max(1, n):.1f} expressions per photo, "
              f"{sum(x['no_target'] for x in es) / max(1, len(es)):.0%} no target, "
              f"{sum(len(x['boxes']) > 1 for x in es) / max(1, len(es)):.0%} several targets")
    print(f"photos valid: {len(test_files) + len(train_files) - len(bad)}/{len(test_files) + len(train_files)}")
    complete = not bad
    print("COMPLETE" if complete else "INCOMPLETE, run again", flush=True)
    os._exit(0 if complete else 2)


if __name__ == "__main__":
    main()

"""Build data/ade/ade.json, the second real image dataset (ADE20K, 100 object classes).

ADE20K scenes are labelled exhaustively, so like PSG an answer that leaves objects out can be scored
exactly from the labels. The instance masks of the scene parsing challenge give one mask per object:
red channel = class (1..100, 0 = none), green channel = instance id. Boxes come from the mask extents.
Objects smaller than --min_area of the image are dropped (slivers a model cannot be expected to list).

Three files are needed (about 1 GB). --download fetches them (resumable, skipped if present):
  data/ade/ADEChallengeData2016.zip   http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
  data/ade/annotations_instance.tar   http://sceneparsing.csail.mit.edu/data/ChallengeData2017/annotations_instance.tar
  data/ade/instanceInfo100_train.txt  https://raw.githubusercontent.com/CSAILVision/placeschallenge/master/instancesegmentation/instanceInfo100_train.txt
Two of the three addresses are plain http, so the size and the sha256 of each file are checked against the
copies the paper's runs used before anything is unpacked. A wrong file stops the script.

Usage: python scripts/prepare_ade.py --download     fetch, verify, build
       python scripts/prepare_ade.py                build from files you downloaded yourself (verified too)
Train prompts come from the ADE training split, evaluation from the validation split.
At the end the sha256 of ade.json is printed and compared with the paper's copy (a difference is a warning).
The data folder is care_paths.DATA (data/ in the repository, or CARE_DATA).
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import care_paths  # noqa: E402

D = os.path.join(care_paths.DATA, "ade")
# name: (address, size in bytes, sha256) of the three source files
SOURCES = {
    "ADEChallengeData2016.zip": ("http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip", 967382037,
                                 "7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29"),
    "annotations_instance.tar": ("http://sceneparsing.csail.mit.edu/data/ChallengeData2017/annotations_instance.tar", 90398720,
                                 "5eb0db23c64779bc646ca535a3d495db0a75700b9467f8a79eecaf728b266acd"),
    "instanceInfo100_train.txt": ("https://raw.githubusercontent.com/CSAILVision/placeschallenge/master/"
                                  "instancesegmentation/instanceInfo100_train.txt", 3313,
                                  "9eabfcd8f02601c6961f9deed1aa63a7f2ba67e9f58e77536cc827571bc938dd"),
}
# sha256 of the ade.json the paper's runs used
ADE_SHA256 = "1af675fb8f696cdc276b9f0c70ebbd00c0e04d7114e3fcc18cae748758a274d1"
# clearer names for a few ADE classes (used in the prompt, by the detector and by the judge)
RENAME = {"plaything": "toy", "ashcan": "trash can", "palm": "palm tree", "television receiver": "television",
          "trade name": "logo", "hood": "range hood", "case": "display case", "washer": "washing machine",
          "minibike": "motorbike", "apparel": "clothes", "pot": "flowerpot", "screen": "projection screen",
          "windowpane": "window", "light": "light fixture", "step": "stair step"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download():
    """Fetch the three source files into D. Resumable; a file that is already there is kept."""
    from prepare_psg import fetch  # the same resumable download with a .part file
    for name, (url, _, _) in SOURCES.items():
        path = os.path.join(D, name)
        if os.path.exists(path):
            print(f"{name}: present", flush=True)
            continue
        print(f"{name}: downloading {url}", flush=True)
        if not fetch(url, path):
            sys.exit(f"could not download {name}; run again to continue")


def verify(need):
    """Check size and sha256 of the source files named in `need`. A missing or wrong file stops the script."""
    for name in need:
        path = os.path.join(D, name)
        _, size, digest = SOURCES[name]
        if not os.path.exists(path):
            sys.exit(f"missing: {path} | to create: python scripts/prepare_ade.py --download")
        if os.path.getsize(path) != size:
            sys.exit(f"{path} has {os.path.getsize(path)} bytes, expected {size}. Delete it and download it again.")
        if sha256(path) != digest:
            sys.exit(f"{path} has a wrong sha256 (expected {digest}). Delete it and download it again.")
        print(f"{name}: size and sha256 ok", flush=True)


def classes():
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "instanceInfo100_train.txt"))][1:]
    names = [r[1].strip() for r in rows if len(r) > 1 and r[0].strip().isdigit()]
    assert len(names) == 100, len(names)
    return [RENAME.get(n, n) for n in names]


def one(args):
    split, stem, min_area, names = args
    m = np.array(Image.open(os.path.join(D, "annotations_instance", split, stem + ".png")).convert("RGB"))
    cls, ins = m[..., 0].astype(int), m[..., 1].astype(int)
    H, W = cls.shape
    objs = []
    for c, i in {(int(a), int(b)) for a, b in zip(cls[cls > 0].ravel(), ins[cls > 0].ravel())}:
        ys, xs = np.nonzero((cls == c) & (ins == i))
        if len(ys) < min_area * H * W:
            continue
        objs.append({"category": names[c - 1], "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    objs.sort(key=lambda o: (o["category"], o["box"]))
    return {"image_id": stem, "file_name": f"images/{split}/{stem}.jpg", "height": H, "width": W, "objects": objs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the three source files first (about 1 GB)")
    ap.add_argument("--min_area", type=float, default=0.001)
    ap.add_argument("--max_objects", type=int, default=40, help="drop images with more objects than this")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.download:
        os.makedirs(D, exist_ok=True)
        download()
    have_images = os.path.isdir(os.path.join(D, "ADEChallengeData2016", "images"))
    have_masks = os.path.isdir(os.path.join(D, "annotations_instance"))
    # verify what is about to be unpacked or read; with --download verify all three
    verify([n for n, done in (("ADEChallengeData2016.zip", have_images), ("annotations_instance.tar", have_masks),
                              ("instanceInfo100_train.txt", False)) if a.download or not done])
    if not have_images:
        zipfile.ZipFile(os.path.join(D, "ADEChallengeData2016.zip")).extractall(D)
    if not have_masks:
        tarfile.open(os.path.join(D, "annotations_instance.tar")).extractall(D)
    names = classes()
    out = {"thing_classes": names, "data": [], "test_image_ids": []}
    for split in ("training", "validation"):
        stems = sorted(f[:-4] for f in os.listdir(os.path.join(D, "annotations_instance", split)) if f.endswith(".png"))
        with Pool(a.workers) as p:
            rows = p.map(one, [(split, s, a.min_area, names) for s in stems], chunksize=32)
        rows = [r for r in rows if 0 < len(r["objects"]) <= a.max_objects]
        out["data"] += rows
        if split == "validation":
            out["test_image_ids"] = [r["image_id"] for r in rows]
        n = [len(r["objects"]) for r in rows]
        print(f"{split}: {len(rows)} images kept of {len(stems)}, objects per image mean {np.mean(n):.1f}, "
              f"median {np.median(n):.0f}, 90th percentile {np.percentile(n, 90):.0f}")
    json.dump(out, open(os.path.join(D, "ade.json"), "w"))
    print("wrote", os.path.join(D, "ade.json"))
    digest = sha256(os.path.join(D, "ade.json"))
    print(f"ade.json sha256 {digest}")
    if digest != ADE_SHA256:
        print(f"warning: ade.json differs from the copy the paper's runs used (sha256 {ADE_SHA256})")


if __name__ == "__main__":
    main()

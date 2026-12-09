"""Download everything the PSG experiments need, safely across short jobs.

What it fetches (the same data the paper runs use):
  data/psg/psg.json                  PSG labels, from the Hugging Face dataset HarborYuan/OpenPSG
  data/psg/train_subset_files.txt    the training image list: PSG train entries sorted by image id,
                                     shuffled with random.Random(0), first --n_train (default 6000)
  data/coco/val2017/                 the 2170 PSG test images (2186 entries) (all of them are in COCO val2017)
  data/coco/train2017/               the training images in the list above (5999 unique files for
                                     6000 entries, one image appears twice in PSG)

A job that is killed in the middle of a download must not leave half written files that later runs
treat as finished. So every file is written to NAME.part, resumed with an HTTP range request on the
next run, checked (full length and a complete JPEG), and only then renamed. Existing files are
checked too, so broken files from older downloads are fetched again.

Run it as many times as needed; each run continues where the last one stopped. It exits with
code 0 and prints COMPLETE only when every file is present and valid, and code 2 otherwise.

Usage:
  python scripts/prepare_psg.py                      # labels, test images, 6000 training entries
  python scripts/prepare_psg.py --max_minutes 25     # stop cleanly before a 30 minute job limit
  python scripts/prepare_psg.py --check              # only report what is present and valid, and the
                                                     # sha256 of psg.json against the paper's copy
  python scripts/prepare_psg.py --full_val           # also all 5000 val2017 images via the COCO zip

On a cluster with a short time limit, resubmit until it prints COMPLETE, for example
  until python scripts/prepare_psg.py --max_minutes 25; do sleep 5; done   (inside one job), or
  submit the same job again after each one ends.
Only the Python standard library is required; huggingface_hub is used for the labels if installed.
The data folder is care_paths.DATA (data/ in the repository, or CARE_DATA).
"""
import argparse
import hashlib
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402

# sha256 of the psg.json the paper's runs used (111435958 bytes)
PSG_SHA256 = "d4a8c6df10198fa2a22f56d4c2039aa2b20bdc002db5c0be8ee34a36a06817c1"
HF_LABELS = "https://huggingface.co/datasets/HarborYuan/OpenPSG/resolve/main/psg.json"
COCO_URL = "http://images.cocodataset.org"
STOP = threading.Event()


def jpeg_ok(path):
    """A complete JPEG starts with FF D8 and ends with FF D9 (allowing trailing padding)."""
    try:
        size = os.path.getsize(path)
        if size < 1000:
            return False
        with open(path, "rb") as f:
            head = f.read(2)
            f.seek(max(0, size - 64))
            tail = f.read()
        return head == b"\xff\xd8" and b"\xff\xd9" in tail
    except OSError:
        return False


def fetch(url, path, check=None, retries=5, chunk=1 << 20):
    """Resumable download to path. Returns True when path holds the complete, checked file."""
    if os.path.exists(path) and (check is None or check(path)):
        return True
    part = path + ".part"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(retries):
        if STOP.is_set():
            return False
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 206:
                    total = int(r.headers["Content-Range"].split("/")[-1])
                    mode = "ab"
                else:  # server sent the whole file
                    total, have, mode = int(r.headers.get("Content-Length", -1)), 0, "wb"
                with open(part, mode) as f:
                    while not STOP.is_set():
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
            got = os.path.getsize(part)
            if STOP.is_set() and got != total:
                return False
            if total >= 0 and got != total:
                raise IOError(f"short read {got}/{total}")
            if check is not None and not check(part):
                os.remove(part)
                raise IOError("file failed its check")
            os.replace(part, path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 416:  # range past the end: the part file is already complete or corrupt
                if check is None or check(part):
                    os.replace(part, path)
                    return True
                os.remove(part)
            elif e.code == 404:
                print(f"not found: {url}", flush=True)
                return False
        except Exception as e:  # noqa: BLE001  network errors: back off and resume
            print(f"retry {attempt + 1} {os.path.basename(path)}: {str(e)[:120]}", flush=True)
        time.sleep(min(30, 2 ** attempt))
    return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def labels_ok(path):
    try:
        d = json.load(open(path))
        return all(k in d for k in ("data", "thing_classes", "test_image_ids"))
    except (OSError, ValueError):
        return False


def get_labels(psg_dir):
    path = os.path.join(psg_dir, "psg.json")
    if labels_ok(path):
        return path
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download("HarborYuan/OpenPSG", "psg.json", repo_type="dataset", local_dir=psg_dir)
    except Exception as e:  # noqa: BLE001  no huggingface_hub or no access: plain HTTP instead
        print(f"huggingface_hub download failed ({str(e)[:80]}), using plain HTTP", flush=True)
        fetch(HF_LABELS, path, check=labels_ok)
    if not labels_ok(path):
        sys.exit("could not download data/psg/psg.json, run again")
    return path


def image_lists(labels, n_train, psg_dir):
    d = json.load(open(labels))
    test = set(d["test_image_ids"])
    test_files = sorted({e["file_name"] for e in d["data"] if e["image_id"] in test})
    train = sorted([e for e in d["data"] if e["image_id"] not in test], key=lambda e: e["image_id"])
    random.Random(0).shuffle(train)
    train_files = [e["file_name"] for e in train[:n_train]]
    with open(os.path.join(psg_dir, "train_subset_files.txt"), "w") as f:
        f.writelines(x + "\n" for x in train_files)
    return test_files, sorted(set(train_files))


def full_val(coco_dir):
    """All of COCO val2017 from the official zip (resumable), extracted file by file."""
    z = os.path.join(coco_dir, "val2017.zip")
    if not fetch(f"{COCO_URL}/zips/val2017.zip", z, check=lambda p: zipfile.is_zipfile(p)):
        return False
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if STOP.is_set():
                return False
            out = os.path.join(coco_dir, m.filename)
            if m.is_dir() or (os.path.exists(out) and os.path.getsize(out) == m.file_size):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(m) as src, open(out + ".part", "wb") as dst:
                dst.write(src.read())
            os.replace(out + ".part", out)
    return True


def fetch_images(files, coco_dir, workers, label):
    todo = [f for f in files if not jpeg_ok(os.path.join(coco_dir, f))]
    print(f"{label}: {len(files) - len(todo)}/{len(files)} already valid, fetching {len(todo)}", flush=True)
    done = [0]
    lock = threading.Lock()

    def one(f):
        ok = fetch(f"{COCO_URL}/{f}", os.path.join(coco_dir, f), check=jpeg_ok)
        with lock:
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"  {label}: {done[0]}/{len(todo)}", flush=True)
        return ok

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def report(labels, test_files, train_files, coco_dir, psg_dir):
    bad_test = [f for f in test_files if not jpeg_ok(os.path.join(coco_dir, f))]
    bad_train = [f for f in train_files if not jpeg_ok(os.path.join(coco_dir, f))]
    m = {"labels": labels_ok(labels), "test_images": len(test_files) - len(bad_test), "test_expected": len(test_files),
         "train_images": len(train_files) - len(bad_train), "train_expected": len(train_files),
         "missing": (bad_test + bad_train)[:20]}
    json.dump(m, open(os.path.join(psg_dir, "prepare_status.json"), "w"), indent=1)
    print(f"labels ok: {m['labels']}  test images {m['test_images']}/{m['test_expected']}  "
          f"train images {m['train_images']}/{m['train_expected']}", flush=True)
    return m["labels"] and not bad_test and not bad_train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=care_paths.DATA, help="data folder (default: care_paths.DATA)")
    ap.add_argument("--n_train", type=int, default=6000, help="PSG training entries to use (paper runs: 6000)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max_minutes", type=float, default=None, help="stop cleanly after this many minutes")
    ap.add_argument("--full_val", action="store_true", help="also fetch all of COCO val2017 from the zip")
    ap.add_argument("--check", action="store_true", help="only report, download nothing")
    a = ap.parse_args()

    psg_dir, coco_dir = os.path.join(a.data, "psg"), os.path.join(a.data, "coco")
    if not a.check:  # a check creates nothing
        os.makedirs(psg_dir, exist_ok=True)
        os.makedirs(coco_dir, exist_ok=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: STOP.set())
    if a.max_minutes:
        threading.Timer(a.max_minutes * 60, STOP.set).start()

    labels = os.path.join(psg_dir, "psg.json")
    if a.check and not labels_ok(labels):
        print(f"missing: {labels} | to create: python scripts/prepare_psg.py"); sys.exit(2)
    if a.check:
        digest = sha256(labels)
        print(f"psg.json sha256 {digest}", flush=True)
        if digest != PSG_SHA256:
            print(f"warning: psg.json differs from the copy the paper's runs used (sha256 {PSG_SHA256})", flush=True)
    if not a.check:
        get_labels(psg_dir)
    test_files, train_files = image_lists(labels, a.n_train, psg_dir)
    if not a.check:
        if a.full_val:
            full_val(coco_dir)
        fetch_images(test_files, coco_dir, a.workers, "test (val2017)")
        if not STOP.is_set():
            fetch_images(train_files, coco_dir, a.workers, "train (train2017)")
    complete = report(labels, test_files, train_files, coco_dir, psg_dir)
    if STOP.is_set() and not complete:
        print("stopped early (time limit or signal); run again to continue", flush=True)
    print("COMPLETE" if complete else "INCOMPLETE, run again", flush=True)
    os._exit(0 if complete else 2)  # also ends the time limit timer


if __name__ == "__main__":
    main()

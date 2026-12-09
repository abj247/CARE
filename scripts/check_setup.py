"""Check the installation and the data on a CPU. Loads no model and downloads nothing.

  python scripts/check_setup.py              report, exit code 0
  python scripts/check_setup.py --strict     exit code 1 if something needed for training is missing
  python scripts/check_setup.py --no-checksum    skip the sha256 of psg.json and ade.json (they take a few seconds)

What it looks at:
  - the Python version and the installed packages against the pins of requirements.txt
  - the files that come with the repository (configs, the shipped logs in results/runs)
  - each dataset: its label file, its image folders and how many images they hold
  - the sha256 of psg.json and ade.json against the copies the paper's runs used
  - the folder vLLM may read images from (care_paths.MEDIA_ROOT)
  - the models in the Hugging Face cache
  - the GPUs that nvidia-smi reports
For everything that is missing it prints the command that creates it.
The tables and figures that are rebuilt from the shipped logs need none of the data, models or GPUs.
"""
import argparse
import hashlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import care_paths  # noqa: E402

PYTHON = (3, 11)
CHECKSUMS = {
    "psg": ("psg/psg.json", "d4a8c6df10198fa2a22f56d4c2039aa2b20bdc002db5c0be8ee34a36a06817c1"),
    "ade": ("ade/ade.json", "1af675fb8f696cdc276b9f0c70ebbd00c0e04d7114e3fcc18cae748758a274d1"),
}
# dataset: (label file, [(image folder, images the paper's setup has there)], command)
DATASETS = {
    "psg": ("psg/psg.json", [("coco/val2017", 2170), ("coco/train2017", 5999)], "python scripts/prepare_psg.py"),
    "ade": ("ade/ade.json", [("ade/ADEChallengeData2016/images/training", 20210),
                             ("ade/ADEChallengeData2016/images/validation", 2000)],
            "python scripts/prepare_ade.py --download"),
    "grefcoco": ("grefcoco/grefcoco.json", [("coco/train2014", None)], "python scripts/prepare_grefcoco.py"),
}
MODELS = [("Qwen/Qwen2.5-VL-3B-Instruct", "policy, 3B"), ("Qwen/Qwen2.5-VL-7B-Instruct", "policy, 7B"),
          ("Qwen/Qwen2.5-VL-32B-Instruct-AWQ", "judge"), ("google/owlv2-base-patch16-ensemble", "cheap checker")]
# needed only for training or for the judge server, not for the analysis of the shipped logs
TRAIN_ONLY = {"vllm", "torch", "transformers", "peft", "accelerate", "qwen-vl-utils", "huggingface-hub", "safetensors",
              "openai"}

STATE = {"missing": 0, "warn": 0}


def ok(msg):
    print(f"  ok       {msg}")


def warn(msg):
    STATE["warn"] += 1
    print(f"  warning  {msg}")


def missing(msg, fix=None):
    STATE["missing"] += 1
    print(f"  missing  {msg}" + (f" | to create: {fix}" if fix else ""))


def canon(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def count_images(folder):
    n = 0
    with os.scandir(folder) as it:
        for e in it:
            if e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                n += 1
    return n


def check_python():
    print("Python and packages")
    v = sys.version_info
    if (v.major, v.minor) == PYTHON:
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        warn(f"Python {v.major}.{v.minor}.{v.micro}; the code was tested with Python {PYTHON[0]}.{PYTHON[1]}")
    req = os.path.join(ROOT, "requirements.txt")
    if not os.path.exists(req):
        missing("requirements.txt (part of the repository; restore it from git)")
        return
    install = "uv sync --extra train --extra dev, or pip install -r requirements.txt"
    absent_train = []
    for line in open(req, encoding="utf-8"):
        line = line.split("#")[0].strip()
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if not m:
            continue
        name, want = m.group(1), m.group(2)
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if canon(name) in TRAIN_ONLY:
                absent_train.append(name)
            else:
                missing(f"package {name}=={want}", install)
            continue
        if have == want:
            ok(f"{name} {have}")
        else:
            warn(f"{name} {have} is installed, the tested version is {want}")
    if absent_train:
        missing(f"packages for training: {', '.join(absent_train)} (not needed to rebuild tables and figures "
                "from the shipped logs)", install)


def check_repo():
    print("Files of the repository")
    for rel in ("configs/experiments.json", "configs/paper_runs.json", "results/kl_caps.json", "results/paper_numbers.json"):
        if os.path.exists(os.path.join(ROOT, rel)):
            ok(rel)
        else:
            missing(f"{rel} (part of the repository; restore it from git)")
    n = len(os.listdir(care_paths.SHIPPED_RUNS)) if os.path.isdir(care_paths.SHIPPED_RUNS) else 0
    if n:
        ok(f"results/runs: logs of {n} runs of the paper")
    else:
        missing("results/runs (part of the repository; restore it from git)")
    own = len([d for d in os.listdir(care_paths.RUNS) if os.path.isdir(os.path.join(care_paths.RUNS, d))]) \
        if os.path.isdir(care_paths.RUNS) else 0
    print(f"  info     your own runs: {own} in {care_paths.RUNS}")


def check_data(checksum):
    print(f"Datasets in {care_paths.DATA}")
    for name, (labels, folders, fix) in DATASETS.items():
        path = os.path.join(care_paths.DATA, labels)
        if not os.path.exists(path):
            missing(f"{name}: {labels}", fix)
            continue
        ok(f"{name}: {labels} ({os.path.getsize(path)} bytes)")
        if checksum and name in CHECKSUMS:
            digest = sha256(path)
            if digest == CHECKSUMS[name][1]:
                ok(f"{name}: sha256 equals the copy the paper's runs used")
            else:
                warn(f"{name}: sha256 {digest} differs from the copy the paper's runs used ({CHECKSUMS[name][1]})")
        for folder, expected in folders:
            full = os.path.join(care_paths.DATA, folder)
            if not os.path.isdir(full):
                missing(f"{name}: image folder {folder}", fix)
                continue
            n = count_images(full)
            if n == 0:
                missing(f"{name}: no images in {folder}", fix)
            elif expected and n < expected:
                warn(f"{name}: {folder} holds {n} images, the paper's setup has {expected}; run `{fix}` again")
            else:
                ok(f"{name}: {folder} holds {n} images")


def check_media_root():
    print("Folder vLLM may read images from")
    try:
        ok(f"MEDIA_ROOT = {care_paths.MEDIA_ROOT}")
    except care_paths.MediaRootError as e:
        missing(str(e))


def hub_cache():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def check_models():
    cache = hub_cache()
    print(f"Models in the Hugging Face cache {cache}")
    for repo, what in MODELS:
        snap = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots")
        if os.path.isdir(snap) and os.listdir(snap):
            ok(f"{repo} ({what})")
        else:
            missing(f"{repo} ({what})", "python scripts/download_models.py")


def check_gpus():
    print("GPUs")
    exe = shutil.which("nvidia-smi")
    if not exe:
        warn("nvidia-smi not found. Training needs a GPU; the analysis of the shipped logs does not")
        return
    try:
        out = subprocess.run([exe, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        warn("nvidia-smi did not answer")
        return
    rows = [r for r in out.splitlines() if r.strip()]
    if not rows:
        warn("nvidia-smi reports no GPU")
    for r in rows:
        ok("GPU " + r)
    if rows:
        print("  info     a run with human labels needs one GPU with 40 to 48 GB; a judge run needs a second GPU for the judge")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exit code 1 if anything is missing")
    ap.add_argument("--no-checksum", action="store_true", help="skip the sha256 of the label files")
    a = ap.parse_args()
    check_python()
    check_repo()
    check_data(not a.no_checksum)
    check_media_root()
    check_models()
    check_gpus()
    print(f"\n{STATE['missing']} missing, {STATE['warn']} warnings.")
    if STATE["missing"]:
        print("Missing data, models or training packages do not stop `make test` or `make tables`: those use the shipped logs.")
    sys.exit(1 if a.strict and STATE["missing"] else 0)


if __name__ == "__main__":
    main()

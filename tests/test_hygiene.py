"""Release hygiene: what must not be in the repository, and that the three install files agree.

Text scan of every shipped file (compressed logs are opened), this file left out:
  absolute paths of a machine, e-mail addresses, access tokens, backup files, and names of earlier drafts of the
  code. The names are written below as joined fragments so that this file would pass its own scan.
File rules: no file over 2 MB, the repository under 25 MB, no checkpoints, no dataset images, no symlinks,
  results/ is tracked by git and the run time folders are not.
Requirements: every package a shipped .py file imports is in requirements.txt, every line is pinned, and
  pyproject.toml, uv.lock, requirements.txt and environment.yml describe the same versions.
"""
import ast
import gzip
import os
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ME = pathlib.Path(__file__).resolve()
SKIP_ANYWHERE = {".git", "__pycache__", ".pytest_cache", ".venv", ".ipynb_checkpoints"}
SKIP_AT_ROOT = {"data", "runs", "logs", "figures/out", "results/out"}        # created at run time, git-ignored

MAX_FILE_MB, MAX_REPO_MB = 2, 25
BAD_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".parquet", ".jpg", ".jpeg", ".gif", ".zip", ".tar",
                ".npy", ".npz", ".pkl", ".orig", ".rej", ".swp", ".log", ".out", ".err", ".tex", ".bib", ".sty",
                ".pdf", ".ipynb")
IMAGES_ALLOWED = {"assets/care_method.png"}

J = "".join
PATTERNS = {
    "absolute path": r"/(?:nas|scratch|gpfs|vast|home_shared|Users|home)/[A-Za-z0-9_.$-]+",
    "e-mail address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|edu|net|io|ai|in|de|uk|cn)\b",
    "access token": (r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                     r"|AKIA[0-9A-Z]{16}|BEGIN (?:RSA|OPENSSH|EC|DSA)? ?PRIVATE KEY|xox[abp]-[A-Za-z0-9-]{10,}"),
    "session cookie": r"s%3A|connect\.sid",
    "backup file": r"\.bak\b|\.bak_",
    "old name": "(?i)" + "|".join([J(["au", "dre"]), J(["reward-hacking", "-vlm"]), J(["rh", "vlm"]),
                                   J(["vlm", "-rl"]), J(["vlm", "rl"]), J(["table", "kl"]), J(["fig", "src"]),
                                   J(["bpi", "lot"])]),
    "cluster account": r"--account=(?!YOUR_ACCOUNT)[A-Za-z0-9_-]+",
}
SCAN = re.compile("|".join(f"(?P<p{i}>{p})" if not p.startswith("(?i)") else f"(?P<p{i}>(?i:{p[4:]}))"
                           for i, p in enumerate(PATTERNS.values())))
NAMES = list(PATTERNS)
# Text sampled from the policy during training that looks like a path. It is a model output, not a real path.
MODEL_TEXT = {("results/runs/ade_grptabh10kl_s0/answers.jsonl.gz", "/home/username")}


def walk():
    """os.walk over the shipped part of the repository: no caches, no run time folders."""
    for folder, dirs, names in os.walk(ROOT):
        rel = pathlib.Path(folder).relative_to(ROOT).as_posix()
        dirs[:] = [d for d in dirs if d not in SKIP_ANYWHERE
                   and (d if rel == "." else f"{rel}/{d}") not in SKIP_AT_ROOT]
        yield pathlib.Path(folder), dirs, names


def shipped_files():
    return sorted(folder / n for folder, _, names in walk() for n in names if not n.endswith(".pyc"))


FILES = shipped_files()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def text_of(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", errors="replace") if path.suffix != ".png" else raw.decode("latin-1")


# ---------------------------------------------------------------------------------------------------------------------
# text scan

def test_the_scan_finds_what_it_should():
    samples = {"absolute path": "/" + "nas/someone/project/x.py", "e-mail address": "someone" + "@" + "example.com",
               "access token": "hf" + "_" + "a" * 24, "session cookie": "s%" + "3A", "backup file": "train.py" + ".bak",
               "old name": J(["Au", "DRE"]), "cluster account": "#SBATCH --account" + "=abc_123"}
    for name, sample in samples.items():
        m = SCAN.search(sample)
        assert m and NAMES[int(m.lastgroup[1:])] == name, name
    for fine in ("#SBATCH --account=YOUR_ACCOUNT", "http://localhost:8011/v1", "data/coco/val2017/000000300341.jpg",
                 "results/runs/psg_weak_s0/eval.jsonl", "/path/to/model/cache", "pkg @ 1.0"):
        assert not SCAN.search(fine), fine


def test_no_private_text_in_any_file():
    hits = []
    for path in FILES:
        if path == ME:
            continue
        for m in SCAN.finditer(rel(path)):
            hits.append(f"{rel(path)}: file name: {NAMES[int(m.lastgroup[1:])]}")
        text = text_of(path)
        for m in SCAN.finditer(text):
            if (rel(path), m.group(0)) in MODEL_TEXT:
                continue
            line = text.count("\n", 0, m.start()) + 1
            hits.append(f"{rel(path)}:{line}: {NAMES[int(m.lastgroup[1:])]}: {m.group(0)[:60]!r}")
            if len(hits) > 40:
                break
    assert not hits, f"{len(hits)} hit(s):\n  " + "\n  ".join(hits[:40])


def test_slurm_template_has_placeholders_only():
    text = (ROOT / "scripts" / "slurm" / "care_job.sbatch").read_text(encoding="utf-8")
    assert "--account=YOUR_ACCOUNT" in text
    assert not re.search(r"^#SBATCH --(nodelist|constraint|qos|reservation)", text, re.M)


# ---------------------------------------------------------------------------------------------------------------------
# files

def test_file_sizes():
    sizes = {rel(p): p.stat().st_size for p in FILES}
    big = {k: round(v / 2**20, 2) for k, v in sizes.items() if v > MAX_FILE_MB * 2**20}
    assert not big, f"files over {MAX_FILE_MB} MB: {big}"
    total = sum(sizes.values()) / 2**20
    assert total < MAX_REPO_MB, f"the repository is {total:.1f} MB"


def test_no_checkpoints_images_or_stray_files():
    bad = [rel(p) for p in FILES if p.name.lower().endswith(BAD_SUFFIXES) or ".bak" in p.name]
    assert not bad, bad
    images = {rel(p) for p in FILES if p.suffix.lower() in (".png", ".webp", ".bmp", ".tif", ".tiff", ".svg")}
    assert images <= IMAGES_ALLOWED, f"images outside the allowed list: {sorted(images - IMAGES_ALLOWED)}"
    stray = [rel(p) for p in FILES if p.name in ("run_info.json", "state.pt", ".env", ".DS_Store", "nohup.out")
             or "adapter" in p.name or "/ckpt/" in "/" + rel(p)]
    assert not stray, stray


def test_no_symlinks():
    links = [rel(folder / n) for folder, dirs, names in walk() for n in dirs + names if (folder / n).is_symlink()]
    assert not links, links


def test_gitignore():
    lines = [x.strip() for x in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    for needed in ("/data/", "/runs/", "/logs/", "/figures/out/", "/results/out/", "__pycache__/", "*.safetensors",
                   "*.pt", "**/ckpt/", ".venv/"):
        assert needed in lines, f".gitignore lacks {needed}"
    for forbidden in ("results/", "/results/", "results", "uv.lock", "docs/", "tests/", "figures/", "/figures/"):
        assert forbidden not in lines, f".gitignore ignores {forbidden}"
    if "*.lock" in lines:
        assert "!uv.lock" in lines and lines.index("!uv.lock") > lines.index("*.lock")


def test_top_level_layout():
    for name in ("LICENSE", "Makefile", "pyproject.toml", "uv.lock", "requirements.txt", "requirements-cpu.txt", "requirements-lock.txt",
                 "environment.yml", "pytest.ini", ".gitignore", "care_paths.py", "assets/care_method.png",
                 "configs/experiments.json", "configs/paper_runs.json", "docs/RUNS.md", "results/NOTICE.md",
                 "results/README.md", "results/paper_numbers.json"):
        assert (ROOT / name).is_file(), f"{name} is missing"
    for name in ("data", "runs", "logs", "figures/out", "results/out"):
        assert name in SKIP_AT_ROOT
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("MIT License") and "The CARE authors" in licence


# ---------------------------------------------------------------------------------------------------------------------
# requirements

IMPORT_TO_PACKAGE = {"PIL": "pillow", "sklearn": "scikit-learn", "qwen_vl_utils": "qwen-vl-utils", "yaml": "pyyaml",
                     "cv2": "opencv-python-headless"}


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            assert re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line), f"{path.name}: not pinned with ==: {line}"
            name, version = line.split("==")
            out[norm(name)] = version
    return out


def local_modules():
    names = {p.stem for p in ROOT.rglob("*.py") if not (set(p.relative_to(ROOT).parts) & SKIP_ANYWHERE)}
    return names | {p.name for p in ROOT.iterdir() if p.is_dir()}


def third_party_imports():
    local, std, found = local_modules(), set(sys.stdlib_module_names), {}
    for path in FILES:
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            for m in mods:
                top = m.split(".")[0]
                if top not in std and top not in local:
                    found.setdefault(norm(IMPORT_TO_PACKAGE.get(top, top)), set()).add(rel(path))
    return found


def test_requirements_are_pinned_and_cover_every_import():
    req = pins(ROOT / "requirements.txt")
    assert len(req) >= 12
    missing = {pkg: sorted(where)[:3] for pkg, where in third_party_imports().items() if pkg not in req}
    assert not missing, f"imported but not in requirements.txt: {missing}"


def test_lock_file_of_the_tested_environment():
    text = (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    assert "file://" not in text and " @ " not in text and "-e " not in text
    lock = pins(ROOT / "requirements-lock.txt")
    req = pins(ROOT / "requirements.txt")
    different = {k: (v, lock[k]) for k, v in req.items() if k in lock and lock[k] != v}
    assert not different, f"requirements.txt differs from requirements-lock.txt: {different}"
    assert {"torch", "vllm", "transformers", "peft", "numpy"} <= set(lock)


def test_pyproject_uv_lock_and_requirements_agree():
    import tomllib
    req = pins(ROOT / "requirements.txt")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "care"
    assert "3.11" in project["requires-python"]
    declared = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        declared += extra
    assert {"train", "judge", "dev"} <= set(project["optional-dependencies"])
    py = {}
    for spec in declared:
        assert "==" in spec, f"pyproject.toml: not pinned: {spec}"
        name, version = spec.split("==")
        assert py.setdefault(norm(name), version) == version, f"pyproject.toml pins {name} twice, differently"
    assert py == req, {k: (py.get(k), req.get(k)) for k in set(py) | set(req) if py.get(k) != req.get(k)}
    locked = {norm(p["name"]): p["version"]
              for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]}
    different = {k: (v, locked.get(k)) for k, v in req.items() if locked.get(k) != v}
    assert not different, f"uv.lock differs from requirements.txt: {different}"


def test_cpu_requirements_are_the_base_and_dev_pins():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    want = dict(spec.split("==") for spec in project["dependencies"] + project["optional-dependencies"]["dev"])
    assert pins(ROOT / "requirements-cpu.txt") == {norm(k): v for k, v in want.items()}


def test_conda_file_installs_the_same_pins():
    text = (ROOT / "environment.yml").read_text(encoding="utf-8")
    assert "python=3.11" in text and "-r requirements.txt" in text
    assert "prefix:" not in text

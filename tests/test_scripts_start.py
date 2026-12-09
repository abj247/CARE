"""Every script starts, from any working directory, and the commands printed in the docs exist.

All commands run on a CPU with an empty runs folder and an empty data folder, so only the logs shipped in
results/runs are available. Outputs go to a temporary folder.

What is checked
  1. `--help` of every script in scripts/, analysis/ and figures/ works from the repository root and from
     another working directory.
  2. Scripts whose inputs are shipped run to the end: Tables 1 to 3, Supp. Table S2, the judge-call saving,
     Fig. 4 and the supplement figures that need no images.
  3. Scripts that need gRefCOCO runs or dataset images stop with exit code 2 and one line that names what is
     missing and how to create it. No traceback.
  4. Nothing is downloaded and nothing is written into the repository.
  5. docs/RUNS.md equals the output of `python scripts/launch.py list --markdown`.
  6. The commands shown in README.md and the other docs: launcher commands pass a dry run, other scripts exist
     and know every flag the command uses, shell scripts parse, make targets exist.
"""
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "data", "runs", "logs", "out"}

SCRIPTS = sorted(p.relative_to(ROOT).as_posix()
                 for d in ("scripts", "analysis", "figures") for p in (ROOT / d).glob("*.py")
                 if p.name not in ("__init__.py", "common.py"))

# script, arguments, takes --out
RUNS_FROM_SHIPPED_LOGS = [
    ("analysis/make_tables.py", ["--table", "all", "--check"], True),
    ("analysis/hack_metrics.py", ["--check"], True),
    ("analysis/care_checks.py", ["--check"], True),
    ("analysis/judge_calls.py", ["--check"], False),
    ("figures/make_fig4_time.py", [], True),
    ("figures/make_supp_figs.py", ["dynamics"], True),
]
# script, arguments, a word the one-line message must contain
NEEDS_MORE = [
    ("analysis/supp_gref.py", [], "gtk3_kl1_s0"),
    ("analysis/supp_gref_errors.py", [], "gc3_"),
    ("analysis/supp_gref_judge.py", [], "gtk3j_kl1"),
    ("analysis/kl_cap_check.py", [], "gtk3_klmeasure_s0"),
    ("analysis/grefcoco_hacking.py", ["score"], "gc3"),
    ("analysis/grefcoco_hacking.py", ["gen"], "gc3"),
    ("figures/make_fig1_teaser.py", [], "psg.json"),
    ("figures/make_fig3_qual.py", [], "psg.json"),
    ("figures/make_fig3_gref.py", [], "gc3_weak_s0"),
    ("figures/make_supp_calib_gref.py", [], "gtk3_kl1_s0"),
    ("figures/make_supp_gref_figs.py", [], "gc3_weak_s0"),
    ("scripts/prepare_psg.py", ["--check"], "psg.json"),
    ("scripts/prepare_grefcoco.py", ["--check"], "grefcoco.json"),
]
DOCS = [p for p in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "scripts" / "slurm" / "README.md",
                    ROOT / "results" / "README.md", ROOT / "results" / "NOTICE.md"] if p.exists()]
GENERATED_DOCS = {"docs/RUNS.md"}     # checked against the launcher as a whole, not command by command


def tree():
    out = set()
    for folder, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        out |= {os.path.join(folder, n) for n in names if not n.endswith(".pyc")}
    return out


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """Empty runs and data folders, an output folder, another working directory. Checks point 4 at the end."""
    base = tmp_path_factory.mktemp("start")
    box = {k: base / k for k in ("runs", "data", "out", "cwd", "mpl")}
    for p in box.values():
        p.mkdir()
    before = tree()
    yield box
    assert not list(box["data"].iterdir()), "a script wrote into the data folder (a download?)"
    assert not list(box["runs"].iterdir()), "a script wrote into the runs folder"
    new = sorted(os.path.relpath(p, ROOT) for p in tree() - before)
    assert not new, f"scripts wrote into the repository: {new[:10]}"


def run(sandbox, argv, cwd=None, timeout=600):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", HF_HUB_OFFLINE="1",
               CARE_RUNS=str(sandbox["runs"]), CARE_DATA=str(sandbox["data"]), MPLCONFIGDIR=str(sandbox["mpl"]))
    for k in ("CARE_MEDIA_ROOT", "CARE_LOGS", "CARE_LOCAL"):
        env.pop(k, None)
    p = subprocess.run([str(a) for a in argv], cwd=str(cwd or ROOT), env=env, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def py(sandbox, rel, *args, cwd=None):
    return run(sandbox, [sys.executable, ROOT / rel, *args], cwd=cwd)


def where(sandbox, name):
    return ROOT if name == "root" else sandbox["cwd"]


# ---------------------------------------------------------------------------------------------------------------------
# 1. --help

def test_script_list_is_complete():
    for rel in ("scripts/launch.py", "scripts/check_setup.py", "scripts/kl_median.py", "scripts/prepare_ade.py",
                "analysis/make_tables.py", "analysis/hack_metrics.py", "analysis/care_checks.py",
                "analysis/judge_calls.py", "analysis/grefcoco_hacking.py", "figures/make_fig1_teaser.py",
                "figures/make_fig3_qual.py", "figures/make_fig3_gref.py", "figures/make_fig4_time.py",
                "figures/make_supp_figs.py", "figures/make_supp_calib_gref.py", "figures/make_supp_gref_figs.py"):
        assert rel in SCRIPTS, f"{rel} is missing"


@pytest.mark.parametrize("cwd", ["root", "elsewhere"])
@pytest.mark.parametrize("rel", SCRIPTS)
def test_help(rel, cwd, sandbox):
    code, out, err = py(sandbox, rel, "--help", cwd=where(sandbox, cwd))
    assert code == 0, err[-1500:]
    assert "Traceback" not in out + err
    assert len(out.strip()) > 40, f"{rel} --help prints nothing useful"


# ---------------------------------------------------------------------------------------------------------------------
# 2. scripts that run from the shipped logs

@pytest.mark.parametrize("cwd", ["root", "elsewhere"])
@pytest.mark.parametrize("rel,args,has_out", RUNS_FROM_SHIPPED_LOGS, ids=[r for r, _, _ in RUNS_FROM_SHIPPED_LOGS])
def test_runs_from_shipped_logs(rel, args, has_out, cwd, sandbox):
    out_dir = sandbox["out"] / (cwd + "_" + pathlib.Path(rel).stem)
    more = ["--out", out_dir] if has_out else []
    code, out, err = py(sandbox, rel, *args, *more, cwd=where(sandbox, cwd))
    assert code == 0, (out + err)[-2000:]
    assert "Traceback" not in out + err
    if has_out:
        assert any(out_dir.iterdir()), f"{rel} wrote nothing to --out"
    assert not list(sandbox["cwd"].iterdir()), f"{rel} wrote into the working directory"


def test_check_setup(sandbox):
    for cwd in ("root", "elsewhere"):
        code, out, err = py(sandbox, "scripts/check_setup.py", cwd=where(sandbox, cwd))
        assert code == 0, (out + err)[-2000:]
        assert "Traceback" not in out + err
        assert "missing" in out.lower()


# ---------------------------------------------------------------------------------------------------------------------
# 3. scripts that need runs or data that are not shipped

@pytest.mark.parametrize("cwd", ["root", "elsewhere"])
@pytest.mark.parametrize("rel,args,word", NEEDS_MORE, ids=[" ".join([r, *a]) for r, a, _ in NEEDS_MORE])
def test_missing_input_is_one_clear_line(rel, args, word, cwd, sandbox):
    code, out, err = py(sandbox, rel, *args, "--out", sandbox["out"] / "none", cwd=where(sandbox, cwd)) \
        if rel.startswith("figures/") else py(sandbox, rel, *args, cwd=where(sandbox, cwd))
    text = out + err
    assert code == 2, f"exit code {code}: {text[-1500:]}"
    assert "Traceback" not in text
    lines = [x for x in text.splitlines() if x.strip()]
    assert len(lines) == 1, text
    assert "missing" in lines[0] and word in lines[0], lines[0]
    assert "python scripts/" in lines[0], "the line does not say how to create what is missing: " + lines[0]


# ---------------------------------------------------------------------------------------------------------------------
# 5. docs/RUNS.md

def test_runs_doc_is_current(sandbox):
    doc = ROOT / "docs" / "RUNS.md"
    assert doc.exists(), "docs/RUNS.md is missing: make runs-doc"
    code, out, err = py(sandbox, "scripts/launch.py", "list", "--markdown")
    assert code == 0, err
    assert doc.read_text(encoding="utf-8") == out, "docs/RUNS.md is out of date: make runs-doc"


# ---------------------------------------------------------------------------------------------------------------------
# 6. commands shown in the docs

PLACEHOLDER = re.compile(r"[<>\[\]{}|]|\.\.\.|…|\bNAME\b|\bRUN_NAME\b|\$\(|\$[A-Za-z{]")
LAUNCH_RUNS = ("run", "paper", "name", "reeval", "kappa")


def doc_commands(path):
    """Command lines of a markdown file: lines of fenced blocks, and inline code that starts like a command."""
    text = path.read_text(encoding="utf-8")
    found, fenced, pending = [], False, ""
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced, pending = not fenced, ""
            continue
        if fenced:
            line = pending + line.strip()
            if line.endswith("\\"):
                pending = line[:-1] + " "
                continue
            pending = ""
            found.append(line)
        else:
            found += re.findall(r"`([^`]+)`", line)
    out = []
    for cmd in found:
        cmd = re.sub(r"^\$\s+", "", cmd.strip())
        inner = re.search(r'CARE_LAUNCH_ARGS="([^"$]+)"', cmd)
        if cmd.startswith("sbatch") and inner:
            cmd = "python scripts/launch.py " + inner.group(1)
        cmd = re.sub(r"^((uv run|[A-Z_][A-Z0-9_]*=\S+)\s+)+", "", cmd)
        if re.match(r"(python|bash) (scripts|analysis|figures|rl|rl_grefcoco)/|make [a-z]", cmd):
            out.append(cmd)
    return sorted(set(out))


def help_text(sandbox, rel, first, cache={}):
    key = (rel, first)
    if key not in cache:
        text = ""
        for args in ([first, "--help"] if first else None, ["--help"]):
            if args:
                code, out, err = py(sandbox, rel, *args)
                text += out if code == 0 else ""
        cache[key] = text
    return cache[key]


def check_command(sandbox, cmd):
    """Returns None if the command is fine, else what is wrong with it."""
    if PLACEHOLDER.search(cmd):
        return None                                   # a pattern for the reader, not a command to run
    try:
        tok = shlex.split(cmd, comments=True)
    except ValueError as e:
        return f"cannot be split: {e}"
    if tok[0] == "make":
        targets = re.findall(r"^([a-z][a-z-]*):", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)
        bad = [t for t in tok[1:] if "=" not in t and t not in targets]
        return f"no make target {bad}" if bad else None
    rel, args = tok[1], tok[2:]
    if not (ROOT / rel).is_file():
        return f"{rel} does not exist"
    if tok[0] == "bash":
        if shutil.which("bash") is None:
            return None
        code, out, err = run(sandbox, ["bash", "-n", ROOT / rel])
        return err if code else None
    flags = [a.split("=")[0] for a in args if a.startswith("--") and a != "--help"]
    if rel == "scripts/launch.py":
        if not args:
            return None
        if args[0] in LAUNCH_RUNS and "--dry-run" not in args and "--json" not in args:
            args = args + ["--dry-run"]
        code, out, err = py(sandbox, rel, *args)
        return None if code == 0 else f"exit code {code}: {(out + err)[-600:]}"
    if rel.startswith(("rl/", "rl_grefcoco/")):       # the trainers need torch; read their flags from the source
        src = (ROOT / ("rl_grefcoco/train.py" if rel.startswith("rl_grefcoco/") else rel)).read_text(encoding="utf-8")
        bad = [f for f in flags if f'"{f}"' not in src]
        return f"{rel} has no flag {bad}" if bad else None
    first = args[0] if args and not args[0].startswith("-") and "/" not in args[0] and "." not in args[0] else None
    text = help_text(sandbox, rel, first)
    if not text:
        return f"{rel} --help fails"
    bad = [f for f in flags if not re.search(re.escape(f) + r"\b", text)]
    return f"{rel} --help does not know {bad}" if bad else None


def test_docs_exist():
    names = {p.relative_to(ROOT).as_posix() for p in DOCS}
    assert {"docs/RUNS.md", "results/README.md", "scripts/slurm/README.md"} <= names


def test_readme_and_provenance_exist():
    for name in ("README.md", "docs/PROVENANCE.md"):
        assert (ROOT / name).is_file(), f"{name} is missing"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "assets/care_method.png" in readme, "README.md does not show the method figure"
    cmds = [c for c in doc_commands(ROOT / "README.md") if not PLACEHOLDER.search(c)]
    assert len(cmds) >= 15, f"README.md shows only {len(cmds)} commands that can be checked"


def test_the_command_check_finds_broken_commands(sandbox):
    broken = ["python scripts/launch.py run --dataset psg --model 3b --method no_such_method --seed 0",
              "python scripts/launch.py name no_such_run_s0",
              "python analysis/make_tables.py --no-such-flag",
              "python analysis/no_such_script.py --check",
              "python rl/train.py --task psg --no_such_flag 1",
              "bash scripts/no_such_script.sh",
              "make no-such-target"]
    for cmd in broken:
        assert check_command(sandbox, cmd), f"not reported as broken: {cmd}"
    fine = ["python scripts/launch.py run --dataset psg --model 3b --method care --seed 0",
            "python analysis/make_tables.py --table main --check",
            "python analysis/grefcoco_hacking.py score --prefix gc3",
            "python scripts/kl_median.py runs/klmeas_psg/train.jsonl --min_step 2",
            "python rl/train.py --help",
            "python rl_grefcoco/train_offload.py --task grefcoco --kl_every 1",
            "bash scripts/serve_judge.sh",
            "make tables"]
    for cmd in fine:
        assert check_command(sandbox, cmd) is None, f"{cmd}: {check_command(sandbox, cmd)}"
    assert doc_commands(ROOT / "scripts" / "slurm" / "README.md"), "no command found in scripts/slurm/README.md"


@pytest.mark.parametrize("doc", [p for p in DOCS if p.relative_to(ROOT).as_posix() not in GENERATED_DOCS],
                         ids=lambda p: p.relative_to(ROOT).as_posix())
def test_commands_in_docs(doc, sandbox):
    problems = []
    for cmd in doc_commands(doc):
        what = check_command(sandbox, cmd)
        if what:
            problems.append(f"{cmd}\n      {what}")
    assert not problems, f"{doc.relative_to(ROOT)}: {len(problems)} command(s) do not work:\n  " + "\n  ".join(problems)


def test_makefile_commands(sandbox):
    """Every python command of the Makefile names a script that exists and flags that the script knows."""
    lines = [x.strip().replace("$(PYTHON)", "python") for x in (ROOT / "Makefile").read_text().splitlines()
             if x.startswith("\t$(PYTHON) ") and "-m pytest" not in x]
    assert len(lines) >= 7
    for cmd in lines:
        cmd = cmd.split(" > ")[0]
        assert check_command(sandbox, cmd) is None, cmd

"""Every file parses, the CPU modules import, and the two trainers offer the flags the launcher sends.

What is checked
  1. Every .py file of the repository compiles, and every shell script passes `bash -n`.
  2. The modules that need no GPU import in a fresh interpreter, and importing them loads neither torch nor
     vLLM. The analysis and figure scripts rely on this: they import verifier.psg and rl.audit on a laptop.
  3. The argument parser of each trainer, read from the trainer source (so torch is not needed): --task is
     limited to the datasets of the paper, and the flags of the paper's methods exist.
  4. With torch installed: the trainers import without loading vLLM, and `--help` works. Skipped without torch.
"""
import argparse
import ast
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from conftest import needs_torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "data", "runs", "logs", "out", "node_modules"}

CPU_MODULES = ["care_paths", "policy.prompt", "rl.audit", "verifier.psg", "verifier.grefcoco", "verifier.checks",
               "verifier.metrics", "verifier.parse", "verifier.verifiers", "analysis.common"]
LISTING, GROUNDING = "rl/train.py", "rl_grefcoco/train.py"
TASKS = {LISTING: ["psg", "ade"], GROUNDING: ["grefcoco"]}
FLAGS = {
    LISTING: ["--task", "--reward", "--adaptive_rule", "--audit_p", "--select", "--labeled_only", "--kl_cap",
              "--table_halflife", "--kl_sample", "--kl_halvings", "--kv_cache_gb", "--eval_t1", "--offload",
              "--strong_src", "--judge_url", "--exact_invalid", "--nobox_exact", "--rep_feats", "--resume",
              "--eval_only", "--name", "--seed", "--steps"],
    GROUNDING: ["--task", "--reward", "--adaptive_rule", "--audit_p", "--select", "--labeled_only", "--kl_cap",
                "--table_halflife", "--kl_every", "--nobox_rule", "--train_frac", "--judge_tries", "--eval_t1",
                "--strong_src", "--judge_url", "--rep_feats", "--resume", "--name", "--seed", "--steps"],
}


def files(suffix):
    out = []
    for folder, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        out += [pathlib.Path(folder) / n for n in names if n.endswith(suffix)]
    return sorted(out)


def child_env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def trainer_parser(rel):
    """The ArgumentParser the trainer builds in get_args(). Only that function is compiled, so no torch."""
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args")
    made = []

    class Recorder(argparse.ArgumentParser):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    fake = argparse.Namespace(**{k: getattr(argparse, k) for k in dir(argparse) if not k.startswith("__")})
    fake.ArgumentParser = Recorder
    ns = {"argparse": fake}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), rel, "exec"), ns)
    old = sys.argv
    sys.argv = [rel]
    try:
        ns["get_args"]()
    finally:
        sys.argv = old
    assert made, f"{rel}: get_args() builds no ArgumentParser"
    return made[0]


def options(parser):
    return {s: a for a in parser._actions for s in a.option_strings}


# ---------------------------------------------------------------------------------------------------------------------
# 1. syntax

def test_there_are_files_to_check():
    names = {p.relative_to(ROOT).as_posix() for p in files(".py")}
    for rel in ("care_paths.py", LISTING, GROUNDING, "rl_grefcoco/train_offload.py", "rl_grefcoco/judge_guard.py",
                "rl/audit.py", "verifier/psg.py", "verifier/grefcoco.py", "scripts/launch.py",
                "analysis/make_tables.py", "figures/make_fig4_time.py"):
        assert rel in names, f"{rel} is missing"


@pytest.mark.parametrize("path", files(".py"), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_python_file_compiles(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


@pytest.mark.parametrize("path", files(".sh") + files(".sbatch"), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_shell_script_parses(path):
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    p = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


# ---------------------------------------------------------------------------------------------------------------------
# 2. CPU imports

def test_cpu_modules_import_without_torch_and_vllm():
    code = ("import importlib, sys\n"
            f"for m in {CPU_MODULES!r}:\n"
            "    importlib.import_module(m)\n"
            "heavy = [m for m in ('torch', 'vllm', 'transformers', 'peft') if m in sys.modules]\n"
            "print('HEAVY', heavy)\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=child_env(), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "HEAVY []" in p.stdout, p.stdout


def test_paths_module_needs_only_the_standard_library():
    code = ("import sys\n"
            "before = set(sys.modules)\n"
            "import care_paths\n"
            "third = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in ('numpy', 'scipy', 'sklearn'))\n"
            "print('THIRD', third)\n")
    p = subprocess.run([sys.executable, "-S", "-c", code], cwd=str(ROOT), env=child_env(), capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr
    assert "THIRD []" in p.stdout, p.stdout


# ---------------------------------------------------------------------------------------------------------------------
# 3. the trainers' argument parsers, read from the source

@pytest.mark.parametrize("rel", [LISTING, GROUNDING])
def test_trainer_task_is_limited_to_the_paper(rel):
    task = options(trainer_parser(rel))["--task"]
    assert list(task.choices) == TASKS[rel]
    assert task.default == TASKS[rel][0]


@pytest.mark.parametrize("rel", [LISTING, GROUNDING])
def test_trainer_has_the_flags_of_the_paper(rel):
    have = options(trainer_parser(rel))
    missing = [f for f in FLAGS[rel] if f not in have]
    assert not missing, f"{rel} has no {missing}"


def test_trainer_rules_of_the_paper_are_offered():
    for rel in (LISTING, GROUNDING):
        have = options(trainer_parser(rel))
        assert {"weak", "strong", "audit_adaptive"} <= set(have["--reward"].choices), rel
        rule = have["--adaptive_rule"]
        if rule.choices is not None:
            assert {"substitute", "ipw", "table"} <= set(rule.choices), rel
        assert {"labels", "judge"} <= set(have["--strong_src"].choices), rel


def test_wrappers_start_the_trainer_next_to_them():
    for rel in ("rl_grefcoco/train_offload.py", "rl_grefcoco/judge_guard.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "runpy.run_path" in src and '"train.py"' in src, rel
    assert (ROOT / "rl_grefcoco" / "train.py").exists()


# ---------------------------------------------------------------------------------------------------------------------
# 4. with torch

@needs_torch
@pytest.mark.parametrize("module", ["rl.train", "rl_grefcoco.train"])
def test_trainer_imports_without_vllm(module):
    code = (f"import sys, {module}\n"
            "print('VLLM', 'vllm' in sys.modules)\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=child_env(), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "VLLM False" in p.stdout, p.stdout


@needs_torch
@pytest.mark.parametrize("rel", [LISTING, GROUNDING])
def test_trainer_help(rel, tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / rel), "--help"], cwd=str(tmp_path), env=child_env(),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    for flag in FLAGS[rel]:
        assert flag in p.stdout, f"{rel} --help does not show {flag}"
    assert "{" + ",".join(TASKS[rel]) + "}" in p.stdout

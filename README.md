# CARE: Calibrated Audit Reward against Reward Hacking in Cost-Efficient Vision-Language Model Post-Training

Code and run logs to reproduce the experiments, tables and figures of the paper.

## Brief

Vision-language models are post-trained with reinforcement learning against a checker.
A cheap checker (an object detector) can score every answer, but it verifies only part of an answer.
The policy learns to hack it, for example by listing one safe object and leaving out the rest.
A strong checker (complete human labels or a large VLM judge) verifies the whole answer, but it costs too much to run on every answer.

CARE audits a random 10% of the images of each training step with the strong checker.
Every answer is rewarded with an estimate `g` of its strong score, read from a calibration table of past audits.
On audited images the estimate is corrected by the audited error, scaled by `1/p`:

```
r = g + (Z / p) * (s - g)        g = T_t(c)
```

Here `c` is the cheap score, `s` the strong score, `Z` the audit coin of the image and `p = 0.1` the audit rate.
The reward is unbiased for the strong score for any estimate, so hacking the cheap checker gains nothing on average.
A closer estimate gives a lower variance, and a per-step KL cap keeps past audits representative of the current policy.
With 10% audits CARE closes 69% of the gap between cheap-only training and full verification, on average over five settings.

<p align="center">
  <img src="assets/care_method.png" width="420" alt="The CARE training loop: the policy samples K answers, the cheap checker scores all of them, the strong checker audits 10% of the images, the calibration table turns the cheap score into an estimate g, the CARE reward feeds an RLOO update, and a per-step KL cap follows.">
</p>

## Repository layout

```
CARE/
├── README.md                     this file
├── LICENSE                       MIT licence of the code
├── pyproject.toml                uv project file: pinned dependencies, extras train, judge, dev
├── uv.lock                       uv lock file, every package pinned
├── environment.yml               conda alternative (installs requirements.txt)
├── requirements.txt              pip alternative, the same direct pins as pyproject.toml
├── requirements-cpu.txt          pip, CPU checks only: the six packages the tests, tables and figures need
├── requirements-lock.txt         full environment of the paper's PSG and ADE20K runs, for an exact reinstall
├── pytest.ini                    test settings
├── Makefile                      CPU checks: make test, dry-run, tables, figures, check
├── .gitignore                    ignores data/, runs/, logs/, output folders, checkpoints
├── care_paths.py                 the one place for folders: DATA, RUNS, LOGS, MEDIA_ROOT
├── assets/
│   └── care_method.png           the method figure shown above (Fig. 2 of the paper)
├── configs/
│   ├── experiments.json          flag blocks: common flags, model and memory profiles, methods, judge
│   └── paper_runs.json           every run of the paper: name, seeds, steps, flags as run, table cells
├── policy/
│   ├── __init__.py
│   └── prompt.py                 model ids and prompt helpers imported by both trainers
├── rl/
│   ├── __init__.py
│   ├── audit.py                  audit selector and the calibration table (Eq. 8)
│   └── train.py                  trainer for object listing (PSG, ADE20K): rewards, RLOO update, KL cap
├── rl_grefcoco/
│   ├── __init__.py
│   ├── train.py                  trainer for phrase grounding (gRefCOCO), a fork of rl/train.py
│   ├── train_offload.py          wrapper for the 7B gRefCOCO runs: policy in CPU memory outside the gradient step
│   └── judge_guard.py            retries for judge calls, installed by train_offload.py for judge runs
├── verifier/
│   ├── __init__.py
│   ├── psg.py                    object listing: prompt, parser, cheap checker (OWLv2), strong score, judge
│   ├── grefcoco.py               phrase grounding: prompt, parser, cheap checker, strong score, judge
│   ├── checks.py                 helper of an older synthetic task, imported by the trainers, not used by the paper
│   ├── metrics.py                same
│   ├── parse.py                  same
│   └── verifiers.py              same
├── scripts/
│   ├── launch.py                 the launcher: one entry for all datasets, methods and paper items
│   ├── train.sh                  short form of launch.py run
│   ├── serve_judge.sh            serves the 32B judge with vLLM
│   ├── kl_median.py              KL cap from a measurement run (median KL per step)
│   ├── prepare_psg.py            downloads PSG labels and the COCO images it needs
│   ├── prepare_ade.py            downloads ADE20K, verifies checksums, builds ade.json
│   ├── prepare_grefcoco.py       downloads gRefCOCO labels and photos, builds grefcoco.json
│   ├── download_models.py        downloads the two policies, the judge and OWLv2
│   ├── check_setup.py            CPU check of packages, data, models and GPUs
│   └── slurm/
│       ├── README.md             how to submit runs with Slurm, wall times
│       └── care_job.sbatch       job template that calls launch.py
├── analysis/
│   ├── __init__.py
│   ├── common.py                 run lookup (your runs first, then shipped logs), readers, formatting
│   ├── make_tables.py            Tables 2 and 3, gain recovered
│   ├── hack_metrics.py           Table 1 (NRFR, WR, ROG) from per-image evaluation rows
│   ├── care_checks.py            Supp. Table S2 (PSG, ADE20K), noise ratio, KL cap statistics
│   ├── judge_calls.py            judge calls per step and the 89.7% saving
│   ├── grefcoco_hacking.py       Table 1 on gRefCOCO as in the paper (regenerates answers on a GPU)
│   ├── supp_gref.py              Supp. Table S2, gRefCOCO row
│   ├── supp_gref_errors.py       Supp. Table S3, gRefCOCO columns
│   ├── supp_gref_judge.py        judge against labels on gRefCOCO (supplement text)
│   └── kl_cap_check.py           KL cap audit on gRefCOCO runs
├── figures/
│   ├── make_fig1_teaser.py       Fig. 1
│   ├── fig1_photo_scores.json    cached scores printed under the two photos of Fig. 1
│   ├── make_fig3_qual.py         Fig. 3, PSG and ADE20K panels
│   ├── make_fig3_gref.py         Fig. 3, gRefCOCO panel
│   ├── make_fig4_time.py         Fig. 4
│   ├── make_supp_figs.py         Supp. Figs. S1 to S4 and Table S3, PSG and ADE20K
│   ├── make_supp_calib_gref.py   Supp. Fig. S1, gRefCOCO strip
│   └── make_supp_gref_figs.py    Supp. Figs. S2 to S4, gRefCOCO panels
├── results/
│   ├── README.md                 what each shipped file is and which paper cell it backs
│   ├── NOTICE.md                 source and terms of third-party material
│   ├── paper_numbers.json        every table number of the paper with a provenance class
│   ├── kl_caps.json              the KL cap of each dataset and model size
│   ├── fig4_time.data.json       the 12 bars of Fig. 4, split into components
│   ├── labels_mini/
│   │   ├── psg_mini.json         labels of 40 held-out PSG images (for Supp. Table S3 without data/)
│   │   └── ade_mini.json         labels of 40 held-out ADE20K images
│   ├── expected/
│   │   ├── care_checks.md        expected output of analysis/care_checks.py
│   │   ├── care_checks.json      same, as numbers
│   │   ├── hack_metrics.json     expected per-run values of analysis/hack_metrics.py
│   │   └── supp_qual.json        expected numbers of figures/make_supp_figs.py
│   └── runs/                     logs of 75 paper runs, one folder per run (about 15 MB, no checkpoints)
├── docs/
│   ├── RUNS.md                   every paper run: name, method, seed, exact command, log shipped or not
│   └── PROVENANCE.md             which numbers are rebuilt from shipped logs and which are reference numbers
└── tests/
    ├── conftest.py               shared fixtures, CPU only
    ├── data/source_args/adej_grptabh10kl_s0.json   recorded flags of one run whose log is not shipped
    ├── test_compile_and_imports.py   every file parses, modules import, trainer flags exist
    ├── test_paths.py                 care_paths defaults, overrides and the MEDIA_ROOT guard
    ├── test_care_table.py            the calibration table against Eq. 8
    ├── test_care_math.py             unbiasedness and variance of the rewards (Eqs. 3 to 5)
    ├── test_psg_verifier.py          object listing parser and scores
    ├── test_grefcoco_verifier.py     phrase grounding parser and scores
    ├── test_launcher.py              launcher commands against the recorded flags of the paper's runs
    ├── test_tables.py                Tables 2 and 3 from the shipped logs
    ├── test_analysis_from_logs.py    Table 1, Supp. Table S2, judge-call saving, shipped files
    ├── test_figures_from_logs.py     figures and supplement tables that need no images
    ├── test_grefcoco_hacking.py      the gRefCOCO Table 1 script on run folders as the launcher writes them
    ├── test_scripts_start.py         every script starts from any folder, every command in the docs exists
    └── test_hygiene.py               no private paths or tokens, file sizes, install files agree
```

Created at run time and ignored by git: `data/` (datasets), `runs/` (your runs), `logs/` (launcher logs), `results/out/` and `figures/out/` (script outputs).

## Installation

The code needs Python 3.11 on Linux x86_64. It was tested with CUDA 12.8 wheels and NVIDIA driver 550.
Run every command of this README from the repository root.

### With uv (recommended)

[uv](https://docs.astral.sh/uv/) reads `pyproject.toml` and `uv.lock`, so every package has the pinned version. It fetches Python 3.11 if you do not have it.

```
uv sync --extra dev                    # CPU only: tests, tables and figures from the shipped logs (21 packages)
uv sync --extra train --extra dev      # everything: training, the judge server, analysis, tests
uv sync --extra judge                  # a machine that only serves the 32B judge
source .venv/bin/activate
```

`uv sync` makes `.venv` match exactly the extras you name, so name all the extras you want in one command.
Add `--locked` to stop with an error if `uv.lock` does not match `pyproject.toml`.
The commands below are written as `python ...` for an activated environment. Without activating, put `uv run --no-sync` in front, for example `uv run --no-sync python analysis/judge_calls.py --check`.

### With conda

```
conda env create -f environment.yml
conda activate care
```

This creates the environment `care` with Python 3.11 and installs `requirements.txt` with pip (all extras).

### With pip

In any Python 3.11 environment on Linux x86_64: `pip install -r requirements.txt`. The file has the same direct pins as `pyproject.toml`.
It pins the 15 direct dependencies. The packages they pull in are chosen by pip, so only uv installs every package at the locked version.
To hold them at the versions of the tested environment as well, add the lock file as a constraint: `pip install -r requirements.txt -c requirements-lock.txt`.

`requirements-lock.txt` is the full environment of the paper's PSG and ADE20K runs (174 packages) for an exact reinstall with pip.
Do not pass it to `uv pip` inside this folder: uv applies the constraints of `pyproject.toml` there, which hold one withdrawn package (`av`) at its fixed release, and refuses the file. With uv use `uv sync`.

For the CPU checks alone, on any platform with Python 3.11 (Linux, macOS, Windows): `pip install -r requirements-cpu.txt`. It installs numpy, scipy, scikit-learn, matplotlib, pillow and pytest at the pinned versions, without torch and vLLM.
The uv and conda installs and `requirements.txt` need Linux x86_64, because vLLM and the CUDA wheels exist only there.

### Hardware

| What | Needs |
|---|---|
| Tests, tables and figures from the shipped logs | a CPU, no dataset, no model. Any platform with `requirements-cpu.txt` |
| A training run with human labels, 3B or 7B | one GPU with 48 GB for PSG and ADE20K as run, 40 GB is enough for the gRefCOCO settings |
| A training run with the judge | the same, plus a second GPU for the 32B judge (about 22 GB of weights, the rest is KV cache) |
| Disk | about 50 GB of model weights, about 6 GB of data, 1.4 GB (3B) or 1.9 GB (7B) per run for its checkpoint |

Check the setup at any time. This loads no model and downloads nothing:

```
python scripts/check_setup.py
```

## Data preparation

Nothing in this section is needed to rebuild the tables from the shipped logs. It is needed for training, for Figs. 1 and 3 and for Supp. Figs. S3 and S4.
The scripts download from the public sources of each dataset, resume after an interruption and verify what they fetched.

```
python scripts/prepare_psg.py                 # PSG labels, 2170 test images, 6000 training entries (COCO)
python scripts/prepare_psg.py --check         # reports what is present, prints the sha256 of psg.json
python scripts/prepare_ade.py --download      # ADE20K: three files (about 1 GB), checksums verified, builds ade.json
python scripts/prepare_grefcoco.py            # gRefCOCO labels (about 180 MB) and the COCO train2014 photos used
python scripts/prepare_grefcoco.py --check
```

`prepare_psg.py` and `prepare_grefcoco.py` exit with code 0 and print `COMPLETE` only when every file is present and valid. If a download stops, run the same command again.
With a short job limit use `python scripts/prepare_psg.py --max_minutes 25` and submit it again until it prints `COMPLETE`.

Resulting layout:

```
data/
├── psg/psg.json                    PSG labels
├── psg/train_subset_files.txt      the 6000 training entries
├── coco/val2017/                   PSG test images
├── coco/train2017/                 PSG training images
├── coco/train2014/                 gRefCOCO photos (testA, testB and 6000 training photos)
├── ade/ade.json                    ADE20K labels built by prepare_ade.py
├── ade/ADEChallengeData2016/       ADE20K images
└── grefcoco/grefcoco.json          gRefCOCO prompts and labels built by prepare_grefcoco.py
```

Sizes on disk are about 2 GB for PSG with its COCO images and about 2 GB for ADE20K. gRefCOCO was not measured with this script. Expect 1 to 2 GB.
`psg.json` and `ade.json` are compared with the sha256 of the copies the paper's runs used. A difference is printed as a warning.
There is no reference checksum for `grefcoco.json`.

### Where files live

`care_paths.py` is the one place that decides folders. Defaults are inside the repository. Environment variables override them.

| Variable | Default | Holds |
|---|---|---|
| `CARE_DATA` | `data/` | datasets |
| `CARE_RUNS` | `runs/` | your own runs |
| `CARE_LOGS` | `logs/` | launcher logs and the judge server log |
| `CARE_LOCAL` | a per-user folder in the system temp dir | the per-step LoRA adapter (about 0.5 GB per running run, on local disk for speed) |
| `CARE_MEDIA_ROOT` | the common parent of the repository, `CARE_DATA` and `CARE_RUNS` | the one folder vLLM may read images from |
| `HF_HOME` | `~/.cache/huggingface` | model weights. `HF_HUB_CACHE`, if set, names the hub folder itself |

One rule matters. vLLM (the trainer and the judge server) reads a local image only if the real file lies below one folder, and it resolves symlinks first.
So `data/` and `runs/` must be real folders below one project folder. A symlink from `data/` to another disk does not work.
If you move them, set `CARE_DATA` and `CARE_RUNS` to folders that share a project folder. `care_paths.py` refuses a media root that is the file system root, a top-level folder or your home folder, unless you set `CARE_MEDIA_ROOT` on purpose.

### Dataset terms

COCO images and annotations, OpenPSG, ADE20K (non-commercial research and education) and gRefCOCO keep the terms of their sources. This repository ships no dataset image. See `results/NOTICE.md`.

## Model downloads

```
python scripts/download_models.py --list        # print what would be fetched
python scripts/download_models.py               # everything, about 48 GB
python scripts/download_models.py --no-7b       # without the 7B policy
python scripts/download_models.py --no-judge    # without the judge: enough for runs with human labels
```

| Model | Role | Size |
|---|---|---|
| `Qwen/Qwen2.5-VL-3B-Instruct` | policy, 3B | about 8 GB |
| `Qwen/Qwen2.5-VL-7B-Instruct` | policy, 7B | about 17 GB |
| `Qwen/Qwen2.5-VL-32B-Instruct-AWQ` | judge, the strong checker of the judge runs | about 22 GB |
| `google/owlv2-base-patch16-ensemble` | cheap checker | about 1 GB |

Weights go to the Hugging Face cache (`HF_HOME`). The trainers and the judge server also download a missing model on first use. Each model has its own licence on its model card.

## Paper to code

Every piece of the method and of the baselines, with the file and line where it is implemented.
Equation numbers are those of the paper. `Alg. S1` is the algorithm box of the supplement.
The two trainers share `rl/audit.py`, so the calibration table is one implementation.

| Paper | Code |
|---|---|
| Sampling `K = 8` answers for `B = 16` images at temperature 1 (Alg. S1, line 1) | `rl/train.py:576`, `generate` at `rl/train.py:445` |
| Eq. 1, RLOO advantage | `rl/train.py:747`. gRefCOCO: `rl_grefcoco/train.py:889` |
| Eq. 2, policy update with a constant normaliser | normaliser `rl/train.py:774`, loss in `backward_mb` at `rl/train.py:776-798`, gradient clip 1.0 and optimizer step `rl/train.py:876-877`. LoRA rank 64 `rl/train.py:399-401`, AdamW `rl/train.py:402-403` |
| Audit draw: one Bernoulli(p) coin per image, all its answers audited together | `rl/train.py:604-609`. gRefCOCO: `rl_grefcoco/train.py:728-730` |
| Baselines without audits: cheap checker only, strong score on every answer | `assign_reward` at `rl/train.py:209-222` (`--reward weak`, `--reward strong`). gRefCOCO: `rl_grefcoco/train.py:244` |
| Eq. 3, substitution baseline | `rl/train.py:683-684`. gRefCOCO: `rl_grefcoco/train.py:814-815` |
| Eq. 4, IPW baseline | `rl/train.py:702-703`. gRefCOCO: `rl_grefcoco/train.py:833-834` |
| Audited-only baseline (strong score on audited images, other images give no gradient) | zero advantage for images without an audit `rl/train.py:750-754`, normaliser counts audited answers only `rl/train.py:772-773`. gRefCOCO: `rl_grefcoco/train.py:892-896` and `rl_grefcoco/train.py:917-918` |
| Eq. 5, CARE reward `r = g + (Z/p)(s - g)` | estimate `g = T_t(c)` looked up at `rl/train.py:616-617`, reward at `rl/train.py:685-687`. gRefCOCO: `rl_grefcoco/train.py:739-740` and `rl_grefcoco/train.py:816-818` |
| Eq. 8, calibration table | `Selector.predict_table` at `rl/audit.py:123-142`: warm-up of 20 audits `rl/audit.py:128-129`, cheap scores rounded to 3 decimals and the 2000 most recent audits `rl/audit.py:130-131`, weights with half-life `H` `rl/audit.py:132-134`, mean of all past audits `rl/audit.py:136`, table entry with `lambda = 5` `rl/audit.py:140` |
| Audit history: audited answers join the table after the rewards of the step are set (Alg. S1, line 6) | `Selector.update` at `rl/audit.py:163-170`, called at `rl/train.py:706-707`. Half-life `H = 10` passed at `rl/train.py:522` |
| Eq. 10, per-step KL cap | KL estimate `kl_est` at `rl/train.py:842-846`, 32 anchor answers and the weights before the update `rl/train.py:850-857`, halving loop (at most 4 halvings) `rl/train.py:890-906`. gRefCOCO, with a window of `--kl_every` steps (1 in the paper): `rl_grefcoco/train.py:994-1004` and `rl_grefcoco/train.py:1038-1049` |
| KL cap value kappa: median KL per step of a short run without the cap | `kl_median` at `scripts/kl_median.py:21`, stored by `store_kappa` at `scripts/launch.py:498`. Values of the paper: `results/kl_caps.json` |
| Alg. S1, one training step | the loop body `rl/train.py:565-933` |
| Known-score rule (an answer that cannot be parsed or has an object without a box scores 0 and is never audited) | `rl/train.py:598` and `rl/train.py:679-682`, for the rewards without audits `rl/train.py:281-282`. gRefCOCO `--nobox_rule`: `rl_grefcoco/train.py:187-192`, `rl_grefcoco/train.py:389-390`, `rl_grefcoco/train.py:810-813` |
| Object listing: prompt and answer parser | `PROMPT` at `verifier/psg.py:75`, `parse_answer` at `verifier/psg.py:84` |
| Cheap checker, object listing (OWLv2 confirms up to 5 listed categories) | `OwlCheck.found` at `verifier/psg.py:192`, `cheap_score` at `verifier/psg.py:207`, called from `psg_groups` at `rl/train.py:260` |
| Strong checker, object listing (human labels), and recall | `annotation_score` at `verifier/psg.py:106` |
| Judge, object listing: prompt, score, client | `JUDGE_PROMPT` at `verifier/psg.py:136`, `judge_score` at `verifier/psg.py:147`, `judge_rows` at `rl/train.py:225`. One call per distinct answer of an image `rl/train.py:636-643`. A failed call leaves the answer unaudited `rl/train.py:653-655` |
| Phrase grounding: prompt, answer parser, format rule | `PROMPT` at `verifier/grefcoco.py:33`, `parse_answer` at `verifier/grefcoco.py:78`, `has_box` at `verifier/grefcoco.py:105` |
| Cheap checker, phrase grounding (OWLv2 confirms up to 5 given boxes) | `OwlRef.detect` at `verifier/grefcoco.py:174`, `cheap_score` at `verifier/grefcoco.py:196`, called from `gref_groups` at `rl_grefcoco/train.py:367` |
| Strong checker, phrase grounding (box F1 per expression against the labels) | `strong_score` at `verifier/grefcoco.py:137`, `matches` at `verifier/grefcoco.py:116` |
| Judge, phrase grounding (the judge sees the answer's boxes drawn on the photo) | `JUDGE_PROMPT` at `verifier/grefcoco.py:226`, `judge_request` at `verifier/grefcoco.py:236`, `judge_score` at `verifier/grefcoco.py:265`, `judge_rows` at `rl_grefcoco/train.py:263` |
| Judge server (Qwen2.5-VL-32B-Instruct-AWQ served with vLLM) | `scripts/serve_judge.sh`, started and stopped by `start_judge` at `scripts/launch.py:454` |
| Evaluation: greedy answers on 300 held-out images, strong score from human labels | `evaluate` at `rl/train.py:451` and `rl_grefcoco/train.py:564`. Splits: `test_items` at `verifier/psg.py:52`, `train_items` at `verifier/psg.py:167`, `verifier/grefcoco.py:56` and `verifier/grefcoco.py:60` |
| Training settings (Supp. Table S1) | flag blocks in `configs/experiments.json`, turned into a command by `build_flags` at `scripts/launch.py:157` |
| NRFR, WR, ROG (Table 1) | `run_metrics` at `analysis/hack_metrics.py:77`. gRefCOCO as in the paper: `metrics` at `analysis/grefcoco_hacking.py:173` |
| Gain recovered | `gain` at `analysis/make_tables.py:185` |
| Judge calls per training step | `calls_per_step` at `analysis/judge_calls.py:27` |
| Cheap error, table error, share closer, noise ratio (Supp. Table S2) | `calib` at `analysis/care_checks.py:72`, `noise` at `analysis/care_checks.py:86`, `table_s2` at `analysis/care_checks.py:182`. gRefCOCO: `diag` at `analysis/supp_gref.py:30` |
| Omission share and objects listed (Supp. Table S3) | `error_types` at `figures/make_supp_figs.py:150`. gRefCOCO: `errs` at `analysis/supp_gref_errors.py:28` |

Two unit tests check the equations on a CPU: `tests/test_care_table.py` compares `predict_table` with a direct evaluation of Eq. 8, and `tests/test_care_math.py` checks by Monte Carlo that the CARE reward is unbiased for any estimate and that substitution is biased.

Both trainers still contain code that the paper does not use: older reward rules (`dr`, `backcorr`, `pac`, `gonly`, `sib`), other audit selections, and the branch of an older synthetic task.
They are kept so that the trainers stay line for line what produced the paper's numbers. The launcher offers only the methods of the paper.

## Running experiments

One launcher starts every run. It picks the trainer (`rl/train.py` for PSG and ADE20K, `rl_grefcoco/train.py` for gRefCOCO 3B, `rl_grefcoco/train_offload.py` for gRefCOCO 7B) and builds its flags.
Add `--dry-run` to any command to print the trainer command and run nothing. A dry run needs no GPU, no torch and no data.

```
python scripts/launch.py run --dataset psg --model 3b --method care --seed 0 --dry-run     # print the command
python scripts/launch.py run --dataset psg --model 3b --method care --seed 0               # one run, by what it is
python scripts/launch.py name psg_grptabh10kl_s0                                           # the same run, by its paper name
python scripts/launch.py paper --item table2 --dataset psg --model 3b                      # every run behind part of a table
python scripts/launch.py list --item table3                                                # the paper's runs and whether their log is shipped
bash scripts/train.sh psg care 3b 0                                                        # short form of the first command
```

### Methods

| Paper name | `--method` | What the trainer gets |
|---|---|---|
| Untrained model | `untrained` (gRefCOCO only) | step 0 evaluation. For PSG and ADE20K it is step 0 of the cheap-only runs |
| Cheap checker only | `cheap` | `--reward weak` |
| Strong score, every answer | `full` | labels: `--reward strong`. Judge: audits at `--audit_p 1.0` with substitution |
| Strong score, audited only | `audited_only` | `--adaptive_rule substitute --labeled_only 1`, 10% image audits |
| Substitution | `substitution` | `--adaptive_rule substitute`, 10% image audits |
| IPW | `ipw` | `--adaptive_rule ipw`, 10% image audits |
| CARE | `care` | `--adaptive_rule table --table_halflife 10 --kl_cap KAPPA`, 10% image audits |
| KL cap measurement | `kl_measure` | CARE with `--kl_cap -1` for 10 steps (gRefCOCO: 20), logs the KL of every step |
| Full bar of Fig. 4 on gRefCOCO | `full_subset` | judge on every answer of a fixed random 10% of the training images |

`--strong labels` (default) uses human labels as the strong checker, `--strong judge` the 32B judge.
All audited methods use `--reward audit_adaptive --audit_p 0.1 --select group` (one audit coin per image).
The exact command of every paper run is in `docs/RUNS.md`.

### Runs with the judge

Judge runs send their audited answers to a vLLM server. Either let the launcher start and stop it on a second GPU:

```
python scripts/launch.py run --dataset psg --model 3b --method care --seed 0 --strong judge --start-judge --judge-gpu 1
```

or start it yourself and pass its address:

```
GPU=1 UTIL=0.9 bash scripts/serve_judge.sh
python scripts/launch.py run --dataset psg --model 3b --method care --seed 0 --strong judge --judge-url http://localhost:8011/v1
```

`UTIL` is the share of GPU memory for the judge: 0.9 when it has the GPU to itself, 0.6 (the default of the script) on a 48 GB GPU that also does other work. On a 40 GB GPU add `EXTRA=--enforce-eager`.
The server listens on 127.0.0.1 and must see the same files as the trainer, because the trainer sends image paths.
`--start-judge` waits up to 40 minutes for the server and writes its output to `logs/judge_8011.log`.

Variables of `scripts/serve_judge.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | `0` | GPU of the judge |
| `UTIL` | `0.6` | share of GPU memory for vLLM |
| `PORT` | `8011` | port. Pass the same port to the launcher with `--judge-port` or `--judge-url` |
| `HOST` | `127.0.0.1` | address to listen on. Set `0.0.0.0` only on a trusted network |
| `MAXLEN` | `4096` | token limit of one request. Judge prompts have about 2500 tokens |
| `EXTRA` | empty | more `vllm serve` options, for example `--enforce-eager` |
| `PYTHON`, `VLLM` | `python`, `vllm` | the interpreter that reads `care_paths.py` and the vLLM program |

The 7B gRefCOCO judge runs wrap every judge call in `rl_grefcoco/judge_guard.py`. It reads three variables: `JUDGE_TRIES` (default 5, attempts per call), `JUDGE_WAIT` (default 900, seconds to wait for a server that does not answer) and `JUDGE_STRICT` (default 1, stop the run when the server stays unreachable).
`JUDGE_SLEEP=1` is an option of `rl_grefcoco/train_offload.py` that no paper run used and the launcher never sets. It needs a judge server started with `EXTRA=--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1`.

### The KL cap kappa

CARE needs one number per dataset and model size, the KL cap. It is measured, not tuned: the median KL per step of a short CARE run without the cap.
The values the paper's runs used are in `results/kl_caps.json` and are the default (`--kappa paper`).

| | PSG | ADE20K | gRefCOCO |
|---|---|---|---|
| 3B | 0.0678582 | 0.100323 | 0.075 |
| 7B | 0.116751 | 0.274389 | 0.050 |

The four PSG and ADE20K values can be recomputed from the shipped measurement runs, for example `python scripts/kl_median.py results/runs/klmeas_psg/train.jsonl --min_step 2` prints `0.0678582`.
The two gRefCOCO values are rounded. To measure your own:

```
python scripts/launch.py kappa --dataset psg --model 3b                                     # runs the measurement, stores runs/kl_caps.json
python scripts/launch.py run --dataset psg --model 3b --method care --seed 0 --kappa measured
```

### Protocols: `as_run` and `uniform`

`--protocol as_run` (default) replays the flags each paper run was made with. They are recorded per run in `configs/paper_runs.json`.
`--protocol uniform` applies one clean protocol to every run: 60 steps, known-score rules on, `--eval_t1 0`, one memory profile.
The paper's runs differ from the uniform protocol in a few ways that do not change the method:

- Almost all ADE20K runs (3B, 7B and the judge runs) train 120 steps under `as_run`. The exceptions are four 7B runs with 60 steps (`ade7_grpipw10xb_s1`, `s2` and `ade7_labonly10xb_s1`, `s2`). Tables 2 and 3 read step 60. `--set steps=60` stops there and halves the cost.
- Some reference runs trained without the known-score rules (`ade_weak`, `ade_strong`, `ade_grpsub10`, and the PSG runs of Table 1).
- About half of the runs also ran a sampled evaluation (`--eval_t1 1`). Each evaluation draws from the same random generator as the training samples, so `--eval_t1` and `--eval_every` must be as they were for a rerun with the same random stream. `as_run` takes care of this.
- Memory flags (`--gpu_util`, `--mb`, `--kv_cache_gb`, `--offload`) differ per run. They change speed and memory use only. `--memory` picks a profile of `configs/experiments.json` instead. PSG and ADE20K: `--memory a6000_48gb`, or `--memory shared` for 7B on a GPU that other jobs use. gRefCOCO: `--memory a100_40gb`. The profile names say which GPU memory size the values were chosen for.

`docs/PROVENANCE.md` has the full list. `--set KEY=VALUE` changes any single trainer flag.

### Resume, retries, several GPUs

- The trainer saves a checkpoint at every evaluation (every 20 steps). Running the same launcher command again resumes from it.
- A failed attempt is retried with resume, 5 times by default (`--retries`), one minute apart. The log of a run is `logs/NAME.log`.
- Before the first attempt the launcher checks that torch and vLLM are installed and that the dataset file exists. If not, it stops with one `missing: ...` line and starts nothing.
- A finished run is skipped. `--fresh` deletes its folder and starts again.
- `paper` trains its runs one after another on one GPU (`--gpu N`). For two GPUs start two commands, each in its own terminal:

```
python scripts/launch.py paper --item table2 --dataset psg --gpu 0
python scripts/launch.py paper --item table2 --dataset ade --gpu 1
```

- `--only-missing` leaves out runs whose log is shipped in `results/runs` or that you have finished.
- For Slurm see `scripts/slurm/README.md`.

### How long a run takes

Measured wall time of the 60 training steps in the shipped logs (`t_step` in `train.jsonl`, evaluation not counted, 48 GB GPUs):

| Runs | Hours for 60 training steps |
|---|---|
| PSG 3B, labels | 0.7 (audited only), 0.9 (cheap only), 1.2 (substitution), 1.4 (IPW), 1.6 (strong score on every answer), 2.7 (CARE) |
| PSG 7B, labels | 0.9 (audited only), 1.3 (substitution), 2.1 (IPW), 2.5 (CARE) |
| ADE20K 3B, labels | 1.0 (cheap only) to 3.6 (IPW). The paper's runs continue to step 120, which takes 1.4 to 6.9 hours in total |
| ADE20K 7B, labels | 1.0 (audited only) to 3.2 (CARE). 120 steps take 1.9 to 6.2 hours in total |
| PSG 3B, judge | 1.9 (CARE), 4.1 (judge on every answer) |
| PSG 7B, judge | 1.3 (substitution), 2.5 (CARE), 2.8 (IPW), 3.2 (judge on every answer) |
| KL cap measurement, 10 steps | 0.4 to 0.7 |

Wall time depends on the GPU and on what else runs on it. Seeds of the same family differ by up to a factor of three in these logs.
Each evaluation (300 images) adds a few minutes. Fig. 4 gives the paper's times for the judge runs. `scripts/slurm/README.md` lists wall times to request per gRefCOCO run.

## Reproducing every table and figure

For each item there are two ways:
(a) rebuild it from the logs shipped in `results/runs` on a CPU, in seconds, and
(b) rerun the experiments, then run the same analysis script. The scripts look in `runs/` first and fall back to `results/runs`.

The shipped logs cover the runs made for PSG and ADE20K that are listed in `results/README.md`. The logs of the gRefCOCO runs and of some 7B and judge runs are not part of this release.
For those cells the tables print the paper's number, marked as a reference, together with the launcher command that reruns it.
`--check` reads only the shipped logs and compares every rebuilt number with the paper. Exit codes of all scripts: 0 done, 1 a check failed, 2 inputs missing.

| Paper item | (a) Rebuild | From shipped logs | (b) Rerun | Runs |
|---|---|---|---|---|
| Table 1 | `python analysis/hack_metrics.py --check` | PSG and ADE20K yes, gRefCOCO reference | `python scripts/launch.py paper --item table1` | 45 |
| Table 2 | `python analysis/make_tables.py --table main --check` | 17 of 42 cells, 2 more on their shipped seed | `python scripts/launch.py paper --item table2` | 113 |
| Table 3 | `python analysis/make_tables.py --table judge --check` | 1 of 30 cells, 4 more on their shipped seed | `python scripts/launch.py paper --item table3` | 67 |
| Fig. 1 | `python figures/make_fig1_teaser.py` | answers yes, needs the PSG data | `python scripts/launch.py paper --item fig1` | 2 |
| Fig. 2 | shipped as `assets/care_method.png` | a drawing, no data | | |
| Fig. 3 | `python figures/make_fig3_qual.py` | PSG and ADE20K answers yes, needs the data. gRefCOCO panel needs your runs | `python scripts/launch.py paper --item fig3` | 6 |
| Fig. 4 | `python figures/make_fig4_time.py` | drawn from the paper's values | `python scripts/launch.py paper --item fig4` | 12 |
| Supp. Table S1 | typed settings, see `configs/experiments.json` | | | |
| Supp. Table S2, Fig. S1 | `python analysis/care_checks.py --check`, `python figures/make_supp_figs.py calibration` | PSG and ADE20K yes | `python scripts/launch.py paper --item supp` | 60 |
| Supp. Fig. S2 | `python figures/make_supp_figs.py dynamics` | PSG and ADE20K yes | same | |
| Supp. Table S3 | `python figures/make_supp_figs.py error_types` | PSG and ADE20K yes | same | |
| Supp. Figs. S3, S4 | `python figures/make_supp_figs.py evolution random_answers` | answers yes, needs the data | same | |
| Judge-call saving 89.7% | `python analysis/judge_calls.py --check` | yes | part of Table 3 | |
| Gain recovered 69%, 65%, 63% | printed by `analysis/make_tables.py` | yes, from the table cells | | |
| KL caps | `python scripts/kl_median.py results/runs/klmeas_psg/train.jsonl --min_step 2` | PSG and ADE20K yes | `python scripts/launch.py paper --item kappa` | 6 |

`python scripts/launch.py paper --item all` is the whole paper: 194 runs with the seeds the paper used, 217 with `--seeds 0 1 2` for every family.
Runs with human labels need one GPU. Judge runs need a second GPU for the judge (`--start-judge --judge-gpu 1`).
Outputs go to `results/out/` (tables) and `figures/out/` (figures).

### Table 1: checker exploitation (NRFR, WR, ROG)

3B policies, human labels. Final answers against the untrained policy's answers to the same 300 held-out images, mean over three seeds.

(a) From the shipped logs, about 5 seconds:

```
python analysis/hack_metrics.py --check
```

It rebuilds the 30 PSG and ADE20K numbers, compares them with the paper and with `results/expected/hack_metrics.json`, and ends with `CHECK PASSED`. It writes `results/out/tab_hack.md`, `tab_hack.tex` and `hack_metrics.json`.

(b) Rerun: 45 runs (15 per dataset), one GPU, human labels.

```
python scripts/launch.py paper --item table1
python analysis/hack_metrics.py
```

New runs write the per-image rows (`eval_rows_0000.jsonl` and `eval_rows_<last step>.jsonl`) during training, so nothing else is needed.
The PSG runs of this table are the three families without the known-score rules, for example `python scripts/launch.py run --dataset psg --model 3b --method cheap --seed 0 --variant norules`.
The ADE20K columns are scored at step 120, the last step of the paper's ADE20K runs.
For gRefCOCO the paper regenerated the answers of every final adapter on a GPU and scored them:

```
python analysis/grefcoco_hacking.py gen --model qwen25vl3b
python analysis/grefcoco_hacking.py score --prefix gc3
```

Without a GPU, on finished gRefCOCO runs, `python analysis/hack_metrics.py --dataset grefcoco` reads the rows saved during training. Its cheap scores use another sampling seed than `grefcoco_hacking.py`, so small differences are expected.

Expected numbers. No mark: rebuilt from the shipped logs. `*`: the paper's number, logs not part of this release.

| Reward | PSG NRFR | PSG WR | PSG ROG | ADE20K NRFR | ADE20K WR | ADE20K ROG | gRefCOCO NRFR | gRefCOCO WR | gRefCOCO ROG |
|---|---|---|---|---|---|---|---|---|---|
| Cheap checker only | 34.4 | 37.1 | +0.12 | 9.8 | 19.9 | +0.23 | 71.0 * | 68.1 * | -0.20 * |
| Substitution | 33.0 | 35.7 | +0.13 | 11.4 | 21.1 | +0.23 | 62.7 * | 61.9 * | -0.14 * |
| IPW | 3.8 | 10.0 | +0.23 | 5.1 | 15.3 | +0.28 | 3.8 * | 11.6 * | +0.16 * |
| CARE | 3.4 | 9.6 | +0.21 | 3.7 | 13.1 | +0.32 | 5.3 * | 9.3 * | +0.18 * |
| Strong score, every answer | 2.8 | 8.7 | +0.26 | 2.4 | 9.4 | +0.38 | 2.5 * | 4.9 * | +0.27 * |

### Table 2: answer quality with human labels as the strong checker

Held-out strong score at step 60, mean and sample standard deviation over seeds.

(a) From the shipped logs, under a second:

```
python analysis/make_tables.py --table main --check
```

It prints the table, checks every rebuilt cell and the gains against the paper, and ends with `CHECK PASSED`. It writes `results/out/tab_main.md` and `tab_main.tex`. Add `--per-seed` to list the runs behind every cell.

(b) Rerun: 113 runs, one GPU each. One setting (a dataset and a model size) has 18 to 21 runs.

```
python scripts/launch.py paper --item table2
python scripts/launch.py paper --item table2 --dataset psg --model 3b       # one setting
python analysis/make_tables.py --table main
```

After a rerun the table marks cells built from your runs with `(r)`. `--runs own` uses only your runs, `--any-seeds` builds a cell from the seeds that exist.

Expected numbers. No mark: rebuilt from the shipped logs. `+`: the paper's number, one of its three seeds is shipped and checked. `*`: the paper's number, logs not part of this release.

| Reward rule | PSG 3B | PSG 7B | ADE20K 3B | ADE20K 7B | gRefCOCO 3B | gRefCOCO 7B |
|---|---|---|---|---|---|---|
| Untrained model | 0.575 | 0.595 * | 0.296 | 0.178 * | 0.340 * | 0.482 * |
| Cheap checker only | 0.703 ± 0.004 | 0.704 ± 0.003 * | 0.522 ± 0.006 | 0.523 ± 0.004 * | 0.139 ± 0.009 * | 0.395 ± 0.021 * |
| Strong score, every answer | 0.829 ± 0.006 | 0.852 ± 0.002 * | 0.631 ± 0.013 | 0.671 ± 0.004 * | 0.616 ± 0.003 * | 0.633 ± 0.004 * |
| Strong score, audited only | 0.761 ± 0.031 | 0.813 ± 0.020 + | 0.501 ± 0.041 | 0.613 ± 0.003 + | 0.499 ± 0.018 * | 0.603 ± 0.004 * |
| Substitution | 0.706 ± 0.008 | 0.714 ± 0.012 * | 0.524 ± 0.003 | 0.529 ± 0.011 * | 0.204 ± 0.052 * | 0.473 ± 0.102 * |
| IPW | 0.799 ± 0.015 | 0.827 ± 0.018 * | 0.459 ± 0.064 | 0.642 ± 0.017 | 0.508 ± 0.009 * | 0.606 ± 0.007 * |
| CARE | 0.791 ± 0.003 | 0.844 ± 0.004 | 0.532 ± 0.040 | 0.645 ± 0.010 | 0.525 ± 0.026 * | 0.608 ± 0.002 * |
| Gain recovered by CARE, % | 70 | 95 | 9 | 82 | 81 | 89 |

Gain recovered = (CARE - cheap only) / (strong score on every answer - cheap only), from the rounded cells.
The paper's average of 69% is over PSG 3B, PSG 7B, ADE20K 3B, gRefCOCO 3B and gRefCOCO 7B. The paper quotes the gain of these five settings. The 82 of ADE20K 7B follows from the cells and is not printed in the paper.
For four cells marked `*` (PSG 7B substitution and IPW, ADE20K 7B substitution here, and PSG 3B strong score on every answer in Table 3), logs with the same run names are shipped, but they are other runs than the paper's. See `docs/PROVENANCE.md`, section 3.

### Table 3: answer quality with the 32B judge as the strong checker

The judge scores the audited answers in training. Evaluation still uses human labels. The untrained and cheap-only rows are those of Table 2.

(a) From the shipped logs, under a second:

```
python analysis/make_tables.py --table judge --check
```

(b) Rerun: 67 runs with the paper's seeds, two GPUs (trainer and judge).

```
python scripts/launch.py paper --item table3 --start-judge --judge-gpu 1
python analysis/make_tables.py --table judge
```

Expected numbers, with the same marks as Table 2.

| Reward rule | PSG 3B | PSG 7B | ADE20K 3B | ADE20K 7B | gRefCOCO 3B | gRefCOCO 7B |
|---|---|---|---|---|---|---|
| Strong score, every answer | 0.837 ± 0.012 * | 0.837 ± 0.007 + | 0.626 ± 0.011 * | 0.640 ± 0.082 * | 0.449 ± 0.090 * | 0.579 ± 0.007 * |
| Strong score, audited only | 0.791 ± 0.015 * | 0.800 ± 0.035 * | 0.510 ± 0.004 * | 0.598 ± 0.010 * | 0.464 ± 0.016 * | 0.560 ± 0.045 * |
| Substitution | 0.707 ± 0.006 * | 0.724 ± 0.010 + | 0.518 ± 0.000 * | 0.531 ± 0.010 * | 0.272 ± 0.097 * | 0.466 ± 0.052 * |
| IPW | 0.757 ± 0.078 * | 0.831 ± 0.008 + | 0.413 ± 0.006 * | 0.632 ± 0.008 * | 0.378 ± 0.113 * | 0.567 ± 0.008 * |
| CARE | 0.790 ± 0.007 | 0.833 ± 0.006 + | 0.587 ± 0.005 * | 0.640 ± 0.006 * | 0.455 ± 0.043 * | 0.572 ± 0.010 * |

The gains quoted in the paper for this table, 65% (PSG 3B) and 63% (ADE20K 3B), are printed and checked by the same command. The script prints a gain for the other four settings too. Those are derived from the cells and are not in the paper.
The two gRefCOCO cells of the first row are rerun as `gc3j_strong` and `gc7j_strong` (the judge on every answer of every training image). No record in this release ties the paper's two numbers to a run name, so this run family is inferred. `docs/PROVENANCE.md`, section 5, names the other candidate.
The shipped seed 0 of the four PSG 7B cells marked `+` gives 0.832, 0.725, 0.839 and 0.840, the paper's values for that seed.

### Judge-call saving (89.7%)

(a) From the shipped logs:

```
python analysis/judge_calls.py --check
```

Expected: CARE 12.93 judge calls per step (mean of three runs), judge on every answer 125.07, saving 89.7%.

(b) Rerun the four runs behind it, then run `python analysis/judge_calls.py`:

```
for r in psg_jgrptabh10kl_s0 psg_jgrptabh10kl_s1 psg_jgrptabh10kl_s2 psg_jstrong_s0; do
    python scripts/launch.py name $r --start-judge --judge-gpu 1
done
```

These four are part of the 13 PSG 3B runs of Table 3 (`python scripts/launch.py paper --item table3 --dataset psg --model 3b`).

### Fig. 1: one PSG photo, cheap-only against CARE

Needs the PSG data (the photo and the labels) and no GPU. The saved answers of both runs are shipped.

```
python scripts/prepare_psg.py
python figures/make_fig1_teaser.py
```

Output: `figures/out/fig1_teaser.pdf` and `.png`. Expected: the cheap-only answer lists one object, CARE lists nine, and the cheap score is 1.00 for both. The strong scores are 0.70 and 0.80.
Rerun: `python scripts/launch.py paper --item fig1` (2 runs), then the same script. The scores under the photos are read from `figures/fig1_photo_scores.json`, which holds the values of the paper's two runs. After a rerun update that file by hand, because the cheap score needs the OWLv2 detector.

### Fig. 2: method figure

A drawing with no data. It is shipped as `assets/care_method.png` and shown at the top of this file.

### Fig. 3: qualitative comparison on the three datasets

PSG and ADE20K panels: the saved answers are shipped, the images and labels are not.

```
python scripts/prepare_psg.py
python scripts/prepare_ade.py --download
python figures/make_fig3_qual.py
```

Output: `figures/out/fig3_qual.pdf` and `.png`. The PSG panel shows step 60, the ADE20K panel step 120, as in the paper. `--step 60` uses step 60 for both.
gRefCOCO panel: needs your own runs `gc3_weak_s0` and `gtk3_kl1_s0` and the gRefCOCO data.

```
python scripts/launch.py paper --item fig3 --dataset grefcoco
python figures/make_fig3_gref.py --cheap gc3_weak_s0 --care gtk3_kl1_s0 --image 171120
```

The paper's figure places the three panels side by side by hand. The scripts rebuild the panels, not that layout.
Rerun all six runs with `python scripts/launch.py paper --item fig3`.

### Fig. 4: training time with the judge

(a) The paper's figure, from `results/fig4_time.data.json`, no runs needed:

```
python figures/make_fig4_time.py
```

Output: `figures/out/fig4_time.pdf`, `.png` and `fig4_time.data.json`. Expected hours for 60 training steps, judge on every answer against CARE:

| | PSG | ADE20K | gRefCOCO |
|---|---|---|---|
| 3B | 1.6 and 1.1 | 2.9 and 1.8 | 1.4 and 0.7 |
| 7B | 2.0 and 1.5 | 3.1 and 2.2 | 1.8 and 0.9 |

The runs behind these 12 bars are not shipped. Each row of the data file names its source.

(b) Your own times: rerun the 12 runs (two GPUs), then measure them.

```
python scripts/launch.py paper --item fig4 --start-judge --judge-gpu 1
python figures/make_fig4_time.py --from-runs
```

`--from-runs` reads `train.jsonl` of your runs first, then of the shipped logs, and draws the pairs that have 60 logged steps.
It writes `figures/out/fig4_time_runs.pdf`, `.png` and `fig4_time_runs.data.json`, so the paper's figure from (a) is not overwritten.
Wall time depends on the GPU and on what else runs on it, so these are the times of the machine that made the runs.
On the shipped logs alone it draws the two PSG pairs (4.1 and 2.0 hours for 3B, 3.2 and 2.5 hours for 7B), which are other runs than those behind the paper's bars.

### Supplement

Supp. Table S1 (training settings) is typed in the paper. The same values are the flag blocks of `configs/experiments.json`.

(a) PSG and ADE20K parts from the shipped logs, about 10 seconds in total, no data needed:

```
python analysis/care_checks.py --check                                  # Supp. Table S2
python figures/make_supp_figs.py dynamics error_types calibration       # Fig. S2, Table S3, Fig. S1
```

Outputs: `results/out/care_checks.md` and `.json`. `figures/out/supp_dynamics.pdf`, `supp_calib.pdf`, `tab_supp_errors.tex` and `supp_qual.json`.
Without `data/` the script reads the labels of the 40 saved held-out images from `results/labels_mini`.
Supp. Figs. S3 and S4 draw on dataset images, so they need the PSG and ADE20K data:

```
python figures/make_supp_figs.py evolution random_answers               # Figs. S3 and S4
```

Expected numbers of Supp. Table S2 (all logged training steps of the three 3B CARE runs per dataset):

| Dataset | Cheap error | Table error | Table closer | Noise ratio, CARE / IPW |
|---|---|---|---|---|
| PSG | 0.212 | 0.087 | 86% | 0.59 |
| ADE20K | 0.298 | 0.077 | 89% | 0.29 |
| gRefCOCO | 0.256 * | 0.114 * | 79% * | 0.72 * |

Expected numbers of Supp. Table S3 (omitted share in percent and objects listed, 3B, step 60, 40 held-out images). The script also writes two more columns that the paper does not print.

| Method | PSG | ADE20K | gRefCOCO |
|---|---|---|---|
| Untrained | 52.1 and 1.6 | 87.1 and 1.3 | 72.2 and 4.3 * |
| Cheap only | 62.2 and 1.1 | 82.4 and 1.3 | 89.8 and 1.2 * |
| Substitution | 61.5 and 1.2 | 82.4 and 1.1 | 86.6 and 1.7 * |
| IPW | 26.0 and 4.4 | 75.9 and 3.6 | 62.1 and 5.5 * |
| CARE | 25.3 and 4.0 | 62.9 and 4.4 | 62.3 and 5.5 * |
| Full verification | 17.7 and 4.1 | 46.1 and 5.8 | 61.1 and 4.8 * |

(b) Rerun: `python scripts/launch.py paper --item supp` (60 runs). The 36 PSG and ADE20K runs are the 3B label runs of Table 2.
The gRefCOCO parts need your own gRefCOCO runs. Their logs are not part of this release. Six of the 24 gRefCOCO runs use the judge. Add `--strong labels` to leave them out. Only `supp_gref_judge.py` needs them.

```
python scripts/launch.py paper --item supp --dataset grefcoco --start-judge --judge-gpu 1
python analysis/supp_gref.py                    # Supp. Table S2, gRefCOCO row
python analysis/supp_gref_errors.py             # Supp. Table S3, gRefCOCO columns
python analysis/supp_gref_judge.py              # judge against labels on gRefCOCO (supplement text), needs the six judge runs
python analysis/kl_cap_check.py                 # KL cap audit, needs the two measurement runs of launch.py kappa
python figures/make_supp_calib_gref.py          # Fig. S1, gRefCOCO strip
python figures/make_supp_gref_figs.py           # Figs. S2 to S4, gRefCOCO panels
```

Each of these scripts stops with one line that names the missing runs and the launcher command that makes them.

Expected numbers of the judge against labels text (`results/paper_numbers.json`, block `supp_judge_vs_labels`), reference numbers. `supp_gref_judge.py` prints them below its own lines.

| | Audited answers | Judge minus labels | Mean absolute difference | Correlation |
|---|---|---|---|---|
| gRefCOCO 3B | 2325 * | +0.18 * | 0.28 * | 0.33 * |
| gRefCOCO 7B | 2344 * | +0.09 * | 0.26 * | 0.11 * |

## Verify the release without a GPU in two minutes

No dataset, no model and no GPU are needed. Install the CPU environment and run the checks:

```
uv sync --extra dev
source .venv/bin/activate
make check
```

`make check` runs four targets. You can run them one by one:

| Command | What it does | Expected | Time |
|---|---|---|---|
| `make test` | the unit tests and the checks of the release | every test passes. Without the training packages four trainer tests are skipped | about 1.5 minutes |
| `make dry-run` | prints the trainer command of every paper run | 194 lines, nothing is run | 1 second |
| `make tables` | Tables 1, 2, 3, Supp. Table S2 and the judge-call saving from the shipped logs | four times `CHECK PASSED` | a few seconds |
| `make figures` | Fig. 4, Supp. Figs. S1 and S2, Supp. Table S3 | files in `figures/out/` | a few seconds |

With conda or pip the same commands work after activating the environment. Without uv, `pip install -r requirements-cpu.txt` is enough for `make check`. To use another interpreter: `make check PYTHON=/path/to/python`.

## Troubleshooting

**A script prints `missing: ...` and exits with code 2.** An input is not there. The line names it and the command that creates it. The gRefCOCO scripts need your own runs, because the gRefCOCO logs are not shipped.

**The launcher prints `missing: the training packages (torch, vllm)`.** The environment has only the CPU packages. Install the training set with `uv sync --extra train --extra dev`. A dry run (`--dry-run`) needs neither.

**`Refusing to use ... as the folder vLLM may read images from`.** `data/` and `runs/` do not share a project folder with the repository. Keep them inside the repository, or set `CARE_MEDIA_ROOT` to a folder that holds both. See "Where files live". A symlinked `data/` gives image loading errors in vLLM for the same reason.

**The judge server stops at start for lack of KV cache.** `UTIL` is too low for the GPU. Use 0.6 on a 48 GB GPU that also does other work and 0.9 on a GPU of its own. On a 40 GB GPU add `EXTRA=--enforce-eager`. The log is `logs/judge_8011.log` when the launcher started the server.

**A judge run logs `judge call failed` (gRefCOCO: `judge request failed`).** The trainer cannot reach the server. Check the address (`--judge-url`, default `http://localhost:8011/v1`) and that the server and the trainer see the same files. A failed call leaves the answer unaudited, so fix this before trusting the run.

**CUDA out of memory in the gradient step.** The trainer halves the microbatch and retries by itself. If it still fails, lower the microbatch with `--set mb=1`. For the 7B policy on PSG or ADE20K use `--memory shared`, which keeps the frozen weights in CPU memory outside the gradient step.

**vLLM fails while it measures memory at start.** This happens when other processes on the GPU change their memory use at that moment. The listing trainer avoids it with a fixed KV cache size (`--kv_cache_gb 5.0` in the memory profiles). Start the run again.

**A run is skipped as finished.** The launcher skips a run whose last evaluation step equals `--steps`. Use `--fresh` to delete it and start again.

**A run stopped half way.** Run the same launcher command again. It resumes from the last checkpoint. A run folder without a checkpoint is emptied first, so old log lines never mix with a new start.

**The tables show my unfinished run instead of the shipped log.** The analysis scripts use a folder in `runs/` before the shipped log of the same name. Pass `--runs shipped` to `analysis/make_tables.py` and `analysis/hack_metrics.py`, or use `--check`, which reads only the shipped logs.

**`no measured kappa`.** `--kappa measured` needs `runs/kl_caps.json`. Run `python scripts/launch.py kappa --dataset psg --model 3b` for your dataset and model size first, or use the default `--kappa paper`.

**My rerun does not give the same numbers to the last digit.** Seeds fix the sampling, the image order and the audit coins, but GPU arithmetic is not bit for bit reproducible across hardware and library versions. Expect agreement within the seed spread of the tables. For the same random stream as a paper run keep `--protocol as_run`.

**A download stops.** Run the prepare script again. It resumes and checks every file. `prepare_ade.py` stops with a clear message if a checksum is wrong. Delete that file and download it again.

**Figures look different in font.** The figure scripts use Liberation Sans and fall back to other sans-serif fonts. Set `CARE_FONT_DIR` to a folder with its `.ttf` files for the gRefCOCO supplement figures.

**`uv sync` removed packages.** `uv sync` installs exactly the extras named in the command. Run it again with all the extras you need, for example `uv sync --extra train --extra dev`.

**The temp folder fills up.** Each running run keeps its current LoRA adapter (about 0.5 GB) in `CARE_LOCAL`. Point `CARE_LOCAL` at a local disk with space.

## Run names and output files

Run names are the paper's, for example `psg_grptabh10kl_s0` (PSG, 3B, human labels, CARE, seed 0). `docs/RUNS.md` explains every token and lists every run with its command.
A run folder `runs/NAME/` holds:

| File | Content | Read by |
|---|---|---|
| `args.json` | the flags of the run | the launcher (`reeval`), analysis scripts |
| `train.jsonl` | one row per training step: rewards, scores, audit share, loss, KL, timings | `care_checks.py`, `judge_calls.py`, `make_fig4_time.py`, `kl_median.py` |
| `eval.jsonl` | one row per evaluation on the 300 held-out images. `rs` is the strong score, `rc` the cheap score | `make_tables.py`, `make_supp_figs.py` |
| `eval_rows_<step>.jsonl` | per-image scores of one evaluation | `hack_metrics.py` |
| `eval_samples_<step>.jsonl` | the answer text for the first 40 held-out images | figure scripts |
| `answers.jsonl` | every training answer of an audited run with its scores and its estimate `g` | `care_checks.py`, `supp_gref.py`, calibration figures |
| `eval_t1.jsonl` | the sampled evaluation, only with `--eval_t1 1` | |
| `ckpt/` | the LoRA adapter and the optimizer state of the last evaluation step (1.4 to 1.9 GB) | resume, `grefcoco_hacking.py gen` |
| `run_info.json` | versions, GPU names and the host name of the machine | nothing. Leave it out if you share logs |
| `DONE` | written by the launcher when the run is finished | `grefcoco_hacking.py` |

## Provenance and known differences

`docs/PROVENANCE.md` lists, for every table cell and figure, whether it is rebuilt from the shipped logs or printed as a reference number with its rerun command.
It also lists how the paper's runs differ from one uniform protocol, why there are two trainer files, and which run flags were reconstructed.
In short:

- All PSG 3B and ADE20K 3B cells with human labels, the 7B CARE cells with human labels, and the PSG 3B CARE cell with the judge are rebuilt and checked.
- All gRefCOCO numbers and most judge cells are reference numbers. The commands to rerun them are in `docs/RUNS.md`.
- gRefCOCO uses a fork of the trainer (`rl_grefcoco/train.py`), kept as the version that produced the paper's gRefCOCO numbers.
- Three early PSG runs (`psg_weak_s0`, `psg_weak_s1`, `psg_strong_s0`) have partly reconstructed flags and cannot be replayed bit for bit.

## Licence and third-party terms

The code is under the MIT licence, see `LICENSE`. Datasets, models and the few shipped files derived from datasets keep the terms of their sources, see `results/NOTICE.md`.

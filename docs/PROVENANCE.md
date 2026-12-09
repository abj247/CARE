# Provenance of the paper's numbers

This file says, for every table and figure of the paper, where its numbers come from in this release:

- rebuilt from the logs shipped in `results/runs`, or
- printed as a reference number, with the command that reruns it.

It also lists how the paper's runs differ from one uniform protocol, which run flags were reconstructed, and why there are two trainer files.
Run every command from the repository root. `docs/RUNS.md` has the exact trainer command of every run.

## 1. Three classes

`results/paper_numbers.json` holds every table number of the paper with one of three classes.

| Class | Meaning | How to check |
|---|---|---|
| `recomputed` | Every run behind the number is in `results/runs`. | The analysis script rebuilds it. `--check` compares it with the paper. |
| `partly_recomputed` | Some of the paper's seeds are in `results/runs`. | `--check` compares each shipped seed with the paper's value for that seed. The mean over all seeds is the paper's. |
| `reference` | The logs are not part of this release. | The number is the paper's. Tables print it with a mark. Rerun it with the launcher. |

Shipped: the logs of 75 runs on PSG and ADE20K (about 15 MB, no checkpoints, no images). No log line was edited. `results/README.md` describes the files.
Not shipped: the logs of all gRefCOCO runs, of the 7B reference rows with human labels, and of most runs with the judge.

All checks at once, on a CPU:

```
make tables
```

## 2. Item by item

### Table 1 (NRFR, WR, ROG)

| Columns | Class | Rebuild | Rerun |
|---|---|---|---|
| PSG, 15 numbers | `recomputed` | `python analysis/hack_metrics.py --check` | `python scripts/launch.py paper --item table1 --dataset psg` |
| ADE20K, 15 numbers | `recomputed` | same | `python scripts/launch.py paper --item table1 --dataset ade` |
| gRefCOCO, 15 numbers | `reference` | | `python scripts/launch.py paper --item table1 --dataset grefcoco`, then `python analysis/grefcoco_hacking.py gen --model qwen25vl3b` and `python analysis/grefcoco_hacking.py score --prefix gc3` |

The 30 rebuilt numbers are the mean over three seeds of the per-image row files of 30 runs. `results/expected/hack_metrics.json` has the value of each run.
The paper's gRefCOCO numbers were made by `analysis/grefcoco_hacking.py`, which generates the answers of each final adapter again on a GPU.

### Table 2 (human labels as the strong checker)

42 cells: 17 `recomputed`, 2 `partly_recomputed`, 23 `reference`.
Rebuild: `python analysis/make_tables.py --table main --check`. Rerun: `python scripts/launch.py paper --item table2`, or one setting with `--dataset` and `--model`.

| Row | PSG 3B | PSG 7B | ADE20K 3B | ADE20K 7B | gRefCOCO 3B | gRefCOCO 7B |
|---|---|---|---|---|---|---|
| Untrained model | recomputed | reference | recomputed | reference | reference | reference |
| Cheap checker only | recomputed | reference | recomputed | reference | reference | reference |
| Strong score, every answer | recomputed | reference | recomputed | reference | reference | reference |
| Strong score, audited only | recomputed | partly, seed 0 | recomputed | partly, seed 0 | reference | reference |
| Substitution | recomputed | reference | recomputed | reference | reference | reference |
| IPW | recomputed | reference | recomputed | recomputed | reference | reference |
| CARE | recomputed | recomputed | recomputed | recomputed | reference | reference |

The untrained cell of PSG 3B is step 0 of the three `psg_weak` runs. The untrained cell of ADE20K 3B is step 0 of `ade_weak_s0`.
The gains (70, 95, 9, 82, 81, 89 and the average 69) are computed from the rounded cells of the table, so they follow from the cells above whatever their class.
The paper quotes five of them and the average. The 82 of ADE20K 7B is derived from the cells and is not printed in the paper.

### Table 3 (the 32B judge as the strong checker)

30 cells: 1 `recomputed`, 4 `partly_recomputed`, 25 `reference`.
Rebuild: `python analysis/make_tables.py --table judge --check`. Rerun: `python scripts/launch.py paper --item table3 --start-judge --judge-gpu 1`.

| Row | PSG 3B | PSG 7B | ADE20K 3B | ADE20K 7B | gRefCOCO 3B | gRefCOCO 7B |
|---|---|---|---|---|---|---|
| Strong score, every answer | reference | partly, seed 0 | reference | reference | reference | reference |
| Strong score, audited only | reference | reference | reference | reference | reference | reference |
| Substitution | reference | partly, seed 0 | reference | reference | reference | reference |
| IPW | reference | partly, seed 0 | reference | reference | reference | reference |
| CARE | recomputed | partly, seed 0 | reference | reference | reference | reference |

Seeds per cell in the paper: three for PSG and gRefCOCO, except the two audited-only cells of PSG (one seed). ADE20K cells have one seed, except substitution on ADE20K 3B (two seeds).
Eleven cells have one seed and still a standard deviation in the paper. A single log cannot rebuild a standard deviation, so for these cells this release holds the printed value only (`n_seeds: 1` in `results/paper_numbers.json`).
The gains 65% (PSG 3B) and 63% (ADE20K 3B) are computed from the rounded cells. The script prints the gain of the other four settings as well. The paper does not quote those.
The run family of the two gRefCOCO cells in the first row is inferred (section 5).

### Judge-call saving

`recomputed`. `python analysis/judge_calls.py --check` gives 12.93 judge calls per step for CARE (`psg_jgrptabh10kl_s0`, `s1`, `s2`), 125.07 for the judge on every answer (`psg_jstrong_s0`) and a saving of 89.7%.
`psg_jstrong_s0` was made before the trainer logged the number of judge calls. The script derives its calls from the audited answers, one call per distinct answer.

### Figures of the main paper

| Figure | What this release holds | Rebuild | Rerun |
|---|---|---|---|
| Fig. 1 | The saved answers of both runs (`psg_weak_s0`, `psg_grptabh10kl_s0`) and the scores printed under the photos (`figures/fig1_photo_scores.json`). The photo and its labels come with the PSG data. | `python figures/make_fig1_teaser.py` | `python scripts/launch.py paper --item fig1` |
| Fig. 2 | The drawing itself, `assets/care_method.png`. It has no data. | | |
| Fig. 3, PSG and ADE20K | The saved answers of the four runs. The images and labels come with the data. | `python figures/make_fig3_qual.py` | `python scripts/launch.py paper --item fig3` |
| Fig. 3, gRefCOCO | Nothing shipped. Needs your runs `gc3_weak_s0` and `gtk3_kl1_s0`. | `python figures/make_fig3_gref.py --cheap gc3_weak_s0 --care gtk3_kl1_s0 --image 171120` | `python scripts/launch.py paper --item fig3 --dataset grefcoco` |
| Fig. 4 | The 12 bars as numbers, `results/fig4_time.data.json`. `reference`. | `python figures/make_fig4_time.py` | `python scripts/launch.py paper --item fig4 --start-judge --judge-gpu 1`, then `python figures/make_fig4_time.py --from-runs` (writes `fig4_time_runs.*`) |

Notes:

- Fig. 1: the cheap scores in `figures/fig1_photo_scores.json` need the OWLv2 detector, so the figure script reads them from the file. They are the scores of the paper's two runs.
- Fig. 3: the paper's figure places the three panels side by side by hand. The scripts rebuild each panel.
- Fig. 4: the runs behind the 12 bars are not shipped. In the data file, the two PSG 3B bars are the totals printed in the paper, split by measured component shares. The other ten bars name the runs they were measured on.
  Wall time depends on the GPU and on what else runs on it. The shipped PSG logs with the judge are other runs than those behind the bars. `python figures/make_fig4_time.py --from-runs` on these logs gives 4.1 and 2.0 hours for PSG 3B and 3.2 and 2.5 hours for PSG 7B.

### Supplement

| Item | PSG and ADE20K | gRefCOCO |
|---|---|---|
| Table S1, training settings | Typed in the paper. The same values are the flag blocks of `configs/experiments.json`. | same |
| Table S2, calibration | `recomputed`: `python analysis/care_checks.py --check` | `reference`. With your runs: `python analysis/supp_gref.py` |
| Table S3, omission | `recomputed`: `python figures/make_supp_figs.py error_types`, expected values in `results/expected/supp_qual.json` | `reference`. With your runs: `python analysis/supp_gref_errors.py` |
| Fig. S1, calibration | from shipped logs: `python figures/make_supp_figs.py calibration` | with your runs: `python figures/make_supp_calib_gref.py` |
| Fig. S2, training dynamics | from shipped logs: `python figures/make_supp_figs.py dynamics` | with your runs: `python figures/make_supp_gref_figs.py dynamics` |
| Figs. S3 and S4, answers on photos | answers shipped, images come with the data: `python figures/make_supp_figs.py evolution random_answers` | with your runs: `python figures/make_supp_gref_figs.py photos` |
| Judge against labels on gRefCOCO (text) | | `reference`, stored in `results/paper_numbers.json` (block `supp_judge_vs_labels`): 2325 and 2344 audited answers, judge higher by 0.18 and 0.09, mean absolute difference 0.28 and 0.26, correlation 0.33 and 0.11 (3B and 7B). With your runs: `python analysis/supp_gref_judge.py` |

Rerun: `python scripts/launch.py paper --item supp`. The PSG and ADE20K runs of the supplement are the 3B runs of Table 2.
Table S3 without `data/` uses the labels of the 40 saved held-out images in `results/labels_mini`.

### KL caps

| Setting | Value | Class |
|---|---|---|
| PSG 3B, PSG 7B, ADE20K 3B, ADE20K 7B | 0.0678582, 0.116751, 0.100323, 0.274389 | `recomputed` from the shipped measurement runs, for example `python scripts/kl_median.py results/runs/klmeas_ade7/train.jsonl --min_step 2` |
| gRefCOCO 3B, gRefCOCO 7B | 0.075, 0.050 | rounded values. The exact values were the medians of two 20 step measurement runs whose logs are not part of this release |

To measure a cap yourself: `python scripts/launch.py kappa --dataset grefcoco --model 3b`. A rerun of a gRefCOCO CARE run with `--kappa paper` uses the rounded value, so it is close to the paper's run and not identical.

## 3. Shipped runs that are not the paper's runs

Eight shipped runs belong to a family of the paper, but the paper's numbers for that family come from other runs of the same setting, whose logs are not part of this release.
Their cells are `reference`. The tables print the paper's number, and `--per-seed` shows the value of the shipped runs next to it.

| Shipped runs | Cell | Paper | Shipped runs give |
|---|---|---|---|
| `q7_grpsub10_s0`, `s1`, `s2` | Table 2, PSG 7B, substitution | 0.714 ± 0.012 | 0.721 ± 0.014 |
| `q7_grpipw10xb_s0`, `s1`, `s2` | Table 2, PSG 7B, IPW | 0.827 ± 0.018 | 0.809 ± 0.045 |
| `ade7_grpsub10_s0` | Table 2, ADE20K 7B, substitution | 0.529 ± 0.011 | 0.533 (one seed) |
| `psg_jstrong_s0` | Table 3, PSG 3B, strong score on every answer | 0.837 ± 0.012 | 0.844 (one seed) |

`psg_jstrong_s0` is also the run behind the 125.07 judge calls per step of the judge-call saving.

## 4. How the paper's runs differ from one uniform protocol

The paper describes one protocol: 60 training steps, 16 images per step, 8 answers per image, evaluation every 20 steps on 300 held-out images.
The runs were made over several weeks and differ from it in the points below. None of them changes the reward rules.
The launcher replays each run as it was made (`--protocol as_run`, the default). `--protocol uniform` applies one protocol to all runs: 60 steps, known-score rules on, `--eval_t1 0`, one memory profile.
The per-run record is `configs/paper_runs.json`.

### 4.1 Steps

- The ADE20K 3B runs with human labels trained 120 steps. Tables 2 and 3 read step 60 of each run.
- The ADE20K columns of Table 1 are scored at step 120. The ADE20K panel of Fig. 3 shows step 120. Supp. Table S2 and Fig. S1 use the training answers of all 120 steps.
- Most ADE20K 7B runs with human labels trained 120 steps as well. `ade7_grpipw10xb_s1` and `ade7_grpipw10xb_s2` trained 60 steps. Seeds 1 and 2 of `ade7_labonly10xb` have no flag record and are listed with 60 steps (section 5). The ADE20K runs with the judge are listed with 120 steps.
- All PSG and gRefCOCO runs trained 60 steps.
- The number of steps is used only as the end of the training loop. A run that stops at step 60 and a run that continues to step 120 with the same flags make the same draws in their first 60 steps. `--set steps=60` gives the step 60 numbers at about half the cost.

### 4.2 Known-score rules

With the known-score rules (`--exact_invalid 1 --nobox_exact 1`), an answer that cannot be parsed or that has an object without a box gets the strong score 0 without an audit.
Six families trained without these rules:

| Family | Used for |
|---|---|
| `psg_weak`, `psg_grpsub10`, `psg_strong` | Table 1, PSG rows cheap only, substitution, strong score on every answer. `psg_weak` also gives the untrained cell of Table 2 and the cheap-only photo of Fig. 1 |
| `ade_weak`, `ade_strong`, `ade_grpsub10` | Tables 1 and 2, ADE20K 3B rows cheap only, strong score on every answer, substitution |

All other rows trained with the rules. On PSG, Table 2 uses the runs with the rules (`psg_weakxb`, `psg_grpsub10xb`, `psg_strongxb`) and Table 1 the runs without.
Two 7B families have the rules on although their names have no `xb`: `q7_grpsub10` and `ade7_grpsub10`.
The rules also apply to the rewards without audits: with the rules on, the cheap-only reward of such an answer is 0 as well (`rl/train.py:281-282`). So the two cheap-only families of PSG, `psg_weak` and `psg_weakxb`, are different runs.

### 4.3 The sampled evaluation (`--eval_t1`)

`--eval_t1 1` adds an evaluation with sampling at temperature 1 next to each greedy evaluation. It writes `eval_t1.jsonl` and no number of the paper reads it.
It still matters for an exact rerun. The trainer has one random generator for the sampling seeds of training and of evaluation (`rl/train.py:364`).
Each evaluation draws from it, so a run with `--eval_t1 1` sees other sampling seeds after step 0 than the same run with `--eval_t1 0`. The same holds for `--eval_every`.
The method is the same either way. Only the random stream differs.

| `--eval_t1` as trained | Runs |
|---|---|
| 1 | `psg_weakxb`, `psg_strongxb`, `psg_labonly10xb`, `psg_grpsub10xb`, `psg_grpipw10xb` (all seeds). `psg_grpsub10` (all seeds), `psg_weak_s2`, `psg_strong_s1`, `psg_strong_s2`. `ade_weak`, `ade_strong` (all seeds), `ade_grpsub10_s0`, `ade_grpipw10xb_s0`. Every `q7_*` and `ade7_*` run. Every PSG run with the judge (`psg_j*`, `psg7j_*`). Every `ade7j_*` run. `klmeas_psg7`, `klmeas_ade7` |
| 0 | `psg_grptabh10kl`, `ade_grptabh10kl`, `ade_labonly10xb` (all seeds). `ade_grpsub10_s1`, `s2`. `ade_grpipw10xb_s1`, `s2`. `psg_weak_s0`, `s1`. `psg_strong_s0`. Every `adej_*` run. `klmeas_psg`, `klmeas_ade`. Every gRefCOCO run |

For the shipped runs this was read from the logs: `eval_t1.jsonl` has a row for step 0 only if the run trained with `--eval_t1 1`.
The `args.json` of a run that was evaluated again later was rewritten by that evaluation (it then shows `eval_only: 2`), so its `eval_t1` entry is not the training value. `configs/paper_runs.json` holds the training value.
The same holds for `gpu_util` in four runs and for `eval_every` and `sleep` in the three partly reconstructed runs (sections 4.4 and 5).
For runs without shipped logs the value follows the recorded runs of the same family (section 5).

### 4.4 Memory flags

`--gpu_util`, `--mb`, `--kv_cache_gb` and `--offload` differ between runs, and sometimes between seeds of one family. They were set to fit the GPU memory that was free when the run started.
They change speed and memory use. The microbatch `--mb` only splits the gradient computation of one step into parts. The gradients of the parts are added before the one optimizer step.
`as_run` replays the recorded values. `--memory` picks one profile of `configs/experiments.json` instead.

One recorded value is not the training value. The shipped `args.json` of `ade_grpsub10_s1`, `ade_grpsub10_s2`, `ade_grpipw10xb_s1` and `ade_grpipw10xb_s2` shows `gpu_util: 0.42`. That is the value of their later evaluation, which rewrote the file. The four runs trained with 0.35, like seed 0 of the same families, and the launcher uses 0.35. This flag sets the memory share of vLLM and changes no number.

### 4.5 Evaluation of the runs behind Table 1

Table 1 needs per-image scores at step 0 and at the last step. Some of the 30 shipped runs wrote these rows during training (`eval_rows_*`), the others were evaluated again from their checkpoint (`eval_re_rows_*`, `python scripts/launch.py reeval NAME`).
Where both existed, the second kind was used, as in the paper. A new run writes the rows during training.

## 5. Where the flags of each run come from

`configs/paper_runs.json` gives every run a `flags_source`. `python scripts/launch.py list` prints it per run, and `docs/RUNS.md` lists it.

| `flags_source` | Meaning | Runs |
|---|---|---|
| `args.json` | The flags are those of the run's shipped `args.json`, except the entries that a later evaluation rewrote (`eval_t1`, section 4.3, and `gpu_util` of four runs, section 4.4). | 72 of the 75 shipped runs |
| `args.json, partly reconstructed` | See below. | `psg_weak_s0`, `psg_weak_s1`, `psg_strong_s0` |
| `recorded_args` | The log is not shipped. The recorded flags are in `tests/data/source_args`. | `adej_grptabh10kl_s0` |
| `job_generator` | The flags are those of the job files that made the paper's gRefCOCO runs. They equal the flag blocks of `configs/experiments.json`. For two families the run family itself is inferred, see below. | all gRefCOCO runs |
| `inferred` | No record of the flags is in this release. They follow the run name and the recorded runs of the same family, with the default memory profile. | see below |

### Three partly reconstructed runs

`psg_weak_s0`, `psg_weak_s1` and `psg_strong_s0` are the earliest runs of the paper. They are behind the PSG rows of Table 1 and the cheap-only photo of Fig. 1.
Their `args.json` was rewritten by later evaluations and shows an evaluation interval and a sleep setting that do not fit their own logs (`eval.jsonl` has steps 0, 20, 40, 60).
For these three runs the number of steps, the evaluation steps and the reward flags are certain. The other flags are taken from the seed 2 run of the same family, with the seed changed and `--eval_t1 0`.
So the launcher command for these three runs is the best available record, and a rerun cannot be expected to match them bit for bit.
Their shipped logs are unchanged, and the Table 1 numbers rebuilt from them equal the paper.

### Inferred flags

These runs have no flag record in this release. Their cells are `reference`.

- 7B with human labels: `q7_weak`, `q7_strong`, `ade7_weak`, `ade7_strong` (all seeds). Seeds 1 and 2 of `q7_labonly10xb`, `ade7_labonly10xb` and `ade7_grpsub10`.
- PSG 3B with the judge: `psg_jgrpsub10xb`, `psg_jgrpipw10xb`, `psg_jlabonly10xb`. Seeds 1 and 2 of `psg_jstrong`.
- PSG 7B with the judge: `psg7j_labonly10xb`. Seeds 1 and 2 of `psg7j_strong`, `psg7j_grpsub10xb`, `psg7j_grpipw10xb` and `psg7j_grptabh10kl`.
- ADE20K with the judge: every `adej_*` and `ade7j_*` run except `adej_grptabh10kl_s0`.

What is inferred is the memory flags, `--eval_t1` and, for ADE20K, the number of steps. The reward flags follow from the method and are the same as in the recorded runs of the method.
One name differs from the name the run was made under: `psg_jlabonly10xb_s0` follows the naming of the other PSG 3B judge runs (`psg_j<rule>`). The run behind the paper's cell was named `psgj_labonly10xb_s0`.

### gRefCOCO, strong score on every answer with the judge: run family inferred

Table 3 has two gRefCOCO cells for the judge on every answer: 0.449 ± 0.090 (3B) and 0.579 ± 0.007 (7B), three seeds each.
No record in this release ties these two numbers to a run name. The job files hold two run families that fit the row:

| Family | Launcher method | What it trains on |
|---|---|---|
| `gc3j_strong`, `gc7j_strong`, seeds 0 to 2 | `full --strong judge` | the judge scores every answer of every training image |
| `gts3j`, `gts7j`, seeds 0 to 2 | `full_subset --strong judge` | the judge scores every answer of a fixed random 10% of the training images (`--train_frac 0.1`) |

This release assigns the two cells to `gc3j_strong` and `gc7j_strong`, because the job generator describes the judge run of `gts*` as scoring every answer "as the main table's judge every answer row" does, which points to the first family as that row. This is an inference and not a record.
The Full bars of Fig. 4 on gRefCOCO are `gts3j_s0` and `gts7j_s0`. That part is recorded in `results/fig4_time.data.json`.
`python scripts/launch.py paper --item table3 --dataset grefcoco` reruns the first family. To rerun the other candidate:

```
python scripts/launch.py run --dataset grefcoco --model 3b --method full_subset --strong judge --seed 0 --start-judge --judge-gpu 1
```

Seeds 1 and 2 and `--model 7b` work the same way. The run names are `gts3j_s0` to `gts3j_s2` and `gts7j_s0` to `gts7j_s2`.

## 6. Two trainer files

The paper's numbers were produced by two versions of one trainer. This release ships both, each kept line for line as it ran, apart from three small edits: folders come from `care_paths.py`, `--task` accepts only the tasks of the paper, and the docstring at the top was rewritten.
A few comments and one error message that named files by their old location were reworded to the file names of this release. The training logic is unchanged.

| Task | Entry | Note |
|---|---|---|
| Object listing, PSG and ADE20K | `rl/train.py` | |
| Phrase grounding, gRefCOCO, 3B | `rl_grefcoco/train.py` | a fork of `rl/train.py` |
| Phrase grounding, gRefCOCO, 7B | `rl_grefcoco/train_offload.py` | a wrapper that starts `rl_grefcoco/train.py` |

The launcher picks the entry, so you use one command for all three datasets.

What the two trainers share: the audit selector and the calibration table (`rl/audit.py`, one file, imported by both), the model table (`policy/prompt.py`), the reward rules, the RLOO update and the evaluation loop.

What the fork adds or changes:

- The gRefCOCO task with its own prompt, parser, cheap checker and strong score (`verifier/grefcoco.py`). `--task` of the fork accepts only `grefcoco`.
- The KL cap can be checked every `--kl_every` steps. The paper's runs use 1, a check after every step.
- A judge call is tried up to `--judge_tries` times (default 5). A retry shows the judge its last reply and asks for the JSON alone. The listing trainer makes one call per answer. In both trainers an answer whose judge call fails stays unaudited.
- `--nobox_rule` instead of `--exact_invalid` and `--nobox_exact` for the known-score rule. `--train_frac` for the Full bar of Fig. 4 on gRefCOCO.
- Other log fields for timing, and no fixed KV cache size (`--kv_cache_gb`).

Merging the two files would need new GPU runs to confirm that nothing changed, so it was not done for this release.

### The shared `verifier/psg.py`

`rl_grefcoco/train.py` imports `verifier/psg.py` at the top, like the listing trainer. With `--task grefcoco` it calls only `verifier/grefcoco.py` for prompts, parsing and scores.
The fork was developed next to its own copy of `verifier/psg.py`. This release ships one `verifier/psg.py`, the one of the listing trainer.
This is safe because `--task` of the fork is limited to `grefcoco`, so no listing code of that file runs in a gRefCOCO run. Do not use `rl_grefcoco/train.py` for PSG or ADE20K.

### The 7B wrapper and the detector

`rl_grefcoco/train_offload.py` keeps the policy weights in CPU memory outside the gradient step, so the 7B policy fits a 40 GB GPU.
It also moves the OWLv2 detector of the listing tasks off the GPU for the gradient step (`psg.OwlCheck`, hooked in `install` at `rl_grefcoco/train_offload.py:82`).
The gRefCOCO detector (`OwlRef` in `verifier/grefcoco.py`) is not hooked and stays on the GPU. The paper's gRefCOCO 7B runs ran this way, so the wrapper is unchanged.
For runs with the judge the wrapper also installs `rl_grefcoco/judge_guard.py`, which retries a judge call when the server does not answer.
So 3B gRefCOCO judge runs retry inside the trainer only (`--judge_tries`), and 7B runs add the guard's retries on top. The paper's runs ran this way.

### Code the paper does not use

Both trainers contain reward rules and audit selections that no paper run uses, and the branch of an older synthetic task.
Four helper modules of that task (`verifier/checks.py`, `verifier/metrics.py`, `verifier/parse.py`, `verifier/verifiers.py`) are shipped unchanged because both trainers import them at the top. Its data and its experiments are not part of this release.
The launcher offers only the methods of the paper.

## 7. Statements of the paper that no script of this release rebuilds

| Statement | What this release holds |
|---|---|
| All gRefCOCO numbers | The paper's values as `reference` and the commands to rerun them. |
| Table 3, standard deviations of the eleven cells with one seed | The printed values (section 2). |
| Fig. 4, the 12 bars | The values in `results/fig4_time.data.json`. The supplement states the hardware of these measurements. The times you measure depend on your GPU. |
| Introduction: variance of the CARE reward relative to IPW, lower by 69% on PSG and by 78% on ADE20K | No script of this release prints these two numbers. The related quantity that is rebuilt is the noise ratio of Supp. Table S2: `python analysis/care_checks.py --check` gives a CARE to IPW ratio of 0.59 on PSG and 0.29 on ADE20K per image (0.52 and 0.31 per answer). It is the ratio of the audit noise terms of the two rewards, `(1 - p) / p` times the mean squared error of the estimate after the leave-one-out centring, measured on the training answers of the CARE runs. |
| Supp. Table S1 | Typed. `configs/experiments.json` holds the same settings and is what the launcher uses. |
| Judge against labels on gRefCOCO (supplement text) | `reference`, the numbers are in `results/paper_numbers.json` (block `supp_judge_vs_labels`). `python analysis/supp_gref_judge.py` rebuilds them from your own gRefCOCO runs. |

## 8. What a rerun can and cannot match

- Seeds fix the image order, the sampling seeds and the audit coins. GPU arithmetic is not bit for bit the same across hardware and library versions, so a rerun gives close and not identical numbers. Compare with the spread over seeds in the tables.
- Keep `--protocol as_run` for the same random stream as the paper's run (section 4.3).
- The pinned environment is `uv.lock`. `requirements-lock.txt` is the full environment of the PSG and ADE20K runs.
- The three partly reconstructed runs (section 5) and the runs with inferred flags may differ in flags that change the random stream or the memory use.
- gRefCOCO CARE runs use the rounded KL cap unless you measure your own.

# results/

Small logs of the paper's runs, the paper's numbers, and expected outputs of the analysis scripts.
With these files the tables and figures listed below can be rebuilt on a laptop, with no GPU and no dataset
(`pip install -r requirements-cpu.txt` is enough for that).
There are no checkpoints and no images here. Total size is about 15 MB.

Your own runs go to `runs/` at the repository root (or `CARE_RUNS`). The analysis scripts look there first
and fall back to `results/runs/`. Script outputs go to `results/out/` and `figures/out/`, which git ignores.

## Files

| Path | What it is | Used by |
|---|---|---|
| `runs/<name>/` | Logs of 75 paper runs, see below | all analysis and figure scripts |
| `paper_numbers.json` | Every number of the paper's tables, keyed by cell id, with a provenance class | `analysis/make_tables.py`, `analysis/hack_metrics.py`, `--check` modes |
| `kl_caps.json` | The KL cap (kappa) of each dataset and model size, with its origin | `scripts/launch.py` (`--kappa paper`), `analysis/care_checks.py` |
| `fig4_time.data.json` | The 12 bars of Fig. 4, split into five time components | `figures/make_fig4_time.py` |
| `labels_mini/psg_mini.json`, `labels_mini/ade_mini.json` | Labels of 40 held-out images per dataset, see `NOTICE.md` | `figures/make_supp_figs.py` when `data/` is missing |
| `expected/care_checks.md`, `expected/care_checks.json` | Expected output of `analysis/care_checks.py` (Supp. Table S2, PSG and ADE20K) | tests, manual comparison |
| `expected/hack_metrics.json` | Expected output of `analysis/hack_metrics.py` (Table 1, PSG and ADE20K, per seed) | tests, manual comparison |
| `expected/supp_qual.json` | Expected output of `figures/make_supp_figs.py` with all five parts (Supp. Table S3, Figs. S1 to S4). The keys `evolution`, `evolution_rule` and `random` belong to the two parts that need the dataset images | tests, manual comparison |
| `NOTICE.md` | Source and terms of the third-party material | |

## Provenance classes in `paper_numbers.json`

Each cell has `mean`, `std`, `n_seeds` and `provenance`. Some cells also have `per_seed` or a `note`.

| Class | Meaning |
|---|---|
| `recomputed` | Every run behind the number is in `results/runs`. The scripts rebuild the number and `--check` compares it with the paper. |
| `partly_recomputed` | Some of the paper's seeds are in `results/runs`. `per_seed` gives the paper's value of each seed, so the shipped seeds can be checked. |
| `reference` | The logs are not part of this release. The number is the paper's. Tables print it marked as a reference. The command that reruns it is in `docs/RUNS.md`. |

Cell ids: `table2` and `table3` use `<dataset>/<model>/<row>`, `table1` uses `<dataset>/<row>/<metric>`,
`supp_s2` uses `<dataset>/<metric>`, `supp_s3` uses `<dataset>/<row>/<metric>`.
Datasets are `psg`, `ade`, `grefcoco`. Models are `3b`, `7b`.
Rows are `untrained`, `cheap`, `full`, `audited_only`, `substitution`, `ipw`, `care`.
The file holds values only. Run names, seeds and steps are in `configs/paper_runs.json`.
Next to the tables it has four blocks: `gains` (`not_quoted` lists the gains that follow from the cells but are
not printed in the paper), `judge_calls`, `supp_judge_vs_labels` (the judge against labels numbers of the
supplement text, gRefCOCO, reference) and `fig4_hours`.

Counts: Table 2 has 17 recomputed, 2 partly recomputed and 23 reference cells.
Table 3 has 1 recomputed, 4 partly recomputed and 25 reference cells.
Table 1, Supp. Table S2 and Supp. Table S3 are recomputed for PSG and ADE20K and reference for gRefCOCO.
All gRefCOCO numbers are reference numbers.

Notes on single values:
- `std` is `null` where the paper prints no spread (untrained rows, Table 1, the supplement tables).
- Some Table 3 cells have one seed and still a `std`. That `std` is the value printed in the paper. A single
  log cannot rebuild it.
- `gains.table2.average` is the paper's average over five settings. ADE20K 7B is left out of it.
- Gains are computed from the rounded table cells and rounded half up (62.5 gives 63).

## Run folders

75 folders in `runs/`. The folder name is the paper's run name. `docs/RUNS.md` maps each name to its
launcher command.

| Group | Runs | Files |
|---|---|---|
| Table 2 and supplement, 3B, labels (36) | `{psg_weakxb, psg_strongxb, psg_labonly10xb, psg_grpsub10xb, psg_grpipw10xb, psg_grptabh10kl, ade_weak, ade_strong, ade_labonly10xb, ade_grpsub10, ade_grpipw10xb, ade_grptabh10kl}_s{0,1,2}` | `args.json`, `eval.jsonl`, `train.jsonl`, all `eval_samples_*.jsonl` (none in the `*_labonly10xb` runs), `answers.jsonl.gz` in the six `*_grptabh10kl` runs |
| Table 1 and Fig. 1, PSG runs without the known-score rules (9) | `{psg_weak, psg_grpsub10, psg_strong}_s{0,1,2}` | `args.json`, `eval.jsonl`, `train.jsonl`, `eval_samples_0060.jsonl` |
| 7B, labels (18) | `{q7_grptabh10kl, q7_grpipw10xb, q7_grpsub10, ade7_grptabh10kl, ade7_grpipw10xb}_s{0,1,2}`, `q7_labonly10xb_s0`, `ade7_grpsub10_s0`, `ade7_labonly10xb_s0` | `args.json`, `eval.jsonl`, `train.jsonl` |
| 32B judge in training (8) | `psg_jgrptabh10kl_s{0,1,2}`, `psg_jstrong_s0`, `psg7j_{strong, grpsub10xb, grpipw10xb, grptabh10kl}_s0` | `args.json`, `eval.jsonl`, `train.jsonl` |
| Kappa measurement (4) | `klmeas_psg`, `klmeas_ade`, `klmeas_psg7`, `klmeas_ade7` | `args.json`, `eval.jsonl`, `train.jsonl` |

On top of these files:
- The 30 runs behind Table 1 (the ten 3B families `psg_weak`, `psg_grpsub10`, `psg_strong`, `psg_grpipw10xb`,
  `psg_grptabh10kl` and the same five for `ade`, three seeds each) have two per-image row files, gzipped: the
  untrained policy (step 0) and the final policy. See "Row files" below.
- `eval_t1.jsonl` is in the 60 folders where the run wrote it.

File kinds:

| File | Content |
|---|---|
| `args.json` | The flags of the run as the trainer saved them |
| `train.jsonl` | One row per training step: mean reward, cheap and strong score, audit share, loss, KL, timings |
| `eval.jsonl` | One row per evaluation: greedy answers on the 300 held-out images. `rs` is the strong score, `rc` the cheap score |
| `eval_t1.jsonl` | The same evaluation with sampling at temperature 1. Present only if the run was trained with `--eval_t1 1` or re-evaluated later |
| `eval_samples_<step>.jsonl` | The greedy answer text of the first 40 held-out images at that step |
| `eval_rows_<step>.jsonl.gz`, `eval_re_rows_<step>.jsonl.gz` | Per-image scores of one evaluation, 300 rows |
| `answers.jsonl.gz` | Every training answer of a CARE run with its scores. Read by `analysis/care_checks.py` and the calibration figure |

### Row files

Table 1 compares each final answer with the untrained policy's answer to the same image. A run has either
`eval_rows_0000` and `eval_rows_<last step>` (written during training) or `eval_re_rows_0000` and
`eval_re_rows_<last step>` (written by a later re-evaluation from the checkpoint, `scripts/launch.py reeval`).
If both kinds existed, the `eval_re_rows` pair was taken, as in the paper. The last step is 60 for PSG and 120
for ADE20K. Use `analysis.common.read_jsonl`, which reads the `.gz` files.

### Things to know when reading the logs

- ADE20K 3B runs trained for 120 steps. Tables 2 and 3 read step 60. Table 1, the ADE20K panel of Fig. 3 and
  Supp. Table S2 use step 120 or all 120 steps.
- `args.json` of a run that was re-evaluated later has `eval_only: 2` and `resume: 1`. The re-evaluation rewrote
  the file, so `eval_t1` and for three old runs (`psg_weak_s0`, `psg_weak_s1`, `psg_strong_s0`) also `eval_every`
  and `sleep` are not the training values. In `ade_grpsub10_s1`, `ade_grpsub10_s2`, `ade_grpipw10xb_s1` and
  `ade_grpipw10xb_s2` the entry `gpu_util: 0.42` is the value of the later evaluation as well. These four runs
  trained with 0.35, which is what the launcher uses. `configs/paper_runs.json` holds the flags as trained and
  says how each was derived. Whether a run trained with `--eval_t1 1` is read from `eval_t1.jsonl`: it has a row for step 0
  only in that case.
- `psg_jstrong_s0` was made before the trainer logged `n_judge_calls`. `analysis/judge_calls.py` derives its
  calls from `audited`.
- Eight shipped runs are not the ones behind the paper's cell of the same family: `q7_grpsub10_s{0,1,2}`,
  `q7_grpipw10xb_s{0,1,2}`, `ade7_grpsub10_s0` and `psg_jstrong_s0`. The paper's numbers for those cells come
  from other runs of the same setting whose logs are not in this release. The cells are marked `reference`, and
  the `note` of each cell gives the value of the shipped runs.
- `kl_caps.json`: the four PSG and ADE20K values are the median of `kl_step` over steps 2 to 10 of the shipped
  `klmeas_*` runs. The two gRefCOCO values are rounded.
- `fig4_time.data.json`: the `source` field of a row names the runs behind the bar. Those runs are not
  shipped. `figures/make_fig4_time.py --from-runs` measures your own runs.

## How the folders were made

- Files were copied from the original run folders. No log line was edited, reordered or removed.
- Left out: checkpoints and adapters, `answers.jsonl` of all runs but the six 3B CARE runs, `run_info.json`
  (it records the machine), the sample and row files of the temperature 1 evaluation, dataset images.
- The row files were compressed with gzip. Their content is unchanged.
- `expected/hack_metrics.json` keeps the PSG and ADE20K entries of the five rows of Table 1. The other expected
  files are unchanged script outputs. `expected/supp_qual.json` is the output of the shipped
  `figures/make_supp_figs.py` run with the datasets present, so it also has the numbers of the two image parts.
- `fig4_time.data.json`: the `source` strings were reworded by hand. All numbers are unchanged.
- `paper_numbers.json` was typed from the paper. `kl_caps.json` holds the values the runs were started with.

## Path and identity rule

No shipped file may hold an absolute path, a user name, a host name, an e-mail address or a token.
Every file here was scanned for these, including the content of the `.gz` files.

- `args.json`: the trainer saves flags only. None of the 75 files holds a path, so none was rewritten. The only
  address is the default `judge_url` `http://localhost:8011/v1`, and `judge_model` is a public model id.
- If you add logs of your own runs to this folder, apply the same rule: replace any absolute path in
  `args.json` with a path relative to the repository root, and do not add `run_info.json`.
- The six `answers.jsonl.gz` files hold raw model answers. A few malformed answers contain text that the model
  made up and that looks like an address: 45 web links (for example to `example.com`) and, in
  `runs/ade_grptabh10kl_s0/answers.jsonl.gz`, one string shaped like a home folder path with the placeholder
  user name `username`. None of them is a real path or an address of this project. They were kept so that the
  logs stay unchanged. A scan that opens the `.gz` files will report them.

## Sizes

About 15 MB in 536 files. The largest files are the three `answers.jsonl.gz` of the ADE20K CARE runs
(1.5 MB each). No file is above 2 MB.

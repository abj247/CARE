# Slurm

`care_job.sbatch` runs one call of `scripts/launch.py` as a job. Edit `--account`, `--partition` and the
environment lines in the file once. Submit from the repository root.

One run:

```
mkdir -p logs
sbatch --export=ALL,CARE_LAUNCH_ARGS="run --dataset psg --model 3b --method care --seed 0" scripts/slurm/care_job.sbatch
```

One judge run (two GPUs, the launcher starts the judge server on the second one):

```
sbatch --gres=gpu:2 --cpus-per-task=24 --mem=128G --time=06:00:00 \
  --export=ALL,CARE_LAUNCH_ARGS="run --dataset grefcoco --model 3b --method care --seed 0 --strong judge --start-judge" \
  scripts/slurm/care_job.sbatch
```

One table, one job per run (the names come from the launcher):

```
for name in $(python scripts/launch.py list --item table2 --dataset grefcoco --json | python -c "import json,sys; print(' '.join(r['name'] for r in json.load(sys.stdin)))"); do
  sbatch --job-name=$name --export=ALL,CARE_LAUNCH_ARGS="name $name" scripts/slurm/care_job.sbatch
done
```

`paper --item table2` in one job also works. It trains the runs one after another, so give it enough time.

Wall time to ask for, per run of 60 steps on one 40 GB GPU (about 2.5 times the measured time, so slow nodes
and retries fit):

| Run | `--time` |
|---|---|
| 3B, human labels | 05:00:00 |
| 7B, human labels | 06:00:00 |
| 3B, judge on audited answers (2 GPUs) | 06:00:00 |
| 7B, judge on audited answers (2 GPUs) | 07:00:00 |
| judge on every answer (2 GPUs) | 08:00:00 to 09:00:00 |
| KL cap measurement (`launch.py kappa`) | 01:30:00 |

ADE20K runs of the paper train 120 steps under the default protocol; double the time or add `--set steps=60`.
A job that hits its limit can be submitted again. The launcher resumes from the last checkpoint and skips
runs that are finished.

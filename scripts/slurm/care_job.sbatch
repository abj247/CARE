#!/bin/bash
#SBATCH --job-name=care
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm_%x_%j.out
#
# One call of scripts/launch.py as a Slurm job. Submit from the repository root (see scripts/slurm/README.md):
#   mkdir -p logs
#   sbatch --export=ALL,CARE_LAUNCH_ARGS="run --dataset psg --model 3b --method care --seed 0" scripts/slurm/care_job.sbatch
#
# Judge runs need a second GPU for the judge server. Ask for it and let the launcher start the server:
#   sbatch --gres=gpu:2 --cpus-per-task=24 --mem=128G --export=ALL,CARE_LAUNCH_ARGS="run --dataset grefcoco --model 3b \
#       --method care --seed 0 --strong judge --start-judge" scripts/slurm/care_job.sbatch
# The trainer takes the first GPU of the job and the judge the second.
#
# Edit --account and --partition above, and the two lines below that set up your environment.
# The launcher resumes from the last checkpoint (every 20 steps), so a requeued or resubmitted job continues.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
# source .venv/bin/activate          # uv environment, or: conda activate care
# export HF_HOME=/path/to/model/cache
python scripts/launch.py ${CARE_LAUNCH_ARGS:?set CARE_LAUNCH_ARGS, see the comment at the top of this file}

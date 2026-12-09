#!/bin/bash
# Serve the 32B judge as an OpenAI style API. Judge runs (--strong judge) send their audited answers here.
#
# Usage: GPU=1 bash scripts/serve_judge.sh              a 48 GB GPU that also does other work (UTIL=0.6)
#        GPU=1 UTIL=0.9 bash scripts/serve_judge.sh     the judge has the GPU to itself
#        GPU=1 EXTRA=--enforce-eager bash scripts/serve_judge.sh     a 40 GB GPU
# `python scripts/launch.py ... --start-judge --judge-gpu 1` starts and stops this script for you.
#
# UTIL is the share of GPU memory vLLM may use. The AWQ weights take about 20 GB, the rest is KV cache.
# With UTIL=0.5 on 48 GB the server fails for lack of KV cache at 4096 tokens, so the default is 0.6.
# Judge prompts are about 2500 tokens, so a 4096 token limit is enough.
# --enforce-eager saves the memory of CUDA graphs on a small or crowded GPU.
#
# The server must see the same files as the trainer: the trainer sends image paths, not images.
# vLLM reads local images only from below one folder, care_paths.MEDIA_ROOT (see care_paths.py).
# The script stops if that folder is refused.
#
# The server listens on 127.0.0.1. Set HOST=0.0.0.0 only on a trusted network: anyone who can reach
# the port can use the model and read the images below MEDIA_ROOT.
#
# Variables: GPU (0), UTIL (0.6), PORT (8011), HOST (127.0.0.1), MAXLEN (4096, the token limit of a request),
# EXTRA (more vllm options), PYTHON (python, used to read care_paths), VLLM (the vllm program).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
MEDIA_ROOT="$("$PY" - <<'PYEOF'
import sys
import care_paths
try:
    print(care_paths.MEDIA_ROOT)
except care_paths.MediaRootError as e:
    sys.exit("error: " + str(e))
PYEOF
)"
# The vllm program: VLLM if set, else the one next to PYTHON, else the one on the PATH.
if [ -z "${VLLM:-}" ]; then
  VLLM=vllm
  if [ -n "${PYTHON:-}" ] && [ -x "$(dirname "$PYTHON")/vllm" ]; then VLLM="$(dirname "$PYTHON")/vllm"; fi
fi
export CUDA_VISIBLE_DEVICES=${GPU:-0}
exec "$VLLM" serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ --host "${HOST:-127.0.0.1}" --port ${PORT:-8011} \
  --max-model-len ${MAXLEN:-4096} --gpu-memory-utilization ${UTIL:-0.6} --max-num-seqs 16 \
  --limit-mm-per-prompt '{"image": 1}' --allowed-local-media-path "$MEDIA_ROOT" --seed 0 ${EXTRA}

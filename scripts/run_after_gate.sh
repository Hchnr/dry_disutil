#!/usr/bin/env bash
# Keep formal math/code generation separate from all decisions on diagnostics.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
python="${DRY_PYTHON:-.venv/bin/python}"
mkdir -p results/generation results/logs
exec 9>results/generation/.gate.lock
flock -n 9 || { echo "Another gate watcher is active" >&2; exit 1; }
for file in results/s/olmo-{math,code}/m1.json results/generation/{olmo-math,olmo-code,allocate}/diag.done.json; do
    while [[ ! -s "$file" ]]; do sleep 10; done
done
"$python" -m drydistill.generation_report gate
date
pids=()
if "$python" -c 'import json, sys; sys.exit(not json.load(open("results/generation/gate.json"))["start_m3"])'; then
    "$python" -u -m drydistill.fusion_export --methods m3 --device "cuda:${M3_GPU:-0}" >results/logs/m3_export.log 2>&1
    "$python" -u scripts/eval_queue.py --groups m3 --device "cuda:${M3_GPU:-0}" --fused >results/logs/m3_common.log 2>&1 &
    pids+=("$!")
fi
for gpu in ${FORMAL_GPUS:-1 3}; do
    "$python" -u scripts/generation_queue.py --device "cuda:$gpu" --mode formal >"results/logs/formal$gpu.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
date

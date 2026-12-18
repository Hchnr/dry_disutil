#!/usr/bin/env bash
# Run the two M1-S OLMo diagnostics sequentially as soon as each teacher is ready.
# Re-running resumes from atomically published m1.json files.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
gpu="${SINGLE_GPU:-1}"
python="${SINGLE_PYTHON:-.venv/bin/python}"
mkdir -p results/s
exec 9>results/s/.olmo.lock
flock -n 9 || { echo "Another S probe is already running" >&2; exit 1; }
while true; do
    pending=0
    for model in olmo-math olmo-code; do
        if [[ -s "results/s/$model/m1.json" ]]; then
            continue
        fi
        pending=1
        [[ -s "data/models/$model/source.json" ]] || continue
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
        ((free >= 24576)) || continue
        log="results/s/$model-m1.log"
        echo "$(date -u +%FT%TZ) Starting $model on GPU $gpu with $free MiB free"
        CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m drydistill.single_probe \
            --model "$model" --batch 1 >"$log" 2>&1 || { tail -25 "$log"; exit 1; }
        "$python" scripts/single_report.py
        tail -2 "results/s/$model/summary.md"
    done
    if ((pending == 0)); then
        "$python" scripts/single_report.py
        exit 0
    fi
    sleep 25
done

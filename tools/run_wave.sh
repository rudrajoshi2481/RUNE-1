#!/bin/bash
# usage: run_wave.sh <tag> <model1> <model2> ...
TAG=$1; shift
cd "/home/rudra/Desktop/Deeplearning Model for runbook"
pids=()
for model in "$@"; do
  OMP_NUM_THREADS=2 .venv/bin/python src/run_experiments.py \
    --data data/imported_9d61a5ea70d4c663/runbook data/share_runbooks/share_data_runbook \
    --hub-packages data/hub_packages \
    --trash trash --split random-runbook \
    --models "$model" --run-tag "$TAG" \
    > "trash/wave_${TAG}_${model}.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc

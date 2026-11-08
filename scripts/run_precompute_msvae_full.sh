#!/usr/bin/env bash
# Pass a local JSONL manifest followed by optional precompute arguments.
set -eu
cd "$(dirname "$0")/.."
rows=${1:?Pass a JSONL manifest}
shift
mkdir -p logs
IFS=, read -ra devices <<< "${GPUS:-0,1,2,3}"
pids=()
for rank in "${!devices[@]}"; do
  CUDA_VISIBLE_DEVICES="${devices[$rank]}" "${PYTHON:-python3}" tools/precompute_msvae_full.py \
    --rows "$rows" --rank "$rank" --world "${#devices[@]}" "$@" >>"logs/precompute_msvae_full.rank$rank.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

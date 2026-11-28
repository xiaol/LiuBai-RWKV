#!/usr/bin/env bash
# WildSongBench run for one LiuBai song checkpoint: 192 prompts x 2 candidates (WSB seeds 831001 / 831019; our sampler takes
# one seed per process, so prompt i does not get seed base+i as YuE2 does), then tools/wsb/score.py (PER best-of-2 + all
# local metrics). GPU job: it refuses to start while s1 (train_liubai_song.py) runs, and never stops or resumes s1 itself
# (rule: never put jobs on GPUs while s1 may run; eval only when the user asks).
#
# usage: CKPT=out/liubai_song/s1/M_ema_s50000.pt NAME=s1_50k [CFG=1.5] [GPUS=0,1,2,3] [WSB=all] bash scripts/run_wsb.sh
#        SCORE_ONLY=1 NAME=s1_50k bash scripts/run_wsb.sh     (re-score existing candidates)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NAME:?NAME=...}"; CFG=${CFG:-1.5}; GPUS=${GPUS:-0,1,2,3}; WSB=${WSB:-all}; STEPS=${STEPS:-24}
OUT=out/wsb/$NAME; GEN_PY=venvs/yue2/bin/python; SCORE_PY=${WSB_PY:-/root/envs/wsb-venv/bin/python}
mkdir -p $OUT logs
if ps -eo args | grep -q "[t]rain_liubai_song.py"; then
  echo "s1 (train_liubai_song.py) is running: not starting a GPU job. Stop it deliberately first." >&2; exit 1
fi
IFS=, read -ra G <<< "$GPUS"; NP=${#G[@]}
if [ -z "${SCORE_ONLY:-}" ]; then
  : "${CKPT:?CKPT=...}"
  for c in 0 1; do
    seed=$([ $c = 0 ] && echo 831001 || echo 831019); pids=()
    for p in $(seq 0 $((NP - 1))); do
      CUDA_VISIBLE_DEVICES=${G[$p]} $GEN_PY tools/gen_song.py --ckpt $CKPT --out $OUT/c$c --wsb $WSB --cfg $CFG --steps $STEPS \
        --seed $seed --part $p --parts $NP > logs/wsb_${NAME}_c${c}.part$p.log 2>&1 & pids+=($!)
    done
    for x in "${pids[@]}"; do wait $x || { echo "generation failed (see logs/wsb_${NAME}_c${c}.part*.log)" >&2; exit 1; }; done
  done
fi
# score: one metric family per GPU would be faster, but receipts are cached, so a sequential pass on one GPU is simple + resumable
CUDA_VISIBLE_DEVICES=${G[0]} $SCORE_PY tools/wsb/score.py --cand $OUT/c0 --cand $OUT/c1 --out $OUT/score --name "$NAME cfg$CFG" \
  --device cuda:0 ${METRICS:+--metrics $METRICS} 2>&1 | tee logs/wsb_${NAME}_score.log

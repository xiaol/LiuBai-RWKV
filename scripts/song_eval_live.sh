#!/bin/bash
# Whole-song test of s1 exports WITHOUT pausing s1 (user 2026-11-28: "don't pause the training").
# s1 leaves ~10 GB per GPU, so one generation process splits the 5.1B's layers over all 4 GPUs (tools/gen_song.py --devices,
# ~2.6 GB of weights per GPU, eager steps), generates the 16 held-out songs of data/song_test16.json in one batch (CFG 3,
# 24 steps), then MSVAE decode, Qwen3-ASR transcripts + letter CER on GPU 0 (one model at a time), and rebuilds the player page.
# Same songs / settings / scorer as scripts/song_eval_chain.sh, so the results sit in the same table (out/song_eval/s1_<k>k).
# s1 is never touched; it runs slower while the test shares the GPUs.
# usage: STEPS="180000" bash scripts/song_eval_live.sh      (STEPS = list; each waits for out/liubai_song/s1/M_ema_s<STEP>.pt)
#        WATCH=1 bash scripts/song_eval_live.sh            (every export from the newest untested one on)
# Guard: waits until every GPU has >= MIN_FREE MiB free (default 9000). Log: logs/song_eval_live.log
cd /root/x/rwkv-music
S1=out/liubai_song/s1; EV=out/song_eval; PY=venvs/yue2/bin/python; T=data/song_test16.json; CFG=${CFG:-3}; MIN_FREE=${MIN_FREE:-9000}
mkdir -p $EV logs
free_ok() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk -v m=$MIN_FREE '$1 < m' | wc -l)" = 0 ]; }
test_step() {
  local STEP=$1 CK=$S1/M_ema_s$1.pt G=$EV/s1_$(($1 / 1000))k t0=$(date +%s)
  [ "$CFG" != 3 ] && G=${G}_cfg$CFG
  echo "$(date) waiting for $CK"
  until [ -f $CK ] && $PY -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1])" $CK 2>/dev/null; do sleep 120; done
  until free_ok; do echo "$(date) GPUs below ${MIN_FREE} MiB free, waiting"; sleep 300; done
  rm -rf $G
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY tools/gen_song.py --ckpt $CK --out $G --test $T --devices 0,1,2,3 --cfg $CFG > logs/song_eval_live_s1_$STEP.gen.log 2>&1 \
    || { echo "$(date) generation $STEP FAILED: $(tail -2 logs/song_eval_live_s1_$STEP.gen.log)"; return 1; }
  echo "$(date) generation $STEP ok ($(( $(date +%s) - t0 )) s)"
  CUDA_VISIBLE_DEVICES=0 /root/envs/qwen-asr-venv/bin/python tools/transcribe_song_qwen.py $G > logs/song_eval_s1_$STEP.score.log 2>&1 &&
    $PY tools/score_song.py $G >> logs/song_eval_s1_$STEP.score.log 2>&1 || { echo "$(date) score $STEP FAILED"; return 1; }
  echo "$(date) score $STEP ($(( $(date +%s) - t0 )) s): $(grep '^== ' logs/song_eval_s1_$STEP.score.log)"
  cols=""; [ -f $EV/recon/score.json ] && cols="recon=$EV/recon"
  for d in $(ls -d $EV/s1_*k $EV/s1_*k_cfg* 2>/dev/null | sort -t_ -k2 -n); do [ -f $d/score.json ] && cols="$cols $(basename $d)=$d"; done
  python3 tools/song_page.py $EV/player.html $cols
}
if [ "${WATCH:-0}" = 1 ]; then
  while true; do
    last=$(ls $S1/M_ema_s*.pt | sed 's/.*_s\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
    [ -f $EV/s1_$((last / 1000))k/score.json ] && last=$((last + 10000))
    test_step $last
  done
else
  for STEP in ${STEPS:?set STEPS or WATCH=1}; do test_step $STEP; done
  echo "$(date) done"
fi

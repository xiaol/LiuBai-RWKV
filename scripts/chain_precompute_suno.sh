#!/bin/bash
# Queue the suno94k MSVAE encode between the lyric and the audio phase (user 2026-11-17: "put them in the queue").
#
# Why between: suno94k is the only source with a style caption, 92.7k songs / 5.4k h = ~25 h of encode on 4 GPUs, while the
# audio phase is ~1.7M songs / ~4 weeks. Running it first means s1 sees style prompts in November instead of January.
#
# How: scripts/run_precompute_msvae_full.sh checks logs/precompute_msvae_full.stop BETWEEN phases, so this script
#   1. touches the stop file -> the runner exits when the lyric phase ends instead of starting the audio phase,
#   2. waits for the lyric ranks to exit (GPUs are full: s1 ~27 GB + one precompute rank ~9 GB of 40 GB),
#   3. runs the suno phase (tools/precompute_msvae_full.py --rows data/real_corpus/suno/suno94k_rows.jsonl),
#   4. removes the stop file and relaunches the runner, which re-scans the lyric phase (all done, ~0 rows) and goes on to
#      the audio phase as before.
# If this script dies between 1 and 4 the audio phase will NOT start by itself: rm logs/precompute_msvae_full.stop and
# re-run scripts/run_precompute_msvae_full.sh by hand.
# NOW=1: kill the lyric ranks instead of waiting for the phase to end (relaunch at step 4 resumes them).
# Stop before the suno phase starts: touch logs/precompute_suno.stop (and rm the precompute stop file).
# s1 is NOT touched: it only picks the new shards up at its next resume (needs --data-suno, on by default).
cd /root/x/rwkv-music; mkdir -p logs
GPUS=${GPUS:-0,1,2,3}; IFS=, read -ra G <<< "$GPUS"; W=${#G[@]}
ROWS=${ROWS:-data/real_corpus/suno/suno94k_rows.jsonl}
STOP=logs/precompute_msvae_full.stop

[ -f "$ROWS" ] || { echo "$(date '+%F %T') no rows file $ROWS (run tools/ingest_suno94k.py)"; exit 1; }
touch $STOP; echo "$(date '+%F %T') stop file set: the runner will not start the audio phase"
if [ "${NOW:-0}" = 1 ]; then                       # user 2026-11-17: pause the lyric phase now (resumable: atomic shards,
  echo "$(date '+%F %T') NOW=1: stopping the lyric phase"   # the shard in progress per rank is redone on relaunch)
  pkill -f run_precompute_msvae_full.sh; sleep 2; pkill -f 'precompute_msvae_full.py --phase lyric'
  sleep 60; pkill -9 -f 'precompute_msvae_full.py --phase lyric'
fi
while pgrep -f 'precompute_msvae_full.py --phase lyric' > /dev/null; do sleep 300; done
while pgrep -f run_precompute_msvae_full.sh > /dev/null; do sleep 60; done
echo "$(date '+%F %T') lyric phase done"
[ -f logs/precompute_suno.stop ] && { echo "$(date '+%F %T') suno stop file, leaving the pipeline stopped"; exit 0; }

# smoke test first: --rows has never run on a GPU. A failure here must not block the audio phase.
echo "$(date '+%F %T') smoke test (4 songs)"
rm -rf /tmp/suno_smoke
if ! CUDA_VISIBLE_DEVICES=${G[0]} venvs/yue2/bin/python tools/precompute_msvae_full.py --phase suno --rows "$ROWS" \
     --out /tmp/suno_smoke --limit 4 --shard-size 4 --workers 2 > logs/precompute_suno_smoke.log 2>&1; then
  echo "$(date '+%F %T') SMOKE TEST FAILED (logs/precompute_suno_smoke.log): skipping suno, resuming the corpus precompute"
  rm -f $STOP; exec bash scripts/run_precompute_msvae_full.sh
fi
echo "$(date '+%F %T') smoke ok: $(ls /tmp/suno_smoke/suno/*.npz | wc -l) shard"

echo "$(date '+%F %T') suno phase start ($(wc -l < $ROWS) rows)"
for ((r = 0; r < W; r++)); do
  CUDA_VISIBLE_DEVICES=${G[$r]} nice -n 5 venvs/yue2/bin/python tools/precompute_msvae_full.py --phase suno --rows "$ROWS" \
    --rank $r --world $W >> logs/precompute_msvae_full.suno.rank$r.log 2>&1 &
  sleep 20
done
wait; echo "$(date '+%F %T') suno phase done: $(ls /models/rwkv-music/data/lat_msvae_full/suno/*.npz 2>/dev/null | wc -l) shards"

rm -f $STOP
echo "$(date '+%F %T') relaunching the corpus precompute (lyric re-scan, then the audio phase)"
exec bash scripts/run_precompute_msvae_full.sh

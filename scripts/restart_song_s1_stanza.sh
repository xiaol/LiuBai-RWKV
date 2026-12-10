#!/bin/bash
# s1 -> stanza breaks as their own mark (user 2026-12-10 "do the fix in the next restart"; vae/lyric_marks.STANZA): a blank
# line / silence >= 6 s between lines becomes STANZA (own 1-row table wz) instead of a second BREAK. wz is new, so the dcp
# loads with allow_partial_load and wz starts as the BREAK row (same mechanics as the --marks 1 restart at 235k).
# modes:
#   AT=<step>  wait for the step-<AT> dcp save (rank 0 logs step <AT>+50 only after save() returns), stop s1, resume with
#              --stanza 1. Needs a working NCCL in a NEW process (the driver/library mismatch since 2026-12-05 blocks it,
#              so this mode is for use after that is resolved).
#   (no AT)    preflight + launch with --stanza 1 from the latest dcp: the post-reboot path (kill s1, reboot, remount
#              /models, run this with no AT).
# --stanza 1 is stored in config.json, so later plain resumes keep it (and a plain resume asserts wz exists).
# usage: AT=340000 nohup bash scripts/restart_song_s1_stanza.sh > logs/restart_song_s1_stanza.log 2>&1 &
#        nohup bash scripts/restart_song_s1_stanza.sh > logs/restart_song_s1_stanza.log 2>&1 &     # after the reboot
cd /root/x/rwkv-music; R=out/liubai_song/s1; L=logs/liubai_song_s1.rank0.log
if [ -n "$AT" ]; then
  echo "$(date) waiting for step $((AT + 50)) in $L"
  until grep -q "^step $((AT + 50)) " $L; do sleep 30; done
  echo "$(date) dcp at $AT saved; stopping s1"
  pkill -f "run_liubai_song.sh $R"; pkill -f "train_liubai_song.py --out $R"
  while pgrep -f "train_liubai_song.py --out $R" > /dev/null; do sleep 10; done
  sleep 20
  for r in 0 1 2 3; do mv $L$r $L$r.to${AT}.log 2>/dev/null || mv logs/liubai_song_s1.rank$r.log logs/liubai_song_s1.rank$r.to${AT}.log; done
else
  pgrep -f "train_liubai_song.py --out $R" > /dev/null && { echo "$(date) s1 still running; stop it first (or set AT)"; exit 1; }
  nvidia-smi > /dev/null 2>&1 || { echo "$(date) nvidia-smi still broken (driver mismatch): reboot, then rerun"; exit 1; }
  mountpoint -q /models || { echo "$(date) /models not mounted: mount it first (see docs/MOVE_CHECKLIST.md)"; exit 1; }
  ls /models/rwkv-music/data/lat_msvae_full/lyric/r0_00000.npz > /dev/null || { echo "$(date) no shards under /models"; exit 1; }
  [ -f $R/dcp/.metadata ] || { echo "$(date) no $R/dcp to resume from"; exit 1; }
  for r in 0 1 2 3; do [ -f logs/liubai_song_s1.rank$r.log ] && mv logs/liubai_song_s1.rank$r.log logs/liubai_song_s1.rank$r.pre${AT_STAMP:-stanza}.log; done
fi
echo "$(date) relaunching s1 --stanza 1"
GPUS=0,1,2,3 nohup bash scripts/run_liubai_song.sh $R --steps 755000 --stanza 1 > /dev/null 2>&1 &
until grep -qE "^step [0-9]+ |Error|Traceback" $L 2>/dev/null; do sleep 30; done
grep -E "stanza:|marks:|resumed|Error|Traceback|^step" $L | tail -6
echo "$(date) restart done"

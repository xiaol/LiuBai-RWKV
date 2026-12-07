#!/bin/bash
# s1 -> phrasing marks in the cursor (user 2026-12-02 "yes do the step 1 and restart s1"; vae/lyric_marks.py): wait for the
# step-$AT dcp save (rank 0 logs step $AT+50 only after save() returns), stop s1, archive the logs, resume from that dcp with
# --marks 1 (stored in config.json, later plain resumes keep it). The tiny resume test (train -> --marks 1 -> plain) passed before.
# usage: AT=235000 nohup bash scripts/restart_song_s1_marks.sh > logs/restart_song_s1_marks.log 2>&1 &
cd /root/x/rwkv-music; AT=${AT:-235000}; R=out/liubai_song/s1; L=logs/liubai_song_s1.rank0.log
echo "$(date) waiting for step $((AT + 50)) in $L"
until grep -q "^step $((AT + 50)) " $L; do sleep 30; done
echo "$(date) dcp at $AT saved; stopping s1"
pkill -f "run_liubai_song.sh $R"; pkill -f "train_liubai_song.py --out $R"
while pgrep -f "train_liubai_song.py --out $R" > /dev/null; do sleep 10; done
sleep 20
for r in 0 1 2 3; do mv logs/liubai_song_s1.rank$r.log logs/liubai_song_s1.rank$r.to${AT}.log; done
echo "$(date) relaunching s1 --marks 1"
GPUS=0,1,2,3 nohup bash scripts/run_liubai_song.sh $R --steps 755000 --marks 1 > /dev/null 2>&1 &
until grep -qE "^step $((AT + 50)) |Error|Traceback" $L 2>/dev/null; do sleep 30; done
grep -E "marks:|resumed|Error|Traceback|^step" $L | tail -4
echo "$(date) restart done"

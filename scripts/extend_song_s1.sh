#!/bin/bash
# Extend s1's cosine schedule without losing steps: wait until the trainer has finished the step-$AT dcp save
# (rank 0 logs step $AT+50 only after save() returns), stop s1, archive the logs, resume from that dcp with --steps $NEW.
# usage: AT=25000 NEW=300000 nohup bash scripts/extend_song_s1.sh > logs/extend_song_s1.log 2>&1 &
cd /root/x/rwkv-music; AT=${AT:-25000}; NEW=${NEW:-300000}; L=logs/liubai_song_s1.rank0.log
echo "$(date) waiting for step $((AT + 50)) in $L"
until grep -q "^step $((AT + 50)) " $L; do sleep 60; done
echo "$(date) dcp at $AT saved; stopping s1"
pkill -f "run_liubai_song.sh out/liubai_song/s1"; pkill -f "train_liubai_song.py --out out/liubai_song/s1"
while pgrep -f "train_liubai_song.py --out out/liubai_song/s1" > /dev/null; do sleep 10; done
sleep 20
for r in 0 1 2 3; do mv logs/liubai_song_s1.rank$r.log logs/liubai_song_s1.rank$r.to${AT}.log; done
echo "$(date) relaunching s1 --steps $NEW"
GPUS=0,1,2,3 nohup bash scripts/run_liubai_song.sh out/liubai_song/s1 --steps $NEW > /dev/null 2>&1 &
sleep 900
grep -E "resumed|^step" $L | tail -3
echo "$(date) extend done"

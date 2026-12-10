#!/bin/bash
# Armed 2026-12-10 (user: "schedule the restart training with new fix"). Waits for the dcp save at step $AT, stops s1,
# and reboots: the 580.178 kernel module vs 580.196 userspace mismatch (2026-12-05 unattended upgrade) makes every NEW
# CUDA process fail nvmlInit, so the stanza restart cannot start until the host boots the 580.196 module. After the boot,
# liubai-s1-models.service mounts /models and liubai-s1.service starts s1 with --stanza 1 on its own.
# rank 0 logs step <AT>+50 only after save() returns (see scripts/restart_song_s1_stanza.sh), so that line means the dcp
# on disk is at $AT.
# usage: nohup bash scripts/stop_s1_and_reboot.sh > logs/stop_s1_and_reboot.log 2>&1 &
cd /root/x/rwkv-music || exit 1
R=out/liubai_song/s1; L=logs/liubai_song_s1.rank0.log; AT=${AT:-355000}
echo "$(date) waiting for step $((AT + 50)) in $L (reboot at the $AT dcp)"
until grep -q "^step $((AT + 50)) " $L; do
  pgrep -f "train_liubai_song.py --out $R" > /dev/null || { echo "$(date) s1 is not running: a rank died, aborting (no reboot)"; exit 1; }
  sleep 30
done
echo "$(date) dcp at $AT saved; stopping s1"
pkill -f "run_liubai_song.sh $R"; pkill -f "train_liubai_song.py --out $R"
while pgrep -f "train_liubai_song.py --out $R" > /dev/null; do sleep 5; done
sleep 20; sync
echo "$(date) s1 stopped; rebooting into the 580.196 module"
systemctl reboot

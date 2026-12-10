#!/bin/bash
# Mount the s1 data export (/models) and wait until the lyric shards are visible. /models is not in fstab (documents/
# MOVE_CHECKLIST.md §4), so after every reboot it has to be mounted by hand; this is that hand, for systemd.
# Idempotent: a live /models is left alone. Retries ~5 min because the NFS server may answer before /models does.
M=/models; SRC=100.125.40.2:/share-models
OPTS=vers=3,rsize=1048576,wsize=1048576,hard,nolock,proto=tcp,timeo=600,retrans=2,sec=sys
for i in $(seq 1 30); do
  if ! mountpoint -q $M; then
    mkdir -p $M
    mount -t nfs -o $OPTS $SRC $M || { echo "$(date) mount failed (try $i)"; sleep 10; continue; }
  fi
  if [ -e $M/rwkv-music/data/lat_msvae_full/lyric/r0_00000.npz ]; then
    echo "$(date) $M mounted, shards visible"; exit 0
  fi
  echo "$(date) $M mounted but no shards yet (try $i)"; sleep 10
done
echo "$(date) giving up: $M is not usable"; exit 1

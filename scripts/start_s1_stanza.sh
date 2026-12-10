#!/bin/bash
# s1 with stanza breaks (vae/lyric_marks.STANZA, docs/VAE_PLAN.md 2026-12-10), foreground for systemd Type=simple.
# The dcp from a --marks 1 run has no wz row, so the trainer loads it with allow_partial_load and seeds wz from the BREAK
# row; config.json then carries stanza: 1, so later plain resumes keep it. Logs are rotated once, on this first start, so
# the pre-stanza history stays readable.
cd /root/x/rwkv-music || exit 1
out=out/liubai_song/s1
if [[ ! -s "$out/dcp/.metadata" ]]; then
  echo "Cannot resume s1: missing or empty $out/dcp/.metadata" >&2
  exit 1
fi
for r in 0 1 2 3; do
  f=logs/liubai_song_s1.rank$r.log
  archive=logs/liubai_song_s1.rank$r.pre-stanza.log
  if [[ -f "$f" ]]; then
    if [[ -e "$archive" ]]; then archive="$f.$(date +%Y%m%dT%H%M%S).$$"; fi
    mv "$f" "$archive" || exit 1
  fi
done
exec /bin/bash scripts/run_liubai_song.sh "$out" --steps 755000 --stanza 1

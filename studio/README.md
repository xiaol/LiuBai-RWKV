# LiuBai listening room

A small studio for the LiuBai song model. You write a style line and a lyric. The 4090 returns two variations of the same song, and they stay on a shelf you can play.

The page and the model run in one process. Nothing is installed into the training environment. The block loop is the one in `src/tools/gen_song.py` (guidance 1.5, pace 0.4, two seeds in one batch); the cursor advance comes from `src/vae/pace.py`, with one pacer per take.

## Here

```bash
cd /home/xiaol/X/rwkv_music/src/studio
./run.sh
```

Open http://127.0.0.1:7860 and wait until the header says Ready. The first launch loads `ckpt/M_ema_s340000.pt` (about 10 GB). The decoder loads on the first song.

Songs are written to the SSD at `/run/media/xiaol/B214449214445C0B/rwkv_music/studio/songs/`.

## CFG reference

For text-to-song generation, Studio and the CLI look for a matching `<checkpoint>.null.pt` beside the model. The local 480k checkpoint uses seed 480103 after 96 blocks (30.72 s) of generation with zero text tokens. The saved recurrent matrices and token shifts replace the null rows once, immediately after the audio start step. Both branches then follow the new audio. The reference audio is never mixed into the output. Saved song metadata records the reference under `cfg_null`.

Start Studio with `LIUBAI_CFG_NULL=request ./run.sh` or use `--cfg-null request` with `tools/gen_song.py` to reproduce the request-only baseline. Checkpoints without a snapshot keep request-only guidance. The snapshot must match the checkpoint hash. CFG off bypasses it.

**Snapshot fade** defaults to Off. For 480k text-to-song generation with guidance enabled,
choose S16 or S48 to blend from S96 toward an earlier state of seed 480103 after the first
minute. A fresh copy of the selected state fades in every 50 seconds, beginning at 1:00.
The final fade ends at the last lyric advance or the selected instrumental length.
The conditional state continues through all cycles and the outro. Choose a length over one minute to hear the transition.
The numerical labels count warm-up blocks in the saved history. No source audio is played.

## On a server

The process holds one GPU. Point it at that machine's checkpoint, Python, and MSVAE release.

```bash
HOST=0.0.0.0 PORT=7860 STUDIO_TOKEN='a long secret' \
STUDIO_PYTHON=/path/to/venv/bin/python \
STUDIO_CKPT=/models/rwkv-music/out/liubai_song/s1/M_ema_s340000.pt \
MSVAE_DIR=/models/msvae \
STUDIO_DATA=/var/lib/liubai \
./run.sh
```

Set `STUDIO_TOKEN` whenever the process listens beyond localhost. The page asks for it once and keeps it in the browser. Put a reverse proxy in front if you want HTTPS.

`STUDIO_PYTHON` on the training box is `src/venvs/yue2/bin/python` when you run from a checkout that has that venv.

## What the form does

Style and lyric go in the prompt the model was trained on. `[Verse]` and `[Chorus]` stay as section marks and are not sung. Studio omits artist names.

Instrumental turns the vocal off and uses the length you pick. With a lyric, the song runs until the cursor finishes the last line, then another 40 seconds, and stops early if the audio goes quiet. That length is never written into the prompt as `dur:`.

Guidance `off` switches the pace to 1. Low pace without guidance stalls the cursor.

Pace mode decides how the advance logits become letters per block. `Fixed` is the original draw, so the same seed and pace still reproduce a `gen_song.py` take. `Ramp` walks from Pace at the first letter to Pace end at the last. `Tilt` keeps Pace's sharpness but aims the mean at the lyric's timestamps (or the model's own pace when the lyric is unstamped), `Auto` adds feedback against long stalls and rushing, `Smoothed` averages the logits over about three blocks, and `Metronome` rounds the mean up or down. The mode is saved on the song and shown above the takes.

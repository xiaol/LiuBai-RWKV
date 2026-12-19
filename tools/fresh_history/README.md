# Fresh prompt with a short audio history

Compare a fresh instrumental continuation with six lengths of replay and an unchanged waltz control. All variants share the first 60.16 seconds of latent audio. A fresh state reads the Neon Circuit prompt, then consumes the last 0, 1, 2, 3, 6, 10 or 13 completed 320 ms blocks once. The control uses the original prompt and full audio history. Each of four seeds supplies identical noise across the eight settings.

## Run from the repository root

Use the LiuBai-H 480k stanza checkpoint, CUDA, the MSVAE release and its MuQ weights. The opening can be a waltz generated with the CLI below or an existing unnormalized MSVAE latent file with at least 1,504 frames and 64 channels. For the original comparison use the saved opening.npy from that run. Generating another opening changes the experiment.

```bash
export PYTHONPATH="$PWD"
python tools/gen_song.py --ckpt ../ckpt/M_ema_s480000.pt --out out/waltz \
  --instrumental --title 'Waltz in D Major for Piano, Violin and Cello' \
  --no-dur --dur 64 --cfg off --seed 961033
out=out/fresh_history
python tools/fresh_history/run.py --ckpt ../ckpt/M_ema_s480000.pt \
  --opening out/waltz/000_*.lat.npy --out "$out"
python tools/fresh_history/decode.py "$out"
python tools/fresh_history/score.py "$out"
python tools/fresh_history/compare.py "$out"
python tools/fresh_history/bridge.py "$out"
```

Open the resulting listen.html in Chrome. Keys 0 and 7 select the fresh and original controls. Key 8 plays a 2.56-second equal-power audio crossfade. It leaves the fresh state untouched. The player test requires Node, Playwright and Chrome. Run `node tools/fresh_history/test.cjs "$out"`.

## Interpretation

Measure the absolute change in level over the seconds on either side of the switch. Compare MuQ acoustic similarity to each control in five matching ten-second windows starting at 1:10. The separate compare.py check uses the other three seeds as references. These measurements cannot establish genre, tempo or musical quality.

In the initial four-seed waltz experiment, a single block of replay reduced the median absolute level change from 9.5 to 1.6 dB. All 24 history-conditioned takes remained closer to the waltz than to the fresh take by the same-seed acoustic measure. The output crossfade gave a 3.3 dB median change and matched the fresh recording exactly from 1:02.72 onward.

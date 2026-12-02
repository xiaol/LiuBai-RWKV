# LiuBai-RWKV — whole songs from text with an RWKV-7 flow model

Text prompt (song metadata, an optional style line, timed lyrics) → a complete song, 48 kHz stereo. The generator is a
**5.1 B-parameter RWKV-7** (pretrained 3B language model + a full-rank flow expert). It predicts continuous
[MSVAE](https://github.com/ASLP-lab/MSVAE) latents block by block. There are no discrete audio tokens, no audio tokenizer, and no attention layers.
This is a work in progress. The numbers below are the measured ones, including the bad ones.

> The September 2026 pipeline (RWKV-7 3B in YuE2's semantic-token space, R3.1 / G3, the models on Hugging Face) is archived
> in [`docs/archive/README_2026-09_yue2_tokens.md`](docs/archive/README_2026-09_yue2_tokens.md).

## 🎧 Listen

| milestone | what | page |
|---|---|---|
| **s1 20k** (2026-11-09) | 16 held-out real songs, whole song (172–281 s) from the text prompt only, CFG 3 | [▶ player](https://raw.githack.com/xiaol/LiuBai-RWKV/main/samples/song_s1_20k_20261109/player.html) · [table](samples/song_s1_20k_20261109/README.md) |
| MSVAE flow expert, 20k (2026-11-05) | 24 s continuations, MSVAE vs the earlier own-VAE run | [folder](samples/msvae_full1_20k_vs_prod1_20261105/) |
| R3.1, YuE2 tokens (2026-09-20) | archived pipeline | [▶ player](https://htmlpreview.github.io/?https://github.com/xiaol/LiuBai-RWKV/blob/main/samples/player.html) |

**What you will hear at 20k:** the songs are full-length and sound like music in the right language and register. **Lyric adherence
is not there yet.** Qwen3-ASR letter CER against the given lyrics is 1.18 on average (median 1.06; > 1 means insertions). The
same scorer gives 0.51 on the real songs' own latents, and the error gets worse later in the song (thirds 0.95 / 1.23 / 1.38).
The run has continued since then (see [Status](#status)).

## How it works

```
prompt (RWKV world-vocab text, g1 chat template)
  User: Make a song.            title / artists / album / lang / style / is_live / dur
  lines: [00:10.4] first line   (timed, untimed or absent; [verse]-style marks on suno94k songs)
  Assistant: <think></think>
        │
        ▼
RWKV-7 3B backbone (g1k-3b, 32 × 2560, pretrained text LM) ─── A stream: one token per 0.32 s block,
        │                                                       causal, = previous clean block + lyric-cursor window
        │  WKV state S (fixed size, no KV cache)
        ▼
flow expert (F rows) ── reads S in every layer, never writes it; full-rank deltas on r/o/FFN (+2.1 B) + adaLN(t)
        │                rectified flow on the 8 noisy frames of the block, CFG against the null prompt
        ▼
MSVAE latents (25 Hz × 64: 32 compositional + 32 linguistic dims) ──► MSVAE decoder ──► 48 kHz stereo
```

- **Song history across blocks.** The autoregressive path (A rows) processes the text prompt, then updates each layer's
  fixed-size WKV state once per 320 ms block. Each update uses the previous completed block and the current lyric window.
  The flow expert (F rows) reads this history while refining the next eight latent frames. Each frame queries the state
  with its own receptance. Setting retention to 1 and both the write key and erase gate to 0 keeps the state fixed
  throughout refinement. The finished block becomes the input to the next autoregressive update.
- **Frame interaction within a block.** Bidirectional token shift lets each noisy frame mix features from its immediate
  neighbors. Stacking shifts across 32 layers gives every frame a path to all seven others in the block. The flow expert
  can therefore coordinate frames locally without making a writable copy of song history for each block. Its trainable
  weight deltas start at zero, so it inherits the pretrained backbone projections. [RWKV-7 implementation](vae/gated_rwkv7.py)
- **Lyric cursor.** Each block's A token carries a window of romanised letters around the cursor. An advance head predicts how
  far the cursor moves per block, trained on MMS forced alignment and on NetEase YRC word timings where available. At inference,
  timestamps in the prompt gate the cursor: it cannot enter a line before that line's start time.
- **Latent.** MSVAE (Apache-2.0, arXiv 2610.17187) encodes at 24 kHz and decodes to 48 kHz stereo. The flow loss weights
  the linguistic half (dims 32–63) ×3. Our own RWKV-VAE (v4/v5, `vae/`, [`docs/VAE_PLAN.md`](docs/VAE_PLAN.md)) came first and was
  replaced by MSVAE after the gate-20 round trip (WER 0.443 vs 0.460) and listening tests.
- **Training** (`vae/train_liubai_song.py`, FSDP2 on 4 × A100-40GB). One whole song (or a random ≤ 300 s window) per GPU per step.
  The loss is flow on 192 random blocks × 2 noise draws, plus 0.2 × cursor-advance cross-entropy. Prompt fields, timestamps and lyric text are
  dropped at random, and with p 0.1 the whole prompt is nulled for CFG. Songs are sampled **without replacement** over the whole
  corpus. suno94k has a fixed 10 % share with its own repeating pass.
- **Generation** (`tools/gen_song.py`). An incremental sampler with a CUDA-graph velocity step, 24 Euler steps per block, and
  CFG on the flow velocity.

## Data

| source | songs (train split) | prompt |
|---|---|---|
| real songs with timed lyrics (LRC, YRC on ~144k) | 1,193,608 | metadata + timed lines |
| real songs, audio only (instrumental / untimed / vocals unknown) | 1,686,702 | metadata, `instrumental: true` or no lines |
| suno94k | 92,704 (all splits) | + `style:` caption and section / performance marks |

All of it is MSVAE-encoded once (`tools/precompute_msvae_full.py`, ≈ 156× realtime per A100). The audio and lyrics are not
redistributed. This repo publishes code and generated audio only.

## Status

**Run s1** (`out/liubai_song/s1`), as of 2026-11-28:
- **Progress:** step 180k of 755k, about 6.4 s per step since the corpus encode finished. One pass over the corpus ends around 825k steps.
- **Validation:** teacher-forced held-out loss is still falling (fl_own 0.7765 at 20k → 0.708 at 180k). The lyric-use gaps are flat
  since ~90k (gap_swap ≈ 0.007, gap_null ≈ 0.005). That means the sound keeps improving and lyric use does not yet.
- **Next:** audio-only songs only entered the mix in bulk at ~176k. They are there as the no-lyric contrast for lyric binding, so
  the next evals check whether the gaps move. Whole-song listening tests reuse the same 16 held-out dev songs (5 languages)
  at every checkpoint (`scripts/song_eval_chain.sh`).
- **Benchmark:** the target is WildSongBench with YuE2's protocol (Qwen3-ASR PER, harness in [`docs/WSB_EVAL.md`](docs/WSB_EVAL.md)). No WSB
  number is claimed yet.

Dated log: [`docs/STATUS_LOG.md`](docs/STATUS_LOG.md). Design history and the reasoning for each switch: [`docs/VAE_PLAN.md`](docs/VAE_PLAN.md)
(start at "Goal and current plan"). Notes on RWKV state vs attention for this task: [`docs/ARCHITECTURE_NOTES.md`](docs/ARCHITECTURE_NOTES.md).

## Repository layout

```
vae/
  gated_rwkv7.py           LiuBaiH: RWKV-7 x070 block + read-only flow expert (A / F rows), incremental sampler API
  train_liubai_song.py     whole-song trainer (FSDP2, without-replacement sampler, CFG dropout, held-out gap eval)
  song_prompt.py           prompt grammar (metadata, style, marks, timed lines, null prompt)
  msvae.py                 batched MSVAE encode / decode wrapper;  graph_step.py = CUDA-graph velocity step
  cursor_lm.py, align_letters.py, data.py   lyric cursor, letter alignment, romanisation
  model.py, rwkv.py, run_v*.sh              own RWKV-VAE (v4/v5), superseded by MSVAE
tools/
  precompute_msvae_full.py corpus → MSVAE latent shards + meta (lyric / audio / suno phases, resumable)
  gen_song.py              prompt → whole song (.flac);  transcribe_song_qwen.py + score_song.py = Qwen3-ASR CER
  yrc.py, ingest_suno94k.py, lyric_align_fa.py   word timings, suno94k rows, MMS forced alignment
  wsb/                     WildSongBench scorer
scripts/
  run_liubai_song.sh       launch / resume a whole-song run (one process per GPU)
  run_precompute_msvae_full.sh, song_eval_chain.sh, extend_song_s1.sh
samples/                   generated MP3s + browser players, one folder per milestone
docs/                      VAE_PLAN, STATUS_LOG, ARCHITECTURE_NOTES, WSB_EVAL, archive/ (old READMEs)
```

The YuE2-token scripts (`scripts/rwkv_*`, `scripts/train_stage1*`, `tools/yue2_*`) are kept for the archived pipeline.

## Generating a song

```bash
# environment: venvs/yue2 (torch 2.6 cu128) + the MSVAE code and weights (ASLP-lab/MSVAE, MuQ-large-msd-iter)
venvs/yue2/bin/python tools/gen_song.py --ckpt out/liubai_song/s1/M_ema_s180000.pt --out out/gen/demo \
    --lyrics my_song.lrc --title "Invisible Boy" --lang eng --style "art pop, piano, female vocals" --cfg 3
```

The s1 checkpoints (10.3 GB bf16 EMA each) are not published yet.

## Credits

RWKV-7 by BlinkDL ([RWKV-LM](https://github.com/BlinkDL/RWKV-LM), g1k-3b init); [MSVAE](https://github.com/ASLP-lab/MSVAE) by ASLP-lab
(with MuQ); MMS forced alignment (Meta); Qwen3-ASR for scoring; [YuE](https://github.com/multimodal-art-projection/YuE) / YuE2 by
M-A-P for the archived pipeline and the evaluation protocol; the suno-94k dataset for captions.

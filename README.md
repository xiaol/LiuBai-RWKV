# LiuBai-RWKV — whole songs from text with an RWKV-7 flow model

Text prompt (song metadata, an optional style line, timed lyrics) → a complete song, 48 kHz stereo. The generator is a
**5.1 B-parameter RWKV-7** (pretrained 3B language model + a full-rank flow expert). It predicts continuous
[MSVAE](https://github.com/ASLP-lab/MSVAE) latents block by block. There are no discrete audio tokens, no audio tokenizer, and no attention layers.
This is a work in progress.

## 🎧 Listen

| milestone | what | page |
|---|---|---|
| **s1 20k** (2026-11-09) | 16 held-out real songs, whole song (172–281 s) from the text prompt only, CFG 3 | [▶ player](https://raw.githack.com/xiaol/LiuBai-RWKV/main/samples/song_s1_20k_20261109/player.html) · [table](samples/song_s1_20k_20261109/README.md) |
| MSVAE flow expert, 20k (2026-11-05) | 24 s continuations, MSVAE vs the earlier own-VAE run | [folder](samples/msvae_full1_20k_vs_prod1_20261105/) |

**What you will hear at 20k:** the songs are full-length and sound like music in the right language and register. **Lyric adherence
is not there yet.** Qwen3-ASR letter CER against the given lyrics is 1.18 on average (median 1.06; > 1 means insertions). The
same scorer gives 0.51 on the real songs' own latents, and the error gets worse later in the song (thirds 0.95 / 1.23 / 1.38).
The run has continued since then (see [Status](#status)).

## How it works

```
prompt (RWKV world-vocab text, g1 chat template)
  User: Make a song.            title / artists / album / lang / style / is_live / dur
  lines: [00:10.4] first line   (timed, untimed or absent; [verse]-style marks)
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
  far the cursor moves per block. At inference,
  timestamps in the prompt gate the cursor: it cannot enter a line before that line's start time.
- **Latent.** MSVAE (Apache-2.0, arXiv 2610.17187) encodes at 24 kHz and decodes to 48 kHz stereo. The flow loss weights
  the linguistic half (dims 32–63) ×3. Our own RWKV-VAE (v4/v5, `vae/`) came first and was
  replaced by MSVAE after the gate-20 round trip (WER 0.443 vs 0.460) and listening tests.
- **Training** (`vae/train_liubai_song.py`, FSDP2 on 4 × A100-40GB). One whole song (or a random ≤ 300 s window) per GPU per step.
  The loss is flow on 192 random blocks × 2 noise draws, plus 0.2 × cursor-advance cross-entropy. Prompt fields, timestamps and lyric text are
  dropped at random, and with p 0.1 the whole prompt is nulled for CFG.
- **Generation** (`tools/gen_song.py`). An incremental sampler with a CUDA-graph velocity step, 24 Euler steps per block, and
  CFG on the flow velocity.

## Repository layout

- [Model and training code](vae/) includes the RWKV-7 backbone, flow head, lyric cursor and prompt builder.
- [Generation](tools/gen_song.py) accepts a checkpoint, lyrics and optional style or timing information. Bracketed directives such as `[Chorus]` can mark sections.
- [Evaluation](docs/WSB_EVAL.md) describes the WildSongBench protocol.
- [Architecture notes](docs/ARCHITECTURE_NOTES.md) compare recurrent state and attention.

## Generating a song

```bash
# environment: venvs/yue2 (torch 2.6 cu128) + the MSVAE code and weights (ASLP-lab/MSVAE, MuQ-large-msd-iter)
venvs/yue2/bin/python tools/gen_song.py --ckpt out/liubai_song/s1/M_ema_s180000.pt --out out/gen/demo \
    --lyrics my_song.lrc --title "Moonlit Canal" --lang eng --style "art pop, piano, female vocals" --cfg 3
```

The s1 checkpoints (10.3 GB bf16 EMA each) are not published yet.

## Credits

RWKV-7 by BlinkDL ([RWKV-LM](https://github.com/BlinkDL/RWKV-LM), g1k-3b init); [MSVAE](https://github.com/ASLP-lab/MSVAE) by ASLP-lab
(with MuQ); MMS forced alignment (Meta); Qwen3-ASR for scoring; [YuE](https://github.com/multimodal-art-projection/YuE) / YuE2 by
M-A-P for the archived pipeline and the evaluation protocol.

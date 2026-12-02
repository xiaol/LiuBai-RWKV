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

![Overview. A text prompt, a lyric cursor window, the previous clean block and a noisy block enter one 32-layer RWKV-7. Text and A rows write the recurrent state; F rows read it and predict the flow velocity. At generation time each block takes one A step and 24 Euler steps with CFG, then MSVAE decodes the latents.](docs/figures/liubai_overview.svg)

**Figure 1.** Overall architecture. One pretrained RWKV-7 stack is both the song LM (A rows, blue) and the flow head
(F rows, teal). The F rows use the same weights plus zero-init full-rank deltas, so at step 0 they run the pretrained 3B.
Bottom: the per-block generation loop. [Vector PDF](docs/figures/liubai_overview.pdf)

![Song generation in two views. Autoregressive updates carry song history across blocks. Within each block, eight flow frames read the same recurrent state and exchange features through bidirectional token shift.](docs/figures/song_recurrence.svg)

**Figure 2.** The 32-layer RWKV-7 backbone reads the text prompt, then processes one token per completed block.
Its flow expert uses full-rank weight deltas and flow-time conditioning to generate eight 25 Hz MSVAE frames per block.
The MSVAE decoder renders the resulting latent sequence as 48 kHz stereo audio. [Vector PDF](docs/figures/song_recurrence.pdf)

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
- **Training and generation:** see [Flow matching](#flow-matching-training-vs-sampling) below.

### The hybrid AR / NAR mask without attention

![Left: the hybrid AR/NAR visibility mask drawn as an attention matrix. Right: how RWKV-7 realises each cell with a write gate, a state read and token shift.](docs/figures/liubai_mask.svg)

**Figure 3.** YuE2-style hybrid models build this mask with attention. RWKV layers take no mask, so each cell is rebuilt
inside one interleaved sequence `[text] A_0 F_0,1..8 A_1 F_1,1..8 …`: A rows run the normal recurrence; F rows set
retention to 1 and the write key and erase gate to 0, so the state passes them unchanged; every F row reads the state with
its own receptance; frames inside a block see each other through forward + backward token shift. This runs on the stock
`rwkv7_clampw` kernel, gives all flow losses in one forward pass, and keeps the A stream exact (tested: ∂A/∂F = 0,
A outputs bit-identical with or without F rows, `vae/test_gated_nar.py`). [Vector PDF](docs/figures/liubai_mask.pdf)

### Flow matching: training vs sampling

![Top: training draws flow times from a logit-normal and trains 384 noisy blocks per song in a single forward pass. Bottom: sampling runs one A step and then 24 Euler steps with CFG per block.](docs/figures/liubai_flow.svg)

**Figure 4.** Rectified flow on MSVAE latents, `x_t = (1 − t)·ε + t·z`, target velocity `z − ε`.
- **Training** (`vae/train_liubai_song.py`, FSDP2 on 4 × A100-40GB): no ODE steps. One whole song (or a random ≤ 300 s
  window) per GPU per step; 192 random blocks × 2 noise draws get F rows, `t ~ sigmoid(N(0, 1))`. Loss = flow MSE
  (linguistic dims 32–63 × 3) + 0.2 × cursor-advance cross-entropy. Prompt fields, timestamps and lyric text are dropped at
  random, and with p 0.1 the whole prompt is nulled for CFG.
- **Generation** (`tools/gen_song.py`): blocks in order. Per block one A step writes the state, then 24 Euler steps on a
  uniform grid, each a pass of 8 conditional + 8 null F rows against the fixed state (CUDA graph), CFG 3. A 4-minute song is
  750 blocks ≈ 18 k flow passes; memory stays constant because there is no KV cache.

### Read-only gate vs state fork

![Three panels: the current read-only gate, a FLARE-style state fork where frames write into a scratch copy, and branching from a state snapshot for search and RL.](docs/figures/liubai_fork.svg)

**Figure 5.** FLARE (arXiv 2606.01774) converts recurrent layers to block diffusion with a *state fork*: each noisy block
starts from a copy of the clean state and writes into it. s1 does not; its F rows only read. What a fork would add, and cost:

| | read-only gate (s1) | fork1: frames write into a copy | fork2: block fed twice |
|---|---|---|---|
| in-block mixing | token shift (all 8 frames within 2 layers) | + content lookup via scratch state | + all-to-all |
| kernel | stock | state in / out + state gradient | same |
| step time | — | ≈ +0–5 % | ≈ +75 % rows |
| toy eval loss (d 64, 2 seeds) | 0.81 | 0.69–0.70 | 0.60–0.66 |

In the toy (`vae/toy_fork.py`) the fork lowered the flow loss but made frames agree only on one fork2 seed, and gated +
local attention beat both on every metric (with +52 % parameters). The scratch copy is discarded after each block, so a
fork cannot help lyric binding or long-range structure. The part that is worth building is the kernel itself: **branching
from a state snapshot** (21 MB for 32 layers) for section-level search and section GRPO / reward fine-tuning, which needs a
gradient through a section started from a saved state, and the same kernel gives a learned initial state (state tuning).
Plan: after s1, build it, compare gated vs fork at 208M, then use it for post-training.

## Repository layout

- [Model and training code](vae/) includes the RWKV-7 backbone, flow head, lyric cursor and prompt builder.
- [Generation](tools/gen_song.py) accepts a checkpoint, lyrics and optional style or timing information. Bracketed directives such as `[Chorus]` can mark sections.
- [Studio](studio/) provides a browser interface for local generation.
- [Evaluation](docs/WSB_EVAL.md) describes the WildSongBench protocol.
- [Architecture notes](docs/ARCHITECTURE_NOTES.md) compare recurrent state and attention.

Use `tools/precompute_msvae_full.py --rows songs.jsonl` to encode your own audio. Pass the resulting directory to the whole-song trainer with `--data`. The optional `--data-extra` and `--data-aux`
directories default to empty. Set `--p-aux` to reserve a sampling share for the latter. Use `--word-timing` to supply a timing index.
For generation, `--section-marks` and `--no-section-marks` control bracketed directives.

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

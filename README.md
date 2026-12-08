# LiuBai-RWKV — whole songs from text with an RWKV-7 flow model

Text prompt (song metadata, an optional style line, timed lyrics) → a complete song, 48 kHz stereo. The generator is a
**5.1 B-parameter RWKV-7** (pretrained 3B language model + a full-rank flow expert). It predicts continuous
[MSVAE](https://github.com/ASLP-lab/MSVAE) latents block by block. There are no discrete audio tokens, no audio tokenizer, and no attention layers.
This is a work in progress. The numbers below are the measured ones, including the bad ones.

> The September 2026 pipeline (RWKV-7 3B in YuE2's semantic-token space, R3.1 / G3, the models on Hugging Face) is archived
> in [`docs/archive/README_2026-09_yue2_tokens.md`](docs/archive/README_2026-09_yue2_tokens.md).

## 🎧 Listen

**[▶ WSB prompt 0 at cfg 1.5, adv-temp 0.4](https://raw.githack.com/xiaol/LiuBai-RWKV/main/samples/wsb_zh0_cfg1p5_t0p4_20261208/player.html)**
(2026-12-08, checkpoint s310000) · [table](samples/wsb_zh0_cfg1p5_t0p4_20261208/README.md)

Eight seeds of one WildSongBench prompt (Mandarin, 36 lines, 1306 lyric letters, no timestamps), not cherry-picked. The
model sets its own pace, and each song stops about 40 s after it reaches the last lyric letter, or earlier if the model fades
out by itself (171–202 s). While a song plays, the page highlights the lyric line the model is on and shows how long it stayed
there.

These are the default `gen_song.py` settings. They come from a grid over the same prompt: 8 seeds × cursor temperature
0.1–1.6 × no CFG / CFG 1.5 / CFG 3. With CFG 1.5 or 3, temperatures 0.1–1.0 were all clean (at most 1 of 8 seeds flagged),
and 1.3 and up rushed whole verses. Without CFG every temperature had 3 or more of 8 seeds stall on one line or rush, and low
temperatures were worst (at 0.1 all 8 stalled), so `--cfg off` should be paired with `--adv-temp 1`. The scores track where the model is in the lyrics.
They do not show whether the words are sung correctly; no ASR score is attached to this page yet.

Earlier milestones (s1 20k, MSVAE and own-VAE comparisons, the archived YuE2-token pipeline):
[`docs/archive/LISTEN_milestones.md`](docs/archive/LISTEN_milestones.md).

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
  far the cursor moves per block, trained on MMS forced alignment and on NetEase YRC word timings where available. At inference,
  timestamps in the prompt gate the cursor: it cannot enter a line before that line's start time.
- **Latent.** MSVAE (Apache-2.0, arXiv 2610.17187) encodes at 24 kHz and decodes to 48 kHz stereo. The flow loss weights
  the linguistic half (dims 32–63) ×3. Our own RWKV-VAE (v4/v5, `vae/`, [`docs/VAE_PLAN.md`](docs/VAE_PLAN.md)) came first and was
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
  random, and with p 0.1 the whole prompt is nulled for CFG. Songs are sampled **without replacement** over the whole
  corpus; suno94k has a fixed 10 % share with its own repeating pass. ≈ 4 s per step.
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

## Data

| source | songs (train split) | prompt |
|---|---|---|
| real songs with timed lyrics (LRC, YRC on ~144k) | 1,193,608 | metadata + timed lines |
| real songs, audio only (instrumental / untimed / vocals unknown) | 1,686,702 | metadata, `instrumental: true` or no lines |
| suno94k | 92,704 (all splits) | + `style:` caption and section / performance marks |

All of it is MSVAE-encoded once (`tools/precompute_msvae_full.py`, ≈ 156× realtime per A100). The audio and lyrics are not
redistributed. This repo publishes code and generated audio only.

## Status

**Run s1** (`out/liubai_song/s1`), as of 2026-12-02:
- **Progress:** step 233k of 755k (one pass over the corpus without replacement), ≈ 4 s per step logged, ≈ 5 s with
  eval / checkpoint / export. The pass ends around early January 2027.
- **Validation:** teacher-forced held-out loss is still falling (fl_own 0.7765 at 20k → 0.708 at 180k → 0.699 at 232.5k). The
  lyric-use gaps are flat since ~90k (gap_swap ≈ 0.007, gap_null ≈ 0.0045). The sound keeps improving; lyric use does not yet.
- **Audio-only contrast:** audio-only songs dominate the mix since ~176k as the no-lyric contrast for lyric binding; through
  232.5k the gaps have not moved. Whole-song listening tests are run on request on the same 16 held-out dev songs (5 languages).
- **Benchmark:** the target is WildSongBench with YuE2's protocol (Qwen3-ASR PER, harness in [`docs/WSB_EVAL.md`](docs/WSB_EVAL.md)). No WSB
  number is claimed yet.
- **After s1:** post-training plan PT0–PT3 in [`docs/VAE_PLAN.md`](docs/VAE_PLAN.md) (WSB baseline, latent lyric-reward
  model, Diffusion-DPO, reward fine-tuning on branched rollouts, see Figure 5).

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
docs/figures/              README / paper figures (liubai_figures.py, song_recurrence.py)
docs/                      VAE_PLAN, STATUS_LOG, ARCHITECTURE_NOTES, WSB_EVAL, archive/ (old READMEs)
```

The YuE2-token scripts (`scripts/rwkv_*`, `scripts/train_stage1*`, `tools/yue2_*`) are kept for the archived pipeline.

## Generating a song

```bash
# environment: venvs/yue2 (torch 2.6 cu128) + the MSVAE code and weights (ASLP-lab/MSVAE, MuQ-large-msd-iter)
venvs/yue2/bin/python tools/gen_song.py --ckpt out/liubai_song/s1/M_ema_s180000.pt --out out/gen/demo \
    --lyrics my_song.lrc --title "Invisible Boy" --lang eng --style "art pop, piano, female vocals" --seeds 8
```

Defaults: CFG 1.5, cursor temperature `--adv-temp 0.4`. Without CFG (`--cfg off`) use `--adv-temp 1`. `--seeds 8` generates eight seeds in one
batch for about the cost of one and prints a ranking by cursor pace. `tools/grid_page.py` turns a run into a listening page.

The s1 checkpoints (10.3 GB bf16 EMA each) are not published yet.

## Credits

RWKV-7 by BlinkDL ([RWKV-LM](https://github.com/BlinkDL/RWKV-LM), g1k-3b init); [MSVAE](https://github.com/ASLP-lab/MSVAE) by ASLP-lab
(with MuQ); MMS forced alignment (Meta); Qwen3-ASR for scoring; [YuE](https://github.com/multimodal-art-projection/YuE) / YuE2 by
M-A-P for the archived pipeline and the evaluation protocol; the suno-94k dataset for captions.

# LiuBai-RWKV — whole songs from text with an RWKV-7 flow model

Text prompt (song metadata, an optional style line, timed lyrics) → a complete song, 48 kHz stereo. The generator is a
**5.1 B-parameter RWKV-7** (pretrained 3B language model + a full-rank flow expert). It predicts continuous
[MSVAE](https://github.com/ASLP-lab/MSVAE) latents block by block. There are no discrete audio tokens, no audio tokenizer, and no attention layers.
This is a work in progress.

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

Earlier milestones (s1 20k, MSVAE and own-VAE comparisons):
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
    --lyrics my_song.lrc --title "Moonlit Canal" --lang eng --style "art pop, piano, female vocals" --seeds 8
```

Defaults: CFG 1.5, cursor temperature `--adv-temp 0.4`. Without CFG (`--cfg off`) use `--adv-temp 1`. `--seeds 8` generates eight seeds in one
batch for about the cost of one and prints a ranking by cursor pace. `tools/grid_page.py` turns a run into a listening page.

For a checkpoint with a matching `.null.pt` snapshot, `--cfg-null auto` uses the snapshot throughout.
The experimental single-GPU option `--null-fade 25.6 41.6` starts with that snapshot and gradually transfers
guidance to a request-only null over the indicated seconds. Both null states follow the generated audio from
the beginning. Only the transition needs three flow evaluations per step instead of two, batched together.
The CFG scale stays fixed. For a paired comparison, add `--seeds 961033,961033 --null-fade-pairs`.
The first take keeps the snapshot throughout and the second uses the transition. `--cfg-null request`
alone uses the request-only null from the start.

For a transition between two points in the same no-text history, use `--snapshot-fade 16`
or `--snapshot-fade 48`. The local 480k model starts on seed 480103 at block 96.
The target is the same seed at block 16 (5.12 s) or 48 (15.36 s). At 60 s and every
50 s thereafter, the sampler starts a fresh copy of that target. During each cycle
it blends null velocity predictions with smoothstep, keeping CFG and the conditional
state intact. At the boundary the updated target becomes the live null. Each next
target hears the preceding audio block and all generated blocks in its cycle.
Start times are rounded up to the next block (60.16, 110.08, 160.00, 210.24 s).
The schedule uses absolute time so the rounding error does not accumulate.

For lyrics, the blend follows the larger of elapsed cycle fraction and remaining lyric
fraction consumed during that cycle. It therefore advances during pauses and finishes
at the last cursor advance. No new cycle starts during the outro. For instrumentals
the last cycle is shortened to end at the final complete block of `--dur`.
Takes that end before the first transition stay on S96. Add `--snapshot-once` for
the previous single fade in which both snapshots follow the song from the beginning.

Use `--snapshot-fade 16 --snapshot-period 40 --snapshot-fade-seconds 5` for a
5-second blend followed by a 35-second hold. The first three fades start at
60, 100 and 140 seconds, rounded to audio blocks. The live null keeps following
the audio during each hold. The period defaults to 50 seconds and the blend defaults
to the full period. To reproduce the earlier 10-second fade every 50 seconds,
use `--snapshot-fade 16 --snapshot-fade-seconds 10`. Use `--title` to condition on an instrumental title and omit
`--style` to leave that field out of the prompt.

For a paired run, add `--seeds 961033,961033 --null-fade-pairs`. The first take keeps S96.

To refresh both branches, add `--main-snapshot 16` to the repeating fade. The sampler
saves each take's own prompt-conditioned state after **16 seconds** of generated audio
(50 blocks). The null target S16 refers to **16 blocks** of the no-text history.
At each fade, fresh copies of both snapshots follow the current audio. The sampler
blends each branch's velocity predictions before applying CFG. At the end of the
fade both incoming states take over. The song clock and lyric cursor continue forward.

For example, use these options to compare null-only (first take) with both branches
(second take) at the same seed and CFG. Omit `--main-fade-pairs` and use a single
`--seed 961033` for just the second configuration.

```bash
--instrumental --dur 600 --max-sec 600 --title "Midnight Train" \
    --seeds 961033,961033 --cfg 1.2 --adv-temp 1 --cfg-null auto \
    --snapshot-fade 16 --snapshot-period 40 --snapshot-fade-seconds 5 \
    --main-snapshot 16 --main-fade-pairs
```

`main_snapshot_time` in each enabled take records the capture time rounded up to a block.
`gen.json` records the target hash, each take's mode, cycle count and final handoff time.

Add `--snapshot-reseed` to switch sampling seeds whenever a fresh snapshot starts.
The first change happens at the start of the first blend. It applies to that block's
noise and subsequent sampling, including later cursor draws. Each seed runs through
the hold. The opening, snapshot contents, CFG and fade timing stay unchanged.
The original seed already produces new noise on every block, so reseeding selects
a different random continuation without guaranteeing more musical variation.
`gen.json` records the random master seed in `args.snapshot_reseed` and each switch
in the take's `snapshot_seeds` list. Supply `--snapshot-reseed MASTER` with the
recorded integer and the same opening seed to replay the schedule.

For a controlled comparison, replace `--main-fade-pairs` in the example above
with `--snapshot-reseed --snapshot-reseed-pairs`. Both takes refresh both states.
The first keeps its original random stream and the second switches at each fade.

For a main-only comparison without CFG, use these options with the same prompt.

```bash
--cfg off --seeds 961033,961033 --adv-temp 1 --main-snapshot 16 \
    --snapshot-period 40 --snapshot-fade-seconds 5 \
    --snapshot-reseed 1564488325 --snapshot-reseed-pairs
```

This mode omits the null snapshots and all null predictions. Each fade blends
the two conditional predictions, then continues with the incoming state. The
metadata fields are `main_fade_cycles`, `main_fade_end` and `main_fade_mode`.

`paper/experiments/frontier/zero480_earlier.py` exports the matching siblings
`480103-s16.pt` and `480103-s48.pt` beside the resolved snapshot after verifying S96.
The sampler and decoder currently allocate full-song buffers. Very long durations require
streaming generation and decoding.

The s1 checkpoints (10.3 GB bf16 EMA each) are not published yet.

## Credits

RWKV-7 by BlinkDL ([RWKV-LM](https://github.com/BlinkDL/RWKV-LM), g1k-3b init); [MSVAE](https://github.com/ASLP-lab/MSVAE) by ASLP-lab
(with MuQ); MMS forced alignment (Meta); Qwen3-ASR for scoring; [YuE](https://github.com/multimodal-art-projection/YuE) / YuE2 by
M-A-P for the archived pipeline and the evaluation protocol.

# WildSongBench evaluation harness (2026-11-10)

Goal: score LiuBai song checkpoints with YuE2's WildSongBench (WSB) protocol so they can be put next to YuE2 / Suno v6, and
keep the metrics we *optimise* (DPO / RL rewards) apart from the metrics we *report*.

## What is where

| item | path |
|---|---|
| WSB dataset (prompts, manifest with seeds, reference results of 17 systems) | `/models/rwkv-music/data/wsb/WildSongBench` (hf-mirror, SHA256SUMS OK) |
| frozen YuE2 evaluator bundle (`evaluation/wsb_metrics.tar.gz`, release 2026.09.09.2) | `/models/rwkv-music/evalers/wsb_metrics` |
| evaluator weights (Qwen3-ASR-1.7B, MuQ, MuQ-MuLan, AllMusicCaps, SongBench head; 56 files, all SHA256 = lock) | inside the bundle, fetched by `tools/wsb/fetch_assets.py` |
| SongEval toolkit + ckpt (CC BY-NC-SA 4.0) | `/models/rwkv-music/evalers/src/SongEval` |
| AudioBox Aesthetics code + `checkpoint.pt` (sha256 a4931a7a… = HF LFS) | `/models/rwkv-music/evalers/src/audiobox-aesthetics`, `/models/rwkv-music/evalers/audiobox` |
| aarch64 ffmpeg with libmp3lame (static 4.2.2) | `/models/rwkv-music/evalers/bin/ffmpeg` |
| scoring venv | `/root/envs/wsb-venv` (`scripts/setup_wsb_venv.sh`) |
| scorer | `tools/wsb/score.py` (+ `tools/wsb/wsb_extra.py`) |
| generation on WSB prompts | `tools/gen_song.py --wsb all` |
| one-shot driver (generate 2 candidates + score) | `scripts/run_wsb.sh` |

The bundle's own runner (`wsb_eval.py`) cannot run here: it ships x86-64 `uv`/ffmpeg/flash-attn, pins vLLM 0.14 + Python
3.12.11, and only accepts YuE2-3B artifacts. `score.py` imports the bundle's scoring code unchanged (PER phonemiser +
edit distance + tie-breaks, `SongBench` class, MuLan / AllMusicCaps adapters incl. the strict weight check) and runs it in
one local venv.

## Metrics

| metric | role | notes |
|---|---|---|
| `per` Qwen3-ASR PER | WSB headline lyric metric; **also the DPO/RL reward** | micro = Σ edits / Σ reference phonemes. Reference = frozen WSB `reference_lyrics`. Our port reproduces the reference phoneme counts on 192/192 prompts. |
| `per2` second-ASR PER (HeartTranscriptor Whisper) | **reward-hacking check**, not a WSB metric | if a policy lowers `per` but not `per2`, it is fitting Qwen3-ASR |
| `songbench` 7 dims + Global Avg | **held out**, headline quality (YuE2 Bo8 selection key) | never put into a reward |
| `songeval` 5 dims + avg | quality; may be used as a *guard* in DPO pairs (declare it then) | HeartMuLa trained on it: top SongEval, weaker SongBench / Q3O |
| `audiobox` CE / CU / PC / PQ | **held out**; PQ is the WSB column | |
| `mulan`, `amcaps` | prompt adherence (style target) | only meaningful once the prompt carries style; s1 has no style field |
| Q3O | not run | needs Qwen3-Omni-30B on an 80 GB GPU |

## Protocol and known deviations

- 2 candidates per prompt (seeds 831001 / 831019), lower-PER candidate selected for *every* metric (= WSB "standard");
  `summary.md` also reports candidate 0 alone (single shot).
- Audio: 48 kHz FLAC → MP3 192 kb/s (libmp3lame) → each scorer reads the MP3, as in the bundle.
- ASR repeats: WSB takes min PER over 4 vLLM transcriptions. vLLM 0.14 is not installable on this aarch64 host, and the
  transformers backend is greedy and deterministic, so we use 1 repeat. That makes our PER slightly *stricter* than the
  published rows (published first-pass vs min-of-4 gaps are small, see `per_first_pass_micro` in a bundle summary).
- Seeds: YuE2 uses seed base + prompt index; our sampler uses one seed per process for a batch of songs.
- Lyrics: our model sings the frozen `reference_lyrics` (tags, emoji and stage directions already removed); YuE2 gets the
  raw lyrics with section tags.
- Style prompt: the WSB style text is passed as the chat request; s1 never saw style text, so MuLan / AMCaps / Q3O are not
  comparable until a caption-conditioned model exists.

## Usage

```bash
bash scripts/setup_wsb_venv.sh                       # once
python3 tools/wsb/fetch_assets.py                    # once, verifies 56 files
# GPU job: refuses to start while train_liubai_song.py runs (s1 must be stopped deliberately)
CKPT=out/liubai_song/s1/M_ema_s50000.pt NAME=s1_50k CFG=1.5 bash scripts/run_wsb.sh
# internal gate (own songs, no style target):
/root/envs/wsb-venv/bin/python tools/wsb/score.py --cand out/song_eval/s1_20k --targets gen --out out/wsb/s1_20k_gate
```

Output: `OUT/summary.md` (ours next to YuE2, Suno v6/v5, MiniMax 3, ACE-Step 1.5, HeartMuLa, LeVo 2, DiffRhythm 2),
`summary.json` (all and per-language groups), `per_song.jsonl`, cached receipts per song and metric.

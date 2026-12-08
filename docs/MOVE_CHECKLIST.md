# Moving s1 training to another machine (2026-12-08)

What has to travel with the run, in the order it matters. Numbers are from the
aarch64 host that has trained s1 since 2026-11-06 (4× A100, `main` at 6a8fd10).

## Hard constraint: world size 4

`out/liubai_song/s1/dcp/__{0..3}_0.distcp` is an FSDP2 checkpoint sharded for
**exactly 4 ranks**, and `seen/` names its streams `s{rank*workers+wid}of{4*workers}`.
Resuming needs 4 GPUs and `--workers 4` (the config). On a box with a different
GPU count the dcp cannot be loaded as-is. Two options then:

- pin the new run to 4 GPUs (simplest), or
- resume from an exported `M_ema_*.pt` with `--init-ckpt` and a re-derived
  `--steps`/LR schedule — this drops the optimizer state and the step counter,
  so the cosine schedule restarts and the pass over `seen/` is forfeited.

The training path JIT-compiles one CUDA kernel on first use
(`vae/rwkv.py` → `tools/RWKV-LM/RWKV-v7/train_temp/cuda/rwkv7_clampw.{cu,cpp}`,
upstream code, unpatched), so the new host needs **nvcc (CUDA 12.8 here) and
ninja** on PATH. Built kernels are cached in `~/.cache/torch_extensions/`; that
cache is per-machine, do not copy it. Same torch (2.10.0+cu128, Python 3.12)
on x86_64 or aarch64 is fine — this host is aarch64.

## 1. Code (git, MBs)

```bash
git clone git@github.com:xiaol/LiuBai-RWKV.git     # then git pull: origin/main is ahead of this host
git clone https://github.com/BlinkDL/RWKV-LM.git tools/RWKV-LM
git -C tools/RWKV-LM checkout 9a75f9f037afa4418ee6283b584b92b1adb89ca1
git -C tools/RWKV-LM apply "$PWD"/tools/patches/rwkv-lm-9a75f9f-train_temp.patch
```

`tools/RWKV-LM` is **required by the trainer**, not only by stage-1: `vae/song_prompt.py`
takes the tokenizer from `RWKV-v5/tokenizer` and the vocab from
`RWKV-v7/rwkv_vocab_v20230424.txt`. The patch in `tools/patches/` was regenerated
on 2026-12-08 (the previous copy was missing the `numpy` import and the
lyric-cursor aux-loss block in `src/model.py`); it reverse-applies cleanly against
this host's working tree. If `tools/RWKV-LM` is ever edited again, regenerate:

```bash
git -C tools/RWKV-LM diff > tools/patches/rwkv-lm-9a75f9f-train_temp.patch
```

`tools/YuE` (pinned 0edaf2f4) is only for the older YuE2 arms (`yue2-infer` in
`requirements/main.txt`); s1 training does not import it.

## 2. Python environments

Frozen in `requirements/` (2026-12-08). torch wheels are cu128 builds; install
torch first from the PyTorch index, then the rest.

| file | venv | needed for |
|---|---|---|
| `main.txt` | `venvs/yue2` | s1 training, gen_song, tools |
| `msvae.txt` | `/root/envs/msvae-venv` | MuQ underneath `venvs/msvae_shim` — encode/decode (gen, eval) only |
| `qwen-asr.txt` | `/root/envs/qwen-asr-venv` | Qwen3-ASR scoring (eval only) |
| `wsb.txt` | `/root/envs/wsb-venv` | `tools/wsb/score.py` (eval only) |

```bash
python3.12 -m venv venvs/yue2
venvs/yue2/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchaudio==2.10.0
venvs/yue2/bin/pip install -r requirements/main.txt      # skips the torch lines already satisfied
```

`venvs/msvae_shim` is not portable: it is absolute symlinks into
`/root/envs/msvae-venv/lib/python3.12/site-packages` plus a hand-written
`torchvision` stub (x_clip imports `torchvision.transforms`; the 0.21 binary does
not load under torch 2.10). Recreate it after building the msvae venv:

```bash
python3.12 -m venv /root/envs/msvae-venv
/root/envs/msvae-venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.6.0
/root/envs/msvae-venv/bin/pip install -r requirements/msvae.txt
bash scripts/setup_msvae_shim.sh /root/envs/msvae-venv
```

The eval venvs pull `fla-core`, `flash-linear-attention`, `triton` and
`qwen-asr` from local wheels (left as comments in the requirement files);
install those from PyPI at the same versions.

MSVAE weights and code live at `/models/msvae` (2.0 GB: `code/ weights/model.pt muq/`);
override with `MSVAE_DIR` if they land elsewhere. Only needed for encode/decode.

## 3. Resume state (copy — this is the part git cannot hold)

`/models/rwkv-music/out/liubai_song/s1/`

| item | size | note |
|---|---|---|
| `dcp/` | 75 GB | model + optimizer + EMA shards + step. **The only resumable state**; replaced every 2.5k steps |
| `config.json` | 3 KB | holds absolute `/models/...` paths and `init_ckpt` — edit on the new host |
| `seen/` | KB | 16 files, `s000of16.txt`…`s015of16.txt`; keeps the no-replacement pass |
| `M_ema_s320000.pt` | 10.3 GB | latest export; fallback and eval input |
| `log.txt` | 1 MB | training history (step, flow, eval lines) |
| `M_ema_s{20..310}000.pt` | 320 GB | 31 exports, every 10k; optional, eval history only |

`out/liubai_h/msvae_full1/M_ema_s20000.pt` (10 GB) is `config.json`'s `init_ckpt`;
needed only for a fresh start, never for a resume.

Minimum transfer: **dcp + latest EMA + config.json + seen/ ≈ 85 GB**.

Because `dcp/` is rewritten every ~4 h, copy it as a snapshot
(`rsync` while stopped, or `cp --reflink=auto` then rsync the copy) rather than
copying in place during training.

## 4. Data (`/models`, mounted from `100.125.40.2:/share-models`)

`/models` is **not in fstab**; after any reboot the mount is gone and s1 dies on
the first shard load. Mount it by hand:

```bash
mount -t nfs -o vers=3,rsize=1048576,wsize=1048576,hard,nolock,proto=tcp,timeo=600,retrans=2,sec=sys \
  100.125.40.2:/share-models /models
```

If the new machine mounts the same NFS export, nothing needs copying. Otherwise:

| path | size | role |
|---|---|---|
| `data/lat_msvae_full/lyric/` | 839 GB | timed-lyric latent shards (`--data`, also the val songs) |
| `data/lat_msvae_full/audio/` | 1.1 TB | audio-only shards (`--data-extra`) |
| `data/lat_msvae_full/suno/` | 59 GB | suno94k caption shards (`--data-suno`, `p_suno 0.1`) |
| `data/real_corpus/yrc/yrc_index.jsonl` | 46 MB | `config.json` `yrc`; YRC timestamps for the prompt |
| `models/rwkv-g1k-3b-temp/` | 5.5 GB | param-group split (frozen `emb./head.` rate) |

Everything else under `/models/rwkv-music` (lat_v5 112 GB, yue2 corpus/minted,
`out/stage1*`, `out/render/`, …) belongs to other arms and is not read by s1.
Eval extras: `models/Qwen3-ASR-1.7B` (4.4 GB), `/models/msvae`, and the venvs above.

The repo's `data/ models/ out/` are symlinks into `/models/rwkv-music`; recreate
them on the new host (`ln -s /models/rwkv-music/data data`, same for `models`,
`out`) or the default paths in the tools will not resolve.

## 5. Launch

```bash
cd rwkv-music
GPUS=0,1,2,3 nohup bash scripts/run_liubai_song.sh out/liubai_song/s1 --steps 755000 > nohup.out 2>&1 &
tail -f logs/liubai_song_s1.rank0.log
```

`--marks 1` is inherited from `config.json` on a plain resume. Archive the old
`logs/liubai_song_s1.rank*.log` first — the launcher overwrites them. Rank 0
alone writes a log; ranks 1–3 are empty by design. After any resume **check that
all four ranks reach a step** (a rank-1 OOM once left the others hung for 7.5 h
with no NCCL watchdog firing).

Do not put anything else on the GPUs while the run is live; two earlier crashes
came from a second job taking memory at a resume.

## 6. `/models` durability

The NFS export is the single copy of the latent data (2.0 TB) and of `dcp/`.
2 TB is not worth re-precomputing (the audio phase alone took a week of the four
GPUs at ~155× realtime), and `dcp/` is the only resumable state.

**No separate checkpoint backup, by decision (2026-12-08):** the mounted disk is
the durability layer for both the run and the data. That is the whole risk model
— it protects against a crash or migration of the training host, not against
loss of the NFS server itself.

#!/usr/bin/env python3
"""LiuBai-H whole-song training (user 2026-11-06: keep the 3B, prompt = metadata + lyrics, whole songs, MSVAE).

model : vae/gated_rwkv7.LiuBaiH, full-rank NAR deltas (--lora 0), blk 8 (0.32 s at 25 Hz), text prefix = vae/song_prompt.py
        (RWKV world tokens: title / artist / album / language / live / length / lyrics with or without timestamps).
        Init from an exported LiuBai-H checkpoint (--init-ckpt, default the MSVAE full-rank 20k EMA) incl. its lat_m / lat_s.
data  : supply a directory of latent shards with --data. Optional inputs are disabled by default.
loss  : rectified flow on --nar random blocks of the song x --K noisy copies (read-only F rows; the A stream runs over the
        whole song), dims [sem_off, sem_off + sem) x --sem-w; + adv_w x CE of the cursor advance on all blocks.
        CFG: with p --p-null the prompt is null_prompt() and the cursor NULL; otherwise prompt fields drop with --p-field,
        timestamps with --p-ts, the lyric text with --p-lyr-text (the cursor keeps the letters).
eval  : held-out dev songs (first --val-sec s), teacher-forced flow loss with own / swapped (another song's prompt +
        letters) / null conditioning on a fixed block subset and t grid -> gap_swap / gap_null.
ckpt  : <out>/dcp (resumable) and <out>/M_ema_s{step}.pt (bf16 EMA, args, lat_m, lat_s) for tools/gen_song.py.
usage : scripts/run_liubai_song.sh OUT [args]
"""
import argparse, datetime, glob, json, math, os, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from vae.gated_rwkv7 import LiuBaiH  # noqa: E402
from vae.train_liubai_h import crop_letters, load_shard, song, lyric_inputs, TINY  # noqa: E402
from vae import lyric_marks as LM  # noqa: E402
from vae.cursor_lm import N_MARK, N_CTC, BREAK  # noqa: E402
from vae.align_words import SPACE  # noqa: E402
from vae.cursor_lm import cursor_arrays, windows, NULL  # noqa: E402
from vae import song_prompt as SP  # noqa: E402

RATE, GRID = 25.0, 8
_WORD_TIMING = {}                                                                # path of the word_timing index -> {id: word_timing file}


def word_timing_map(path):
    if path and path not in _WORD_TIMING:
        sys.path.insert(0, str(ROOT / "tools")); import word_timing; _WORD_TIMING[path] = word_timing.load_index(path)
    return _WORD_TIMING.get(path, {})


def shard_files(root):
    """committed shards: the .meta.jsonl is written after the .npz"""
    return [p[:-len(".meta.jsonl")] for p in sorted(glob.glob(os.path.join(root, "r*_*[0-9].meta.jsonl")))]


@torch.no_grad()
def init_stanza_row(wz, wx):
    """Seed a missing stanza row from the BREAK row in the same set of weights."""
    wz.copy_(wx[BREAK - (N_CTC + 2)].expand_as(wz))


def prompt_ids(meta, c0, F_, rng, a, null):
    if null: return SP.encode(SP.null_prompt(rng=rng, lang=meta.get("lang")))
    t0, t1 = c0 / RATE, (c0 + F_) / RATE
    lines = [(l["t0"] - t0, l.get("prompt") or l["text"]) for l in meta.get("lines") or [] if t0 <= l["t0"] < t1]
    marks = [(m[0] - t0, m[1]) for m in meta.get("marks") or [] if t0 <= m[0] < t1]   # [verse] / [guitar solo]
    ids = SP.encode(SP.build(meta, lines, F_ / RATE, rng, a.p_field, a.p_ts, a.p_lyr_text, marks=marks, p_marks=a.p_marks))
    if len(ids) > a.max_tok: tail = SP.encode("\n\n" + SP.THINK); ids = ids[:a.max_tok - len(tail)] + tail      # very long lyrics: cut, keep the turn end
    return ids


def song_kind(meta, n_lines, a):
    """lyric = >= min_lines timed lines (letters + cursor); inst = no vocals ('instrumental' or a karaoke / 伴奏 title):
    empty letter string = cursor at END all song, prompt 'instrumental: true'; unk = vocals unknown / lyrics untimed or
    rejected: NULL cursor (as the CFG null), prompt without lines, no advance loss"""
    if n_lines >= a.min_lines: return "lyric"
    return "inst" if meta.get("lyric_kind") == "instrumental" or "acc" in (meta.get("flags") or []) else "unk"


def make_song(rng, d, meta, j, a, train=True):
    lat, ids, st, tab = song(d, j); T = len(lat) // GRID * GRID; Fm = int(a.max_sec * RATE) // GRID * GRID
    kind = song_kind(meta, len(tab), a)
    yp = word_timing_map(a.word_timing).get(meta["id"]) if a.word_timing and kind == "lyric" else None
    if yp and len(tab):                                                  # Optional word timing replaces MMS on the lines it matches
        import word_timing
        try: st, _ = word_timing.overlay_starts(ids, st, tab, word_timing.parse(yp), RATE)
        except Exception: pass
    if T < 4 * GRID: return None
    F_ = min(T, Fm); c0 = int(rng.integers(0, (T - F_) // GRID + 1)) * GRID if train else 0
    null = train and rng.random() < a.p_null
    lines0 = meta.get("lines") or []                                     # before the non-lyric reset below (marks need the text)
    if kind != "lyric": meta = dict(meta, lines=[], instrumental=kind == "inst")
    pr = prompt_ids(meta, c0, F_, random.Random(int(rng.integers(1 << 30))) if train else None, a, null and train)
    if kind != "lyric": al = ([], np.zeros(0), np.ones(F_, bool))
    elif a.marks: al = LM.crop_marked(ids, st, tab, c0, F_, LM.match_lines(lines0, ids, tab, RATE), RATE, stanza=bool(a.stanza))
    else: al = crop_letters(ids, st, tab, c0, F_)
    return lat[c0:c0 + F_].astype(np.float32), al, np.asarray(pr, np.int64), null or kind == "unk"    # 4th = NULL cursor


class Songs(torch.utils.data.IterableDataset):
    """train songs of all shards under roots (re-scanned every 50 shard visits: the precompute keeps adding), sampled WITHOUT
    replacement: every song once before any song twice. Shards are split over
    the rank x worker streams by crc32(dir/name); a stream picks a shard with p ~ its songs not yet taken this pass, takes
    up to per_visit of them. Taken songs are appended to <seen_dir>/s{stream}of{n}.txt ('E' = pass reset) so a resume
    continues the pass (needs the same world size and --workers).
    p_group = {root basename: p} gives a group a fixed share of the shard visits with its
    own pass ('E <group>' resets only that group), so its songs repeat while the main pass goes on; without shards of that
    group in this stream the share falls back to the rest."""
    def __init__(s, roots, seed, a, per_visit=16, seen_dir=None, p_group=None):
        s.roots, s.seed, s.a, s.per_visit, s.seen_dir, s.p_group = roots, seed, a, per_visit, seen_dir, p_group or {}
    def __iter__(s):
        import zlib
        from collections import defaultdict
        wi = torch.utils.data.get_worker_info(); nw, wid = (wi.num_workers, wi.id) if wi else (1, 0)
        rk, W = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        stream, ns = rk * nw + wid, W * nw
        rng = np.random.default_rng([s.seed, rk, wid]); n = 0
        elig, seen, log = {}, defaultdict(set), None                       # key = "<dir>/<shard>" -> eligible j / taken j
        if s.seen_dir:
            os.makedirs(s.seen_dir, exist_ok=True); p = os.path.join(s.seen_dir, f"s{stream:03d}of{ns}.txt")
            if os.path.exists(p):
                for l in open(p):
                    if l.startswith("E"):
                        gs = set(l[1:].split())                            # 'E' = all, 'E <group> ...' = those groups only
                        if not gs: seen.clear()
                        else:
                            for k in [k for k in seen if k.split("/")[0] in gs]: del seen[k]
                    elif l.strip(): k, j = l.split(); seen[k].add(int(j))
            log = open(p, "a")
        while True:
            if n % 50 == 0:
                allf = {os.path.basename(r.rstrip("/")) + "/" + os.path.basename(f): f for r in s.roots for f in shard_files(r)}
                mine = {k: f for k, f in allf.items() if zlib.crc32(k.encode()) % ns == stream} or allf
                keys = sorted(mine)
            n += 1
            if not keys: time.sleep(60); n = 0; continue
            ks = keys                                                      # fixed-share group (own pass) or the rest
            if s.p_group:
                g = next((g for g, p in s.p_group.items() if rng.random() < p), None)
                gk = [k for k in keys if k.split("/")[0] == g] if g else []
                ks = gk or [k for k in keys if k.split("/")[0] not in s.p_group] or keys
            rem = np.array([max(0, (len(elig[k]) if k in elig else 500) - len(seen[k])) for k in ks], np.float64)
            if rem.sum() == 0:                                             # every available song (of the group) taken: next pass
                gs = sorted({k.split("/")[0] for k in ks})
                for k in [k for k in seen if k.split("/")[0] in gs]: del seen[k]
                if log: log.write(f"E {' '.join(gs)}\n"); log.flush()
                continue
            k = ks[rng.choice(len(ks), p=rem / rem.sum())]; f = mine[k]; d = load_shard(f + ".npz")
            meta = [json.loads(l) for l in open(f + ".meta.jsonl", encoding="utf-8")]
            if k not in elig: elig[k] = [j for j, m in enumerate(meta) if m.get("split") == "train"]
            pool = [j for j in elig[k] if j not in seen[k]]
            for j in rng.permutation(pool)[:s.per_visit]:
                j = int(j); seen[k].add(j)
                if log: log.write(f"{k} {j}\n"); log.flush()
                x = make_song(rng, d, meta[j], j, s.a)
                if x is not None: yield x


def lr_scale(step, steps, warmup, anchor=0, original_steps=None):
    """Stretch only the remaining cosine arc. Resume from the same phase on every restart."""
    phase = step / steps
    if anchor:
        if not original_steps or anchor >= original_steps: raise ValueError("supply the previous schedule length")
        start = anchor / original_steps
        phase = step / original_steps if step <= anchor else start + (1 - start) * (step - anchor) / (steps - anchor)
    return min(1, step / warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(phase, 1))))


def completed_streams(seen_dir, streams, roots):
    """Check for a completed pass over the requested input directories."""
    count = 0
    for i in range(streams):
        path = seen_dir / f"s{i:03d}of{streams}.txt"
        if path.exists():
            with path.open("rb") as f:
                groups = {line.strip() for line in f if line.startswith(b"E ")}
            finished = {name for group in groups for name in group.split()[1:]}
            count += {Path(root).name.encode() for root in roots} <= finished
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/latents/primary", help="directory of latent shards")
    ap.add_argument("--data-extra", default="", help="optional directory of latent shards")
    ap.add_argument("--data-aux", default="", help="optional directory of latent shards")
    ap.add_argument("--init-ckpt", default=str(ROOT / "out/liubai_h/msvae_full1/M_ema_s20000.pt"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--max-sec", type=float, default=300.0); ap.add_argument("--min-lines", type=int, default=4)
    ap.add_argument("--max-tok", type=int, default=1536)
    ap.add_argument("--word-timing", default="", help="optional word timing index")
    ap.add_argument("--nar", type=int, default=192, help="blocks per song that get F rows"); ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--original-steps", type=int, default=0, help="previous schedule length for --full-pass-from")
    ap.add_argument("--full-pass-from", type=int, default=0, help="S1 checkpoint step starting a new full-song sampler pass")
    ap.add_argument("--lr", type=float, default=6e-5); ap.add_argument("--lr-new", type=float, default=3e-4); ap.add_argument("--lr-delta", type=float, default=1.5e-4)
    ap.add_argument("--adv-w", type=float, default=0.2); ap.add_argument("--ctx-noise", type=float, default=0.3)
    ap.add_argument("--p-null", type=float, default=0.1); ap.add_argument("--p-field", type=float, default=0.3)
    ap.add_argument("--p-ts", type=float, default=0.5); ap.add_argument("--p-lyr-text", type=float, default=0.2)
    ap.add_argument("--p-marks", type=float, default=0.3, help="drop the section / performance marks")
    ap.add_argument("--p-aux", type=float, default=0.0, help="fixed share of shard visits from --data-aux (own pass, songs "
                    "repeat); 0 = aux is just part of the one pass")
    ap.add_argument("--sem-w", type=float, default=3.0); ap.add_argument("--sem", type=int, default=32); ap.add_argument("--sem-off", type=int, default=32)
    ap.add_argument("--marks", type=int, default=-1, help="1 = phrasing marks in the cursor (vae/lyric_marks.py: pause / stop / hold / "
                    "line break / brackets, user 2026-12-02); -1 = as in <out>/config.json (0 if none), so a plain resume keeps it")
    ap.add_argument("--stanza", type=int, default=-1, help="1 = stanza breaks as their own mark (vae/lyric_marks.STANZA, user "
                    "2026-12-10) instead of a second BREAK; needs marks; -1 = as in config.json. Changing it needs a restart "
                    "script (the resume asserts the checkpoint's wx / wz rows match)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2500); ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--export-every", type=int, default=10000); ap.add_argument("--n-val", type=int, default=32); ap.add_argument("--val-sec", type=float, default=120.0)
    args = ap.parse_args()
    if not shard_files(args.data): ap.error("provide a directory of latent shards with --data")
    if not 0 <= args.p_aux < 1 or (args.p_aux and not args.data_aux):
        ap.error("use --data-aux with a share in [0, 1)")
    if args.full_pass_from:
        if not 0 < args.full_pass_from < min(args.steps, args.original_steps):
            ap.error("full pass needs a checkpoint before both cosine endpoints")
        if len({Path(r).name for r in (args.data, args.data_extra, args.data_aux) if r}) != sum(bool(r) for r in (args.data, args.data_extra, args.data_aux)):
            ap.error("input directories must have unique names")
        if not (Path(args.out) / "dcp/.metadata").is_file():
            ap.error("full pass requires an existing DCP")
    args.arch, args.mode, args.head, args.vae, args.enc, args.rate, args.blk, args.lora = "liubai_h", "cursor", "gated", "msvae", "msvae", RATE, 8, 0
    for k_, d in (("marks", 0), ("stanza", 0)):
        if getattr(args, k_) < 0:
            cf = Path(args.out) / "config.json"
            setattr(args, k_, int(json.load(open(cf)).get(k_, d)) if cf.exists() else d)
    if args.stanza and not args.marks: raise SystemExit("--stanza needs --marks 1")

    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60)); rank, world = dist.get_rank(), dist.get_world_size(); lr_ = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_); torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out); main_ = rank == 0
    if main_: out.mkdir(parents=True, exist_ok=True); json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    log = open(out / "log.txt", "a") if main_ else None
    def say(m):
        if main_: print(m, flush=True); log.write(m + "\n"); log.flush()

    torch.manual_seed(args.seed)
    tiny = dict(TINY, lora=0) if args.tiny else None
    with torch.device(dev): M = LiuBaiH(**(tiny or dict(lora=0)), blk=8, n_mark=N_MARK if args.marks else 0,   # built on the GPU: no 20 GB host copy per rank
                                         n_stanza=bool(args.stanza))
    if args.tiny:
        files = shard_files(args.data); lat = np.concatenate([load_shard(f + ".npz")["lat"][::7].astype(np.float32) for f in files[:4]])
        lat_m, lat_s = torch.from_numpy(lat.mean(0)), torch.from_numpy(lat.std(0)).clamp_min(1e-3)
    else:
        sd = torch.load(args.init_ckpt, map_location="cpu", mmap=True, weights_only=False)
        r_ = M.load_state_dict(sd["M"], strict=False); lat_m, lat_s = sd["lat_m"].float(), sd["lat_s"].float(); del sd
        assert not r_.unexpected_keys and set(r_.missing_keys) <= {"wx.weight", "wz.weight"}, r_
    if M.n_mark and (args.tiny or "wx.weight" in r_.missing_keys):
        with torch.no_grad(): M.wx.weight.copy_(M.wl.weight[SPACE].expand_as(M.wx.weight))
    if M.n_stanza and (args.tiny or "wz.weight" in r_.missing_keys):
        init_stanza_row(M.wz.weight, M.wx.weight)
    lat_m, lat_s = lat_m.to(dev), lat_s.to(dev)
    dw = torch.ones(64, device=dev); S0 = slice(args.sem_off, args.sem_off + args.sem); dw[S0] = args.sem_w; dw = dw / dw.mean()
    for n_, p in M.named_parameters():
        if n_.startswith(("emb.", "head.")) or n_ in ("blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"): p.requires_grad_(False)
    M.set_ckpt(True)
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, FSDPModule
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for b in M.blocks: fully_shard(b, mp_policy=mp)
    fully_shard(M, mp_policy=mp)
    from vae.gated_rwkv7 import FullDelta
    full = {n_ + ".weight" for n_, m in M.named_modules() if isinstance(m, FullDelta)}
    G3B = ROOT / "models/rwkv-g1k-3b-temp"
    pre = set(torch.load(str(G3B / os.listdir(G3B)[0]), map_location="cpu", mmap=True, weights_only=True).keys()) if not args.tiny else set()
    named = [(n_, p) for n_, p in M.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for n_, p in named if n_ in pre], lr=args.lr),
              dict(params=[p for n_, p in named if n_ not in pre and n_ not in full], lr=args.lr_new),
              dict(params=[p for n_, p in named if n_ in full], lr=args.lr_delta)]
    groups = [g for g in groups if g["params"]]
    for g in groups: g["base_lr"] = g["lr"]
    conf_lr = [g["lr"] for g in groups]                                  # a resume restores the saved ones; these win
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.01)
    ema = {n_: p.detach().clone() for n_, p in M.named_parameters()}
    say(f"LiuBai-H song: {sum(p.numel() for p in M.parameters()) / 1e9:.3f}B params, world {world}, 1 song / GPU, max {args.max_sec:.0f} s, "
        f"nar {args.nar} blocks x K {args.K}, shards {len(shard_files(args.data))} + {len(shard_files(args.data_extra)) if args.data_extra else 0}"
        f" + {len(shard_files(args.data_aux)) if args.data_aux else 0} aux, init {args.init_ckpt if not args.tiny else 'tiny'}")

    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    import torch.distributed.checkpoint as dcp
    step = 0; ck = out / "dcp"
    if (ck / ".metadata").exists():
        msd, osd = get_state_dict(M, opt); st = dict(model=msd, opt=osd, ema=ema, step=torch.tensor(0))
        from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader
        have = FileSystemReader(str(ck)).read_metadata().state_dict_metadata
        new_wx = M.n_mark and "model.wx.weight" not in have             # marks added: wx stays new (starts as SPACE)
        if M.n_stanza and not new_wx:                                   # wx row count is the run's if there is a wx at all
            assert have["model.wx.weight"].size[0] == M.wx.weight.shape[0], (
                f"checkpoint wx has {have['model.wx.weight'].size[0]} rows, the run wants {M.wx.weight.shape[0]}: "
                "--marks / --stanza changed, use a restart script, not a plain resume")
        new_wz = M.n_stanza and "model.wz.weight" not in have           # stanza added: wz stays new (starts as the BREAK row)
        dcp.load(st, checkpoint_id=str(ck), planner=DefaultLoadPlanner(allow_partial_load=bool(new_wx or new_wz)))
        set_state_dict(M, opt, model_state_dict=st["model"], optim_state_dict=st["opt"])
        if new_wz:
            init_stanza_row(M.wz.weight, M.wx.weight)
            init_stanza_row(ema["wz.weight"], ema["wx.weight"])
        if new_wx: say("marks: wx not in the checkpoint, starts from the SPACE row")
        if new_wz: say("stanza: initialized live and EMA stanza rows from their respective BREAK rows")
        for g, b in zip(opt.param_groups, conf_lr): g["base_lr"] = b
        step = int(st["step"]); say(f"resumed at step {step}")

    if args.full_pass_from and step < args.full_pass_from:
        raise RuntimeError(f"DCP step {step} predates the full-pass anchor {args.full_pass_from}")

    def save():
        msd, osd = get_state_dict(M, opt); tmp = out / f"dcp.tmp{step}"
        dcp.save(dict(model=msd, opt=osd, ema=ema, step=torch.tensor(step)), checkpoint_id=str(tmp)); dist.barrier()
        if main_:
            import shutil
            if ck.exists(): shutil.rmtree(ck)
            os.replace(tmp, ck)
        dist.barrier()
        torch._C._host_emptyCache()           # dcp stages each rank's model + opt + ema shard (~24 GB) in cached pinned host memory;
                                              # kept, 4 ranks + the precompute ran the host out of RAM (OOM kill at step 3700)

    @torch.no_grad()
    def swap_ema():
        for m in M.modules():
            if isinstance(m, FSDPModule): m.reshard()
        for n_, p in M.named_parameters():
            t = p.detach().clone(); p.detach().copy_(ema[n_]); ema[n_].copy_(t)

    @torch.no_grad()
    def export():
        sd = {}
        for n_, t in ema.items():                 # copy each gathered tensor to host at once: the full 5.1B bf16 model (~10 GB)
            full_ = (t.full_tensor() if hasattr(t, "full_tensor") else t).to(torch.bfloat16)   # on GPU 0 next to training +
            if main_: sd[n_] = full_.cpu()                                                     # precompute OOMed at step 10k
            del full_
        if main_:
            torch.cuda.empty_cache()
            torch.save(dict(M=sd, step=step, args=dict(vars(args), tiny_cfg=tiny), lat_m=lat_m.cpu(), lat_s=lat_s.cpu()), out / f"M_ema_s{step}.pt")
        dist.barrier()

    def inputs(x, lyr_src=None):
        """one song -> z [1,NB,D], fm [1,NB,blk], lyr / a_c / a_t, txt [1,P]; lyr_src = (letters, prompt) of another song (swap)"""
        lat, al, pr, null = x; lat, pr = np.asarray(lat), np.asarray(pr)      # the DataLoader hands back tensors
        al = (np.asarray(al[0]).tolist(), np.asarray(al[1]), np.asarray(al[2]).astype(bool)); NB = len(lat) // 8
        z = ((torch.from_numpy(lat).to(dev) - lat_m) / lat_s).reshape(1, NB, -1)
        fm = torch.from_numpy(al[2]).to(dev).view(1, NB, 8).float()
        if lyr_src is None: lyr, a_c, a_t = lyric_inputs(M, [al], NB, [null])
        else:
            c, a = cursor_arrays(al[1], NB, 8); lyr = torch.from_numpy(windows(lyr_src[0], c, M.wb, M.wf))[None]
            a_t = torch.from_numpy(np.minimum(a, M.max_adv - 1))[None]; a_c = a_t.clone(); pr = lyr_src[1]
        txt = torch.from_numpy(pr)[None].to(dev)
        return z, fm, lyr, a_c, a_t, (txt % M.emb.num_embeddings if args.tiny else txt), NB    # tiny vocab 256

    def flow_err(z_in, z, lyr, a_c, txt, nar, K, gen=None, tg=None):
        G = len(nar) * K; D = z.shape[-1]; zr = z[:, nar].repeat_interleave(K, 1)
        t = torch.sigmoid(torch.randn(1, G, device=dev, generator=gen)) if tg is None else tg.repeat(len(nar))[None]
        n = torch.randn(zr.shape, device=dev, generator=gen); xt = (1 - t[..., None]) * n + t[..., None] * zr
        h, v, _, lg = M.velocity(z_in, lyr.to(dev), a_c.to(dev), xt, t, nar, reps=K, txt=txt)
        return lg, ((v.float() - (zr - n)) ** 2).view(1, G, 8, -1)

    vr = np.random.default_rng(12345); val = []                             # dev songs, identical on every rank
    for f in shard_files(args.data):
        if len(val) >= args.n_val: break
        d = load_shard(f + ".npz"); meta = [json.loads(l) for l in open(f + ".meta.jsonl", encoding="utf-8")]; nl = np.diff(d["line_off"])
        for j, m in enumerate(meta):
            if m.get("split") == "dev" and nl[j] >= args.min_lines and len(val) < args.n_val:
                a2 = argparse.Namespace(**{**vars(args), "max_sec": args.val_sec})
                x = make_song(vr, d, m, j, a2, train=False)
                if x is not None and len(x[0]) >= 8 * 64: val.append(x)
    val = val[:len(val) // world * world]; vmine = list(range(rank, len(val), world))
    say(f"val songs: {len(val)}")

    @torch.no_grad()
    def evaluate():
        swap_ema(); M.eval(); tg = torch.tensor([0.3, 0.5, 0.7, 0.9], device=dev); acc = torch.zeros(10, device=dev)
        for i in vmine:
            other = val[(i + 1) % len(val)]
            for k, src in enumerate((None, (other[1][0], other[2]), "null")):
                if src == "null":
                    z, fm, lyr, a_c, a_t, _, NB = inputs(val[i]); lyr = torch.full_like(lyr, NULL); a_c = torch.full_like(a_c, M.max_adv)
                    txt = torch.tensor([SP.encode(SP.null_prompt())], device=dev) % M.emb.num_embeddings
                else: z, fm, lyr, a_c, a_t, txt, NB = inputs(val[i], src)
                nar = list(range(0, NB, 4))
                logits, e2 = flow_err(z, z, lyr, a_c, txt, nar, 4, gen=torch.Generator(device=dev).manual_seed(7), tg=tg)
                if k == 0:
                    valid = fm.min(-1).values > 0
                    y = a_t.to(dev)[valid]
                    pred = logits.float()[valid]
                    acc[7] += F.cross_entropy(pred, y, reduction="sum")
                    acc[8] += (pred.argmax(-1) == y).sum()
                    acc[9] += y.numel()
                w = fm[:, nar].repeat_interleave(4, 1)[..., None].expand_as(e2)
                acc[k] += (e2 * w).sum() / w.sum().clamp_min(1); acc[3 + k] += (e2[..., S0] * w[..., S0]).sum() / w[..., S0].sum().clamp_min(1)
            acc[6] += 1
        dist.all_reduce(acc); M.train(); swap_ema(); a = (acc[:6] / acc[6].clamp_min(1)).tolist()
        return dict(fl_own=a[0], gap_swap=a[1] - a[0], gap_null=a[2] - a[0], sem_own=a[3], sgap_swap=a[4] - a[3], sgap_null=a[5] - a[3],
                    dev_adv=(acc[7] / acc[9].clamp_min(1)).item(), dev_adv_acc=(acc[8] / acc[9].clamp_min(1)).item())

    def probe_full_song():
        # Exercise all four shards at maximum length, including backward with the loaded Adam state.
        # No sampler reads, optimizer updates, or EMA writes.
        nb = int(args.max_sec * RATE) // GRID
        z = torch.zeros(1, nb, GRID * 64, device=dev)
        lyr = torch.full((1, nb, M.wb + M.wf), NULL, dtype=torch.long)
        advance = torch.zeros(1, nb, dtype=torch.long)
        txt = torch.zeros(1, args.max_tok, dtype=torch.long, device=dev)
        nar = np.linspace(0, nb - 1, min(nb, args.nar), dtype=int).tolist()
        opt.zero_grad(set_to_none=True)
        lg, err = flow_err(z, z, lyr, advance, txt, nar, args.K)
        loss = err.mean() + args.adv_w * F.cross_entropy(lg.float()[0], advance[0].to(dev))
        loss.backward()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss): raise RuntimeError("non-finite full-song probe")
        peak = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=dev)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        say(f"full-song probe passed: {nb} blocks, {args.max_tok} prefix, peak across ranks {peak.item():.2f} GiB")

    if args.full_pass_from:
        with torch.random.fork_rng(devices=[lr_]):
            probe_full_song()
        if val: say(f"BASELINE step {step} " + " ".join(f"{k} {v_:.4f}" for k, v_ in evaluate().items()))

    roots = [args.data] + [r for r in (args.data_extra, args.data_aux) if r]   # may not exist yet: shard_files() rescans
    dl = iter(torch.utils.data.DataLoader(Songs(roots, args.seed * 1000 + step, args, seen_dir=str(out / "seen"),
        p_group={os.path.basename(args.data_aux.rstrip("/")): args.p_aux} if args.data_aux and args.p_aux > 0 else None), batch_size=None, num_workers=args.workers,
                                          prefetch_factor=4, persistent_workers=True))
    rng = np.random.default_rng([args.seed, rank, step]); t0 = time.time(); accl, n_acc = {}, 0; M.train()
    sched = lambda s_: lr_scale(s_, args.steps, args.warmup, args.full_pass_from, args.original_steps)
    streams = world * args.workers
    pass_done = False
    while step < args.steps:
        step += 1; x = next(dl); z, fm, lyr, a_c, a_t, txt, NB = inputs(x)
        for g in opt.param_groups: g["lr"] = g["base_lr"] * sched(step)
        nar = sorted(rng.choice(NB, min(NB, args.nar), replace=False).tolist())
        sig = (torch.rand(()) * args.ctx_noise).sqrt().item(); z_ctx = z + sig * torch.randn_like(z)
        lg, e2 = flow_err(z_ctx, z, lyr, a_c, txt, nar, args.K)
        w = fm[:, nar].repeat_interleave(args.K, 1)[..., None]
        lf = ((e2 * dw).mean(-1, keepdim=True) * w).sum() / w.sum().clamp_min(1)
        valid = (fm.min(-1).values > 0) & (not x[3])
        if valid.any(): la = F.cross_entropy(lg.float()[valid], a_t.to(dev)[valid]); aac = (lg[valid].argmax(-1) == a_t.to(dev)[valid]).float().mean()
        else: la = lg.float().sum() * 0; aac = torch.zeros((), device=dev)
        loss = lf + args.adv_w * la
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0); gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        opt.step()
        dec = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for n_, p in M.named_parameters(): ema[n_].lerp_(p.detach(), 1 - dec)
        for k, v_ in dict(flow=lf.detach(), adv=la.detach(), adv_acc=aac, gn=gn, sec=torch.tensor(NB * 8 / RATE, device=dev),
                          tok=torch.tensor(float(txt.shape[1]), device=dev), adv_frac=valid.any().float()).items(): accl[k] = accl.get(k, 0) + v_
        n_acc += 1
        if step % 50 == 0:
            lrs = "/".join("%.1e" % g["lr"] for g in opt.param_groups)
            red = torch.stack([v_ for v_ in accl.values()]).float() / n_acc; dist.all_reduce(red); red /= world
            say(f"step {step} " + " ".join(f"{k} {v_:.4f}" for k, v_ in zip(accl, red.tolist())) +
                f" lr {lrs} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G host {int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 2**20:.1f}G")
            accl, n_acc = {}, 0
        # Drain prefetched songs for 50 steps before the next checkpoint.
        if args.full_pass_from and (step + 50) % args.save_every == 0:
            done = torch.zeros((), dtype=torch.int64, device=dev)
            if main_: done.fill_(completed_streams(out / "seen", streams, roots))
            dist.broadcast(done, src=0)
            pass_done = done.item() == streams
            say(f"full pass step {step}: {done.item()}/{streams} streams complete")
        final = step == args.steps or (pass_done and step % args.save_every == 0)
        if val and (step % args.eval_every == 0 or final):
            say(f"EVAL step {step} " + " ".join(f"{k} {v_:.4f}" for k, v_ in evaluate().items()))
        if step % args.save_every == 0 or final: save()
        if step % args.export_every == 0 or final: export()
        if final and args.full_pass_from:
            if not pass_done: raise RuntimeError("S1 step ceiling reached before all sampler streams completed")
            if main_: (out / "full_pass.done").write_text(f"{step}\n")
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

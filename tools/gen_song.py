#!/usr/bin/env python3
"""Whole-song generation with a LiuBai-H song checkpoint (vae/train_liubai_song.py): text prompt (metadata + lyrics) ->
MSVAE latents block by block (0.32 s) -> 48 kHz stereo. No audio prompt.

inputs : either one song from flags (--lyrics FILE: .lrc "[mm:ss.xx] text" lines or plain text, one sung line per line;
         --title --artist --album --lang ISO-639-3 --live --style "dream pop, female vocals, slow" (Suno-style tag line,
         learned from suno94k); --dur seconds, default last timestamp + 20 s or 30 s + 3 s/line)
         or --dev N: the first N held-out dev songs of the precomputed shards (their metadata + timed lyrics, length capped
         at --max-sec), for listening tests. --no-ts drops the timestamps (prompt without times, free cursor timing).
lyrics : romanised letters (vae.data) per line, lines joined by a space = the training cursor string (checkpoints trained with
         --marks: vae/lyric_marks.song_ids, punctuation / bracket marks and BREAK between lines). With timestamps the
         cursor jumps to a line's first letter when its start time is reached and cannot enter the next line early.
sampler: incremental (LiuBaiH.cache_init / step_hidden / step_velocity), Euler --steps, CFG --cfg on the flow velocity
         against the null prompt + NULL cursor (two rows per song); cursor advance sampled from the advance head.
         or --test FILE: a fixed song list (data/song_test16.json: id, shard, j), split over GPUs with --part i --parts n
         (one process per GPU, songs i, i+n, ...); --recon decodes those songs' true MSVAE latents instead (score ceiling).
out    : <out>/<k>_<slug>.flac (48 kHz stereo) + .txt (the prompt) + gen[.part<i>].json (settings, timed lines, advance totals)
speed  : step_velocity runs as a CUDA-graph replay from block 1 on (vae/graph_step.py; --no-graph = eager, ~2x slower)
usage  : venvs/yue2/bin/python tools/gen_song.py --ckpt out/liubai_song/s1/M_ema_s10000.pt --out out/gen/s1_10k --dev 8
"""
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from vae.gated_rwkv7 import LiuBaiH  # noqa: E402
from vae.data import romanise, encode_text  # noqa: E402
from vae.cursor_lm import windows, NULL  # noqa: E402
from vae.align_words import SPACE  # noqa: E402
from vae import lyric_marks as LM  # noqa: E402
from vae.cursor_lm import N_MARK  # noqa: E402
from vae import song_prompt as SP  # noqa: E402
from vae.graph_step import GraphedVelocity  # noqa: E402

RATE, BLK = 25.0, 8
LRC = re.compile(r"\[(\d+):(\d+)(?:[.:](\d+))?\]")


def read_lyrics(path):
    """-> [(t0 or None, text)]. LRC: [mm:ss.xx] / [mm:ss:xx] / [mm:ss]; a line with several stamps ([00:10.00][01:20.00] chorus)
    is repeated at each; timed lines are sorted by time. Tag lines ([ti:...], [verse]) are skipped."""
    out = []
    for l in open(path, encoding="utf-8"):
        l = l.strip(); tl = []
        while (m := LRC.match(l)):
            tl.append(int(m.group(1)) * 60 + int(m.group(2)) + (float("0." + m.group(3)) if m.group(3) else 0.0)); l = l[m.end():].strip()
        if tl: out += [(t, l) for t in tl]
        elif l and not l.startswith("["): out.append((None, l))
    out = [(t, x) for t, x in out if x]
    if out and all(t is not None for t, _ in out): out.sort(key=lambda r: r[0])
    return out


def letters(lines):
    """-> ids (lines joined by SPACE), start index of each line (None if it has no letters)"""
    ids, starts = [], []
    for _, text in lines:
        li = encode_text(romanise(text))
        if not li: starts.append(None); continue
        if ids: ids.append(SPACE)
        starts.append(len(ids)); ids += li
    return ids, starts


def dev_songs(data, n, max_sec, min_lines=4):
    import glob
    out = []
    for p in sorted(glob.glob(f"{data}/r*_*[0-9].meta.jsonl")):
        for m in map(json.loads, open(p, encoding="utf-8")):
            if m.get("split") == "dev" and len(m.get("lines") or []) >= min_lines:
                out.append(song_entry(m, max_sec))
                if len(out) >= n: return out
    return out


def song_entry(m, max_sec):
    dur = min(m["dur"], max_sec); L = [l for l in m["lines"] if l["t0"] < dur - 2]
    return dict(meta=m, lines=[(l["t0"], l["text"]) for l in L],          # cleaned text: letters() builds the cursor from it
                plines=[(l["t0"], l.get("prompt") or l["text"]) for l in L],   # as training: suno94k keeps "... [ad-lib]"
                marks=[(t, x) for t, x in (m.get("marks") or []) if t < dur],  # suno94k [verse] / [guitar solo]
                t1=[min(l.get("t1") or l["t0"] + 5, dur) for l in L], dur=dur, name=m["id"])


def test_songs(path, max_sec):
    out = []
    for e in json.load(open(path, encoding="utf-8")):
        with open(e["shard"] + ".meta.jsonl", encoding="utf-8") as f:
            m = json.loads(next(l for k, l in enumerate(f) if k == e["j"]))
        assert m["id"] == e["id"], (e, m["id"]); s = song_entry(m, max_sec); s.update(shard=e["shard"], j=e["j"]); out.append(s)
    return out


WSB_MANIFEST = "/models/rwkv-music/data/wsb/WildSongBench/benchmark/reproduction_manifest.jsonl"
WSB_LANG = {"zh": "cmn", "en": "eng"}


def wsb_songs(path, idx, sec_per_line, max_sec, style_field=False):
    """WildSongBench prompts (benchmark/reproduction_manifest.jsonl: style) -> untimed songs. The sung lines are the frozen
    WSB `reference_lyrics` (wsb_metrics/data/evaluation_targets.jsonl = exactly what PER is scored against: section tags,
    emoji and stage directions removed, bracketed backing vocals kept as text); YuE2 itself gets the raw lyrics with tags,
    our cursor model has no use for tags. The style text becomes the chat request (honest zero-shot conditioning for a
    checkpoint trained before suno94k, which had no style field) or, with --wsb-style-field, the prompt's style: field,
    which is what a suno94k-trained checkpoint saw. lang from the WSB target, length = sec_per_line per line + 20 s,
    capped at max_sec."""
    T = {r["prompt_index"]: r for r in map(json.loads, open("/models/rwkv-music/evalers/wsb_metrics/data/evaluation_targets.jsonl", encoding="utf-8"))}
    out = []
    for r in map(json.loads, open(path, encoding="utf-8")):
        i = r["prompt_index"]
        if idx and i not in idx: continue
        lines = [(None, x.strip()) for x in T[i]["reference_lyrics"].splitlines() if x.strip()]
        dur = min(max_sec, 20.0 + sec_per_line * len(lines))
        style = " ".join(r["style"].split())
        meta = dict(lang=WSB_LANG.get(T[i]["lang"], ""), style=style if style_field else "")
        out.append(dict(meta=meta, lines=lines, t1=[None] * len(lines), dur=dur, name=f"wsb{i:03d}", wsb=i,
                        request=None if style_field else style))
    return out


def prompt_ids(prompt, max_tok):
    """as in training (train_liubai_song.prompt_ids): a prompt over max_tok tokens is cut, keeping the turn end"""
    ids = SP.encode(prompt)
    if len(ids) > max_tok: tail = SP.encode("\n\n" + SP.THINK); ids = ids[:max_tok - len(tail)] + tail
    return ids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--lyrics", default=""); ap.add_argument("--title", default=""); ap.add_argument("--artist", default="")
    ap.add_argument("--album", default=""); ap.add_argument("--lang", default=""); ap.add_argument("--live", action="store_true"); ap.add_argument("--instrumental", action="store_true", help="no vocals (prompt instrumental: true, no lyrics)")
    ap.add_argument("--style", default="", help="style caption, Suno tag-line style: 'dream pop, female vocals, slow, warm'")
    ap.add_argument("--dur", type=float, default=0.0)
    ap.add_argument("--request", default="Make a song.", help="user request text, any language / wording (chat template User turn)")
    ap.add_argument("--dev", type=int, default=0); ap.add_argument("--data", default="/models/rwkv-music/data/lat_msvae_full/lyric")
    ap.add_argument("--max-sec", type=float, default=300.0); ap.add_argument("--no-ts", action="store_true")
    ap.add_argument("--no-prompt-ts", action="store_true", help="drop timestamps from the prompt text only; the cursor still follows them")
    ap.add_argument("--cfg", type=float, default=3.0); ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg1-skip-null", action="store_true", help="with --cfg 1: drop the (cancelled) null rows, batch R not 2R. "
                    "No speedup for a few songs (bandwidth-bound: batch 1-8 cost the same); helps at ~16+ songs. bf16 batch-size "
                    "drift changes the sampled cursor, so the same seed gives a different song than without the flag")
    ap.add_argument("--adv-temp", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lead", type=float, default=0.16, help="s before a line's timestamp at which the cursor may enter it")
    ap.add_argument("--test", default="", help="fixed song list json (id, shard, j), e.g. data/song_test16.json")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--recon", action="store_true", help="with --test/--dev: decode the songs' true latents (no LM)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--devices", default="", help="split the model's layers over these GPUs, e.g. 0,1,2,3 (to run next to a "
                    "training job; implies --no-graph). Default: everything on one GPU")
    ap.add_argument("--wsb", default="", help="WildSongBench prompts: 'all' or comma list of prompt indices (0-191); songs carry "
                    "`wsb` for tools/wsb/score.py. Seed per WSB candidate: use --seed 831001 / 831019 for candidates 0 / 1")
    ap.add_argument("--wsb-manifest", default=WSB_MANIFEST); ap.add_argument("--wsb-sec-per-line", type=float, default=4.0)
    ap.add_argument("--wsb-style-field", action="store_true", help="put the WSB style text in the prompt's style: field "
                    "instead of the chat request (only for a checkpoint trained with suno94k, which has that field)")
    ap.add_argument("--decode-latents", action="store_true", help="only decode the <out>/*.lat.npy of an earlier run to .flac")
    args = ap.parse_args(); dev = "cuda"; out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    if args.decode_latents:
        return decode_latents(out, sorted(p.name[:-len(".lat.npy")] for p in out.glob("*.lat.npy")))

    if args.wsb:
        idx = set() if args.wsb == "all" else {int(x) for x in args.wsb.split(",")}
        songs = wsb_songs(args.wsb_manifest, idx, args.wsb_sec_per_line, args.max_sec, args.wsb_style_field)
    elif args.test: songs = test_songs(args.test, args.max_sec)
    elif args.dev: songs = dev_songs(args.data, args.dev, args.max_sec)
    else:
        lines = read_lyrics(args.lyrics) if args.lyrics and not args.instrumental else []
        tl = [t for t, _ in lines if t is not None]
        dur = args.dur or ((max(tl) + 20) if tl else 30 + 3 * len(lines))
        meta = dict(title=args.title, artists=args.artist, album=args.album, lang=args.lang, style=args.style,
                    is_live=True if args.live else None,     # not "false": suno94k (the only songs with style:) never has is_live
                    instrumental=args.instrumental)
        songs = [dict(meta=meta, lines=lines, t1=[None] * len(lines), dur=dur, name=re.sub(r"\W+", "_", args.title or "song").strip("_")[:40] or "song")]
    for k, s in enumerate(songs): s["k"] = k
    songs = songs[args.part::args.parts]; tag = f".part{args.part}" if args.parts > 1 else ""
    for s in songs:
        timed = not args.no_ts and all(t is not None for t, _ in s["lines"]) and bool(s["lines"])
        s["timed"] = timed
        s["prompt"] = SP.build(s["meta"], [(t or 0.0, x) for t, x in (s.get("plines") or s["lines"])], s["dur"], None,
                               p_ts=0.0 if timed and not args.no_prompt_ts else 1.0, req=s.get("request") or args.request, marks=s.get("marks") or ())
        s["NB"] = int(s["dur"] * RATE) // BLK
    print(f"{len(songs)} songs, longest {max(s['dur'] for s in songs):.0f} s", flush=True)
    if args.recon: return recon(songs, out, tag, args)
    if not args.ckpt: ap.error("--ckpt is required unless --recon")

    sd = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False); ta = sd["args"]
    marks = bool(ta.get("marks", 0))                                     # phrasing marks (vae/lyric_marks.py) in the cursor
    for s in songs: s["ids"], s["lstart"] = LM.song_ids([x for _, x in s["lines"]]) if marks else letters(s["lines"])
    with torch.device("meta"):                                           # no fp32 host copy / random init of 5.1B params
        M = LiuBaiH(**(ta.get("tiny_cfg") or dict(lora=ta.get("lora", 0))), blk=ta.get("blk", 8), n_mark=N_MARK if marks else 0)
    M.load_state_dict(sd["M"], assign=True); M = M.to(torch.bfloat16).eval()
    if args.devices: M.place([f"cuda:{d}" for d in args.devices.split(",")]); args.no_graph = True; dev = f"cuda:{args.devices.split(',')[0]}"
    else: M = M.to(dev)
    lat_m, lat_s = sd["lat_m"].to(dev), sd["lat_s"].to(dev); step = sd.get("step"); del sd
    vocab = M.emb.num_embeddings
    R = len(songs); NB = max(s["NB"] for s in songs); D = M.D; W = M.wb + M.wf
    gen = torch.Generator(device=dev).manual_seed(args.seed); ts = torch.linspace(0, 1, args.steps + 1, device=dev)
    usecfg = args.cfg != 1.0 or not args.cfg1_skip_null                  # off: cfg 1 = conditional velocity only, no null rows
    two = (lambda x: torch.cat([x, x])) if usecfg else (lambda x: x); RR = 2 * R if usecfg else R
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        caches = [M.cache_init(1, dev, torch.tensor([prompt_ids(s["prompt"], ta.get("max_tok", 1536))], device=dev) % vocab) for s in songs]
        reqs = [s.get("request") or args.request for s in songs]               # CFG null = the song's own request (as in training)
        nulls = {q: M.cache_init(1, dev, torch.tensor([SP.encode(SP.null_prompt(q))], device=dev) % vocab) for q in dict.fromkeys(reqs)} if usecfg else {}
        nullc = [nulls[q] for q in reqs] if usecfg else []
        cache = [{k: torch.cat([c[l][k] for c in caches] + [n[l][k] for n in nullc]) for k in caches[0][l]} for l in range(len(caches[0]))]
    print(f"prompts cached ({time.time() - t0:.0f}s), generating {NB} blocks x {args.steps} steps, cfg {args.cfg}", flush=True)
    z = torch.zeros(R, NB, D, device=dev); cs = np.zeros(R, np.int64); adv = np.zeros(R, np.int64)
    nullw = torch.full((R, W), NULL, dtype=torch.long, device=dev); nulla = torch.full((R,), M.max_adv, dtype=torch.long, device=dev)
    G = None
    for i in range(NB):
        tb = i * BLK / RATE
        for r, s in enumerate(songs):                                      # timestamps: jump to a line once its time has come
            if s["timed"]:
                for k, (t, _) in enumerate(s["lines"]):
                    if s["lstart"][k] is not None and t - args.lead <= tb and cs[r] < s["lstart"][k]: cs[r] = s["lstart"][k]
        Wc = torch.from_numpy(np.stack([windows(s["ids"], cs[r:r + 1], M.wb, M.wf)[0] for r, s in enumerate(songs)])).to(dev)
        WW = torch.cat([Wc, nullw]) if usecfg else Wc; zprev = None if i == 0 else two(z[:, i - 1])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = M.step_hidden(zprev, WW, cache); lg = M.adv(h[:R]).float()
        a = torch.multinomial(torch.softmax(lg / args.adv_temp, -1), 1, generator=gen)[:, 0].cpu().numpy()
        for r, s in enumerate(songs):
            lim = len(s["ids"]) - cs[r]                                     # training cursor never passes the last letter
            if s["timed"]:                                                  # do not run into a line before its time
                nxt = [s["lstart"][k] for k, (t, _) in enumerate(s["lines"]) if s["lstart"][k] is not None and t - args.lead > tb + BLK / RATE]
                if nxt: lim = min(lim, max(0, min(nxt) - (0 if marks else 1) - cs[r]))   # marks: may pass the BREAK and wait on it
            a[r] = max(0, min(int(a[r]), lim))
        A = torch.from_numpy(np.minimum(a, M.max_adv - 1)).to(dev); AA = torch.cat([A, nulla]) if usecfg else A
        x = torch.randn(R, D, device=dev, generator=gen)
        graph = not args.no_graph and zprev is not None                       # block 0 has no previous block: eager
        if graph:
            if G is None: G = GraphedVelocity(M, cache, two(x), ts[0].expand(RR).contiguous(), WW, AA, zprev)
            else: G.load(cache, WW, AA, zprev)
        for j in range(args.steps):
            if graph: v = G(two(x), ts[j].expand(RR))
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = M.step_velocity(two(x), ts[j].expand(RR), WW, AA, cache, zprev).float()
            x = x + (ts[j + 1] - ts[j]) * ((v[R:] + args.cfg * (v[:R] - v[R:])) if usecfg else v)
        z[:, i] = x; cs += a; adv += a
        if i % 100 == 0: print(f"block {i}/{NB} {time.time() - t0:.0f}s", flush=True)
    del M, cache, G; torch.cuda.empty_cache()
    for r, s in enumerate(songs): s["adv"] = int(adv[r]); s["letters"] = len(s["ids"])
    write_songs(songs, [z[r, :s["NB"]].reshape(1, -1, 64) * lat_s + lat_m for r, s in enumerate(songs)], out, tag, args, step, t0)


def write_songs(songs, zs, out, tag, args, step, t0):
    """latents (<stem>.lat.npy, MSVAE scale) + prompt + gen json first, then decode: a decoder failure keeps the generation
    (re-decode with --decode-latents)"""
    keep = ("k", "name", "file", "dur", "timed", "letters", "adv", "prompt", "wsb")
    for s, zz in zip(songs, zs):
        stem = f"{s['k']:03d}_{s['name']}"; s["file"] = stem + ".flac"
        np.save(out / f"{stem}.lat.npy", zz[0].float().cpu().numpy()); (out / f"{stem}.txt").write_text(s["prompt"], encoding="utf-8")
    json.dump(dict(args=vars(args), ckpt_step=step, songs=[{**{k: s[k] for k in keep if k in s}, "lang": s["meta"].get("lang"),
               "title": s["meta"].get("title"), "artists": s["meta"].get("artists"),
               "lines": [dict(t0=t, t1=t1, text=x) for (t, x), t1 in zip(s["lines"], s["t1"])]} for s in songs]),
              open(out / f"gen{tag}.json", "w"), indent=1, ensure_ascii=False)
    print(f"latents saved ({time.time() - t0:.0f}s), decoding", flush=True)
    decode_latents(out, [s["file"][:-5] for s in songs])
    print(f"done {len(songs)} songs in {time.time() - t0:.0f}s -> {out}", flush=True)


def decode_latents(out, stems):
    from vae.msvae import MSVAE
    V = MSVAE("cuda", amp=True)
    for stem in stems:
        zz = torch.from_numpy(np.load(out / f"{stem}.lat.npy"))[None].cuda()
        y = V.decode(zz)[0].float().cpu().numpy().T
        sf.write(out / f"{stem}.flac", np.clip(y, -1, 1), V.out_sr, subtype="PCM_16")


def recon(songs, out, tag, args):
    from vae.train_liubai_h import load_shard, song
    t0 = time.time(); zs = []
    for s in songs:
        lat = song(load_shard(s["shard"] + ".npz"), s["j"])[0][:s["NB"] * BLK]
        zs.append(torch.from_numpy(lat.astype(np.float32))[None].cuda())
    write_songs(songs, zs, out, tag, args, "recon", t0)


if __name__ == "__main__":
    main()

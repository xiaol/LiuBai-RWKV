#!/usr/bin/env python3
"""Whole-song generation with a LiuBai-H song checkpoint (vae/train_liubai_song.py): text prompt (metadata + lyrics) ->
MSVAE latents block by block (0.32 s) -> 48 kHz stereo. No audio prompt.

inputs : either one song from flags (--lyrics FILE: .lrc "[mm:ss.xx] text" lines or plain text, one sung line per line;
         --title --artist --album --lang ISO-639-3 --live --style "dream pop, female vocals, slow"; --dur seconds, default last timestamp + 20 s or 30 s + 3 s/line; with lyrics the generated
         length is --auto-dur by default: cursor end + 40 s; the audio is cut where the model fades the song out itself
         (--end-db / --end-hold), else a --fade 4 s fade-out)
         or --dev N: the first N held-out dev songs of the precomputed shards (their metadata + timed lyrics, length capped
         at --max-sec), for listening tests. --no-ts drops the timestamps (prompt without times, free cursor timing).
lyrics : romanised letters (vae.data) per line, lines joined by a space = the training cursor string (checkpoints trained with
         --marks: vae/lyric_marks.song_ids, punctuation / bracket marks and BREAK between lines). With timestamps the
         cursor jumps to a line's first letter when its start time is reached and cannot enter the next line early
         (--ts-no-jump: no jump, nothing skipped; a stamp is only a "not before" and lines may start late).
sampler: incremental (LiuBaiH.cache_init / step_hidden / step_velocity), Euler or midpoint (--solver, --steps) on the conditional flow velocity
         (default: Euler, 24 steps, CFG 1.5); --cfg off uses only the conditional velocity.
         Cursor advance sampled from the advance head.
         or --test FILE: a fixed song list (data/evaluation.json: id, shard, j), split over GPUs with --part i --parts n
         (one process per GPU, songs i, i+n, ...); --recon decodes those songs' true MSVAE latents instead (score ceiling).
out    : <out>/<k>_<slug>.flac (48 kHz stereo) + .txt (the prompt) + gen[.part<i>].json (settings, timed lines, advance totals)
seeds  : --seeds "0,1,2" / "0-7" / "8" (= 0..7) generates several seeds of the same prompt in ONE batch (one row per seed;
         the flow step is weight-bound, so 8 seeds cost ~one seed's time). Each row draws its noise and cursor advance
         from its own generator, so seed N in the batch uses the same noise as a single --seed N run (matmul rounding may
         still move the sampled cursor: bf16 batch-size drift). A ranking is printed at the end; gen json records "seed".
speed  : step_velocity runs as a CUDA-graph replay from block 1 on (vae/graph_step.py; --no-graph = eager, ~2x slower)
usage  : venvs/yue2/bin/python tools/gen_song.py --ckpt out/liubai_song/s1/M_ema_s10000.pt --out out/gen/s1_10k --lyrics song.lrc
"""
import argparse, json, re, sys, time
import random
import secrets
from pathlib import Path
import numpy as np, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from vae.gated_rwkv7 import LiuBaiH  # noqa: E402
from vae.data import romanise, encode_text  # noqa: E402
from vae.cursor_lm import windows, NULL  # noqa: E402
from vae.align_words import SPACE  # noqa: E402
from vae import lyric_marks as LM  # noqa: E402
from vae.cursor_lm import N_MARK, N_CTC  # noqa: E402
from vae import song_prompt as SP  # noqa: E402
from vae.cfg_null import load_reference, inject_reference, load_earlier_reference, NullFade, SongFade, RepeatingNullFade  # noqa: E402
from vae.graph_step import GraphedVelocity  # noqa: E402

RATE, BLK = 25.0, 8
SNAPSHOT_START = 60.
LRC = re.compile(r"\[(\d+):(\d+)(?:[.:](\d+))?\]")


LRC_ID = re.compile(r"^\[(ti|ar|al|au|by|re|ve|length|offset|la|lang)\s*:.*\]$", re.I)


def sample_flow_block(x, times, solver, model, graph, window, advance, cache, previous, two, guide, null_mix=None, main_mix=None):
    """Integrate one latent block with its lyric and recurrent conditioning fixed."""
    rows = x.shape[0]
    guided = guide is not None
    if null_mix is not None and not guided:
        raise ValueError("A null transition requires CFG")
    batch = rows * (1 + int(guided) + int(null_mix is not None) + int(main_mix is not None))

    def velocity(state, time):
        inputs = two(state)
        t = time.expand(batch)
        if graph is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = model.step_velocity(inputs, t, window, advance, cache, previous).float()
        else:
            v = graph(inputs, t)
        if null_mix is not None:
            # Live main, live null, optional incoming main, incoming null.
            main = v[:rows] if main_mix is None else torch.lerp(v[:rows], v[2*rows:3*rows], main_mix)
            null = torch.lerp(v[rows:2*rows], v[-rows:], null_mix)
            return null + guide * (main - null)
        if guided:
            return v[rows:] + guide * (v[:rows] - v[rows:])
        if main_mix is not None:
            return torch.lerp(v[:rows], v[rows:], main_mix)
        return v

    for j in range(len(times) - 1):
        t = times[j]
        dt = times[j + 1] - t
        v = velocity(x, t)
        if solver == "midpoint":
            half = dt * 0.5
            v = velocity(x + half * v, t + half)
        x = x + dt * v
    return x


def snapshot_fade(model, device, songs, ckpt, reference, blocks, pairs=False, repeat=True, fade_seconds=50., period=50.,
                  main_seconds=None, main_pairs=False):
    """Blend toward an earlier state, either periodically or once per song."""
    if blocks is None and (main_seconds is None or not repeat):
        raise ValueError("Main-only fades require a repeating main snapshot")
    if blocks is not None and not reference:
        raise ValueError("Snapshot fade needs a matching opening snapshot")
    target = load_earlier_reference(ckpt, reference, blocks) if blocks is not None else None
    schedule = SongFade(songs, start=SNAPSHOT_START, block_seconds=BLK / RATE, pairs=pairs)
    if repeat:
        fade = RepeatingNullFade(model, device, target, schedule, fade_seconds=fade_seconds, period=period,
                                 main_seconds=main_seconds, main_pairs=main_pairs)
        info = dict(start=schedule.start, repeat_seconds=fade.period, fade_seconds=fade.fade_seconds,
                    target=target["info"] if target else None)
        if fade.main_block is not None:
            info.update(main_snapshot_block=fade.main_block, main_pairs=main_pairs)
        return fade, info
    fade = NullFade(model, device, [None]*len(songs), schedule.start, None,
                    pairs=pairs, target=target, schedule=schedule)
    return fade, dict(start=schedule.start, target=target["info"])


def sample_fade_block(x, ts, solver, model, graph, cache, prev, window, advance,
                      nullw, nulla, guide, fade, mix, use_graph):
    """Batch live and incoming predictions in one flow call."""
    rows = len(x)
    flow_cache = fade.join(cache, graph.cache if graph is not None else None)
    with_main = fade.main_block is not None
    window = torch.cat([window, window if with_main else nullw])
    advance = torch.cat([advance, advance if with_main else nulla])
    copies = fade.flow_copies
    expand = lambda value: torch.cat([value] * copies)
    prev = torch.cat([prev, prev if with_main else prev[:rows]])
    if use_graph:
        if graph is None:
            graph = GraphedVelocity(model, flow_cache, expand(x), ts[0].expand(copies * rows).contiguous(),
                                    window, advance, prev, own_cache=True)
        else:
            graph.load(flow_cache, window, advance, prev)
    result = sample_flow_block(x, ts, solver, model, graph if use_graph else None, window, advance,
                               flow_cache, prev, expand, guide, None if fade.main_only else mix,
                               mix * fade.main_mask if with_main else None)
    return result, graph


def read_lyrics(path, with_marks=False):
    """-> [(t0 or None, text)]. LRC: [mm:ss.xx] / [mm:ss:xx] / [mm:ss]; a line with several stamps ([00:10.00][01:20.00] chorus)
    is repeated at each; timed lines are sorted by time. LRC ID tags ([ti:...], [ar:...]) are skipped.
    with_marks: also -> marks [(t0, "[Verse 1]")], the bracket-only lines (section / performance directives), each at the
    time of the next sung line (untimed lyrics: at the next line's index, which keeps the order
    in the prompt; trailing marks after the last line); and -> stanza, one bool per line: a blank line in the file precedes it
    (user 2026-12-10: a blank line is a stanza break, STANZA mark; a line that is only spaces counts too)."""
    out, marks, pend, stanza, blank = [], [], [], [], False
    for l in open(path, encoding="utf-8"):
        if not l.strip(): blank = True; continue                          # blank / spaces-only line: a stanza break
        l = l.strip(); tl = []
        while (m := LRC.match(l)):
            tl.append(int(m.group(1)) * 60 + int(m.group(2)) + (float("0." + m.group(3)) if m.group(3) else 0.0)); l = l[m.end():].strip()
        if not tl and l.startswith("["):
            if l.endswith("]") and not LRC_ID.match(l): pend.append(" ".join(l.split()))
            continue
        if not l: continue
        ts_ = tl or [None]
        for t in ts_:
            marks += [(t if t is not None else float(len(out)), x) for x in pend]
            out.append((t, l)); stanza.append(blank); blank = False
        pend = []
    if pend:
        tl = [t for t, _ in out if t is not None]
        marks += [((max(tl) + 1.0) if tl else float(len(out)), x) for x in pend]
    if out and all(t is not None for t, _ in out):
        order = sorted(range(len(out)), key=lambda i: out[i][0]); out = [out[i] for i in order]; stanza = [stanza[i] for i in order]
    return (out, marks, stanza) if with_marks else out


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
    from vae import lyric_marks as LM
    dur = min(m["dur"], max_sec); L = [l for l in m["lines"] if l["t0"] < dur - 2]
    return dict(meta=m, lines=[(l["t0"], l["text"]) for l in L],          # cleaned text: letters() builds the cursor from it
                plines=[(l["t0"], l.get("prompt") or l["text"]) for l in L],
                marks=[(t, x) for t, x in (m.get("marks") or []) if t < dur],
                stanza=LM.stanza_flags([l["t0"] for l in L], [l.get("t1") for l in L]),   # as training: silence >= 6 s
                t1=[min(l.get("t1") or l["t0"] + 5, dur) for l in L], dur=dur, name=m["id"])


def test_songs(path, max_sec):
    out = []
    for e in json.load(open(path, encoding="utf-8")):
        with open(e["shard"] + ".meta.jsonl", encoding="utf-8") as f:
            m = json.loads(next(l for k, l in enumerate(f) if k == e["j"]))
        assert m["id"] == e["id"], (e, m["id"]); s = song_entry(m, max_sec); s.update(shard=e["shard"], j=e["j"]); out.append(s)
    return out


WSB_MANIFEST = "/models/rwkv-music/data/wsb/WildSongBench/benchmark/reproduction_manifest.jsonl"
WSB_TARGETS = "/models/rwkv-music/evalers/wsb_metrics/data/evaluation_targets.jsonl"
WSB_LANG = {"zh": "cmn", "en": "eng"}
WSB_TAGS = {"mandarin": "cmn", "cantonese": "yue", "english": "eng", "japanese": "jpn", "korean": "kor"}


def wsb_lang(style):
    """'搞怪,Male Vocals,Mandarin' -> 'cmn' (only when evaluation_targets is not available)"""
    for t in str(style).replace(",", " ").split():
        if t.lower() in WSB_TAGS: return WSB_TAGS[t.lower()]
    return ""


def wsb_songs(path, idx, sec_per_line, max_sec, style_field=False, targets=WSB_TARGETS):
    """WildSongBench prompts (benchmark/reproduction_manifest.jsonl: style) -> untimed songs. The sung lines are the frozen
    WSB `reference_lyrics` (wsb_metrics/data/evaluation_targets.jsonl = exactly what PER is scored against: section tags,
    emoji and stage directions removed, bracketed backing vocals kept as text); YuE2 itself gets the raw lyrics with tags,
    our cursor model has no use for tags. The style text goes in the chat request or the optional style field. Language comes from the WSB target (or the style tag when the targets bundle is
    absent: the manifest's own `lyrics` are used then), length = sec_per_line per line + 20 s, capped at max_sec."""
    T = ({r["prompt_index"]: r for r in map(json.loads, open(targets, encoding="utf-8"))} if targets and Path(targets).is_file() else {})
    if not T: print(f"wsb: {targets} not found -> lyrics/language from the manifest", flush=True)
    out = []
    for r in map(json.loads, open(path, encoding="utf-8")):
        i = r["prompt_index"]
        if idx and i not in idx: continue
        t = T.get(i) or {}
        rows = (t.get("reference_lyrics") or r["lyrics"]).splitlines()          # blank lines kept: stanza breaks (STANZA)
        lines, stanza, blank = [], [], False
        for x in rows:
            if not x.strip(): blank = True; continue
            lines.append((None, x.strip())); stanza.append(blank); blank = False
        dur = min(max_sec, 20.0 + sec_per_line * len(lines))
        style = " ".join(r["style"].split())
        meta = dict(lang=WSB_LANG.get(t.get("lang"), WSB_LANG.get(t.get("lang", ""), "")) or wsb_lang(style),
                    style=style if style_field else "")
        out.append(dict(meta=meta, lines=lines, stanza=stanza, t1=[None] * len(lines), dur=dur, name=f"wsb{i:03d}", wsb=i,
                        request=None if style_field else style))
    return out


def prompt_ids(prompt, max_tok):
    """as in training (train_liubai_song.prompt_ids): a prompt over max_tok tokens is cut, keeping the turn end"""
    ids = SP.encode(prompt)
    if len(ids) > max_tok: tail = SP.encode("\n\n" + SP.THINK); ids = ids[:max_tok - len(tail)] + tail
    return ids


def parse_seeds(txt):
    """'0,1,2' / '0-7' -> that list; a bare 'N' -> 0..N-1 (a single seed is --seed); '' -> None"""
    txt = (txt or "").replace(" ", "")
    if not txt: return None
    if txt.isdigit(): return list(range(int(txt))) or None
    out = []
    for part in txt.split(","):
        if not part: continue
        if "-" in part:
            a, b = part.split("-", 1); out += list(range(int(a), int(b) + 1))
        elif part.isdigit(): out.append(int(part))
        else: raise SystemExit(f"--seeds: bad entry {part!r}")
    return out or None


class SnapshotReseeder:
    """Change each enabled take's sampling stream once per actual snapshot refresh."""
    def __init__(self, songs, generators, master, pairs=False):
        self.streams = []
        for r, (song, gen) in enumerate(zip(songs, generators, strict=True)):
            if pairs and r % 2 == 0:
                continue
            # Use an independent RNG so generating the schedule consumes no audio draws.
            rng = random.Random(f"{master}:{gen.initial_seed()}")
            song["snapshot_seeds"] = []
            self.streams.append((song, gen, rng, {gen.initial_seed()}))

    def update(self, block):
        for song, gen, rng, used in self.streams:
            log = song["snapshot_seeds"]
            if len(log) == song.get("main_fade_cycles", song.get("null_fade_cycles")):
                continue
            seed = rng.getrandbits(32)
            while seed in used:
                seed = rng.getrandbits(32)
            used.add(seed)
            gen.manual_seed(seed)
            log.append(dict(block=block, seconds=block * BLK / RATE, seed=seed))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--lyrics", default=""); ap.add_argument("--title", default=""); ap.add_argument("--artist", default="")
    ap.add_argument("--album", default=""); ap.add_argument("--lang", default=""); ap.add_argument("--live", action="store_true"); ap.add_argument("--instrumental", action="store_true", help="no vocals (prompt instrumental: true, no lyrics)")
    ap.add_argument("--style", default="", help="style caption, for example: 'dream pop, female vocals, slow, warm'")
    ap.add_argument("--section-marks", action=argparse.BooleanOptionalAction, default=True, help="keep the lyric file's bracket-only "
                    "lines ([Verse 1], [Chorus], [male tenor vocals]) as prompt marks (not sung: no cursor "
                    "letters); inline [ad-lib] stays in the prompt, out of the cursor. Default on; --no-section-marks drops bracket lines")
    ap.add_argument("--dur", type=float, default=0.0)
    ap.add_argument("--no-dur", action="store_true", help="leave dur: out of the prompt (training drops it with p_field 0.3): the model "
                    "paces the lyrics without a length target; --dur then only sets how many seconds are generated")
    ap.add_argument("--request", default="Make a song.", help="user request text, any language / wording (chat template User turn)")
    ap.add_argument("--dev", type=int, default=0); ap.add_argument("--data", default="data/latents/primary")
    ap.add_argument("--max-sec", type=float, default=300.0); ap.add_argument("--no-ts", action="store_true")
    ap.add_argument("--auto-dur", type=float, default=None, metavar="OUTRO", help="the length follows the cursor, not "
                    "--dur: generate until the cursor has started the last lyric letter, then OUTRO more seconds (cap --max-sec). "
                    "--dur still goes into the prompt unless --no-dur; the same seed gives the same song up to the stop. "
                    "Default: 40 for a song from flags (--lyrics), 0 = off for --dev / --test / --wsb / --recon")
    ap.add_argument("--fade", type=float, default=4.0, help="s of cosine fade-out on the decoded audio of songs whose length "
                    "--auto-dur set (its stop or the --max-sec cap); 0 = hard cut. Also applied by --decode-latents (from gen*.json)")
    ap.add_argument("--end-db", type=float, default=-45.0, help="auto-dur songs: after the cursor's last letter, cut the decoded "
                    "audio where it stays below this dBFS for --end-hold s (the model ended the song itself: it has no stop token, "
                    "so the OUTRO would otherwise be dead air), with a short fade; no such stretch -> full OUTRO + --fade. 0 = off")
    ap.add_argument("--end-hold", type=float, default=2.0)
    ap.add_argument("--no-prompt-ts", action="store_true", help="drop timestamps from the prompt text only; the cursor still follows them")
    ap.add_argument("--cfg", type=str, default="1.5", help="classifier-free guidance scale (default 1.5: WSB prompt 0 grid "
                    "2026-12-08, gen/wsb_zh0_grid: no stall-then-rush rows at cfg 1.5 / 3 vs 3 of 8 without CFG). Any value, 1 "
                    "included, runs cond + null rows; --cfg off = the conditional velocity only (no null-prompt rows, the default "
                    "before 2026-12-08). With --seeds a comma list sets one scale per row: --seeds 0,0 --cfg 1,3 holds the seed")
    ap.add_argument("--cfg-null", choices=("auto", "request"),
                    help="auto loads a matching <checkpoint>.null.pt when present, request uses the training null prompt")
    ap.add_argument("--null-fade", type=float, nargs=2, metavar=("START", "END"),
                    help="Experimental. Crossfade from snapshot to request-only CFG over these seconds, keeping the same audio history.")
    ap.add_argument("--snapshot-fade", type=int, choices=(16, 48), nargs="?", const=16,
                    help="From 60 s, periodically fade toward the same earlier snapshot (default S16).")
    ap.add_argument("--snapshot-period", type=float, metavar="SECONDS",
                    help="Interval from one snapshot fade start to the next (default 50 seconds).")
    ap.add_argument("--main-snapshot", type=float, metavar="SECONDS",
                    help="Fade the main branch toward its own state saved at this time. With --cfg off omit --snapshot-fade.")
    ap.add_argument("--main-fade-pairs", action="store_true",
                    help="With repeated seeds, fade the null in both takes and the main only in the second.")
    ap.add_argument("--snapshot-reseed", nargs="?", type=int, const=secrets.randbits(32), metavar="MASTER",
                    help="Switch sampling seeds at each snapshot fade start. Supply a master seed to replay the schedule.")
    ap.add_argument("--snapshot-reseed-pairs", action="store_true",
                    help="With repeated seeds and --snapshot-reseed, reseed only the second take of each pair.")
    ap.add_argument("--snapshot-fade-seconds", type=float,
                    help="Blend duration in seconds (defaults to the full repeat interval).")
    ap.add_argument("--snapshot-once", action="store_true",
                    help="With --snapshot-fade, use the original single transition to the end.")
    ap.add_argument("--null-fade-pairs", action="store_true",
                    help="With either fade and repeated seed pairs, keep the first of each pair on the original snapshot.")
    ap.add_argument("--solver", choices=("euler", "midpoint"), default="euler")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--adv-temp", type=str, default="0.4", help="temperature of the cursor advance sample (default 0.4: WSB "
                    "prompt 0 grid 2026-12-08, 8 seeds x 0.1..1.6 at cfg 1.5 / 3: 0.1-1.0 stay clean, 1.3+ rush lines; lower T = "
                    "slower cursor). Without CFG (--cfg off) use 1: low T stalls there (0.1: 8 of 8 seeds held a line ~50 s); "
                    "1 = the raw head distribution. With --seeds a comma list "
                    "sets one temperature per row, like --cfg: --seeds 0,0 --adv-temp 0.7,1 holds the seed and varies the pace"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="", help="generate several seeds of this song as rows of ONE batch ('0,1,2', '0-7', or a count "
                    "N = 0..N-1): the flow step is weight-bound, so this is ~free per extra seed. A ranking (finished, skipped, "
                    "longest line, rate spread) is printed at the end; the picks should be re-run alone if a bit-exact song is needed")
    ap.add_argument("--lead", type=float, default=0.16, help="s before a line's timestamp at which the cursor may enter it")
    ap.add_argument("--ts-no-jump", action="store_true", help="timed: never jump the cursor to a line at its stamp (no letters "
                    "skipped); stamps only stop a line from starting early, so a lagging model starts later lines late")
    ap.add_argument("--test", default="", help="fixed song list json (id, shard, j), e.g. data/evaluation.json")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--recon", action="store_true", help="with --test/--dev: decode the songs' true latents (no LM)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--devices", default="", help="split the model's layers over these GPUs, e.g. 0,1,2,3 (to run next to a "
                    "training job; implies --no-graph). Default: everything on one GPU")
    ap.add_argument("--wsb", default="", help="WildSongBench prompts: 'all' or comma list of prompt indices (0-191); songs carry "
                    "`wsb` for tools/wsb/score.py. Seed per WSB candidate: use --seed 831001 / 831019 for candidates 0 / 1")
    ap.add_argument("--wsb-manifest", default=WSB_MANIFEST); ap.add_argument("--wsb-sec-per-line", type=float, default=4.0)
    ap.add_argument("--wsb-targets", default=WSB_TARGETS, help="the bundle's evaluation_targets.jsonl (reference lyrics + lang); "
                    "when the file is absent the manifest's own `lyrics` and the style tag are used")
    ap.add_argument("--wsb-style-field", action="store_true", help="put the WSB style text in the prompt's style: field "
                    "instead of the chat request")
    ap.add_argument("--log-state", action="store_true", help="save <stem>.state.npy: per block x layer max|S| and 99.9th pct |S| of the WKV state")
    ap.add_argument("--sane-tau", type=float, default=0.0, help="SANE (arXiv 2608.22354), inference only: S <- tau*tanh(S/tau) on every layer "
                    "after each block's flow steps (the F rows read the uncompressed state, the next block the compressed one)")
    ap.add_argument("--sane-calib", default="", help="per-layer tau from an earlier --log-state run: margin x the max|S| it saw in its first "
                    "--sane-calib-sec seconds (the training range), so SANE only compresses growth beyond what the model saw in training")
    ap.add_argument("--sane-calib-sec", type=float, default=300.0); ap.add_argument("--sane-margin", type=float, default=1.0)
    ap.add_argument("--decode-latents", action="store_true", help="only decode the <out>/*.lat.npy of an earlier run to .flac")
    args = ap.parse_args(); dev = "cuda"
    if str(args.cfg).strip().lower() in ("off", "none", ""): args.cfg = None
    if args.null_fade and (not args.cfg or args.cfg_null == "request" or args.devices or
                           not 0 <= args.null_fade[0] < args.null_fade[1] < float("inf")):
        ap.error("--null-fade needs CFG, an automatic snapshot on one GPU and 0 <= START < END")
    period = args.snapshot_period if args.snapshot_period is not None else 50.
    blend = args.snapshot_fade_seconds if args.snapshot_fade_seconds is not None else period
    main_only = args.cfg is None and args.main_snapshot is not None
    repeated = (args.snapshot_fade or main_only) and not args.snapshot_once
    if main_only and (args.devices or args.main_fade_pairs):
        ap.error("Main-only snapshot fades require one GPU and no --main-fade-pairs")
    if args.snapshot_period is not None or args.snapshot_fade_seconds is not None:
        if not repeated or not BLK / RATE <= blend <= period < float("inf"):
            ap.error("Use a repeated snapshot fade with 0.32 <= fade seconds <= period")
    if args.snapshot_once and not args.snapshot_fade:
        ap.error("--snapshot-once needs --snapshot-fade")
    last_capture = (int(np.ceil(SNAPSHOT_START * RATE / BLK)) - 1) * BLK / RATE
    if args.main_snapshot is not None and (not repeated or
                                          not BLK / RATE <= args.main_snapshot <= last_capture):
        ap.error(f"--main-snapshot requires --cfg off or repeated --snapshot-fade and a capture time from {BLK/RATE:g} to {last_capture:g} s")
    if args.main_fade_pairs and (args.main_snapshot is None or args.null_fade_pairs):
        ap.error("--main-fade-pairs needs --main-snapshot and cannot be combined with --null-fade-pairs")
    if args.snapshot_reseed is not None and not repeated:
        ap.error("--snapshot-reseed requires a repeated snapshot fade")
    if args.snapshot_reseed_pairs and (args.snapshot_reseed is None or args.null_fade_pairs or args.main_fade_pairs):
        ap.error("--snapshot-reseed-pairs needs --snapshot-reseed and no other fade pair option")
    if args.snapshot_fade and (args.null_fade or not args.cfg or args.cfg_null == "request" or args.devices):
        ap.error("--snapshot-fade needs CFG and a snapshot on one GPU, without --null-fade")
    if args.null_fade_pairs and not (args.null_fade or args.snapshot_fade):
        ap.error("--null-fade-pairs needs --null-fade or --snapshot-fade")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    if args.decode_latents:                                                 # fade the songs an --auto-dur run stopped
        stems = sorted(p.name[:-len(".lat.npy")] for p in out.glob("*.lat.npy"))
        ends = {r["file"][:-5]: dict(fade=args.fade, auto=r["auto"], db=args.end_db, hold=args.end_hold)
                for g in out.glob("gen*.json") for r in json.load(open(g))["songs"] if "auto" in r}
        cut = decode_latents(out, stems, ends)
        for g in out.glob("gen*.json"): record_ends(g, cut)
        return
    if args.auto_dur is None: args.auto_dur = 0.0 if (args.wsb or args.test or args.dev or args.recon) else 40.0

    if args.wsb:
        idx = set() if args.wsb == "all" else {int(x) for x in args.wsb.split(",")}
        songs = wsb_songs(args.wsb_manifest, idx, args.wsb_sec_per_line, args.max_sec, args.wsb_style_field, args.wsb_targets)
    elif args.test: songs = test_songs(args.test, args.max_sec)
    elif args.dev: songs = dev_songs(args.data, args.dev, args.max_sec)
    else:
        lines, lmarks, lstanza = read_lyrics(args.lyrics, with_marks=True) if args.lyrics and not args.instrumental else ([], [], [])
        if not args.section_marks: lmarks = []
        plines = None
        if args.section_marks:
            plines = lines; lines = [(t, " ".join(re.sub(r"\[[^\]]*\]", " ", x).split()) or x) for t, x in lines]
        tl = [t for t, _ in lines if t is not None]
        dur = args.dur or ((max(tl) + 20) if tl else 30 + 3 * len(lines))
        meta = dict(title=args.title, artists=args.artist, album=args.album, lang=args.lang, style=args.style,
                    is_live=True if args.live else None,
                    instrumental=args.instrumental)
        songs = [dict(meta=meta, lines=lines, plines=plines, marks=lmarks, t1=[None] * len(lines), dur=dur, stanza=lstanza,
                      name=re.sub(r"\W+", "_", args.title or "song").strip("_")[:40] or "song")]
    seeds = parse_seeds(args.seeds)
    paired = args.null_fade_pairs or args.main_fade_pairs or args.snapshot_reseed_pairs
    if paired and (not seeds or seeds[::2] != seeds[1::2] or args.parts != 1):
        ap.error("Fade pairs need consecutive equal seed pairs in one batch")
    cfgs = [float(x) for x in str(args.cfg).replace(" ", "").split(",")] if args.cfg is not None else []
    temps = [float(x) for x in str(args.adv_temp).replace(" ", "").split(",")]
    if paired and any(len(v) > 1 and v[::2] != v[1::2] for v in (cfgs, temps)):
        ap.error("Fade pairs need equal CFG and advance temperature within each pair")
    if len(temps) > 1 and not seeds: ap.error("--adv-temp: a list needs --seeds (one temperature per row)")
    if seeds:
        if len(songs) != 1:
            ap.error(f"--seeds needs exactly one song, got {len(songs)} (give one --wsb index / one --test entry)")
        if len(cfgs) > 1 and len(cfgs) != len(seeds):
            ap.error(f"--cfg has {len(cfgs)} scales for {len(seeds)} seeds")
        if len(temps) > 1 and len(temps) != len(seeds):
            ap.error(f"--adv-temp has {len(temps)} temperatures for {len(seeds)} seeds")
        tagc = (lambda i: f"_g{cfgs[i]:g}".replace(".", "p")) if len(cfgs) > 1 else (lambda i: "")
        tagt = (lambda i: f"_t{temps[i]:g}".replace(".", "p")) if len(temps) > 1 else (lambda i: "")
        songs = [dict(songs[0], seed=sd, name=f"{songs[0]['name']}_s{sd}{tagc(i)}{tagt(i)}",
                      **({"cfg": cfgs[i]} if len(cfgs) > 1 else {}), temp=temps[i] if len(temps) > 1 else temps[0])
                 for i, sd in enumerate(seeds)]
        print(f"batch seeds: {seeds}" + (f" cfg {cfgs}" if cfgs else "") + (f" adv-temp {temps}" if len(temps) > 1 else ""), flush=True)
    for k, s in enumerate(songs): s["k"] = k
    songs = songs[args.part::args.parts]; tag = f".part{args.part}" if args.parts > 1 else ""
    for s in songs:
        timed = not args.no_ts and all(t is not None for t, _ in s["lines"]) and bool(s["lines"])
        s["timed"] = timed
        s["prompt"] = SP.build(s["meta"], [(t if t is not None else float(i), x) for i, (t, x) in enumerate(s.get("plines") or s["lines"])], 0.0 if args.no_dur else s["dur"], None,
                               p_ts=0.0 if timed and not args.no_prompt_ts else 1.0, req=s.get("request") or args.request, marks=s.get("marks") or ())
        s["NB"] = int(s["dur"] * RATE) // BLK
        if args.auto_dur > 0 and s["lines"] and not args.recon: s["NB"] = int(args.max_sec * RATE) // BLK; s["auto"] = None   # cap; set at cursor end
    print(f"{len(songs)} songs, longest {max(s['dur'] for s in songs):.0f} s", flush=True)
    if args.recon: return recon(songs, out, tag, args)
    if not args.ckpt: ap.error("--ckpt is required unless --recon")

    sd = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False); ta = sd["args"]
    marks = bool(ta.get("marks", 0))                                     # phrasing marks (vae/lyric_marks.py) in the cursor
    stanza = bool(ta.get("stanza", 0)) and marks                         # stanza break as STANZA (own token) instead of BREAK
    for s in songs: s["ids"], s["lstart"] = LM.song_ids([x for _, x in s["lines"]], stanza=s.get("stanza") if stanza else None) if marks else letters(s["lines"])
    with torch.device("meta"):                                           # no fp32 host copy / random init of 5.1B params
        M = LiuBaiH(**(ta.get("tiny_cfg") or dict(lora=ta.get("lora", 0))), blk=ta.get("blk", 8), n_mark=N_MARK if marks else 0,
                    n_stanza=stanza)
    M.load_state_dict(sd["M"], assign=True); M = M.to(torch.bfloat16).eval()
    if args.devices: M.place([f"cuda:{d}" for d in args.devices.split(",")]); args.no_graph = True; dev = f"cuda:{args.devices.split(',')[0]}"
    else: M = M.to(dev)
    lat_m, lat_s = sd["lat_m"].to(dev), sd["lat_s"].to(dev); step = sd.get("step"); del sd
    vocab = M.emb.num_embeddings
    R = len(songs); NB = max(s["NB"] for s in songs); D = M.D; W = M.wb + M.wf
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    gens = [torch.Generator(device=dev).manual_seed(int(s["seed"])) for s in songs] if seeds else None
    reseeder = None
    if args.snapshot_reseed is not None:
        if gens is None:
            gens = [torch.Generator(device=dev).manual_seed(args.seed + s["k"]) for s in songs]
            for s, g in zip(songs, gens):
                s["seed"] = g.initial_seed()
        reseeder = SnapshotReseeder(songs, gens, args.snapshot_reseed, args.snapshot_reseed_pairs)
        print(f"Snapshot reseed master: {args.snapshot_reseed}", flush=True)
    ts = torch.linspace(0, 1, args.steps + 1, device=dev)
    usecfg = args.cfg is not None                                        # None: conditional velocity only, no null rows
    reference = load_reference(args.ckpt, step, args.cfg_null) if usecfg else None
    if args.null_fade and not reference:
        ap.error("--null-fade needs a matching checkpoint.null.pt")
    args.cfg_null = ("snapshot" if reference else "request") if usecfg else "off"
    if reference:
        args.cfg_null_info = reference["info"]
        print("CFG null reference", args.cfg_null_info, flush=True)
    gvec = cfgs
    if len(gvec) > 1 and len(gvec) != R: ap.error(f"--cfg has {len(gvec)} scales for {R} rows (it must match --seeds)")
    guide = torch.tensor(gvec, device=dev)[:, None] if len(gvec) > 1 else (gvec[0] if gvec else 0.0)
    two = (lambda x: torch.cat([x, x])) if usecfg else (lambda x: x); RR = 2 * R if usecfg else R
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pids = [torch.tensor([prompt_ids(s["prompt"], ta.get("max_tok", 1536))], device=dev) % vocab for s in songs]
        key = lambda p: p.cpu().numpy().tobytes()                        # one prompt pass per distinct prompt (batch seeds share it)
        first, count = {}, {}
        for p in pids: first.setdefault(key(p), p); count[key(p)] = count.get(key(p), 0) + 1
        base = {}
        for k, p in first.items():
            c = M.cache_init(1, dev, p); n = count[k]
            base[k] = c if n == 1 else [{kk: v.expand(n, *v.shape[1:]).contiguous() for kk, v in cl.items()} for cl in c]
        seen, caches = {}, []
        for p in pids:                                                   # each song takes its own row of the shared prompt pass
            k = key(p); i = seen.get(k, 0); seen[k] = i + 1
            caches.append(base[k] if count[k] == 1 else [{kk: v[i:i + 1] for kk, v in cl.items()} for cl in base[k]])
        reqs = [s.get("request") or args.request for s in songs]
        fade = None
        if args.snapshot_fade or main_only:
            fade, args.snapshot_fade_info = snapshot_fade(M, dev, songs, args.ckpt, reference,
                                                         args.snapshot_fade, args.null_fade_pairs, repeat=not args.snapshot_once,
                                                         fade_seconds=blend, period=period,
                                                         main_seconds=args.main_snapshot, main_pairs=args.main_fade_pairs)
        elif args.null_fade:
            request_ids = [SP.encode(SP.null_prompt(q)) for q in reqs]
            fade = NullFade(M, dev, request_ids, *args.null_fade, pairs=args.null_fade_pairs)
        if reference:
            # Empty rows until the first audio step. The snapshot already includes BOS.
            reqs = [None] * R
            nulls = {None: M.cache_init(1, dev)}
        else:
            nulls = {q: M.cache_init(1, dev, torch.tensor([SP.encode(SP.null_prompt(q))], device=dev) % vocab) for q in dict.fromkeys(reqs)} if usecfg else {}
        nullc = [nulls[q] for q in reqs] if usecfg else []
        cache = [{k: torch.cat([c[l][k] for c in caches] + [n[l][k] for n in nullc]) for k in caches[0][l]} for l in range(len(caches[0]))]
    print(f"prompts cached ({time.time() - t0:.0f}s), generating {NB} blocks x {args.steps} steps, cfg {args.cfg if usecfg else 'off'}", flush=True)
    z = torch.zeros(R, NB, D, device=dev); cs = np.zeros(R, np.int64); adv = np.zeros(R, np.int64)
    traj = np.zeros((R, NB), np.int64); jump = [[0] * len(s["lines"]) for s in songs]   # cursor per block; letters skipped by timestamp jumps
    nullw = torch.full((R, W), NULL, dtype=torch.long, device=dev); nulla = torch.full((R,), M.max_adv, dtype=torch.long, device=dev)
    G = None; L = len(cache); slog = np.zeros((NB, L, 2), np.float32) if args.log_state else None; tau = None
    if args.sane_calib:
        cal = np.load(args.sane_calib)[: int(args.sane_calib_sec * RATE) // BLK, :, 0]
        tau = [float(x) * args.sane_margin for x in cal.max(0)]
    elif args.sane_tau > 0: tau = [args.sane_tau] * L
    if tau: print("SANE tau per layer:", " ".join(f"{x:.1f}" for x in tau), flush=True)
    for i in range(NB):
        tb = i * BLK / RATE
        for r, s in enumerate(songs):                                      # timestamps: jump to a line once its time has come
            if s["timed"] and not args.ts_no_jump:                          # --ts-no-jump: stamps only hold lines back
                for k, (t, _) in enumerate(s["lines"]):
                    if s["lstart"][k] is not None and t - args.lead <= tb and cs[r] < s["lstart"][k]:
                        jump[r][k] += int(s["lstart"][k] - cs[r]); cs[r] = s["lstart"][k]
            traj[r, i] = cs[r]
        Wc = torch.from_numpy(np.stack([windows(s["ids"], cs[r:r + 1], M.wb, M.wf)[0] for r, s in enumerate(songs)])).to(dev)
        WW = torch.cat([Wc, nullw]) if usecfg else Wc; zprev = None if i == 0 else two(z[:, i - 1])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = M.step_hidden(zprev, WW, cache); lg = M.adv(h[:R]).float()
            if i == 0:
                inject_reference(cache, R, reference)
        a = (torch.cat([torch.multinomial(torch.softmax(lg[r] / songs[r].get("temp", temps[0]), -1)[None], 1, generator=g)
                        for r, g in enumerate(gens)])[:, 0].cpu().numpy() if gens is not None else
             torch.multinomial(torch.softmax(lg / temps[0], -1), 1, generator=gen)[:, 0].cpu().numpy())
        for r, s in enumerate(songs):
            lim = len(s["ids"]) - cs[r]                                     # training cursor never passes the last letter
            if s["timed"]:                                                  # do not run into a line before its time
                nxt = [s["lstart"][k] for k, (t, _) in enumerate(s["lines"]) if s["lstart"][k] is not None and t - args.lead > tb + BLK / RATE]
                if nxt: lim = min(lim, max(0, min(nxt) - (0 if marks else 1) - cs[r]))   # marks: may pass the BREAK and wait on it
            a[r] = max(0, min(int(a[r]), lim))
        A = torch.from_numpy(np.minimum(a, M.max_adv - 1)).to(dev); AA = torch.cat([A, nulla]) if usecfg else A
        graph = not args.no_graph and zprev is not None                       # block 0 has no previous block: eager
        mix = None
        if fade is not None and not fade.done:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                mix = fade.step(M, cache, tb, zprev, nullw, block=i, cursor=cs, advance=a, main_window=Wc)
            if reseeder is not None:
                reseeder.update(i)
            # Graph shapes change only at the start and end of the transition.
            if G is not None and G.R != (RR if mix is None else fade.flow_copies * R): G = None
        x = (torch.stack([torch.randn(D, device=dev, generator=g) for g in gens]) if gens is not None
             else torch.randn(R, D, device=dev, generator=gen))
        if mix is None:
            if graph:
                if G is None: G = GraphedVelocity(M, cache, two(x), ts[0].expand(RR).contiguous(), WW, AA, zprev)
                else: G.load(cache, WW, AA, zprev)
            x = sample_flow_block(x, ts, args.solver, M, G if graph else None, WW, AA,
                                  cache, zprev, two, guide if usecfg else None)
        else:
            x, G = sample_fade_block(x, ts, args.solver, M, G, cache, zprev, WW, AA,
                                     nullw, nulla, guide if usecfg else None, fade, mix, graph)
        z[:, i] = x; cs += a; adv += a
        if slog is not None:
            for l, cl in enumerate(cache):
                Sa = cl["S"][0].abs().float(); slog[i, l] = (Sa.max().item(), torch.quantile(Sa.flatten()[::7], 0.999).item())
        if tau:
            for l, cl in enumerate(cache): cl["S"] = tau[l] * torch.tanh(cl["S"] / tau[l])
        if i % 100 == 0: print(f"block {i}/{NB} {time.time() - t0:.0f}s", flush=True)
        if args.auto_dur > 0:                                               # cursor reached the end: OUTRO s more, then stop
            for r, s in enumerate(songs):
                if "auto" in s and s["auto"] is None and cs[r] >= len(s["ids"]):
                    s["auto"] = round((i + 1) * BLK / RATE, 2); s["NB"] = min(s["NB"], i + 1 + int(args.auto_dur * RATE) // BLK)
                    print(f"song {r}: cursor at the last letter at {s['auto']:.1f} s -> stop at {s['NB'] * BLK / RATE:.1f} s", flush=True)
            if i + 1 >= max(s["NB"] for s in songs): break
    for s in songs:
        if "auto" in s: s["dur"] = round(s["NB"] * BLK / RATE, 2); s["fade"] = args.fade
    del M, cache, G; del fade; torch.cuda.empty_cache()
    if slog is not None:
        for s in songs: s["slog"] = slog[:s["NB"]]
    for r, s in enumerate(songs):
        s["adv"] = int(adv[r]); s["letters"] = len(s["ids"]); s["end_pos"] = int(cs[r]); s["skipped"] = int(sum(jump[r]))
        s["sung"] = cursor_lines(s, traj[r, :s["NB"]], jump[r])
    write_songs(songs, [z[r, :s["NB"]].reshape(1, -1, 64) * lat_s + lat_m for r, s in enumerate(songs)], out, tag, args, step, t0)
    if seeds and reseeder is None: report_seeds(songs, out)
    if len(songs) > 1: print(f"peak torch GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB for {len(songs)} rows", flush=True)


def cursor_lines(s, tr, jumps):
    """per lyric line, from the cursor trajectory (position per 0.32 s block): t_in = first block at the line's first letter,
    t_out = first block past its last letter (None: never), skipped = letters jumped over to reach this line at its timestamp
    (the part of the previous line the model had not sung yet)"""
    st = [x for x in s["lstart"] if x is not None] + [len(s["ids"])]; out = []; j = 0
    sec = lambda b: round(float(b) * BLK / RATE, 2)
    for k, (t, text) in enumerate(s["lines"]):
        a = s["lstart"][k]
        if a is None: out.append(dict(text=text, t=t, t_in=None, t_out=None, skipped=jumps[k], nlet=0)); continue
        j += 1; e = st[j] - 1                                                # last position of the line (its BREAK / end)
        bi, bo = np.nonzero(tr >= a)[0], np.nonzero(tr >= e)[0]
        out.append(dict(text=text, t=t, t_in=sec(bi[0]) if len(bi) else None, t_out=sec(bo[0]) if len(bo) else None,
                        skipped=jumps[k], nlet=int(sum(1 for q in s["ids"][a:e + 1] if q < N_CTC + 2))))
    return out


def report_seeds(songs, out):
    """rank the rows of a --seeds batch by what the cursor log says: finished vs hit the cap, letters skipped by stamp jumps,
    lines the cursor never left (open), the longest single line, and how spread the s/letter rates are (erratic pacing)"""
    rows = []
    for s in songs:
        L = [x for x in s.get("sung") or [] if x.get("t_in") is not None and x.get("nlet")]
        ln = [(x["t_out"] - x["t_in"], x) for x in L if x["t_out"] is not None]
        intro = ln[0][0] if ln else None                                   # line 1 includes the intro (cursor rests on its 1st letter)
        body = ln[1:]
        rate = [d / x["nlet"] for d, x in body if x["nlet"] >= 2]
        cv = float(np.std(rate) / max(np.mean(rate), 1e-9)) if len(rate) >= 3 else None
        rush = sum(1 for d, x in body if x["nlet"] >= 6 and d / x["nlet"] < 0.04)   # < 40 ms / letter: not singable
        maxl = max((d for d, _ in body), default=None)
        prog = s["end_pos"] / max(s["letters"], 1)
        # lower = better: unfinished costs its missing share, stamp skips, rushed / stalled lines, an intro over 30 s, erratic pace
        bad = (3 * (1 - prog) + s["skipped"] / max(s["letters"], 1) + 0.1 * rush + 0.02 * max(0.0, (maxl or 0) - 10)
               + 0.02 * max(0.0, (intro or 0) - 30) + 0.3 * (cv or 0))
        rows.append(dict(seed=s.get("seed"), cfg=s.get("cfg"), temp=s.get("temp"), fin=s.get("auto") is not None, dur=s["dur"], n=s["letters"],
                         end=s["end_pos"], skip=s["skipped"], intro=intro, maxline=maxl, rush=rush, cv=cv, bad=bad))
    rows.sort(key=lambda r: r["bad"])
    f = lambda v, p: "-" if v is None else f"{v:.{p}f}"
    print("\nseed   cfg  temp  stop   dur   letters    jumped  intro  maxline  rushed  rate_cv  badness  (lower = better)")
    for r in rows: print(f"{r['seed']!s:>5}  {f(r['cfg'], 2):>4}  {f(r['temp'], 2):>4}  {'auto' if r['fin'] else 'CAP':>4}  {r['dur']:>5.1f}  "
                         f"{r['end']:>4}/{r['n']:<4}  {r['skip']:>6}  {f(r['intro'], 1):>5}  {f(r['maxline'], 1):>7}  "
                         f"{r['rush']:>6}  {f(r['cv'], 2):>7}  {r['bad']:>7.2f}", flush=True)
    if len(rows) > 1: print(f"best seed: {rows[0]['seed']}  (re-run alone with --seed {rows[0]['seed']} for a bit-exact pick)", flush=True)


def write_songs(songs, zs, out, tag, args, step, t0):
    """latents (<stem>.lat.npy, MSVAE scale) + prompt + gen json first, then decode: a decoder failure keeps the generation
    (re-decode with --decode-latents)"""
    keep = ("k", "name", "file", "dur", "auto", "timed", "letters", "adv", "end_pos", "skipped", "sung", "prompt", "wsb", "fade", "seed", "cfg", "temp",
            "null_fade_mode", "null_fade_end", "null_fade_cycles", "main_snapshot_time", "snapshot_seeds",
            "main_fade_mode", "main_fade_end", "main_fade_cycles")
    for s, zz in zip(songs, zs):
        stem = f"{s['k']:03d}_{s['name']}"; s["file"] = stem + ".flac"
        np.save(out / f"{stem}.lat.npy", zz[0].float().cpu().numpy()); (out / f"{stem}.txt").write_text(s["prompt"], encoding="utf-8")
        if s.get("slog") is not None: np.save(out / f"{stem}.state.npy", s["slog"])
        if s.get("sung"):                                                  # where the cursor actually was: an LRC of the generated song
            (out / f"{stem}.cursor.lrc").write_text("".join(f"[{int(x['t_in'] // 60):02d}:{x['t_in'] % 60:05.2f}]{x['text']}\n"
                                                        for x in s["sung"] if x["t_in"] is not None), encoding="utf-8")
    json.dump(dict(args=vars(args), ckpt_step=step, songs=[{**{k: s[k] for k in keep if k in s}, "lang": s["meta"].get("lang"),
               "title": s["meta"].get("title"), "artists": s["meta"].get("artists"),
               "lines": [dict(t0=t, t1=t1, text=x) for (t, x), t1 in zip(s["lines"], s["t1"])]} for s in songs]),
              open(out / f"gen{tag}.json", "w"), indent=1, ensure_ascii=False)
    print(f"latents saved ({time.time() - t0:.0f}s), decoding", flush=True)
    ends = {s["file"][:-5]: dict(fade=s["fade"], auto=s.get("auto"), db=args.end_db, hold=args.end_hold) for s in songs if "auto" in s}
    record_ends(out / f"gen{tag}.json", decode_latents(out, [s["file"][:-5] for s in songs], ends))
    print(f"done {len(songs)} songs in {time.time() - t0:.0f}s -> {out}", flush=True)


def fade_out(y, sec, sr):
    """half-cosine fade of the last sec seconds of y (T, ch): --auto-dur stops mid-music, this turns the cut into an ending"""
    n = min(len(y), int(sec * sr))
    if n > 0: y[-n:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))[:, None]
    return y


def model_end(y, sr, after, db, hold, win=0.4, hop=0.1):
    """first time >= after (s) where the audio's win-s RMS stays below db dBFS for hold s: the model has faded the song out
    by itself. Returns that time, or None (still playing to the end)"""
    w, h = int(win * sr), int(hop * sr); m = y.mean(1) if y.ndim > 1 else y
    if len(m) < w: return None
    c = np.concatenate([[0.0], np.cumsum(m.astype(np.float64) ** 2)])
    st = np.arange(0, len(m) - w + 1, h); lv = 10 * np.log10((c[st + w] - c[st]) / w + 1e-12)
    need = max(1, int(round(hold / hop))); run = 0
    for k in np.nonzero(st >= int(after * sr))[0]:
        run = run + 1 if lv[k] < db else 0
        if run >= need: return float(st[k - need + 1]) / sr
    return None


def decode_latents(out, stems, ends=None):
    """ends: stem -> dict(fade, auto, db, hold) for --auto-dur songs: cut at the model's own end (model_end after the cursor's
    last letter, + 0.5 s, 0.5 s fade) or else fade the last `fade` s. Returns stem -> cut time (s) for the songs that were cut"""
    from vae.msvae import MSVAE
    V = MSVAE("cuda", amp=True); cut = {}
    for stem in stems:
        zz = torch.from_numpy(np.load(out / f"{stem}.lat.npy"))[None].cuda()
        y = V.decode(zz)[0].float().cpu().numpy().T; e = (ends or {}).get(stem)
        if e:
            t = model_end(y, V.out_sr, e["auto"], e["db"], e["hold"]) if e.get("db") and e.get("auto") is not None else None
            if t is not None and t + 0.5 < len(y) / V.out_sr:
                y = fade_out(y[:int((t + 0.5) * V.out_sr)], 0.5, V.out_sr); cut[stem] = round(t + 0.5, 2)
                print(f"{stem}: model ended the song (< {e['db']:g} dBFS for {e['hold']:g} s) -> cut at {cut[stem]:.1f} s", flush=True)
            elif e.get("fade"): y = fade_out(y, e["fade"], V.out_sr)
        sf.write(out / f"{stem}.flac", np.clip(y, -1, 1), V.out_sr, subtype="PCM_16")
    return cut


def record_ends(g, cut):
    """write the decode cut times into a gen json: "end" = audio length after the cut (the latents keep the full outro)"""
    J = json.load(open(g)); hit = False
    for r in J["songs"]:
        st = r["file"][:-5]
        if r.get("auto") is not None: r["end"] = cut.get(st, r["dur"]); hit = True
    if hit: json.dump(J, open(g, "w"), indent=1, ensure_ascii=False)


def recon(songs, out, tag, args):
    from vae.train_liubai_h import load_shard, song
    t0 = time.time(); zs = []
    for s in songs:
        lat = song(load_shard(s["shard"] + ".npz"), s["j"])[0][:s["NB"] * BLK]
        zs.append(torch.from_numpy(lat.astype(np.float32))[None].cuda())
    write_songs(songs, zs, out, tag, args, "recon", t0)


if __name__ == "__main__":
    main()

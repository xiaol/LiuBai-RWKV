#!/usr/bin/env python3
"""WildSongBench-protocol scoring of our generated songs, reusing the frozen YuE2 evaluator bundle
(/models/rwkv-music/evalers/wsb_metrics, from datasets/m-a-p/WildSongBench evaluation/wsb_metrics.tar.gz, SHA256-checked;
weights fetched by tools/wsb/fetch_assets.py). The bundle's own runner (wsb_eval.py) cannot run here: it pins x86-64 uv /
ffmpeg / flash-attn / vLLM 0.14 + Python 3.12.11 and only accepts YuE2-3B artifacts. This driver imports the same scoring
code (PER tokeniser + edit distance + repeat/candidate tie-breaks, SongBench head on MuQ L6, MuQ-MuLan, AllMusicCaps) and
runs it in one local venv (scripts/setup_wsb_venv.sh), plus metrics the bundle does not ship:

  per       Qwen3-ASR-1.7B (pinned rev) transcript of the whole MP3, auto language, greedy, 4096 new tokens; frozen PER
            arithmetic (g2p_en / pypinyin phonemes, edits / reference phonemes; protocol aggregate = micro). Backend
            transformers by default: greedy decoding is deterministic, so --asr-repeats > 1 only helps with --asr-backend vllm
            (the protocol's min-of-4 then picks among vLLM's nondeterministic repeats). One repeat is slightly stricter.
  per2      second ASR (HeartTranscriptor-oss, Whisper, 30 s windows, language forced from the target) with the same PER
            arithmetic. Not a WSB metric: a reward-hacking check. If a DPO/RL policy lowers `per` but not `per2`, it is
            fitting Qwen3-ASR, not singing the lyrics.
  songbench SongBench 7 dims + Global Avg (the frozen evaluation.SongBench class, MuQ-large-msd-iter L6).
  songeval  SongEval 5 dims + avg (ASLP-lab toolkit, /models/rwkv-music/evalers/src/SongEval).
  audiobox  AudioBox Aesthetics CE / CU / PC / PQ (facebook/audiobox-aesthetics).
  mulan     MuQ-MuLan audio-text cosine vs the WSB standardized style target (needs --targets wsb).
  amcaps    AllMusicCaps cosine vs the same target (needs --targets wsb).
  (Q3O needs Qwen3-Omni-30B on an 80 GB GPU: not run here.)

Audio follows the protocol: 48 kHz FLAC -> MP3 192 kb/s (libmp3lame) -> every scorer loads the MP3 (24 kHz mono for MuQ).

inputs : --cand DIR [--cand DIR ...]  one directory per candidate (candidate index = order), each written by
         tools/gen_song.py (gen*.json + flacs). With --targets wsb the songs carry `wsb` = WSB prompt index (gen_song --wsb),
         references come from the frozen bundle targets (data/evaluation_targets.jsonl). With --targets gen (internal
         gates, e.g. data/song_test16.json) the reference lyrics are the song's own timed lines and mulan/amcaps are skipped.
select : per prompt the candidate with the lowest (per, edits, |hyp - ref phonemes|, candidate) = WSB best-of-2 when two
         --cand dirs are given; cand0 = single shot, reported too.
out    : OUT/audio/<id>.mp3, OUT/receipts/<id>/<metric>.json (cached by mp3 sha256 + metric version), OUT/per_song.jsonl,
         OUT/summary.json, OUT/summary.md (ours next to the WSB reference systems).
usage  : <wsb venv>/bin/python tools/wsb/score.py --cand out/wsb/s1_50k_c0 --cand out/wsb/s1_50k_c1 --out out/wsb/s1_50k_score
         [--metrics per,per2,songbench,songeval,audiobox,mulan,amcaps] [--device cuda:0] [--limit N]
"""
import argparse, csv, gc, glob, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path

BUNDLE = Path(os.environ.get("WSB_BUNDLE", "/models/rwkv-music/evalers/wsb_metrics"))
EVALERS = BUNDLE.parent
FFMPEG = os.environ.get("WSB_FFMPEG", str(EVALERS / "bin/ffmpeg"))
WSB_DATA = Path("/models/rwkv-music/data/wsb/WildSongBench")
HEART = "/models/rwkv-music/models/HeartTranscriptor-oss"
SONGEVAL = EVALERS / "src/SongEval"
AUDIOBOX_CKPT = EVALERS / "audiobox/checkpoint.pt"
ALL = ("per", "per2", "songbench", "songeval", "audiobox", "mulan", "amcaps")
VERSION = {"per": 1, "per2": 1, "songbench": 1, "songeval": 1, "audiobox": 1, "mulan": 1, "amcaps": 1}
SB_DIMS = ("Melody", "Arrangement", "Musicality", "Vocal", "Instrumental", "Mixing", "Structure")
LANG3 = {"cmn": "zh", "zho": "zh", "yue": "zh", "eng": "en"}
sys.path[:0] = [str(BUNDLE / "src"), str(BUNDLE / "vendor")]
# offline host: never let a library try the network (g2p_en calls nltk.download() at import when its data is not found)
os.environ.setdefault("NLTK_DATA", str(BUNDLE / "evaluation_models/nltk_data"))
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"): os.environ.setdefault(_k, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20): h.update(b)
    return h.hexdigest()


def jdump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8"); tmp.replace(path)


def asset(name):
    return BUNDLE / json.loads((BUNDLE / "configs/evaluation_assets.json").read_text())["models"][name]["path"]


# ----------------------------------------------------------------------------------------------------------------- inputs
def wsb_targets():
    return {r["prompt_index"]: r for r in map(json.loads, open(BUNDLE / "data/evaluation_targets.jsonl", encoding="utf-8"))}


def collect(cands, targets, limit=None):
    from mot_infer.extended_eval import clean_reference
    T = wsb_targets() if targets == "wsb" else None
    rows = []
    for c, d in enumerate(map(Path, cands)):
        songs = [s for p in sorted(glob.glob(str(d / "gen*.json"))) for s in json.load(open(p, encoding="utf-8"))["songs"]]
        if not songs: raise SystemExit(f"no gen*.json songs in {d}")
        for s in songs:
            if T is not None:
                if "wsb" not in s: raise SystemExit(f"{d}: song {s.get('k')} has no `wsb` prompt index (generate with gen_song --wsb)")
                t = T[s["wsb"]]; key = s["wsb"]
                target = dict(reference_lyrics=t["reference_lyrics"], style_target=t["style_target"]); lang = t["lang"]
            else:
                key = s["k"]
                target = dict(reference_lyrics=clean_reference("\n".join(l["text"] for l in s["lines"])), style_target="")
                lang = LANG3.get(s.get("lang") or "", s.get("lang") or "")
            rows.append(dict(id=f"p{key:03d}_r{c}", prompt=key, cand=c, flac=str(d / s["file"]), lang=lang, target=target,
                             dur=s.get("dur")))
    keys = sorted({r["prompt"] for r in rows})
    if limit: keep = set(keys[:limit]); rows = [r for r in rows if r["prompt"] in keep]
    for c in range(len(cands)):
        have = {r["prompt"] for r in rows if r["cand"] == c}; want = {r["prompt"] for r in rows}
        if have != want: print(f"WARNING candidate {c} misses prompts {sorted(want - have)[:10]}", flush=True)
    return rows


def to_mp3(rows, out):
    """protocol: 48 kHz stereo FLAC -> MP3 192k (libmp3lame); all scorers read the MP3"""
    for r in rows:
        mp3 = out / "audio" / f"{r['id']}.mp3"; rec = mp3.with_suffix(".json"); src = sha256(r["flac"])
        old = json.loads(rec.read_text()) if rec.is_file() else {}
        if not (mp3.is_file() and old.get("flac_sha256") == src and old.get("mp3_sha256") == sha256(mp3)):
            mp3.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", r["flac"],
                            "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
            jdump(rec, dict(flac=r["flac"], flac_sha256=src, mp3_sha256=sha256(mp3), ffmpeg=FFMPEG, codec="libmp3lame 192k"))
        r["mp3"] = str(mp3); r["mp3_sha256"] = json.loads(rec.read_text())["mp3_sha256"]


# ----------------------------------------------------------------------------------------------------------------- scorers
class PER:
    """frozen eval_worker.PERScorer logic, transformers backend (or vLLM like the bundle with --asr-backend vllm)"""
    def __init__(self, dev, args):
        import nltk, torch
        nltk.data.path[:] = [str(BUNDLE / "evaluation_models/nltk_data")]
        for name in ["corpora/cmudict", "taggers/averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger_eng"]: nltk.data.find(name)
        from historical_per import PerScorer
        from qwen_asr import Qwen3ASRModel
        self.scorer, self.repeats, self.max_new = PerScorer(), args.asr_repeats, 4096
        self.backend = args.asr_backend; self.raw = []
        if self.backend == "vllm":
            self.model = Qwen3ASRModel.LLM(model=str(asset("asr")), dtype=torch.bfloat16, gpu_memory_utilization=args.vllm_mem,
                                           max_new_tokens=self.max_new, seed=0)
            orig = self.model.model.generate
            def rec(*a, **k):
                outs = orig(*a, **k)
                for o in outs: self.raw.append(dict(text=o.outputs[0].text, generated_tokens=len(o.outputs[0].token_ids), finish_reason=o.outputs[0].finish_reason))
                return outs
        else:
            self.model = Qwen3ASRModel.from_pretrained(str(asset("asr")), dtype=torch.bfloat16, device_map=dev, max_new_tokens=self.max_new,
                                                       max_inference_batch_size=args.asr_bs)
            orig = self.model.model.generate; pad = self.model.processor.tokenizer.pad_token_id
            def rec(*a, **k):
                outs = orig(*a, **k); L = k["input_ids"].shape[1]; new = outs.sequences[:, L:]
                for row in new:
                    n = int((row != pad).sum())
                    self.raw.append(dict(generated_tokens=n, finish_reason="length" if n >= self.max_new else "stop"))
                return outs
        self.model.model.generate = rec

    def score_batch(self, rows):
        from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS
        from mot_infer.eval_worker import phoneme_result
        paths = [r["mp3"] for r in rows]
        counts = [len(split_audio_into_chunks(w, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS)) for w in normalize_audios(paths)]
        hyps = [[] for _ in rows]
        for _ in range(self.repeats):
            self.raw = []
            res = self.model.transcribe(audio=paths, language=None)
            if len(res) != len(rows) or len(self.raw) != sum(counts): raise ValueError("ASR output/chunk count mismatch")
            o = 0
            for i, (x, n) in enumerate(zip(res, counts)):
                hyps[i].append(dict(text=x.text, language=x.language, raw_chunks=self.raw[o:o + n])); o += n
        out = []
        for r, h in zip(rows, hyps):
            v = phoneme_result(self.scorer, r["target"]["reference_lyrics"], h)
            best = min(v["asr_repeats"], key=lambda x: (x["per"], x["edits"], abs(len(x["phonemes"]) - v["reference_phonemes"]), x["repeat"]))
            v.update(selected_asr_repeat=best["repeat"], edits=best["edits"], per=best["per"], backend=self.backend, repeats=self.repeats)
            out.append(v)
        return out


class PER2:
    """second ASR (Whisper fine-tune), 30 s windows, same phoneme PER arithmetic"""
    def __init__(self, dev, args):
        import nltk, torch
        nltk.data.path[:] = [str(BUNDLE / "evaluation_models/nltk_data")]
        from historical_per import PerScorer, edit_distance
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        self.scorer, self.edit, self.dev = PerScorer(), edit_distance, dev
        self.proc = WhisperProcessor.from_pretrained(HEART); self.dt = torch.float16 if dev.startswith("cuda") else torch.float32
        self.asr = WhisperForConditionalGeneration.from_pretrained(HEART, dtype=self.dt).to(dev).eval()

    def score_batch(self, rows):
        import librosa, torch
        out = []
        for r in rows:
            y, _ = librosa.load(r["mp3"], sr=16000, mono=True)
            wins = [y[i:i + 480000] for i in range(0, len(y), 480000)]; wins = [w for w in wins if len(w) >= 1600]
            texts = []
            for b in range(0, len(wins), 8):
                f = self.proc(wins[b:b + 8], sampling_rate=16000, return_tensors="pt").input_features.to(self.dev, self.dt)
                with torch.inference_mode():
                    ids = self.asr.generate(f, task="transcribe", language=r["lang"] if r["lang"] in ("zh", "en") else None, max_new_tokens=440)
                texts += [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]
            hyp = " ".join(texts); ref = self.scorer.tokens(r["target"]["reference_lyrics"]); tok = self.scorer.tokens(hyp)
            e = self.edit(tok, ref)
            out.append(dict(status="complete", text=hyp, phonemes=len(tok), reference_phonemes=len(ref), edits=e, per=e / len(ref)))
        return out


class SongBenchM:
    def __init__(self, dev, args):
        from mot_infer.evaluation import SongBench
        self.m = SongBench(BUNDLE, device=dev)

    def score_batch(self, rows):
        out = []
        for r in rows:
            s = self.m.score(Path(r["mp3"])); raw = {d: s["songbench_raw"][d] for d in SB_DIMS}
            out.append(dict(status="complete", scores={**raw, "Global Avg": sum(raw.values()) / 7}))
        return out


class MuLanM:
    """frozen eval_worker.MuLanScorer, device-agnostic"""
    def __init__(self, dev, args):
        from muq import MuQMuLan
        from mot_infer.eval_assets import inventory
        spec = inventory(BUNDLE)["models"]["mulan"]; self.dev = dev
        self.model = MuQMuLan.from_pretrained(spec["repo_id"], revision=spec["revision"], cache_dir=str(BUNDLE / "evaluation_models/hub"),
                                              local_files_only=True, strict=True).to(dev).eval()
        self.text = {}

    def score_batch(self, rows):
        import torch
        from mot_infer.eval_worker import load_audio
        out = []
        for r in rows:
            t = r["target"]["style_target"]; wav = load_audio(r["mp3"])
            with torch.inference_mode():
                if t not in self.text: self.text[t] = self.model(texts=[t]).detach()
                a = self.model(wavs=torch.from_numpy(wav).unsqueeze(0).to(self.dev), parallel_processing=False)
                s = self.model.calc_similarity(a, self.text[t]).squeeze().item()
            out.append(dict(status="complete", scores={"mulan": s}))
        return out


class AMCapsM:
    """frozen eval_worker.AllMusicCapsScorer (incl. its strict weight check), device-agnostic"""
    def __init__(self, dev, args):
        import torch
        from amclap import get_model
        from mot_infer.eval_assets import model_path
        p = model_path(BUNDLE, "allmusiccaps"); self.dev = dev
        self.model = get_model(config_file=p / "config.gin", device=dev).eval()
        state = torch.load(p / "model.ckpt", map_location="cpu", weights_only=True); bad = []; text = 0
        for k, v in self.model.state_dict().items():
            sk = k[len("audio_encoder.model."):] if k.startswith("audio_encoder.model.") else k
            if sk in state:
                if not torch.equal(v.cpu(), state[sk]): bad.append(k)
                elif k.startswith("text_encoder."): text += 1
            elif k.startswith(("proj_a.", "proj_t.", "text_encoder.", "audio_encoder.model.net.", "audio_encoder.model.embedding_layer.")): bad.append(k)
        if bad or not text: raise ValueError(f"AllMusicCaps incomplete weight load: {bad[:10]}")
        self.text = {}

    def score_batch(self, rows):
        import numpy as np, torch, torch.nn.functional as F
        from mot_infer.eval_worker import load_audio
        out = []
        for r in rows:
            t = r["target"]["style_target"]; wav = load_audio(r["mp3"])
            if len(wav) < 240000: wav = np.pad(wav, (0, 240000 - len(wav)))
            n = len(wav) // 240000; clips = torch.from_numpy(wav[:n * 240000].reshape(n, 240000))
            with torch.inference_mode():
                if t not in self.text: self.text[t] = F.normalize(self.model.forward_text([t]).detach(), dim=-1).cpu()
                e = [self.model.forward_audio(clips[i:i + 4].to(self.dev)).detach().cpu() for i in range(0, n, 4)]
                a = F.normalize(torch.cat(e).mean(0, keepdim=True), dim=-1); s = (a @ self.text[t].T).squeeze().item()
            out.append(dict(status="complete", scores={"allmusiccaps": s}))
        return out


SCORERS = {"per": PER, "per2": PER2, "songbench": SongBenchM, "mulan": MuLanM, "amcaps": AMCapsM}
try:
    from wsb_extra import SongEvalM, AudioBoxM                                       # tools/wsb/wsb_extra.py
    SCORERS.update(songeval=SongEvalM, audiobox=AudioBoxM)
except ImportError as e:
    print(f"note: songeval/audiobox unavailable ({e})", file=sys.stderr)


def run_metric(m, rows, out, dev, args):
    todo = []
    for r in rows:
        p = out / "receipts" / r["id"] / f"{m}.json"; key = dict(mp3_sha256=r["mp3_sha256"], metric=m, version=VERSION[m], target=r["target"])
        if m == "per": key.update(backend=args.asr_backend, repeats=args.asr_repeats)
        old = json.loads(p.read_text()) if p.is_file() else None
        if old and old.get("key") == key and old["result"].get("status") == "complete": r.setdefault("metrics", {})[m] = old["result"]
        else: todo.append((r, p, key))
    if not todo: return
    print(f"{m}: {len(todo)} to score on {dev}", flush=True); t0 = time.time()
    S = SCORERS[m](dev, args); bs = args.asr_bs if m == "per" else 1
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        try: res = S.score_batch([r for r, _, _ in chunk])
        except Exception as e:
            import traceback; res = [dict(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())] * len(chunk)
        for (r, p, key), v in zip(chunk, res):
            r.setdefault("metrics", {})[m] = v
            if v.get("status") == "complete": jdump(p, dict(key=key, result=v))
            else: print(f"  {m} {r['id']} FAILED: {v.get('error')}", flush=True)
        print(f"  {m} {min(i + bs, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    del S; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass


# ----------------------------------------------------------------------------------------------------------------- summary
def select(rows):
    """WSB best-of-N: lowest (per, edits, |hyp - ref phonemes|, candidate) per prompt"""
    def key(r):
        v = r["metrics"]["per"]; rep = v["asr_repeats"][v["selected_asr_repeat"]]
        return v["per"], v["edits"], abs(len(rep["phonemes"]) - v["reference_phonemes"]), r["cand"]
    out = []
    for k in sorted({r["prompt"] for r in rows}):
        c = [r for r in rows if r["prompt"] == k and r.get("metrics", {}).get("per", {}).get("status") == "complete"]
        if c: out.append(min(c, key=key))
    return out


def block(rows, metrics):
    b = dict(n=len(rows))
    def done(m): return [r["metrics"][m] for r in rows if r.get("metrics", {}).get(m, {}).get("status") == "complete"]
    for m in ("per", "per2"):
        v = done(m)
        if m in metrics and v:
            ref = sum(x["reference_phonemes"] for x in v)
            b[m] = dict(micro=sum(x["edits"] for x in v) / ref, macro=sum(x["per"] for x in v) / len(v), n=len(v))
            if m == "per":
                b[m]["first_pass_micro"] = sum(x["first_pass_edits"] for x in v) / ref
                b[m]["asr_truncated"] = sum(bool(x.get("truncated")) for x in v)
    for m in ("songbench", "songeval", "audiobox", "mulan", "amcaps"):
        v = done(m)
        if m in metrics and v:
            keys = v[0]["scores"].keys(); b[m] = {k: sum(x["scores"][k] for x in v) / len(v) for k in keys}; b[m]["n"] = len(v)
    return b


def groups(rows, metrics):
    g = {"all": rows}
    for L in sorted({r["lang"] for r in rows}): g[f"lang/{L}"] = [r for r in rows if r["lang"] == L]
    return {k: block(v, metrics) for k, v in g.items()}


REF_SYSTEMS = ["YuE2", "Suno v6", "Suno v5", "MiniMax Music 3", "ACE-Step 1.5", "HeartMuLa", "LeVo 2", "DiffRhythm 2"]


def table(summary, name):
    def f(x, d=3): return "—" if x is None else f"{x:.{d}f}"
    def ours(b):
        g = lambda m, k: (b.get(m) or {}).get(k)
        return [f(g("songbench", "Global Avg")), f(g("songbench", "Musicality")), f(g("songeval", "avg")), f(g("songeval", "Musicality")),
                f(g("audiobox", "PQ")), f(g("mulan", "mulan")), f(g("amcaps", "allmusiccaps")), "—",
                f(g("per", "micro")), f(g("per2", "micro"))]
    head = "| system | SB Avg | SB Mus | SE Avg | SE Mus | PQ | MuLan | AMCaps | Q3O | PER | PER (2nd ASR) |\n|---|" + "---:|" * 10
    lines = [head]
    for k, lab in (("selected", f"**{name}** (best-of-{summary['candidates']}, PER)"), ("cand0", f"**{name}** (single shot)")):
        lines.append(f"| {lab} | " + " | ".join(ours(summary[k]["all"])) + " |")
    if summary.get("targets") == "wsb" and (WSB_DATA / "benchmark/benchmark-results.csv").is_file():
        R = {r["system"]: r for r in csv.DictReader(open(WSB_DATA / "benchmark/benchmark-results.csv"))}
        for s in REF_SYSTEMS:
            r = R.get(s)
            if r: lines.append(f"| {s} | " + " | ".join(f(float(r[k])) for k in ("songbench_global_avg", "songbench_musicality", "songeval_global_avg",
                    "songeval_musicality", "audiobox_pq", "mulan", "allmusiccaps", "control_overall", "per")) + " | — |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--targets", choices=["wsb", "gen"], default="wsb"); ap.add_argument("--metrics", default=",".join(ALL))
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--asr-backend", choices=["transformers", "vllm"], default="transformers")
    ap.add_argument("--asr-repeats", type=int, default=1); ap.add_argument("--asr-bs", type=int, default=4)
    ap.add_argument("--vllm-mem", type=float, default=0.5); ap.add_argument("--name", default="ours")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if args.targets == "gen": metrics = [m for m in metrics if m not in ("mulan", "amcaps")]
    bad = [m for m in metrics if m not in SCORERS]
    if bad: raise SystemExit(f"unavailable metrics {bad}; have {sorted(SCORERS)}")
    if "per" not in metrics: print("note: no `per` -> no candidate selection; `selected` = cand0", flush=True)
    rows = collect(args.cand, args.targets, args.limit or None); to_mp3(rows, out)
    print(f"{len(rows)} songs ({len({r['prompt'] for r in rows})} prompts x {len(args.cand)} candidates), metrics {metrics}", flush=True)
    for m in metrics: run_metric(m, rows, out, args.device, args)
    sel = select(rows) if "per" in metrics else [r for r in rows if r["cand"] == 0]
    for r in rows: r["selected"] = r in sel
    with open(out / "per_song.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(targets=args.targets, candidates=len(args.cand), cands=args.cand, metrics=metrics, device=args.device,
                   asr=dict(backend=args.asr_backend, repeats=args.asr_repeats),
                   selected=groups(sel, metrics), cand0=groups([r for r in rows if r["cand"] == 0], metrics),
                   failed={m: [r["id"] for r in rows if r.get("metrics", {}).get(m, {}).get("status") != "complete"] for m in metrics})
    jdump(out / "summary.json", summary)
    md = table(summary, args.name)
    (out / "summary.md").write_text(md + "\n\nPER = Qwen3-ASR phoneme error rate, micro (sum edits / sum reference phonemes); the WSB "
                                    "rows use min-of-4 ASR repeats, ours " + f"{args.asr_repeats} ({args.asr_backend}).\n", encoding="utf-8")
    print(md, flush=True)
    if any(summary["failed"].values()): print(f"failures: { {m: len(v) for m, v in summary['failed'].items() if v} }", flush=True)


if __name__ == "__main__":
    main()

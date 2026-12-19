"""One resident LiuBai song model for the studio.

The sampler is the block loop in tools/gen_song.py, with the cursor advance
taken from vae/pace.py: one Pacer per take, so a take can use Fixed, Ramp,
Tilt, Auto, Smoothed or Metronome pacing. Pacer's const mode is gen_song's own
draw, so the default still reproduces a CLI take of the same seed. The language
model and the MSVAE decoder take turns on the GPU: the 4090 holds one of them
at a time, which is how gen_song.py stays inside 24 GB (it deletes the
language model before decode). Swapping costs a few seconds and keeps a long
session from running out of memory.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from paths import ROOT, SRC
from prep import slug

HERE = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vae.pace import Pacer, target_for  # noqa: E402


class Cancelled(Exception):
    pass


def _score(song):
    """Cursor badness from gen_song.report_seeds. None when there is no lyric."""
    if not song.get("letters"):
        return None
    sung = [x for x in song.get("sung") or [] if x.get("t_in") is not None and x.get("nlet")]
    spans = [(x["t_out"] - x["t_in"], x) for x in sung if x.get("t_out") is not None]
    intro = spans[0][0] if spans else None
    body = spans[1:]
    rate = [d / x["nlet"] for d, x in body if x["nlet"] >= 2]
    cv = float(np.std(rate) / max(float(np.mean(rate)), 1e-9)) if len(rate) >= 3 else None
    rush = sum(1 for d, x in body if x["nlet"] >= 6 and d / x["nlet"] < 0.04)
    maxl = max((d for d, _ in body), default=None)
    prog = song["end_pos"] / max(song["letters"], 1)
    bad = (3 * (1 - prog) + song["skipped"] / max(song["letters"], 1) + 0.1 * rush
           + 0.02 * max(0.0, (maxl or 0) - 10)
           + 0.02 * max(0.0, (intro or 0) - 30) + 0.3 * (cv or 0))
    return round(float(bad), 3)


def _peaks(y, n=420):
    mono = np.abs(y).mean(axis=1) if y.ndim == 2 else np.abs(y)
    if len(mono) == 0:
        return []
    w = int(np.ceil(len(mono) / n))
    mono = np.pad(mono, (0, w * n - len(mono)))
    p = mono.reshape(n, w).max(axis=1)
    p = p / (float(p.max()) + 1e-8)
    return [int(x * 255) for x in p]


def block_target(song, cs, i, blk, prior_spl=None):
    """Letters the pacer should have the cursor on by the end of block i.

    The lyric's own timestamps when the take is timed, else the shelf's pace,
    else an even rate that finishes the lyric in the blocks this take is set to
    run. None-free: the pacer always gets a number.
    """
    return target_for(
        timed=bool(song.get("timed")),
        times=[t for t, _ in song.get("plines") or []],
        starts=song.get("lstart") or [],
        cs=int(cs), i=int(i), blk=float(blk),
        blocks=max(int(song.get("pace_blocks") or song.get("NB") or 0), 1),
        letters=len(song.get("ids") or []),
        prior_spl=prior_spl,
    )


def pace_prior(spec, shelf_spl):
    """Seconds of audio per lyric letter for the pace target: the take's own
    setting, else the shelf median (either may be None)."""
    spl = spec.get("spl")
    return float(spl) if spl else shelf_spl


# modes whose cursor is aimed at a pace target (vae/pace.py); the rest follow
# the advance logits, so a target would be ignored
AIMING = ("tilt", "auto", "det")


class Calibrator:
    """The model's own pace, measured on a take's first blocks, then held.

    Tilt/Auto need a target number. With the slider on "model" the take sings
    free for `warm` blocks after its cursor starts, then aims at the letters per
    block it actually made. Falls back to the shelf (or nothing) when the lyric
    never gets going.
    """

    MIN_LETTERS = 12                     # below this the measurement is noise

    def __init__(self, warm=60, give_up=240):
        self.warm = int(warm)
        self.give_up = int(give_up)      # blocks of nothing before the fallback
        self.i0 = None                   # block the cursor started moving
        self.cs0 = 0
        self.rate = None                 # letters per block, once measured

    def target(self, cs, i, fallback):
        """-> letters per block to aim at, None to run free this block."""
        if self.rate is not None:
            return self.rate
        if self.i0 is None:
            if cs <= 0:
                return fallback if (fallback is not None and i >= self.give_up) else None
            self.i0, self.cs0 = i, cs
        blocks, letters = i - self.i0, cs - self.cs0
        if blocks >= self.warm and letters >= self.MIN_LETTERS:
            self.rate = min(max(letters / float(blocks), 0.01), 32.0)
            return self.rate
        if blocks >= self.give_up and letters < self.MIN_LETTERS:
            return fallback
        return None


class Engine:
    def __init__(self, ckpt, data):
        self.ckpt = Path(ckpt)
        self.data = Path(data)
        self.torch = None
        self.G = None
        self.M = None
        self.vae = None
        self.cuda = "cuda"
        self.lat_m = None
        self.lat_s = None
        self.step = None
        self.max_tok = 1536
        self.phrasing = False
        self.stanza = False
        self.vocab = 0
        self.gpu = ""

    def load(self):
        os.environ.setdefault("MSVAE_DIR", str(ROOT / "msvae"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        if not self.ckpt.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self.ckpt}")

        import torch
        from tools import gen_song as G
        from vae.cursor_lm import N_MARK
        from vae.gated_rwkv7 import LiuBaiH

        self.torch = torch
        self.G = G
        torch.set_grad_enabled(False)
        torch.cuda.init()
        self.gpu = torch.cuda.get_device_name(0)

        sd = torch.load(self.ckpt, map_location="cpu", mmap=True, weights_only=False)
        ta = sd["args"]
        self.phrasing = bool(ta.get("marks", 0))
        self.stanza = self.phrasing and bool(ta.get("stanza", 0))
        self.max_tok = int(ta.get("max_tok", 1536))
        self.step = sd.get("step")
        try:
            self.step = int(self.step)
        except (TypeError, ValueError):
            self.step = None
        with torch.device("meta"):
            M = LiuBaiH(**(ta.get("tiny_cfg") or dict(lora=ta.get("lora", 0))),
                        blk=ta.get("blk", 8), n_mark=N_MARK if self.phrasing else 0,
                        n_stanza=self.stanza)
        M.load_state_dict(sd["M"], assign=True)
        M = M.to(torch.bfloat16).eval().to(self.cuda)
        self.M = M
        self.lat_m = sd["lat_m"].to(self.cuda)
        self.lat_s = sd["lat_s"].to(self.cuda)
        self.vocab = M.emb.num_embeddings
        del sd
        torch.cuda.empty_cache()

    def _lm_gpu(self):
        torch = self.torch
        if self.vae is not None:
            self.vae.M.to("cpu")
            torch.cuda.empty_cache()
        if next(self.M.parameters()).device.type != "cuda":
            self.M.to(self.cuda)
            self.lat_m = self.lat_m.to(self.cuda)
            self.lat_s = self.lat_s.to(self.cuda)

    def _park_lm(self):
        self.M.to("cpu")
        self.lat_m = self.lat_m.cpu()
        self.lat_s = self.lat_s.cpu()
        self.torch.cuda.empty_cache()

    def _vae_gpu(self, progress, n):
        torch = self.torch
        if self.vae is None:
            progress("decode", "Loading the decoder", 0, n)
            from vae.msvae import MSVAE
            self.vae = MSVAE(self.cuda, amp=True)
        else:
            self.vae.M.to(self.cuda)
            self.vae.dev = self.cuda
        torch.cuda.empty_cache()

    def _songs(self, spec):
        """One prompt, one row per seed. Same field rules as gen_song.main."""
        G = self.G
        lyric_path = None
        if spec["lyrics"]:
            lyric_path = self.data / "_incoming.lrc"
            lyric_path.parent.mkdir(parents=True, exist_ok=True)
            lyric_path.write_text(spec["lyrics"] + "\n", encoding="utf-8")
            lines, marks, stanza = G.read_lyrics(lyric_path, with_marks=True)
        else:
            lines, marks, stanza = [], [], []
        plines = lines
        lines = [(t, " ".join(re.sub(r"\[[^\]]*\]", " ", x).split()) or x) for t, x in lines]
        tl = [t for t, _ in lines if t is not None]
        if spec["instrumental"]:
            dur = float(spec["dur"])
        else:
            dur = float(spec["dur"]) or ((max(tl) + 20) if tl else 30 + 3 * len(lines))
        meta = dict(
            title=spec["title"], artists="", album="", lang=spec["lang"], style=spec["style"],
            is_live=None, instrumental=spec["instrumental"],
        )
        timed = (not spec["instrumental"] and bool(lines)
                 and all(t is not None for t, _ in lines))
        # dur stays off the prompt. It only decides how many seconds to render
        # (instrumental length, or the cap when a lyric has no auto outro).
        prompt = G.SP.build(
            meta,
            [(t if t is not None else float(i), x) for i, (t, x) in enumerate(plines)],
            0.0,
            None,
            p_ts=0.0 if timed else 1.0,
            req=spec["request"],
            marks=marks,
        )
        trimmed = len(G.SP.encode(prompt)) > self.max_tok
        base = dict(
            meta=meta, lines=lines, plines=plines, marks=marks, dur=dur, timed=timed,
            prompt=prompt, trimmed=trimmed, temp=spec["adv_temp"],
            mode=spec.get("adv_mode", "const"), temp_end=spec.get("adv_temp_end"),
        )
        if self.phrasing:
            ids, lstart = G.LM.song_ids([x for _, x in lines], stanza=stanza if self.stanza else None)
        else:
            ids, lstart = G.letters(lines)
        cap = int(spec["max_sec"] * G.RATE) // G.BLK
        songs = []
        for seed in spec["seeds"]:
            s = dict(base, seed=int(seed), ids=ids, lstart=lstart)
            s["NB"] = cap if spec["auto_dur"] > 0 and lines else int(dur * G.RATE) // G.BLK
            # the take's expected length: NB is the cap for an auto take, too long
            # to be the pace target when the shelf has no prior yet
            s["pace_blocks"] = max(1, int(dur * G.RATE) // G.BLK)
            if spec["auto_dur"] > 0 and lines:
                s["auto"] = None
            songs.append(s)
        return songs, prompt, trimmed

    def generate(self, spec, progress, cancelled):
        self._check(cancelled)
        progress("prompt", "Reading the lyric")
        self._lm_gpu()
        songs, prompt, trimmed = self._songs(spec)
        if trimmed:
            progress("prompt", "The lyric was longer than the context, so the ending was left out of the prompt")
        self._rollout(songs, spec, progress, cancelled)
        self._check(cancelled)
        progress("decode", "Rendering audio", 0, len(songs))
        self._park_lm()
        self._vae_gpu(progress, len(songs))
        audio = self._decode(songs, spec, progress)
        self.vae.M.to("cpu")
        self.torch.cuda.empty_cache()
        self._check(cancelled)
        progress("save", "Saving")
        return self._save(spec, songs, prompt, trimmed, audio)

    def _check(self, cancelled):
        if cancelled():
            raise Cancelled()

    def _rollout(self, songs, spec, progress, cancelled):
        """Block loop copied from tools/gen_song.py, without reloading the weights."""
        torch, G = self.torch, self.G
        M, dev = self.M, self.cuda
        R = len(songs)
        cap = max(s["NB"] for s in songs)
        D = M.D
        usecfg = spec["cfg"] is not None
        guide = spec["cfg"] or 0.0
        two = (lambda x: torch.cat([x, x])) if usecfg else (lambda x: x)
        RR = 2 * R if usecfg else R
        reference = G.load_reference(self.ckpt, self.step) if usecfg else None
        songs[0]["cfg_null"] = (reference["info"] if reference else "request") if usecfg else "off"
        temps = spec["adv_temp"]
        gens = [torch.Generator(device=dev).manual_seed(int(s["seed"])) for s in songs]
        ts = torch.linspace(0, 1, spec["steps"] + 1, device=dev)
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pids = [torch.tensor([G.prompt_ids(s["prompt"], self.max_tok)], device=dev) % self.vocab
                    for s in songs]
            cache0 = M.cache_init(1, dev, pids[0])
            if R > 1:
                cache0 = [{k: v.expand(R, *v.shape[1:]).contiguous() for k, v in cl.items()} for cl in cache0]
            if usecfg:
                if reference:
                    null = M.cache_init(1, dev)
                else:
                    null = M.cache_init(1, dev, torch.tensor([G.SP.encode(G.SP.null_prompt(spec["request"]))], device=dev) % self.vocab)
                if R > 1:
                    null = [{k: v.expand(R, *v.shape[1:]).contiguous() for k, v in cl.items()} for cl in null]
                cache = [{k: torch.cat([cache0[l][k], null[l][k]]) for k in cache0[l]} for l in range(len(cache0))]
            else:
                cache = cache0
        z = torch.zeros(R, cap, D, device=dev)
        cs = np.zeros(R, np.int64)
        adv = np.zeros(R, np.int64)
        traj = np.zeros((R, cap), np.int64)
        jump = [[0] * len(s["lines"]) for s in songs]
        nullw = torch.full((R, M.wb + M.wf), G.NULL, dtype=torch.long, device=dev)
        nulla = torch.full((R,), M.max_adv, dtype=torch.long, device=dev)
        graph = None
        phrasing = self.phrasing
        auto = spec["auto_dur"] > 0
        known = not auto
        prior = pace_prior(spec, length_prior(self.data))
        warm = 120 if spec.get("adv_mode") == "tilt" else 60
        cals = [Calibrator(warm=warm) if self._calibrates(spec, s) else None for s in songs]
        pacers = [Pacer(s.get("mode", "const"), s.get("temp", 0.4), s.get("temp_end"))
                  for s in songs]
        try:
            self._blocks(songs, spec, progress, cancelled, cache, z, cs, adv, traj, jump,
                         nullw, nulla, gens, ts, two, usecfg, guide, RR, R, cap, D, dev, t0,
                         phrasing, auto, known, prior, pacers, cals, reference)
        finally:
            del cache, graph, z
            torch.cuda.empty_cache()

    @staticmethod
    def _target(song, cs, i, blk, prior, cal):
        """The pace target for this block. A calibrating take runs free (None)
        until it has measured its own pace, with the shelf as the late fallback."""
        want = block_target(song, cs, i, blk, prior)
        return want if cal is None else cal.target(cs, i, prior and blk / prior)

    def _calibrates(self, spec, song):
        """The take aims itself: Tilt/Auto/Metronome, an unstamped lyric, and the
        slider left on 'model' (no letter time set)."""
        return (spec.get("spl") is None
                and spec.get("adv_mode") in AIMING
                and not song.get("timed")
                and len(song.get("ids") or []) >= Calibrator.MIN_LETTERS)

    def _blocks(self, songs, spec, progress, cancelled, cache, z, cs, adv, traj, jump,
                nullw, nulla, gens, ts, two, usecfg, guide, RR, R, cap, D, dev, t0,
                phrasing, auto, known, prior, pacers, cals, reference):
        torch, G, M = self.torch, self.G, self.M
        graph = None
        blk = G.BLK / G.RATE
        fade = None
        if spec.get("snapshot_fade"):
            fade, songs[0]["snapshot_fade_info"] = G.snapshot_fade(
                M, dev, songs, self.ckpt, reference, spec["snapshot_fade"])
        mark = time.time()
        recent = []
        for i in range(cap):
            self._check(cancelled)
            tb = i * G.BLK / G.RATE
            for r, s in enumerate(songs):
                if s["timed"]:
                    for k, (t, _) in enumerate(s["lines"]):
                        if s["lstart"][k] is not None and t - 0.16 <= tb and cs[r] < s["lstart"][k]:
                            jump[r][k] += int(s["lstart"][k] - cs[r])
                            cs[r] = s["lstart"][k]
                traj[r, i] = cs[r]
            Wc = torch.from_numpy(np.stack([
                G.windows(s["ids"], cs[r:r + 1], M.wb, M.wf)[0] for r, s in enumerate(songs)
            ])).to(dev)
            WW = torch.cat([Wc, nullw]) if usecfg else Wc
            zprev = None if i == 0 else two(z[:, i - 1])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = M.step_hidden(zprev, WW, cache)
                if i == 0:
                    G.inject_reference(cache, R, reference)
                lg = M.adv(h[:R]).float()
            a = np.array([
                pacers[r].sample(
                    lg[r],
                    progress=cs[r] / max(len(s["ids"]), 1),
                    target=self._target(s, cs[r], i, blk, prior, cals[r]),
                    generator=g,
                    intro=bool(cs[r] == 0),
                )
                for r, (s, g) in enumerate(zip(songs, gens))
            ], dtype=np.int64)
            for r, s in enumerate(songs):
                lim = len(s["ids"]) - cs[r]
                if s["timed"]:
                    nxt = [s["lstart"][k] for k, (t, _) in enumerate(s["lines"])
                           if s["lstart"][k] is not None and t - 0.16 > tb + G.BLK / G.RATE]
                    if nxt:
                        lim = min(lim, max(0, min(nxt) - (0 if phrasing else 1) - cs[r]))
                a[r] = max(0, min(int(a[r]), lim))
            A = torch.from_numpy(np.minimum(a, M.max_adv - 1)).to(dev)
            AA = torch.cat([A, nulla]) if usecfg else A
            x = torch.stack([torch.randn(D, device=dev, generator=g) for g in gens])
            use_graph = zprev is not None
            mix = None
            if fade is not None and not fade.done:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    mix = fade.step(M, cache, tb, zprev, nullw, block=i, cursor=cs, advance=a)
                if graph is not None and graph.R != (RR if mix is None else 3 * R):
                    graph = None
            if mix is not None:
                x, graph = G.sample_fade_block(x, ts, spec.get("solver", "euler"), M, graph,
                                               cache, zprev, WW, AA, nullw, nulla, guide, fade, mix, use_graph)
            else:
                if use_graph:
                    if graph is None:
                        from vae.graph_step import GraphedVelocity
                        graph = GraphedVelocity(M, cache, two(x), ts[0].expand(RR).contiguous(), WW, AA, zprev)
                    else:
                        graph.load(cache, WW, AA, zprev)
                x = G.sample_flow_block(x, ts, spec.get("solver", "euler"), M, graph, WW, AA,
                                        cache, zprev, two, guide if usecfg else None)
            z[:, i] = x
            cs += a
            adv += a
            if auto:
                for r, s in enumerate(songs):
                    if s.get("auto", 0) is None and cs[r] >= len(s["ids"]):
                        s["auto"] = round((i + 1) * blk, 2)
                        s["NB"] = min(s["NB"], i + 1 + int(spec["auto_dur"] * G.RATE) // G.BLK)
            done = i + 1
            now = time.time()
            recent.append(now - mark)
            mark = now
            if len(recent) > 8:
                del recent[:-8]
            if known:
                total, exact = cap, True
            elif any(s.get("auto", 0) is None for s in songs):
                nlet = max((len(s["ids"]) for s in songs), default=0)
                frac = min((cs[r] / max(len(s["ids"]), 1) for r, s in enumerate(songs)), default=0.0)
                total = estimate_blocks(done, frac, nlet, float(spec["auto_dur"]), cap, prior, blk)
                exact = False
            else:
                total, exact = max(s["NB"] for s in songs), True
            left = block_eta(recent, total - done) if total else None
            audio = done * blk
            progress(
                "generate",
                arrange_message(audio, (total * blk) if total else 0, left, exact),
                done, total,
            )
            if done == 1 or done % 25 == 0:
                print(f"block {done}/{cap} {time.time() - t0:.0f}s", flush=True)
            if auto and done >= max(s["NB"] for s in songs):
                break
        for s in songs:
            if "auto" in s:
                s["dur"] = round(s["NB"] * G.BLK / G.RATE, 2)
                s["fade"] = 4.0
        for r, s in enumerate(songs):
            rate = cals[r].rate if cals[r] else None
            s["spl"] = round(blk / rate, 3) if rate else None   # what the take aimed at
            s["adv"] = int(adv[r])
            s["letters"] = len(s["ids"])
            s["end_pos"] = int(cs[r])
            s["skipped"] = int(sum(jump[r]))
            s["sung"] = G.cursor_lines(s, traj[r, :s["NB"]], jump[r])
            s["latent"] = (z[r, :s["NB"]].reshape(-1, 64) * self.lat_s + self.lat_m).float().cpu()
        del cache, graph, z
        torch.cuda.empty_cache()

    def _decode(self, songs, spec, progress):
        G = self.G
        V = self.vae
        out = []
        n = len(songs)
        for i, s in enumerate(songs):
            zz = s["latent"][None].to(self.cuda)
            y = V.decode(zz)[0].float().cpu().numpy().T
            end = round(len(y) / V.out_sr, 2)
            if "auto" in s:
                t = None
                if s.get("auto") is not None:
                    t = G.model_end(y, V.out_sr, s["auto"], -45.0, 2.0)
                if t is not None and t + 0.5 < len(y) / V.out_sr:
                    y = G.fade_out(y[:int((t + 0.5) * V.out_sr)], 0.5, V.out_sr)
                    end = round(t + 0.5, 2)
                elif s.get("fade"):
                    y = G.fade_out(y, s["fade"], V.out_sr)
            else:
                y = G.fade_out(y, min(4.0, end / 3), V.out_sr)
            out.append((np.clip(y, -1, 1), end, V.out_sr))
            del s["latent"]
            progress("decode", f"Rendering audio · {i + 1} / {n}", i + 1, n)
        return out

    def _save(self, spec, songs, prompt, trimmed, audio):
        import soundfile as sf
        sid = time.strftime("%Y%m%d-%H%M%S") + f"-{os.urandom(2).hex()}"
        d = self.data / "songs" / sid
        d.mkdir(parents=True, exist_ok=False)
        try:
            return self._write(d, sid, spec, songs, prompt, trimmed, audio, sf)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise

    def _write(self, d, sid, spec, songs, prompt, trimmed, audio, sf):
        (d / "prompt.txt").write_text(prompt, encoding="utf-8")
        (d / "lyrics.txt").write_text(spec["lyrics"], encoding="utf-8")
        takes = []
        best_i, best_bad = 0, None
        for i, (s, (y, end, sr)) in enumerate(zip(songs, audio)):
            name = f"take{i}.flac"
            sf.write(d / name, y, sr, subtype="PCM_16")
            score = _score(s)
            if score is not None and (best_bad is None or score < best_bad):
                best_bad, best_i = score, i
            takes.append(dict(
                file=name, seed=s["seed"], dur=round(float(s["dur"]), 2), end=end,
                null_fade_cycles=s.get("null_fade_cycles"),
                null_fade_mode=s.get("null_fade_mode"), null_fade_end=s.get("null_fade_end"),
                letters=s["letters"], end_pos=s["end_pos"], skipped=s["skipped"],
                score=score, spl=s.get("spl"),
                lines=[dict(text=x["text"], t_in=x["t_in"], t_out=x["t_out"], nlet=x.get("nlet") or 0)
                       for x in s.get("sung") or []],
                peaks=_peaks(y),
            ))
        if takes:
            takes[best_i]["best"] = True
        title = spec["title"] or ("Instrumental" if spec["instrumental"] else _first_line(spec["lyrics"]))
        meta = dict(
            id=sid, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            title=title, style=spec["style"], lyrics=spec["lyrics"], lang=spec["lang"],
            request=spec["request"], instrumental=spec["instrumental"],
            snapshot_fade_info=songs[0].get("snapshot_fade_info"),
            cfg=spec["cfg"], cfg_null=songs[0]["cfg_null"], adv_temp=spec["adv_temp"], solver=spec.get("solver", "euler"),
            adv_mode=spec.get("adv_mode", "const"), adv_temp_end=spec.get("adv_temp_end"), steps=spec["steps"],
            no_dur=spec["no_dur"], auto_dur=spec["auto_dur"], spl=spec.get("spl"),
            ckpt=self.ckpt.name, ckpt_step=self.step, prompt=prompt, trimmed=trimmed,
            slug=slug(title), takes=takes,
        )
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.rename(d / "meta.json")
        print(f"saved {sid} ({len(takes)} takes)", flush=True)
        return meta


def _first_line(lyrics):
    for line in lyrics.splitlines():
        t = line.strip()
        if t and not (t.startswith("[") and t.endswith("]")):
            return t[:80]
    return "Untitled"


def _clock(sec):
    sec = max(0, int(round(float(sec))))
    return f"{sec // 60}:{sec % 60:02d}"


def length_prior(root):
    """Median seconds of audio per lyric letter, from songs already on the shelf.

    A take that sang the whole lyric is the prior. If every take was cut at the
    cap, the seconds per letter actually sung is the fallback. None when the
    shelf has nothing to learn from.
    """
    root = Path(root)
    finished, partial = [], []
    shelf = root / "songs"
    if not shelf.is_dir():
        return None
    for meta in shelf.glob("*/meta.json"):
        try:
            song = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if song.get("instrumental"):
            continue
        for take in song.get("takes") or []:
            letters = int(take.get("letters") or 0)
            end = float(take.get("end") or 0)
            pos = int(take.get("end_pos") or 0)
            if letters < 16 or end < 1 or pos < 1:
                continue
            if pos >= letters:
                finished.append(end / letters)
            elif pos >= 80:
                partial.append(end / pos)
    ratios = finished or partial
    if not ratios:
        return None
    ratios.sort()
    return ratios[len(ratios) // 2]


def estimate_blocks(done, frac, nlet, outro, cap_blocks, prior_spl, blk):
    """Total blocks to draw while the lyric is still open.

    0 means there is no estimate yet: no shelf history, and the cursor has not
    moved enough to project a length. The total never passes the cap, and it
    stays far enough ahead that the bar holds under about 90% until the lyric ends.
    """
    if done < 1 or cap_blocks < 1 or blk <= 0:
        return 0
    audio = done * blk
    live = (audio / frac + outro) if frac >= 0.08 and audio >= 2 and nlet else None
    prior = (prior_spl * nlet) if prior_spl and nlet else None
    if live is not None and prior is not None:
        w = min(1.0, max(0.0, (frac - 0.08) / 0.32))
        est = (1.0 - w) * prior + w * live
    elif live is not None:
        est = live
    elif prior is not None:
        est = prior
    else:
        return 0
    est = min(max(est, audio + blk), cap_blocks * blk)
    total = min(cap_blocks, max(done + 1, int(round(est / blk))))
    if frac < 0.98:
        total = min(cap_blocks, max(total, int(done / 0.90) + 1))
    return total


def arrange_message(audio, total_audio, left, exact):
    """Song position across the estimated length, plus wall-clock time left."""
    if total_audio:
        span = _clock(total_audio)
        if not exact:
            span = "about " + span
        msg = f"Arranging · {_clock(audio)} of {span}"
    else:
        msg = f"Arranging · {_clock(audio)}"
    if left is not None and left >= 1:
        msg += f" · {max(1, round(left))}s left" if left < 60 else f" · {_clock(left)} left"
    return msg


def block_eta(recent, remaining):
    """Seconds left from the last few blocks.

    The first blocks are slower (no CUDA graph yet), so the slowest of the
    recent samples is left out once there are four.
    """
    if remaining <= 0 or len(recent) < 4:
        return None
    sample = sorted(recent[-4:])[:3]
    return (sum(sample) / len(sample)) * remaining

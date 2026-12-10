#!/usr/bin/env python3
"""Lyric prep for tools/gen_song.py: fix the lyric text so the cursor gets what you meant, optionally stamp every
line on a bar grid (BPM given, read from the style, or measured from a reference track), then show exactly what the cursor
will see (gen_song.read_lyrics + vae/lyric_marks.song_ids: the same code generation runs).

Why: vae.data.romanise keeps only a-z and ' (+ CJK via uroman) and drops everything else WITHOUT a warning, as in training:
  "24/7 & you" -> "you", "Route 66" -> "route", "(x2)" -> sung "x", a plain "Chorus:" line -> sung "chorus",
  Cyrillic / Greek / Thai / Arabic / Hebrew lines -> no letters at all (the line silently disappears from the cursor).
And timed mode hard-forces stamps: a line whose stamp gap is shorter than its singing gets its tail skipped (a made-up 4.5 s
grid skipped 120-155 of 371 letters), so stamps should come from the syllables and the tempo, not from a fixed step.

fixes (each logged; --no-fix = report only):
  numbers   English words on Latin lines (--lang eng, default), Chinese numerals on CJK lines (read by lyric_marks.EXTRA);
            years (1999 -> nineteen ninety nine, 二零二六), times (3:30), 24/7, 1st, 90s, $5, 50 %, 3.5, 1,000
  symbols   & + @ % ; spaced dashes ( - / – / — ) -> comma (= a PAUSE mark)
  headers   plain "Chorus:", "Verse 2", "(Bridge)", "副歌" lines -> [Chorus] marks (kept with gen_song --suno-marks, else dropped)
  repeats   "line (x2)" -> the line twice; a bare "(x2)" -> the block above repeated; "[Chorus x2]" -> its section twice
  sections  an empty "[Chorus]" (header with no lines) -> the lines of the earlier section of that name
            (repeats / sections only for untimed input or with --bpm / --ref, which re-stamp everything)
  scripts   letters romanise would drop (Cyrillic, Greek, Thai, ...) -> --translit transliterates them with uroman
            (out of distribution: training dropped those songs' letters too), else they are reported as errors

timestamps (replace any given ones):
  --bpm B [--beats-per-bar 4]   bar grid. Each line gets the smallest of 1 / 2 / 3 / 4 / 6 / 8 bars that holds its estimated singing
            (syllables x 0.30 s + mark pauses + a line-break breath, x --slack; --bar-choices; 0.30 s and the mark pauses are the YRC medians
            in vae/lyric_marks.py) and starts on a bar line. Intro = --intro-bars (default: the multiple of 4 bars closest to
            15 s, training's 13-17 s); instrumental headers ([Interlude] [Solo] [Instrumental] [Breakdown] [Drop]) add
            --break-bars; every other section change adds --section-gap-bars. No BPM given: "120 bpm" in --style is used.
  --ref AUDIO   measure BPM (+ beat phase, + downbeats if beat_this is installed, else librosa beats) from a track and use
            that grid. The model has NO tempo input and the seed fixes the tempo (same seed = same tempo across prompt changes,
            2026-12-07), so the reference that matches is an earlier UNTIMED output of the seed you will generate with.
  --ref-cursor gen.json   stamp each line where an earlier UNTIMED run of the SAME seed actually sang it (its cursor t_in),
            snapped to the bar when --bpm / --ref gives one. The surest option: it copies the seed's own intro and pace
            instead of imposing one, so timed mode has nothing to force (a grid whose intro is shorter than the model's
            own jumps the cursor past whole lines: 203 of 371 letters skipped on a 144 bpm grid with a 13 s intro).
  --fit-dur SEC   grid only: stretch the per-line slots so the lyrics span SEC (minus --outro) instead of packing them.
  --retime  no tempo: lines placed back to back from the estimates (seconds, not bars).
checks: per-line cursor preview and time estimate; lines with no letters; very long lines; given stamps whose gaps are
  shorter than the estimated singing; prompt tokens vs the 1536 cut (the prompt is truncated but the cursor keeps every
  letter); a suggested --dur (last stamp + an outro, or training's ~2.2 lyric letters per song second when untimed).

usage: python tools/lyric_prep.py song.txt [--out song.lrc] [--bpm 96 | --ref earlier_seed0.flac | --retime]
       [--lang eng] [--translit] [--title T --style S]          then: gen_song.py --lyrics song.lrc <printed flags>
"""
import argparse, math, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from vae.data import romanise, L2I  # noqa: E402
from vae import lyric_marks as LM  # noqa: E402
from vae.cursor_lm import PAUSE, STOP, HOLD, BREAK, OPEN, CLOSE, STANZA  # noqa: E402
from vae.align_words import SPACE  # noqa: E402
from vae import song_prompt as SP  # noqa: E402

LRC = re.compile(r"\[(\d+):(\d+)(?:[.:](\d+))?\]")
LRC_ID = re.compile(r"^\[(ti|ar|al|au|by|re|ve|length|offset|la|lang)\s*:.*\]$", re.I)
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
HAN = re.compile(r"[㐀-䶿一-鿿]")
MARK_NAME = {PAUSE: ", ", STOP: ". ", HOLD: "~", BREAK: " / ", OPEN: "(", CLOSE: ")", SPACE: " "}
I2L = {i: c for c, i in L2I.items()}
MARK_SEC = {PAUSE: 0.63, STOP: 0.55, HOLD: 2.11, BREAK: 1.21, STANZA: 6.0}   # median start -> next start (lyric_marks.py docstring;
#                                                                              STANZA = the stanza rule's silence, >= 6 s)
SYL_SEC, INTRO, OUTRO, LETTERS_PER_SEC, MAX_TOK = 0.30, 15.0, 20.0, 2.2, 1536   # suno94k: 300-420 letters -> median 162 s
SECTIONS = (r"intro|verse|pre[- ]?chorus|chorus|post[- ]?chorus|bridge|hook|refrain|outro|interlude|breakdown|drop|"
            r"instrumental|solo|final chorus|ending")
INSTRUMENTAL = re.compile(r"interlude|solo|instrumental|breakdown|drop|break\b", re.I)
HEADER = re.compile(rf"^[\(\[]?\s*((?:{SECTIONS})(?:\s*\d+)?)\s*(?:[x×]\s*(\d+))?\s*[\)\]]?\s*:?\s*$", re.I)
CN_HEADER = {"前奏": "Intro", "主歌": "Verse", "副歌": "Chorus", "间奏": "Interlude", "間奏": "Interlude", "桥段": "Bridge",
             "橋段": "Bridge", "尾奏": "Outro", "结尾": "Outro", "結尾": "Outro", "导歌": "Pre-Chorus", "预副歌": "Pre-Chorus"}
REPEAT_TAIL = re.compile(r"\s+[\(\[]?\s*(?:[x×]\s*(\d{1,2})|(\d{1,2})\s*[x×])\s*[\)\]]?\s*$", re.I)
REPEAT_ALONE = re.compile(r"^[\(\[]?\s*(?:repeat\s*)?(?:[x×]\s*(\d{1,2})|(\d{1,2})\s*[x×])\s*[\)\]]?$", re.I)

# ---------------------------------------------------------------- numbers
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def en(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en(n % 100))
    for v, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= v: return en(n // v) + " " + name + ("" if n % v == 0 else " " + en(n % v))


def en_year(n):
    if 2000 <= n <= 2009 or n % 1000 == 0: return en(n)
    hi, lo = divmod(n, 100)
    return en(hi) + " " + ("hundred" if lo == 0 else ("oh " + ONES[lo] if lo < 10 else en(lo)))


def en_ordinal(n):
    w = en(n).split(); last = w[-1]
    irr = dict(one="first", two="second", three="third", five="fifth", eight="eighth", nine="ninth", twelve="twelfth")
    w[-1] = irr.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th"); return " ".join(w)


def en_decade(d):
    w = (en_year(int(d)) if len(d) == 4 else en(int(d))).split()
    w[-1] = w[-1][:-1] + "ies" if w[-1].endswith("y") else w[-1] + "s"; return " ".join(w)


CN = "零一二三四五六七八九"


def cn(n):
    if n < 10: return CN[n]
    if n < 20: return "十" + (CN[n % 10] if n % 10 else "")
    for v, u, z in ((10 ** 8, "亿", 10 ** 7), (10 ** 4, "万", 1000)):
        if n >= v: return cn(n // v) + u + ((("零" if n % v < z else "") + cn(n % v)) if n % v else "")
    out, zero = "", False
    for v, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // v % 10
        if d: out += ("零" if zero else "") + CN[d] + u; zero = False
        elif out: zero = True
    return out


def numbers_en(s):
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                                                    # 1,000,000
    s = re.sub(r"\$\s*(\d+)", lambda m: en(int(m.group(1))) + (" dollar" if m.group(1) == "1" else " dollars"), s)
    s = re.sub(r"(\d+)\s*%", lambda m: en(int(m.group(1))) + " percent", s)
    s = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: en(int(m.group(1))) + (" o'clock" if m.group(2) == "00" else " " + (
        "oh " + ONES[int(m.group(2))] if int(m.group(2)) < 10 else en(int(m.group(2))))), s)       # 3:30
    s = re.sub(r"\b(\d+)/(\d+)\b", lambda m: en(int(m.group(1))) + " " + en(int(m.group(2))), s)    # 24/7
    s = re.sub(r"\b(\d+)\.(\d+)\b", lambda m: en(int(m.group(1))) + " point " + " ".join(ONES[int(c)] for c in m.group(2)), s)
    s = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: en_ordinal(int(m.group(1))), s, flags=re.I)
    s = re.sub(r"'?\b(\d{2}|\d{4})'?s\b", lambda m: en_decade(m.group(1)), s)                     # 90s, 1980s
    s = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b", lambda m: en_year(int(m.group(1))), s)                # years
    return re.sub(r"\d+", lambda m: en(int(m.group(0))) if len(m.group(0)) < 13 else " ".join(ONES[int(c)] for c in m.group(0)), s)


def numbers_cn(s):
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"(\d+)\s*%", lambda m: "百分之" + cn(int(m.group(1))), s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: cn(int(m.group(1))) + "点" + "".join(CN[int(c)] for c in m.group(2)), s)
    s = re.sub(r"\d{4}(?=\s*年)|(?<!\d)(?:19|20)\d\d(?!\d)", lambda m: "".join(CN[int(c)] for c in m.group(0)), s)  # years
    s = re.sub(r"0\d+|\d{13,}", lambda m: "".join(CN[int(c)] for c in m.group(0)), s)          # phone-like: digit by digit
    return re.sub(r"\d+", lambda m: cn(int(m.group(0))), s)


def symbols(s, cjk):
    s = re.sub(r"\s+[-–—―]+\s+|\s*[–—―]+\s*", ", ", s)                                           # spaced dash / em dash -> pause
    if cjk: return s.replace("&", "和").replace("+", "加")
    for a, b in (("&", " and "), ("+", " plus "), ("@", " at "), ("%", " percent")): s = s.replace(a, b)
    return " ".join(s.split())


def lost_chars(s):
    """letters / digits of s that produce no cursor letters (romanise drops them and lyric_marks.EXTRA does not add them)"""
    return sorted({c for c in s if unicodedata.category(c)[0] in "LN" and c not in LM.EXTRA and not romanise(c)})


# ---------------------------------------------------------------- parse / fix
def parse(text):
    """-> entries: dict(kind=tag|header|line|blank|repeat, ...); line: stamps [str], body; header: body (name), n (x repeat)"""
    out = []
    for raw in text.splitlines():
        l = raw.strip(); st = []
        while (m := LRC.match(l)): st.append(m.group(0)); l = l[m.end():].strip()
        if not l and not st: out.append(dict(kind="blank")); continue
        if st: out.append(dict(kind="line", stamps=st, body=l)); continue
        if LRC_ID.match(l): out.append(dict(kind="tag", body=l)); continue
        if (m := REPEAT_ALONE.match(l)): out.append(dict(kind="repeat", n=int(m.group(1) or m.group(2)), body=l)); continue
        if (h := HEADER.match(l)):
            out.append(dict(kind="header", body=" ".join(w.capitalize() for w in h.group(1).split()), n=int(h.group(2) or 1), raw=l)); continue
        if (hc := l.strip("[]【】()（）:： ")) in CN_HEADER: out.append(dict(kind="header", body=CN_HEADER[hc], n=1, raw=l)); continue
        if l.startswith("[") and l.endswith("]"): out.append(dict(kind="header", body=l[1:-1].strip(), n=1, raw=l)); continue
        out.append(dict(kind="line", stamps=[], body=l))
    return out


def fix_text(entries, a, log, expand):
    ur = None
    for e in entries:
        if e["kind"] == "header" and e["raw"] != f"[{e['body']}]":
            log.append(f"header   {e['raw']!r} -> [{e['body']}]" + (f" x{e['n']}" if e["n"] > 1 else ""))
        if e["kind"] != "line": continue
        s0 = s = e["body"]
        if (m := REPEAT_TAIL.search(s)):
            s = s[:m.start()]
            if expand: e["rep"] = int(m.group(1) or m.group(2))
            else: log.append(f"repeat   {s0!r}: marker removed, NOT expanded (stamped lyrics: copy and stamp the line yourself, or --bpm)")
        cjk = bool(CJK.search(s))
        s = symbols(s, cjk)
        if re.search(r"\d", s):
            if HAN.search(s) or (cjk and not re.search(r"[A-Za-z]", s)): s = numbers_cn(s)
            elif a.lang in ("", "eng"): s = numbers_en(s)
            else: log.append(f"WARN     {s0!r}: digits are dropped and --lang {a.lang} has no converter here: spell them out")
        if lost_chars(s) and a.translit:
            if ur is None:
                import uroman; ur = uroman.Uroman()
            s = re.sub(r"\S+", lambda m: ur.romanize_string(m.group(0)) if lost_chars(m.group(0)) else m.group(0), s)
        if s != s0: log.append(f"fix      {s0!r} -> {s!r}" + (f"  (x{e['rep']})" if e.get("rep", 1) > 1 else ""))
        e["body"] = s
    return expand_structure(entries, log) if expand else entries


def expand_structure(entries, log):
    """line repeats, bare (x2) block repeats, [Chorus x2] section repeats, empty [Chorus] -> earlier chorus lines"""
    out = []
    for e in entries:
        if e["kind"] == "line": out += [dict(e, rep=1) for _ in range(e.get("rep", 1))]
        elif e["kind"] == "repeat":
            k = len(out)
            while k and out[k - 1]["kind"] in ("line", "blank"): k -= 1
            blk = [x for x in out[k:] if x["kind"] == "line"]
            if blk: out += [dict(x) for x in blk] * (e["n"] - 1); log.append(f"repeat   {e['body']!r} -> the {len(blk)} lines above x{e['n']}")
            else: log.append(f"WARN     {e['body']!r}: nothing above to repeat, dropped")
        else: out.append(e)
    sec, i, res = {}, 0, []                                              # split into sections at headers
    while i < len(out):
        e = out[i]; res.append(e); i += 1
        if e["kind"] != "header": continue
        j = i
        while j < len(out) and out[j]["kind"] != "header": j += 1
        body = [x for x in out[i:j] if x["kind"] == "line"]; key = re.sub(r"^(final|last)\s+|\s*\d+$", "", e["body"], flags=re.I).lower()
        if not body and key in sec and not INSTRUMENTAL.search(key) and key not in ("intro", "outro"):
            body = sec[key]; log.append(f"section  [{e['body']}] was empty -> {len(body)} lines copied from the earlier [{key.title()}]")
            res += [dict(x) for x in body]
        else:
            res += out[i:j]
            if body: sec.setdefault(key, body)
        if e["n"] > 1 and body:
            res += [dict(x) for x in body] * (e["n"] - 1); log.append(f"repeat   [{e['body']} x{e['n']}] -> its {len(body)} lines x{e['n']}")
        i = j
    return res


def render(entries):
    out = []
    for e in entries:
        if e["kind"] == "blank": out.append("")
        elif e["kind"] == "tag": out.append(e["body"])
        elif e["kind"] == "header": out.append(f"[{e['body']}]")
        elif e["kind"] == "line": out.append("".join(e.get("stamps") or []) + e["body"])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


# ---------------------------------------------------------------- timing
def syllables(text):
    """romanised words -> syllables: CJK = one per word (romanise gives one per character), else vowel groups (min 1)"""
    cjk = bool(CJK.search(text)); n = 0
    for w in romanise(re.sub(r"\[[^\]]*\]", " ", text)).split():
        n += 1 if cjk else max(1, len(re.findall(r"[aeiouy]+", w[:-1] if len(w) > 3 and w.endswith("e") else w)))
    return n


def sing_sec(text):
    """estimated singing time of one line, without the line-break breath"""
    ids, _ = LM.song_ids([re.sub(r"\[[^\]]*\]", " ", text)])
    return syllables(text) * SYL_SEC + sum(MARK_SEC.get(i, 0.0) for i in ids)


def measure_tempo(path):
    """-> bpm, first beat (s), bar phase (s, first downbeat; None without beat_this), source"""
    try:                                                                  # beat_this (CPJKU 2024): beats + downbeats
        from beat_this.inference import File2Beats
        beats, downs = File2Beats(device="cuda" if __import__("torch").cuda.is_available() else "cpu", dbn=False)(str(path))
        ibi = float(__import__("numpy").median(__import__("numpy").diff(beats)))
        return 60.0 / ibi, float(beats[0]), float(downs[0]) if len(downs) else None, "beat_this"
    except ImportError: pass
    import librosa, numpy as np
    y, sr = librosa.load(str(path), sr=22050, mono=True, duration=180.0)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    ibi = float(np.median(np.diff(beats))) if len(beats) > 2 else 60.0 / float(np.atleast_1d(tempo)[0])
    return 60.0 / ibi, float(beats[0]) if len(beats) else 0.0, None, "librosa"


def stamp_grid(entries, a, log, bpm, phase):
    """every line on a bar line: smallest of 1/2/4/8 bars that holds its singing; intro / section gaps / instrumental breaks"""
    bar = 60.0 / bpm * a.beats_per_bar
    intro = a.intro_bars if a.intro_bars >= 0 else max(4, 4 * round(INTRO / bar / 4))
    slots = []                                                            # (entry or None for a gap, bars)
    first = True; prev_sec = None
    for e in entries:
        if e["kind"] == "header":
            if INSTRUMENTAL.search(e["body"]) and not first: slots.append((None, a.break_bars))
            elif not first and e["body"] != prev_sec and a.section_gap_bars: slots.append((None, a.section_gap_bars))
            prev_sec = e["body"]; continue
        if e["kind"] != "line": continue
        need = a.slack * (sing_sec(e["body"]) + MARK_SEC[BREAK])
        slots.append((e, next((n for n in a.bar_choices if n * bar >= need), math.ceil(need / bar)))); first = False
    fit = ""
    if a.fit_dur > 0 and slots:                                           # stretch the line slots to span --fit-dur
        have = intro + sum(n for _, n in slots)
        want = max(1, int(round((a.fit_dur - a.outro - phase) / bar)))
        if want > have:
            lines_i = [i for i, (e, _) in enumerate(slots) if e is not None]
            add = want - have
            for k, i in enumerate(lines_i):                               # spread the surplus bars over the lines
                slots[i] = (slots[i][0], slots[i][1] + add // len(lines_i) + (1 if k < add % len(lines_i) else 0))
            fit = f"; fitted to --fit-dur {a.fit_dur:.0f} s (+{add} bars over {len(lines_i)} lines)"
        else: fit = f"; --fit-dur {a.fit_dur:.0f} s is shorter than the lyrics need ({(have * bar + phase):.0f} s), not fitted"
    b = intro; used = []
    for e, n in slots:
        if e is not None: e["stamps"] = [SP.ts(phase + b * bar)]; used.append(n)
        b += n
    from collections import Counter
    log.append(f"grid     {bpm:.1f} bpm, {a.beats_per_bar}/4, bar {bar:.2f} s, first downbeat {phase:.2f} s, intro {intro} bars "
               f"({intro * bar:.1f} s); bars per line {dict(sorted(Counter(used).items()))}{fit}; last line ends at "
               f"{SP.ts(phase + b * bar)}")
    return phase + b * bar


def stamp_cursor(entries, a, log, js, bpm=0.0, phase=0.0):
    """stamps from an earlier UNTIMED run's own cursor (gen.json "sung": t_in per line), snapped to the beat if a tempo is
    known: keeps that seed's intro and pace instead of imposing a grid, so timed mode has nothing to force."""
    import json as _json
    sung = _json.load(open(js))["songs"][0]["sung"]
    src = [l for l in sung if l.get("t_in") is not None]
    lines = [e for e in entries if e["kind"] == "line"]
    if len(src) < len(lines):
        log.append(f"WARN     --ref-cursor has {len(src)} sung lines for {len(lines)} lyric lines: the probe never reached the rest "
                   f"(generate the probe with a longer --dur); the extra lines keep the probe's last pace")
    bar = 60.0 / bpm * a.beats_per_bar if bpm else 0.0
    want = []                                                             # when the probe sang each line
    for k, l in enumerate(src):
        if k == 0 and l["t_in"] == 0.0 and l.get("t_out"):                # line 1: the cursor sits on it from block 0
            want.append(max(0.0, l["t_out"] - sing_sec(l["text"])))       # so work back from when it left the line
        else: want.append(l["t_in"])
    pace = (want[-1] - want[0]) / (len(want) - 1) if len(want) > 1 else None
    t_prev, moved = None, []
    for k, e in enumerate(lines):
        t = want[k] if k < len(want) else (t_prev + (pace or 4.3))
        t = max(t - a.lead_in, 0.0)
        if bar: t = phase + round((t - phase) / bar) * bar                 # snap to the nearest bar line
        if t_prev is not None and t <= t_prev: t = t_prev + (bar or 1.0)
        moved.append(abs(t - (want[k] if k < len(want) else t)))
        e["stamps"] = [SP.ts(t)]; t_prev = t
    end = t_prev + (sing_sec(lines[-1]["body"]) if lines else 0.0)
    log.append(f"cursor   stamps from {js}: {len(src)} probe lines, lead-in {a.lead_in:.1f} s"
               + (f", snapped to the {bar:.2f} s bar of {bpm:.1f} bpm (moved {max(moved):.2f} s at most)" if bar else "")
               + f"; first line {SP.ts(float(lines[0]['stamps'][0][1:3]) * 60 + float(lines[0]['stamps'][0][4:8])) if lines else '-'}"
                 f", last line ends at {SP.ts(end)}")
    return end


def stamp_free(entries, a, log):
    t = INTRO
    for e in entries:
        if e["kind"] == "line": e["stamps"] = [SP.ts(t)]; t += a.slack * (sing_sec(e["body"]) + MARK_SEC[BREAK])
    log.append(f"retime   lines back to back from {INTRO:.0f} s, x{a.slack} slack, last line ends at {SP.ts(t)}")
    return t


def show_ids(ids):
    return "".join(MARK_NAME.get(i, I2L.get(i, f"#{i}")) for i in ids)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lyrics"); ap.add_argument("--out", default="", help="output lyrics (default <stem>.clean.lrc / .clean<ext>)")
    ap.add_argument("--lang", default="eng", help="ISO 639-3 of the Latin-script lines, for number words (only eng converts)")
    ap.add_argument("--translit", action="store_true", help="transliterate letters the cursor would drop (Cyrillic, Greek, Thai...) with uroman")
    ap.add_argument("--no-fix", action="store_true", help="report only, write nothing")
    ap.add_argument("--bpm", type=float, default=0.0, help="stamp the lines on a bar grid at this tempo")
    ap.add_argument("--ref", default="", help="audio: take bpm + beat phase from it (best: an earlier untimed output of the same seed)")
    ap.add_argument("--retime", action="store_true", help="no tempo: stamp the lines back to back from the estimates")
    ap.add_argument("--ref-cursor", default="", help="gen.json of an earlier UNTIMED run of the SAME seed: stamp every line at the "
                    "time its cursor actually entered that line (snapped to the --bpm / --ref bar if one is known). Keeps that "
                    "seed's own intro and pace, so timed mode has nothing to force; the probe must be long enough to sing them all")
    ap.add_argument("--lead-in", type=float, default=0.3, help="--ref-cursor: stamp each line this many s before the probe sang it")
    ap.add_argument("--fit-dur", type=float, default=0.0, help="--bpm / --ref grid: stretch the per-line bar slots so the lyrics "
                    "span this many seconds (minus --outro) instead of being packed back to back")
    ap.add_argument("--outro", type=float, default=OUTRO, help="seconds kept after the last line for --fit-dur and the suggested --dur")
    ap.add_argument("--beats-per-bar", type=int, default=4); ap.add_argument("--intro-bars", type=int, default=-1)
    ap.add_argument("--break-bars", type=int, default=8, help="bars for an [Interlude] / [Solo] / [Instrumental] header")
    ap.add_argument("--section-gap-bars", type=int, default=0, help="bars added at every other section change")
    ap.add_argument("--slack", type=float, default=1.0, help="estimated singing time x this before choosing the bar count "
                    "(1.0: a typical line + breath ~4.4 s, = training's median 4.3 s between line starts)")
    ap.add_argument("--bar-choices", type=lambda x: [int(v) for v in x.split(",")], default=[1, 2, 3, 4, 6, 8],
                    help="allowed bars per line, smallest that fits wins (e.g. 1,2,4,8 for strict power-of-two phrasing)")
    ap.add_argument("--long", type=int, default=70, help="warn for lines with more cursor letters than this")
    ap.add_argument("--title", default=""); ap.add_argument("--style", default=""); ap.add_argument("--artist", default="")
    ap.add_argument("--quiet", action="store_true", help="no per-line preview")
    a = ap.parse_args()
    import gen_song as GS                                                # the generator's own parser (imports torch: ~2 s)

    src = Path(a.lyrics); log = []
    entries = parse(src.read_text(encoding="utf-8"))
    given_ts = any(e.get("stamps") for e in entries if e["kind"] == "line")
    bpm, phase, tempo_src = a.bpm, 0.0, "--bpm"
    if not bpm and (m := re.search(r"(\d{2,3})\s*bpm", a.style, re.I)): bpm, tempo_src = float(m.group(1)), "--style"
    if a.ref:
        bpm, b0, down, tempo_src = measure_tempo(a.ref)
        phase = down if down is not None else b0
        log.append(f"tempo    {a.ref}: {bpm:.1f} bpm ({tempo_src}; half / double {bpm / 2:.0f} / {bpm * 2:.0f} if it sounds off), "
                   f"{'first downbeat' if down is not None else 'first beat (no downbeats: bar phase assumed)'} {phase:.2f} s")
    restamp = bool(bpm) or a.retime or bool(a.ref_cursor)
    if not a.no_fix: entries = fix_text(entries, a, log, expand=restamp or not given_ts)
    end = None
    if a.ref_cursor: end = stamp_cursor(entries, a, log, a.ref_cursor, bpm, phase)
    elif bpm: end = stamp_grid(entries, a, log, bpm, phase)
    elif a.retime: end = stamp_free(entries, a, log)
    out = Path(a.out) if a.out else src.with_name(src.stem + ".clean" + (".lrc" if restamp else src.suffix))
    dst = Path("/tmp") / (src.stem + ".lint" + src.suffix) if a.no_fix else out
    dst.write_text(render(entries), encoding="utf-8")

    lines, marks, lstanza = GS.read_lyrics(str(dst), with_marks=True)
    cur = [(t, " ".join(re.sub(r"\[[^\]]*\]", " ", x).split()) or x) for t, x in lines]   # = gen_song --suno-marks
    ids, _ = LM.song_ids([x for _, x in cur], stanza=lstanza)
    timed = bool(cur) and all(t is not None for t, _ in cur)
    print(f"== {src}  ->  {dst}{'  (report only)' if a.no_fix else ''}")
    for l in log: print("  " + l)
    print(f"\n  {'#':>3} {'stamp':>7} {'sing':>5} {'let':>4}  cursor letters (, pause  . stop  ~ hold  ( ) brackets)")
    errors, warns, total = [], [], INTRO
    for k, (t, x) in enumerate(cur):
        li, _ = LM.song_ids([x]); nlet = sum(1 for i in li if i in I2L and i != SPACE); est = sing_sec(x)
        total += est + MARK_SEC[BREAK]; lost = lost_chars(x)
        if not li: errors.append(f"line {k + 1} {x!r}: NO cursor letters -> skipped" + (f" (drops {''.join(lost)}: --translit)" if lost else ""))
        elif lost: warns.append(f"line {k + 1}: dropped characters {''.join(lost)}")
        if HEADER.match(x): warns.append(f"line {k + 1} {x!r} looks like a section header but will be SUNG")
        if nlet > a.long: warns.append(f"line {k + 1}: {nlet} letters, long for one line (training: ~4.3 s between line starts) -> split at a comma?")
        if timed and k + 1 < len(cur) and (gap := cur[k + 1][0] - t) < est:
            warns.append(f"line {k + 1}: {gap:.1f} s to the next stamp, ~{est:.1f} s to sing -> timed mode skips ~{int(nlet * (1 - gap / est))} "
                         f"letters of it (--bpm / --retime, or gen_song --no-ts)")
        if not a.quiet: print(f"  {k + 1:>3} {(f'{t:6.1f}s' if t is not None else '      -'):>7} {est:4.1f}s {nlet:>4}  {show_ids(li)}")
    if marks: print(f"\n  prompt marks (gen_song --suno-marks): {', '.join(m for _, m in marks)}")
    nlet = sum(1 for i in ids if i in I2L and i != SPACE)
    plines = [(t if t is not None else float(i), x) for i, (t, x) in enumerate(lines)]
    ntok = len(SP.encode(SP.build(dict(title=a.title, artists=a.artist, style=a.style), plines, 200.0, None,
                                  p_ts=0.0 if timed else 1.0, marks=marks or ())))
    if ntok > MAX_TOK: errors.append(f"prompt = {ntok} tokens > {MAX_TOK}: gen_song cuts the prompt but the cursor keeps all {nlet} letters "
                                     f"(prompt and cursor disagree) -> shorten the lyrics")
    if timed: dur = (end if end is not None else max(t for t, _ in cur) + 5.0) + a.outro
    else: dur = max(60.0, min(300.0, nlet / LETTERS_PER_SEC))
    print(f"\n  {len(cur)} sung lines, {nlet} cursor letters, prompt {ntok}/{MAX_TOK} tokens, est. singing {total - INTRO:.0f} s")
    print(f"  suggested --dur {dur:.0f} " + ("(last line end + 20 s outro; nothing stops the song, a longer --dur adds a quiet tail)"
                                             if timed else f"(untimed: training has ~{LETTERS_PER_SEC} lyric letters per song second)"))
    if bpm: print(f"  tempo is a hint the model cannot read: generate with the seed whose untimed output measured {bpm:.0f} bpm "
                  f"({'that is --ref' if a.ref else 'check with --ref on it'}), else expect skips where it sings slower than the grid")
    for w in warns: print("  WARN  " + w)
    for e in errors: print("  ERROR " + e)
    if not a.no_fix:
        flags = (["--suno-marks"] if marks else []) + [f"--dur {dur:.0f}"] + ([] if timed else ["--no-dur"])
        print(f"\n  gen_song.py --lyrics {out} {' '.join(flags)}" + (f" --title {a.title!r}" if a.title else "") + (f" --style {a.style!r}" if a.style else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

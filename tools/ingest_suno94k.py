#!/usr/bin/env python3
"""suno94k -> precompute rows (user 2026-11-17: "there should be suno dataset ... this kind of caption style is our target").

Why: the 2.9M real songs have no style caption; suno94k is the only source with one (Suno's tag line, e.g.
"surf rock, cool harmonies, wistful, fun, energetic, 1960s"), plus section / performance directives inside the lyrics
([verse], [male tenor vocals], [electric guitar solo]). Training on it teaches the prompt STYLE; the user's call is that it
generalises to real songs, so nothing is captioned on the real corpus.

in : data/meta/suno94k/shard-*.jsonl      (title, caption, lyrics, duration, model_name, shard)
     data/lyric_align/fa/shard-*.jsonl    (MMS forced alignment: per-line start / end / score, 93,001 songs)
     data/yue2_corpus/suno94k/shard-*.audio/<id>.opus
out: one jsonl of rows in the shape tools/precompute_msvae_full.py --rows wants (same keys as the clean index plus
     style / marks):
       id ("su" + uuid), source, audio_path, duration, sr, split, lang, title, lyric_kind, flags, style, fa_score,
       lines  [{t0, t1, text}]   sung lines only, inline [directives] stripped -> MMS letters / cursor
       marks  [[t0, "[verse]"]]  bracket lines in lyric order, t0 = the next sung line (prompt text only, no letters)
     lyric_kind: timed (cursor) | instrumental (no lyrics: cursor END) | untimed (FA score < --min-score: NULL cursor).
     is_live / artists / album are left out (Suno has none; writing "is_live: false" on every Suno song would make it a
     tell for Suno audio).
usage: venvs/clean_extra python -I tools/ingest_suno94k.py [--limit N] [--out ...]
"""
import argparse, glob, hashlib, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
META = ROOT / "data/meta/suno94k"
FA = ROOT / "data/lyric_align/fa"
AUDIO = ROOT / "data/yue2_corpus/suno94k"
BRACKET_LINE = re.compile(r"^\s*\[([^\]]*)\]\s*$")
INLINE = re.compile(r"\[[^\]]*\]")
# some songs write the section label as plain text ("verse:", "Chorus 2", "(припев)"): it is not sung, so it must not get
# cursor letters. Normalised to the bracket form so every Suno prompt uses one style.
SECTION_WORDS = r"""verse|chorus|pre.?chorus|post.?chorus|bridge|intro|outro|hook|refrain|drop|break(?:down)?|build(?:\s*up)?|
interlude|instrumental|solo|ad.?libs?|vamp|coda|final\s+chorus|end(?:ing)?|tag|verso|estribillo|puente|coro|
refrao|refr[ãa]o|ponte|couplet|pont|strophe|refrain|strophe|kehrvers|[кк]уплет|припев|бридж|проигрыш|
主歌|副歌|桥段|间奏|前奏|尾奏|间奏|サビ|イントロ|アウトロ"""
LABEL_LINE = re.compile(r"^[\s\[\(\*\-_]*(?:" + SECTION_WORDS.replace("\n", "") + r")\s*\d{0,2}[\s\]\)\*\-_]*:?\s*$", re.I)
JUNK_LINE = re.compile(r"^(text|lyrics?|song|title|style|prompt)\s*:?\s*$", re.I)


def norm(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def split_of(i):
    h = int(hashlib.md5(("suno" + i).encode()).hexdigest()[:8], 16) % 1000
    return "dev" if h < 5 else ("test" if h < 10 else "train")


def build_lines(lyrics, fa_lines):
    """walk the original lyric in order: bracket-only lines -> marks, other non-empty lines -> the next FA line (which keeps
    the lyric order). Returns (lines, marks, n_miss): a mark takes the t0 of the next sung line."""
    lines, marks, pend, k, miss = [], [], [], 0, 0
    for raw in (lyrics or "").splitlines():
        t = norm(raw)
        if not t: continue
        if BRACKET_LINE.match(t):
            pend.append(t); continue
        if k >= len(fa_lines): miss += 1; continue
        f = fa_lines[k]; k += 1                                     # FA kept the lyric order: plain lines consume one FA line
        if norm(f.get("text")) != t: miss += 1
        if LABEL_LINE.match(t):                                     # unbracketed section label: a mark, never sung
            pend.append("[" + t.strip("[]()*-_ :").lower() + "]"); continue
        if JUNK_LINE.match(t): continue                             # stray "text" / "lyrics" header
        t0, t1 = f.get("start"), f.get("end")
        if t0 is None or t1 is None or t1 < t0: continue
        for p in pend: marks.append([round(float(t0), 2), p])
        pend = []
        cur = norm(INLINE.sub(" ", t))                              # "... [falsetto ad-lib]" -> no letters for the directive
        lines.append(dict(t0=round(float(t0), 2), t1=round(float(t1), 2), text=cur or t, prompt=t if cur != t else None))
    if pend and lines: marks.extend([[lines[-1]["t1"], p] for p in pend])     # trailing [outro] directives
    elif pend: marks.extend([[0.0, p] for p in pend])
    return lines, marks, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/real_corpus/suno/suno94k_rows.jsonl"))
    ap.add_argument("--lid", default=str(ROOT / "models/lid/lid218e.bin"))
    ap.add_argument("--min-score", type=float, default=0.05, help="FA score below this: lyric_kind untimed (no cursor)")
    ap.add_argument("--min-dur", type=float, default=20.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-lid", action="store_true")
    a = ap.parse_args()

    fa = {}
    for p in sorted(glob.glob(str(FA / "shard-*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            d = json.loads(l); fa[d["id"]] = d
    print(f"FA: {len(fa)} songs", flush=True)

    lid = None
    if not a.no_lid:
        import fasttext; lid = fasttext.load_model(a.lid)
    from build_clean_index import lang_of

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    n = kept = 0
    st = dict(no_fa=0, no_audio=0, short=0, inst=0, untimed=0, timed=0, miss_lines=0, no_style=0)
    langs, hours = {}, 0.0
    with open(tmp, "w", encoding="utf-8") as w:
        for p in sorted(glob.glob(str(META / "shard-*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                m = json.loads(l); n += 1
                d = fa.get(m["id"])
                if d is None: st["no_fa"] += 1; continue
                ap_ = AUDIO / f"shard-{m['shard']:05d}.audio" / f"{m['id']}.opus"
                if not ap_.exists(): st["no_audio"] += 1; continue
                dur = float(m.get("duration") or d.get("duration") or 0)
                if dur < a.min_dur: st["short"] += 1; continue
                lines, marks, miss = build_lines(m.get("lyrics"), d.get("lines") or [])
                st["miss_lines"] += miss
                score = float(d.get("score") or 0.0)
                if not lines: kind = "instrumental"
                elif score < a.min_score: kind = "untimed"
                else: kind = "timed"
                st[{"instrumental": "inst", "untimed": "untimed", "timed": "timed"}[kind]] += 1
                text = " ".join(x["text"] for x in lines)[:3000]
                lang, lp = lang_of(text, lid) if (lid and text) else ("", 0.0)
                style = norm(m.get("caption"))
                if not style: st["no_style"] += 1
                r = dict(id="su" + m["id"], source="suno", audio_path=str(ap_), duration=round(dur, 2), sr=48000,
                         split=split_of(m["id"]), lang=lang, lang_p=lp, title=norm(m.get("title")), style=style,
                         lyric_kind=kind, flags=[], fa_score=round(score, 3), n_lines=len(lines),
                         lines=lines if kind == "timed" else [], marks=marks if kind == "timed" else [],
                         model=m.get("model_name") or "")
                w.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1; hours += dur / 3600; langs[lang] = langs.get(lang, 0) + 1
                if a.limit and kept >= a.limit: break
            if a.limit and kept >= a.limit: break
    os.replace(tmp, out)
    print(f"{n} meta songs -> {kept} rows, {hours:.0f} h -> {out}")
    print(" ", st)
    print("  langs", sorted(langs.items(), key=lambda x: -x[1])[:10])


if __name__ == "__main__":
    main()

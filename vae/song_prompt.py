"""Build a song request with optional metadata, style, section marks and lyrics.
Lines may be plain or timestamped. A mark such as [Verse] precedes the line at its timestamp.
The RWKV chat prefix ends with an empty thinking block. The lyric cursor is encoded separately."""
import random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "tools/RWKV-LM/RWKV-v7/rwkv_vocab_v20230424.txt"
_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        sys.path.insert(0, str(ROOT / "tools/RWKV-LM/RWKV-v5/tokenizer"))
        from rwkv_tokenizer import TRIE_TOKENIZER
        _tok = TRIE_TOKENIZER(str(VOCAB))
    return _tok


def ts(t):
    m, s = divmod(max(0.0, t), 60); return f"[{int(m):02d}:{s:04.1f}]"


REQUESTS = dict(
    eng=["Make a song.", "Write and sing a song.", "Create a song.", "Please make me a song.", "Compose a song with these lyrics.",
         "Generate a song.", "Sing this song.", "Can you make a song for me?", "Produce a full song.", "Make music for these lyrics."],
    cmn=["做一首歌。", "帮我写一首歌。", "生成一首歌曲。", "请为这些歌词作曲并演唱。", "来一首歌吧。", "创作一首歌。", "唱这首歌。"],
    yue=["整一首歌。", "幫我寫首歌。", "唱呢首歌。"],
    jpn=["曲を作って。", "歌を作ってください。", "この歌詞で曲を作って。", "一曲お願いします。", "歌って。"],
    kor=["노래를 만들어 줘.", "이 가사로 노래를 만들어 주세요.", "노래 한 곡 부탁해.", "노래해 줘."],
    spa=["Haz una canción.", "Crea una canción.", "Canta esta canción."],
    fra=["Fais une chanson.", "Crée une chanson.", "Chante cette chanson."],
    deu=["Mach ein Lied.", "Schreib einen Song.", "Sing dieses Lied."],
    ita=["Fai una canzone.", "Canta questa canzone."],
    por=["Faça uma música.", "Cante esta música."],
    rus=["Сделай песню.", "Спой эту песню."],
    tha=["แต่งเพลงให้หน่อย"], vie=["Hãy làm một bài hát."])
THINK = "Assistant: <think></think>"


def request(rng=None, lang=None):
    """training: English half the time, else the song's language (if listed) with p 0.6, else any listed language"""
    if rng is None: return REQUESTS["eng"][0]
    if rng.random() < 0.5: L = "eng"
    elif lang in REQUESTS and rng.random() < 0.6: L = lang
    else: L = rng.choice(sorted(REQUESTS))
    return rng.choice(REQUESTS[L])


def build(meta, lines, dur, rng=None, p_field=0.0, p_ts=0.0, p_lyr_text=0.0, max_chars=6000, req=None, marks=(), p_marks=0.0):
    """meta: dict (title, artists, album, lang, style, is_live); lines: [(t0 seconds relative to the audio start, text)] in
    order; marks: [(t0, "[verse]")] structural / performance marks, interleaved into the lines with no timestamp (a mark at
    the same t0 as a line comes first); dur: seconds; req: request text (None: random in training, "Make a song." otherwise).
    rng None = deterministic (keep everything, timestamps iff p_ts < 1)."""
    keep = (lambda p: True) if rng is None else (lambda p: rng.random() >= p)
    one = lambda v: " ".join(str(v).split())                              # no newlines inside a field
    out = ["User: " + one(req if req is not None else request(rng, meta.get("lang")))]
    for key in ("title", "artists", "album", "lang", "style"):
        v = one(meta.get(key) or "")
        if v and keep(p_field): out.append(f"{key}: {v}")
    if meta.get("is_live") is not None and keep(p_field): out.append(f"is_live: {'true' if meta['is_live'] else 'false'}")
    if meta.get("instrumental") and keep(p_field): out.append("instrumental: true")                # no vocals (cursor END)
    if dur and keep(p_field): out.append(f"dur: {dur:.1f}")
    if lines and keep(p_lyr_text):
        with_ts = (p_ts < 1) if rng is None else rng.random() >= p_ts
        mk = [] if (not marks or not keep(p_marks)) else [(t, 0, one(x)) for t, x in marks]
        rows = sorted(mk + [(t, 1, one(x)) for t, x in lines], key=lambda r: (r[0], r[1]))
        out.append("lines:"); n = sum(len(x) + 1 for x in out)
        for t0, is_line, text in rows:
            row = (f"{ts(t0)} {text}" if with_ts else text) if is_line else text
            if n + len(row) > max_chars: break
            out.append(row); n += len(row) + 1
    return "\n".join(out) + "\n\n" + THINK


def null_prompt(req=None, rng=None, lang=None):
    return "User: " + " ".join((req if req is not None else request(rng, lang)).split()) + "\n\n" + THINK


def encode(text): return tokenizer().encode(text)

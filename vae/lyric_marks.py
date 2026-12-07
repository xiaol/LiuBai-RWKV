"""Phrasing marks in the lyric cursor (user 2026-12-02: songs generated from untimed lyrics run one line into the next with no
breath; the romanised cursor string had lost every line break, punctuation mark and bracket, and the separator between lines
was the same SPACE as between words, timed by the next line's first letter).

classes (median start -> next start, YRC word timing of 1500 songs; plain syllable / word 0.30 s):
  PAUSE   , ， 、 ; ； : ：  and a space between two Han / kana characters (Chinese lyrics write commas as spaces)   0.63 s
  STOP    . ! ? 。 ！ ？                                                                                         0.55 s
  HOLD    ~ ～ 〜 … ..                                                                                           2.11 s
  BREAK   line break                                                                                           1.21 s
  OPEN / CLOSE  ( ) （ ） [ ]: backing vocal / ad-lib inside a line ("Pop~ (pop) Pop~ (hoo hoo~)")
A gap between two words keeps at most one of PAUSE / STOP / HOLD (the longest), ordered CLOSE, pause class, OPEN. Before a
line's first word only OPEN is kept; after its last word CLOSE and HOLD (BREAK follows). Words are
vae.data.romanise(text).split(), so the stored shard letters (ids / st / tab of the precompute) are reused as they are, plus
the characters romanise drops (EXTRA: Chinese numerals etc., timed between their aligned neighbours; ー = HOLD).

timing (training, from the letter starts): a mark after word k sits at min(next letter, max(last letter of k + 0.1 s,
first letter of k + 0.35 s)), BREAK the same with 0.6 s: the cursor passes the mark when the word is done and waits on it
through the gap; OPEN takes the start of the word after it. Gaps without a mark keep SPACE, timed by the next letter as before.
"""
import re, unicodedata
import numpy as np
from .data import roman_char, encode_text
from .cursor_lm import PAUSE, STOP, HOLD, BREAK, OPEN, CLOSE
from .align_words import SPACE

CJK_ALL = "぀-ヿ㐀-䶿一-鿿가-힯"                           # = vae.data.romanise's CJK classes
TOK = re.compile(rf"(\s+)|([{CJK_ALL}])|([^\s{CJK_ALL}]+)")
SPACE_PAUSE = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")              # Han / kana: a space between two of them is a comma (not Hangul)
RANK = {PAUSE: 1, STOP: 2, HOLD: 3}
# characters vae.data.romanise drops (uroman gives digits: numerals and their financial forms, which also cover common words
# such as 陌生 / 收拾; 2026-12-02 scan: 40 kinds, 1.6 % of CJK characters). Mandarin readings, as uroman reads every Han
# character. Not in the shard letters: crop_marked times them between the aligned neighbours.
EXTRA = dict(zip("一二三四五六七八九十百千零〇两壹贰叁肆伍陆柒捌玖拾佰仟陌阡漆廿卅仨幺壱弐",
                 "yi er san si wu liu qi ba jiu shi bai qian ling ling liang yi er san si wu liu qi ba jiu shi bai qian mo qian qi nian sa sa yao yi er".split()))
LONG = "ーｰ"                                                           # kana long vowel: a held note -> HOLD (no letters)


def mark_classes(s):
    """punctuation string -> mark ids in order"""
    out = []; s = s.replace("...", "…").replace("..", "…")
    for c in s:
        if c in "(（[【": out.append(OPEN)
        elif c in ")）]】": out.append(CLOSE)
        elif c in "~～〜…": out.append(HOLD)
        elif c in ",，、;；:：": out.append(PAUSE)
        elif c in ".!?。！？": out.append(STOP)
    return out


def _norm(g):
    p = max((m for m in g if m in RANK), key=RANK.get, default=None)
    return ([CLOSE] if CLOSE in g else []) + ([p] if p else []) + ([OPEN] if OPEN in g else [])


def line_marks(text):
    """-> words, gaps, new: words = romanise(text).split() plus the EXTRA characters it drops (new[k] = True for those),
    gaps: len(words) + 1 lists of mark ids (gaps[k] = before word k, gaps[-1] = after the last word), trimmed for the line edges"""
    words, gaps, new = [], [[]], []; prev_cjk = False; space = False
    for m in TOK.finditer(text):
        ws, ch, tok = m.groups()
        if ws: space = True; continue
        if ch:
            if ch in LONG:
                if words: gaps[-1].append(HOLD)
                continue
            r = roman_char(ch); nw = False
            if not r and ch in EXTRA: r, nw = EXTRA[ch], True
            if not r: continue                                         # other characters romanise drops (・, iteration marks)
            cjk = bool(SPACE_PAUSE.match(ch))
            if space and prev_cjk and cjk: gaps[-1].append(PAUSE)
            words.append(r); gaps.append([]); new.append(nw); prev_cjk = cjk; space = False
            continue
        t = tok.replace("’", "'")
        r = re.sub(r"[^a-z']", "", "".join(x for x in unicodedata.normalize("NFKD", t) if not unicodedata.combining(x)).lower())
        if not r: gaps[-1] += mark_classes(t); continue                 # punctuation-only token (or digits)
        lead, trail = re.match(r"^([^\w']*)", t).group(1), re.search(r"([^\w']*)$", t).group(1)
        gaps[-1] += mark_classes(lead); words.append(r); gaps.append(mark_classes(trail)); new.append(False); prev_cjk = False; space = False
    gaps = [_norm(g) for g in gaps]
    gaps[0] = [m for m in gaps[0] if m == OPEN]; gaps[-1] = [m for m in gaps[-1] if m in (CLOSE, HOLD)]
    return words, gaps, new


def line_ids(text):
    """untimed cursor ids of one line (generation): [OPEN] w1 (marks | SPACE) w2 ... [CLOSE / HOLD]"""
    words, gaps, _ = line_marks(text); out = list(gaps[0])
    for k, w in enumerate(words):
        out += encode_text(w)
        if k + 1 < len(words): out += gaps[k + 1] or [SPACE]
    return out + gaps[-1] if words else []


def song_ids(texts):
    """lines -> ids joined by BREAK, start index of each line (None if it has no letters) (= tools/gen_song.letters)"""
    ids, starts = [], []
    for t in texts:
        li = line_ids(t)
        if not li: starts.append(None); continue
        if ids: ids.append(BREAK)
        starts.append(len(ids)); ids += li
    return ids, starts


def match_lines(meta_lines, ids, tab, rate):
    """shard line table rows (f0, f1raw, f1c, i0, i1) -> per row the (words, gaps, new) of its meta line, or None when no meta
    line with that start frame romanises (without the new words) to exactly the row's letters (then the row keeps plain spaces)"""
    by_f0 = {}
    for l in meta_lines:
        by_f0.setdefault(int(round(l["t0"] * rate)), []).append(l["text"])
    out = []
    for t in tab:
        seg = [int(x) for x in ids[int(t[3]):int(t[4])]]; hit = None
        for text in by_f0.get(int(t[0]), []):
            words, gaps, new = line_marks(text)
            if [c for w, n in zip(words, new) if not n for c in encode_text(w) + [SPACE]][:-1] == seg: hit = (words, gaps, new); break
        out.append(hit)
    return out


def fill_new(old, words, new, f0, f1, rate):
    """shard words [(id, start)] + the line's full word list -> full list with the new (EXTRA) words timed: between two aligned
    words they split the span from the previous word's start to the next word's start evenly; at a line edge 0.3 s each"""
    it = iter(old); W = [None if n else next(it) for n in new]; d = 0.3 * rate; k = 0
    while k < len(W):
        if W[k] is not None: k += 1; continue
        b = k
        while b < len(W) and W[b] is None: b += 1
        p, n, r = (W[k - 1] if k else None), (W[b] if b < len(W) else None), b - k
        for j in range(r):
            if p and n:
                sh = max(0.0, n[0][1] - p[0][1]) / (r + 1); s0 = min(n[0][1], max(p[-1][1], p[0][1] + (j + 1) * sh)); ln = 0.6 * sh
            elif n: s0 = max(float(f0), n[0][1] - (r - j) * d); ln = 0.6 * d
            else: s0 = min(float(f1), p[-1][1] + (j + 1) * d); ln = 0.6 * d
            ids_ = encode_text(words[k + j]); W[k + j] = [(c, s0 + ln * i / len(ids_)) for i, c in enumerate(ids_)]
        k = b
    return W


def crop_marked(ids, st, tab, c0, F_, marks, rate):
    """= vae.train_liubai_h.crop_letters with phrasing marks: marks = match_lines(...) per tab row"""
    full = [(t, mk) for t, mk in zip(tab, marks) if t[0] >= c0 and t[2] <= c0 + F_]
    mask = np.ones(F_, bool)
    for t in tab:
        if t[2] > c0 and t[0] < c0 + F_ and not (t[0] >= c0 and t[2] <= c0 + F_):
            mask[max(0, t[0] - c0):max(0, min(F_, t[2] - c0))] = False
    d_in, d_brk, eps = 0.35 * rate, 0.6 * rate, 0.1 * rate
    after = lambda w0, wl, nxt, d: min(nxt, max(wl + eps, w0 + d))   # mark after a word: first / last letter start, next letter
    out_i, out_s = [], []; prev = None; trail_prev_marks = []            # prev = (first, last letter start) of the previous word
    for t, mk in full:
        seg = ids[int(t[3]):int(t[4])].tolist(); s = (st[int(t[3]):int(t[4])] - c0).astype(np.float64)
        words, cur = [], []                                               # (ids, starts) per word
        for c, x in zip(seg, s):
            if c == SPACE:
                if cur: words.append(cur); cur = []
            else: cur.append((c, x))
        if cur: words.append(cur)
        if mk is not None and len(mk[0]) - sum(mk[2]) == len(words):
            words = fill_new(words, mk[0], mk[2], t[0] - c0, t[2] - c0, rate); gaps = mk[1]
        else: gaps = [[] for _ in range(len(words) + 1)]
        if out_i:
            nxt = words[0][0][1]
            for m in trail_prev_marks: out_i.append(m); out_s.append(after(prev[0], prev[1], nxt, d_in))
            out_i.append(BREAK if mk is not None else SPACE); out_s.append(after(prev[0], prev[1], nxt, d_brk) if mk is not None else nxt)
        for m in gaps[0]: out_i.append(m); out_s.append(words[0][0][1])
        for k, w in enumerate(words):
            for c, x in w: out_i.append(c); out_s.append(x)
            prev = (w[0][1], w[-1][1])
            if k + 1 < len(words):
                nxt = words[k + 1][0][1]
                if not gaps[k + 1]: out_i.append(SPACE); out_s.append(nxt)
                for m in gaps[k + 1]: out_i.append(m); out_s.append(nxt if m == OPEN else after(prev[0], prev[1], nxt, d_in))
        trail_prev_marks = gaps[-1]
    if out_i and trail_prev_marks:                                        # marks after the crop's last line: no next letter
        for m in trail_prev_marks: out_i.append(m); out_s.append(min(F_ - 1e-3, max(prev[1] + eps, prev[0] + d_in)))
    s = np.asarray(out_s, np.float64)
    return out_i, (np.maximum.accumulate(np.clip(s, 0, F_ - 1e-3)) if len(s) else s), mask

"""Stanza breaks as their own cursor token (user 2026-12-10: a blank line / double \\n\\n in the lyrics should have a unique
token, not a second BREAK). Run: venvs/yue2/bin/python -m vae.test_lyric_stanza"""
import numpy as np

from vae import lyric_marks as LM
from vae.cursor_lm import N_CTC, PAUSE, STOP, HOLD, BREAK, OPEN, CLOSE, STANZA
from vae.align_words import SPACE


def test_ids_unchanged():
    # checkpoints' wx rows keep their meaning: the six mark ids must not move
    assert (PAUSE, STOP, HOLD, BREAK, OPEN, CLOSE) == tuple(range(N_CTC + 2, N_CTC + 8))
    assert STANZA == N_CTC + 8 and STANZA not in (PAUSE, STOP, HOLD, BREAK, OPEN, CLOSE)


def test_stanza_flags():
    f = LM.stanza_flags
    assert f([0.0], None) == [False]                        # first line never
    # no t1 -> only the start-to-start rule (>= 6 + 4 s)
    assert f([0.0, 6.0], None) == [False, False]
    assert f([0.0, 5.0], None) == [False, False]
    assert f([0.0, 9.99], None) == [False, False]
    assert f([0.0, 10.0], None) == [False, True]
    # with ends: silence >= 6 s
    assert f([0.0, 6.0], [4.0, 9.0]) == [False, False]      # 2 s of silence
    assert f([0.0, 20.0], [10.0, 25.0]) == [False, True]    # 10 s of silence
    assert f([0.0, 5.99], [4.0, 9.0]) == [False, False]
    assert f([0.0, 10.0], [0.5, 11.0]) == [False, True]     # both rules, either fires
    assert f([0.0, 7.0], [None, 9.0]) == [False, False]     # unknown end: only start to start (7 s < 10 s)
    assert f([0.0, 11.0], [None, 12.0]) == [False, True]
    assert len(f([1.0, 2.0, 3.0, 30.0], [1.5, 2.5, 3.5, 31.0])) == 4


def test_song_ids_blank_line():
    texts = ["la la", "", "be ba", "do do", "   ", "mi mi"]
    ids, starts = LM.song_ids(texts, stanza=[False] * len(texts))
    assert ids.count(STANZA) == 2 and ids.count(BREAK) == 1, ids      # blank and spaces-only lines are stanza breaks
    assert STANZA not in ids[starts[2]:starts[3]]                     # only between lines
    assert starts == [0, None, 6, 12, None, 18], starts
    legacy, _ = LM.song_ids(["la", "", "!!!", "mi"])
    assert legacy.count(BREAK) == 1 and STANZA not in legacy
    # flags: the same, from timing
    ids2, starts2 = LM.song_ids(["la la", "be ba", "do do", "mi mi"], stanza=[False, True, False, True])
    assert starts2 == [0, 6, 12, 18] and ids2.count(STANZA) == 2 and ids2.count(BREAK) == 1
    # no flags, no blanks: one BREAK per join (the old behaviour)
    ids3, _ = LM.song_ids(["la la", "be ba", "do do"])
    assert ids3.count(STANZA) == 0 and ids3.count(BREAK) == 2


def _crop(texts, starts, stanza, rate=25.0, F_=2000):
    """two / more lines -> the (ids, st, tab, marks) crop_marked needs; each line's letters start at `starts[k]`"""
    ids, st, tab = [], [], []
    for k, (t, s0) in enumerate(zip(texts, starts)):
        li = LM.line_ids(t)
        if k:
            ids.append(SPACE); st.append(starts[k - 1] + len(LM.line_ids(texts[k - 1])) - 1)
        i0 = len(ids); ids += li; st += [s0 + i for i in range(len(li))]
        tab.append((s0, s0 + 100, s0 + 99, i0, i0 + len(li)))
    marks = [LM.line_marks(t) for t in texts]
    out_i, out_s, mask = LM.crop_marked(np.asarray(ids), np.asarray(st, np.float64), tab, 0, F_, marks, rate, stanza=stanza)
    return out_i, out_s


def test_crop_marked_stanza():
    texts = ["la la", "be ba"]
    out_i, out_s = _crop(texts, [100, 400], stanza=True)             # 300 frames = 12 s gap
    assert out_i.count(STANZA) == 1 and out_i.count(BREAK) == 0
    k = out_i.index(STANZA)
    s = out_s[k]
    assert out_s[k - 1] < s <= out_s[k + 1] + 1e-6, (out_s[k - 1], s, out_s[k + 1])   # between the two lines' letters
    assert s >= out_s[k - 1] + 0.1 * 25 - 1e-6                                        # holds at least 0.1 s after the last letter
    assert np.all(np.diff(out_s) >= 0)                                                # monotonic
    # short gap: a plain BREAK, no STANZA
    out_i, out_s = _crop(texts, [100, 140], stanza=True)             # 40 frames = 1.6 s
    assert out_i.count(STANZA) == 0 and out_i.count(BREAK) == 1
    # 249 frames start-to-start; 150 from capped end, only 149 from the raw end
    out_i, _ = _crop(texts, [100, 349], stanza=True)
    assert out_i.count(BREAK) == 1 and STANZA not in out_i
    # flags off: identical to the old behaviour
    a, sa = _crop(texts, [100, 400], stanza=False)
    assert a.count(STANZA) == 0 and a.count(BREAK) == 1


def test_read_lyrics_blank_lines():
    import tempfile
    from pathlib import Path
    import tools.gen_song as GS
    d = Path(tempfile.mkdtemp())
    p = d / "l.lrc"
    p.write_text("[00:01.00] one line\n\n[00:05.00] two line\n[00:08.00] three line\n   \n[00:20.00] four line\n",
                 encoding="utf-8")
    out, marks, stanza = GS.read_lyrics(str(p), with_marks=True)
    assert [s for _, s in out] == ["one line", "two line", "three line", "four line"]
    assert stanza == [False, True, False, True], stanza


def test_model_lemb():
    import torch
    from vae.gated_rwkv7 import LiuBaiH
    M = LiuBaiH(n_layer=1, C=64, vocab=100, dims=(16, 16, 16, 32), lora=0, dc=32, da=64, n_mark=6, n_stanza=True)
    assert hasattr(M, "wz") and M.wx.weight.shape[0] == 6
    lyr = torch.tensor([[STANZA, BREAK, PAUSE, SPACE]])
    e = M.lemb(lyr)
    assert torch.equal(e[0, 0], M.wz.weight[0])
    assert torch.equal(e[0, 1], M.wx.weight[BREAK - (N_CTC + 2)])
    # a 6-row wx checkpoint (no wz) loads with strict=False and reports only wz.weight missing
    sd = {k: v for k, v in M.state_dict().items() if k != "wz.weight"}
    M2 = LiuBaiH(n_layer=1, C=64, vocab=100, dims=(16, 16, 16, 32), lora=0, dc=32, da=64, n_mark=6, n_stanza=True)
    r = M2.load_state_dict(sd, strict=False)
    assert list(r.missing_keys) == ["wz.weight"] and not r.unexpected_keys, r
    assert not hasattr(LiuBaiH(n_layer=1, C=64, vocab=100, dims=(16, 16, 16, 32), lora=0, dc=32, da=64, n_mark=6), "wz")


def test_init_stanza_row():
    """the resume path: wz must start as the trained BREAK row, not as the SPACE row the wx init fills in"""
    import torch
    from vae.gated_rwkv7 import LiuBaiH
    import vae.train_liubai_song as T
    M = LiuBaiH(n_layer=1, C=64, vocab=100, dims=(16, 16, 16, 32), lora=0, dc=32, da=64, blk=8, n_mark=6, n_stanza=True)
    ema = {k: v.detach().clone() for k, v in M.named_parameters()}
    ema["wx.weight"].add_(2)
    T.init_stanza_row(M.wz.weight, M.wx.weight)
    T.init_stanza_row(ema["wz.weight"], ema["wx.weight"])
    row = BREAK - (N_CTC + 2)
    assert torch.equal(M.lemb(torch.tensor([[STANZA]]))[0, 0], M.wx.weight[row])
    assert torch.equal(ema["wz.weight"][0], ema["wx.weight"][row])
    assert not torch.equal(M.wz.weight, ema["wz.weight"])


def test_eval_ckpt_args():
    """vae/eval_cursor_lm.py rebuilds LiuBaiH from ckpt["args"]: it must pass the marks / stanza table sizes, or the strict
    load into an s1 checkpoint fails on wx.weight / wz.weight"""
    import inspect
    import vae.eval_cursor_lm as E
    src = inspect.getsource(E)
    assert "n_mark=N_MARK if ta.get(\"marks\") else 0" in src and "n_stanza=bool(ta.get(\"stanza\"))" in src, \
        "eval_cursor_lm builds LiuBaiH without the mark / stanza tables"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)

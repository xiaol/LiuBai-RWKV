"""CPU checks for the S1 full-song continuation. Run with python -m vae.test_song_full."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from vae import train_liubai_song as train
from vae.gated_rwkv7 import layout


def test_cosine():
    start = 1200
    end = start + 2000
    scale = lambda step: train.lr_scale(step, end, 500, start, 2500)
    assert scale(start) == train.lr_scale(start, 2500, 500)
    assert scale(start) > scale(start + 1) > scale(2500) > scale(end) == 0.1


def test_seen():
    with TemporaryDirectory() as tmp:
        seen = Path(tmp)
        for i in range(16):
            (seen / f"s{i:03d}of16.txt").write_text("E third\n" + ("E first second\n" if i < 15 else ""))
        assert train.completed_streams(seen, 16, ["first", "second", "third"]) == 15
        (seen / "s015of16.txt").write_text("E first second\nE third\nE third\n")
        assert train.completed_streams(seen, 16, ["first", "second", "third"]) == 16


def test_full_duration():
    a = SimpleNamespace(max_sec=720, min_lines=4, p_null=0., word_timing="")
    for seconds in (60, 300, 420, 720):
        frames = (seconds * 25 + 7) // 8 * 8
        lat = np.zeros((frames, 64), dtype=np.float16)
        with patch.object(train, "song", return_value=(lat, [], [], [])), \
             patch.object(train, "prompt_ids", return_value=[1]) as prompt:
            x = train.make_song(np.random.default_rng(5), {}, {"lyric_kind": "instrumental"}, 0, a)
            assert len(x[0]) == frames
            assert prompt.call_args.args[1:3] == (0, frames)
    nb = 2250
    nar = np.linspace(0, nb - 1, 192, dtype=int).tolist()
    seq = layout(nb, 8, nar, reps=2, prefix=1536)
    assert seq["isf"].numel() == 6858
    assert seq["a_pos"].numel() == 2250
    assert seq["f_pos"].numel() == 3072


if __name__ == "__main__":
    test_cosine()
    test_seen()
    test_full_duration()
    print("S1 full-song tests passed")

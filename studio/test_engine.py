"""Tests for studio/engine.py's pacing wiring, without a GPU.

block_target is the pure bridge between a take and vae.pace.target_for.

Run: PYTHONPATH=src:src/studio pytest src/studio/test_engine.py
"""
import pytest

from engine import block_target

BLK = 8 / 25.0  # gen_song BLK / RATE


def song(timed, times, starts, NB=100, letters=20):
    return dict(timed=timed, plines=[(t, "line") for t in times],
                lstart=list(starts), NB=NB, ids=list(range(letters)))


def test_timed_take_follows_its_timetable():
    # two stamped lines, 10 letters by 4 s: one block in wants 0.8 letters
    s = song(True, [0.0, 4.0], [0, 10], letters=20)
    assert block_target(s, 0, 0, BLK) == pytest.approx(10 * BLK / 4.0)


def test_timed_take_never_wants_negative_letters():
    s = song(True, [0.0, 4.0], [0, 10], letters=20)
    assert block_target(s, 5, 0, BLK) == 0.0


def test_after_the_last_stamp_the_last_rate_carries_on():
    s = song(True, [0.0, 4.0], [0, 10], letters=40)
    # the block ends 0.16 s past the last stamp: 10 letters / 4 s = 2.5 letters/s
    assert block_target(s, 10, 12, BLK) == pytest.approx((12 * BLK + BLK - 4.0) * 2.5)


def test_unstamped_take_uses_the_shelf_prior():
    s = song(False, [None], [0], letters=50)
    # 0.2 s of audio per letter -> 0.32 / 0.2 = 1.6 letters per block
    assert block_target(s, 0, 0, BLK, prior_spl=0.2) == pytest.approx(1.6)


def test_without_a_prior_the_lyric_is_spread_over_the_take():
    s = song(False, [None], [0], NB=100, letters=50)
    assert block_target(s, 0, 0, BLK) == pytest.approx(0.5)


def test_an_auto_take_uses_its_expected_length_not_the_cap():
    # NB is the 300 s cap for an auto take; the prompt length is the better target
    s = song(False, [None], [0], NB=937, letters=50)
    s["pace_blocks"] = 100
    assert block_target(s, 0, 0, BLK) == pytest.approx(0.5)


def test_a_letterless_stamped_line_does_not_break_the_timetable():
    # the only stamped line starts at 0 with no letters: the pacer keeps the
    # documented 3 letters/s fallback rather than dividing by a letterless span
    s = song(True, [0.0, None], [0, None], letters=20)
    assert block_target(s, 0, 0, BLK) == pytest.approx(3.0 * BLK)

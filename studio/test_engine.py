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


def test_the_letter_time_override_beats_the_shelf():
    from engine import pace_prior
    assert pace_prior({"spl": 0.3}, 0.164) == pytest.approx(0.3)


def test_without_an_override_the_shelf_is_used():
    from engine import pace_prior
    assert pace_prior({"spl": None}, 0.164) == pytest.approx(0.164)
    assert pace_prior({}, 0.164) == pytest.approx(0.164)


def test_no_override_and_an_empty_shelf_gives_no_prior():
    from engine import pace_prior
    assert pace_prior({"spl": None}, None) is None


def test_the_override_sets_the_unstamped_target():
    # 0.4 s of audio per letter -> 0.32 / 0.4 = 0.8 letters per block
    s = song(False, [None], [0], letters=50)
    assert block_target(s, 0, 0, BLK, prior_spl=0.4) == pytest.approx(0.8)


def test_the_letter_time_moves_the_tilt_sample():
    """What the slider buys: in Tilt the mean advance follows the setting."""
    import numpy as np
    from vae.pace import Pacer
    a = np.arange(32)
    logits = -0.5 * ((a - 1.3) / 1.6) ** 2 + 0.6 * np.cos(a)
    s = song(False, [None], [0], letters=50)
    slow = Pacer("tilt", 0.4).probabilities(logits, target=block_target(s, 0, 0, BLK, prior_spl=0.4))
    fast = Pacer("tilt", 0.4).probabilities(logits, target=block_target(s, 0, 0, BLK, prior_spl=0.1))
    mean = lambda p: float(p @ a)
    assert mean(slow) == pytest.approx(BLK / 0.4, abs=1e-3)
    assert mean(fast) == pytest.approx(BLK / 0.1, abs=1e-3)
    assert mean(fast) > 3 * mean(slow)


# ---- self-calibration: Tilt/Auto with the slider on "model" ----
# warm = blocks measured once the cursor starts, give_up = blocks of nothing
# before the shelf takes over. Both are passed here so the numbers stay readable.


def cal(warm=10, give_up=40):
    from engine import Calibrator
    return Calibrator(warm=warm, give_up=give_up)


def test_calibrator_runs_free_while_it_measures():
    c = cal()
    assert c.target(cs=0, i=0, fallback=1.6) is None
    assert c.target(cs=3, i=2, fallback=1.6) is None      # the cursor starts
    assert c.target(cs=20, i=11, fallback=1.6) is None    # 9 blocks in, still measuring


def test_calibrator_measures_letters_per_block():
    c = cal()
    c.target(cs=0, i=0, fallback=1.6)
    c.target(cs=2, i=2, fallback=1.6)                     # the cursor starts on block 2
    assert c.target(cs=17, i=12, fallback=1.6) == pytest.approx(1.5)   # 15 letters / 10 blocks
    assert c.target(cs=999, i=40, fallback=1.6) == pytest.approx(1.5)  # and it holds


def test_calibrator_waits_for_enough_letters():
    c = cal()
    c.target(cs=0, i=0, fallback=1.6)
    c.target(cs=1, i=1, fallback=1.6)
    assert c.target(cs=5, i=11, fallback=1.6) is None     # 4 letters is too thin to trust
    assert c.target(cs=20, i=30, fallback=1.6) == pytest.approx(19 / 29)


def test_long_window_keeps_measuring_a_moving_cursor_past_fallback():
    meter = cal(warm=120, give_up=48)
    meter.target(cs=1, i=3, fallback=2.0)
    assert meter.target(cs=49, i=51, fallback=2.0) is None
    assert meter.target(cs=120, i=122, fallback=2.0) is None
    assert meter.target(cs=121, i=123, fallback=2.0) == pytest.approx(1.0)


def test_calibrator_falls_back_when_the_intro_never_ends():
    c = cal()
    assert c.target(cs=0, i=39, fallback=1.6) is None
    assert c.target(cs=0, i=40, fallback=1.6) == pytest.approx(1.6)


def test_calibrator_falls_back_when_the_cursor_stalls_after_moving():
    c = cal()
    c.target(cs=0, i=0, fallback=1.6)
    c.target(cs=2, i=1, fallback=1.6)
    assert c.target(cs=4, i=45, fallback=1.6) == pytest.approx(1.6)


def test_calibrator_keeps_measuring_without_a_fallback():
    # an empty shelf gives no fallback: stay free rather than latch nothing
    c = cal()
    assert c.target(cs=0, i=90, fallback=None) is None


def test_the_measured_pace_is_the_models_own():
    # 19.2 s of free singing at 0.16 s/letter -> the target it then holds
    c = cal(warm=60, give_up=150)
    c.target(cs=0, i=0, fallback=None)
    c.target(cs=1, i=20, fallback=None)
    got = c.target(cs=1 + 118, i=80, fallback=None)
    assert got == pytest.approx(118 / 60)
    assert (8 / 25.0) / got == pytest.approx(0.163, abs=0.002)

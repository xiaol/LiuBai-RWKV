"""Tests for vae/pace.py: the cursor advance modes the studio and gen_song share.

Run: pytest src/vae/test_pace.py
"""
import numpy as np
import pytest
import torch

from vae import pace

L = np.array([2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0])


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def mean_of(p):
    return float(p @ np.arange(p.size))


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        pace.Pacer("wander")


def test_const_is_plain_tempered_softmax():
    p = pace.Pacer("const", 0.4).probabilities(L)
    expect = np.exp(L / 0.4 - np.max(L / 0.4))
    expect /= expect.sum()
    assert np.allclose(p, expect)


def test_ramp_walks_from_temp_to_temp_end():
    p = pace.Pacer("ramp", 0.2, 0.9, blocks=5)
    assert p.temperature(0) == pytest.approx(0.2)
    assert p.temperature(4) == pytest.approx(0.9)
    assert p.temperature(2) == pytest.approx((0.2 + 0.9) / 2)
    # hotter at the end than at the start
    assert mean_of(p.probabilities(L, 4)) > mean_of(p.probabilities(L, 0))


def test_ramp_defaults_end_to_start():
    p = pace.Pacer("ramp", 0.4, None, blocks=3)
    assert p.temperature(2) == pytest.approx(0.4)


@pytest.mark.parametrize("want", [0.5, 2.0, 4.0, 7.0])
def test_tilt_hits_the_target_mean(want):
    p = pace.Pacer("tilt", 0.4).probabilities(L, target=want)
    assert mean_of(p) == pytest.approx(want, abs=0.05)


def test_tilt_extremes_stay_inside_the_support():
    low = pace.Pacer("tilt", 0.4).probabilities(L, target=0.0)
    high = pace.Pacer("tilt", 0.4).probabilities(L, target=99.0)
    assert mean_of(low) < 0.01
    assert mean_of(high) > L.size - 1 - 1e-3
    assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))


@pytest.mark.parametrize("logits", [[0.0, 16.0], [16.0, 0.0]])
@pytest.mark.parametrize("want", [0.0, 0.5, 1.0])
def test_cold_tilt_can_overcome_a_confident_head(logits, want):
    p = pace.Pacer("tilt", 0.1).probabilities(logits, target=want)
    assert np.allclose(p, [1 - want, want], atol=1e-12, rtol=0)


def test_tilt_does_not_promote_a_negligible_tail_to_a_line_skip():
    logits = np.zeros(32)
    logits[0] = 6
    p = pace.Pacer("tilt", 0.3).probabilities(logits, target=2.0)
    assert mean_of(p) == pytest.approx(2.0)
    assert p[4:].sum() == 0


def test_tilt_keeps_a_long_stride_supported_by_the_model():
    logits = np.full(32, -100.0)
    logits[[0, 8]] = [2, 0]
    p = pace.Pacer("tilt", 1.0).probabilities(logits, target=2.0)
    assert p[8] == pytest.approx(0.25)


def test_tilt_without_target_is_const():
    a = pace.Pacer("tilt", 0.4).probabilities(L)
    b = pace.Pacer("const", 0.4).probabilities(L)
    assert np.allclose(a, b)


def test_tilt_without_target_keeps_fixed_distribution_at_cold_pace():
    a = pace.Pacer("tilt", 0.1).probabilities([6.0, 0.0, 0.0, 0.0])
    b = pace.Pacer("const", 0.1).probabilities([6.0, 0.0, 0.0, 0.0])
    assert np.allclose(a, b)


def test_no_temperature_can_flatten_past_uniform_strength():
    # a hot ramp stays a valid distribution and never goes below 0
    p = pace.Pacer("ramp", 2.0, 2.0, blocks=4).probabilities(L, 3)
    assert pytest.approx(p.sum()) == 1.0
    assert np.all(p >= 0)


def test_smooth_averages_the_last_blocks():
    p = pace.Pacer("smooth", 1.0)
    p.probabilities(L)
    y = L + 4.0
    p.probabilities(y)
    ema = 0.7 * L + 0.3 * y
    assert np.allclose(p.ema, ema)
    expect = np.exp(ema - np.max(ema))
    assert np.allclose(p.probabilities(y), expect / expect.sum())


def test_smooth_moves_slower_than_const_on_a_jump():
    # a block that suddenly wants to run ahead: the averaged logits keep behind const
    ahead = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 5.0, 6.0, 7.0])
    fast = pace.Pacer("const", 0.4).probabilities(ahead)
    slow = pace.Pacer("smooth", 0.4)
    slow.probabilities(L)
    assert mean_of(slow.probabilities(ahead)) < mean_of(fast)


def test_det_only_outputs_floor_or_ceil_of_the_mean():
    p = pace.Pacer("det", 1.0)
    g = gen(7)
    m = mean_of(p.probabilities(L))
    draws = {p.sample(L, generator=g) for _ in range(300)}
    lo = int(np.floor(m))
    assert draws <= {lo, lo + 1}


def test_det_rounding_fraction_tracks_the_mean():
    # mean about 2.5 on a two-point distribution: half the draws round up
    logits = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    p = pace.Pacer("det", 1.0)
    target = 2.5
    g = gen(3)
    n = 4000
    actual = mean_of(p.probabilities(logits, target=target))
    lo = int(np.floor(actual))
    # a is floor or floor+1: count the rounds up, not the absolute advance
    hits = sum(p.sample(logits, target=target, generator=g) - lo for _ in range(n))
    assert hits / n == pytest.approx(actual - lo, abs=0.03)


def test_auto_lifts_itself_out_of_a_stall():
    # the head is sure about 0; a stalled take should push its own mean up
    stuck = np.array([6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    p = pace.Pacer("auto", 0.4)
    g = gen(11)
    first = mean_of(p.probabilities(stuck, target=2.0))
    for i in range(6):
        p.sample(stuck, target=2.0, generator=g)
    later = mean_of(p.probabilities(stuck, target=2.0))
    assert later > first + 0.2


def test_auto_pulls_down_when_the_take_rushes():
    # a head that wants to run ahead: the feedback should lower its mean
    ahead = np.array([-6.0, -6.0, 4.0, 3.0, 0.0, -1.0, -2.0, -3.0])
    p = pace.Pacer("auto", 1.0)
    g = gen(5)
    first = mean_of(p.probabilities(ahead, target=0.3))
    for i in range(6):
        p.sample(ahead, target=0.3, generator=g)
    assert mean_of(p.probabilities(ahead, target=0.3)) < first


def test_auto_states_are_per_take():
    a, b = pace.Pacer("auto", 0.4), pace.Pacer("auto", 0.4)
    g = gen(2)
    for _ in range(5):
        a.sample(L, target=0.0, generator=g)
    assert a.lag != b.lag


def test_schedule_target_interpolates_inside_a_line():
    times = [0.0, 10.0, 20.0]
    starts = [0, 10, 20]
    # end of the block at 1.0 s: 1/10 of the way from letter 0 to letter 10
    assert pace.schedule_target(times, starts, 0, 0.0, 1.0) == pytest.approx(1.0)
    # one block into line 2
    assert pace.schedule_target(times, starts, 10, 10.0, 1.0) == pytest.approx(1.0)


def test_schedule_target_holds_before_the_first_stamp():
    assert pace.schedule_target([5.0, 9.0], [0, 4], 0, 0.0, 1.0) == 0.0


def test_schedule_target_after_the_last_stamp_keeps_the_last_rate():
    times, starts = [0.0, 10.0], [0, 10]
    # 10 letters over 10 s: at 15 s the cursor should be on letter 15
    assert pace.schedule_target(times, starts, 10, 15.0, 1.0) == pytest.approx(6.0)


def test_schedule_target_needs_a_stamped_line():
    assert pace.schedule_target([None, None], [0, 3], 0, 0.0, 1.0) is None


def test_rate_and_prior_targets():
    assert pace.rate_target(60, 120) == pytest.approx(0.5)
    assert pace.rate_target(60, 0) == pytest.approx(60.0)
    assert pace.prior_target(0.2, 0.32) == pytest.approx(1.6)
    assert pace.prior_target(None, 0.32) is None
    assert pace.prior_target(0.0, 0.32) is None


def test_target_for_prefers_timetable_then_prior_then_rate():
    args = dict(timed=False, times=[None], starts=[0], cs=0, i=0, blk=0.32, blocks=100, letters=50)
    assert pace.target_for(**args) == pytest.approx(0.5)
    assert pace.target_for(**args, prior_spl=0.2) == pytest.approx(1.6)
    stamped = dict(args, timed=True, times=[0.0, 40.0], starts=[0, 25])
    assert pace.target_for(**stamped) == pytest.approx(0.2)

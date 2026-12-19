"""Tests for studio/prep.py: the pace fields the studio adds on top of gen_song.

Run: PYTHONPATH=src:src/studio pytest src/studio/test_prep.py
"""
import pytest

from prep import SpecError, prepare

BASE = dict(lyrics="first line\nsecond line", style="dream pop", seeds=[7])


def ask(**kw):
    return prepare({**BASE, **kw})


def test_pace_mode_defaults_to_fixed():
    spec = ask()
    assert spec["adv_mode"] == "const"
    assert spec["adv_temp"] == pytest.approx(0.4)
    assert spec["adv_temp_end"] == pytest.approx(spec["adv_temp"])


def test_pace_mode_accepts_key_and_label_in_any_case():
    for value, want in [("auto", "auto"), ("Auto", "auto"), ("AUTO", "auto"),
                        ("metronome", "det"), ("Smoothed", "smooth"), ("fixed", "const")]:
        assert ask(adv_mode=value)["adv_mode"] == want


def test_pace_mode_rejects_an_unknown_mode():
    with pytest.raises(SpecError):
        ask(adv_mode="wander")


def test_ramp_defaults_its_end_to_0_9():
    spec = ask(adv_mode="ramp")
    assert spec["adv_mode"] == "ramp"
    assert spec["adv_temp_end"] == pytest.approx(0.9)


def test_ramp_takes_an_explicit_end():
    spec = ask(adv_mode="ramp", adv_temp_end=0.6)
    assert spec["adv_temp_end"] == pytest.approx(0.6)


def test_ramp_end_is_validated():
    with pytest.raises(SpecError):
        ask(adv_mode="ramp", adv_temp_end=9)
    with pytest.raises(SpecError):
        ask(adv_mode="ramp", adv_temp_end="loud")


def test_end_is_ignored_outside_ramp():
    spec = ask(adv_mode="tilt", adv_temp=0.5, adv_temp_end=1.8)
    assert spec["adv_temp_end"] == pytest.approx(0.5)


def test_without_guidance_the_fixed_pace_is_one():
    spec = ask(cfg="off")
    assert spec["adv_temp"] == pytest.approx(1.0)
    assert ask(cfg="off", adv_mode="ramp")["adv_temp_end"] == pytest.approx(0.9)


def test_letter_time_defaults_to_the_model():
    # None = self-calibrate (the take measures its own pace)
    assert ask()["spl"] is None
    assert ask(spl="")["spl"] is None
    assert ask(spl="model")["spl"] is None
    assert ask(spl="auto")["spl"] is None


def test_letter_time_takes_seconds_per_letter():
    assert ask(spl=0.16)["spl"] == pytest.approx(0.16)
    assert ask(spl="0.4")["spl"] == pytest.approx(0.4)


def test_letter_time_is_validated():
    for bad in (0, 0.01, 3.0, "slow", "shelf"):
        with pytest.raises(SpecError):
            ask(spl=bad)


def test_snapshot_fade_modes():
    assert ask()["snapshot_fade"] is None
    assert ask(snapshot_fade=16)["snapshot_fade"] == 16
    assert ask(snapshot_fade=48, instrumental=True, dur=120)["snapshot_fade"] == 48
    for bad in (dict(snapshot_fade=96), dict(snapshot_fade=16, cfg="off"),
                dict(snapshot_fade=16, audio="AQID")):
        with pytest.raises(SpecError):
            ask(**bad)

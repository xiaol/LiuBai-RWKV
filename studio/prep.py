"""Turn a studio request into the fields gen_song.py expects. No torch."""
import random
import re
import sys

from paths import SRC

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vae.pace import MODES

# mode key -> studio label, plus the label typed back in lower case
PACE_LABELS = {key: label for key, (label, _) in MODES.items()}
PACE_KEYS = {label.lower(): key for key, (label, _) in MODES.items()}

LANG_NAMES = {
    "en": "eng", "eng": "eng", "english": "eng",
    "zh": "cmn", "cmn": "cmn", "chinese": "cmn", "mandarin": "cmn",
    "yue": "yue", "cantonese": "yue",
    "ja": "jpn", "jpn": "jpn", "japanese": "jpn",
    "ko": "kor", "kor": "kor", "korean": "kor",
    "es": "spa", "spa": "spa", "spanish": "spa",
    "fr": "fra", "fra": "fra", "french": "fra",
    "de": "deu", "deu": "deu", "german": "deu",
    "it": "ita", "ita": "ita", "italian": "ita",
    "pt": "por", "por": "por", "portuguese": "por",
    "ru": "rus", "rus": "rus", "russian": "rus",
    "th": "tha", "tha": "tha", "thai": "tha",
    "vi": "vie", "vie": "vie", "vietnamese": "vie",
}

# First request in each language, matching vae/song_prompt.REQUESTS.
REQUESTS = {
    "eng": "Make a song.",
    "cmn": "做一首歌。",
    "yue": "整一首歌。",
    "jpn": "曲を作って。",
    "kor": "노래를 만들어 줘.",
    "spa": "Haz una canción.",
    "fra": "Fais une chanson.",
    "deu": "Mach ein Lied.",
    "ita": "Fai una canzone.",
    "por": "Faça uma música.",
    "rus": "Сделай песню.",
    "tha": "แต่งเพลงให้หน่อย",
    "vie": "Hãy làm một bài hát.",
}


class SpecError(ValueError):
    pass


def guess_lang(text):
    """ISO 639-3 from the lyric, or '' when there is too little to tell."""
    cjk = kana = hang = letters = 0
    for ch in text:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF:
            cjk += 1
        elif 0x3040 <= o <= 0x30FF:
            kana += 1
        elif 0xAC00 <= o <= 0xD7AF:
            hang += 1
        elif ch.isalpha():
            letters += 1
    if kana > 6:
        return "jpn"
    if hang > 6:
        return "kor"
    if cjk > 4:
        return "cmn"
    if letters > 8:
        return "eng"
    return ""


def canon_lang(value, text):
    raw = " ".join(str(value or "").split()).lower()
    if not raw:
        return guess_lang(text)
    if raw in LANG_NAMES:
        return LANG_NAMES[raw]
    if re.fullmatch(r"[a-z]{3}", raw):
        return raw
    raise SpecError("Language should be a name like English or Mandarin, or a three-letter code.")


def slug(title, fallback="song"):
    s = re.sub(r"\W+", "_", title or "", flags=re.UNICODE).strip("_")[:40]
    return s or fallback


def _num(spec, key, default, lo, hi, label):
    if spec.get(key) in (None, ""):
        return default
    try:
        v = float(spec[key])
    except (TypeError, ValueError):
        raise SpecError(f"{label} must be a number.") from None
    if not lo <= v <= hi:
        raise SpecError(f"{label} must be between {lo:g} and {hi:g}.")
    return v


def prepare(spec, rng=None):
    """Validate a client request. Returns a plain dict the engine can run."""
    if not isinstance(spec, dict):
        raise SpecError("Expected a JSON object.")
    title = " ".join(str(spec.get("title") or "").split())[:120]
    style = " ".join(str(spec.get("style") or "").split())[:400]
    lyrics = str(spec.get("lyrics") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(lyrics) > 8000:
        raise SpecError("That lyric is longer than 8000 characters.")
    instrumental = bool(spec.get("instrumental"))
    if instrumental:
        lyrics = ""
    elif not lyrics:
        raise SpecError("Write a lyric, or switch on instrumental.")
    lang = canon_lang(spec.get("lang"), lyrics)
    request = " ".join(str(spec.get("request") or "").split())
    if not request:
        request = REQUESTS.get(lang, REQUESTS["eng"])
    if len(request) > 300:
        raise SpecError("The request line is too long.")

    raw_cfg = spec.get("cfg", 1.5)
    if str(raw_cfg).strip().lower() in ("off", "none", ""):
        cfg = None
    else:
        cfg = _num({"cfg": raw_cfg}, "cfg", 1.5, 0.1, 8, "Guidance")

    snapshot_fade = spec.get("snapshot_fade")
    if snapshot_fade is not None:
        if snapshot_fade not in (16, 48) or cfg is None or "audio" in spec:
            raise SpecError("Snapshot fade needs S16 or S48, guidance on and no audio prefix.")

    temp_given = spec.get("adv_temp") not in (None, "")
    # Without guidance the low temperatures stall the cursor. The grid default there is 1.
    if cfg is None and not temp_given:
        adv = 1.0
    else:
        adv = _num(spec, "adv_temp", 0.4, 0.1, 2.0, "Pace")

    raw_mode = " ".join(str(spec.get("adv_mode") or "").split()).lower()
    if raw_mode in ("", "fixed"):
        adv_mode = "const"
    elif raw_mode in MODES:
        adv_mode = raw_mode
    elif raw_mode in PACE_KEYS:
        adv_mode = PACE_KEYS[raw_mode]
    else:
        raise SpecError("Pace mode should be " + ", ".join(PACE_LABELS.values()) + ".")
    # Ramp walks from Pace to Pace end; every other mode keeps one temperature.
    if adv_mode == "ramp":
        adv_end = _num(spec, "adv_temp_end", 0.9, 0.1, 2.0, "Pace end")
    else:
        adv_end = adv

    # Seconds of audio per lyric letter for Tilt / Auto / Metronome on an unstamped
    # lyric. None = "model": the take sings free for a while, measures its own pace
    # and aims at that (engine.Calibrator), with the shelf only as a late fallback.
    raw_spl = spec.get("spl")
    sentinel = raw_spl is None or (isinstance(raw_spl, str)
                                   and raw_spl.strip().lower() in ("", "model", "self", "auto"))
    spl = None if sentinel else _num(spec, "spl", 0.16, 0.05, 2.0, "Letter time")

    steps = int(_num(spec, "steps", 24, 8, 32, "Flow steps"))
    max_sec = _num(spec, "max_sec", 300, 12, 300, "Maximum length")
    if instrumental:
        dur = _num(spec, "dur", 60, 8, 180, "Length")
        auto_dur = 0.0
    else:
        dur = _num(spec, "dur", 0, 0, 300, "Length") if spec.get("dur") not in (None, "") else 0.0
        auto_dur = _num(spec, "auto_dur", 40, 0, 90, "Outro")
    no_dur = bool(spec.get("no_dur"))

    n = int(_num(spec, "variations", 2, 1, 100, "Variations"))
    if spec.get("seeds"):
        try:
            seeds = [int(x) for x in spec["seeds"]]
        except (TypeError, ValueError):
            raise SpecError("Seeds must be integers.") from None
        if not seeds or len(seeds) > 100 or any(s < 0 or s > 2**31 - 1 for s in seeds):
            raise SpecError("Pass from 1 to 100 seeds.")
    else:
        rng = rng or random.SystemRandom()
        seeds = [rng.randrange(1, 1_000_000) for _ in range(n)]

    return dict(
        title=title, style=style, lyrics=lyrics, instrumental=instrumental,
        lang=lang, request=request, cfg=cfg, snapshot_fade=snapshot_fade, adv_temp=adv, adv_mode=adv_mode,
        adv_temp_end=adv_end, spl=spl, steps=steps, max_sec=max_sec, dur=dur,
        auto_dur=auto_dur, no_dur=no_dur, seeds=seeds,
    )

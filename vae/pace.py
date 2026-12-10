"""Cursor advance pacers: how many lyric letters the cursor moves in one block.

The adv head gives a distribution over 0..max_adv-1 letters for one block
(BLK / RATE seconds). `--adv-temp` shapes that sample with one scalar, which
moves both the speed (mean) and the gamble (spread) at once. A pacer turns the
same logits into the integer to advance, and the mode says how:

  const   softmax(logits / T), the 2026-12-08 default (bit-exact with before)
  ramp    T moves from --adv-temp to --adv-temp-end as the cursor goes through the lyric
  tilt    keep the sharpness of T, but tilt the sample so its mean is the
          lyric timetable (stamped lines) or the model's own pace (unstamped)
  auto    tilt + per-take feedback: a long stall mid-lyric pushes it on,
          running ahead of the timetable holds it back
  smooth  exponential average of the adv logits (about three blocks), then const
  det     stochastic rounding of the mean advance under T: no jumpy tail

studio/engine.py calls Pacer.sample(); its const mode is the exact draw
tools/gen_song.py makes, so a CLI take and a studio take of the same seed and
temperature produce the same song. numpy at import time; torch only for the
draw when a generator is passed.
"""
import numpy as np

# mode -> (studio label, one-line description)
MODES = {
    "const": ("Fixed", "softmax(logits / Pace): the default before pacing modes"),
    "ramp": ("Ramp", "Pace at the first letter, Ramp end at the last"),
    "tilt": ("Tilt", "sharp like Pace, but as fast as the model's own pace (or the lyric timestamps)"),
    "auto": ("Auto", "Tilt plus feedback: long stalls are pushed on, rushing is held back"),
    "smooth": ("Smoothed", "averages the advance logits over about three blocks"),
    "det": ("Metronome", "rounds the mean advance up or down; no big jumps"),
}
STALL = 12          # blocks (3.8 s) on one letter, mid-lyric, before auto starts pushing


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _softmax(score):
    e = np.exp(score - float(np.max(score)))
    return e / e.sum()


def _mean(p):
    return float(p @ np.arange(p.size, dtype=np.float64))


def _tilt(score, want):
    """Distribution with mean `want` under softmax(score + lambda * advance)."""
    idx = np.arange(score.size, dtype=np.float64)
    if want == 0 or want == idx[-1]:
        return (idx == want).astype(np.float64)

    base = _softmax(score)
    current = _mean(base)
    if current == want:
        return base

    def distribution(lam):
        return _softmax(score + lam * idx)

    lo, hi = (0.0, 1.0) if current < want else (-1.0, 0.0)
    while _mean(distribution(hi)) < want:
        hi *= 2
    while _mean(distribution(lo)) > want:
        lo *= 2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _mean(distribution(mid)) < want:
            lo = mid
        else:
            hi = mid
    return distribution(0.5 * (lo + hi))


def _draw(p, generator):
    torch = _torch()
    if torch is not None and generator is not None:
        w = torch.as_tensor(p, dtype=torch.float32, device=generator.device)
        return int(torch.multinomial(w, 1, generator=generator)[0])
    return int(np.random.default_rng().choice(p.size, p=p))


def _uniform(generator):
    torch = _torch()
    if torch is not None and generator is not None:
        return float(torch.rand((), generator=generator, device=generator.device))
    return float(np.random.default_rng().random())


def schedule_target(times, starts, cs, tb, blk, lead=0.0):
    """Letters the timetable wants sung by the end of this block, minus the cursor.
    times / starts: per line (None for an unstamped or letterless line). Linear
    inside the line whose span holds the block end; after the last stamp the
    previous line's letters per second carry on. None without a stamped line."""
    ends = [(float(t), int(s)) for t, s in zip(times, starts) if t is not None and s is not None]
    if not ends:
        return None
    now = tb + blk + lead
    if now <= ends[0][0]:
        return float(max(0, ends[0][1] - cs))
    k = 0
    for j in range(1, len(ends)):
        if ends[j][0] <= now:
            k = j
        else:
            break
    t0, s0 = ends[k]
    if k + 1 < len(ends):
        t1, s1 = ends[k + 1]
        pos = s0 if t1 <= t0 else s0 + min(max((now - t0) / (t1 - t0), 0.0), 1.0) * (s1 - s0)
    elif k > 0 and t0 > ends[k - 1][0]:
        t1, s1 = ends[k - 1]
        pos = s0 + (now - t0) * (s0 - s1) / (t0 - t1)
    else:
        pos = s0 + (now - t0) * 3.0
    return float(max(0.0, pos - cs))


def rate_target(letters, blocks):
    """Letters per block that finish the lyric inside `blocks`."""
    blocks = float(blocks)
    return float(letters) / blocks if blocks > 0 else float(letters)


def prior_target(prior_spl, blk):
    """Letters per block from the shelf's seconds of audio per lyric letter."""
    if not prior_spl or prior_spl <= 0 or blk <= 0:
        return None
    return float(blk) / float(prior_spl)


def target_for(timed, times, starts, cs, i, blk, blocks, letters, prior_spl=None):
    """Letters this block should advance: the timetable, then the shelf prior,
    then an even rate that finishes the lyric in `blocks`."""
    if timed:
        t = schedule_target(times, starts, cs, i * blk, blk)
        if t is not None:
            return t
    p = prior_target(prior_spl, blk)
    if p is not None:
        return p
    return rate_target(letters, blocks)


def _np(logits):
    torch = _torch()
    if torch is not None and torch.is_tensor(logits):
        logits = logits.detach().float().cpu().numpy()
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    return np.nan_to_num(x, nan=0.0, posinf=60.0, neginf=-60.0)


class Pacer:
    """One per take (row): auto and smooth keep state across blocks."""

    def __init__(self, mode="const", temp=0.4, temp_end=None, blocks=None):
        mode = str(mode or "const").strip().lower()
        if mode not in MODES:
            raise ValueError(f"unknown advance mode {mode!r} (choose from {', '.join(MODES)})")
        self.mode = mode
        self.temp = float(temp)
        self.temp_end = float(temp if temp_end is None else temp_end)
        if self.temp <= 0 or self.temp_end <= 0:
            raise ValueError("advance temperatures must be > 0")
        self.blocks = int(blocks) if blocks else None
        self.ema = None
        self.lag = 0.0
        self.zero_run = 0
        self.log = []          # per block: (advance, target, mean of the sampled distribution)

    def temperature(self, progress=0.0):
        """T for this block. progress is a block index when `blocks` is set
        (0 -> first block, blocks-1 -> last), else a 0..1 fraction of the lyric."""
        if self.mode != "ramp":
            return self.temp
        if self.blocks and self.blocks > 1:
            f = float(progress) / (self.blocks - 1)
        else:
            f = float(progress)
        f = min(max(f, 0.0), 1.0)
        return self.temp + (self.temp_end - self.temp) * f

    def want(self, score, target):
        """The mean the tilt aims at, from the tempered score.
        tilt: the timetable target when stamped, else the model's own pace.
        auto: that same pace, moved by the feedback toward the timetable."""
        k = score.size
        own = _mean(_softmax(score))
        if self.mode == "auto":
            w = own
            if target is not None:
                w += 0.35 * self.lag
            if self.zero_run > STALL:
                w += min(0.25 * (self.zero_run - STALL), 3.0)
        else:
            w = own if target is None else float(target)
        return float(np.clip(w, 0.0, k - 1))

    def probabilities(self, logits, progress=0.0, target=None):
        x = _np(logits)
        if self.mode == "smooth":
            self.ema = x.copy() if self.ema is None else 0.7 * self.ema + 0.3 * x
            x = self.ema
        score = x / self.temperature(progress)
        aim = self.mode in ("tilt", "auto") or (self.mode == "det" and target is not None)
        if aim:
            want = self.want(score, target)
            if self.mode == "tilt" and target is not None:
                base = _softmax(score)
                if want > _mean(base):
                    # A positive tilt can turn a negligible tail into a whole-line jump.
                    # Keep the model's usual strides and enough room to meet the target.
                    usual = int(np.searchsorted(np.cumsum(base), 0.99))
                    limit = max(usual, int(np.ceil(want)) + 1)
                    if limit < x.size - 1:
                        p = np.zeros_like(score)
                        p[:limit + 1] = _tilt(score[:limit + 1], want)
                        return p
            return _tilt(score, want)
        return _softmax(score)

    def sample(self, logits, progress=0.0, target=None, generator=None, intro=False):
        """-> advance for this block, in 0..len(logits)-1.
        progress: block index (with blocks) or cursor / letters (ramp). target:
        timetable letters for this block, None when unstamped. intro: the cursor
        is still on the first letter (a rest there is the intro, not a stall)."""
        torch = _torch()
        if self.mode in ("const", "ramp") and torch is not None and torch.is_tensor(logits):
            # the exact draw gen_song made before pacers: same takes for the same seed
            p_t = torch.softmax(logits.float().reshape(-1) / self.temperature(progress), -1)
            a = int(torch.multinomial(p_t[None], 1, generator=generator)[0, 0])
            m = float((p_t * torch.arange(p_t.numel(), device=p_t.device)).sum())
        else:
            p = self.probabilities(logits, progress, target)
            m = _mean(p)
            if self.mode == "det":
                lo = int(np.floor(m))
                a = lo + (1 if _uniform(generator) < m - lo else 0)
            else:
                a = _draw(p, generator)
            a = int(min(max(a, 0), p.size - 1))
        if self.mode == "auto":
            if target is not None:
                self.lag = float(np.clip(0.85 * self.lag + (float(target) - a), -8.0, 8.0))
            self.zero_run = self.zero_run + 1 if a == 0 and not intro else 0
        self.log.append((a, None if target is None else round(float(target), 3), round(m, 3)))
        return a

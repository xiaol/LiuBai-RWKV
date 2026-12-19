import itertools
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from pulse import pulse
from scipy.fft import rfft

d = Path(sys.argv[1])
cfg = json.loads((d / "gen.json").read_text())
emb = np.load(d / "emb.npy").astype(float)
assert emb.shape == (4, 8, 6, 1024)


def sims(v):
    return np.sum(emb * emb[:, v : v + 1], axis=-1)


fresh = sims(0)
old = sims(7)


def avg(x):
    return x[:, :, 1:].mean(-1)


def db(x):
    return 10 * np.log10(np.maximum(1e-12, np.mean(x * x, axis=(-2, -1))))


def spec(x):
    y = x.mean(-1).reshape(-1, 4800)
    spec = np.abs(rfft(y * np.hanning(4800), axis=-1)) ** 2
    bins = np.unique(np.round(np.geomspace(30, 16000, 28) / 10) * 10)
    a = np.array([spec[:, int(i / 10) : int(j / 10)].mean() for i, j in itertools.pairwise(bins)]) ** 0.5
    return a / np.maximum(np.linalg.norm(a), 1e-12)


def num(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


rows = []
stats = []
gain = float((d / "gain.txt").read_text())
for i in range(4):
    row = []
    vals = []
    for j in range(8):
        file = f"take-{i}-{j}.flac"
        x, sr = sf.read(d / file, dtype="float32")
        assert sr == 48000 and x.shape == (120 * sr, 2) and np.max(abs(x)) < 1 and np.isfinite(x).all()
        if i == j == 0:
            opening = x[: 55 * sr].copy()
        assert np.mean((x[: 55 * sr] - opening) ** 2) < 1e-9
        k = 188 * 15360
        left = x[k - sr : k]
        right = x[k : k + sr]
        delta = db(right) - db(left)
        match = spec(left) @ spec(right)
        secs = db(x.reshape(120, sr, 2))
        quiet = int((secs[61:] < -45).sum())
        bpm, beat, near, low = pulse(x[70 * sr :])
        a = x[70 * sr :].mean(1).reshape(50, sr)
        p = abs(rfft(a * np.hanning(sr), axis=1)) ** 2
        bass = np.median(p[:, 30:150].sum(1) / np.maximum(1e-12, p.sum(1)))
        vals.append(
            [
                delta,
                abs(delta),
                match,
                avg(fresh)[i, j],
                avg(old)[i, j],
                avg(fresh - old)[i, j],
                quiet,
                bass,
                beat,
                bpm,
                near,
            ]
        )
        row.append(
            {
                "file": file,
                "jump": num(delta),
                "match": num(match),
                "fresh": num(avg(fresh)[i, j]),
                "old": num(avg(old)[i, j]),
                "quiet": quiet,
                "bass": num(bass),
                "pulse": num(beat),
                "tempo": bpm,
                "levels": np.round(db(x.reshape(1200, sr // 10, 2)).astype(float), 1).tolist(),
            }
        )
    stats.append(vals)
    rows.append(row)
stats = np.asarray(stats)
names = ["jump", "absJump", "match", "fresh", "old", "margin", "quiet", "bass", "pulse", "bpm", "near128"]
for name, v in zip(names, stats.transpose(2, 0, 1)):
    print(name, "median", np.median(v, 0).round(3))
    if name in ["jump", "match", "margin", "quiet", "bass", "pulse", "near128"]:
        print(v.round(3))
print("fresh wins", (stats[:, :, 5] > 0).sum(0), "total quiet", stats[:, :, 6].sum(0))
print("margin 60-70s", np.median(fresh[:, :, 0] - old[:, :, 0], 0).round(3))
np.save(d / "stats.npy", stats)
summary = {name: num(np.median(v, 0)) for name, v in zip(names, stats.transpose(2, 0, 1))}
summary.update(wins=(stats[:, :, 5] > 0).sum(0).tolist(), sumquiet=stats[:, :, 6].sum(0).tolist())
report = {
    "files": rows,
    "summary": summary,
    "names": cfg["variants"],
    "seeds": cfg["seeds"],
    "prompts": cfg["prompts"],
    "blocks": cfg["blocks"],
    "gain": gain,
}
(d / "report.json").write_text(json.dumps(report))

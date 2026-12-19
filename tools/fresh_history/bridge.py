import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

d = Path(sys.argv[1])
r = json.loads((d / "report.json").read_text())
bridges = []
for i in range(4):
    fresh, sr = sf.read(d / f"take-{i}-0.flac", dtype="float32")
    old, _ = sf.read(d / f"take-{i}-7.flac", dtype="float32")
    k = 188 * 15360
    end = k + 8 * 15360
    t = np.linspace(0, np.pi / 2, end - k)[:, None]
    x = fresh.copy()
    x[:k] = old[:k]
    x[k:end] = old[k:end] * np.cos(t) + fresh[k:end] * np.sin(t)
    assert abs(x).max() < 1 and np.isfinite(x).all()
    name = f"bridge-{i}.flac"
    sf.write(d / name, x, sr, subtype="PCM_24")
    y, _ = sf.read(d / name, dtype="float32")
    assert np.array_equal(y[end:], fresh[end:])

    def db(a):
        return 10 * np.log10(np.maximum(1e-12, np.mean(a * a, (-2, -1))))

    jump = db(y[k : k + sr]) - db(y[k - sr : k])
    print(i, "jump", jump, "exact after", end / sr)
    bridges.append(
        {
            "file": name,
            "jump": float(jump),
            "levels": np.round(db(y.reshape(1200, sr // 10, 2)).astype(float), 1).tolist(),
        }
    )
r["bridges"] = bridges
r["summary"]["bridgeJump"] = float(np.median(np.abs([b["jump"] for b in bridges])))
(d / "listen.html").write_text(
    Path(__file__)
    .with_name("player.template")
    .read_text()
    .replace("__DATA__", json.dumps(r, allow_nan=False))
)

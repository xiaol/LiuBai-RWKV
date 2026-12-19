import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
m = json.loads((d / "gen.json").read_text())
z = np.load(d / "lat.npy").astype(float)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


for lo, hi in [(0, 8), (8, 50), (50, 246), (246, 1496)]:
    x = z[:, :, lo:hi]
    v = unit((x - x.mean(2, keepdims=True)).reshape(4, 8, -1))
    print(lo / 25, hi / 25, "centered latent cosine vs fresh and waltz over matched seeds")
    print(np.median((v * v[:, 0:1]).sum(-1), 0).round(3))
    print(np.median((v * v[:, 7:8]).sum(-1), 0).round(3))
if (d / "emb.npy").exists():
    e = np.load(d / "emb.npy").astype(float)
    for lo, hi in [(0, 1), (1, 6)]:
        q = e[:, :, lo:hi]
        # Compare against the other seeds to weaken the confound of matching noise.
        margin = []
        for i in range(len(q)):
            rest = np.delete(q, i, axis=0)
            gap = unit(rest[:, 0].mean(0)) - unit(rest[:, -1].mean(0))
            margin.append((q[i] * gap).sum(-1).mean(-1))
        margin = np.stack(margin)
        print("other-seed reference margin from", 60 + 10 * lo, "s", margin.round(3))
        print("wins", (margin > 0).sum(0), "median", np.median(margin, axis=0).round(3))

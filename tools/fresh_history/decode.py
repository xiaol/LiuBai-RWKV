import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from vae.msvae import MSVAE, MUQ

torch.set_grad_enabled(False)

d = Path(sys.argv[1])
meta = json.loads((d / "gen.json").read_text())
z = np.load(d / "lat.npy")
opening = np.load(d / "opening.npy")
assert z.shape == (4, 8, 1496, 64) and len(opening) == 1504
v = MSVAE("cuda", amp=True)
raw = []
for i, row in enumerate(z):
    for j, lat in enumerate(row):
        # Use the same aligned decoding windows through the opening in every file.
        y = np.concatenate([opening, lat])
        x = v.decode(torch.from_numpy(y)[None].cuda())[0].T.cpu().numpy()
        assert x.shape == (120 * 48000, 2) and np.isfinite(x).all()
        raw.append(x)
    print("decoded", i, "peak", max(float(abs(a).max()) for a in raw))
gain = min(1.0, 0.97 / max(float(abs(a).max()) for a in raw))
print("shared gain", gain)
(d / "gain.txt").write_text(str(gain))
for k, x in enumerate(raw):
    sf.write(d / f"take-{k // 8}-{k % 8}.flac", x * gain, 48000, subtype="PCM_24")
print("audio saved")
from muq import MuQ

model = MuQ.from_pretrained(str(Path(MUQ).resolve())).eval().cuda()


def feat(x):
    z = model(torch.from_numpy(x).cuda(), output_hidden_states=True).hidden_states[6].float().mean(1)
    return torch.nn.functional.normalize(z).cpu().numpy()


features = []
for x in raw:
    mono = resample_poly(x[60 * 48000 :].mean(1), 1, 2)
    features.append(feat(mono.reshape(6, 240000)))
np.save(d / "emb.npy", np.stack(features).reshape(4, 8, 6, 1024))
print("features saved")

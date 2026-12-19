"""Render paired instrumental continuations with different amounts of history."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tools import gen_song as g

torch.set_grad_enabled(False)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ckpt", type=Path, required=True)
parser.add_argument(
    "--opening", type=Path, required=True, help="MSVAE waltz latents, at least 1504 frames by 64 channels"
)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
d = args.out
d.mkdir(parents=True, exist_ok=True)
start = 188
opening = np.load(args.opening)[: start * 8].copy()
if opening.shape != (start * 8, 64) or not np.isfinite(opening).all():
    raise ValueError("Expected at least 60.16 s of finite MSVAE latents with 64 channels")
source = g.SP.build(
    {"title": "Waltz in D Major for Piano, Violin and Cello", "instrumental": True}, [], 0, req="Make a song."
)
target = g.SP.build(
    {
        "title": "Neon Circuit",
        "style": "instrumental electro house, 128 BPM, 4/4, four-on-the-floor kick drum, pumping synth bass, bright arpeggiated synthesizers, crisp hi-hats",
        "instrumental": True,
    },
    [],
    0,
    req="Make a song.",
)
prompts = [source, target]
seeds = [2458311767, 2073153126, 3936625142, 3399584658]
print("target", target)
counts = [0, 1, 2, 3, 6, 10, 13]
variants = ["fresh"] + [f"{k * 0.32:.2f}s" for k in counts[1:]] + ["original"]
n = len(variants)
B = len(seeds) * n
length = 187
t0 = time.monotonic()
sd = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
with torch.device("meta"):
    M = g.LiuBaiH(lora=sd["args"]["lora"], blk=8, n_mark=g.N_MARK, n_stanza=True)
M.load_state_dict(sd["M"], assign=True)
M = M.to(torch.bfloat16).eval().cuda()
mu, s = [sd[k].cuda() for k in ["lat_m", "lat_s"]]
del sd

w = torch.from_numpy(g.windows([], np.zeros(B, dtype=np.int64), M.wb, M.wf)).cuda()
adv = torch.zeros(B, device="cuda", dtype=torch.long)
ts = torch.linspace(0, 1, 25, device="cuda")


def step(c, z):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        M.step_hidden(z, w[: c[0]["S"].shape[0]], c)


def repeat(c, b):
    return [{k: v.expand(b, *v.shape[1:]).clone() for k, v in l.items()} for l in c]


prefix = []
for p in prompts:
    tokens = torch.tensor([g.prompt_ids(p, 1536)], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        c = M.cache_init(1, "cuda", tokens)
    step(c, None)
    prefix.append(c)
# Histories are aligned to the first unsampled block of every branch.
z0 = ((torch.from_numpy(opening).cuda() - mu) / s).reshape(start, 1, 512)


def replay(p, count):
    if count == 0:
        return p
    tmp = repeat(p, 2)
    for block in z0[-count:]:
        step(tmp, block.expand(2, -1))
    return [{k: v[:1].clone() for k, v in l.items()} for l in tmp]


sources = [replay(prefix[1], k) for k in counts] + [replay(prefix[0], start)]
c = [{k: torch.cat([r[i][k] for r in sources] * len(seeds)) for k in l} for i, l in enumerate(prefix[0])]
assert not M.lattn
prev = z0[-1].expand(B, -1).contiguous()
prev[::n].zero_()
generators = [torch.Generator(device="cuda").manual_seed(k) for k in seeds]
timings = []
outputs = []
G = None
for i in range(length):
    before = time.monotonic()
    x = torch.stack([torch.randn(M.D, device="cuda", generator=gen) for gen in generators]).repeat_interleave(
        n, 0
    )
    if G is None:
        G = g.GraphedVelocity(M, c, x, ts[0].expand(B).contiguous(), w, adv, prev)
    else:
        G.load(c, w, adv, prev)
    y = g.sample_flow_block(x, ts, "euler", M, G, w, adv, c, prev, lambda x: x, None)
    outputs.append(y.cpu().numpy())
    step(c, y)
    prev = y
    torch.cuda.synchronize()
    timings.append(time.monotonic() - before)
    if i % 25 == 0:
        print("block", i, "elapsed", round(time.monotonic() - t0))
lat = np.stack(outputs, 1).reshape(B, length * 8, 64) * s.cpu().numpy() + mu.cpu().numpy()
lat = lat.reshape(len(seeds), n, -1, 64)
assert np.isfinite(lat).all()
np.save(d / "lat.npy", lat)
np.save(d / "opening.npy", opening)
meta = {
    "variants": variants,
    "blocks": counts + [None],
    "prompts": prompts,
    "seeds": seeds,
    "start": start,
    "length": length,
    "steps": 24,
    "cfg": False,
    "timings": timings,
    "checkpoint": str(args.ckpt),
    "opening": str(args.opening),
}
(d / "gen.json").write_text(json.dumps(meta, indent=2))
print("done", time.monotonic() - t0)

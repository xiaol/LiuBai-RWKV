"""Render the README / paper figures: overview, hybrid mask on RWKV-7, flow matching (train vs sample), gated vs state fork.
run: /root/anaconda3/envs/rwkv_py312/bin/python docs/figures/liubai_figures.py  (writes <name>.svg / .pdf next to this file)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "svg.fonttype": "none", "mathtext.fontset": "dejavusans"})
ink, blue, teal, grey, red, violet = "#182739", "#275889", "#116D69", "#6B7782", "#A23B32", "#5B4A9B"
fill = dict(blue="#EAF1FA", teal="#E5F3EF", grey="#F1F3F5", red="#FBEDEB", violet="#F0EDF8", white="white")
OUT = Path(__file__).parent
PREVIEW = "--png" in sys.argv
FS = 0.82                                                     # font scale: 1 canvas unit = 0.72 pt


class Canvas:
    def __init__(s, w, h):
        s.f = plt.figure(figsize=(w / 100, h / 100))
        s.a = s.f.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0)); s.a.axis("off"); s.w, s.h = w, h

    def label(s, x, y, text, size=8, color=ink, weight="normal", align="center", va="center", **kw):
        s.a.text(x, y, text, ha=align, va=va, fontsize=size * FS, color=color, fontweight=weight, **kw)

    def box(s, x, y, w, h, fc, ec, ls="-", lw=0.85, r=4):
        s.a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", linewidth=lw,
                                     facecolor=fc, edgecolor=ec, linestyle=ls))

    def tbox(s, x, y, w, h, title, lines=(), fc=fill["blue"], ec=blue, ls="-", tsize=8.5, lsize=7):
        s.box(x, y, w, h, fc, ec, ls)
        n = len(lines); top = y + h / 2 - 6.5 * n
        s.label(x + w / 2, top, title, tsize, ec if ec not in (grey,) else ink, "bold")
        for k, t in enumerate(lines): s.label(x + w / 2, top + 13 * (k + 1), t, lsize)

    def arrow(s, p, q, color=ink, style="-|>", lw=0.95, ls="-", rad=0):
        s.a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                     mutation_scale=8, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

    def line(s, xs, ys, color=ink, lw=0.95, ls="-"):
        s.a.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt")

    def rule(s, y): s.line([20, s.w - 20], [y, y], "#BBC6CE", 0.7)

    def save(s, name):
        for ext in (".pdf", ".svg") + ((".png",) if PREVIEW else ()):
            s.f.savefig(OUT / f"{name}{ext}", facecolor="white", dpi=200)
        plt.close(s.f)


def legend(c, y, items, x=20):
    for kind, text in items:
        fc, ec, ls = dict(blue=(fill["blue"], blue, "-"), teal=(fill["teal"], teal, "-"), grey=(fill["grey"], grey, "-"),
                          loss=(fill["red"], red, "--"), inf=(fill["violet"], violet, "-"), white=("white", ink, "-"))[kind]
        c.box(x, y - 6, 14, 12, fc, ec, ls, r=2); c.label(x + 19, y, text, 7.3, align="left"); x += 30 + 4.4 * len(text)


# ---------------------------------------------------------------------------------------------------------------- overview
def overview():
    c = Canvas(710, 470)
    c.label(20, 18, "LiuBai-RWKV: one RWKV-7 stack is both the song LM and the flow head", 11, weight="bold", align="left")
    c.label(20, 36, "Prompt → 5.1 B RWKV-7 → MSVAE latents block by block (8 frames = 320 ms) → 48 kHz stereo. "
            "No audio tokens, no attention.", 7.5, grey, align="left")
    # inputs
    X0, W0 = 20, 132
    c.tbox(X0, 56, W0, 58, "Text prompt", ("RWKV chat template", "title · lang · style · marks", "timed lyric lines, ≤ 1536 tok"),
           fill["white"], ink)
    c.tbox(X0, 126, W0, 46, "Lyric cursor window", ("romanised letters", "4 behind + 20 ahead"), fill["white"], ink)
    c.tbox(X0, 184, W0, 46, r"Previous block  $z_{i-1}$", ("clean, 8 × 64 MSVAE", "frames at 25 Hz"), fill["white"], ink)
    c.tbox(X0, 242, W0, 46, r"Noisy block  $x_t$", (r"8 × 64, flow time $t$", r"$x_t=(1-t)\,\epsilon+t\,z_i$"), fill["white"], ink)
    # embeddings
    X1, W1 = 172, 104
    c.tbox(X1, 70, W1, 30, "token embedding", ("frozen",), fill["grey"], grey, tsize=7.5, lsize=6.5)
    c.tbox(X1, 134, W1, 30, "Linear 24·64 → 2560", ("+ advance embedding",), fill["teal"], teal, tsize=7.5, lsize=6.5)
    c.tbox(X1, 192, W1, 30, "Linear 512 → 2560", ("A row of block i",), fill["blue"], blue, tsize=7.5, lsize=6.5)
    c.tbox(X1, 244, W1, 42, "Linear 64 → 2560", ("+ frame position", r"+ embedding of $t$"), fill["teal"], teal, tsize=7.5, lsize=6.5)
    for y in (85, 149, 207, 265): c.arrow((X0 + W0, y), (X1, y))
    # backbone
    X2, W2, Y2, H2 = 300, 214, 56, 232
    c.box(X2, Y2, W2, H2, "white", ink, lw=1.1)
    c.label(X2 + W2 / 2, Y2 + 14, "RWKV-7 x070 × 32 layers", 9, weight="bold")
    c.label(X2 + W2 / 2, Y2 + 28, "d 2560 · 40 heads × 64 · init g1k-3b", 7)
    c.tbox(X2 + 10, Y2 + 42, W2 - 20, 74, "Text + A rows  (AR stream)",
           ("pretrained weights, causal", "write the per-layer WKV state S", "token shift skips F rows",
            "exact: never reads any F row"), fill["blue"], blue, lsize=6.8)
    c.tbox(X2 + 10, Y2 + 146, W2 - 20, 78, "F rows  (flow expert)",
           ("same weights + zero-init full-rank deltas", "on r · out · FFN k, v (+2.1 B), adaLN(t)",
            "read S only: w = 1, k = 0, a = 0", "forward + backward token shift in block"), fill["teal"], teal, lsize=6.8)
    c.arrow((X2 + W2 / 2, Y2 + 116), (X2 + W2 / 2, Y2 + 146), blue)
    c.label(X2 + W2 / 2 + 6, Y2 + 131, r"read $S_i$ (every layer)", 7, blue, align="left")
    c.line([X1 + W1, 290], [85, 85]); c.line([290, 290], [85, 140]); c.arrow((290, 140), (X2 + 10, 140))
    c.line([X1 + W1, 290], [207, 207]); c.line([290, 290], [207, 155]); c.arrow((290, 155), (X2 + 10, 155))
    c.arrow((X1 + W1, 149), (290, 149), teal); c.line([284, 284], [149, 245], teal)
    c.arrow((284, 245), (X2 + 10, 245), teal); c.arrow((X1 + W1, 265), (X2 + 10, 265), teal)
    # outputs
    X3, W3 = 540, 150
    c.tbox(X3, 100, W3, 44, "Advance head", (r"cursor step $a_i\in\{0..23\}$ letters", "timestamps gate line entry"),
           fill["blue"], blue, lsize=6.8)
    c.tbox(X3, 210, W3, 44, "adaLN + Linear 2560 → 64", (r"velocity $v_\theta(x_t, t \mid S_i)$", "per frame"),
           fill["teal"], teal, tsize=7.8, lsize=6.8)
    c.arrow((X2 + W2 - 10, 122), (X3, 122), blue); c.arrow((X2 + W2 - 10, 232), (X3, 232), teal)
    # losses
    c.tbox(X3, 56, W3, 32, r"loss  0.2 · CE($a_i$)", ("MMS / YRC letter timings",), fill["red"], red, "--", 7.8, 6.5)
    c.tbox(X3, 266, W3, 32, "loss  flow MSE", (r"to $z_i-\epsilon$, dims 32–63 × 3",), fill["red"], red, "--", 7.8, 6.5)
    c.arrow((X3 + W3 / 2, 100), (X3 + W3 / 2, 88), red, ls="--"); c.arrow((X3 + W3 / 2, 254), (X3 + W3 / 2, 266), red, ls="--")
    # inference row
    c.rule(318)
    c.label(20, 334, "At generation time, for each block i:", 8.5, weight="bold", align="left")
    Y4 = 350
    steps = [("A step", ("1 recurrent token", r"writes $S_i$"), fill["blue"], blue),
             ("24 Euler steps", (r"8 F rows read $S_i$", "cond + null in one batch"), fill["violet"], violet),
             ("CFG 3", (r"$v=v_\varnothing+3\,(v_c-v_\varnothing)$",), fill["violet"], violet),
             (r"block $z_i$", ("8 × 64 latents", "= 320 ms"), fill["teal"], teal),
             ("MSVAE decoder", ("frozen, Apache-2.0", "→ 48 kHz stereo"), fill["grey"], grey)]
    xs = [20, 152, 284, 416, 548]
    for x, (t, ls_, fc, ec) in zip(xs, steps): c.tbox(x, Y4, 118 if x < 548 else 142, 50, t, ls_, fc, ec, lsize=6.8)
    for a, b in zip(xs[:-1], xs[1:]): c.arrow((a + 118, Y4 + 25), (b, Y4 + 25))
    c.line([475, 475], [Y4 + 50, Y4 + 66]); c.line([475, 79], [Y4 + 66, Y4 + 66])
    c.arrow((79, Y4 + 66), (79, Y4 + 50))
    c.label(277, Y4 + 74, r"$z_i$ is the input of the next A step ($A_{i+1}$); the cursor advances by $a_i$", 7, grey)
    legend(c, 456, [("blue", "AR stream, writes state"), ("teal", "flow expert, read-only"), ("grey", "frozen"),
                    ("inf", "sampling only"), ("loss", "training loss"), ("white", "input")])
    c.save("liubai_overview")


# ---------------------------------------------------------------------------------------------------------------- mask
def mask():
    c = Canvas(710, 440)
    c.label(20, 18, "a   Hybrid AR / NAR mask, drawn as attention", 11, weight="bold", align="left")
    c.label(372, 18, "b   The same mask on RWKV-7, no attention", 11, weight="bold", align="left")
    toks = ["T", "T"] + sum([[f"A{i}"] + [f"f{j}" for j in range(1, 5)] for i in range(3)], [])
    blk = [-1, -1] + sum([[i] * 5 for i in range(3)], []); isf = [t.startswith("f") for t in toks]
    n, cs, X, Y = len(toks), 15, 52, 64
    col = dict(ar=blue, read="#9DB9D8", fr=teal, no="white")
    for q in range(n):
        for k in range(n):
            if not isf[q]: kind = "ar" if (k <= q and not isf[k]) else "no"
            else:
                if isf[k]: kind = "fr" if blk[k] == blk[q] else "no"
                else: kind = "read" if (k < q and (blk[k] <= blk[q])) else "no"
            c.a.add_patch(Rectangle((X + k * cs, Y + q * cs), cs, cs, facecolor=col[kind], edgecolor="#D5DCE2", lw=0.4))
    for i, t in enumerate(toks):
        lab = t if t == "T" else (rf"$A_{t[1]}$" if t[0] == "A" else rf"$f_{t[1]}$")
        clr = grey if t == "T" else (blue if t[0] == "A" else teal)
        c.label(X - 6, Y + i * cs + cs / 2, lab, 6.8, clr, align="right"); c.label(X + i * cs + cs / 2, Y - 7, lab, 6.8, clr)
    for b in range(3):                                                         # block outlines
        o = 2 + 5 * b + 1; c.a.add_patch(Rectangle((X + o * cs, Y + o * cs), 4 * cs, 4 * cs, fill=False, ec=teal, lw=1.2))
    c.label(X + n * cs / 2, Y + n * cs + 14, "key (what can be seen)", 7, grey)
    c.label(X - 34, Y + n * cs / 2, "query (row)", 7, grey, rotation=90)
    ly = Y + n * cs + 34
    for k, (kind, t) in enumerate([("ar", "causal, AR stream"), ("read", "history read by a flow frame"),
                                   ("fr", "bidirectional inside the block"), ("no", "blocked")]):
        yy = ly + 14 * k; c.a.add_patch(Rectangle((X, yy - 5), 10, 10, facecolor=col[kind], edgecolor="#AAB4BD", lw=0.5))
        c.label(X + 16, yy, t, 7.2, align="left")
    c.label(X, ly + 62, "T = text prompt tokens, 4 frames per block drawn (8 in s1)", 6.8, grey, align="left")
    # b: mechanism per cell
    X2, Y2 = 372, 44
    rows = [("A → A", "causal", blue, "stock WKV recurrence over text + A rows;", "token shift of an A row skips the F rows"),
            ("A → F", "blocked", ink, "on F rows decay logit −1e4 (w = 1), k = 0, a = 0:",
             "S passes unchanged → A rows are bit-exact"),
            ("F → A", "full", "#4F7DAE", r"each F row reads $S_i$ with its own receptance $r$", "in all 32 layers (= NAR queries on the AR cache)"),
            ("F ↔ F", "in block", teal, "forward + zero-init backward token shift", "2 frames / layer / direction → all 8 within 2 layers")]
    for k, (cell, kind, clr, l1, l2) in enumerate(rows):
        y = Y2 + 46 * k; c.box(X2, y, 318, 40, "white", "#C9D2DA")
        c.label(X2 + 10, y + 13, cell, 8.5, clr, "bold", align="left"); c.label(X2 + 10, y + 28, kind, 7, grey, align="left")
        c.label(X2 + 66, y + 13, l1, 7, align="left"); c.label(X2 + 66, y + 28, l2, 7, align="left")
    # state strip
    ys = 250; c.label(X2, ys - 14, "State over the sequence (one layer):", 8, weight="bold", align="left")
    x = X2; seq = ["T", "A", "f", "f", "f", "f", "A", "f", "f", "f", "f", "A"]
    lvl = 0
    for k, t in enumerate(seq):
        w = 24 if t != "f" else 22; fc, ec = ((fill["grey"], grey) if t == "T" else (fill["blue"], blue) if t == "A" else (fill["teal"], teal))
        c.box(x, ys, w - 3, 18, fc, ec, r=2); c.label(x + (w - 3) / 2, ys + 9, t if t != "f" else "f", 7, ec)
        if t != "f": lvl += 1
        c.line([x, x + w], [ys + 42 - 4 * lvl] * 2, blue, 1.4)
        if t == "f": c.arrow((x + (w - 3) / 2, ys + 42 - 4 * lvl), (x + (w - 3) / 2, ys + 19), teal, lw=0.7)
        x += w
    c.label(X2, ys + 56, "S changes only on text / A rows (blue line steps); flow frames read it", 7, align="left")
    c.label(X2, ys + 69, "and leave it as is. One forward pass gives all flow losses, the stock", 7, align="left")
    c.label(X2, ys + 82, "rwkv7 kernel is used unchanged, and the flow loss still trains", 7, align="left")
    c.label(X2, ys + 95, "the A stream through S.  Checked: ∂A/∂F = 0, A bit-identical.", 7, align="left")
    c.save("liubai_mask")


# ---------------------------------------------------------------------------------------------------------------- flow
def flow():
    c = Canvas(710, 420)
    c.label(20, 18, "a   Training: one forward pass per song, no ODE steps", 11, weight="bold", align="left")
    ax = c.f.add_axes([40 / 710, 1 - 168 / 420, 190 / 710, 110 / 420])
    t = np.linspace(1e-3, 1 - 1e-3, 400); d = np.exp(-0.5 * np.log(t / (1 - t)) ** 2) / (t * (1 - t) * np.sqrt(2 * np.pi))
    ax.fill_between(t, d, color=fill["teal"]); ax.plot(t, d, color=teal, lw=1.2)
    ax.vlines(np.linspace(0, 1, 25), -0.32, -0.08, color=violet, lw=0.8); ax.set_ylim(-0.38, d.max() * 1.15)
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0 noise", "0.5", "1 clean"], fontsize=6.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=2, colors=ink)
    c.label(135, 50, r"training $t\sim\mathrm{sigmoid}(\mathcal{N}(0,1))$", 7.2, teal)
    c.label(135, 198, "violet ticks = the 24-step Euler grid at sampling", 6.8, violet)
    X = 262
    c.tbox(X, 46, 136, 54, "Whole song in", ("~650 blocks → A rows (clean)", "≤ 300 s, 1 song / GPU"), fill["blue"], blue, lsize=6.8)
    c.tbox(X, 116, 136, 66, "Sampled F rows", ("192 random blocks", "× 2 noise draws each", r"= 384 $(x_t, t)$ pairs / song"),
           fill["teal"], teal, lsize=6.8)
    c.arrow((X + 136, 73), (X + 160, 73)); c.arrow((X + 136, 149), (X + 160, 149))
    c.tbox(X + 160, 46, 128, 136, "One forward", ("~3.9 k rows / song", "(80 % are F rows)", "", "4 × A100-40GB, FSDP2",
                                                   "≈ 4 s / step", "30–32 GB / GPU"), "white", ink, lsize=6.8)
    c.arrow((X + 288, 114), (X + 306, 114))
    c.tbox(X + 306, 46, 122, 136, "Loss", (r"$\|v_\theta-(z-\epsilon)\|^2$", "dims 32–63 × 3", "+ 0.2 · CE(advance)", "",
                                           "prompt nulled p 0.1", "(for CFG)"), fill["red"], red, "--", lsize=6.8)
    c.rule(206)
    c.label(20, 224, "b   Sampling: blocks in order, 24 Euler steps per block", 11, weight="bold", align="left")
    Y = 246
    c.tbox(20, Y + 20, 110, 56, r"$A_i$ step", ("1 token, 32 layers", r"writes $S_i$", r"input $z_{i-1}$ + cursor"), fill["blue"], blue, lsize=6.8)
    c.box(150, Y, 400, 96, "white", violet, "--"); c.label(160, Y + 11, r"repeat 24 ×   ($k$ = 0 … 23,  $t_k = k/24$)", 7.5, violet, "bold", align="left")
    c.tbox(162, Y + 26, 120, 56, "F rows", (r"8 frames of $x_{t_k}$", r"read $S_i$ (read-only)", "cond + null batch"), fill["teal"], teal, lsize=6.8)
    c.tbox(298, Y + 26, 110, 56, "CFG 3", (r"$v=v_\varnothing+3(v_c-v_\varnothing)$",), fill["violet"], violet, lsize=6.8)
    c.tbox(424, Y + 26, 114, 56, "Euler", (r"$x\leftarrow x+v\,/\,24$", "CUDA graph"), fill["violet"], violet, lsize=6.8)
    c.arrow((130, Y + 48), (162, Y + 54)); c.arrow((282, Y + 54), (298, Y + 54)); c.arrow((408, Y + 54), (424, Y + 54))
    c.arrow((481, Y + 26), (222, Y + 26), violet, rad=0.0, ls=":")
    c.tbox(574, Y + 20, 116, 56, r"block $z_i$", ("8 × 64 = 320 ms", r"→ input of $A_{i+1}$"), fill["teal"], teal, lsize=6.8)
    c.arrow((550, Y + 48), (574, Y + 48)); c.line([632, 632], [Y + 76, Y + 110]); c.line([632, 75], [Y + 110, Y + 110])
    c.arrow((75, Y + 110), (75, Y + 76))
    c.label(20, Y + 132, "4-min song = 750 blocks × 24 steps ≈ 18 k flow passes of 16 rows (8 cond + 8 null) against a fixed state; "
            "no KV cache grows.", 7.2, align="left")
    c.label(20, Y + 147, "Training draws t from the middle, the Euler grid spaces steps evenly; fewer / non-uniform steps "
            "not tested on s1 yet.", 7.2, grey, align="left")
    c.save("liubai_flow")


# ---------------------------------------------------------------------------------------------------------------- fork
def fork():
    c = Canvas(710, 330)
    P = [(20, "a   Now (s1): read-only gate"), (258, "b   State fork (not in s1)"), (486, "c   Where a fork pays: branching")]
    for x, t in P: c.label(x, 18, t, 9.5, weight="bold", align="left")
    def frames(x0, y, n=4, step=44, color=teal, chain=False):
        for j in range(n):
            c.box(x0 + j * step, y, 30, 22, fill["teal"], color, r=2); c.label(x0 + j * step + 15, y + 11, rf"$f_{j+1}$", 7.5, color)
            if chain and j < n - 1: c.arrow((x0 + j * step + 30, y + 11), (x0 + (j + 1) * step, y + 11), teal)
    # a
    c.tbox(30, 44, 196, 28, r"$S_i$  (after $A_i$)", (), fill["blue"], blue)
    frames(40, 116)
    for j in range(4): c.arrow((55 + 44 * j, 72), (55 + 44 * j, 116), blue, lw=0.8)
    c.box(98, 86, 60, 15, "white", "white"); c.label(128, 94, "read only", 7, blue)
    c.arrow((226, 58), (246, 58), blue); c.label(236, 48, r"$S_i$", 7, blue)
    for k, t in enumerate(["F rows read S, never write it", "in-block mixing: token shift only", "stock kernel, one forward,",
                           "A stream bit-exact", "", "toy eval loss 0.81 (d 64, 2 seeds)"]):
        c.label(30, 162 + 13 * k, t, 7, grey if t.startswith("toy") else ink, align="left")
    # b
    c.tbox(268, 44, 196, 28, r"$S_i$  (after $A_i$)", (), fill["blue"], blue)
    c.arrow((366, 72), (366, 86), blue); c.tbox(288, 86, 156, 22, r"copy  $\tilde S$  (scratch)", (), "white", teal, "--", 7.5)
    frames(280, 128, chain=True)
    for j in range(4): c.arrow((295 + 44 * j, 108), (295 + 44 * j, 128), teal, "<|-|>", lw=0.7)
    c.label(452, 120, "write", 6.5, teal, align="left"); c.label(452, 140, "+ read", 6.5, teal, align="left")
    for k, t in enumerate(["frames write their own k, v into the copy;", "copy is discarded after the block",
                           "fork1: one pass ≈ +0–5 % step time", "fork2: block fed twice ≈ +75 % rows",
                           "needs a WKV kernel with state in / out", "+ state gradient (~2–4 days)",
                           "toy eval loss 0.69 (fork1) / 0.60–0.66 (fork2);", "in-block agreement unreliable"]):
        c.label(268, 162 + 13 * k, t, 7, grey if t.startswith(("toy", "in-block")) else ink, align="left")
    # c
    c.tbox(496, 44, 92, 40, r"snapshot $S_b$", ("section boundary", "21 MB (32 layers)"), fill["blue"], blue, lsize=6.3)
    for k in range(3):
        y = 100 + 26 * k
        c.arrow((588, 64), (608, y + 9), blue, lw=0.8)
        c.box(608, y, 82, 18, fill["teal"], teal, r=2); c.label(649, y + 9, f"section draft {k + 1}", 6.8, teal)
    c.tbox(546, 184, 144, 34, "reward", ("Qwen3-ASR PER / latent CTC", ), fill["red"], red, "--", 7.8, 6.3)
    c.arrow((649, 172), (649, 184), red, ls="--")
    for k, t in enumerate(["search: keep the best draft", "PT3 / section GRPO: gradient through", "a section started from a saved state",
                           "same kernel → learned S0 (state tuning)"]):
        c.label(496, 232 + 13 * k, t, 7, align="left")
    c.rule(292)
    c.label(20, 310, "Verdict: keep (a) for pre-training; build the state-in / state-gradient kernel after s1 for (c), "
            "and run (a) vs (b) at 208M for the paper.", 7.5, weight="bold", align="left")
    c.save("liubai_fork")


if __name__ == "__main__":
    overview(); mask(); flow(); fork()

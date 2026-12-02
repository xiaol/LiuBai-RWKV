"""Render the whole-song architecture figure for the README and paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "svg.fonttype": "none", "mathtext.fontset": "dejavusans"})
figure = plt.figure(figsize=(7.1, 4.05))
axes = figure.add_axes([0, 0, 1, 1], xlim=(0, 710), ylim=(405, 0))
axes.axis("off")
ink, blue, teal = "#182739", "#275889", "#116D69"


def label(left, top, text, size=8, color=ink, weight="normal", align="center"):
    axes.text(left, top, text, ha=align, va="center", fontsize=size,
              color=color, fontweight=weight)


def box(left, top, width, height, fill, edge):
    axes.add_patch(FancyBboxPatch((left, top), width, height,
                   boxstyle="round,pad=0,rounding_size=4", linewidth=0.85,
                   facecolor=fill, edgecolor=edge))


def arrow(start, end, color=ink, style="-|>"):
    axes.annotate("", xy=end, xytext=start,
                  arrowprops=dict(arrowstyle=style, color=color, lw=0.95,
                                  shrinkA=0, shrinkB=0, mutation_scale=8))


label(20, 19, "a   Song history across blocks", 11, weight="bold", align="left")
label(20, 47, "The text prompt initializes the recurrent state.", align="left")
positions = (72, 285, 498)
for index, left in enumerate(positions):
    subscript = ("i-1", "i", "i+1")[index]
    box(left, 77, 143, 40, "#EAF1FA", blue)
    label(left + 71.5, 97, rf"RWKV update  $A_{{{subscript}}}$", 9, blue)
    if index < 2:
        arrow((left + 143, 97), (left + 207, 97), blue)
        label(left + 177, 83, rf"$S_{{{subscript}}}$", color=blue)
        arrow((left + 71, 117), (left + 71, 155), teal)
        label(left + 79, 136, "read state", 7.5, teal, align="left")
        box(left, 158, 143, 39, "#E5F3EF", teal)
        label(left + 71.5, 178, rf"Flow block  $z_{{{subscript}}}$", 9, teal)
        axes.plot([left + 143, left + 180, left + 180], [178, 178, 121],
                  color=ink, lw=0.95)
        arrow((left + 180, 121), (left + 210, 111))
label(509, 169, "Finished audio feeds", align="left")
label(509, 185, "the next update.", align="left")

axes.plot([20, 690], [217, 217], color="#BBC6CE", lw=0.7)
label(20, 239, "b   Inside one flow block", 11, weight="bold", align="left")
label(690, 239, "8 frames  /  320 ms", color=teal, align="right")
box(59, 266, 593, 28, "#EAF1FA", blue)
label(355, 280, r"Per-layer WKV state  $S_i$   ·   fixed throughout flow refinement", 8.5, blue)
for index in range(8):
    center = 92 + 75 * index
    arrow((center, 294), (center, 318), blue)
    box(center - 21, 320, 42, 28, "#E5F3EF", teal)
    label(center, 334, rf"$f_{index+1}$", 9, teal)
    if index < 7:
        arrow((center + 23, 334), (center + 52, 334), teal, "<->")
label(355, 368, "Each frame queries song history and exchanges features with its neighbors.", 8)
label(355, 387, "Bidirectional token shifts accumulate across 32 layers.", 8)

output = Path(__file__).with_suffix("")
for extension in (".pdf", ".svg"):
    figure.savefig(output.with_suffix(extension), facecolor="white")

"""
Schematic Jablonski diagram used in the Theory section of the paper (Fig. 1).

No input data. Output:
  figures/jablonski_diagram.pdf / .png

Run:
  python jablonski_diagram.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})

S0, S1, T1 = 0.0, 6.0, 4.4
VIB = 0.35  # vibrational level spacing
SX = (0.8, 5.0)   # singlet column x-range
TX = (5.9, 8.0)   # triplet column x-range

fig, ax = plt.subplots(figsize=(5.2, 5.0))


def levels(y0, xr, n=3):
    ax.plot(xr, [y0, y0], color="black", lw=2.6)
    for k in range(1, n + 1):
        ax.plot(xr, [y0 + k * VIB] * 2, color="black", lw=0.9)


def wavy(x0, y0, x1, y1, amp=0.07, waves=None, color="0.25"):
    L = np.hypot(x1 - x0, y1 - y0)
    if waves is None:
        waves = max(2, int(L / 0.25))
    t = np.linspace(0, 1, 400)
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    x = x0 + (x1 - x0) * t + amp * np.sin(2 * np.pi * waves * t) * nx
    y = y0 + (y1 - y0) * t + amp * np.sin(2 * np.pi * waves * t) * ny
    ax.plot(x[:-15], y[:-15], color=color, lw=1.3)
    ax.add_patch(FancyArrowPatch((x[-15], y[-15]), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=10, color=color, lw=1.3))


def arrow(x, y0, y1, color, ls="-"):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=2.4, linestyle=ls))


levels(S0, SX)
levels(S0, (SX[1], TX[1]))
levels(S1, SX)
levels(T1, TX)

ax.text(0.7, S0, r"$S_0$", ha="right", va="center", fontsize=17)
ax.text(0.7, S1, r"$S_1$", ha="right", va="center", fontsize=17)
ax.text(8.1, T1, r"$T_1$", ha="left", va="center", fontsize=17)

# absorption
arrow(1.2, S0, S1 + 3 * VIB, "#1f4fd1")
ax.text(1.6, 2.9, "absorption (455 nm)", rotation=90, color="#1f4fd1", fontsize=13,
        ha="center", va="center")
# vibrational relaxation in S1 and S0
wavy(2.0, S1 + 3 * VIB, 2.0, S1 + 0.02, waves=4)
ax.text(2.1, S1 + 4.6 * VIB, "vibrational\nrelaxation", fontsize=11, color="0.25", va="center")
wavy(3.2, S0 + 1.1 * VIB, 3.2, S0 + 0.02, waves=3)
# fluorescence
arrow(2.85, S1, S0 + 2 * VIB, "#1a9a3a")
ax.text(3.25, 3.2, "fluorescence", rotation=90, color="#1a9a3a", fontsize=13,
        ha="center", va="center")
# internal conversion
wavy(3.95, S1, 3.95, S0 + 3 * VIB, waves=14)
ax.text(4.5, 2.6, "internal\nconversion", rotation=90, fontsize=11, color="0.25",
        ha="center", va="center")
# intersystem crossing
wavy(4.9, S1, 6.2, T1 + 1.0 * VIB, waves=4)
ax.text(5.9, S1 + 0.75, "intersystem\ncrossing", fontsize=11, color="0.25", va="center")
wavy(6.4, T1 + 1.0 * VIB, 6.4, T1 + 0.02, waves=2)
# phosphorescence
arrow(7.4, T1, S0 + 1.0 * VIB, "#c0392b", ls="--")
ax.text(7.8, 2.2, "phosphorescence", rotation=90, color="#c0392b", fontsize=13,
        ha="center", va="center")

# energy axis
ax.annotate("", xy=(0.0, 7.8), xytext=(0.0, -0.4),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
ax.text(-0.3, 3.7, "Energy (schematic)", rotation=90, fontsize=14, ha="center", va="center")

ax.set_xlim(-0.6, 8.8)
ax.set_ylim(-0.5, 8.0)
ax.axis("off")
figures = Path(__file__).resolve().parent / "figures"
figures.mkdir(exist_ok=True)
fig.savefig(figures / "jablonski_diagram.pdf", bbox_inches="tight")
fig.savefig(figures / "jablonski_diagram.png", bbox_inches="tight", dpi=230)

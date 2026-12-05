"""
Part 3 - decay of the fluorescence along the beam (smartphone images).

The beam profiles themselves are extracted from the photographs by the
image-analysis code (green channel, sRGB linearised, exponential fit
S(x) = A exp(-alpha x) + B). Its output, one summary.csv and one
<photo>_profile.csv per photo, is stored in data/spatial_imaging/<dye>/.

This script
  1. reads those fits,
  2. compares alpha with the literature value ln(10) * eps(455 nm) * c   (Eq. 2),
  3. fits a line through the origin to the resolved points of each dye,
     weighted by the fit errors (slope error scaled by the square root of the
     reduced chi^2, because the points scatter more than their errors),
  4. draws the beam profiles and alpha against concentration.

A fit counts as resolved when the decay is visible along the imaged part of
the beam; otherwise the image-analysis code marks it "poorly constrained".

Only the 17.11 photographs are used.

Output:
  results/part3_spatial_imaging.txt
  figures/part3_spatial_profiles.pdf / .png
  figures/part3_spatial_alpha.pdf / .png

Run:
  python part3_spatial_imaging.py
"""

import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from part1_concentration import (ROOT, RESULTS_DIR, FIGURES_DIR, DYES,
                                 literature_eps_at_led)

IMAGING_DIR = ROOT / "data" / "spatial_imaging"
LN10 = np.log(10)
DARK = "#232a35"
GREY = "#8b929c"
MARKERS = {"fluorescein": "o", "rhodamine_6g": "s", "rhodamine_b": "D"}


# ---------------------------------------------------------------- reading

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_photos(dye):
    """One dict per photo: concentration, alpha with its error, and the profile."""
    photos = []
    for row in read_csv(IMAGING_DIR / dye / "summary.csv"):
        name = row["file"].split(".")[0]
        profile = read_csv(IMAGING_DIR / dye / f"{name}_profile.csv")
        used = np.array([float(p["used_in_fit"]) > 0 for p in profile])
        photos.append({
            "name": name,
            "c": float(row["concentration_mM"]) * 1e3,             # uM
            "alpha": float(row["mu_cm_inverse"]),                   # 1/cm
            "error": float(row["mu_regression_se"]),
            "resolved": "poorly constrained" not in row["notes"],
            "x": np.array([float(p["x_cm"]) for p in profile])[used],
            "signal": np.array([float(p["signal"]) for p in profile])[used],
            "fit": np.array([float(p["fit"]) for p in profile])[used],
        })
    return sorted(photos, key=lambda p: -p["c"])


def slope_through_origin(c, alpha, error):
    """Weighted fit alpha = k c. Returns k, its error and the reduced chi^2."""
    w = 1 / error ** 2
    k = np.sum(w * c * alpha) / np.sum(w * c * c)
    k_error = 1 / np.sqrt(np.sum(w * c * c))
    chi2 = np.sum(w * (alpha - k * c) ** 2) / (len(c) - 1)
    return k, k_error, chi2


# ---------------------------------------------------------------- main

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    photos = {dye: read_photos(dye) for dye in DYES}
    lines = []

    for dye, (name, _, _) in DYES.items():
        eps = literature_eps_at_led(dye)
        lines.append(f"{name}: literature eps(455 nm) = {eps:.0f} 1/(M cm), "
                     f"ln(10) eps = {LN10 * eps:.3g} 1/(M cm)")
        for p in photos[dye]:
            literature = LN10 * eps * p["c"] * 1e-6
            state = "resolved" if p["resolved"] else "not resolved"
            lines.append(f"  {p['c']:6.1f} uM  alpha = {p['alpha']:.4f} +- {p['error']:.4f} 1/cm"
                         f"  literature {literature:.3f}  ratio {p['alpha'] / literature:.2f}  ({state})")

        resolved = [p for p in photos[dye] if p["resolved"]]
        c = np.array([p["c"] for p in resolved]) * 1e-6
        alpha = np.array([p["alpha"] for p in resolved])
        error = np.array([p["error"] for p in resolved])
        k, k_error, chi2 = slope_through_origin(c, alpha, error)
        # the scatter is larger than the fit errors, so the slope error is scaled by sqrt(reduced chi2)
        lines.append(f"  slope d(alpha)/dc = {k:.3g} +- {k_error * np.sqrt(chi2):.2g} 1/(M cm) "
                     f"(error scaled by sqrt of reduced chi2 = {chi2:.0f}), "
                     f"{k / (LN10 * eps):.2f} of the literature value")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    (RESULTS_DIR / "part3_spatial_imaging.txt").write_text(text + "\n")

    profiles_figure(photos)
    alpha_figure(photos)


def lighter(color, amount):
    """Mix the colour with white; amount = 1 keeps it, 0 gives white."""
    rgb = np.array(to_rgb(color))
    return 1 - amount * (1 - rgb)


def profiles_figure(photos):
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.0), sharey=True)

    for ax, (dye, (name, color, _)) in zip(axes, DYES.items()):
        resolved = [p for p in photos[dye] if p["resolved"]]
        for p, amount in zip(resolved, [1.0, 0.62, 0.38]):
            shade = lighter(color, amount)
            start = p["fit"][0]
            ax.plot(p["x"], p["signal"] / start, "o", ms=3, color=shade, mec="none")
            ax.plot(p["x"], p["fit"] / start, "-", lw=1.8, color=shade,
                    label=f"{p['c']:g} µM, α = {p['alpha']:.2f} cm⁻¹")

        # one example of a profile where the decay is not resolved
        p = next(p for p in photos[dye] if p["c"] == 10)
        start = p["fit"][0]
        ax.plot(p["x"], p["signal"] / start, "o", ms=3, color=GREY, mec="none")
        ax.plot(p["x"], p["fit"] / start, "--", lw=1.5, color=DARK, label="10 µM, not resolved")

        ax.set(title=name, xlim=(0.6, 7.1), ylim=(0, 1.12), xlabel="Distance along the beam x [cm]")
        corner = "upper right" if dye == "fluorescein" else "lower left"
        ax.legend(fontsize=8.5, frameon=False, loc=corner)

    axes[0].set_ylabel("Normalized brightness [a.u.]")
    fig.suptitle("Brightness along the excitation beam (smartphone images)", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part3_spatial_profiles.pdf")
    fig.savefig(FIGURES_DIR / "part3_spatial_profiles.png", dpi=230, facecolor="white")
    plt.close(fig)


def alpha_figure(photos):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    c_line = np.logspace(np.log10(15), np.log10(130), 50)

    for dye, (name, color, _) in DYES.items():
        resolved = [p for p in photos[dye] if p["resolved"]]
        ax.errorbar([p["c"] for p in resolved], [p["alpha"] for p in resolved],
                    yerr=[p["error"] for p in resolved], fmt=MARKERS[dye], ms=6,
                    color=color, mec="white", mew=0.7, capsize=2.5, lw=1.2,
                    label=name, zorder=3)
        ax.plot(c_line, LN10 * literature_eps_at_led(dye) * c_line * 1e-6,
                ":", color=color, lw=1.6)

    ax.set(xscale="log", yscale="log", xlim=(15, 130), ylim=(0.015, 6),
           xlabel="Concentration c [µM]", ylabel="Fitted α [cm⁻¹]",
           title="Attenuation coefficient versus concentration")
    ax.set_xticks([20, 50, 100])
    ax.set_xticklabels(["20", "50", "100"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())

    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls=":", color=DARK, lw=1.6))
    labels.append(r"literature, $\ln(10)\,\varepsilon_{\rm lit}\,c$")
    ax.legend(handles, labels, fontsize=9, frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part3_spatial_alpha.pdf")
    fig.savefig(FIGURES_DIR / "part3_spatial_alpha.png", dpi=230, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

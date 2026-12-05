"""
Part 2 - shift of the emission maximum with concentration (90 degree setup).

For every dye at 10, 25, 50 and 100 uM the script
  1. subtracts the LED-on background spectrum,
  2. finds the emission maximum: the spectrum is smoothed (sigma = 1 nm) only
     to pick a starting point, then a Gaussian is fitted to the unsmoothed
     spectrum within +-5 nm of that point. The Gaussian centre is the maximum.
  3. gives the shift relative to 10 uM.

To test whether reabsorption alone explains the shift, the 100 uM spectrum
(and 25, 50 uM) is predicted from the measured 10 uM spectrum:

    F(lambda, c) = K(c) * F(lambda, c0) * 10^(-eps(lambda) * (c - c0) * d),   c0 = 10 uM

K(c) does not depend on lambda, so it does not move the maximum. eps(lambda) is
the literature spectrum in ethanol (smoothed by 0.7 nm). The exit path d is
not fitted; it is set to 3, 6 and 12 mm (beam edge, beam centre, full
cuvette). The predicted spectra go through the same peak finder.

Only the 17.11 measurements are used.

Output:
  results/part2_peak_shift.csv
  results/part2_rhodamine_b_from_25uM.txt
  figures/part2_peak_shift.pdf / .png

Run:
  python part2_peak_shift.py
"""

import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

from part1_concentration import (EMISSION_DIR, RESULTS_DIR, FIGURES_DIR, DYES,
                                 read_spectrum, concentration_from_name,
                                 literature_absorption)

CONCENTRATIONS = [10, 25, 50, 100]      # uM
REFERENCE = 10                          # uM, c0
EXIT_PATHS = [0.3, 0.6, 1.2]            # cm
HALF_WIDTH = 5                          # nm, Gaussian fit window around the maximum

# window in which the maximum is searched, and x range of the spectrum panels [nm]
SEARCH_WINDOW = {
    "fluorescein": (505, 550),
    "rhodamine_6g": (538, 600),
    "rhodamine_b": (558, 630),
}
PLOT_RANGE = {
    "fluorescein": (492, 560),
    "rhodamine_6g": (530, 610),
    "rhodamine_b": (545, 640),
}

DARK = "#232a35"
GREY = "#8b929c"
LINE_STYLES = {0.3: ":", 0.6: "--", 1.2: "-."}


# ---------------------------------------------------------------- peak finder

def gaussian(x, amplitude, centre, sigma):
    return amplitude * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def emission_maximum(wavelength, y, window):
    """Centre of a Gaussian fitted within +-HALF_WIDTH nm of the maximum.
    Returns the centre and its standard error from the fit [nm]."""
    step = np.median(np.diff(wavelength))
    smoothed = gaussian_filter1d(y, 1.0 / step)
    inside = (wavelength >= window[0]) & (wavelength <= window[1])
    start = wavelength[inside][np.argmax(smoothed[inside])]

    near = np.abs(wavelength - start) <= HALF_WIDTH
    params, cov = curve_fit(gaussian, wavelength[near], y[near],
                            p0=(y[near].max(), start, 15),
                            bounds=([0, start - HALF_WIDTH, 0.1],
                                    [np.inf, start + HALF_WIDTH, np.inf]))
    return params[1], np.sqrt(cov[1, 1])


# ---------------------------------------------------------------- data

def measured_spectra(dye, background):
    spectra = {}
    for path in (EMISSION_DIR / dye).glob("*.csv"):
        c = concentration_from_name(path)
        if "repeat" in path.name or c not in CONCENTRATIONS:
            continue
        wavelength, y = read_spectrum(path)
        spectra[c] = y - background
    return wavelength, spectra


def literature_eps(dye, wavelength):
    """Literature eps [1/(M cm)] on the spectrometer grid, smoothed by 0.7 nm."""
    lit_wl, lit_eps = literature_absorption(dye)
    smoothed = gaussian_filter1d(lit_eps, 0.7 / np.median(np.diff(lit_wl)))
    return np.maximum(np.interp(wavelength, lit_wl, smoothed), 0)


def predicted_spectrum(spectrum_c0, eps, c, d):
    return spectrum_c0 * 10 ** (-eps * (c - REFERENCE) * 1e-6 * d)


# ---------------------------------------------------------------- main

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    _, background = read_spectrum(EMISSION_DIR / "backgrounds" / "background_led_on.csv")

    results = {}
    rows = []
    for dye, (name, _, _) in DYES.items():
        wavelength, spectra = measured_spectra(dye, background)
        eps = literature_eps(dye, wavelength)
        window = SEARCH_WINDOW[dye]

        peaks = {c: emission_maximum(wavelength, spectra[c], window) for c in CONCENTRATIONS}
        reference_peak, reference_error = peaks[REFERENCE]

        predicted = {}
        for d in EXIT_PATHS:
            predicted[d] = []
            for c in CONCENTRATIONS:
                y = predicted_spectrum(spectra[REFERENCE], eps, c, d)
                predicted[d].append(emission_maximum(wavelength, y, window)[0] - reference_peak)

        for i, c in enumerate(CONCENTRATIONS):
            peak, error = peaks[c]
            row = {
                "dye": name,
                "concentration_uM": c,
                "peak_nm": round(float(peak), 2),
                "peak_error_nm": round(float(error), 2),
                "shift_nm": round(float(peak - reference_peak), 2),
                "shift_error_nm": round(float(np.hypot(error, reference_error)), 2) if c != REFERENCE else 0,
            }
            for d in EXIT_PATHS:
                row[f"predicted_shift_d{d * 10:g}mm_nm"] = round(float(predicted[d][i]), 2)
            rows.append(row)

        results[dye] = dict(wavelength=wavelength, spectra=spectra, eps=eps,
                            peaks=peaks, predicted=predicted)

    with open(RESULTS_DIR / "part2_peak_shift.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # rhodamine B: the 10 uM spectrum is weak, so also compare the shift from 25 to 100 uM.
    # Measured: maxima of the 25 and 100 uM spectra. Predicted: maxima of the spectra
    # predicted at 25 and 100 uM from the 10 uM reference (the same predictions as above).
    r = results["rhodamine_b"]
    peak25, error25 = r["peaks"][25]
    peak100, error100 = r["peaks"][100]
    lines = [f"Rhodamine B, shift from 25 to 100 uM: measured {peak100 - peak25:.1f} +- "
             f"{np.hypot(error25, error100):.1f} nm"]
    i25, i100 = CONCENTRATIONS.index(25), CONCENTRATIONS.index(100)
    for d in EXIT_PATHS:
        predicted = r["predicted"][d][i100] - r["predicted"][d][i25]
        lines.append(f"  predicted from the 10 uM reference, d = {d * 10:g} mm: {predicted:.1f} nm")
    text = "\n".join(lines)
    print(text)
    (RESULTS_DIR / "part2_rhodamine_b_from_25uM.txt").write_text(text + "\n")

    make_figure(results)


def make_figure(results):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4))

    for col, (dye, (name, color, _)) in enumerate(DYES.items()):
        r = results[dye]
        wavelength = r["wavelength"]
        shown = (wavelength >= PLOT_RANGE[dye][0]) & (wavelength <= PLOT_RANGE[dye][1])

        step = np.median(np.diff(wavelength))

        def normalised(y):
            """Smoothed by 1.5 nm for display only; the peaks use the raw spectra."""
            y = gaussian_filter1d(y, 1.5 / step)
            return y / y[shown].max()

        # top: spectra
        ax = axes[0, col]
        ax.fill_between(wavelength, r["eps"] / r["eps"][shown].max(), color="#e6e9ec", lw=0,
                        label="absorption ε(λ), literature, scaled")
        ax.plot(wavelength, normalised(r["spectra"][REFERENCE]), color=GREY, lw=1.3,
                label="10 µM, measured")
        ax.plot(wavelength, normalised(r["spectra"][100]), color=DARK, lw=1.8,
                label="100 µM, measured")
        prediction = predicted_spectrum(r["spectra"][REFERENCE], r["eps"], 100, 0.6)
        ax.plot(wavelength, normalised(prediction), color=color, lw=1.6, ls="--",
                label="100 µM, predicted (d = 6 mm)")
        ax.set(title=name, xlim=PLOT_RANGE[dye], ylim=(0, 1.08), xlabel="Wavelength λ [nm]")

        # bottom: shift against concentration
        ax = axes[1, col]
        for d in EXIT_PATHS:
            ax.plot(CONCENTRATIONS, r["predicted"][d], color=color, lw=1.6, ls=LINE_STYLES[d],
                    label=f"predicted, d = {d * 10:g} mm")
        reference_peak = r["peaks"][REFERENCE][0]
        shifts = [r["peaks"][c][0] - reference_peak for c in CONCENTRATIONS]
        ax.plot(CONCENTRATIONS, shifts, "o", color=DARK, ms=6, zorder=3, label="measured")
        ax.set(xticks=CONCENTRATIONS, ylim=(-1, 23), xlabel="Concentration c [µM]")

    axes[0, 0].set_ylabel("Normalized intensity [a.u.]")
    axes[1, 0].set_ylabel("Peak shift Δλ from 10 µM [nm]")

    # legends: one for the spectra (top), one for the shifts (bottom, in grey)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles[3] = plt.Line2D([], [], color=DARK, lw=1.6, ls="--")
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.96), fontsize=9)
    shift_handles = [plt.Line2D([], [], color="#4a4f57", lw=1.6, ls=LINE_STYLES[d])
                     for d in EXIT_PATHS]
    shift_handles.append(plt.Line2D([], [], color=DARK, marker="o", ls=""))
    shift_labels = [f"predicted, d = {d * 10:g} mm" for d in EXIT_PATHS] + ["measured"]
    fig.legend(shift_handles, shift_labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=9)

    fig.suptitle("Emission peak shift with concentration (90° detection)", fontsize=13, fontweight="semibold", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.905))
    fig.savefig(FIGURES_DIR / "part2_peak_shift.pdf")
    fig.savefig(FIGURES_DIR / "part2_peak_shift.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

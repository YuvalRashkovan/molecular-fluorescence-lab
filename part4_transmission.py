"""
Part 4 - on-axis transmission of fluorescein (180 degree setup), measured on 24.11.

Ten consecutive spectra per concentration, 100 ms integration. The LED-only
reference was recorded with the cuvette removed.

For every spectrum the script removes the constant offset (mean signal between
360 and 410 nm, where there is neither LED light nor emission) and computes the
absorbance over the LED band,
    A = -log10( sum I(lambda) / sum I0(lambda) ),   435-475 nm,
where I0 is the LED-only reference. The ten spectra of a concentration are
averaged, and A is fitted with A = A0 + eps*L*c (Eq. 5).

The absorbance is also computed at each wavelength, and the slope versus
concentration gives eps(lambda), which is compared with the literature spectrum.

Output:
  results/part4_absorbance.csv
  results/part4_fit_results.txt
  figures/part4_transmission.pdf / .png

Run:
  python part4_transmission.py
"""

import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent
FLUORESCEIN_DIR = ROOT / "data" / "transmission" / "fluorescein_repeated"
LITERATURE_DIR = ROOT / "data" / "literature"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

LED_BAND = (435, 475)        # nm
OFFSET_BAND = (360, 410)     # nm, no LED light and no emission here
CUVETTE_LENGTH = 1.2         # cm
SPECTRUM_MAX_CONC = 50       # uM, highest concentration used for eps(lambda)

COLOR = "#14765f"             # fluorescein, as in the other figures

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.20, "axes.axisbelow": True,
    "pdf.fonttype": 42, "axes.titleweight": "medium",
})


# ---------------------------------------------------------------- reading

def read_spectrum(path):
    """Return wavelength [nm] and intensity [a.u.] from a Thorlabs CCS100 export."""
    wavelength, intensity = [], []
    in_data = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line == "[Data]":
                in_data = True
            elif line.startswith("[EndOfFile]"):
                break
            elif in_data and ";" in line:
                x, y = line.split(";")[:2]
                wavelength.append(float(x))
                intensity.append(float(y))
    return np.array(wavelength), np.array(intensity)


def concentration_from_name(name):
    """'conc_2p5_um' -> 2.5"""
    return float(re.search(r"conc_([0-9p]+)_um", name).group(1).replace("p", "."))


def in_band(wavelength, band):
    return (wavelength >= band[0]) & (wavelength <= band[1])


def corrected(path):
    wavelength, y = read_spectrum(path)
    return wavelength, y - y[in_band(wavelength, OFFSET_BAND)].mean()


def load_fluorescein():
    """Reference spectrum and, for each concentration, the ten spectra."""
    wavelength, reference = corrected(next(FLUORESCEIN_DIR.glob("*led_only_reference*.csv")))
    spectra = {}
    for folder in sorted(FLUORESCEIN_DIR.glob("conc_*")):
        spectra[concentration_from_name(folder.name)] = np.array(
            [corrected(path)[1] for path in sorted(folder.glob("*.csv"))])
    return wavelength, reference, spectra


def literature_absorption(dye):
    data = np.loadtxt(LITERATURE_DIR / f"{dye}_absorption_ethanol.txt", comments="#")
    return data[:, 0], data[:, 1]


# ---------------------------------------------------------------- analysis

def linear(c, A0, slope):
    return A0 + slope * c


def band_absorbance(wavelength, reference, spectra):
    """Mean absorbance over the LED band and its spread over repeated spectra."""
    band = in_band(wavelength, LED_BAND)
    conc = np.array(sorted(spectra))
    mean, spread = [], []
    for c in conc:
        absorbance = -np.log10(spectra[c][:, band].sum(axis=1) / reference[band].sum())
        mean.append(absorbance.mean())
        spread.append(absorbance.std(ddof=1) if len(absorbance) > 1 else np.nan)
    return conc, np.array(mean), np.array(spread)


def fit_line(conc, absorbance):
    (A0, slope), cov = curve_fit(linear, conc, absorbance, p0=[0, 0.01])
    errors = np.sqrt(np.diag(cov))
    residuals = absorbance - linear(conc, A0, slope)
    r_squared = 1 - np.sum(residuals ** 2) / np.sum((absorbance - absorbance.mean()) ** 2)
    rmse = np.sqrt(np.mean(residuals ** 2))
    return (A0, slope), errors, r_squared, rmse


def led_weighted_eps(wavelength, reference, dye):
    """Literature absorption coefficient averaged over the measured LED spectrum."""
    band = in_band(wavelength, LED_BAND)
    lit_wl, lit_eps = literature_absorption(dye)
    weights = np.clip(reference[band], 0, None)
    return np.sum(np.interp(wavelength[band], lit_wl, lit_eps) * weights) / np.sum(weights)


def eps_spectrum(wavelength, reference, spectra, step=2.5, half_width=1.0):
    """eps(lambda) from the slope of the absorbance at each wavelength
    (average over +-half_width nm), for c <= SPECTRUM_MAX_CONC."""
    conc = np.array([c for c in sorted(spectra) if c <= SPECTRUM_MAX_CONC])
    centers = np.arange(LED_BAND[0] - 5, LED_BAND[1] + 5 + 0.1, step)
    eps, eps_error = [], []
    for center in centers:
        window = in_band(wavelength, (center - half_width, center + half_width))
        transmitted = np.array([spectra[c][:, window].sum(axis=1).mean() for c in conc])
        usable = transmitted > 0          # skip points lost in the noise
        absorbance = -np.log10(transmitted[usable] / reference[window].sum())
        (_, slope), cov = curve_fit(linear, conc[usable], absorbance, p0=[0, 0.01])
        eps.append(slope / CUVETTE_LENGTH * 1e6)
        eps_error.append(np.sqrt(cov[1, 1]) / CUVETTE_LENGTH * 1e6)
    return centers, np.array(eps), np.array(eps_error)


# ---------------------------------------------------------------- main

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    wavelength, reference, spectra = load_fluorescein()
    conc, absorbance, spread = band_absorbance(wavelength, reference, spectra)
    table = ["concentration_uM,absorbance,spread_of_repeats"]
    table += [f"{c:g},{a:.4f},{s:.4f}" for c, a, s in zip(conc, absorbance, spread)]
    (RESULTS_DIR / "part4_absorbance.csv").write_text("\n".join(table) + "\n")

    (A0, slope), (dA0, dslope), r_squared, rmse = fit_line(conc, absorbance)
    eps, eps_error = slope / CUVETTE_LENGTH * 1e6, dslope / CUVETTE_LENGTH * 1e6
    report = [
        "Fluorescein: A = A0 + eps L c over 0.1-100 uM (unweighted)",
        f"  A0 = {A0:.3f} +- {dA0:.3f}, eps = {eps:.0f} +- {eps_error:.0f} 1/(M cm), "
        f"R^2 = {r_squared:.4f}, RMSE = {rmse:.3f}",
        f"  literature eps averaged over the LED spectrum: "
        f"{led_weighted_eps(wavelength, reference, 'fluorescein'):.0f} 1/(M cm)",
        f"  spread of the ten repeated spectra: {np.nanmin(spread):.3f}-{np.nanmax(spread):.3f}",
    ]

    centers, eps_lambda, eps_lambda_error = eps_spectrum(wavelength, reference, spectra)
    lit_wl, lit_eps = literature_absorption("fluorescein")
    report.append(f"\neps(lambda) from slopes up to {SPECTRUM_MAX_CONC} uM, measured / literature:")
    report.append("  " + ", ".join(f"{c:.0f} nm: {e:.0f} / {np.interp(c, lit_wl, lit_eps):.0f}"
                                   for c, e in zip(centers[::2], eps_lambda[::2])))

    text = "\n".join(report)
    (RESULTS_DIR / "part4_fit_results.txt").write_text(text + "\n")
    print(text)

    make_figure(wavelength, reference, conc, absorbance, spread, (A0, slope),
                centers, eps_lambda, eps_lambda_error)


def make_figure(wavelength, reference, conc, absorbance, spread, line_params,
                centers, eps, eps_error):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.6))

    grid = np.linspace(0, 102, 200)
    left.plot(grid, linear(grid, *line_params), color="#232a35", lw=1.65, label="Linear fit, Eq. (5)")
    left.errorbar(conc, absorbance, yerr=spread, fmt="o", color=COLOR, ms=5, capsize=2.5,
                  elinewidth=1, label="Mean of ten spectra", zorder=3)
    left.set_xlabel("Concentration c [µM]")
    left.set_ylabel("Absorbance A over 435–475 nm")
    left.set_title("(a) Absorbance versus concentration")
    left.legend(loc="upper left", fontsize=8)

    lit_wl, lit_eps = literature_absorption("fluorescein")
    shown = in_band(lit_wl, (centers[0], centers[-1]))
    led = in_band(wavelength, (centers[0], centers[-1]))
    right.fill_between(wavelength[led], 0, reference[led] / reference[led].max() * 6e4,
                       color="#7a818a", alpha=0.15, label="LED spectrum (scaled)")
    right.plot(lit_wl[shown], lit_eps[shown], color="#232a35", lw=1.4, ls="--",
               label="Literature, basic ethanol")
    right.errorbar(centers, eps, yerr=eps_error, fmt="o", color=COLOR, ms=4.5,
                   capsize=2.5, elinewidth=1, label="Measured (slope of A versus c)")
    right.set_xlabel("Wavelength λ [nm]")
    right.set_ylabel("ε [M⁻¹ cm⁻¹]")
    right.set_title("(b) Absorption coefficient across the LED band")
    right.legend(loc="upper left", fontsize=8)

    fig.suptitle("On-axis transmission of fluorescein (180° detection)", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part4_transmission.pdf", facecolor="white")
    fig.savefig(FIGURES_DIR / "part4_transmission.png", dpi=230, facecolor="white")


if __name__ == "__main__":
    main()

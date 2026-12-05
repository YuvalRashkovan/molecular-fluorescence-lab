"""
Part 1 - concentration dependence of the fluorescence signal (90 degree setup).

For every dye and concentration the script
  1. subtracts the LED-on background spectrum,
  2. removes the remaining constant offset of each spectrum
     (mean signal between 380 and 430 nm, where the dyes do not emit),
  3. integrates the corrected spectrum over the emission band of the dye.

It then fits
  - a straight line S = B + m*c in the dilute regime (0.1-5 uM)   (Eq. 9 in the paper)
  - the saturation model S = B + A*(1 - exp(-k*c))                (Eq. 10)
    (fluorescein only up to 50 uM, the rhodamines over the full range)

and prints the numbers used in the discussion: the fraction of the excitation
that reaches the centre of the cuvette (fluorescein), the k expected from
absorption of the excitation alone (rhodamines, literature eps weighted by the
LED spectrum), and the fraction of the emission that survives reabsorption.

Only measurements from the same day (17.11) are used for the fits. The 100 uM
fluorescein repeat (24.11) is shown in the figure as a reproducibility check.

All fits are unweighted, so the parameter errors come from the scatter of
the points around the fit.

Output:
  results/part1_integrated_signal.csv
  results/part1_fit_results.txt
  figures/part1_concentration_dependence.pdf / .png

Run:
  python part1_concentration.py
"""

import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent
EMISSION_DIR = ROOT / "data" / "fluorescence_emission"
LITERATURE_DIR = ROOT / "data" / "literature"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# name in plots, plot colour, integration band [nm]
DYES = {
    "fluorescein": ("Fluorescein", "#14765f", (500, 650)),
    "rhodamine_6g": ("Rhodamine 6G", "#97420e", (510, 700)),
    "rhodamine_b": ("Rhodamine B", "#684697", (540, 700)),
}

OFFSET_BAND = (380, 430)     # no emission here, used to remove the constant offset
LED_WAVELENGTH = 455         # nm, nominal LED wavelength
LED_BAND = (435, 475)        # nm, wavelengths emitted by the LED
CUVETTE_LENGTH = 1.2         # cm
EXIT_PATH = 0.6              # cm, centre of the cuvette to its side wall
LINEAR_LIMIT = 5            # upper concentration limit of the dilute regime [uM]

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


def concentration_from_name(path):
    """'..._conc_2p5_um.csv' -> 2.5"""
    text = re.search(r"conc_([0-9p]+)_um", path.name).group(1)
    return float(text.replace("p", "."))


def band_mean(wavelength, y, band):
    inside = (wavelength >= band[0]) & (wavelength <= band[1])
    return y[inside].mean()


def band_integral(wavelength, y, band):
    inside = (wavelength >= band[0]) & (wavelength <= band[1])
    return np.trapezoid(y[inside], wavelength[inside])


def corrected_spectrum(path, background):
    wavelength, y = read_spectrum(path)
    y = y - background
    y = y - band_mean(wavelength, y, OFFSET_BAND)
    return wavelength, y


# ---------------------------------------------------------------- models

def linear(c, B, m):
    return B + m * c


def saturation(c, B, A, k):
    return B + A * (1 - np.exp(-k * c))


def fit(model, c, S, p0, **kwargs):
    params, cov = curve_fit(model, c, S, p0=p0, maxfev=20000, **kwargs)
    errors = np.sqrt(np.diag(cov))
    rmse = np.sqrt(np.mean((S - model(c, *params)) ** 2))
    return params, errors, rmse


# ---------------------------------------------------------------- absorption

def literature_absorption(dye):
    data = np.loadtxt(LITERATURE_DIR / f"{dye}_absorption_ethanol.txt", comments="#")
    return data[:, 0], data[:, 1]


def led_spectrum():
    """LED spectrum over its band, from the LED-only reference of the transmission
    series (the LED is the same in all parts; only its spectral shape is used)."""
    path = next((ROOT / "data" / "transmission" / "fluorescein_repeated").glob("*led_only_reference*.csv"))
    wavelength, y = read_spectrum(path)
    y = y - band_mean(wavelength, y, (360, 410))
    inside = (wavelength >= LED_BAND[0]) & (wavelength <= LED_BAND[1])
    return wavelength[inside], np.clip(y[inside], 0, None)


def literature_eps_at_led(dye):
    """Literature absorption coefficient at the nominal LED wavelength."""
    wavelength, eps = literature_absorption(dye)
    return np.interp(LED_WAVELENGTH, wavelength, eps)


def reabsorption_factor(dye, emission_wl, emission, conc, path_length=EXIT_PATH):
    """Fraction of the emitted light (inside the band) that survives a path of
    length path_length through the solution (secondary inner filter)."""
    lit_wl, lit_eps = literature_absorption(dye)
    eps = np.interp(emission_wl, lit_wl, lit_eps)
    transmission = 10 ** (-eps * conc * 1e-6 * path_length)
    return np.trapezoid(emission * transmission, emission_wl) / np.trapezoid(emission, emission_wl)


# ---------------------------------------------------------------- main

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    _, led_on = read_spectrum(EMISSION_DIR / "backgrounds" / "background_led_on.csv")

    # integrated signal for every spectrum
    signals = {}
    repeat_signal = None
    emission_shapes = {}
    table = ["dye,concentration_uM,repeat,integrated_signal_au_nm"]
    for dye, (name, color, band) in DYES.items():
        rows = []
        for path in sorted((EMISSION_DIR / dye).glob("*.csv")):
            wavelength, y = corrected_spectrum(path, led_on)
            c = concentration_from_name(path)
            S = band_integral(wavelength, y, band)
            is_repeat = "repeat" in path.name
            table.append(f"{dye},{c:g},{is_repeat},{S:.4f}")
            if is_repeat:
                repeat_signal = S
            else:
                rows.append((c, S))
            if c == 10 and not is_repeat:
                inside = (wavelength >= band[0]) & (wavelength <= band[1])
                emission_shapes[dye] = (wavelength[inside], np.clip(y[inside], 0, None))
        rows.sort()
        signals[dye] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
    (RESULTS_DIR / "part1_integrated_signal.csv").write_text("\n".join(table) + "\n")

    report = []

    # linear fit in the dilute regime
    report.append(f"Linear fits S = B + m c for c <= {LINEAR_LIMIT} uM (unweighted)")
    for dye, (name, _, _) in DYES.items():
        c, S = signals[dye]
        use = c <= LINEAR_LIMIT
        (B, m), (dB, dm), _ = fit(linear, c[use], S[use], p0=[0, 1])
        residuals = S[use] - linear(c[use], B, m)
        r_squared = 1 - np.sum(residuals ** 2) / np.sum((S[use] - S[use].mean()) ** 2)
        report.append(f"  {name:13s} m = {m:.4f} +- {dm:.4f} a.u. nm/uM, R^2 = {r_squared:.3f}")

    # saturation fits
    report.append("\nSaturation fits S = B + A (1 - exp(-k c)) (unweighted)")
    saturation_fits = {}
    for dye, max_conc in [("fluorescein", 50), ("fluorescein", 100),
                          ("rhodamine_6g", 100), ("rhodamine_b", 100)]:
        c, S = signals[dye]
        use = c <= max_conc
        params, errors, rmse = fit(saturation, c[use], S[use], p0=[0, S.max(), 0.05])
        saturation_fits[(dye, max_conc)] = params
        B, A, k = params
        dB, dA, dk = errors
        report.append(f"  {DYES[dye][0]:13s} 0.1-{max_conc:g} uM: A = {A:.3f} +- {dA:.3f}, "
                      f"B = {B:.3f} +- {dB:.3f}, k = {k:.4f} +- {dk:.4f} 1/uM, RMSE = {rmse:.3f}")

    # absorption coefficients at the LED wavelength
    report.append(f"\nLiterature eps (ethanol) at {LED_WAVELENGTH} nm:")
    for dye, (name, _, _) in DYES.items():
        eps = literature_eps_at_led(dye)
        k_max = np.log(10) * eps * 1e-6 * CUVETTE_LENGTH
        report.append(f"  {name:13s} eps = {eps:.0f} 1/(M cm) -> largest k from excitation "
                      f"absorption alone (x1 = 0, x2 = {CUVETTE_LENGTH} cm): {k_max:.4f} 1/uM")

    report.append(f"\nFraction of emitted light not reabsorbed over {EXIT_PATH} cm (secondary inner filter):")
    for dye, (name, _, _) in DYES.items():
        wl, shape = emission_shapes[dye]
        values = ", ".join(f"{c:g} uM: {reabsorption_factor(dye, wl, shape, c):.2f}" for c in (25, 50, 100))
        report.append(f"  {name:13s} {values}")

    # fluorescein: how much excitation reaches the centre of the cuvette
    eps_fl = literature_eps_at_led("fluorescein")
    report.append(f"\nFluorescein: fraction of the excitation reaching {EXIT_PATH} cm "
                  f"(centre of the cuvette), eps = {eps_fl:.0f} 1/(M cm):")
    for c in (50, 100):
        report.append(f"  {c} uM: {10 ** (-eps_fl * c * 1e-6 * EXIT_PATH):.2f}")
    c, S = signals["fluorescein"]
    S50, S100 = S[c == 50][0], S[c == 100][0]
    report.append(f"  measured S: 50 uM {S50:.2f}, 100 uM {S100:.2f} ({100 * (S100 / S50 - 1):+.0f}%), "
                  f"100 uM repeat {repeat_signal:.2f} ({100 * (repeat_signal / S100 - 1):+.0f}%)")

    # rhodamines: k expected from absorption of the excitation, eps weighted by the LED spectrum
    led_wl, led = led_spectrum()
    report.append(f"\nRhodamines: k = ln(10) eps x2 with x2 = {CUVETTE_LENGTH} cm, "
                  f"eps weighted by the LED spectrum ({LED_BAND[0]}-{LED_BAND[1]} nm):")
    for dye in ("rhodamine_6g", "rhodamine_b"):
        lit_wl, lit_eps = literature_absorption(dye)
        eps = np.sum(np.interp(led_wl, lit_wl, lit_eps) * led) / np.sum(led)
        k = np.log(10) * eps * 1e-6 * CUVETTE_LENGTH
        k_fit = saturation_fits[(dye, 100)][2]
        report.append(f"  {DYES[dye][0]:13s} eps = {eps:.0f} 1/(M cm), k = {k:.4f} 1/uM, "
                      f"fitted k = {k_fit:.4f} 1/uM ({k_fit / k:.1f} times larger)")

    text = "\n".join(report)
    (RESULTS_DIR / "part1_fit_results.txt").write_text(text + "\n")
    print(text)

    make_figure(signals, repeat_signal, saturation_fits)


def make_figure(signals, repeat_signal, saturation_fits):
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3]})
    grid = np.logspace(-1.05, 2.02, 400)

    for col, (dye, (name, color, _)) in enumerate(DYES.items()):
        top, bottom = axes[0, col], axes[1, col]
        c, S = signals[dye]

        if dye == "fluorescein":
            params = saturation_fits[(dye, 50)]
            curve = lambda x: saturation(x, *params)
            top.plot(grid, curve(grid), color="#232a35", lw=1.65, label="Saturation fit, 0.1-50 µM")
            top.plot(c[c < 100], S[c < 100], "o", color=color, ms=5, label="Measurements", zorder=3)
            top.plot(100, S[c == 100], "D", color="#bb3329", ms=5.5, label="100 µM", zorder=3)
            top.plot(100, repeat_signal, "D", mfc="white", mec="#bb3329", ms=5.5,
                     label="100 µM, repeat", zorder=3)
            residual_label = "saturation fit (0.1-50 µM)"
        else:
            params = saturation_fits[(dye, 100)]
            curve = lambda x: saturation(x, *params)
            top.plot(grid, curve(grid), color="#232a35", lw=1.65, label="Saturation fit")
            top.plot(c, S, "o", color=color, ms=5, label="Measurements", zorder=3)
            residual_label = "saturation fit"

        bottom.axhline(0, color="#535d6a", lw=0.9)
        bottom.plot(c, S - curve(c), "o", color=color, ms=4)

        top.set_title(name)
        top.set_xscale("log")
        top.legend(loc="upper left", fontsize=8)
        bottom.set_xlabel("Concentration c [µM]")
        bottom.set_title(f"Residuals from {residual_label}", fontsize=8.5, loc="left", pad=2)

    axes[0, 0].set_ylabel("Integrated signal S [a.u.·nm]")
    axes[1, 0].set_ylabel("Residual [a.u.·nm]")
    fig.suptitle("Integrated fluorescence signal versus concentration (90° detection)",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part1_concentration_dependence.pdf", facecolor="white")
    fig.savefig(FIGURES_DIR / "part1_concentration_dependence.png", dpi=230, facecolor="white")


if __name__ == "__main__":
    main()

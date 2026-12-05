"""
Part 5 - afterglow of the 3D-printed glow-in-the-dark sample.

For each of the 28 consecutive scans the script
  1. subtracts the dark spectrum (same 3 s integration time),
  2. removes the remaining constant offset (mean signal between 620 and 720 nm,
     outside the emission band),
  3. integrates the corrected spectrum between 440 and 570 nm.

The integrated emission S(t) is then fitted with a sum of exponentials
(Eq. for the afterglow in the paper):
  - one exponential plus a constant background B,
  - two, three and four exponentials with non-negative amplitudes and B = 0.
Each scan integrates the light over 3 s, so every model is averaged over the
exposure before it is compared with the data. The time t of a scan is its
timestamp relative to the first scan.

The 95% confidence interval of the single decay time is found by profiling:
tau is fixed on a grid, the other parameters are refitted, and the interval is
where the residual sum of squares stays below the F-test limit.

Output:
  results/part5_integrated_emission.csv
  results/part5_fit_results.txt
  figures/part5_afterglow_fits.pdf / .png

Run:
  python part5_afterglow.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit, least_squares

ROOT = Path(__file__).resolve().parent
SCAN_DIR = ROOT / "data" / "printed_sample_afterglow"
DARK_FILE = ROOT / "data" / "fluorescence_emission" / "backgrounds" / "background_led_off.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

EMISSION_BAND = (440, 570)   # nm
OFFSET_BAND = (620, 720)     # nm, no emission from the sample here
EXPOSURE = 3.0               # s, integration time of every scan

ONE_EXP_COLOR = "#0f766e"
TWO_EXP_COLOR = "#b0501c"
DATA_COLOR = "#2b3440"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.20, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- reading

def read_spectrum(path):
    """Return wavelength [nm], intensity [a.u.] and the time stamp [s of day]
    from a Thorlabs CCS100 export."""
    wavelength, intensity = [], []
    time_of_day = None
    in_data = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#Time;"):
                hhmmsscc = line.split(";")[1]          # e.g. 17561799 = 17:56:17.99
                h, m, s, cs = (int(hhmmsscc[i:i + 2]) for i in (0, 2, 4, 6))
                time_of_day = 3600 * h + 60 * m + s + cs / 100
            elif line == "[Data]":
                in_data = True
            elif line.startswith("[EndOfFile]"):
                break
            elif in_data and ";" in line:
                x, y = line.split(";")[:2]
                wavelength.append(float(x))
                intensity.append(float(y))
    return np.array(wavelength), np.array(intensity), time_of_day


def band(wavelength, limits):
    return (wavelength >= limits[0]) & (wavelength <= limits[1])


def integrated_emission():
    _, dark, _ = read_spectrum(DARK_FILE)
    times, signals, peaks = [], [], []
    for path in sorted(SCAN_DIR.glob("scan_*.csv")):
        wavelength, y, time_of_day = read_spectrum(path)
        y = y - dark
        y = y - y[band(wavelength, OFFSET_BAND)].mean()
        inside = band(wavelength, EMISSION_BAND)
        times.append(time_of_day)
        signals.append(np.trapezoid(y[inside], wavelength[inside]))
        peaks.append(wavelength[inside][np.argmax(y[inside])])
    times = np.array(times) - times[0]
    return times, np.array(signals), np.median(peaks)


# ---------------------------------------------------------------- models

def exposure_average(t, tau):
    """exp(-t/tau) averaged over a scan that starts at t and lasts EXPOSURE."""
    return tau / EXPOSURE * (np.exp(-t / tau) - np.exp(-(t + EXPOSURE) / tau))


def one_exponential(t, C, tau, B):
    return B + C * exposure_average(t, tau)


def sum_of_exponentials(t, amplitudes, taus):
    return sum(A * exposure_average(t, tau) for A, tau in zip(amplitudes, taus))


def fit_sum_of_exponentials(t, S, n_terms):
    """Fit n_terms exponentials with A >= 0 and B = 0. Several starting points
    are tried because the problem has many local minima."""
    best = None
    for start_taus in ([15, 120, 40, 300], [10, 60, 200, 600], [25, 150, 5, 1000]):
        x0 = np.r_[np.full(n_terms, S[0] / n_terms), start_taus[:n_terms]]
        lower = np.r_[np.zeros(n_terms), np.full(n_terms, 0.5)]
        upper = np.r_[np.full(n_terms, np.inf), np.full(n_terms, 1e5)]
        residual = lambda x: sum_of_exponentials(t, x[:n_terms], x[n_terms:]) - S
        result = least_squares(residual, x0, bounds=(lower, upper))
        if best is None or result.cost < best.cost:
            best = result
    return best.x[:n_terms], best.x[n_terms:]


def merge_components(amplitudes, taus):
    """Add up terms with the same decay time (within 1%) and drop empty terms,
    so that a 4-exponential fit that collapses to two terms is reported as two."""
    merged = []
    for A, tau in sorted(zip(amplitudes, taus), key=lambda term: term[1]):
        if A < 1e-3:
            continue
        if merged and abs(tau - merged[-1][1]) < 0.01 * tau:
            merged[-1][0] += A
        else:
            merged.append([A, tau])
    return merged


def r_squared(S, model_values):
    return 1 - np.sum((S - model_values) ** 2) / np.sum((S - S.mean()) ** 2)


def profile_interval(t, S, params, level=0.95):
    """Confidence interval for tau of the one-exponential model by profiling."""
    C0, tau0, B0 = params
    n = len(S)
    best_rss = np.sum((S - one_exponential(t, *params)) ** 2)
    limit = best_rss * (1 + stats.f.ppf(level, 1, n - 3) / (n - 3))
    taus = np.linspace(0.5 * tau0, 2 * tau0, 3001)
    inside = []
    for tau in taus:
        model = lambda t, C, B: one_exponential(t, C, tau, B)
        (C, B), _ = curve_fit(model, t, S, p0=[C0, B0])
        if np.sum((S - model(t, C, B)) ** 2) <= limit:
            inside.append(tau)
    return min(inside), max(inside)


# ---------------------------------------------------------------- main

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    t, S, peak = integrated_emission()
    lines = ["time_s,integrated_emission_au_nm"] + [f"{ti:.2f},{si:.5f}" for ti, si in zip(t, S)]
    (RESULTS_DIR / "part5_integrated_emission.csv").write_text("\n".join(lines) + "\n")

    report = [
        f"{len(S)} scans, first to last {t[-1]:.1f} s, emission peak near {peak:.1f} nm",
        f"Mean of last three scans is {100 * (1 - S[-3:].mean() / S[:3].mean()):.1f}% "
        f"lower than mean of first three",
    ]

    # one exponential plus background
    one, one_cov = curve_fit(one_exponential, t, S, p0=[S[0], 30, S[-1] / 2])
    one_fit = one_exponential(t, *one)
    low, high = profile_interval(t, S, one)
    report.append(f"\nOne exponential + B: tau = {one[1]:.1f} s "
                  f"(95% CI {low:.1f}-{high:.1f} s), C = {one[0]:.3f}, B = {one[2]:.3f} a.u. nm")
    report.append(f"  R^2 = {r_squared(S, one_fit):.4f}, "
                  f"RSS = {np.sum((S - one_fit) ** 2):.5f} (a.u. nm)^2")

    # sums of two, three and four exponentials, B = 0
    for n_terms in (2, 3, 4):
        amplitudes, taus = fit_sum_of_exponentials(t, S, n_terms)
        fitted = sum_of_exponentials(t, amplitudes, taus)
        terms = merge_components(amplitudes, taus)
        description = ", ".join(f"A = {A:.3f}, tau = {tau:.1f} s" for A, tau in terms)
        report.append(f"\n{n_terms} exponentials (B = 0): {len(terms)} distinct terms: {description}")
        report.append(f"  R^2 = {r_squared(S, fitted):.4f}, "
                      f"RSS = {np.sum((S - fitted) ** 2):.5f} (a.u. nm)^2")
        if n_terms == 2:
            two_amplitudes, two_taus = amplitudes, taus

    # is the second exponential a significant improvement? (F-test, one extra parameter)
    rss_one = np.sum((S - one_fit) ** 2)
    rss_two = np.sum((S - sum_of_exponentials(t, two_amplitudes, two_taus)) ** 2)
    dof = len(S) - 4
    F = (rss_one - rss_two) / (rss_two / dof)
    report.append(f"\nTwo exponentials versus one exponential + B: RSS lower by "
                  f"{100 * (1 - rss_two / rss_one):.0f}%, F = {F:.1f}, p = {stats.f.sf(F, 1, dof):.2f} "
                  f"(N = {len(S)}, one extra parameter)")

    # two exponentials with a free background: the long decay time is then not determined
    model = lambda t, A1, tau1, A2, tau2, B: B + sum_of_exponentials(t, (A1, A2), (tau1, tau2))
    free, free_cov = curve_fit(model, t, S, p0=[two_amplitudes[0], two_taus[0],
                                                two_amplitudes[1], two_taus[1], 0.0],
                               bounds=([0, 0.5, 0, 0.5, -np.inf], [np.inf, 1e4, np.inf, 1e4, np.inf]))
    free_errors = np.sqrt(np.diag(free_cov))
    determined = free_errors[3] < free[3]
    report.append(f"\n2 exponentials with free B: tau1 = {free[1]:.0f} s; the longer decay time is "
                  + ("determined" if determined else "not determined (its standard error is larger than its value)"))

    text = "\n".join(report)
    (RESULTS_DIR / "part5_fit_results.txt").write_text(text + "\n")
    print(text)

    make_figure(t, S, one, two_amplitudes, two_taus)


def make_figure(t, S, one, two_amplitudes, two_taus):
    fig = plt.figure(figsize=(11.3, 7.2))
    grid = fig.add_gridspec(3, 2, height_ratios=[3, 1.3, 2], hspace=0.62, wspace=0.12)
    smooth_t = np.linspace(t[0], t[-1], 400)
    one_curve = lambda x: one_exponential(x, *one)
    two_curve = lambda x: sum_of_exponentials(x, two_amplitudes, two_taus)

    top_left = fig.add_subplot(grid[0, 0])
    top_right = fig.add_subplot(grid[0, 1], sharey=top_left)
    res_left = fig.add_subplot(grid[1, 0], sharex=top_left)
    res_right = fig.add_subplot(grid[1, 1], sharex=top_right, sharey=res_left)
    difference = fig.add_subplot(grid[2, :])

    panels = [(top_left, res_left, one_curve, ONE_EXP_COLOR, "One exponential + offset"),
              (top_right, res_right, two_curve, TWO_EXP_COLOR, "Two exponentials")]
    for top, res, curve, color, title in panels:
        top.plot(smooth_t, curve(smooth_t), color=color, lw=2)
        top.plot(t, S, "o", color=DATA_COLOR, ms=4.5, mec="white", mew=0.5, zorder=3)
        top.set_title(title, color=color, fontweight="bold", fontsize=13)
        res.axhline(0, color="#8d999f", lw=0.9)
        res.plot(t, S - curve(t), "o", color=color, ms=4.5, mec="white", mew=0.5)
        res.set_xlabel("Time t [s]")
    top_left.set_ylabel("Integrated emission\n[a.u.·nm]")
    res_left.set_ylabel("Residual\n[a.u.·nm]")
    plt.setp(top_right.get_yticklabels(), visible=False)
    plt.setp(res_right.get_yticklabels(), visible=False)

    gap = two_curve(smooth_t) - one_curve(smooth_t)
    difference.plot(smooth_t, gap, color="#3b4a63", lw=2)
    difference.fill_between(smooth_t, gap, 0, color="#3b4a63", alpha=0.10)
    difference.axhline(0, color="#8d999f", lw=1, ls="--")
    difference.set_title("Difference between fitted curves (two exponentials minus one)", fontsize=12)
    difference.set_xlabel("Time relative to first scan t [s]")
    difference.set_ylabel("Difference\n[a.u.·nm]")

    fig.suptitle("Afterglow decay of the 3D-printed sample", fontsize=13, fontweight="semibold", y=0.98)
    fig.savefig(FIGURES_DIR / "part5_afterglow_fits.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES_DIR / "part5_afterglow_fits.png", dpi=230, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()

# Molecular Fluorescence and the Beer–Lambert Law: Concentration Dependence, Spectral Shifts, and Afterglow

## Abstract

This repository contains the raw data and analysis code for a student lab paper (Department of Physics and Astronomy, Tel Aviv University) on molecular fluorescence. We measured emission spectra of fluorescein, rhodamine 6G and rhodamine B in ethanol at ten concentrations (0.1–100 µM) at 90° to a 455 nm LED, photographed the excitation beam in each sample with a smartphone, measured the on-axis transmission of fluorescein, and recorded the afterglow of a 3D-printed glow-in-the-dark sample. The scripts read the original spectrometer exports and photographs, fit the models described in the paper, and produce every data figure and table of the paper. Each script is independent and can be run on its own.

## How to run

Python 3.10 or newer.

```
pip install -r requirements.txt
python jablonski_diagram.py
python part1_concentration.py
python part2_peak_shift.py
python part3_spatial_imaging.py
python part4_transmission.py
python part5_afterglow.py
```

Each script writes its figure to `figures/` and its numbers to `results/`. The image analysis of the photographs (`image_analysis/`) is described separately below.

| Paper | Script |
|---|---|
| Fig. 1 | `jablonski_diagram.py` |
| Fig. 6, Table I | `part1_concentration.py` |
| Fig. 7, Table II | `part2_peak_shift.py` |
| Figs. 8–9, Table III | `image_analysis/` (beam profiles) and `part3_spatial_imaging.py` |
| Fig. 10 | `part4_transmission.py` |
| Fig. 11, Table IV | `part5_afterglow.py` |

Figs. 2–5 are drawings of the optical setups and are not produced by code.

## Files

### `jablonski_diagram.py` — Jablonski diagram

- **Description:** Draws the energy-level diagram (absorption at 455 nm, vibrational relaxation, fluorescence, internal conversion, intersystem crossing, phosphorescence) used in the Theory section.
- **Inputs:** none.
- **Outputs:** `figures/jablonski_diagram.pdf` (Fig. 1).

### `part1_concentration.py` — fluorescence versus concentration (90° detection)

- **Description:** Subtracts the LED-on background and the constant offset of each spectrum, integrates the emission band of each dye, and fits a straight line in the dilute regime (0.1–5 µM) and the saturation model S = B + ΔS(1 − e^(−kc)) (fluorescein up to 50 µM, the rhodamines over the full range). It also prints the numbers used in the discussion: the fraction of the excitation that reaches the centre of the cuvette for fluorescein, the k expected from absorption of the excitation alone for the rhodamines (literature ε weighted by the LED spectrum), and the fraction of the emission that survives reabsorption. All fitted data were measured on the same day; the 100 µM fluorescein repeat (one week later) is shown only as a reproducibility check.
- **Inputs:** `data/fluorescence_emission/`, `data/literature/`, and the LED-only reference in `data/transmission/fluorescein_repeated/` (used only for the shape of the LED spectrum).
- **Outputs:** `figures/part1_concentration_dependence.pdf` (Fig. 6), `results/part1_integrated_signal.csv`, `results/part1_fit_results.txt` (Table I and the values quoted in the text).

### `part2_peak_shift.py` — shift of the emission maximum

- **Description:** Finds the emission maximum of each dye at 10, 25, 50 and 100 µM by fitting a Gaussian within ±5 nm of the maximum of the background-corrected spectrum. It then predicts the spectra at 25–100 µM from the measured 10 µM spectrum and the literature absorption spectrum, assuming only reabsorption along an exit path d = 3, 6 or 12 mm, and finds the maxima of the predicted spectra in the same way.
- **Inputs:** `data/fluorescence_emission/` (10–100 µM spectra and the LED-on background), `data/literature/`.
- **Outputs:** `figures/part2_peak_shift.pdf` (Fig. 7), `results/part2_peak_shift.csv` (Table II), `results/part2_rhodamine_b_from_25uM.txt` (the rhodamine B shift between 25 and 100 µM quoted in the text).

### `image_analysis/` — beam profiles from the smartphone photographs

- **Description:** For each photograph, averages the green channel inside a saved rectangle around the beam, converts the sRGB pixel values to a scale proportional to light intensity, converts pixels to centimeters using the 7.7 cm span of the container, removes saturated bins, and fits S(x) = C e^(−αx) + B. The dye is chosen with the `DYE` setting at the top of `fluorescence_analysis.py`, which is the only entry point. `analysis_core.py` holds the calculations, `analysis_io.py` the reading and writing of files, `analysis_plots.py` and `review_beam.py` the plots. `tests/` contains unit tests (`python -m unittest discover -s image_analysis/tests`).
- **Inputs:** `data/photos/photo-FL/`, `photo-R6G/` and `photo-RB/` (one photograph per concentration, numbered 1–10 from 100 µM to 0.1 µM), `data/spatial_imaging/<dye>/beam_regions.json` (the rectangle and the container ends in each photograph; see the `README.md` next to it).
- **Outputs:** a new folder `image_analysis/runs/<dye>/run_<time>/` with `summary.csv` (α and its fit error for every photograph), one `<photo>_profile.csv` and one `<photo>_fit.png` per photograph, and an overview of the rectangles. The profiles and summaries used in the paper are stored in `data/spatial_imaging/<dye>/`.
- **Note on the HEIC photos:** the profiles used in the paper were produced on macOS, where the rhodamine photos (HEIC) are decoded with Apple's `sips` tool. The code still uses `sips` on macOS; on Windows and Linux it decodes HEIC with `pillow-heif` (libheif). The two decoders give slightly different pixel values, so on other systems the fitted α of the rhodamines can differ from the paper by a few percent, within the fit errors. The fluorescein photos (JPEG) give identical results on every system.

### `part3_spatial_imaging.py` — attenuation along the beam

- **Description:** Reads the fitted α of every photograph, compares it with the literature value ln(10) ε(455 nm) c, fits a line through the origin to the resolved points of each dye (weighted by the fit errors), and draws the profiles and α against concentration.
- **Inputs:** `data/spatial_imaging/<dye>/summary.csv` and `<photo>_profile.csv`, `data/literature/`.
- **Outputs:** `figures/part3_spatial_profiles.pdf` (Fig. 8), `figures/part3_spatial_alpha.pdf` (Fig. 9), `results/part3_spatial_imaging.txt` (Table III and the values quoted in the text).

### `part4_transmission.py` — on-axis transmission of fluorescein (180° detection)

- **Description:** Removes the constant offset of each spectrum (360–410 nm), computes the absorbance over the LED band (435–475 nm) relative to the LED-only reference recorded without a cuvette, averages the ten spectra of each concentration, and fits A = A0 + εLc. It also computes ε(λ) from the slope at each wavelength and compares it with the literature spectrum.
- **Inputs:** `data/transmission/fluorescein_repeated/`, `data/literature/fluorescein_absorption_ethanol.txt`.
- **Outputs:** `figures/part4_transmission.pdf` (Fig. 10), `results/part4_absorbance.csv`, `results/part4_fit_results.txt`.

### `part5_afterglow.py` — afterglow of the 3D-printed sample

- **Description:** Subtracts the dark spectrum and the constant offset (620–720 nm) of each of the 28 scans, integrates 440–570 nm, and fits the decay with one exponential plus a background and with sums of two to four exponentials. All models are averaged over the 3 s exposure of each scan. The confidence interval of the single decay time is obtained by profiling.
- **Inputs:** `data/printed_sample_afterglow/`, `data/fluorescence_emission/backgrounds/background_led_off.csv` (dark spectrum, 3 s, recorded under the same laboratory conditions).
- **Outputs:** `figures/part5_afterglow_fits.pdf` (Fig. 11), `results/part5_integrated_emission.csv`, `results/part5_fit_results.txt` (Table IV and the F-test quoted in the text).

### `model/Glow_PLA_Cuvette_12p2x12p2x70mm.stl` — printed sample

- **Description:** 3D model of the printed afterglow sample, a cuvette-shaped block of 12.2 × 12.2 × 70 mm. It was printed from glow-in-the-dark PLA with 85% infill.
- **Inputs / outputs:** none; open with any slicer or STL viewer.

### `data/`

| Folder | Content |
|---|---|
| `fluorescence_emission/` | Emission spectra at 90°, one file per dye and concentration (`*_conc_2p5_um.csv` = 2.5 µM), plus `backgrounds/` (LED on, LED off). Integration time 3 s. |
| `photos/` | Smartphone photographs of the beam in each sample (fluorescein JPEG, rhodamines HEIC), taken on the same day as the emission spectra. |
| `spatial_imaging/` | Beam rectangles for every photograph and the beam profiles and fits used in the paper. |
| `transmission/fluorescein_repeated/` | On-axis transmission spectra of fluorescein, ten per concentration (nine at 1 µM), and the LED-only reference. Integration time 100 ms. |
| `printed_sample_afterglow/` | 28 consecutive spectra of the printed sample after the light was switched off. |
| `literature/` | Absorption spectra in ethanol from PhotochemCAD (Du et al., Photochem. Photobiol. 68, 141 (1998); Dixon et al., Photochem. Photobiol. 81, 212 (2005)). |

All spectra are Thorlabs CCS100 exports: a header of `#key;value` lines, then wavelength [nm] and intensity [a.u.] pairs separated by `;` between `[Data]` and `[EndOfFile]`.

#!/usr/bin/env python3
"""The only entry point: analyze the saved beam rectangles and create the region overview.

No command-line options. Read/edit the settings below, then run this file.
Every run gets a new output folder; existing results are never overwritten.
Importing this module does not run the analysis.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'fl_matplotlib'))

from analysis_core import AnalysisSettings, CONCENTRATIONS_MM, Region, analyze_photo
from analysis_io import (IMAGING_DIR, PHOTO_DIR, RUNS_DIR,
                         find_photos, find_region, load_image, load_json, photo_identity,
                         prepare_output, save_json, write_csv, write_profile)
from analysis_plots import concentration_plot, save_photo_plot
from review_beam import save_region_overview

# Choose the dye here. No command-line options are needed.
DYE = 'fluorescein'  # 'fluorescein', 'rhodamine_6g', or 'rhodamine_b'

SAMPLES = {
    'fluorescein': {
        'photo_folder': PHOTO_DIR / 'photo-FL',
        'concentrations_mM': CONCENTRATIONS_MM,
        'settings': AnalysisSettings(
            length_cm=7.7,
            length_uncertainty_cm=0.1 / (6 ** 0.5),
            margin_cm=0.8,
            bins=80,
            channel='green',
            response='srgb',
            direction='left',
            subtract_background=False,
            clipping_source='beam',
        ),
    },
    # Rhodamines: same dilution series as fluorescein (photos 1-10).
    # Both use green. RB glows mostly red, but its bright red is flattened by the
    # phone's HDR tone mapping near the beam entrance (red levels off at raw ~210-217
    # while green keeps rising); its dimmer green channel stays in the linear range.
    'rhodamine_6g': {
        'photo_folder': PHOTO_DIR / 'photo-R6G',
        'concentrations_mM': {f'R6G{k[2:]}': v for k, v in CONCENTRATIONS_MM.items()},
        'settings': AnalysisSettings(
            length_cm=7.7,
            length_uncertainty_cm=0.1 / (6 ** 0.5),
            margin_cm=0.8,
            bins=80,
            channel='green',
            response='srgb',
            direction='left',
            subtract_background=False,
            clipping_source='beam',
        ),
    },
    'rhodamine_b': {
        'photo_folder': PHOTO_DIR / 'photo-RB',
        'concentrations_mM': {f'RB{k[2:]}': v for k, v in CONCENTRATIONS_MM.items()},
        'settings': AnalysisSettings(
            length_cm=7.7,
            length_uncertainty_cm=0.1 / (6 ** 0.5),
            margin_cm=0.8,
            bins=80,
            channel='green',
            response='srgb',
            direction='left',
            subtract_background=False,
            clipping_source='beam',
        ),
    },
}

SAMPLE = SAMPLES[DYE]
PHOTO_FOLDER = SAMPLE['photo_folder']
REGIONS_FILE = IMAGING_DIR / DYE / 'beam_regions.json'
OUTPUT_ROOT = RUNS_DIR / DYE
SETTINGS = SAMPLE['settings']


def run_analysis(photo_folder, regions_file, output, settings, concentrations, dye):
    """Load saved regions, analyze every photo, and save plots and summaries."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    settings.validate()
    photos = find_photos(photo_folder)
    if not photos:
        raise ValueError(f'No supported photos in {photo_folder}')
    selections = load_json(regions_file)
    for photo in photos:
        find_region(selections, photo)
    prepare_output(output)
    save_json(output/'regions.json', selections)

    results = []
    for photo in photos:
        print(photo.name, flush=True)
        image = load_image(photo)
        identity = photo_identity(photo, concentrations)
        region = Region.from_dict(find_region(selections, photo))
        try:
            analysis = analyze_photo(image, region, settings)
        except (ValueError, RuntimeError) as error:
            results.append(dict(**identity, error=str(error)))
            print(f'  ERROR: {error}', flush=True)
            continue
        write_profile(output/(photo.stem+'_profile.csv'), analysis)
        save_photo_plot(output/(photo.stem+'_fit.png'), image, region, analysis, settings, identity, plt)
        results.append(dict(**identity, **analysis.metrics))
        print(f"  mu={analysis.metrics['mu_cm_inverse']:.6g}; bins={analysis.metrics['fit_bins']}", flush=True)

    metadata = dict(folder=str(photo_folder.resolve()), output=str(output.resolve()),
                    regions=str(regions_file.resolve()), dye=dye,
                    concentrations_mM=concentrations)
    save_json(output/'results.json', dict(settings=metadata, analysis_settings=asdict(settings), results=results))
    write_csv(output/'summary.csv', results)
    concentration_plot(results, output, plt)
    if any('error' in row for row in results):
        raise ValueError(f'Some photos failed; see {output / "results.json"}')
    return results


def main():
    """One run: analyze photos, draw saved regions, report the output location."""
    if SETTINGS is None:
        raise ValueError(f'Set the analysis settings for {DYE} before running it')
    if not REGIONS_FILE.is_file():
        raise ValueError(f'Save beam rectangles for {DYE} in {REGIONS_FILE} first')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    output = OUTPUT_ROOT / f'run_{stamp}'
    run_analysis(PHOTO_FOLDER, REGIONS_FILE, output, SETTINGS, SAMPLE['concentrations_mM'], DYE)
    save_region_overview(output)
    print(f'Finished. Results: {output}', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 1:
        raise SystemExit('This script takes no arguments. Edit the settings at the top of the file.')
    main()

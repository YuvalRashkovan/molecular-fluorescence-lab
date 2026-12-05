"""Create the beam-region overview from completed results; no fitting.

Called by fluorescence_analysis.py; this module has no separate entry point.
"""
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'fl_matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis_core import Region
from analysis_io import find_region, load_image, load_json
from analysis_plots import draw_regions


def save_region_overview(output):
    """Draw the saved rectangles without changing selections or recalculating fits."""
    current = load_json(output/'results.json')
    photos = Path(current['settings']['folder'])
    selections = load_json(output/'regions.json')
    rows = current['results']
    if not rows or any('error' in row for row in rows):
        raise ValueError('Review requires a nonempty set of successful fits')
    panel_rows = (len(rows) + 1) // 2
    region_fig, region_axes = plt.subplots(panel_rows, 2, figsize=(15, 2*panel_rows),
                                          layout='constrained', squeeze=False)
    for row, region_ax in zip(rows, region_axes.flat):
        photo = photos/row['file']
        image = load_image(photo)
        region = Region.from_dict(find_region(selections, photo))
        draw_regions(region_ax, image, region)
        region_ax.set_title(f'{photo.stem}: y={region.y0}..{region.y1} ({region.y1-region.y0} px)', fontsize=10)
        region_ax.set_axis_off()
    for unused in list(region_axes.flat)[len(rows):]:
        unused.set_visible(False)
    region_fig.suptitle('Visually reviewed beam rectangles — no background region\nHorizontal calibration spans unchanged; original photos are unmodified')
    region_fig.savefig(output/'regions_overview.png', dpi=150)
    plt.close(region_fig)
    print(f'Saved beam rectangles for {len(rows)} photos to {output / "regions_overview.png"}')

"""Read images/selections and write analysis artifacts; no fitting decisions."""
import csv
import json
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()   # lets Pillow open HEIC photos on Windows and Linux

ROOT = Path(__file__).resolve().parents[1]           # repository root
PHOTO_DIR = ROOT / 'data' / 'photos'                 # data/photos/photo-FL, photo-R6G, photo-RB
IMAGING_DIR = ROOT / 'data' / 'spatial_imaging'      # data/spatial_imaging/<dye>/beam_regions.json
RUNS_DIR = ROOT / 'image_analysis' / 'runs'          # new results go to runs/<dye>/run_<time>/
DEFAULT_PHOTO_DIR = PHOTO_DIR / 'photo-FL'
DEFAULT_REGIONS = IMAGING_DIR / 'fluorescein' / 'beam_regions.json'


def load_image(path):
    """Read JPEG, PNG or HEIC as an RGB array, upright according to the EXIF orientation.

    The results in the paper were obtained on macOS, where HEIC photos are decoded
    with Apple's sips tool. On macOS this is still done; on other systems the HEIC
    photos are decoded with pillow-heif (libheif), which can give slightly different
    pixel values.
    """
    path = Path(path)
    if path.suffix.lower() in ('.heic', '.heif') and platform.system() == 'Darwin' and shutil.which('sips'):
        with tempfile.TemporaryDirectory(prefix='fluorescence_heic_') as folder:
            decoded = Path(folder) / 'decoded.png'
            subprocess.run(['sips', '-s', 'format', 'png', str(path), '--out', str(decoded)],
                           check=True, capture_output=True, text=True)
            return load_image(decoded)
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def load_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def find_photos(folder):
    """Find supported images and sort numbered photos naturally (1, 2, ..., 10)."""
    extensions = {'.jpeg', '.jpg', '.png', '.heic', '.heif'}
    photos = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    return sorted(photos, key=lambda p: [int(part) if part.isdigit() else part.lower()
                                       for part in re.split(r'(\d+)', p.name)])


def photo_identity(path, concentrations):
    """Use only the selected dye's concentration map; never borrow another dye's."""
    concentration = concentrations.get(path.stem.upper())
    return dict(file=path.name, concentration_mM=concentration,
                concentration_M=concentration * 1e-3 if concentration is not None else None)


def find_region(selections, photo):
    """Look up a photo by filename or absolute path."""
    for key in (str(photo.resolve()), photo.name):
        if key in selections:
            return selections[key]
    raise ValueError(f'No region saved for {photo.name}; update the saved regions file')


def prepare_output(output, overwrite=False):
    """Fail before touching an existing result set unless explicitly requested."""
    if output.exists() and not overwrite:
        # A directory containing only saved selections is ready for results.
        conflicts = [p for p in output.iterdir() if p.name != 'regions.json']
        if conflicts:
            raise FileExistsError(f'Results already exist in {output}; choose a new output folder')
    output.mkdir(parents=True, exist_ok=True)


def write_profile(path, analysis):
    data = np.column_stack((analysis.profile.as_array(), analysis.used_in_fit.astype(int),
                            analysis.prediction, analysis.residual))
    np.savetxt(path, data, delimiter=',', comments='',
               header='x_cm,beam_mean,background_mean,signal,clipped_column_fraction,used_in_fit,fit,residual')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

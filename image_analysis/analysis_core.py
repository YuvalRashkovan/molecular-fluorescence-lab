"""Numerical analysis only: no file access, plotting, or command-line parsing.

Read analyze_photo() first. Its three steps are extraction, binning, and fitting.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

CONCENTRATIONS_MM = dict(zip(
    [f'FL{i}' for i in range(1, 11)],
    [0.1, 0.05, 0.025, 0.01, 0.005, 0.0025, 0.001, 0.0008, 0.0005, 0.0001],
))


@dataclass(frozen=True)
class AnalysisSettings:
    """Physical assumptions and numerical options for one analysis."""
    length_cm: float = 7.7
    length_uncertainty_cm: float = 0.1 / np.sqrt(6)
    margin_cm: float = 0.8
    bins: int = 80
    channel: str = 'green'
    response: str = 'srgb'
    direction: str = 'left'
    subtract_background: bool = False
    clipping_source: str = 'beam'

    def validate(self):
        if not np.isfinite([self.length_cm, self.length_uncertainty_cm, self.margin_cm]).all():
            raise ValueError('Lengths and uncertainties must be finite')
        if self.length_cm <= 0 or self.length_uncertainty_cm < 0:
            raise ValueError('Length must be positive; uncertainty cannot be negative')
        if not 0 <= self.margin_cm < self.length_cm / 2 or self.bins < 8:
            raise ValueError('Invalid end margin or fewer than eight bins')
        for value, allowed in ((self.channel, ('red', 'green', 'blue')),
                               (self.response, ('srgb', 'encoded')),
                               (self.direction, ('left', 'right')),
                               (self.clipping_source, ('beam', 'both'))):
            if value not in allowed:
                raise ValueError(f'Unsupported option: {value}')

    @property
    def needs_background(self):
        return self.subtract_background or self.clipping_source == 'both'


@dataclass(frozen=True)
class Region:
    """Sampling rectangle plus independent full-span calibration boundaries.

    End indices are exclusive. When omitted, calibration spans the rectangle.
    """
    x0: int
    x1: int
    y0: int
    y1: int
    bg0: int | None = None
    bg1: int | None = None
    calibration_x0: int | None = None
    calibration_x1: int | None = None

    @property
    def calibration_bounds(self):
        if self.calibration_x0 is None and self.calibration_x1 is None:
            return self.x0, self.x1
        return self.calibration_x0, self.calibration_x1

    @classmethod
    def from_dict(cls, values):
        return cls(**{key: values[key] for key in cls.__dataclass_fields__ if key in values})

    def validate(self, shape, needs_background=False):
        height, width = shape[:2]
        if not all(isinstance(v, (int, np.integer)) for v in (self.x0, self.x1, self.y0, self.y1)):
            raise ValueError('Region coordinates must be integer pixels')
        if not (0 <= self.x0 < self.x1 < width and 0 <= self.y0 < self.y1 <= height):
            raise ValueError('Beam region outside image or boundaries in wrong order')
        calibration_left, calibration_right = self.calibration_bounds
        if not all(isinstance(v, (int, np.integer)) for v in (calibration_left, calibration_right)):
            raise ValueError('Both calibration boundaries must be integer pixels')
        if not 0 <= calibration_left <= self.x0 < self.x1 <= calibration_right < width:
            raise ValueError('Sampling rectangle must lie inside the calibration span')
        if needs_background:
            if not all(isinstance(v, (int, np.integer)) for v in (self.bg0, self.bg1)):
                raise ValueError('This mode requires saved background coordinates')
            if not 0 <= self.bg0 < self.bg1 <= height:
                raise ValueError('Background region outside image')
            if max(self.y0, self.bg0) < min(self.y1, self.bg1):
                raise ValueError('Beam and background bands must not overlap')


@dataclass(frozen=True)
class ColumnSignals:
    distance: np.ndarray
    beam: np.ndarray
    background: np.ndarray
    signal: np.ndarray
    clipped: np.ndarray


@dataclass(frozen=True)
class Profile:
    """One value per distance bin; NaN background means it was not sampled."""
    distance: np.ndarray
    beam: np.ndarray
    background: np.ndarray
    signal: np.ndarray
    clipped_fraction: np.ndarray

    def as_array(self):
        return np.column_stack((self.distance, self.beam, self.background,
                                self.signal, self.clipped_fraction))


@dataclass(frozen=True)
class PhotoAnalysis:
    profile: Profile
    used_in_fit: np.ndarray
    prediction: np.ndarray
    residual: np.ndarray
    metrics: dict


def model(distance, amplitude, attenuation, offset):
    """Fluorescence model: A exp(-mu x) + B; mu has units cm^-1."""
    return amplitude * np.exp(-attenuation * distance) + offset


def linearize(values, response):
    """Approximate JPEG linearization, not a calibrated camera response.

    Explicit NumPy ufuncs preserve the validated behavior on local Python 3.14.
    """
    values = np.divide(np.asarray(values, dtype=np.float64), 255.0)
    if response == 'encoded':
        return values
    return np.where(values <= 0.04045, np.divide(values, 12.92),
                    np.power(np.divide(np.add(values, 0.055), 1.055), 2.4))


def extract_columns(image, region, settings):
    """Average vertically within the beam, then optionally subtract background."""
    channel = {'red': 0, 'green': 1, 'blue': 2}[settings.channel]
    beam_pixels = image[region.y0:region.y1, region.x0:region.x1, channel]
    beam = linearize(beam_pixels, settings.response).mean(axis=0)
    clipped = (beam_pixels >= 254).any(axis=0)
    background = np.full_like(beam, np.nan)
    if settings.needs_background:
        background_pixels = image[region.bg0:region.bg1, region.x0:region.x1, channel]
        background = linearize(background_pixels, settings.response).mean(axis=0)
        if settings.clipping_source == 'both':
            clipped |= (background_pixels >= 254).any(axis=0)
    signal = beam - background if settings.subtract_background else beam
    calibration_left, calibration_right = region.calibration_bounds
    distance = ((np.arange(region.x0, region.x1) - calibration_left)
                * settings.length_cm / (calibration_right - calibration_left))
    if settings.direction == 'right':
        distance = settings.length_cm - distance
    return ColumnSignals(distance, beam, background, signal, clipped)


def bin_columns(columns, settings):
    """Average columns into equal-width distance bins without smoothing."""
    rows = []
    edges = np.linspace(0, settings.length_cm, settings.bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (columns.distance >= low) & (columns.distance < high)
        if inside.any():
            rows.append([values[inside].mean() for values in (
                columns.distance, columns.beam, columns.background, columns.signal, columns.clipped)])
    return Profile(*np.asarray(rows).T)


def fit_profile(profile, settings, fit_function=curve_fit):
    """Unweighted bounded least squares; fit_function can be supplied for testing."""
    distance, signal = profile.distance, profile.signal
    keep = ((distance >= settings.margin_cm)
            & (distance <= settings.length_cm - settings.margin_cm)
            & (profile.clipped_fraction == 0))
    if keep.sum() < 8:
        raise ValueError('Fewer than eight unclipped interior bins; choose another band/image')
    fitted_signal = signal[keep]
    scale = max(float(np.ptp(fitted_signal)), 1e-5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', OptimizeWarning)
        parameters, covariance = fit_function(
            model, distance[keep], fitted_signal,
            p0=[scale, 1 / settings.length_cm, float(fitted_signal.min())],
            bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]), maxfev=30000,
        )
    prediction = model(distance, *parameters)
    residual = signal - prediction
    total_variation = float(np.sum((fitted_signal - fitted_signal.mean()) ** 2))
    mu_error = float(np.sqrt(covariance[1, 1]))
    notes = ['Exploratory JPEG estimate; regression error excludes camera/ROI systematics']
    if not settings.subtract_background:
        notes.append(f'No background subtraction; free offset; clipping source: {settings.clipping_source}')
    if (profile.clipped_fraction > 0).any():
        notes.append('Clipped/near-clipped bins excluded')
    if caught or not np.isfinite(mu_error) or mu_error > parameters[1] / 2:
        notes.append('Attenuation poorly constrained; inspect residuals and parameter covariance')
    metrics = dict(
        A=float(parameters[0]), mu_cm_inverse=float(parameters[1]), B=float(parameters[2]),
        mu_regression_se=mu_error,
        mu_scale_uncertainty=float(parameters[1] * settings.length_uncertainty_cm / settings.length_cm),
        r_squared=1 - float(np.sum(residual[keep] ** 2)) / total_variation if total_variation else None,
        fit_bins=int(keep.sum()), notes='; '.join(notes),
    )
    return PhotoAnalysis(profile, keep, prediction, residual, metrics)


def analyze_photo(image, region, settings):
    """The complete numerical pipeline for one already-loaded photograph."""
    settings.validate()
    region.validate(image.shape, settings.needs_background)
    columns = extract_columns(image, region, settings)
    profile = bin_columns(columns, settings)
    return fit_profile(profile, settings)

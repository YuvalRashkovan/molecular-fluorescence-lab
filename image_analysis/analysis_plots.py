"""Display selections and numerical outputs; never compute or alter fits."""
from pathlib import Path
import numpy as np


def draw_regions(ax, image, region, show_background=False):
    from matplotlib.patches import Rectangle
    ax.imshow(image)
    bands = [(region.y0, region.y1, 'lime')]
    if show_background:
        bands.append((region.bg0, region.bg1, 'cyan'))
    for top, bottom, color in bands:
        ax.add_patch(Rectangle((region.x0, top), region.x1 - region.x0, bottom - top,
                               fill=False, edgecolor=color, linewidth=1.2))
    calibration_left, calibration_right = region.calibration_bounds
    ax.set_xlim(max(0, calibration_left - 100), min(image.shape[1], calibration_right + 100))
    ax.set_ylim(min(image.shape[0], max(b[1] for b in bands) + 100),
                max(0, min(b[0] for b in bands) - 100))


def select_region(image, name, plt, needs_background=False):
    """Four clicks for beam-only analysis; six when background is needed."""
    labels = 'left wall, right wall, beam top, beam bottom'
    count = 4
    if needs_background:
        labels += ', background top, background bottom'
        count = 6
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image)
    ax.set_title(f'{name}\nClick: {labels}')
    points = plt.ginput(count, timeout=0)
    plt.close(fig)
    if len(points) != count:
        raise ValueError(f'Selection cancelled: {count} clicks required')
    keys = ['x0', 'x1', 'y0', 'y1', 'bg0', 'bg1'][:count]
    coordinates = [round(points[0][0]), round(points[1][0])] + [round(p[1]) for p in points[2:]]
    return dict(zip(keys, coordinates))


def save_photo_plot(path, image, region, analysis, settings, identity, plt):
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout='constrained')
    draw_regions(axes[0], image, region, show_background=settings.subtract_background)
    label = 'Green: beam; cyan: background' if settings.subtract_background else 'Green: beam only; no background subtraction'
    axes[0].set_title(f"{identity['file']} | {identity['concentration_mM']} mM\n{label}")
    profile, keep = analysis.profile, analysis.used_in_fit
    axes[1].plot(profile.distance, profile.signal, '.', color='.75', label='Excluded bins')
    axes[1].plot(profile.distance[keep], profile.signal[keep], '.', label='Fit bins')
    axes[1].plot(profile.distance, analysis.prediction, label='Exponential + offset')
    axes[1].set_ylabel('Background-subtracted signal' if settings.subtract_background else 'Beam mean (relative linearized units)')
    metrics = analysis.metrics
    status = ' | poorly constrained' if 'poorly constrained' in metrics['notes'] else ''
    axes[1].set_title(f"mu = {metrics['mu_cm_inverse']:.4g} cm^-1; regression SE = {metrics['mu_regression_se']:.2g}{status}")
    axes[1].legend()
    axes[2].plot(profile.distance[keep], analysis.residual[keep], '.')
    axes[2].axhline(0, color='black', lw=1)
    axes[2].set(xlabel='Distance from entrance (cm)', ylabel='Measured - fitted signal')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def concentration_plot(results, output, plt):
    rows = [row for row in results if 'mu_cm_inverse' in row and row.get('concentration_mM') is not None]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for ax in axes:
        for row in rows:
            error = row['mu_regression_se']
            weak = 'poorly constrained' in row['notes'] or not np.isfinite(error)
            # Unresolved optimizer values are excluded instead of plotted as measurements.
            if weak:
                continue
            ax.errorbar(row['concentration_mM'], row['mu_cm_inverse'], yerr=error,
                        fmt='o', color='tab:blue', capsize=3)
            ax.annotate(Path(row['file']).stem, (row['concentration_mM'], row['mu_cm_inverse']),
                        xytext=(4, 4), textcoords='offset points', fontsize=8)
        ax.set(xlabel='Concentration (mM)', ylabel='Attenuation mu (cm^-1)')
        ax.grid(alpha=.2)
    axes[0].set_xlim(left=0)
    axes[1].set_xscale('log')
    fig.suptitle('Constrained fits only; unresolved fits omitted\nBars: regression SE only; no concentration regression')
    fig.savefig(output/'concentration.png', dpi=150)
    plt.close(fig)

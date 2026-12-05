"""Run from the repository root: python -m unittest discover -s image_analysis/tests -v"""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'fl_matplotlib'))
import numpy as np
from analysis_core import AnalysisSettings, Region, analyze_photo, extract_columns, linearize
from analysis_io import DEFAULT_PHOTO_DIR, find_photos, find_region, photo_identity, prepare_output
from analysis_plots import draw_regions, select_region
import fluorescence_analysis as entry


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.settings = AnalysisSettings(response='encoded')
        self.region = Region(0, 800, 0, 10)
        self.image = np.zeros((30, 801, 3), dtype=float)
        distance = np.arange(800) * 7.7 / 800
        self.image[:10, :800, 1] = 255 * (.6*np.exp(-.4*distance)+.08)

    def test_known_exponential_without_background(self):
        result = analyze_photo(self.image, self.region, self.settings)
        self.assertAlmostEqual(result.metrics['mu_cm_inverse'], .4, places=3)
        np.testing.assert_array_equal(result.profile.signal, result.profile.beam)
        self.assertTrue(np.isnan(result.profile.background).all())

    def test_unused_background_cannot_affect_beam_analysis(self):
        region = replace(self.region, bg0=20, bg1=30)
        before = analyze_photo(self.image, region, self.settings)
        self.image[20:30, :, 1] = 255
        after = analyze_photo(self.image, region, self.settings)
        np.testing.assert_array_equal(before.profile.as_array(), after.profile.as_array())
        np.testing.assert_array_equal(before.used_in_fit, after.used_in_fit)
        self.assertEqual(before.metrics, after.metrics)

    def test_explicit_background_and_clipping(self):
        region = replace(self.region, bg0=20, bg1=30)
        self.image[20:30, :, 1] = 255*.03
        result = analyze_photo(self.image, region, replace(self.settings, subtract_background=True))
        np.testing.assert_allclose(result.profile.signal, result.profile.beam-.03, atol=1e-14)
        self.image[20:30, :, 1] = 255
        with self.assertRaisesRegex(ValueError, 'Fewer than eight'):
            analyze_photo(self.image, region, replace(self.settings, clipping_source='both'))

    def test_invalid_regions_and_settings(self):
        for settings in (replace(self.settings, length_cm=0), replace(self.settings, margin_cm=4),
                         replace(self.settings, bins=7), replace(self.settings, length_cm=float('nan'))):
            with self.assertRaises(ValueError):
                analyze_photo(self.image, self.region, settings)
        with self.assertRaisesRegex(ValueError, 'requires saved background'):
            analyze_photo(self.image, self.region, replace(self.settings, clipping_source='both'))
        with self.assertRaises(ValueError):
            analyze_photo(self.image, replace(self.region, y1=40), self.settings)

    def test_crop_preserves_calibrated_distances_and_attenuation(self):
        full = extract_columns(self.image, self.region, self.settings)
        crop = replace(self.region, x0=84, x1=716, calibration_x0=0, calibration_x1=800)
        sampled = extract_columns(self.image, crop, self.settings)
        np.testing.assert_array_equal(sampled.distance, full.distance[84:716])
        self.assertGreaterEqual(sampled.distance.min(), .8)
        self.assertLessEqual(sampled.distance.max(), 6.9)
        fit = analyze_photo(self.image, crop, self.settings)
        self.assertAlmostEqual(fit.metrics['mu_cm_inverse'], .4, places=3)
        self.assertGreaterEqual(fit.profile.distance.min(), .8)
        self.assertLessEqual(fit.profile.distance.max(), 6.9)

    def test_crop_preserves_right_entrance_calibration(self):
        settings = replace(self.settings, direction='right')
        full = extract_columns(self.image, self.region, settings)
        crop = replace(self.region, x0=84, x1=716, calibration_x0=0, calibration_x1=800)
        sampled = extract_columns(self.image, crop, settings)
        np.testing.assert_array_equal(sampled.distance, full.distance[84:716])
        image = self.image.copy()
        image[:, :800] = image[:, :800][:, ::-1]
        result = analyze_photo(image, crop, settings)
        self.assertAlmostEqual(result.metrics['mu_cm_inverse'], .4, places=3)

    def test_calibration_must_enclose_sampling_rectangle(self):
        for crop in (replace(self.region, calibration_x0=5, calibration_x1=799),
                     replace(self.region, calibration_x0=0),
                     replace(self.region, calibration_x0=0, calibration_x1=900)):
            with self.assertRaises(ValueError):
                analyze_photo(self.image, crop, self.settings)

    def test_srgb_reference_values(self):
        np.testing.assert_allclose(linearize(np.array([0, 255, 127.5]), 'srgb'),
                                   [0, 1, .21404114048223255], atol=1e-14)

    def test_right_direction_recovers_mirrored_decay(self):
        self.image[:, :800] = self.image[:, :800][:, ::-1]
        result = analyze_photo(self.image, self.region, replace(self.settings, direction='right'))
        self.assertAlmostEqual(result.metrics['mu_cm_inverse'], .4, places=3)


class InterfaceTests(unittest.TestCase):
    def test_filename_and_absolute_path_selection_keys(self):
        photo = DEFAULT_PHOTO_DIR/'FL1.jpeg'
        self.assertEqual(find_region({photo.name: {'x0': 1}}, photo), {'x0': 1})
        self.assertEqual(find_region({str(photo.resolve()): {'x0': 1}}, photo), {'x0': 1})

    def test_settings_are_beam_only(self):
        self.assertFalse(entry.SETTINGS.subtract_background)
        self.assertEqual(entry.SETTINGS.clipping_source, 'beam')
        self.assertTrue(entry.PHOTO_FOLDER.is_dir())
        self.assertTrue(entry.REGIONS_FILE.is_file())

    def test_dye_paths_are_separate(self):
        from analysis_io import RUNS_DIR
        outputs = {RUNS_DIR / dye for dye in entry.SAMPLES}
        self.assertEqual(len(outputs), 3)
        self.assertEqual(entry.OUTPUT_ROOT, RUNS_DIR/'fluorescein')
        self.assertIsNone(photo_identity(Path('R6G1.heic'), {})['concentration_mM'])
        self.assertEqual(photo_identity(Path('R6G1.heic'), {'R6G1': .05})['concentration_mM'], .05)

    def test_photo_discovery_handles_all_dyes_and_natural_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('R6G10.heic', 'R6G2.HEIC', 'R6G1.heic', 'notes.txt'):
                (root/name).touch()
            self.assertEqual([p.name for p in find_photos(root)],
                             ['R6G1.heic', 'R6G2.HEIC', 'R6G10.heic'])

    def test_protection_against_overwriting(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output/'results.json').write_text('preserve me')
            with self.assertRaises(FileExistsError):
                prepare_output(output)
            self.assertEqual((output/'results.json').read_text(), 'preserve me')

    def test_beam_plot_has_exactly_one_rectangle(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        draw_regions(ax, np.zeros((30, 40, 3)), Region(1, 30, 5, 15, 20, 25))
        self.assertEqual(len(ax.patches), 1)
        plt.close(fig)

    def test_beam_selection_asks_for_four_clicks(self):
        from unittest.mock import Mock
        plot = Mock()
        plot.subplots.return_value = (Mock(), Mock())
        plot.ginput.return_value = [(2, 0), (20, 0), (0, 4), (0, 10)]
        region = select_region(np.zeros((30, 30, 3)), 'test', plot)
        plot.ginput.assert_called_once_with(4, timeout=0)
        self.assertEqual(region, dict(x0=2, x1=20, y0=4, y1=10))

    def test_imports_have_no_analysis_side_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, '-c',
                'import sys; sys.path.insert(0, sys.argv[1]); import fluorescence_analysis; import review_beam',
                str(SOURCE_DIR)], cwd=folder, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_main_wires_analysis_then_overview_without_running_either(self):
        from unittest.mock import Mock, patch
        calls = Mock()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'runs'
            with patch.object(entry, 'OUTPUT_ROOT', root), \
                 patch.object(entry, 'run_analysis', calls.analyze), \
                 patch.object(entry, 'save_region_overview', calls.overview), patch('builtins.print'):
                entry.main()
            args = calls.analyze.call_args.args
            self.assertEqual(args[:2], (entry.PHOTO_FOLDER, entry.REGIONS_FILE))
            self.assertEqual(args[2].parent, root)
            self.assertEqual(args[3], entry.SETTINGS)
            calls.overview.assert_called_once_with(args[2])
            self.assertEqual([c[0] for c in calls.mock_calls], ['analyze', 'overview'])
            self.assertFalse(root.exists())

    def test_extra_arguments_are_rejected_without_analysis(self):
        result = subprocess.run([sys.executable, str(SOURCE_DIR/'fluorescence_analysis.py'),
                                 '--output', 'unused'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('takes no arguments', result.stderr)



if __name__ == '__main__':
    unittest.main()

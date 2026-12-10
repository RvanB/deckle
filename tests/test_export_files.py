"""Checks for finished-page and layer exports."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from deckle.export.files import compose_final, export_bundle, planned_paths
from deckle.imaging.core import saturation_assignment


class DocumentExportTests(unittest.TestCase):
    def test_fast_saturation_split_matches_exact_threshold(self):
        rgb = np.random.default_rng(15).integers(0, 256, (127, 131, 3), dtype=np.uint8)
        rgb[0, :3] = [[0, 0, 0], [255, 255, 255], [255, 0, 0]]
        highest = rgb.max(axis=2).astype(np.int32)
        spread = highest - rgb.min(axis=2).astype(np.int32)
        for threshold in (0, 25, 50, 100):
            expected = np.where(spread * 100 > highest * threshold, 255, 0).astype(np.uint8)
            np.testing.assert_array_equal(saturation_assignment(rgb, threshold), expected)

    def test_export_composes_edited_layers_and_assignment(self):
        rgb = np.array([[[60, 90, 120], [220, 30, 20], [255, 255, 255]]],
                       dtype=np.uint8)
        assignment = np.array([[0, 255, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            paths = export_bundle(folder, "page-finished",
                                  {"final", "black_white", "spot_color", "assignment"},
                                  rgb, assignment)
            self.assertEqual(len(paths), 4)
            final = np.asarray(Image.open(folder / "page-finished.png"))
            black_white = np.asarray(Image.open(folder / "page-finished-black-white.png"))
            spot = np.asarray(Image.open(folder / "page-finished-spot-color.png"))
            saved_assignment = np.asarray(Image.open(folder / "page-finished-assignment.png"))
            np.testing.assert_array_equal(final, compose_final(rgb, assignment))
            np.testing.assert_array_equal(final[0, 1], rgb[0, 1])
            np.testing.assert_array_equal(black_white[0, 1], [255, 255, 255])
            np.testing.assert_array_equal(spot[0, 0], [255, 255, 255])
            np.testing.assert_array_equal(saved_assignment, assignment)

    def test_export_paths_require_safe_name_and_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(planned_paths(folder, "page", {"final"})["final"],
                             folder / "page.png")
            self.assertEqual(planned_paths(folder, "page.png", {"final"})["final"],
                             folder / "page.png")
            for name in ("", "../page", "folder\\page"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    planned_paths(folder, name, {"final"})
            with self.assertRaises(ValueError):
                planned_paths(folder, "page", set())


if __name__ == "__main__":
    unittest.main()

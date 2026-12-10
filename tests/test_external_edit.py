"""External edit: overlays, the round trip through another app, and read-only copies."""

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from deckle.ui import main_window as stack_module
from deckle.ui.cards import external as external_edit
from deckle.ui.main_window import MainWindow
from deckle.imaging.overlay import apply_overlay, overlay_from, read_edit
from deckle.stack.pipeline import run_recipe
from deckle.stack.recipe import read_sidecar, store_dir
from test_library import scan


class OverlayTests(unittest.TestCase):
    def test_only_changed_pixels_are_kept_and_laid_over(self):
        base = np.full((40, 60, 3), 200, np.uint8)
        edited = base.copy()
        edited[10:20, 10:30] = [255, 0, 0]
        edited[0, 0] = [201, 199, 200]          # Rounding by the app is not an edit.
        overlay = overlay_from(base, edited)
        self.assertEqual(int((overlay[..., 3] > 0).sum()), 200)
        np.testing.assert_array_equal(apply_overlay(base, overlay), np.where(
            overlay[..., 3:4] > 0, edited, base))
        # On a changed input the edit is laid over it, stretched to fit.
        other = np.full((80, 120, 3), 50, np.uint8)
        laid = apply_overlay(other, overlay)
        np.testing.assert_array_equal(laid[30, 40], [255, 0, 0])
        np.testing.assert_array_equal(laid[70, 100], [50, 50, 50])
        self.assertIs(apply_overlay(base, overlay_from(base, base)), base)

    def test_resized_edits_and_transparency(self):
        base = np.full((40, 60, 3), 200, np.uint8)
        bigger = np.full((80, 120, 3), 10, np.uint8)
        self.assertTrue(overlay_from(base, bigger)[..., 3].all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edit.tif"
            rgba = np.zeros((40, 60, 4), np.uint8)
            rgba[:20] = [0, 0, 255, 255]          # Opaque blue on top, transparent below.
            Image.fromarray(rgba).save(path)
            read = read_edit(path, base)
            np.testing.assert_array_equal(read[5, 5], [0, 0, 255])
            np.testing.assert_array_equal(read[30, 5], [200, 200, 200])


class RoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wait(self, condition, seconds=15):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition())

    def _settled(self, window):
        self._wait(lambda: window.applied_signature == window._stack_signature()
                   and not window.full_requested)

    def test_edit_in_another_app_and_bring_it_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = scan(Path(folder) / "a.png")
            original = path.read_bytes()
            window = MainWindow()
            window.show()
            self.assertTrue(window.open_path(path))
            window.add_filter("external")
            self._settled(window)
            stage = window.nodes[0].widget
            opened = []
            with patch.object(external_edit, "launch", lambda app, file: opened.append(file)):
                stage.open_in_app()
            edit = opened[0]
            self.assertEqual(edit.parent, store_dir(path) / "edits")
            self.assertTrue(edit.with_name(f"{edit.stem}-input.png").is_file())

            # The app paints a green box and saves over its copy.
            pixels = np.asarray(Image.open(edit).convert("RGB")).copy()
            pixels[5:15, 80:120] = [0, 200, 0]
            time.sleep(0.05)
            Image.fromarray(pixels).save(edit, compression="tiff_lzw")
            os.utime(edit, (time.time() + 5, time.time() + 5))
            self.assertFalse(stage.check_edit())      # Waits a tick for the save to finish.
            self.assertTrue(stage.check_edit())
            self._settled(window)
            np.testing.assert_array_equal(window.final_result[10, 100], [0, 200, 0])
            self.assertEqual(path.read_bytes(), original)   # The scan is untouched.

            window.flush_sidecar()
            home = store_dir(path)
            self.assertTrue((home / "01-external" / "overlay.png").is_file())
            saved = read_sidecar(path).recipe
            self.assertIn("another app", saved.steps[0].hand_edit_note())
            rgb = np.asarray(Image.open(path).convert("RGB"))
            np.testing.assert_array_equal(run_recipe(rgb, saved).final, window.final_result)

            # A filter added before the edit makes it stale until kept.
            window.select_filter(0)
            window.add_filter("median")
            window._move_node(window.nodes[1], -1)
            self._settled(window)
            self.assertEqual(window.nodes[1].kind, "external")
            self.assertTrue(stage.is_stale())
            self.assertFalse(stage.stale.isHidden())
            window.flush_sidecar()
            result = run_recipe(rgb, read_sidecar(path).recipe, store=path)
            self.assertIn("external edit (filter 2)", result.notes[0])
            stage.keep_edit()
            self.assertFalse(stage.is_stale())
            window.flush_sidecar()
            self.assertEqual(run_recipe(rgb, read_sidecar(path).recipe, store=path).notes, [])
            window.close()

            reopened = MainWindow()
            reopened.show()
            self.assertTrue(reopened.open_path(path))
            self._settled(reopened)
            again = reopened.nodes[1].widget
            self.assertIsNotNone(again.overlay)
            self.assertFalse(again.is_stale())
            np.testing.assert_array_equal(reopened.final_result[10, 100], [0, 200, 0])
            self.assertTrue(again.edit_file and (home / again.edit_file).is_file())
            again.discard_edit()
            self._settled(reopened)
            self.assertFalse((home / again.edit_file if again.edit_file else edit).exists())
            self.assertNotEqual(list(reopened.final_result[10, 100]), [0, 200, 0])
            reopened.close()

    def test_open_shown_image_sends_a_read_only_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = scan(Path(folder) / "a.png")
            window = MainWindow()
            window.show()
            self.assertTrue(window.open_path(path))
            window.add_filter("median")
            self._settled(window)
            opened = []
            with patch.object(stack_module.QInputDialog, "getItem",
                              lambda *a: ("Default app", True)), \
                 patch.object(stack_module, "launch", lambda app, file: opened.append(file)):
                window.open_shown_in_app()
            self.assertEqual(opened[0], store_dir(path) / "view" / "01-median.png")
            self.assertFalse(os.stat(opened[0]).st_mode & stat.S_IWUSR)
            window.close()


if __name__ == "__main__":
    unittest.main()

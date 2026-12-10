"""Offscreen checks for saved stacks, the library, and batch work."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication, QDialog

import library_view
from document_cleaner_stack import DocumentCleanerStack
from document_filters import straighten_crop
from pipeline import run_recipe
from recipe import read_sidecar, sidecar_path, store_dir
from test_recipe_pipeline import text_page


def scan(path: Path, shift: int = 0, dpi: int = 300) -> Path:
    pixels = np.full((96, 128, 3), [225, 212, 190], np.uint8)
    pixels[20 + shift:50 + shift, 18:60] = [35, 35, 35]
    pixels[60:84, 70:110] = [190, 30, 25]
    Image.fromarray(pixels).save(path, dpi=(dpi, dpi))
    return path


class LibraryTests(unittest.TestCase):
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

    def _build_stack(self, window):
        """Median, paper with a keep hint, and Separate color with a painted stroke."""
        window.add_filter("median")
        window.add_filter("paper")
        window.add_filter("spot")
        self._settled(window)
        paper = window.nodes[1].widget
        paper.keep_tool.setChecked(True)
        paper._stroke("start", (30, 30), (30, 30))
        paper._stroke("end", (30, 30), (30, 30))
        self._settled(window)   # Paint the spot mask on the updated paper result.
        spot = window.nodes[2].widget
        spot.brush.setValue(10)
        spot._stroke(1, "start", (30, 30), (40, 30))  # Paint part of the black into spot.
        spot._stroke(1, "end", (40, 30), (40, 30))
        self.assertTrue(spot.hand_edited)
        self._settled(window)

    def test_editor_matches_batch_and_stack_is_saved_with_the_image(self):
        with tempfile.TemporaryDirectory() as folder:
            first = scan(Path(folder) / "a.png")
            second = scan(Path(folder) / "b.png", shift=6)
            window = DocumentCleanerStack()
            window.show()
            self.assertTrue(window.open_path(first))
            self._build_stack(window)
            recipe = window.current_recipe()
            rgb = np.asarray(Image.open(first).convert("RGB"))
            batch = run_recipe(rgb, recipe)
            np.testing.assert_array_equal(batch.final, window.final_result)

            window.flush_sidecar()
            saved = read_sidecar(first)
            self.assertEqual([s.kind for s in saved.recipe.steps], ["median", "paper", "spot"])
            self.assertIn("mask", saved.recipe.steps[2].images)
            self.assertIn("hints", saved.recipe.steps[1].images)
            self.assertEqual(saved.recipe.steps[2].origin, "a.png")
            self._wait(lambda: read_sidecar(first).preview_image(first) is not None)

            self.assertTrue(window.open_path(second))   # No sidecar: no filters.
            self.assertEqual(window.nodes, [])
            self.assertFalse(sidecar_path(second).exists())
            self.assertTrue(window.open_path(first))    # Its filters come back.
            self.assertEqual([n.kind for n in window.nodes], ["median", "paper", "spot"])
            self._settled(window)
            np.testing.assert_array_equal(window.final_result, batch.final)
            spot = window.nodes[2].widget
            self.assertTrue(spot.hand_edited)
            window.close()

    def test_reopening_uses_the_stored_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            path = scan(Path(folder) / "a.png")
            window = DocumentCleanerStack()
            window.show()
            self.assertTrue(window.open_path(path))
            self._build_stack(window)
            final = window.final_result.copy()
            home = store_dir(path)
            self._wait(lambda: all((home / name / "stage.json").is_file() for name in
                                   ("01-median", "02-paper", "03-spot"))
                       and (home / "02-paper" / "flat.png").is_file())
            window.close()

            import document_cleaner_stack as stack_module
            from median_stage import MedianStage
            calls = []
            original_prepare, original_median = stack_module.paper_prepare, MedianStage.process

            def counted_prepare(*args):
                calls.append("paper")
                return original_prepare(*args)

            def counted_median(*args):
                calls.append("median")
                return original_median(*args)
            with patch.object(stack_module, "paper_prepare", counted_prepare), \
                 patch.object(MedianStage, "process", staticmethod(counted_median)):
                reopened = DocumentCleanerStack()
                reopened.show()
                self.assertTrue(reopened.open_path(path))
                self._settled(reopened)
                np.testing.assert_array_equal(reopened.final_result, final)
                self.assertEqual(calls, [])
                with patch.object(DocumentCleanerStack, "_confirm_mask_reset", lambda *a: True):
                    reopened.nodes[0].widget.radius.setValue(2)   # Now it has to work again.
                    self._settled(reopened)
                self.assertIn("median", calls)
                self.assertIn("paper", calls)
                reopened.close()

    def test_library_copy_paste_render_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = [scan(folder / f"p{i}.png", shift=i * 3, dpi=300 if i < 2 else 600)
                     for i in range(3)]
            window = DocumentCleanerStack()
            window.show()
            self.assertTrue(window.open_path(paths[0]))
            self._build_stack(window)
            window.show_library()
            library = window.library
            self.assertEqual(library.folder, folder)
            self.assertEqual(len(library.items), 3)
            self._wait(lambda: "⚠ hand edits" in library.items[paths[0]].text())

            library.grid.setCurrentItem(library.items[paths[0]])
            library.copy_stack()
            self.assertEqual(len(window.stack_clipboard.steps), 3)
            for path in paths[1:]:
                library.items[path].setSelected(True)
            library.items[paths[0]].setSelected(False)
            seen = {}

            def paste_all(dialog):
                seen["notes"] = sum(1 for step in window.stack_clipboard.steps if step.hand_edit_note())
                return QDialog.DialogCode.Accepted
            with patch.object(library_view.PasteDialog, "exec", paste_all):
                library.paste_stack()
            self.assertEqual(seen["notes"], 2)   # Paper hints and the spot mask.
            for path in paths[1:]:
                pasted = read_sidecar(path).recipe
                self.assertEqual([s.kind for s in pasted.steps], ["median", "paper", "spot"])
                self.assertEqual(pasted.steps[2].origin, "p0.png")
            self.assertEqual(read_sidecar(paths[2]).recipe.dpi, 600)
            self.assertEqual(read_sidecar(paths[2]).recipe.steps[0].settings["radius"], 2)

            # Leave the hand-edited steps out this time.
            with patch.object(library_view.PasteDialog, "exec", lambda d: QDialog.DialogCode.Accepted), \
                 patch.object(library_view.PasteDialog, "chosen", lambda d: [0]):
                library.paste_stack()
            self.assertEqual([s.kind for s in read_sidecar(paths[1]).recipe.steps], ["median"])

            for path in paths:
                library.items[path].setSelected(True)
            library.render_selected()
            self._wait(lambda: not library.job_running, 60)
            self.assertIn("Rendered", library.job_label.text())
            for path in paths:
                self.assertIsNotNone(read_sidecar(path).preview_image(path), path.name)

            def export_all(dialog):
                dialog.checks["pdf"].setChecked(True)
                dialog.checks["black_white_svg"].setChecked(True)
                dialog.combine.setChecked(True)
                dialog.combined_name.setText("book")
                return QDialog.DialogCode.Accepted
            with patch.object(library_view.BatchExportDialog, "exec", export_all):
                library.export_selected()
            self._wait(lambda: not library.job_running, 60)
            out = folder / "cleaned"
            for path in paths:
                self.assertTrue((out / f"{path.stem}-finished.png").is_file())
                self.assertTrue((out / f"{path.stem}-finished.pdf").is_file())
            self.assertTrue((out / "p0-finished-black-white.svg").is_file())
            self.assertFalse((out / "p1-finished-black-white.svg").exists())  # No Separate color.
            self.assertIn("p1.png: no Separate color step", library.job_label.text())
            book = (out / "book.pdf").read_bytes()
            self.assertIn(b"/Count 3", book)
            with Image.open(out / "p2-finished.png") as page:
                self.assertEqual(page.size, (128, 96))
            window.close()

    def test_library_paste_reloads_the_open_image(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            first, second = scan(folder / "a.png"), scan(folder / "b.png")
            window = DocumentCleanerStack()
            window.show()
            self.assertTrue(window.open_path(second))
            window.add_filter("median")
            window.nodes[0].widget.radius.setValue(3)
            self.assertTrue(window.open_path(first))
            window.show_library()
            library = window.library
            self._wait(lambda: "1 filter" in library.items[second].text())
            library.grid.setCurrentItem(library.items[second])
            library.copy_stack()
            library.grid.setCurrentItem(library.items[first])
            with patch.object(library_view.PasteDialog, "exec", lambda d: QDialog.DialogCode.Accepted):
                library.paste_stack()
            self.assertEqual([n.kind for n in window.nodes], ["median"])
            self.assertEqual(window.nodes[0].widget.radius.value(), 3)
            window.show_editor()
            self._settled(window)
            window.close()

    def test_crop_card_detects_skew_for_each_image(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tilted.png"
            Image.fromarray(straighten_crop(text_page(), 3.0, trim=False)).save(path)
            window = DocumentCleanerStack()
            window.show()
            self.assertTrue(window.open_path(path))
            window.add_filter("crop")
            self._settled(window)
            crop = window.nodes[0].widget
            crop.auto.setChecked(True)
            self.assertAlmostEqual(crop.angle.value(), -3.0, delta=0.1)
            self.assertIn("Detected skew", crop.detect_status.text())
            crop.rotate_by(90)                       # Quarter turns keep detection on.
            self.assertTrue(crop.auto.isChecked())
            self.assertAlmostEqual(crop.angle.value(), 87.0, delta=0.1)
            crop.angle.setValue(10)                  # Typing an angle turns it off.
            self.assertFalse(crop.auto.isChecked())
            crop.auto.setChecked(True)
            self._settled(window)
            step = window.current_recipe().steps[0]
            self.assertTrue(step.settings["auto"])
            self.assertIsNone(step.hand_edit_note())
            window.close()


if __name__ == "__main__":
    unittest.main()

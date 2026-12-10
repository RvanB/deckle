"""Offscreen checks for optional, reorderable document filters."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from document_cleaner_qt import ExportDialog
from document_cleaner_stack import DocumentCleanerStack
from document_core import saturation_assignment
from document_filters import (deblur_image, denoise_image, level_correction,
                              straighten_crop, trimmed_crop)


class FilterStackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wait(self, condition, seconds=8):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition())

    def _source(self, folder):
        path = Path(folder) / "scan.png"
        pixels = np.full((96, 96, 3), [225, 212, 190], np.uint8)
        pixels[28:62, 28:62] = [35, 35, 35]
        pixels[65:85, 65:85] = [190, 30, 25]
        Image.fromarray(pixels).save(path)
        return path, pixels

    def test_filters_are_optional_repeatable_and_reorderable(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            self.assertEqual(window._evaluate_to(-1)[0].shape, pixels.shape)
            window.add_filter("spot")
            window.add_filter("clean")
            self.assertEqual([node.kind for node in window.nodes], ["spot", "clean"])
            self.assertEqual(window._evaluate_to(1)[0].shape, pixels.shape)
            window.move_filter(-1)
            self.assertEqual([node.kind for node in window.nodes], ["clean", "spot"])
            window.select_filter(1)
            window.add_filter("clean")
            self.assertEqual([node.kind for node in window.nodes], ["clean", "spot", "clean"])
            self.assertEqual(window._evaluate_to(2)[0].shape, pixels.shape)
            window.move_filter(-1)
            self.assertEqual([node.kind for node in window.nodes], ["clean", "clean", "spot"])
            self.assertEqual(window.selected_index, 1)
            window.remove_filter()
            self.assertEqual(len(window.nodes), 2)
            window.close()

    def test_paper_then_upscale_uses_current_filter_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            window.add_filter("upscale")
            self.assertTrue(window.nodes[1].widget.preview_button.isHidden())
            self.assertTrue(window.nodes[1].widget.apply_button.isHidden())
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertEqual(window.final_result.shape[:2], (192, 192))
            self.assertFalse(any(node.pending for node in window.nodes))
            result, _ = window._evaluate_to(1)
            self.assertEqual(result.shape[:2], (192, 192))
            self.assertIs(window._selected_node(), window.nodes[1])
            self.assertIsNotNone(window.comparison_view.clip)
            window.close()

    def test_export_uses_current_stack_result(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("clean")
            window.add_filter("spot")
            self.assertTrue(window.nodes[1].widget.input_hint.isVisible())
            expected, _ = window._evaluate_to(1)
            with patch.object(ExportDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                 patch.object(ExportDialog, "selection", return_value=(Path(folder), "result", {"final", "assignment"})):
                window.export_current()
            self._wait(lambda: not window.export_pending)
            with Image.open(Path(folder) / "result.png") as image:
                np.testing.assert_array_equal(np.asarray(image), expected)
            self.assertTrue((Path(folder) / "result-assignment.png").is_file())
            window.close()

    def test_original_can_export_without_filters(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            with patch.object(ExportDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                 patch.object(ExportDialog, "selection", return_value=(Path(folder), "original", {"final"})):
                window.export_current()
            self._wait(lambda: not window.export_pending)
            with Image.open(Path(folder) / "original.png") as image:
                np.testing.assert_array_equal(np.asarray(image), pixels)
            window.close()

    def test_white_point_refreshes_a_later_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            window.add_filter("clean")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            paper = window.nodes[0].widget
            clean = window.nodes[1].widget
            old_token = window.nodes[1].input_token
            window.select_filter(0)
            paper.white_point.setValue(245)
            window.select_filter(1)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self._wait(lambda: window.nodes[1].input_token != old_token and
                       paper.corrected is not None and
                       np.array_equal(clean.source, paper.corrected))
            paper.white_point.setValue(240)
            self._wait(lambda: window.applied_signature == window._stack_signature() and
                       paper.corrected is not None and
                       clean.source is not None and
                       np.array_equal(clean.source, paper.corrected))
            window.close()

    def test_denoise_and_deblur_are_independent_filters(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("denoise")
            denoise = window.nodes[0].widget
            self.assertEqual(denoise.jpeg_method.currentText(), "OpenCV non-local means")
            window.add_filter("deblur")
            deblur = window.nodes[1].widget
            self.assertTrue(deblur.jpeg_box.isHidden())
            self.assertTrue(deblur.scale_box.isHidden())
            self._wait(lambda: window.applied_signature == window._stack_signature())
            denoised = window.nodes[0].output
            np.testing.assert_array_equal(denoised,
                np.asarray(denoise_image(Image.fromarray(pixels), denoise.settings())))
            restored = window._evaluate_to(1)[0]
            np.testing.assert_array_equal(restored,
                np.asarray(deblur_image(Image.fromarray(denoised), deblur.settings())))
            window.add_filter("upscale")
            upscale = window.nodes[2].widget
            self.assertTrue(upscale.jpeg_box.isHidden())
            self.assertTrue(upscale.advanced_box.isHidden())
            self.assertEqual(upscale.settings().jpeg_method, "Off")
            self.assertFalse(upscale.settings().deblur_scan)
            window.close()

    def test_comparison_divider_and_automatic_full_processing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "large.png"
            pixels = np.full((900, 900, 3), [225, 212, 190], np.uint8)
            pixels[300:600, 300:600] = [30, 30, 30]
            Image.fromarray(pixels).save(path)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("clean")
            window.add_filter("spot")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            canvas = window.comparison_view
            before = canvas.split
            divider_x = canvas.mapFromScene(QPointF(canvas.clip.cut, 0)).x()
            view = canvas.viewport()
            QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=QPoint(divider_x, 120))
            QTest.mouseMove(view, QPoint(divider_x + 40, 120))
            QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=QPoint(divider_x + 40, 120))
            self.assertNotEqual(canvas.split, before)
            self.assertFalse(any(node.pending for node in window.nodes))
            self.assertEqual(canvas.item.source.shape[:2], pixels.shape[:2])
            self.assertEqual(canvas.original.shape, pixels.shape)
            window.close()

    def test_processing_popup_stays_hidden_while_idle(self):
        window = DocumentCleanerStack()
        window.show()
        # QProgressDialog would show itself after its 4 s minimumDuration.
        deadline = time.monotonic() + 4.5
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertFalse(window.processing_dialog.isVisible())
        window.close()

    def test_processing_popup_disables_filter_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            process = DocumentCleanerStack._process_full

            def slow_process(*args):
                time.sleep(0.3)
                return process(*args)

            with patch.object(DocumentCleanerStack, "_process_full", side_effect=slow_process):
                window.add_filter("upscale")
                window.add_filter("crop")
                self._wait(lambda: window.processing_dialog.isVisible())
                self.assertFalse(window.filter_panel.isEnabled())
                self.assertEqual(window.processing_dialog.labelText(), "Step 1 of 2: Upscaling…")
                self.assertEqual(window.processing_dialog.maximum(), 2)
                self.assertEqual(window.processing_dialog.value(), 0)
                self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertFalse(window.processing_dialog.isVisible())
            self.assertTrue(window.filter_panel.isEnabled())
            window.close()

    def test_spot_cutoff_and_brush_update_full_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("spot")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            stage = window.nodes[0].widget
            stage.cutoff.setValue(0)
            self._wait(lambda: window.applied_signature == window._stack_signature() and
                       stage.applied_cutoff == 0)
            np.testing.assert_array_equal(stage.mask, saturation_assignment(pixels, 0))
            stage._stroke(0, "start", (75, 75), (75, 75))
            stage._stroke(0, "end", (75, 75), (75, 75))
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertEqual(window.final_result.shape, pixels.shape)
            stage.dirty = False
            window.close()

    def test_filters_are_cards_in_stack_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.resize(1400, 900)
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("denoise")
            window.add_filter("paper")
            window.add_filter("upscale")
            self.app.processEvents()
            cards = [node.card for node in window.nodes]
            self.assertTrue(all(card.isVisible() for card in cards))
            xs = [card.mapTo(window.strip, QPoint(0, 0)).x() for card in cards]
            self.assertEqual(xs, sorted(xs))
            self.assertIn("Correct paper", cards[1].title.text())
            QTest.mouseClick(cards[0].title, Qt.MouseButton.LeftButton)
            self.assertEqual(window.selected_index, 0)
            self.assertTrue(cards[0].property("selected"))
            self.assertFalse(cards[2].property("selected"))
            QTest.mouseClick(cards[0].right_button, Qt.MouseButton.LeftButton)
            self.assertEqual([node.kind for node in window.nodes], ["paper", "denoise", "upscale"])
            self.assertEqual(window.selected_index, 1)
            # Paper has a hint editor; denoise previews in the comparison.
            window.select_filter(0)
            self.assertIs(window.top_pages.currentWidget(), window.nodes[0].workspace)
            window.select_filter(1)
            self.assertIs(window.top_pages.currentWidget(), window.comparison_page)
            QTest.mouseClick(window.nodes[2].card.remove_button, Qt.MouseButton.LeftButton)
            self.assertEqual([node.kind for node in window.nodes], ["paper", "denoise"])
            window.close()

    def test_level_line_geometry(self):
        self.assertAlmostEqual(level_correction(0, 0, 100, 10), 5.7106, places=3)
        self.assertAlmostEqual(level_correction(0, 0, 10, 100), -5.7106, places=3)
        self.assertAlmostEqual(level_correction(100, 10, 0, 0), 5.7106, places=3)
        self.assertEqual(trimmed_crop(200, 100, 0), (0.0, 0.0, 1.0, 1.0))
        # A dark line sloping down to the right becomes level after correction.
        page = np.full((200, 300, 3), 255, np.uint8)
        import cv2
        cv2.line(page, (40, 80), (260, 120), (0, 0, 0), 3)
        angle = level_correction(40, 80, 260, 120)
        result = straighten_crop(page, angle, trim=False)
        rows = np.where(result.min(axis=(1, 2)) < 100)[0]
        self.assertLessEqual(rows.max() - rows.min(), 6)
        self.assertEqual(straighten_crop(page, 90).shape, (300, 200, 3))
        cropped = straighten_crop(page, 0, (0.25, 0.5, 0.75, 1.0))
        self.assertEqual(cropped.shape, (100, 150, 3))

    def test_canvas_rotation_matches_filter(self):
        from crop_stage import CropStage
        stage = CropStage()
        page = np.full((120, 200, 3), 255, np.uint8)
        page[20:30, 150:160] = [0, 0, 0]
        stage.set_source(page)
        stage.trim.setChecked(False)
        stage.angle.setValue(12)
        result = straighten_crop(page, *stage.settings())
        ys, xs = np.where(result.min(axis=2) < 100)
        mapped = stage.view.item.mapToScene(QPointF(155, 25)) - stage.view.bounds.topLeft()
        self.assertAlmostEqual(mapped.x(), xs.mean(), delta=1.5)
        self.assertAlmostEqual(mapped.y(), ys.mean(), delta=1.5)

    def test_crop_filter_draws_line_and_box(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.resize(1400, 900)
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("crop")
            node = window.nodes[0]
            stage = node.widget
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertIs(window.top_pages.currentWidget(), node.workspace)
            np.testing.assert_array_equal(window.final_result, pixels)
            view = stage.view
            view.fit_image()
            self.app.processEvents()
            start = view.mapFromScene(QPointF(10, 40))
            end = view.mapFromScene(QPointF(90, 48))
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(view.viewport(), end)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
            self.assertAlmostEqual(stage.angle.value(), level_correction(10, 40, 90, 48), delta=0.5)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertLess(window.final_result.shape[1], pixels.shape[1])
            self.assertEqual(window.comparison_view.original.shape, window.final_result.shape)
            stage.crop_tool.click()
            bounds = view.bounds
            a = view.mapFromScene(bounds.topLeft() + QPointF(bounds.width() * 0.25, bounds.height() * 0.25))
            b = view.mapFromScene(bounds.topLeft() + QPointF(bounds.width() * 0.75, bounds.height() * 0.75))
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=a)
            QTest.mouseMove(view.viewport(), b)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=b)
            self.assertIsNotNone(stage.crop)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            expected = straighten_crop(pixels, *stage.settings())
            np.testing.assert_array_equal(window.final_result, expected)
            window.close()

    def test_compare_any_two_points_and_selected_filter_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("denoise")
            window.add_filter("upscale")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            canvas = window.comparison_view
            denoised, final = window.nodes[0].output, window.final_result
            # Default: original against the final result.
            np.testing.assert_array_equal(canvas.original, pixels)
            self.assertIs(canvas.item.source, final)
            self.assertIn("(final)", window.after_combo.currentText())
            # Choose the denoise result as After.
            window.after_combo.setCurrentIndex(1)
            window.after_combo.activated.emit(1)
            self.assertIs(canvas.item.source, denoised)
            # Selected filter only follows the selection: input against output.
            window.isolate_button.setChecked(True)
            window.select_filter(1)
            self.assertIs(canvas.original, denoised)
            self.assertIs(canvas.item.source, final)
            self.assertFalse(window.before_combo.isEnabled())
            window.select_filter(0)
            np.testing.assert_array_equal(canvas.original, pixels)
            self.assertIs(canvas.item.source, denoised)
            # A filter added at the end becomes the final result again.
            window.isolate_button.setChecked(False)
            window.after_combo.setCurrentIndex(2)
            window.after_combo.activated.emit(2)
            window.select_filter(1)
            window.add_filter("deblur")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertIs(canvas.item.source, window.final_result)
            window.close()

    def test_paper_clipping_previews_in_the_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            window.add_filter("clean")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertEqual(window.comparison_view.item.mode, "source")
            window.isolate_button.setChecked(True)
            window.select_filter(0)
            self.assertIs(window.top_pages.currentWidget(), window.nodes[0].workspace)
            window.compare_button.click()
            self.assertIs(window.top_pages.currentWidget(), window.comparison_page)
            item = window.comparison_view.item
            self.assertEqual(item.mode, "white_clip")
            paper = window.nodes[0].widget
            paper.white_point.setValue(230)
            self.assertEqual(window.comparison_view.item.white_point, 230)
            paper.show_clipped.setChecked(False)
            self.assertFalse(window.comparison_view.item.highlight_clip)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertEqual(window.comparison_view.item.white_point, 230)
            window.close()

    def _faint_page(self, folder):
        """Cream paper with a bold stroke and a faint stroke the automatic pass drops."""
        path = Path(folder) / "faint.png"
        rng = np.random.default_rng(3)
        pixels = np.clip(np.full((160, 240, 3), [228, 216, 192], np.float32) +
                         rng.normal(0, 3, (160, 240, 1)), 0, 255).astype(np.uint8)
        pixels[40:46, 30:210] = [40, 38, 35]
        pixels[100:102, 30:210] = [214, 203, 180]
        Image.fromarray(pixels).save(path)
        return path

    def test_paper_without_automatic_ink_selection(self):
        from document_core import white_point_clip
        with tempfile.TemporaryDirectory() as folder:
            path = self._faint_page(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            stage = window.nodes[0].widget
            self.assertFalse(hasattr(stage, "faint"))
            stage.auto_ink.setChecked(False)
            stage.white_point.setValue(240)
            self._wait(lambda: window.applied_signature == window._stack_signature() and
                       stage.corrected is not None)
            np.testing.assert_array_equal(window.final_result,
                                          white_point_clip(stage.flat, 240))
            self.assertFalse(stage.keep_tool.isEnabled())
            window.close()

    def test_keep_ink_and_paper_hints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._faint_page(folder)
            window = DocumentCleanerStack()
            window.resize(1400, 900)
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            stage = window.nodes[0].widget
            faint = (slice(100, 102), slice(50, 190))
            self.assertTrue((window.final_result[faint] == 255).all(),
                            "the automatic pass should drop the faint stroke")
            self.assertTrue((window.final_result[40:46, 50:190] < 128).all())
            view = stage.hint_view
            view.fit_image()
            self.app.processEvents()
            a, b = view.mapFromScene(QPointF(40, 101)), view.mapFromScene(QPointF(200, 101))
            stage.brush.setValue(16)
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=a)
            QTest.mouseMove(view.viewport(), b)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=b)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertTrue((window.final_result[faint] < 255).all())
            self.assertTrue((window.final_result[92:96, 50:190] == 255).all(),
                            "paper under the brush stays white")
            # Paper hint over the bold stroke removes it; undo restores it.
            stage.paper_tool.click()
            a, b = view.mapFromScene(QPointF(60, 43)), view.mapFromScene(QPointF(80, 43))
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=a)
            QTest.mouseMove(view.viewport(), b)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=b)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertTrue((window.final_result[41:45, 64:76] == 255).all())
            window.undo()
            self._wait(lambda: window.applied_signature == window._stack_signature())
            self.assertTrue((window.final_result[41:45, 64:76] < 128).all())
            self.assertTrue((window.final_result[faint] < 255).all())
            window.close()

    def test_removed_pixels_are_red_only_with_highlight(self):
        from qt_canvas import REMOVED_COLOR, ink_hint_pixels
        flat = np.full((30, 30, 3), 250, np.uint8)
        flat[3:7, 3:7] = 200                   # removed mark (stain, faint print)
        flat[20, 3] = 200                      # lone speck
        flat[12:14, 12:14] = 238               # paper mottling, too faint to mark
        flat[20:26, 20:24] = 60                # kept stroke ...
        flat[20:26, 24] = 190                  # ... and its trimmed edge
        result = np.full_like(flat, 255)
        result[20:26, 20:24] = 60
        shown = ink_hint_pixels(flat, result, None, highlight=True)
        self.assertTrue((shown[3:7, 3:7] == REMOVED_COLOR).all())
        for pixel in (shown[20, 3], shown[12, 12], shown[22, 24]):
            self.assertEqual(tuple(pixel), (255, 255, 255))
        hidden = ink_hint_pixels(flat, result, None, highlight=False)
        np.testing.assert_array_equal(hidden, result)

    def test_highlight_checkbox_controls_removed_overlay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._faint_page(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            stage = window.nodes[0].widget
            item = stage.hint_view.item
            self.assertEqual(item.mode, "ink_hints")
            self.assertTrue(item.highlight_clip)
            stage.show_clipped.setChecked(False)
            self.assertFalse(stage.hint_view.item.highlight_clip)
            stage.show_clipped.setChecked(True)
            self.assertTrue(stage.hint_view.item.highlight_clip)
            window.close()

    def test_median_filter_matches_definition(self):
        from document_filters import median_filter
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, (17, 23, 3), dtype=np.uint8)
        for radius in (1, 2):
            padded = np.pad(rgb, ((radius,) * 2, (radius,) * 2, (0, 0)), mode="edge")
            expected = np.empty_like(rgb)
            for y in range(rgb.shape[0]):
                for x in range(rgb.shape[1]):
                    window = padded[y:y + 2 * radius + 1, x:x + 2 * radius + 1]
                    expected[y, x] = np.median(window.reshape(-1, 3), axis=0)
            np.testing.assert_array_equal(median_filter(rgb, radius), expected)
        # Specks smaller than the radius vanish; a straight edge stays sharp.
        page = np.full((40, 40, 3), 255, np.uint8)
        page[:, 20:] = 0
        page[10, 5] = 0
        cleaned = median_filter(page, 1)
        self.assertEqual(tuple(cleaned[10, 5]), (255, 255, 255))
        np.testing.assert_array_equal(cleaned[:, 18:22], page[:, 18:22])
        self.assertEqual(median_filter(page, 200).shape, page.shape)

    def test_median_filter_in_the_stack(self):
        from document_filters import median_filter
        with tempfile.TemporaryDirectory() as folder:
            path, pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("median")
            node = window.nodes[0]
            self.assertIsNone(node.workspace)
            self.assertIn("Median", node.card.title.text())
            self._wait(lambda: window.applied_signature == window._stack_signature())
            np.testing.assert_array_equal(window.final_result, median_filter(pixels, 1))
            node.widget.radius.setValue(3)
            self.assertEqual(node.widget.slider.value(), 3)
            self._wait(lambda: window.applied_signature == window._stack_signature())
            np.testing.assert_array_equal(window.final_result, median_filter(pixels, 3))
            node.widget.radius.setValue(250)
            self.assertEqual(node.widget.slider.value(), node.widget.slider.maximum())
            window.close()

    def test_brush_shortcuts(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("paper")
            window.add_filter("spot")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            shortcuts = {action.shortcut().toString(): action
                         for action in window.findChildren(QAction) if not action.shortcut().isEmpty()}
            spot = window.nodes[1].widget
            size = spot.brush.value()
            shortcuts["]"].trigger()
            self.assertEqual(spot.brush.value(), size + 5)
            shortcuts["["].trigger()
            self.assertEqual(spot.brush.value(), size)
            shortcuts["X"].trigger()
            self.assertTrue(spot.invert.isChecked())
            window.select_filter(0)
            paper = window.nodes[0].widget
            shortcuts["]"].trigger()
            self.assertEqual(paper.brush.value(), 29)
            self.assertTrue(paper.keep_tool.isChecked())
            shortcuts["X"].trigger()
            self.assertTrue(paper.paper_tool.isChecked())
            shortcuts["X"].trigger()
            self.assertTrue(paper.keep_tool.isChecked())
            spot.dirty = False
            window.close()

    def test_separate_color_traces_and_exports_svg(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("spot")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            stage = window.nodes[0].widget
            stage.trace_checks["spot_color_svg"].setChecked(True)
            stage.trace_preview.setChecked(True)
            self._wait(lambda: len(stage.trace_items) == 1)
            self.assertIs(stage.trace_items[0].scene(), stage.views[1].scene())
            self.assertIn("Spot color: 1 shapes", stage.trace_status.text())
            stage.trace_checks["black_white_svg"].setChecked(True)
            self._wait(lambda: len(stage.trace_items) == 2)
            stage.trace_accuracy.setValue(0.5)
            chosen = {}

            def capture(dialog):
                chosen.update({kind: check.isChecked() for kind, check in dialog.checks.items()})
                return QDialog.DialogCode.Accepted
            with patch.object(ExportDialog, "exec", capture), \
                 patch.object(ExportDialog, "selection", return_value=(
                     Path(folder), "page", {"final", "black_white_svg", "spot_color_svg"})):
                window.export_current()
                self._wait(lambda: not window.export_pending)
            self.assertTrue(chosen["black_white_svg"] and chosen["spot_color_svg"])
            for name, fill in (("page-black-white.svg", "#000000"), ("page-spot-color.svg", None)):
                root = ET.parse(Path(folder) / name).getroot()
                self.assertEqual(root.get("width"), "96")
                group = root.find("{http://www.w3.org/2000/svg}g")
                if fill:
                    self.assertEqual(group.get("fill"), fill)
                self.assertEqual(len(group.findall("{http://www.w3.org/2000/svg}path")), 1)
            self.assertTrue((Path(folder) / "page.png").is_file())
            window.close()

    def test_print_pdf_export_uses_scan_dpi(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _pixels = self._source(folder)
            Image.open(path).save(path, dpi=(200, 200))
            window = DocumentCleanerStack()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.add_filter("upscale")
            window.add_filter("spot")
            self._wait(lambda: window.applied_signature == window._stack_signature())
            seen = {}

            def accept(dialog):
                seen["dpi"] = dialog.pdf_dpi.value()
                seen["styles"] = {key: combo.currentData() for key, combo in dialog.pdf_styles.items()}
                return QDialog.DialogCode.Accepted
            with patch.object(ExportDialog, "exec", accept), \
                 patch.object(ExportDialog, "selection", return_value=(Path(folder), "print", {"pdf"})):
                window.export_current()
                self._wait(lambda: not window.export_pending)
            self.assertEqual(seen["dpi"], 400)          # 200 DPI scan, upscaled 2×
            self.assertEqual(seen["styles"], {"black_white": "vector", "spot_color": "raster"})
            data = (Path(folder) / "print.pdf").read_bytes()
            self.assertIn(b"/MediaBox [0 0 34.5600 34.5600]", data)   # 192 px at 400 DPI
            self.assertIn(b"/Name (Black and white)", data)
            window.close()


if __name__ == "__main__":
    unittest.main()

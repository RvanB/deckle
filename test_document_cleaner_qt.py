"""Offscreen UI checks for the Qt canvas and four-stage handoff."""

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
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from document_cleaner_qt import BrushStage, DocumentCleanerQt, ExportDialog, PaperStage
from document_core import paper_correct, white_point_clip
from qt_canvas import ImageCanvas


class QtEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_zoom_reuses_cached_tiles(self):
        view = ImageCanvas()
        view.resize(400, 400)
        view.set_image(np.full((128, 128, 3), 220, np.uint8))
        view.show()
        self.app.processEvents()
        self.assertIn((0, 0), view.item.cache)
        cached = view.item.cache[(0, 0)]
        view.zoom(1.25)
        self.app.processEvents()
        self.assertIs(view.item.cache[(0, 0)], cached)
        view.close()

    def test_zoom_stays_under_pointer_and_preview_replacement_keeps_view(self):
        view = ImageCanvas()
        view.resize(400, 400)
        view.show()
        view.set_image(np.full((1000, 1000, 3), 180, np.uint8))
        self.app.processEvents()
        view.zoom(2)
        view.centerOn(650, 600)
        self.app.processEvents()
        anchor = QPoint(275, 140)
        before = view.mapToScene(anchor)
        view.zoom(1.25, anchor)
        self.app.processEvents()
        after = view.mapToScene(anchor)
        self.assertLess(abs(after.x() - before.x()), 3)
        self.assertLess(abs(after.y() - before.y()), 3)
        wheel_anchor = QPoint(115, 260)
        wheel_before = view.mapToScene(wheel_anchor)
        wheel = QWheelEvent(QPointF(wheel_anchor),
                            QPointF(view.viewport().mapToGlobal(wheel_anchor)),
                            QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.ScrollUpdate, False)
        view.wheelEvent(wheel)
        self.app.processEvents()
        wheel_after = view.mapToScene(wheel_anchor)
        self.assertLess(abs(wheel_after.x() - wheel_before.x()), 3)
        self.assertLess(abs(wheel_after.y() - wheel_before.y()), 3)
        center = view.mapToScene(view.viewport().rect().center())
        scale = view.transform().m11()
        view.set_image(np.full((1000, 1000, 3), 200, np.uint8))
        self.app.processEvents()
        same_center = view.mapToScene(view.viewport().rect().center())
        self.assertLess(abs(same_center.x() - center.x()), 3)
        self.assertLess(abs(same_center.y() - center.y()), 3)
        self.assertAlmostEqual(view.transform().m11(), scale, places=5)
        view.set_image(np.full((2000, 2000, 3), 200, np.uint8))
        self.app.processEvents()
        doubled_center = view.mapToScene(view.viewport().rect().center())
        self.assertLess(abs(doubled_center.x() / 2 - center.x()), 3)
        self.assertLess(abs(doubled_center.y() / 2 - center.y()), 3)
        self.assertAlmostEqual(view.transform().m11(), scale / 2, places=5)
        view.close()

    def test_brush_removes_restores_and_undoes(self):
        stage = BrushStage("clean")
        source = np.full((32, 32, 3), 80, np.uint8)
        stage.set_source(source)
        stage._stroke(0, "start", (8, 8), (8, 8))
        stage._stroke(0, "end", (8, 8), (12, 8))
        np.testing.assert_array_equal(stage.result_rgb()[8, 8], [255, 255, 255])
        stage.undo()
        np.testing.assert_array_equal(stage.result_rgb(), source)
        stage.invert.setChecked(True)
        stage.mask[8, 8] = 0
        stage._stroke(0, "start", (8, 8), (8, 8))
        stage._stroke(0, "end", (8, 8), (8, 8))
        np.testing.assert_array_equal(stage.result_rgb()[8, 8], source[8, 8])
        stage.close()

    def test_paper_texture_is_removed_before_mask_editing(self):
        source = np.full((128, 128, 3), [220, 205, 180], np.uint8)
        source[30:70, 30:70] = [20, 20, 20]
        source[80:110, 80:110] = [180, 30, 25]
        cleaned = paper_correct(source)
        np.testing.assert_array_equal(cleaned[5, 5], [255, 255, 255])
        self.assertLess(int(cleaned[45, 45].max()), 80)
        self.assertGreater(int(cleaned[90, 90, 0]), int(cleaned[90, 90, 1]))

    def test_white_point_preview_excludes_existing_white(self):
        base = np.array([[[255, 255, 255], [248, 249, 250], [240, 150, 150]]],
                        dtype=np.uint8)
        stage = PaperStage()
        stage.set_source(base)
        stage.set_corrected(base)
        stage.white_point.setValue(245)
        stage.white_timer.stop()
        stage._apply_white_point()
        np.testing.assert_array_equal(stage.corrected[0, 0], [255, 255, 255])
        np.testing.assert_array_equal(stage.corrected[0, 1], [255, 255, 255])
        np.testing.assert_array_equal(stage.corrected[0, 2], [240, 150, 150])
        pixmap = stage.after.item._make_tile(0, 0).toImage()
        self.assertEqual(pixmap.pixelColor(0, 0).getRgb()[:3], (255, 255, 255))
        self.assertEqual(pixmap.pixelColor(1, 0).getRgb()[:3], (255, 0, 200))
        self.assertEqual(pixmap.pixelColor(2, 0).getRgb()[:3], (240, 150, 150))
        stage.show_clipped.setChecked(False)
        pixmap = stage.after.item._make_tile(0, 0).toImage()
        self.assertEqual(pixmap.pixelColor(1, 0).getRgb()[:3], (255, 255, 255))
        np.testing.assert_array_equal(white_point_clip(base, 245), stage.corrected)
        stage.close()

    def test_four_stages_receive_processing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            source = np.full((128, 128, 3), [220, 205, 180], np.uint8)
            source[30:70, 30:70] = [20, 20, 20]
            Image.fromarray(source).save(path)
            window = DocumentCleanerQt()
            window.show()
            self.app.processEvents()
            self.assertEqual(window.tabs.count(), 4)
            self.assertTrue(window.open_path(path))
            self.assertIsNone(window.upscaled_image)
            window.tabs.setCurrentIndex(1)
            self.assertEqual(window.tabs.currentIndex(), 0)
            window.upscale.apply_button.click()
            deadline = time.monotonic() + 8
            while window.paper.corrected is None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertIsNotNone(window.paper.corrected)
            self.assertEqual(window.paper.source.shape[:2], (256, 256))
            np.testing.assert_array_equal(window.paper.corrected[5, 5], [255, 255, 255])
            upscaled_key = window.upscaled_key
            flat_cache = window.paper_flat
            window.paper.after.zoom(1.25)
            paper_zoom = window.paper.after.transform().m11()
            window.paper.auto_ink.setChecked(False)
            window._paper_settings_changed()
            deadline = time.monotonic() + 8
            while window.paper.corrected is None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertIsNotNone(window.paper.corrected)
            self.assertEqual(window.upscaled_key, upscaled_key)
            self.assertIs(window.paper_key[1], False)
            self.assertIs(window.paper_flat, flat_cache)
            self.assertAlmostEqual(window.paper.after.transform().m11(), paper_zoom, places=5)
            window.paper_pending = True
            self.assertFalse(window._prepare_clean())
            window.paper_pending = False
            window.paper.white_point.setValue(245)
            window.paper.white_timer.stop()
            window.paper._apply_white_point()
            window.tabs.setCurrentIndex(2)
            self.app.processEvents()
            self.assertIsNotNone(window.clean.source)
            np.testing.assert_array_equal(window.clean.source, window.paper.corrected)
            window.clean.views[0].zoom(1.25)
            clean_zoom = window.clean.views[0].transform().m11()
            window.tabs.setCurrentIndex(1)
            window.tabs.setCurrentIndex(2)
            self.app.processEvents()
            self.assertAlmostEqual(window.clean.views[0].transform().m11(), clean_zoom, places=5)
            window.tabs.setCurrentIndex(3)
            self.app.processEvents()
            self.assertIsNotNone(window.spot.source)
            with patch.object(ExportDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                 patch.object(ExportDialog, "selection", return_value=(Path(folder), "scan-finished", {"final", "black_white", "spot_color"})):
                window.export_finished()
            deadline = time.monotonic() + 8
            while window.export_pending and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertFalse(window.export_pending)
            self.assertTrue((Path(folder) / "scan-finished.png").is_file())
            self.assertTrue((Path(folder) / "scan-finished-black-white.png").is_file())
            self.assertTrue((Path(folder) / "scan-finished-spot-color.png").is_file())
            window.close()

    def test_export_requires_apply_then_finishes_after_processing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            Image.fromarray(np.full((96, 96, 3), 230, np.uint8)).save(path)
            window = DocumentCleanerQt()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.export_finished()
            self.assertFalse(window.full_pending)
            window.upscale.apply_button.click()
            with patch.object(ExportDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                 patch.object(ExportDialog, "selection", return_value=(Path(folder), "done", {"final"})):
                window.export_finished()
                deadline = time.monotonic() + 8
                while (window.export_requested or window.full_pending or window.paper_pending
                       or window.export_pending or not (Path(folder) / "done.png").exists()) \
                        and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.01)
            self.assertTrue((Path(folder) / "done.png").is_file())
            self.assertFalse(window.export_pending)
            window.close()

    def test_apply_starts_processing_then_opens_paper_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            source = np.full((96, 96, 3), 225, np.uint8)
            source[30:60, 30:60] = [20, 20, 20]
            Image.fromarray(source).save(path)
            window = DocumentCleanerQt()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            window.tabs.setCurrentIndex(3)
            self.assertEqual(window.tabs.currentIndex(), 0)
            self.assertFalse(window.full_pending)
            window.upscale.apply_button.click()
            deadline = time.monotonic() + 8
            while window.tabs.currentIndex() != 1 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertEqual(window.tabs.currentIndex(), 1)
            self.assertIsNotNone(window.paper.source)
            window.close()

    def test_preview_keeps_full_page_and_drag_repositions_crop(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            source = np.full((900, 900, 3), 225, np.uint8)
            source[300:600, 300:600] = [20, 20, 20]
            Image.fromarray(source).save(path)
            window = DocumentCleanerQt()
            window.show()
            self.app.processEvents()
            self.assertTrue(window.open_path(path))
            self.app.processEvents()
            self.assertEqual(window.upscale.source_view.item.source.shape[:2], (900, 900))
            self.assertTrue(window.upscale.preview_window.isVisible())
            self.assertIsNone(window.paper.corrected)
            window.upscale.preview_timer.stop()
            initial = window.upscale.crop_box
            preview = window.upscale.result_view.viewport()
            start = QPoint(240, 240)
            end = QPoint(280, 260)
            QTest.mousePress(preview, Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(preview, end)
            self.assertNotEqual(window.upscale.crop_box, initial)
            self.assertFalse(window.upscale.preview_timer.isActive())
            QTest.mouseRelease(preview, Qt.MouseButton.LeftButton, pos=end)
            self.assertTrue(window.upscale.preview_timer.isActive())
            deadline = time.monotonic() + 8
            while window.upscale.last_preview is None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertIsNotNone(window.upscale.last_preview)
            self.assertEqual(window.upscale.result_view.item.source.shape[:2], (1536, 1536))
            window.upscale.preview_window.show_original.setChecked(True)
            self.assertEqual(window.upscale.result_view.item.source.shape[:2], (768, 768))
            window.upscale.preview_window.show_original.setChecked(False)
            self.assertEqual(window.upscale.result_view.item.source.shape[:2], (1536, 1536))
            window.close()


if __name__ == "__main__":
    unittest.main()

"""Image canvases and the paper and brush filter cards."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from deckle.ui.cards.brush import BrushStage
from deckle.ui.cards.paper import PaperStage
from deckle.imaging.core import paper_correct, white_point_clip
from deckle.ui.canvas import ImageCanvas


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



if __name__ == "__main__":
    unittest.main()

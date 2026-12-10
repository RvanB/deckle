"""Cached image tiles for responsive zooming and mask painting in Qt."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem,
                               QGraphicsScene, QGraphicsView, QLabel, QVBoxLayout, QWidget)

from deckle.imaging.core import newly_clipped_mask


TILE = 512
# Removed marks worth highlighting: darker than paper mottling (8-bit
# levels), at least this many pixels, and not the trimmed edge of kept ink.
REMOVED_MIN_DARKNESS = 25
REMOVED_MIN_AREA = 8


class TiledImageItem(QGraphicsItem):
    def __init__(self, source: np.ndarray, mode: str = "source",
                 mask: np.ndarray | None = None, cache_limit: int = 256):
        super().__init__()
        self.source = source
        self.mode = mode
        self.mask = mask
        self.cache_limit = cache_limit
        self.cache: OrderedDict[tuple[int, int], QPixmap] = OrderedDict()
        self.gray: np.ndarray | None = None
        self.white_point = 255
        self.highlight_clip = True
        # For "ink_hints": the result shown over the source (the flattened page).
        self.result: np.ndarray | None = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption)

    def boundingRect(self) -> QRectF:
        h, w = self.source.shape[:2]
        return QRectF(0, 0, w, h)

    def _make_tile(self, tx: int, ty: int) -> QPixmap:
        y0, x0 = ty * TILE, tx * TILE
        h, w = self.source.shape[:2]
        y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
        source = self.source[y0:y1, x0:x1]
        if self.mode == "ink_hints":
            pixels = ink_hint_pixels(source, None if self.result is None else
                                     self.result[y0:y1, x0:x1],
                                     None if self.mask is None else self.mask[y0:y1, x0:x1],
                                     self.highlight_clip)
        elif self.mode == "white_clip":
            pixels = np.ascontiguousarray(source).copy()
            newly = newly_clipped_mask(pixels, self.white_point)
            pixels[newly] = (255, 0, 200) if self.highlight_clip else (255, 255, 255)
        elif self.mask is None or self.mode == "source":
            pixels = np.ascontiguousarray(source)
        else:
            selected = self.mask[y0:y1, x0:x1] != 0
            pixels = np.full(source.shape, 255, np.uint8)
            if self.mode == "clean":
                pixels[selected] = source[selected]
            elif self.mode == "spot":
                pixels[selected] = source[selected]
            elif self.mode == "bw":
                if self.gray is None:
                    self.gray = cv2.cvtColor(self.source, cv2.COLOR_RGB2GRAY)
                gray = self.gray[y0:y1, x0:x1]
                pixels[~selected] = gray[~selected, None]
            else:
                raise ValueError(f"Unknown tile mode: {self.mode}")
        height, width = pixels.shape[:2]
        qimage = QImage(pixels.data, width, height, pixels.strides[0],
                        QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimage)

    def set_white_clip(self, threshold: int, highlight: bool) -> None:
        if self.white_point == threshold and self.highlight_clip == highlight:
            return
        self.white_point = threshold
        self.highlight_clip = highlight
        self.cache.clear()
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:
        visible = option.exposedRect.intersected(self.boundingRect())
        if visible.isEmpty():
            return
        h, w = self.source.shape[:2]
        left = max(0, math.floor(visible.left() / TILE))
        top = max(0, math.floor(visible.top() / TILE))
        right = min(math.ceil(w / TILE), math.floor(visible.right() / TILE) + 1)
        bottom = min(math.ceil(h / TILE), math.floor(visible.bottom() / TILE) + 1)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        for ty in range(top, bottom):
            for tx in range(left, right):
                key = (tx, ty)
                pixmap = self.cache.get(key)
                if pixmap is None:
                    pixmap = self._make_tile(tx, ty)
                    self.cache[key] = pixmap
                    while len(self.cache) > self.cache_limit:
                        self.cache.popitem(last=False)
                else:
                    self.cache.move_to_end(key)
                painter.drawPixmap(QPointF(tx * TILE, ty * TILE), pixmap)

    def invalidate(self, left: int, top: int, right: int, bottom: int) -> None:
        for ty in range(max(0, top // TILE), max(0, (bottom - 1) // TILE) + 1):
            for tx in range(max(0, left // TILE), max(0, (right - 1) // TILE) + 1):
                self.cache.pop((tx, ty), None)
        self.update(QRectF(left, top, right - left, bottom - top))


REMOVED_COLOR = (255, 0, 0)
KEEP_HINT_COLOR = (40, 190, 90)
PAPER_HINT_COLOR = (40, 110, 235)


def ink_hint_pixels(flat: np.ndarray, result: np.ndarray | None,
                    hints: np.ndarray | None, highlight: bool = True) -> np.ndarray:
    """Show the result, optionally removed marks in red, and painted hints tinted.

    Removed marks are pixels white in the result but clearly darker in the
    flattened page.  Paper mottling, lone specks, and the 2 px fringe that ink
    selection trims from kept strokes are not marked: the highlight is for
    finding print and stains to paint hints on.
    """
    if result is None:
        pixels = np.ascontiguousarray(flat).copy()
    else:
        pixels = np.ascontiguousarray(result).copy()
        if highlight:
            pixels[removed_marks(flat, result)] = REMOVED_COLOR
    if hints is not None:
        for value, color in ((255, KEEP_HINT_COLOR), (128, PAPER_HINT_COLOR)):
            painted = hints == value
            if painted.any():
                pixels[painted] = np.uint8(0.62 * pixels[painted] + 0.38 * np.float32(color))
    return pixels


def removed_marks(flat: np.ndarray, result: np.ndarray) -> np.ndarray:
    lightest = result.min(axis=2)
    darkness = 255 - flat.min(axis=2).astype(np.int16)
    candidates = (lightest == 255) & (darkness > REMOVED_MIN_DARKNESS)
    if not candidates.any():
        return candidates
    fringe = cv2.dilate(np.uint8(lightest < 255), np.ones((5, 5), np.uint8)) != 0
    candidates &= ~fringe
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(candidates), 8)
    large = stats[:, cv2.CC_STAT_AREA] >= REMOVED_MIN_AREA
    large[0] = False
    return large[labels]


class ImageCanvas(QGraphicsView):
    viewChanged = Signal()
    zoomChanged = Signal(float)
    clicked = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#2c3036"))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform)
        self.item: TiledImageItem | None = None
        self.brush_size = 24
        self.inverted = False
        self.stroke: Callable[[str, tuple[int, int], tuple[int, int]], None] | None = None
        self.dragging = False
        self.panning = False
        self.space_down = False
        self.last_point = (0, 0)
        self.pan_last = QPoint()
        self.cursor_item: QGraphicsEllipseItem | None = None
        self.setMouseTracking(True)

    def set_image(self, source: np.ndarray | None, mode: str = "source",
                  mask: np.ndarray | None = None, *, preserve_view: bool = True) -> None:
        previous = self.item.source.shape[:2] if self.item is not None else None
        center = self.mapToScene(self.viewport().rect().center()) if previous else None
        old_scale = self.transform().m11()
        self.scene().clear()
        self.item = None
        self.cursor_item = None
        if source is None:
            self.resetTransform()
            self.setSceneRect(QRectF())
            return
        self.item = TiledImageItem(source, mode, mask)
        self.scene().addItem(self.item)
        self.setSceneRect(self.item.boundingRect())
        if self.stroke is not None:
            cursor = QGraphicsEllipseItem()
            pen = QPen(QColor("#16b4f6"), 1.5)
            pen.setCosmetic(True)
            cursor.setPen(pen)
            cursor.setBrush(Qt.BrushStyle.NoBrush)
            cursor.setZValue(2)
            cursor.hide()
            self.scene().addItem(cursor)
            self.cursor_item = cursor
        if preserve_view and previous is not None and center is not None:
            old_h, old_w = previous
            new_h, new_w = source.shape[:2]
            ratio_x, ratio_y = new_w / old_w, new_h / old_h
            # A factor change changes output pixels, not the source location.
            scale_ratio = (ratio_x + ratio_y) / 2
            self.setTransform(QTransform().scale(old_scale / scale_ratio,
                                                 old_scale / scale_ratio))
            self.centerOn(center.x() * ratio_x, center.y() * ratio_y)
            self.zoomChanged.emit(self.transform().m11())
            self.viewChanged.emit()
        else:
            self.resetTransform()
            self.fit_image()

    def fit_image(self) -> None:
        if self.item is None or self.viewport().width() < 20:
            return
        self.fitInView(self.item.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11())
        self.viewChanged.emit()

    def zoom(self, factor: float, anchor: QPoint | None = None) -> None:
        if self.item is None:
            return
        current = self.transform().m11()
        target = current * factor
        if not 0.025 <= target <= 16:
            return
        anchor = anchor if anchor is not None else self.viewport().rect().center()
        scene_anchor = self.mapToScene(anchor)
        self.scale(factor, factor)
        moved = self.mapFromScene(scene_anchor) - anchor
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + moved.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + moved.y())
        self.zoomChanged.emit(target)
        self.viewChanged.emit()

    def invalidate(self, rect: tuple[int, int, int, int]) -> None:
        if self.item is not None:
            self.item.invalidate(*rect)

    def sync_from(self, other: "ImageCanvas") -> None:
        if self.item is None or other.item is None:
            return
        self.blockSignals(True)
        self.setTransform(other.transform())
        self.centerOn(other.mapToScene(other.viewport().rect().center()))
        self.blockSignals(False)

    def _image_point(self, pos: QPoint) -> tuple[int, int]:
        mapped = self.mapToScene(pos)
        return round(mapped.x()), round(mapped.y())

    def _move_cursor(self, pos: QPoint) -> None:
        if self.cursor_item is None or self.item is None:
            return
        x, y = self.mapToScene(pos).x(), self.mapToScene(pos).y()
        r = self.brush_size / 2
        self.cursor_item.setRect(x-r, y-r, 2*r, 2*r)
        pen = self.cursor_item.pen()
        pen.setStyle(Qt.PenStyle.DashLine if self.inverted else Qt.PenStyle.SolidLine)
        self.cursor_item.setPen(pen)
        self.cursor_item.show()

    def wheelEvent(self, event) -> None:
        if self.item is None:
            return
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2,
                  event.position().toPoint())
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self.item is None:
            return super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.MiddleButton or self.space_down:
            self.panning = True
            self.pan_last = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.stroke is not None:
            self.dragging = True
            point = self._image_point(event.position().toPoint())
            self.last_point = point
            self.stroke("start", point, point)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            x, y = self._image_point(event.position().toPoint())
            self.clicked.emit(x, y)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()
        if self.panning:
            delta = pos - self.pan_last
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self.pan_last = pos
            self.viewChanged.emit()
        elif self.dragging and self.stroke is not None:
            point = self._image_point(pos)
            self.stroke("move", self.last_point, point)
            self.last_point = point
        self._move_cursor(pos)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self.dragging and self.stroke is not None:
            point = self._image_point(event.position().toPoint())
            self.stroke("end", self.last_point, point)
            self.dragging = False
        if self.panning:
            self.panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.space_down
                           else Qt.CursorShape.ArrowCursor)
        event.accept()

    def leaveEvent(self, event) -> None:
        if self.cursor_item is not None:
            self.cursor_item.hide()
        super().leaveEvent(event)


class _ComparisonClip(QGraphicsItem):
    """Clip the processed tiles at a movable image-space divider."""

    def __init__(self, width: int, height: int):
        super().__init__()
        self.width = width
        self.height = height
        self.cut = width / 2
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, self.width, self.height)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(QRectF(0, 0, self.cut, self.height))
        return path

    def paint(self, painter: QPainter, option, widget=None) -> None:
        pass

    def set_cut(self, cut: float) -> None:
        self.cut = max(0, min(self.width, cut))
        self.update()


class ComparisonCanvas(ImageCanvas):
    """One zoomable view with processed tiles revealed over the original."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original: np.ndarray | None = None
        self.clip: _ComparisonClip | None = None
        self.divider: QGraphicsLineItem | None = None
        self.divider_dragging = False
        self.split = 0.5

    def set_comparison(self, original: np.ndarray | None,
                       result: np.ndarray | None, mode: str = "source") -> None:
        """Show result over original; mode "white_clip" highlights clipping."""
        self.original = original
        self.clip = None
        self.divider = None
        if original is None:
            self.set_image(None)
            return
        display = result if result is not None else original
        self.set_image(display, mode)
        height, width = display.shape[:2]
        original_height, original_width = original.shape[:2]
        original_item = TiledImageItem(original)
        original_item.setTransform(QTransform().scale(
            width / original_width, height / original_height))
        original_item.setZValue(-1)
        self.scene().addItem(original_item)
        self.clip = _ComparisonClip(width, height)
        self.scene().addItem(self.clip)
        self.item.setParentItem(self.clip)
        self.clip.set_cut(width * self.split)
        self.divider = QGraphicsLineItem()
        pen = QPen(QColor("#ffb64c"), 2)
        pen.setCosmetic(True)
        self.divider.setPen(pen)
        self.divider.setZValue(3)
        self.scene().addItem(self.divider)
        self._update_divider()

    def _update_divider(self) -> None:
        if self.clip is None or self.divider is None:
            return
        x = self.clip.cut
        self.divider.setLine(x, 0, x, self.clip.height)

    def _move_divider(self, pos: QPoint) -> None:
        if self.clip is None:
            return
        x = self.mapToScene(pos).x()
        self.clip.set_cut(x)
        self.split = self.clip.cut / self.clip.width
        self._update_divider()

    def mousePressEvent(self, event) -> None:
        if (event.button() == Qt.MouseButton.LeftButton and self.clip is not None
                and not self.space_down):
            divider_x = self.mapFromScene(QPointF(self.clip.cut, 0)).x()
            if abs(event.position().x() - divider_x) <= 12:
                self.divider_dragging = True
                self.setCursor(Qt.CursorShape.SplitHCursor)
                self._move_divider(event.position().toPoint())
                event.accept()
                return
            self.panning = True
            self.pan_last = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.divider_dragging:
            self._move_divider(event.position().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.divider_dragging:
            self._move_divider(event.position().toPoint())
            self.divider_dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


def paint_binary_mask(mask: np.ndarray, start: tuple[int, int], end: tuple[int, int],
                      value: int, diameter: int,
                      before: dict[tuple[int, int], np.ndarray]) -> tuple[int, int, int, int] | None:
    """Paint a continuous segment and snapshot each touched tile once for undo."""
    h, w = mask.shape
    radius = max(1, round(diameter / 2))
    left = max(0, min(start[0], end[0]) - radius - 1)
    top = max(0, min(start[1], end[1]) - radius - 1)
    right = min(w, max(start[0], end[0]) + radius + 2)
    bottom = min(h, max(start[1], end[1]) + radius + 2)
    if right <= left or bottom <= top:
        return None
    for ty in range(top // TILE, (bottom - 1) // TILE + 1):
        for tx in range(left // TILE, (right - 1) // TILE + 1):
            if (tx, ty) not in before:
                before[(tx, ty)] = mask[ty*TILE:min((ty+1)*TILE, h),
                                        tx*TILE:min((tx+1)*TILE, w)].copy()
    roi = mask[top:bottom, left:right]
    cv2.line(roi, (start[0]-left, start[1]-top),
             (end[0]-left, end[1]-top), value, max(1, diameter), cv2.LINE_8)
    cv2.circle(roi, (end[0]-left, end[1]-top), radius, value, -1, cv2.LINE_8)
    return left, top, right, bottom


def undo_binary_mask(mask: np.ndarray, before: dict[tuple[int, int], np.ndarray]
                     ) -> list[tuple[int, int, int, int]]:
    regions = []
    for (tx, ty), patch in before.items():
        x0, y0 = tx*TILE, ty*TILE
        mask[y0:y0+patch.shape[0], x0:x0+patch.shape[1]] = patch
        regions.append((x0, y0, x0+patch.shape[1], y0+patch.shape[0]))
    return regions

def labeled_view(title: str, view: ImageCanvas) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(4, 4, 4, 4)
    layout.addWidget(QLabel(f"<b>{title}</b>"))
    layout.addWidget(view, 1)
    return panel


def link_views(left: ImageCanvas, right: ImageCanvas) -> None:
    left.viewChanged.connect(lambda: right.sync_from(left))
    right.viewChanged.connect(lambda: left.sync_from(right))


def fit_linked_views(left: ImageCanvas, right: ImageCanvas) -> None:
    if left.item is None or right.item is None:
        return
    h, w = left.item.source.shape[:2]
    width = min(left.viewport().width(), right.viewport().width()) - 16
    height = min(left.viewport().height(), right.viewport().height()) - 16
    if width < 20 or height < 20:
        return
    scale = min(width / w, height / h)
    transform = QTransform().scale(scale, scale)
    for view in (left, right):
        view.setTransform(transform)
        view.centerOn(w / 2, h / 2)

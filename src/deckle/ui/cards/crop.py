"""Straighten and crop filter: draw a level line, then drag a crop box."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDoubleSpinBox, QFormLayout,
                               QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from deckle.imaging.filters import (Crop, auto_level_angle, level_correction, normalize_angle,
                                    resolve_crop, straighten_crop)
from deckle.ui.canvas import ImageCanvas


def _pen(color: str, width: float, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(QColor(color), width, style)
    pen.setCosmetic(True)
    return pen


class StraightenCanvas(ImageCanvas):
    """Shows the input rotated by Qt, with the crop box and a drawing tool."""

    lineDrawn = Signal(float, float, float, float)
    cropDrawn = Signal(float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tool = "line"
        self.drag_start: QPointF | None = None
        self.bounds = QRectF()
        self.angle = 0.0
        self.crop: Crop = (0.0, 0.0, 1.0, 1.0)
        self.shade: QGraphicsPathItem | None = None
        self.outline: QGraphicsRectItem | None = None
        self.grid: list[QGraphicsLineItem] = []
        self.guide: QGraphicsLineItem | None = None
        self.draft: QGraphicsRectItem | None = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_source(self, rgb: np.ndarray | None) -> None:
        first = self.item is None
        self.set_image(rgb, preserve_view=not first)
        self.shade = self.outline = self.guide = self.draft = None
        self.grid = []
        if self.item is None:
            return
        scene = self.scene()
        self.shade = QGraphicsPathItem()
        self.shade.setBrush(QBrush(QColor(0, 0, 0, 140)))
        self.shade.setPen(QPen(Qt.PenStyle.NoPen))
        self.outline = QGraphicsRectItem()
        self.outline.setPen(_pen("#ffb64c", 2))
        self.grid = [QGraphicsLineItem() for _ in range(4)]
        for line in self.grid:
            line.setPen(_pen("#ffffff", 1, Qt.PenStyle.DotLine))
            line.setOpacity(0.55)
        self.guide = QGraphicsLineItem()
        self.guide.setPen(_pen("#16b4f6", 2))
        self.draft = QGraphicsRectItem()
        self.draft.setPen(_pen("#16b4f6", 2, Qt.PenStyle.DashLine))
        for z, item in enumerate((self.shade, *self.grid, self.outline, self.guide, self.draft), 2):
            item.setZValue(z)
            scene.addItem(item)
        self.guide.hide()
        self.draft.hide()
        self.set_geometry(self.angle, self.crop)
        if first:
            self.fit_image()

    def set_geometry(self, angle: float, crop: Crop) -> None:
        self.angle = angle
        self.crop = crop
        if self.item is None:
            return
        w, h = self.item.source.shape[1], self.item.source.shape[0]
        # Qt rotates clockwise for positive angles; the filter rotates counter-clockwise.
        self.item.setTransform(QTransform().translate(w / 2, h / 2)
                               .rotate(-angle).translate(-w / 2, -h / 2))
        self.bounds = self.item.mapRectToScene(self.item.boundingRect())
        margin = 0.04 * max(self.bounds.width(), self.bounds.height())
        self.setSceneRect(self.bounds.adjusted(-margin, -margin, margin, margin))
        rect = self.crop_rect()
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        path.addRect(self.bounds)
        path.addRect(rect)
        self.shade.setPath(path)
        self.outline.setRect(rect)
        for index, line in enumerate(self.grid):
            fraction = (index % 2 + 1) / 3
            if index < 2:
                y = rect.top() + rect.height() * fraction
                line.setLine(rect.left(), y, rect.right(), y)
            else:
                x = rect.left() + rect.width() * fraction
                line.setLine(x, rect.top(), x, rect.bottom())

    def fit_image(self) -> None:
        if self.item is None or self.viewport().width() < 20:
            return
        self.fitInView(self.bounds, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11())
        self.viewChanged.emit()

    def crop_rect(self) -> QRectF:
        left, top, right, bottom = self.crop
        b = self.bounds
        return QRectF(b.left() + left * b.width(), b.top() + top * b.height(),
                      (right - left) * b.width(), (bottom - top) * b.height())

    def _fractions(self, a: QPointF, b: QPointF) -> Crop:
        bw, bh = max(self.bounds.width(), 1e-9), max(self.bounds.height(), 1e-9)

        def clamp(value: float) -> float:
            return min(1.0, max(0.0, value))
        xs = sorted(clamp((p.x() - self.bounds.left()) / bw) for p in (a, b))
        ys = sorted(clamp((p.y() - self.bounds.top()) / bh) for p in (a, b))
        return xs[0], ys[0], xs[1], ys[1]

    def mousePressEvent(self, event) -> None:
        if (self.item is not None and event.button() == Qt.MouseButton.LeftButton
                and not self.space_down):
            self.drag_start = self.mapToScene(event.position().toPoint())
            self._update_draft(self.drag_start)
            event.accept()
            return
        super().mousePressEvent(event)

    def _update_draft(self, point: QPointF) -> None:
        start = self.drag_start
        if self.tool == "line":
            self.guide.setLine(start.x(), start.y(), point.x(), point.y())
            self.guide.show()
        else:
            self.draft.setRect(QRectF(start, point).normalized())
            self.draft.show()

    def mouseMoveEvent(self, event) -> None:
        if self.drag_start is not None:
            self._update_draft(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.drag_start is None or event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        start, end = self.drag_start, self.mapToScene(event.position().toPoint())
        self.drag_start = None
        self.guide.hide()
        self.draft.hide()
        moved = self.mapFromScene(end) - self.mapFromScene(start)
        if abs(moved.x()) + abs(moved.y()) >= 6:
            if self.tool == "line":
                self.lineDrawn.emit(start.x(), start.y(), end.x(), end.y())
            else:
                crop = self._fractions(start, end)
                if crop[2] - crop[0] > 1e-4 and crop[3] - crop[1] > 1e-4:
                    self.cropDrawn.emit(*crop)
        event.accept()


class CropStage(QWidget):
    """Straighten by drawing along a line that should be level, then crop.

    Settings are an angle in degrees (counter-clockwise) and a crop expressed
    as fractions of the rotated page, so they survive resolution changes.
    """

    settingsChanged = Signal()

    def __init__(self):
        super().__init__()
        self.source: np.ndarray | None = None
        self.crop: Crop | None = None
        self.revision = 0
        self._programmatic = False  # Angle set by detection or a quarter turn.
        self._keep_crop = False
        self._build()

    def _build(self) -> None:
        self.controls = QWidget()
        layout = QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        tools = QHBoxLayout()
        self.line_tool = QPushButton("Draw level line")
        self.crop_tool = QPushButton("Draw crop box")
        self.tool_group = QButtonGroup(self)
        for button in (self.line_tool, self.crop_tool):
            button.setCheckable(True)
            self.tool_group.addButton(button)
            tools.addWidget(button)
        self.line_tool.setChecked(True)
        layout.addLayout(tools)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        form = QFormLayout()
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-180, 180)
        self.angle.setDecimals(2)
        self.angle.setSingleStep(0.1)
        self.angle.setSuffix("°")
        self.angle.setWrapping(True)
        self.angle.setToolTip("Counter-clockwise rotation")
        form.addRow("Rotation", self.angle)
        layout.addLayout(form)
        turns = QHBoxLayout()
        self.left_button = QPushButton("↺ 90°")
        self.right_button = QPushButton("↻ 90°")
        self.reset_angle_button = QPushButton("Level")
        self.reset_angle_button.setToolTip("Reset rotation to 0°")
        for button in (self.left_button, self.right_button, self.reset_angle_button):
            turns.addWidget(button)
        layout.addLayout(turns)
        detect_row = QHBoxLayout()
        self.detect_button = QPushButton("Detect skew")
        self.detect_button.setToolTip("Level the page by its lines of text")
        self.auto = QCheckBox("Detect for each image")
        self.auto.setToolTip(
            "Find the skew from the text lines of each page this stack runs on,\n"
            "including pages it is pasted onto. Quarter turns are kept.")
        detect_row.addWidget(self.detect_button)
        detect_row.addWidget(self.auto)
        layout.addLayout(detect_row)
        self.detect_status = QLabel()
        self.detect_status.setWordWrap(True)
        layout.addWidget(self.detect_status)
        self.trim = QCheckBox("Trim blank rotated corners")
        self.trim.setChecked(True)
        layout.addWidget(self.trim)
        self.reset_crop_button = QPushButton("Reset crop")
        layout.addWidget(self.reset_crop_button)
        self.size_label = QLabel()
        layout.addWidget(self.size_label)
        layout.addStretch()

        self.view = StraightenCanvas()
        self.workspace = QWidget()
        workspace = QVBoxLayout(self.workspace)
        workspace.setContentsMargins(4, 4, 4, 4)
        self.workspace_title = QLabel()
        workspace.addWidget(self.workspace_title)
        workspace.addWidget(self.view, 1)

        self.angle.valueChanged.connect(self._angle_changed)
        self.left_button.clicked.connect(lambda: self.rotate_by(90))
        self.right_button.clicked.connect(lambda: self.rotate_by(-90))
        self.reset_angle_button.clicked.connect(self.level)
        self.detect_button.clicked.connect(self.detect)
        self.auto.toggled.connect(self._auto_toggled)
        self.trim.toggled.connect(lambda _checked: self._changed())
        self.reset_crop_button.clicked.connect(self.reset_crop)
        self.tool_group.buttonToggled.connect(lambda *_args: self._tool_changed())
        self.view.lineDrawn.connect(self.level_line)
        self.view.cropDrawn.connect(lambda *crop: self.set_crop(crop))
        self._tool_changed()
        self._refresh()

    def _tool_changed(self) -> None:
        self.view.tool = "line" if self.line_tool.isChecked() else "crop"
        if self.view.tool == "line":
            self.hint.setText("Drag along an edge or text line that should be level "
                              "or plumb. It snaps to the nearer direction.")
        else:
            self.hint.setText("Drag a box around the area to keep.")
        self.workspace_title.setText(
            "<b>Straighten and crop</b> · " +
            ("drag along a line to level it" if self.view.tool == "line"
             else "drag a crop box") + " · Space+drag to pan · wheel to zoom")

    def settings(self) -> tuple[float, Crop | None, bool]:
        return normalize_angle(self.angle.value()), self.crop, self.trim.isChecked()

    def set_source(self, rgb: np.ndarray | None) -> None:
        self.source = rgb
        self.view.set_source(rgb)
        if rgb is not None and self.auto.isChecked():
            # A new input of the same page usually levels to the same angle;
            # keep the drawn crop.
            self._keep_crop = True
            self.detect()
            self._keep_crop = False
        self._refresh()

    def _set_angle(self, angle: float) -> None:
        """Change the angle without turning off automatic detection."""
        self._programmatic = True
        try:
            self.angle.setValue(normalize_angle(angle))
        finally:
            self._programmatic = False

    def detect(self) -> None:
        if self.source is None:
            self.detect_status.setText("Skew is detected once the input image is ready.")
            return
        angle, found = auto_level_angle(self.source, self.angle.value())
        turn = 90 * round(angle / 90)
        self.detect_status.setText(
            f"Detected skew: {normalize_angle(angle - turn):+.2f}°" if found
            else "No text lines found; left level.")
        self._set_angle(angle)

    def _auto_toggled(self, checked: bool) -> None:
        if checked:
            self.detect()
        else:
            self.detect_status.clear()
        self.settingsChanged.emit()

    def set_state(self, angle: float, crop: Crop | None, trim: bool, auto: bool) -> None:
        """Restore saved settings (without detecting again)."""
        self.auto.blockSignals(True)
        self.auto.setChecked(auto)
        self.auto.blockSignals(False)
        self._set_angle(angle)
        self.trim.setChecked(trim)
        self.set_crop(tuple(crop) if crop is not None else None)

    def level_line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        # A drawn line is a hand setting for this image.
        self.auto.setChecked(False)
        self.angle.setValue(normalize_angle(self.angle.value() + level_correction(x1, y1, x2, y2)))

    def level(self) -> None:
        if self.auto.isChecked() and self.source is not None:
            self._set_angle(auto_level_angle(self.source, 0.0)[0])
        else:
            self.angle.setValue(0)

    def rotate_by(self, degrees: float) -> None:
        target = normalize_angle(self.angle.value() + degrees)
        if self.auto.isChecked() and self.source is not None:
            target = auto_level_angle(self.source, target)[0]
        self._set_angle(target)

    def set_crop(self, crop: Crop | None) -> None:
        self.crop = crop
        self._changed()

    def reset_crop(self) -> None:
        self.set_crop(None)

    def _angle_changed(self, _value: float) -> None:
        if not self._programmatic and self.auto.isChecked():
            self.auto.setChecked(False)  # Typed by hand: a setting for this image.
        # A drawn crop belongs to the old rotation; trim again for the new one.
        if not self._keep_crop:
            self.crop = None
        self._changed()

    def _changed(self) -> None:
        self.revision += 1
        self._refresh()
        self.settingsChanged.emit()

    def resolved_crop(self) -> Crop:
        angle, crop, trim = self.settings()
        if self.source is None:
            return crop or (0.0, 0.0, 1.0, 1.0)
        h, w = self.source.shape[:2]
        return resolve_crop(w, h, angle, crop, trim)

    def _refresh(self) -> None:
        angle, crop, _trim = self.settings()
        self.view.set_geometry(angle, self.resolved_crop())
        self.reset_crop_button.setEnabled(crop is not None)
        if self.source is None:
            self.size_label.setText("Waiting for the previous filter…")
            return
        rect = self.view.crop_rect()
        self.size_label.setText(f"Result ≈ {round(rect.width())} × {round(rect.height())} px")

    def fit_views(self) -> None:
        self.view.fit_image()

    @staticmethod
    def process(rgb: np.ndarray, settings: tuple[float, Crop | None, bool]) -> np.ndarray:
        return straighten_crop(rgb, *settings)

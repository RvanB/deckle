"""The brush filter cards: Remove specks and Separate color (with tracing)."""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPathItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from deckle.imaging.core import make_layer, saturation_assignment, white_under_mask
from deckle.imaging.trace import TraceSettings, layer_coverage, trace
from deckle.stack.recipe import fit_mask
from deckle.ui.canvas import (
    ImageCanvas,
    fit_linked_views,
    labeled_view,
    link_views,
    paint_binary_mask,
    undo_binary_mask,
)


def shapes_to_painter_path(shapes) -> QPainterPath:
    path = QPainterPath()
    for shape in shapes:
        for segments, straight in shape:
            path.moveTo(*segments[0, 0])
            for segment, line in zip(segments, straight):
                if line:
                    path.lineTo(*segment[3])
                else:
                    path.cubicTo(*segment[1], *segment[2], *segment[3])
            path.closeSubpath()
    return path


class BrushStage(QWidget):
    def __init__(self, mode: str, detached: bool = False):
        super().__init__()
        self.mode = mode
        self.detached = detached
        self.source: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.revision = 0
        self.dirty = False
        self.undo_stack: list[dict[tuple[int, int], np.ndarray]] = []
        self.before: dict[tuple[int, int], np.ndarray] | None = None
        self.views: list[ImageCanvas] = []
        self.requires_full_preview = False
        # A saved mask (from the image's stack file or a pasted recipe), applied
        # stretched to fit when the input image arrives.
        self.preset_mask: np.ndarray | None = None
        # True once the mask holds strokes, a loaded mask, or a preset, rather
        # than the automatic result.
        self.hand_edited = False
        self._build()

    def _build(self) -> None:
        controls = QWidget()
        self.controls = controls
        side = QVBoxLayout(controls)
        if self.detached:
            side.setContentsMargins(0, 0, 0, 0)
        else:
            controls.setMinimumWidth(235)
            controls.setMaximumWidth(285)
        group = QGroupBox("Cleanup brush" if self.mode == "clean" else "Color assignment brush")
        form = QFormLayout(group)
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(1, 150)
        self.brush.setValue(24)
        self.brush_value = QLabel("24 px")
        self.invert = QCheckBox("Restore source (X)" if self.mode == "clean"
                                else "Paint away from this view (X)")
        form.addRow("Size", self.brush)
        form.addRow("", self.brush_value)
        form.addRow(self.invert)
        side.addWidget(group)
        if self.mode == "spot":
            split_box = QGroupBox("Initial saturation split")
            split_form = QFormLayout(split_box)
            self.cutoff = QSlider(Qt.Orientation.Horizontal)
            self.cutoff.setRange(0, 50)
            self.cutoff.setValue(25)
            self.cutoff_value = QLabel("25%")
            apply = QPushButton("Apply cutoff")
            self.apply_cutoff_button = apply
            apply.clicked.connect(self.apply_cutoff)
            self.cutoff.valueChanged.connect(lambda value: self.cutoff_value.setText(f"{value}%"))
            split_form.addRow("Cutoff", self.cutoff)
            split_form.addRow("", self.cutoff_value)
            split_form.addRow(apply)
            side.addWidget(split_box)
            side.addWidget(self._build_trace_box())
        undo_button = QPushButton("Undo stroke")
        undo_button.clicked.connect(self.undo)
        side.addWidget(undo_button)
        self.input_hint = QLabel("Click Full Preview to prepare the complete image for painting.")
        self.input_hint.setWordWrap(True)
        self.input_hint.hide()
        side.addWidget(self.input_hint)
        side.addWidget(QLabel("[ / ]  Brush size\nX  Invert brush\nSpace + drag  Pan\nWheel  Zoom"))
        side.addStretch()
        views = QSplitter(Qt.Orientation.Horizontal)
        self.workspace = views
        if self.mode == "clean":
            view = ImageCanvas()
            view.stroke = lambda phase, a, b: self._stroke(0, phase, a, b)
            self.views = [view]
            views.addWidget(labeled_view("Cleaned image — white beneath hidden pixels", view))
        else:
            for index, title in enumerate(("Black and white mask", "Spot color mask")):
                view = ImageCanvas()
                view.stroke = lambda phase, a, b, i=index: self._stroke(i, phase, a, b)
                self.views.append(view)
                views.addWidget(labeled_view(title, view))
            link_views(self.views[0], self.views[1])
        if not self.detached:
            layout = QHBoxLayout(self)
            splitter = QSplitter(Qt.Orientation.Horizontal)
            layout.addWidget(splitter)
            splitter.addWidget(controls)
            splitter.addWidget(views)
            splitter.setStretchFactor(1, 1)
        self.brush.valueChanged.connect(self._brush_changed)
        self.invert.toggled.connect(self._brush_changed)

    # --- vector trace (Separate color) -------------------------------------

    TRACE_LAYERS = (("black_white_svg", "Black and white", False),
                    ("spot_color_svg", "Spot color", True))

    def _build_trace_box(self) -> QGroupBox:
        box = QGroupBox("Vector trace (SVG)")
        form = QFormLayout(box)
        layers = QHBoxLayout()
        self.trace_checks: dict[str, QCheckBox] = {}
        for kind, label, _spot in self.TRACE_LAYERS:
            check = QCheckBox(label)
            check.setToolTip("Trace this layer; its SVG is selected when exporting")
            check.toggled.connect(self._trace_changed)
            layers.addWidget(check)
            self.trace_checks[kind] = check
        form.addRow(layers)
        self.trace_edge = QSlider(Qt.Orientation.Horizontal)
        self.trace_edge.setRange(30, 70)
        self.trace_edge.setValue(50)
        self.trace_edge.setToolTip("Where the outline sits, as a share of solid ink. "
                                   "Lower makes shapes fuller; higher makes them thinner.")
        edge_value = QLabel("50%")
        self.trace_edge.valueChanged.connect(lambda v: edge_value.setText(f"{v}%"))
        edge_row = QWidget()
        edge_layout = QHBoxLayout(edge_row)
        edge_layout.setContentsMargins(0, 0, 0, 0)
        edge_layout.addWidget(self.trace_edge, 1)
        edge_layout.addWidget(edge_value)
        form.addRow("Edge", edge_row)
        self.trace_accuracy = QDoubleSpinBox()
        self.trace_accuracy.setRange(0.05, 2.0)
        self.trace_accuracy.setSingleStep(0.05)
        self.trace_accuracy.setValue(0.2)
        self.trace_accuracy.setSuffix(" px")
        self.trace_accuracy.setToolTip("How far a curve may stray from the scanned edge. "
                                       "Smaller follows the scan more closely with more points.")
        form.addRow("Accuracy", self.trace_accuracy)
        self.trace_specks = QSpinBox()
        self.trace_specks.setRange(0, 500)
        self.trace_specks.setValue(2)
        self.trace_specks.setSuffix(" px²")
        self.trace_specks.setToolTip("Shapes and holes smaller than this are left out")
        form.addRow("Ignore under", self.trace_specks)
        self.trace_preview = QCheckBox("Show traced outlines")
        self.trace_preview.setToolTip("Draw the traced curves over the masks to check the fit")
        form.addRow(self.trace_preview)
        self.trace_status = QLabel()
        self.trace_status.setWordWrap(True)
        form.addRow(self.trace_status)
        for signal in (self.trace_edge.valueChanged, self.trace_accuracy.valueChanged,
                       self.trace_specks.valueChanged, self.trace_preview.toggled):
            signal.connect(self._trace_changed)
        self.trace_executor = ThreadPoolExecutor(max_workers=1)
        self.trace_results: queue.SimpleQueue[tuple[int, object]] = queue.SimpleQueue()
        self.trace_generation = 0
        self.trace_items: list[QGraphicsPathItem] = []
        self.trace_timer = QTimer(self)
        self.trace_timer.setSingleShot(True)
        self.trace_timer.timeout.connect(self._start_trace)
        self.trace_poll = QTimer(self)
        self.trace_poll.timeout.connect(self._poll_trace)
        return box

    def trace_settings(self) -> TraceSettings:
        return TraceSettings(edge=self.trace_edge.value() / 100,
                             accuracy=round(self.trace_accuracy.value(), 3),
                             min_area=float(self.trace_specks.value()))

    def trace_kinds(self) -> set[str]:
        if self.mode != "spot":
            return set()
        return {kind for kind, check in self.trace_checks.items() if check.isChecked()}

    def _trace_changed(self, *_args) -> None:
        if self.mode != "spot":
            return
        self.trace_generation += 1
        self._clear_trace_items()
        if self.trace_preview.isChecked() and self.trace_kinds() and self.source is not None:
            self.trace_status.setText("Tracing…")
            self.trace_timer.start(350)
        else:
            self.trace_timer.stop()
            self.trace_status.setText("" if self.trace_kinds() else
                                      "Choose a layer to trace.")

    def _start_trace(self) -> None:
        if self.source is None or self.mask is None:
            return
        generation = self.trace_generation
        rgb, mask, settings = self.source.copy(), self.mask.copy(), self.trace_settings()
        layers = [(kind, spot) for kind, _label, spot in self.TRACE_LAYERS
                  if kind in self.trace_kinds()]

        def work():
            return {kind: trace(layer_coverage(rgb, mask, spot)[0], settings)
                    for kind, spot in layers}
        future = self.trace_executor.submit(work)
        future.add_done_callback(lambda done: self.trace_results.put((generation, done)))
        self.trace_poll.start(80)

    def _poll_trace(self) -> None:
        while True:
            try:
                generation, future = self.trace_results.get_nowait()
            except queue.Empty:
                return
            if generation != self.trace_generation:
                continue
            self.trace_poll.stop()
            try:
                traced = future.result()
            except Exception as exc:
                self.trace_status.setText(f"Trace failed: {exc}")
                continue
            self._clear_trace_items()
            counts = []
            for index, (kind, label, _spot) in enumerate(self.TRACE_LAYERS):
                if kind not in traced:
                    continue
                shapes = traced[kind]
                pen = QPen(QColor("#00b7ff"), 1.2)
                pen.setCosmetic(True)
                item = QGraphicsPathItem(shapes_to_painter_path(shapes))
                item.setPen(pen)
                item.setZValue(3)
                self.views[index].scene().addItem(item)
                self.trace_items.append(item)
                nodes = sum(len(segments) for shape in shapes for segments, _ in shape)
                counts.append(f"{label}: {len(shapes)} shapes, {nodes} points")
            self.trace_status.setText("\n".join(counts))

    def _clear_trace_items(self) -> None:
        for item in self.trace_items:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.trace_items = []

    def shutdown(self) -> None:
        if self.mode == "spot":
            self.trace_timer.stop()
            self.trace_poll.stop()
            self.trace_executor.shutdown(wait=False, cancel_futures=True)

    def _brush_changed(self, *_args) -> None:
        self.brush_value.setText(f"{self.brush.value()} px")
        for view in self.views:
            view.brush_size = self.brush.value()
            view.inverted = self.invert.isChecked()

    def set_source(self, rgb: np.ndarray | None) -> None:
        self.source = rgb.copy() if rgb is not None else None
        self.input_hint.setVisible(rgb is None and self.requires_full_preview)
        self.mask = None if rgb is None else (
            np.full(rgb.shape[:2], 255, np.uint8) if self.mode == "clean"
            else saturation_assignment(rgb, self.cutoff.value()))
        self.revision = 0
        self.dirty = False
        self.hand_edited = False
        if rgb is not None and self.preset_mask is not None:
            self.mask = fit_mask(self.preset_mask, rgb.shape[:2])
            self.preset_mask = None
            self.hand_edited = True
            self.dirty = True  # Warn before a stack change replaces it.
        self.undo_stack.clear()
        for index, view in enumerate(self.views):
            mode = ("clean" if self.mode == "clean" else "bw" if index == 0 else "spot")
            view.set_image(self.source, mode, self.mask)
        if len(self.views) == 2:
            self.views[1].sync_from(self.views[0])
        self.trace_items = []  # set_image cleared the scenes.
        self._trace_changed()

    def _stroke(self, side: int, phase: str, start: tuple[int, int], end: tuple[int, int]) -> None:
        if self.mask is None:
            return
        if phase == "start":
            self.before = {}
        if self.before is None:
            return
        if self.mode == "clean":
            value = 255 if self.invert.isChecked() else 0
        else:
            destination = 1 - side if self.invert.isChecked() else side
            value = 255 if destination == 1 else 0
        rect = paint_binary_mask(self.mask, start, end, value,
                                 self.brush.value(), self.before)
        if rect is not None:
            for view in self.views:
                view.invalidate(rect)
        if phase == "end":
            if self.before:
                self.undo_stack.append(self.before)
                self.undo_stack = self.undo_stack[-30:]
                self.revision += 1
                self.dirty = True
                self.hand_edited = True
                self._trace_changed()
            self.before = None

    def undo(self) -> None:
        if self.mask is None or not self.undo_stack:
            return
        for rect in undo_binary_mask(self.mask, self.undo_stack.pop()):
            for view in self.views:
                view.invalidate(rect)
        self.revision += 1
        self.dirty = True
        self.hand_edited = True
        self._trace_changed()

    def apply_cutoff(self) -> None:
        if self.mode != "spot" or self.source is None:
            return
        if self.dirty and QMessageBox.question(self, "Reset color assignment",
                "Discard brush edits and recalculate from saturation?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                ) != QMessageBox.StandardButton.Yes:
            return
        self.mask[:] = saturation_assignment(self.source, self.cutoff.value())
        self.hand_edited = False
        self.undo_stack.clear()
        self.revision += 1
        self.dirty = True
        self._trace_changed()
        for view in self.views:
            if view.item is not None:
                view.item.cache.clear()
                view.item.update()

    def result_rgb(self) -> np.ndarray | None:
        if self.source is None or self.mask is None:
            return None
        return white_under_mask(self.source, self.mask) if self.mode == "clean" else None

    def fit_views(self) -> None:
        if len(self.views) == 2:
            fit_linked_views(self.views[0], self.views[1])
        else:
            self.views[0].fit_image()

    def save(self, parent: QWidget) -> bool:
        if self.source is None or self.mask is None:
            return False
        default = "cleaned.png" if self.mode == "clean" else "black-white.png"
        target, _ = QFileDialog.getSaveFileName(parent, "Save image", default, "PNG image (*.png)")
        if not target:
            return False
        path = Path(target)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            if self.mode == "clean":
                Image.fromarray(self.result_rgb()).save(path)
                Image.fromarray(self.mask).save(path.with_name(f"{path.stem}-mask.png"))
            else:
                Image.fromarray(make_layer(self.source, self.mask, False)).save(path)
                Image.fromarray(make_layer(self.source, self.mask, True)).save(
                    path.with_name(f"{path.stem}-spot-color.png"))
                Image.fromarray(self.mask).save(path.with_name(f"{path.stem}-assignment.png"))
        except Exception as exc:
            QMessageBox.critical(parent, "Save failed", str(exc))
            return False
        self.dirty = False
        return True

    def load_mask(self, parent: QWidget) -> None:
        if self.source is None:
            return
        path, _ = QFileDialog.getOpenFileName(parent, "Load mask", "", "PNG image (*.png)")
        if not path:
            return
        try:
            with Image.open(path) as image:
                mask = np.asarray(image.convert("L")).copy()
            if mask.shape != self.source.shape[:2]:
                raise ValueError("Mask dimensions do not match the image")
        except Exception as exc:
            QMessageBox.critical(parent, "Could not load mask", str(exc))
            return
        self.mask[:] = np.where(mask >= 128, 255, 0).astype(np.uint8)
        self.hand_edited = True
        self._trace_changed()
        self.revision += 1
        self.dirty = False
        self.undo_stack.clear()
        for view in self.views:
            if view.item is not None:
                view.item.cache.clear()
                view.item.update()

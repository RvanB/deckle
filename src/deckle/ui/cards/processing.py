"""Filter cards for Upscale, Denoise and Deblur scan, with the upscale preview."""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from deckle.imaging.core import Settings, process_image
from deckle.imaging.filters import deblur_image, denoise_image
from deckle.imaging.jpeg_cleanup import METHODS
from deckle.ui.canvas import ImageCanvas, labeled_view


class PreviewCanvas(ImageCanvas):
    dragStarted = Signal()
    dragMoved = Signal(int, int, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.preview_dragging = False
        self.drag_origin = None
        self.drag_scale = 1.0
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.item is not None:
            self.preview_dragging = True
            self.drag_origin = event.position().toPoint()
            self.dragStarted.emit()
            self.drag_scale = max(self.transform().m11(), 0.001)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def _send_drag(self, event, finished: bool) -> None:
        if self.drag_origin is None:
            return
        delta = event.position().toPoint() - self.drag_origin
        self.dragMoved.emit(round(-delta.x() / self.drag_scale),
                            round(-delta.y() / self.drag_scale), finished)

    def mouseMoveEvent(self, event) -> None:
        if self.preview_dragging:
            self._send_drag(event, False)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.preview_dragging and event.button() == Qt.MouseButton.LeftButton:
            self._send_drag(event, True)
            self.preview_dragging = False
            self.drag_origin = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class UpscalePreview(QDialog):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Upscale preview")
        self.setWindowFlag(Qt.WindowType.Tool)
        self.resize(560, 590)
        layout = QVBoxLayout(self)
        self.message = QLabel("Drag the image to inspect another area. Release to update the preview.")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.show_original = QCheckBox("Show original")
        self.show_original.setToolTip("Compare the source crop with the upscaled preview")
        layout.addWidget(self.show_original)
        self.view = PreviewCanvas()
        layout.addWidget(self.view, 1)
        self.location = QLabel()
        layout.addWidget(self.location)


class UpscaleStage(QWidget):
    settingsChanged = Signal()
    applyRequested = Signal()

    def __init__(self, split_filters: bool = False, detached: bool = False):
        super().__init__()
        self.detached = detached
        self.source: Image.Image | None = None
        self.crop_box = (0, 0, 0, 0)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.preview_future = None
        self.results: queue.SimpleQueue[tuple[int, object]] = queue.SimpleQueue()
        self.generation = 0
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self._start_preview)
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_preview)
        self.poll_timer.start(60)
        self.crop_outline = None
        self.drag_center = (0, 0)
        self.auto_show_preview = True
        self.preview_enabled = True
        self.preview_name = "Upscaled"
        self.last_preview: np.ndarray | None = None
        self.last_preview_box: tuple[int, int, int, int] | None = None
        self._build()
        if split_filters:
            self.jpeg_box.hide()
            self.advanced_box.hide()
            self.scale_box.setTitle("Upscale")

    def _build(self) -> None:
        controls = QWidget()
        self.controls = controls
        form = QVBoxLayout(controls)
        if self.detached:
            form.setContentsMargins(0, 0, 0, 0)
        else:
            controls.setMinimumWidth(265)
            controls.setMaximumWidth(310)
        jpeg_box = QGroupBox("1  JPEG cleanup")
        self.jpeg_box = jpeg_box
        jpeg = QFormLayout(jpeg_box)
        self.jpeg_method = QComboBox()
        self.jpeg_method.addItems(METHODS)
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 20)
        self.strength.setValue(6)
        self.mix = QSlider(Qt.Orientation.Horizontal)
        self.mix.setRange(0, 100)
        self.mix.setValue(100)
        self.protect = QCheckBox("Protect ink and strong edges")
        self.protect.setChecked(True)
        jpeg.addRow("Method", self.jpeg_method)
        jpeg.addRow("Strength", self._slider_row(self.strength, lambda v: str(v)))
        jpeg.addRow("Mix", self._slider_row(self.mix, lambda v: f"{v}%"))
        jpeg.addRow(self.protect)
        form.addWidget(jpeg_box)
        scale_box = QGroupBox("2  Upscale")
        self.scale_box = scale_box
        scale = QFormLayout(scale_box)
        self.factor = QComboBox()
        self.factor.addItems(["1", "2", "3", "4"])
        self.factor.setCurrentText("2")
        self.interpolation = QComboBox()
        self.interpolation.addItems(["Bicubic", "Lanczos", "Linear"])
        self.correction = QCheckBox("Match source pixel averages")
        self.correction.setChecked(True)
        self.bilateral = QCheckBox("Bilateral smoothing")
        scale.addRow("Factor", self.factor)
        scale.addRow("Interpolation", self.interpolation)
        scale.addRow(self.correction)
        scale.addRow(self.bilateral)
        form.addWidget(scale_box)
        advanced_box = QGroupBox("Optional scan deblur")
        self.advanced_box = advanced_box
        advanced = QFormLayout(advanced_box)
        self.deblur = QCheckBox("Undo scan blur")
        self.blur = QSlider(Qt.Orientation.Horizontal)
        self.blur.setRange(10, 300)
        self.blur.setValue(80)
        self.passes = QSlider(Qt.Orientation.Horizontal)
        self.passes.setRange(1, 30)
        self.passes.setValue(12)
        advanced.addRow(self.deblur)
        advanced.addRow("Blur width", self._slider_row(self.blur, lambda v: f"{v/100:.2f} px"))
        advanced.addRow("Iterations", self._slider_row(self.passes, lambda v: str(v)))
        form.addWidget(advanced_box)
        self.preview_description = QLabel("View the whole page here. Drag inside the floating\n"
                                          "preview to inspect another area.")
        form.addWidget(self.preview_description)
        self.preview_button = QPushButton("Show floating preview…")
        self.preview_button.clicked.connect(self.show_preview)
        form.addWidget(self.preview_button)
        self.apply_button = QPushButton("Apply to full page")
        self.apply_button.setObjectName("applyUpscale")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.applyRequested.emit)
        form.addWidget(self.apply_button)
        form.addStretch()
        self.source_view = ImageCanvas()
        source_panel = labeled_view("Full source page", self.source_view)
        if self.detached:
            source_panel.setParent(self)
            source_panel.hide()
        else:
            root = QHBoxLayout(self)
            splitter = QSplitter(Qt.Orientation.Horizontal)
            root.addWidget(splitter)
            splitter.addWidget(controls)
            splitter.addWidget(source_panel)
            splitter.setStretchFactor(1, 1)
        self.preview_window = UpscalePreview(self)
        self.result_view = self.preview_window.view
        self.result_view.dragStarted.connect(self._begin_preview_drag)
        self.result_view.dragMoved.connect(self._move_preview)
        self.preview_window.show_original.toggled.connect(self._toggle_original)
        for widget in (self.jpeg_method, self.factor, self.interpolation):
            widget.currentIndexChanged.connect(self._changed)
        for widget in (self.strength, self.mix, self.blur, self.passes):
            widget.valueChanged.connect(self._changed)
        for widget in (self.protect, self.correction, self.bilateral, self.deblur):
            widget.toggled.connect(self._changed)
        self.source_view.clicked.connect(self._choose_crop)

    def _slider_row(self, slider: QSlider, formatter) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        value = QLabel(formatter(slider.value()))
        value.setMinimumWidth(50)
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(lambda number: value.setText(formatter(number)))
        layout.addWidget(slider, 1)
        layout.addWidget(value)
        return row

    def settings(self) -> Settings:
        return Settings(jpeg_method=self.jpeg_method.currentText(),
                        jpeg_strength=float(self.strength.value()),
                        jpeg_mix=self.mix.value() / 100,
                        protect_ink=self.protect.isChecked(),
                        factor=int(self.factor.currentText()),
                        interpolation=self.interpolation.currentText(),
                        interpolation_correction=self.correction.isChecked(),
                        bilateral=self.bilateral.isChecked(),
                        deblur_scan=self.deblur.isChecked(),
                        scan_blur=self.blur.value() / 100,
                        scan_passes=self.passes.value())

    def set_source(self, image: Image.Image | None) -> None:
        if self.preview_future is not None:
            self.preview_future.cancel()
        self.source = image.copy() if image is not None else None
        self.generation += 1
        self.preview_timer.stop()
        self.last_preview = None
        self.last_preview_box = None
        if self.source is None:
            self.source_view.set_image(None)
            self.result_view.set_image(None)
            self.preview_window.hide()
            self.apply_button.setEnabled(False)
            return
        self.result_view.set_image(None)
        self.apply_button.setEnabled(True)
        self.source_view.set_image(np.asarray(self.source.convert("RGB")),
                                   preserve_view=False)
        pen = QPen(QColor("#ff9c32"), 2)
        pen.setCosmetic(True)
        self.crop_outline = self.source_view.scene().addRect(0, 0, 1, 1, pen)
        self.crop_outline.setZValue(1)
        self._choose_crop(self.source.width // 2, self.source.height // 2)
        if self.auto_show_preview:
            QTimer.singleShot(0, self.show_preview)

    def show_preview(self) -> None:
        if self.source is None:
            return
        self.preview_window.show()
        self.preview_window.raise_()
        self.preview_window.activateWindow()

    def _show_source_crop(self) -> None:
        if self.source is None:
            return
        crop = np.asarray(self.source.crop(self.crop_box).convert("RGB"))
        self.result_view.set_image(crop)
        self.preview_window.message.setText("Move the image, then release to update the upscale preview.")

    def _toggle_original(self, checked: bool) -> None:
        if self.source is None:
            return
        if checked:
            self._show_source_crop()
            self.preview_window.message.setText("Original source · uncheck to see the upscaled preview.")
        elif self.last_preview is not None and self.last_preview_box == self.crop_box:
            self.result_view.set_image(self.last_preview)
            self.preview_window.message.setText(
                f"{self.preview_name} preview · drag to inspect another area.")
        else:
            self._show_source_crop()
            self.preview_timer.start(180)

    def _begin_preview_drag(self) -> None:
        if self.source is None:
            return
        self.preview_timer.stop()
        self.generation += 1
        if self.preview_future is not None:
            self.preview_future.cancel()
        self.drag_center = ((self.crop_box[0] + self.crop_box[2]) // 2,
                            (self.crop_box[1] + self.crop_box[3]) // 2)
        self._show_source_crop()

    def _move_preview(self, dx: int, dy: int, finished: bool) -> None:
        self._choose_crop(self.drag_center[0] + dx, self.drag_center[1] + dy,
                          schedule=False)
        self._show_source_crop()
        if finished:
            self.preview_window.message.setText("Updating preview…")
            self.preview_timer.start(180)

    def _choose_crop(self, x: int, y: int, *, schedule: bool = True) -> None:
        if self.source is None:
            return
        w, h = self.source.size
        side = 768
        left = max(0, min(w - side, x - side // 2))
        top = max(0, min(h - side, y - side // 2))
        new_box = (left, top, min(w, left + side), min(h, top + side))
        if new_box != self.crop_box:
            self.generation += 1
            if self.preview_future is not None:
                self.preview_future.cancel()
        self.crop_box = new_box
        if self.crop_outline is not None:
            self.crop_outline.setRect(left, top, self.crop_box[2] - left,
                                      self.crop_box[3] - top)
        self.preview_window.location.setText(
            f"Source area: {left}, {top}  ·  {self.crop_box[2]-left} × {self.crop_box[3]-top} px")
        if schedule:
            if self.preview_enabled:
                self._show_source_crop()
                self.preview_timer.start(180)

    def _changed(self, *_args) -> None:
        self.settingsChanged.emit()
        if self.source is not None:
            self.generation += 1
            if self.preview_future is not None:
                self.preview_future.cancel()
            self.apply_button.setEnabled(True)
            self.last_preview = None
            if self.preview_enabled:
                self.preview_timer.start(220)

    def _start_preview(self) -> None:
        if self.source is None or not self.preview_enabled:
            return
        if self.preview_future is not None:
            self.preview_future.cancel()
        self.generation += 1
        generation = self.generation
        crop = self.source.crop(self.crop_box)
        settings = self.settings()
        future = self.executor.submit(self._preview_process, crop, settings)
        self.preview_future = future
        future.add_done_callback(lambda done: self.results.put((generation, done)))

    def _preview_process(self, crop: Image.Image, settings: Settings):
        return process_image(crop, settings)

    def _poll_preview(self) -> None:
        while True:
            try:
                generation, future = self.results.get_nowait()
            except queue.Empty:
                break
            if generation != self.generation:
                continue
            try:
                _cleaned, enlarged, _report = future.result()
                self.last_preview = np.asarray(enlarged.convert("RGB"))
                self.last_preview_box = self.crop_box
                if not self.preview_window.show_original.isChecked():
                    self.result_view.set_image(self.last_preview)
                    self.preview_window.message.setText(
                        f"{self.preview_name} preview · drag the image to inspect another area.")
            except Exception as exc:
                self.result_view.setToolTip(f"Preview failed: {exc}")

    def shutdown(self) -> None:
        self.preview_timer.stop()
        self.poll_timer.stop()
        self.preview_window.hide()
        if self.preview_future is not None:
            self.preview_future.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)


class DenoiseStage(UpscaleStage):
    def __init__(self, detached: bool = False):
        super().__init__(detached=detached)
        self.scale_box.hide()
        self.advanced_box.hide()
        self.jpeg_box.setTitle("Non-local means denoise")
        self.jpeg_method.removeItem(self.jpeg_method.count() - 1)  # Anisotropic is a different filter.
        self.jpeg_method.removeItem(0)  # A filter is optional; its method need not be Off.
        self.factor.setCurrentText("1")
        self.apply_button.setText("Apply denoise to full page")
        self.preview_window.setWindowTitle("Denoise preview")
        self.preview_name = "Denoised"

    def _preview_process(self, crop: Image.Image, settings: Settings):
        return None, denoise_image(crop, settings), {}


class DeblurStage(UpscaleStage):
    def __init__(self, detached: bool = False):
        super().__init__(detached=detached)
        self.jpeg_box.hide()
        self.scale_box.hide()
        self.advanced_box.setTitle("Scan deblur")
        self.deblur.setChecked(True)
        self.deblur.hide()
        self.factor.setCurrentText("1")
        self.apply_button.setText("Apply deblur to full page")
        self.preview_window.setWindowTitle("Deblur preview")
        self.preview_name = "Deblurred"

    def _preview_process(self, crop: Image.Image, settings: Settings):
        return None, deblur_image(crop, settings), {}

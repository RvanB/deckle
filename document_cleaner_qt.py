"""Qt document cleaner: upscale, whiten paper, remove specks, separate color.

Run: uv run python document_cleaner_qt.py [image]
"""

from __future__ import annotations

import argparse
import queue
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import (QAction, QColor, QImage, QKeySequence, QPainterPath, QPen,
                           QPixmap, QTransform)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QGraphicsPathItem, QSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSlider,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)

from document_core import (HINT_KEEP, HINT_NONE, HINT_PAPER, Settings,
                           apply_ink_hints, make_layer, paper_prepare, paper_select,
                           process_image, resize_hints, saturation_assignment,
                           white_point_clip, white_under_mask)
from document_export import (EXPORT_KINDS, LAYER_KINDS, compose_final, export_bundle,
                             planned_paths)
from pdf_export import OMIT, RASTER, VECTOR, PdfOptions
from document_filters import deblur_image, denoise_image
from jpeg_cleanup import METHODS
from qt_canvas import ImageCanvas, paint_binary_mask, undo_binary_mask
from recipe import fit_mask
from vector_trace import TraceSettings, layer_coverage, trace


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


class ExportDialog(QDialog):
    LABELS = {
        "final": "Finished page",
        "black_white": "Black-and-white layer",
        "spot_color": "Spot-color layer",
        "assignment": "Editable assignment mask",
        "black_white_svg": "Black-and-white vector trace (SVG)",
        "spot_color_svg": "Spot-color vector trace (SVG)",
        "pdf": "Print PDF",
    }
    PDF_STYLES = (("Vector", VECTOR), ("Raster", RASTER), ("Leave out", OMIT))

    def __init__(self, folder: Path, basename: str, rgb: np.ndarray,
                 assignment: np.ndarray | None, parent: QWidget,
                 vector_kinds: set[str] | None = None, dpi: float = 300.0):
        super().__init__(parent)
        self.setWindowTitle("Export document")
        self.setMinimumWidth(550)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Export the finished page and its layers</b>"))
        layout.addWidget(QLabel(
            "Export the current filter stack result and available layer masks."
            if assignment is None else
            "All selected files use the current cleanup and color assignments."))
        preview = self._preview(rgb, assignment)
        if preview is not None:
            layout.addWidget(preview, alignment=Qt.AlignmentFlag.AlignHCenter)
        location = QGroupBox("Destination")
        form = QFormLayout(location)
        folder_row = QWidget()
        folder_layout = QHBoxLayout(folder_row)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        self.folder = QLineEdit(str(folder))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        folder_layout.addWidget(self.folder, 1)
        folder_layout.addWidget(browse)
        form.addRow("Folder", folder_row)
        self.basename = QLineEdit(basename)
        form.addRow("File name", self.basename)
        layout.addWidget(location)
        outputs = QGroupBox("Include")
        output_layout = QVBoxLayout(outputs)
        self.checks: dict[str, QCheckBox] = {}
        for kind in EXPORT_KINDS:
            check = QCheckBox(self.LABELS[kind])
            check.setChecked(kind == "final" or kind in (vector_kinds or set()) or
                             (assignment is not None and kind in ("black_white", "spot_color")))
            if assignment is None and kind in LAYER_KINDS:
                check.setEnabled(False)
            check.toggled.connect(self._update_files)
            output_layout.addWidget(check)
            self.checks[kind] = check
            if kind == "pdf":
                output_layout.addWidget(self._build_pdf_options(rgb, assignment, dpi))
        layout.addWidget(outputs)
        self.files = QLabel()
        self.files.setWordWrap(True)
        layout.addWidget(self.files)
        self.folder.textChanged.connect(self._update_files)
        self.basename.textChanged.connect(self._update_files)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update_files()

    def _build_pdf_options(self, rgb: np.ndarray, assignment: np.ndarray | None,
                           dpi: float) -> QWidget:
        self.pdf_panel = QWidget()
        form = QFormLayout(self.pdf_panel)
        form.setContentsMargins(24, 0, 0, 0)
        self.pdf_styles: dict[str, QComboBox] = {}
        for key, label, default in (("black_white", "Black and white", VECTOR),
                                    ("spot_color", "Spot color", RASTER)):
            combo = QComboBox()
            for text, style in self.PDF_STYLES:
                combo.addItem(text, style)
            combo.setCurrentIndex([style for _t, style in self.PDF_STYLES].index(default))
            combo.currentIndexChanged.connect(self._update_files)
            self.pdf_styles[key] = combo
            if assignment is not None:
                form.addRow(label, combo)
        if assignment is None:
            form.addRow(QLabel("The page is placed as one image. Add Separate color as "
                               "the last filter to choose vector or raster per ink."))
        self.pdf_dpi = QDoubleSpinBox()
        self.pdf_dpi.setRange(10, 10_000)
        self.pdf_dpi.setDecimals(0)
        self.pdf_dpi.setSuffix(" DPI")
        self.pdf_dpi.setValue(round(dpi))
        self.pdf_size = QLabel()
        self.pdf_pixels = rgb.shape[1], rgb.shape[0]
        self.pdf_dpi.valueChanged.connect(self._update_pdf_size)
        size_row = QWidget()
        size_layout = QHBoxLayout(size_row)
        size_layout.setContentsMargins(0, 0, 0, 0)
        size_layout.addWidget(self.pdf_dpi)
        size_layout.addWidget(self.pdf_size, 1)
        form.addRow("Resolution", size_row)
        self._update_pdf_size()
        return self.pdf_panel

    def _update_pdf_size(self, *_args) -> None:
        width, height = (pixels / self.pdf_dpi.value() for pixels in self.pdf_pixels)
        self.pdf_size.setText(f"{width:.2f} × {height:.2f} in  ·  "
                              f"{width * 25.4:.0f} × {height * 25.4:.0f} mm")

    def pdf_options(self) -> PdfOptions:
        return PdfOptions(black_white=self.pdf_styles["black_white"].currentData(),
                          spot_color=self.pdf_styles["spot_color"].currentData(),
                          dpi=self.pdf_dpi.value())

    def _preview(self, rgb: np.ndarray, assignment: np.ndarray | None) -> QLabel | None:
        height, width = rgb.shape[:2]
        if not width or not height:
            return None
        scale = min(1.0, 400 / width, 220 / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        source = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
        if assignment is None:
            result = np.ascontiguousarray(source)
        else:
            mask = np.asarray(Image.fromarray(assignment).resize(size, Image.Resampling.NEAREST))
            result = np.ascontiguousarray(compose_final(source, mask))
        image = QImage(result.data, size[0], size[1], result.strides[0],
                       QImage.Format.Format_RGB888).copy()
        label = QLabel()
        label.setPixmap(QPixmap.fromImage(image))
        label.setStyleSheet("QLabel { border: 1px solid #c7cbd1; background: white; padding: 4px; }")
        return label

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose export folder", self.folder.text())
        if chosen:
            self.folder.setText(chosen)

    def selection(self) -> tuple[Path, str, set[str]]:
        return (Path(self.folder.text()).expanduser(), self.basename.text().strip(),
                {kind for kind, check in self.checks.items() if check.isChecked()})

    def _update_files(self, *_args) -> None:
        if hasattr(self, "pdf_panel"):
            self.pdf_panel.setEnabled(self.checks["pdf"].isChecked())
        if not self.folder.text().strip():
            self.files.setText("Choose a destination folder.")
            return
        folder, basename, kinds = self.selection()
        try:
            paths = planned_paths(folder, basename, kinds)
        except ValueError:
            self.files.setText("Choose a file name and at least one output.")
            return
        self.files.setText("Files: " + ", ".join(path.name for path in paths.values()))

    def accept(self) -> None:
        if not self.folder.text().strip():
            QMessageBox.warning(self, "Check export options", "Choose a destination folder.")
            return
        folder, basename, kinds = self.selection()
        try:
            planned_paths(folder, basename, kinds)
        except ValueError as exc:
            QMessageBox.warning(self, "Check export options", str(exc))
            return
        if ("pdf" in kinds and all(combo.currentData() == OMIT
                                   for combo in self.pdf_styles.values())
                and self.pdf_styles["black_white"].isVisibleTo(self)):
            QMessageBox.warning(self, "Check export options",
                                "Choose vector or raster for at least one ink in the PDF.")
            return
        super().accept()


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


class PaperStage(QWidget):
    """Whiten the paper, keep the print, and accept painted ink hints."""

    settingsChanged = Signal()
    hintsChanged = Signal()

    def __init__(self, detached: bool = False):
        super().__init__()
        self.detached = detached
        self.white_timer = QTimer(self)
        self.white_timer.setSingleShot(True)
        self.white_timer.timeout.connect(self._apply_white_point)
        self.source: np.ndarray | None = None
        self.flat: np.ndarray | None = None
        self.selected: np.ndarray | None = None
        self.hints: np.ndarray | None = None
        self.base: np.ndarray | None = None
        self.corrected: np.ndarray | None = None
        self.revision = 0
        self.hint_revision = 0
        self.undo_stack: list[dict[tuple[int, int], np.ndarray]] = []
        self.stroke_before: dict[tuple[int, int], np.ndarray] | None = None
        self._build()

    def _build(self) -> None:
        self.controls = QWidget()
        form = QFormLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel("The full upscale will be processed before paper correction.")
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.auto_ink = QCheckBox("Automatic ink selection")
        self.auto_ink.setChecked(True)
        self.auto_ink.setToolTip(
            "On: keep only marks recognized as print and make the rest white.\n"
            "Off: keep the whole flattened page; only the white point sets what turns white.")
        self.auto_ink.toggled.connect(self._auto_ink_toggled)
        form.addRow(self.auto_ink)
        self.white_point = QSlider(Qt.Orientation.Horizontal)
        self.white_point.setRange(200, 255)
        self.white_point.setValue(255)
        self.white_value = QLabel("255")
        form.addRow("White point", self._value_row(self.white_point, self.white_value))
        self.show_clipped = QCheckBox("Highlight clipped pixels")
        self.show_clipped.setChecked(True)
        self.show_clipped.setToolTip(
            "Editor: red marks everything this filter turned white.\n"
            "Comparison: magenta marks pixels the white point turns white; "
            "pixels already pure white are never marked.")
        form.addRow(self.show_clipped)

        self.hint_box = QGroupBox("Hints")
        hint_form = QFormLayout(self.hint_box)
        tools = QHBoxLayout()
        self.keep_tool = QPushButton("Keep ink")
        self.paper_tool = QPushButton("Paper")
        self.erase_tool = QPushButton("Erase")
        self.keep_tool.setToolTip("Paint (green) over removed print to keep it; loosely is fine")
        self.paper_tool.setToolTip("Paint (blue) over stains or marks that should become white")
        self.erase_tool.setToolTip("Remove painted hints")
        self.tool_group = QButtonGroup(self)
        for button in (self.keep_tool, self.paper_tool, self.erase_tool):
            button.setCheckable(True)
            self.tool_group.addButton(button)
            tools.addWidget(button)
        self.keep_tool.setChecked(True)
        hint_form.addRow(tools)
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(2, 150)
        self.brush.setValue(24)
        self.brush_value = QLabel("24 px")
        hint_form.addRow("Brush", self._value_row(self.brush, self.brush_value))
        buttons = QHBoxLayout()
        self.undo_button = QPushButton("Undo stroke")
        self.clear_button = QPushButton("Clear hints")
        self.undo_button.clicked.connect(self.undo)
        self.clear_button.clicked.connect(self.clear_hints)
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.clear_button)
        hint_form.addRow(buttons)
        legend = QLabel("Green: keep ink. Blue: paper. Red: removed (with highlight on).\n"
                        "[ / ] brush size · X keep/paper · Space+drag pan")
        legend.setWordWrap(True)
        hint_form.addRow(legend)
        form.addRow(self.hint_box)

        self.hint_view = ImageCanvas()
        self.hint_view.stroke = self._stroke
        self.workspace = labeled_view(
            "Correct paper · red = removed · paint green to keep ink, blue for paper · "
            "Space+drag to pan · wheel to zoom", self.hint_view)
        self.brush.valueChanged.connect(self._brush_changed)
        self._brush_changed()
        self.before = ImageCanvas()
        self.after = ImageCanvas()
        if self.detached:
            self.workspace.setParent(None)
        else:
            # The standalone tabbed app shows input and result side by side.
            self.hint_box.hide()
            views = QSplitter(Qt.Orientation.Horizontal)
            views.addWidget(labeled_view("Filter input", self.before))
            views.addWidget(labeled_view("White paper and retained print", self.after))
            link_views(self.before, self.after)
            layout = QVBoxLayout(self)
            self.controls.setMaximumWidth(520)
            layout.addWidget(self.controls)
            layout.addWidget(views, 1)
        self.white_point.valueChanged.connect(self._white_point_changed)
        self.show_clipped.toggled.connect(self._update_white_preview)
        self.show_clipped.toggled.connect(lambda _checked: self._show_hint_result())
        self._update_hint_controls()

    @staticmethod
    def _value_row(slider: QSlider, value: QLabel) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        value.setMinimumWidth(40)
        layout.addWidget(slider, 1)
        layout.addWidget(value)
        return row

    def swap_tool(self) -> None:
        """X switches between Keep ink and Paper."""
        if self.paper_tool.isChecked() and self.keep_tool.isEnabled():
            self.keep_tool.setChecked(True)
        else:
            self.paper_tool.setChecked(True)

    def ink_selection(self) -> bool:
        return self.auto_ink.isChecked()

    def _auto_ink_toggled(self, _checked: bool) -> None:
        self._update_hint_controls()
        self.settingsChanged.emit()

    def _update_hint_controls(self) -> None:
        automatic = self.auto_ink.isChecked()
        if not automatic and self.keep_tool.isChecked():
            self.paper_tool.setChecked(True)
        self.keep_tool.setEnabled(automatic)
        self.undo_button.setEnabled(bool(self.undo_stack))
        self.clear_button.setEnabled(self.hints is not None and bool(self.hints.any()))

    def _brush_changed(self, *_args) -> None:
        self.brush_value.setText(f"{self.brush.value()} px")
        self.hint_view.brush_size = self.brush.value()

    def set_source(self, rgb: np.ndarray | None) -> None:
        self.white_timer.stop()
        self.source = rgb
        self.flat = None
        self.selected = None
        self.base = None
        self.corrected = None
        self.revision = 0
        self.before.set_image(rgb)
        self.after.set_image(rgb)
        self.hint_view.set_image(rgb, preserve_view=self.hint_view.item is not None)
        if rgb is not None:
            self.status.setText("Estimating paper color…")

    def set_corrected(self, rgb: np.ndarray, flat: np.ndarray | None = None) -> None:
        """Receive the automatic result; flat is the paper-normalized page."""
        self.white_timer.stop()
        self.selected = rgb
        if flat is not None:
            self.flat = flat
            if self.hints is not None:
                self.hints = resize_hints(self.hints, flat.shape[:2])
            else:
                self.hints = np.zeros(flat.shape[:2], np.uint8)
        self.base = apply_ink_hints(self.flat, rgb, self.hints) if self.flat is not None else rgb
        self.after.set_image(self.base, "white_clip")
        self._update_white_preview()
        self._apply_white_point()
        self.after.sync_from(self.before)
        if self.flat is not None:
            self.hint_view.set_image(self.flat, "ink_hints", self.hints,
                                     preserve_view=self.hint_view.item is not None)
            self._show_hint_result()
        self._update_hint_controls()

    def _show_hint_result(self) -> None:
        item = self.hint_view.item
        if item is not None and item.mode == "ink_hints":
            item.result = self.corrected
            item.highlight_clip = self.show_clipped.isChecked()
            item.cache.clear()
            item.update()

    def _white_point_changed(self, value: int) -> None:
        self.white_value.setText(str(value))
        self._update_white_preview()
        if self.base is not None:
            self.corrected = None
            self.status.setText("Previewing new white-point clipping…")
            self.white_timer.start(140)

    def _update_white_preview(self, *_args) -> None:
        if self.after.item is not None and self.after.item.mode == "white_clip":
            self.after.item.set_white_clip(self.white_point.value(),
                                           self.show_clipped.isChecked())

    def _apply_white_point(self) -> None:
        if self.base is None:
            return
        self.corrected = white_point_clip(self.base, self.white_point.value())
        self.revision += 1
        self._show_hint_result()
        self.status.setText("Paper is white.")

    # --- hints ----------------------------------------------------------

    def _hint_value(self) -> int:
        if self.keep_tool.isChecked():
            return HINT_KEEP
        return HINT_PAPER if self.paper_tool.isChecked() else HINT_NONE

    def _stroke(self, phase: str, start: tuple[int, int], end: tuple[int, int]) -> None:
        if self.hints is None or self.selected is None:
            return
        if phase == "start":
            self.stroke_before = {}
        if self.stroke_before is None:
            return
        rect = paint_binary_mask(self.hints, start, end, self._hint_value(),
                                 self.brush.value(), self.stroke_before)
        if rect is not None:
            self.hint_view.invalidate(rect)
        if phase == "end":
            if self.stroke_before:
                self.undo_stack.append(self.stroke_before)
                self.undo_stack = self.undo_stack[-30:]
                self._hints_changed()
            self.stroke_before = None

    def undo(self) -> None:
        if self.hints is None or not self.undo_stack:
            return
        for rect in undo_binary_mask(self.hints, self.undo_stack.pop()):
            self.hint_view.invalidate(rect)
        self._hints_changed()

    def clear_hints(self) -> None:
        if self.hints is None or not self.hints.any():
            return
        self.hints[:] = HINT_NONE
        self.undo_stack.clear()
        self._hints_changed()

    def _hints_changed(self) -> None:
        self.hint_revision += 1
        if self.selected is not None and self.flat is not None:
            self.white_timer.stop()
            self.base = apply_ink_hints(self.flat, self.selected, self.hints)
            self.after.set_image(self.base, "white_clip")
            self._update_white_preview()
            self._apply_white_point()
        self._update_hint_controls()
        self.hintsChanged.emit()

    def fit_views(self) -> None:
        if self.detached:
            self.hint_view.fit_image()
        else:
            fit_linked_views(self.before, self.after)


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


class DocumentCleanerQt(QMainWindow):
    STAGES = ("1  Upscale", "2  Correct paper", "3  Remove specks", "4  Separate color")

    def __init__(self, initial: Path | None = None):
        super().__init__()
        self.setWindowTitle("Document cleaner")
        self.resize(1500, 900)
        self.path: Path | None = None
        self.document_revision = 0
        self.full_executor = ThreadPoolExecutor(max_workers=2)
        self.results: queue.SimpleQueue[tuple[str, int, tuple, object, Path | None]] = queue.SimpleQueue()
        self.export_executor = ThreadPoolExecutor(max_workers=1)
        self.export_results: queue.SimpleQueue[object] = queue.SimpleQueue()
        self.export_pending = False
        self.export_requested = False
        self.generation = 0
        self.full_pending = False
        self.requested_key: tuple | None = None
        self.upscaled_key: tuple | None = None
        self.upscaled_image: Image.Image | None = None
        self.paper_key: tuple | None = None
        self.paper_flat_key: tuple | None = None
        self.paper_flat: np.ndarray | None = None
        self.paper_samples: np.ndarray | None = None
        self.paper_pending = False
        self.clean_revision = -1
        self.spot_revision = -1
        self.current_index = 0
        self.requested_index: int | None = None
        self.fitted_stages = {0}
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.upscale = UpscaleStage()
        self.paper = PaperStage()
        self.clean = BrushStage("clean")
        self.spot = BrushStage("spot")
        for title, stage in zip(self.STAGES, (self.upscale, self.paper, self.clean, self.spot)):
            self.tabs.addTab(stage, title)
        self.export_button = QPushButton("Export finished page…")
        self.export_button.setObjectName("primaryExport")
        self.export_button.setToolTip("Export the finished image and optional mask layers")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_finished)
        self.tabs.setCornerWidget(self.export_button, Qt.Corner.TopRightCorner)
        self.setStyleSheet("""
            QPushButton#primaryExport { background: #1768c4; color: white;
                border: 1px solid #1459a8; border-radius: 5px;
                padding: 6px 13px; font-weight: 600; }
            QPushButton#primaryExport:hover { background: #0f58ad; }
            QPushButton#primaryExport:disabled { background: #b7c0cc;
                border-color: #b7c0cc; color: #f7f7f7; }
            QPushButton#applyUpscale { background: #1768c4; color: white;
                border: 1px solid #1459a8; border-radius: 5px;
                padding: 9px 13px; font-weight: 600; }
            QPushButton#applyUpscale:hover { background: #0f58ad; }
            QPushButton#applyUpscale:disabled { background: #b7c0cc;
                border-color: #b7c0cc; color: #f7f7f7; }
        """)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.upscale.settingsChanged.connect(self._settings_changed)
        self.upscale.applyRequested.connect(self.apply_upscale)
        self.paper.settingsChanged.connect(self._paper_settings_changed)
        self._build_menu()
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll)
        self.poll_timer.start(60)
        QApplication.instance().installEventFilter(self)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setMaximumWidth(160)
        self.busy.hide()
        self.statusBar().addPermanentWidget(self.busy)
        self.statusBar().showMessage("File > Open Image… to begin")
        if initial is not None:
            QTimer.singleShot(0, lambda: self.open_path(initial))

    def _action(self, menu, title: str, shortcut: str | None, callback) -> QAction:
        action = QAction(title, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(callback)
        menu.addAction(action)
        return action

    def _build_menu(self) -> None:
        files = self.menuBar().addMenu("&File")
        self._action(files, "Open Image…", "Ctrl+O", self.open_dialog)
        self._action(files, "Export Finished Page and Layers…", "Ctrl+E", self.export_finished)
        self._action(files, "Save Current Stage As…", "Ctrl+S", self.save_current)
        self._action(files, "Load Current Mask…", None, self.load_current_mask)
        files.addSeparator()
        self._action(files, "Quit", "Ctrl+Q", self.close)
        edit = self.menuBar().addMenu("&Edit")
        self._action(edit, "Undo Brush Stroke", "Ctrl+Z", self.undo)
        self._action(edit, "Invert / Restore Brush", "X", self.invert_brush)
        view = self.menuBar().addMenu("&View")
        for index, label in enumerate(self.STAGES):
            self._action(view, label, None, lambda checked=False, i=index: self.tabs.setCurrentIndex(i))
        view.addSeparator()
        self._action(view, "Zoom In", "Ctrl++", lambda: self.zoom(1.25))
        self._action(view, "Zoom Out", "Ctrl+-", lambda: self.zoom(1 / 1.25))
        self._action(view, "Fit Image", "F", self.fit_image)
        self._action(view, "Smaller Brush", "[", lambda: self.brush_delta(-5))
        self._action(view, "Larger Brush", "]", lambda: self.brush_delta(5))

    def _editor(self) -> BrushStage | None:
        return self.clean if self.tabs.currentIndex() == 2 else (
            self.spot if self.tabs.currentIndex() == 3 else None)

    def undo(self) -> None:
        editor = self._editor()
        if editor:
            editor.undo()

    def invert_brush(self) -> None:
        editor = self._editor()
        if editor:
            editor.invert.toggle()

    def brush_delta(self, amount: int) -> None:
        editor = self._editor()
        if editor:
            editor.brush.setValue(editor.brush.value() + amount)

    def _active_view(self) -> ImageCanvas:
        index = self.tabs.currentIndex()
        return (self.upscale.source_view, self.paper.after,
                self.clean.views[0], self.spot.views[0])[index]

    def zoom(self, factor: float) -> None:
        self._active_view().zoom(factor)

    def fit_image(self) -> None:
        index = self.tabs.currentIndex()
        if index == 1:
            self.paper.fit_views()
        elif index == 3:
            self.spot.fit_views()
        else:
            self._active_view().fit_image()

    def eventFilter(self, obj, event) -> bool:
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_Space:
            index = self.tabs.currentIndex()
            views = ([self.upscale.source_view, self.upscale.result_view] if index == 0
                     else [self.paper.before, self.paper.after] if index == 1
                     else self.clean.views if index == 2 else self.spot.views)
            down = event.type() == QEvent.Type.KeyPress
            for view in views:
                view.space_down = down
                view.setCursor(Qt.CursorShape.OpenHandCursor if down else Qt.CursorShape.ArrowCursor)
            return True
        return super().eventFilter(obj, event)

    def _settings_changed(self) -> None:
        self.statusBar().showMessage("Preview the settings, then click Apply to full page")

    def _paper_settings_changed(self) -> None:
        if self.paper.source is not None:
            self._prepare_paper()

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp *.jp2);;All files (*)")
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> bool:
        try:
            with Image.open(path) as image:
                source = ImageOps.exif_transpose(image).convert("RGB")
                source.load()
        except Exception as exc:
            QMessageBox.critical(self, "Could not open image", str(exc))
            return False
        if not self._confirm_replacement(self.clean) or not self._confirm_replacement(self.spot):
            return False
        self.document_revision += 1
        self.generation += 1
        self.requested_index = None
        self.export_requested = False
        self.path = path
        self.upscale.set_source(source)
        self.paper.set_source(None)
        self.clean.set_source(None)
        self.spot.set_source(None)
        self.upscaled_key = None
        self.upscaled_image = None
        self.paper_key = None
        self.paper_flat_key = None
        self.paper_flat = None
        self.paper_samples = None
        self.requested_key = None
        self.full_pending = False
        self.paper_pending = False
        self.busy.hide()
        self.clean_revision = -1
        self.spot_revision = -1
        self.fitted_stages = {0}
        self.setWindowTitle(f"Document cleaner — {path.name}")
        self.tabs.setCurrentIndex(0)
        self.export_button.setEnabled(not self.export_pending)
        self.statusBar().showMessage("Choose settings, inspect the floating preview, then click Apply to full page")
        return True

    def apply_upscale(self) -> None:
        if self.upscale.source is None or self.full_pending:
            return
        key = (self.document_revision, self.upscale.settings())
        self.requested_index = 1
        self.upscale.apply_button.setEnabled(False)
        if self.upscaled_key == key and self.upscaled_image is not None:
            self._prepare_paper()
            self.tabs.setCurrentIndex(1)
        else:
            self._start_full(key)

    def _confirm_replacement(self, stage: BrushStage) -> bool:
        if not stage.dirty:
            return True
        answer = QMessageBox.question(self, "Unsaved mask edits",
            "Save mask edits before replacing this stage?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        return stage.save(self) if answer == QMessageBox.StandardButton.Save else True

    def _start_full(self, key: tuple, save_target: Path | None = None) -> None:
        if self.upscale.source is None:
            return
        self.generation += 1
        generation = self.generation
        self.full_pending = True
        self.paper_pending = False
        self.paper_key = None
        if self.paper_flat_key != key:
            self.paper_flat_key = None
            self.paper_flat = None
            self.paper_samples = None
        self.busy.show()
        self.requested_key = key
        self.statusBar().showMessage("Processing the full upscaled page…")
        future = self.full_executor.submit(process_image, self.upscale.source.copy(), key[1])
        future.add_done_callback(lambda done: self.results.put(
            ("upscale", generation, key, done, save_target)))

    def _prepare_paper(self) -> bool:
        if self.upscale.source is None:
            return False
        key = (self.document_revision, self.upscale.settings())
        paper_key = (key, self.paper.ink_selection())
        if self.paper_key == paper_key and self.paper.source is not None:
            return True
        if self.upscaled_key == key and self.upscaled_image is not None:
            source = (self.paper.source if self.paper_flat_key == key and self.paper.source is not None
                      else np.asarray(self.upscaled_image.convert("RGB")))
            self._start_paper(key, source)
            return True
        self.statusBar().showMessage("Click Apply to full page in the Upscale stage")
        return False

    def _start_paper(self, key: tuple, rgb: np.ndarray) -> None:
        reselect = self.paper_flat_key == key and self.paper_flat is not None
        if reselect:
            self.paper.corrected = None
            self.paper.status.setText("Reprocessing print selection from cached paper estimate…")
        else:
            self.paper.set_source(rgb)
        select_ink = self.paper.ink_selection()
        self.paper_key = (key, select_ink)
        self.paper_pending = True
        self.busy.show()
        self.clean_revision = -1
        self.spot_revision = -1
        self.generation += 1
        generation = self.generation
        self.statusBar().showMessage("Whitening paper and removing residual texture…")
        if reselect:
            future = self.full_executor.submit(paper_select, self.paper_flat,
                                               self.paper_samples, select_ink)
            kind = "paper_reselect"
        else:
            future = self.full_executor.submit(paper_prepare, rgb.copy(), select_ink)
            kind = "paper_prepare"
        future.add_done_callback(lambda done: self.results.put(
            (kind, generation, key, done, None)))

    def _prepare_clean(self) -> bool:
        if not self._prepare_paper():
            return False
        if self.paper_pending:
            self.statusBar().showMessage("Paper correction is still running…")
            return False
        if self.paper.base is not None and self.paper.corrected is None and self.paper.white_timer.isActive():
            self.paper.white_timer.stop()
            self.paper._apply_white_point()
        if self.paper.corrected is None:
            return False
        if self.clean_revision == self.paper.revision and self.clean.source is not None:
            return True
        if not self._confirm_replacement(self.clean):
            return False
        self.clean.set_source(self.paper.corrected)
        self.clean_revision = self.paper.revision
        self.spot_revision = -1
        return True

    def _prepare_spot(self) -> bool:
        if not self._prepare_clean():
            return False
        if self.spot_revision == self.clean.revision and self.spot.source is not None:
            return True
        if not self._confirm_replacement(self.spot):
            return False
        cleaned = self.clean.result_rgb()
        if cleaned is None:
            return False
        self.spot.set_source(cleaned)
        self.spot_revision = self.clean.revision
        return True

    def export_finished(self) -> None:
        if self.export_pending or self.upscale.source is None:
            return
        if not self._prepare_spot():
            self.export_requested = self.full_pending or self.paper_pending
            if not self.export_requested:
                self.statusBar().showMessage("Finish the earlier stages before exporting")
            return
        self.export_requested = False
        assert self.spot.source is not None and self.spot.mask is not None
        folder = self.path.parent if self.path else Path.cwd()
        basename = f"{self.path.stem if self.path else 'document'}-finished"
        dialog = ExportDialog(folder, basename, self.spot.source, self.spot.mask, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder, basename, kinds = dialog.selection()
        paths = planned_paths(folder, basename, kinds)
        existing = [path.name for path in paths.values() if path.exists()]
        if existing and QMessageBox.question(
                self, "Replace existing files",
                f"Replace {len(existing)} existing file(s) in {folder}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                ) != QMessageBox.StandardButton.Yes:
            return
        self.export_pending = True
        self.export_button.setEnabled(False)
        self.busy.show()
        self.statusBar().showMessage(f"Exporting {len(paths)} file(s)…")
        source = self.spot.source.copy()
        assignment = self.spot.mask.copy()
        future = self.export_executor.submit(export_bundle, folder, basename,
                                             kinds, source, assignment)
        future.add_done_callback(self.export_results.put)

    def _tab_changed(self, index: int) -> None:
        if index == self.current_index:
            return
        ready = (self.upscale.source is not None if index == 0 else
                 self._prepare_paper() if index == 1 else
                 self._prepare_clean() if index == 2 else self._prepare_spot())
        if not ready:
            self.requested_index = index if self.full_pending or self.paper_pending else None
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(self.current_index)
            self.tabs.blockSignals(False)
            return
        self.current_index = index
        if index != 0:
            self.upscale.preview_window.hide()
        elif self.upscale.source is not None:
            self.upscale.show_preview()
        if self.requested_index == index or index == 0:
            self.requested_index = None
        if index not in self.fitted_stages:
            self.fitted_stages.add(index)
            QTimer.singleShot(0, self.fit_image)

    def _poll(self) -> None:
        while True:
            try:
                future = self.export_results.get_nowait()
            except queue.Empty:
                break
            self.export_pending = False
            self.export_button.setEnabled(self.upscale.source is not None)
            try:
                written = future.result()
            except Exception as exc:
                QMessageBox.critical(self, "Export failed", str(exc))
                self.statusBar().showMessage(f"Export failed: {exc}")
            else:
                self.statusBar().showMessage(
                    f"Exported {len(written)} file(s) to {written[0].parent}")
            if not self.full_pending and not self.paper_pending:
                self.busy.hide()
        while True:
            try:
                kind, generation, key, future, save_target = self.results.get_nowait()
            except queue.Empty:
                break
            if generation != self.generation or key[0] != self.document_revision:
                continue
            try:
                result = future.result()
            except Exception as exc:
                self.full_pending = False
                self.paper_pending = False
                self.upscale.apply_button.setEnabled(self.upscale.source is not None)
                self.statusBar().showMessage(f"Processing failed: {exc}")
                QMessageBox.critical(self, "Processing failed", str(exc))
                self.busy.hide()
                continue
            if kind == "upscale":
                self.full_pending = False
                self.upscale.apply_button.setEnabled(self.upscale.source is not None)
                _cleaned, enlarged, _report = result
                self.upscaled_key = key
                self.upscaled_image = enlarged
                if save_target is not None:
                    try:
                        enlarged.save(save_target)
                    except Exception as exc:
                        QMessageBox.critical(self, "Save failed", str(exc))
                    else:
                        self.statusBar().showMessage(f"Saved {save_target.name}")
                    self.busy.hide()
                elif key[1] == self.upscale.settings():
                    self._start_paper(key, np.asarray(enlarged.convert("RGB")))
                    if self.requested_index is not None:
                        self.tabs.setCurrentIndex(1)
                else:
                    self.requested_index = None
                    self.busy.hide()
                    self.statusBar().showMessage("Settings changed during processing — click Apply again")
            else:
                self.paper_pending = False
                if key[1] != self.upscale.settings():
                    self.paper_key = None
                    self.busy.hide()
                    if self.requested_index is not None or self.export_requested:
                        self._prepare_paper()
                    continue
                if kind == "paper_prepare":
                    flat, samples, selected = result
                    if flat.nbytes <= 120_000_000:
                        self.paper_flat_key = key
                        self.paper_flat = flat
                        self.paper_samples = samples
                    result = selected
                self.paper.set_corrected(result)
                self.statusBar().showMessage("Paper correction ready")
                self.busy.hide()
                if self.requested_index is not None:
                    target = self.requested_index
                    QTimer.singleShot(0, lambda i=target: self.tabs.setCurrentIndex(i))
                if self.export_requested:
                    QTimer.singleShot(0, self.export_finished)

    def save_current(self) -> None:
        index = self.tabs.currentIndex()
        if index == 0:
            if self.upscale.source is None:
                return
            default = f"{self.path.stem if self.path else 'document'}-upscaled.png"
            target, _ = QFileDialog.getSaveFileName(self, "Save upscaled image", default,
                                                     "PNG image (*.png)")
            if not target:
                return
            path = Path(target)
            if path.suffix.lower() != ".png":
                path = path.with_suffix(".png")
            key = (self.document_revision, self.upscale.settings())
            if self.upscaled_key == key and self.upscaled_image is not None:
                try:
                    self.upscaled_image.save(path)
                except Exception as exc:
                    QMessageBox.critical(self, "Save failed", str(exc))
                else:
                    self.statusBar().showMessage(f"Saved {path.name}")
            else:
                self._start_full(key, path)
        elif index == 1:
            if self.paper_pending:
                return
            if self.paper.base is not None and self.paper.corrected is None:
                self.paper.white_timer.stop()
                self.paper._apply_white_point()
            if self.paper.corrected is None:
                return
            default = f"{self.path.stem if self.path else 'document'}-paper-white.png"
            target, _ = QFileDialog.getSaveFileName(self, "Save corrected page", default,
                                                     "PNG image (*.png)")
            if target:
                path = Path(target)
                if path.suffix.lower() != ".png":
                    path = path.with_suffix(".png")
                try:
                    Image.fromarray(self.paper.corrected).save(path)
                except Exception as exc:
                    QMessageBox.critical(self, "Save failed", str(exc))
        else:
            (self.clean if index == 2 else self.spot).save(self)

    def load_current_mask(self) -> None:
        editor = self._editor()
        if editor and self._confirm_replacement(editor):
            editor.load_mask(self)

    def closeEvent(self, event) -> None:
        if self.export_pending:
            QMessageBox.information(self, "Export in progress",
                                    "Wait for the export to finish before closing.")
            event.ignore()
            return
        if not self._confirm_replacement(self.clean) or not self._confirm_replacement(self.spot):
            event.ignore()
            return
        self.upscale.shutdown()
        self.full_executor.shutdown(wait=False, cancel_futures=True)
        self.export_executor.shutdown(wait=False, cancel_futures=True)
        QApplication.instance().removeEventFilter(self)
        event.accept()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = DocumentCleanerQt(args.image)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

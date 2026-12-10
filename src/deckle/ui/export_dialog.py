"""The editor's export dialog: which files to write, and PDF styles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from deckle.export.files import EXPORT_KINDS, LAYER_KINDS, compose_final, planned_paths
from deckle.export.pdf import OMIT, RASTER, VECTOR, PdfOptions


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

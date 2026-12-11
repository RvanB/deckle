"""Library: browse a folder of scans and work on their filter stacks in batches.

Like darktable's lighttable or Adobe Bridge.  Each image keeps its stack,
and the result of each filter, in the folder's hidden .deckle folder.  Stacks are copied and pasted between images (all
steps or a chosen few), loaded from recipe files, and run in the background
to render result thumbnails or export files.  Double-clicking an image opens
it in the editor.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox,
                               QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QProgressBar, QPushButton,
                               QRadioButton, QScrollArea, QSlider, QSplitter, QVBoxLayout,
                               QWidget)

from deckle.export.files import EXPORT_KINDS, LAYER_KINDS, export_bundle, planned_paths
from deckle.export.pdf import OMIT, RASTER, VECTOR, PdfDocument, PdfOptions
from deckle.stack.pipeline import Canceled, load_image, run_recipe
from deckle.imaging.trace import TraceSettings
from deckle.ui import theme
from deckle.stack.recipe import (LABELS, RECIPE_SUFFIX, STORE_LOCK, Recipe, image_dpi,
                                 is_image, load_recipe, make_preview, paste_steps, preview_key,
                                 read_sidecar, save_recipe, write_sidecar)

THUMB = 320  # Size thumbnails are loaded at; the grid scales them down.
SIDECAR_LOCK = STORE_LOCK  # Guards read-modify-write of each image's .deckle folder.
EXPORT_LABELS = {
    "final": "Finished page (PNG)",
    "black_white": "Black-and-white layer (PNG)",
    "spot_color": "Spot-color layer (PNG)",
    "assignment": "Editable assignment mask (PNG)",
    "black_white_svg": "Black-and-white vector trace (SVG)",
    "spot_color_svg": "Spot-color vector trace (SVG)",
    "pdf": "Print PDF, one per image",
}


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


def square(pixmap: QPixmap) -> QPixmap:
    """Center a thumbnail on a transparent square, so every grid item has the
    same shape and captions line up under portrait and landscape pages."""
    side = max(pixmap.width(), pixmap.height())
    canvas = QPixmap(side, side)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.drawPixmap((side - pixmap.width()) // 2, (side - pixmap.height()) // 2, pixmap)
    painter.end()
    return canvas


def stack_summary(recipe: Recipe | None) -> str:
    """Rich text listing the steps, with hand edits marked."""
    if recipe is None or not recipe.steps:
        return "<i>No filters.</i>"
    lines = []
    for index, step in enumerate(recipe.steps, 1):
        line = f"{index}. {LABELS[step.kind]}"
        if step.kind == "crop" and step.settings.get("auto"):
            line += f" <span style='color:{theme.color('dim')}'>(detected per image)</span>"
        note = step.hand_edit_note()
        if note:
            line += f"<br><span style='color:{theme.color('warning')}'>&nbsp;&nbsp;⚠ {note}</span>"
        lines.append(line)
    return "<br>".join(lines)


def hand_edited(recipe: Recipe | None) -> bool:
    return recipe is not None and any(step.hand_edit_note() for step in recipe.steps)


class PasteDialog(QDialog):
    """Choose which steps to paste, and whether they replace or follow existing ones."""

    def __init__(self, recipe: Recipe, targets: int, parent: QWidget, title: str = "Paste stack"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>{title} onto {targets} image{'s' if targets != 1 else ''}</b>"))
        self.checks: list[QCheckBox] = []
        steps = QGroupBox("Steps")
        step_layout = QVBoxLayout(steps)
        any_note = False
        for index, step in enumerate(recipe.steps):
            check = QCheckBox(f"{index + 1}.  {LABELS[step.kind]}")
            check.setChecked(True)
            step_layout.addWidget(check)
            self.checks.append(check)
            note = step.hand_edit_note()
            if note:
                any_note = True
                label = QLabel(f"⚠ {note}")
                label.setWordWrap(True)
                label.setObjectName("warning")
                label.setContentsMargins(22, 0, 0, 0)
                step_layout.addWidget(label)
        layout.addWidget(steps)
        if any_note:
            explain = QLabel(
                "Steps marked ⚠ hold edits made on one particular image. They are pasted "
                "with the rest, so every image gets them. To do them per image instead, "
                "untick them here, paste, then add that filter to each image in the editor.")
            explain.setWordWrap(True)
            layout.addWidget(explain)
        self.replace_button = QRadioButton("Replace each image's stack")
        self.append_button = QRadioButton("Add after each image's own filters")
        self.replace_button.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.replace_button)
        group.addButton(self.append_button)
        layout.addWidget(self.replace_button)
        layout.addWidget(self.append_button)
        dpi = QLabel(f"Pixel sizes (median radius, deblur width, trace accuracy) are "
                     f"scaled from this stack's {recipe.dpi:.0f} DPI to each scan's DPI.")
        dpi.setWordWrap(True)
        dpi.setObjectName("note")
        layout.addWidget(dpi)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Paste")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def chosen(self) -> list[int]:
        return [index for index, check in enumerate(self.checks) if check.isChecked()]

    def append(self) -> bool:
        return self.append_button.isChecked()


class BatchExportDialog(QDialog):
    def __init__(self, folder: Path, count: int, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Export images")
        self.setMinimumWidth(540)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>Export {count} image{'s' if count != 1 else ''}</b>"))
        location = QGroupBox("Destination")
        form = QFormLayout(location)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        self.folder = QLineEdit(str(folder))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row_layout.addWidget(self.folder, 1)
        row_layout.addWidget(browse)
        form.addRow("Folder", row)
        self.pattern = QLineEdit("{name}-finished")
        self.pattern.setToolTip("{name} is the image's file name without its extension")
        form.addRow("File names", self.pattern)
        layout.addWidget(location)
        outputs = QGroupBox("Include")
        output_layout = QVBoxLayout(outputs)
        self.checks: dict[str, QCheckBox] = {}
        for kind in EXPORT_KINDS:
            check = QCheckBox(EXPORT_LABELS[kind])
            check.setChecked(kind == "final")
            output_layout.addWidget(check)
            self.checks[kind] = check
        note = QLabel("Layer files and SVG traces need Separate color as an image's last "
                      "filter; images without it skip them.")
        note.setWordWrap(True)
        output_layout.addWidget(note)
        layout.addWidget(outputs)
        pdf = QGroupBox("PDF")
        pdf_form = QFormLayout(pdf)
        self.styles: dict[str, QComboBox] = {}
        for key, label, default in (("black_white", "Black and white", VECTOR),
                                    ("spot_color", "Spot color", RASTER)):
            combo = QComboBox()
            for text, style in (("Vector", VECTOR), ("Raster", RASTER), ("Leave out", OMIT)):
                combo.addItem(text, style)
            combo.setCurrentIndex([VECTOR, RASTER, OMIT].index(default))
            pdf_form.addRow(label, combo)
            self.styles[key] = combo
        pdf_form.addRow(QLabel("Page size comes from each scan's DPI times its upscaling."))
        self.combine = QCheckBox("Also combine all pages into one PDF")
        self.combined_name = QLineEdit(f"{Path(folder).name or 'pages'}.pdf")
        pdf_form.addRow(self.combine)
        pdf_form.addRow("Combined file", self.combined_name)
        layout.addWidget(pdf)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def accept(self) -> None:
        if not self.folder.text().strip():
            QMessageBox.warning(self, "Check export options", "Choose a folder.")
            return
        if "{name}" not in self.pattern.text():
            QMessageBox.warning(self, "Check export options",
                                "File names must include {name} so images do not overwrite each other.")
            return
        if not self.kinds() and not self.combine.isChecked():
            QMessageBox.warning(self, "Check export options", "Choose at least one output.")
            return
        super().accept()

    def kinds(self) -> set[str]:
        return {kind for kind, check in self.checks.items() if check.isChecked()}

    def pdf_options(self) -> PdfOptions:
        return PdfOptions(black_white=self.styles["black_white"].currentData(),
                          spot_color=self.styles["spot_color"].currentData())

    def combined_path(self) -> Path | None:
        if not self.combine.isChecked():
            return None
        name = self.combined_name.text().strip() or "pages.pdf"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        return Path(self.folder.text()).expanduser() / name


def batch_names(paths: list[Path], pattern: str) -> dict[Path, str]:
    return {path: pattern.replace("{name}", path.stem) for path in paths}


def export_one(path: Path, folder: Path, basename: str, kinds: set[str], pdf: PdfOptions,
               document: PdfDocument | None, progress, canceled) -> tuple[list[Path], list[str]]:
    """Run an image's stack and write its files.  Returns paths and notes."""
    sidecar = read_sidecar(path)
    recipe = sidecar.recipe if sidecar else Recipe()
    before = recipe.key()
    rgb, dpi = load_image(path)
    if not recipe.steps:
        recipe = Recipe([], dpi)
    result = run_recipe(rgb, recipe, dpi, progress, canceled, store=path if recipe.steps else None)
    notes = [f"{path.name}: {note}" for note in result.notes]
    usable = set(kinds)
    if result.assignment is None and usable & LAYER_KINDS:
        usable -= LAYER_KINDS
        notes.append(f"{path.name}: no Separate color step, so layer files were skipped.")
    trace_settings = result.trace
    page_options = replace(pdf, dpi=result.dpi)
    rgb_out = result.spot_source if result.assignment is not None else result.final
    written = []
    if usable:
        written = export_bundle(folder, basename, usable, rgb_out, result.assignment,
                                result.final, trace_settings, page_options)
    if document is not None:
        document.add_page(rgb_out, result.assignment, page_options,
                          trace_settings or TraceSettings(), result.final)
    if recipe.steps:
        store_preview(path, recipe, result.final, before)
    return written, notes


def store_preview(path: Path, recipe: Recipe, final: np.ndarray, before_key: str | None = None) -> bool:
    """Save a result thumbnail, unless the stack changed while it was made."""
    with SIDECAR_LOCK:
        current = read_sidecar(path)
        if current is None:
            return False
        if before_key is not None and current.recipe.key() != before_key:
            return False
        write_sidecar(path, recipe, make_preview(recipe, path, final))
        return True


class LibraryView(QWidget):
    """The folder grid and its batch commands.

    host is the main window.  It provides stack_clipboard (a Recipe or None),
    flush_sidecar() to save the editor's pending edits first, and
    sidecars_changed(paths) to reload the editor when its image changed.
    """

    openRequested = Signal(Path)

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.folder: Path | None = None
        self.items: dict[Path, QListWidgetItem] = {}
        self.sources: dict[Path, np.ndarray] = {}
        self.thumb_generation = 0
        self.thumb_executor = ThreadPoolExecutor(max_workers=2)
        self.thumb_results: queue.SimpleQueue = queue.SimpleQueue()
        self.job_executor = ThreadPoolExecutor(max_workers=1)
        self.job_events: queue.SimpleQueue = queue.SimpleQueue()
        self.job_cancel = threading.Event()
        self.job_running = False
        self._build()
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll)
        self.poll_timer.start(80)

    # --- layout ---------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        header = QHBoxLayout()
        self.open_button = QPushButton("Open Folder…")
        self.open_button.clicked.connect(self.open_folder_dialog)
        header.addWidget(self.open_button)
        self.folder_label = QLabel("No folder open.")
        header.addWidget(self.folder_label, 1)
        header.addWidget(QLabel("Size"))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(96, THUMB)
        self.size_slider.setValue(180)
        self.size_slider.setFixedWidth(140)
        self.size_slider.valueChanged.connect(self._resize_icons)
        header.addWidget(self.size_slider)
        root.addLayout(header)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid.setMovement(QListWidget.Movement.Static)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setWordWrap(True)
        self.grid.setSpacing(8)
        self.grid.itemSelectionChanged.connect(self._selection_changed)
        self.grid.itemDoubleClicked.connect(
            lambda item: self.openRequested.emit(item.data(Qt.ItemDataRole.UserRole)))
        splitter.addWidget(self.grid)
        panel = QWidget()
        panel.setMinimumWidth(300)
        panel.setMaximumWidth(380)
        side = QVBoxLayout(panel)
        side.setContentsMargins(8, 0, 0, 0)
        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        side.addWidget(self.selection_label)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self.summary)
        side.addWidget(scroll, 1)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, tip, slot in (
                ("open", "Open in Editor", "Edit this image's stack (or double-click it)",
                 self.open_selected),
                ("copy", "Copy Stack", "Copy this image's filters, including hand edits",
                 self.copy_stack),
                ("paste", "Paste Stack…", "Paste the copied filters onto the selected images",
                 self.paste_stack),
                ("apply", "Apply Recipe File…", "Paste a saved recipe onto the selected images",
                 self.apply_recipe_file),
                ("save", "Save Stack as Recipe…", "Save this image's filters to a recipe file",
                 self.save_recipe_file),
                ("clear", "Clear Stack", "Remove all filters from the selected images",
                 self.clear_stacks),
                ("render", "Render Previews", "Run each selected image's stack to show its result",
                 self.render_selected),
                ("export", "Export…", "Run each selected image's stack and write files",
                 self.export_selected)):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            side.addWidget(button)
            self.buttons[key] = button
        self.buttons["export"].setObjectName("addFilter")
        self.job_label = QLabel()
        self.job_label.setWordWrap(True)
        side.addWidget(self.job_label)
        self.job_bar = QProgressBar()
        self.job_bar.hide()
        side.addWidget(self.job_bar)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.cancel_job)
        side.addWidget(self.cancel_button)
        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 1)
        root.addWidget(splitter, 1)
        self._resize_icons(self.size_slider.value())
        self._selection_changed()

    def _resize_icons(self, size: int) -> None:
        self.grid.setIconSize(QSize(size, size))
        # Room for the icon plus two caption lines (name, then stack status).
        line = self.grid.fontMetrics().lineSpacing()
        self.grid.setGridSize(QSize(size + 40, size + 3 * line + 16))

    # --- folder and thumbnails -------------------------------------------

    def open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open folder",
                                                  str(self.folder or Path.home()))
        if folder:
            self.open_folder(Path(folder))

    def open_folder(self, folder: Path) -> None:
        self.host.flush_sidecar()
        self.folder = folder
        self.thumb_generation += 1
        self.grid.clear()
        self.items.clear()
        self.sources.clear()
        paths = sorted((path for path in folder.iterdir() if is_image(path)),
                       key=lambda path: path.name.lower())
        self.folder_label.setText(f"<b>{folder.name}</b> · {len(paths)} image"
                                  f"{'s' if len(paths) != 1 else ''} · {folder}")
        placeholder = QPixmap(THUMB, THUMB)
        placeholder.fill(QColor(128, 128, 128, 40))
        for path in paths:
            # Two caption lines from the start, so the layout makes room for both.
            item = QListWidgetItem(QIcon(placeholder), f"{path.name}\nreading…")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(str(path))
            self.grid.addItem(item)
            self.items[path] = item
            self._queue_thumb(path, with_source=True)
        self._selection_changed()

    def _queue_thumb(self, path: Path, with_source: bool) -> None:
        generation = self.thumb_generation
        future = self.thumb_executor.submit(self._load_thumb, path, with_source)
        future.add_done_callback(lambda done: self.thumb_results.put((generation, path, done)))

    @staticmethod
    def _load_thumb(path: Path, with_source: bool):
        source = None
        if with_source:
            with Image.open(path) as image:
                image.draft("RGB", (THUMB, THUMB))
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((THUMB, THUMB))
                source = np.asarray(image).copy()
        with SIDECAR_LOCK:
            sidecar = read_sidecar(path)
        result = sidecar.preview_image(path) if sidecar else None
        return source, sidecar.recipe if sidecar else None, result

    def refresh(self, paths: list[Path] | None = None) -> None:
        """Re-read the stacks (and result thumbnails) of paths, or of every image."""
        for path in (paths if paths is not None else list(self.items)):
            if path in self.items:
                self._queue_thumb(path, with_source=path not in self.sources)

    def _show_thumb(self, path: Path, source, recipe: Recipe | None, result) -> None:
        item = self.items.get(path)
        if item is None:
            return
        if source is not None:
            self.sources[path] = source
        source = self.sources.get(path)
        item.setData(Qt.ItemDataRole.UserRole + 1, recipe)
        shown = result if result is not None else source
        if shown is not None:
            pixmap = to_pixmap(shown)
            if recipe is not None and recipe.steps and result is None:
                # Not rendered yet: show the scan, marked as such.
                painter = QPainter(pixmap)
                painter.fillRect(0, pixmap.height() - 26, pixmap.width(), 26, QColor(0, 0, 0, 150))
                painter.setPen(QColor("white"))
                painter.drawText(8, pixmap.height() - 8, "not rendered")
                painter.end()
            item.setIcon(QIcon(square(pixmap)))
        if recipe is None or not recipe.steps:
            status = "no filters"
        else:
            status = f"{len(recipe.steps)} filter{'s' if len(recipe.steps) != 1 else ''}"
            if hand_edited(recipe):
                status += " · ⚠ hand edits"
        item.setText(f"{path.name}\n{status}")
        if item.isSelected():
            self._selection_changed()

    # --- selection -------------------------------------------------------

    def selected_paths(self) -> list[Path]:
        rows = sorted(self.grid.row(item) for item in self.grid.selectedItems())
        return [self.grid.item(row).data(Qt.ItemDataRole.UserRole) for row in rows]

    def _recipe_of(self, path: Path) -> Recipe | None:
        item = self.items.get(path)
        return item.data(Qt.ItemDataRole.UserRole + 1) if item is not None else None

    def restyle(self) -> None:
        """Redraw text that carries theme colours (after a theme change)."""
        self._selection_changed()

    def _selection_changed(self) -> None:
        paths = self.selected_paths()
        single = len(paths) == 1
        has_stack = single and bool(self._recipe_of(paths[0]) and self._recipe_of(paths[0]).steps)
        if not paths:
            self.selection_label.setText("Select images to work on them together. "
                                         "Double-click one to edit it.")
            self.summary.setText("")
        elif single:
            self.selection_label.setText(f"<b>{paths[0].name}</b>")
            self.summary.setText(stack_summary(self._recipe_of(paths[0])))
        else:
            edited = sum(1 for path in paths if self._recipe_of(path) and self._recipe_of(path).steps)
            self.selection_label.setText(f"<b>{len(paths)} images selected</b> · "
                                         f"{edited} with filters")
            self.summary.setText("")
        busy = self.job_running
        self.buttons["open"].setEnabled(single)
        self.buttons["copy"].setEnabled(has_stack)
        self.buttons["save"].setEnabled(has_stack)
        clip = self.host.stack_clipboard
        self.buttons["paste"].setEnabled(bool(paths) and clip is not None and not busy)
        self.buttons["paste"].setText(f"Paste Stack ({len(clip.steps)} filters)…"
                                      if clip is not None else "Paste Stack…")
        for key in ("apply", "clear", "render", "export"):
            self.buttons[key].setEnabled(bool(paths) and not busy)

    def open_selected(self) -> None:
        paths = self.selected_paths()
        if len(paths) == 1:
            self.openRequested.emit(paths[0])

    # --- stack commands --------------------------------------------------

    def copy_stack(self) -> None:
        paths = self.selected_paths()
        if len(paths) != 1:
            return
        self.host.flush_sidecar()
        sidecar = read_sidecar(paths[0])
        if sidecar is None or not sidecar.recipe.steps:
            return
        recipe = sidecar.recipe
        for step in recipe.steps:
            step.origin = step.origin or paths[0].name
        self.host.stack_clipboard = recipe
        self.job_label.setText(f"Copied {len(recipe.steps)} filters from {paths[0].name}.")
        self._selection_changed()

    def paste_stack(self) -> None:
        if self.host.stack_clipboard is not None:
            self._paste(self.host.stack_clipboard, "Paste stack")

    def apply_recipe_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Apply recipe", str(self.folder or ""),
                                              f"Recipes (*{RECIPE_SUFFIX} *.json)")
        if not path:
            return
        try:
            recipe = load_recipe(Path(path))
        except Exception as error:
            QMessageBox.critical(self, "Could not read recipe", str(error))
            return
        self._paste(recipe, f"Apply {Path(path).name}")

    def _paste(self, recipe: Recipe, title: str) -> None:
        paths = self.selected_paths()
        if not paths or not recipe.steps:
            return
        dialog = PasteDialog(recipe, len(paths), self, title)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.chosen():
            return
        self.host.flush_sidecar()
        written = paste_onto(paths, recipe, dialog.chosen(), dialog.append())
        self.job_label.setText(f"Pasted {len(dialog.chosen())} filters onto {written} images. "
                               "Render Previews to see the results.")
        self._after_stack_change(paths)

    def save_recipe_file(self) -> None:
        paths = self.selected_paths()
        if len(paths) != 1:
            return
        self.host.flush_sidecar()
        sidecar = read_sidecar(paths[0])
        if sidecar is None or not sidecar.recipe.steps:
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Save recipe", str((self.folder or Path.home()) / f"{paths[0].stem}{RECIPE_SUFFIX}"),
            f"Recipes (*{RECIPE_SUFFIX})")
        if not target:
            return
        target_path = Path(target)
        if not target_path.name.endswith(RECIPE_SUFFIX):
            target_path = target_path.with_name(target_path.name.split(".")[0] + RECIPE_SUFFIX)
        recipe = sidecar.recipe
        for step in recipe.steps:
            step.origin = step.origin or paths[0].name
        save_recipe(target_path, recipe)
        self.job_label.setText(f"Saved recipe {target_path.name}.")

    def clear_stacks(self) -> None:
        paths = self.selected_paths()
        if not paths:
            return
        if QMessageBox.question(self, "Clear stacks",
                                f"Remove all filters from {len(paths)} image(s)? "
                                "Hand edits in those stacks are lost.",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                                ) != QMessageBox.StandardButton.Yes:
            return
        self.host.flush_sidecar()
        with SIDECAR_LOCK:
            for path in paths:
                write_sidecar(path, Recipe())
        self._after_stack_change(paths)

    def _after_stack_change(self, paths: list[Path]) -> None:
        self.refresh(paths)
        self.host.sidecars_changed(paths)

    # --- background jobs -------------------------------------------------

    def _start_job(self, title: str, work) -> None:
        self.host.flush_sidecar()
        self.job_cancel.clear()
        self.job_running = True
        self.job_bar.setRange(0, 0)
        self.job_bar.show()
        self.cancel_button.show()
        self.job_label.setText(f"{title}…")
        self._selection_changed()
        future = self.job_executor.submit(work)
        future.add_done_callback(lambda done: self.job_events.put(("done", done)))

    def _report(self, text: str, done: float, total: int) -> None:
        self.job_events.put(("progress", (text, done, total)))

    def cancel_job(self) -> None:
        self.job_cancel.set()
        self.job_label.setText("Canceling after the current step…")

    def render_selected(self) -> None:
        # The job reads each image's saved stack and skips those without
        # filters; the grid's copy may not have caught up with a paste yet.
        paths = self.selected_paths()
        if not paths:
            return
        self._start_job("Rendering previews", lambda: self._render(paths))

    def _render(self, paths: list[Path]):
        rendered = []
        for number, path in enumerate(paths):
            with SIDECAR_LOCK:
                sidecar = read_sidecar(path)
            if sidecar is None or not sidecar.recipe.steps:
                continue
            before = sidecar.recipe.key()
            rgb, dpi = load_image(path)
            result = run_recipe(rgb, sidecar.recipe, dpi, self._progress(number, len(paths), path),
                                self.job_cancel.is_set, store=path)
            if store_preview(path, sidecar.recipe, result.final, before):
                rendered.append(path)
                self.job_events.put(("changed", [path]))
        skipped = len(paths) - len(rendered)
        return (f"Rendered {len(rendered)} preview(s)." +
                (f" {skipped} image(s) without filters were skipped." if skipped else ""),
                rendered, [])

    def _progress(self, number: int, count: int, path: Path):
        def report(step: int, total: int, action: str) -> None:
            fraction = number + (step / total if total else 0)
            self._report(f"Image {number + 1} of {count}: {path.name}\n"
                         f"Step {step + 1} of {total}: {action}…", fraction, count)
        return report

    def export_selected(self) -> None:
        paths = self.selected_paths()
        if not paths:
            return
        dialog = BatchExportDialog((self.folder or paths[0].parent) / "cleaned", len(paths), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder = Path(dialog.folder.text()).expanduser()
        names = batch_names(paths, dialog.pattern.text())
        kinds = dialog.kinds()
        combined = dialog.combined_path()
        planned = [target for path in paths for target in planned_paths(folder, names[path], kinds).values()]
        if combined is not None:
            planned.append(combined)
        if len(set(planned)) != len(planned):
            QMessageBox.warning(self, "Check export options",
                                "Some images would be written to the same file name.")
            return
        existing = [target for target in planned if target.exists()]
        if existing and QMessageBox.question(
                self, "Replace existing files",
                f"Replace {len(existing)} existing file(s) in {folder}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                ) != QMessageBox.StandardButton.Yes:
            return
        options = dialog.pdf_options()
        self._start_job(f"Exporting {len(paths)} image(s)",
                        lambda: self._export(paths, folder, names, kinds, options, combined))

    def _export(self, paths, folder: Path, names, kinds, options, combined: Path | None):
        folder.mkdir(parents=True, exist_ok=True)
        document = PdfDocument(combined) if combined is not None else None
        written, notes = [], []
        try:
            for number, path in enumerate(paths):
                files, image_notes = export_one(path, folder, names[path], kinds, options, document,
                                                self._progress(number, len(paths), path),
                                                self.job_cancel.is_set)
                written += files
                notes += image_notes
                self.job_events.put(("changed", [path]))
            if document is not None:
                document.close()
                written.append(combined)
        except BaseException:
            if document is not None:
                document.abort()
            raise
        return (f"Exported {len(written)} file(s) for {len(paths)} image(s) to {folder.name}/.",
                written, notes)

    def _poll(self) -> None:
        while True:
            try:
                generation, path, future = self.thumb_results.get_nowait()
            except queue.Empty:
                break
            if generation != self.thumb_generation:
                continue
            try:
                source, recipe, result = future.result()
            except Exception as error:
                item = self.items.get(path)
                if item is not None:
                    item.setText(f"{path.name}\ncannot read: {error}")
                continue
            self._show_thumb(path, source, recipe, result)
        while True:
            try:
                kind, payload = self.job_events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                text, done, total = payload
                self.job_label.setText(text)
                self.job_bar.setRange(0, total * 100)
                self.job_bar.setValue(int(done * 100))
            elif kind == "changed":
                self._after_stack_change(payload)
            else:
                self._job_finished(payload)

    def _job_finished(self, future) -> None:
        self.job_running = False
        self.job_bar.hide()
        self.cancel_button.hide()
        try:
            summary, files, notes = future.result()
        except Canceled:
            self.job_label.setText("Canceled.")
        except Exception as error:
            self.job_label.setText("")
            QMessageBox.critical(self, "Batch failed", str(error))
        else:
            self.job_label.setText(summary + ("\n" + "\n".join(notes) if notes else ""))
            self.job_label.setToolTip("\n".join(str(path) for path in files))
        self._selection_changed()

    def shutdown(self) -> None:
        self.poll_timer.stop()
        self.job_cancel.set()
        self.thumb_executor.shutdown(wait=False, cancel_futures=True)
        self.job_executor.shutdown(wait=False, cancel_futures=True)


def paste_onto(paths: list[Path], recipe: Recipe, chosen: list[int], append: bool) -> int:
    """Write the pasted stack to each image's sidecar.  Returns how many were written."""
    count = 0
    with SIDECAR_LOCK:
        for path in paths:
            with Image.open(path) as image:
                dpi = image_dpi(image.info)
            existing = read_sidecar(path)
            stack = paste_steps(existing.recipe if existing else None, recipe, chosen, dpi, append)
            write_sidecar(path, stack)
            count += 1
    return count


__all__ = ["LibraryView", "PasteDialog", "BatchExportDialog", "paste_onto", "export_one",
           "store_preview", "stack_summary", "preview_key"]

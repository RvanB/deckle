"""Deckle: a document cleaner with an optional, reorderable filter stack."""

from __future__ import annotations

import queue
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame,
                               QGraphicsDropShadowEffect,
                               QHBoxLayout, QLabel, QMainWindow, QMenu,
                               QDialog, QInputDialog, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
                               QToolButton, QVBoxLayout, QWidget)

from deckle.ui.cards.brush import BrushStage
from deckle.ui.cards.processing import DeblurStage, DenoiseStage, UpscaleStage
from deckle.ui.export_dialog import ExportDialog
from deckle.ui.cards.paper import PaperStage
from deckle.ui import theme
from deckle.ui.canvas import labeled_view
from deckle.imaging.core import paper_prepare, paper_select, process_image, white_under_mask
from deckle.export.files import compose_final, export_bundle, planned_paths
from deckle.ui.cards.crop import CropStage
from deckle.ui.cards.median import MedianStage
from deckle.imaging.filters import deblur_image, denoise_image, straighten_crop
from deckle.ui.canvas import ComparisonCanvas, ImageCanvas
from deckle.ui.library import SIDECAR_LOCK, LibraryView, PasteDialog
from deckle.stack.pipeline import upscale_factor
from deckle.ui.cards.external import (ExternalStage, app_name, choose_app, find_apps, launch,
                                      remember_app, remembered_app, save_view_copy)
from deckle.stack.store import (paper_key, read_paper, read_stage, source_key, stage_keys,
                                write_paper, write_stage)
from deckle.stack.recipe import (DEFAULT_DPI, LABELS, RECIPE_SUFFIX, Recipe, Step, image_dpi,
                                 load_recipe, make_preview, paste_steps, preview_key,
                                 processing_settings, read_sidecar, save_recipe, store_dir,
                                 write_sidecar)


ACTIONS = {
    "crop": "Straightening and cropping",
    "denoise": "Removing noise",
    "median": "Applying the median filter",
    "deblur": "Deblurring the scan",
    "upscale": "Upscaling",
    "paper": "Correcting the paper color",
    "clean": "Removing specks",
    "spot": "Separating colors",
}
PROCESSING = frozenset(("denoise", "deblur", "upscale"))
# Filters with a settings() value and a static process(rgb, settings).
SIMPLE = frozenset(("crop", "median"))
CARD_WIDTH = 320
FINAL = "final"  # Comparison point that follows the end of the stack.


class ProgressPopup(QFrame):
    """Names the current step and shows progress while the stack runs.

    Drawn inside the window, floating over the bottom of the image area, so it
    moves with the window and can never fall behind it. Not QProgressDialog:
    that class starts a timer when it is created and shows itself after
    minimumDuration (4 s), even if nothing is running and hide() was called.
    """

    MARGIN = 24     # Gap between the panel and the bottom of the image area.

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.setObjectName("progressOverlay")
        self.setFixedWidth(380)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(6)
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        layout.addWidget(self.title)
        self.label = QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        layout.addWidget(self.bar)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 120))
        self.setGraphicsEffect(shadow)
        host.installEventFilter(self)
        self.hide()

    def setWindowTitle(self, title: str) -> None:
        self.title.setText(title)

    def windowTitle(self) -> str:
        return self.title.text()

    def showEvent(self, event) -> None:
        self._place()
        self.raise_()
        super().showEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._place()
        return False

    def _place(self) -> None:
        host = self.parentWidget()
        self.adjustSize()
        self.move((host.width() - self.width()) // 2,
                  max(0, host.height() - self.height() - self.MARGIN))

    def labelText(self) -> str:
        return self.label.text()

    def setLabelText(self, text: str) -> None:
        self.label.setText(text)

    def setRange(self, minimum: int, maximum: int) -> None:
        self.bar.setRange(minimum, maximum)

    def setValue(self, value: int) -> None:
        self.bar.setValue(value)

    def value(self) -> int:
        return self.bar.value()

    def maximum(self) -> int:
        return self.bar.maximum()


class FilterCard(QFrame):
    """One filter in the bottom strip: its name, order controls, and settings."""

    def __init__(self, body: QWidget):
        super().__init__()
        self.setObjectName("filterCard")
        self.setProperty("selected", False)
        self.setFixedWidth(CARD_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 6, 8)
        header = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        header.addWidget(self.title, 1)
        self.left_button = QToolButton()
        self.left_button.setText("◀")
        self.left_button.setToolTip("Move earlier in the stack")
        self.right_button = QToolButton()
        self.right_button.setText("▶")
        self.right_button.setToolTip("Move later in the stack")
        self.remove_button = QToolButton()
        self.remove_button.setText("✕")
        self.remove_button.setToolTip("Remove this filter")
        for button in (self.left_button, self.right_button, self.remove_button):
            button.setAutoRaise(True)
            header.addWidget(button)
        layout.addLayout(header)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

    def set_selected(self, selected: bool) -> None:
        if self.property("selected") == selected:
            return
        self.setProperty("selected", selected)
        self.style().unpolish(self)
        self.style().polish(self)


@dataclass(eq=False)
class FilterNode:
    ident: int
    kind: str
    widget: QWidget
    input_token: object = None
    output_token: object = None
    output: np.ndarray | None = None
    work_key: object = None
    pending: bool = False
    flat: np.ndarray | None = None
    samples: np.ndarray | None = None
    flat_input_token: object = None
    blocked_token: object = None
    card: FilterCard | None = None
    workspace: QWidget | None = None
    fitted: bool = False
    origin: str | None = None        # Image its saved hand edits were made on.
    origin_revision: int = 0         # Hint or mask revision when they were loaded.
    key_token: object = None         # Input token whose stage key an External edit has.


class MainWindow(QMainWindow):
    def __init__(self, initial: Path | None = None, autosave: bool = True):
        super().__init__()
        # Each image's stack is saved in its .deckle folder (see deckle.stack.recipe) as you work.
        self.autosave = autosave
        self.stack_clipboard: Recipe | None = None
        self.save_executor = ThreadPoolExecutor(max_workers=1)
        self.last_save = None
        self.save_generation = 0
        # Stage images are large: they are written on their own thread so
        # switching images only waits for the stack itself.
        self.stage_executor = ThreadPoolExecutor(max_workers=1)
        self.saved_state: object = None
        self.preview_source: tuple[object, np.ndarray] | None = None
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self._save_sidecar)
        self.setWindowTitle("Deckle")
        self.resize(1500, 900)
        self.path: Path | None = None
        self.source: np.ndarray | None = None
        self.source_dpi = DEFAULT_DPI
        self.document_revision = 0
        self.next_ident = 1
        self.nodes: list[FilterNode] = []
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.results: queue.SimpleQueue[tuple[int, object, object]] = queue.SimpleQueue()
        self.export_executor = ThreadPoolExecutor(max_workers=1)
        self.export_results: queue.SimpleQueue[object] = queue.SimpleQueue()
        self.export_pending = False
        self.export_waiting = False
        self.full_requested = False
        self.final_result: np.ndarray | None = None
        self.applied_signature: tuple | None = None
        self.failed_signature: tuple | None = None
        self.full_timer = QTimer(self)
        self.full_timer.setSingleShot(True)
        self.full_timer.timeout.connect(self.request_full_preview)

        self.selected_index = -1
        self.aligned_cache: tuple[object, np.ndarray] | None = None
        # Comparison points: None is the original, a node is that filter's
        # output, and FINAL follows whichever filter is last.
        self.compare_before: FilterNode | None = None
        self.compare_after: FilterNode | str | None = FINAL
        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.modes = QStackedWidget()
        self.library = LibraryView(self)
        self.library.openRequested.connect(self.open_path)
        self.modes.addWidget(self.library)
        self.modes.addWidget(self.vertical_splitter)
        self.setCentralWidget(self.modes)

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(6, 4, 6, 0)
        self.compare_button = QPushButton("Comparison")
        self.editor_button = QPushButton()
        self.view_group = QButtonGroup(self)
        for button in (self.compare_button, self.editor_button):
            button.setObjectName("modeButton")
            button.setCheckable(True)
            self.view_group.addButton(button)
            mode_row.addWidget(button)
        self.compare_button.setChecked(True)
        self.compare_button.setToolTip("Original and result of the whole stack")
        self.editor_button.setToolTip("Edit the selected filter on its input image")
        self.editor_button.hide()
        mode_row.addStretch()
        self.before_combo = QComboBox()
        self.after_combo = QComboBox()
        for combo in (self.before_combo, self.after_combo):
            combo.setMinimumWidth(190)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.before_combo.setToolTip("Image shown right of the divider")
        self.after_combo.setToolTip("Image shown left of the divider")
        mode_row.addWidget(QLabel("Before"))
        mode_row.addWidget(self.before_combo)
        mode_row.addSpacing(8)
        mode_row.addWidget(QLabel("After"))
        mode_row.addWidget(self.after_combo)
        mode_row.addSpacing(8)
        self.isolate_button = QPushButton("Selected filter only")
        self.isolate_button.setObjectName("modeButton")
        self.isolate_button.setCheckable(True)
        self.isolate_button.setToolTip(
            "Compare the selected filter's input with its output; follows the selection")
        mode_row.addWidget(self.isolate_button)
        self.before_combo.activated.connect(self._compare_choice_changed)
        self.after_combo.activated.connect(self._compare_choice_changed)
        self.isolate_button.toggled.connect(self._isolate_toggled)
        top_layout.addLayout(mode_row)
        self.top_pages = QStackedWidget()
        self.comparison_view = ComparisonCanvas()
        self.comparison_page = labeled_view("", self.comparison_view)
        self.comparison_title = self.comparison_page.findChild(QLabel)
        self.top_pages.addWidget(self.comparison_page)
        top_layout.addWidget(self.top_pages, 1)
        self.compare_button.clicked.connect(lambda: self._show_workspace(False))
        self.editor_button.clicked.connect(lambda: self._show_workspace(True))
        self.vertical_splitter.addWidget(top)

        self.filter_panel = QWidget()
        bottom = QHBoxLayout(self.filter_panel)
        bottom.setContentsMargins(8, 6, 8, 8)
        side = QVBoxLayout()
        title = QLabel("FILTERS")
        title.setObjectName("sectionTitle")
        side.addWidget(title)
        explain = QLabel("Each filter receives the result of the one to its left.")
        explain.setObjectName("note")
        explain.setWordWrap(True)
        side.addWidget(explain)
        self.add_button = QPushButton("+ Add filter")
        self.add_button.setObjectName("addFilter")
        menu = QMenu(self.add_button)
        for kind, label in LABELS.items():
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, k=kind: self.add_filter(k))
        self.add_button.setMenu(menu)
        self.add_button.setEnabled(False)
        side.addWidget(self.add_button)
        self.export_button = QPushButton("Export result…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_current)
        side.addWidget(self.export_button)
        self.note = QLabel()
        self.note.setObjectName("note")
        self.note.setWordWrap(True)
        side.addWidget(self.note)
        side.addStretch()
        side_widget = QWidget()
        side_widget.setFixedWidth(180)
        side.setContentsMargins(0, 0, 0, 0)
        side_widget.setLayout(side)
        bottom.addWidget(side_widget)

        self.strip_scroll = QScrollArea()
        self.strip_scroll.setObjectName("filterStrip")
        self.strip_scroll.setWidgetResizable(True)
        self.strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip = QWidget()
        self.strip.setObjectName("filterStripContents")
        self.strip_layout = QHBoxLayout(self.strip)
        self.strip_layout.setContentsMargins(4, 4, 4, 4)
        self.strip_layout.setSpacing(10)
        self.empty_label = QLabel("No filters yet. Open an image, then use + Add filter.\n"
                                  "Filters run left to right.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.strip_layout.addWidget(self.empty_label, 1)
        self.strip_layout.addStretch()
        self.strip_scroll.setWidget(self.strip)
        bottom.addWidget(self.strip_scroll, 1)
        self.vertical_splitter.addWidget(self.filter_panel)
        self.vertical_splitter.setStretchFactor(0, 3)
        self.vertical_splitter.setStretchFactor(1, 2)
        QTimer.singleShot(0, lambda: self.vertical_splitter.setSizes([580, 320]))
        self._build_menu()
        self._build_mode_bar()
        self.processing_dialog = ProgressPopup(top)
        self._rebuild_cards(-1)
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll)
        self.poll_timer.start(70)
        QApplication.instance().installEventFilter(self)
        if initial is not None and initial.is_dir():
            QTimer.singleShot(0, lambda: self.library.open_folder(initial))
        elif initial is not None:
            QTimer.singleShot(0, lambda: self.open_path(initial))
        else:
            self.show_library()

    def _action(self, menu, label: str, shortcut: str | None, callback) -> QAction:
        action = QAction(label, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(callback)
        menu.addAction(action)
        return action

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "Open Image…", "Ctrl+O", self.open_dialog)
        self._action(file_menu, "Open Folder…", "Ctrl+Shift+O", self.library.open_folder_dialog)
        self._action(file_menu, "Export Current Result…", "Ctrl+E", self.export_current)
        self._action(file_menu, "Open Shown Image In…", "Ctrl+Shift+E", self.open_shown_in_app)
        file_menu.addSeparator()
        self._action(file_menu, "Quit", "Ctrl+Q", self.close)
        edit = self.menuBar().addMenu("&Edit")
        self._action(edit, "Undo Brush Stroke", "Ctrl+Z", self.undo)
        self._action(edit, "Invert / Restore Brush", "X", self.invert_brush)
        self._action(edit, "Smaller Brush", "[", lambda: self.brush_delta(-5))
        self._action(edit, "Larger Brush", "]", lambda: self.brush_delta(5))
        self._action(edit, "Load Selected Mask…", None, self.load_mask)
        edit.addSeparator()
        self._action(edit, "Copy Stack", "Ctrl+Shift+C", self.copy_stack)
        self._action(edit, "Paste Stack…", "Ctrl+Shift+V", self.paste_stack)
        self._action(edit, "Save Stack as Recipe…", None, self.save_recipe_dialog)
        self._action(edit, "Apply Recipe File…", None, self.apply_recipe_dialog)
        view = self.menuBar().addMenu("&View")
        self._action(view, "Zoom In", "Ctrl++", lambda: self._active_view().zoom(1.25))
        self._action(view, "Zoom Out", "Ctrl+-", lambda: self._active_view().zoom(0.8))
        self._action(view, "Fit Image", "F", self.fit_image)
        view.addSeparator()
        self.library_action = self._action(view, "Library", "L", self.show_library)
        self.editor_action = self._action(view, "Editor", "D", self.show_editor)
        view.addSeparator()
        themes = view.addMenu("Theme")
        theme_group = QActionGroup(self)
        self.theme_actions: dict[str, QAction] = {}
        for name, label in theme.LABELS.items():
            action = self._action(themes, label, None, lambda checked=False, n=name: self.set_theme(n))
            action.setCheckable(True)
            action.setChecked(name == theme.current())
            theme_group.addAction(action)
            self.theme_actions[name] = action

    def set_theme(self, name: str) -> None:
        theme.apply(QApplication.instance(), name)
        theme.remember(name)
        self.theme_actions[name].setChecked(True)
        self.library.restyle()

    def _build_mode_bar(self) -> None:
        bar = self.addToolBar("Mode")
        bar.setMovable(False)
        group = QActionGroup(self)
        for action, tip in ((self.library_action, "Browse a folder and work on many images (L)"),
                            (self.editor_action, "Edit one image's filters (D)")):
            action.setCheckable(True)
            action.setToolTip(tip)
            group.addAction(action)
            bar.addAction(action)
        self.editor_action.setChecked(True)

    # --- modes ------------------------------------------------------------

    def in_library(self) -> bool:
        return self.modes.currentWidget() is self.library

    def show_library(self) -> None:
        self.flush_sidecar()
        self.processing_dialog.hide()
        if self.library.folder is None and self.path is not None:
            self.library.open_folder(self.path.parent)
        elif self.path is not None:
            self.library.refresh([self.path])
        self.modes.setCurrentWidget(self.library)
        self.library_action.setChecked(True)
        folder = self.library.folder
        self.setWindowTitle(f"Deckle — Library{f' — {folder.name}' if folder else ''}")

    def show_editor(self) -> None:
        self.modes.setCurrentWidget(self.vertical_splitter)
        self.editor_action.setChecked(True)
        self.setWindowTitle(f"Deckle — {self.path.name}" if self.path
                            else "Deckle")
        if self.full_requested and any(node.pending for node in self.nodes):
            self._set_processing(True)

    # --- the stack as data -------------------------------------------------

    def _node_step(self, node: FilterNode, with_images: bool = True) -> Step:
        stage, kind = node.widget, node.kind
        images: dict[str, np.ndarray] = {}
        revision = 0
        if kind in PROCESSING:
            settings = asdict(stage.settings())
        elif kind == "crop":
            angle, crop, trim = stage.settings()
            settings = {"angle": angle, "crop": list(crop) if crop is not None else None,
                        "trim": trim, "auto": stage.auto.isChecked()}
        elif kind == "median":
            settings = {"radius": stage.settings()}
        elif kind == "external":
            settings = stage.settings()
            revision = stage.revision
            if with_images and stage.overlay is not None:
                images["overlay"] = stage.overlay.copy()
        elif kind == "paper":
            settings = {"auto_ink": stage.ink_selection(), "white_point": stage.white_point.value()}
            revision = stage.hint_revision
            if with_images and stage.hints is not None and stage.hints.any():
                images["hints"] = stage.hints.copy()
        else:
            settings = {}
            if kind == "spot":
                trace = stage.trace_settings()
                settings = {"cutoff": getattr(stage, "applied_cutoff", stage.cutoff.value()),
                            "trace": {"edge": trace.edge, "accuracy": trace.accuracy,
                                      "min_area": trace.min_area,
                                      "layers": sorted(stage.trace_kinds())}}
            revision = stage.revision
            mask = (stage.mask if stage.mask is not None and stage.hand_edited
                    else stage.preset_mask)
            if with_images and mask is not None:
                images["mask"] = mask.copy()
        origin = None
        if images:
            # Hand edits keep the name of the image they were made on until
            # they are changed here.
            untouched = node.origin is not None and revision == node.origin_revision
            origin = node.origin if untouched else (self.path.name if self.path else None)
        return Step(kind, settings, images, origin)

    def current_recipe(self, with_images: bool = True) -> Recipe:
        return Recipe([self._node_step(node, with_images) for node in self.nodes], self.source_dpi)

    def _apply_step(self, node: FilterNode, step: Step) -> None:
        """Set a new filter's controls from a saved step."""
        stage, values = node.widget, step.settings
        if node.kind in PROCESSING:
            v = processing_settings(values)
            stage.jpeg_method.setCurrentText(v.jpeg_method)
            stage.strength.setValue(round(v.jpeg_strength))
            stage.mix.setValue(round(v.jpeg_mix * 100))
            stage.protect.setChecked(v.protect_ink)
            stage.factor.setCurrentText(str(v.factor))
            stage.interpolation.setCurrentText(v.interpolation)
            stage.correction.setChecked(v.interpolation_correction)
            stage.bilateral.setChecked(v.bilateral)
            stage.deblur.setChecked(v.deblur_scan)
            stage.blur.setValue(round(v.scan_blur * 100))
            stage.passes.setValue(int(v.scan_passes))
        elif node.kind == "crop":
            stage.set_state(float(values["angle"]), values.get("crop"),
                            bool(values.get("trim", True)), bool(values.get("auto")))
        elif node.kind == "median":
            stage.radius.setValue(int(values["radius"]))
        elif node.kind == "external":
            stage.load(values, step.images.get("overlay"))
            node.origin_revision = stage.revision
        elif node.kind == "paper":
            stage.auto_ink.setChecked(bool(values.get("auto_ink", True)))
            stage.white_point.setValue(int(values.get("white_point", 255)))
            hints = step.images.get("hints")
            if hints is not None:
                stage.hints = hints.copy()
                stage.hint_revision += 1
            node.origin_revision = stage.hint_revision
        else:
            if node.kind == "spot":
                stage.cutoff.blockSignals(True)
                stage.cutoff.setValue(int(values.get("cutoff", 25)))
                stage.cutoff_value.setText(f"{stage.cutoff.value()}%")
                stage.cutoff.blockSignals(False)
                stage.applied_cutoff = stage.cutoff.value()
                trace = values.get("trace", {})
                for kind, check in stage.trace_checks.items():
                    check.setChecked(kind in trace.get("layers", []))
                stage.trace_edge.setValue(round(float(trace.get("edge", 0.5)) * 100))
                stage.trace_accuracy.setValue(float(trace.get("accuracy", 0.2)))
                stage.trace_specks.setValue(round(float(trace.get("min_area", 2.0))))
            mask = step.images.get("mask")
            stage.preset_mask = mask.copy() if mask is not None else None
            node.origin_revision = 0
        node.origin = step.origin

    def _clear_nodes(self) -> None:
        for node in self.nodes:
            if hasattr(node.widget, "shutdown"):
                node.widget.shutdown()
            if node.workspace is not None:
                self.top_pages.removeWidget(node.workspace)
                node.workspace.deleteLater()
            self.strip_layout.removeWidget(node.card)
            node.card.deleteLater()
            node.widget.deleteLater()
        self.nodes = []
        self.selected_index = -1
        self.compare_before = None
        self.compare_after = FINAL

    def load_stack(self, recipe: Recipe) -> None:
        """Replace the filters with a saved stack, for the open image."""
        self._clear_nodes()
        for step in recipe.steps:
            self.selected_index = len(self.nodes) - 1
            self.add_filter(step.kind)
            self._apply_step(self.nodes[-1], step)
        self._rebuild_cards(-1)

    # --- saving each image's stack ----------------------------------------

    def _sidecar_state(self) -> object:
        steps = [(step.kind, step.settings) for step in
                 (self._node_step(node, with_images=False) for node in self.nodes)]
        return self.path, self._stack_signature(), repr(steps)

    def _save_sidecar(self, wait: bool = False) -> None:
        if not self.autosave or self.path is None:
            return
        state = self._sidecar_state()
        if state != self.saved_state:
            self.saved_state = state
            recipe = self.current_recipe()
            final = outputs = None
            if self.preview_source is not None and self.preview_source[0] == state[1]:
                final = self.preview_source[1]
                outputs = self._stage_outputs()
            self.save_generation += 1
            self.last_save = self.save_executor.submit(self._write_sidecar, self.path, recipe,
                                                       final, outputs, self.save_generation)
        if wait and self.last_save is not None:
            try:
                self.last_save.result()
            except Exception as error:
                self.note.setText(f"Could not save this image's filters: {error}")

    def _write_sidecar(self, path: Path, recipe: Recipe, final: np.ndarray | None,
                       outputs: list[tuple] | None = None, generation: int = 0) -> None:
        self._write_stack(path, recipe, final)
        if outputs is not None and recipe.steps:
            self.stage_executor.submit(self._write_stages, path, recipe, outputs, generation)

    @staticmethod
    def _write_stack(path: Path, recipe: Recipe, final: np.ndarray | None) -> None:
        with SIDECAR_LOCK:
            if final is not None:
                preview = make_preview(recipe, path, final)
            else:
                # Keep a result thumbnail made elsewhere if it still matches.
                existing = read_sidecar(path) if recipe.steps else None
                preview = (existing.preview if existing is not None and existing.preview and
                           existing.preview.get("key") == preview_key(recipe, path) else None)
            write_sidecar(path, recipe, preview)

    def flush_sidecar(self) -> None:
        """Save the open image's stack now and wait for it."""
        self.save_timer.stop()
        self._save_sidecar(wait=True)

    def sidecars_changed(self, paths: list[Path]) -> None:
        """The library rewrote these images' stacks; reload the open one."""
        if self.path is None or self.path not in paths or self.source is None:
            return
        try:
            sidecar = read_sidecar(self.path)
        except Exception as error:
            QMessageBox.warning(self, "Could not read filters", str(error))
            return
        self.full_timer.stop()
        self.full_requested = False
        self.load_stack(sidecar.recipe if sidecar else Recipe())
        self.saved_state = self._sidecar_state()

    # --- copy, paste, recipes ---------------------------------------------

    def copy_stack(self) -> None:
        if self.in_library():
            self.library.copy_stack()
            return
        if not self.nodes:
            return
        self.stack_clipboard = self.current_recipe()
        self.note.setText(f"Copied {len(self.nodes)} filters.")
        self.library._selection_changed()

    def paste_stack(self) -> None:
        if self.in_library():
            self.library.paste_stack()
        elif self.stack_clipboard is not None:
            self._paste_into_editor(self.stack_clipboard, "Paste stack")

    def _paste_into_editor(self, recipe: Recipe, title: str) -> None:
        if self.source is None or not recipe.steps:
            return
        dialog = PasteDialog(recipe, 1, self, title)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.chosen():
            return
        self.full_timer.stop()
        self.full_requested = False
        self.load_stack(paste_steps(self.current_recipe(), recipe, dialog.chosen(),
                                    self.source_dpi, dialog.append()))

    def save_recipe_dialog(self) -> None:
        if self.in_library():
            self.library.save_recipe_file()
            return
        if not self.nodes:
            return
        default = (self.path.parent / f"{self.path.stem}{RECIPE_SUFFIX}") if self.path else Path(RECIPE_SUFFIX)
        target, _ = QFileDialog.getSaveFileName(self, "Save recipe", str(default),
                                                f"Recipes (*{RECIPE_SUFFIX})")
        if not target:
            return
        path = Path(target)
        if not path.name.endswith(RECIPE_SUFFIX):
            path = path.with_name(path.name.split(".")[0] + RECIPE_SUFFIX)
        save_recipe(path, self.current_recipe())
        self.note.setText(f"Saved recipe {path.name}.")

    def apply_recipe_dialog(self) -> None:
        if self.in_library():
            self.library.apply_recipe_file()
            return
        if self.source is None:
            return
        target, _ = QFileDialog.getOpenFileName(self, "Apply recipe",
                                                str(self.path.parent) if self.path else "",
                                                f"Recipes (*{RECIPE_SUFFIX} *.json)")
        if not target:
            return
        try:
            recipe = load_recipe(Path(target))
        except Exception as error:
            QMessageBox.critical(self, "Could not read recipe", str(error))
            return
        self._paste_into_editor(recipe, f"Apply {Path(target).name}")
    def _stack_signature(self) -> tuple:
        settings = []
        for node in self.nodes:
            stage = node.widget
            if node.kind in PROCESSING:
                value = stage.settings()
            elif node.kind == "paper":
                value = (stage.ink_selection(), stage.white_point.value(), stage.hint_revision)
            elif node.kind == "spot":
                value = (stage.cutoff.value(), stage.revision)
            elif node.kind in SIMPLE:
                value = stage.settings()
            else:
                value = stage.revision
            settings.append((node.ident, node.kind, value))
        return self.document_revision, tuple(settings)

    def _schedule_full(self) -> None:
        if (self.source is not None and not self.full_requested and
                self._stack_signature() != self.failed_signature):
            self.full_timer.start(180)

    def _set_processing(self, active: bool) -> None:
        """Block edits and show the popup with the current step and progress."""
        exporting = self.export_pending
        self.filter_panel.setEnabled(not active)
        self.menuBar().setEnabled(not active)
        for node in self.nodes:
            if node.workspace is not None:
                node.workspace.setEnabled(not active)
        dialog = self.processing_dialog
        if active:
            step = next((i for i, node in enumerate(self.nodes) if node.pending), None)
            total = len(self.nodes)
            if step is None:
                dialog.setRange(0, 0)
                dialog.setLabelText("Applying filters to the full image…")
            else:
                dialog.setRange(0, total)
                dialog.setValue(step)
                dialog.setLabelText(f"Step {step + 1} of {total}: "
                                    f"{ACTIONS[self.nodes[step].kind]}…")
            dialog.setWindowTitle("Processing image")
            dialog.show()
        elif exporting:
            dialog.setRange(0, 0)
            dialog.setWindowTitle("Exporting")
            dialog.setLabelText("Writing files…")
            dialog.show()
        else:
            dialog.hide()

    def _rebuild_cards(self, selected: int) -> None:
        """Lay the cards out in stack order and select the node at index selected."""
        for node in self.nodes:
            self.strip_layout.removeWidget(node.card)
        for position, node in enumerate(self.nodes):
            self.strip_layout.insertWidget(position, node.card)
            node.card.show()
            node.card.title.setText(f"{position + 1}  {LABELS[node.kind]}")
            node.card.left_button.setEnabled(position > 0)
            node.card.right_button.setEnabled(position < len(self.nodes) - 1)
        self.empty_label.setVisible(not self.nodes)
        if self.compare_before not in self.nodes:
            self.compare_before = None
        if self.compare_after is not None and (
                self.compare_after not in self.nodes or self.compare_after is self.nodes[-1]):
            self.compare_after = FINAL
        self.select_filter(min(selected, len(self.nodes) - 1))
        self._schedule_full()

    def _selected_node(self) -> FilterNode | None:
        index = self.selected_index
        return self.nodes[index] if 0 <= index < len(self.nodes) else None

    def select_filter(self, index: int) -> None:
        """Select the filter at index in the stack, or nothing when index is -1."""
        self.selected_index = index if 0 <= index < len(self.nodes) else -1
        current = self._selected_node()
        for node in self.nodes:
            node.card.set_selected(node is current)
        self._sync_compare_choices()
        self._update_comparison()
        if current is None:
            self.editor_button.hide()
            self._show_workspace(False)
            return
        self._display_filter_input(self.selected_index)
        if isinstance(current.widget, BrushStage):
            current.widget.input_hint.setVisible(current.widget.source is None)
        self.strip_scroll.ensureWidgetVisible(current.card, 20, 0)
        if current.workspace is None:
            self.editor_button.hide()
            self._show_workspace(False)
        else:
            self.editor_button.setText(f"Edit {self.selected_index + 1} · {LABELS[current.kind]}")
            self.editor_button.show()
            self._show_workspace(True)

    def _show_workspace(self, editor: bool) -> None:
        node = self._selected_node()
        if editor and node is not None and node.workspace is not None:
            self.top_pages.setCurrentWidget(node.workspace)
            self.editor_button.setChecked(True)
            if not node.fitted and node.widget.source is not None:
                node.fitted = True
                QTimer.singleShot(0, node.widget.fit_views)
        else:
            self.top_pages.setCurrentWidget(self.comparison_page)
            self.compare_button.setChecked(True)

    def _card_for(self, widget) -> FilterCard | None:
        while widget is not None:
            if isinstance(widget, FilterCard):
                return widget
            widget = widget.parent()
        return None

    def _display_filter_input(self, index: int) -> None:
        if self.source is None or not 0 <= index < len(self.nodes):
            return
        node = self.nodes[index]
        if node.input_token is None and node.widget.source is not None:
            node.widget.set_source(None)
        if node.widget.source is not None:
            return
        if index == 0:
            rgb = self.source
            token = ("source", self.document_revision)
        elif self.nodes[index - 1].output is not None:
            previous = self.nodes[index - 1]
            rgb, token = previous.output, previous.output_token
        else:
            return
        if node.kind in PROCESSING:
            node.widget.set_source(Image.fromarray(rgb))
        else:
            node.widget.set_source(rgb)
        node.input_token = token

    def add_filter(self, kind: str) -> None:
        """Insert a filter after the selected one, or at the end of the stack."""
        if self.source is None or kind not in LABELS:
            return
        widget: QWidget
        if kind == "upscale":
            widget = UpscaleStage(split_filters=True, detached=True)
            widget.auto_show_preview = False
        elif kind == "denoise":
            widget = DenoiseStage(detached=True)
            widget.auto_show_preview = False
        elif kind == "deblur":
            widget = DeblurStage(detached=True)
            widget.auto_show_preview = False
        elif kind == "paper":
            widget = PaperStage(detached=True)
        elif kind == "crop":
            widget = CropStage()
        elif kind == "median":
            widget = MedianStage()
        elif kind == "external":
            widget = ExternalStage()
            widget.store = store_dir(self.path) if self.path is not None and self.autosave else None
        else:
            widget = BrushStage(kind, detached=True)
            widget.requires_full_preview = True
            widget.input_hint.setText("Preparing the full image before painting…")
        widget.setParent(self)
        widget.hide()
        node = FilterNode(self.next_ident, kind, widget)
        self.next_ident += 1
        if kind in PROCESSING:
            widget.settingsChanged.connect(lambda n=node: self._processing_changed(n))
            widget.preview_enabled = False
            widget.preview_button.hide()
            widget.apply_button.hide()
            widget.preview_description.setText("Changes update the full comparison above.")
        elif kind == "paper":
            node.workspace = widget.workspace
            widget.settingsChanged.connect(lambda n=node: self._paper_changed(n))
            widget.hintsChanged.connect(self._schedule_full)
            widget.white_point.valueChanged.connect(lambda _v, n=node: self._refresh_clip_overlay(n))
            widget.show_clipped.toggled.connect(lambda _v, n=node: self._refresh_clip_overlay(n))
            widget.white_point.valueChanged.connect(self._schedule_full)
            widget.white_timer.timeout.connect(
                lambda: QTimer.singleShot(0, self._paper_white_point_applied))
        elif kind == "crop":
            node.workspace = widget.workspace
            widget.settingsChanged.connect(self._schedule_full)
        elif kind in ("median", "external"):
            widget.settingsChanged.connect(self._schedule_full)
        else:
            node.workspace = widget.workspace
            if kind == "spot":
                widget.apply_cutoff_button.hide()
                widget.applied_cutoff = widget.cutoff.value()
                widget.cutoff_timer = QTimer(widget)
                widget.cutoff_timer.setSingleShot(True)
                widget.cutoff_timer.timeout.connect(lambda w=widget: self._apply_spot_cutoff(w))
                widget.cutoff.valueChanged.connect(lambda _value, w=widget: w.cutoff_timer.start(120))
                widget.cutoff.valueChanged.connect(self._schedule_full)
        node.card = FilterCard(widget.controls)
        node.card.left_button.clicked.connect(lambda _c=False, n=node: self._move_node(n, -1))
        node.card.right_button.clicked.connect(lambda _c=False, n=node: self._move_node(n, 1))
        node.card.remove_button.clicked.connect(lambda _c=False, n=node: self._remove_node(n))
        if node.workspace is not None:
            self.top_pages.addWidget(node.workspace)
        insert_at = self.selected_index + 1 if self.selected_index >= 0 else len(self.nodes)
        self.nodes.insert(insert_at, node)
        self._rebuild_cards(insert_at)

    def _confirm_mask_reset(self, nodes: list[FilterNode]) -> bool:
        dirty = [node for node in nodes if isinstance(node.widget, BrushStage)
                 and node.widget.dirty]
        if not dirty:
            return True
        answer = QMessageBox.question(
            self, "Edited masks", "Changing this filter stack will reset edited masks. Save them first?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            for node in dirty:
                if not node.widget.save(self):
                    return False
        for node in dirty:
            node.widget.dirty = False
        return True

    def _move_node(self, node: FilterNode, direction: int) -> None:
        if node in self.nodes:
            self.select_filter(self.nodes.index(node))
            self.move_filter(direction)

    def _remove_node(self, node: FilterNode) -> None:
        if node in self.nodes:
            self.select_filter(self.nodes.index(node))
            self.remove_filter()

    def move_filter(self, direction: int) -> None:
        """Move the selected filter earlier (-1) or later (+1) in the stack."""
        index = self.selected_index
        destination = index + direction
        if not (0 <= index < len(self.nodes) and 0 <= destination < len(self.nodes)):
            return
        if not self._confirm_mask_reset(self.nodes[min(index, destination):]):
            return
        self.nodes[index], self.nodes[destination] = self.nodes[destination], self.nodes[index]
        for node in self.nodes[min(index, destination):]:
            node.input_token = None
            node.output = None
            node.output_token = None
            node.work_key = None
            node.pending = False
        self._rebuild_cards(destination)

    def remove_filter(self) -> None:
        index = self.selected_index
        if not 0 <= index < len(self.nodes):
            return
        if not self._confirm_mask_reset(self.nodes[index:]):
            return
        node = self.nodes.pop(index)
        if self.compare_before is node:
            self.compare_before = None
        if self.compare_after is node:
            self.compare_after = FINAL
        if hasattr(node.widget, "shutdown"):
            node.widget.shutdown()
        if node.workspace is not None:
            self.top_pages.removeWidget(node.workspace)
            node.workspace.deleteLater()
        self.strip_layout.removeWidget(node.card)
        node.card.deleteLater()
        node.widget.deleteLater()
        for later in self.nodes[index:]:
            later.input_token = None
            later.output = None
            later.output_token = None
            later.work_key = None
            later.pending = False
        self._rebuild_cards(min(index, len(self.nodes) - 1))

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp *.jp2);;All files (*)")
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> bool:
        """Open an image in the editor with its saved filters (none if it has none)."""
        try:
            with Image.open(path) as image:
                source = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
                dpi = image_dpi(image.info)
        except Exception as error:
            QMessageBox.critical(self, "Could not open image", str(error))
            return False
        try:
            sidecar = read_sidecar(path)
        except Exception as error:
            QMessageBox.warning(self, "Could not read saved filters",
                                f"{path.name}'s filter file could not be read, so it opens "
                                f"without filters.\n\n{error}")
            sidecar = None
        # The previous image's edits are in its own file, so nothing is lost.
        self.flush_sidecar()
        for node in self.nodes:
            if isinstance(node.widget, BrushStage):
                node.widget.dirty = False
        self.document_revision += 1
        self.full_timer.stop()
        self.full_requested = False
        self._clear_nodes()
        self.path = path
        self.source = source
        self.source_dpi = dpi
        self.comparison_view.set_comparison(source, source)
        self.final_result = None
        self.applied_signature = None
        self.failed_signature = None
        self.preview_source = None
        self.add_button.setEnabled(True)
        self.export_button.setEnabled(True)
        self.export_waiting = False
        self._set_processing(False)
        self.aligned_cache = None
        self.note.clear()
        self.load_stack(sidecar.recipe if sidecar else Recipe([], dpi))
        if sidecar is not None and sidecar.recipe.dpi != dpi:
            self.source_dpi = dpi
        self.saved_state = self._sidecar_state()
        self.show_editor()
        self.select_filter(-1)
        self._schedule_full()
        return True

    def _processing_changed(self, node: FilterNode) -> None:
        self._schedule_full()

    def _paper_changed(self, node: FilterNode) -> None:
        self._schedule_full()

    def _paper_white_point_applied(self) -> None:
        self._schedule_full()
        if self.full_requested:
            self._continue_full_preview()

    def _apply_spot_cutoff(self, stage: BrushStage) -> None:
        if stage not in [node.widget for node in self.nodes] or stage.source is None:
            return
        revision = stage.revision
        stage.apply_cutoff()
        if stage.revision == revision:
            stage.cutoff.blockSignals(True)
            stage.cutoff.setValue(stage.applied_cutoff)
            stage.cutoff.blockSignals(False)
        else:
            stage.applied_cutoff = stage.cutoff.value()
            stage.dirty = False
        self._schedule_full()

    def _evaluate_to(self, last_index: int) -> tuple[np.ndarray, object] | None:
        if self.source is None:
            return None
        rgb = self.source
        token: object = ("source", self.document_revision)
        for node in self.nodes[:last_index + 1]:
            evaluated = self._evaluate_node(node, rgb, token)
            if evaluated is None:
                return None
            rgb, token = evaluated
        return rgb, token

    def _evaluate_node(self, node: FilterNode, rgb: np.ndarray,
                       token: object) -> tuple[np.ndarray, object] | None:
        stage = node.widget
        if node.input_token != token:
            if node.blocked_token == token:
                return None
            if isinstance(stage, BrushStage) and stage.dirty:
                self._set_processing(False)
                if not self._confirm_mask_reset([node]):
                    node.blocked_token = token
                    return None
            node.input_token = token
            node.output = None
            node.output_token = None
            node.work_key = None
            node.pending = False
            node.blocked_token = None
            if node.kind in PROCESSING:
                stage.set_source(Image.fromarray(rgb))
                if self._selected_node() is not node:
                    stage.preview_window.hide()
            else:
                stage.set_source(rgb)

        if node.kind == "external":
            if node.key_token != token:   # To tell whether the edit was made on this input.
                stage.set_input_key(self._input_key(node))
                node.key_token = token
            output_token = (node.ident, token, stage.revision)
            if node.output_token != output_token:
                node.output = stage.output()
                node.output_token = output_token
            return node.output, output_token

        if node.kind in PROCESSING:
            key = (token, stage.settings())
            if node.output is not None and node.output_token == (node.ident, key):
                return node.output, node.output_token
            if self.full_requested and not node.pending:
                node.work_key = key
                node.pending = True
                future = self.executor.submit(self._process_full, node.kind,
                                              Image.fromarray(rgb), key[1],
                                              self._stored_stage(node))
                future.add_done_callback(lambda done, ident=node.ident, k=key:
                                         self.results.put((ident, k, done)))
            return None

        if node.kind in SIMPLE:
            key = (token, stage.settings())
            if node.output is not None and node.output_token == (node.ident, key):
                return node.output, node.output_token
            if self.full_requested and not node.pending:
                node.work_key = key
                node.pending = True
                future = self.executor.submit(self._process_simple, type(stage).process,
                                              rgb, key[1], self._stored_stage(node))
                future.add_done_callback(lambda done, ident=node.ident, k=key:
                                         self.results.put((ident, k, done)))
            return None

        if node.kind == "paper":
            key = (token, stage.ink_selection())
            if node.work_key != key:
                if not self.full_requested:
                    return None
                node.work_key = key
                node.pending = True
                stage.corrected = None
                use_flat = node.flat_input_token == token and node.flat is not None
                if use_flat:
                    future = self.executor.submit(paper_select, node.flat, node.samples,
                                                  stage.ink_selection())
                else:
                    future = self.executor.submit(self._prepare_paper, rgb.copy(),
                                                  stage.ink_selection(),
                                                  self._stored_paper(node))
                future.add_done_callback(lambda done, ident=node.ident, k=key:
                                         self.results.put((ident, k, done)))
                return None
            if node.pending or stage.corrected is None:
                return None
            output_token = (node.ident, key, stage.revision)
            if node.output_token != output_token:
                node.output = stage.corrected
                node.output_token = output_token
            return node.output, output_token

        output_token = (node.ident, token, stage.revision)
        if node.output_token != output_token:
            if self.full_requested:
                key = (token, stage.revision)
                if not node.pending:
                    node.work_key = key
                    node.pending = True
                    future = self.executor.submit(self._process_brush, node.kind,
                                                  stage.source.copy(), stage.mask.copy())
                    future.add_done_callback(lambda done, ident=node.ident, k=key:
                                             self.results.put((ident, k, done)))
                return None
            node.output = (stage.result_rgb() if node.kind == "clean" else
                           compose_final(stage.source, stage.mask))
            node.output_token = output_token
        return node.output, output_token

    # --- stage results kept in .deckle (see deckle.stack.store) ------------

    def _stage_keys(self, last: int) -> list[str] | None:
        if self.path is None or not self.autosave:
            return None
        recipe = Recipe([self._node_step(n) for n in self.nodes[:last + 1]], self.source_dpi)
        try:
            return stage_keys(recipe, self.path)
        except OSError:
            return None

    def _stored_stage(self, node: FilterNode) -> tuple | None:
        """Where a stored result for node's current input and settings would be."""
        index = self.nodes.index(node)
        keys = self._stage_keys(index)
        return None if keys is None else (self.path, index, node.kind, keys[index])

    def _input_key(self, node: FilterNode) -> str | None:
        """Stage key of the image going into node."""
        index = self.nodes.index(node)
        keys = self._stage_keys(index - 1)
        if keys is None:
            return None
        return keys[index - 1] if index else source_key(self.path)

    def _stored_paper(self, node: FilterNode) -> tuple | None:
        index = self.nodes.index(node)
        keys = self._stage_keys(index - 1)
        if keys is None:
            return None
        before = keys[index - 1] if index else source_key(self.path)
        return self.path, index, paper_key(before, node.widget.ink_selection())

    @staticmethod
    def _process_simple(process, rgb: np.ndarray, settings, stored: tuple | None):
        hit = read_stage(*stored) if stored is not None else None
        return hit[0] if hit is not None else process(rgb, settings)

    @staticmethod
    def _prepare_paper(rgb: np.ndarray, select_ink: bool, stored: tuple | None):
        hit = read_paper(*stored) if stored is not None else None
        return hit if hit is not None else paper_prepare(rgb, select_ink)

    def _stage_outputs(self) -> list[tuple] | None:
        """Each filter's current result and Correct paper's estimate, to store."""
        outputs = []
        for node in self.nodes:
            if node.output is None:
                return None
            paper, extra = None, {}
            if node.kind == "paper" and node.flat is not None and node.widget.selected is not None:
                paper = (node.flat, node.samples, node.widget.selected)
            elif node.kind == "crop":
                extra = {"angle": node.widget.angle.value(),
                         "found": "No text lines" not in node.widget.detect_status.text()}
            outputs.append((node.output, paper, extra))
        return outputs

    def _write_stages(self, path: Path, recipe: Recipe, outputs: list[tuple],
                      generation: int) -> None:
        keys = stage_keys(recipe, path)
        for index, (step, key, (output, paper, extra)) in enumerate(
                zip(recipe.steps, keys, outputs)):
            if generation != self.save_generation:
                return  # A newer save will store newer results.
            write_stage(path, index, step.kind, key, output, **extra)
            if paper is not None:
                before = keys[index - 1] if index else source_key(path)
                write_paper(path, index, paper_key(before, step.settings.get("auto_ink", True)),
                            *paper)

    @staticmethod
    def _process_full(kind: str, image: Image.Image, settings, stored: tuple | None = None):
        hit = read_stage(*stored) if stored is not None else None
        if hit is not None:
            return None, Image.fromarray(hit[0]), {}
        if kind == "upscale":
            return process_image(image, settings)
        if kind == "denoise":
            return None, denoise_image(image, settings), {}
        return None, deblur_image(image, settings), {}

    @staticmethod
    def _process_brush(kind: str, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if kind == "clean":
            return white_under_mask(rgb, mask)
        return compose_final(rgb, mask)

    def request_full_preview(self) -> None:
        if self.source is None or self.full_requested:
            return
        self.full_timer.stop()
        self.full_requested = True
        self._continue_full_preview()

    def _continue_full_preview(self) -> None:
        if not self.full_requested:
            return
        evaluated = self._evaluate_to(len(self.nodes) - 1)
        if evaluated is None:
            if any(node.pending for node in self.nodes):
                self._set_processing(True)
            elif any(node.blocked_token is not None for node in self.nodes):
                self.full_requested = False
                self.failed_signature = self._stack_signature()
                self._set_processing(False)
                self.note.setText("Image update canceled; the edited mask was kept.")
            return
        final, _token = evaluated
        self.full_requested = False
        self._set_processing(False)
        self.final_result = final
        self.applied_signature = self._stack_signature()
        if self.nodes:
            # Save a result thumbnail for the library with the stack.
            self.preview_source = (self.applied_signature, final)
            self.saved_state = None
            self.save_timer.start(300)
        self.failed_signature = None
        self._update_comparison(force=True)
        if self.export_waiting:
            self.export_waiting = False
            self._show_export_dialog(final)

    # --- comparison -----------------------------------------------------

    def _point_name(self, index: int) -> str:
        if index < 0:
            return "Original"
        return f"{index + 1} · {LABELS[self.nodes[index].kind]}"

    def _comparison_points(self) -> tuple[int, int]:
        """Stack positions compared: -1 is the original, i is the output of filter i."""
        selected = self._selected_node()
        if self.isolate_button.isChecked() and selected is not None:
            return self.selected_index - 1, self.selected_index
        before = self.nodes.index(self.compare_before) if self.compare_before else -1
        if self.compare_after is FINAL:
            after = len(self.nodes) - 1
        elif self.compare_after is None:
            after = -1
        else:
            after = self.nodes.index(self.compare_after)
        return before, after

    def _sync_compare_choices(self) -> None:
        before, after = self._comparison_points()
        last = len(self.nodes) - 1
        for combo, chosen in ((self.before_combo, before), (self.after_combo, after)):
            combo.blockSignals(True)
            combo.clear()
            for index in range(-1, len(self.nodes)):
                name = self._point_name(index)
                if combo is self.after_combo and index == last and index >= 0:
                    name += " (final)"
                combo.addItem(name, index)
            combo.setCurrentIndex(chosen + 1)
            combo.setEnabled(not self.isolate_button.isChecked() or self._selected_node() is None)
            combo.blockSignals(False)
        self.comparison_title.setText(
            f"<b>{self._point_name(after)}</b>  ← drag divider →  "
            f"<b>{self._point_name(before)}</b> · drag image to pan · wheel to zoom")

    def _compare_choice_changed(self, _row: int = 0) -> None:
        before = self.before_combo.currentData()
        after = self.after_combo.currentData()
        self.compare_before = self.nodes[before] if before is not None and before >= 0 else None
        last = len(self.nodes) - 1
        if after is None or after == last:
            self.compare_after = FINAL
        elif after < 0:
            self.compare_after = None
        else:
            self.compare_after = self.nodes[after]
        self._sync_compare_choices()
        self._update_comparison()
        self._show_workspace(False)

    def _isolate_toggled(self, _checked: bool) -> None:
        self._sync_compare_choices()
        self._update_comparison()
        if self.top_pages.currentWidget() is not self.comparison_page:
            self._show_workspace(False)

    def _image_at(self, index: int) -> tuple[np.ndarray, object] | None:
        if index < 0:
            return self.source, ("source", self.document_revision)
        node = self.nodes[index]
        if node.output is None:
            return None
        return node.output, node.output_token

    def _aligned_before(self, before: int, after: int, image: np.ndarray,
                        token: object) -> np.ndarray:
        """Apply the crop filters between the two points to the before image.

        Crop settings are resolution-independent, so this lines the before
        image up with the after image even when other filters upscale it.
        """
        if before >= after:
            return image
        geometry = tuple(node.widget.settings() for node in self.nodes[before + 1:after + 1]
                         if node.kind == "crop")
        if not geometry:
            return image
        key = (token, geometry)
        if self.aligned_cache is None or self.aligned_cache[0] != key:
            for settings in geometry:
                image = straighten_crop(image, *settings)
            self.aligned_cache = (key, image)
        return self.aligned_cache[1]

    def _update_comparison(self, force: bool = False) -> None:
        """Show the chosen before and after images once the stack is current."""
        if self.source is None:
            return
        if not force and self.applied_signature != self._stack_signature():
            return  # The comparison refreshes when processing finishes.
        before, after = self._comparison_points()
        shown_before = self._image_at(before)
        shown_after = self._image_at(after)
        if shown_before is None or shown_after is None:
            return
        before_image = self._aligned_before(before, after, *shown_before)
        after_image, mode = shown_after[0], "source"
        node = self.nodes[after] if after >= 0 else None
        if node is not None and node.kind == "paper" and node.widget.base is not None:
            # Show the unclipped paper result so the white point previews live.
            after_image, mode = node.widget.base, "white_clip"
        self.comparison_view.set_comparison(before_image, after_image, mode)
        if mode == "white_clip":
            self._refresh_clip_overlay(node)

    def _refresh_clip_overlay(self, node: FilterNode) -> None:
        item = self.comparison_view.item
        if item is None or item.mode != "white_clip":
            return
        _before, after = self._comparison_points()
        if 0 <= after < len(self.nodes) and self.nodes[after] is node:
            item.set_white_clip(node.widget.white_point.value(),
                                node.widget.show_clipped.isChecked())

    def _poll(self) -> None:
        changed = False
        while True:
            try:
                ident, key, future = self.results.get_nowait()
            except queue.Empty:
                break
            node = next((item for item in self.nodes if item.ident == ident), None)
            if node is None or node.work_key != key:
                continue
            node.pending = False
            try:
                result = future.result()
            except Exception as error:
                QMessageBox.critical(self, "Filter failed", str(error))
                self.full_requested = False
                self.export_waiting = False
                self.failed_signature = self._stack_signature()
                self._set_processing(False)
                continue
            if node.kind in PROCESSING:
                _cleaned, enlarged, _report = result
                node.output = np.asarray(enlarged.convert("RGB"))
                node.output_token = (node.ident, key)
            elif node.kind in SIMPLE:
                node.output = result
                node.output_token = (node.ident, key)
            elif node.kind == "paper":
                if isinstance(result, tuple):
                    flat, samples, corrected = result
                    if flat.nbytes <= 120_000_000:
                        node.flat = flat
                        node.samples = samples
                        node.flat_input_token = node.input_token
                else:
                    flat, corrected = node.flat, result
                node.widget.set_corrected(corrected, flat)
                node.output = node.widget.corrected
                node.output_token = (node.ident, key, node.widget.revision)
            else:
                node.output = result
                node.output_token = (node.ident, *key)
            changed = True
        while True:
            try:
                future = self.export_results.get_nowait()
            except queue.Empty:
                break
            self.export_pending = False
            self.export_button.setEnabled(self.source is not None)
            try:
                paths = future.result()
            except Exception as error:
                self.note.clear()
                QMessageBox.critical(self, "Export failed", str(error))
            else:
                self.note.setText(f"Exported {len(paths)} file(s) to {paths[0].parent.name}/")
                self.note.setToolTip("\n".join(str(path) for path in paths))
            self._set_processing(self.full_requested and
                                 any(node.pending for node in self.nodes))
        if changed and self.full_requested:
            self._continue_full_preview()
        if (self.source is not None and not self.full_requested and
                self._stack_signature() != self.applied_signature and
                self._stack_signature() != self.failed_signature and
                not self.full_timer.isActive()):
            self._schedule_full()
        if (self.autosave and self.path is not None and not self.save_timer.isActive()
                and self._sidecar_state() != self.saved_state):
            self.save_timer.start(800)

    def open_shown_in_app(self) -> None:
        """Send a read-only copy of the image on the After side to another app."""
        if self.source is None or self.path is None:
            return
        _before, after = self._comparison_points()
        shown = self._image_at(after)
        if shown is None:
            self.note.setText("That image isn't ready yet.")
            return
        apps = [("Default app", "")] + find_apps() + [("Choose…", None)]
        names = [name for name, _app in apps]
        current = next((i for i, (_n, app) in enumerate(apps) if app == remembered_app()), 0)
        name, ok = QInputDialog.getItem(self, "Open In", "Open a copy of the shown image in:",
                                        names, current, False)
        if not ok:
            return
        app = dict(apps)[name]
        if app is None:
            app = choose_app(self)
            if app is None:
                return
        remember_app(app)
        label = "original" if after < 0 else f"{after + 1:02d}-{self.nodes[after].kind}"
        copy = save_view_copy(shown[0], store_dir(self.path) / "view" / f"{label}.png")
        launch(app, copy)
        self.note.setText(f"Opened a read-only copy in {app_name(app)}. To bring changes "
                          "back, add an External edit filter instead.")
        self.note.setToolTip(str(copy))

    def export_current(self) -> None:
        if self.source is None or self.export_pending:
            return
        self.export_waiting = True
        self.request_full_preview()

    def _show_export_dialog(self, final: np.ndarray) -> None:
        last = self.nodes[-1] if self.nodes else None
        vector_kinds: set[str] = set()
        trace_settings = None
        if last is not None and last.kind == "spot":
            rgb = last.widget.source
            assignment = last.widget.mask
            vector_kinds = last.widget.trace_kinds()
            trace_settings = last.widget.trace_settings()
        else:
            rgb = final
            assignment = None
        folder = self.path.parent if self.path else Path.cwd()
        basename = f"{self.path.stem if self.path else 'document'}-finished"
        # Upscaling multiplies the pixels, so the same page has a higher DPI;
        # cropping makes the page smaller, not the DPI lower.
        dpi = self.source_dpi * upscale_factor(self.current_recipe(with_images=False))
        dialog = ExportDialog(folder, basename, final, assignment, self, vector_kinds, dpi)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        folder, basename, kinds = dialog.selection()
        pdf_options = dialog.pdf_options()
        paths = planned_paths(folder, basename, kinds)
        existing = [path for path in paths.values() if path.exists()]
        if existing and QMessageBox.question(
                self, "Replace existing files",
                f"Replace {len(existing)} existing file(s) in {folder}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                ) != QMessageBox.StandardButton.Yes:
            return
        self.export_pending = True
        self.export_button.setEnabled(False)
        self.note.clear()
        self._set_processing(False)
        future = self.export_executor.submit(export_bundle, folder, basename, kinds,
                                             rgb.copy(), None if assignment is None else assignment.copy(),
                                             final.copy(), trace_settings, pdf_options)
        future.add_done_callback(self.export_results.put)

    def _active_views(self) -> list[ImageCanvas]:
        page = self.top_pages.currentWidget()
        if page is self.comparison_page:
            return [self.comparison_view]
        return page.findChildren(ImageCanvas) or [self.comparison_view]

    def _active_view(self) -> ImageCanvas:
        return self._active_views()[0]

    def fit_image(self) -> None:
        node = self._selected_node()
        if (node is not None and node.workspace is not None
                and self.top_pages.currentWidget() is node.workspace):
            node.widget.fit_views()
        else:
            self.comparison_view.fit_image()

    def undo(self) -> None:
        node = self._selected_node()
        if node is not None and isinstance(node.widget, (BrushStage, PaperStage)):
            node.widget.undo()

    def invert_brush(self) -> None:
        node = self._selected_node()
        if node is None:
            return
        if isinstance(node.widget, BrushStage):
            node.widget.invert.toggle()
        elif isinstance(node.widget, PaperStage):
            node.widget.swap_tool()

    def brush_delta(self, amount: int) -> None:
        """[ and ] change the selected filter's brush size."""
        node = self._selected_node()
        if node is not None and isinstance(node.widget, (BrushStage, PaperStage)):
            brush = node.widget.brush
            brush.setValue(brush.value() + amount)

    def load_mask(self) -> None:
        node = self._selected_node()
        if node is not None and isinstance(node.widget, BrushStage):
            node.widget.load_mask(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_Space:
            for view in self._active_views():
                view.space_down = event.type() == QEvent.Type.KeyPress
            return True
        if (event.type() == QEvent.Type.MouseButtonPress and isinstance(obj, QWidget)
                and self.filter_panel.isEnabled() and self.filter_panel.isAncestorOf(obj)):
            card = self._card_for(obj)
            if card is not None:
                index = next((i for i, node in enumerate(self.nodes) if node.card is card), -1)
                if index >= 0 and index != self.selected_index:
                    self.select_filter(index)
            elif obj is self.empty_label or (
                    obj is self.strip and
                    self.strip.childAt(event.position().toPoint()) is None):
                # Presses ignored by a card bubble up to the strip; only empty
                # strip space clears the selection.
                self.select_filter(-1)
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        if self.export_pending:
            QMessageBox.information(self, "Export in progress", "Wait for export to finish.")
            event.ignore()
            return
        self.flush_sidecar()
        self.poll_timer.stop()
        self.save_timer.stop()
        self.library.shutdown()
        self.full_timer.stop()
        self.processing_dialog.hide()
        for node in self.nodes:
            if hasattr(node.widget, "shutdown"):
                node.widget.shutdown()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.export_executor.shutdown(wait=False, cancel_futures=True)
        self.save_executor.shutdown(wait=True)
        self.stage_executor.shutdown(wait=True)   # Keep the finished stages for next time.
        QApplication.instance().removeEventFilter(self)
        event.accept()


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="deckle", description=__doc__)
    parser.add_argument("image", nargs="?", type=Path,
                        help="an image to edit, or a folder to open in the library")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.apply(app)
    window = MainWindow(args.image.resolve() if args.image else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

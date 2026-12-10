"""The Correct paper filter card: paper estimate, ink hints and white point."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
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

from deckle.imaging.core import (
    HINT_KEEP,
    HINT_NONE,
    HINT_PAPER,
    apply_ink_hints,
    resize_hints,
    white_point_clip,
)
from deckle.ui.canvas import (
    ImageCanvas,
    fit_linked_views,
    labeled_view,
    link_views,
    paint_binary_mask,
    undo_binary_mask,
)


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

"""External edit: retouch one stage in Photoshop, GIMP or another app, non-destructively.

The app never sees the scan or any file Deckle reads as input.  "Open in…"
writes the filter's input to `.deckle/<image>/edits/<name>-input.png` and a
working copy to `.deckle/<image>/edits/<name>.tif`, and opens the copy in the
app.  Each time the app saves the copy, Deckle compares it with the input and
keeps only the pixels that changed, as an overlay (RGBA: color where changed,
transparent elsewhere).  The overlay is the filter's hand edit: it is saved
with the stack as `NN-external/overlay.png`, laid over the filter's input on
every run, stretched to fit if the input changes size, and flagged when the
filters before it have changed since the edit was made.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QSettings, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

EDITS = "edits"
TOLERANCE = 2          # Channel difference treated as unchanged (rounding by the app).
DEFAULT_APP = ""       # The system's default app for TIFF files.
CHOOSE = "choose"


# --- overlays -----------------------------------------------------------

def overlay_from(base: np.ndarray, edited: np.ndarray) -> np.ndarray:
    """The pixels of edited that differ from base, as RGBA.

    If the app changed the image's size, nothing can be compared, so the
    whole edited image becomes the overlay.
    """
    if edited.shape != base.shape:
        alpha = np.full(edited.shape[:2], 255, np.uint8)
        return np.dstack([edited, alpha])
    changed = (np.abs(edited.astype(np.int16) - base).max(axis=2) > TOLERANCE)
    overlay = np.zeros((*base.shape[:2], 4), np.uint8)
    overlay[changed, :3] = edited[changed]
    overlay[changed, 3] = 255
    return overlay


def apply_overlay(rgb: np.ndarray, overlay: np.ndarray | None) -> np.ndarray:
    """Lay the overlay's changed pixels over rgb, stretched to fit if needed."""
    if overlay is None or not overlay[..., 3].any():
        return rgb
    height, width = rgb.shape[:2]
    if overlay.shape[:2] != (height, width):
        color = cv2.resize(np.ascontiguousarray(overlay[..., :3]), (width, height),
                           interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(np.ascontiguousarray(overlay[..., 3]), (width, height),
                           interpolation=cv2.INTER_NEAREST)
    else:
        color, alpha = overlay[..., :3], overlay[..., 3]
    result = rgb.copy()
    changed = alpha > 0
    result[changed] = color[changed]
    return result


def read_edit(path: Path, base: np.ndarray) -> np.ndarray:
    """The app's saved image as 8-bit RGB; transparency shows base through."""
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise OSError(f"Could not read {path.name}")
    if pixels.dtype == np.uint16:
        pixels = (pixels // 257).astype(np.uint8)
    elif pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    if pixels.ndim == 2:
        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
    if pixels.shape[2] == 4:
        rgba = cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA)
        if rgba.shape[:2] != base.shape[:2]:
            return rgba[..., :3].copy()
        alpha = rgba[..., 3:4].astype(np.float32) / 255
        return np.round(rgba[..., :3] * alpha + base * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


# --- apps ---------------------------------------------------------------

def find_apps() -> list[tuple[str, str]]:
    """(name, path) of image editors found on this computer."""
    found: list[tuple[str, str]] = []
    if sys.platform == "darwin":
        roots = ["/Applications", str(Path.home() / "Applications")]
        for root in roots:
            for pattern in ("Adobe Photoshop*/Adobe Photoshop*.app", "Adobe Photoshop*.app",
                            "GIMP*.app", "Affinity Photo*.app", "Pixelmator Pro.app",
                            "krita.app"):
                for app in sorted(glob.glob(os.path.join(root, pattern))):
                    found.append((Path(app).stem, app))
    elif sys.platform.startswith("win"):
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),):
            for pattern in (r"Adobe\Adobe Photoshop*\Photoshop.exe", r"GIMP*\bin\gimp*.exe",
                            r"Krita*\bin\krita.exe"):
                for app in sorted(glob.glob(os.path.join(root, pattern))):
                    found.append((Path(app).parent.name if "Adobe" in app else Path(app).stem, app))
    else:
        for command in ("gimp", "krita", "pinta"):
            path = shutil.which(command)
            if path:
                found.append((command.capitalize(), path))
    seen, unique = set(), []
    for name, path in found:
        if path not in seen:
            seen.add(path)
            unique.append((name, path))
    return unique


def app_name(app: str) -> str:
    if not app:
        return "the default app"
    return Path(app).stem if app.endswith(".app") else Path(app).name


def launch(app: str, path: Path) -> None:
    """Open path in app (an .app bundle or program path), or the default app."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-a", app, str(path)] if app else ["open", str(path)])
    elif sys.platform.startswith("win"):
        if app:
            subprocess.Popen([app, str(path)])
        else:
            os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        subprocess.Popen([app, str(path)] if app else ["xdg-open", str(path)])


def remembered_app() -> str:
    return str(QSettings("Deckle", "Deckle").value("external_app", DEFAULT_APP) or "")


def remember_app(app: str) -> None:
    QSettings("Deckle", "Deckle").setValue("external_app", app)


def choose_app(parent: QWidget) -> str | None:
    """Ask for an application; None if canceled."""
    if sys.platform == "darwin":
        path = QFileDialog.getExistingDirectory(parent, "Choose an application", "/Applications")
    else:
        path, _ = QFileDialog.getOpenFileName(parent, "Choose an application")
    return path or None


class AppPicker(QComboBox):
    """The image editors found, the default app, and Choose…"""

    def __init__(self):
        super().__init__()
        self.addItem("Default app", DEFAULT_APP)
        for name, path in find_apps():
            self.addItem(name, path)
        self.addItem("Choose…", CHOOSE)
        self.set_app(remembered_app())
        self.last = self.currentData()
        self.activated.connect(self._activated)

    def set_app(self, app: str) -> None:
        index = self.findData(app)
        if index < 0:
            self.insertItem(self.count() - 1, app_name(app), app)
            index = self.findData(app)
        self.setCurrentIndex(index)

    def _activated(self, _index: int) -> None:
        if self.currentData() == CHOOSE:
            app = choose_app(self)
            self.set_app(app if app else self.last)
        self.last = self.app()
        remember_app(self.last)

    def app(self) -> str:
        data = self.currentData()
        return "" if data in (None, CHOOSE) else str(data)


def save_view_copy(rgb: np.ndarray, path: Path) -> Path:
    """Write a read-only copy for looking at or exporting from another app."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        os.chmod(path, 0o644)
    Image.fromarray(rgb).save(path)
    os.chmod(path, 0o444)   # Apps warn before saving over it.
    return path


# --- the filter card ----------------------------------------------------

class ExternalStage(QWidget):
    """Controls of the External edit filter."""

    settingsChanged = Signal()

    def __init__(self):
        super().__init__()
        self.source: np.ndarray | None = None
        self.overlay: np.ndarray | None = None
        self.store: Path | None = None        # The image's .deckle folder.
        self.edit_file: str | None = None     # Relative to store.
        self.made_on: str | None = None       # Input key the overlay was made against.
        self.sent_key: str | None = None      # Input key of the last copy sent to the app.
        self.input_key: str | None = None     # Key of the current input.
        self.revision = 0
        self.seen: tuple | None = None        # (mtime, size) of the edit file last read.
        self.pending: tuple | None = None

        self.controls = QWidget()
        layout = QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.apps = AppPicker()
        self.open_button = QPushButton("Open in App")
        self.open_button.setToolTip("Send this filter's input to the app; save there to bring "
                                    "the changes back")
        self.open_button.clicked.connect(self.open_in_app)
        row.addWidget(self.apps, 1)
        row.addWidget(self.open_button)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.stale = QLabel()
        self.stale.setWordWrap(True)
        layout.addWidget(self.stale)
        buttons = QHBoxLayout()
        self.keep_button = QPushButton("Keep Edit")
        self.keep_button.setToolTip("The edit fits the new input; stop warning about it")
        self.keep_button.clicked.connect(self.keep_edit)
        self.discard_button = QPushButton("Discard Edit")
        self.discard_button.clicked.connect(self.discard_edit)
        buttons.addWidget(self.keep_button)
        buttons.addWidget(self.discard_button)
        buttons.addStretch()
        layout.addLayout(buttons)
        about = QLabel("Retouch this stage in another app. The app gets a copy in the "
                       "image's .deckle folder, never the scan. When you save there, only "
                       "the pixels you changed are kept, and they are laid over this "
                       "filter's input whenever the stack runs.")
        about.setWordWrap(True)
        layout.addWidget(about)
        layout.addStretch()
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.check_edit)
        self.watch.start(1000)
        self._refresh()

    # --- state ----------------------------------------------------------

    def settings(self) -> dict:
        return {"app": self.apps.app(), "edit_file": self.edit_file, "made_on": self.made_on}

    def load(self, settings: dict, overlay: np.ndarray | None) -> None:
        if settings.get("app") is not None:
            self.apps.set_app(settings["app"])
        self.edit_file = settings.get("edit_file")
        self.made_on = settings.get("made_on")
        self.sent_key = self.made_on
        self.overlay = overlay.copy() if overlay is not None else None
        edit = self._edit_path()
        if edit is not None and edit.is_file():
            stat = edit.stat()
            self.seen = (stat.st_mtime, stat.st_size)
        self._refresh()

    def set_source(self, rgb: np.ndarray | None) -> None:
        self.source = rgb
        self._refresh()

    def set_input_key(self, key: str | None) -> None:
        self.input_key = key
        self._refresh()

    def output(self) -> np.ndarray | None:
        return None if self.source is None else apply_overlay(self.source, self.overlay)

    def is_stale(self) -> bool:
        return (self.overlay is not None and self.made_on is not None
                and self.input_key is not None and self.made_on != self.input_key)

    def _edit_path(self) -> Path | None:
        return self.store / self.edit_file if self.store and self.edit_file else None

    def _base_path(self) -> Path | None:
        edit = self._edit_path()
        return edit.with_name(f"{edit.stem}-input.png") if edit is not None else None

    def _refresh(self) -> None:
        app = app_name(self.apps.app())
        if self.overlay is not None and self.overlay[..., 3].any():
            share = self.overlay[..., 3].mean() / 255
            text = f"Edited: {share:.1%} of the page changed."
        elif self.edit_file:
            text = f"Waiting for you to save in {app}."
        else:
            text = "No edit yet."
        self.status.setText(text)
        stale = self.is_stale()
        self.stale.setVisible(stale)
        self.stale.setText("⚠ The filters before this one have changed since the edit. "
                           "It is laid over the new input; check it, then keep it or "
                           "open it in the app again to fix it.")
        self.keep_button.setVisible(stale)
        self.discard_button.setEnabled(self.overlay is not None or bool(self.edit_file))
        self.open_button.setEnabled(self.source is not None and self.store is not None)

    # --- talking to the app ---------------------------------------------

    def open_in_app(self) -> None:
        if self.source is None or self.store is None:
            return
        if self.edit_file is None:
            self.edit_file = f"{EDITS}/edit-{uuid.uuid4().hex[:8]}.tif"
        edit, base = self._edit_path(), self._base_path()
        edit.parent.mkdir(parents=True, exist_ok=True)
        # The app starts from what this filter shows now: input plus earlier edits.
        Image.fromarray(self.source).save(base, compress_level=1)
        Image.fromarray(self.output()).save(edit, compression="tiff_lzw")
        stat = edit.stat()
        self.seen = (stat.st_mtime, stat.st_size)
        self.pending = None
        self.sent_key = self.input_key
        app = self.apps.app()
        remember_app(app)
        launch(app, edit)
        self._refresh()
        self.status.setText(f"Opened in {app_name(app)}. Save there (keep the name and "
                            "TIFF format) to bring the changes back.")

    def check_edit(self) -> bool:
        """Read the app's saved copy if it changed.  Returns whether it did."""
        edit, base = self._edit_path(), self._base_path()
        if edit is None or not edit.is_file() or base is None or not base.is_file():
            return False
        stat = edit.stat()
        current = (stat.st_mtime, stat.st_size)
        if current == self.seen:
            return False
        if current != self.pending:
            self.pending = current     # Wait one more tick: the app may still be writing.
            return False
        try:
            with Image.open(base) as picture:
                original = np.asarray(picture.convert("RGB")).copy()
            edited = read_edit(edit, original)
        except Exception as error:
            self.status.setText(f"Could not read the saved edit yet: {error}")
            return False
        self.seen, self.pending = current, None
        self.overlay = overlay_from(original, edited)
        self.made_on = self.sent_key
        self.revision += 1
        self._refresh()
        self.settingsChanged.emit()
        return True

    def keep_edit(self) -> None:
        self.made_on = self.input_key
        self._refresh()
        self.settingsChanged.emit()

    def discard_edit(self) -> None:
        for path in (self._edit_path(), self._base_path()):
            if path is not None:
                path.unlink(missing_ok=True)
        self.overlay = None
        self.edit_file = self.made_on = self.seen = None
        self.revision += 1
        self._refresh()
        self.settingsChanged.emit()

    def shutdown(self) -> None:
        self.watch.stop()

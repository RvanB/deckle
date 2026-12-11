"""Deckle's own look: a neutral grey theme, dark or light, the same on every platform.

The greys have no colour cast, so the interface doesn't shift how paper and ink
look. One accent colour marks what is selected or active. Everything is set on
the application (Fusion style, palette and one stylesheet), so new widgets pick
it up without styling of their own.
"""

from __future__ import annotations

from string import Template

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

DEFAULT = "dark"
THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "window": "#2a2a2a",      # Panels and dialogs.
        "base": "#1f1f1f",        # Text fields, lists, the library grid.
        "raised": "#353535",      # Buttons and filter cards.
        "hover": "#404040",
        "border": "#141414",
        "line": "#3c3c3c",        # Dividers and card outlines.
        "text": "#dadada",
        "dim": "#8e8e8e",         # Notes and secondary labels.
        "disabled": "#5f5f5f",
        "canvas": "#1b1b1b",      # Behind the image.
        "accent": "#4b8fd8",
        "accent_hover": "#5c9ce0",
        "accent_text": "#ffffff",
        "warning": "#e3a33b",
        "tooltip": "#3a3a3a",
        "overlay": "rgba(46, 46, 46, 235)",   # Panels floating over the image.
    },
    "light": {
        "window": "#e6e6e6",
        "base": "#f6f6f6",
        "raised": "#f2f2f2",
        "hover": "#fafafa",
        "border": "#b4b4b4",
        "line": "#cdcdcd",
        "text": "#1d1d1d",
        "dim": "#6a6a6a",
        "disabled": "#a2a2a2",
        "canvas": "#9c9c9c",
        "accent": "#2f75c0",
        "accent_hover": "#2867aa",
        "accent_text": "#ffffff",
        "warning": "#a85f00",
        "tooltip": "#fdfdfd",
        "overlay": "rgba(250, 250, 250, 240)",
    },
}
LABELS = {"dark": "Dark", "light": "Light"}

_current = DEFAULT

STYLESHEET = Template("""
QWidget { color: $text; }
QMainWindow, QDialog { background: $window; }
QToolTip { background: $tooltip; color: $text; border: 1px solid $line; padding: 4px 6px; }

/* Buttons */
QPushButton {
    background: $raised; border: 1px solid $border; border-radius: 4px;
    padding: 4px 12px; min-height: 18px;
}
QPushButton:hover { background: $hover; }
QPushButton:pressed { background: $line; }
QPushButton:checked { background: $accent; color: $accent_text; border-color: $accent; }
QPushButton:disabled { color: $disabled; background: $window; border-color: $line; }
QPushButton::menu-indicator { subcontrol-position: right center; right: 6px; }
QPushButton#addFilter {
    background: $accent; color: $accent_text; border-color: $accent;
    padding: 6px 12px; font-weight: 600;
}
QPushButton#addFilter:hover { background: $accent_hover; }
QPushButton#addFilter:disabled { background: $raised; color: $disabled; border-color: $line; }
QPushButton#modeButton { padding: 3px 12px; }
QToolButton { border: 1px solid transparent; border-radius: 3px; padding: 2px 4px; }
QToolButton:hover { background: $hover; border-color: $line; }
QToolButton:checked { background: $accent; color: $accent_text; }
QToolButton:disabled { color: $disabled; }

/* Mode bar */
QToolBar { background: $window; border: none; border-bottom: 1px solid $border;
           spacing: 2px; padding: 3px 6px; }
QToolBar QToolButton { padding: 3px 14px; }

/* Fields */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    selection-background-color: $accent; selection-color: $accent_text;
}

/* Filter strip and cards */
QScrollArea#filterStrip { border: none; background: transparent; }
QWidget#filterStripContents { background: transparent; }
QFrame#filterCard { background: $raised; border: 1px solid $line; border-radius: 6px; }
QFrame#filterCard[selected="true"] { border: 2px solid $accent; }
QFrame#filterCard QScrollArea, QFrame#filterCard QScrollArea > QWidget > QWidget {
    background: transparent;
}
QLabel#cardTitle { font-weight: 600; }
QLabel#sectionTitle { color: $dim; font-weight: 600; }
QLabel#note { color: $dim; }
QLabel#warning { color: $warning; }
QFrame#progressOverlay { background: $overlay; border: 1px solid $line; border-radius: 8px; }
QFrame#progressOverlay QProgressBar { border: none; border-radius: 3px; min-height: 0; }
QLabel#preview { border: 1px solid $line; background: $base; padding: 4px; }

/* Group boxes, as quiet section headings */
QGroupBox { border: 1px solid $line; border-radius: 5px; margin-top: 14px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: $dim; }

/* Image views */
QGraphicsView { background: $canvas; border: none; }

/* Splitters: a thin line that is easy to grab */
QSplitter::handle { background: $window; }
QSplitter::handle:vertical { height: 5px; border-top: 1px solid $border; }
QSplitter::handle:horizontal { width: 5px; border-left: 1px solid $border; }
QSplitter::handle:hover { background: $line; }

/* Slim scroll bars */
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle { background: $line; border-radius: 4px; margin: 2px; }
QScrollBar::handle:hover { background: $dim; }
QScrollBar::handle:vertical { min-height: 24px; }
QScrollBar::handle:horizontal { min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }

/* Sliders: a slim track, filled up to a round handle */
QSlider::groove:horizontal { height: 4px; background: $line; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::sub-page:horizontal:disabled { background: $disabled; }
QSlider::handle:horizontal {
    background: $text; border: 1px solid $border; width: 12px; height: 12px;
    margin: -5px 0; border-radius: 7px;
}
QSlider::handle:horizontal:hover { background: $accent_text; }
QSlider::handle:horizontal:disabled { background: $disabled; }

/* Progress */
QProgressBar { background: $base; border: 1px solid $line; border-radius: 3px;
               text-align: center; min-height: 14px; }
QProgressBar::chunk { background: $accent; border-radius: 2px; }

/* Library grid */
QListWidget, QListView, QTreeView { background: $base; border: 1px solid $border; }
QListView::item:selected { background: $accent; color: $accent_text; border-radius: 4px; }
QListView::item:hover:!selected { background: $raised; border-radius: 4px; }

/* Menus */
QMenu { background: $window; border: 1px solid $border; padding: 4px; }
QMenu::item { padding: 4px 22px 4px 18px; border-radius: 3px; }
QMenu::item:selected { background: $accent; color: $accent_text; }
QMenu::item:disabled { color: $disabled; }
QMenu::separator { height: 1px; background: $line; margin: 4px 6px; }
""")


def colors(name: str | None = None) -> dict[str, str]:
    return THEMES[name or _current]


def color(role: str) -> str:
    """A colour of the current theme, for text drawn as rich text or painted by hand."""
    return THEMES[_current][role]


def current() -> str:
    return _current


def palette(name: str) -> QPalette:
    c = {role: QColor(value) for role, value in THEMES[name].items()}
    p = QPalette()
    R, G = QPalette.ColorRole, QPalette.ColorGroup
    for role, value in ((R.Window, c["window"]), (R.WindowText, c["text"]),
                        (R.Base, c["base"]), (R.AlternateBase, c["raised"]),
                        (R.Text, c["text"]), (R.Button, c["raised"]),
                        (R.ButtonText, c["text"]), (R.BrightText, c["accent_text"]),
                        (R.ToolTipBase, c["tooltip"]), (R.ToolTipText, c["text"]),
                        (R.PlaceholderText, c["dim"]), (R.Highlight, c["accent"]),
                        (R.HighlightedText, c["accent_text"]), (R.Link, c["accent"]),
                        (R.Light, c["hover"]), (R.Midlight, c["line"]),
                        (R.Mid, c["dim"]), (R.Dark, c["border"]), (R.Shadow, c["border"])):
        p.setColor(role, value)
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G.Disabled, role, c["disabled"])
    p.setColor(G.Disabled, R.Highlight, c["line"])
    return p


def apply(app: QApplication, name: str | None = None) -> str:
    """Give the application the named theme (default: the remembered one)."""
    global _current
    name = name if name in THEMES else remembered()
    _current = name
    app.setStyle("Fusion")
    app.setPalette(palette(name))
    app.setStyleSheet(STYLESHEET.substitute(THEMES[name]))
    return name


def remembered() -> str:
    name = QSettings("Deckle", "Deckle").value("theme", DEFAULT)
    return name if name in THEMES else DEFAULT


def remember(name: str) -> None:
    QSettings("Deckle", "Deckle").setValue("theme", name)

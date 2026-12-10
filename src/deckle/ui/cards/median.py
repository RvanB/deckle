"""Median filter card: one radius setting, like Photoshop's Filter > Noise > Median."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QSpinBox, QVBoxLayout, QWidget

from deckle.imaging.filters import median_filter


class MedianStage(QWidget):
    settingsChanged = Signal()

    def __init__(self):
        super().__init__()
        self.source: np.ndarray | None = None
        self.controls = QWidget()
        layout = QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Radius"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(1, 100)
        self.radius = QSpinBox()
        self.radius.setRange(1, 500)
        self.radius.setSuffix(" px")
        self.radius.setValue(1)
        self.slider.setValue(1)
        row.addWidget(self.slider, 1)
        row.addWidget(self.radius)
        layout.addLayout(row)
        about = QLabel("Replaces each pixel with the median of its neighborhood, "
                       "per color channel. Removes specks and noise smaller than "
                       "the radius while keeping edges sharp.")
        about.setWordWrap(True)
        layout.addWidget(about)
        layout.addStretch()
        # The slider covers the common range; type larger radii in the box.
        self.slider.valueChanged.connect(self._slider_moved)
        self.radius.valueChanged.connect(self._radius_changed)

    def _slider_moved(self, value: int) -> None:
        if self.radius.value() != value:
            self.radius.setValue(value)

    def _radius_changed(self, value: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(min(value, self.slider.maximum()))
        self.slider.blockSignals(False)
        self.settingsChanged.emit()

    def settings(self) -> int:
        return self.radius.value()

    def set_source(self, rgb: np.ndarray | None) -> None:
        self.source = rgb

    @staticmethod
    def process(rgb: np.ndarray, radius: int) -> np.ndarray:
        return median_filter(rgb, radius)

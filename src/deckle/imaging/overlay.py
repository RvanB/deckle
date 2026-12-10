"""Overlays of hand retouching: the pixels an external app changed, laid over new input."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TOLERANCE = 2          # Channel difference treated as unchanged (rounding by the app).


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

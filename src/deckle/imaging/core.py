"""Shared, UI-independent operations for the document cleaner."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from deckle.imaging.jpeg_cleanup import clean_jpeg
from deckle.imaging.separate import flatten_paper, pick_inks
from deckle.imaging.upscale import SharpenSettings, upscale_page


@dataclass(frozen=True)
class Settings:
    jpeg_method: str = "Off"
    jpeg_strength: float = 6.0
    jpeg_mix: float = 1.0
    protect_ink: bool = True
    factor: int = 2
    interpolation: str = "Bicubic"
    interpolation_correction: bool = True
    bilateral: bool = False
    deblur_scan: bool = False
    scan_blur: float = 0.8
    scan_passes: int = 12


def process_image(image: Image.Image, settings: Settings
                  ) -> tuple[Image.Image, Image.Image, dict[str, object]]:
    cleaned = clean_jpeg(image, settings.jpeg_method, settings.jpeg_strength,
                         settings.jpeg_mix, settings.protect_ink)
    sharpen = (SharpenSettings(blur=settings.scan_blur,
                               iterations=settings.scan_passes,
                               smoothing=0).validate()
               if settings.deblur_scan else None)
    report: dict[str, object] = {}
    enlarged = upscale_page(cleaned, settings.factor, settings.interpolation,
                            settings.bilateral, sharpen, report,
                            settings.interpolation_correction)
    return cleaned, enlarged, report


# Values in an ink-hint mask painted on Correct paper.
HINT_NONE = 0
HINT_PAPER = 128
HINT_KEEP = 255


def paper_select(flat_rgb: np.ndarray, samples: np.ndarray | None,
                 select_ink: bool = True) -> np.ndarray:
    """Retain supported print from normalized paper over exact white.

    With select_ink off, the normalized page is returned unchanged and only
    the white point decides what becomes white.
    """
    if not select_ink:
        return flat_rgb.copy()
    selected = pick_inks(Image.fromarray(flat_rgb), 1.0, samples, {})
    return np.asarray(selected.convert("RGB")).copy()


def paper_prepare(rgb: np.ndarray, select_ink: bool = True
                  ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return reusable normalized paper, samples, and the selected print."""
    corrected, samples = flatten_paper(Image.fromarray(rgb), {})
    flat_rgb = np.asarray(corrected.convert("RGB")).copy()
    return flat_rgb, samples, paper_select(flat_rgb, samples, select_ink)


def paper_correct(rgb: np.ndarray, select_ink: bool = True) -> np.ndarray:
    """Normalize paper, then retain supported print over exact white."""
    return paper_prepare(rgb, select_ink)[2]


def resize_hints(hints: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Carry painted hints to a new resolution, such as a changed upscale."""
    if hints.shape == shape:
        return hints
    return cv2.resize(hints, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def apply_ink_hints(flat: np.ndarray, selected: np.ndarray,
                    hints: np.ndarray | None) -> np.ndarray:
    """Apply painted hints to the automatic ink selection.

    HINT_PAPER areas become white.  Each separate HINT_KEEP area gets its own
    threshold, halfway between the paper around it and the darkest marks
    inside it, and the flattened pixels above that threshold are kept.  So
    painting loosely over faint print keeps the print, not the paper under
    the brush.  The threshold also stays three times the paper's grain above
    the paper, and lone pixels are dropped, so grain under the brush stays white.
    """
    if hints is None or not hints.any():
        return selected
    result = selected.copy()
    darkness = 1.0 - flat.min(axis=2).astype(np.float32) / 255
    white = selected.min(axis=2) == 255
    keep = np.uint8(hints == HINT_KEEP)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep, 8)
    height, width = keep.shape
    margin = 12
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    for component in range(1, count):
        x, y, w, h, _area = stats[component]
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        region = labels[y0:y1, x0:x1] == component
        dark = darkness[y0:y1, x0:x1]
        ring = (cv2.dilate(np.uint8(region), ring_kernel) != 0) & ~region & white[y0:y1, x0:x1]
        inside = dark[region]
        if np.count_nonzero(ring) >= 10:
            around = dark[ring]
            paper = float(np.median(around))
            grain = 1.4826 * float(np.median(np.abs(around - paper)))
        else:
            paper, grain = float(np.quantile(inside, 0.25)), 0.0
        ink = float(np.quantile(inside, 0.95))
        # Halfway to the ink, but clear of the paper's own grain.
        threshold = paper + max(0.5 * (ink - paper), 3 * grain, 0.012)
        kept = region & (dark > threshold)
        # Print forms strokes; lone pixels above the threshold are grain.
        parts, part_labels, part_stats, _ = cv2.connectedComponentsWithStats(np.uint8(kept), 8)
        large = part_stats[:, cv2.CC_STAT_AREA] >= 4
        large[0] = False
        kept = large[part_labels]
        # Include the antialiased edge pixels next to kept print.
        edge = region & (dark > paper + 0.5 * (threshold - paper))
        kept |= edge & (cv2.dilate(np.uint8(kept), np.ones((3, 3), np.uint8)) != 0)
        patch = result[y0:y1, x0:x1]
        patch[kept] = flat[y0:y1, x0:x1][kept]
    result[hints == HINT_PAPER] = 255
    return result


def newly_clipped_mask(rgb: np.ndarray, white_point: int) -> np.ndarray:
    """Pixels newly made white by the threshold, excluding existing pure white."""
    if not 200 <= white_point <= 255:
        raise ValueError("white_point must be between 200 and 255")
    if white_point == 255:
        return np.zeros(rgb.shape[:2], dtype=bool)
    return (np.min(rgb, axis=2) >= white_point) & ~np.all(rgb == 255, axis=2)


def white_point_clip(rgb: np.ndarray, white_point: int) -> np.ndarray:
    """Clip only near-white pixels to exact white."""
    if white_point == 255:
        return rgb
    clipped = rgb.copy()
    clipped[newly_clipped_mask(rgb, white_point)] = 255
    return clipped


def saturation_assignment(rgb: np.ndarray, threshold: int = 0) -> np.ndarray:
    red, green, blue = cv2.split(rgb)
    highest = cv2.max(cv2.max(red, green), blue)
    lowest = cv2.min(cv2.min(red, green), blue)
    spread = cv2.subtract(highest, lowest)
    weighted_spread = cv2.multiply(spread, 100, dtype=cv2.CV_16U)
    weighted_highest = cv2.multiply(highest, threshold, dtype=cv2.CV_16U)
    return cv2.compare(weighted_spread, weighted_highest, cv2.CMP_GT)


def make_layer(rgb: np.ndarray, assignment: np.ndarray, spot: bool) -> np.ndarray:
    result = np.full_like(rgb, 255)
    selected = assignment != 0 if spot else assignment == 0
    if spot:
        result[selected] = rgb[selected]
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        result[selected] = gray[selected, None]
    return result


def white_under_mask(rgb: np.ndarray, visible: np.ndarray) -> np.ndarray:
    return np.where((visible != 0)[..., None], rgb, 255).astype(np.uint8)

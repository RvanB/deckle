"""Independent full-image transformations used by the filter stack."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from deckle.imaging.core import Settings
from deckle.imaging.jpeg_cleanup import clean_jpeg
from deckle.imaging.upscale import SharpenSettings, upscale_coverage


def denoise_image(image: Image.Image, settings: Settings) -> Image.Image:
    return clean_jpeg(image, settings.jpeg_method, settings.jpeg_strength,
                      settings.jpeg_mix, settings.protect_ink)


def deblur_image(image: Image.Image, settings: Settings) -> Image.Image:
    sharpen = SharpenSettings(blur=settings.scan_blur,
                              iterations=settings.scan_passes,
                              smoothing=0).validate()
    return upscale_coverage(image, 1, sharpen)


Crop = tuple[float, float, float, float]


def rotated_size(width: float, height: float, angle: float) -> tuple[float, float]:
    """Bounds of a width × height page rotated by angle degrees."""
    radians = math.radians(angle)
    cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
    return width * cos + height * sin, width * sin + height * cos


def level_correction(x1: float, y1: float, x2: float, y2: float) -> float:
    """Counter-clockwise degrees that make a drawn line level or plumb.

    Coordinates are image coordinates with y pointing down.  The line snaps to
    whichever of horizontal or vertical is nearer.
    """
    if x1 == x2 and y1 == y2:
        return 0.0
    drawn = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return drawn - 90 * round(drawn / 90)


def normalize_angle(angle: float) -> float:
    angle = math.fmod(angle, 360)
    if angle > 180:
        angle -= 360
    elif angle <= -180:
        angle += 360
    return round(angle, 4) + 0.0


def trimmed_crop(width: float, height: float, angle: float) -> Crop:
    """Largest upright rectangle inside the rotated page, as bound fractions."""
    if width <= 0 or height <= 0:
        return 0.0, 0.0, 1.0, 1.0
    radians = math.radians(angle)
    sin, cos = abs(math.sin(radians)), abs(math.cos(radians))
    longer, shorter = (width, height) if width >= height else (height, width)
    if shorter <= 2 * sin * cos * longer or abs(sin - cos) < 1e-10:
        half = shorter / 2
        inner_w, inner_h = ((half / sin, half / cos) if width >= height
                            else (half / cos, half / sin))
    else:
        cos_2a = cos * cos - sin * sin
        inner_w = (width * cos - height * sin) / cos_2a
        inner_h = (height * cos - width * sin) / cos_2a
    bound_w, bound_h = rotated_size(width, height, angle)
    fx = min(1.0, inner_w / bound_w) / 2
    fy = min(1.0, inner_h / bound_h) / 2
    return 0.5 - fx, 0.5 - fy, 0.5 + fx, 0.5 + fy


def resolve_crop(width: float, height: float, angle: float,
                 crop: Crop | None, trim: bool) -> Crop:
    if crop is not None:
        return crop
    return trimmed_crop(width, height, angle) if trim else (0.0, 0.0, 1.0, 1.0)


def straighten_crop(rgb: np.ndarray, angle: float, crop: Crop | None = None,
                    trim: bool = True) -> np.ndarray:
    """Rotate counter-clockwise by angle degrees, then crop.

    The rotated page is placed on an expanded white canvas.  crop holds
    (left, top, right, bottom) fractions of that canvas, which keeps a crop
    valid when an earlier filter changes the resolution.  Without a crop the
    whole canvas is kept, or with trim the blank rotated corners are removed.
    """
    height, width = rgb.shape[:2]
    angle = normalize_angle(angle)
    quarter = angle / 90
    if abs(quarter - round(quarter)) < 1e-9:
        rotated = np.rot90(rgb, int(round(quarter)) % 4)
    else:
        bound_w, bound_h = rotated_size(width, height, angle)
        out_w = max(1, math.ceil(bound_w - 1e-6))
        out_h = max(1, math.ceil(bound_h - 1e-6))
        center = ((width - 1) / 2, (height - 1) / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        matrix[0, 2] += (out_w - 1) / 2 - center[0]
        matrix[1, 2] += (out_h - 1) / 2 - center[1]
        rotated = cv2.warpAffine(rgb, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
    out_h, out_w = rotated.shape[:2]
    left, top, right, bottom = resolve_crop(width, height, angle, crop, trim)
    x0 = min(out_w - 1, max(0, round(left * out_w)))
    y0 = min(out_h - 1, max(0, round(top * out_h)))
    x1 = max(x0 + 1, min(out_w, round(right * out_w)))
    y1 = max(y0 + 1, min(out_h, round(bottom * out_h)))
    return np.ascontiguousarray(rotated[y0:y1, x0:x1])


def median_filter(rgb: np.ndarray, radius: int) -> np.ndarray:
    """Photoshop-style Median: each channel's median over a (2r+1)² square.

    Edges repeat the border pixels.  OpenCV handles any size quickly for
    8-bit images.
    """
    if radius < 1:
        return rgb
    return cv2.medianBlur(np.ascontiguousarray(rgb), 2 * int(radius) + 1)


def _profile_sharpness(xs: np.ndarray, ys: np.ndarray, angles: np.ndarray,
                       height: int) -> np.ndarray:
    """How sharply ink falls into rows after rotating by each angle.

    Rows of text give tall histogram peaks with empty gaps between them; the
    sum of squared differences between neighboring rows is largest when the
    lines are level.
    """
    scores = np.empty(len(angles))
    span = int(height * 1.5) + 8
    for i, angle in enumerate(angles):
        radians = math.radians(angle)
        rows = -xs * math.sin(radians) + ys * math.cos(radians)
        counts = np.bincount((rows + span / 2).astype(np.int64).clip(0, 2 * span),
                             minlength=2 * span + 1).astype(np.float64)
        scores[i] = np.square(np.diff(counts)).sum()
    return scores


def detect_skew(rgb: np.ndarray, limit: float = 15.0) -> float | None:
    """Counter-clockwise degrees that level the page's text lines, or None.

    Works on the page as it stands (after any quarter turn), finding ink by
    local contrast so a colored or unevenly lit paper does not matter.  None
    means no clear lines were found, as on a page that is only a picture.
    """
    gray = rgb if rgb.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    scale = min(1.0, 1600 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    # Leave out a margin, where scanner edges and page borders sit.
    height, width = ink.shape
    margin_y, margin_x = height // 30, width // 30
    ys, xs = np.nonzero(ink[margin_y:height - margin_y, margin_x:width - margin_x])
    if len(xs) < 400:
        return None
    if len(xs) > 300_000:
        pick = np.random.default_rng(0).choice(len(xs), 300_000, replace=False)
        xs, ys = xs[pick], ys[pick]
    xs = xs.astype(np.float64) - xs.mean()
    ys = ys.astype(np.float64) - ys.mean()
    coarse = np.arange(-limit, limit + 1e-9, 0.25)
    scores = _profile_sharpness(xs, ys, coarse, height)
    best = float(coarse[int(np.argmax(scores))])
    if scores.max() < 1.25 * np.median(scores):
        return None  # No angle stands out: no lines of text to level.
    fine = np.arange(best - 0.3, best + 0.3 + 1e-9, 0.02)
    best = float(fine[int(np.argmax(_profile_sharpness(xs, ys, fine, height)))])
    # Ink rows that are level after rotating by best: that is the correction.
    return round(best, 2) + 0.0


def auto_level_angle(rgb: np.ndarray, angle: float) -> tuple[float, bool]:
    """Keep angle's quarter turn and replace the rest with the detected skew.

    Returns the angle and whether lines were found (otherwise the skew is 0).
    """
    turn = 90 * round(normalize_angle(angle) / 90)
    turned = np.rot90(rgb, int(turn // 90) % 4) if turn % 360 else rgb
    skew = detect_skew(turned)
    return normalize_angle(turn + (skew or 0.0)), skew is not None

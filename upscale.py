"""Upscale with optional scan deblurring and bilateral filtering.

    uv run python upscale.py page.png [more.png | folder ...] [-o out_dir]
        [--factor 2] [--method Bicubic|Lanczos|Linear] [--bilateral]
        [--no-interpolation-correction] [--deblur-scan]
        [--amount N] [--passes N] [--smoothing 1.0] [--no-per-letter]

By default, enlarges the image and corrects only the mismatch introduced by
interpolation, leaving the scan's existing blur in place. --deblur-scan opts
into a separate Richardson-Lucy restoration of the scan blur. Optional
bilateral smoothing runs afterward. Writes <name>-x<factor>.png. Taking the
paper away from the inks is the other tool: separate.py."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class SharpenSettings:
    """Stroke-sharpening (deconvolution) controls.

    blur: width of the scan blur to undo, in *source* pixels (None measures it
        from the page's edges). Larger values thin and darken strokes more but
        amplify noise and can erode hairlines.
    iterations: Richardson-Lucy passes; more is sharper and noisier (None picks
        a number suited to the blur width).
    smoothing: strength of the along-stroke smoothing that joins beaded
        hairlines before deconvolving (0 turns it off).
    per_component: with automatic blur, measure the blur separately for each
        connected piece of ink (each letter) and deconvolve each with its own
        value, falling back to the page-wide value where a piece has too few
        edges to measure. Ignored when `blur` is given.
    """
    enabled: bool = True
    blur: float | None = None  # None: estimate from the page
    iterations: int | None = None  # None: chosen from the blur width
    smoothing: float = 1.0
    per_component: bool = True  # with automatic blur, estimate per glyph

    def validate(self) -> "SharpenSettings":
        if self.blur is not None and not (
                math.isfinite(self.blur) and 0.1 <= self.blur <= 8.0):
            raise ValueError("sharpen blur must be between 0.1 and 8 source pixels")
        if self.iterations is not None and not 1 <= int(self.iterations) <= 60:
            raise ValueError("sharpen iterations must be between 1 and 60")
        if not (math.isfinite(self.smoothing) and 0.0 <= self.smoothing <= 4.0):
            raise ValueError("sharpen smoothing must be between 0 and 4")
        return self


def deconvolve_ink(absorption: np.ndarray, sigma: float,
                   iterations: int = 20) -> np.ndarray:
    """Richardson-Lucy sharpening of an ink-absorption field (0 paper, 1 ink).

    A scan blurs each stroke into a wider, lighter band. Deconvolution moves
    that ink back toward the stroke's centre line while conserving its total
    amount, so a faded hairline becomes a thin dense line of equal weight
    instead of a gray smear."""
    # Many tiny blur/min/max steps: faster on the CPU than shuttled to a GPU.
    estimate = np.clip(absorption, 1e-3, 1.0)
    for _ in range(iterations):
        blurred = cv2.GaussianBlur(estimate, (0, 0), sigma)
        ratio = absorption / np.maximum(blurred, 1e-3)
        estimate = np.clip(estimate * cv2.GaussianBlur(ratio, (0, 0), sigma), 0, 1)
    return estimate


def forward_scan(absorption: np.ndarray, factor: int, blur: float) -> np.ndarray:
    """Predict source pixels from a latent high-resolution ink field.

    The same Gaussian point-spread function used by deconvolution is followed
    by integration over each source pixel. A plain resize is not that model.
    """
    sigma = blur * factor
    blurred = (cv2.GaussianBlur(absorption, (0, 0), sigma)
               if sigma > 0.01 else absorption)
    h, w = absorption.shape[:2]
    return cv2.resize(blurred, (w // factor, h // factor),
                      interpolation=cv2.INTER_AREA)


def deconvolve_sampled_ink(observed: np.ndarray, initial: np.ndarray,
                           factor: int, blur: float, iterations: int) -> np.ndarray:
    """Richardson-Lucy update with a matched blur-and-pixel forward model.

    Bicubic (or another interpolation) supplies only the initial guess. Each
    update compares the predicted scan at its original resolution with the
    actual scan, then backprojects that discrepancy onto the larger grid.
    """
    estimate = np.clip(initial.astype(np.float32), 1e-4, 1.0)
    observed = np.clip(observed.astype(np.float32), 0, 1)
    sigma = blur * factor
    high_size = (estimate.shape[1], estimate.shape[0])
    for _ in range(iterations):
        predicted = forward_scan(estimate, factor, blur)
        ratio = observed / np.maximum(predicted, 1e-4)
        back = cv2.resize(ratio, high_size, interpolation=cv2.INTER_NEAREST)
        if sigma > 0.01:
            back = cv2.GaussianBlur(back, (0, 0), sigma)
        estimate = np.clip(estimate * back, 0, 1)
    return estimate


def along_stroke_smooth(absorption: np.ndarray, scale: float = 1.0,
                        length_sigma: float = 2.2, across_sigma: float = 0.55,
                        directions: int = 12, opencl: bool = True) -> np.ndarray:
    """Smooth ink along each stroke's direction, never across it.

    Faint hairlines in a scan are noisy and beaded; deconvolving them as-is
    breaks them into dots. A structure tensor gives the local stroke
    direction, and an elongated Gaussian aligned with it joins the beads
    while leaving the stroke's cross-section (its sharpness) alone. Real
    features (corners, serifs, ends of bars) are protected from it; see below."""
    peak = absorption.max(axis=2)
    blurred = cv2.GaussianBlur(peak, (0, 0), 1.0 * scale)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    sigma = 1.8 * scale
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    direction = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    index = np.round((direction % np.pi) / np.pi * directions).astype(int) % directions
    half = int(np.ceil(3 * length_sigma * scale))
    ys, xs = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    candidates = []
    # The 12 large directional filters dominate the cost; OpenCV's transparent
    # API runs them on the GPU (OpenCL) when one is available, else the CPU.
    source = (cv2.UMat(np.ascontiguousarray(absorption, np.float32))
              if opencl and cv2.ocl.useOpenCL() else absorption)
    for k in range(directions):
        angle = k * np.pi / directions
        along = xs * np.cos(angle) + ys * np.sin(angle)
        across = -xs * np.sin(angle) + ys * np.cos(angle)
        kernel = np.exp(-along ** 2 / (2 * (length_sigma * scale) ** 2)
                        - across ** 2 / (2 * (across_sigma * scale) ** 2))
        filtered = cv2.filter2D(source, -1, kernel / kernel.sum(),
                                borderType=cv2.BORDER_REFLECT)
        filtered = filtered.get() if isinstance(filtered, cv2.UMat) else filtered
        candidates.append(filtered.reshape(absorption.shape))  # cv2 drops a 1-channel axis
    chosen = np.take_along_axis(
        np.stack(candidates),
        index[None, ..., None].repeat(absorption.shape[2], 3), 0)[0]
    # Smooth only where the outline is bumpy, never at real features. A bump is
    # ink that a small square opening or closing would also change (a lone
    # pixel on an edge, a notch). Corners, serif tips and bar ends are larger
    # than that window and survive it, so they are left exactly as they are;
    # the elongated filter used to shave a pixel off each of them.
    size = 2 * max(1, round(scale)) + 1
    square = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    opened = cv2.dilate(cv2.erode(peak, square), square)
    closed = cv2.erode(cv2.dilate(peak, square), square)
    bumps = (np.abs(opened - peak) > 0.03) | (np.abs(closed - peak) > 0.03)
    near_bump = cv2.GaussianBlur(cv2.dilate(np.uint8(bumps), square).astype(np.float32),
                                 (0, 0), 0.8 * scale)
    bumpy = np.clip(2.0 * near_bump, 0, 1)[..., None]
    weight = np.clip((coherence - 0.3) / 0.4, 0, 1)[..., None] * bumpy
    smoothed = absorption * (1 - weight) + chosen * weight
    # Edge wobble is a fraction of a pixel, so smoothing may move an edge by at
    # most about a pixel. Without this limit the elongated filter drags ink out
    # past corners and serif ends (whiskers, pointed tips).
    reach = max(1, round(1.5 * scale))
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    low = cv2.erode(absorption, window).reshape(absorption.shape)
    high = cv2.dilate(absorption, window).reshape(absorption.shape)
    return np.minimum(np.maximum(smoothed, low), high)


def _edge_blur_at(rgb: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    darkness = (1.0 - rgb.min(axis=2)).astype(np.float32)
    gx = cv2.Sobel(darkness, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(darkness, cv2.CV_32F, 0, 1, ksize=3) / 8
    gradient = np.hypot(gx, gy)
    # The contrast window must reach past both ends of the ramp, or a wide edge
    # looks lower in contrast, hence sharper, than it is.
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    contrast = cv2.dilate(darkness, window) - cv2.erode(darkness, window)
    ridge = gradient >= cv2.dilate(
        gradient, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    edges = ridge & (contrast > 0.5) & (gradient > 0.05 / max(1, radius / 3))
    raw = np.zeros_like(darkness)
    raw[edges] = contrast[edges] / (gradient[edges] * math.sqrt(2 * math.pi))
    return raw, edges


def _edge_blur_samples(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-edge blur widths (source px) and the mask of edge pixels.

    For an edge blurred by sigma, contrast / peak gradient = sigma * sqrt(2 pi).
    Only strong, high-contrast edges are used. The contrast window grows until
    it is wide enough for the edges it finds (blurry or enlarged pages have
    ramps far wider than a few pixels)."""
    for radius in (3, 5, 8, 12, 18, 26):
        raw, edges = _edge_blur_at(rgb, radius)
        if int(edges.sum()) < 50:
            break
        # A window truncates wide ramps and reads them as sharper, so only
        # trust it once it spans a few sigma either side of the edge.
        if 3.2 * float(np.median(raw[edges])) <= radius:
            break
    return raw, edges


def _true_blur(measured: float) -> float:
    """Remove the ~0.8 px pixel-sampling floor in quadrature and clamp."""
    return float(np.clip(math.sqrt(max(measured ** 2 - 0.64, 0.0)), 0.3, 8.0))


def estimate_scan_blur(rgb: np.ndarray) -> float | None:
    """Estimate the scan's Gaussian edge blur, in source pixels, or None.

    The median over strong edges is robust to noise and to the odd
    already-crisp edge."""
    raw, edges = _edge_blur_samples(rgb)
    if int(edges.sum()) < 50:
        return None
    return _true_blur(float(np.median(raw[edges])))


def component_blur_map(rgb: np.ndarray, minimum: float = 0.3,
                       prior_edges: int = 30
                       ) -> tuple[np.ndarray, float | None]:
    """Per-pixel blur width (source px), measured separately per ink component.

    Each connected piece of ink is measured from its own edges. A piece with
    few edges is pulled toward the page-wide value (a prior worth `prior_edges`
    edge pixels), so tiny specks and fragments do not get wild estimates.
    Returns the map and the page-wide value (None if the page has no edges)."""
    raw, edges = _edge_blur_samples(rgb)
    height, width = raw.shape
    if int(edges.sum()) < 50:
        return np.full((height, width), 0.5, np.float32), None
    page = _true_blur(float(np.median(raw[edges])))
    ink = np.uint8((1.0 - rgb.min(axis=2)) > 0.1)
    count, labels = cv2.connectedComponents(ink, connectivity=8)
    per_label = np.full(count, page, np.float32)
    owner = labels[edges]
    values = raw[edges]
    order = np.argsort(owner, kind="stable")
    owner, values = owner[order], values[order]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    ends = np.r_[starts[1:], owner.size]
    for start, end in zip(starts, ends):
        label = int(owner[start])
        if label == 0:
            continue
        weight = (end - start) / (end - start + prior_edges)
        per_label[label] = (weight * _true_blur(float(np.median(values[start:end])))
                            + (1.0 - weight) * page)
    return np.maximum(per_label[labels], minimum), page


def deconvolve_tile(absorbed: np.ndarray, factor: int, blur: float,
                    iterations: int | None,
                    local_blur: np.ndarray | None = None,
                    observed: np.ndarray | None = None) -> np.ndarray:
    """Deconvolve every channel; with `local_blur`, each pixel uses its own
    blur width. Widths are grouped into geometric levels (x1.3 apart) and
    each level is deconvolved once, so cost grows with the number of distinct
    levels on the tile, not with the number of letters."""
    def run(width: float) -> np.ndarray:
        steps = iterations if iterations is not None else int(
            np.clip(round(20 * width), 6, 30))
        if observed is not None and factor > 1:
            return np.stack([
                deconvolve_sampled_ink(observed[..., c], absorbed[..., c],
                                       factor, width, steps)
                for c in range(absorbed.shape[2])], axis=2)
        return np.stack([deconvolve_ink(absorbed[..., c], width * factor, steps)
                         for c in range(absorbed.shape[2])], axis=2)

    if local_blur is None:
        return run(blur)
    # Only pixels with ink nearby matter; paper stays paper under any level.
    level = np.round(np.log(np.maximum(local_blur, 0.3) / 0.3) / np.log(1.3)).astype(int)
    active = cv2.dilate(absorbed.max(axis=2), np.ones((5, 5), np.uint8)) > 0.02
    result = absorbed.copy()
    for value in np.unique(level[active]):
        selected = (level == value) & active
        result[selected] = run(0.3 * 1.3 ** float(value))[selected]
    return result


def keep_solid_interior(before: np.ndarray, after: np.ndarray, sigma: float,
                        level: float = 0.55) -> np.ndarray:
    """Do not sharpen the inside of thick solid ink.

    Sharpening only has something to recover within a couple of blur widths of
    an edge. Deep inside a heavy stroke it just amplifies the scan's mottling
    and drains ink toward a dark rim. So where the ink is dense all the way
    across a window of that size, the input is kept as it was. The change is
    soft, so the sharpened edge meets it seamlessly. Thin strokes never fill
    the window and are untouched."""
    radius = max(1, int(round(1.5 * sigma)))
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    solid = (cv2.erode(before[..., 0], window) > level).astype(np.float32)
    if not solid.any():
        return after
    weight = cv2.GaussianBlur(solid, (0, 0), max(0.8, 0.75 * sigma))[..., None]
    return after * (1.0 - weight) + before * weight


_BLUR_CACHE: dict[tuple, tuple] = {}


@dataclass
class UpscalePlan:
    """Page-wide measurements shared by every region of one upscale."""
    rgb: np.ndarray
    factor: int
    sharpen: SharpenSettings
    blur: float | None
    blur_map: np.ndarray | None
    iterations: int | None
    # Resolution of the image relative to the scan (an earlier Upscale step
    # makes this larger); it sizes the along-stroke smoothing.
    resolution: float = 1.0
    interpolation: int = cv2.INTER_CUBIC


def plan_upscale(image: Image.Image, factor: int = 2,
                 sharpen: SharpenSettings | None = None,
                 report: dict[str, object] | None = None,
                 resolution: float = 1.0,
                 method: str = "Bicubic") -> UpscalePlan:
    """Measure the page once: coverage, and the blur to undo (automatic or fixed)."""
    if factor not in (1, 2, 3, 4):
        raise ValueError("upscale factor must be between 1 and 4")
    sharpen = (sharpen or SharpenSettings()).validate()
    interpolation = {"Bicubic": cv2.INTER_CUBIC,
                     "Lanczos": cv2.INTER_LANCZOS4,
                     "Linear": cv2.INTER_LINEAR}[method]
    # No clean-up here: earlier modifiers decide what is ink, and enlarging or
    # sharpening must never delete faint strokes.
    rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
    blur, iterations = sharpen.blur, sharpen.iterations
    blur_map = None
    if sharpen.enabled and blur is None:
        # Measuring the blur costs about as much as sharpening a third of the
        # page, and it does not change when only iterations or smoothing do.
        key = (hashlib.md5(np.ascontiguousarray(image.convert("RGB")).tobytes()).digest(),
               sharpen.per_component, factor)
        if key in _BLUR_CACHE:
            blur_map, blur = _BLUR_CACHE[key]
        else:
            if sharpen.per_component:
                blur_map, blur = component_blur_map(rgb)
            else:
                blur = estimate_scan_blur(rgb)
            blur = float(blur if blur is not None else 0.3)
            while len(_BLUR_CACHE) >= 4:
                _BLUR_CACHE.pop(next(iter(_BLUR_CACHE)))
            _BLUR_CACHE[key] = (blur_map, blur)
    if sharpen.enabled and report is not None:
        used = blur_map if blur_map is not None else np.array([blur or 0.5])
        report.update(sharpen_blur=blur, sharpen_blur_auto=sharpen.blur is None,
                      sharpen_blur_range=(float(np.percentile(used, 5)),
                                          float(np.percentile(used, 95))),
                      sharpen_iterations=iterations if iterations is not None
                      else int(np.clip(round(20 * (blur or 0.5)), 6, 30)))
    return UpscalePlan(rgb, factor, sharpen, blur, blur_map, iterations,
                       resolution, interpolation)


def render_upscale_region(plan: UpscalePlan,
                          region: tuple[int, int, int, int] | None = None
                          ) -> Image.Image:
    """Enlarge and sharpen a (left, top, right, bottom) region of the page,
    given in source pixels, or the whole page when no region is given."""
    rgb, factor, sharpen = plan.rgb, plan.factor, plan.sharpen
    height, width = rgb.shape[:2]
    left, top, right, bottom = region or (0, 0, width, height)
    left, top = max(0, int(left)), max(0, int(top))
    right, bottom = min(width, int(right)), min(height, int(bottom))
    if right <= left or bottom <= top:
        raise ValueError("region is empty")
    output = np.empty(((bottom - top) * factor, (right - left) * factor, 3), np.uint8)
    # Resample with a source-pixel halo so full-page 4× output does not
    # require several full-size floating-point images in memory.
    widest_blur = (float(np.max(plan.blur_map)) if plan.blur_map is not None
                   else (plan.blur or 0.5))
    tile, halo = 256, max(8, math.ceil(3 * widest_blur))
    smoothing_scale = plan.resolution * factor / 2

    def process(box: tuple[int, int, int, int]) -> None:
        x0, y0, x1, y1 = box
        sy0, sy1 = max(0, y0 - halo), min(height, y1 + halo)
        sx0, sx1 = max(0, x0 - halo), min(width, x1 + halo)
        size = ((sx1 - sx0) * factor, (sy1 - sy0) * factor)
        absorbed = np.clip(1.0 - cv2.resize(
            rgb[sy0:sy1, sx0:sx1], size, interpolation=plan.interpolation), 0, 1)
        # Empty paper needs no sharpening. Elsewhere the work is done on one
        # darkness channel (the strongest absorption) while each pixel's
        # color direction is carried through, a third of the cost of
        # processing R, G and B separately.
        if sharpen.enabled and float(absorbed.max()) > 0.03:
            depth = absorbed.max(axis=2, keepdims=True)
            direction = absorbed / np.maximum(depth, 1e-3)
            if sharpen.smoothing > 0:
                # Tiles run on several threads, so the smoothing stays on the
                # CPU here; the OpenCL path is for single large calls.
                depth = along_stroke_smooth(
                    depth, smoothing_scale, 2.2 * sharpen.smoothing,
                    opencl=workers == 1)
            local = None if plan.blur_map is None else cv2.resize(
                plan.blur_map[sy0:sy1, sx0:sx1], size,
                interpolation=cv2.INTER_NEAREST)
            smoothed = depth
            observed = (1.0 - rgb[sy0:sy1, sx0:sx1].min(axis=2)).astype(np.float32)
            depth = deconvolve_tile(depth, factor, plan.blur or 0.5,
                                    plan.iterations, local, observed[..., None])
            depth = keep_solid_interior(smoothed, depth, (plan.blur or 0.5) * factor)
            absorbed = np.clip(direction * depth, 0, 1)
        result = np.uint8(np.rint(255 * (1.0 - absorbed)))
        yy0, yy1 = (y0 - sy0) * factor, (y1 - sy0) * factor
        xx0, xx1 = (x0 - sx0) * factor, (x1 - sx0) * factor
        output[(y0 - top) * factor:(y1 - top) * factor,
               (x0 - left) * factor:(x1 - left) * factor] = result[yy0:yy1, xx0:xx1]

    boxes = [(x0, y0, min(right, x0 + tile), min(bottom, y0 + tile))
             for y0 in range(top, bottom, tile) for x0 in range(left, right, tile)]
    workers = 1 if len(boxes) < 3 else min(os.cpu_count() or 1, 8)
    if workers == 1:
        for box in boxes:
            process(box)
    else:
        # OpenCV and NumPy release the GIL, so tiles genuinely run in parallel.
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(process, boxes))
    return Image.fromarray(output, "RGB")


def upscale_coverage(image: Image.Image, factor: int = 2,
                     sharpen: SharpenSettings | None = None,
                     report: dict[str, object] | None = None,
                     resolution: float = 1.0,
                     method: str = "Bicubic") -> Image.Image:
    """Explicitly restore scan blur while enlarging a page by 1× to 4×.

    With factor 1 this only sharpens, at the page's native resolution."""
    if factor not in (1, 2, 3, 4):
        raise ValueError("upscale factor must be between 1 and 4")
    sharpen = (sharpen or SharpenSettings()).validate()
    if factor == 1 and not sharpen.enabled:
        return image.copy()
    plan = plan_upscale(image, factor, sharpen, report, resolution, method)
    result = render_upscale_region(plan)
    if report is not None and factor > 1 and sharpen.enabled:
        # This is a diagnostic, not a guarantee: intentional smoothing and
        # preservation of solid interiors can make exact inversion undesirable.
        source_depth = 1.0 - plan.rgb.min(axis=2)
        output_depth = 1.0 - np.asarray(result, np.float32).min(axis=2) / 255.0
        reprojection = forward_scan(output_depth, factor, plan.blur or 0.5)
        error = np.abs(reprojection - source_depth)
        report["reprojection_mae_255"] = float(error.mean() * 255)
        report["reprojection_p95_255"] = float(np.percentile(error, 95) * 255)
    return result


def enlarge(image: Image.Image, factor: int = 2, method: str = "Bicubic") -> Image.Image:
    """Plain enlargement: every output pixel is interpolated, nothing is removed."""
    if factor < 1:
        raise ValueError("factor must be at least 1")
    flag = {"Bicubic": cv2.INTER_CUBIC, "Lanczos": cv2.INTER_LANCZOS4,
            "Linear": cv2.INTER_LINEAR}[method]
    rgb = np.asarray(image.convert("RGB"))
    big = cv2.resize(rgb, (rgb.shape[1] * factor, rgb.shape[0] * factor), interpolation=flag)
    return Image.fromarray(big, "RGB")


def enlarge_consistent(image: Image.Image, factor: int = 2,
                       method: str = "Bicubic", passes: int = 4,
                       report: dict[str, object] | None = None) -> Image.Image:
    """Enlarge while preserving source-pixel averages, without scan deblurring.

    Interpolation changes those averages, especially next to strong edges.
    Iterative back-projection corrects that interpolation error. Its forward
    model is pixel averaging only: no Gaussian scan PSF is inverted here.
    """
    if factor < 1:
        raise ValueError("factor must be at least 1")
    if factor == 1:
        return image.copy()
    flag = {"Bicubic": cv2.INTER_CUBIC, "Lanczos": cv2.INTER_LANCZOS4,
            "Linear": cv2.INTER_LINEAR}[method]
    source = np.asarray(image.convert("RGB"), np.float32) / 255.0
    source_size = (source.shape[1], source.shape[0])
    high_size = (source.shape[1] * factor, source.shape[0] * factor)
    # An inverse correction must not invent darker ink or lighter paper than
    # any source pixel nearby. Bicubic itself can overshoot those bounds.
    neighborhood = np.ones((3, 3), np.uint8)
    low = cv2.resize(cv2.erode(source, neighborhood), high_size,
                     interpolation=cv2.INTER_NEAREST)
    high = cv2.resize(cv2.dilate(source, neighborhood), high_size,
                      interpolation=cv2.INTER_NEAREST)
    result = np.clip(cv2.resize(source, high_size, interpolation=flag), low, high)
    for _ in range(passes):
        predicted = cv2.resize(result, source_size, interpolation=cv2.INTER_AREA)
        residual = source - predicted
        correction = cv2.resize(residual, high_size, interpolation=flag)
        result = np.clip(result + correction, low, high)
    if report is not None:
        error = np.abs(cv2.resize(result, source_size,
                                  interpolation=cv2.INTER_AREA) - source)
        report["interpolation_reprojection_mae_255"] = float(error.mean() * 255)
        report["interpolation_reprojection_p95_255"] = float(
            np.percentile(error, 95) * 255)
    return Image.fromarray(np.uint8(np.rint(result * 255)), "RGB")


def bilateral_after_upscale(image: Image.Image) -> Image.Image:
    """Optionally smooth an already upscaled page without changing reconstruction."""
    rgb = np.asarray(image.convert("RGB"))
    return Image.fromarray(cv2.bilateralFilter(rgb, 5, 30, 2), "RGB")


EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".jp2"}


MAX_PIXELS = 120_000_000


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        page = ImageOps.exif_transpose(image)
        page.load()
    return page


def upscale_page(image: Image.Image, factor: int, method: str, bilateral: bool,
                 sharpen: SharpenSettings | None, report: dict,
                 interpolation_correction: bool = True) -> Image.Image:
    source = image
    if image.width * image.height * factor * factor > MAX_PIXELS:
        raise ValueError("that zoom exceeds 120 million pixels; crop the page or choose a smaller factor")
    if sharpen is not None:
        image = upscale_coverage(image, factor, sharpen, report, method=method)
    elif factor > 1:
        image = (enlarge_consistent(image, factor, method, report=report)
                 if interpolation_correction else enlarge(image, factor, method))
    if bilateral:
        image = bilateral_after_upscale(image)
    if factor > 1 and sharpen is None and bilateral and interpolation_correction:
        original = np.asarray(source.convert("RGB"), np.float32) / 255.0
        restored = np.asarray(image.convert("RGB"), np.float32) / 255.0
        error = np.abs(cv2.resize(restored, (source.width, source.height),
                                  interpolation=cv2.INTER_AREA) - original)
        report["interpolation_reprojection_mae_255"] = float(error.mean() * 255)
        report["interpolation_reprojection_p95_255"] = float(
            np.percentile(error, 95) * 255)
    if factor > 1 and sharpen is not None and bilateral and "sharpen_blur" in report:
        # The optional final filter changes the exported pixels, so report the
        # cycle error of those pixels rather than the pre-filter intermediate.
        original = 1.0 - np.asarray(source.convert("RGB"), np.float32).min(axis=2) / 255.0
        restored = 1.0 - np.asarray(image.convert("RGB"), np.float32).min(axis=2) / 255.0
        error = np.abs(forward_scan(restored, factor, float(report["sharpen_blur"]))
                       - original)
        report["reprojection_mae_255"] = float(error.mean() * 255)
        report["reprojection_p95_255"] = float(np.percentile(error, 95) * 255)
    return image


def run(path: Path, out: Path, args: argparse.Namespace) -> Path:
    sharpen = SharpenSettings(
        enabled=True, blur=args.amount, iterations=args.passes, smoothing=args.smoothing,
        per_component=not args.no_per_letter).validate() if args.deblur_scan else None
    source = load_image(path)
    report: dict[str, object] = {}
    result = upscale_page(source, args.factor, args.method, args.bilateral,
                          sharpen, report, not args.no_interpolation_correction)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{path.stem}-x{args.factor}.png"
    result.save(target)
    print(f"{path.name}: {source.width}x{source.height} -> {result.width}x{result.height}  {target}")
    if "reprojection_mae_255" in report:
        print(f"   scan reprojection error: mean {report['reprojection_mae_255']:.2f}, "
              f"95th percentile {report['reprojection_p95_255']:.2f} / 255")
    if "interpolation_reprojection_mae_255" in report:
        print(f"   source-pixel error: mean {report['interpolation_reprojection_mae_255']:.2f}, "
              f"95th percentile {report['interpolation_reprojection_p95_255']:.2f} / 255")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upscale without changing the scan's existing blur.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, help="output folder (default: 'upscaled' next to each image)")
    parser.add_argument("--factor", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--method", default="Bicubic", choices=("Bicubic", "Lanczos", "Linear"))
    parser.add_argument("--bilateral", action="store_true", help="bilateral filter after enlargement")
    parser.add_argument("--no-interpolation-correction", "--no-deconvolve",
                        dest="no_interpolation_correction", action="store_true",
                        help="plain interpolation, with no source-pixel correction")
    parser.add_argument("--deblur-scan", action="store_true",
                        help="also undo blur already present in the source scan")
    parser.add_argument("--amount", type=float, help="scan blur to undo, in source pixels (requires --deblur-scan)")
    parser.add_argument("--passes", type=int, help="scan deblurring passes (requires --deblur-scan)")
    parser.add_argument("--smoothing", type=float, default=1.0, help="along-stroke smoothing")
    parser.add_argument("--no-per-letter", action="store_true", help="measure the blur once for the page")
    args = parser.parse_args(argv)
    if not args.deblur_scan and (args.amount is not None or args.passes is not None or
                                 args.smoothing != 1.0 or args.no_per_letter):
        parser.error("--amount, --passes, --smoothing and --no-per-letter require --deblur-scan")
    if args.deblur_scan and args.no_interpolation_correction:
        parser.error("--deblur-scan cannot be combined with --no-interpolation-correction")

    files: list[Path] = []
    for item in args.inputs:
        files += (sorted(p for p in item.iterdir() if p.suffix.lower() in EXTENSIONS)
                  if item.is_dir() else [item])
    if not files:
        parser.error("no images found")
    failed = 0
    for path in files:
        try:
            run(path, args.out or path.parent / "upscaled", args)
        except Exception as error:
            failed += 1
            print(f"{path.name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Separate the paper from the inks.

    uv run python separate.py scan.jpg [more.jpg | folder ...] [-o out_dir]
        [--color NAME=#hex ...] [--add-ink #hex ...] [--edge-sensitivity 1.0]
        [--keep-marks] [--no-layers]

Writes, per scan, into the output folder (default: a "separated" folder next to the scan):
  <name>-clean.png          the page with the paper white
  <name>-transparent.png    the page with the paper taken away (RGBA)
  <name>-<ink>.png          one transparent layer per ink ("dark-ink", "ink-1", ...)
The inks are named as in the file names: dark-ink, ink-1, ink-2, ... (the summary line lists
the ones found). --color dark-ink=#000000 prints an ink in another color; --add-ink adds an
ink that detection missed (it becomes added-ink-1, added-ink-2, ...). Enlarging and sharpening are the other tool: upscale.py."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def smoothstep(low: float, high: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ink_coverage(contrast: np.ndarray, floor: np.ndarray, gamma: float = 0.85) -> np.ndarray:
    """Keep a scan's partial edge coverage instead of making it solid ink."""
    normalized = np.clip((contrast - floor) / np.maximum(1.0 - floor, 0.01), 0.0, 1.0)
    return np.power(normalized, gamma)


def local_support_threshold(contrast: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Estimate the grain cutoff in overlapping neighborhoods of a scan."""
    obvious_ink = np.uint8(contrast > 0.30)
    nearby_ink = cv2.dilate(obvious_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                    (31, 31)))
    quiet = (nearby_ink == 0) & (paper != 0)
    samples = contrast[quiet][::13]
    fallback = float(np.clip(np.quantile(samples, 0.95) + 0.02, 0.07, 0.22)) if samples.size else 0.14
    height, width = contrast.shape
    tile = max(128, round(min(height, width) / 12))
    rows = (height + tile - 1) // tile
    cols = (width + tile - 1) // tile
    estimates = np.full((rows, cols), fallback, dtype=np.float32)
    for row in range(rows):
        y0, y1 = row * tile, min((row + 1) * tile, height)
        for col in range(cols):
            x0, x1 = col * tile, min((col + 1) * tile, width)
            patch = contrast[y0:y1, x0:x1][quiet[y0:y1, x0:x1]][::7]
            if patch.size >= 100:
                estimates[row, col] = np.clip(np.quantile(patch, 0.95) + 0.02,
                                              0.07, 0.22)
    # Smooth the grid to avoid visible tile boundaries in thin strokes.
    estimates = cv2.GaussianBlur(estimates, (3, 3), 0.7)
    return cv2.resize(estimates, (width, height), interpolation=cv2.INTER_LINEAR)


def sobel_strength(channel: np.ndarray) -> np.ndarray:
    """Return a normalized edge map for one ink feature channel."""
    dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(dx, dy) / 4.0


def estimate_color_paper(rgb: np.ndarray, *, edge_cutoff: float = 0.075,
                         exclusion_radius: int = 8,
                         tile_size: int | None = None,
                         neighbor_tolerance: float = 0.11,
                         manual_samples: list[tuple[float, float]] | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate paper from sparse regions safely away from printed edges."""
    height, width = rgb.shape[:2]
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    smoothed = cv2.GaussianBlur(rgb, (0, 0), 3)
    edge = np.maximum.reduce([sobel_strength(smoothed[..., c]) for c in range(3)])
    radius = max(1, int(exclusion_radius))
    near_print = cv2.dilate(np.uint8(edge > edge_cutoff),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                      (2 * radius + 1, 2 * radius + 1))) > 0
    safe = (luminance > 0.3) & ~near_print
    cell = (max(8, int(tile_size)) if tile_size is not None else
            max(32, min(64, round(min(height, width) / 12))))
    rows, columns = math.ceil(height / cell), math.ceil(width / cell)
    samples = np.zeros((rows, columns, 3), np.float32)
    available = np.zeros((rows, columns), bool)
    sample_mask = np.zeros((height, width), np.uint8)
    for row in range(rows):
        y0, y1 = row * cell, min((row + 1) * cell, height)
        for column in range(columns):
            x0, x1 = column * cell, min((column + 1) * cell, width)
            candidates = safe[y0:y1, x0:x1]
            if candidates.sum() < max(12, candidates.size * 0.015):
                continue
            colors = rgb[y0:y1, x0:x1][candidates]
            lights = luminance[y0:y1, x0:x1][candidates]
            chosen = lights >= np.quantile(lights, 0.55)
            samples[row, column] = np.median(colors[chosen], axis=0)
            available[row, column] = True
            tile_mask = sample_mask[y0:y1, x0:x1]
            tile_mask[candidates & (luminance[y0:y1, x0:x1] >= np.quantile(lights, 0.55))] = 255
    manual_cells: list[tuple[int, int]] = []
    valid_manual_points: list[tuple[float, float]] = []
    for x, y in manual_samples or []:
        if not (math.isfinite(x) and math.isfinite(y) and
                0 <= x < width and 0 <= y < height):
            continue
        px, py = int(x), int(y)
        radius = max(3, min(8, cell // 8))
        x0, x1 = max(0, px - radius), min(width, px + radius + 1)
        y0, y1 = max(0, py - radius), min(height, py + radius + 1)
        row, column = py // cell, px // cell
        samples[row, column] = np.median(rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0)
        available[row, column] = True
        sample_mask[y0:y1, x0:x1] = 255
        manual_cells.append((row, column))
        valid_manual_points.append((x, y))
    if not available.any():
        fallback = np.quantile(rgb.reshape(-1, 3), 0.8, axis=0)
        return np.broadcast_to(fallback, rgb.shape).copy(), sample_mask

    # Start with the dominant paper color, then follow gradual changes
    # across adjacent tiles. Abruptly different solid ink interiors are rejected.
    reference = np.median(samples[available], axis=0)
    seed = available & (np.max(np.abs(samples - reference), axis=2) < 0.10)
    for row, column in manual_cells:
        seed[row, column] = True
    if not seed.any():
        seed = available
    accepted = seed.copy()
    frontier = list(zip(*np.nonzero(seed)))
    while frontier:
        row, column = frontier.pop()
        for nr, nc in ((row-1,column),(row+1,column),(row,column-1),(row,column+1)):
            if (0 <= nr < rows and 0 <= nc < columns and available[nr,nc]
                    and not accepted[nr,nc]
                    and np.max(np.abs(samples[nr,nc] - samples[row,column])) < neighbor_tolerance):
                accepted[nr,nc] = True
                frontier.append((nr,nc))
    for row, column in zip(*np.nonzero(available & ~accepted)):
        sample_mask[row*cell:min((row+1)*cell,height),
                    column*cell:min((column+1)*cell,width)] = 0
    grid = np.uint8(np.round(np.clip(samples, 0, 1) * 255))
    filled = cv2.inpaint(grid, np.uint8(~accepted) * 255, 7, cv2.INPAINT_TELEA)
    smooth = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 2.0) / 255
    background = cv2.resize(smooth, (width, height), interpolation=cv2.INTER_CUBIC)
    if manual_cells:
        baseline = background.copy()
        correction = np.zeros_like(background)
        weights = np.zeros((height, width), np.float32)
        sigma = max(12.0, 1.5 * cell)
        radius = round(3 * sigma)
        for (x, y), (row, column) in zip(valid_manual_points, manual_cells):
            px, py = int(x), int(y)
            x0, x1 = max(0, px - radius), min(width, px + radius + 1)
            y0, y1 = max(0, py - radius), min(height, py + radius + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            weight = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma))
            delta = samples[row, column] - baseline[py, px]
            correction[y0:y1, x0:x1] += weight[..., None] * delta
            weights[y0:y1, x0:x1] += weight
        background += correction / np.maximum(weights[..., None], 1.0)
    return np.clip(background, 0.08, 1.0), sample_mask


def diagnostic_image(strength: np.ndarray) -> Image.Image:
    """Display a normalized edge or fine-detail response as white on black."""
    return Image.fromarray(np.uint8(np.round(255 * np.clip(strength * 4, 0, 1))), "L")


def component_means(labels: np.ndarray, values: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Mean of `values` over each connected component (label 0 is background).

    Only foreground pixels are summed; weighting the whole page is several
    times slower and the background mean is never used."""
    foreground = labels > 0
    sums = np.bincount(labels[foreground], weights=values[foreground],
                       minlength=len(areas))
    return sums / np.maximum(areas, 1)


def suppress_fine_noise(
    mask: np.ndarray, strength: np.ndarray, paper_mask: np.ndarray,
    amount: float, *, protected: np.ndarray | None = None,
    report: dict[str, object] | None = None,
    diagnostics: dict[str, Image.Image] | None = None,
) -> np.ndarray:
    """Remove isolated fine marks, but preserve edge loops enclosing printed areas."""
    if amount == 0 and diagnostics is None:
        if report is not None:
            report["fine_noise_removed"] = 0
        return mask
    fine = np.maximum(strength - cv2.GaussianBlur(strength, (0, 0), 1.1), 0.0)
    if diagnostics is not None:
        diagnostics["High frequencies"] = diagnostic_image(fine)
    if amount == 0 or not np.any(mask):
        if report is not None:
            report["fine_noise_removed"] = 0
        if diagnostics is not None:
            diagnostics["Removed fine noise"] = Image.fromarray(
                np.zeros(mask.shape, dtype=np.uint8), "L")
        return mask
    quiet = (paper_mask != 0) & ~mask & (strength < 0.25)
    samples = fine[quiet][::17]
    paper_frequency = float(np.quantile(samples, 0.99)) if samples.size >= 100 else 0.02
    fine_cutoff = min(0.35, 0.08 + 0.03 * amount + 2.5 * paper_frequency)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(np.uint8(mask), 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    small_limit = max(4, round(8 * (min(mask.shape) / 2000) ** 2 * amount))
    large = areas >= max(16, 3 * small_limit)
    large[0] = False
    radius = max(9, round(min(mask.shape) / 120))
    nearby_large = cv2.dilate(
        np.uint8(large[labels]),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) != 0
    near_ink = np.bincount(labels[nearby_large], minlength=count) > 0
    density = cv2.blur(np.float32(mask), (2 * radius + 1, 2 * radius + 1))
    centers_x = np.clip(centroids[:, 0].astype(int), 0, mask.shape[1] - 1)
    centers_y = np.clip(centroids[:, 1].astype(int), 0, mask.shape[0] - 1)
    local_density = density[centers_y, centers_x]
    mean_fine = component_means(labels, fine, areas)
    mean_strength = component_means(labels, strength, areas)
    is_protected = (np.bincount(labels[protected], minlength=count) > 0
                    if protected is not None else np.zeros(count, dtype=bool))
    remove = ((areas <= small_limit) & ~near_ink & ~is_protected &
              (local_density < 0.06) &
              (mean_fine > 0.30 * mean_strength) &
              (mean_fine <= fine_cutoff))
    remove[0] = False
    # Equal-length edge fragments can describe very different marks. A closed
    # outline around a light interior is printed structure, even if its stroke
    # has as few pixels as an isolated scratch. Inspect only removal candidates.
    for component in np.flatnonzero(remove):
        x, y, width, height, _ = stats[component]
        outline = np.uint8(labels[y:y + height, x:x + width] == component)
        contours, hierarchy = cv2.findContours(outline, cv2.RETR_CCOMP,
                                                cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and any(
            parent >= 0 and cv2.contourArea(contour) >= max(2, small_limit / 5)
            for contour, parent in zip(contours, hierarchy[0, :, 3])
        ):
            remove[component] = False
    if report is not None:
        report["fine_noise_removed"] = int(np.count_nonzero(remove))
        report["paper_frequency"] = paper_frequency
        report["fine_noise_cutoff"] = fine_cutoff
    if diagnostics is not None:
        diagnostics["Removed fine noise"] = Image.fromarray(
            np.uint8(remove[labels]) * 255, "L")
    return mask & ~remove[labels]


def remove_paper_specks(
    result: np.ndarray, amount: float, *,
    report: dict[str, object] | None = None,
    diagnostics: dict[str, Image.Image] | None = None,
) -> np.ndarray:
    """Whiten disconnected marks on cleaned paper without filtering ink edges."""
    if amount == 0:
        return result
    darkness = 1.0 - np.min(result, axis=2)
    mark = darkness > 0.025
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mark), 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    scale = min(result.shape[:2]) / 1000
    small_limit = min(96, max(12, round(24 * scale * scale))) * amount
    large = areas > max(80, 4 * small_limit)
    large[0] = False
    radius = max(5, round(min(result.shape[:2]) / 180))
    nearby_large = cv2.dilate(
        np.uint8(large[labels]),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) != 0
    near_ink = np.bincount(labels[nearby_large], minlength=count) > 0
    density = cv2.blur(np.float32(mark), (2 * radius + 1, 2 * radius + 1))
    mean_density = component_means(labels, density, areas)
    repeated_marks = mark & (areas[labels] <= small_limit)
    pattern_density = cv2.blur(np.float32(repeated_marks), (31, 31))
    pattern_zone = cv2.dilate(
        np.uint8(pattern_density >= 0.07),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) != 0
    in_pattern = np.bincount(labels[pattern_zone], minlength=count) > 0
    total_density = cv2.blur(np.float32(mark), (31, 31))
    mean_total_density = component_means(labels, total_density, areas)
    remove = ((areas <= small_limit) & ~near_ink & (mean_density < 0.12) &
              (mean_total_density < 0.07) & ~in_pattern)
    remove[0] = False
    for component in np.flatnonzero(remove):
        x, y, width, height, _ = stats[component]
        outline = np.uint8(labels[y:y + height, x:x + width] == component)
        contours, hierarchy = cv2.findContours(outline, cv2.RETR_CCOMP,
                                                cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and any(
            parent >= 0 and cv2.contourArea(contour) >= 2
            for contour, parent in zip(contours, hierarchy[0, :, 3])
        ):
            remove[component] = False
    removed = remove[labels]
    if report is not None:
        report["paper_specks_removed"] = int(np.count_nonzero(remove))
        report["fine_noise_removed"] = int(report.get("fine_noise_removed", 0)) + int(np.count_nonzero(remove))
    if diagnostics is not None:
        previous = np.asarray(diagnostics["Removed fine noise"]) != 0
        diagnostics["Removed fine noise"] = Image.fromarray(
            np.uint8(previous | removed) * 255, "L")
    # Clear the pale antialias fringe of each removed dot as well.
    fringe = cv2.dilate(np.uint8(removed), np.ones((3, 3), np.uint8)) != 0
    erase = removed | (fringe & (darkness < 0.08))
    result[erase] = 1.0
    return result


def suppress_paper_tint_near_neutral_ink(
    retained: np.ndarray, neutral: np.ndarray, spot_strength: np.ndarray,
    purity: np.ndarray, purity_cutoff: float, *,
    report: dict[str, object] | None = None,
    diagnostics: dict[str, Image.Image] | None = None,
) -> np.ndarray:
    """Clear faint chromatic paper residue in gaps enclosed by dark printing."""
    neutral_core = retained & (neutral > 0.35) & (purity < 0.40)
    spot_core = retained & (spot_strength > 0.25) & (purity > purity_cutoff)
    removed = np.zeros(retained.shape, dtype=bool)
    if np.any(neutral_core):
        neutral_distance = cv2.distanceTransform(np.uint8(~neutral_core), cv2.DIST_L2, 3)
        if np.any(spot_core):
            spot_distance = cv2.distanceTransform(np.uint8(~spot_core), cv2.DIST_L2, 3)
        else:
            spot_distance = np.full(retained.shape, np.inf, dtype=np.float32)
        removed = (retained & (neutral < 0.20) &
                   (spot_strength > 0.06) & (spot_strength < 0.25) &
                   (purity > 0.55) & (neutral_distance <= 4) &
                   (spot_distance > neutral_distance + 3))
    if report is not None:
        report["paper_tint_pixels_removed"] = int(removed.sum())
    if diagnostics is not None:
        diagnostics["Removed paper tint"] = Image.fromarray(np.uint8(removed) * 255, "L")
    return retained & ~removed


def suppress_non_ink_edge_color(
    retained: np.ndarray, normalized: np.ndarray, ink_strength: np.ndarray,
    neutral: np.ndarray, spot_strength: np.ndarray, purity: np.ndarray,
    purity_cutoff: float, palette: list[dict[str, object]], groups: np.ndarray, *,
    report: dict[str, object] | None = None,
    diagnostics: dict[str, Image.Image] | None = None,
) -> np.ndarray:
    """Reject weak edge colors that cannot be a blend of paper and nearby ink."""
    cores: list[tuple[np.ndarray, np.ndarray]] = []
    neutral_core = retained & (neutral > 0.35) & (purity < 0.40)
    if np.count_nonzero(neutral_core) >= 20:
        cores.append((neutral_core, np.median(normalized[neutral_core][::11], axis=0)))
    if palette:
        hue, saturation, lightness = hls_bins(normalized)
        assignment = groups[hue, saturation, lightness]
        for spot in palette:
            core = (retained & (spot_strength > 0.25) &
                    (purity > purity_cutoff) & (assignment == int(spot["id"])))
            if np.count_nonzero(core) >= 20:
                cores.append((core, np.asarray(spot["average_rgb"], dtype=np.float32)))
    removed = np.zeros(retained.shape, dtype=bool)
    if cores:
        nearest = np.full(retained.shape, np.inf, dtype=np.float32)
        distances: list[np.ndarray] = []
        for core, _ in cores:
            distance = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 3)
            distances.append(distance)
            np.minimum(nearest, distance, out=nearest)
        radius = max(3, round(min(retained.shape) / 450))
        candidate = retained & (ink_strength < 0.26) & (nearest <= radius)
        explained = np.zeros(retained.shape, dtype=bool)
        for (_, color), distance in zip(cores, distances):
            selected = candidate & (distance <= radius + 2)
            if not np.any(selected):
                continue
            absorption = 1.0 - normalized[selected]
            direction = 1.0 - color
            fraction = np.maximum(0.0, (absorption @ direction) /
                                  max(float(direction @ direction), 1e-5))
            error = np.linalg.norm(absorption - fraction[:, None] * direction, axis=1)
            relative = error / np.maximum(np.linalg.norm(absorption, axis=1), 0.03)
            explained[selected] |= (error <= 0.065) | (relative <= 0.35)
        removed = candidate & ~explained
    if report is not None:
        report["non_ink_edge_pixels_removed"] = int(removed.sum())
    if diagnostics is not None:
        diagnostics["Removed non-ink edge color"] = Image.fromarray(
            np.uint8(removed) * 255, "L")
    return retained & ~removed


def remove_scanner_edges(image: Image.Image) -> Image.Image:
    """Whiten narrow, page-length scan bars at the outer margin."""
    pixels = np.asarray(image).copy()
    intensity = pixels if pixels.ndim == 2 else np.min(pixels, axis=2)
    dark = intensity < 180
    height, width = dark.shape
    for side, profile in (
        ("top", dark.mean(axis=1)),
        ("bottom", dark.mean(axis=1)[::-1]),
        ("left", dark.mean(axis=0)),
        ("right", dark.mean(axis=0)[::-1]),
    ):
        axis_length = height if side in {"top", "bottom"} else width
        limit = max(50, int(0.10 * axis_length))
        line = np.convolve(profile[:limit], np.ones(5) / 5, mode="same")
        dense = line > 0.20
        starts = np.flatnonzero(dense & ~np.r_[False, dense[:-1]])
        ends = np.flatnonzero(dense & ~np.r_[dense[1:], False]) + 1
        max_thickness = max(12, int(0.012 * axis_length))
        for start, end in zip(starts, ends):
            if (start > 0.05 * axis_length or end - start > max_thickness or
                    float(np.max(line[start:end])) < 0.50):
                continue
            following = line[end:min(limit, end + max_thickness)]
            if following.size < 8 or float(np.mean(following)) > 0.08:
                continue
            cutoff = min(axis_length, end + 6)
            if side == "top":
                pixels[:cutoff, ...] = 255
            elif side == "bottom":
                pixels[height - cutoff:, ...] = 255
            elif side == "left":
                pixels[:, :cutoff, ...] = 255
            else:
                pixels[:, width - cutoff:, ...] = 255
            break
    return Image.fromarray(pixels, image.mode)


HUE_BINS = 180  # OpenCV HLS uses two degrees per hue unit.


TONE_BINS = 12


def hls_bins(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hls = cv2.cvtColor(np.uint8(np.round(np.clip(rgb, 0, 1) * 255)), cv2.COLOR_RGB2HLS)
    hue = hls[..., 0].astype(np.int16) % HUE_BINS
    saturation = np.minimum(hls[..., 2].astype(np.int16) * TONE_BINS // 256, TONE_BINS - 1)
    lightness = np.minimum(hls[..., 1].astype(np.int16) * TONE_BINS // 256, TONE_BINS - 1)
    return hue, saturation, lightness


def nearest_spot_groups(peaks: list[tuple[int, int, int]]) -> np.ndarray:
    """Assign each HLS bin to its nearest ink peak, wrapping hue at red."""
    if not peaks:
        return np.full((HUE_BINS, TONE_BINS, TONE_BINS), -1, dtype=np.int16)
    hue, sat, light = np.indices((HUE_BINS, TONE_BINS, TONE_BINS))
    best = np.full(hue.shape, np.inf, dtype=np.float32)
    groups = np.zeros(hue.shape, dtype=np.int16)
    for index, (ph, ps, pl) in enumerate(peaks):
        hue_distance = np.minimum(np.abs(hue - ph), HUE_BINS - np.abs(hue - ph)) / 12
        distance = hue_distance ** 2 + ((sat - ps) / 2) ** 2 + ((light - pl) / 2) ** 2
        closer = distance < best
        groups[closer] = index
        best[closer] = distance[closer]
    return groups


def spot_gradient_map(normalized: np.ndarray, source_average: np.ndarray,
                      target_color: np.ndarray) -> np.ndarray:
    """Map paper-to-ink tones through a spot's measured average color."""
    absorption = 1.0 - source_average
    strength = np.sum((1.0 - normalized) * absorption, axis=2) / max(
        float(np.sum(absorption ** 2)), 1e-6)
    # The detected average maps to the chosen color; lighter and darker print
    # retain their relative tone instead of receiving one flat replacement.
    return np.clip(1.0 - np.clip(strength, 0, 2.5)[..., None] *
                   (1.0 - target_color), 0.0, 1.0)


def detect_spot_colors(
    normalized: np.ndarray, colored: np.ndarray
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find separate ink populations in a three-dimensional HLS density."""
    locations = np.flatnonzero(colored.ravel())
    empty = np.zeros((HUE_BINS, TONE_BINS), dtype=np.float32)
    if locations.size < 20:
        return [], nearest_spot_groups([]), np.zeros(HUE_BINS, dtype=np.float32), empty, empty.copy()
    locations = locations[::max(1, locations.size // 20000)]
    sampled_rgb = normalized.reshape(-1, 3)[locations]
    hue, sat, light = hls_bins(sampled_rgb[None, ...])
    hue, sat, light = hue[0], sat[0], light[0]
    flat_bins = (hue * TONE_BINS + sat) * TONE_BINS + light
    density = np.bincount(flat_bins, minlength=HUE_BINS * TONE_BINS ** 2)
    density = density.reshape(HUE_BINS, TONE_BINS, TONE_BINS).astype(np.float32)
    # Smooth neighboring tone bins and circular hue bins before peak finding.
    smooth = np.stack([cv2.GaussianBlur(plane, (3, 3), 0.8) for plane in density])
    smooth = (np.roll(smooth, 2, axis=0) + 2 * np.roll(smooth, 1, axis=0) +
              3 * smooth + 2 * np.roll(smooth, -1, axis=0) +
              np.roll(smooth, -2, axis=0)) / 9
    local_max = np.stack([cv2.dilate(plane, np.ones((3, 3), np.uint8)) for plane in smooth])
    local_max = np.maximum.reduce((np.roll(local_max, 1, axis=0), local_max,
                                   np.roll(local_max, -1, axis=0)))
    candidates = np.argwhere((smooth >= local_max) &
                             (smooth >= max(2.0, 0.001 * len(locations))))
    candidates = sorted((tuple(map(int, peak)) for peak in candidates),
                        key=lambda peak: -smooth[peak])
    peaks: list[tuple[int, int, int]] = []
    for candidate in candidates:
        ch, cs, cl = candidate
        separate = True
        for ph, ps, pl in peaks:
            dh = (ch - ph + HUE_BINS // 2) % HUE_BINS - HUE_BINS // 2
            if abs(dh) <= 4 and abs(cs - ps) <= 1 and abs(cl - pl) <= 1:
                separate = False
                break
            steps = max(3, 2 * max(abs(dh), abs(cs - ps), abs(cl - pl)))
            positions = np.linspace(0, 1, steps)
            line = smooth[(np.round(ph + positions * dh).astype(int) % HUE_BINS,
                           np.round(ps + positions * (cs - ps)).astype(int),
                           np.round(pl + positions * (cl - pl)).astype(int))]
            if np.min(line) > 0.60 * min(smooth[candidate], smooth[ph, ps, pl]):
                separate = False
                break
        if separate:
            peaks.append(candidate)
    if not peaks:
        peaks = [tuple(map(int, np.unravel_index(np.argmax(smooth), smooth.shape)))]
    peaks.sort()
    groups = nearest_spot_groups(peaks)
    assignments = groups[hue, sat, light]
    minimum_count = max(20, round(0.01 * len(locations)))
    peaks = [peak for index, peak in enumerate(peaks)
             if np.count_nonzero(assignments == index) >= minimum_count]
    groups = nearest_spot_groups(peaks)
    assignments = groups[hue, sat, light]
    palette: list[dict[str, object]] = []
    for index, peak in enumerate(peaks):
        members = assignments == index
        count = int(np.count_nonzero(members))
        representative = np.mean(sampled_rgb[members], axis=0)
        channels = np.uint8(np.round(np.clip(representative, 0, 1) * 255))
        palette.append({"id": index,
                        "color": "#" + "".join(f"{int(channel):02x}" for channel in channels),
                        "average_rgb": representative.tolist(),
                        "pixels": count, "peak": peak[0],
                        "peak_saturation": peak[1], "peak_lightness": peak[2]})
    return (palette, groups, density.sum(axis=(1, 2)), density.sum(axis=2),
            density.sum(axis=1))


def estimate_spot_purity_cutoff(
    purity: np.ndarray, ink_strength: np.ndarray, retained: np.ndarray
) -> float:
    """Find the valley between neutral ink and chromatic ink populations."""
    samples = purity[retained & (ink_strength > 0.12)][::17]
    if samples.size < 100:
        return 0.45
    histogram, _ = np.histogram(samples, bins=64, range=(0, 1))
    smooth = np.convolve(histogram, [1, 2, 3, 2, 1], mode="same") / 9
    neutral_peak = int(np.argmax(smooth[:20]))
    color_peak = 20 + int(np.argmax(smooth[20:]))
    between = smooth[neutral_peak + 2:color_peak - 1]
    if (between.size < 3 or smooth[color_peak] < max(3, 0.025 * smooth[neutral_peak]) or
            float(np.min(between)) > 0.7 * min(smooth[neutral_peak], smooth[color_peak])):
        return 0.45
    valley = neutral_peak + 2 + int(np.argmin(between))
    return float(np.clip((valley + 0.5) / 64, 0.25, 0.60))


def clean_monochrome(image: Image.Image, background_size: int, noise_floor: float | None,
                     fine_noise: float, report: dict[str, object] | None,
                     diagnostics: dict[str, Image.Image] | None,
                     *, paper_correction: bool = True,
                     ink_support_scale: float = 1.0,
                     min_component_area: int | None = None) -> Image.Image:
    """Separate monochrome ink from uneven paper using seeded local contrast."""
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    # Ignore dark ink when interpolating the paper's slowly varying brightness.
    paper = (gray > 0.52).astype(np.float32)
    sigma = background_size / 2
    weight = smooth_wide(paper, sigma)
    background = (smooth_wide(gray * paper, sigma) /
                  np.maximum(weight, 0.001) if paper_correction else
                  np.ones_like(gray))
    contrast = np.clip(1.0 - gray / np.maximum(background, 0.15), 0.0, 1.0)
    if diagnostics is not None:
        diagnostics["Paper corrected"] = Image.fromarray(
            np.uint8(np.round(255 * (1.0 - contrast))), "L")
        diagnostics["Sobel: ink"] = diagnostic_image(sobel_strength(contrast))

    # Each retained component needs a dark center. This rejects paper grain
    # while allowing lighter antialiased pixels to stay attached to real ink.
    if noise_floor is None:
        support_threshold = local_support_threshold(contrast, paper)
    else:
        support_threshold = np.full(gray.shape, max(0.08, 4 * noise_floor),
                                    dtype=np.float32)
    support_threshold *= ink_support_scale
    support = np.uint8(contrast > support_threshold)
    core = contrast > support_threshold + np.maximum(0.05, 0.55 * support_threshold)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
    seeded = np.bincount(labels[core], minlength=count) > 0
    min_area = (int(min_component_area) if min_component_area is not None else
                max(6, round((min(gray.shape) / 2000) ** 2 * 5)))
    large_area = max(35, 3 * min_area)
    large = seeded & (stats[:, cv2.CC_STAT_AREA] >= large_area)
    large[0] = False
    radius = max(8, round(min(gray.shape) / 300))
    neighborhood = cv2.dilate(np.uint8(large[labels]),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                        (2 * radius + 1, 2 * radius + 1)))
    nearby = np.bincount(labels[neighborhood != 0], minlength=count) > 0
    strong = np.bincount(labels[contrast > 0.55], minlength=count) > 0
    keep = large | (seeded & strong & nearby &
                    (stats[:, cv2.CC_STAT_AREA] >= min_area))
    keep[0] = False
    coverage = ink_coverage(contrast, np.maximum(0.06, support_threshold * 0.55)) * keep[labels]
    # Repeated pale ornament may lack a dark center in individual strokes.
    # Apply a more sensitive response only where nearby marks form a pattern.
    texture_density = cv2.blur(np.float32(contrast > 0.12), (41, 41))
    detail_zone = cv2.morphologyEx(np.uint8(texture_density > 0.25),
                                   cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                             (31, 31)))
    detail_zone = detail_zone != 0
    detail_coverage = ink_coverage(contrast,
                                   np.clip(0.35 * support_threshold, 0.035, 0.08)) * detail_zone
    coverage = np.maximum(coverage, detail_coverage)
    if diagnostics is not None:
        diagnostics["Ink selected"] = Image.fromarray(
            np.uint8(np.round(255 * (1.0 - coverage))), "L")
    fine_mask = coverage > 0.06
    retained = suppress_fine_noise(fine_mask, contrast, paper, fine_noise,
                                   protected=detail_zone, report=report,
                                   diagnostics=diagnostics)
    coverage[fine_mask & ~retained] = 0
    result = np.uint8(np.round(255 * (1.0 - coverage)))
    return Image.fromarray(result, "L")


def smooth_wide(plane: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that stays fast for very wide kernels.

    Past a few pixels of sigma the result is already smooth, so blur a
    shrunken copy (about 2 px of sigma) and enlarge it again."""
    if sigma <= 6:
        return cv2.GaussianBlur(plane, (0, 0), sigma)
    step = int(sigma // 3)
    height, width = plane.shape[:2]
    # Reflect a margin (a whole number of shrunken pixels) so edges blur the
    # same way as at full size, and so the shrink ratio is exactly `step`.
    margin = step * math.ceil(3 * sigma / step)
    bottom = margin + (-(height + 2 * margin)) % step
    right = margin + (-(width + 2 * margin)) % step
    padded = cv2.copyMakeBorder(plane, margin, bottom, margin, right,
                                cv2.BORDER_REFLECT_101)
    small = cv2.resize(padded, (padded.shape[1] // step, padded.shape[0] // step),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / step)
    big = cv2.resize(small, (padded.shape[1], padded.shape[0]),
                     interpolation=cv2.INTER_CUBIC)
    return big[margin:margin + height, margin:margin + width]


def correct_monochrome_paper(image: Image.Image, background_size: int) -> Image.Image:
    """Return only the monochrome paper-normalization stage."""
    gray = np.asarray(image.convert("L"), np.float32) / 255.0
    paper = np.float32(gray > 0.52)
    sigma = background_size / 2
    weight = smooth_wide(paper, sigma)
    background = smooth_wide(gray * paper, sigma) / np.maximum(weight, 0.001)
    normalized = np.clip(gray / np.maximum(background, 0.15), 0, 1)
    return Image.fromarray(np.uint8(np.rint(normalized * 255)), "L")


def clean_page(
    image: Image.Image,
    *,
    spot_color: np.ndarray | None = None,
    spot_overrides: dict[int, np.ndarray] | None = None,
    edge_sensitivity: float = 1.0,
    background_size: int | None = None,
    noise_floor: float | None = None,
    fine_noise: float = 1.0,
    paper_correction: bool = True,
    ink_selection: bool = True,
    fine_noise_enabled: bool = True,
    speck_cleanup: bool = True,
    scanner_edge_cleanup: bool = True,
    paper_tint_cleanup: bool = True,
    non_ink_color_cleanup: bool = True,
    paper_edge_cutoff: float = 0.075,
    paper_exclusion_radius: int = 8,
    paper_tile_size: int | None = None,
    paper_neighbor_tolerance: float = 0.11,
    manual_paper_samples: list[tuple[float, float]] | None = None,
    paper_samples_override: np.ndarray | None = None,
    ink_edge_cutoff: float = 0.12,
    ink_support_scale: float = 1.0,
    min_component_area: int | None = None,
    spot_purity_cutoff: float | None = None,
    report: dict[str, object] | None = None,
    diagnostics: dict[str, Image.Image] | None = None,
) -> Image.Image:
    """Return a white page with continuous-tone ink edges."""
    if background_size is None:
        background_size = max(181, round(min(image.size) * 0.038) | 1)
    if background_size < 3 or background_size % 2 == 0:
        raise ValueError("background_size must be an odd integer >= 3")
    if noise_floor is not None and not 0 <= noise_floor <= 0.10:
        raise ValueError("noise_floor must be between 0 and 0.10")
    if not math.isfinite(edge_sensitivity) or edge_sensitivity < 0.5:
        raise ValueError("edge_sensitivity must be a finite number >= 0.5")
    if not math.isfinite(fine_noise) or not 0 <= fine_noise <= 3:
        raise ValueError("fine_noise must be between 0 and 3")
    if not 0.01 <= paper_edge_cutoff <= 0.5:
        raise ValueError("paper_edge_cutoff must be between 0.01 and 0.5")
    if not 1 <= paper_exclusion_radius <= 64:
        raise ValueError("paper_exclusion_radius must be between 1 and 64")
    if paper_tile_size is not None and not 8 <= paper_tile_size <= 512:
        raise ValueError("paper_tile_size must be between 8 and 512")
    if not 0.01 <= paper_neighbor_tolerance <= 0.5:
        raise ValueError("paper_neighbor_tolerance must be between 0.01 and 0.5")
    if not 0.02 <= ink_edge_cutoff <= 0.5:
        raise ValueError("ink_edge_cutoff must be between 0.02 and 0.5")
    if not 0.25 <= ink_support_scale <= 4:
        raise ValueError("ink_support_scale must be between 0.25 and 4")
    if min_component_area is not None and not 1 <= min_component_area <= 1000:
        raise ValueError("min_component_area must be between 1 and 1000")
    if spot_purity_cutoff is not None and not 0.1 <= spot_purity_cutoff <= 0.9:
        raise ValueError("spot_purity_cutoff must be between 0.1 and 0.9")
    fine_amount = fine_noise if fine_noise_enabled else 0.0

    def finish(image_result: Image.Image) -> Image.Image:
        return remove_scanner_edges(image_result) if scanner_edge_cleanup else image_result

    if image.mode in {"1", "L", "LA"}:
        if report is not None:
            report["mode"] = "monochrome"
        if not ink_selection:
            prepared = (correct_monochrome_paper(image, background_size)
                        if paper_correction else image.convert("L"))
            if diagnostics is not None:
                diagnostics["Paper corrected"] = prepared.copy()
            return finish(prepared)
        return finish(clean_monochrome(image, background_size, noise_floor,
                                       fine_amount, report, diagnostics,
                                       paper_correction=paper_correction,
                                       ink_support_scale=ink_support_scale,
                                       min_component_area=min_component_area))
    sample = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.int16)
    chroma = sample.max(axis=2) - sample.min(axis=2)
    if np.quantile(chroma, 0.99) < 7:
        if report is not None:
            report["mode"] = "monochrome"
        if not ink_selection:
            prepared = (correct_monochrome_paper(image, background_size)
                        if paper_correction else image.convert("L"))
            if diagnostics is not None:
                diagnostics["Paper corrected"] = prepared.copy()
            return finish(prepared)
        return finish(clean_monochrome(image, background_size, noise_floor,
                                       fine_amount, report, diagnostics,
                                       paper_correction=paper_correction,
                                       ink_support_scale=ink_support_scale,
                                       min_component_area=min_component_area))
    if report is not None:
        report["mode"] = "color"

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    raw_red, raw_green, raw_blue = np.moveaxis(rgb, -1, 0)
    raw_luminance = 0.2126 * raw_red + 0.7152 * raw_green + 0.0722 * raw_blue
    if paper_correction:
        background, paper_samples = estimate_color_paper(
            rgb, edge_cutoff=paper_edge_cutoff,
            exclusion_radius=paper_exclusion_radius, tile_size=paper_tile_size,
            neighbor_tolerance=paper_neighbor_tolerance,
            manual_samples=manual_paper_samples)
    else:
        background = np.ones_like(rgb)
        paper_samples = np.uint8((raw_luminance > 0.5) * 255)
        if (paper_samples_override is not None and
                paper_samples_override.shape == paper_samples.shape):
            # Paper regions found by an earlier paper-correction step.
            paper_samples = paper_samples_override
    paper_mask = (paper_samples > 0).astype(np.float32)
    if diagnostics is not None:
        diagnostics["Regional paper samples"] = Image.fromarray(paper_samples, "L")
        diagnostics["Estimated paper"] = Image.fromarray(
            np.uint8(np.round(np.clip(background, 0, 1) * 255)), "RGB")
    normalized = np.clip(rgb / np.maximum(background, 0.12), 0.0, 1.0)
    if diagnostics is not None:
        diagnostics["Paper corrected"] = Image.fromarray(
            np.uint8(np.round(normalized * 255)), "RGB")
    if not ink_selection:
        return finish(Image.fromarray(np.uint8(np.rint(normalized * 255)), "RGB"))

    absorption = 1.0 - normalized
    neutral = np.min(absorption, axis=2)
    chromatic = np.maximum(absorption - neutral[..., None], 0.0)
    spot_strength = np.max(chromatic, axis=2)
    ink_strength = np.maximum(neutral, spot_strength)

    # Stack edges from neutral ink and all three color-difference channels.
    # A yellow edge on light paper can be nearly invisible in luminance.
    neutral_edge = sobel_strength(neutral)
    color_edge = np.zeros_like(neutral_edge)
    for channel in range(3):
        color_edge = np.maximum(color_edge, sobel_strength(chromatic[..., channel]))
    edge = np.maximum(neutral_edge, color_edge)
    if diagnostics is not None:
        diagnostics["Sobel: ink"] = diagnostic_image(neutral_edge)
        diagnostics["Sobel: color"] = diagnostic_image(color_edge)
        diagnostics["Sobel: combined"] = diagnostic_image(edge)
    if noise_floor is None:
        threshold = local_support_threshold(ink_strength, paper_mask)
        edge_threshold = local_support_threshold(edge, paper_mask)
    else:
        threshold = np.full(ink_strength.shape, max(0.07, 4 * noise_floor),
                            dtype=np.float32)
        edge_threshold = threshold
    threshold *= ink_support_scale
    edge_cutoff = np.maximum(ink_edge_cutoff, edge_threshold + 0.04) / edge_sensitivity
    boundary = (edge > edge_cutoff) & (ink_strength > threshold * 0.5)
    support = np.uint8((ink_strength > threshold) | boundary)
    core = (ink_strength > threshold + np.maximum(0.05, 0.5 * threshold)) | boundary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
    seeded = np.bincount(labels[core], minlength=count) > 0
    min_area = (int(min_component_area) if min_component_area is not None else
                max(6, round((min(ink_strength.shape) / 2000) ** 2 * 5)))
    keep = seeded & (stats[:, cv2.CC_STAT_AREA] >= min_area)
    keep[0] = False

    # The palette is for inspection and optional recoloring. By default, keep
    # each pixel's normalized RGB instead of reducing a page to one spot ink.
    purity = spot_strength / np.maximum(neutral + spot_strength, 1e-6)
    retained = suppress_fine_noise(keep[labels], ink_strength, paper_mask, fine_amount,
                                   report=report, diagnostics=diagnostics)
    purity_cutoff = (spot_purity_cutoff if spot_purity_cutoff is not None else
                     estimate_spot_purity_cutoff(purity, ink_strength, retained))
    if paper_tint_cleanup:
        retained = suppress_paper_tint_near_neutral_ink(
            retained, neutral, spot_strength, purity, purity_cutoff,
            report=report, diagnostics=diagnostics)
    colored = (spot_strength > 0.12) & (purity > purity_cutoff) & retained
    palette, color_groups, color_histogram, saturation_density, lightness_density = (
        detect_spot_colors(normalized, colored))
    if non_ink_color_cleanup:
        retained = suppress_non_ink_edge_color(
            retained, normalized, ink_strength, neutral, spot_strength, purity,
            purity_cutoff, palette, color_groups, report=report, diagnostics=diagnostics)
    if diagnostics is not None:
        ink_stage = 1.0 - retained[..., None] * (1.0 - normalized)
        diagnostics["Ink selected"] = Image.fromarray(
            np.uint8(np.round(np.clip(ink_stage, 0, 1) * 255)), "RGB")
    if report is not None:
        report["spots"] = palette
        report["color_histogram"] = color_histogram.tolist()
        report["color_saturation_density"] = saturation_density.tolist()
        report["color_lightness_density"] = lightness_density.tolist()
        report["purity_cutoff"] = purity_cutoff
        if len(palette) == 1:
            report["spot_color"] = palette[0]["color"]
    result = 1.0 - retained[..., None] * (1.0 - normalized)

    if spot_color is not None or spot_overrides:
        spot_weight = (smoothstep(max(0.20, purity_cutoff - 0.10),
                                  min(0.80, purity_cutoff + 0.20), purity) *
                       smoothstep(0.05, 0.18, spot_strength) * retained)
        if palette:
            hue, saturation, lightness = hls_bins(normalized)
            assignment = color_groups[hue, saturation, lightness]
            for spot in palette:
                index = int(spot["id"])
                color = spot_color if spot_color is not None else (spot_overrides or {}).get(index)
                if color is None:
                    continue
                weight = spot_weight * (assignment == index)
                source_average = np.asarray(spot["average_rgb"], dtype=np.float32)
                target = spot_gradient_map(normalized, source_average, color)
                result = result * (1.0 - weight[..., None]) + target * weight[..., None]
        elif spot_color is not None:
            spot_alpha = ink_coverage(spot_strength, np.maximum(0.025, threshold * 0.35))
            target = 1.0 - spot_alpha[..., None] * (1.0 - spot_color)
            result = result * (1.0 - spot_weight[..., None]) + target * spot_weight[..., None]
    if diagnostics is not None:
        diagnostics["Before speck cleanup"] = Image.fromarray(
            np.uint8(np.round(np.clip(result, 0, 1) * 255)), "RGB")
    if speck_cleanup:
        result = remove_paper_specks(result, fine_noise, report=report,
                                     diagnostics=diagnostics)
    return finish(Image.fromarray(np.uint8(np.round(np.clip(result, 0, 1) * 255)), "RGB"))


def suggested_neutral_ink(image: Image.Image) -> str:
    """Suggest the observed neutral ink independently of the spot palette."""
    rgb = np.asarray(image.convert("RGB").resize((min(800, image.width),
                                                    min(800, image.height))))
    lightness = rgb.mean(axis=2)
    chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    candidate = (lightness < 145) & (chroma < 45)
    if not np.any(candidate):
        return "#202020"
    threshold = np.quantile(lightness[candidate], 0.35)
    channels = np.median(rgb[candidate & (lightness <= threshold)], axis=0)
    return "#" + "".join(f"{int(round(channel)):02x}" for channel in channels)


def _color(value: str) -> np.ndarray:
    code = value.lstrip("#")
    if len(code) != 6:
        raise ValueError("ink colors must be six-digit RGB hex values")
    try:
        return np.array([int(code[index:index + 2], 16)
                         for index in (0, 2, 4)], dtype=np.float32)
    except ValueError as exc:
        raise ValueError("ink colors must be six-digit RGB hex values") from exc


def _classify_inks(image: Image.Image, observed: list[np.ndarray],
                    targets: list[np.ndarray]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Assign each mark to its closest observed paper-to-ink color direction."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    absorption = 1.0 - rgb
    amount = np.linalg.norm(absorption, axis=2)
    best = np.full(amount.shape, np.inf, np.float32)
    assignment = np.zeros(amount.shape, np.int16)
    strength = np.zeros(amount.shape, np.float32)
    for index, (color, target) in enumerate(zip(observed, targets)):
        direction = 1.0 - color / 255.0
        target_direction = 1.0 - target / 255.0
        agreement = float(direction @ target_direction) / max(
            float(np.linalg.norm(direction) * np.linalg.norm(target_direction)), 0.01)
        # A user-specified true ink can help classify aged scan color when
        # both point along a plausible paper-to-ink direction. A deliberate
        # recolor to a different hue remains output-only.
        if agreement > 0.8:
            direction = 0.8 * direction + 0.2 * target_direction
        denominator = max(float(direction @ direction), 0.01)
        alpha = np.clip(np.sum(absorption * direction, axis=2) / denominator, 0, 3)
        residual = absorption - alpha[..., None] * direction
        error = np.sum(residual * residual, axis=2) / np.maximum(amount * amount, 0.015)
        better = error < best
        best[better] = error[better]
        assignment[better] = index
        strength[better] = alpha[better]
    strength[(amount < 0.055) | (best > 0.38)] = 0
    return assignment, strength


def _solid_interior(coverage: np.ndarray) -> np.ndarray:
    """Pixels deep inside heavy print: dense, and dense all around. Soft edges are out."""
    core = coverage[coverage > 0.2]
    if core.size == 0:
        return np.zeros(coverage.shape, bool)
    heavy = np.uint8(coverage > 0.6 * float(np.quantile(core, 0.9)))
    for size in (5, 3):
        inside = cv2.erode(heavy, np.ones((size, size), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if inside.sum() >= (200 if size == 5 else 50):
            return inside
    return np.zeros(coverage.shape, bool)


def painted_solid(rgb: np.ndarray, painted: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The color of the ink inside an area the person painted, and the pixels it came from.

    The painted area may be loose, with paper and soft edges in it: only its
    densest pixels count, so the result is the ink as printed, not a blend."""
    if not painted.any():
        return None
    absorption = 1.0 - rgb.min(axis=2) / 255.0
    cutoff = 0.85 * float(np.quantile(absorption[painted], 0.95))
    if cutoff < 0.05:
        return None                      # nothing but paper under the brush
    chosen = painted & (absorption >= cutoff)
    return np.median(rgb[chosen], axis=0), chosen


def _force_assignments(assignments: np.ndarray, strengths: np.ndarray, rgb: np.ndarray,
                       observed: list[np.ndarray], ink_ids: list[int],
                       forced: dict[int, np.ndarray]) -> None:
    """Hand-painted corrections: inside an area painted for an ink, every pixel is that ink's.

    Its coverage is how strongly the pixel matches the ink's color, so a black
    speck painted over as orange is orange at full strength. `rgb` is uint8."""
    height, width = assignments.shape
    for ink_id, area in forced.items():
        if ink_id not in ink_ids:
            continue
        index = ink_ids.index(ink_id)
        chosen = (area if area.shape == (height, width)
                  else cv2.resize(area, (width, height), interpolation=cv2.INTER_LINEAR)) > 127
        if not chosen.any():
            continue
        direction = 1.0 - observed[index] / 255.0
        absorbed = 1.0 - rgb[chosen].astype(np.float32) / 255.0
        alpha = (absorbed @ direction) / max(float(direction @ direction), 0.01)
        assignments[chosen] = index
        strengths[chosen] = np.clip(alpha, 0, 3)


def ink_layers(image: Image.Image, spots: list[dict[str, object]],
               neutral_observed: str | None = None,
               extra_inks: dict[int, str] | None = None,
               masks: dict[int, np.ndarray] | None = None,
               forced: dict[int, np.ndarray] | None = None
               ) -> tuple[list[int], list[np.ndarray], list[np.ndarray], dict[int, np.ndarray], Image.Image]:
    """Split a cleaned page into one coverage layer per ink.

    Returns the ink ids (-1 is the dark ink, then the detected spot colors, then
    any the person added), each ink's solid color, each ink's coverage from 0 to
    1, the pixels each color was read from (on a reduced copy of the page), and
    that reduced copy.

    An ink's color is read from its solid areas, never from soft edges (those are
    a blend with paper): by default from the deep interior of the marks the
    detection assigned to it, or from the area the person painted for it in
    `masks` (255 where to read). `forced` holds corrections painted by hand: the
    pixels painted for an ink belong to it, whatever the detection said. An ink
    added by the person only exists once it has a painted area. Each layer is then normalized on its own to the density
    of those solid areas, so solid print is coverage 1 and fainter print falls
    off from there. Which ink a mark belongs to depends only on these colors,
    never on the colors chosen to replace them."""
    masks = {int(k): v for k, v in (masks or {}).items()}
    forced = {int(k): v for k, v in (forced or {}).items()}
    neutral = neutral_observed or suggested_neutral_ink(image)
    inks = [(-1, neutral)] + [(int(spot["id"]), str(spot["color"])) for spot in spots]
    inks += [(int(ink_id), str(color)) for ink_id, color in (extra_inks or {}).items()
             if int(ink_id) in masks and (masks[int(ink_id)] > 127).any()]
    scale = min(1.0, 1500 / max(image.size))
    small = image if scale == 1.0 else image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BOX)
    small_rgb = np.asarray(small.convert("RGB"), np.float32)
    observed = [_color(color) for _, color in inks]
    sampled: dict[int, np.ndarray] = {}
    for index, (ink_id, _) in enumerate(inks):
        if ink_id in masks:
            area = cv2.resize(masks[ink_id], (small.width, small.height), interpolation=cv2.INTER_LINEAR) > 127
            found = painted_solid(small_rgb, area)
            if found is not None:
                observed[index], sampled[ink_id] = found

    # First look, on the reduced copy: where is each other ink solid, and what color is it there?
    ink_ids = [ink_id for ink_id, _ in inks]
    assignments, strengths = _classify_inks(small, observed, observed)
    _force_assignments(assignments, strengths, np.asarray(small.convert("RGB")), observed, ink_ids, forced)
    for index, (ink_id, _) in enumerate(inks):
        if ink_id in sampled:
            continue
        inside = _solid_interior(np.where(assignments == index, strengths, 0).astype(np.float32))
        if inside.any():
            observed[index] = np.median(small_rgb[inside], axis=0)
        sampled[ink_id] = inside

    assignments, strengths = _classify_inks(image, observed, observed)
    _force_assignments(assignments, strengths, np.asarray(image.convert("RGB")), observed, ink_ids, forced)
    layers, solid_colors = [], []
    for index, color in enumerate(observed):
        coverage = np.where(assignments == index, strengths, 0).astype(np.float32)
        core = coverage[coverage > 0.2]
        level = 1.0
        if core.size:
            inside = _solid_interior(coverage)
            level = (float(np.quantile(coverage[inside], 0.3)) if inside.any()
                     else float(np.quantile(core, 0.9)))
            level = max(level, 0.3)
            coverage /= level
        layers.append(np.clip(coverage, 0, 1))
        solid_colors.append(255 * (1 - np.clip((1 - color / 255.0) * level, 0, 1)))
    return [ink_id for ink_id, _ in inks], solid_colors, layers, sampled, small


def other_color_marks(image: Image.Image, layers: list[np.ndarray]) -> np.ndarray:
    """Marks that belong to none of the inks and stand on their own: a page crack, a stain.

    A mark is anything visibly darker than paper. It is claimed when some ink has
    coverage there. Unclaimed marks that touch an ink are the blended edge where
    two inks meet, so they stay; unclaimed patches with no ink beside them are
    what this returns."""
    rgb = np.asarray(image.convert("RGB"))
    marks = (255 - rgb.min(axis=2)) > 15
    claimed = np.zeros(marks.shape, bool)
    for layer in layers:
        claimed |= layer > 0.02
    loose = marks & ~claimed
    if not loose.any():
        return loose
    count, labels = cv2.connectedComponents(np.uint8(loose), connectivity=8)
    near_ink = cv2.dilate(np.uint8(claimed), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    touching = np.zeros(count, bool)
    touching[np.unique(labels[loose & near_ink])] = True
    touching[0] = True
    return loose & ~touching[labels]


def paint_layers(image: Image.Image, layers: list[np.ndarray], targets: list[np.ndarray | None]
                 ) -> Image.Image:
    """A gradient map per ink: paper at no coverage, the chosen color at full coverage.
    Inks whose target is None are left exactly as they were."""
    output = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    for coverage, target in zip(layers, targets):
        if target is None:
            continue
        region = coverage > 0
        output[region] = 255 * (1 - coverage[region, None]) + target * coverage[region, None]
    return Image.fromarray(np.uint8(np.rint(output)), "RGB")


def paper_to_alpha(image: Image.Image, ink_colors: list[np.ndarray] | None = None,
                   band: int = 512) -> Image.Image:
    """Take the white paper away: an RGBA image that looks the same laid on white.

    Each pixel is paper plus some amount of one ink: pixel = white * (1 - a) + ink * a.
    When the page's ink colors are known, the ink that fits a pixel best gives its
    color and its amount a, so solid print is fully opaque in the ink's own color and
    soft edges fade out in that same color. A pixel that fits none of them falls back
    to the general rule (the most transparent color that still makes the pixel on
    white). Pure paper is fully transparent. Works in bands to keep memory low."""
    rgb_all = np.asarray(image.convert("RGB"))
    height, width = rgb_all.shape[:2]
    out = np.zeros((height, width, 4), np.uint8)
    directions = [255.0 - np.asarray(c, np.float32) for c in (ink_colors or [])]
    for top in range(0, height, band):
        rgb = rgb_all[top:top + band].astype(np.float32)
        absorbed = 255.0 - rgb
        # general rule: alpha is the largest channel's share of paper taken away
        alpha = absorbed.max(axis=2) / 255.0
        safe = np.maximum(alpha, 1e-4)[..., None]
        color = np.clip((rgb - 255.0 * (1.0 - safe)) / safe, 0, 255)
        if directions:
            best = np.full(alpha.shape, np.inf, np.float32)
            norm = np.maximum(np.linalg.norm(absorbed, axis=2), 1e-3)
            for direction, ink in zip(directions, ink_colors):
                amount = np.clip((absorbed @ direction) / max(float(direction @ direction), 1e-3), 0, 1)
                error = np.linalg.norm(absorbed - amount[..., None] * direction, axis=2) / norm
                fits = (error < best) & (error < 0.2) & (norm > 6)
                best = np.where(fits, error, best)
                alpha = np.where(fits, amount, alpha)
                color = np.where(fits[..., None], np.asarray(ink, np.float32), color)
        alpha = np.where(absorbed.max(axis=2) < 1.5, 0.0, alpha)          # paper stays paper
        out[top:top + band, :, :3] = np.uint8(np.rint(color))
        out[top:top + band, :, 3] = np.uint8(np.rint(np.clip(alpha, 0, 1) * 255))
    return Image.fromarray(out, "RGBA")


EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".jp2"}


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        page = ImageOps.exif_transpose(image)
        page.load()
    return page


def flatten_paper(image: Image.Image, report: dict) -> tuple[Image.Image, np.ndarray | None]:
    """Even out the paper's color and brightness. Also returns the paper samples."""
    diagnostics: dict[str, Image.Image] = {}
    flat = clean_page(image, paper_correction=True, ink_selection=False, scanner_edge_cleanup=False,
                      manual_paper_samples=[], report=report, diagnostics=diagnostics)
    regions = diagnostics.get("Regional paper samples")
    return flat, None if regions is None else np.asarray(regions)


def pick_inks(flat: Image.Image, edge: float, paper_samples: np.ndarray | None, report: dict) -> Image.Image:
    return clean_page(
        flat, paper_correction=False, ink_selection=True, fine_noise_enabled=False,
        speck_cleanup=False, scanner_edge_cleanup=False, edge_sensitivity=edge,
        ink_support_scale=1.0, paper_tint_cleanup=True, non_ink_color_cleanup=True,
        report=report, diagnostics={}, paper_samples_override=paper_samples)


def ink_label(ink_id: int, palette_ids: list[int]) -> str:
    if ink_id == -1:
        return "Dark ink"
    if ink_id in palette_ids:
        return f"Ink {palette_ids.index(ink_id) + 1}"
    return f"Added ink {ink_id - 99}"


def resolve_colors(colors: dict[str, str], ids: list[int], palette_ids: list[int]) -> dict[int, str]:
    """Ink names (as in the output file names: dark-ink, ink-1, added-ink-1) to ink ids."""
    by_name = {slug(ink_label(i, palette_ids)): i for i in ids}
    resolved = {}
    for name, value in colors.items():
        key = slug(name)
        if key not in by_name:
            raise ValueError(f"no ink called {name!r} on this page; the inks are: {', '.join(by_name)}")
        resolved[by_name[key]] = value
    return resolved


def separate_page(image: Image.Image, colors: dict[str, str], extra: dict[int, str],
                  edge: float, keep_marks: bool) -> dict[str, Image.Image]:
    """The page cleaned, with the paper taken away, and one layer per ink, by name."""
    report: dict = {}
    flat, samples = flatten_paper(image, report)
    ink_report: dict = {}
    selected = pick_inks(flat, edge, samples, ink_report)
    palette = list(ink_report.get("spots", []))
    ids, solid, layers, _sampled, _small = ink_layers(
        selected, palette, suggested_neutral_ink(selected), extra, {}, {})
    palette_ids = [int(spot["id"]) for spot in palette]
    colors = resolve_colors(colors, ids, palette_ids)
    final = [_color(colors[i]) if i in colors else color for i, color in zip(ids, solid)]

    result = selected
    if colors:
        result = paint_layers(selected, layers, [_color(colors[i]) if i in colors else None for i in ids])
    if not keep_marks:
        loose = other_color_marks(selected, layers)
        if loose.any():
            cleaned = np.asarray(result.convert("RGB")).copy()
            cleaned[loose] = 255
            result = Image.fromarray(cleaned, "RGB")

    layer_images = {}
    for ink_id, color, layer in zip(ids, final, layers):
        rgba = np.empty(layer.shape + (4,), np.uint8)
        rgba[..., :3] = np.uint8(np.rint(color))
        rgba[..., 3] = np.uint8(np.rint(layer * 255))
        layer_images[ink_label(ink_id, palette_ids)] = Image.fromarray(rgba, "RGBA")

    fallback = paper_to_alpha(result, final or None)
    transparent = combine_layers(list(layer_images.values()), fallback, keep_marks) if layer_images else fallback
    summary = ", ".join(f"{slug(ink_label(i, palette_ids))}=#{''.join(f'{int(round(c)):02x}' for c in color)}"
                        for i, color in zip(ids, final))
    return {"clean": result, "transparent": transparent, **layer_images, "_summary": summary}


def combine_layers(layers: list[Image.Image], fallback: Image.Image, keep_loose: bool) -> Image.Image:
    """The transparent page built from the smooth per-ink layers.

    Reading transparency from the cleaned pixels would carry the print's own show-through
    specks into solid ink, so solid areas come from the normalized layers instead: alpha is
    the ink's amount, color is the ink's final color. Pixels that no ink claims stay
    transparent, unless loose marks were asked to stay, then the general rule fills in."""
    arrays = [np.asarray(layer.convert("RGBA"), np.float32) for layer in layers]
    clear = np.ones(arrays[0].shape[:2], np.float32)
    weight = np.zeros_like(clear)
    color = np.zeros(clear.shape + (3,), np.float32)
    for rgba in arrays:
        a = rgba[..., 3] / 255.0
        clear *= 1.0 - a
        weight += a
        color += rgba[..., :3] * a[..., None]
    alpha = 1.0 - clear
    color = color / np.maximum(weight, 1e-4)[..., None]
    out = np.zeros(clear.shape + (4,), np.uint8)
    out[..., :3] = np.uint8(np.rint(color))
    out[..., 3] = np.uint8(np.rint(alpha * 255))
    if keep_loose:
        loose = np.asarray(fallback, np.uint8)
        unclaimed = out[..., 3] < 5
        out[unclaimed] = loose[unclaimed]
    return Image.fromarray(out, "RGBA")


def run(path: Path, out: Path, colors: dict[str, str], extra: dict[int, str],
        edge: float, keep_marks: bool, layers: bool) -> list[Path]:
    results = separate_page(load_image(path), colors, extra, edge, keep_marks)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, image in results.items():
        if name == "_summary" or (not layers and name not in ("clean", "transparent")):
            continue
        target = out / f"{path.stem}-{slug(name)}.png"
        image.save(target)
        written.append(target)
    print(f"{path.name}: inks {results['_summary'] or 'none'}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Separate the paper from the inks.")
    parser.add_argument("inputs", nargs="+", type=Path, help="scan files, or folders of scans")
    parser.add_argument("-o", "--out", type=Path, help="output folder (default: 'separated' next to each scan)")
    parser.add_argument("--color", action="append", default=[], metavar="NAME=#hex",
                        help="print an ink in this color instead (repeatable)")
    parser.add_argument("--add-ink", action="append", default=[], metavar="#hex",
                        help="an ink that detection missed (repeatable)")
    parser.add_argument("--edge-sensitivity", type=float, default=1.0)
    parser.add_argument("--keep-marks", action="store_true", help="keep marks that match none of the inks")
    parser.add_argument("--no-layers", action="store_true", help="skip the per-ink files")
    args = parser.parse_args(argv)

    colors = {}
    for item in args.color:
        ink, _, value = item.partition("=")
        if not value:
            parser.error(f"--color wants NAME=#hex (for example dark-ink=#000000), got {item!r}")
        colors[ink] = value
    extra = {100 + i: value for i, value in enumerate(args.add_ink)}

    files: list[Path] = []
    for item in args.inputs:
        files += (sorted(p for p in item.iterdir() if p.suffix.lower() in EXTENSIONS)
                  if item.is_dir() else [item])
    if not files:
        parser.error("no scans found")
    failed = 0
    for path in files:
        try:
            for target in run(path, args.out or path.parent / "separated", colors, extra,
                              args.edge_sensitivity, args.keep_marks, not args.no_layers):
                print("  ", target)
        except Exception as error:               # one bad file must not stop a folder
            failed += 1
            print(f"{path.name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

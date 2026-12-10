"""Trace ink layers to SVG outlines that follow the scan closely.

Unlike tracers that simplify toward smooth, generic shapes, every curve here
stays within a stated accuracy (in pixels) of the scanned edge:

1. Ink coverage (0 = paper, 1 = solid ink) is thresholded at the edge level
   and the boundary pixels are traced (OpenCV contours, holes included).
2. Each boundary point moves along the edge normal to where the coverage
   crosses the edge level, giving sub-pixel positions instead of stair steps.
3. The points are reduced only within the accuracy (Douglas-Peucker).
4. Cubic curves pass through the kept points.  Each handle's angle is limited
   by its segment's length so a curve cannot bulge more than the accuracy
   away from the source; where no smooth tangent satisfies both neighbors,
   the point is a sharp corner.  Small bevels that antialiasing puts on
   corners are restored to the corner point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from xml.sax.saxutils import escape

import cv2
import numpy as np


@dataclass(frozen=True)
class TraceSettings:
    edge: float = 0.5        # outline position, as a fraction of solid ink
    accuracy: float = 0.2    # largest allowed deviation from the source, px
    min_area: float = 2.0    # shapes and holes smaller than this are dropped, px²


# A subpath is (segments, straight): segments has shape (k, 4, 2) holding
# start, handle 1, handle 2, end; straight marks segments drawn as lines.
Subpath = tuple[np.ndarray, np.ndarray]
# A shape is an outer subpath followed by its holes (filled even-odd).
Shape = list[Subpath]

CORNER_LIMIT = math.radians(100)   # sharper turns are always corners
BEVEL_TURN = math.radians(60)      # two turns adding to this may be one corner
SAMPLES = np.arange(-1.5, 1.5001, 0.25, dtype=np.float32)


def layer_coverage(rgb: np.ndarray, assignment: np.ndarray, spot: bool
                   ) -> tuple[np.ndarray, str]:
    """Ink coverage of one layer, normalized so solid ink is 1, and its fill color.

    The black-and-white layer uses gray darkness over pixels assigned 0; the
    spot layer uses the strongest channel absorption over pixels assigned
    nonzero.  The spot fill is the median color of its solid ink; black and
    white is filled with black.
    """
    if spot:
        dark = 1.0 - rgb.min(axis=2).astype(np.float32) / 255
        dark[assignment == 0] = 0
    else:
        dark = 1.0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        dark[assignment != 0] = 0
    inked = dark > 0.15
    solid = (float(np.percentile(dark[inked], 90)) if np.count_nonzero(inked) >= 50
             else float(dark.max()))
    coverage = np.clip(dark / max(solid, 0.05), 0, 1).astype(np.float32)
    color = (0, 0, 0)
    if spot:
        core = coverage >= 0.9
        if core.any():
            color = tuple(int(v) for v in np.median(rgb[core], axis=0))
    return coverage, "#{:02x}{:02x}{:02x}".format(*color)


def _sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear samples at pixel-center coordinates; outside the image is 0."""
    height, width = image.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    result = np.zeros(xs.shape, np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            x, y = x0 + dx, y0 + dy
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            values = image[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]
            result += np.where(valid, values, 0) * wx * wy
    return result


def _refine(points: np.ndarray, normals: np.ndarray, coverage: np.ndarray,
            edge: float) -> np.ndarray:
    """Move boundary pixel centers to the sub-pixel edge along their normals."""
    refined = np.empty_like(points)
    chunk = 200_000
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        n = normals[start:start + chunk]
        # Make each normal point from ink toward paper.
        probe = np.stack([p + n, p - n], axis=1)
        c = _sample(coverage, probe[..., 0], probe[..., 1])
        n = np.where((c[:, 0] > c[:, 1] + 0.2)[:, None], -n, n)
        xs = p[:, None, 0] + SAMPLES[None, :] * n[:, None, 0]
        ys = p[:, None, 1] + SAMPLES[None, :] * n[:, None, 1]
        c = _sample(coverage, xs, ys)
        inside = c >= edge
        leaving = inside[:, :-1] & ~inside[:, 1:]
        # Of several crossings, use the one nearest the pixel boundary (t = 0.5).
        score = np.where(leaving, np.abs(SAMPLES[:-1] + 0.125 - 0.5), np.inf)
        j = np.argmin(score, axis=1)
        rows = np.arange(len(p))
        c0, c1 = c[rows, j], c[rows, j + 1]
        t = SAMPLES[j] + 0.25 * (c0 - edge) / np.maximum(c0 - c1, 1e-6)
        t = np.where(np.isfinite(score[rows, j]), t, 0.5)
        # Pixel centers are at +0.5 in continuous image coordinates.
        refined[start:start + chunk] = p + t[:, None] * n + 0.5
    return refined


def _wrap(angle: np.ndarray | float):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _restore_bevels(points: np.ndarray) -> np.ndarray:
    """Replace a short bevel between two long sides with their corner point.

    Antialiasing bevels square corners and blunts acute tips, where the ink is
    narrower than a pixel and its coverage falls below the edge level; extending
    the two straight sides recovers the point.
    """
    count = len(points)
    if count < 5:
        return points
    vectors = np.roll(points, -1, axis=0) - points
    lengths = np.hypot(vectors[:, 0], vectors[:, 1])
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    replace: dict[int, np.ndarray] = {}
    drop: set[int] = set()
    for i in range(count):
        before, after = (i - 1) % count, (i + 1) % count
        # A merged neighbor is fine: the side into point i keeps its line.
        if (i in drop or i in replace or after in replace or after in drop
                or lengths[i] >= 2.0
                or lengths[before] < 3 * lengths[i] or lengths[after] < 3 * lengths[i]):
            continue
        turn_a = _wrap(angles[i] - angles[before])
        turn_b = _wrap(angles[after] - angles[i])
        if turn_a * turn_b <= 0 or abs(turn_a + turn_b) < BEVEL_TURN:
            continue
        # Intersect the side ending at point i with the side starting at point i+1.
        p, r = points[i], vectors[before]
        q, s = points[after], vectors[after]
        cross = r[0] * s[1] - r[1] * s[0]
        if abs(cross) < 1e-9:
            continue
        u = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / cross
        corner = p + u * r
        if np.hypot(*(corner - (p + q) / 2)) <= 3.0:
            replace[i] = corner
            drop.add(after)
    if not replace:
        return points
    kept = [replace.get(i, points[i]) for i in range(count) if i not in drop]
    return np.asarray(kept, np.float64)


def _curves(points: np.ndarray, accuracy: float) -> Subpath | None:
    """Cubic segments through the points, staying within accuracy of them."""
    points = _restore_bevels(points.astype(np.float64))
    count = len(points)
    if count < 3:
        return None
    vectors = np.roll(points, -1, axis=0) - points            # side i: point i -> i+1
    lengths = np.maximum(np.hypot(vectors[:, 0], vectors[:, 1]), 1e-9)
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    # A handle at angle a to its side bulges about length * sin(a) / 4.
    allowed = np.arcsin(np.minimum(1.0, 4 * accuracy / lengths))
    incoming, outgoing = np.roll(angles, 1), angles
    allowed_in, allowed_out = np.roll(allowed, 1), allowed
    turn = _wrap(outgoing - incoming)
    low = np.maximum(-allowed_in, turn - allowed_out)
    high = np.minimum(allowed_in, turn + allowed_out)
    corner = (low > high) | (np.abs(turn) > CORNER_LIMIT)
    tangent = incoming + np.clip(turn / 2, low, np.maximum(low, high))
    tangents = np.stack([np.cos(tangent), np.sin(tangent)], axis=1)
    sides = vectors / lengths[:, None]
    start_direction = np.where(corner[:, None], sides, tangents)
    end_direction = np.where(np.roll(corner, -1)[:, None], sides, np.roll(tangents, -1, axis=0))
    ends = np.roll(points, -1, axis=0)
    third = (lengths / 3)[:, None]
    segments = np.stack([points, points + start_direction * third,
                         ends - end_direction * third, ends], axis=1)
    straight = corner & np.roll(corner, -1)
    return segments, straight


def _pixel_box(contour: np.ndarray) -> Subpath:
    x0, y0 = contour[:, 0, :].min(axis=0)
    x1, y1 = contour[:, 0, :].max(axis=0) + 1
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    ends = np.roll(corners, -1, axis=0)
    segments = np.stack([corners, corners + (ends - corners) / 3,
                         ends - (ends - corners) / 3, ends], axis=1)
    return segments, np.ones(4, bool)


def trace(coverage: np.ndarray, settings: TraceSettings = TraceSettings()) -> list[Shape]:
    """Trace coverage >= settings.edge into shapes of cubic segments."""
    binary = np.uint8(coverage >= settings.edge)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    parents = hierarchy[0][:, 3]
    # Area in pixels: the pixel-center polygon misses half a pixel all round.
    areas = np.array([abs(cv2.contourArea(c)) + cv2.arcLength(c, True) / 2 + 1
                      for c in contours])
    keep = areas >= settings.min_area
    keep &= np.where(parents >= 0, keep[np.maximum(parents, 0)], True)
    # Shapes one or two pixels across have too few boundary points to
    # refine; keep them as their pixel squares.
    tiny = {i: _pixel_box(contours[i]) for i in np.flatnonzero(keep) if len(contours[i]) < 3}
    chosen = [i for i in np.flatnonzero(keep) if len(contours[i]) >= 3]
    if not chosen:
        return [[tiny[i]] for i in tiny if parents[i] < 0]
    lengths = np.array([len(contours[i]) for i in chosen])
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    points = np.concatenate([contours[i][:, 0, :] for i in chosen]).astype(np.float32)
    # Tangents from neighbors two points away, wrapping within each contour.
    owner = np.repeat(np.arange(len(chosen)), lengths)
    local = np.arange(len(points)) - offsets[owner]
    ahead = offsets[owner] + (local + 2) % lengths[owner]
    behind = offsets[owner] + (local - 2) % lengths[owner]
    tangent = points[ahead] - points[behind]
    norm = np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-6)
    # OpenCV traces outer borders and holes in opposite directions, so one
    # rotation points every normal out of the ink; _refine checks it anyway.
    hole = np.repeat(parents[chosen] >= 0, lengths)
    sign = np.where(hole, -1.0, 1.0)[:, None]
    normals = sign * np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) / norm[:, None]
    refined = _refine(points, normals.astype(np.float32), coverage, settings.edge)

    subpaths: dict[int, Subpath] = dict(tiny)
    for index, offset, length in zip(chosen, offsets, lengths):
        line = refined[offset:offset + length].reshape(-1, 1, 2)
        reduced = cv2.approxPolyDP(line, settings.accuracy, True)[:, 0, :]
        fitted = _curves(reduced, settings.accuracy)
        if fitted is not None:
            subpaths[index] = fitted
    chosen = sorted(set(chosen) | set(tiny))
    shapes: dict[int, Shape] = {}
    for index in chosen:
        if index in subpaths and parents[index] < 0:
            shapes[index] = [subpaths[index]]
    for index in chosen:
        if index in subpaths and parents[index] >= 0 and parents[index] in shapes:
            shapes[parents[index]].append(subpaths[index])
    return list(shapes.values())


def _number(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def path_data(shape: Shape) -> str:
    parts = []
    for segments, straight in shape:
        parts.append(f"M{_number(segments[0, 0, 0])} {_number(segments[0, 0, 1])}")
        for segment, line in zip(segments, straight):
            if line:
                parts.append(f"L{_number(segment[3, 0])} {_number(segment[3, 1])}")
            else:
                parts.append("C" + " ".join(f"{_number(x)} {_number(y)}"
                                            for x, y in segment[1:]))
        parts.append("Z")
    return "".join(parts)


def svg_document(width: int, height: int,
                 layers: list[tuple[str, str, list[Shape]]]) -> str:
    """An SVG in image pixels with one group (layer) per (name, color, shapes)."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" '
             f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
             f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    for name, color, shapes in layers:
        ident = escape(name.lower().replace(" ", "-"))
        lines.append(f'<g id="{ident}" inkscape:groupmode="layer" '
                     f'inkscape:label="{escape(name)}" fill="{color}" fill-rule="evenodd">')
        lines.extend(f'<path d="{path_data(shape)}"/>' for shape in shapes)
        lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def trace_layer_svg(rgb: np.ndarray, assignment: np.ndarray, spot: bool,
                    settings: TraceSettings = TraceSettings()) -> str:
    coverage, color = layer_coverage(rgb, assignment, spot)
    name = "Spot color" if spot else "Black and white"
    return svg_document(rgb.shape[1], rgb.shape[0], [(name, color, trace(coverage, settings))])

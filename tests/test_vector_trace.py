"""Accuracy checks for tracing ink layers to SVG."""

import math
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from deckle.imaging.trace import (TraceSettings, layer_coverage, path_data, svg_document,
                                  trace, trace_layer_svg)

SUPERSAMPLE = 8


def render(draw, size=(140, 140)):
    """Antialiased coverage, as a scan would see it: draw large, average down."""
    big = np.zeros((size[1] * SUPERSAMPLE, size[0] * SUPERSAMPLE), np.uint8)
    draw(big)
    return cv2.resize(big.astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA)


def curve_points(shapes, count=24):
    t = np.linspace(0, 1, count)[:, None]
    points = []
    for shape in shapes:
        for segments, _straight in shape:
            for p0, c1, c2, p1 in segments:
                points.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 +
                              3 * (1 - t) * t * t * c2 + t ** 3 * p1)
    return np.concatenate(points)


def polygon_distance(points, polygon):
    distances = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        ab = b - a
        t = np.clip(((points - a) @ ab) / (ab @ ab), 0, 1)
        distances.append(np.hypot(*(points - (a + t[:, None] * ab)).T))
    return np.min(distances, axis=0)


class VectorTraceTests(unittest.TestCase):
    def test_curves_follow_a_circle(self):
        cx, cy, radius = 70.3, 69.7, 40
        coverage = render(lambda b: cv2.circle(
            b, (round(cx * SUPERSAMPLE), round(cy * SUPERSAMPLE)), radius * SUPERSAMPLE,
            255, -1, cv2.LINE_AA))
        shapes = trace(coverage)
        self.assertEqual(len(shapes), 1)
        error = np.abs(np.hypot(*(curve_points(shapes) - [cx, cy]).T) - radius)
        self.assertLess(error.max(), 0.35)
        # Smooth curves, not a dense polygon.
        self.assertLess(len(shapes[0][0][0]), 60)

    def test_sharp_corners_stay_sharp(self):
        angle = math.radians(12)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        square = np.array([[-35, -35], [35, -35], [35, 35], [-35, 35]]) @ rotation.T + [70.2, 69.8]
        star = np.array([[70 + (45 if i % 2 == 0 else 18) * math.cos(math.pi * i / 7 - math.pi / 2),
                          70 + (45 if i % 2 == 0 else 18) * math.sin(math.pi * i / 7 - math.pi / 2)]
                         for i in range(14)])
        for polygon, corner_limit in ((square, 0.6), (star, 1.0)):
            coverage = render(lambda b: cv2.fillPoly(
                b, [np.round(polygon * SUPERSAMPLE).astype(np.int32)], 255, cv2.LINE_AA))
            points = curve_points(trace(coverage))
            self.assertLess(polygon_distance(points, polygon).max(), 0.6)
            misses = [np.hypot(*(points - corner).T).min() for corner in polygon]
            self.assertLess(max(misses), corner_limit)

    def test_holes_thin_lines_and_specks(self):
        coverage = render(lambda b: (
            cv2.circle(b, (70 * SUPERSAMPLE, 70 * SUPERSAMPLE), 40 * SUPERSAMPLE, 255, -1, cv2.LINE_AA),
            cv2.circle(b, (70 * SUPERSAMPLE, 70 * SUPERSAMPLE), 20 * SUPERSAMPLE, 0, -1, cv2.LINE_AA)))
        shapes = trace(coverage)
        self.assertEqual([len(shape) for shape in shapes], [2])
        radii = np.hypot(*(curve_points(shapes) - 70).T)
        self.assertLess(np.abs(radii[radii > 30] - 40).max(), 0.35)
        self.assertLess(np.abs(radii[radii < 30] - 20).max(), 0.35)
        line = render(lambda b: cv2.line(b, (10 * SUPERSAMPLE, 30 * SUPERSAMPLE),
                                         (130 * SUPERSAMPLE, 90 * SUPERSAMPLE), 255,
                                         int(1.5 * SUPERSAMPLE), cv2.LINE_AA))
        self.assertEqual(len(trace(line)), 1)
        speck = np.zeros((20, 20), np.float32)
        speck[10, 10] = 1
        self.assertEqual(trace(speck, TraceSettings(min_area=2)), [])
        dot = trace(speck, TraceSettings(min_area=0))
        self.assertEqual(len(dot), 1)
        np.testing.assert_allclose(dot[0][0][0][:, 0], [[10, 10], [11, 10], [11, 11], [10, 11]])
        speck[3, 3:5] = 1  # two pixels next to the first, still traced
        self.assertEqual(len(trace(speck, TraceSettings(min_area=0))), 2)

    def test_layers_and_svg(self):
        rgb = np.full((60, 80, 3), 255, np.uint8)
        rgb[10:30, 10:30] = [20, 20, 20]
        rgb[35:55, 40:70] = [220, 90, 30]
        assignment = np.zeros((60, 80), np.uint8)
        assignment[35:55, 40:70] = 255
        black, color = layer_coverage(rgb, assignment, False)
        self.assertEqual(color, "#000000")
        self.assertEqual(black[45, 50], 0)
        spot, spot_color = layer_coverage(rgb, assignment, True)
        self.assertEqual(spot_color, "#dc5a1e")
        self.assertEqual(spot[20, 20], 0)
        root = ET.fromstring(trace_layer_svg(rgb, assignment, True))
        self.assertEqual(root.get("viewBox"), "0 0 80 60")
        group = root.find("{http://www.w3.org/2000/svg}g")
        self.assertEqual(group.get("fill"), "#dc5a1e")
        paths = group.findall("{http://www.w3.org/2000/svg}path")
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].get("d").startswith("M") and paths[0].get("d").endswith("Z"))
        document = svg_document(10, 10, [("A & B", "#000000", [])])
        self.assertEqual(ET.fromstring(document).find("{http://www.w3.org/2000/svg}g").get("id"),
                         "a-&-b")
        self.assertIn("L", path_data(trace(black)[0]))  # square edges are straight lines


if __name__ == "__main__":
    unittest.main()

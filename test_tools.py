"""Small behavioral checks for the document cleaner."""

import unittest
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
from upscale import deconvolve_sampled_ink, forward_scan

from toolkit import (enlarge, clean_page, remove_paper_specks,
                  remove_scanner_edges, suppress_fine_noise,
                  suppress_non_ink_edge_color,
                  suppress_paper_tint_near_neutral_ink,
                  upscale_coverage)


class CleanerTests(unittest.TestCase):
    def test_sampled_deconvolution_reprojects_to_the_scan(self) -> None:
        latent = np.zeros((256, 256), np.uint8)
        cv2.putText(latent, "AN", (15, 190), cv2.FONT_HERSHEY_SIMPLEX,
                    5, 255, 8, cv2.LINE_AA)
        cv2.line(latent, (14, 15), (230, 70), 255, 4, cv2.LINE_AA)
        latent = latent.astype(np.float32) / 255
        scan = forward_scan(latent, 4, 0.7)
        initial = np.clip(cv2.resize(scan, (256, 256),
                                     interpolation=cv2.INTER_CUBIC), 0, 1)
        recovered = deconvolve_sampled_ink(scan, initial, 4, 0.7, 14)
        before = float(np.abs(forward_scan(initial, 4, 0.7) - scan).mean())
        after = float(np.abs(forward_scan(recovered, 4, 0.7) - scan).mean())
        self.assertLess(after, before / 3)
        self.assertLess(float(np.abs(recovered - latent).mean()),
                        float(np.abs(initial - latent).mean()))

    def test_manual_paper_sample_extends_local_paper_range(self) -> None:
        from toolkit import estimate_color_paper

        paper = np.empty((120, 240, 3), np.float32)
        paper[:, :180] = (0.90, 0.84, 0.73)
        paper[:, 180:] = (0.56, 0.43, 0.31)
        automatic, _ = estimate_color_paper(paper)
        guided, mask = estimate_color_paper(paper, manual_samples=[(215, 60)])
        self.assertGreater(float(np.linalg.norm(automatic[60, 220] - paper[60, 220])), 0.3)
        self.assertLess(float(np.linalg.norm(guided[60, 220] - paper[60, 220])), 0.02)
        self.assertLess(float(np.linalg.norm(guided[60, 30] - automatic[60, 30])), 0.02)
        self.assertEqual(int(mask[60, 215]), 255)











    def test_small_letter_counter_follows_source_edge(self) -> None:
        source = np.full((40, 40, 3), 255, dtype=np.uint8)
        cv2.circle(source, (20, 20), 6, (45, 55, 70), 3, cv2.LINE_AA)
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 2))
        source_counter = np.min(source[16:25, 16:25], axis=2) > 180
        result_counter = np.min(upscaled[32:50, 32:50], axis=2) > 180
        self.assertLessEqual(abs(float(result_counter.sum()) / 4 -
                                 float(source_counter.sum())), 7)

    def test_upscale_does_not_open_gold_ink_grain_as_a_counter(self) -> None:
        source = np.full((48, 48, 3), 255, dtype=np.uint8)
        source[8:40, 8:40] = (180, 170, 70)
        source[20:23, 20:23] = (220, 210, 160)
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 2))
        # Grain must stay ink-dark, nowhere near paper (255); stronger
        # deconvolution lightens it slightly.
        self.assertLess(int(upscaled[42, 42].min()), 200)



    def test_continuous_upscale_keeps_a_soft_vertical_edge(self) -> None:
        source = np.full((20, 20, 3), 255, dtype=np.uint8)
        source[:, :9] = 0
        source[:, 9] = 191  # 25% black coverage
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 4))
        self.assertEqual(upscaled.shape, (80, 80, 3))
        edge = upscaled[42, 36:40, 0]
        self.assertTrue(np.all(np.diff(edge.astype(np.int16)) >= 0))
        self.assertTrue(np.any((edge > 0) & (edge < 255)))
        self.assertLess(int(edge[0]), 175)  # deconvolution tightens the edge (smoothing leaves a clean edge alone)
        self.assertGreaterEqual(int(edge[-1]), 230)
        self.assertLess(abs(int(cv2.resize(upscaled, (20, 20),
                                               interpolation=cv2.INTER_AREA)[10, 9, 0]) - 191), 45)
        self.assertEqual(upscale_coverage(Image.fromarray(source), 3).size,
                         (60, 60))

    def test_spot_stroke_keeps_partial_edge_coverage(self) -> None:
        source = np.full((32, 60, 3), 255, dtype=np.uint8)
        soft_edge = (250, 203, 166)
        orange_ink = (225, 125, 55)
        source[4:28, 10] = soft_edge
        source[4:28, 11:13] = orange_ink
        source[4:28, 13] = soft_edge
        source[4:28, 30] = soft_edge
        source[4:28, 31:39] = orange_ink
        source[4:28, 39] = soft_edge
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 4))
        self.assertGreater(int(upscaled[64, 43, 1]), 125)
        self.assertLess(int(upscaled[64, 43, 1]), 255)

    def test_coverage_upscale_preserves_spot_color_direction(self) -> None:
        source = np.full((24, 24, 3), 255, dtype=np.uint8)
        source[:, :10] = (190, 120, 45)
        source[:, 10] = (222, 187, 150)
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 4))
        self.assertTrue(np.all(upscaled[40, 20] == source[10, 5]))
        restored = cv2.resize(upscaled, (24, 24), interpolation=cv2.INTER_AREA)
        ratio = (255 - restored[12, 10].astype(np.float32)) / (
            255 - source[12, 5].astype(np.float32))
        self.assertGreater(float(ratio.min()), 0.33)
        self.assertLess(float(ratio.max()), 1.0)
        self.assertLess(float(np.ptp(ratio)), 0.05)

    def test_continuous_upscale_connects_diagonal_print(self) -> None:
        source = np.full((40, 40, 3), 255, dtype=np.uint8)
        cv2.line(source, (4, 5), (35, 34), (40, 50, 70), 3, cv2.LINE_AA)
        upscaled = np.asarray(upscale_coverage(Image.fromarray(source), 4))
        ink = np.uint8(np.min(upscaled, axis=2) < 170)
        count, _, _, _ = cv2.connectedComponentsWithStats(ink, 8)
        self.assertEqual(count, 2)  # one continuous printed stroke

    def test_fine_noise_suppresses_isolated_specks_but_keeps_nearby_ink(self) -> None:
        strength = np.zeros((400, 600), dtype=np.float32)
        mask = np.zeros(strength.shape, dtype=bool)
        mask[100:105, 100:180] = True
        strength[100:105, 100:180] = 0.7
        mask[108:110, 184:186] = True  # punctuation near the printed stroke
        strength[108:110, 184:186] = 0.13
        mask[300:302, 480:482] = True  # similarly sized isolated dirt
        strength[300:302, 480:482] = 0.13
        paper = np.ones(strength.shape, dtype=np.float32)
        report: dict[str, object] = {}
        cleaned = suppress_fine_noise(mask, strength, paper, 1.0, report=report)
        self.assertFalse(np.any(cleaned[300:302, 480:482]))
        self.assertTrue(np.all(cleaned[108:110, 184:186]))
        self.assertTrue(np.all(cleaned[100:105, 100:180]))
        self.assertEqual(report["fine_noise_removed"], 1)
        np.testing.assert_array_equal(suppress_fine_noise(mask, strength, paper, 0), mask)

    def test_closed_fine_outline_survives_while_equal_size_open_mark_does_not(self) -> None:
        strength = np.zeros((1200, 1200), dtype=np.float32)
        mask = np.zeros(strength.shape, dtype=bool)
        mask[70:73, 70:73] = True
        mask[71, 71] = False  # an 8-pixel closed outline
        mask[250, 300:308] = True  # an 8-pixel open scratch
        strength[mask] = 0.13
        diagnostics: dict[str, Image.Image] = {}
        cleaned = suppress_fine_noise(mask, strength, np.ones_like(strength), 3,
                                      diagnostics=diagnostics)
        self.assertTrue(np.array_equal(cleaned[70:73, 70:73], mask[70:73, 70:73]))
        self.assertFalse(np.any(cleaned[250, 300:308]))
        removed = np.asarray(diagnostics["Removed fine noise"])
        self.assertEqual(int(removed[250, 305]), 255)
        self.assertEqual(int(removed[70, 70]), 0)

    def test_paper_speck_pass_protects_repeated_printed_dots(self) -> None:
        result = np.ones((180, 260, 3), dtype=np.float32)
        result[140:143, 220:223] = 0.65  # isolated paper dirt
        for y in range(20, 90, 9):
            for x in range(20, 90, 9):
                result[y:y + 3, x:x + 3] = 0.65  # regular printed pattern
        result[120:140, 30:130] = 0.1
        cleaned = remove_paper_specks(result.copy(), 1.0)
        self.assertTrue(np.all(cleaned[140:143, 220:223] == 1))
        self.assertTrue(np.all(cleaned[20:23, 20:23] == 0.65))
        self.assertTrue(np.all(cleaned[120:140, 30:130] == 0.1))
        np.testing.assert_array_equal(remove_paper_specks(result.copy(), 0), result)

    def test_smooth_paper_color_gradient_is_removed_but_print_remains(self) -> None:
        x = np.linspace(0, 1, 460, dtype=np.float32)
        left = np.array([125, 103, 70], dtype=np.float32)
        right = np.array([225, 205, 170], dtype=np.float32)
        row = left[None, :] * (1 - x[:, None]) + right[None, :] * x[:, None]
        image = np.uint8(np.round(np.broadcast_to(row, (320, 460, 3)).copy()))
        image[80:180, 30:40] = image[80:180, 30:40] * 0.55
        image[80:180, 300:310] = image[80:180, 300:310] * 0.55
        diagnostics: dict[str, Image.Image] = {}
        cleaned = np.asarray(clean_page(Image.fromarray(image), diagnostics=diagnostics))
        self.assertGreater(int(cleaned[200, 20].min()), 245)
        self.assertGreater(int(cleaned[200, 285].min()), 245)
        self.assertLess(int(cleaned[120, 35].min()), 215)
        self.assertLess(int(cleaned[120, 305].min()), 215)
        self.assertIn("Estimated paper", diagnostics)
        paper_estimate = np.asarray(diagnostics["Estimated paper"])
        self.assertGreater(int(paper_estimate[200, 440, 0]) -
                           int(paper_estimate[200, 20, 0]), 60)
        samples = np.asarray(diagnostics["Regional paper samples"])
        self.assertGreater(int(samples[200, 20]), 0)
        self.assertGreater(int(samples[200, 440]), 0)

    def test_solid_ink_does_not_appear_in_estimated_paper(self) -> None:
        image = np.full((420, 420, 3), (212, 190, 151), dtype=np.uint8)
        image[100:320, 100:320] = (28, 36, 51)
        diagnostics: dict[str, Image.Image] = {}
        result = np.asarray(clean_page(Image.fromarray(image), diagnostics=diagnostics))
        paper = np.asarray(diagnostics["Estimated paper"], dtype=np.int16)
        np.testing.assert_allclose(paper[210, 210], paper[80, 210], atol=8)
        self.assertLess(int(result[210, 210].max()), 95)

    def test_paper_tint_near_dark_ink_is_cleared_without_losing_ink_edges(self) -> None:
        retained = np.zeros((90, 120), dtype=bool)
        neutral = np.zeros(retained.shape, dtype=np.float32)
        spot = np.zeros(retained.shape, dtype=np.float32)
        purity = np.zeros(retained.shape, dtype=np.float32)
        retained[35:55, 35:45] = True
        neutral[35:55, 35:45] = 0.7  # dark ink core
        retained[35:55, 45:47] = True
        neutral[35:55, 45:47] = 0.12  # neutral soft edge
        retained[40:50, 47:49] = True
        neutral[40:50, 47:49] = 0.04
        spot[40:50, 47:49] = 0.12  # warm paper tint
        purity[40:50, 47:49] = 0.75
        retained[35:55, 90:100] = True
        spot[35:55, 90:100] = 0.5  # separate printed spot ink
        purity[35:55, 90:100] = 0.9
        cleaned = suppress_paper_tint_near_neutral_ink(
            retained, neutral, spot, purity, 0.4)
        self.assertFalse(np.any(cleaned[40:50, 47:49]))
        self.assertTrue(np.all(cleaned[35:55, 45:47]))
        self.assertTrue(np.all(cleaned[35:55, 90:100]))

    def test_non_ink_color_is_rejected_but_valid_antialiasing_is_unchanged(self) -> None:
        shape = (100, 140)
        retained = np.zeros(shape, dtype=bool)
        normalized = np.ones((*shape, 3), dtype=np.float32)
        strength = np.zeros(shape, dtype=np.float32)
        neutral = np.zeros(shape, dtype=np.float32)
        spot = np.zeros(shape, dtype=np.float32)
        purity = np.zeros(shape, dtype=np.float32)
        retained[40:60, 20:40] = True
        normalized[40:60, 20:40] = (0.15, 0.20, 0.30)
        neutral[40:60, 20:40] = strength[40:60, 20:40] = 0.7
        retained[42:50, 40:42] = True
        normalized[42:50, 40:42] = (0.8725, 0.88, 0.895)  # soft navy edge
        strength[42:50, 40:42] = 0.13
        retained[52:58, 40:42] = True
        normalized[52:58, 40:42] = (0.95, 0.82, 0.70)  # warm dirt near navy
        strength[52:58, 40:42] = 0.18
        retained[40:60, 90:110] = True
        normalized[40:60, 90:110] = (0.8, 0.4, 0.2)
        spot[40:60, 90:110] = strength[40:60, 90:110] = 0.5
        purity[40:60, 90:110] = 0.9
        retained[42:50, 88:90] = True
        normalized[42:50, 88:90] = (0.96, 0.88, 0.84)  # soft spot edge
        strength[42:50, 88:90] = 0.12
        palette = [{"id": 0, "average_rgb": [0.8, 0.4, 0.2]}]
        groups = np.zeros((180, 12, 12), dtype=np.int16)
        cleaned = suppress_non_ink_edge_color(
            retained, normalized, strength, neutral, spot, purity,
            0.4, palette, groups)
        self.assertFalse(np.any(cleaned[52:58, 40:42]))
        self.assertTrue(np.all(cleaned[42:50, 40:42]))
        self.assertTrue(np.all(cleaned[42:50, 88:90]))
        self.assertTrue(np.all(cleaned[40:60, 20:40]))

    def test_soft_spot_edge_survives_when_dark_ink_is_closer(self) -> None:
        shape = (90, 120)
        retained = np.zeros(shape, dtype=bool)
        normalized = np.ones((*shape, 3), dtype=np.float32)
        strength = np.zeros(shape, dtype=np.float32)
        neutral = np.zeros(shape, dtype=np.float32)
        spot = np.zeros(shape, dtype=np.float32)
        purity = np.zeros(shape, dtype=np.float32)
        retained[35:55, 30:50] = True
        normalized[35:55, 30:50] = (0.2, 0.2, 0.25)
        neutral[35:55, 30:50] = strength[35:55, 30:50] = 0.7
        retained[35:55, 56:76] = True
        normalized[35:55, 56:76] = (0.8, 0.4, 0.2)
        spot[35:55, 56:76] = strength[35:55, 56:76] = 0.5
        purity[35:55, 56:76] = 0.9
        retained[40:50, 51:53] = True
        normalized[40:50, 51:53] = (0.96, 0.88, 0.84)
        strength[40:50, 51:53] = 0.12
        cleaned = suppress_non_ink_edge_color(
            retained, normalized, strength, neutral, spot, purity, 0.4,
            [{"id": 0, "average_rgb": [0.8, 0.4, 0.2]}],
            np.zeros((180, 12, 12), dtype=np.int16))
        self.assertTrue(np.all(cleaned[40:50, 51:53]))

    def test_sobel_diagnostics_show_ink_and_color_edges(self) -> None:
        image = np.full((240, 320, 3), (240, 225, 195), dtype=np.uint8)
        image[70:170, 70:150] = (20, 20, 20)
        image[70:170, 190:270] = (210, 110, 30)
        diagnostics: dict[str, Image.Image] = {}
        clean_page(Image.fromarray(image), diagnostics=diagnostics)
        self.assertEqual(set(diagnostics), {"Sobel: ink", "Sobel: color",
                                            "Sobel: combined", "High frequencies",
                                            "Removed fine noise", "Estimated paper",
                                            "Paper corrected", "Ink selected",
                                            "Before speck cleanup",
                                            "Removed paper tint",
                                            "Regional paper samples",
                                            "Removed non-ink edge color"})
        for diagnostic in diagnostics.values():
            self.assertEqual(diagnostic.size, (320, 240))
        edge = np.asarray(diagnostics["Sobel: combined"])
        self.assertGreater(int(edge[120, 190]), int(edge[20, 20]) + 50)
        monochrome: dict[str, Image.Image] = {}
        clean_page(Image.fromarray(image[..., 0]), diagnostics=monochrome)
        self.assertEqual(set(monochrome), {"Paper corrected", "Ink selected",
                                           "Sobel: ink", "High frequencies",
                                           "Removed fine noise"})
        with self.assertRaises(ValueError):
            clean_page(Image.fromarray(image), fine_noise=3.1)



    def test_color_edge_sensitivity_keeps_more_weak_boundaries(self) -> None:
        page = np.full((240, 320, 3), 220, dtype=np.uint8)
        page[80:160, 80:240] = (230, 230, 195)
        source = Image.fromarray(page)
        conservative = np.asarray(clean_page(source, noise_floor=0.03,
                                              edge_sensitivity=0.5))
        sensitive = np.asarray(clean_page(source, noise_floor=0.03,
                                          edge_sensitivity=2.0))
        self.assertGreater(int(np.count_nonzero(sensitive[..., 2] < 250)),
                           int(np.count_nonzero(conservative[..., 2] < 250)))
        very_sensitive = np.asarray(clean_page(source, noise_floor=0.03,
                                               edge_sensitivity=10.0))
        self.assertGreaterEqual(int(np.count_nonzero(very_sensitive[..., 2] < 250)),
                                int(np.count_nonzero(sensitive[..., 2] < 250)))
        with self.assertRaises(ValueError):
            clean_page(source, edge_sensitivity=0.49)
        with self.assertRaises(ValueError):
            clean_page(source, edge_sensitivity=float("inf"))

    def test_paper_shadow_is_removed_while_two_spots_keep_their_colors(self) -> None:
        height, width = 400, 600
        position = np.linspace(0, 1, width, dtype=np.float32)
        page = np.empty((height, width, 3), dtype=np.float32)
        for channel, (light, shadow) in enumerate(((245, 195), (230, 175), (190, 135))):
            page[..., channel] = light + (shadow - light) * position
        page[70:180, 70:200] *= (0.78, 0.25, 0.20)
        page[70:180, 340:500] *= (0.22, 0.55, 0.92)
        report: dict[str, object] = {}
        result = np.asarray(clean_page(Image.fromarray(np.uint8(page)), report=report))
        self.assertEqual(len(report["spots"]), 2)
        self.assertEqual(len(report["color_histogram"]), 180)
        self.assertEqual(np.shape(report["color_saturation_density"]), (180, 12))
        self.assertEqual(np.shape(report["color_lightness_density"]), (180, 12))
        for x in (20, 300, 580):
            np.testing.assert_array_equal(result[20, x], [255, 255, 255])
        self.assertGreater(int(result[100, 100, 0]), int(result[100, 100, 2]) + 100)
        self.assertGreater(int(result[100, 400, 2]), int(result[100, 400, 0]) + 100)





    def test_narrow_scanner_bar_is_removed_but_printed_border_stays(self) -> None:
        page = np.full((500, 800), 255, dtype=np.uint8)
        page[20:28, :] = 0
        page[80:160, 80:720] = 0
        result = np.asarray(remove_scanner_edges(Image.fromarray(page)))
        self.assertTrue(np.all(result[20:28, :] == 255))
        self.assertTrue(np.all(result[100, 100:700] == 0))

    def test_equal_luminance_yellow_spot_is_found_and_estimated(self) -> None:
        image = np.full((280, 360, 3), 220, dtype=np.uint8)
        image[80:190, 50:150] = (235, 235, 80)
        image[80:190, 210:310] = (20, 20, 20)
        report: dict[str, object] = {}
        result = np.asarray(clean_page(Image.fromarray(image), report=report))
        np.testing.assert_array_equal(result[100, 40], [255, 255, 255])
        self.assertGreater(int(result[100, 100, 0]), 220)
        self.assertGreater(int(result[100, 100, 1]), 220)
        self.assertLess(int(result[100, 100, 2]), 120)
        self.assertLess(int(result[100, 250].max()), 30)
        self.assertIn("spot_color", report)









class InkReplacementTests(unittest.TestCase):
    @staticmethod
    def page() -> np.ndarray:
        page = np.full((40, 120, 3), 255, np.uint8)
        for column, grey in zip(range(10, 50), np.linspace(200, 90, 40)):       # a stroke fading from faint to its darkest
            page[5:20, column] = grey
        page[25:35, 70:100] = (200, 70, 60)                                      # a red ink the detection knows nothing about (it gets lumped in with the dark ink)
        return page





class InkSamplingTests(unittest.TestCase):
    @staticmethod
    def blurred_page() -> np.ndarray:
        page = np.full((120, 200, 3), 255, np.uint8)
        page[20:100, 20:90] = (50, 45, 40)                        # a heavy dark block
        page[30:90, 120:180] = (200, 90, 40)                      # a solid orange block
        return cv2.GaussianBlur(page, (0, 0), 2.5)                # soft edges that are a blend with paper

    def test_colors_come_from_solid_areas_never_soft_edges(self) -> None:
        from toolkit import ink_layers
        image = Image.fromarray(self.blurred_page())
        ids, solid, layers, sampled, small = ink_layers(image, [{"id": 0, "color": "#e89a60"}], "#4a423b")
        self.assertLess(float(solid[ids.index(-1)].max()), 70)     # the block's true color, not a lighter edge blend
        self.assertGreater(float(solid[ids.index(0)][0]), 180)     # the orange block's orange
        array = np.asarray(small)
        for ink_id, where in sampled.items():
            self.assertTrue(where.any(), ink_id)
            self.assertLess(int(array[where].min(axis=1).max()), 120, ink_id)   # only ink pixels, no edge or paper

    def test_a_painted_area_decides_an_inks_color_even_when_loose(self) -> None:
        from toolkit import ink_layers
        image = Image.fromarray(self.blurred_page())
        area = np.zeros((120, 200), np.uint8)
        area[15:105, 110:195] = 255                               # loose paint: the orange block plus paper and soft edges
        ids, solid, _, sampled, _ = ink_layers(image, [], "#4a423b", masks={-1: area})
        self.assertGreater(float(solid[ids.index(-1)][0]), 180)    # the dark ink is now read from the orange block
        self.assertTrue(sampled[-1].any())
        self.assertLess(float(solid[ids.index(-1)].max()), 215)    # and it is the orange, not a blend with the paper

    def test_an_added_ink_exists_only_once_it_has_a_painted_area(self) -> None:
        from toolkit import ink_layers
        image = Image.fromarray(self.blurred_page())
        without = ink_layers(image, [], "#4a423b", extra_inks={100: "#808080"})[0]
        self.assertEqual(without, [-1])
        area = np.zeros((120, 200), np.uint8)
        area[40:80, 130:170] = 255
        with_area = ink_layers(image, [], "#4a423b", extra_inks={100: "#808080"}, masks={100: area})
        self.assertEqual(with_area[0], [-1, 100])
        self.assertGreater(float(with_area[1][1][0]), 180)         # the added ink took the orange

    def test_painted_corrections_move_marks_to_the_ink_they_belong_to(self) -> None:
        from toolkit import ink_layers
        source = self.blurred_page()
        source[60:64, 150:154] = (20, 20, 20)                      # a black speck inside the orange block
        image = Image.fromarray(source)
        spots = [{"id": 0, "color": "#e89a60"}]
        ids, _, layers, _, _ = ink_layers(image, spots, "#4a423b")
        dark, orange = layers[ids.index(-1)], layers[ids.index(0)]
        self.assertGreater(float(dark[61, 151]), float(orange[61, 151]))      # left alone, the speck counts as dark ink
        area = np.zeros((120, 200), np.uint8)
        area[56:68, 146:158] = 255
        ids, _, layers, _, _ = ink_layers(image, spots, "#4a423b", forced={0: area})
        dark, orange = layers[ids.index(-1)], layers[ids.index(0)]
        self.assertEqual(float(dark[61, 151]), 0.0)                           # painted over as orange: no longer dark
        self.assertGreater(float(orange[61, 151]), 0.9)                       # and orange at full strength
        self.assertEqual(float(dark[40, 40]), float(ink_layers(image, spots, "#4a423b")[2][ids.index(-1)][40, 40]))   # nothing else moved



class TransparentOutputTests(unittest.TestCase):
    @staticmethod
    def page() -> np.ndarray:
        page = np.full((60, 140, 3), 255, np.uint8)
        page[10:50, 10:60] = (40, 36, 32)                          # a dark ink block
        page[10:50, 80:130] = (225, 140, 70)                       # an orange block
        return cv2.GaussianBlur(page, (0, 0), 1.2)                 # soft edges

    @staticmethod
    def over(rgba: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        return alpha * rgba[..., :3] + (1 - alpha) * np.array(background, np.float32)

    def test_laid_back_on_white_it_looks_the_same_with_or_without_known_inks(self) -> None:
        from toolkit import paper_to_alpha
        page = self.page()
        for inks in (None, [np.array([40, 36, 32], np.float32), np.array([225, 140, 70], np.float32)]):
            rgba = np.asarray(paper_to_alpha(Image.fromarray(page), inks))
            self.assertLess(float(np.abs(self.over(rgba, (255, 255, 255)) - page).max()), 3.5)
            self.assertEqual(int(rgba[2, 2, 3]), 0)                   # paper is transparent

    def test_known_inks_give_solid_print_in_the_inks_own_color(self) -> None:
        from toolkit import paper_to_alpha
        inks = [np.array([40, 36, 32], np.float32), np.array([225, 140, 70], np.float32)]
        rgba = np.asarray(paper_to_alpha(Image.fromarray(self.page()), inks))
        self.assertEqual(int(rgba[30, 35, 3]), 255)                   # the block's middle is fully opaque
        np.testing.assert_array_equal(rgba[30, 105, :3], (225, 140, 70))
        self.assertGreater(int(rgba[30, 105, 3]), 250)
        edge = rgba[30, 78:82]
        self.assertTrue(0 < int(edge[:, 3].max()) and int(edge[:, 3].min()) < 255)   # the soft edge is partly transparent
        np.testing.assert_array_equal(edge[edge[:, 3] > 60][:, :3].min(axis=0), (225, 140, 70))   # in the same color



class OtherColorTests(unittest.TestCase):
    def test_marks_that_are_no_ink_are_removed_unless_they_touch_one(self) -> None:
        from toolkit import other_color_marks
        page = np.full((60, 120, 3), 255, np.uint8)
        page[10:30, 10:50] = (30, 30, 30)                          # an ink
        page[10:30, 50:53] = (150, 60, 170)                        # its blended edge: unclaimed but touching it
        page[40:55, 80:110] = (150, 60, 170)                       # a stain on its own
        claimed = np.zeros((60, 120), np.float32)
        claimed[10:30, 10:50] = 1.0
        loose = other_color_marks(Image.fromarray(page), [claimed])
        self.assertTrue(loose[45:50, 90:100].all())                # the stain goes
        self.assertFalse(loose[10:30, 50:53].any())                # the edge stays
        self.assertFalse(loose[10:30, 10:50].any())                # the ink stays



class SolidInteriorTests(unittest.TestCase):
    def test_deconvolution_leaves_the_inside_of_thick_ink_alone(self) -> None:
        rng = np.random.default_rng(3)
        page = np.full((120, 160, 3), 255, np.uint8)
        page[20:100, 40:120] = 40                                  # a heavy block of ink
        mottled = np.clip(page.astype(np.float32) + rng.normal(0, 7, page.shape), 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(mottled, (0, 0), 1.3)           # a scan: blur, then the paper's grain
        source = Image.fromarray(blurred)
        result = np.asarray(upscale_coverage(source, 2)).astype(np.float32)
        inside = result[2 * 40:2 * 80, 2 * 60:2 * 100, 0]          # deep in the block, away from every edge
        flat = np.asarray(source.resize((320, 240), Image.Resampling.BICUBIC)).astype(np.float32)[2 * 40:2 * 80, 2 * 60:2 * 100, 0]
        self.assertLess(float(inside.std()), float(flat.std()) * 1.3 + 1.0)    # the grain is not amplified
        self.assertLess(abs(float(inside.mean()) - float(flat.mean())), 6.0)   # and no ink drained from it
        edge = result[2 * 60, 2 * 30:2 * 50, 0]                                # the edge itself is still sharpened
        self.assertLess(int(edge.min()), 80)
        self.assertGreater(int(edge.max()), 245)


class StrokeSmoothingTests(unittest.TestCase):
    def test_smoothing_keeps_real_features_and_evens_out_bumps(self) -> None:
        from toolkit import along_stroke_smooth
        page = np.zeros((70, 90, 1), np.float32)
        page[10:15, 8:40] = 1.0                    # a bar, 5 px thick, with a square end at x=39
        page[40:45, 8:60] = 1.0                    # a second bar whose top edge is bumpy
        page[39, 20] = page[39, 30] = page[39, 41] = 1.0      # one-pixel bumps on its top edge
        smoothed = along_stroke_smooth(page, 1.0, opencl=False)[..., 0]
        # The end of the first bar is a feature: its corner pixels are untouched.
        np.testing.assert_allclose(smoothed[10:15, 36:40], page[10:15, 36:40, 0], atol=0.02)
        # The bumps along the straight edge are pulled back toward it.
        for x in (20, 30, 41):
            self.assertLess(float(smoothed[39, x]), 0.9, x)





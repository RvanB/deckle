"""Stacks as data, sidecar files, automatic straightening, and headless runs."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deckle.imaging.core import (apply_ink_hints, paper_prepare, saturation_assignment,
                                 white_point_clip)
from deckle.export.files import compose_final
from deckle.imaging.filters import (auto_level_angle, detect_skew, median_filter,
                                    straighten_crop)
from deckle.export.pdf import PdfDocument, PdfOptions
from deckle.stack.pipeline import load_image, run_recipe, upscale_factor
from deckle.stack.recipe import (Recipe, Step, default_settings, load_recipe, make_preview,
                                 paste_steps, read_sidecar, recipe_from_json, recipe_to_json,
                                 save_recipe, sidecar_path, write_sidecar)


def text_page(width=900, height=1200, seed=1):
    page = np.full((height, width, 3), 240, np.uint8)
    rng = np.random.default_rng(seed)
    for row in range(110, height - 80, 40):
        x = 70
        while x < width - 120:
            w = int(rng.integers(20, 90))
            cv2.putText(page, "word"[:max(1, w // 22)], (x, row), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (30, 30, 30), 2, cv2.LINE_AA)
            x += w + 18
    return page


def spot_page():
    rgb = np.full((120, 160, 3), [232, 222, 200], np.uint8)
    rgb[20:60, 20:70] = [30, 30, 30]
    rgb[70:100, 90:140] = [200, 60, 30]
    return rgb


class RecipeTests(unittest.TestCase):
    def test_json_round_trip_keeps_settings_masks_and_key(self):
        mask = np.zeros((50, 70), np.uint8)
        mask[10:30, 5:40] = 255
        hints = np.zeros((50, 70), np.uint8)
        hints[2:5, 2:5] = 128
        hints[40:45, 60:65] = 255
        recipe = Recipe([
            Step("crop", {"angle": 1.25, "crop": [0.1, 0.1, 0.9, 0.9], "trim": True, "auto": False}),
            Step("upscale", default_settings("upscale")),
            Step("paper", {"auto_ink": False, "white_point": 240}, {"hints": hints}, "a.jpg"),
            Step("spot", default_settings("spot"), {"mask": mask}, "a.jpg"),
        ], 600)
        data = json.loads(json.dumps(recipe_to_json(recipe)))
        back = recipe_from_json(data)
        self.assertEqual(back.dpi, 600)
        self.assertEqual([s.kind for s in back.steps], ["crop", "upscale", "paper", "spot"])
        self.assertEqual(back.steps[0].settings["crop"], [0.1, 0.1, 0.9, 0.9])
        np.testing.assert_array_equal(back.steps[2].images["hints"], hints)
        np.testing.assert_array_equal(back.steps[3].images["mask"], mask)
        self.assertEqual(back.steps[3].origin, "a.jpg")
        self.assertEqual(back.key(), recipe.key())
        # A binary mask is stored at one bit per pixel.
        self.assertLess(len(data["steps"][3]["images"]["mask"]), 400)
        with self.assertRaises(ValueError):
            recipe_from_json({"format": "other"})
        with self.assertRaises(ValueError):
            recipe_from_json({"format": "document-cleaner-stack", "steps": [{"kind": "blur"}]})

    def test_hand_edits_are_flagged(self):
        self.assertIsNone(Step("median", {"radius": 2}).hand_edit_note())
        self.assertIsNone(Step("crop", {"angle": 90.0, "crop": None, "auto": False}).hand_edit_note())
        self.assertIsNone(Step("crop", {"angle": 2.0, "crop": [0, 0, 1, 1], "auto": True}).hand_edit_note())
        crop = Step("crop", {"angle": 1.5, "crop": None, "auto": False}, origin="p1.jpg")
        self.assertIn("1.50° rotation set by hand for p1.jpg", crop.hand_edit_note())
        spot = Step("spot", {}, {"mask": np.zeros((4, 4), np.uint8)}, "p1.jpg")
        self.assertIn("brush-painted color assignment on p1.jpg", spot.hand_edit_note())
        self.assertIsNone(Step("spot", {}).hand_edit_note())

    def test_paste_scales_pixel_settings_to_the_target_dpi(self):
        source = Recipe([Step("median", {"radius": 3}),
                         Step("deblur", default_settings("deblur") | {"scan_blur": 0.8}),
                         Step("spot", default_settings("spot"))], 300)
        source.steps[2].settings["trace"].update(accuracy=0.2, min_area=4.0)
        target = Recipe([Step("crop", default_settings("crop"))], 600)
        pasted = paste_steps(target, source, [0, 1, 2], 600)
        self.assertEqual([s.kind for s in pasted.steps], ["median", "deblur", "spot"])
        self.assertEqual(pasted.steps[0].settings["radius"], 6)
        self.assertEqual(pasted.steps[1].settings["scan_blur"], 1.6)
        self.assertEqual(pasted.steps[2].settings["trace"]["accuracy"], 0.4)
        self.assertEqual(pasted.steps[2].settings["trace"]["min_area"], 16)
        appended = paste_steps(target, source, [0], 600, append=True)
        self.assertEqual([s.kind for s in appended.steps], ["crop", "median"])
        self.assertEqual(source.steps[0].settings["radius"], 3)  # The source is not changed.

    def test_sidecar_files_and_previews(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            self.assertIsNone(read_sidecar(image))
            recipe = Recipe([Step("median", {"radius": 1})], 300)
            write_sidecar(image, recipe, make_preview(recipe, image, spot_page()))
            self.assertEqual(sidecar_path(image), Path(folder) / ".deckle" / "page.png" / "stack.json")
            sidecar = read_sidecar(image)
            self.assertEqual(sidecar.preview_image(image).shape[2], 3)
            # A changed stack or a changed scan makes the thumbnail stale.
            changed = Recipe([Step("median", {"radius": 2})], 300)
            write_sidecar(image, changed, sidecar.preview)
            self.assertIsNone(read_sidecar(image).preview_image(image))
            write_sidecar(image, recipe, sidecar.preview)
            os.utime(image, (time.time() + 10, time.time() + 10))
            self.assertIsNone(read_sidecar(image).preview_image(image))
            write_sidecar(image, Recipe())  # An empty stack removes the file.
            self.assertFalse(sidecar_path(image).exists())
            path = Path(folder) / "book.cleanup-recipe.json"
            save_recipe(path, recipe)
            self.assertEqual(load_recipe(path).steps[0].settings, {"radius": 1})


class SkewTests(unittest.TestCase):
    def test_detects_known_tilts(self):
        page = text_page()
        for tilt in (-6.3, -1.2, 0.0, 2.7, 12.0):
            detected = detect_skew(straighten_crop(page, tilt, trim=False))
            self.assertAlmostEqual(detected, -tilt, delta=0.1)

    def test_no_lines_and_quarter_turns(self):
        self.assertIsNone(detect_skew(np.full((500, 400, 3), 235, np.uint8)))
        self.assertEqual(auto_level_angle(np.full((500, 400, 3), 235, np.uint8), 88.0), (90.0, False))
        turned = np.rot90(straighten_crop(text_page(), 2.0, trim=False), 1)
        angle, found = auto_level_angle(turned, -90.0)
        self.assertTrue(found)
        self.assertAlmostEqual(angle, -92.0, delta=0.1)


class PipelineTests(unittest.TestCase):
    def test_steps_match_the_core_functions(self):
        rgb = spot_page()
        painted = np.zeros((60, 80), np.uint8)   # Painted at half size; stretched to fit.
        painted[35:50, 45:70] = 255
        recipe = Recipe([
            Step("median", {"radius": 1}),
            Step("paper", {"auto_ink": True, "white_point": 250}),
            Step("spot", default_settings("spot"), {"mask": painted}),
        ], 300)
        result = run_recipe(rgb, recipe)
        expected = median_filter(rgb, 1)
        flat, _samples, selected = paper_prepare(expected.copy(), True)
        expected = white_point_clip(apply_ink_hints(flat, selected, np.zeros(flat.shape[:2], np.uint8)), 250)
        mask = cv2.resize(painted, (160, 120), interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(result.assignment, mask)
        np.testing.assert_array_equal(result.final, compose_final(expected, mask))
        self.assertEqual(result.dpi, 300)
        unpainted = run_recipe(rgb, Recipe([Step("spot", default_settings("spot"))]))
        np.testing.assert_array_equal(unpainted.assignment, saturation_assignment(rgb, 25))

    def test_auto_straighten_records_the_angle_and_dpi_follows_upscaling(self):
        tilted = straighten_crop(text_page(), -2.5, trim=False)
        recipe = Recipe([Step("crop", {"angle": 0.0, "crop": None, "trim": True, "auto": True}),
                         Step("upscale", default_settings("upscale") | {"factor": 2})], 200)
        self.assertEqual(upscale_factor(recipe), 2)
        result = run_recipe(tilted, recipe)
        self.assertAlmostEqual(recipe.steps[0].settings["angle"], 2.5, delta=0.1)
        self.assertEqual(result.dpi, 400)
        blank = run_recipe(np.full((300, 200, 3), 230, np.uint8),
                           Recipe([Step("crop", {"angle": 0.0, "crop": None, "auto": True})]))
        self.assertIn("No text lines", blank.notes[0])

    def test_multi_page_pdf_shares_layers(self):
        rgb = spot_page()
        mask = saturation_assignment(rgb, 25)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.pdf"
            document = PdfDocument(path)
            for dpi in (150, 300, 600):
                document.add_page(rgb, mask, PdfOptions(dpi=dpi))
            document.close()
            data = path.read_bytes()
            self.assertIn(b"/Count 3", data)
            self.assertEqual(data.count(b"/Type /OCG"), 2)   # Shared by all pages.
            self.assertEqual(data.count(b"/Type /Page "), 3)
            self.assertIn(b"/MediaBox [0 0 76.8000 57.6000]", data)
            self.assertIn(b"/MediaBox [0 0 19.2000 14.4000]", data)
            self.assertFalse(any(name.startswith(".") for name in os.listdir(folder)))

    def test_load_image_reads_dpi(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            Image.fromarray(spot_page()).save(path, dpi=(600, 600))
            self.assertEqual(load_image(path)[1], 600)
            Image.fromarray(spot_page()).save(path, dpi=(72, 72))
            self.assertEqual(load_image(path)[1], 300)


if __name__ == "__main__":
    unittest.main()

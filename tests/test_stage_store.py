"""The .deckle folder: stacks, hand edits, and stored filter stages."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

from deckle.stack import pipeline
from deckle.stack.pipeline import run_recipe
from deckle.stack.recipe import (Recipe, Step, default_settings, legacy_sidecar_path,
                                 read_sidecar, recipe_to_json, sidecar_path, store_dir,
                                 write_sidecar)
from deckle.stack.store import stage_keys
from test_recipe_pipeline import spot_page


def mask_step():
    mask = np.zeros((120, 160), np.uint8)
    mask[70:100, 90:140] = 255
    return Step("spot", default_settings("spot"), {"mask": mask}, "page.png")


class StoreTests(unittest.TestCase):
    def test_stack_lives_in_the_deckle_folder_with_masks_as_files(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            recipe = Recipe([Step("median", {"radius": 1}), mask_step()], 300)
            write_sidecar(image, recipe)
            home = Path(folder) / ".deckle" / "page.png"
            self.assertEqual(store_dir(image), home)
            self.assertTrue((home / "stack.json").is_file())
            self.assertTrue((home / "02-spot" / "mask.png").is_file())
            data = json.loads((home / "stack.json").read_text())
            self.assertEqual(data["steps"][1]["files"], {"mask": "02-spot/mask.png"})
            self.assertNotIn("images", data["steps"][1])
            back = read_sidecar(image).recipe
            np.testing.assert_array_equal(back.steps[1].images["mask"], recipe.steps[1].images["mask"])
            self.assertEqual(back.key(), recipe.key())

            # Removing a filter removes its folder; an empty stack removes everything.
            write_sidecar(image, Recipe([Step("median", {"radius": 1})], 300))
            self.assertFalse((home / "02-spot").exists())
            write_sidecar(image, Recipe())
            self.assertFalse((Path(folder) / ".deckle").exists())

    def test_2doc_folders_are_moved_to_deckle(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            recipe = Recipe([Step("median", {"radius": 1}), mask_step()], 300)
            write_sidecar(image, recipe)
            os.rename(Path(folder) / ".deckle", Path(folder) / ".2doc")
            self.assertEqual(read_sidecar(image).recipe.key(), recipe.key())
            self.assertFalse((Path(folder) / ".2doc").exists())
            self.assertTrue((Path(folder) / ".deckle" / "page.png" / "02-spot" / "mask.png").is_file())

    def test_old_sidecars_are_read_and_moved(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            recipe = Recipe([mask_step()], 300)
            legacy = legacy_sidecar_path(image)
            legacy.write_text(json.dumps(recipe_to_json(recipe)))
            loaded = read_sidecar(image)
            self.assertEqual(loaded.recipe.key(), recipe.key())
            write_sidecar(image, loaded.recipe)
            self.assertFalse(legacy.exists())
            self.assertTrue(sidecar_path(image).is_file())

    def test_pipeline_reuses_stored_stages_until_something_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            recipe = Recipe([Step("median", {"radius": 1}),
                             Step("paper", {"auto_ink": True, "white_point": 250}),
                             mask_step()], 300)
            write_sidecar(image, recipe)
            first = run_recipe(spot_page(), recipe, store=image)
            home = store_dir(image)
            for name in ("01-median", "02-paper", "03-spot"):
                self.assertTrue((home / name / "result.png").is_file(), name)
            self.assertTrue((home / "02-paper" / "flat.png").is_file())

            def fail(*_args):
                raise AssertionError("recomputed")
            with patch.object(pipeline, "median_filter", fail), \
                 patch.object(pipeline, "paper_prepare", fail):
                again = run_recipe(spot_page(), recipe, store=image)
                np.testing.assert_array_equal(again.final, first.final)
                # A new white point reuses the paper estimate.
                recipe.steps[1].settings["white_point"] = 200
                run_recipe(spot_page(), recipe, store=image)
                recipe.steps[0].settings["radius"] = 2    # Changes everything after it.
                with self.assertRaises(AssertionError):
                    run_recipe(spot_page(), recipe, store=image)
            # A changed scan makes every stored stage stale.
            before = stage_keys(recipe, image)
            os.utime(image, (time.time() + 10, time.time() + 10))
            self.assertNotEqual(stage_keys(recipe, image)[0], before[0])

    def test_auto_crop_keys_ignore_the_detected_angle(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page.png"
            Image.fromarray(spot_page()).save(image)
            a = Recipe([Step("crop", {"angle": 1.3, "crop": None, "trim": True, "auto": True})])
            b = Recipe([Step("crop", {"angle": -0.4, "crop": None, "trim": True, "auto": True})])
            c = Recipe([Step("crop", {"angle": 89.0, "crop": None, "trim": True, "auto": True})])
            self.assertEqual(stage_keys(a, image), stage_keys(b, image))
            self.assertNotEqual(stage_keys(a, image), stage_keys(c, image))


if __name__ == "__main__":
    unittest.main()

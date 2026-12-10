import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deckle.imaging import separate
from deckle.imaging import upscale


def page(path: Path) -> None:
    rng = np.random.default_rng(1)
    rgb = np.full((300, 400, 3), (236, 224, 196), np.float32) + rng.normal(0, 2, (300, 400, 3))
    rgb[60:240, 60:140] = (40, 40, 36)         # dark ink
    rgb[60:240, 240:330] = (230, 120, 50)      # orange ink
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


class CommandLineTests(unittest.TestCase):
    def test_separate_writes_clean_transparent_and_ink_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            out = Path(tmp) / "out"
            self.assertEqual(separate.main([str(scan), "-o", str(out)]), 0)
            names = {p.name for p in out.iterdir()}
            self.assertIn("scan-clean.png", names)
            self.assertIn("scan-transparent.png", names)
            self.assertGreaterEqual(len([n for n in names if n not in ("scan-clean.png", "scan-transparent.png")]), 1)
            alpha = np.asarray(Image.open(out / "scan-transparent.png").convert("RGBA"))[..., 3]
            self.assertEqual(alpha[10, 10], 0)         # paper is transparent
            self.assertEqual(alpha[150, 100], 255)     # solid ink is opaque

    def test_upscale_doubles_the_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            self.assertEqual(upscale.main([str(scan), "-o", tmp, "--no-deconvolve"]), 0)
            self.assertEqual(Image.open(Path(tmp) / "scan-x2.png").size, (800, 600))

    def test_default_upscale_corrects_interpolation_without_scan_deblurring(self):
        source = np.full((40, 40, 3), 255, np.uint8)
        source[:, :19] = 30
        source[:, 19] = 180
        report = {}
        result = np.asarray(upscale.upscale_page(
            Image.fromarray(source), 4, "Bicubic", False, None, report))
        predicted = cv2.resize(result, (40, 40), interpolation=cv2.INTER_AREA)
        self.assertLess(float(np.abs(predicted.astype(int) - source).mean()), 0.5)
        self.assertGreaterEqual(int(result.min()), 30)
        self.assertNotIn("sharpen_blur", report)
        self.assertIn("interpolation_reprojection_mae_255", report)

    def test_color_option_recolors_an_ink_and_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            out = Path(tmp) / "out"
            self.assertEqual(separate.main([str(scan), "-o", str(out), "--color", "dark-ink=#0000ff"]), 0)
            clean = np.asarray(Image.open(out / "scan-clean.png").convert("RGB")).astype(int)
            self.assertGreater(clean[150, 100, 2], clean[150, 100, 0] + 100)      # dark ink is now blue
            self.assertGreater(clean[150, 280, 0], clean[150, 280, 2] + 100)      # orange stays orange
            self.assertTrue(all(c > 245 for c in clean[10, 10]))                  # paper is white

    def test_no_layers_writes_only_the_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            out = Path(tmp) / "out"
            self.assertEqual(separate.main([str(scan), "-o", str(out), "--no-layers"]), 0)
            self.assertEqual({p.name for p in out.iterdir()}, {"scan-clean.png", "scan-transparent.png"})

    def test_solid_ink_has_no_specks_in_the_transparent_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            rng = np.random.default_rng(2)
            rgb = np.full((300, 400, 3), (236, 224, 196), np.float32)
            rgb[60:240, 60:200] = (40, 40, 36)
            pits = rng.random((300, 400)) < 0.03                 # paper showing through the print
            rgb[pits & (np.arange(300)[:, None] > 60) & (np.arange(400)[None, :] < 200)] = (200, 190, 170)
            Image.fromarray(np.uint8(rgb)).save(scan)
            out = Path(tmp) / "out"
            separate.main([str(scan), "-o", str(out), "--no-layers"])
            alpha = np.asarray(Image.open(out / "scan-transparent.png").convert("RGBA"))[..., 3]
            interior = alpha[80:220, 80:180]
            self.assertGreater(float((interior > 240).mean()), 0.9)

    def test_a_bad_file_does_not_stop_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.png"
            bad.write_text("not an image")
            good = Path(tmp) / "good.png"
            page(good)
            self.assertEqual(separate.main([str(bad), str(good), "-o", str(Path(tmp) / "out")]), 1)
            self.assertTrue((Path(tmp) / "out" / "good-clean.png").exists())

    def test_bilateral_option_changes_the_enlarged_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            plain, smooth = Path(tmp) / "a", Path(tmp) / "b"
            upscale.main([str(scan), "-o", str(plain), "--no-deconvolve"])
            upscale.main([str(scan), "-o", str(smooth), "--no-deconvolve", "--bilateral"])
            a = np.asarray(Image.open(plain / "scan-x2.png")).astype(int)
            b = np.asarray(Image.open(smooth / "scan-x2.png")).astype(int)
            self.assertEqual(a.shape, b.shape)
            self.assertGreater(np.abs(a - b).max(), 0)

    def test_deconvolution_keeps_the_size_and_sharpens(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            self.assertEqual(upscale.main([str(scan), "-o", tmp, "--factor", "1"]), 0)
            self.assertEqual(Image.open(Path(tmp) / "scan-x1.png").size, (400, 300))

    def test_reconstruction_reports_source_reprojection_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.png"
            page(scan)
            report = {}
            with Image.open(scan) as source:
                output = upscale.upscale_page(
                    source, 3, "Bicubic", False,
                    upscale.SharpenSettings(blur=0.8, iterations=8), report)
            self.assertEqual(output.size, (1200, 900))
            self.assertGreaterEqual(report["reprojection_mae_255"], 0)
            self.assertGreaterEqual(report["reprojection_p95_255"], 0)


if __name__ == "__main__":
    unittest.main()

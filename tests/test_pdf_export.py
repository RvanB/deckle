"""Checks for the print PDF: structure, page size, layers, and a real render."""

import re
import shutil
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deckle.export.files import compose_final
from deckle.export.pdf import PdfOptions, write_pdf


def sample_page():
    rgb = np.full((200, 300, 3), 255, np.uint8)
    cv2.rectangle(rgb, (20, 20), (130, 180), (25, 25, 25), -1)
    cv2.circle(rgb, (75, 100), 25, (255, 255, 255), -1, cv2.LINE_AA)   # a hole
    cv2.circle(rgb, (220, 100), 50, (210, 80, 30), -1, cv2.LINE_AA)
    assignment = np.zeros(rgb.shape[:2], np.uint8)
    assignment[(rgb.max(axis=2).astype(int) - rgb.min(axis=2)) > 60] = 255
    return rgb, assignment


def read_pdf(path: Path):
    data = path.read_bytes()
    objects = {}
    for match in re.finditer(rb"(\d+) 0 obj\n", data):
        objects[int(match.group(1))] = match.start()
    xref = int(re.search(rb"startxref\n(\d+)", data).group(1))
    table = data[xref:].split(b"trailer")[0].split(b"\n")[2:]
    offsets = [int(line[:10]) for line in table if line.endswith(b" n ")]
    streams = []
    for body in re.finditer(rb"<<(.*?)>>\nstream\n", data, re.S):
        length = int(re.search(rb"/Length (\d+)", body.group(1)).group(1))
        start = body.end()
        streams.append((body.group(1), zlib.decompress(data[start:start + length])))
    return data, objects, offsets, streams


class PdfExportTests(unittest.TestCase):
    def test_structure_page_size_and_layers(self):
        rgb, assignment = sample_page()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_pdf(path, rgb, assignment, PdfOptions(dpi=150))
            data, objects, offsets, streams = read_pdf(path)
            self.assertTrue(data.startswith(b"%PDF-1.6"))
            self.assertEqual(offsets, [objects[number] for number in sorted(objects)])
            self.assertIn(b"/MediaBox [0 0 144.0000 96.0000]", data)   # 300×200 px at 150 DPI
            self.assertIn(b"/Name (Black and white)", data)
            self.assertIn(b"/Name (Spot color \\(raster\\))", data)
            content = next(stream for header, stream in streams if b"/Subtype" not in header)
            self.assertIn(b" c\n", content)
            self.assertIn(b"f*", content)
            self.assertIn(b"/Im0 Do", content)
            # Black is drawn after (over) the raster color.
            self.assertLess(content.index(b"/Im0 Do"), content.index(b"0 g"))
            image = next(header for header, _ in streams if b"/Subtype /Image" in header)
            self.assertIn(b"/DeviceRGB", image)

    def test_layer_choices(self):
        rgb, assignment = sample_page()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            write_pdf(path, rgb, assignment, PdfOptions(black_white="raster", spot_color="omit"))
            data, *_rest, streams = read_pdf(path)
            image = next(header for header, _ in streams if b"/Subtype /Image" in header)
            self.assertIn(b"/DeviceGray", image)       # black-and-white only: one channel
            self.assertNotIn(b"Spot color", data)
            write_pdf(path, rgb, assignment, PdfOptions(spot_color="vector"))
            data, *_rest, streams = read_pdf(path)
            self.assertNotIn(b"/Subtype /Image", data)
            content = streams[0][1]
            self.assertLess(content.index(b" rg"), content.index(b"0 g"))
            write_pdf(path, rgb, None)                  # no assignment: the page as an image
            self.assertIn(b"/Name (Page)", path.read_bytes())
        with self.assertRaises(ValueError):
            PdfOptions(black_white="ink").validate()

    @unittest.skipUnless(shutil.which("sips"), "needs macOS sips to render PDF")
    def test_rendered_pdf_matches_the_page(self):
        rgb, assignment = sample_page()
        expected = compose_final(rgb, assignment).astype(int)
        with tempfile.TemporaryDirectory() as folder:
            for options in (PdfOptions(dpi=72), PdfOptions(dpi=72, spot_color="vector"),
                            PdfOptions(dpi=72, black_white="raster")):
                pdf, png = Path(folder) / "page.pdf", Path(folder) / "page.png"
                write_pdf(pdf, rgb, assignment, options)
                subprocess.run(["sips", "-s", "format", "png", "-z", "200", "300",
                                str(pdf), "--out", str(png)], check=True, capture_output=True)
                rendered = Image.open(png).convert("RGBA")
                paper = Image.new("RGBA", rendered.size, "white")
                paper.alpha_composite(rendered)
                got = np.asarray(paper.convert("RGB")).astype(int)
                # Black is exact; colors pass through the display's color management.
                self.assertTrue((got[30:170, 25:45] < 40).all(), options)
                self.assertTrue((got[100, 75] > 230).all(), options)       # the hole
                self.assertEqual(int(np.argmax(got[100, 220])), 0, options)  # the spot is red-dominant
                different = np.abs(got - expected).max(axis=2) > 64
                self.assertLess(different.mean(), 0.005, options)


if __name__ == "__main__":
    unittest.main()

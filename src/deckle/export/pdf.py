"""Write print PDFs: each ink layer as vector outlines or raster, one page per image.

The usual choice is vector black and white over raster color.  Raster layers
are combined into one lossless image at the bottom; vector layers are drawn
over it (spot color, then black on top), each as a PDF layer (optional content
group) that viewers such as Acrobat can show or hide.  The page size comes from
the image size and the DPI.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deckle.imaging.core import make_layer
from deckle.imaging.trace import Shape, TraceSettings, layer_coverage, trace

VECTOR, RASTER, OMIT = "vector", "raster", "omit"
LAYER_STYLES = (VECTOR, RASTER, OMIT)


@dataclass(frozen=True)
class PdfOptions:
    black_white: str = VECTOR
    spot_color: str = RASTER
    dpi: float = 300.0

    def validate(self) -> "PdfOptions":
        if self.black_white not in LAYER_STYLES or self.spot_color not in LAYER_STYLES:
            raise ValueError("Each PDF layer must be vector, raster, or omit")
        if not 10 <= self.dpi <= 10_000:
            raise ValueError("PDF resolution must be between 10 and 10000 DPI")
        return self


def _fill_commands(shapes: list[Shape]) -> list[str]:
    """PDF path operators in image pixels, filled even-odd one shape at a time."""
    commands = []
    for shape in shapes:
        for segments, straight in shape:
            commands.append("%.2f %.2f m" % tuple(segments[0, 0]))
            for segment, line in zip(segments, straight):
                if line:
                    commands.append("%.2f %.2f l" % tuple(segment[3]))
                else:
                    commands.append("%.2f %.2f %.2f %.2f %.2f %.2f c" % tuple(segment[1:].ravel()))
            commands.append("h")
        commands.append("f*")
    return commands


def _raster(rgb: np.ndarray, assignment: np.ndarray | None,
            options: PdfOptions, final: np.ndarray | None) -> np.ndarray | None:
    """The combined raster layers over white, or None when nothing is raster."""
    if assignment is None:
        return final if final is not None else rgb
    black_white = options.black_white == RASTER
    spot = options.spot_color == RASTER
    if black_white and spot:
        return final if final is not None else _composite(rgb, assignment)
    if black_white:
        return make_layer(rgb, assignment, False)
    if spot:
        return make_layer(rgb, assignment, True)
    return None


def _composite(rgb: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    from deckle.export.files import compose_final
    return compose_final(rgb, assignment)


class PdfDocument:
    """A PDF written page by page, so a long batch never holds every page.

    Objects go to a temporary file as they are made; close() adds the page
    tree, the layer list and the cross-reference table, then moves the file
    into place.  Layers with the same name share one PDF layer across pages.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.temporary = self.path.with_name(f".{self.path.stem}.tmp.pdf")
        self.out = open(self.temporary, "wb")
        self.out.write(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")
        self.offsets: dict[int, int] = {}
        self.count = 0
        self.catalog, self.pages = self.reserve(), self.reserve()
        self.page_objects: list[int] = []
        self.groups: dict[str, int] = {}

    def reserve(self) -> int:
        self.count += 1
        return self.count

    def put(self, number: int, body: bytes) -> int:
        self.offsets[number] = self.out.tell()
        self.out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
        return number

    def add(self, body: bytes) -> int:
        return self.put(self.reserve(), body)

    def stream(self, dictionary: str, data: bytes) -> int:
        packed = zlib.compress(data, 6)
        return self.add(f"<< {dictionary} /Filter /FlateDecode /Length {len(packed)} >>\nstream\n"
                        .encode() + packed + b"\nendstream")

    def group(self, label: str) -> int:
        if label not in self.groups:
            self.groups[label] = self.add(f"<< /Type /OCG /Name {_text(label)} >>".encode())
        return self.groups[label]

    def add_page(self, rgb: np.ndarray, assignment: np.ndarray | None,
                 options: PdfOptions = PdfOptions(),
                 trace_settings: TraceSettings = TraceSettings(),
                 final: np.ndarray | None = None) -> None:
        """Add one page.  Without an assignment the page is one raster image."""
        options = options.validate()
        height, width = rgb.shape[:2]
        scale = 72.0 / options.dpi
        page_width, page_height = width * scale, height * scale
        content: list[str] = []
        used: list[tuple[str, int]] = []          # (resource name, layer object)
        xobjects: list[str] = []

        def begin_layer(label: str) -> None:
            name = f"oc{len(used)}"
            used.append((name, self.group(label)))
            content.append(f"/OC /{name} BDC")

        image = _raster(rgb, assignment, options, final)
        if image is not None and not (image == 255).all():
            gray = bool((image[..., 0] == image[..., 1]).all() and
                        (image[..., 1] == image[..., 2]).all())
            pixels = np.ascontiguousarray(image[..., 0] if gray else image)
            picture = self.stream(
                f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
                f"/ColorSpace /{'DeviceGray' if gray else 'DeviceRGB'} /BitsPerComponent 8 "
                f"/Interpolate false", pixels.tobytes())
            xobjects.append(f"/Im0 {picture} 0 R")
            if assignment is None:
                label = "Page"
            elif options.black_white == RASTER and options.spot_color == RASTER:
                label = "Black and white and spot color (raster)"
            elif options.black_white == RASTER:
                label = "Black and white (raster)"
            else:
                label = "Spot color (raster)"
            begin_layer(label)
            content += ["q", f"{page_width:.4f} 0 0 {page_height:.4f} 0 0 cm", "/Im0 Do", "Q", "EMC"]

        if assignment is not None:
            # Image pixels, y down, for the traced outlines.
            for spot, style, label in ((True, options.spot_color, "Spot color"),
                                       (False, options.black_white, "Black and white")):
                if style != VECTOR:
                    continue
                coverage, color = layer_coverage(rgb, assignment, spot)
                shapes = trace(coverage, trace_settings)
                if not shapes:
                    continue
                begin_layer(label)
                content += ["q", f"{scale:.6f} 0 0 {-scale:.6f} 0 {page_height:.4f} cm"]
                if spot:
                    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
                    content.append(f"{red:.4f} {green:.4f} {blue:.4f} rg")
                else:
                    content.append("0 g")
                content += _fill_commands(shapes)
                content += ["Q", "EMC"]

        contents = self.stream("", "\n".join(content).encode())
        properties = " ".join(f"/{name} {group} 0 R" for name, group in used)
        self.page_objects.append(self.add((
            f"<< /Type /Page /Parent {self.pages} 0 R "
            f"/MediaBox [0 0 {page_width:.4f} {page_height:.4f}] "
            f"/Resources << /XObject << {' '.join(xobjects)} >> /Properties << {properties} >> >> "
            f"/Contents {contents} 0 R >>").encode()))

    def close(self) -> None:
        if not self.page_objects:
            self.abort()
            raise ValueError("A PDF needs at least one page")
        kids = " ".join(f"{page} 0 R" for page in self.page_objects)
        self.put(self.pages, f"<< /Type /Pages /Kids [{kids}] /Count {len(self.page_objects)} >>"
                 .encode())
        groups = " ".join(f"{group} 0 R" for group in self.groups.values())
        self.put(self.catalog, (
            f"<< /Type /Catalog /Pages {self.pages} 0 R /OCProperties << /OCGs [{groups}] "
            f"/D << /Order [{groups}] /ON [{groups}] >> >> >>").encode())
        info = self.add(b"<< /Producer (Deckle) >>")
        xref = self.out.tell()
        self.out.write(f"xref\n0 {self.count + 1}\n0000000000 65535 f \n".encode())
        self.out.write("".join(f"{self.offsets[number]:010d} 00000 n \n"
                               for number in range(1, self.count + 1)).encode())
        self.out.write(f"trailer\n<< /Size {self.count + 1} /Root {self.catalog} 0 R "
                       f"/Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
        self.out.close()
        self.temporary.replace(self.path)

    def abort(self) -> None:
        self.out.close()
        self.temporary.unlink(missing_ok=True)


def _text(value: str) -> str:
    return "(" + value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ")"


def write_pdf(path: Path, rgb: np.ndarray, assignment: np.ndarray | None,
              options: PdfOptions = PdfOptions(),
              trace_settings: TraceSettings = TraceSettings(),
              final: np.ndarray | None = None) -> None:
    """Write a one-page PDF.  Without an assignment the page is one raster image."""
    document = PdfDocument(path)
    try:
        document.add_page(rgb, assignment, options, trace_settings, final)
    except BaseException:
        document.abort()
        raise
    document.close()

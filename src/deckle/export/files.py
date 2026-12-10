"""Export the edited final page and its component masks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deckle.imaging.core import make_layer
from deckle.export.pdf import PdfOptions, write_pdf
from deckle.imaging.trace import TraceSettings, trace_layer_svg


EXPORT_KINDS = ("final", "black_white", "spot_color", "assignment",
                "black_white_svg", "spot_color_svg", "pdf")
# Exports that need a Separate color assignment.
LAYER_KINDS = frozenset(("black_white", "spot_color", "assignment",
                         "black_white_svg", "spot_color_svg"))
SUFFIXES = {
    "final": ".png",
    "black_white": "-black-white.png",
    "spot_color": "-spot-color.png",
    "assignment": "-assignment.png",
    "black_white_svg": "-black-white.svg",
    "spot_color_svg": "-spot-color.svg",
    "pdf": ".pdf",
}
VECTOR_KINDS = {"black_white_svg": False, "spot_color_svg": True}  # kind -> spot layer


def compose_final(rgb: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    """Show spot pixels in color and neutral pixels in grayscale over white."""
    if rgb.shape[:2] != assignment.shape:
        raise ValueError("Assignment dimensions do not match the image")
    result = rgb.copy()
    neutral = assignment == 0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    result[neutral] = gray[neutral, None]
    return result


def planned_paths(folder: Path, basename: str, kinds: set[str]) -> dict[str, Path]:
    if basename.lower().endswith((".png", ".svg", ".pdf")):
        basename = basename[:-4]
    if (not basename or basename in {".", ".."} or Path(basename).name != basename
            or "\\" in basename):
        raise ValueError("Enter a filename without folders")
    unknown = kinds - set(EXPORT_KINDS)
    if unknown:
        raise ValueError(f"Unknown export type: {sorted(unknown)[0]}")
    if not kinds:
        raise ValueError("Select at least one export")
    return {kind: folder / f"{basename}{SUFFIXES[kind]}"
            for kind in EXPORT_KINDS if kind in kinds}


def export_bundle(folder: Path, basename: str, kinds: set[str],
                  rgb: np.ndarray, assignment: np.ndarray | None,
                  final_override: np.ndarray | None = None,
                  trace_settings: TraceSettings | None = None,
                  pdf_options: PdfOptions | None = None) -> list[Path]:
    paths = planned_paths(folder, basename, kinds)
    if assignment is not None and rgb.shape[:2] != assignment.shape:
        raise ValueError("Assignment dimensions do not match the image")
    if assignment is None and kinds & LAYER_KINDS:
        raise ValueError("Layer exports require a color assignment filter")
    if final_override is not None and final_override.shape != rgb.shape:
        raise ValueError("Finished image dimensions do not match")
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for kind, path in paths.items():
        if kind == "pdf":
            temporary = path.with_name(f".{path.stem}.tmp.pdf")
            try:
                write_pdf(temporary, rgb, assignment, pdf_options or PdfOptions(),
                          trace_settings or TraceSettings(), final_override)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            written.append(path)
            continue
        if kind in VECTOR_KINDS:
            svg = trace_layer_svg(rgb, assignment, VECTOR_KINDS[kind],
                                  trace_settings or TraceSettings())
            temporary = path.with_name(f".{path.stem}.tmp.svg")
            try:
                temporary.write_text(svg, encoding="utf-8")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            written.append(path)
            continue
        if kind == "final":
            pixels = (final_override if final_override is not None else
                      compose_final(rgb, assignment) if assignment is not None else rgb)
        elif kind == "black_white":
            pixels = make_layer(rgb, assignment, False)
        elif kind == "spot_color":
            pixels = make_layer(rgb, assignment, True)
        else:
            pixels = assignment
        temporary = path.with_name(f".{path.stem}.tmp.png")
        try:
            Image.fromarray(pixels).save(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        written.append(path)
    return written

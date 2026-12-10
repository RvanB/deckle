"""Run a filter stack on an image without the window: for batches and scripts.

Each filter calls the same functions the editor uses, so a batch result
matches what the editor shows for the same stack.  Given the image's path,
each stage's result is stored in its .deckle folder and reused while still
current (see store.py), so the editor and later batches start from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

from deckle.imaging.core import (apply_ink_hints, paper_prepare, process_image,
                                 saturation_assignment, white_point_clip, white_under_mask)
from deckle.export.files import compose_final
from deckle.imaging.overlay import apply_overlay
from deckle.imaging.filters import (auto_level_angle, deblur_image, denoise_image,
                                    median_filter, straighten_crop)
from deckle.stack.recipe import Recipe, Step, fit_mask, image_dpi, processing_settings
from deckle.stack.store import (paper_key, read_paper, read_stage, source_key, stage_keys,
                                write_paper, write_stage)
from deckle.imaging.trace import TraceSettings

ACTIONS = {
    "crop": "Straightening and cropping",
    "denoise": "Removing noise",
    "median": "Applying the median filter",
    "deblur": "Deblurring the scan",
    "upscale": "Upscaling",
    "paper": "Correcting the paper color",
    "clean": "Removing specks",
    "spot": "Separating colors",
    "external": "Applying the external edit",
}


class Canceled(Exception):
    pass


@dataclass
class Result:
    final: np.ndarray
    dpi: float                                   # Resolution of the final pixels.
    spot_source: np.ndarray | None = None        # Input and mask of a last Separate color.
    assignment: np.ndarray | None = None
    trace: TraceSettings | None = None
    trace_layers: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)


def upscale_factor(recipe: Recipe) -> int:
    """How much the stack enlarges the page.  Crops change the size of the page,
    not its resolution, so only upscaling changes the DPI."""
    factor = 1
    for step in recipe.steps:
        if step.kind == "upscale":
            factor *= int(step.settings.get("factor", 1))
    return factor


def load_image(path: Path) -> tuple[np.ndarray, float]:
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
        return rgb, image_dpi(image.info)


def crop_settings(step: Step, rgb: np.ndarray) -> tuple[tuple, bool | None]:
    """The (angle, crop, trim) this step uses on rgb, and whether lines were found."""
    s = step.settings
    angle = float(s.get("angle", 0.0))
    found = None
    if s.get("auto"):
        angle, found = auto_level_angle(rgb, angle)
        s["angle"] = angle  # Record what was found, as the editor does.
    crop = s.get("crop")
    return (angle, tuple(crop) if crop is not None else None, bool(s.get("trim", True))), found


def spot_mask(step: Step, rgb: np.ndarray) -> np.ndarray:
    painted = step.images.get("mask")
    if painted is not None:
        return fit_mask(painted, rgb.shape[:2])
    return saturation_assignment(rgb, int(step.settings.get("cutoff", 25)))


def paper_result(step: Step, prepared: tuple) -> np.ndarray:
    flat, _samples, selected = prepared
    hints = step.images.get("hints")
    hints = (fit_mask(hints, flat.shape[:2]) if hints is not None
             else np.zeros(flat.shape[:2], np.uint8))
    base = apply_ink_hints(flat, selected, hints)
    return white_point_clip(base, int(step.settings.get("white_point", 255)))


def run_step(step: Step, rgb: np.ndarray, result: Result | None = None) -> np.ndarray:
    kind, s = step.kind, step.settings
    if kind == "crop":
        settings, found = crop_settings(step, rgb)
        if found is False and result is not None:
            result.notes.append("No text lines found to straighten by; left level.")
        return straighten_crop(rgb, *settings)
    if kind == "median":
        return median_filter(rgb, int(s.get("radius", 1)))
    if kind == "upscale":
        _cleaned, enlarged, _report = process_image(Image.fromarray(rgb), processing_settings(s))
        return np.asarray(enlarged.convert("RGB"))
    if kind == "denoise":
        return np.asarray(denoise_image(Image.fromarray(rgb), processing_settings(s)).convert("RGB"))
    if kind == "deblur":
        return np.asarray(deblur_image(Image.fromarray(rgb), processing_settings(s)).convert("RGB"))
    if kind == "paper":
        return paper_result(step, paper_prepare(rgb.copy(), bool(s.get("auto_ink", True))))
    if kind == "clean":
        mask = step.images.get("mask")
        if mask is None:
            return rgb
        return white_under_mask(rgb, fit_mask(mask, rgb.shape[:2]))
    if kind == "external":
        return apply_overlay(rgb, step.images.get("overlay"))
    if kind == "spot":
        mask = spot_mask(step, rgb)
        if result is not None:
            result.spot_source, result.assignment = rgb, mask
        return compose_final(rgb, mask)
    raise ValueError(f"Unknown filter: {kind}")


def _stored_step(image: Path, index: int, keys: list[str], step: Step,
                 rgb: np.ndarray, result: Result) -> np.ndarray:
    """run_step, using and keeping the stage's stored result."""
    key = keys[index]
    if step.kind in ("clean", "spot", "external"):
        output = run_step(step, rgb, result)   # Quick, and Separate color needs its mask.
        made_on = step.settings.get("made_on")
        before = keys[index - 1] if index else source_key(image)
        if step.kind == "external" and made_on and made_on != before:
            result.notes.append(f"The external edit (filter {index + 1}) was made before "
                                "the filters ahead of it changed; check it in the editor.")
    elif (stored := read_stage(image, index, step.kind, key)) is not None:
        output, meta = stored
        if step.kind == "crop" and step.settings.get("auto"):
            step.settings["angle"] = meta.get("angle", step.settings.get("angle", 0.0))
            if meta.get("found") is False:
                result.notes.append("No text lines found to straighten by; left level.")
        return output
    elif step.kind == "paper":
        prepared_key = paper_key(keys[index - 1] if index else source_key(image),
                                 bool(step.settings.get("auto_ink", True)))
        prepared = read_paper(image, index, prepared_key)
        if prepared is None:
            prepared = paper_prepare(rgb.copy(), bool(step.settings.get("auto_ink", True)))
            write_paper(image, index, prepared_key, *prepared)
        output = paper_result(step, prepared)
    else:
        notes = len(result.notes)
        output = run_step(step, rgb, result)
        if step.kind == "crop":
            write_stage(image, index, "crop", key, output, angle=step.settings.get("angle"),
                        found=len(result.notes) == notes)
            return output
    write_stage(image, index, step.kind, key, output)
    return output


def run_recipe(rgb: np.ndarray, recipe: Recipe, dpi: float | None = None,
               progress: Callable[[int, int, str], None] | None = None,
               canceled: Callable[[], bool] | None = None, store: Path | None = None) -> Result:
    """Apply every step in order.  progress(step, total, action) is called before each.

    store is the image's path: stages are then read from and written to its
    .deckle folder.
    """
    result = Result(rgb, dpi or recipe.dpi)
    total = len(recipe.steps)
    keys = stage_keys(recipe, store) if store is not None else []
    for index, step in enumerate(recipe.steps):
        if canceled is not None and canceled():
            raise Canceled()
        if progress is not None:
            progress(index, total, ACTIONS[step.kind])
        result.spot_source = result.assignment = None
        if store is None:
            rgb = run_step(step, rgb, result)
        else:
            rgb = _stored_step(store, index, keys, step, rgb, result)
    result.final = rgb
    result.dpi = (dpi or recipe.dpi) * upscale_factor(recipe)
    last = recipe.steps[-1] if recipe.steps else None
    if last is not None and last.kind == "spot":
        trace = last.settings.get("trace", {})
        result.trace = TraceSettings(edge=float(trace.get("edge", 0.5)),
                                     accuracy=float(trace.get("accuracy", 0.2)),
                                     min_area=float(trace.get("min_area", 2.0)))
        result.trace_layers = set(trace.get("layers", []))
    else:
        result.spot_source = result.assignment = None
    return result

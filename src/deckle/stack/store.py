"""Each filter's result, kept in the image's .deckle folder for reopening.

Every stage folder (`.deckle/page.jpg/02-median/`) holds `result.png`, the
filter's output, and `stage.json` with the key it was made from.  The key
covers the scan (its size and modification time) and every filter up to and
including this one, so a result is used again only while nothing before it
has changed.  Correct paper also keeps its expensive intermediate images
(`flat.png`, `selected.png`, `samples.npy`), which depend only on its input
and the ink-selection switch, so painting hints or moving the white point
after reopening does not redo the paper estimate.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from deckle.stack.recipe import STORE_LOCK, Recipe, Step, source_stamp, stage_dir

RESULT = "result.png"
META = "stage.json"
PAPER_PARTS = ("flat", "selected")


def _key_settings(step: Step) -> dict:
    """The settings that decide this step's pixels."""
    s = dict(step.settings)
    if step.kind == "crop" and s.get("auto"):
        # The detected skew is found from the input; only the quarter turn is chosen.
        s["angle"] = 90 * round(float(s.get("angle", 0.0)) / 90)
    elif step.kind == "spot":
        s.pop("trace", None)  # Tracing happens at export, not in the raster.
    elif step.kind == "external":
        s = {}  # Only the overlay image decides its pixels.
    return s


def source_key(image: Path) -> str:
    return f"source:{image.name}:{source_stamp(image)}"


def stage_keys(recipe: Recipe, image: Path) -> list[str]:
    """One key per step: everything up to and including that step, and the scan."""
    keys = []
    previous = source_key(image)
    for step in recipe.steps:
        digest = hashlib.sha256(previous.encode())
        digest.update(json.dumps([step.kind, _key_settings(step)], sort_keys=True).encode())
        for name in sorted(step.images):
            picture = step.images[name]
            digest.update(name.encode() + str(picture.shape).encode() + picture.tobytes())
        previous = digest.hexdigest()[:24]
        keys.append(previous)
    return keys


def paper_key(input_key: str, auto_ink: bool) -> str:
    """Key of Correct paper's estimate: its input and the ink-selection switch."""
    return hashlib.sha256(f"{input_key}:paper:{bool(auto_ink)}".encode()).hexdigest()[:24]


def input_key(recipe: Recipe, index: int, image: Path) -> str:
    keys = stage_keys(Recipe(recipe.steps[:index], recipe.dpi), image)
    return keys[-1] if keys else source_key(image)


def _read_meta(folder: Path) -> dict:
    try:
        return json.loads((folder / META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        # Fast compression: stage images are large and written often.
        Image.fromarray(rgb).save(temporary, "PNG", compress_level=1)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_rgb(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as picture:
            return np.asarray(picture.convert("RGB")).copy()
    except OSError:
        return None


def read_stage(image: Path, index: int, kind: str, key: str) -> tuple[np.ndarray, dict] | None:
    """A stored result made from key, with its stage.json, or None."""
    folder = stage_dir(image, index, kind)
    meta = _read_meta(folder)
    if meta.get("key") != key:
        return None
    rgb = _load_rgb(folder / RESULT)
    return (rgb, meta) if rgb is not None else None


def stored_key(image: Path, index: int, kind: str) -> str | None:
    return _read_meta(stage_dir(image, index, kind)).get("key")


def write_stage(image: Path, index: int, kind: str, key: str, result: np.ndarray,
                **extra) -> None:
    """Store a stage's result.  extra values go in stage.json."""
    folder = stage_dir(image, index, kind)
    if not folder.parent.is_dir() or _read_meta(folder).get("key") == key:
        return  # No saved stack (it was cleared), or already stored.
    # Encode outside the lock, which saving a stack also needs.
    temporary = folder.parent / f".{folder.name}-{key}.png.tmp"
    try:
        Image.fromarray(result).save(temporary, "PNG", compress_level=1)
        with STORE_LOCK:
            if not folder.parent.is_dir():
                return
            folder.mkdir(exist_ok=True)
            meta = _read_meta(folder)
            (folder / META).unlink(missing_ok=True)   # Invalid until the new result is in.
            os.replace(temporary, folder / RESULT)
            meta = {k: v for k, v in meta.items() if k.startswith("paper")}
            meta.update(extra, key=key, kind=kind)
            (folder / META).write_text(json.dumps(meta), encoding="utf-8")
    except FileNotFoundError:
        pass  # The image's .deckle folder was removed meanwhile.
    finally:
        temporary.unlink(missing_ok=True)


def read_paper(image: Path, index: int, key: str
               ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
    """Correct paper's stored (flat, samples, selected), as paper_prepare returns."""
    folder = stage_dir(image, index, "paper")
    if _read_meta(folder).get("paper_key") != key:
        return None
    flat, selected = (_load_rgb(folder / f"{name}.png") for name in PAPER_PARTS)
    if flat is None or selected is None:
        return None
    samples = None
    if (folder / "samples.npy").is_file():
        samples = np.load(folder / "samples.npy", allow_pickle=False)
    return flat, samples, selected


def write_paper(image: Path, index: int, key: str, flat: np.ndarray,
                samples: np.ndarray | None, selected: np.ndarray) -> None:
    with STORE_LOCK:
        folder = stage_dir(image, index, "paper")
        if not folder.parent.is_dir():
            return
        folder.mkdir(exist_ok=True)
        meta = _read_meta(folder)
        if meta.get("paper_key") == key:
            return
        meta.pop("paper_key", None)
        (folder / META).write_text(json.dumps(meta), encoding="utf-8")
        _save_rgb(folder / "flat.png", flat)
        _save_rgb(folder / "selected.png", selected)
        if samples is not None:
            np.save(folder / "samples.npy", np.asarray(samples), allow_pickle=False)
        else:
            (folder / "samples.npy").unlink(missing_ok=True)
        meta["paper_key"] = key
        (folder / META).write_text(json.dumps(meta), encoding="utf-8")

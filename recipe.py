"""Filter stacks as data: recipes, and the sidecar file that keeps an image's edits.

A recipe is the ordered list of filters with their settings.  A step can also
carry hand edits made on one image: Correct paper's painted hints, and the
brush masks of Remove specks and Separate color.  Those are stored with the
step and stretched to fit when the recipe is applied to another image, so
batch use copies them too; `hand_edit_note` says which steps carry them so the
user can leave them out and redo them per image.

Everything the app keeps for an image lives in the image's folder, under
`.deckle/<image name>/` (for example `.deckle/page-3.jpg/`): `stack.json` with the
filters, `preview.jpg` for the library, and one folder per filter
(`01-crop/`, `02-paper/`, ...) holding that stage's result and any hand-painted
mask or hints as PNGs (see stage_store.py).  Recipe files use the same JSON
format with the images embedded.  Stacks saved by earlier versions in
`<image name>.cleanup.json` next to the image are still read, and moved on the
next save.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from document_core import Settings

FORMAT = "document-cleaner-stack"
VERSION = 1
STORE_NAME = ".deckle"        # Hidden folder beside the images.
LEGACY_STORE_NAMES = (".2doc",)  # Moved to STORE_NAME when first used.
STACK_FILE = "stack.json"
PREVIEW_FILE = "preview.jpg"
LEGACY_SIDECAR_SUFFIX = ".cleanup.json"
RECIPE_SUFFIX = ".cleanup-recipe.json"
DEFAULT_DPI = 300.0
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".jp2")

KINDS = ("crop", "denoise", "median", "deblur", "upscale", "paper", "clean", "spot",
         "external")
LABELS = {
    "crop": "Straighten and crop",
    "denoise": "Denoise (non-local means)",
    "median": "Median",
    "deblur": "Deblur scan",
    "upscale": "Upscale",
    "paper": "Correct paper",
    "clean": "Remove specks",
    "spot": "Separate color",
    "external": "External edit",
}
PROCESSING = frozenset(("denoise", "deblur", "upscale"))
# The image each kind can carry, painted by hand on one particular image.
HAND_EDIT_IMAGES = {"paper": "hints", "clean": "mask", "spot": "mask", "external": "overlay"}
# Guards every read-modify-write under .deckle (the editor and library both write).
STORE_LOCK = threading.RLock()


@dataclass
class Step:
    kind: str
    settings: dict
    images: dict[str, np.ndarray] = field(default_factory=dict)
    origin: str | None = None  # Name of the image the hand edits were made on.

    def hand_edit_note(self) -> str | None:
        """Why this step is specific to the image it was made on, or None."""
        if self.kind in HAND_EDIT_IMAGES and self.images.get(HAND_EDIT_IMAGES[self.kind]) is not None:
            what = {"paper": "painted keep-ink/paper hints",
                    "clean": "brush strokes", "spot": "brush-painted color assignment",
                    "external": "retouching done in another app"}[self.kind]
            where = f" on {self.origin}" if self.origin else ""
            return f"Includes {what}{where}; they are stretched to fit each image."
        if self.kind == "crop" and not self.settings.get("auto"):
            angle = float(self.settings.get("angle", 0.0))
            parts = []
            if round(angle, 3) % 90:
                parts.append(f"a {angle:.2f}° rotation")
            if self.settings.get("crop") is not None:
                parts.append("a crop box")
            if parts:
                where = f" for {self.origin}" if self.origin else ""
                return (f"Uses {' and '.join(parts)} set by hand{where}; "
                        "Detect for each image straightens every page on its own.")
        return None

    def copy(self) -> "Step":
        return Step(self.kind, json.loads(json.dumps(self.settings)),
                    {name: image.copy() for name, image in self.images.items()}, self.origin)


@dataclass
class Recipe:
    steps: list[Step] = field(default_factory=list)
    dpi: float = DEFAULT_DPI  # Resolution of the scan the pixel settings were chosen for.

    def copy(self) -> "Recipe":
        return Recipe([step.copy() for step in self.steps], self.dpi)

    def key(self) -> str:
        """A short hash of everything that affects the result."""
        digest = hashlib.sha256()
        digest.update(json.dumps([[s.kind, s.settings] for s in self.steps], sort_keys=True).encode())
        for step in self.steps:
            for name in sorted(step.images):
                image = step.images[name]
                digest.update(name.encode() + str(image.shape).encode() + image.tobytes())
        return digest.hexdigest()[:20]

    def scaled_for(self, dpi: float) -> "Recipe":
        """The recipe for a scan of another resolution.

        Settings measured in pixels (median radius, deblur width, trace
        accuracy and speck area) keep the same physical size.
        """
        factor = dpi / self.dpi if self.dpi else 1.0
        recipe = self.copy()
        recipe.dpi = dpi
        if abs(factor - 1) < 1e-6:
            return recipe
        for step in recipe.steps:
            s = step.settings
            if step.kind == "median":
                s["radius"] = max(1, round(s.get("radius", 1) * factor))
            elif step.kind in ("deblur", "upscale") and "scan_blur" in s:
                s["scan_blur"] = round(min(3.0, max(0.1, s["scan_blur"] * factor)), 2)
            elif step.kind == "spot":
                trace = s.setdefault("trace", {})
                if "accuracy" in trace:
                    trace["accuracy"] = round(min(2.0, max(0.05, trace["accuracy"] * factor)), 3)
                if "min_area" in trace:
                    trace["min_area"] = round(min(500.0, trace["min_area"] * factor * factor))
        return recipe


# --- settings helpers -------------------------------------------------------

def processing_settings(values: dict) -> Settings:
    known = {f.name for f in fields(Settings)}
    return Settings(**{name: value for name, value in values.items() if name in known})


def default_settings(kind: str) -> dict:
    if kind in PROCESSING:
        values = asdict(Settings())
        if kind == "denoise":
            values.update(jpeg_method="OpenCV non-local means", factor=1)
        elif kind == "deblur":
            values.update(deblur_scan=True, factor=1)
        return values
    return {
        "crop": {"angle": 0.0, "crop": None, "trim": True, "auto": False},
        "median": {"radius": 1},
        "paper": {"auto_ink": True, "white_point": 255},
        "clean": {},
        "external": {"app": None, "edit_file": None, "made_on": None},
        "spot": {"cutoff": 25, "trace": {"edge": 0.5, "accuracy": 0.2, "min_area": 2.0,
                                         "layers": []}},
    }[kind]


def fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Stretch a painted mask or hint image to another image size."""
    if mask.shape == tuple(shape):
        return mask.copy()
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


# --- JSON -------------------------------------------------------------------

def _encode_image(image: np.ndarray) -> str:
    picture = Image.fromarray(image)
    if image.ndim == 2 and set(np.unique(image).tolist()) <= {0, 255}:
        picture = picture.convert("1")  # One bit per pixel: masks compress to little.
    buffer = io.BytesIO()
    picture.save(buffer, "PNG", optimize=False, compress_level=9)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _picture_array(picture: Image.Image) -> np.ndarray:
    """Masks and hints come back as one channel; overlays keep their color."""
    mode = picture.mode if picture.mode in ("RGB", "RGBA") else "L"
    return np.asarray(picture.convert(mode)).copy()


def _decode_image(text: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(text))) as picture:
        return _picture_array(picture)


def recipe_to_json(recipe: Recipe, preview: dict | None = None) -> dict:
    data = {"format": FORMAT, "version": VERSION, "dpi": recipe.dpi, "steps": []}
    for step in recipe.steps:
        entry = {"kind": step.kind, "settings": step.settings}
        if step.images:
            entry["images"] = {name: _encode_image(image) for name, image in step.images.items()}
        if step.origin:
            entry["origin"] = step.origin
        data["steps"].append(entry)
    if preview:
        data["preview"] = preview
    return data


def _read_png(path: Path) -> np.ndarray:
    with Image.open(path) as picture:
        return _picture_array(picture)


def _write_png(path: Path, image: np.ndarray, level: int = 6) -> None:
    picture = Image.fromarray(image)
    if image.ndim == 2 and set(np.unique(image).tolist()) <= {0, 255}:
        picture = picture.convert("1")
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        picture.save(temporary, "PNG", compress_level=level)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def recipe_from_json(data: dict, base: Path | None = None) -> Recipe:
    """Read a stack; base is the folder that files named in it are relative to."""
    if data.get("format") != FORMAT:
        raise ValueError("Not a document cleaner stack file")
    if int(data.get("version", 0)) > VERSION:
        raise ValueError("This stack was saved by a newer version of the app")
    steps = []
    for entry in data.get("steps", []):
        kind = entry.get("kind")
        if kind not in KINDS:
            raise ValueError(f"Unknown filter in stack: {kind!r}")
        settings = default_settings(kind)
        saved = entry.get("settings", {})
        if kind == "spot":
            settings["trace"].update(saved.get("trace", {}))
            saved = {k: v for k, v in saved.items() if k != "trace"}
        settings.update(saved)
        images = {name: _decode_image(text) for name, text in entry.get("images", {}).items()}
        for name, relative in entry.get("files", {}).items():
            if base is None:
                raise ValueError("This stack refers to image files but has no folder")
            images[name] = _read_png(base / relative)
        steps.append(Step(kind, settings, images, entry.get("origin")))
    return Recipe(steps, float(data.get("dpi", DEFAULT_DPI)))


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_recipe(path: Path, recipe: Recipe) -> None:
    _write_json(path, recipe_to_json(recipe))


def load_recipe(path: Path) -> Recipe:
    return recipe_from_json(json.loads(Path(path).read_text(encoding="utf-8")))


# --- the .deckle folder -----------------------------------------------------

def store_dir(image: Path) -> Path:
    """Where the app keeps everything for this image."""
    return image.parent / STORE_NAME / image.name


def stage_name(index: int, kind: str) -> str:
    return f"{index + 1:02d}-{kind}"


def stage_dir(image: Path, index: int, kind: str) -> Path:
    return store_dir(image) / stage_name(index, kind)


def sidecar_path(image: Path) -> Path:
    """The file holding the image's filter stack."""
    return store_dir(image) / STACK_FILE


def move_legacy_store(image: Path) -> None:
    """Move the image's folder from an earlier name of the app's folder."""
    target = store_dir(image)
    if target.exists():
        return
    for name in LEGACY_STORE_NAMES:
        old = image.parent / name / image.name
        if old.is_dir():
            target.parent.mkdir(exist_ok=True)
            os.replace(old, target)
            try:
                old.parent.rmdir()   # Once no other image is left in it.
            except OSError:
                pass
            return


def legacy_sidecar_path(image: Path) -> Path:
    return image.with_name(image.name + LEGACY_SIDECAR_SUFFIX)


def is_image(path: Path) -> bool:
    return (path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith(".")
            and path.is_file())


def source_stamp(image: Path) -> str:
    stat = image.stat()
    return f"{stat.st_size}-{int(stat.st_mtime)}"


@dataclass
class Sidecar:
    recipe: Recipe
    preview: dict | None = None  # {"key", "jpeg"}: thumbnail of the result.

    def preview_image(self, image: Path) -> np.ndarray | None:
        """The result thumbnail, if it was made from this recipe and image."""
        if not self.preview or self.preview.get("key") != preview_key(self.recipe, image):
            return None
        with Image.open(io.BytesIO(base64.b64decode(self.preview["jpeg"]))) as picture:
            return np.asarray(picture.convert("RGB")).copy()


def preview_key(recipe: Recipe, image: Path) -> str:
    return f"{recipe.key()}-{source_stamp(image)}"


def make_preview(recipe: Recipe, image: Path, result: np.ndarray, size: int = 384) -> dict:
    picture = Image.fromarray(result)
    picture.thumbnail((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    picture.convert("RGB").save(buffer, "JPEG", quality=85)
    return {"key": preview_key(recipe, image), "jpeg": base64.b64encode(buffer.getvalue()).decode()}


def read_sidecar(image: Path) -> Sidecar | None:
    """The image's saved stack and thumbnail, or None if it has none."""
    with STORE_LOCK:
        move_legacy_store(image)
        path = sidecar_path(image)
        if not path.is_file():
            legacy = legacy_sidecar_path(image)
            if not legacy.is_file():
                return None
            data = json.loads(legacy.read_text(encoding="utf-8"))
            return Sidecar(recipe_from_json(data), data.get("preview"))
        data = json.loads(path.read_text(encoding="utf-8"))
        preview = None
        saved = data.get("preview")
        picture = path.parent / PREVIEW_FILE
        if saved and picture.is_file():
            preview = {"key": saved.get("key"),
                       "jpeg": base64.b64encode(picture.read_bytes()).decode("ascii")}
        return Sidecar(recipe_from_json(data, path.parent), preview)


def write_sidecar(image: Path, recipe: Recipe, preview: dict | None = None) -> None:
    """Save the image's stack.  An empty stack removes its .deckle folder.

    Hand-painted masks and hints go in their filter's folder as PNGs, and
    folders of filters no longer in the stack are removed with their results.
    """
    with STORE_LOCK:
        move_legacy_store(image)
        folder = store_dir(image)
        legacy_sidecar_path(image).unlink(missing_ok=True)
        if not recipe.steps:
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
            try:
                folder.parent.rmdir()   # Only succeeds once no image uses it.
            except OSError:
                pass
            return
        folder.mkdir(parents=True, exist_ok=True)
        data = recipe_to_json(Recipe([Step(s.kind, s.settings, {}, s.origin)
                                      for s in recipe.steps], recipe.dpi))
        names = set()
        for index, (step, entry) in enumerate(zip(recipe.steps, data["steps"])):
            name = stage_name(index, step.kind)
            names.add(name)
            stage = folder / name
            stage.mkdir(exist_ok=True)
            for image_name in set(HAND_EDIT_IMAGES.values()) - set(step.images):
                (stage / f"{image_name}.png").unlink(missing_ok=True)
            if step.images:
                entry["files"] = {}
                for image_name, picture in step.images.items():
                    _write_png(stage / f"{image_name}.png", picture)
                    entry["files"][image_name] = f"{name}/{image_name}.png"
        for child in folder.iterdir():
            if child.is_dir() and child.name[:2].isdigit() and child.name not in names:
                shutil.rmtree(child, ignore_errors=True)
        if preview:
            data["preview"] = {"key": preview["key"], "file": PREVIEW_FILE}
            temporary = folder / f".{PREVIEW_FILE}.tmp"
            temporary.write_bytes(base64.b64decode(preview["jpeg"]))
            os.replace(temporary, folder / PREVIEW_FILE)
        else:
            (folder / PREVIEW_FILE).unlink(missing_ok=True)
        _write_json(folder / STACK_FILE, data)


def image_dpi(info: dict) -> float:
    """The scan resolution from PIL image info; 72 or less is taken as unknown."""
    dpi = info.get("dpi")
    try:
        value = float(dpi[0]) if dpi else 0.0
    except (TypeError, ValueError, IndexError):
        value = 0.0
    # PNG stores pixels per meter, so 600 DPI reads back as 599.9988.
    return round(value, 1) if value >= 100 else DEFAULT_DPI


def paste_steps(target: Recipe | None, source: Recipe, chosen: list[int],
                dpi: float, append: bool = False) -> Recipe:
    """The target image's stack after pasting the chosen steps of source.

    Pixel settings are rescaled from the source scan's DPI to the target's.
    With append the steps go after the target's own; otherwise they replace them.
    """
    picked = Recipe([source.steps[i].copy() for i in chosen], source.dpi).scaled_for(dpi)
    kept = target.copy().steps if (append and target is not None) else []
    return Recipe(kept + picked.steps, dpi)

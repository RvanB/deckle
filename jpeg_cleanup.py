"""Optional, deterministic JPEG-noise cleanup before document upscaling."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


METHODS = ("Off", "OpenCV non-local means", "G'MIC non-local means",
           "G'MIC anisotropic")


def gmic_available() -> bool:
    return shutil.which("gmic") is not None


def _gmic_process(image: Image.Image, method: str, strength: float) -> Image.Image:
    executable = shutil.which("gmic")
    if executable is None:
        raise RuntimeError("G'MIC is not installed. Choose OpenCV non-local means or install the gmic CLI.")
    with tempfile.TemporaryDirectory(prefix="doc-cleanup-gmic-") as folder:
        source = Path(folder) / "input.png"
        target = Path(folder) / "output.png"
        image.save(source)
        if method == "G'MIC non-local means":
            command = ["denoise", f"{strength:.2f},{strength:.2f},5,6,1,1"]
        elif method == "G'MIC anisotropic":
            command = ["smooth", f"{strength * 3:.2f},0.7,0.3"]
        else:
            raise ValueError(f"unknown G'MIC method: {method}")
        completed = subprocess.run(
            [executable, str(source), *command, "-o", str(target)],
            capture_output=True, text=True, check=False, timeout=600)
        if completed.returncode != 0 or not target.is_file():
            detail = completed.stderr.strip().splitlines()
            raise RuntimeError("G'MIC failed: " + (detail[-1] if detail else "no output image"))
        with Image.open(target) as output:
            return output.convert("RGB").copy()


def clean_jpeg(image: Image.Image, method: str = "Off", strength: float = 6.0,
               mix: float = 1.0, protect_ink: bool = True) -> Image.Image:
    """Apply a tunable, non-AI cleanup pass without changing image dimensions."""
    if method not in METHODS:
        raise ValueError(f"unknown JPEG cleanup method: {method}")
    if not (0 <= strength <= 20 and 0 <= mix <= 1):
        raise ValueError("strength must be 0–20 and mix must be 0–1")
    original = image.convert("RGB")
    if method == "Off" or strength == 0 or mix == 0:
        return original.copy()
    rgb = np.asarray(original)
    if method == "OpenCV non-local means":
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cleaned = cv2.cvtColor(cv2.fastNlMeansDenoisingColored(
            bgr, None, strength, strength, 7, 21), cv2.COLOR_BGR2RGB)
    else:
        cleaned = np.asarray(_gmic_process(original, method, strength))
    alpha = np.full(rgb.shape[:2], mix, np.float32)
    if protect_ink:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        paper = float(np.percentile(gray, 80))
        core = np.clip((paper - gray - 45) / 55, 0, 1)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
        edge = np.clip((np.hypot(gx, gy) - 8) / 24, 0, 1)
        alpha *= 1 - np.maximum(core, edge)
    result = rgb.astype(np.float32) * (1 - alpha[..., None]) + cleaned * alpha[..., None]
    return Image.fromarray(np.uint8(np.rint(result)), "RGB")

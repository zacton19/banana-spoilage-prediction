"""Image loading/preprocessing shared by data prep, training, CLI prediction and the web app.

Keeping this in one place guarantees the model sees identically-processed pixels at
training time and at serving time.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps
import pillow_heif

from .config import IMG_SIZE

pillow_heif.register_heif_opener()  # lets PIL open iPhone .HEIC files

_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_DATETIME = 306


def open_image(src: str | Path | BinaryIO) -> Image.Image:
    """Open any PIL-supported image (incl. HEIC) and apply its EXIF rotation."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def capture_time(path: str | Path) -> datetime:
    """Return when the photo was taken, from EXIF DateTimeOriginal."""
    with Image.open(path) as img:
        exif = img.getexif()
        raw = exif.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
    if not raw:
        raise ValueError(f"{path} has no EXIF capture time")
    return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")


def to_model_input(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Center-crop to a square and resize. The banana is assumed roughly centered."""
    return ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS)


def to_array(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 HxWx3 array in [0, 255] (the model rescales internally)."""
    return np.asarray(img, dtype=np.float32)


def load_for_inference(src: str | Path | BinaryIO) -> np.ndarray:
    """Full serving path: file -> (1, IMG_SIZE, IMG_SIZE, 3) float32 batch."""
    return to_array(to_model_input(open_image(src)))[None, ...]

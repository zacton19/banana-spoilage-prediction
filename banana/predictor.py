"""Loads the trained model once and turns images into spoilage predictions."""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import keras
import numpy as np

from . import config
from .imaging import load_for_inference


@dataclass
class Prediction:
    days_remaining: float
    verdict: str
    inference_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def verdict(days: float) -> str:
    if days < 0.5:
        return "Spoiled or about to be: banana bread time."
    if days < 2:
        return "Very ripe. Eat it today or tomorrow."
    if days < 4:
        return "Ripe. Good to eat over the next few days."
    return "Still fresh. Plenty of time left."


class Predictor:
    def __init__(self, model_path: Path = config.MODEL_PATH, meta_path: Path = config.MODEL_META):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found. Run `python train.py` first.")
        self.model = keras.models.load_model(model_path, compile=False)
        meta = json.loads(Path(meta_path).read_text()) if Path(meta_path).exists() else {}
        self.max_days = float(meta.get("max_days", 14.0))
        self.model.predict(np.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 3), np.float32), verbose=0)  # warm-up

    def predict(self, src: str | Path | BinaryIO) -> Prediction:
        x = load_for_inference(src)
        t0 = time.perf_counter()
        raw = float(np.asarray(self.model.predict(x, verbose=0)).ravel()[0])
        ms = (time.perf_counter() - t0) * 1000
        days = float(np.clip(raw, 0.0, self.max_days))
        return Prediction(round(days, 2), verdict(days), round(ms, 1))

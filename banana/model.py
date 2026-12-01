"""MobileNetV2 transfer-learning regressor."""
from __future__ import annotations

import keras
from keras import layers

from .config import IMG_SIZE


def augmentation(seed: int) -> keras.Sequential:
    """Train-time-only augmentation for robustness to orientation and lighting.

    Hue/saturation are deliberately NOT jittered: peel color (yellow -> spotted -> brown)
    is the signal the model needs to read.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.5, fill_mode="reflect", seed=seed),  # any angle
            layers.RandomZoom((-0.15, 0.15), fill_mode="reflect", seed=seed),
            layers.RandomTranslation(0.1, 0.1, fill_mode="reflect", seed=seed),
            layers.RandomBrightness(0.25, value_range=(0, 255), seed=seed),
            layers.RandomContrast(0.25, seed=seed),
        ],
        name="augmentation",
    )


def build_model(seed: int, dropout: float = 0.3) -> tuple[keras.Model, keras.Model]:
    """Returns (full model, MobileNetV2 backbone) so the caller can (un)freeze the backbone."""
    backbone = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet", pooling="avg"
    )
    backbone.trainable = False

    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")        # RGB in [0, 255]
    x = augmentation(seed)(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)  # -> [-1, 1]
    x = backbone(x, training=False)  # keep BatchNorm in inference mode, even when fine-tuning
    x = layers.Dropout(dropout, seed=seed)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, name="days_remaining")(x)
    return keras.Model(inputs, outputs, name="banana_spoilage"), backbone


def unfreeze_top(backbone: keras.Model, n_layers: int) -> None:
    """Unfreeze the last n_layers of the backbone (BatchNorm layers stay frozen)."""
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

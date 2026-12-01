"""Step 2: fine-tune MobileNetV2 to regress days-until-spoiled, then evaluate on the test split.

Two-phase transfer learning:
  1. Backbone frozen; train only the new regression head.
  2. Unfreeze the top of MobileNetV2 and fine-tune with a small learning rate.

Outputs: models/banana_mobilenetv2.keras, models/model_meta.json,
         reports/metrics.json, reports/training_curves.png, reports/test_predictions.png

Usage:
    python train.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import argparse
import csv
import json
import time

import keras
import numpy as np
from PIL import Image

from banana import config
from banana.imaging import to_array
from banana.model import build_model, unfreeze_top


def load_split(rows: list[dict], split: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    sel = [r for r in rows if r["split"] == split]
    x = np.stack([to_array(Image.open(config.PROCESSED_DIR / r["filename"]).convert("RGB")) for r in sel])
    y = np.array([float(r["days_remaining"]) for r in sel], dtype=np.float32)
    return x, y, sel


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res, ss_tot = float(np.sum(err**2)), float(np.sum((y - y.mean()) ** 2))
    return {
        "mae_days": float(np.mean(np.abs(err))),
        "rmse_days": float(np.sqrt(np.mean(err**2))),
        "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
        "within_1_day": float(np.mean(np.abs(err) <= 1.0)),
    }


def plot(history: dict, y: np.ndarray, p: np.ndarray, phase1_epochs: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["mae"], label="train MAE")
    ax.plot(history["val_mae"], label="val MAE")
    ax.axvline(phase1_epochs - 0.5, ls="--", c="gray", lw=1, label="start fine-tuning")
    ax.set(xlabel="epoch", ylabel="MAE (days)", title="Training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "training_curves.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = max(y.max(), p.max()) + 0.5
    ax.plot([0, lim], [0, lim], "--", c="gray", lw=1)
    ax.scatter(y, p, alpha=0.7)
    ax.set(xlabel="actual days remaining", ylabel="predicted days remaining",
           title="Test set predictions", xlim=(-0.3, lim), ylim=(-0.3, lim))
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "test_predictions.png", dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-epochs", type=int, default=30)
    ap.add_argument("--finetune-epochs", type=int, default=30)
    ap.add_argument("--finetune-layers", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    keras.utils.set_random_seed(config.SEED)
    for d in (config.MODEL_DIR, config.REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    with open(config.LABELS_CSV) as fh:
        rows = list(csv.DictReader(fh))
    x_tr, y_tr, _ = load_split(rows, "train")
    x_va, y_va, _ = load_split(rows, "val")
    x_te, y_te, te_rows = load_split(rows, "test")
    print(f"backend={keras.backend.backend()}  train={len(y_tr)} val={len(y_va)} test={len(y_te)}")

    model, backbone = build_model(config.SEED)
    fit_kw = dict(validation_data=(x_va, y_va), batch_size=args.batch_size, verbose=2)

    def callbacks(patience: int):
        return [keras.callbacks.EarlyStopping("val_mae", patience=patience, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau("val_mae", factor=0.5, patience=4, min_lr=1e-6)]

    t0 = time.time()
    print("\n== Phase 1: train regression head (backbone frozen) ==")
    model.compile(keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=1.0), metrics=["mae"])
    h1 = model.fit(x_tr, y_tr, epochs=args.head_epochs, callbacks=callbacks(8), **fit_kw).history

    print(f"\n== Phase 2: fine-tune top {args.finetune_layers} backbone layers ==")
    unfreeze_top(backbone, args.finetune_layers)
    model.compile(keras.optimizers.Adam(1e-5), loss=keras.losses.Huber(delta=1.0), metrics=["mae"])
    h2 = model.fit(x_tr, y_tr, epochs=args.finetune_epochs, callbacks=callbacks(8), **fit_kw).history
    train_secs = time.time() - t0

    max_days = float(max(float(r["days_remaining"]) for r in rows))
    p_te = np.clip(model.predict(x_te, verbose=0).ravel(), 0, max_days)
    test = regression_metrics(y_te, p_te)
    baseline = regression_metrics(y_te, np.full_like(y_te, y_tr.mean()))
    val = regression_metrics(y_va, np.clip(model.predict(x_va, verbose=0).ravel(), 0, max_days))

    model.save(config.MODEL_PATH)
    meta = {"img_size": config.IMG_SIZE, "max_days": max_days, "backend_trained_on": keras.backend.backend()}
    config.MODEL_META.write_text(json.dumps(meta, indent=2))

    report = {
        "samples": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
        "test": test, "val": val, "baseline_predict_train_mean": baseline,
        "epochs": {"head": len(h1["loss"]), "finetune": len(h2["loss"])},
        "train_seconds": round(train_secs, 1), "args": vars(args), **meta,
        "test_predictions": [{"file": r["filename"], "actual": round(float(a), 3), "predicted": round(float(b), 3)}
                             for r, a, b in zip(te_rows, y_te, p_te)],
    }
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    history = {k: h1[k] + h2[k] for k in ("mae", "val_mae")}
    plot(history, y_te, p_te, len(h1["loss"]))

    print(f"\nTest MAE {test['mae_days']:.2f} days | RMSE {test['rmse_days']:.2f} | R² {test['r2']:.3f} | "
          f"within ±1 day {test['within_1_day']:.0%}   (baseline MAE {baseline['mae_days']:.2f})")
    print(f"Saved model -> {config.MODEL_PATH}")


if __name__ == "__main__":
    main()

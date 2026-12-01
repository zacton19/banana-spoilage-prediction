# Banana Spoilage Prediction

Predict **how many days are left before a banana spoils** from a single photo.
A MobileNetV2 CNN pretrained on ImageNet is fine-tuned with transfer learning (TensorFlow / Keras)
and served from a small web app that returns predictions in real time.

![test predictions](reports/test_predictions.png)

## Dataset

A custom dataset of **350 photos** of bananas, shot daily from multiple angles on an iPhone (HEIC),
over 8 evening sessions from Nov 9 to Nov 16, 2026.

- **Labels come from the photos themselves.** Each photo's EXIF capture time is compared to the
  spoilage time: `days_remaining = (spoil_time - captured_at) / 1 day`, floored at 0.
  By default, `spoil_time` is the last photo session (when the bananas were fully spotted).
  Override it with `--spoil-date`.
- **Leak-free splits.** Train/val/test (70/15/15) are split by photo group and stratified by session,
  so every ripeness stage appears in every split. A file and its `IMG_xxxx - Copy` twin always land in
  the same split, so the test set never contains a training image.
- `data/labels.csv` records the label, session and split for every image.

## Model

| Component | Choice |
|---|---|
| Backbone | MobileNetV2, ImageNet weights, 224×224 input |
| Head | GlobalAvgPool → Dropout(0.3) → Dense(64, ReLU) → Dense(1) |
| Loss | Huber (robust to label noise at session boundaries) |
| Phase 1 | Backbone frozen, head trained at lr 1e-3 |
| Phase 2 | Top 40 backbone layers unfrozen (BatchNorm frozen), lr 1e-5 |
| Augmentation | Random flips, any-angle rotation, zoom, translation, brightness ±25%, contrast ±25% |

Augmentation runs only during training. It makes the model robust to **orientation** (bananas photographed
at any angle) and **lighting** (brightness and contrast). Hue and saturation are deliberately left alone,
because peel color is the signal the model reads.

Results on the held-out test set are written to `reports/metrics.json`
(MAE, RMSE, R², share of predictions within ±1 day, and a predict-the-mean baseline for comparison).

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# put the raw photos in ./bananas/ then:
python prepare_data.py            # HEIC -> 224px JPEGs + data/labels.csv
python train.py                   # trains, evaluates, saves models/ and reports/
python -m pytest                  # unit tests for labeling and splitting
```

Every stage is seeded (`SEED = 42` in `banana/config.py`), so reruns produce the same splits and comparable
models.

## Use it

The trained model is included at `models/banana_mobilenetv2.keras` (23 MB), so you can make predictions
right after cloning and installing requirements. No training or dataset is needed.

```bash
python predict.py some_banana.jpg          # CLI
python -m app.app                           # web app on http://127.0.0.1:5000
```

The web app accepts JPG, PNG, WEBP and HEIC uploads up to 25 MB. It also exposes a JSON API:

```bash
curl -F image=@banana.jpg http://127.0.0.1:5000/api/predict
# {"days_remaining": 3.4, "verdict": "Ripe. Good to eat over the next few days.", "inference_ms": 41.2}
```

## Project layout

```
banana/            shared library
  config.py        paths and constants
  imaging.py       HEIC/JPEG loading, EXIF time, crop + resize (same for training and serving)
  labels.py        label computation, session clustering, grouped split
  model.py         MobileNetV2 regressor + augmentation
  predictor.py     loads the model once, runs inference
prepare_data.py    step 1: build the dataset
train.py           step 2: train + evaluate
predict.py         CLI inference
app/               Flask web app
tests/             unit tests
```

## Limitations

- Bananas from one batch, one background, one kitchen: expect worse accuracy on very different photos.
- "Spoiled" is defined as the final photo session. Labels measure time relative to that point,
  not a lab measurement.
- Photos should show one banana, roughly centered, because the image is center-cropped to a square.

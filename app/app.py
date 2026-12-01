"""Web app: upload a banana photo, get a real-time spoilage prediction.

Run from the project root:
    python -m app.app            # http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banana.predictor import Predictor  # noqa: E402

ALLOWED = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # phone photos can be large
predictor = Predictor()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def api_predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(error="No image uploaded (form field 'image')."), 400
    if Path(f.filename).suffix.lower() not in ALLOWED:
        return jsonify(error=f"Unsupported file type. Use one of: {', '.join(sorted(ALLOWED))}"), 415
    try:
        result = predictor.predict(io.BytesIO(f.read()))
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify(error="Could not read that image."), 422
    return jsonify(result.to_dict())


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image too large (max 25 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

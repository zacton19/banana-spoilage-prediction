"""Central configuration so every stage of the pipeline agrees on paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "bananas"                 # original HEIC photos from the phone
PROCESSED_DIR = ROOT / "data" / "processed"  # square, resized JPEGs used for training
LABELS_CSV = ROOT / "data" / "labels.csv"    # one row per image: label + split
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "banana_mobilenetv2.keras"
MODEL_META = MODEL_DIR / "model_meta.json"
REPORTS_DIR = ROOT / "reports"

IMG_SIZE = 224          # MobileNetV2's native input resolution
SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

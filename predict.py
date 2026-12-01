"""Predict days until spoilage for one or more banana photos.

Usage:
    python predict.py path/to/banana.jpg [more.heic ...]
"""
from __future__ import annotations

import argparse

from banana.predictor import Predictor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()

    predictor = Predictor()
    for path in args.images:
        p = predictor.predict(path)
        print(f"{path}: {p.days_remaining:.1f} days remaining. {p.verdict}")


if __name__ == "__main__":
    main()

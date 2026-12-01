"""Step 1: build the labeled dataset from raw phone photos.

Reads every image in bananas/, derives its label from the EXIF capture time, converts it
to a square IMG_SIZE JPEG in data/processed/, and writes data/labels.csv with the split.

Every file is kept as its own sample, including "IMG_xxxx - Copy" files.

Usage:
    python prepare_data.py                      # spoil time = last photo taken
    python prepare_data.py --spoil-date "2026-11-18 22:00"
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from banana import config
from banana.imaging import capture_time, open_image, to_model_input
from banana.labels import days_remaining, group_id, grouped_split, sessions

IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}


def out_name(src: Path) -> str:
    return src.stem.replace(" ", "_") + ".jpg"


def convert(src: Path) -> str:
    dst = config.PROCESSED_DIR / out_name(src)
    if not dst.exists():
        to_model_input(open_image(src)).save(dst, quality=95)
    return dst.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--spoil-date", help='"YYYY-MM-DD HH:MM"; default: time of the last photo')
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    files = sorted(p for p in args.raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"No images found in {args.raw_dir}")
    print(f"Found {len(files)} images in {args.raw_dir}")

    times = {f.name: capture_time(f) for f in files}
    spoil = (
        datetime.strptime(args.spoil_date, "%Y-%m-%d %H:%M") if args.spoil_date else max(times.values())
    )
    first = min(times.values())
    print(f"Photos span {first} -> {max(times.values())}; spoil time = {spoil}")

    sess = sessions(times)
    group_session = {group_id(n): s for n, s in sess.items()}
    split = grouped_split(group_session, config.VAL_FRACTION, config.TEST_FRACTION, config.SEED)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        names = list(pool.map(convert, files, chunksize=4))

    config.LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(config.LABELS_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "source_file", "group", "captured_at", "session",
                    "days_elapsed", "days_remaining", "split"])
        for src, name in zip(files, names):
            t = times[src.name]
            w.writerow([name, src.name, group_id(src.name), t.isoformat(sep=" "), sess[src.name],
                        f"{(t - first).total_seconds() / 86400:.3f}",
                        f"{days_remaining(t, spoil):.3f}", split[group_id(src.name)]])

    counts = {s: sum(1 for g in [split[group_id(f.name)] for f in files] if g == s)
              for s in ("train", "val", "test")}
    print(f"Wrote {config.LABELS_CSV}  ({len(files)} samples, {len(set(group_session))} groups, "
          f"{max(sess.values()) + 1} sessions)  split sizes: {counts}")


if __name__ == "__main__":
    main()

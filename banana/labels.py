"""Labeling and train/val/test splitting.

Label = days remaining until the banana is considered spoiled, computed from each photo's
EXIF capture time:  (spoil_time - captured_at) in fractional days, floored at 0.

Splits are made by *group* (the original IMG_xxxx number). A file and its
"IMG_xxxx - Copy" twin share a group, so they always land in the same split; otherwise
the test set would contain exact duplicates of training images and overstate accuracy.
Groups are assigned per photo session so every ripeness stage appears in every split.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from datetime import datetime

_GROUP_RE = re.compile(r"(IMG_\d+)", re.IGNORECASE)


def group_id(filename: str) -> str:
    m = _GROUP_RE.search(filename)
    return m.group(1).upper() if m else filename.rsplit(".", 1)[0]


def days_remaining(captured_at: datetime, spoil_time: datetime) -> float:
    return max(0.0, (spoil_time - captured_at).total_seconds() / 86400.0)


def sessions(times: dict[str, datetime], gap_hours: float = 6.0) -> dict[str, int]:
    """Cluster capture times into photo sessions separated by gaps > gap_hours."""
    order = sorted(times, key=times.get)
    out, sess, prev = {}, 0, None
    for name in order:
        t = times[name]
        if prev is not None and (t - prev).total_seconds() > gap_hours * 3600:
            sess += 1
        out[name], prev = sess, t
    return out


def grouped_split(
    group_session: dict[str, int], val_frac: float, test_frac: float, seed: int
) -> dict[str, str]:
    """Assign each group to train/val/test, stratified by session."""
    rng = random.Random(seed)
    by_session: dict[int, list[str]] = defaultdict(list)
    for g, s in group_session.items():
        by_session[s].append(g)
    split = {}
    for s in sorted(by_session):
        groups = sorted(by_session[s])
        rng.shuffle(groups)
        n = len(groups)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        if n < 3:  # too few to split a tiny session; keep it for training
            n_test = n_val = 0
        for i, g in enumerate(groups):
            split[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split

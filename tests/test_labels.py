from datetime import datetime, timedelta

from banana.labels import days_remaining, group_id, grouped_split, sessions


def test_group_id_pairs_copies_with_originals():
    assert group_id("IMG_8283.HEIC") == group_id("IMG_8283 - Copy.HEIC") == "IMG_8283"


def test_days_remaining():
    spoil = datetime(2026, 11, 17)
    assert days_remaining(spoil - timedelta(days=3, hours=12), spoil) == 3.5
    assert days_remaining(spoil + timedelta(days=1), spoil) == 0.0


def test_sessions_split_on_gaps():
    t = datetime(2026, 11, 9, 20)
    times = {"a": t, "b": t + timedelta(minutes=2), "c": t + timedelta(days=1)}
    assert sessions(times) == {"a": 0, "b": 0, "c": 1}


def test_grouped_split_is_deterministic_and_covers_all_splits():
    groups = {f"IMG_{i}": i % 3 for i in range(60)}
    a = grouped_split(groups, 0.15, 0.15, seed=1)
    assert a == grouped_split(groups, 0.15, 0.15, seed=1)
    assert set(a.values()) == {"train", "val", "test"}
    for s in range(3):  # every session contributes to the test split
        assert any(a[g] == "test" for g, sess in groups.items() if sess == s)

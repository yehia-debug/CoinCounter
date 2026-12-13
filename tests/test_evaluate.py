"""Ground-truth loader for the labelled Roboflow photos."""

import pytest

from src import evaluate


def test_truth_counts_match_coco():
    if not (evaluate.DATA / "valid" / "_annotations.coco.json").exists():
        pytest.skip("labelled photos not in data/raw")
    rows = list(evaluate.load_truth())
    assert len(rows) == 13  # 9 valid + 4 test
    assert sum(sum(c.values()) for _, c in rows) == 84  # 59 valid + 25 test boxes
    assert all(path.exists() for path, _ in rows)

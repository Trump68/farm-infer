from __future__ import annotations

import numpy as np
import pytest

from stylograph.aggregation.bbox import BBox, StyleCode, aggregate_bbox


def test_style_code_flags():
    style = StyleCode.from_channels(1.0, 0.9, 0.1, 0.0, 0.5)
    assert style.code == "T12-B"


def test_aggregate_empty_region():
    mask = np.zeros((5, 10, 10), dtype=np.float32)
    style = aggregate_bbox(mask, BBox(0, 0, 4, 4), stride=4)
    assert style.code.startswith("T")
    assert style.bold == 0.0


def test_aggregate_active_pixels():
    mask = np.zeros((5, 8, 8), dtype=np.float32)
    mask[0, :, :] = 1.0
    mask[1, :, :] = 0.9
    mask[4, :, :] = 0.5
    style = aggregate_bbox(mask, BBox(0, 0, 32, 32), stride=4)
    assert style.code == "T12-B"
    assert style.bold == pytest.approx(1.0)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CHANNEL_F = 0
CHANNEL_B = 1
CHANNEL_I = 2
CHANNEL_U = 3
CHANNEL_SIZE = 4

FONT_ACTIVE_THRESHOLD = 0.05
BIU_THRESHOLDS: tuple[float, float, float] = (0.4, 0.4, 0.4)


@dataclass
class BBox:
    """Axis-aligned box in original page coordinates (pixels)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def clip(self, width: int, height: int) -> BBox:
        return BBox(
            x0=max(0.0, min(self.x0, width)),
            y0=max(0.0, min(self.y0, height)),
            x1=max(0.0, min(self.x1, width)),
            y1=max(0.0, min(self.y1, height)),
        )


@dataclass
class StyleCode:
    """Aggregated typography style for a text fragment."""

    font_present: float
    bold: float
    italic: float
    underline: float
    size_norm: float
    code: str

    @staticmethod
    def from_channels(
        f: float,
        b: float,
        i: float,
        u: float,
        size_norm: float,
        size_mapping: dict[float, int] | None = None,
        thresholds: tuple[float, float, float] = BIU_THRESHOLDS,
    ) -> StyleCode:
        mapping = size_mapping or {0.3: 10, 0.4: 11, 0.5: 12, 0.6: 13, 0.7: 14}
        pt = size_norm_to_pt_rounded(size_norm, mapping)
        tb, ti, tu = thresholds
        flags = []
        if b >= tb:
            flags.append("B")
        if i >= ti:
            flags.append("I")
        if u >= tu:
            flags.append("U")
        suffix = "-" + "".join(flags) if flags else ""
        return StyleCode(
            font_present=f,
            bold=b,
            italic=i,
            underline=u,
            size_norm=size_norm,
            code=f"T{pt}{suffix}",
        )


def size_norm_to_pt(size_norm: float, mapping: dict[float, int]) -> float:
    """Linearly interpolate normalized Size channel to point size."""
    points = sorted(mapping.items())
    if not points:
        return 12.0
    if size_norm <= points[0][0]:
        return float(points[0][1])
    if size_norm >= points[-1][0]:
        return float(points[-1][1])
    for (n0, p0), (n1, p1) in zip(points, points[1:]):
        if n0 <= size_norm <= n1:
            if n1 == n0:
                return float(p0)
            t = (size_norm - n0) / (n1 - n0)
            return p0 + t * (p1 - p0)
    return float(points[0][1])


def size_norm_to_pt_rounded(size_norm: float, mapping: dict[float, int]) -> int:
    """Point size for style codes (T13), rounded to the nearest integer."""
    return int(round(size_norm_to_pt(size_norm, mapping)))


def _mask_to_numpy(mask: np.ndarray) -> np.ndarray:
    if hasattr(mask, "detach"):
        return mask.detach().cpu().numpy()
    return np.asarray(mask)


def aggregate_bbox(
    mask: np.ndarray,
    bbox: BBox,
    stride: int,
    *,
    size_mapping: dict[float, int] | None = None,
    font_threshold: float = FONT_ACTIVE_THRESHOLD,
    biu_thresholds: tuple[float, float, float] = BIU_THRESHOLDS,
) -> StyleCode:
    """
    Aggregate mask channels inside a bbox (page coordinates).

    F and Size are soft averages over pixels where F > font_threshold.
    B/I/U are thresholded per active pixel, then averaged (fraction of positives).
    Style flags use the same thresholds on that fraction.
    """
    mask = _mask_to_numpy(mask)

    if mask.ndim == 3 and mask.shape[0] <= 8:
        pass
    elif mask.ndim == 3:
        mask = np.transpose(mask, (2, 0, 1))
    else:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

    _, h_prime, w_prime = mask.shape
    page_h = h_prime * stride
    page_w = w_prime * stride

    box = bbox.clip(page_w, page_h)
    if box.x1 <= box.x0 or box.y1 <= box.y0:
        return StyleCode.from_channels(0, 0, 0, 0, 0.5, size_mapping, biu_thresholds)

    x0 = int(np.floor(box.x0 / stride))
    y0 = int(np.floor(box.y0 / stride))
    x1 = int(np.ceil(box.x1 / stride))
    y1 = int(np.ceil(box.y1 / stride))

    x0 = max(0, min(x0, w_prime))
    x1 = max(0, min(x1, w_prime))
    y0 = max(0, min(y0, h_prime))
    y1 = max(0, min(y1, h_prime))

    region = mask[:, y0:y1, x0:x1]
    if region.size == 0:
        return StyleCode.from_channels(0, 0, 0, 0, 0.5, size_mapping, biu_thresholds)

    f_region = region[CHANNEL_F]
    active = f_region > font_threshold
    if not np.any(active):
        return StyleCode.from_channels(
            float(f_region.mean()), 0, 0, 0, 0.5, size_mapping, biu_thresholds
        )

    tb, ti, tu = biu_thresholds
    f = float(f_region[active].mean())
    b = float((region[CHANNEL_B][active] >= tb).mean())
    i = float((region[CHANNEL_I][active] >= ti).mean())
    u = float((region[CHANNEL_U][active] >= tu).mean())
    size_norm = float(region[CHANNEL_SIZE][active].mean())

    return StyleCode.from_channels(f, b, i, u, size_norm, size_mapping, biu_thresholds)

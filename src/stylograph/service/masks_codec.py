from __future__ import annotations

import base64

import cv2
import numpy as np

from stylograph.inference.predict import pred_to_mask_arrays


def encode_masks_b64(pred: np.ndarray) -> tuple[str, str, int, int]:
    """Encode model output (5, H, W) to base64 PNG strings for biu and fsize masks."""
    mask_biu, mask_fsize = pred_to_mask_arrays(pred)
    h, w = mask_biu.shape[:2]

    biu = np.clip(mask_biu * 255.0, 0, 255).astype(np.uint8)
    ok, biu_buf = cv2.imencode(".png", biu)
    if not ok:
        raise RuntimeError("Failed to encode biu mask")

    fsize = np.clip(mask_fsize * 255.0, 0, 255).astype(np.uint8)
    fsize_bgr = np.zeros((*fsize.shape[:2], 3), dtype=np.uint8)
    fsize_bgr[:, :, 0] = fsize[:, :, 0]
    fsize_bgr[:, :, 1] = fsize[:, :, 1]
    ok, fsize_buf = cv2.imencode(".png", fsize_bgr)
    if not ok:
        raise RuntimeError("Failed to encode fsize mask")

    return (
        base64.b64encode(biu_buf.tobytes()).decode("ascii"),
        base64.b64encode(fsize_buf.tobytes()).decode("ascii"),
        w,
        h,
    )


def decode_masks_b64(mask_biu_b64: str, mask_fsize_b64: str) -> tuple[bytes, bytes]:
    return base64.b64decode(mask_biu_b64), base64.b64decode(mask_fsize_b64)

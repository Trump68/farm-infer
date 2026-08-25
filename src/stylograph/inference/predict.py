from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from stylograph.aggregation.bbox import BBox, aggregate_bbox
from stylograph.config import load_config
from stylograph.models.unet import UNet, build_model


def pred_to_mask_arrays(pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert model output (5, H, W) to mask_biu (H, W, 3) and mask_fsize (H, W, 2)."""
    f = np.clip(pred[0], 0.0, 1.0)
    biu = np.stack(
        [np.clip(pred[1], 0.0, 1.0), np.clip(pred[2], 0.0, 1.0), np.clip(pred[3], 0.0, 1.0)],
        axis=-1,
    )
    fsize = np.stack([f, np.clip(pred[4], 0.0, 1.0)], axis=-1)
    return biu, fsize


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
) -> tuple[UNet, dict]:
    from stylograph.hub import ensure_checkpoint

    checkpoint_path = ensure_checkpoint(
        checkpoint_path,
        hf_repo=hf_repo,
        hf_filename=hf_filename,
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        cfg = load_config(Path(checkpoint_path).parent.parent / "configs" / "default.yaml")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def _page_rgb_to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb.shape}")
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return tensor.to(device)


@torch.no_grad()
def predict_page_array(model: UNet, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """Run full-page inference on an RGB uint8/float array."""
    tensor = _page_rgb_to_tensor(rgb, device)
    pred = model(tensor)[0].cpu().numpy()
    return pred


@torch.no_grad()
def predict_page(
    model: UNet,
    image_path: str | Path,
    device: torch.device,
) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return predict_page_array(model, rgb, device)


def predict_and_aggregate(
    checkpoint_path: str | Path,
    image_path: str | Path,
    bboxes: list[BBox],
    *,
    device: str = "cuda",
    hf_repo: str | None = None,
    hf_filename: str | None = None,
) -> list[dict]:
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model, cfg = load_model_from_checkpoint(
        checkpoint_path,
        dev,
        hf_repo=hf_repo,
        hf_filename=hf_filename,
    )
    mask = predict_page(model, image_path, dev)
    stride = model.output_stride
    size_mapping = {float(k): int(v) for k, v in cfg.get("size_mapping", {}).items()}

    results = []
    for bbox in bboxes:
        style = aggregate_bbox(mask, bbox, stride, size_mapping=size_mapping)
        results.append(
            {
                "bbox": bbox,
                "style_code": style.code,
                "channels": {
                    "F": style.font_present,
                    "B": style.bold,
                    "I": style.italic,
                    "U": style.underline,
                    "Size": style.size_norm,
                },
            }
        )
    return results

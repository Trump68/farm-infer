from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from stylograph.aggregation.bbox import BBox, StyleCode, aggregate_bbox
from stylograph.inference.predict import load_model_from_checkpoint, predict_page_array
from stylograph.models.unet import UNet


@dataclass(frozen=True)
class EngineConfig:
    checkpoint: Path
    device: str
    size_mapping: dict[float, int]
    hf_repo: str | None = None
    hf_filename: str | None = None


@dataclass(frozen=True)
class BBoxInferenceResult:
    bbox: BBox
    style: StyleCode


class StylographEngine:
    """Loads the Stylograph U-Net once and runs page-level inference."""

    def __init__(self, config: EngineConfig) -> None:
        self._config = config
        self._device = self._resolve_device(config.device)
        self._model: UNet | None = None
        self._model_cfg: dict | None = None
        self._stride: int | None = None
        self._size_mapping = dict(config.size_mapping)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def load(self) -> None:
        if self._model is not None:
            return
        model, cfg = load_model_from_checkpoint(
            self._config.checkpoint,
            self._device,
            hf_repo=self._config.hf_repo,
            hf_filename=self._config.hf_filename,
        )
        mapping_raw = cfg.get("size_mapping")
        if mapping_raw:
            self._size_mapping = {float(k): int(v) for k, v in mapping_raw.items()}
        self._model = model
        self._model_cfg = cfg
        self._stride = model.output_stride

    def predict_page(self, rgb: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model is not loaded")
        return predict_page_array(self._model, rgb, self._device)

    @property
    def stride(self) -> int:
        if self._stride is None:
            raise RuntimeError("Model is not loaded")
        return self._stride

    def aggregate_bboxes(self, mask: np.ndarray, bboxes: list[BBox]) -> list[BBoxInferenceResult]:
        if self._stride is None:
            raise RuntimeError("Model is not loaded")
        results: list[BBoxInferenceResult] = []
        for bbox in bboxes:
            style = aggregate_bbox(mask, bbox, self._stride, size_mapping=self._size_mapping)
            results.append(BBoxInferenceResult(bbox=bbox, style=style))
        return results

    def infer_bboxes(self, rgb: np.ndarray, bboxes: list[BBox]) -> list[BBoxInferenceResult]:
        mask = self.predict_page(rgb)
        return self.aggregate_bboxes(mask, bboxes)

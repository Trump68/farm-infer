from __future__ import annotations

from pydantic import BaseModel, Field


class BBoxIn(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class StyleChannelsOut(BaseModel):
    Size: float = Field(description="Normalized size channel (0…1)")
    B: float = Field(description="Bold channel mean")
    I: float = Field(description="Italic channel mean")
    U: float = Field(description="Underline channel mean")


class BBoxStyleOut(BaseModel):
    bbox: BBoxIn
    style_code: str
    channels: StyleChannelsOut


class InferResponse(BaseModel):
    request_id: str
    queue_wait_ms: float
    inference_ms: float
    total_ms: float
    results: list[BBoxStyleOut]
    mask_width: int | None = None
    mask_height: int | None = None
    stride: int | None = None
    mask_biu_base64: str | None = None
    mask_fsize_base64: str | None = None


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    queue_depth: int


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    queue_running: bool

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from stylograph.aggregation.bbox import BBox
from stylograph.config import load_config
from stylograph.service import metrics
from stylograph.service.engine import EngineConfig, StylographEngine
from stylograph.service.queue import InferenceQueue, QueueFullError
from stylograph.service.schemas import (
    BBoxIn,
    BBoxStyleOut,
    HealthResponse,
    InferResponse,
    ReadyResponse,
    StyleChannelsOut,
)

logger = logging.getLogger("stylograph.service")


def _configure_request_logging() -> None:
    """Ensure infer-request logs are visible under uvicorn's default config."""
    if logger.handlers:
        logger.setLevel(logging.INFO)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [stylograph] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client is not None:
        return request.client.host
    return "unknown"


def _image_resolution(rgb: np.ndarray) -> str:
    height, width = rgb.shape[:2]
    return f"{width}x{height}"


def _response_for_log(response: InferResponse) -> dict[str, Any]:
    data = response.model_dump()
    for key in ("mask_biu_base64", "mask_fsize_base64"):
        value = data.get(key)
        if isinstance(value, str):
            data[key] = f"<{len(value)} chars>"
    return data


def _log_infer_request(
    request: Request,
    *,
    body: dict[str, Any],
    image_size: str,
    response: InferResponse | None = None,
) -> None:
    parts = [
        f"ip={_client_ip(request)}",
        f"image={image_size}",
        f"body={json.dumps(body, ensure_ascii=False, default=str)}",
    ]
    if response is not None:
        parts.append(f"response={json.dumps(_response_for_log(response), ensure_ascii=False, default=str)}")
    logger.info("infer request %s", " ".join(parts))


def _parse_service_config(cfg: dict[str, Any]) -> tuple[dict[str, Any], EngineConfig, int]:
    service_cfg = cfg.get("service", {})
    model_cfg = cfg.get("model", {})
    queue_cfg = cfg.get("queue", {})

    inference_cfg = cfg.get("inference", {})
    checkpoint = Path(
        model_cfg.get("checkpoint", inference_cfg.get("checkpoint", "checkpoints/best.pt"))
    )
    device = str(model_cfg.get("device", inference_cfg.get("device", "cuda")))
    hf_repo = model_cfg.get("hf_repo", inference_cfg.get("hf_repo"))
    hf_filename = model_cfg.get("hf_filename", inference_cfg.get("hf_filename"))
    size_mapping_raw = cfg.get("size_mapping", {})
    size_mapping = {float(k): int(v) for k, v in size_mapping_raw.items()} if size_mapping_raw else {
        0.3: 10,
        0.4: 11,
        0.5: 12,
        0.6: 13,
        0.7: 14,
    }

    engine_config = EngineConfig(
        checkpoint=checkpoint,
        device=device,
        size_mapping=size_mapping,
        hf_repo=str(hf_repo).strip() if hf_repo else None,
        hf_filename=str(hf_filename).strip() if hf_filename else None,
    )
    max_queue = int(queue_cfg.get("max_size", 100))
    return service_cfg, engine_config, max_queue


def _decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image (expected PNG/JPEG/WebP)")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _parse_bboxes(raw: str) -> list[BBox]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid bboxes JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("bboxes must be a JSON array")
    return [BBox(**item) for item in payload]


def _to_response(result, *, include_masks: bool) -> InferResponse:
    return InferResponse(
        request_id=result.request_id,
        queue_wait_ms=round(result.queue_wait_ms, 2),
        inference_ms=round(result.inference_ms, 2),
        total_ms=round(result.total_ms, 2),
        results=[
            BBoxStyleOut(
                bbox=BBoxIn(
                    x0=item.bbox.x0,
                    y0=item.bbox.y0,
                    x1=item.bbox.x1,
                    y1=item.bbox.y1,
                ),
                style_code=item.style.code,
                channels=StyleChannelsOut(
                    Size=item.style.size_norm,
                    B=item.style.bold,
                    I=item.style.italic,
                    U=item.style.underline,
                ),
            )
            for item in result.results
        ],
        mask_width=result.mask_width if include_masks else None,
        mask_height=result.mask_height if include_masks else None,
        stride=result.stride if include_masks else None,
        mask_biu_base64=result.mask_biu_base64 if include_masks else None,
        mask_fsize_base64=result.mask_fsize_base64 if include_masks else None,
    )


def create_app(config_path: str | Path | None = None) -> FastAPI:
    if config_path is None:
        config_path = os.environ.get("STYLOGRAPH_CONFIG", "configs/stylograph_service.yaml")

    _configure_request_logging()
    cfg = load_config(config_path)
    service_cfg, engine_config, max_queue = _parse_service_config(cfg)

    engine = StylographEngine(engine_config)
    queue = InferenceQueue(engine, max_size=max_queue)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.load()
        await queue.start()
        yield
        await queue.stop()

    app = FastAPI(
        title="Stylograph Inference Service",
        version="0.1.0",
        description="HTTP API for Stylograph typography style inference with FIFO queue",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model="stylograph",
            device=str(engine.device),
            queue_depth=queue.depth,
        )

    @app.get("/ready", response_model=ReadyResponse)
    async def ready() -> ReadyResponse:
        return ReadyResponse(
            ready=engine.is_loaded and queue.is_running,
            model_loaded=engine.is_loaded,
            queue_running=queue.is_running,
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=metrics.metrics_payload(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/v1/infer", response_model=InferResponse)
    async def infer(
        request: Request,
        image: UploadFile = File(..., description="Page image (PNG/JPEG)"),
        bboxes: str = Form(
            "[]",
            description='JSON array of bboxes, e.g. [{"x0":10,"y0":20,"x1":200,"y1":50}]',
        ),
        include_masks: bool = Form(False, description="Return prediction masks as base64 PNG"),
    ) -> InferResponse:
        raw = await image.read()
        try:
            body = {
                "bboxes": json.loads(bboxes) if bboxes else [],
                "include_masks": include_masks,
                "filename": image.filename,
                "content_type": image.content_type,
            }
        except json.JSONDecodeError:
            body = {
                "bboxes": bboxes,
                "include_masks": include_masks,
                "filename": image.filename,
                "content_type": image.content_type,
            }

        try:
            rgb = _decode_image_bytes(raw)
            bbox_list = _parse_bboxes(bboxes)
        except ValueError as exc:
            _log_infer_request(request, body=body, image_size="?")
            metrics.REQUESTS_TOTAL.labels(status="bad_request").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = await queue.submit(rgb, bbox_list, include_masks=include_masks)
        except QueueFullError as exc:
            _log_infer_request(request, body=body, image_size=_image_resolution(rgb))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            _log_infer_request(request, body=body, image_size=_image_resolution(rgb))
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        response = _to_response(result, include_masks=include_masks)
        _log_infer_request(
            request,
            body=body,
            image_size=_image_resolution(rgb),
            response=response,
        )
        return response

    @app.post("/v1/predict", response_model=InferResponse)
    async def predict(
        request: Request,
        image: UploadFile = File(..., description="Page image (PNG/JPEG)"),
        bboxes: str = Form("[]", description="Optional bboxes for style aggregation"),
        include_masks: bool = Form(True, description="Return prediction masks as base64 PNG"),
    ) -> InferResponse:
        """Full-page prediction for UI: masks on by default, bboxes optional."""
        return await infer(
            request=request,
            image=image,
            bboxes=bboxes,
            include_masks=include_masks,
        )

    @app.post("/v1/infer/json", response_model=InferResponse)
    async def infer_json(request: Request, payload: dict[str, Any]) -> InferResponse:
        """Alternative JSON endpoint with base64-encoded image."""
        import base64

        if "image_base64" not in payload:
            metrics.REQUESTS_TOTAL.labels(status="bad_request").inc()
            raise HTTPException(status_code=400, detail="image_base64 is required")

        include_masks = bool(payload.get("include_masks", False))
        body = {k: v for k, v in payload.items() if k != "image_base64"}

        try:
            raw = base64.b64decode(payload["image_base64"])
            rgb = _decode_image_bytes(raw)
            bbox_list = _parse_bboxes(json.dumps(payload.get("bboxes", [])))
        except (ValueError, TypeError) as exc:
            _log_infer_request(request, body=body, image_size="?")
            metrics.REQUESTS_TOTAL.labels(status="bad_request").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = await queue.submit(rgb, bbox_list, include_masks=include_masks)
        except QueueFullError as exc:
            _log_infer_request(request, body=body, image_size=_image_resolution(rgb))
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            _log_infer_request(request, body=body, image_size=_image_resolution(rgb))
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        response = _to_response(result, include_masks=include_masks)
        _log_infer_request(
            request,
            body=body,
            image_size=_image_resolution(rgb),
            response=response,
        )
        return response

    app.state.service_cfg = service_cfg
    app.state.engine_config = engine_config
    return app

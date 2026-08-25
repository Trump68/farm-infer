from __future__ import annotations

import asyncio
import io
import json
import time
from dataclasses import dataclass

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stylograph.aggregation.bbox import BBox, StyleCode
from stylograph.service.app import create_app
from stylograph.service.engine import BBoxInferenceResult
from stylograph.service.queue import InferenceQueue, QueueFullError


@dataclass(frozen=True)
class _FakeEngineConfig:
    checkpoint: object
    device: str = "cpu"
    size_mapping: dict[float, int] | None = None


class FakeStylographEngine:
    def __init__(self, config: _FakeEngineConfig, *, delay_s: float = 0.05) -> None:
        self._delay_s = delay_s
        self._device_name = config.device
        self._loaded = False
        self._calls = 0

    @property
    def device(self):
        class _Dev:
            def __str__(self) -> str:
                return "cpu"

        return _Dev()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def stride(self) -> int:
        return 4

    def load(self) -> None:
        self._loaded = True

    def predict_page(self, rgb: np.ndarray) -> np.ndarray:
        self._calls += 1
        time.sleep(self._delay_s)
        return np.zeros((5, 8, 8), dtype=np.float32)

    def aggregate_bboxes(self, mask: np.ndarray, bboxes: list[BBox]) -> list[BBoxInferenceResult]:
        results: list[BBoxInferenceResult] = []
        for bbox in bboxes:
            style = StyleCode.from_channels(1.0, 0.8, 0.1, 0.2, 0.5)
            results.append(BBoxInferenceResult(bbox=bbox, style=style))
        return results

    def infer_bboxes(self, rgb: np.ndarray, bboxes: list[BBox]) -> list[BBoxInferenceResult]:
        mask = self.predict_page(rgb)
        return self.aggregate_bboxes(mask, bboxes)


def _png_bytes(rgb: np.ndarray | None = None) -> bytes:
    if rgb is None:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake_service_client(monkeypatch, tmp_path):
    cfg_path = tmp_path / "service.yaml"
    cfg_path.write_text(
        """
service:
  host: 127.0.0.1
  port: 8090
model:
  checkpoint: checkpoints/best.pt
  device: cpu
queue:
  max_size: 10
size_mapping:
  0.3: 10
  0.4: 11
  0.5: 12
  0.6: 13
  0.7: 14
""".strip(),
        encoding="utf-8",
    )

    fake_engine = FakeStylographEngine(_FakeEngineConfig(checkpoint=tmp_path / "model.pt"), delay_s=0.08)

    monkeypatch.setattr(
        "stylograph.service.app.StylographEngine",
        lambda config: fake_engine,
    )
    monkeypatch.setattr(
        "stylograph.service.app.EngineConfig",
        lambda **kwargs: _FakeEngineConfig(checkpoint=kwargs.get("checkpoint")),
    )

    with TestClient(create_app(cfg_path)) as client:
        yield client, fake_engine


def test_health_and_ready(fake_service_client):
    client, engine = fake_service_client
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model"] == "stylograph"

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True
    assert engine.is_loaded is True


def test_infer_multipart(fake_service_client):
    client, engine = fake_service_client
    bboxes = json.dumps([{"x0": 0, "y0": 0, "x1": 32, "y1": 32}])
    response = client.post(
        "/v1/infer",
        files={"image": ("page.png", _png_bytes(), "image/png")},
        data={"bboxes": bboxes},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["results"]) == 1
    channels = payload["results"][0]["channels"]
    assert channels["B"] == pytest.approx(0.8)
    assert channels["I"] == pytest.approx(0.1)
    assert channels["U"] == pytest.approx(0.2)
    assert channels["Size"] == pytest.approx(0.5)
    assert payload["results"][0]["style_code"] == "T12-BU"
    assert engine._calls == 1


def test_infer_json_endpoint(fake_service_client):
    import base64

    client, _ = fake_service_client
    payload = {
        "image_base64": base64.b64encode(_png_bytes()).decode("ascii"),
        "bboxes": [{"x0": 1, "y0": 2, "x1": 10, "y1": 20}],
    }
    response = client.post("/v1/infer/json", json=payload)
    assert response.status_code == 200
    assert response.json()["results"][0]["bbox"]["x0"] == 1


def test_infer_with_masks(fake_service_client, monkeypatch):
    client, engine = fake_service_client

    def _fake_encode(pred):
        return "Yml1", "ZnNpemU=", 8, 8

    monkeypatch.setattr("stylograph.service.queue.encode_masks_b64", lambda mask: _fake_encode(mask))

    bboxes = json.dumps([{"x0": 0, "y0": 0, "x1": 32, "y1": 32}])
    response = client.post(
        "/v1/predict",
        files={"image": ("page.png", _png_bytes(), "image/png")},
        data={"bboxes": bboxes, "include_masks": "true"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["mask_width"] == 8
    assert payload["mask_biu_base64"] == "Yml1"


def test_metrics_endpoint(fake_service_client):
    client, _ = fake_service_client
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "stylograph_requests_total" in response.text


def test_queue_processes_fifo():
    fake_engine = FakeStylographEngine(_FakeEngineConfig(checkpoint="x.pt"), delay_s=0.1)
    fake_engine.load()
    queue = InferenceQueue(fake_engine, max_size=10)

    async def _run():
        await queue.start()
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        bboxes = [BBox(0, 0, 8, 8)]
        tasks = [asyncio.create_task(queue.submit(rgb, bboxes)) for _ in range(3)]
        results = await asyncio.gather(*tasks)
        await queue.stop()
        return results

    results = asyncio.run(_run())
    assert len(results) == 3
    assert fake_engine._calls == 3
    assert all(item.inference_ms > 0 for item in results)


def test_queue_full_rejects():
    fake_engine = FakeStylographEngine(_FakeEngineConfig(checkpoint="x.pt"), delay_s=0.2)
    fake_engine.load()
    queue = InferenceQueue(fake_engine, max_size=1)

    async def _run():
        await queue.start()
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        bboxes = [BBox(0, 0, 8, 8)]

        first = asyncio.create_task(queue.submit(rgb, bboxes))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(queue.submit(rgb, bboxes))
        await asyncio.sleep(0.01)
        third = asyncio.create_task(queue.submit(rgb, bboxes))

        with pytest.raises(QueueFullError):
            await asyncio.wait_for(third, timeout=0.1)

        await asyncio.gather(first, second)
        await queue.stop()

    asyncio.run(_run())

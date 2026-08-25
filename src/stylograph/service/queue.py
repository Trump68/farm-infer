from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass

import numpy as np

from stylograph.aggregation.bbox import BBox
from stylograph.service import metrics
from stylograph.service.engine import BBoxInferenceResult, StylographEngine
from stylograph.service.masks_codec import encode_masks_b64


@dataclass
class _Job:
    request_id: str
    rgb: np.ndarray
    bboxes: list[BBox]
    include_masks: bool
    enqueued_at: float
    future: asyncio.Future
    queue_depth_at_enqueue: int = 0


@dataclass(frozen=True)
class InferenceJobResult:
    request_id: str
    queue_wait_ms: float
    inference_ms: float
    total_ms: float
    results: list[BBoxInferenceResult]
    mask_width: int | None = None
    mask_height: int | None = None
    stride: int | None = None
    mask_biu_base64: str | None = None
    mask_fsize_base64: str | None = None


class InferenceQueue:
    """FIFO queue: accepts concurrent submissions, processes one job at a time."""

    def __init__(self, engine: StylographEngine, *, max_size: int = 100) -> None:
        self._engine = engine
        self._max_size = max_size
        self._queue: asyncio.Queue[_Job | None] = asyncio.Queue(maxsize=max_size)
        self._worker_task: asyncio.Task | None = None
        self._running = False
        self._lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    async def start(self) -> None:
        async with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_task = asyncio.create_task(self._worker(), name="stylograph-inference-worker")

    async def stop(self) -> None:
        async with self._lock:
            if not self._running:
                return
            self._running = False
            await self._queue.put(None)
            if self._worker_task is not None:
                await self._worker_task
                self._worker_task = None

    async def submit(
        self,
        rgb: np.ndarray,
        bboxes: list[BBox],
        *,
        include_masks: bool = False,
    ) -> InferenceJobResult:
        if not self._running:
            raise RuntimeError("Inference queue is not running")

        if self._queue.full():
            metrics.REQUESTS_TOTAL.labels(status="rejected").inc()
            raise QueueFullError(f"Queue is full (max {self._max_size})")

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        request_id = str(uuid.uuid4())
        job = _Job(
            request_id=request_id,
            rgb=rgb,
            bboxes=bboxes,
            include_masks=include_masks,
            enqueued_at=time.perf_counter(),
            future=future,
            queue_depth_at_enqueue=self._queue.qsize(),
        )
        await self._queue.put(job)
        metrics.QUEUE_DEPTH.set(self._queue.qsize())
        return await future

    async def _worker(self) -> None:
        while True:
            job = await self._queue.get()
            if job is None:
                self._queue.task_done()
                break

            metrics.QUEUE_DEPTH.set(self._queue.qsize())
            started_at = time.perf_counter()
            queue_wait_s = started_at - job.enqueued_at
            metrics.QUEUE_WAIT_DURATION.observe(queue_wait_s)

            metrics.ACTIVE_REQUESTS.inc()
            try:
                mask = await asyncio.to_thread(self._engine.predict_page, job.rgb)
                results = await asyncio.to_thread(self._engine.aggregate_bboxes, mask, job.bboxes)
                inference_s = time.perf_counter() - started_at

                mask_width: int | None = None
                mask_height: int | None = None
                mask_biu_b64: str | None = None
                mask_fsize_b64: str | None = None
                stride = self._engine.stride

                if job.include_masks:
                    mask_biu_b64, mask_fsize_b64, mask_width, mask_height = await asyncio.to_thread(
                        encode_masks_b64, mask
                    )

                total_s = time.perf_counter() - job.enqueued_at
                metrics.INFERENCE_DURATION.observe(inference_s)
                metrics.REQUEST_DURATION.observe(total_s)
                metrics.REQUESTS_TOTAL.labels(status="ok").inc()

                payload = InferenceJobResult(
                    request_id=job.request_id,
                    queue_wait_ms=queue_wait_s * 1000.0,
                    inference_ms=inference_s * 1000.0,
                    total_ms=total_s * 1000.0,
                    results=results,
                    mask_width=mask_width,
                    mask_height=mask_height,
                    stride=stride if job.include_masks else None,
                    mask_biu_base64=mask_biu_b64,
                    mask_fsize_base64=mask_fsize_b64,
                )
                job.future.set_result(payload)
            except Exception as exc:
                metrics.REQUESTS_TOTAL.labels(status="error").inc()
                job.future.set_exception(exc)
            finally:
                metrics.ACTIVE_REQUESTS.dec()
                self._queue.task_done()
                metrics.QUEUE_DEPTH.set(self._queue.qsize())


class QueueFullError(Exception):
    """Raised when the inference queue has reached its capacity."""

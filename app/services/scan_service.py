import asyncio
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.errors import AppError
from app.models import DetectionInfo, ImageSize, Point, ProcessResult, ScanCreated
from app.scanner.detector import detect_document
from app.scanner.enhancement import enhance_all
from app.scanner.transform import validate_corners, warp_document
from app.services.task_store import TaskStore, TaskWorkspace


class ScanService:
    ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
    RESULTS = {
        "original": ("scan-original.jpg", ".jpg", "image/jpeg"),
        "enhanced": ("scan-enhanced.jpg", ".jpg", "image/jpeg"),
        "sharpen": ("scan-sharpen.jpg", ".jpg", "image/jpeg"),
        "gray": ("scan-gray.jpg", ".jpg", "image/jpeg"),
        "bw": ("scan-bw.png", ".png", "image/png"),
    }

    def __init__(self, settings: Settings, store: TaskStore) -> None:
        self.settings = settings
        self.store = store

    async def create_scan(self, upload: UploadFile) -> ScanCreated:
        workspace = self.store.create()
        try:
            await self._stream_upload(upload, workspace.path / "source.bin")
            return await run_in_threadpool(self._analyze_source, workspace)
        except asyncio.CancelledError:
            self.store.delete(workspace.task_id)
            raise
        except AppError:
            self.store.delete(workspace.task_id)
            raise
        except Exception as exc:
            self.store.delete(workspace.task_id)
            raise AppError("PROCESSING_FAILED", "图片处理失败，请重试", 500) from exc

    async def _stream_upload(self, upload: UploadFile, destination: Path) -> None:
        total = 0
        with destination.open("wb") as target:
            while chunk := await upload.read(64 * 1024):
                total += len(chunk)
                if total > self.settings.max_upload_bytes:
                    raise AppError("UPLOAD_TOO_LARGE", "图片不能超过 15 MB", 413)
                target.write(chunk)
        if total == 0:
            raise AppError("INVALID_IMAGE", "图片内容无效", 400)

    def _decode_source(self, source: bytes) -> tuple[np.ndarray, str]:
        try:
            with Image.open(BytesIO(source)) as opened:
                source_format = (opened.format or "").upper()
                if source_format not in self.ALLOWED_FORMATS:
                    raise AppError(
                        "UNSUPPORTED_IMAGE_FORMAT", "仅支持 JPEG、PNG、WebP 图片", 415
                    )
                width, height = opened.size
                if width * height > self.settings.max_pixels:
                    raise AppError(
                        "INVALID_IMAGE_SIZE", "图片像素不能超过 3000 万", 422
                    )
                if min(width, height) < self.settings.min_side:
                    raise AppError(
                        "INVALID_IMAGE_SIZE", "图片宽高不能小于 160 像素", 422
                    )
                oriented = ImageOps.exif_transpose(opened).convert("RGB")
                rgb = np.asarray(oriented)
        except AppError:
            raise
        except Image.DecompressionBombError as exc:
            raise AppError(
                "INVALID_IMAGE_SIZE", "图片像素不能超过 3000 万", 422
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise AppError("INVALID_IMAGE", "图片内容无效", 400) from exc
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_format

    @staticmethod
    def _encode(extension: str, image: np.ndarray, parameters: list[int]) -> bytes:
        ok, encoded = cv2.imencode(extension, image, parameters)
        if not ok:
            raise AppError("PROCESSING_FAILED", "图片处理失败，请重试", 500)
        return encoded.tobytes()

    def _analyze_source(self, workspace: TaskWorkspace) -> ScanCreated:
        source = (workspace.path / "source.bin").read_bytes()
        image, source_format = self._decode_source(source)
        height, width = image.shape[:2]
        detection = detect_document(image, self.settings.preview_max_side)
        scale = min(1.0, self.settings.preview_max_side / max(width, height))
        preview = (
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else image
        )
        preview_bytes = self._encode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.store.write_bytes_atomic(workspace.task_id, "preview.jpg", preview_bytes)
        corners = [Point(x=float(x), y=float(y)) for x, y in detection.corners]
        # Detection confidence and automatic-processing policy are separate: a
        # useful candidate may still need human review before destructive cropping.
        review_required = (
            not detection.detected
            or detection.confidence < self.settings.auto_process_confidence
        )
        if not review_required:
            detection_message = "已可靠检测到文档边缘"
        elif detection.detected:
            detection_message = "检测到可能的文档边缘，请确认四角"
        else:
            detection_message = detection.message
        metadata = {
            "created_at": workspace.created_at.isoformat(),
            "width": width,
            "height": height,
            "source_format": source_format,
            "detection": {
                "detected": detection.detected,
                "confidence": detection.confidence,
                "review_required": review_required,
                "message": detection_message,
            },
            "corners": [point.model_dump() for point in corners],
            "processed": False,
        }
        self.store.write_metadata(workspace.task_id, metadata)
        return ScanCreated(
            task_id=workspace.task_id,
            preview_url=f"/api/scans/{workspace.task_id}/preview",
            image=ImageSize(width=width, height=height),
            detection=DetectionInfo(**metadata["detection"]),
            corners=corners,
            expires_at=workspace.created_at
            + timedelta(seconds=self.settings.task_ttl_seconds),
        )

    def process_scan(self, task_id: str, corners: list[Point]) -> ProcessResult:
        with self.store.locked(task_id) as workspace:
            source = (workspace.path / "source.bin").read_bytes()
            image, _ = self._decode_source(source)
            height, width = image.shape[:2]
            normalized = np.array(
                [[point.x, point.y] for point in corners], dtype=np.float32
            )
            pixels = validate_corners(normalized, width, height)
            warped = warp_document(image, pixels, self.settings.output_max_side)
            enhanced = enhance_all(warped)
            encoded: dict[str, bytes] = {}
            # The explicit RESULTS table is both a format contract and an allowlist;
            # every preset is encoded once so UI switching never reruns OpenCV.
            for mode, output in enhanced.items():
                _, extension, _ = self.RESULTS[mode]
                parameters = (
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                    if extension == ".jpg"
                    else [cv2.IMWRITE_PNG_COMPRESSION, 3]
                )
                encoded[mode] = self._encode(extension, output, parameters)
            for mode, content in encoded.items():
                self.store.write_bytes_atomic(task_id, self.RESULTS[mode][0], content)
            metadata = self.store.read_metadata(task_id)
            metadata.update(
                {
                    "corners": [point.model_dump() for point in corners],
                    "processed": True,
                    "output_width": warped.shape[1],
                    "output_height": warped.shape[0],
                }
            )
            self.store.write_metadata(task_id, metadata)
            return ProcessResult(
                task_id=task_id,
                image=ImageSize(width=warped.shape[1], height=warped.shape[0]),
                results={
                    mode: f"/api/scans/{task_id}/results/{mode}"
                    for mode in self.RESULTS
                },
            )

    def read_preview(self, task_id: str) -> bytes:
        try:
            return self.store.read_bytes(task_id, "preview.jpg")
        except AppError as exc:
            if exc.code == "TASK_FILE_NOT_FOUND":
                raise self.store.not_found() from exc
            raise

    def read_result(self, task_id: str, mode: str) -> tuple[bytes, str, str]:
        if mode not in self.RESULTS:
            raise AppError("RESULT_NOT_FOUND", "扫描结果不存在，请重新生成", 404)
        filename, _, media_type = self.RESULTS[mode]
        try:
            return self.store.read_bytes(task_id, filename), media_type, filename
        except AppError as exc:
            if exc.code != "TASK_FILE_NOT_FOUND":
                raise
            raise AppError(
                "RESULT_NOT_FOUND", "扫描结果不存在，请重新生成", 404
            ) from exc

    def delete_scan(self, task_id: str) -> None:
        self.store.delete(task_id)

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime
import logging
from pathlib import Path
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import router
from app.config import Settings
from app.errors import AppError
from app.services.scan_service import ScanService
from app.services.task_store import TaskStore


LOGGER = logging.getLogger("document_scanner")
STATIC_DIR = Path(__file__).parent / "static"


def _error_content(code: str, message: str, details: dict | None = None) -> dict:
    error: dict = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error}


def create_app(
    settings: Settings | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    active_settings = settings or Settings.from_env()
    task_store = TaskStore(
        active_settings.task_root, active_settings.task_ttl_seconds, clock
    )
    scan_service = ScanService(active_settings, task_store)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        await asyncio.to_thread(task_store.cleanup_expired)

        async def cleanup_loop() -> None:
            while True:
                await asyncio.sleep(active_settings.cleanup_interval_seconds)
                await asyncio.to_thread(task_store.cleanup_expired)

        cleanup_task = asyncio.create_task(cleanup_loop())
        try:
            yield
        finally:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task

    app = FastAPI(title="OpenCV 文档扫描器", lifespan=lifespan)
    app.state.settings = active_settings
    app.state.task_store = task_store
    app.state.scan_service = scan_service
    app.include_router(router, prefix="/api")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_content(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields = sorted(
            {
                ".".join(
                    str(part)
                    for part in error["loc"]
                    if part not in {"body", "query", "path"}
                )
                for error in exc.errors()
            }
        )
        return JSONResponse(
            status_code=422,
            content=_error_content(
                "VALIDATION_ERROR", "请求参数无效", {"fields": fields}
            ),
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_content("HTTP_ERROR", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = str(uuid.uuid4())
        LOGGER.exception("Unhandled request error request_id=%s", request_id)
        return JSONResponse(
            status_code=500,
            content=_error_content("INTERNAL_ERROR", "处理失败，请稍后重试"),
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

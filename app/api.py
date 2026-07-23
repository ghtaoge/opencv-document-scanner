from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.models import ProcessRequest, ProcessResult, ScanCreated


router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    import cv2

    return {"status": "ok", "opencv_version": cv2.__version__}


@router.post("/scans", response_model=ScanCreated, status_code=201)
async def create_scan(request: Request, file: UploadFile = File()) -> ScanCreated:
    return await request.app.state.scan_service.create_scan(file)


@router.get("/scans/{task_id}/preview")
def preview(request: Request, task_id: str) -> Response:
    content = request.app.state.scan_service.read_preview(task_id)
    return Response(
        content, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
    )


@router.post("/scans/{task_id}/process", response_model=ProcessResult)
async def process(
    request: Request, task_id: str, body: ProcessRequest
) -> ProcessResult:
    return await run_in_threadpool(
        request.app.state.scan_service.process_scan, task_id, body.corners
    )


@router.get("/scans/{task_id}/results/{mode}")
def result(
    request: Request,
    task_id: str,
    mode: str,
    download: bool = Query(False),
) -> Response:
    content, media_type, filename = request.app.state.scan_service.read_result(
        task_id, mode
    )
    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return Response(content, media_type=media_type, headers=headers)


@router.delete("/scans/{task_id}", status_code=204)
def delete(request: Request, task_id: str) -> Response:
    request.app.state.scan_service.delete_scan(task_id)
    return Response(status_code=204)

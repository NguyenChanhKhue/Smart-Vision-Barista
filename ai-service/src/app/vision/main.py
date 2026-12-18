"""FastAPI độc lập cho nhận diện đồ uống Smart Vision Barista."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .predictor import CLASS_NAMES, ImageInputError, Predictor, Settings

logger = logging.getLogger(__name__)


class Prediction(BaseModel):
    predicted_class: str
    class_id: int
    confidence: float
    probabilities: dict[str, float]
    inference_time_ms: float
    is_confident: bool


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = None
    try:
        settings = Settings.from_env()
        app.state.predictor = await run_in_threadpool(Predictor, settings)
        logger.info("YOLO11Manual đã nạp và warm-up thành công")
    except Exception:
        logger.exception("Không thể khởi tạo YOLO11Manual")
    yield


app = FastAPI(title="Smart Vision Barista · Drink Classification", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return JSONResponse({
        "status": "ok" if predictor else "unavailable",
        "model_loaded": predictor is not None,
        "device": str(predictor.settings.device) if predictor else None,
        "model_name": "YOLO11Manual",
    }, status_code=200 if predictor else 503)


@app.get("/classes")
def classes():
    return {"classes": CLASS_NAMES}


class BodyTooLarge(MultiPartException):
    pass


async def read_upload(request, max_file_size):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower().strip()
    if content_type != "multipart/form-data":
        raise HTTPException(415, "Gửi ảnh bằng multipart/form-data với trường file")
    # Giới hạn cả luồng request, kể cả khi client không gửi Content-Length. Chừa chỗ cho header multipart.
    max_body_size = max_file_size + 64 * 1024

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > max_body_size:
                raise BodyTooLarge("Request vượt giới hạn")
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=1, max_fields=0)
    parser.spool_max_size = max_body_size
    try:
        form = await parser.parse()
    except BodyTooLarge as error:
        raise HTTPException(413, "File vượt giới hạn dung lượng") from error
    except (MultiPartException, ClientDisconnect) as error:
        raise HTTPException(400, "Dữ liệu multipart không hợp lệ") from error
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Thiếu trường file chứa ảnh")
        data = await file.read(max_file_size + 1)
        if len(data) > max_file_size:
            raise HTTPException(413, "File vượt giới hạn dung lượng")
        return data
    finally:
        await form.close()


@app.post(
    "/predict", response_model=Prediction,
    description="Phân loại trong 3 lớp đồ uống. is_confident chỉ phản ánh ngưỡng softmax.",
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}},
    }}}}},
)
async def predict(request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Mô hình nhận diện chưa sẵn sàng")
    data = await read_upload(request, predictor.settings.max_file_size)
    try:
        return await run_in_threadpool(predictor.predict, data)
    except ImageInputError as error:
        raise HTTPException(error.status_code, str(error)) from error
    except Exception as error:
        logger.exception("Suy luận YOLO11Manual thất bại")
        raise HTTPException(500, "Không thể thực hiện nhận diện") from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("API_PORT", "8000")))

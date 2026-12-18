# API nhận diện đồ uống Smart Vision Barista

Ứng dụng ASGI `src.app.vision.main:app` dùng chung kiến trúc `YOLO11Manual` với training và chạy độc lập với FastAPI cho chatbot, dự báo và đề xuất.

## Chạy bằng Docker

Mở Docker Desktop và chạy từ thư mục gốc dự án.

```powershell
docker compose -f compose.vision.yaml up -d --build --wait
docker compose -f compose.vision.yaml ps
Invoke-RestMethod http://127.0.0.1:8001/health
```

Swagger chạy tại [127.0.0.1:8001/docs](http://127.0.0.1:8001/docs). Container dùng CPU và mount checkpoint đã chọn ở chế độ chỉ đọc. Đặt `VISION_MODEL_PATH` để chọn checkpoint khác hoặc `VISION_PORT` để đổi cổng phía máy Windows. Nếu Spring Boot chạy trực tiếp trên máy Windows, URL nhận diện cho cấu hình Docker này là `http://127.0.0.1:8001`.

## Chạy demo trên Windows

Chạy từ thư mục gốc dự án với môi trường `ai-service/.venv-vision` đã có PyTorch. Cài dependency của riêng API nếu môi trường chưa có FastAPI.

```powershell
& .\ai-service\.venv-vision\Scripts\python.exe -m pip install -r .\ai-service\src\app\vision\requirements.txt

$run = ".\runs\yolo_lab\train_manual\finetune_deploy_20261216_190053"
$selection = Get-Content (Join-Path $run "deployment_selection.json") -Raw | ConvertFrom-Json
$env:MODEL_PATH = (Resolve-Path $selection.checkpoint).Path
$env:DEVICE = "cpu"
$env:API_PORT = "8000"
Push-Location .\ai-service
try {
    & .\.venv-vision\Scripts\python.exe -X utf8 -m src.app.vision.main
} finally {
    Pop-Location
}
```

Mở [Swagger UI](http://127.0.0.1:8000/docs). Nếu cổng 8000 đang được FastAPI khác sử dụng, có thể đặt `API_PORT=8001` và đổi URL tương ứng.

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `MODEL_PATH` | `runs/yolo_lab/yolo11_manual/yolo11_manual.pth` | Checkpoint Manual. Đường dẫn tương đối tính từ gốc repo. Dùng checkpoint trong báo cáo lựa chọn cho demo. |
| `DEVICE` | `auto` | Chọn CUDA nếu khả dụng. Có thể dùng `cpu`, `cuda`, `cuda:0`. |
| `IMAGE_SIZE` | `224` | Cạnh ảnh đầu vào, phải khớp metadata checkpoint. |
| `CONFIDENCE_THRESHOLD` | `0.8` | Ngưỡng softmax cho trường `is_confident`. |
| `MAX_FILE_SIZE_MB` | `5` | Giới hạn file theo MiB. |
| `API_PORT` | `8000` | Cổng khi chạy với `python -m src.app.vision.main`. |

Đặt biến trong môi trường tiến trình. Tệp `.env.example` liệt kê giá trị mẫu.

## Kết nối từ Spring Boot

Khi cả hai tiến trình chạy trên cùng máy, dùng base URL `http://127.0.0.1:8000` cho client nhận diện đồ uống. Dùng `GET /health` để kiểm tra model đã warm-up và `GET /classes` để lấy thứ tự lớp. Dùng `POST /predict` với `multipart/form-data` và một phần tên chính xác là `file`. API nhận ảnh tĩnh JPEG, PNG hoặc WebP.

```powershell
$img = Get-ChildItem .\ai-service\datasets\drinks\val\tra_dao -Filter *.jpg | Select-Object -First 1
curl.exe -sS -F "file=@$($img.FullName);type=image/jpeg" http://127.0.0.1:8000/predict
```

Trong Spring Boot, xây phần `file` bằng `MultipartBodyBuilder` và một `Resource` kèm tên file, rồi gửi bằng HTTP client hiện có. Đọc `predicted_class`, `class_id`, `confidence`, `probabilities` và `is_confident`. Nếu `is_confident=false`, chuyển trường hợp đó sang bước kiểm tra thủ công. Ngưỡng softmax chưa xác định ảnh có thực sự thuộc menu hay không. Spring Boot giữ trách nhiệm đối chiếu sản phẩm và quyết định trạng thái đơn hàng.

| HTTP | Trường hợp |
|---|---|
| 400 | Multipart hỏng, file rỗng hoặc ảnh hỏng. |
| 413 | File hoặc kích thước ảnh vượt giới hạn. |
| 415 | Định dạng file hoặc kiểu request không được hỗ trợ. |
| 422 | Thiếu trường `file`. |
| 500 | Suy luận thất bại. |
| 503 | Mô hình chưa sẵn sàng. |

`inference_time_ms` đo forward và softmax, tách khỏi đọc ảnh và gửi request.

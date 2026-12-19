# Smart Vision Barista · KNN

Nhánh `knn` dành cho thực nghiệm nhận diện bạc xỉu, cà phê đen và trà đào. [Giao diện quét](frontend/src/vision.tsx) hiển thị tên và ba mẫu gần nhất cho mỗi ly. [Quầy pha chế](knn-lab/src/orders.py) kiểm tra từng món trên đơn demo riêng.

## Chạy thử khi chưa có bộ ảnh

Cài Python 3.13 và Node.js kèm npm. Chạy từ thư mục chứa tệp này trong PowerShell.

```powershell
python -m pip install -r knn-lab/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend test
cd knn-lab
python -m unittest discover -s tests
python knn.py demo
```

## Quét ảnh bằng camera

Trong `knn-lab`, đặt bộ ảnh đã chia vào `dataset/` theo [manifest.csv](knn-lab/manifest.csv). Nếu dùng bản xuất Roboflow gốc của nhóm, đặt thư mục `train/` cạnh `prepare_dataset.py` và chạy `python prepare_dataset.py` để tạo các tập. Git bỏ qua ảnh, checkpoint KNN, đơn hàng, báo cáo cá nhân và bản dựng React. Bộ định vị NanoDet có sẵn trong [models](knn-lab/models/).

```powershell
python knn.py train
python app.py
```

Mở [Quét đồ uống](http://127.0.0.1:5055/) hoặc [Quầy pha chế](http://127.0.0.1:5055/orders). Khi bộ ảnh và checkpoint đã có sẵn, chỉ cần chạy `python app.py`. Thêm `--port 5056` nếu cổng 5055 đang bận.

## Phạm vi đánh giá

- [Kết quả validation V1](knn-lab/results/knn_val_report.json) và [V2](knn-lab/results/v2/knn_val_report.json) dùng đặc trưng HSV. Trang quét dùng V3, tách riêng từng ly trước khi phân loại. Cần đánh giá V3 riêng trên ảnh mới.
- [Hướng dẫn KNN](knn-lab/README.md) mô tả cách chia dữ liệu, chạy trên điện thoại và so sánh với YOLO. Dịch vụ YOLO là tùy chọn.
- Nhánh này tách từ `main` tại `9cd4829`. Commit dọn dự án `d642cd4` chỉ dành cho nhánh thực nghiệm. Khi tích hợp vào ứng dụng chung, lấy các phần KNN cần dùng và giữ lại các dịch vụ cùng cấu hình giao diện của nhóm. Tránh gộp toàn bộ nhánh vì sẽ xoá các thành phần đó.

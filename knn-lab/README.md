# Smart Vision Barista · Quét từng ly bằng KNN

Trang [Quét đồ uống](http://127.0.0.1:5055/) nhận ảnh từ webcam, điện thoại hoặc tệp. Sau một lần chụp, mỗi ly có khung, số thứ tự, ảnh cắt và tên món dự đoán. Khi ảnh có nhiều ly, quầy yêu cầu chụp riêng ly trong đơn để tránh duyệt nhầm.

Giao diện React được điều chỉnh từ thành phần DrinkCheck của [nhánh chanhkhue](https://github.com/NguyenChanhKhue/Smart-Vision-Barista/tree/282b60c04062cc6f926549b09901be571aeff744/frontend/src/features/order-queue). Nhánh KNN giữ trang quét độc lập và quầy demo. Từ gốc dự án chạy `npm --prefix frontend ci` nếu máy chưa có thư viện, sau đó `npm --prefix frontend run build`. Flask phục vụ bản dựng trong `knn-lab/static/vision-ui`. Dựng lại sau khi thay đổi React.

### Cách hoạt động của phiên bản quét V3

1. [NanoDet-Plus 416 của OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) định vị ly theo hai lớp cup và wine glass. Máy chủ lấy khung chữ nhật của mỗi ly. Trên phông trắng, OpenCV đề xuất các vùng tiền cảnh rồi NanoDet xác minh. Bộ lọc có thể bỏ sót ly nhỏ hoặc ly bị che.
2. V3 lấy phân vị 20, 50 và 80 của B, G, R, S, V tại hai vùng giữa thân ly. Ghép phần dưới và chênh lệch dưới trừ trên thành 30 số. Khi khởi động, Flask dựng kho KNN từ các ảnh train đã căn giữa. Ba nguồn gần nhất bỏ phiếu, mỗi nguồn tối đa một phiếu. Ngưỡng khoảng cách là phân vị 95 trên các ảnh validation phát hiện đúng một khung. Ảnh người dùng chỉ dùng để kiểm tra. Việc phát triển đã tham khảo ba ảnh người dùng và tập validation.
3. API `POST /vision/scan` nhận trường file trong multipart. Nếu API YOLO11Manual cục bộ trả trạng thái sẵn sàng ở `/health`, máy chủ gửi từng ảnh ly dạng JPEG đến `/predict` và hiển thị kết quả song song. Cổng YOLO mặc định 8001, đổi bằng biến `YOLO_PORT`. Khởi chạy dịch vụ YOLO cần checkpoint riêng của nhóm. Mã `ca_phe_den` của KNN tương ứng `cafe_den` của YOLO.
4. Trang quét hiển thị dự đoán kèm cảnh báo. Quầy demo chỉ duyệt khi nhận một ly, ảnh đạt yêu cầu, phiếu đồng thuận, khoảng cách trong ngưỡng và nhãn khớp đơn. [Phòng thử nghiệm V2](http://127.0.0.1:5055/lab), lệnh knn.py và số liệu báo cáo V2 sử dụng bộ đặc trưng HSV cũ. Kết quả V2 chỉ áp dụng cho cấu hình V2.

Quầy demo dùng camera sau của điện thoại để kiểm tra từng ly bạc xỉu, cà phê đen hoặc trà đào. Đơn demo và lịch sử nằm trong SQLite riêng của KNN Lab. Quầy chưa kết nối với đơn thật hay trạng thái thanh toán của Smart Cafe. Phần này cho phép thử mô hình trước khi nhóm chọn giữa KNN và YOLO.

## Chạy demo

Từ thư mục gốc dự án, mở PowerShell và chạy hai dòng sau trên máy đã có mô hình.

```powershell
cd knn-lab
python app.py --lan
```

Cùng kết nối điện thoại và máy tính vào một Wi-Fi riêng. Mở địa chỉ in ra để quét trực tiếp hoặc bấm **Quầy pha chế** để kiểm tra đơn. Nếu có nhiều card mạng, chạy `ipconfig` và chỉ định IPv4 của Wi-Fi bằng `python app.py --host 192.168.1.10` (thay IP ví dụ). Nếu cổng bận, thêm `--port 5056`. Quầy dùng HTTP, không có đăng nhập. Chỉ dùng trong mạng tin cậy cho buổi demo. Ctrl+C để dừng.

Để thử trên một máy, chạy `python app.py` rồi mở [Quầy pha chế](http://127.0.0.1:5055/orders) hoặc [Kiểm thử KNN](http://127.0.0.1:5055/). Trên máy tính, nút chụp tại quầy có thể mở hộp chọn tệp. Trang kiểm thử có thêm chế độ xem trực tiếp từ webcam trên localhost.

1. Trên máy tính, bấm **Nhận đơn**. Chọn một bạc xỉu và một trà đào. Trên điện thoại, chọn đúng mã đơn. Danh sách tự cập nhật mỗi 5 giây khi không có ảnh chờ gửi.
2. Bấm **Cách đặt ly**. Đặt đúng một ly vào giữa ảnh, lấy nét vào thân ly, giữ trọn đáy và miệng ly. Giữ máy thẳng đứng, ly chiếm khoảng 80–90% chiều cao ảnh. Tránh nền nhiều màu và chói sáng.
3. Bấm **Chụp ảnh** hoặc **Tải ảnh lên**, kiểm tra ảnh xem trước rồi bấm **Đã thấy rõ một ly · Kiểm tra**. Dùng JPG, PNG hoặc WebP tối đa 12 MB, mặc định tối đa 32 triệu pixel. Với HEIC, chuyển máy sang chụp JPEG.
4. Để thử cảnh báo, đưa trà đào trước. Nếu KNN có đủ căn cứ và dự đoán trà đào, quầy báo **Sai món**, giữ nguyên ly bạc xỉu đang chờ. Sau khi kiểm tra hoặc pha lại, chụp bạc xỉu. Khi khớp, quầy chuyển sang trà đào. Chỉ duyệt đơn sau khi mọi ly đều khớp.
5. **Cần xem lại** nghĩa là quầy chưa duyệt. Chụp lại khi đủ sáng và rõ nét. Nếu vẫn bị từ chối, kiểm tra thủ công. Bản demo không có nút bỏ qua KNN. Lỗi ảnh hoặc mất kết nối không phải bằng chứng đã duyệt. Làm mới và xem trạng thái trước khi thử lại.

Để diễn tập, dùng ảnh JPG đầu tiên theo tên trong `dataset/val/bac_xiu/` và ảnh JPG thứ hai trong `dataset/val/tra_dao/`. Đây là ảnh đã dùng lựa chọn cấu hình. Quầy lấy món đã lưu từ máy chủ.

## Cài đặt hoặc huấn luyện lại

Môi trường đã thử là Python 3.13 trên Windows, NumPy, OpenCV và Flask. Chạy các lệnh dưới đây trong `knn-lab`. Nếu cần tách môi trường, dùng `python -m venv .venv` và thay `python` bằng `.\.venv\Scripts\python.exe` ở các lệnh sau.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python knn.py demo
```

Ví dụ 2 chiều dùng điểm (5, 5). Với K = 3, các mẫu C, D, B gần nhất cho trà đào 2/3 phiếu. B và E cùng cách √13 nên B được chọn theo thứ tự đầu vào. Kiểm thử dùng dữ liệu tạm.

Git bỏ qua ảnh và checkpoint. Nếu chỉ có bản xuất Roboflow, đặt thư mục gốc `train/` bên cạnh `prepare_dataset.py`, rồi chạy `python prepare_dataset.py`. Nếu đã có `dataset/` đúng như [manifest.csv](manifest.csv), bỏ qua bước này. Sau đó chạy một lần.

```powershell
python knn.py train
python session_check.py
python app.py --lan
```

- `train` tạo `models/knn_v2.npz` và ghi lại các kết quả validation trong [results/v2](results/v2/). Các lệnh ghi đè kết quả cùng tên. Lưu bản cũ nếu cần. Git giữ [kết quả V1](results/knn_val_report.json). Checkpoint V1 `models/knn.npz` chỉ có ở máy đã lưu mô hình này.
- `python knn.py predict --image "D:\anh\ly-moi.jpg"` trả nhãn, tỷ lệ phiếu, khoảng cách gần nhất, lý do xem lại và thời gian. Thêm `--model models/knn.npz` để thử V1.
- `session_check.py` dùng mã phiên trong manifest và checkpoint V2. Mỗi lượt loại một phiên khỏi kho train rồi dự đoán toàn bộ ảnh của phiên đó. Các tham số giữ nguyên.
- Khi đổi ảnh train, phải huấn luyện lại để khớp mã kiểm tra. Với dữ liệu mới, lập manifest riêng theo [mẫu](manifest.example.csv), ghi đúng mã ly, phiên và nguồn để tránh rò rỉ. Mỗi thư mục con train, val, test cần đúng ba nhãn `bac_xiu`, `ca_phe_den`, `tra_dao`.

## Thuật toán và quy tắc duyệt

1. [features.py](src/features.py) giải mã BGR, đổi kích thước 224 × 224, đổi sang HSV. V1 dùng toàn ảnh. V2 lấy vùng thân ly (x từ 25 đến 75%, y từ 25 đến 85%) và vùng dưới (x từ 30 đến 70%, y từ 50 đến 80%). Hai vùng chồng nhau để tăng vai trò phần nước dưới lớp đá.
2. Mỗi vùng có 18 bin H, 16 bin S và 16 bin V. Chia từng histogram cho số pixel, lấy căn bậc hai từng phần tử rồi ghép thành 100 số. Cách này giảm ảnh hưởng của các bin quá lớn. Giao diện kiểm thử hiển thị histogram của vùng thân ly trước phép căn.
3. [knn.py](src/knn.py) tính khoảng cách Euclid, sắp tăng dần ổn định và chỉ giữ biến thể gần nhất của từng nguồn ảnh. K nguồn đầu bỏ phiếu. Khi hòa, ưu tiên tổng khoảng cách nhỏ hơn, sau đó theo tên nhãn. Món đặt không tham gia phân loại.
4. [experiment.py](src/experiment.py) thử K bằng 1, 3, 5, 7, 9 và tối đa hóa Macro F1 trên validation. Khi hòa, ưu tiên K = 3 nếu mọi lớp đều có ít nhất ba nguồn để có thể kiểm tra đồng thuận. Nếu vẫn hòa, chọn K nhỏ hơn.
5. V2 yêu cầu tất cả phiếu đồng thuận và khoảng cách gần nhất không vượt phân vị 95 trên validation (1,2567 ở lần chạy này). Tỷ lệ phiếu thể hiện mức đồng thuận. Không thể suy ra xác suất đúng từ 3/3 phiếu.
6. Bộ lọc thử nghiệm chuyển sang REVIEW nếu cạnh ngắn dưới 128 pixel, V trung bình ở thân ly ngoài [18, 242] hoặc phương sai Laplacian của V dưới 35. Các mốc này chưa hiệu chuẩn trên điện thoại thực tế. Người chụp xác nhận chỉ có một ly. KNN không đếm ly, không kiểm tra size, đường, đá hay thành phần và vẫn có thể nhận nhầm món lạ.
7. [orders.py](src/orders.py) so sánh nhãn sau khi qua các điều kiện trên. MATCH duyệt một ly, MISMATCH yêu cầu kiểm tra và pha lại, REVIEW yêu cầu chụp lại. Mỗi lần gửi có mã đơn và số thứ tự ly. Máy chủ từ chối ly đã duyệt hoặc chưa tới lượt, kể cả khi hai thiết bị cùng thao tác.

Quầy lưu đơn, nhãn, điểm, ngưỡng, lý do, mã mô hình và thời điểm trong `instance/orders.sqlite3`, không lưu ảnh tải lên. Giao diện hiện các đơn đang chờ, 10 đơn đã duyệt gần nhất và 20 lượt đối chiếu gần nhất. Lịch sử trang kiểm thử chỉ ở trong tab.

## Dữ liệu và kết quả cho báo cáo

| Nhãn | Train | Validation | Test | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Bạc xỉu | 48 | 12 | 9 | 69 |
| Cà phê đen | 81 | 15 | 21 | 117 |
| Trà đào | 15 | 3 | 3 | 21 |
| **Tổng** | **144** | **30** | **33** | **207** |

Bản xuất có 69 nguồn, mỗi nguồn 3 biến thể. Mốc thời gian cách nhau hơn 30 phút được dùng để ước tính 36 phiên. Script giữ nguyên phiên khi chia gần 70/15/15 với seed 42. Nhãn lấy từ thư mục, chuẩn hóa `cafe_den` thành `ca_phe_den`. Mã ly và size thực tế chưa có. Trước khi dùng lại manifest, chương trình kiểm tra nhãn, mã nhóm giữa các tập và SHA-256 của ảnh thuộc tập đang xử lý.

| Thử nghiệm | Đúng | Accuracy | Macro F1 | Tự đối chiếu | Sai trong số tự đối chiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 trên validation | 21/30 | 70,00% | 77,28% | Chưa có bộ lọc mặc định | — |
| V2 trên validation | 30/30 | 100% | 100% | 27/30 | 0/27 |
| V2 giữ lại từng phiên train | 122/144 | 84,72% | 78,06% | 107/144 | 8/107 |

Xem [bảng chọn K](results/v2/knn_val_k.csv), [dự đoán validation](results/v2/knn_val_predictions.csv), [đánh giá validation](results/v2/knn_val_report.json), [kiểm tra theo phiên](results/v2/knn_train_sessions.json) và [lỗi từng ảnh theo phiên](results/v2/knn_train_sessions.csv). Accuracy và Macro F1 tính trên mọi dự đoán, kể cả ảnh REVIEW. Trong 3 ảnh validation bị giữ lại, 2 ảnh bạc xỉu vượt ngưỡng và 1 ảnh trà đào chỉ có 2/3 phiếu.

**Giới hạn khi diễn giải.** K = 1 và K = 3 đều đúng 30/30 trên validation. Nhóm đã thử nhiều cách chọn vùng và biến đổi histogram trên chính 10 nguồn validation này. Trà đào chỉ có một nguồn validation. Khi giữ lại từng phiên train, KNN nhận đúng 9/15 ảnh trà đào và nhầm 6 ảnh thành cà phê đen. Trong 107 lượt đủ điều kiện tự đối chiếu, 8 dự đoán sai vẫn có thể dẫn đến duyệt nhầm nếu trùng món đặt. Đây là lý do cần thu thêm ảnh trà đào, đặc biệt ở nhiều điều kiện ánh sáng, góc chụp và kiểu ly.

## Cùng nhóm so sánh với YOLO

Chia sẻ bộ ảnh và manifest. Dùng cùng ảnh gốc, nhãn và cách chia theo phiên. Chọn siêu tham số trên val, giữ nguyên cấu hình trước khi chạy test. Lần nâng cấp V2 chưa đánh giá trên 33 ảnh test. Toàn bộ 207 ảnh từng được dùng trong một lần kiểm định chéo sơ bộ trước V2. Nên bổ sung các phiên chụp hoàn toàn mới để kiểm chứng độc lập, cùng một bộ ảnh thử thách gồm nước lọc, ly rỗng, nhiều ly và ảnh mờ.

Thành viên YOLO xuất CSV có các cột `image,actual,yolo,yolo_score,yolo_ms`. Đường dẫn tương đối như `val/tra_dao/ten-anh.jpg`, có thể có tiền tố `dataset/`. Nhãn dùng đúng ba mã trên, điểm trong [0, 1]. Đo trên cùng CPU, một ảnh/lượt sau làm nóng, tính từ đọc ảnh qua tiền xử lý tới dự đoán, loại trừ nạp mô hình và truyền mạng.

```powershell
python compare.py --split val --yolo results/yolo_val.csv
```

Chỉ sau khi hai bên chốt cấu hình, chạy hai lệnh cho test.

```powershell
python knn.py evaluate --split test
python compare.py --split test --yolo results/yolo_test.csv
```

[compare.py](compare.py) từ chối ảnh thiếu, trùng hoặc khác nhãn thật giữa hai CSV. Kết quả `results/v2/comparison_test.csv` và `.json` gồm dự đoán từng ảnh, Accuracy, Macro F1, Precision, Recall, F1 theo lớp, ma trận nhầm lẫn (hàng thật, cột dự đoán), median và P95. Bảng so sánh phân loại dùng mọi ảnh. So sánh luật duyệt riêng bằng tỷ lệ tự đối chiếu và lỗi trên những ảnh đó. Không so trực tiếp tỷ lệ phiếu với điểm softmax.

Trong báo cáo riêng KNN, `simulated_false_accept_rate` giả lập hai món đặt sai cho mỗi ảnh. Mỗi dự đoán sai vượt qua bộ lọc khớp đúng một trong hai món sai, nên tỷ lệ bằng số dự đoán sai tự động chia cho 2N. Tỷ lệ này phụ thuộc kịch bản giả lập và không đo trực tiếp sai sót vận hành tại quán.

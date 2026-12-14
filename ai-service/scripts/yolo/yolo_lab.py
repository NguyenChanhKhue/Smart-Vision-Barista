# Bài thực hành dựng lại đầu phân loại (classification head) của YOLO11 trên CPU.
"""Explore and reproduce the YOLO11 classification head on CPU."""

import argparse  # Đọc các đối số người dùng truyền từ dòng lệnh.
import csv  # Ghi kết quả dự đoán ra tệp CSV.
from copy import deepcopy  # Tạo bản sao độc lập của trạng thái mô hình tốt nhất.
from pathlib import Path  # Biểu diễn và thao tác với đường dẫn tệp, thư mục.

import torch  # Dùng tensor và các phép tính của PyTorch.
from torch import nn  # Dùng các lớp mạng nơ-ron và hàm tính lỗi.
from torch.utils.data import DataLoader  # Nạp dữ liệu theo từng lô (batch).
from torchvision.datasets import ImageFolder  # Đọc ảnh và gán nhãn theo thư mục con chứa ảnh.
from ultralytics import YOLO  # Nạp mô hình YOLO từ tệp trọng số.
from ultralytics.data.augment import classify_transforms  # Lấy bộ tiền xử lý ảnh dành cho bài toán phân loại.


class ManualClassifyHead(nn.Module):  # Định nghĩa đầu phân loại tự dựng bằng các lớp PyTorch.
    # Mô tả mục đích của lớp khi xem bằng help().
    """Rebuild the classification head with PyTorch primitives."""

    def __init__(self, original):  # Nhận đầu phân loại gốc để lấy cấu hình và trọng số.
        super().__init__()  # Khởi tạo nn.Module để PyTorch quản lý các lớp con.
        layer = original.conv.conv  # Lấy lớp tích chập bên trong khối conv của YOLO.
        self.conv = nn.Conv2d(  # Tạo lớp tích chập hai chiều theo cấu hình của lớp gốc.
            layer.in_channels,  # Số kênh của bản đồ đặc trưng đầu vào.
            layer.out_channels,  # Số kênh mà lớp tích chập tạo ra.
            layer.kernel_size,  # Kích thước cửa sổ (kernel) khi tích chập.
            stride=layer.stride,  # Số ô mà cửa sổ dịch chuyển sau mỗi bước.
            padding=layer.padding,  # Số ô đệm thêm ở biên bản đồ đặc trưng.
            dilation=layer.dilation,  # Khoảng cách giữa các điểm lấy mẫu trong cửa sổ.
            groups=layer.groups,  # Số nhóm kênh được tích chập độc lập.
            bias=layer.bias is not None,  # Bật tham số độ lệch (bias) nếu lớp gốc có tham số này.
        )  # Kết thúc phần cấu hình lớp tích chập.
        self.bn = nn.BatchNorm2d(  # Tạo lớp chuẩn hóa theo từng kênh (batch normalization).
            # Dùng số kênh đầu ra, hằng số chống chia cho 0 và hệ số cập nhật thống kê của lớp gốc.
            layer.out_channels, eps=original.conv.bn.eps, momentum=original.conv.bn.momentum
        )  # Kết thúc phần cấu hình lớp chuẩn hóa.
        self.activation = nn.SiLU()  # Tạo hàm kích hoạt phi tuyến SiLU.
        # Lấy trung bình trên toàn bộ chiều cao và chiều rộng của mỗi kênh.
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # Dùng xác suất bỏ ngẫu nhiên phần tử giống đầu gốc khi huấn luyện.
        self.dropout = nn.Dropout(original.drop.p)
        # Tạo lớp tuyến tính cho ra một điểm số mỗi lớp từ vectơ đặc trưng.
        self.linear = nn.Linear(original.linear.in_features, original.linear.out_features)

        # Sao chép trọng số và bias (nếu có) của lớp tích chập gốc.
        self.conv.load_state_dict(layer.state_dict())
        # Sao chép tham số và thống kê tích lũy của lớp chuẩn hóa gốc.
        self.bn.load_state_dict(original.conv.bn.state_dict())
        # Sao chép trọng số và bias của lớp tuyến tính gốc.
        self.linear.load_state_dict(original.linear.state_dict())

    def forward(self, features):  # Định nghĩa cách đầu phân loại xử lý một lô bản đồ đặc trưng.
        # Lần lượt tích chập, chuẩn hóa rồi áp dụng SiLU.
        features = self.activation(self.bn(self.conv(features)))
        # Lấy trung bình rồi đổi dạng từ [batch, kênh, 1, 1] thành [batch, kênh].
        summary = self.pool(features).flatten(start_dim=1)
        # Áp dụng dropout rồi trả về logits, tức điểm số trước softmax.
        return self.linear(self.dropout(summary))


def load_models(weights):  # Nạp mô hình gốc và tạo các thành phần dùng trong bài thực hành.
    # Nạp YOLO phân loại, dùng số thực 32 bit, chuyển sang CPU và bật chế độ đánh giá.
    reference = YOLO(str(weights), task="classify").model.float().cpu().eval()
    layers = list(reference.model)  # Lấy danh sách các lớp theo thứ tự trong mô hình gốc.
    # Kiểm tra lớp cuối là Classify và mỗi lớp nhận đầu ra của lớp ngay trước nó (f = -1).
    if type(layers[-1]).__name__ != "Classify" or any(layer.f != -1 for layer in layers):
        # Báo lỗi nếu cấu trúc mô hình không phù hợp với cách ghép lớp bên dưới.
        raise ValueError("This lab expects the sequential YOLO11 classification model.")
    original_head = layers[-1]  # Lấy đầu phân loại ở cuối mô hình.
    # Kiểm tra khối conv còn lớp chuẩn hóa và đang dùng SiLU.
    if not isinstance(original_head.conv.act, nn.SiLU) or not hasattr(original_head.conv, "bn"):
        # Yêu cầu tệp .pt gốc có lớp tích chập và lớp chuẩn hóa còn tách riêng.
        raise ValueError("Use the original unfused YOLO11 classification .pt checkpoint.")
    # Lấy tên các lớp theo thứ tự chỉ số đầu ra của mô hình, bắt đầu từ 0.
    names = [reference.names[index] for index in range(original_head.linear.out_features)]
    # Ghép các lớp trước đầu phân loại thành bộ trích xuất đặc trưng và đóng băng tham số.
    backbone = nn.Sequential(*layers[:-1]).eval().requires_grad_(False)
    # Trả về mô hình gốc, bộ trích xuất, đầu tự dựng ở chế độ đánh giá và tên lớp.
    return reference, backbone, ManualClassifyHead(original_head).eval(), names


# Tạo bộ nạp cho một phần dữ liệu, mặc định giữ nguyên thứ tự ảnh.
def make_loader(args, split, names, shuffle=False):
    # Đọc ảnh theo thư mục lớp và áp dụng tiền xử lý với kích thước đã chọn.
    dataset = ImageFolder(Path(args.data) / split, transform=classify_transforms(args.imgsz))
    # Kiểm tra tập tên thư mục lớp có trùng với tập tên lớp mô hình hay không.
    if set(dataset.classes) != set(names):
        # Báo lỗi kèm tên phần dữ liệu, các lớp cần có và các lớp tìm thấy.
        raise ValueError(f"{split}: expected classes {names}, found {dataset.classes}")
    # Tạo bảng đổi chỉ số nhãn của ImageFolder sang chỉ số lớp của mô hình.
    remap = torch.tensor([names.index(label) for label in dataset.classes])
    # Gom ảnh thành các lô và đọc dữ liệu trong tiến trình chính.
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=0)
    return loader, remap  # Trả về bộ nạp dữ liệu cùng bảng đổi chỉ số nhãn.


def inspect_layers(reference, names, size):  # In thông tin của từng lớp khi mô hình chạy thử một ảnh.
    hooks = []  # Giữ các đối tượng dùng để gỡ hook sau khi chạy.
    for index, layer in enumerate(reference.model):  # Duyệt các lớp mô hình cùng chỉ số của chúng.
        # Định nghĩa hàm gọi sau khi lớp chạy và giữ chỉ số lớp qua giá trị mặc định.
        def report(module, inputs, output, layer_index=index):
            # Đưa đầu ra về dạng dãy để xử lý cả một tensor lẫn nhiều tensor.
            tensors = output if isinstance(output, (list, tuple)) else (output,)
            shapes = [tuple(t.shape) for t in tensors]  # Lấy kích thước từng chiều của mỗi tensor đầu ra.
            # Cộng số phần tử của toàn bộ tham số thuộc lớp đang xét.
            params = sum(p.numel() for p in module.parameters())
            # In chỉ số, tên kiểu lớp và kích thước tensor đầu vào thứ nhất.
            print(f"{layer_index:2} {type(module).__name__:12} in={tuple(inputs[0].shape)} "
                  # Nối thêm kích thước đầu ra và số tham số vào cùng dòng in.
                  f"out={shapes} params={params:,}")
        # Gắn hàm report vào lớp để PyTorch tự gọi sau khi lớp chạy.
        hooks.append(layer.register_forward_hook(report))
    try:  # Chạy thử trong khối try để vẫn gỡ được hook nếu có lỗi.
        with torch.inference_mode():  # Bật chế độ suy luận để tránh lưu thông tin tính gradient.
            # Đưa một ảnh giả toàn số 0, có 3 kênh và kích thước size × size, qua mô hình.
            reference(torch.zeros(1, 3, size, size))
    finally:  # Chạy phần dọn dẹp dù lần chạy thử thành công hay phát sinh lỗi.
        for hook in hooks:  # Duyệt qua toàn bộ hook đã đăng ký.
            hook.remove()  # Gỡ hook để các lần chạy sau không in thông tin từng lớp.
    print("Model class order:", names)  # In thứ tự tên lớp tương ứng với các chỉ số đầu ra.


def score(expected, predicted, classes):  # Tính độ chính xác, macro F1 và ma trận nhầm lẫn từ các nhãn.
    # Tạo ma trận vuông toàn số 0, hàng là lớp thật và cột là lớp dự đoán.
    matrix = [[0 for _ in classes] for _ in classes]
    for true_id, predicted_id in zip(expected, predicted):  # Ghép nhãn thật với nhãn dự đoán của từng ảnh.
        matrix[true_id][predicted_id] += 1  # Tăng số đếm ở ô tương ứng với cặp nhãn.
    f1_scores = []  # Tạo danh sách lưu điểm F1 của từng lớp.
    for index, row in enumerate(matrix):  # Duyệt từng hàng, tương ứng với từng lớp thật.
        actual_count = sum(row)  # Cộng cả hàng để đếm số ảnh thật sự thuộc lớp hiện tại.
        # Cộng cả cột để đếm số ảnh được dự đoán là lớp hiện tại.
        predicted_count = sum(r[index] for r in matrix)
        denom = actual_count + predicted_count  # Tính mẫu số cho công thức F1 của lớp.
        # Tính F1 bằng hai lần số dự đoán đúng chia cho mẫu số, dùng 0 nếu mẫu số bằng 0.
        f1_scores.append(2 * row[index] / denom if denom else 0.0)
    # Chia tổng các ô đường chéo (số dự đoán đúng) cho số ảnh.
    accuracy = sum(row[i] for i, row in enumerate(matrix)) / len(expected)
    # Trả về độ chính xác, trung bình F1 giữa các lớp và ma trận nhầm lẫn.
    return accuracy, sum(f1_scores) / len(classes), matrix


# Hiển thị các chỉ số cho mô hình có tên hiển thị là label.
def show_metrics(label, expected, predicted, names):
    # Tính ba kết quả đánh giá từ nhãn thật và nhãn dự đoán.
    accuracy, macro_f1, matrix = score(expected, predicted, names)
    # Đếm số ảnh có nhãn dự đoán trùng với nhãn thật.
    correct = sum(a == b for a, b in zip(expected, predicted))
    # In phần trăm đúng, số ảnh đúng trên tổng số ảnh và điểm macro F1.
    print(f"{label}: accuracy={accuracy:.2%} ({correct}/{len(expected)}), macro_f1={macro_f1:.4f}")
    # In thứ tự tên lớp để đọc các hàng và cột của ma trận.
    print("Confusion matrix; rows=actual, columns=predicted:", names)
    for name, row in zip(names, matrix):  # Ghép mỗi tên lớp thật với hàng tương ứng trong ma trận.
        print(f"  {name:15} {row}")  # In tên lớp trong cột rộng tối thiểu 15 ký tự rồi in các số đếm.


@torch.inference_mode()  # Chạy toàn bộ hàm compare trong chế độ suy luận.
# So sánh dự đoán của YOLO gốc với đầu phân loại tự dựng.
def compare(args, reference, backbone, head, names, parity):
    # Nạp phần dữ liệu đã chọn và lấy bảng đổi chỉ số nhãn.
    loader, remap = make_loader(args, args.split, names)
    if not parity:  # Ở chế độ evaluate, dùng trọng số của đầu phân loại đã huấn luyện.
        # Đọc checkpoint trên CPU bằng chế độ nạp giới hạn của PyTorch.
        saved = torch.load(args.head, map_location="cpu", weights_only=True)
        # Kiểm tra thứ tự lớp và kích thước ảnh có khớp với lúc lưu hay không.
        if saved["classes"] != names or saved["imgsz"] != args.imgsz:
            # Báo lỗi nếu checkpoint được tạo với cấu hình khác.
            raise ValueError("Saved head uses different classes or image size.")
        head.load_state_dict(saved["state_dict"])  # Nạp các tham số và trạng thái đã lưu vào đầu phân loại.
    # Tạo ba danh sách cho nhãn thật, dự đoán gốc và dự đoán từ đầu tự dựng.
    expected, reference_labels, manual_labels = [], [], []
    max_delta = 0.0  # Khởi tạo chênh lệch xác suất lớn nhất bằng 0.
    for images, targets in loader:  # Lần lượt lấy từng lô ảnh và nhãn từ bộ nạp.
        # Lấy xác suất và logits từ mô hình gốc ở chế độ đánh giá.
        reference_probs, reference_logits = reference(images)
        # Trích xuất đặc trưng từ ảnh rồi đưa qua đầu tự dựng để lấy logits.
        manual_logits = head(backbone(images))
        # Dùng softmax trên chiều lớp để đổi logits thành xác suất cho từng ảnh.
        manual_probs = manual_logits.softmax(dim=1)
        if parity:  # Ở chế độ parity, kiểm tra hai cách tính cho kết quả gần bằng nhau.
            # So sánh logits với dung sai tương đối 1e-5 và dung sai tuyệt đối 1e-6.
            torch.testing.assert_close(manual_logits, reference_logits, rtol=1e-5, atol=1e-6)
            # So sánh xác suất với cùng hai dung sai.
            torch.testing.assert_close(manual_probs, reference_probs, rtol=1e-5, atol=1e-6)
        # Cập nhật độ lệch tuyệt đối lớn nhất giữa hai bộ xác suất đã thấy.
        max_delta = max(max_delta, (reference_probs - manual_probs).abs().max().item())
        # Đổi nhãn thật sang thứ tự lớp mô hình rồi nối vào danh sách.
        expected.extend(remap[targets].tolist())
        # Lưu lớp có xác suất cao nhất của YOLO gốc cho từng ảnh.
        reference_labels.extend(reference_probs.argmax(dim=1).tolist())
        # Lưu lớp có xác suất cao nhất của đầu tự dựng cho từng ảnh.
        manual_labels.extend(manual_probs.argmax(dim=1).tolist())
    show_metrics("Original", expected, reference_labels, names)  # In các chỉ số đánh giá mô hình gốc.
    show_metrics("Manual", expected, manual_labels, names)  # In các chỉ số đánh giá mô hình dùng đầu tự dựng.
    # Đếm số ảnh được cả hai phiên bản dự đoán cùng một lớp.
    agree = sum(a == b for a, b in zip(reference_labels, manual_labels))
    # In số dự đoán trùng nhau và độ lệch xác suất lớn nhất.
    print(f"Same predicted label: {agree}/{len(expected)}; max probability delta: {max_delta:.8g}")
    if args.csv:  # Xuất tệp CSV khi người dùng truyền đường dẫn qua --csv.
        path = Path(args.csv)  # Chuyển đường dẫn đầu ra sang đối tượng Path.
        # Tạo các thư mục cha còn thiếu và chấp nhận thư mục đã tồn tại.
        path.parent.mkdir(parents=True, exist_ok=True)
        # Mở tệp để ghi bằng UTF-8 và giao xử lý xuống dòng cho csv.writer.
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)  # Tạo đối tượng ghi từng hàng theo định dạng CSV.
            # Ghi tên các cột cho đường dẫn ảnh, nhãn thật và hai dự đoán.
            writer.writerow(["image", "actual", "original", "manual"])
            for sample, truth, original, manual in zip(  # Duyệt lần lượt từng ảnh cùng ba nhãn tương ứng.
                # Ghép danh sách mẫu với các danh sách nhãn theo cùng thứ tự.
                loader.dataset.samples, expected, reference_labels, manual_labels
            ):  # Kết thúc lời gọi zip và bắt đầu thân vòng lặp.
                # Ghi đường dẫn ảnh và tên lớp của ba nhãn vào một hàng.
                writer.writerow([sample[0], names[truth], names[original], names[manual]])
        print("Predictions:", path)  # In đường dẫn tệp CSV vừa xuất.


@torch.no_grad()  # Tắt tính gradient trong toàn bộ hàm validate.
def validate(backbone, head, loader, remap):  # Đo độ chính xác của đầu phân loại trên tập kiểm định.
    head.eval()  # Bật chế độ đánh giá để tắt dropout và dùng thống kê đã lưu của batch normalization.
    correct = 0  # Khởi tạo bộ đếm số ảnh dự đoán đúng.
    for images, local_targets in loader:  # Lần lượt đọc các lô ảnh và nhãn của tập kiểm định.
        labels = remap[local_targets]  # Đổi chỉ số nhãn của tập dữ liệu sang chỉ số lớp mô hình.
        # Chọn lớp có điểm cao nhất, so với nhãn thật và cộng số ảnh đúng.
        correct += (head(backbone(images)).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)  # Chia số ảnh đúng cho tổng số ảnh để lấy độ chính xác.


# Huấn luyện đầu phân loại và lưu phiên bản có độ chính xác kiểm định cao nhất.
def train(args, backbone, head, names):
    # Nạp tập huấn luyện và bật xáo trộn thứ tự mẫu.
    train_loader, train_map = make_loader(args, "train", names, shuffle=True)
    # Nạp tập kiểm định val và lấy bảng đổi chỉ số nhãn của tập này.
    val_loader, val_map = make_loader(args, "val", names)
    loss_fn = nn.CrossEntropyLoss()  # Dùng cross-entropy để tính lỗi từ logits và chỉ số lớp thật.
    # Tạo bộ tối ưu AdamW với tốc độ học đã chọn để cập nhật tham số của đầu phân loại.
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    best_accuracy = -1.0  # Đặt điểm tốt nhất thấp hơn 0 để kết quả của epoch đầu được ghi nhận.
    for epoch in range(1, args.epochs + 1):  # Lặp qua các epoch, mỗi epoch xử lý hết tập huấn luyện một lượt.
        head.train()  # Bật chế độ huấn luyện cho dropout và batch normalization của đầu phân loại.
        total_loss = 0.0  # Đặt lại tổng lỗi khi bắt đầu mỗi epoch.
        for images, local_targets in train_loader:  # Lấy từng lô ảnh và nhãn của tập huấn luyện.
            with torch.no_grad():  # Tắt tính gradient khi chạy bộ trích xuất đặc trưng đã đóng băng.
                features = backbone(images)  # Chuyển lô ảnh thành bản đồ đặc trưng cho đầu phân loại.
            labels = train_map[local_targets]  # Đổi nhãn của lô ảnh sang chỉ số lớp mô hình.
            optimizer.zero_grad()  # Xóa gradient từ lô trước để chúng không bị cộng dồn.
            logits = head(features)  # Tính logits của lô hiện tại bằng đầu phân loại.
            loss = loss_fn(logits, labels)  # Tính lỗi trung bình của lô từ logits và nhãn thật.
            loss.backward()  # Lan truyền ngược để tính gradient của lỗi theo các tham số cần học.
            optimizer.step()  # Dùng gradient để cập nhật tham số của đầu phân loại.
            # Nhân lỗi trung bình của lô với số ảnh để tích lũy tổng lỗi theo ảnh.
            total_loss += loss.item() * labels.numel()
        # Tính độ chính xác trên tập kiểm định sau khi kết thúc epoch.
        accuracy = validate(backbone, head, val_loader, val_map)
        # In số epoch hiện tại, tổng số epoch và lỗi trung bình trên mỗi ảnh.
        print(f"Epoch {epoch}/{args.epochs} loss={total_loss / len(train_loader.dataset):.4f} "
              f"val_accuracy={accuracy:.2%}")  # Nối thêm độ chính xác kiểm định vào cùng dòng in.
        if accuracy > best_accuracy:  # Kiểm tra xem độ chính xác đã vượt kết quả tốt nhất trước đó hay chưa.
            best_accuracy, best_epoch = accuracy, epoch  # Ghi lại điểm tốt nhất mới và epoch đạt điểm đó.
            # Sao chép trạng thái đầu phân loại để giữ lại bản tốt nhất khi tiếp tục huấn luyện.
            best_state = deepcopy(head.state_dict())
    destination = Path(args.head)  # Lấy đường dẫn lưu đầu phân loại từ đối số --head.
    destination.parent.mkdir(parents=True, exist_ok=True)  # Tạo các thư mục cha cần thiết cho tệp trọng số.
    # Lưu trạng thái tốt nhất cùng thứ tự lớp và kích thước ảnh.
    torch.save({"state_dict": best_state, "classes": names, "imgsz": args.imgsz}, destination)
    # In epoch tốt nhất, độ chính xác kiểm định và vị trí tệp đã lưu.
    print(f"Best epoch: {best_epoch}; val_accuracy={best_accuracy:.2%}; saved {destination}")


def main():  # Định nghĩa hàm chính của chương trình dòng lệnh.
    # Tạo bộ đọc đối số và dùng mô tả đầu tệp trong --help.
    parser = argparse.ArgumentParser(description=__doc__)
    # Yêu cầu chọn chế độ xem lớp, kiểm tra tương đương, huấn luyện hoặc đánh giá.
    parser.add_argument("mode", choices=["inspect", "parity", "train", "evaluate"])
    # Đặt đường dẫn mặc định đến checkpoint YOLO gốc.
    parser.add_argument("--weights", default="runs/classify/runs/vision/drinks_smoke/weights/best.pt")
    # Đặt thư mục gốc mặc định của bộ ảnh đồ uống.
    parser.add_argument("--data", default="ai-service/datasets/drinks")
    # Đặt đường dẫn mặc định để lưu hoặc nạp đầu phân loại đã huấn luyện.
    parser.add_argument("--head", default="runs/yolo_lab/head_best.pt")
    # Chọn tập val hoặc test khi so sánh, mặc định dùng val.
    parser.add_argument("--split", choices=["val", "test"], default="val")
    # Nhận kích thước ảnh kiểu số nguyên, mặc định 224 pixel mỗi cạnh.
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=8)  # Nhận số ảnh tối đa mỗi lô, mặc định 8.
    # Nhận số lượt huấn luyện toàn bộ tập train, mặc định 5.
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.0003)  # Nhận tốc độ học dạng số thực, mặc định 0.0003.
    # Nhận giá trị khởi tạo bộ sinh số ngẫu nhiên, mặc định 42.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv")  # Nhận đường dẫn tệp CSV tùy chọn.
    args = parser.parse_args()  # Đọc đối số dòng lệnh và gom các giá trị vào args.
    # Kiểm tra kích thước ảnh, batch, số epoch và tốc độ học.
    if min(args.imgsz, args.batch, args.epochs) < 1 or args.lr <= 0:
        # Báo lỗi và thoát nếu có giá trị không dương.
        parser.error("imgsz, batch, epochs and lr must be positive.")
    if args.imgsz % 32:  # Kiểm tra phần dư khi chia kích thước ảnh cho 32.
        # Báo lỗi nếu kích thước ảnh không chia hết cho 32.
        parser.error("Use an image size divisible by 32, such as 224.")
    # Kiểm tra đường dẫn trọng số YOLO có trỏ đến một tệp tồn tại hay không.
    if not Path(args.weights).is_file():
        # Báo lỗi kèm đường dẫn khi không tìm thấy tệp trọng số.
        parser.error(f"Checkpoint not found: {args.weights}")
    torch.manual_seed(args.seed)  # Đặt seed cho PyTorch để có thể lặp lại chuỗi số ngẫu nhiên.
    # Chuẩn bị mô hình gốc và các thành phần dùng cho chế độ đã chọn.
    reference, backbone, head, names = load_models(args.weights)
    if args.mode == "inspect":  # Chọn nhánh xem cấu trúc khi mode là inspect.
        # In thông tin từng lớp bằng ảnh giả có kích thước yêu cầu.
        inspect_layers(reference, names, args.imgsz)
    elif args.mode == "train":  # Chọn nhánh huấn luyện khi mode là train.
        train(args, backbone, head, names)  # Huấn luyện và lưu đầu phân loại tốt nhất.
    else:  # Hai chế độ còn lại là parity và evaluate đều gọi hàm so sánh.
        # Bật kiểm tra tương đương cho parity, còn evaluate so sánh với đầu đã huấn luyện.
        compare(args, reference, backbone, head, names, parity=args.mode == "parity")


if __name__ == "__main__":  # Kiểm tra tệp được chạy trực tiếp bằng Python.
    main()  # Gọi main khi chạy tệp trực tiếp.

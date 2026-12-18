"""Đánh giá YOLO11 Manual và checkpoint Ultralytics trên toàn bộ tập Validation."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import torch
import torchvision
import ultralytics
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder
from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.data.utils import IMG_FORMATS

matplotlib.use("Agg")
from matplotlib import pyplot as plt

AI_DIR = Path(__file__).resolve().parents[2]
ROOT = AI_DIR.parent
sys.path.insert(0, str(AI_DIR / "models"))
from yolo11_manual import YOLO11Manual, count_parameters

LAB = ROOT / "runs/yolo_lab"
ATOL, RTOL = 1e-6, 1e-5
MODELS = ("original", "manual")
DISPLAY = {"original": "Ultralytics", "manual": "Manual"}
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/classify/runs/vision/drinks_smoke/weights/best.pt")
    parser.add_argument("--manual", type=Path, default=LAB / "yolo11_manual/yolo11_manual.pth")
    parser.add_argument("--data", type=Path, default=AI_DIR / "datasets/drinks", help="Thư mục chứa split val")
    parser.add_argument("--output", type=Path, default=LAB / "evaluate_manual")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda hoặc cuda:0")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3, help="Số lượt warm-up cho mỗi kích thước batch")
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.warmup) < 1:
        parser.error("imgsz, batch và warmup phải lớn hơn 0")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        args.device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if args.device.type not in {"cpu", "cuda"}:
        parser.error("Thiết bị phải là CPU hoặc CUDA")
    if args.device.type == "cuda" and (
        not torch.cuda.is_available()
        or (args.device.index is not None and args.device.index >= torch.cuda.device_count())
    ):
        parser.error(f"Không tìm thấy thiết bị {args.device}")
    for name in ("weights", "manual", "data", "output"):
        setattr(args, name, getattr(args, name).resolve())
    missing = [str(path) for path in (args.weights, args.manual) if not path.is_file()]
    if not (args.data / "val").is_dir():
        missing.append(str(args.data / "val"))
    if missing:
        parser.error("Thiếu dữ liệu đầu vào:\n" + "\n".join(missing))
    return args


def class_names(mapping):
    if isinstance(mapping, dict):
        mapping = {int(index): name for index, name in mapping.items()}
        if set(mapping) != set(range(len(mapping))):
            raise ValueError(f"Chỉ số class phải liên tục từ 0: {mapping}")
        mapping = [mapping[index] for index in range(len(mapping))]
    names = list(mapping)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError(f"Cần ít nhất hai tên class khác nhau: {names}")
    return names


def load_models_and_validation(args):
    yolo = YOLO(args.weights)
    if yolo.task != "classify" or len(yolo.model.model) != 11:
        raise ValueError(f"Cần checkpoint YOLO11 Classification gồm 10 lớp backbone và 1 head: {args.weights}")
    original = yolo.model.to(args.device).float().eval()
    manual = YOLO11Manual.load_manual(args.manual, device=args.device).float().eval()
    names = class_names(yolo.names)
    manual_names = class_names(manual.names)
    if manual_names != names or manual.num_classes != len(names):
        raise ValueError(f"Thứ tự class trong checkpoint khác nhau: Ultralytics={names}, Manual={manual_names}")

    # Dùng cùng danh sách định dạng và cách tìm ảnh của Ultralytics. Không tạo cache trong dataset.
    dataset = ImageFolder(args.data / "val", is_valid_file=lambda path: Path(path).suffix[1:].lower() in IMG_FORMATS)
    if set(dataset.classes) != set(names):
        raise ValueError(f"Class trong dataset khác checkpoint: dataset={dataset.classes}, checkpoint={names}")
    remap = [names.index(name) for name in dataset.classes]
    samples = [(Path(path), remap[index]) for path, index in dataset.samples]
    return {"original": original, "manual": manual}, names, dataset.class_to_idx, samples


def audit_checkpoints(models):
    original, manual = (models[name] for name in MODELS)
    parameter_counts = {}
    for name, backbone, head in (
        ("original", original.model[:10], original.model[10]),
        ("manual", manual.backbone, manual.head),
    ):
        parameter_counts[name] = {
            "backbone": count_parameters(backbone), "head": count_parameters(head),
            "total": count_parameters(models[name]),
        }

    # Đối chiếu trực tiếp checkpoint đã lưu, kể cả running_mean/var và cấu hình ngoài state_dict.
    state_differences = []
    bn_differences = []
    for index, (reference, custom) in enumerate(zip(original.model, [*manual.backbone.model, manual.head])):
        expected, actual = reference.state_dict(), custom.state_dict()
        for key in sorted(expected.keys() | actual.keys()):
            if key not in expected or key not in actual or not torch.equal(expected[key], actual[key]):
                state_differences.append(f"{index}.{key}")
        for key, module in custom.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                other = reference.get_submodule(key)
                if (other.eps, other.momentum) != (module.eps, module.momentum):
                    bn_differences.append(f"{index}.{key}")
    return {
        "parameters": parameter_counts,
        "different_state_entries": state_differences,
        "batch_norm_config_differences": bn_differences,
        "dropout": {"original": original.model[10].drop.p, "manual": manual.head.drop.p},
    }


def preprocess_reference(paths, transform, device):
    # Cùng trình đọc BGR và phép đổi RGB với ClassificationDataset của Ultralytics.
    tensors = []
    for path in paths:
        bgr = ClassificationDataset.imread(str(path))
        tensors.append(transform(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    return torch.stack(tensors).to(device)


def preprocess_manual(paths, transform):
    # Giữ quy trình PIL + Resize + CenterCrop + ToTensor của inspect_attention.py.
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
    return torch.stack(tensors)


def forward(model_name, model, inputs):
    output = model(inputs)
    if model_name == "manual":
        return torch.softmax(output, dim=1), output
    # Classify ở chế độ eval thường trả về tuple (xác suất, logits).
    if isinstance(output, (tuple, list)) and len(output) >= 2:
        return output[0], output[1]
    # Khi head chỉ trả xác suất, vẫn tính metrics và probability parity.
    return output, None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_summary(timings):
    # Mỗi mẫu là thời gian batch chia số ảnh thực tế của batch đó.
    return {
        "mean_ms": float(np.mean(timings)), "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def compare_tensors(actual, reference):
    delta = (actual - reference).abs().flatten(1)
    return {
        "max_delta": delta.amax(1).tolist(),
        "mean_delta": delta.mean(1).tolist(),
        "allclose_by_image": torch.isclose(actual, reference, atol=ATOL, rtol=RTOL).flatten(1).all(1).tolist(),
        "allclose": torch.allclose(actual, reference, atol=ATOL, rtol=RTOL),
    }


@torch.inference_mode()
def evaluate(args, models, samples, num_classes):
    reference_transform = classify_transforms(args.imgsz)
    manual_transform = transforms.Compose([
        transforms.Resize(args.imgsz), transforms.CenterCrop(args.imgsz), transforms.ToTensor(),
    ])
    timings = {name: [] for name in ("preprocessing", *MODELS)}
    outputs = {name: {"probs": [], "logits": []} for name in MODELS}
    preprocess_deltas = {"max_delta": [], "mean_delta": [], "allclose_by_image": [], "allclose": True}
    preprocess_label_matches = []
    warmed = set()
    for batch_index, start in enumerate(range(0, len(samples), args.batch)):
        paths = [path for path, _ in samples[start:start + args.batch]]
        batch_size = len(paths)
        if batch_size not in warmed:
            # Làm nóng từng kích thước, kể cả batch cuối ngắn hơn.
            warm_inputs = preprocess_reference(paths, reference_transform, args.device)
            for _ in range(args.warmup):
                for name in MODELS:
                    forward(name, models[name], warm_inputs)
            synchronize(args.device)
            warmed.add(batch_size)

        tick = perf_counter()
        inputs = preprocess_reference(paths, reference_transform, args.device)
        synchronize(args.device)
        timings["preprocessing"].extend([(perf_counter() - tick) * 1000 / batch_size] * batch_size)

        # Luân phiên thứ tự đo để hạn chế ảnh hưởng khi một mô hình luôn chạy trước.
        order = MODELS[::(-1 if batch_index % 2 else 1)]
        batch_outputs = {}
        for name in order:
            tick = perf_counter()
            batch_outputs[name] = forward(name, models[name], inputs)
            synchronize(args.device)
            timings[name].extend([(perf_counter() - tick) * 1000 / batch_size] * batch_size)

        for name, (probs, logits) in batch_outputs.items():
            if probs.shape != (batch_size, num_classes) or not torch.isfinite(probs).all():
                raise ValueError(f"Đầu ra xác suất {name} sai kích thước hoặc có giá trị không hữu hạn")
            outputs[name]["probs"].append(probs.cpu())
            if logits is not None:
                if logits.shape != probs.shape or not torch.isfinite(logits).all():
                    raise ValueError(f"Đầu ra logits {name} sai kích thước hoặc có giá trị không hữu hạn")
                outputs[name]["logits"].append(logits.cpu())

        # Đổi riêng đường đọc ảnh để đo ảnh hưởng preprocessing lên cùng một mô hình.
        manual_inputs = preprocess_manual(paths, manual_transform)
        reference_inputs = inputs.cpu()
        comparison = compare_tensors(manual_inputs, reference_inputs)
        for key in ("max_delta", "mean_delta", "allclose_by_image"):
            preprocess_deltas[key].extend(comparison[key])
        preprocess_deltas["allclose"] &= comparison["allclose"]
        original_probs = outputs["original"]["probs"][-1]
        manual_input_probs = original_probs
        if not torch.equal(manual_inputs, reference_inputs):
            manual_input_probs = forward("original", models["original"], manual_inputs.to(args.device))[0].cpu()
        preprocess_label_matches.extend((original_probs.argmax(1) == manual_input_probs.argmax(1)).tolist())

    outputs = {
        name: {key: torch.cat(batches) if batches else None for key, batches in values.items()}
        for name, values in outputs.items()
    }
    return outputs, {name: latency_summary(values) for name, values in timings.items()}, preprocess_deltas, preprocess_label_matches


def classification_metrics(actual, predicted, names):
    matrix = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    tp = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    # Precision/recall/F1 được ghi bằng 0 khi mẫu số bằng 0.
    precision = np.divide(tp, predicted_count, out=np.zeros(len(names)), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros(len(names)), where=support > 0)
    denominator = support + predicted_count
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(names)), where=denominator > 0)
    normalized = np.divide(matrix, support[:, None], out=np.zeros_like(matrix, dtype=float), where=support[:, None] > 0)
    return {
        "accuracy": float(tp.sum() / matrix.sum()), "correct": int(tp.sum()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
        "confusion_matrix": matrix.tolist(), "normalized_confusion_matrix": normalized.tolist(),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(names, precision, recall, f1, support)
        },
    }


def summarize_delta(values):
    if values is None:
        return None
    return {
        "max_absolute_delta": max(values["max_delta"]), "mean_absolute_delta": float(np.mean(values["mean_delta"])),
        "allclose": values["allclose"], "images_outside_tolerance": values["allclose_by_image"].count(False),
    }


def prediction_rows(samples, outputs, names, probability, logits, preprocess, preprocess_matches):
    rows = []
    rankings = {name: outputs[name]["probs"].sort(dim=1, descending=True, stable=True) for name in MODELS}
    for index, (path, label) in enumerate(samples):
        row = {"image": str(path), "actual": names[label]}
        for name in MODELS:
            ranked = rankings[name]
            prediction = int(ranked.indices[index, 0])
            row.update({
                f"{name}_predicted": names[prediction], f"{name}_correct": prediction == label,
                f"{name}_confidence": ranked.values[index, 0].item(),
                f"{name}_top2": names[int(ranked.indices[index, 1])],
                f"{name}_top1_top2_delta": (ranked.values[index, 0] - ranked.values[index, 1]).item(),
            })
            for class_index, class_name in enumerate(names):
                row[f"{name}_prob_{class_name}"] = outputs[name]["probs"][index, class_index].item()
        row["same_predicted_label"] = row["original_predicted"] == row["manual_predicted"]
        for key, comparison in (("probability", probability), ("logits", logits), ("preprocessing", preprocess)):
            row[f"{key}_max_delta"] = comparison["max_delta"][index] if comparison else None
            row[f"{key}_mean_delta"] = comparison["mean_delta"][index] if comparison else None
            row[f"{key}_allclose"] = comparison["allclose_by_image"][index] if comparison else None
        row["preprocessing_same_predicted_label"] = preprocess_matches[index]
        rows.append(row)
    return sorted(rows, key=lambda row: (
        all(row[f"{name}_correct"] for name in MODELS),
        -max((row[f"{name}_confidence"] for name in MODELS if not row[f"{name}_correct"]), default=0),
        row["image"],
    ))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output, summary, rows):
    write_csv(output / "evaluation_results.csv", rows)
    metrics_rows = []
    lines = []
    for name in MODELS:
        scores = summary["metrics"][name]
        metrics_rows.append({"model": name, **{key: scores[key] for key in METRICS}, "correct": scores["correct"]})
        lines += [DISPLAY[name], f"{'Class':<18}{'Precision':>11}{'Recall':>11}{'F1':>11}{'Support':>10}"]
        for cls, values in scores["per_class"].items():
            lines.append(f"{cls:<18}{values['precision']:11.4f}{values['recall']:11.4f}{values['f1']:11.4f}{values['support']:10d}")
        lines.append(f"{'Macro avg':<18}{scores['macro_precision']:11.4f}{scores['macro_recall']:11.4f}{scores['macro_f1']:11.4f}{len(rows):10d}")
        lines.append(f"Accuracy: {scores['accuracy']:.4%} ({scores['correct']}/{len(rows)}) | Weighted F1: {scores['weighted_f1']:.4f}")
        wrong = summary["wrong_predictions"][name]
        lines.append(f"Số ảnh dự đoán sai: {len(wrong)}" if wrong else "Không có ảnh dự đoán sai.")
        for row in wrong:
            lines.append(f"  {row['image']} | {row['actual']} → {row['predicted']} | confidence={row['confidence']:.4f} | top1-top2={row['top1_top2_delta']:.4f}")
        lines.append("")
    write_csv(output / "metrics_summary.csv", metrics_rows)
    (output / "classification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_plot(fig, output, filename):
    fig.savefig(output / filename, dpi=150)
    plt.close(fig)


def plot_confusion(output, metrics, names, normalized):
    key = "normalized_confusion_matrix" if normalized else "confusion_matrix"
    maximum = 1 if normalized else max(np.max(metrics[name][key]) for name in MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for name, ax in zip(MODELS, axes):
        matrix = metrics[name][key]
        image = ax.imshow(matrix, vmin=0, vmax=maximum, cmap="Blues")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.0%}" if normalized else str(value), ha="center", va="center",
                        color="white" if value > maximum * 0.55 else "black")
        ax.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names,
               xlabel="Dự đoán", ylabel="Thực tế", title=DISPLAY[name])
        ax.tick_params(axis="x", labelrotation=30)
    fig.colorbar(image, ax=axes, shrink=0.8)
    filename = "02_normalized_confusion_matrix.png" if normalized else "01_confusion_matrix.png"
    save_plot(fig, output, filename)


def plot_wrong(output, rows):
    wrong = [row for row in rows if not all(row[f"{name}_correct"] for name in MODELS)]
    # Hiển thị tối đa 12 ảnh có confidence sai cao nhất. CSV và JSON chứa toàn bộ.
    shown = wrong[:12]
    columns = min(3, len(shown)) or 1
    height = (len(shown) + columns - 1) // columns or 1
    fig, axes = plt.subplots(height, columns, figsize=(4 * columns, 3.5 * height), squeeze=False, layout="constrained")
    fig.suptitle(f"Ảnh dự đoán sai ({len(shown)}/{len(wrong)})")
    for ax in axes.flat:
        ax.axis("off")
    if not shown:
        axes[0, 0].text(0.5, 0.5, "Không có ảnh dự đoán sai", ha="center", va="center")
    for row, ax in zip(shown, axes.flat):
        with Image.open(row["image"]) as image:
            ax.imshow(image.convert("RGB"))
        labels = [f"{DISPLAY[name]}: {row[f'{name}_predicted']} ({row[f'{name}_confidence']:.1%})" for name in MODELS]
        ax.set_title("\n".join([f"Thực tế: {row['actual']}", *labels]), fontsize=9)
    save_plot(fig, output, "05_wrong_predictions.png")


def plot_reports(output, summary, rows, names):
    metrics = summary["metrics"]
    for normalized in (False, True):
        plot_confusion(output, metrics, names, normalized)
    x = np.arange(len(METRICS))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for offset, name in zip((-0.19, 0.19), MODELS):
        ax.bar(x + offset, [metrics[name][key] for key in METRICS], 0.38, label=DISPLAY[name])
    ax.set(xticks=x, xticklabels=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"], ylim=(0, 1))
    ax.legend()
    save_plot(fig, output, "03_metrics_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained")
    for name, ax in zip(MODELS, axes):
        ax.hist([[row[f"{name}_confidence"] for row in rows if row[f"{name}_correct"] == correct]
                 for correct in (True, False)], bins=np.linspace(0, 1, 11), stacked=True, label=["Đúng", "Sai"])
        ax.set(xlabel="Confidence Top 1", title=DISPLAY[name])
        ax.legend()
    axes[0].set_ylabel("Số ảnh")
    save_plot(fig, output, "04_confidence_distribution.png")
    plot_wrong(output, rows)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    x = np.arange(3)
    for offset, name in zip((-0.25, 0, 0.25), ("preprocessing", *MODELS)):
        values = summary["latency"][name]
        ax.bar(x + offset, [values[key] for key in ("mean_ms", "median_ms", "p95_ms")], 0.25,
               label=DISPLAY.get(name, "Tiền xử lý chung"))
    ax.set(xticks=x, xticklabels=["Trung bình", "Median", "P95"], ylabel="ms/ảnh")
    ax.legend()
    save_plot(fig, output, "06_inference_time.png")


def print_summary(summary, output):
    print(f"\nValidation | {summary['images']} ảnh | {summary['device']} | batch={summary['batch']}")
    for name in MODELS:
        scores = summary["metrics"][name]
        print(f"{DISPLAY[name]:12} Accuracy {scores['accuracy']:.2%} ({scores['correct']}/{summary['images']})"
              f" | Macro P/R/F1 {scores['macro_precision']:.4f}/{scores['macro_recall']:.4f}/{scores['macro_f1']:.4f}"
              f" | Weighted F1 {scores['weighted_f1']:.4f}")
    parity = summary["parity"]
    print(f"Trùng nhãn: {parity['same_label_count']}/{summary['images']} ({parity['same_label_percentage']:.2f}%)"
          f" | Khác nhãn: {parity['different_label_count']}")
    for name in ("probability", "logits"):
        values = parity[name]
        if values is None:
            print(f"{name}: không có đầu ra để đối chiếu")
        else:
            print(f"{name}: max={values['max_absolute_delta']:.6g}, mean={values['mean_absolute_delta']:.6g}, allclose={values['allclose']}")
    prep = summary["preprocessing"]
    print(f"Tiền xử lý PIL/OpenCV: max={prep['max_absolute_delta']:.6g}, mean={prep['mean_absolute_delta']:.6g},"
          f" allclose={prep['allclose']}, số ảnh đổi nhãn={prep['different_label_count']}")
    for name, latency in summary["latency"].items():
        print(f"{DISPLAY.get(name, 'Tiền xử lý'):12} {latency['mean_ms']:.3f} / {latency['median_ms']:.3f} / {latency['p95_ms']:.3f} ms/ảnh (mean / median / P95)")
    print(f"Kết quả: {output}")


def main():
    args = parse_args()
    models, names, dataset_mapping, samples = load_models_and_validation(args)
    checkpoint_audit = audit_checkpoints(models)
    outputs, latency, preprocess, preprocess_matches = evaluate(args, models, samples, len(names))
    probability = compare_tensors(outputs["manual"]["probs"], outputs["original"]["probs"])
    logits = None
    if all(outputs[name]["logits"] is not None for name in MODELS):
        logits = compare_tensors(outputs["manual"]["logits"], outputs["original"]["logits"])
    rows = prediction_rows(samples, outputs, names, probability, logits, preprocess, preprocess_matches)
    same = sum(row["same_predicted_label"] for row in rows)
    actual = [label for _, label in samples]
    summary = {
        "validation_path": str(args.data / "val"), "weights_path": str(args.weights), "manual_path": str(args.manual),
        "images": len(samples), "class_mapping": dict(enumerate(names)), "dataset_class_to_idx": dataset_mapping,
        "device": str(args.device), "batch": args.batch, "image_size": args.imgsz, "warmup_batches_per_shape": args.warmup,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "ultralytics": ultralytics.__version__, "opencv": cv2.__version__},
        "torch_cpu_threads": torch.get_num_threads(), "checkpoint_audit": checkpoint_audit,
        "metrics": {name: classification_metrics(actual, outputs[name]["probs"].argmax(1).tolist(), names) for name in MODELS},
        "parity": {
            "atol": ATOL, "rtol": RTOL, "same_label_count": same, "same_label_percentage": 100 * same / len(rows),
            "different_label_count": len(rows) - same, "probability": summarize_delta(probability), "logits": summarize_delta(logits),
        },
        "preprocessing": {
            "reference": "Ultralytics Validation BGR decode → RGB → classify_transforms",
            "manual": "PIL RGB → Resize → CenterCrop → ToTensor",
            **summarize_delta(preprocess), "different_label_count": preprocess_matches.count(False),
        },
        "latency": latency,
        "latency_definition": "Milliseconds per image, derived from synchronized batch time / actual batch size. "
                              "Preprocessing includes decoding, transforms, stacking and transfer. Inference includes softmax.",
        "wrong_predictions": {
            name: [
                {"image": row["image"], "actual": row["actual"],
                 **{key: row[f"{name}_{key}"] for key in ("predicted", "confidence", "top2", "top1_top2_delta")},
                 "probabilities": {cls: row[f"{name}_prob_{cls}"] for cls in names}}
                for row in sorted(rows, key=lambda row: -row[f"{name}_confidence"]) if not row[f"{name}_correct"]
            ] for name in MODELS
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_reports(args.output, summary, rows)
    plot_reports(args.output, summary, rows, names)
    print_summary(summary, args.output)


if __name__ == "__main__":
    main()

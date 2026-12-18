"""Huấn luyện YOLO11Manual bằng PyTorch và chọn checkpoint trên Validation."""

import argparse
import json
import math
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
from torch import nn

from dataset_manual import audit_data, make_datasets, make_loaders, plot_data
from evaluate_manual import AI_DIR, LAB, class_names, classification_metrics, save_plot, write_csv
from yolo11_manual import YOLO11Manual, count_parameters

matplotlib.use("Agg")
from matplotlib import pyplot as plt

PRETRAINED = AI_DIR / "yolo11n-cls.pt"
MANUAL = LAB / "yolo11_manual/yolo11_manual.pth"
DEFAULTS = {
    "mode": "head", "data": str(AI_DIR / "datasets/drinks"), "epochs": 30, "batch_size": 8,
    "image_size": 224, "weight_decay": 0.0001, "patience": 7, "lr_patience": 2,
    "grad_clip": 1.0, "seed": 42, "num_workers": 0, "unfreeze_layers": 2, "amp": False,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("head", "finetune", "scratch"))
    parser.add_argument("--data", type=Path, help="Thư mục chứa train, val và test nếu có")
    parser.add_argument("--weights", type=Path, help="Checkpoint khởi tạo: .pt hoặc Manual .pth cho head, Manual .pth cho finetune")
    parser.add_argument("--output", type=Path, default=LAB / "train_manual")
    parser.add_argument("--name", help="Tên thực nghiệm mới. Bỏ trống để dùng thời điểm hiện tại")
    parser.add_argument("--resume", type=Path, help="Checkpoint từ train_manual.py. Resume ghi vào thư mục thực nghiệm mới")
    parser.add_argument("--device", help="auto, cpu, cuda hoặc cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="Training mixed precision trên CUDA")
    for flag in ("epochs", "batch-size", "image-size", "patience", "lr-patience", "seed", "num-workers", "unfreeze-layers"):
        parser.add_argument(f"--{flag}", type=int, help="Tổng số epoch, tính cả epoch đã hoàn thành" if flag == "epochs" else None)
    for flag in ("head-lr", "backbone-lr", "weight-decay", "dropout", "grad-clip"):
        parser.add_argument(f"--{flag}", type=float)
    args = parser.parse_args()
    requested = vars(args)
    tunables = {*DEFAULTS, "weights", "head_lr", "backbone_lr", "dropout", "device"}
    try:
        if args.resume:
            args.resume = args.resume.resolve(strict=True)
            resumed = torch.load(args.resume, weights_only=True, map_location="cpu")
            if resumed.get("training_format") != 1:
                raise ValueError("--resume cần checkpoint training của train_manual.py. Dùng --weights để khởi tạo từ checkpoint Manual")
            config = dict(resumed["config"])
            for key in tunables - {"epochs", "device"}:
                value = requested[key]
                if isinstance(value, Path):
                    value = str(value.resolve())
                if value is not None and value != config[key]:
                    raise ValueError(f"Resume giữ nguyên --{key.replace('_', '-')}. Dùng --weights để bắt đầu lượt training khác")
            config["epochs"] = args.epochs if args.epochs is not None else config["epochs"]
            config["device"] = args.device or config["device"]
            config["resume_from"] = str(args.resume)
            if config["epochs"] <= resumed["epoch"]:
                raise ValueError(f"--epochs phải lớn hơn epoch đã hoàn thành ({resumed['epoch']})")
        else:
            resumed = None
            config = DEFAULTS | {key: requested[key] for key in tunables if requested[key] is not None}
            mode = config["mode"]
            config.setdefault("head_lr", 0.0001 if mode == "finetune" else 0.001)
            config.setdefault("backbone_lr", 0.00001 if mode == "finetune" else config["head_lr"])
            config.setdefault("dropout", None if mode == "finetune" else 0.2)
            config.setdefault("device", "auto")
            config.setdefault("weights", {"head": PRETRAINED, "finetune": MANUAL, "scratch": None}[mode])
            config["resume_from"] = None
        config["data"] = str(Path(config["data"]).resolve())
        weights = config["weights"]
        if config["mode"] == "scratch" and weights is not None:
            raise ValueError("Mode scratch chỉ dùng khởi tạo ngẫu nhiên. Bỏ --weights")
        if weights is not None:
            config["weights"] = str(Path(weights).resolve())
            if not resumed and not Path(config["weights"]).is_file():
                raise ValueError(f"Thiếu checkpoint {config['weights']}. Chỉ định tệp có sẵn bằng --weights")
            formats = {"head": {".pt", ".pth"}, "finetune": {".pth"}}[config["mode"]]
            if Path(config["weights"]).suffix.lower() not in formats:
                raise ValueError(f"Định dạng checkpoint không tương thích với mode {config['mode']}: {config['weights']}")
        for key in ("epochs", "batch_size", "patience"):
            if config[key] < 1:
                raise ValueError(f"--{key.replace('_', '-')} phải lớn hơn 0")
        if config["image_size"] < 64 or config["image_size"] % 32:
            raise ValueError("--image-size cần là bội số của 32 và từ 64 để BatchNorm chạy với batch cuối một ảnh")
        if min(config["num_workers"], config["lr_patience"]) < 0 or not 0 <= config["seed"] < 2**32:
            raise ValueError("Kiểm tra num-workers, lr-patience và seed")
        for key in ("head_lr", "backbone_lr", "grad_clip", "weight_decay"):
            if not math.isfinite(config[key]) or config[key] < 0 or (config[key] == 0 and key != "weight_decay"):
                raise ValueError(f"Giá trị --{key.replace('_', '-')} không hợp lệ")
        if config["mode"] == "finetune":
            if not 1 <= config["unfreeze_layers"] <= 10 or config["backbone_lr"] >= config["head_lr"]:
                raise ValueError("Finetune cần 1–10 layer mở khóa và backbone-lr nhỏ hơn head-lr")
        if config["dropout"] is not None and not 0 <= config["dropout"] < 1:
            raise ValueError("--dropout phải nằm trong [0, 1)")
        device_name = config["device"]
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Thiết bị không khả dụng: {device}")
        if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"Thiết bị không khả dụng: {device}")
        if config["amp"] and device.type != "cuda":
            raise ValueError("--amp cần CUDA")
        config["device"] = str(device)
        name = args.name or f"{config['mode']}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        if not re.fullmatch(r"[\w-]+", name):
            raise ValueError("--name chỉ dùng chữ, số, gạch ngang hoặc gạch dưới")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    return config, resumed, args.output.resolve() / name, device


def seed_experiment(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_model(config, names):
    mode = config["mode"]
    resume_from = config["resume_from"]
    path = Path(config["weights"]) if config["weights"] else None
    if resume_from or mode == "finetune":
        model = YOLO11Manual.load_manual(resume_from or path)
        if class_names(model.names) != names or model.num_classes != len(names):
            raise ValueError(f"Mapping checkpoint {model.names} khác dataset {names}")
        if not resume_from and config["dropout"] is not None:
            model.head.drop.p = config["dropout"]
        source = {"type": "manual_checkpoint", "path": str(path)}
    else:
        model = YOLO11Manual(num_classes=len(names), dropout=config["dropout"])
        source = {"type": "random_initialization"}
        if mode == "head":
            if path.suffix.lower() == ".pth":
                reference = YOLO11Manual.load_manual(path)
                model.backbone = reference.backbone
                source_names = class_names(reference.names)
                source = {"type": "same_task_warm_start" if set(source_names) == set(names) else "manual_backbone",
                          "path": str(path), "source_classes": source_names}
            else:
                from ultralytics import YOLO

                yolo = YOLO(path)
                if yolo.task != "classify" or len(yolo.model.model) != 11:
                    raise ValueError(f"Checkpoint không có cấu trúc YOLO11 Classification mong đợi: {path}")
                metadata = (yolo.ckpt.get("train_args") or {}).get("data")
                imagenet = len(yolo.names) == 1000 and metadata and "imagenet" in str(metadata).lower()
                same_task = set(yolo.names.values()) == set(names)
                source = {"type": "imagenet_pretrained" if imagenet else "same_task_warm_start" if same_task else "external_backbone",
                          "path": str(path), "source_classes": len(yolo.names), "source_training_data": metadata}
                # Chỉ chuyển 10 layer backbone. Head mới được giữ nguyên khởi tạo ngẫu nhiên.
                model.backbone.load_from_yolo(yolo.model.float().eval())
    model.names = dict(enumerate(names))
    if not resume_from:
        config["initialization"] = source
        config["dropout"] = model.head.drop.p
    return model


def configure_optimizer(model, config):
    layers = model.backbone.model
    mode = config["mode"]
    frozen_count = {"head": len(layers), "finetune": len(layers) - config["unfreeze_layers"], "scratch": 0}[mode]
    frozen = list(layers[:frozen_count])
    for layer in frozen:
        layer.requires_grad_(False)
    groups = [{"params": model.head.parameters(), "lr": config["head_lr"], "name": "head"}]
    backbone = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": config["backbone_lr"], "name": "backbone"})
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    return optimizer, frozen


def snapshot_frozen(frozen):
    return {f"{index}.{key}": value.detach().cpu().clone()
            for index, layer in enumerate(frozen) for key, value in layer.state_dict().items()}


def check_frozen(frozen, initial):
    current = snapshot_frozen(frozen)
    if current.keys() != initial.keys() or any(not torch.equal(value, current[key]) for key, value in initial.items()):
        raise RuntimeError("Trọng số hoặc buffer BatchNorm của layer đã freeze thay đổi")


def train_epoch(model, loader, criterion, optimizer, scaler, frozen, config, device):
    model.train()
    # model.train() đổi trạng thái toàn cây. Đặt lại eval để BatchNorm đã freeze giữ running statistics.
    if config["mode"] == "head":
        model.backbone.eval()
    else:
        for layer in frozen:
            layer.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    actual, predicted, norms = [], [], []
    total_loss = 0.0
    first_step_changed = None
    skipped_steps = 0
    for images, labels in loader:
        images, labels = (tensor.to(device, non_blocking=True) for tensor in (images, labels))
        if images.shape != (labels.numel(), 3, config["image_size"], config["image_size"]):
            raise ValueError(f"Kích thước batch không đúng: {tuple(images.shape)}")

        # Xóa gradient cũ. Forward sinh raw logits để CrossEntropyLoss tự tính log-softmax.
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            logits = model(images)
            if logits.shape != (labels.numel(), model.num_classes):
                raise ValueError(f"Kích thước logits không đúng: {tuple(logits.shape)}")
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Train loss không hữu hạn")

        # Backward tính gradient. Với AMP, bỏ hệ số scale trước khi cắt chuẩn gradient.
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if not any(parameter.grad is not None for parameter in model.head.parameters()):
            raise RuntimeError("Không tính được gradient cho Classification Head")
        norm = nn.utils.clip_grad_norm_(trainable, config["grad_clip"], error_if_nonfinite=not scaler.is_enabled()).item()
        previous = model.head.linear.weight.detach().clone() if first_step_changed is None else None

        # AdamW dùng gradient đã cắt để thực hiện một bước cập nhật trọng số.
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if math.isfinite(norm):
            norms.append(norm)
            if previous is not None:
                first_step_changed = not torch.equal(previous, model.head.linear.weight)
        else:
            skipped_steps += 1
        total_loss += loss.item() * labels.numel()
        actual.extend(labels.tolist())
        predicted.extend(logits.detach().argmax(1).tolist())
    if not norms:
        raise RuntimeError("Không có optimizer step với gradient hữu hạn")
    scores = classification_metrics(actual, predicted, list(model.names.values()))
    return total_loss / len(actual), scores, float(np.mean(norms)), first_step_changed, skipped_steps


@torch.inference_mode()
def validate(model, loader, criterion, device):
    model.eval()
    actual, predicted = [], []
    total_loss = 0.0
    probe_logits = None
    for images, labels in loader:
        images, labels = (tensor.to(device, non_blocking=True) for tensor in (images, labels))
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Validation loss không hữu hạn")
        if probe_logits is None:
            probe_logits = logits.cpu()
        total_loss += loss.item() * labels.numel()
        actual.extend(labels.tolist())
        predicted.extend(logits.argmax(1).tolist())
    return total_loss / len(actual), classification_metrics(actual, predicted, list(model.names.values())), probe_logits


def rng_state(generator, device):
    numpy_rng = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
        "torch": torch.get_rng_state(), "train_loader": generator.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    algorithm, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.array(values, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["train_loader"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.inference_mode()
def verify_reload(path, checkpoint, loader, device):
    images, _ = next(iter(loader))
    restored = YOLO11Manual.load_manual(path, device=device)
    logits = restored(images.to(device)).cpu()
    expected = checkpoint["probe_logits"]
    torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
    if not torch.equal(logits.argmax(1), expected.argmax(1)):
        raise RuntimeError(f"Nhãn dự đoán đổi sau khi nạp {path}")
    return {"same_labels": True, "max_logits_error": (logits - expected).abs().max().item()}


def write_results(output, history, best, last, names):
    write_csv(output / "training_history.csv", history)
    metrics = best["validation"]
    lines = [f"Validation · best epoch {best['epoch']}",
             f"{'Lớp':<16}{'Precision':>11}{'Recall':>11}{'F1':>11}{'Support':>10}"]
    for name, scores in metrics["per_class"].items():
        lines.append(f"{name:<16}{scores['precision']:11.4f}{scores['recall']:11.4f}{scores['f1']:11.4f}{scores['support']:10d}")
    lines.extend([
        f"Accuracy {metrics['accuracy']:.4%} | Loss {best['val_loss']:.6f} | Weighted F1 {metrics['weighted_f1']:.4f}",
        f"Macro Precision {metrics['macro_precision']:.4f} | Macro Recall {metrics['macro_recall']:.4f} | Macro F1 {metrics['macro_f1']:.4f}",
        f"Epoch cuối: {last['epoch']}",
    ])
    (output / "classification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    epochs = [row["epoch"] for row in history]
    for filename, key, ylabel in (("03_training_loss.png", "loss", "Cross entropy"),
                                  ("04_training_accuracy.png", "accuracy", "Accuracy"),
                                  ("05_training_f1.png", "macro_f1", "Macro F1")):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for split, label in (("train", "Train"), ("val", "Validation")):
            ax.plot(epochs, [row[f"{split}_{key}"] for row in history], marker="o", label=label)
        ax.axvline(best["epoch"], color="gray", ls="--", label="Best epoch")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        save_plot(fig, output, filename)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for key, label in (("head_lr", "Head"), ("backbone_lr", "Backbone")):
        if history[0][key] is not None:
            ax.plot(epochs, [row[key] for row in history], marker="o", label=label)
    ax.set(xlabel="Epoch", ylabel="Learning rate", yscale="log")
    ax.legend()
    save_plot(fig, output, "06_learning_rate.png")

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    chart = ax.imshow(matrix, cmap="Blues", vmin=0)
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "black")
    ax.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names,
           xlabel="Dự đoán", ylabel="Thực tế", title=f"Validation · epoch {best['epoch']}")
    fig.colorbar(chart, ax=ax)
    save_plot(fig, output, "07_confusion_matrix.png")


def main():
    config, resumed, output, device = parse_args()
    seed_experiment(config["seed"], device)
    root = Path(config["data"])
    datasets = make_datasets(root, config["image_size"])
    audit = audit_data(root, datasets)
    if audit["invalid_images"]:
        raise ValueError("Ảnh không đọc được:\n" + json.dumps(audit["invalid_images"], ensure_ascii=False, indent=2))
    if resumed and resumed["data_manifest_sha256"] != audit["manifest_sha256"]:
        raise ValueError("Dataset thay đổi từ checkpoint. Dùng --weights để bắt đầu thực nghiệm mới")
    if any(groups for split in audit["cross_split_duplicates"].values() for groups in split.values()):
        print("Phát hiện dấu hiệu trùng giữa các split. Xem cross_split_duplicates trong training_config.json.")
    close_count = sum(map(len, audit["close_capture_candidates"].values()))
    if close_count:
        print(f"Có {close_count} ảnh cần rà soát do được chụp gần thời điểm ảnh cùng lớp ở split khác. Xem close_capture_candidates.")

    names = datasets["train"].classes
    model = load_model(config, names).to(device)
    loaders, generator = make_loaders(datasets, config["batch_size"], config["num_workers"], device.type == "cuda", config["seed"])
    optimizer, frozen = configure_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=config["lr_patience"], threshold=0)
    scaler = torch.amp.GradScaler(device.type, enabled=config["amp"])
    criterion = nn.CrossEntropyLoss()
    frozen_initial = snapshot_frozen(frozen)
    history = []
    best = None
    without_improvement = 0
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        scaler.load_state_dict(resumed["scaler"])
        history = list(resumed["history"])
        best = resumed.get("best_checkpoint", resumed)
        without_improvement = resumed["epochs_without_improvement"]

    output.mkdir(parents=True, exist_ok=False)
    plot_data(output, datasets, audit, config["batch_size"], config["seed"])
    parameters = {
        "total": count_parameters(model), "head_trainable": sum(p.numel() for p in model.head.parameters() if p.requires_grad),
        "backbone_trainable": sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
    }
    parameters["trainable"] = parameters["head_trainable"] + parameters["backbone_trainable"]
    config_report = {**config, "dataset_audit": audit, "parameters": parameters,
                     "frozen_layer_indices": list(range(len(frozen))), "python": sys.version.split()[0],
                     "pytorch": str(torch.__version__), "torch_threads": torch.get_num_threads()}
    (output / "training_config.json").write_text(json.dumps(config_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if resumed:
        restore_rng(resumed["rng"], generator, device)
        save_checkpoint(output / "best_manual.pth", best)

    print(f"\n{config['mode']} | {device} | tham số train {parameters['trainable']:,}/{parameters['total']:,} | {output}")
    print(f"Khởi tạo: {config['initialization']}")
    print(f"{'Epoch':>5} {'Train loss':>11} {'Val loss':>10} {'Train acc':>10} {'Val acc':>9} {'Val P/R/F1 (macro)':>22} {'LR head/backbone':>19} {'Grad norm':>10} {'Giây':>8}")
    stop_reason = "epoch_limit"
    start_epoch = resumed["epoch"] + 1 if resumed else 1
    for epoch in range(start_epoch, config["epochs"] + 1):
        start = perf_counter()
        learning_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        train_loss, train_scores, grad_norm, head_changed, skipped = train_epoch(
            model, loaders["train"], criterion, optimizer, scaler, frozen, config, device,
        )
        check_frozen(frozen, frozen_initial)
        val_loss, validation, probe_logits = validate(model, loaders["val"], criterion, device)
        f1 = validation["macro_f1"]
        scheduler.step(f1)
        improved = best is None or (f1, -val_loss) > (best["validation"]["macro_f1"], -best["val_loss"])
        without_improvement = 0 if improved else without_improvement + 1
        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "train_accuracy": train_scores["accuracy"],
            "val_accuracy": validation["accuracy"], "train_macro_precision": train_scores["macro_precision"],
            "train_macro_recall": train_scores["macro_recall"], "train_macro_f1": train_scores["macro_f1"],
            "val_macro_precision": validation["macro_precision"], "val_macro_recall": validation["macro_recall"],
            "val_macro_f1": f1, "head_lr": learning_rates["head"], "backbone_lr": learning_rates.get("backbone"),
            "mean_grad_norm_before_clip": grad_norm, "first_head_optimizer_step_changed": head_changed,
            "amp_skipped_steps": skipped, "frozen_tensor_count": len(frozen_initial), "epoch_seconds": perf_counter() - start,
        }
        history.append(row)
        last = {
            **model.checkpoint_state(config["image_size"]), "training_format": 1, "config": dict(config), "epoch": epoch,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(generator, device), "history": list(history), "validation": validation, "val_loss": val_loss,
            "probe_logits": probe_logits, "epochs_without_improvement": without_improvement,
            "data_manifest_sha256": audit["manifest_sha256"],
        }
        if improved:
            save_checkpoint(output / "best_manual.pth", last)
            # Đọc bản chụp trên CPU để các bước optimizer tiếp theo không sửa tensor của best epoch.
            best = torch.load(output / "best_manual.pth", weights_only=True, map_location="cpu")
        save_checkpoint(output / "last_manual.pth", {**last, "best_checkpoint": best})
        write_csv(output / "training_history.csv", history)
        backbone_lr = f"{learning_rates['backbone']:.2g}" if "backbone" in learning_rates else "—"
        print(f"{epoch:5d} {train_loss:11.4f} {val_loss:10.4f} {train_scores['accuracy']:10.2%} {validation['accuracy']:9.2%}"
              f" {validation['macro_precision']:7.4f}/{validation['macro_recall']:.4f}/{f1:.4f}"
              f" {learning_rates['head']:10.2g}/{backbone_lr:<8} {grad_norm:10.4f} {row['epoch_seconds']:8.2f}", flush=True)
        if without_improvement >= config["patience"]:
            stop_reason = "early_stopping"
            break

    verification = {
        "best": verify_reload(output / "best_manual.pth", best, loaders["val"], device),
        "last": verify_reload(output / "last_manual.pth", last, loaders["val"], device),
    }
    write_results(output, history, best, last, names)
    summary = {
        "best_epoch": best["epoch"], "best_val_loss": best["val_loss"], "best_validation": best["validation"],
        "last_epoch": last["epoch"], "last_epoch_metrics": history[-1], "reason_stopped": stop_reason,
        "parameters": parameters, "frozen_parameters_and_buffers_unchanged": True if frozen else None,
        "frozen_state_tensors_checked": len(frozen_initial), "checkpoint_reload": verification,
        "resume_from": config["resume_from"], "first_epoch_this_run": start_epoch,
    }
    (output / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch {best['epoch']} | Validation Macro F1 {best['validation']['macro_f1']:.4f} | Reload PASS | {output}")


if __name__ == "__main__":
    main()

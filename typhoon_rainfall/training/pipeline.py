"""Training workflow for the research model (PyTorch).

本檔案把 notebook 中原本分散的訓練流程集中成可重複呼叫的函數。
它負責建立模型、loss/metrics、DataLoader，執行訓練迴圈並輸出訓練歷程；
模型本身與資料讀取規則則分別交給其他模組。

行為對照原本的 Keras 版本：
- checkpoint 監看 `val__RMSE`，只存最佳權重（`*_val_min_RMSE.pt`）。
- EarlyStopping 監看 `val_loss`，patience 15，提前停止時還原最佳權重。
- history 欄位名稱維持 `loss`、`_RMSE`、`val__RMSE` 等，CSV 與圖表格式不變。
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from typhoon_rainfall.config import ProjectConfig
from typhoon_rainfall.data.contracts import (
    DatasetPaths,
    InputModes,
    SamplePair,
    compute_input_shape,
    parse_annotation_file,
)
from typhoon_rainfall.data.dataset import build_dataset_paths, load_sample
from typhoon_rainfall.inference.checkpoints import preferred_checkpoint_path
from typhoon_rainfall.models.factory import build_model
from typhoon_rainfall.models.weights import save_weights, select_device
from typhoon_rainfall.training.losses import build_loss
from typhoon_rainfall.training.metrics import default_metrics
from typhoon_rainfall.visualization.plotting import save_training_history_plot

ADAM_EPSILON = 1e-7  # Keras Adam 預設 epsilon
EARLY_STOPPING_PATIENCE = 15


class RainfallDataset(Dataset):
    """Torch dataset returning `(input NCHW float32, labels HW int64)`."""

    def __init__(
        self,
        pairs: Sequence[SamplePair],
        dataset_paths: DatasetPaths,
        split: str,
        input_modes: InputModes,
        num_classes: int,
    ) -> None:
        self.pairs = list(pairs)
        self.dataset_paths = dataset_paths
        self.split = split
        self.input_modes = input_modes
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        sample = load_sample(
            dataset_paths=self.dataset_paths,
            split=self.split,
            pair=self.pairs[index],
            input_modes=self.input_modes,
            num_classes=self.num_classes,
        )
        inputs = torch.from_numpy(np.ascontiguousarray(sample.merged_input.transpose(2, 0, 1)))
        labels = torch.from_numpy(sample.target_labels.astype(np.int64))
        return inputs, labels


def run_training(config: ProjectConfig):
    """Run the full training flow using a ProjectConfig.

    回傳 dict 是為了讓 notebook 或測試可以拿到 history、模型物件、
    checkpoint 與輸出檔路徑。CLI 使用時通常不需要讀取回傳值。
    """

    dataset_paths = build_dataset_paths(config.data)
    input_modes = InputModes.from_data_config(config.data)
    input_shape = compute_input_shape(config.data.image_size, input_modes)
    num_classes = config.model.num_classes

    train_pairs = parse_annotation_file(config.data.train_list_dir() / "train.txt")
    val_pairs = parse_annotation_file(config.data.train_list_dir() / "val.txt")

    device = select_device()
    print(f"Training on device: {device}")
    model = build_model(
        name=config.model.name,
        input_shape=input_shape,
        num_classes=num_classes,
    ).to(device)
    loss_fn = build_loss(use_focal_loss=config.train.use_focal_loss, num_classes=num_classes)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.train.learning_rate, eps=ADAM_EPSILON
    )
    metrics = default_metrics()

    config.train.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.train.logs_dir.mkdir(parents=True, exist_ok=True)
    config.train.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = preferred_checkpoint_path(
        checkpoint_dir=config.train.checkpoint_dir,
        model_name=config.model.name,
    )

    train_loader = DataLoader(
        RainfallDataset(train_pairs, dataset_paths, "train", input_modes, num_classes),
        batch_size=config.train.batch_size,
        shuffle=True,
        drop_last=len(train_pairs) >= config.train.batch_size,
    )
    val_loader = DataLoader(
        RainfallDataset(val_pairs, dataset_paths, "val", input_modes, num_classes),
        batch_size=config.train.validation_batch_size,
        shuffle=False,
    )

    writer = _tensorboard_writer(config.train.logs_dir)
    history: Dict[str, List[float]] = {}
    best_rmse = float("inf")
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(config.train.epochs):
        train_logs = _run_epoch(model, train_loader, loss_fn, metrics, num_classes, device, optimizer)
        val_logs = _run_epoch(model, val_loader, loss_fn, metrics, num_classes, device, None)
        epoch_logs = dict(train_logs)
        epoch_logs.update({f"val_{key}": value for key, value in val_logs.items()})
        for key, value in epoch_logs.items():
            history.setdefault(key, []).append(value)
            if writer is not None:
                writer.add_scalar(key, value, epoch)
        print(
            f"Epoch {epoch + 1}/{config.train.epochs} "
            + " - ".join(f"{key}: {value:.4f}" for key, value in epoch_logs.items())
        )

        if epoch_logs["val__RMSE"] < best_rmse:
            print(
                f"val__RMSE improved from {best_rmse:.5f} to {epoch_logs['val__RMSE']:.5f}, "
                f"saving model to {checkpoint_path}"
            )
            best_rmse = epoch_logs["val__RMSE"]
            save_weights(model, checkpoint_path)

        if epoch_logs["val_loss"] < best_val_loss:
            best_val_loss = epoch_logs["val_loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Epoch {epoch + 1}: early stopping, restoring best val_loss weights")
                if best_state is not None:
                    model.load_state_dict(best_state)
                break

    if writer is not None:
        writer.close()

    history_csv_path = (
        config.train.output_dir
        / f"model_history_t2t+{config.data.shift}_{config.data.interval}_{config.model.name}.csv"
    )
    history_png_path = history_csv_path.with_suffix(".png")
    history_rows = export_history(history)
    save_history_csv(history_rows, history_csv_path)
    save_training_history_plot(history_rows, history_png_path)
    return {
        "history": history,
        "model": model,
        "history_csv": history_csv_path,
        "history_png": history_png_path,
        "checkpoint_path": checkpoint_path,
    }


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    metrics: Sequence[Callable],
    num_classes: int,
    device: torch.device,
    optimizer,
) -> Dict[str, float]:
    """Train (when optimizer is given) or evaluate for one epoch.

    Returns sample-weighted epoch averages, like Keras' epoch logs.
    """
    training = optimizer is not None
    model.train(training)
    totals: Dict[str, float] = {}
    seen = 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            batch = inputs.shape[0]
            values = {"loss": float(loss.detach())}
            with torch.no_grad():
                probabilities = torch.softmax(logits.detach(), dim=1)
                one_hot = F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float()
                for metric in metrics:
                    values[metric.__name__] = float(metric(one_hot, probabilities))
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value * batch
            seen += batch
    return {key: value / max(seen, 1) for key, value in totals.items()}


def _tensorboard_writer(logs_dir: Path):
    """Return a TensorBoard SummaryWriter when tensorboard is installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(log_dir=str(logs_dir))


def export_history(history_dict):
    """Convert a `{metric: [per-epoch values]}` dict into rows for CSV writing."""
    epochs = len(next(iter(history_dict.values()), []))
    rows = []
    for epoch_index in range(epochs):
        row = {"epoch": epoch_index}
        for key, values in history_dict.items():
            row[key] = values[epoch_index]
        rows.append(row)
    return rows


def save_history_csv(rows, output_path: Path) -> None:
    """Save training history rows as UTF-8 CSV."""
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

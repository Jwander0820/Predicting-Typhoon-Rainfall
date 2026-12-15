"""Segmentation metrics used during training (PyTorch).

The metric names intentionally mirror the historical notebook names because
the checkpoint rule monitors `val__RMSE` and history CSV columns use them.
Each closure takes ``(y_true, y_pred)`` = (one-hot targets, softmax
probabilities) in NCHW layout and returns a scalar tensor.
"""

from __future__ import annotations

import torch

SMOOTH = 1.0
LAND_PIXELS = 4700  # 論文本島格點數；RMSE 分母沿用原始定義


def Iou_score(smooth: float = SMOOTH, threhold: float = 0.5):
    """Return mean IoU-style score over all classes."""
    del threhold

    def _Iou_score(y_true, y_pred):
        intersection = (y_true * y_pred).sum(dim=(2, 3))
        union = (y_true + y_pred).sum(dim=(2, 3)) - intersection
        return ((intersection + smooth) / (union + smooth)).mean()

    return _Iou_score


def f_score(beta: float = 1.0, smooth: float = SMOOTH, threhold: float = 0.5):
    """Return macro F-score/Dice-style metric over predicted probability maps."""
    del threhold

    def _f_score(y_true, y_pred):
        tp = (y_true * y_pred).sum(dim=(2, 3))
        fp = y_pred.sum(dim=(2, 3)) - tp
        fn = y_true.sum(dim=(2, 3)) - tp
        score = ((1 + beta**2) * tp + smooth) / (
            (1 + beta**2) * tp + beta**2 * fn + fp + smooth
        )
        return score.mean()

    return _f_score


def precision(smooth: float = SMOOTH, threhold: float = 0.5):
    """Return precision metric closure."""
    del threhold

    def metric_precision(y_true, y_pred):
        tp = (y_true * y_pred).sum(dim=(2, 3))
        fp = y_pred.sum(dim=(2, 3)) - tp
        return ((tp + smooth) / (tp + fp + smooth)).mean()

    return metric_precision


def recall(smooth: float = SMOOTH, threhold: float = 0.5):
    """Return recall metric closure."""
    del threhold

    def metric_recall(y_true, y_pred):
        tp = (y_true * y_pred).sum(dim=(2, 3))
        fn = y_true.sum(dim=(2, 3)) - tp
        return ((tp + smooth) / (tp + fn + smooth)).mean()

    return metric_recall


def categorical_accuracy():
    """Keras CategoricalAccuracy equivalent, named `acc` as in training history."""
    def acc(y_true, y_pred):
        return (y_true.argmax(dim=1) == y_pred.argmax(dim=1)).float().mean()

    return acc


def mean_RMSE(smooth: float = SMOOTH, threhold: float = 0.5):
    """Return RMSE computed from argmax label maps."""
    del smooth, threhold

    def _RMSE(y_true, y_pred):
        pred_labels = y_pred.argmax(dim=1)
        true_labels = y_true.argmax(dim=1)
        squared = ((pred_labels - true_labels) ** 2).sum(dim=(1, 2)).double()
        return (squared / LAND_PIXELS).sqrt().mean()

    return _RMSE


def blank_RMSE(smooth: float = SMOOTH, threhold: float = 0.5):
    """Return baseline RMSE against an all-blank prediction."""
    del smooth, threhold

    def _blank(y_true, y_pred):
        del y_pred
        true_labels = y_true.argmax(dim=1)
        return ((true_labels**2).sum(dim=(1, 2)).double() / LAND_PIXELS).sqrt().mean()

    _blank.__name__ = "_blank"
    return _blank


def default_metrics():
    """Return the standard metric list used by training."""
    return [
        Iou_score(),
        f_score(),
        precision(),
        recall(),
        categorical_accuracy(),
        mean_RMSE(),
        blank_RMSE(),
    ]

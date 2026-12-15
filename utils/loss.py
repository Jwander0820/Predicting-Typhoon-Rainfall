"""Compatibility exports for historical loss function imports (PyTorch)."""

import torch

from typhoon_rainfall.training.losses import (  # noqa: F401
    EPSILON,
    build_loss,
    cross_entropy_loss as CE,
    dice_loss_with_ce as dice_loss_with_CE,
    multi_category_focal_loss as multi_category_focal_loss1,
)


def focal_loss(gamma=1.0, alpha=0.25):
    """Legacy focal loss entrypoint kept for old notebooks."""
    return multi_category_focal_loss2(gamma=gamma, alpha=alpha)


def multi_category_focal_loss2(gamma=2.0, alpha=0.25):
    """Alternative focal loss variant; takes (one-hot, probabilities) in NCHW."""

    def _focal(y_true, y_pred):
        y_true_local = y_true.float()
        y_pred_local = y_pred.clamp(EPSILON, 1.0 - EPSILON)
        alpha_t = y_true_local * alpha + (1 - y_true_local) * (1 - alpha)
        y_t = y_true_local * y_pred_local + (1 - y_true_local) * (1 - y_pred_local)
        ce = -torch.log(y_t)
        weight = torch.pow(1.0 - y_t, gamma)
        return (weight * ce * alpha_t).mean()

    _focal.__name__ = "multi_category_focal_loss2"
    return _focal

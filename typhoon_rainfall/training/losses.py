"""Loss functions used by the rainfall segmentation models (PyTorch).

Legacy closures keep the notebook-era names and take
``(y_true, y_pred)`` = (one-hot targets, softmax probabilities), both in
NCHW layout. :func:`build_loss` returns the training objective, which takes
``(logits, labels)`` with integer labels of shape (N, H, W).
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

EPSILON = 1e-7  # tf.keras.backend.epsilon()


def dice_loss_with_ce(beta: float = 1.0, smooth: float = 1e-5):
    """Return a combined categorical cross-entropy and Dice loss function."""
    def _dice_loss_with_ce(y_true, y_pred):
        y_pred_local = y_pred.clamp(EPSILON, 1.0 - EPSILON)
        ce_loss = (-y_true * torch.log(y_pred_local)).sum(dim=1).mean()

        tp = (y_true * y_pred_local).sum(dim=(0, 2, 3))
        fp = y_pred_local.sum(dim=(0, 2, 3)) - tp
        fn = y_true.sum(dim=(0, 2, 3)) - tp

        score = ((1 + beta**2) * tp + smooth) / (
            (1 + beta**2) * tp + beta**2 * fn + fp + smooth
        )
        return ce_loss + (1 - score.mean())

    _dice_loss_with_ce.__name__ = "dice_loss_with_CE"
    return _dice_loss_with_ce


def cross_entropy_loss():
    """Return the custom cross-entropy closure kept for legacy imports."""
    def _ce(y_true, y_pred):
        y_pred_local = y_pred.clamp(EPSILON, 1.0 - EPSILON)
        return (-y_true * torch.log(y_pred_local)).sum(dim=1).mean()

    _ce.__name__ = "CE"
    return _ce


def multi_category_focal_loss(alpha, gamma: float = 2.0):
    """Return the multi-class focal loss used in earlier experiments.

    ``alpha`` is one weight per class (the original passed ``[[1], [2], ...]``).
    """
    alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32).reshape(-1)

    def _focal(y_true, y_pred):
        y_true_local = y_true.float()
        y_pred_local = y_pred.clamp(EPSILON, 1.0 - EPSILON)
        y_t = y_true_local * y_pred_local + (1 - y_true_local) * (1 - y_pred_local)
        ce = -torch.log(y_t)
        weight = torch.pow(1.0 - y_t, gamma)
        # Keras: matmul over the class axis with an (C, 1) alpha column.
        focal = torch.einsum("nchw,c->nhw", weight * ce, alpha_tensor.to(y_pred.device))
        return focal.mean()

    _focal.__name__ = "multi_category_focal_loss1"
    return _focal


def build_loss(use_focal_loss: bool, num_classes: int):
    """Return the training objective ``loss(logits, labels)``.

    Without focal loss this is categorical cross-entropy, computed from
    logits for numerical stability (Keras used softmax + clipped log).
    """
    if use_focal_loss:
        focal = multi_category_focal_loss(alpha=[index + 1 for index in range(num_classes)], gamma=2.0)

        def _objective(logits, labels):
            probabilities = torch.softmax(logits, dim=1)
            one_hot = F.one_hot(labels.long(), num_classes).permute(0, 3, 1, 2).float()
            return focal(one_hot, probabilities)

        _objective.__name__ = focal.__name__
        return _objective

    def _categorical_crossentropy(logits, labels):
        return F.cross_entropy(logits, labels.long())

    _categorical_crossentropy.__name__ = "categorical_crossentropy"
    return _categorical_crossentropy

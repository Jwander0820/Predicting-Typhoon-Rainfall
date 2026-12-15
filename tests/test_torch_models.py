"""PyTorch model, weight and conversion tests (no TensorFlow needed)."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nets.layers import Conv2dSame, avg_pool_same, same_padding
from nets.pspnet import pspnet
from typhoon_rainfall.models.factory import SUPPORTED_MODELS, build_model
from typhoon_rainfall.models.keras_import import convert_keras_h5, keras_layer_entries
from typhoon_rainfall.models.weights import load_state_dict, load_weights, save_weights
from typhoon_rainfall.training.losses import build_loss, multi_category_focal_loss
from typhoon_rainfall.training.metrics import default_metrics
from typhoon_rainfall_realtime.training import sparse_focal_loss

# Trainable parameter counts reported by the original Keras models (128x128x9, 101 classes).
KERAS_PARAMETERS = {"Unet3": 2483173, "Unet4": 10742757, "Unet5": 24901093,
                    "Unet6": 74451429, "FCN8": 141654574}


def write_keras_h5(model, path):
    """Write ``model``'s weights in Keras HDF5 layout (inverse of the converter)."""
    import h5py

    counters = {}
    prefixes = {"conv": "conv2d", "transpose": "conv2d_transpose", "bn": "batch_normalization"}
    with h5py.File(path, "w") as file:
        names = []
        for name, kind, module in keras_layer_entries(model):
            if name is None:
                index = counters.get(kind, 0)
                counters[kind] = index + 1
                name = prefixes[kind] + (f"_{index}" if index else "")
            weights = {}
            if kind == "bn":
                weights = {"gamma": module.weight, "beta": module.bias,
                           "moving_mean": module.running_mean, "moving_variance": module.running_var}
            elif kind == "depthwise":
                weights = {"depthwise_kernel": module.weight.permute(2, 3, 0, 1)}
            else:
                weights = {"kernel": module.weight.permute(2, 3, 1, 0)}
            if kind != "bn" and module.bias is not None:
                weights["bias"] = module.bias
            group = file.create_group(name)
            group.attrs["weight_names"] = [f"{name}/{key}:0" for key in weights]
            for key, value in weights.items():
                group.create_dataset(f"{name}/{key}:0", data=value.detach().numpy())
            names.append(name)
        file.attrs["layer_names"] = names


class LayerTests(unittest.TestCase):
    def test_tensorflow_same_padding_puts_extra_cell_after(self):
        self.assertEqual(same_padding((7, 7), 3, 2, 1), (1, 1, 1, 1))
        self.assertEqual(same_padding((8, 8), 3, 2, 1), (0, 1, 0, 1))
        self.assertEqual(same_padding((8, 8), 2, 1, 1), (0, 1, 0, 1))

    def test_same_convolution_keeps_size_and_average_pool_ignores_padding(self):
        conv = Conv2dSame(2, 3, 3, stride=2)
        self.assertEqual(tuple(conv(torch.zeros(1, 2, 9, 9)).shape), (1, 3, 5, 5))
        pooled = avg_pool_same(torch.ones(1, 1, 5, 5), 2, 2)
        torch.testing.assert_close(pooled, torch.ones(1, 1, 3, 3))


class ModelTests(unittest.TestCase):
    def test_every_model_returns_logits_for_nine_channel_input(self):
        inputs = torch.rand(1, 9, 128, 128)
        for name in SUPPORTED_MODELS:
            with self.subTest(model=name):
                model = build_model(name, (128, 128, 9), 101).eval()
                with torch.inference_mode():
                    output = model(inputs)
                self.assertEqual(tuple(output.shape), (1, 101, 128, 128))
                if name in KERAS_PARAMETERS:
                    self.assertEqual(sum(p.numel() for p in model.parameters()), KERAS_PARAMETERS[name])

    def test_weights_round_trip_and_keras_files_are_rejected_with_help(self):
        model = build_model("Unet3", (128, 128, 9), 101)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_weights(model, Path(temporary) / "Unet3_val_min_RMSE.pt")
            self.assertFalse(any(Path(temporary).glob("*.pending*")))
            other = load_weights(build_model("Unet3", (128, 128, 9), 101), path)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(other.state_dict()[key], value)
            legacy = Path(temporary) / "old.h5"
            legacy.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "convert_keras_h5"):
                load_state_dict(legacy)


@unittest.skipUnless(importlib.util.find_spec("h5py"), "h5py is optional; install it to test .h5 conversion")
class KerasConversionTests(unittest.TestCase):
    def assert_converts(self, factory):
        torch.manual_seed(0)
        source = factory().eval()
        with torch.no_grad():
            for module in source.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.running_mean.uniform_(-0.5, 0.5)
                    module.running_var.uniform_(0.5, 1.5)
                    module.weight.uniform_(0.5, 1.5)
                    module.bias.uniform_(-0.5, 0.5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.h5"
            write_keras_h5(source, path)
            torch.manual_seed(1)
            target = convert_keras_h5(factory(), path).eval()
        inputs = torch.rand(2, 9, 64, 64)
        with torch.inference_mode():
            expected, actual = source(inputs), target(inputs)
        if isinstance(expected, tuple):
            for left, right in zip(expected, actual):
                torch.testing.assert_close(left, right)
        else:
            torch.testing.assert_close(expected, actual)

    def test_unet_fcn_and_pspnet_layouts_convert(self):
        for name in ("Unet3", "Unet5", "FCN8"):
            with self.subTest(model=name):
                self.assert_converts(lambda: build_model(name, (64, 64, 9), 7))
        for backbone, aux in (("resnet50", False), ("mobilenet", True)):
            with self.subTest(backbone=backbone):
                self.assert_converts(lambda: pspnet((64, 64, 9), 7, backbone=backbone, aux_branch=aux))

    def test_missing_or_extra_keras_layers_are_rejected(self):
        source = build_model("Unet3", (64, 64, 9), 7)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.h5"
            write_keras_h5(source, path)
            with self.assertRaisesRegex(ValueError, "Shape mismatch"):
                convert_keras_h5(build_model("Unet3", (64, 64, 4), 7), path)
            import h5py
            with h5py.File(path, "a") as file:
                group = file.create_group("extra_dense")
                group.attrs["weight_names"] = ["extra_dense/kernel:0"]
                group.create_dataset("extra_dense/kernel:0", data=np.zeros((2, 2)))
                file.attrs["layer_names"] = list(file.attrs["layer_names"]) + ["extra_dense"]
            with self.assertRaisesRegex(ValueError, "not used"):
                convert_keras_h5(build_model("Unet3", (64, 64, 9), 7), path)


class LossAndMetricTests(unittest.TestCase):
    def test_cross_entropy_and_focal_objectives_follow_keras_formulas(self):
        logits = torch.randn(2, 4, 3, 3)
        labels = torch.randint(0, 4, (2, 3, 3))
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(labels, 4).permute(0, 3, 1, 2).float()
        expected_ce = (-one_hot * probabilities.clamp(1e-7, 1 - 1e-7).log()).sum(1).mean()
        torch.testing.assert_close(build_loss(False, 4)(logits, labels), expected_ce)
        alpha = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_t = one_hot * probabilities + (1 - one_hot) * (1 - probabilities)
        expected_focal = (((1 - y_t) ** 2 * -y_t.log()) * alpha.view(1, 4, 1, 1)).sum(1).mean()
        torch.testing.assert_close(build_loss(True, 4)(logits, labels), expected_focal)
        torch.testing.assert_close(multi_category_focal_loss([[1], [2], [3], [4]])(one_hot, probabilities),
                                   expected_focal)

    def test_metric_names_match_history_columns(self):
        names = [metric.__name__ for metric in default_metrics()]
        self.assertEqual(names, ["_Iou_score", "_f_score", "metric_precision", "metric_recall",
                                 "acc", "_RMSE", "_blank"])
        labels = torch.zeros(1, 4, 4, dtype=torch.long)
        labels[0, 0, 0] = 47
        one_hot = F.one_hot(labels, 101).permute(0, 3, 1, 2).float()
        metrics = {metric.__name__: metric for metric in default_metrics()}
        self.assertAlmostEqual(float(metrics["_blank"](one_hot, one_hot)), np.sqrt(47 ** 2 / 4700))
        self.assertEqual(float(metrics["_RMSE"](one_hot, one_hot)), 0)
        self.assertEqual(float(metrics["acc"](one_hot, one_hot)), 1)

    def test_realtime_sparse_focal_loss_weights_by_label(self):
        logits = torch.zeros(1, 3, 1, 2)
        labels = torch.tensor([[[0, 2]]])
        loss = sparse_focal_loss(logits, labels)
        base = (2 / 3) ** 2 * -np.log(1 / 3)
        torch.testing.assert_close(loss, torch.tensor([[[base, 3 * base]]], dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()

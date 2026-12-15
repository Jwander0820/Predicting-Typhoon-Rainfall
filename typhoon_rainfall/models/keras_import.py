"""Convert Keras HDF5 weights from the TensorFlow era into PyTorch.

只依賴 h5py、numpy、torch，不需要安裝 TensorFlow。

Keras layers are matched by name. Layers that the original code named
explicitly (``block1_conv1``, ``res2a_branch2a``, ``Conv_BN``...) map
directly; auto-named layers (``conv2d_3``, ``batch_normalization_1``,
``conv2d_transpose_2``) map in creation order, which Keras encodes in the
numeric suffix. Every tensor shape is checked, and every Keras weight and
every PyTorch tensor must be used exactly once.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from nets.FCN8 import FCN8Net
from nets.mobilenetv2 import MobileNetV2Encoder
from nets.pspnet import PSPNet
from nets.resnet50 import ConvBlock, IdentityBlock, ResNet50Encoder
from nets.unet import UNet

# Keras auto-name prefixes per layer kind
AUTO_PREFIX = {"conv": "conv2d", "transpose": "conv2d_transpose", "bn": "batch_normalization"}

Entry = Tuple[Optional[str], str, nn.Module]  # (keras name or None for auto, kind, module)


def _kind(module: nn.Module) -> str:
    if isinstance(module, nn.ConvTranspose2d):
        return "transpose"
    if isinstance(module, nn.BatchNorm2d):
        return "bn"
    if isinstance(module, nn.Conv2d):
        return "depthwise" if module.groups > 1 else "conv"
    raise TypeError(f"Unsupported module {type(module).__name__}")


def _resnet_entries(encoder: ResNet50Encoder) -> Iterator[Entry]:
    for name in ("conv1", "conv2", "conv3"):
        yield name, "conv", getattr(encoder, name)
        yield "bn_" + name, "bn", getattr(encoder, "bn_" + name)
    for stage in (2, 3, 4, 5):
        for index, block in enumerate(getattr(encoder, f"stage{stage}")):
            letter = "abcdef"[index]
            parts = ["2a", "2b", "2c"] + (["1"] if isinstance(block, ConvBlock) else [])
            for part in parts:
                yield f"res{stage}{letter}_branch{part}", "conv", getattr(block, "conv" + part)
                yield f"bn{stage}{letter}_branch{part}", "bn", getattr(block, "bn" + part)


def _mobilenet_entries(encoder: MobileNetV2Encoder) -> Iterator[Entry]:
    yield "Conv", "conv", encoder.Conv
    yield "Conv_BN", "bn", encoder.Conv_BN
    for block_id, block in enumerate(encoder.blocks):
        prefix = f"expanded_conv_{block_id}_" if block_id else "expanded_conv_"
        if block.has_expand:
            yield prefix + "expand", "conv", block.expand
            yield prefix + "expand_BN", "bn", block.expand_BN
        yield prefix + "depthwise", "depthwise", block.depthwise
        yield prefix + "depthwise_BN", "bn", block.depthwise_BN
        yield prefix + "project", "conv", block.project
        yield prefix + "project_BN", "bn", block.project_BN


def keras_layer_entries(model: nn.Module) -> List[Entry]:
    """List every weighted module with its Keras name, in Keras creation order."""
    if isinstance(model, UNet):
        entries = [(name, "conv", module) for name, module in model.encoder.named_children()]
        for first, second in model.decoder:
            entries += [(None, "conv", first), (None, "conv", second)]
        return entries + [(None, "conv", model.classifier)]
    if isinstance(model, FCN8Net):
        entries = [(name, "conv", module) for name, module in model.named_children()
                   if name.startswith("block")]
        return entries + [("conv6", "conv", model.conv6), ("conv7", "conv", model.conv7),
                          (None, "transpose", model.conv7_up4), ("pool4_11", "conv", model.pool4_11),
                          (None, "transpose", model.pool4_up2), ("pool3_11", "conv", model.pool3_11),
                          (None, "transpose", model.output_up8)]
    if isinstance(model, PSPNet):
        backbone = model.backbone
        entries = list(_resnet_entries(backbone) if isinstance(backbone, ResNet50Encoder)
                       else _mobilenet_entries(backbone))
        for block in model.pool_blocks:
            entries += [(None, "conv", block.conv), (None, "bn", block.bn)]
        entries += [(None, "conv", model.conv), (None, "bn", model.bn), (None, "conv", model.classifier)]
        if model.aux_branch:
            entries += [("branch_conv1", "conv", model.branch_conv1),
                        ("branch_batchnor1", "bn", model.branch_batchnor1),
                        ("branch_conv2", "conv", model.branch_conv2)]
        return entries
    raise TypeError(f"No Keras name mapping for {type(model).__name__}")


def read_keras_h5(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Return {layer name: {weight suffix: array}} from a Keras HDF5 weights/model file."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError(
            "Converting Keras .h5 weights needs h5py, which is not in requirement.txt: "
            "python -m pip install h5py (no Python 3.15 wheel yet; use Python 3.14 or "
            "earlier, or build it from source against the HDF5 library)."
        ) from error

    layers: Dict[str, Dict[str, np.ndarray]] = {}
    with h5py.File(path, "r") as file:
        group = file["model_weights"] if "model_weights" in file else file
        if "layer_names" not in group.attrs:
            raise ValueError(f"{path} is not a Keras HDF5 weights file")
        for raw_name in group.attrs["layer_names"]:
            name = raw_name.decode() if isinstance(raw_name, bytes) else raw_name
            weights = {}
            for raw_weight in group[name].attrs.get("weight_names", []):
                weight = raw_weight.decode() if isinstance(raw_weight, bytes) else raw_weight
                suffix = weight.split("/")[-1].split(":")[0]
                weights[suffix] = np.asarray(group[name][weight])
            if weights:
                layers[name] = weights
    return layers


def _auto_index(name: str, prefix: str) -> Optional[int]:
    match = re.fullmatch(re.escape(prefix) + r"(?:_(\d+))?", name)
    if match is None:
        return None
    return int(match.group(1)) if match.group(1) else 0


def _convert(kind: str, weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    if kind == "conv":
        tensors = {"weight": weights["kernel"].transpose(3, 2, 0, 1)}
    elif kind == "depthwise":
        tensors = {"weight": weights["depthwise_kernel"].transpose(2, 3, 0, 1)}
    elif kind == "transpose":
        # Keras (kh, kw, out, in) -> PyTorch (in, out, kh, kw); kernels are not flipped.
        tensors = {"weight": weights["kernel"].transpose(3, 2, 0, 1)}
    elif kind == "bn":
        tensors = {"weight": weights["gamma"], "bias": weights["beta"],
                   "running_mean": weights["moving_mean"], "running_var": weights["moving_variance"]}
    else:  # pragma: no cover
        raise ValueError(kind)
    if "bias" in weights and kind != "bn":
        tensors["bias"] = weights["bias"]
    return tensors


def keras_state_dict(model: nn.Module, h5_path: Path) -> Dict[str, torch.Tensor]:
    """Build a PyTorch state_dict for ``model`` from Keras HDF5 weights."""
    layers = read_keras_h5(Path(h5_path))
    entries = keras_layer_entries(model)
    explicit = {name for name, _, _ in entries if name is not None}
    auto_queues: Dict[str, List[str]] = {}
    for kind, prefix in AUTO_PREFIX.items():
        names = [(index, name) for name in layers if name not in explicit
                 for index in [_auto_index(name, prefix)] if index is not None]
        auto_queues[kind] = [name for _, name in sorted(names)]
    module_names = {module: name for name, module in model.named_modules()}
    state: Dict[str, torch.Tensor] = {}
    used = set()
    for keras_name, kind, module in entries:
        if keras_name is None:
            queue = auto_queues.get(kind, [])
            if not queue:
                raise ValueError(f"Keras file has too few auto-named {kind} layers")
            keras_name = queue.pop(0)
        if keras_name not in layers:
            raise ValueError(f"Keras layer {keras_name!r} not found in {h5_path}")
        used.add(keras_name)
        prefix = module_names[module]
        for key, array in _convert(kind, layers[keras_name]).items():
            target = getattr(module, key)
            if tuple(target.shape) != array.shape:
                raise ValueError(f"Shape mismatch for {keras_name} -> {prefix}.{key}: "
                                 f"Keras {array.shape}, PyTorch {tuple(target.shape)}")
            state[f"{prefix}.{key}"] = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    unused = sorted(set(layers) - used)
    if unused:
        raise ValueError(f"Keras layers not used by {type(model).__name__}: {unused}")
    for name, value in model.state_dict().items():
        if name.endswith("num_batches_tracked"):
            state[name] = value.clone()
    missing = sorted(set(model.state_dict()) - set(state))
    if missing:
        raise ValueError(f"PyTorch tensors without Keras weights: {missing}")
    return state


def convert_keras_h5(model: nn.Module, h5_path: Path) -> nn.Module:
    """Load Keras HDF5 weights into ``model`` (strict)."""
    model.load_state_dict(keras_state_dict(model, h5_path), strict=True)
    return model

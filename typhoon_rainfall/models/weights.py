"""Save/load PyTorch checkpoints and pick the compute device.

Checkpoints are plain ``state_dict`` files (``.pt``) loaded with
``weights_only=True``, so loading never executes pickled code. Training
provenance lives in the sibling ``.metadata.json`` file, as before.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

PathLike = Union[str, Path]
KERAS_SUFFIXES = (".h5", ".hdf5", ".keras")


def select_device(preferred: Optional[str] = None) -> torch.device:
    """Use ``preferred`` or ``TYPHOON_RAINFALL_DEVICE``; otherwise CUDA, MPS, then CPU."""
    preferred = preferred or os.environ.get("TYPHOON_RAINFALL_DEVICE")
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_state_dict(path: PathLike) -> dict:
    """Read a ``.pt`` state_dict safely; explain how to convert Keras files."""
    path = Path(path)
    if path.suffix.lower() in KERAS_SUFFIXES:
        raise ValueError(
            f"{path} is a Keras/TensorFlow weight file. Convert it first: "
            f"python tools/convert_keras_h5.py --model <name> {path} {path.with_suffix('.pt')}"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path} is not a PyTorch state_dict checkpoint")
    return state


def load_weights(model: torch.nn.Module, path: PathLike) -> torch.nn.Module:
    """Load weights strictly: every tensor must match the architecture."""
    model.load_state_dict(load_state_dict(path), strict=True)
    return model


def save_weights(model: torch.nn.Module, path: PathLike) -> Path:
    """Write a CPU state_dict atomically (temporary file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".pending" + path.suffix)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)
    return path


def to_model_input(batch: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert NHWC float arrays from the data pipeline into an NCHW tensor."""
    array = np.asarray(batch, dtype=np.float32)
    if array.ndim == 3:
        array = array[np.newaxis]
    return torch.from_numpy(np.ascontiguousarray(array.transpose(0, 3, 1, 2))).to(device)

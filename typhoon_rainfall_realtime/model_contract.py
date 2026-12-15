"""Check trained input/output channels before collecting live observations."""

import hashlib
from pathlib import Path


def checkpoint_channels(path):
    """Read convolution weight shapes from a PyTorch state_dict checkpoint.

    Weights are listed in module registration order, so the first convolution
    gives the input channels and the final 1x1 classifier gives the classes.
    Keras ``.h5`` files are rejected with a pointer to the conversion tool.
    """
    from typhoon_rainfall.models.weights import load_state_dict

    kernels = [tuple(tensor.shape) for name, tensor in load_state_dict(path).items()
               if name.endswith("weight") and tensor.ndim == 4]
    if not kernels or kernels[-1][2:] != (1, 1):
        raise ValueError("Checkpoint has no supported convolutional input/output kernels")
    return {"input_channels": kernels[0][1], "num_classes": kernels[-1][0],
            "convolution_layers": len(kernels), "size_bytes": Path(path).stat().st_size}


def validate_checkpoint(path, input_shape, num_classes):
    details = checkpoint_channels(path)
    if details["input_channels"] != input_shape[-1] or details["num_classes"] != num_classes:
        raise ValueError(
            "Checkpoint contract mismatch: weights accept "
            f"{details['input_channels']} channels / {details['num_classes']} classes, "
            f"configuration requires {input_shape[-1]} channels / {num_classes} classes. "
            "Use matching trained weights; changing modality flags does not convert a model."
        )
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    details["sha256"] = digest.hexdigest()
    return details

"""Convert TensorFlow-era Keras HDF5 weights into a PyTorch checkpoint.

只需要 h5py、numpy、torch，不需要安裝 TensorFlow。例如把 v1.0-tensorflow
tag 的隨附權重轉成本專案使用的 .pt：

    python tools/convert_keras_h5.py --model Unet3 --input-shape 128 128 9 \
        --num-classes 101 old/Unet3_val_min_RMSE.h5 checkpoint/Unet3_val_min_RMSE.pt

所有層依名稱對應並檢查形狀；Keras 權重與 PyTorch 參數都必須一一用到，
否則中止，不會產生半套權重。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nets.pspnet import pspnet  # noqa: E402
from typhoon_rainfall.models.factory import SUPPORTED_MODELS, build_model  # noqa: E402
from typhoon_rainfall.models.keras_import import convert_keras_h5  # noqa: E402
from typhoon_rainfall.models.weights import save_weights  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Keras .h5 weights")
    parser.add_argument("target", type=Path, help="PyTorch .pt output")
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--input-shape", type=int, nargs=3, default=(128, 128, 9),
                        metavar=("HEIGHT", "WIDTH", "CHANNELS"))
    parser.add_argument("--num-classes", type=int, default=101)
    parser.add_argument("--backbone", choices=("resnet50", "mobilenet"), default="resnet50",
                        help="pspnet only")
    parser.add_argument("--downsample-factor", type=int, choices=(8, 16), default=8, help="pspnet only")
    parser.add_argument("--aux-branch", action="store_true", help="pspnet only")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.target.exists() and not args.overwrite:
        parser.error(f"{args.target} exists; pass --overwrite to replace it")
    if args.model == "pspnet":
        model = pspnet(args.input_shape, args.num_classes, args.downsample_factor,
                       args.backbone, args.aux_branch)
    else:
        model = build_model(args.model, args.input_shape, args.num_classes)
    convert_keras_h5(model, args.source)
    save_weights(model, args.target)
    print(json.dumps({"source": str(args.source), "source_sha256": sha256(args.source),
                      "target": str(args.target), "target_sha256": sha256(args.target),
                      "model": args.model, "input_shape": list(args.input_shape),
                      "num_classes": args.num_classes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

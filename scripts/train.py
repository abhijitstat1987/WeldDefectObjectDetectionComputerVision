"""
train.py
=================
STEP 4 of the pipeline -- "Model Training" block.

Runs INSIDE a SageMaker Training container (also works locally).

Dispatches to a ModelAdapter based on the `MODEL_NAME` (or legacy `--arch`)
hyperparameter. The same entry point therefore trains any of:
    * yolov8n / yolov8s / yolov8m    (Ultralytics)
    * fasterrcnn_r50 / retinanet_r50 (torchvision)

Channels that SageMaker mounts into the container
--------------------------------------------------
    SM_CHANNEL_TRAINING -> /opt/ml/input/data/training   (processed dataset)
    SM_CHANNEL_CONFIG   -> /opt/ml/input/data/config     (data.yaml)
    SM_MODEL_DIR        -> /opt/ml/model                 (anything written here
                                                          is packaged into
                                                          model.tar.gz)
    SM_OUTPUT_DATA_DIR  -> /opt/ml/output/data           (free-form artefacts)

Hyperparameters
---------------
SageMaker writes the dict you pass to the Estimator into
`/opt/ml/input/config/hyperparameters.json`.  We read that file first, then
fall back to CLI args / defaults.

Outputs (placed in SM_MODEL_DIR so they end up in model.tar.gz)
---------------------------------------------------------------
    best.pt          best checkpoint (format adapter-specific)
    last.pt          last checkpoint
    data.yaml        copy of the data.yaml used during training
    config.json      {"model_key": "...", "hyperparameters": {...}}
    metrics.json     {"mAP50": ..., "mAP50-95": ..., "precision": ..., "recall": ...}
                     -> consumed by the ConditionStep in the SageMaker Pipeline
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

# Imports are written to work in BOTH contexts:
#   * Local dev: `python -m scripts.train`  (scripts/ is a package)
#   * SageMaker: the contents of scripts/ are uploaded flat into /opt/ml/code/
#     and added to PYTHONPATH, so `from scripts.utils import ...` would fail.
try:
    from scripts.utils  import get_logger
    from scripts.models import get_adapter, list_adapters
except ImportError:                                    # noqa: BLE001
    from utils  import get_logger                      # type: ignore
    from models import get_adapter, list_adapters      # type: ignore

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# SageMaker plumbing
# ---------------------------------------------------------------------------
def _is_sagemaker() -> bool:
    """Detect whether we are running inside a SageMaker training container."""
    return "SM_MODEL_DIR" in os.environ


def _read_hyperparameters() -> Dict[str, Any]:
    """Read the JSON hyperparameter file SageMaker writes into the container.

    SageMaker's PyTorch SDK JSON-encodes every value once (via ``json.dumps``)
    before writing the file, so a string HP ``"yolov8m"`` arrives as the
    six-char string ``'"yolov8m"'`` (with literal surrounding quotes) and an
    int HP ``8`` arrives as the one-char string ``'8'``. We therefore
    JSON-decode each value again so callers see the original Python type
    (str / int / float / bool).
    """
    hp = Path("/opt/ml/input/config/hyperparameters.json")
    if not hp.exists():
        return {}
    raw: Dict[str, Any] = json.loads(hp.read_text())
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            try:
                out[k] = json.loads(v)
            except (ValueError, json.JSONDecodeError):
                out[k] = v
        else:
            out[k] = v
    return out


def _resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    """Return the four important paths, automatically choosing local vs SM layout."""
    if _is_sagemaker():
        return {
            "data_dir":   Path(os.environ.get("SM_CHANNEL_TRAINING",
                                              "/opt/ml/input/data/training")),
            "config_dir": Path(os.environ.get("SM_CHANNEL_CONFIG",
                                              "/opt/ml/input/data/config")),
            "model_dir":  Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")),
            "output_dir": Path(os.environ.get("SM_OUTPUT_DATA_DIR",
                                              "/opt/ml/output/data")),
        }
    return {
        "data_dir":   Path(args.data_dir),
        "config_dir": Path(args.config_dir),
        "model_dir":  Path(args.model_dir),
        "output_dir": Path(args.output_dir),
    }


def _resolve_data_yaml(data_dir: Path, config_dir: Path) -> Path:
    """Find data.yaml -- check training channel first, then config channel."""
    for cand in (data_dir / "data.yaml", config_dir / "data.yaml", Path("data.yaml")):
        if cand.exists():
            return cand
    raise FileNotFoundError("data.yaml not found in any expected location")


# ---------------------------------------------------------------------------
# Argument parsing (also applies hyperparameter overrides)
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Dispatch key -- preferred over the legacy --arch flag.
    p.add_argument("--model-name", default=None,
                   help="Model adapter key (e.g. yolov8s, fasterrcnn_r50). "
                        "If omitted, falls back to deriving the key from --arch.")
    # Legacy single-YOLO flag (kept so the original pipeline.py keeps working).
    p.add_argument("--arch",      default="yolov8n.pt")
    p.add_argument("--epochs",    type=int,   default=100)
    p.add_argument("--imgsz",     type=int,   default=640)
    p.add_argument("--batch",     type=int,   default=16)
    p.add_argument("--workers",   type=int,   default=4)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0",       type=float, default=0.001)
    p.add_argument("--momentum",  type=float, default=0.937)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--patience",  type=int,   default=20)
    p.add_argument("--device",    default="0")
    # Augmentation (forwarded to YOLOv8; ignored by torchvision adapters)
    p.add_argument("--hsv-h",     type=float, default=0.015)
    p.add_argument("--hsv-s",     type=float, default=0.7)
    p.add_argument("--hsv-v",     type=float, default=0.4)
    p.add_argument("--degrees",   type=float, default=0.0)
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--scale",     type=float, default=0.5)
    p.add_argument("--shear",     type=float, default=0.0)
    p.add_argument("--fliplr",    type=float, default=0.5)
    p.add_argument("--flipud",    type=float, default=0.0)
    p.add_argument("--mosaic",    type=float, default=1.0)
    p.add_argument("--mixup",     type=float, default=0.0)
    p.add_argument("--data-dir",   default="./")
    p.add_argument("--config-dir", default="./config")
    p.add_argument("--model-dir",  default="./runs/train/weld-defect/weights")
    p.add_argument("--output-dir", default="./runs/train/weld-defect")
    return p


def _apply_hp_overrides(args: argparse.Namespace, hp: Dict[str, Any]) -> None:
    """Mutate `args` with the values from SageMaker hyperparameters."""
    for k, v in hp.items():
        attr = k.replace("-", "_")
        if not hasattr(args, attr):
            continue
        current = getattr(args, attr)
        try:
            cast = type(current) if current is not None else str
            setattr(args, attr,
                    cast(v) if cast is not bool else str(v).lower() == "true")
        except Exception:                                     # noqa: BLE001
            setattr(args, attr, v)


def _derive_model_name(args: argparse.Namespace) -> str:
    """Determine which adapter to dispatch to.

    Precedence:
        1. --model-name (or hyperparameter `model_name` / `MODEL_NAME`)
        2. derived from --arch  (yolov8n.pt -> yolov8n,
                                 fasterrcnn_resnet50_fpn -> fasterrcnn_r50, etc.)
    """
    if args.model_name:
        return str(args.model_name)
    arch = str(args.arch).lower()
    if arch.startswith("yolov8n"): return "yolov8n"
    if arch.startswith("yolov8s"): return "yolov8s"
    if arch.startswith("yolov8m"): return "yolov8m"
    if "fasterrcnn" in arch:       return "fasterrcnn_r50"
    if "retinanet"  in arch:       return "retinanet_r50"
    raise ValueError(
        f"Could not derive model key from arch={arch!r}. "
        f"Pass --model-name explicitly. Registered: {sorted(list_adapters())}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    args = _build_parser().parse_args()

    # STEP A -- merge SageMaker hyperparameters on top of CLI defaults
    hp = _read_hyperparameters()
    # Accept both forms SageMaker can deliver the dispatch key in
    if "MODEL_NAME" in hp and "model_name" not in hp:
        hp["model_name"] = hp["MODEL_NAME"]
    _apply_hp_overrides(args, hp)

    # STEP B -- figure out our I/O directories (local vs SageMaker)
    paths = _resolve_paths(args)
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    data_yaml = _resolve_data_yaml(paths["data_dir"], paths["config_dir"])
    LOG.info("Using data.yaml = %s", data_yaml)

    # STEP C -- dispatch to the right adapter and let it own the training loop
    key = _derive_model_name(args)
    LOG.info("Dispatching to adapter: %s", key)
    adapter = get_adapter(key)
    metrics = adapter.train(args, data_yaml, paths["model_dir"], paths["output_dir"])

    LOG.info("Training complete. metrics=%s", metrics)


if __name__ == "__main__":
    main()

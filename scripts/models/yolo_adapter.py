"""
scripts.models.yolo_adapter
============================
Adapter for Ultralytics YOLOv8 (n / s / m). One adapter class per `KEY` so the
factory can return the right pre-trained checkpoint without conditionals
in train.py.

All three subclasses share the same logic -- only ARCH differs.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict

from .base import ModelAdapter

# Logger lazy-imported to keep this file importable on CPU-only machines
# without pulling in heavy deps just for the registration side-effect.
try:
    from scripts.utils import get_logger
except ImportError:                                    # noqa: BLE001
    from utils import get_logger                       # type: ignore

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Shared implementation
# ---------------------------------------------------------------------------
class _BaseYolo(ModelAdapter):
    FAMILY = "yolo"
    ARCH: str = ""        # override in subclass, e.g. "yolov8n.pt"

    def train(self, args, data_yaml: Path, model_dir: Path,
              output_dir: Path) -> Dict[str, float]:
        # Imported lazily so the module is importable on machines without
        # ultralytics installed (e.g. local dev sandbox).
        from ultralytics import YOLO

        # arch override path: HPO may pass --arch explicitly, but we lock to
        # this adapter's ARCH to guarantee `MODEL_NAME` dispatch is honoured.
        arch = self.ARCH
        LOG.info("[%s] using arch=%s", self.KEY, arch)

        model = YOLO(arch)
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            optimizer=getattr(args, "optimizer", "AdamW"),
            lr0=args.lr0,
            momentum=getattr(args, "momentum", 0.937),
            weight_decay=getattr(args, "weight_decay", 0.0005),
            warmup_epochs=getattr(args, "warmup_epochs", 3),
            patience=getattr(args, "patience", 20),
            device=args.device,
            project=str(output_dir.parent),
            name=output_dir.name,
            exist_ok=True,
            # ---- augmentation (forwarded from --hsv-* / --mosaic / --mixup / ... )
            hsv_h    =getattr(args, "hsv_h",    0.015),
            hsv_s    =getattr(args, "hsv_s",    0.7),
            hsv_v    =getattr(args, "hsv_v",    0.4),
            degrees  =getattr(args, "degrees",  0.0),
            translate=getattr(args, "translate",0.1),
            scale    =getattr(args, "scale",    0.5),
            shear    =getattr(args, "shear",    0.0),
            fliplr   =getattr(args, "fliplr",   0.5),
            flipud   =getattr(args, "flipud",   0.0),
            mosaic   =getattr(args, "mosaic",   1.0),
            mixup    =getattr(args, "mixup",    0.0),
        )
        run_dir = Path(getattr(results, "save_dir", output_dir))

        # Validate
        metrics = self._validate(model, data_yaml, args)

        # Persist artefacts into model_dir (-> model.tar.gz)
        self._copy_artefacts(run_dir, model_dir, data_yaml)

        # Always emit metrics.json + config.json
        self.write_metrics(model_dir, output_dir, metrics)
        self.write_config(model_dir, self.KEY, vars(args))
        return metrics

    # ----- helpers ------------------------------------------------------
    def _validate(self, model, data_yaml: Path,
                  args: argparse.Namespace) -> Dict[str, float]:
        try:
            val = model.val(data=str(data_yaml), imgsz=args.imgsz,
                            device=args.device)
            return {
                "mAP50":     float(getattr(val.box, "map50", 0.0)),
                "mAP50-95":  float(getattr(val.box, "map",   0.0)),
                "precision": float(getattr(val.box, "mp",    0.0)),
                "recall":    float(getattr(val.box, "mr",    0.0)),
            }
        except Exception as e:                                # noqa: BLE001
            LOG.warning("Validation failed: %s", e)
            return {"mAP50": 0.0, "mAP50-95": 0.0,
                    "precision": 0.0, "recall": 0.0}

    def _copy_artefacts(self, run_dir: Path, model_dir: Path,
                        data_yaml: Path) -> None:
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        if best.exists():
            shutil.copy2(best, model_dir / "best.pt")
        if last.exists():
            shutil.copy2(last, model_dir / "last.pt")
        if data_yaml.exists():
            shutil.copy2(data_yaml, model_dir / "data.yaml")
        # diagnostics (best-effort)
        for plot in ("results.csv", "PR_curve.png", "F1_curve.png",
                     "confusion_matrix.png", "labels.jpg", "results.png"):
            src = run_dir / plot
            if src.exists():
                shutil.copy2(src, model_dir / plot)


# ---------------------------------------------------------------------------
# Concrete adapters (one per size). KEY must match config.yaml -> models[].key
# ---------------------------------------------------------------------------
class YoloV8n(_BaseYolo):
    KEY  = "yolov8n"
    ARCH = "yolov8n.pt"


class YoloV8s(_BaseYolo):
    KEY  = "yolov8s"
    ARCH = "yolov8s.pt"


class YoloV8m(_BaseYolo):
    KEY  = "yolov8m"
    ARCH = "yolov8m.pt"

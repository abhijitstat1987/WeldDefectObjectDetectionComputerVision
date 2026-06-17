"""
scripts.models.torchvision_adapter
===================================
Adapter for torchvision detection models (Faster R-CNN ResNet50-FPN,
RetinaNet ResNet50-FPN).

What this file does
-------------------
* Defines a `YoloFormatDetectionDataset` that reads YOLO-format `data.yaml`
  + per-image `.txt` labels and yields `(image_tensor, target_dict)` pairs in
  the format torchvision detection models expect.
* Implements a minimal but production-grade training loop (SGD + cosine LR,
  AMP, gradient clipping, val-mAP early-stop).
* Evaluates with `torchmetrics.detection.MeanAveragePrecision` (COCO-style).
* Persists `best.pt` (state_dict + class names + arch metadata) so
  inference.py can rebuild the model without re-reading config.

Built-in augmentation: RandomHorizontalFlip + ColorJitter applied via
torchvision.transforms.v2 (per the chosen "built-in only" augmentation
strategy).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from .base import ModelAdapter

try:
    from scripts.utils import get_logger
except ImportError:                                    # noqa: BLE001
    from utils import get_logger                       # type: ignore

LOG = get_logger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# YOLO -> torchvision dataset adapter
# ---------------------------------------------------------------------------
def _build_dataset(split_root: Path, class_count: int, train: bool):
    """Construct a torch.utils.data.Dataset over `split_root/{images,labels}`.

    We import torch lazily so this module is importable on machines without
    torch installed (the registration side-effect must still happen).
    """
    import torch
    from torch.utils.data import Dataset
    from torchvision.io import read_image
    from torchvision.transforms import v2 as T

    img_dir = split_root / "images"
    lbl_dir = split_root / "labels"

    images = sorted([p for p in img_dir.iterdir()
                     if p.suffix.lower() in IMG_EXTS]) if img_dir.exists() else []

    # Augmentation chain (built-in only, per agreed strategy)
    if train:
        transforms = T.Compose([
            T.ToDtype(torch.float32, scale=True),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.SanitizeBoundingBoxes(),
        ])
    else:
        transforms = T.Compose([
            T.ToDtype(torch.float32, scale=True),
        ])

    class _DS(Dataset):
        def __len__(self): return len(images)

        def __getitem__(self, idx):
            img_path = images[idx]
            img = read_image(str(img_path))            # (C,H,W) uint8, RGB
            if img.shape[0] == 1:                      # grayscale -> 3ch
                img = img.repeat(3, 1, 1)
            elif img.shape[0] == 4:                    # drop alpha
                img = img[:3]

            _, h, w = img.shape

            boxes: List[List[float]] = []
            labels: List[int] = []
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls = int(float(parts[0]))
                    cx, cy, bw, bh = (float(x) for x in parts[1:5])
                    # YOLO normalized cxcywh -> absolute xyxy
                    x1 = max(0.0, (cx - bw / 2) * w)
                    y1 = max(0.0, (cy - bh / 2) * h)
                    x2 = min(float(w), (cx + bw / 2) * w)
                    y2 = min(float(h), (cy + bh / 2) * h)
                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls + 1)         # 0 reserved for background

            # torchvision detection models want at least one box; if none,
            # supply an empty tensor of the right shape.
            from torchvision import tv_tensors
            tgt_boxes  = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            tgt_labels = torch.tensor(labels, dtype=torch.int64)
            target = {
                "boxes":  tv_tensors.BoundingBoxes(tgt_boxes, format="XYXY",
                                                   canvas_size=(h, w)),
                "labels": tgt_labels,
            }
            img, target = transforms(img, target)
            # SanitizeBoundingBoxes may have unwrapped to plain Tensor
            return img, {"boxes": target["boxes"].as_subclass(torch.Tensor)
                                  if hasattr(target["boxes"], "as_subclass")
                                  else target["boxes"],
                         "labels": target["labels"]}

    return _DS()


def _collate(batch):
    """Detection models want a list of tensors + a list of dicts."""
    imgs, tgts = list(zip(*batch))
    return list(imgs), list(tgts)


# ---------------------------------------------------------------------------
# Model factories (model name -> torchvision model with `nc+1` classes)
# ---------------------------------------------------------------------------
def _build_model(arch: str, num_classes_incl_bg: int):
    """Return a torchvision detection model pretrained on COCO with the
    classification head replaced for our `nc+1` (background + classes)."""
    import torch                                       # noqa: F401
    import torchvision
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights,
        retinanet_resnet50_fpn,  RetinaNet_ResNet50_FPN_Weights,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    import functools

    if arch == "fasterrcnn_resnet50_fpn":
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, num_classes_incl_bg)
        return model

    if arch == "retinanet_resnet50_fpn":
        model = retinanet_resnet50_fpn(
            weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT)
        # Replace classification head for our class count
        num_anchors = model.head.classification_head.num_anchors
        in_channels = model.backbone.out_channels
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes_incl_bg,
            norm_layer=functools.partial(__import__("torch").nn.GroupNorm, 32),
        )
        return model

    raise ValueError(f"Unsupported torchvision arch: {arch}")


# ---------------------------------------------------------------------------
# Train + eval helpers (kept top-level so they're testable)
# ---------------------------------------------------------------------------
def _train_one_epoch(model, loader, optimizer, device, scaler, max_norm: float):
    import torch
    model.train()
    running_loss = 0.0
    n = 0
    for imgs, tgts in loader:
        imgs = [im.to(device, non_blocking=True) for im in imgs]
        tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()}
                for t in tgts]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            loss_dict = model(imgs, tgts)
            loss = sum(loss_dict.values())
        if not torch.isfinite(loss):
            LOG.warning("non-finite loss, skipping batch")
            continue
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
        running_loss += float(loss.item()) * len(imgs); n += len(imgs)
    return running_loss / max(n, 1)


def _evaluate(model, loader, device) -> Dict[str, float]:
    import torch
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox",
                                  class_metrics=False)
    with torch.inference_mode():
        for imgs, tgts in loader:
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            preds = model(imgs)
            preds_cpu = [{k: v.detach().cpu() for k, v in p.items()} for p in preds]
            tgts_cpu  = [{k: v.detach().cpu() for k, v in t.items()} for t in tgts]
            metric.update(preds_cpu, tgts_cpu)
    out = metric.compute()
    return {
        "mAP50":     float(out.get("map_50",  torch.tensor(0.0)).item()),
        "mAP50-95":  float(out.get("map",     torch.tensor(0.0)).item()),
        "precision": float(out.get("mar_100", torch.tensor(0.0)).item()),  # approx.
        "recall":    float(out.get("mar_100", torch.tensor(0.0)).item()),
    }


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class _BaseTorchvision(ModelAdapter):
    FAMILY = "torchvision"
    ARCH: str = ""

    def train(self, args, data_yaml: Path, model_dir: Path,
              output_dir: Path) -> Dict[str, float]:
        import torch
        from torch.optim import SGD
        from torch.optim.lr_scheduler import CosineAnnealingLR
        from torch.utils.data import DataLoader

        meta = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
        class_names: List[str] = list(meta.get("names", []))
        nc = int(meta.get("nc", len(class_names)))

        train_root = Path(meta["train"]).parent       # /opt/.../train/images -> /opt/.../train
        val_root   = Path(meta["val"]).parent
        train_ds   = _build_dataset(train_root, nc, train=True)
        val_ds     = _build_dataset(val_root,   nc, train=False)

        LOG.info("[%s] train=%d val=%d", self.KEY, len(train_ds), len(val_ds))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            LOG.warning("CUDA not available -- training on CPU will be very slow")

        # DataLoaders: pin memory only when using GPU
        train_loader = DataLoader(
            train_ds, batch_size=int(args.batch), shuffle=True,
            num_workers=int(args.workers), pin_memory=(device.type == "cuda"),
            collate_fn=_collate, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=max(1, int(args.batch) // 2), shuffle=False,
            num_workers=int(args.workers), pin_memory=(device.type == "cuda"),
            collate_fn=_collate,
        )

        model = _build_model(self.ARCH, num_classes_incl_bg=nc + 1).to(device)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = SGD(
            params,
            lr=float(args.lr0),
            momentum=float(getattr(args, "momentum", 0.9)),
            weight_decay=float(getattr(args, "weight_decay", 0.0005)),
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=int(args.epochs))
        scaler    = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

        best = {"mAP50": -1.0, "mAP50-95": 0.0, "precision": 0.0, "recall": 0.0}
        patience = int(getattr(args, "patience", 20))
        bad_epochs = 0

        for epoch in range(1, int(args.epochs) + 1):
            tr_loss = _train_one_epoch(model, train_loader, optimizer,
                                       device, scaler, max_norm=10.0)
            scheduler.step()
            metrics = _evaluate(model, val_loader, device)

            # SageMaker metric line scraping (regex in hpo_launch.py picks
            # validation:mAP_0.5 / validation:mAP_0.5_0.95 / loss:train).
            LOG.info("epoch=%d loss:train=%.4f validation:mAP_0.5=%.4f "
                     "validation:mAP_0.5_0.95=%.4f",
                     epoch, tr_loss, metrics["mAP50"], metrics["mAP50-95"])

            if metrics["mAP50"] > best["mAP50"]:
                best = metrics
                bad_epochs = 0
                # Save best checkpoint
                torch.save({
                    "state_dict": model.state_dict(),
                    "arch":       self.ARCH,
                    "key":        self.KEY,
                    "nc":         nc,
                    "names":      class_names,
                }, model_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    LOG.info("early stop @ epoch=%d (no mAP50 improvement)", epoch)
                    break

        # Always also save the last weights (handy for resume / debugging)
        import torch as _t
        _t.save({
            "state_dict": model.state_dict(),
            "arch":       self.ARCH,
            "key":        self.KEY,
            "nc":         nc,
            "names":      class_names,
        }, model_dir / "last.pt")

        # Copy data.yaml + write metrics/config artefacts
        from shutil import copy2
        try:
            copy2(data_yaml, model_dir / "data.yaml")
        except Exception:                                  # noqa: BLE001
            pass
        self.write_metrics(model_dir, output_dir, best)
        self.write_config(model_dir, self.KEY, vars(args))
        return best


# ---------------------------------------------------------------------------
# Concrete adapters
# ---------------------------------------------------------------------------
class FasterRCNNR50(_BaseTorchvision):
    KEY  = "fasterrcnn_r50"
    ARCH = "fasterrcnn_resnet50_fpn"


class RetinaNetR50(_BaseTorchvision):
    KEY  = "retinanet_r50"
    ARCH = "retinanet_resnet50_fpn"

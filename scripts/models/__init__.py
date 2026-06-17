"""
scripts.models -- adapter package for the multi-model benchmark.

A `ModelAdapter` is the uniform interface every detector implements so the
single `scripts/train.py` entry-point can dispatch on a `MODEL_NAME`
hyperparameter without caring whether the underlying framework is
Ultralytics YOLO, torchvision Faster R-CNN, or anything else added later.

Pattern
-------
    from scripts.models import get_adapter
    adapter = get_adapter("yolov8s")    # or "fasterrcnn_r50"
    metrics = adapter.train(args, data_yaml, model_dir, output_dir)

All adapters write the same artefacts into `model_dir`:
    best.pt          weights (format is adapter-specific)
    metrics.json     {"mAP50": ..., "mAP50-95": ..., "precision": ..., "recall": ...}
    config.json      adapter key + hyperparameters used
"""
from __future__ import annotations

from .base import ModelAdapter, get_adapter, register_adapter, list_adapters

# Importing the concrete modules registers them with the factory.
from . import yolo_adapter as _yolo_adapter      # noqa: F401
from . import torchvision_adapter as _tv_adapter # noqa: F401

__all__ = ["ModelAdapter", "get_adapter", "register_adapter", "list_adapters"]

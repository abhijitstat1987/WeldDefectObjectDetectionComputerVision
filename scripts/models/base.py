"""
scripts.models.base
====================
Abstract base class + registry for model adapters.

Every adapter must:
    1. Inherit from `ModelAdapter`.
    2. Set the class-level `KEY` (matches the `models[].key` in config.yaml).
    3. Implement `train()` -- returns a metrics dict with at least `mAP50`.

The factory `get_adapter(key)` looks up by KEY (registered in __init_subclass__).
"""
from __future__ import annotations

import abc
import argparse
import json
from pathlib import Path
from typing import Any, Dict, Type


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_REGISTRY: Dict[str, Type["ModelAdapter"]] = {}


def register_adapter(cls: Type["ModelAdapter"]) -> Type["ModelAdapter"]:
    """Decorator alternative to __init_subclass__ auto-registration."""
    if not getattr(cls, "KEY", None):
        raise ValueError(f"{cls.__name__} must define class attribute KEY")
    _REGISTRY[cls.KEY] = cls
    return cls


def get_adapter(key: str) -> "ModelAdapter":
    """Return a fresh instance of the adapter registered for `key`."""
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown model key '{key}'. Registered: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()


def list_adapters() -> Dict[str, Type["ModelAdapter"]]:
    return dict(_REGISTRY)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class ModelAdapter(abc.ABC):
    """Uniform interface for a trainable detection model.

    Subclasses set:
        KEY      -- short identifier, matches MODEL_NAME hyperparameter
        FAMILY   -- "yolo" | "torchvision"  (used to pick HPO search space)
    """

    KEY: str = ""
    FAMILY: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.KEY:
            _REGISTRY[cls.KEY] = cls

    # ----- contract -----------------------------------------------------
    @abc.abstractmethod
    def train(
        self,
        args: argparse.Namespace,
        data_yaml: Path,
        model_dir: Path,
        output_dir: Path,
    ) -> Dict[str, float]:
        """Train, validate, and persist artefacts. Return validation metrics."""

    # ----- shared helpers ----------------------------------------------
    @staticmethod
    def write_metrics(model_dir: Path, output_dir: Path,
                      metrics: Dict[str, float]) -> None:
        """Write metrics.json to BOTH model_dir (-> model.tar.gz) and
        output_dir (-> SM_OUTPUT_DATA_DIR, the channel the pipeline's
        evaluation step reads)."""
        payload = json.dumps(metrics, indent=2)
        (model_dir  / "metrics.json").write_text(payload, encoding="utf-8")
        (output_dir / "metrics.json").write_text(payload, encoding="utf-8")

    @staticmethod
    def write_config(model_dir: Path, key: str,
                     hyperparams: Dict[str, Any]) -> None:
        """Persist the adapter key + hyperparams used (consumed by
        inference.py to know which adapter to load)."""
        payload = {"model_key": key, "hyperparameters": hyperparams}
        (model_dir / "config.json").write_text(json.dumps(payload, indent=2),
                                               encoding="utf-8")

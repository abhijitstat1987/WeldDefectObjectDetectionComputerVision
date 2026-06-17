"""
inference.py
=================
SageMaker inference handlers for the YOLO endpoint.

SageMaker expects four callables in this file. The platform calls them in order:

    model_fn(model_dir)            -> load weights once at container startup
    input_fn(body, content_type)   -> deserialize request body to a numpy array
    predict_fn(input, model)       -> run the model -> list of detections
    output_fn(prediction, accept)  -> serialize the result back to the caller

Supported request payloads
--------------------------
    Content-Type: application/x-image / image/jpeg / image/png
        Raw image bytes.

    Content-Type: application/json
        {"image_b64": "<base64 string>"}
        {"s3_uri":    "s3://bucket/key.jpg"}
        Optionally include "conf": 0.05 and/or "iou": 0.45 to override the
        per-container CONF_THRES / IOU_THRES on this request only.

Response payload
----------------
    {"detections": [
        {"class_id": 0, "class_name": "Bad Weld",
         "confidence": 0.93,
         "bbox": {"x1": ..., "y1": ..., "x2": ..., "y2": ...}}
    ],
     "class_scores": [
        {"class_id": 0, "class_name": "Bad Weld", "score": 0.93},
        {"class_id": 1, "class_name": "Good Weld", "score": 0.12}
     ],
     "conf": 0.05, "iou": 0.45, "probe_conf": 0.001}
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

# Inference thresholds (overridable via container env vars; further overridable
# per-request through the JSON payload's "conf" / "iou" fields).
CONF_THRES = float(os.environ.get("CONF_THRES", "0.25"))
IOU_THRES  = float(os.environ.get("IOU_THRES",  "0.45"))


# ---------------------------------------------------------------------------
# 1) model_fn -- called once when the container boots
# ---------------------------------------------------------------------------
def model_fn(model_dir: str):
    """Load the winning model. Dispatches by `config.json -> model_key` if
    present (multi-model flow), otherwise falls back to YOLO (legacy single-
    model flow)."""
    from pathlib import Path as _P
    md = _P(model_dir)

    key = None
    cfg_file = md / "config.json"
    if cfg_file.exists():
        try:
            key = json.loads(cfg_file.read_text()).get("model_key")
        except Exception:                                  # noqa: BLE001
            key = None

    # Allow override via container env (MODEL_KEY set by PyTorchModel.env)
    key = os.environ.get("MODEL_KEY") or key

    if key is None or key.startswith("yolov8"):
        return _load_yolo(md)
    if key in ("fasterrcnn_r50", "retinanet_r50"):
        return _load_torchvision(md, key)
    # Unknown key -> YOLO best-effort
    return _load_yolo(md)


# ---------- YOLO loader -----------------------------------------------------
def _load_yolo(model_dir):
    """Wraps Ultralytics YOLO in a tiny uniform-API object."""
    from ultralytics import YOLO
    for candidate in ("best.pt", "last.pt"):
        weights = model_dir / candidate
        if weights.exists():
            yolo = YOLO(str(weights))

            class _YoloWrapper:
                family = "yolo"
                inner  = yolo
                def predict(self, image, conf, iou):
                    return self.inner.predict(source=image, conf=conf,
                                              iou=iou, verbose=False)
            return _YoloWrapper()
    raise FileNotFoundError(f"No .pt weights found in {model_dir}")


# ---------- torchvision loader ---------------------------------------------
def _load_torchvision(model_dir, key: str):
    """Rebuild a torchvision detection model from our saved checkpoint."""
    import torch
    weights_path = model_dir / "best.pt"
    if not weights_path.exists():
        weights_path = model_dir / "last.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"No .pt weights found in {model_dir}")

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    arch       = ckpt.get("arch")
    state_dict = ckpt["state_dict"]
    names      = ckpt.get("names", [])
    nc         = int(ckpt.get("nc", len(names)))

    # Import lazily so YOLO-only endpoints don't pay torchvision import cost
    from scripts.models.torchvision_adapter import _build_model  # type: ignore
    model = _build_model(arch, num_classes_incl_bg=nc + 1)
    model.load_state_dict(state_dict)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class _TvWrapper:
        family = "torchvision"
        inner  = model
        device_ = device
        class_names = names
        def predict(self, image, conf, iou):
            # `image` is a HxWxC uint8 RGB numpy array
            import torch as _t, numpy as _np
            t = _t.from_numpy(_np.ascontiguousarray(image)) \
                  .permute(2, 0, 1).float().div_(255.0).to(self.device_)
            with _t.inference_mode():
                preds = self.inner([t])[0]
            keep = preds["scores"] >= float(conf)
            return {
                "boxes":  preds["boxes"][keep].cpu(),
                "scores": preds["scores"][keep].cpu(),
                "labels": preds["labels"][keep].cpu(),
                "all_scores": preds["scores"].cpu(),
                "all_labels": preds["labels"].cpu(),
                "names": self.class_names,
            }
    return _TvWrapper()


# ---------------------------------------------------------------------------
# 2) input_fn -- request -> dict { image, conf?, iou? }
# ---------------------------------------------------------------------------
def _load_from_b64(payload: dict) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(payload["image_b64"])))
    return np.array(img.convert("RGB"))


def _load_from_s3(payload: dict) -> np.ndarray:
    import boto3
    uri = payload["s3_uri"].replace("s3://", "")
    bucket, key = uri.split("/", 1)
    body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    return np.array(Image.open(io.BytesIO(body)).convert("RGB"))


def _coerce_threshold(value: Any, lo: float = 0.0, hi: float = 1.0):
    """Clamp a user-supplied threshold into (lo, hi]. Returns None when absent."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not (lo < v <= hi):
        return None
    return v


def input_fn(request_body: bytes, content_type: str) -> Dict[str, Any]:
    if content_type in ("application/x-image", "image/jpeg", "image/png"):
        image = np.array(Image.open(io.BytesIO(request_body)).convert("RGB"))
        return {"image": image, "conf": None, "iou": None}

    if content_type == "application/json":
        payload = json.loads(request_body)
        if "image_b64" in payload:
            image = _load_from_b64(payload)
        elif "s3_uri" in payload:
            image = _load_from_s3(payload)
        else:
            raise ValueError("JSON payload needs 'image_b64' or 's3_uri'")
        return {
            "image": image,
            "conf":  _coerce_threshold(payload.get("conf")),
            "iou":   _coerce_threshold(payload.get("iou")),
        }

    raise ValueError(f"Unsupported content_type: {content_type}")


# ---------------------------------------------------------------------------
# 3) predict_fn -- inference (per-request thresholds win)
# ---------------------------------------------------------------------------
# Probe threshold for the per-class score scan. We always run a very-low-conf
# pass so we can report each class's top score regardless of what the user's
# `conf` filter is set to. This is how "no detections" pages still get useful
# probabilities ("class X scored 0.18, class Y scored 0.03 ...").
_PROBE_CONF = 0.001


def predict_fn(data: Dict[str, Any], model) -> Dict[str, Any]:
    image = data["image"]
    conf  = data.get("conf") if data.get("conf") is not None else CONF_THRES
    iou   = data.get("iou")  if data.get("iou")  is not None else IOU_THRES

    family = getattr(model, "family", "yolo")

    if family == "yolo":
        # ---- YOLO: probe pass to harvest every plausible box --------------
        results = model.predict(image, conf=_PROBE_CONF, iou=iou)
        class_names: Dict[int, str] = {}
        per_class_top: Dict[int, float] = {}
        all_boxes: List[Dict[str, Any]] = []
        for r in results:
            if getattr(r, "names", None):
                class_names.update(r.names)
            if r.boxes is None:
                continue
            for b in r.boxes:
                cls = int(b.cls.item())
                c   = float(b.conf.item())
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                if c > per_class_top.get(cls, 0.0):
                    per_class_top[cls] = c
                all_boxes.append({"cls": cls, "conf": c,
                                  "bbox": (x1, y1, x2, y2)})
        for cls_id in class_names:
            per_class_top.setdefault(cls_id, 0.0)

        detections = []
        for b in all_boxes:
            if b["conf"] < conf:
                continue
            cls = b["cls"]
            x1, y1, x2, y2 = b["bbox"]
            detections.append({
                "class_id":   cls,
                "class_name": class_names.get(cls, str(cls)),
                "confidence": b["conf"],
                "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })
        class_scores = [
            {"class_id": idx, "class_name": class_names.get(idx, str(idx)),
             "score": per_class_top[idx]}
            for idx in sorted(per_class_top)
        ]
    else:
        # ---- torchvision detection ----------------------------------------
        preds = model.predict(image, conf=conf, iou=iou)
        names = preds.get("names") or []
        # Class id mapping: training uses background=0, classes 1..nc
        # We expose 0..nc-1 to the user (matching YOLO convention).
        def _name(lbl: int) -> str:
            real = int(lbl) - 1
            if 0 <= real < len(names):
                return str(names[real])
            return str(real)

        detections = []
        for box, score, lbl in zip(preds["boxes"], preds["scores"],
                                   preds["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            detections.append({
                "class_id":   int(lbl.item()) - 1,
                "class_name": _name(lbl.item()),
                "confidence": float(score.item()),
                "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })
        # Per-class top score from the unfiltered prediction set
        per_class_top: Dict[int, float] = {i: 0.0 for i in range(len(names))}
        for score, lbl in zip(preds["all_scores"], preds["all_labels"]):
            cls = int(lbl.item()) - 1
            if 0 <= cls < len(names):
                per_class_top[cls] = max(per_class_top[cls], float(score.item()))
        class_scores = [
            {"class_id": idx, "class_name": names[idx] if idx < len(names) else str(idx),
             "score": per_class_top[idx]}
            for idx in sorted(per_class_top)
        ]

    return {
        "detections":   detections,
        "class_scores": class_scores,
        "conf":         conf,
        "iou":          iou,
        "probe_conf":   _PROBE_CONF,
        "family":       family,
    }


# ---------------------------------------------------------------------------
# 4) output_fn -- serialize
# ---------------------------------------------------------------------------
def output_fn(prediction: Dict[str, Any], accept: str) -> bytes:
    if accept in ("application/json", "*/*", ""):
        return json.dumps(prediction).encode("utf-8")
    raise ValueError(f"Unsupported accept: {accept}")


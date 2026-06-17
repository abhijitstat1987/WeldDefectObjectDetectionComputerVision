"""
enable_monitoring.py
=====================
STEP 7 (FREE-TIER variant) -- "Monitoring & Continuous Improvement".

What this does
--------------
    1. Enables *data capture* on the live real-time endpoint by creating a new
       EndpointConfig with `DataCaptureConfig` set and calling
       `UpdateEndpoint` (blue/green swap, no model rebuild).
    2. Creates three CloudWatch alarms that fire on the endpoint's built-in
       operational metrics:
            * ModelLatency        > 2 s (5-min avg)
            * Invocation4XXErrors > 1   (5-min sum)
            * Invocation5XXErrors > 0   (1-min sum)
    3. (Skipped on free-tier) the recurring DefaultModelMonitor schedule. The
       full `scripts.monitor` flow drives that — it costs ~$0.115/hr per
       schedule and is tabular-only, so we don't wire it for the YOLO image
       endpoint by default. PRODUCTION teams can enable it after providing a
       structured baseline.

Idempotent: running twice is a no-op if data capture is already enabled with
the same destination + sampling pct, and the alarms already exist.

Usage
-----
    # Apply to the default endpoint from config.yaml:
    python -m scripts.enable_monitoring

    # Apply to a custom endpoint name:
    python -m scripts.enable_monitoring --endpoint-name weld-test-1

    # Override sampling percent (default: cfg.sagemaker.endpoint.data_capture_sampling_pct):
    python -m scripts.enable_monitoring --sampling-pct 100
"""
from __future__ import annotations

import argparse
import json
import time

from botocore.exceptions import ClientError

from scripts.aws_helpers import cloudwatch_client, sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Endpoint helpers
# ---------------------------------------------------------------------------
def _current_endpoint_config(sm, endpoint_name: str) -> dict:
    """Return the EndpointConfig currently attached to the endpoint."""
    ep = sm.describe_endpoint(EndpointName=endpoint_name)
    cfg_name = ep["EndpointConfigName"]
    LOG.info("Current EndpointConfig: %s", cfg_name)
    return sm.describe_endpoint_config(EndpointConfigName=cfg_name)


def _capture_already_matches(ep_cfg: dict, dest_uri: str,
                             sampling_pct: int) -> bool:
    """True iff the live endpoint already captures to `dest_uri` at `sampling_pct`."""
    dc = ep_cfg.get("DataCaptureConfig")
    if not dc or not dc.get("EnableCapture"):
        return False
    return (dc.get("DestinationS3Uri") == dest_uri
            and dc.get("InitialSamplingPercentage") == sampling_pct)


def _new_endpoint_config_with_capture(sm, src_cfg: dict, kms_key_arn: str | None,
                                      dest_uri: str, sampling_pct: int) -> str:
    """
    Clone the existing EndpointConfig, attach DataCaptureConfig, and create
    it under a fresh name. Returns the new EndpointConfig name.
    """
    new_name = f"{src_cfg['EndpointConfigName']}-cap-{int(time.time())}"

    # Strip read-only / response-only fields, keep only what create_endpoint_config accepts
    pv = [{k: v for k, v in p.items()
           if k in ("VariantName", "ModelName", "InitialInstanceCount",
                    "InstanceType", "InitialVariantWeight",
                    "AcceleratorType", "ServerlessConfig")}
          for p in src_cfg.get("ProductionVariants", [])]

    capture = {
        "EnableCapture":              True,
        "InitialSamplingPercentage":  sampling_pct,
        "DestinationS3Uri":           dest_uri,
        "CaptureOptions": [
            {"CaptureMode": "Input"},
            {"CaptureMode": "Output"},
        ],
        "CaptureContentTypeHeader": {
            # YOLO endpoint accepts image bytes (jpeg/png) in, JSON out.
            "CsvContentTypes":  ["text/csv"],
            "JsonContentTypes": ["application/json"],
        },
    }
    if kms_key_arn:
        capture["KmsKeyId"] = kms_key_arn

    kwargs: dict = {
        "EndpointConfigName": new_name,
        "ProductionVariants": pv,
        "DataCaptureConfig":  capture,
    }
    if kms_key_arn:
        # Encrypt EBS volume on the hosting instance with our project KMS key
        kwargs["KmsKeyId"] = kms_key_arn

    LOG.info("Creating new EndpointConfig: %s (capture -> %s, %d%%)",
             new_name, dest_uri, sampling_pct)
    sm.create_endpoint_config(**kwargs)
    return new_name


def _update_endpoint(sm, endpoint_name: str, new_cfg_name: str,
                     wait: bool) -> None:
    """Trigger blue/green swap to the new EndpointConfig."""
    LOG.info("UpdateEndpoint %s -> %s", endpoint_name, new_cfg_name)
    sm.update_endpoint(EndpointName=endpoint_name,
                       EndpointConfigName=new_cfg_name,
                       RetainAllVariantProperties=False)
    if not wait:
        return
    poll_progress(
        describe_fn=lambda: sm.describe_endpoint(EndpointName=endpoint_name),
        status_path=["EndpointStatus"],
        terminal_states=("InService", "Failed", "OutOfService"),
        desc=f"Endpoint {endpoint_name} (capture rollout)",
        poll_seconds=20,
    )


# ---------------------------------------------------------------------------
# CloudWatch alarms (free-tier friendly: $0.10/month each)
# ---------------------------------------------------------------------------
def _put_alarm(cw, *, name: str, metric: str, statistic: str,
               period: int, threshold: float, comparison: str,
               endpoint_name: str, variant: str, description: str) -> None:
    """Idempotent put_metric_alarm for one endpoint metric."""
    cw.put_metric_alarm(
        AlarmName=name,
        AlarmDescription=description,
        MetricName=metric,
        Namespace="AWS/SageMaker",
        Statistic=statistic,
        Period=period,
        EvaluationPeriods=1,
        Threshold=threshold,
        ComparisonOperator=comparison,
        TreatMissingData="notBreaching",
        Dimensions=[
            {"Name": "EndpointName", "Value": endpoint_name},
            {"Name": "VariantName",  "Value": variant},
        ],
        ActionsEnabled=True,
    )
    LOG.info("Alarm OK: %s", name)


def _create_endpoint_alarms(region: str, endpoint_name: str,
                            variant: str) -> list[str]:
    """Create the three operational alarms. Returns alarm names."""
    cw = cloudwatch_client(region)
    base = endpoint_name
    alarms: list[tuple[str, dict]] = [
        (f"{base}-ModelLatencyHigh", dict(
            metric="ModelLatency", statistic="Average",
            period=300, threshold=2_000_000.0,      # microseconds (= 2 s)
            comparison="GreaterThanThreshold",
            description="Avg model latency > 2s over 5 min")),
        (f"{base}-4XXErrors",       dict(
            metric="Invocation4XXErrors", statistic="Sum",
            period=300, threshold=1.0,
            comparison="GreaterThanOrEqualToThreshold",
            description=">=1 client error in 5 min (bad inputs / auth)")),
        (f"{base}-5XXErrors",       dict(
            metric="Invocation5XXErrors", statistic="Sum",
            period=60,  threshold=1.0,
            comparison="GreaterThanOrEqualToThreshold",
            description=">=1 server error in 1 min (model crash)")),
    ]
    for name, params in alarms:
        _put_alarm(cw, name=name, endpoint_name=endpoint_name,
                   variant=variant, **params)
    return [n for n, _ in alarms]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",        default=None)
    parser.add_argument("--endpoint-name", default=None,
                        help="Defaults to cfg.sagemaker.endpoint.name.")
    parser.add_argument("--sampling-pct",  type=int, default=None,
                        help="Capture sampling %% (default from config).")
    parser.add_argument("--no-wait",       dest="wait", action="store_false",
                        default=True)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    ep_name = args.endpoint_name or cfg["sagemaker"]["endpoint"]["name"]
    pct     = args.sampling_pct or cfg["sagemaker"]["endpoint"].get(
                  "data_capture_sampling_pct", 30)

    bucket   = cfg["aws"]["s3"]["bucket"]
    mon_pfx  = cfg["aws"]["s3"]["prefix_monitoring"]
    dest_uri = s3_uri(bucket, mon_pfx, "data-capture")

    # KMS key (from the CFN-deployed stack). Prefer cfg.aws.kms_key_arn;
    # if absent, capture goes encrypted with the bucket's default key.
    kms_arn = cfg["aws"].get("kms_key_arn") or None

    sm = sagemaker_client(region)

    # ---- 1) data capture --------------------------------------------------
    try:
        src_cfg = _current_endpoint_config(sm, ep_name)
    except ClientError as e:
        LOG.error("Endpoint %s not found in %s: %s", ep_name, region, e)
        raise SystemExit(1)

    if _capture_already_matches(src_cfg, dest_uri, pct):
        LOG.info("Data capture already enabled with the right settings — skipping UpdateEndpoint.")
        new_cfg_name = src_cfg["EndpointConfigName"]
    else:
        new_cfg_name = _new_endpoint_config_with_capture(
            sm, src_cfg, kms_arn, dest_uri, pct)
        _update_endpoint(sm, ep_name, new_cfg_name, wait=args.wait)

    # ---- 2) CloudWatch alarms --------------------------------------------
    variant = src_cfg["ProductionVariants"][0]["VariantName"]
    alarms  = _create_endpoint_alarms(region, ep_name, variant)

    # ---- 3) summary -------------------------------------------------------
    summary = {
        "endpoint_name":          ep_name,
        "endpoint_config":        new_cfg_name,
        "data_capture_s3":        dest_uri,
        "sampling_percentage":    pct,
        "cloudwatch_alarms":      alarms,
        "model_monitor_schedule": "NOT enabled (use scripts.monitor for full schedule)",
    }
    print(json.dumps(summary, indent=2))
    LOG.info("Monitoring enabled. Captured requests will land under %s/", dest_uri)


if __name__ == "__main__":
    main()

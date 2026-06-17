"""
monitor.py
=================
STEP 7 -- "Monitoring & Continuous Improvement" block of the architecture.

What this does
--------------
    1. Computes a statistical baseline from a labelled CSV / JSON dataset.
    2. Schedules a recurring DefaultModelMonitor job on our endpoint
       (compares live data-capture against the baseline).
    3. Creates a CloudWatch alarm that fires when drift > threshold.

The CloudWatch alarm can be wired (via EventBridge) to the retrain Lambda
defined in `pipeline/lambda_handler.py` so the pipeline reruns automatically.
"""
from __future__ import annotations

import argparse

from sagemaker.model_monitor import DefaultModelMonitor, EndpointInput
from sagemaker.model_monitor.dataset_format import DatasetFormat
import sagemaker

from scripts.aws_helpers import cloudwatch_client
from scripts.utils import get_logger, load_config, s3_uri

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def _make_monitor(cfg: dict, session: sagemaker.Session) -> DefaultModelMonitor:
    """Construct a DefaultModelMonitor sized for our endpoint."""
    return DefaultModelMonitor(
        role=cfg["aws"]["role_arn"],
        instance_count=1,
        instance_type="ml.m5.xlarge",
        volume_size_in_gb=20,
        max_runtime_in_seconds=3600,
        sagemaker_session=session,
    )


def _suggest_baseline(monitor: DefaultModelMonitor, cfg: dict,
                      baseline_data_s3: str) -> None:
    """Run a one-off SageMaker Processing job that produces baseline stats."""
    bucket = cfg["aws"]["s3"]["bucket"]
    prefix = cfg["aws"]["s3"]["prefix_monitoring"]
    LOG.info("Generating baseline from %s ...", baseline_data_s3)
    monitor.suggest_baseline(
        baseline_dataset=baseline_data_s3,
        dataset_format=DatasetFormat.csv(header=True),
        output_s3_uri=s3_uri(bucket, prefix, "baseline"),
        wait=True,
    )


def _schedule_monitor(monitor: DefaultModelMonitor, cfg: dict,
                      endpoint_name: str) -> None:
    """Create the recurring monitoring schedule."""
    bucket = cfg["aws"]["s3"]["bucket"]
    prefix = cfg["aws"]["s3"]["prefix_monitoring"]
    mon    = cfg["sagemaker"]["monitoring"]
    monitor.create_monitoring_schedule(
        monitor_schedule_name=mon["schedule_name"],
        endpoint_input=EndpointInput(
            endpoint_name=endpoint_name,
            destination="/opt/ml/processing/input",
        ),
        output_s3_uri=s3_uri(bucket, prefix, "results"),
        statistics=monitor.baseline_statistics(),
        constraints=monitor.suggested_constraints(),
        schedule_cron_expression=mon["schedule_expression"],
        enable_cloudwatch_metrics=True,
    )


def _create_drift_alarm(region: str, endpoint_name: str) -> None:
    """CloudWatch alarm that triggers on any feature drift in the last hour."""
    cw = cloudwatch_client(region)
    cw.put_metric_alarm(
        AlarmName=f"{endpoint_name}-violations",
        MetricName="feature_baseline_drift",
        Namespace="aws/sagemaker/Endpoints/data-metrics",
        Statistic="Sum",
        Period=3600,
        EvaluationPeriods=1,
        Threshold=1.0,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        Dimensions=[{"Name": "Endpoint", "Value": endpoint_name}],
        ActionsEnabled=True,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--baseline-data-s3", required=True,
                        help="S3 URI of CSV with header used to compute baseline.")
    parser.add_argument("--endpoint-name", default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    session = sagemaker.Session()
    ep      = args.endpoint_name or cfg["sagemaker"]["endpoint"]["name"]

    monitor = _make_monitor(cfg, session)
    _suggest_baseline(monitor, cfg, args.baseline_data_s3)
    _schedule_monitor(monitor, cfg, ep)
    _create_drift_alarm(cfg["aws"]["region"], ep)

    LOG.info("Monitor + alarm configured for endpoint: %s", ep)


if __name__ == "__main__":
    main()

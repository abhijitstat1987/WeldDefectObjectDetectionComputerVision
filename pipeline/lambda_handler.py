"""
EventBridge-triggered Lambda for automatic retraining.

Triggers:
    - cron schedule (e.g. weekly)
    - S3 PutObject event in raw/new-data/
    - CloudWatch alarm on monitoring drift

On invocation: start the SageMaker Pipeline named `WeldDefectPipeline`.
"""
from __future__ import annotations

import json
import logging
import os

import boto3

log = logging.getLogger()
log.setLevel(logging.INFO)

PIPELINE_NAME = os.environ.get("PIPELINE_NAME", "WeldDefectPipeline")
REGION        = os.environ.get("AWS_REGION", "us-east-1")

sm = boto3.client("sagemaker", region_name=REGION)


def lambda_handler(event, context):
    log.info("Event: %s", json.dumps(event)[:1000])
    resp = sm.start_pipeline_execution(
        PipelineName=PIPELINE_NAME,
        PipelineExecutionDisplayName=f"trigger-{context.aws_request_id[:8]}",
        PipelineExecutionDescription="Triggered by EventBridge / S3 / CloudWatch",
    )
    log.info("Started pipeline execution: %s", resp["PipelineExecutionArn"])
    return {"statusCode": 200, "body": resp["PipelineExecutionArn"]}

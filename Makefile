# Weld Defect Detection - convenience commands
# Usage: make <target>      (requires GNU Make; on Windows install via choco install make)

SHELL := /usr/bin/env bash
PY    := python

CONFIG ?= config/config.yaml
include .env
export

AWS_REGION       ?= us-east-1
S3_BUCKET        ?= weld-defect-detection
ECR_REPOSITORY   ?= weld-defect-yolo
ECR_IMAGE_TAG    ?= latest
IMAGE_URI        := $(AWS_ACCOUNT_ID).dkr.ecr.$(AWS_REGION).amazonaws.com/$(ECR_REPOSITORY):$(ECR_IMAGE_TAG)

.PHONY: help install manifest upload preprocess train train-sagemaker register deploy invoke monitor \
        pipeline-upsert pipeline-start docker-build docker-push cfn-deploy pdf clean

help:
	@echo "Targets:"
	@echo "  install            - pip install local dev deps"
	@echo "  manifest           - build SageMaker GT manifests from YOLO labels"
	@echo "  upload             - upload dataset + manifests to S3"
	@echo "  preprocess         - run preprocessing locally (debug)"
	@echo "  train              - train YOLO locally"
	@echo "  train-sagemaker    - launch SageMaker training job"
	@echo "  register           - register model package"
	@echo "  deploy             - deploy approved model to endpoint"
	@echo "  monitor            - enable model monitor on endpoint"
	@echo "  pipeline-upsert    - create/update SageMaker Pipeline"
	@echo "  pipeline-start     - start a pipeline execution"
	@echo "  docker-build       - build training/inference container"
	@echo "  docker-push        - push container to ECR"
	@echo "  cfn-deploy         - deploy base CloudFormation stack"
	@echo "  pdf                - rebuild docs/SETUP_GUIDE.pdf"

install:
	$(PY) -m pip install -r requirements.txt

manifest:
	$(PY) -m scripts.generate_manifest --split all --output-dir manifests

upload:
	$(PY) -m scripts.upload_to_s3

preprocess:
	$(PY) -m scripts.preprocess --drop-empty

train:
	$(PY) -m scripts.train --data-dir . --config-dir ./config

train-sagemaker:
	$(PY) -m scripts.train_sagemaker

register:
	@echo "Usage: make register MODEL_DATA=s3://... METRICS=s3://..."
	$(PY) -m scripts.register_model --model-data-s3 $(MODEL_DATA) --metrics-s3 $(METRICS)

deploy:
	$(PY) -m scripts.deploy

monitor:
	@echo "Usage: make monitor BASELINE=s3://..."
	$(PY) -m scripts.monitor --baseline-data-s3 $(BASELINE)

pipeline-upsert:
	$(PY) -m pipeline.sagemaker_pipeline upsert

pipeline-start:
	$(PY) -m pipeline.sagemaker_pipeline start

docker-build:
	docker build -t $(ECR_REPOSITORY):$(ECR_IMAGE_TAG) -f docker/Dockerfile .

docker-push: docker-build
	aws ecr get-login-password --region $(AWS_REGION) | docker login --username AWS --password-stdin $(AWS_ACCOUNT_ID).dkr.ecr.$(AWS_REGION).amazonaws.com
	aws ecr describe-repositories --repository-names $(ECR_REPOSITORY) --region $(AWS_REGION) >/dev/null 2>&1 || \
	  aws ecr create-repository --repository-name $(ECR_REPOSITORY) --region $(AWS_REGION)
	docker tag $(ECR_REPOSITORY):$(ECR_IMAGE_TAG) $(IMAGE_URI)
	docker push $(IMAGE_URI)

cfn-deploy:
	aws cloudformation deploy \
	  --stack-name weld-defect-base \
	  --template-file infra/cloudformation.yaml \
	  --capabilities CAPABILITY_NAMED_IAM \
	  --parameter-overrides BucketSuffix=$(USER)$(shell date +%s) \
	  --region $(AWS_REGION)

pdf:
	$(PY) -m docs.generate_setup_pdf

clean:
	rm -rf runs/ manifests/ __pycache__ */__pycache__ .pytest_cache

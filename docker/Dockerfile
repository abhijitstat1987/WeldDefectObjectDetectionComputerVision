# YOLO + SageMaker training & inference image
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    LC_ALL=C.UTF-8 \
    LANG=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip \
        git wget curl ca-certificates \
        libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt

# SageMaker convention: /opt/ml is mounted at runtime
ENV PATH="/opt/program:${PATH}" \
    SAGEMAKER_PROGRAM=train.py \
    SAGEMAKER_SUBMIT_DIRECTORY=/opt/program

WORKDIR /opt/program
COPY scripts/ /opt/program/scripts/
COPY config/ /opt/program/config/

# Convenience symlinks so SageMaker's invocation `python <SAGEMAKER_PROGRAM>` works
RUN ln -sf /opt/program/scripts/train.py     /opt/program/train.py && \
    ln -sf /opt/program/scripts/inference.py /opt/program/inference.py

ENTRYPOINT ["python"]
CMD ["scripts/train.py"]

# Multi-stage Dockerfile for CC Uncertainty-Aware, Interference-Aware GPU Cluster Scheduler
# Base stage shared by both the slim K8s controller/scheduler and CUDA workload runner.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY app.py gpu_worker.py run.py ./
COPY scheduler/ ./scheduler/
COPY workloads/ ./workloads/
COPY models/ ./models/

# Slim control-plane / K8s scheduler stage (no PyTorch dependency required for scheduling/telemetry)
FROM base AS scheduler-controller
COPY data/raw/ ./data/raw/
COPY data/processed/ ./data/processed/
ENTRYPOINT ["python3", "-u", "-m", "scheduler.k8s_scheduler"]

# Full GPU workload execution stage using the pre-installed CUDA 12.8 PyTorch environment
# Build with:
#   docker build --build-context venv=./.venv -t gpu-interference-scheduler:latest .
FROM base AS workload-runner

COPY --from=venv lib/python3.12/site-packages /opt/venv/lib/python3.12/site-packages

ENV PYTHONPATH=/opt/venv/lib/python3.12/site-packages:/app \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENTRYPOINT ["python3", "-u", "-m", "workloads.runner"]

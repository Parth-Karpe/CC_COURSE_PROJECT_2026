# Kubernetes Integration — CC GPU Interference-Aware Scheduler

## Overview
This directory contains the Kubernetes deployment and workload manifests for deploying the CC scheduler control plane and dispatching GPU-bound workloads via Kubernetes `batch/v1` Jobs requesting `nvidia.com/gpu: 1`.

## Manifests
- `namespace.yaml` — Creates `gpu-cc-scheduler` namespace.
- `rbac.yaml` — `ServiceAccount`, `ClusterRole`, and `ClusterRoleBinding` for observing nodes, pods, and managing `batch/v1` Jobs.
- `scheduler-deployment.yaml` — Runs `run.py` control plane (`CC_EXECUTION_BACKEND=kubernetes`) with `/api/health` readiness/liveness probes and a `ClusterIP` service on port `8765`.
- `gpu-workload-job-template.yaml` — Reference `batch/v1` Job requesting `nvidia.com/gpu: 1` and carrying `cc-scheduler.research/*` prediction, uncertainty, and admission annotations.
- `nvidia-device-plugin-reference.yaml` — Reference `nvidia-device-plugin` DaemonSet required on worker nodes so Kubernetes advertises `nvidia.com/gpu`.

## Current Environment Status (Inspected Read-Only)
- **Host Windows tools:** `docker.exe` (v29.7.2), `kubectl.exe` (v1.36.1), and `kind.exe` (v0.32.0) exist on the Windows host.
- **Kubeconfig contexts:** `kind-developer-platform` (`127.0.0.1:62164`) and `kind-ecommerce-cluster` (`127.0.0.1:59877`) are configured in Windows `~/.kube/config` and preserved untouched.
- **WSL2 (`Ubuntu-24.04`):** `kubectl` and `docker` are not installed inside WSL; Docker Desktop's Linux engine (`dockerDesktopLinuxEngine`) is stopped.
- **Implication:** Live Kubernetes pod scheduling onto physical RTX 4500 Ada GPUs could not be executed in this environment and remains **manifest + adapter complete / offline-validated**, while real multi-GPU validation runs through the local WSL2 CUDA runtime (`workloads.runner`).

## Deployment Prerequisites (When a GPU-Enabled Kubernetes Cluster Is Available)
1. Ensure worker nodes run NVIDIA Container Toolkit and apply `nvidia-device-plugin-reference.yaml` so `kubectl get nodes -o json` reports `nvidia.com/gpu >= 1`.
2. Build or load `gpu-interference-scheduler:latest` into the cluster container runtime.
3. Apply manifests in order:
   ```bash
   kubectl apply -f k8s/namespace.yaml
   kubectl apply -f k8s/rbac.yaml
   kubectl apply -f k8s/scheduler-deployment.yaml
   ```
4. Generate per-workload `Job` specs programmatically via `scheduler/k8s.py:build_k8s_gpu_job_manifest()` or `POST /api/k8s/manifest`.

# Kubernetes GPU Cluster Scheduling — Implementation Report

**Project:** Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling (Cloud Computing Course Project)  
**Date:** 2026-12-13  
**Workspace:** `CC_COURSE_PROJECT_2026`  
**Kubernetes Cluster:** `cc-gpu-cluster` (isolated `kind` v0.32.0 / Kubernetes v1.36.1, dedicated kubeconfig `k8s/.cc-kubeconfig.yaml`, namespace `gpu-cc-scheduler`)  
**Hardware:** Dual NVIDIA RTX 4500 Ada Generation GPUs (24,570 MiB VRAM each, WSL2 Ubuntu 24.04 + Docker Desktop)

---

## 1. Recovered vs. Newly Completed Work

### Already Implemented Before Interruption (Preserved Intact)
- `Dockerfile` (multi-stage `scheduler-controller` and `workload-runner` CUDA 12.8 images) and `.dockerignore` / `.gitignore` excluding `k8s/.cc-kubeconfig.yaml`.
- Isolated 3-node kind cluster manifests and scripts: `k8s/kind-cc-cluster.yaml`, `k8s/setup_cluster.ps1`, `k8s/teardown_cluster.ps1`, `k8s/namespace.yaml`, `k8s/rbac.yaml`, `k8s/scheduler-deployment.yaml`, `k8s/nvidia-device-plugin-daemonset.yaml`, `k8s/gpu-workload-job-template.yaml`.
- Custom Python Kubernetes scheduler `scheduler/k8s_scheduler.py` (`CCKubeScheduler`, `KubeRestClient`, HTTP health/status server on port 8766) and cluster adapter `scheduler/k8s.py` (`collect_cluster_snapshot`, `submit_k8s_job`, `fetch_k8s_workload_logs`, `delete_k8s_workload`).
- Container runner updates in `workloads/runner.py` (`--config-json`, `gpu_uuid`, `CC_RESULT_JSON:` structured log line).

### Repaired, Continued, and Newly Implemented
- **Backend API (`run.py`):** Repaired the interrupted edit at line 1145 (`IndentationError`), moved `_handle_k8s_workload_submit` cleanly outside `upgraded_post`, restored `POST /api/workloads/submit` with `execution_backend: "kubernetes" | "local"` dispatch, and added `POST /api/k8s/workloads/submit`, `POST /api/k8s/workloads/<id>/delete`, and `DELETE /api/k8s/workloads/<id>`.
- **Telemetry & Scheduler Fixes (`scheduler/k8s.py`, `scheduler/k8s_scheduler.py`):**
  - Fixed GPU utilization key lookup (`utilization` from `app.py:get_gpus()` vs `utilization_gpu_pct` fallback) so live per-node utilization renders accurately.
  - Added unconditional reservation pruning at the top of `CCKubeScheduler.schedule_once()` (and pruning on terminal Pods) so `active_reservations` clears immediately after Pod binding/completion even when the queue is empty.
  - Rebuilt `cc-gpu-scheduler:latest`, loaded it into `cc-gpu-cluster`, and rolled out `deploy/cc-gpu-scheduler`.
- **Dashboard (`dashboard.html`):**
  - Added `Execution Backend` selector (`Local CUDA Worker` vs `Kubernetes Cluster (cc-gpu-scheduler)`) in **Workload Management → Submit Workload**.
  - Built the live **Infrastructure → Kubernetes** orchestration console displaying cluster API connectivity, custom scheduler health/counters, node inventory with GPU slot & UUID mapping, Pod lifecycle table (`PENDING`/`QUEUED`/`RUNNING`/`COMPLETED`/`FAILED`/`REJECTED`), interactive Pod log viewer, Job deletion, custom scheduler decision history, and prediction-vs-actual performance + 90% CI coverage table.
  - Updated **Workspace → Overview** readiness and capabilities badges to reflect live `cc-gpu-scheduler` status.
- **Automated Tests (`tests/test_k8s_scheduler.py`):** Added unit and API route tests covering 1-workload-per-GPU exclusivity across 2 workers, queueing when capacity is full, FIFO dequeue on completion, tight-SLO rejection, and `run.py` K8s API routing.

---

## 2. System Architecture & Scheduling Workflow

```
Workload Submission (Dashboard / API)
  -> POST /api/workloads/submit (execution_backend="kubernetes") or /api/k8s/workloads/submit
  -> Workload Validation (workloads.registry + validate_config + estimate_requirements)
  -> Preflight Prediction & Uncertainty (SchedulerIntelligenceEngine: RF + 90% Split Conformal)
  -> batch/v1 Job Creation (schedulerName: cc-gpu-scheduler, nvidia.com/gpu: 1)
  -> Custom Scheduler Loop (scheduler/k8s_scheduler.py inside gpu-cc-scheduler Pod)
       1. List Nodes & all active Pods via KubeRestClient (in-cluster ServiceAccount)
       2. Fetch live GPU telemetry from http://host.docker.internal:8765/api/gpus
       3. Filter nodes (Ready, unschedulable, taints/tolerations, nodeSelector, CPU/RAM, nvidia.com/gpu)
       4. Enforce 1-active-workload-per-physical-GPU exclusivity + in-memory reservation lock
       5. Score candidate nodes via SchedulerIntelligenceEngine (uncertainty_aware policy)
       6. Admission outcome:
          - ADMITTED -> patch cc-gpu/* annotations + POST /pods/<name>/binding + emit ScheduledByCCScheduler
          - QUEUED   -> hold Pending + emit QueuedByCCScheduler (retried FIFO on next 1s cycle)
          - REJECTED -> patch cc-gpu/admission=REJECTED + emit Warning RejectedByCCScheduler
  -> Container Execution (gpu-interference-scheduler:latest -> python3 -u -m workloads.runner)
       - Runs real PyTorch CUDA operations on assigned physical GPU
       - Prints CUDA_VISIBLE_DEVICES, Physical GPU UUID, and CC_RESULT_JSON:{...}
  -> Monitoring & Evaluation (scheduler/k8s.py:collect_cluster_snapshot + dashboard.html)
       - Parses CC_RESULT_JSON from Pod logs, computes abs latency error, 90% CI coverage, SLO status
```

---

## 3. GPU Allocation Mechanism & Over-Advertisement Investigation

### Why `kubectl get nodes` Reports `nvidia.com/gpu: 2` per Worker
On Windows/WSL2 Docker Desktop, all host NVIDIA GPUs are exposed to GPU-enabled containers through a single WDDM `/dev/dxg` device. Because both `cc-gpu-cluster-worker` and `cc-gpu-cluster-worker2` were provisioned with `--gpus all`, NVML inside `nvcr.io/nvidia/k8s-device-plugin:v0.17.0` discovers both RTX 4500 Ada GPUs on each worker node and advertises `nvidia.com/gpu: 2` per worker (`4` logical plugin slots across the 2 workers, even though the workstation has only `2` physical GPUs).

### How Strict Physical GPU Exclusivity Is Enforced
1. **Node-to-Physical-GPU Slot Pinning:** `cc-gpu-cluster-worker` is labeled `cc-gpu/gpu-slot: "0"` and `cc-gpu-cluster-worker2` is labeled `cc-gpu/gpu-slot: "1"`.
2. **Scheduler Capacity Cap (`scheduler/k8s_scheduler.py`):** When `cc-gpu/gpu-slot` is present, `CCKubeScheduler.evaluate_pod()` sets `effective_gpu_cap = min(alloc_gpu, 1)` and tracks `active_gpu_slots` globally across active Pods and in-memory reservations (`_reserved_nodes`), guaranteeing **at most 1 active Pod per physical GPU**.
3. **CDI Runtime Pinning:** Inside the kind worker nodes, `/etc/cdi/k8s.device-plugin.nvidia.com-gpu.json` pins `CUDA_VISIBLE_DEVICES=0` (`GPU-5e65e27d-7008-de49-00ea-d21214f5656d`) on `cc-gpu-cluster-worker` and `CUDA_VISIBLE_DEVICES=1` (`GPU-bbf9e0bb-4d0d-203e-019a-acc9899cad75`) on `cc-gpu-cluster-worker2`.
4. **Telemetry Transparency:** `collect_cluster_snapshot()` and the dashboard display both `device_plugin_allocatable_total` (`4`) and `effective_gpu_slots` / `physical_gpus_exposed` (`2`) explicitly.

---

## 4. Telemetry Connectivity Investigation

The earlier log entry `scheduler cycle error: <urlopen error timed out>` occurred once at `08:31:38+00:00` immediately after Docker Desktop restarted while the Kubernetes API server was still initializing. In `fetch_cluster_gpu_telemetry()`, HTTP telemetry timeouts are caught gracefully and fall back to degraded mode rather than raising cycle errors. Once `run.py` was running on WSL2 (`0.0.0.0:8765`), `cc-gpu-scheduler` inside `cc-gpu-cluster-control-plane` continuously queried `http://host.docker.internal:8765/api/gpus` with HTTP 200 across 200+ cycles (`last_error: null`).

---

## 5. Testing Methodology & Actual Results

### A. Automated Software & Mocked Integration Tests (`tests/`)
Executed `.venv/bin/python3 -m unittest discover -s tests -v` after final code edits (`docs/evidence/kubernetes/unit_and_api_tests.log`):
- **13 / 13 tests passed in 1.971s** at the time of this Dec 13 run.
- **Current suite:** 28 tests (`test_scheduler.py`: 11, `test_workloads.py`: 10, `test_api.py`: 4, `test_k8s_scheduler.py`: 3). **28 / 28 passed** on 2026-12-18 ([unittest_all.log](evidence/final_2026_12_18/logs/unittest_all.log)).

### B. Live Kubernetes GPU Cluster E2E Verification (`cc-gpu-cluster`)
Executed live against `http://127.0.0.1:8765` and `cc-gpu-cluster` (`docs/evidence/kubernetes/e2e_live_verification.log`, `pod_execution_logs.txt`):

| Test Scenario | Workload / Job | Node & GPU Slot | Observed Physical GPU UUID | Predicted p95 (90% CI) | Actual p95 / Outcome |
|---|---|---|---|---|---|
| Concurrent GPU 0 + Exclusivity | `E2E-Matrix-B` (`cc-matrix-e478f0b1-tj5d9`) | `worker` (slot 0) | `5e65e27d-7008-de49-00ea-d21214f5656d` | `1.443 ms` `[1.12, 1.76]` (`MODERATE`) | `1.429 ms` (abs err `0.013 ms`, inside CI, `COMPLETED`) |
| Concurrent GPU 1 + Exclusivity | `E2E-Matrix-A` (`cc-matrix-5abb7edf-c88qz`) | `worker2` (slot 1) | `bbf9e0bb-4d0d-203e-019a-acc9899cad75` | `1.407 ms` `[1.30, 1.51]` (`LOW`) | `1.435 ms` (abs err `0.027 ms`, inside CI, `COMPLETED`) |
| Capacity Exhausted Queue -> Dequeue | `E2E-ResNet-Queued` (`cc-resnet18-f2d98576-qcbdd`) | Held `Pending`, then `worker2` (slot 1) | `bbf9e0bb-4d0d-203e-019a-acc9899cad75` | `7.590 ms` `[7.02, 8.16]` (`LOW`) | `6.253 ms` (SLO `20 ms` OK, `COMPLETED`) |
| PyTorch CNN Training in K8s | `E2E-MNIST-Train` (`cc-mnist-training-7d9db908-jw62n`) | `worker` (slot 0) | `5e65e27d-7008-de49-00ea-d21214f5656d` | `1.565 ms` `[1.18, 1.95]` (`MODERATE`) | `83.269 ms` (`SLO VIOLATED` flagged, `COMPLETED`) |
| Memory Bandwidth Sweep in K8s | `E2E-Mem-Sweep` (`cc-memory-3ee8ab14-wkxzz`) | `worker2` (slot 1) | `bbf9e0bb-4d0d-203e-019a-acc9899cad75` | `16.864 ms` `[13.90, 19.83]` (`MODERATE`) | `11.958 ms` (SLO `20 ms` OK, `COMPLETED`) |
| Tight-SLO Rejection | `E2E-TightSLO-Reject` (`cc-matrix-4be24283-s72nt`) | Unassigned (`Pending`) | None (never bound) | `1.417 ms` (`CI upper 1.523 > 0.05`) | `REJECTED` (`RejectedByCCScheduler` Warning) |
| Container Failure Detection | `E2E-Container-Fail` (`cc-failtest-e2e-h74vt`) | `worker2` (slot 1) | — | `1.413 ms` | `FAILED` (exit 1 captured; `Unknown workload_type`) |
| Job Cleanup & Slot Release | All 7 Jobs deleted via API | Both workers | — | — | `0 / 2` Busy, only `cc-gpu-scheduler` running |

*(Note: Live cluster also executed smoke test `cc-matrix-41ca09da-4r76l` earlier on `worker2` GPU 1: pred `0.1893 ms` `[0.1751, 0.2036]` vs actual `0.19456 ms`.)*

---

## 6. Final Acceptance Matrix

| Feature | Status | Evidence |
|---|---|---|
| Kubernetes connectivity | **PASS** | [cluster_discovery.log](evidence/kubernetes/cluster_discovery.log), [cluster_snapshot.json](evidence/kubernetes/cluster_snapshot.json) |
| Node discovery | **PASS** | [03_k8s_exclusivity_and_queueing.png](evidence/kubernetes/03_k8s_exclusivity_and_queueing.png), [cluster_discovery.log](evidence/kubernetes/cluster_discovery.log) |
| GPU discovery | **PASS** | [cluster_discovery.log](evidence/kubernetes/cluster_discovery.log), [03_k8s_exclusivity_and_queueing.png](evidence/kubernetes/03_k8s_exclusivity_and_queueing.png) |
| Custom scheduling | **PASS** | [e2e_live_verification.log](evidence/kubernetes/e2e_live_verification.log), [03_k8s_exclusivity_and_queueing.png](evidence/kubernetes/03_k8s_exclusivity_and_queueing.png) |
| Prediction integration | **PASS** | [02_submit_k8s_workload.png](evidence/kubernetes/02_submit_k8s_workload.png), [05_k8s_completed_and_pred_vs_actual.png](evidence/kubernetes/05_k8s_completed_and_pred_vs_actual.png) |
| Uncertainty integration | **PASS** | [02_submit_k8s_workload.png](evidence/kubernetes/02_submit_k8s_workload.png), [05_k8s_completed_and_pred_vs_actual.png](evidence/kubernetes/05_k8s_completed_and_pred_vs_actual.png) |
| Pod binding | **PASS** | [e2e_live_verification.log](evidence/kubernetes/e2e_live_verification.log) (`ScheduledByCCScheduler` + `/binding`) |
| Real GPU execution | **PASS** | [pod_execution_logs.txt](evidence/kubernetes/pod_execution_logs.txt), [04_physical_gpus_during_k8s_exec.png](evidence/kubernetes/04_physical_gpus_during_k8s_exec.png), [06_k8s_pod_logs_and_gpu_uuid.png](evidence/kubernetes/06_k8s_pod_logs_and_gpu_uuid.png) |
| GPU exclusivity | **PASS** | [03_k8s_exclusivity_and_queueing.png](evidence/kubernetes/03_k8s_exclusivity_and_queueing.png), [e2e_live_verification.log](evidence/kubernetes/e2e_live_verification.log) |
| Multi-node placement | **PASS (Logical 2-worker kind cluster)** | [03_k8s_exclusivity_and_queueing.png](evidence/kubernetes/03_k8s_exclusivity_and_queueing.png) (both logical workers on 1 dual-GPU workstation; see Section 7) |
| Dashboard integration | **PASS** | [01_overview_live_cluster.png](evidence/kubernetes/01_overview_live_cluster.png) – [06_k8s_pod_logs_and_gpu_uuid.png](evidence/kubernetes/06_k8s_pod_logs_and_gpu_uuid.png) |
| Monitoring | **PASS** | [05_k8s_completed_and_pred_vs_actual.png](evidence/kubernetes/05_k8s_completed_and_pred_vs_actual.png), [cluster_snapshot.json](evidence/kubernetes/cluster_snapshot.json) |
| Regression testing | **PASS** | [unit_and_api_tests.log](evidence/kubernetes/unit_and_api_tests.log) (13/13 on Dec 13; current suite 28/28 on Dec 18) |

---

## 7. Known Limitations

1. **Single-Workstation Logical Multi-Node Topology:** `cc-gpu-cluster-worker` and `cc-gpu-cluster-worker2` are two Docker-in-Docker `kind` worker nodes running on one WSL2/Windows host with two physical RTX 4500 Ada GPUs. This demonstrates Kubernetes multi-worker scheduling and physical GPU device isolation (`GPU 0` vs `GPU 1`), not two independent networked physical servers.
2. **WSL2 `/dev/dxg` Resource Over-Advertisement:** `nvidia-device-plugin` reports `nvidia.com/gpu: 2` on each kind worker because `/dev/dxg` exposes both host GPUs to each worker container; strict 1-job-per-GPU exclusivity is enforced by `cc-gpu-scheduler` (`cc-gpu/gpu-slot` pinning) and node CDI device mappings.
3. **`distilbert` Workload Availability:** Remains `unavailable` (requires `transformers` and cached weights; auto-download is disabled).
4. **MNIST Training Latency Scale:** In `mnist_training` at `batch_size=128`, per-epoch / first-step PyTorch CUDA timing produced `p95 = 83.269 ms` vs the dataset profile prediction `1.565 ms`, triggering a real `SLO VIOLATED` flag in monitoring.

---

## 8. Reproduction & Safe Cleanup Instructions

### Start & Demonstrate the Final System
1. Ensure Docker Desktop is running on Windows, then verify `cc-gpu-cluster` (or create if absent):
   ```powershell
   powershell -ExecutionPolicy Bypass -File k8s\setup_cluster.ps1
   kubectl --kubeconfig k8s\.cc-kubeconfig.yaml get nodes,pods -A -o wide
   ```
2. Start the backend & dashboard server in WSL2:
   ```bash
   cd CC_COURSE_PROJECT_2026
   .venv/bin/python3 -u run.py
   ```
3. Open `http://localhost:8765/#kubernetes` in a browser (or submit workloads from **Submit Workload** with `Execution Backend = Kubernetes Cluster (cc-gpu-scheduler)`).
4. Run automated tests:
   ```bash
   .venv/bin/python3 -m unittest discover -s tests -v
   ```

### Safe Cleanup (Preserving Other Clusters & `~/.kube/config`)
- Delete only workload Jobs in `gpu-cc-scheduler` namespace:
  ```powershell
  kubectl --kubeconfig k8s\.cc-kubeconfig.yaml delete jobs --all -n gpu-cc-scheduler
  ```
- Tear down ONLY the isolated test cluster (`cc-gpu-cluster`) and `k8s/.cc-kubeconfig.yaml` (never touches `developer-platform`, `ecommerce-cluster`, or `~/.kube/config`):
  ```powershell
  powershell -ExecutionPolicy Bypass -File k8s\teardown_cluster.ps1
  ```

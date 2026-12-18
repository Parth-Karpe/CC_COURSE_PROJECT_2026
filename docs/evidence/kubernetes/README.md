# Kubernetes GPU Scheduling Verification Evidence (`docs/evidence/kubernetes/`)

All screenshots and logs in this directory were captured directly from the live `cc-gpu-cluster` kind cluster, the in-cluster `cc-gpu-scheduler` Pod, the `run.py` backend (`http://localhost:8765`), and real PyTorch CUDA containers executing on the workstation's two NVIDIA RTX 4500 Ada Generation GPUs on **2026-12-13**. No simulated outputs or mockup screenshots are included.

---

## 1. Screenshots

| File | Resolution | What It Proves | Validation Type |
|---|---:|---|---|
| [01_overview_live_cluster.png](01_overview_live_cluster.png) | 1440×1130 | Cluster Overview showing live `nvidia-smi` telemetry for both RTX 4500 Ada GPUs, Random Forest & split conformal calibration readiness, and live `cc-gpu-cluster` `Scheduler Online` status. | Real hardware + Live K8s API |
| [02_submit_k8s_workload.png](02_submit_k8s_workload.png) | 1440×1160 | Workload Submission UI with `Execution Backend = Kubernetes Cluster (cc-gpu-scheduler)`, live non-mutating prediction & 90% conformal interval preview (`1.40 ms [1.30, 1.51] ms`, `LOW` uncertainty) before Job creation. | Real model + Live telemetry |
| [03_k8s_exclusivity_and_queueing.png](03_k8s_exclusivity_and_queueing.png) | 1440×1690 | Captured mid-execution during concurrent 3-Job submission: Cluster API `HEALTHY`, Custom Scheduler `ONLINE` (`cycles=168, bound=2`), `2 / 2 Busy` exclusive GPU slots (`cc-gpu-cluster-worker` slot 0 running `cc-matrix-e478f0b1-tj5d9`, `cc-gpu-cluster-worker2` slot 1 running `cc-matrix-5abb7edf-c88qz`), and 3rd Pod `cc-resnet18-f2d98576-qcbdd` held `QUEUED` (`Pending`) with custom scheduler reason *"All healthy GPU worker nodes are currently executing active GPU workloads; holding Pending under 1-workload-per-physical-GPU exclusivity."* | Real hardware + Live K8s scheduling |
| [04_physical_gpus_during_k8s_exec.png](04_physical_gpus_during_k8s_exec.png) | 1440×1720 | Physical GPUs telemetry view captured simultaneously during the Kubernetes dual-Pod run: GPU 0 at `96%` util (`188.9 W`, `51°C`) and GPU 1 at `95%` util (`194.0 W`, `53°C`), proving real hardware CUDA execution inside Kubernetes Pods. | Real hardware (`nvidia-smi`) |
| [05_k8s_completed_and_pred_vs_actual.png](05_k8s_completed_and_pred_vs_actual.png) | 1440×2282 | Post-completion Infrastructure → Kubernetes view showing all 7 test Pods (`5` `COMPLETED` across `matrix`, `resnet18`, `mnist_training`, `memory`; `1` `REJECTED` on infeasible `0.05 ms` SLO; `1` `FAILED` container-error test), Custom Scheduler Decision History, and Prediction vs. Actual GPU Performance (`0.013 ms` and `0.027 ms` abs error on `matrix`, `Inside 90% CI`, SLO check). | Real hardware + Live K8s lifecycle |
| [06_k8s_pod_logs_and_gpu_uuid.png](06_k8s_pod_logs_and_gpu_uuid.png) | 1440×2518 | Infrastructure → Kubernetes Pod Log viewer inspecting `cc-mnist-training-7d9db908-jw62n` on `cc-gpu-cluster-worker`: displays `Assigned physical GPU (CUDA_VISIBLE_DEVICES): 0`, `Process-local CUDA device: cuda:0 (NVIDIA RTX 4500 Ada Generation)`, and `Physical GPU UUID: 5e65e27d-7008-de49-00ea-d21214f5656d`. | Real hardware + K8s Pod log API |

---

## 2. Logs and Artifacts

| File | Description | Validation Scope |
|---|---|---|
| [cluster_discovery.log](cluster_discovery.log) | Raw `kubectl cluster-info`, `kubectl get nodes -o wide`, GPU capacity/allocatable (`2` reported per worker via `/dev/dxg`, pinned via `cc-gpu/gpu-slot`), `kubectl get pods -A -o wide`, and `nvidia-device-plugin` startup logs. | Real K8s cluster + WSL2 GPU plugin |
| [e2e_live_verification.log](e2e_live_verification.log) | Full chronological log of the 7-Job E2E verification: concurrent 3-Job submission, `kubectl get pods` and `kubectl get events` mid-run, automatic FIFO dequeue of `cc-resnet18-f2d98576-qcbdd`, `mnist_training`, `memory`, tight-SLO rejection (`cc-matrix-4be24283-s72nt`), container failure (`cc-failtest-e2e-h74vt`), `cc-gpu-scheduler` logs, and post-cleanup verification (`0 / 2` active GPU slots). | Real hardware + Live K8s cluster |
| [pod_execution_logs.txt](pod_execution_logs.txt) | Full stdout and `CC_RESULT_JSON` records from all executed Kubernetes Pods (`matrix` on GPU 0 & GPU 1, `resnet18` on GPU 1, `mnist_training` on GPU 0, `memory` on GPU 1, and failed `cc-failtest-e2e` on GPU 1). | Real hardware CUDA containers |
| [cluster_snapshot.json](cluster_snapshot.json) | Raw JSON payload returned by `GET /api/k8s/cluster` prior to cleanup, capturing node inventory, Pod statuses, scheduler counters, decisions, and prediction-vs-actual comparisons. | Live Backend API + K8s API |
| [unit_and_api_tests.log](unit_and_api_tests.log) | Full `unittest` output (`Ran 13 tests in 1.971s — OK` on Dec 13; the current suite has 28 tests, see `../final_2026_12_18/logs/unittest_all.log`) covering `test_scheduler.py`, `test_api.py`, and `test_k8s_scheduler.py` after final edits. | Software & mocked API integration tests |

---

## 3. Infrastructure Scope Note

`cc-gpu-cluster` runs 1 control-plane container and 2 worker node containers (`cc-gpu-cluster-worker`, `cc-gpu-cluster-worker2`) on a single WSL2/Windows dual-GPU workstation (Docker Desktop + `kind` v0.32.0 / Kubernetes v1.36.1). Therefore, multi-node placement tests validate logical 2-worker Kubernetes scheduling and distinct physical GPU device isolation (`GPU 0` `5e65e27d-...` on `worker`, `GPU 1` `bbf9e0bb-...` on `worker2`), **not** two physically separate server hosts over a network.

# End-to-End Validation & Test Results

**Project:** Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling  
**Validation Date:** 2026-12-18  
**Workspace:** `CC_COURSE_PROJECT_2026` (WSL2 `Ubuntu-24.04`)  
**Virtual Environment:** `.venv`

---

## 1. Initial Environment Verification

| Check | Observed State | Notes / Evidence |
|---|---|---|
| Git Branch & Working Tree | Branch `main` @ `14cb10e`; existing modified/untracked project files preserved untouched | Inspected via `git status -s` & `git branch -v` |
| Python & PyTorch | Python `3.12.3`; PyTorch `2.11.0+cu128`; `torch.cuda.is_available() == True`; `device_count == 2` | `numpy` absent in venv (harmless PyTorch warning); pure-Python scheduler unaffected |
| Physical GPUs | GPU 0 & GPU 1: `NVIDIA RTX 4500 Ada Generation` (`24,570 MiB` VRAM each, SM `8.9`, Driver `582.16`, CUDA `13.0`) | [gpu_env_check.txt](logs/gpu_env_check.txt) |
| Docker Desktop Engine | **Stopped** (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable) | Verified via `wsl -l -v` (`docker-desktop Stopped`) and `docker ps` |
| Kubernetes Cluster | **Offline** (`kind-cc-gpu-cluster` @ `https://127.0.0.1:64075` unreachable; Windows `kind-developer-platform` @ `127.0.0.1:62164` also offline) | `k8s/.cc-kubeconfig.yaml` and `kubectl.exe` present; [k8s_status_and_manifest.json](logs/k8s_status_and_manifest.json) |
| Control Plane Server | Already running on `0.0.0.0:8765` (`python -u run.py`, PID `547`, `ThreadingHTTPServer`, not FastAPI) | Verified via `ss -tlnp`, `ps -fp 547`, `http://localhost:8765/api/health` |
| Automated Unit & API Suite | **28 / 28 tests PASSED** in `8.757s` (`python -m unittest discover -s tests -v`) | [unittest_all.log](logs/unittest_all.log) |

---

## 2. Scenario-by-Scenario Validation Results

### A. Application & Dashboard (`PASS` — Live)
- Verified `http://localhost:8765` reachable from both WSL2 and Windows.
- Validated 12 GET endpoints (`/api/health`, `/api/gpus`, `/api/model`, `/api/dataset/summary`, `/api/k8s/status`, `/api/k8s/scheduler/status`, `/api/workload-types`, `/api/generator/presets`, `/api/generator/status`, `/api/history/telemetry`, `/api/evaluation`, `/api/overview/live`) — all returned HTTP `200`. ([api_snapshot.json](logs/api_snapshot.json))
- Verified all 6 dashboard views (`#overview`, `#submit`, `#workloads`, `#intelligence`, `#kubernetes`, `#workflow`) render live backend data cleanly.
- **Note:** `run.py` uses Python's `ThreadingHTTPServer` (not FastAPI).

### B. Automatic Workload Generation (`PASS` — Dry-Run + Live Execution)
- **Dry-run plans (`workloads.generator --preset <name> --dry-run`):**
  - `bursty_mixed_ai`: 12 jobs (`bursty`, `rate=24.0/min`, `slo_mode=mixed`, `seed=42`, span `19.8s`, SLOs `0.23–55.06 ms`).
  - `periodic_balanced`: 12 jobs (`periodic`, `rate=18.0/min`, `slo_mode=moderate`, `seed=101`, span `36.7s`, SLOs `0.29–41.96 ms`).
  - `random_poisson_stress`: 16 jobs (`random`, `rate=36.0/min`, `slo_mode=tight`, `seed=7`, span `32.1s`, SLOs `0.22–29.93 ms`).
- **Live campaign executions (`POST /api/generator/start`):**
  - `bursty_mixed_ai` (`uncertainty_aware`): `12` submitted, `3` completed, `9` rejected, `0` SLO violations (`mean_actual_p95_ms = 20.4926 ms`).
  - `periodic_balanced` (`uncertainty_aware`): `12` submitted, `0` completed, `12` rejected (`90%` conformal upper bound exceeded `1.35×–1.50×` moderate SLOs on all 12 jobs).
  - `periodic_balanced` (`prediction_only`): `12` submitted, `10` completed, `2` rejected, `0` SLO violations (`mean_actual_p95_ms = 7.3379 ms`).
  - `random_poisson_stress` (`uncertainty_aware`): `16` submitted, `0` completed, `16` rejected (`1.15×–1.25×` tight SLOs below 90% conformal upper bound).
- **Finding:** Recorded genuine conservative rejection behavior under `uncertainty_aware` for tight/moderate SLO presets without altering scheduler thresholds.

### C. Workload Execution & Portfolio Coverage (`PASS` — Live CUDA + Gating Verified)
All 6 runnable workload families executed on physical RTX 4500 Ada GPUs during the live session ([final_session_workloads.json](logs/final_session_workloads.json)):

| Workload Type | Benchmark Mode Disclosure | GPU | Pred p95 (ms) | Actual p50 / p95 / p99 (ms) | Throughput | Peak VRAM (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `matrix` | Pure PyTorch FP16 CUDA matmul (`4096×4096`) | 1 | 1.8827 | 1.36 / **1.41** / 1.44 | 689.8 ops/sec | 1992.1 | `COMPLETED` |
| `resnet18` | `random_init_benchmark` (no pretrained weights) | 1 | 6.4506 | 4.73 / **4.78** / 4.82 | 4724.3 images/sec | 215.9 | `COMPLETED` |
| `mnist_training` | `synthetic_28x28_training_benchmark` (no IDX files) | 0 | 1.9751 | 0.97 / **1.45** / 1.80 | 20449.0 samples/sec | 34.3 | `COMPLETED` |
| `memory` | FP32 multi-tensor bandwidth sweep (`3×1024 MiB`) | 0 | 33.1893 | 24.24 / **24.84** / 25.02 | 242.5 GB/sec | 3072.0 | `COMPLETED` |
| `transformer_nlp` | Synthetic 6-layer FP16 `TransformerEncoder` | 1 | 2.1861 | 0.91 / **1.73** / 1.82 | 7297.4 samples/sec | 1298.2 | `COMPLETED` |
| `llm_inference` | Synthetic 6-layer FP16 causal decoder + KV-cache | 1 | 28.8279 | 22.81 / **29.05** / 29.40 | 1080.7 tokens/sec | 1742.3 | `COMPLETED` |
| `distilbert` | Conditional HuggingFace DistilBERT sentiment | — | — | — | — | — | **HTTP 422 (`missing_dependency`)** |

### D. Interference Prediction & Model Evaluation (`PASS` — Stored Evaluation + Live Inference)
- Verified `36` pre-launch features in `models/interference_model.json` and live `/api/predict` responses ([predict_previews.json](logs/predict_previews.json)).
- Top Random Forest importances: `corunner_vram_gb` (`0.30203`), `corunner_compute_sum` (`0.11162`), `cross_compute_membw` (`0.11151`), `corunner_membw_sum` (`0.07320`).
- Held-out test set (`n=38`, `100` train / `44` cal / `38` test scenario-grouped split):
  - `heuristic_baseline`: MAE `0.3722`, RMSE `0.5333`, MAPE `29.09%`, $R^2$ `0.2661` (Lat. MAE `1.9723 ms`)
  - `ridge_regression`: MAE `0.4084`, RMSE `0.5313`, MAPE `33.52%`, $R^2$ `0.2714` (Lat. MAE `2.9644 ms`)
  - `random_forest` (deployed, 45 trees): MAE **`0.3164`**, RMSE **`0.4651`**, MAPE **`25.12%`**, $R^2$ **`0.4418`** (Lat. MAE `2.3803 ms`)
  - `gradient_boosted_trees`: MAE `0.4027`, RMSE `0.6274`, MAPE `31.84%`, $R^2$ **`-0.0160`** (honestly recorded negative $R^2$ due to overfitting on `n=100` train rows)

### E. Uncertainty Estimation & Conformal Prediction (`PASS`)
- Calibration (`n_cal=44`, $\alpha=0.10$): `q_normalized = 1.510874`, `q_standard = 0.614308`.
- Held-out test (`n=38`): Locally-weighted conformal achieves **92.1%** empirical coverage (`1.1719×` mean width) vs **78.9%** standard conformal (`1.2026×`).
- Live `/api/predict` validation: `ResNet18-Feasible` (`pred=6.3707 ms`, `90% CI=[3.4184, 9.3229] ms <= 15.0 ms` -> `ADMIT`) vs `LLM-TightSLO` (`pred=28.7298 ms`, `90% CI=[15.619, 41.8407] ms > 5.0 ms` -> `REJECT`).

### F. Causal Historical Telemetry (`PASS` — Live Store + Offline Causal Eval)
- Live `/api/history/telemetry` showed `18,206` telemetry samples and `299` run records across `24h`, `7d`, and `30d` windows with `balanced_50_30_20` (`0.50 / 0.30 / 0.20`) active.
- Offline causal evaluation across `183` stored runs (`12` with SLO outcomes) preserved verbatim:
  - `recent_only_100_0_0`: MAE `0.6220×`, SLO risk accuracy **`83.3%`** (`93.6%` on live store).
  - `weekly_only_0_100_0` & `monthly_only_0_0_100`: MAE **`0.6133×`**, SLO risk accuracy `66.7%`.
  - `balanced_50_30_20`: MAE `0.6164×`, SLO risk accuracy `75.0%` (`89.4%` on live store).
  - `recency_70_20_10`: MAE `0.6180×`, SLO risk accuracy `75.0%`.
  - `uniform_34_33_33`: MAE `0.6152×`, SLO risk accuracy `75.0%`.

### G. 5-Policy Scheduling Comparison (`PASS` — Offline Replay & Live 2-GPU Separated)
- **Offline Held-Out Trace Replay (`n=38`):**
  - `k8s_default_resource`: 38/0/0, `68.4%` SLO viol., p95 `17.80 ms`, throughput `3458.7`, delay `0.00s`, overhead `8.08 ms`.
  - `gpu_availability_resource`: 38/0/0, `42.1%` SLO viol., p95 `13.23 ms`, throughput `4112.2`, delay `0.00s`, overhead `7.92 ms`.
  - `baseline_heuristic`: 38/0/0, `42.1%` SLO viol., p95 `13.23 ms`, throughput `4112.2`, delay `0.00s`, overhead `7.87 ms`.
  - `prediction_only`: 11/8/19, `0.0%` SLO viol., p95 `9.43 ms`, throughput `6107.6`, delay `1.06s`, overhead `7.90 ms`.
  - `uncertainty_aware`: 9/10/19, `0.0%` SLO viol., p95 **`7.00 ms`**, throughput **`7115.8`**, delay `1.25s`, overhead `7.92 ms`.
- **Live 2-GPU Hardware Validation (`n=10` requests/policy, `50` live trials):**
  - `k8s_default_resource`: 10/0/0, `40.0%` SLO viol., p50/p95/p99 `5.69/6.99/7.93 ms`, GPU `56.97%`, overhead `8.56 ms`.
  - `gpu_availability_resource`: 10/0/0, `40.0%` SLO viol., p50/p95/p99 `5.87/6.98/7.85 ms`, GPU `56.55%`, overhead `8.49 ms`.
  - `baseline_heuristic`: 10/0/0, `40.0%` SLO viol., p50/p95/p99 `5.77/6.82/11.18 ms`, GPU `58.27%`, overhead `8.54 ms`.
  - `prediction_only`: 4/2/4, `50.0%` SLO viol., p50/p95/p99 `4.80/5.20/5.54 ms`, GPU `47.74%`, delay `1.02s`, overhead `8.71 ms`.
  - `uncertainty_aware`: 2/4/4, **`0.0%` SLO viol.**, p50/p95/p99 **`0.92/1.54/1.91 ms`**, GPU `9.75%`, delay `2.02s`, overhead `8.81 ms`.

### H. Admission Control (`PASS` — Live Decisions)
- Demonstrated all 3 outcomes live ([admission_outcomes_after_completion.json](logs/admission_outcomes_after_completion.json)):
  - `ADMIT`: `Live-Admit-Matrix-1` admitted on GPU 1 (`interval_upper_ms=2.6917 <= 10.0 ms`).
  - `QUEUE` -> Dequeue: `Live-Queue-ResNet18-3` queued while both GPUs were busy (`one_active_job_per_physical_gpu`), then automatically dequeued onto GPU 1 and completed (`actual p95 = 4.908 ms <= 20.0 ms`).
  - `REJECT`: `Live-Reject-LLM-TightSLO` rejected on re-evaluation (`interval_upper_ms=41.7923 > 5.0 ms`).

### I. Kubernetes Integration (`OFFLINE CLUSTER` — Adapter, Manifests & Mocked Tests Verified)
- `GET /api/k8s/status` accurately reported `integration_mode: "manifests_and_adapter_ready_cluster_offline"`, `api_reachable: false`, `kind-cc-gpu-cluster` (`https://127.0.0.1:64075`) unreachable, and Docker Desktop stopped.
- `POST /api/k8s/manifest` generated a valid `batch/v1` Job requesting `nvidia.com/gpu: 1` with `cc-scheduler.research/*` / `cc-gpu/*` metadata.
- `tests/test_k8s_scheduler.py` (`3/3` mocked API tests) and `TestKubernetesOfflineIntegration` (`1/1`) passed; no live Kubernetes Pods were fabricated or executed.

### J. Failure Handling & Reliability (`PASS` — Non-Destructive Live & Unit Checks)
- Invalid workload type (`POST /api/workloads/submit` `"invalid_unknown_workload"`): `HTTP 400` (`Unknown workload_type`).
- Missing dependency (`distilbert`): `HTTP 422` (`transformers` & cached weights missing).
- Negative SLO (`latency_slo_ms=-5.0`): `HTTP 400` (`Latency SLO must be positive.`).
- Offline Kubernetes submission (`POST /api/k8s/workloads/submit`): `HTTP 502` (`Kubernetes API submission failed: Connection refused`).
- Runner CLI unsupported type (`workloads.runner`): exit code `1` with structured `CC_RESULT_JSON` `status="FAILED"`.
- Unavailable GPU telemetry (`SchedulerIntelligenceEngine.schedule`): clean fallback `status="ERROR", reason="GPU telemetry unavailable."`. ([failure_handling_checks.json](logs/failure_handling_checks.json))

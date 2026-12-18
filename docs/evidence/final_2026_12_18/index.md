# Evidence Index — Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling

**Collection Date:** 2026-12-18  
**Project Directory:** `CC_COURSE_PROJECT_2026`  
**Virtual Environment:** `.venv` (Python `3.12.3`, PyTorch `2.11.0+cu128`, CUDA `True`)  
**Hardware Testbed:** Dual NVIDIA RTX 4500 Ada Generation GPUs (`24,570 MiB` VRAM each, SM `8.9`, Driver `582.16`, CUDA `13.0`, WSL2 `Ubuntu-24.04`)  
**Final Screenshot Count:** **15 / 15** (`artifacts/evidence/final/`)

> **Evidence Integrity Policy:** All screenshots in `final/` are composed strictly from genuine UI captures (`raw/`), live REST API responses, hardware `nvidia-smi` outputs, and verified execution/evaluation logs (`logs/`). Live CUDA execution, offline trace replay, dry-run planning, and mocked Kubernetes unit tests are explicitly separated and labeled.

---

## Final Screenshot Summary

| No. | Final File | Scenario Name | Validation Type | Primary Raw & Log Sources |
|---|---|---|---|---|
| 01 | [01_application_overview.png](final/01_application_overview.png) | Application Overview & Health | **Live Application & API** | [01_overview.png](raw/01_overview.png), [api_snapshot.json](logs/api_snapshot.json) |
| 02 | [02_gpu_environment.png](final/02_gpu_environment.png) | GPU Environment & CUDA Inventory | **Live Hardware Verification** | [gpu_env_check.txt](logs/gpu_env_check.txt), [api_snapshot.json](logs/api_snapshot.json), [01_overview.png](raw/01_overview.png) |
| 03 | [03_automatic_workload_generation.png](final/03_automatic_workload_generation.png) | Automatic Workload Generation | **Dry-Run Plan + Live Execution** | [generator_presets_dryrun.json](logs/generator_presets_dryrun.json), [03_submit_generator.png](raw/03_submit_generator.png), `logs/campaign_*.json` |
| 04 | [04_workload_execution.png](final/04_workload_execution.png) | Workload Submission & Execution | **Live CUDA Execution** | [02_submit_predict.png](raw/02_submit_predict.png), [04b_workloads_details.png](raw/04b_workloads_details.png) |
| 05 | [05_ai_workload_families.png](final/05_ai_workload_families.png) | AI & Compute Workload Families | **Live CUDA Benchmarks + Dependency Gate** | [final_session_workloads.json](logs/final_session_workloads.json), [failure_handling_checks.json](logs/failure_handling_checks.json), [04b_workloads_details.png](raw/04b_workloads_details.png) |
| 06 | [06_interference_prediction.png](final/06_interference_prediction.png) | Interference Prediction & Features | **Live Inference + Held-Out Test** | `models/interference_model.json`, [predict_previews.json](logs/predict_previews.json), [05b_intelligence_wide.png](raw/05b_intelligence_wide.png) |
| 07 | [07_conformal_uncertainty.png](final/07_conformal_uncertainty.png) | Conformal Uncertainty Estimation | **Model Calibration + Live Bounds** | [predict_previews.json](logs/predict_previews.json), [05b_intelligence_wide.png](raw/05b_intelligence_wide.png) |
| 08 | [08_slo_admission_control.png](final/08_slo_admission_control.png) | SLO Admission Control (ADMIT/QUEUE/REJECT) | **Live Scheduler Decisions** | [admission_outcomes_after_completion.json](logs/admission_outcomes_after_completion.json), [05b_intelligence_wide.png](raw/05b_intelligence_wide.png), [04c_workloads_rejected.png](raw/04c_workloads_rejected.png) |
| 09 | [09_historical_telemetry.png](final/09_historical_telemetry.png) | Causal Historical Telemetry (24h/7d/30d) | **Live Store + Causal Replay** | [05b_intelligence_wide.png](raw/05b_intelligence_wide.png), `results/eval/scheduler_evaluation.json` |
| 10 | [10_scheduler_comparison.png](final/10_scheduler_comparison.png) | 5-Policy Scheduling Comparison | **Offline Replay + Live 2-GPU (Separated)** | [05b_intelligence_wide.png](raw/05b_intelligence_wide.png), `results/eval/scheduler_evaluation.json` |
| 11 | [11_live_gpu_experiment.png](final/11_live_gpu_experiment.png) | Live Dual-GPU Experiment | **Live 2-GPU Hardware Execution** | [nvidia_smi_during_live_exec.txt](logs/nvidia_smi_during_live_exec.txt), [overview_live_busy.png](raw/overview_live_busy.png), `results/eval/live_scheduler_trials.csv` |
| 12 | [12_kubernetes_integration.png](final/12_kubernetes_integration.png) | Kubernetes Integration & Manifests | **Offline Cluster + Adapter + Mocked Tests** | [06_kubernetes.png](raw/06_kubernetes.png), [07c_workflow_k8s_manifest.png](raw/07c_workflow_k8s_manifest.png), [k8s_status_and_manifest.json](logs/k8s_status_and_manifest.json), [unittest_all.log](logs/unittest_all.log) |
| 13 | [13_failure_handling.png](final/13_failure_handling.png) | Failure Handling & Recovery | **Live Error Handling + Unit Tests** | [failure_handling_checks.json](logs/failure_handling_checks.json), [unittest_all.log](logs/unittest_all.log) |
| 14 | [14_model_dataset_evaluation.png](final/14_model_dataset_evaluation.png) | Model & Dataset Evaluation | **Trained Model & Dataset Evaluation** | [api_snapshot.json](logs/api_snapshot.json), `results/eval/scheduler_evaluation.json`, [05b_intelligence_wide.png](raw/05b_intelligence_wide.png) |
| 15 | [15_end_to_end_workflow.png](final/15_end_to_end_workflow.png) | End-to-End Architecture & Trace | **Architecture + Live Execution Trace** | [07_workflow.png](raw/07_workflow.png), [01_overview.png](raw/01_overview.png), [final_session_workloads.json](logs/final_session_workloads.json) |

---

## Detailed Evidence Descriptions

### 01 — `01_application_overview.png`
- **Scenario:** Application startup, API health validation, and main dashboard overview.
- **Demonstrates:** `run.py` serving on `http://localhost:8765`, `GET /api/health` returning `uncertainty_aware` mode with `model_loaded: true` and `one_active_job_per_physical_gpu` exclusivity, 12 validated GET endpoints, and the `#overview` UI showing both GPUs, KPI cards, live telemetry charts, and recent workloads.
- **Validation Type:** Live running server (`python -u run.py`, PID `547`).
- **Command / Endpoints:** `GET /api/health`, `/api/gpus`, `/api/workload-types`, `/api/model`, `/api/dataset/summary`, `/api/history/telemetry`, `/api/evaluation`, `/api/k8s/status`, `/api/generator/presets`, `/api/overview/live`.
- **Log / Result File:** [api_snapshot.json](logs/api_snapshot.json).
- **Limitations:** Note that `run.py` implements the HTTP control plane using Python's built-in `ThreadingHTTPServer` rather than FastAPI.

### 02 — `02_gpu_environment.png`
- **Scenario:** Physical GPU and PyTorch CUDA environment verification.
- **Demonstrates:** Dual `NVIDIA RTX 4500 Ada Generation` GPUs (`24,570 MiB` VRAM each, compute capability `SM 8.9`), Driver `582.16`, CUDA `13.0` (`nvidia-smi`), PyTorch `2.11.0+cu128` (`torch.cuda.is_available() == True`, `device_count() == 2`), `/api/gpus` live telemetry JSON, and `#overview` GPU hardware cards.
- **Validation Type:** Live hardware verification on WSL2 `Ubuntu-24.04`.
- **Command / Endpoints:** `nvidia-smi`, `.venv/bin/python` CUDA probe, `GET /api/gpus`.
- **Log / Result File:** [gpu_env_check.txt](logs/gpu_env_check.txt), [api_snapshot.json](logs/api_snapshot.json).
- **Limitations:** Importing `torch` emits a harmless NumPy warning because `numpy` is not installed in `gpu-scheduler-env`; all core scheduler/workload modules are pure Python + PyTorch and unaffected.

### 03 — `03_automatic_workload_generation.png`
- **Scenario:** Automatic workload generator dry-run planning and live multi-preset campaign execution.
- **Demonstrates:** Deterministic dry-run plans for `bursty_mixed_ai` (`12` jobs, bursty), `periodic_balanced` (`12` jobs, periodic), and `random_poisson_stress` (`16` jobs, Poisson random), alongside the `#submit` generator UI and live execution results across all 3 presets.
- **Validation Type:** Dry-run plan generation (`--dry-run`) paired with live CUDA campaign execution (`POST /api/generator/start`).
- **Command / Endpoints:** `python -m workloads.generator --preset <name> --dry-run` and `POST /api/generator/start`.
- **Log / Result File:** [generator_presets_dryrun.json](logs/generator_presets_dryrun.json), [campaign_bursty_mixed_ai.json](logs/campaign_bursty_mixed_ai.json), [campaign_periodic_balanced.json](logs/campaign_periodic_balanced.json), [campaign_periodic_balanced_prediction_only.json](logs/campaign_periodic_balanced_prediction_only.json), [campaign_random_poisson_stress.json](logs/campaign_random_poisson_stress.json).
- **Limitations:** Under `uncertainty_aware`, 100% of `periodic_balanced` (`1.35×–1.50×` SLOs) and `random_poisson_stress` (`1.15×–1.25×` SLOs) were rejected because the 90% conformal upper bound exceeds `1.50×` isolated p95; running `periodic_balanced` under `prediction_only` yielded `10/12` completed (`83.3%` admission, `0` SLO violations).

### 04 — `04_workload_execution.png`
- **Scenario:** Workload configuration, placement preview, submission, and measured execution result.
- **Demonstrates:** End-to-end UI flow from `#submit` (`ResNet18-Preview-Probe`, `SLO=15 ms`, co-location preview checked, GPU 0 vs GPU 1 comparison, `ADMIT` on GPU 1) to `#workloads` showing completed runs with predicted p95, measured actual p95, 90% CI, throughput (`4724.3 images/sec`), peak VRAM (`215.9 MiB`), and SLO compliance (`20.0 ms (OK)`).
- **Validation Type:** Live submission and CUDA execution on local worker.
- **Command / Endpoints:** `POST /api/predict`, `POST /api/workloads/submit`, `GET /api/workloads`.
- **Log / Result File:** [final_session_workloads.json](logs/final_session_workloads.json).
- **Limitations:** Executed on local CUDA worker (`execution_backend="local"`); Kubernetes backend is offline.

### 05 — `05_ai_workload_families.png`
- **Scenario:** Workload execution across all supported workload families and DistilBERT dependency gating.
- **Demonstrates:** Real CUDA execution metrics (`p50`, `p95`, `p99`, throughput, `peak_allocated_vram_mb`, GPU assignment, predicted vs observed p95) for all 6 runnable families (`matrix`, `resnet18`, `mnist_training`, `memory`, `transformer_nlp`, `llm_inference`), plus genuine `HTTP 422 missing_dependency` gating for `distilbert`.
- **Validation Type:** Live CUDA execution + live dependency check.
- **Command / Endpoints:** `POST /api/workloads/submit`, `GET /api/workload-types`.
- **Log / Result File:** [final_session_workloads.json](logs/final_session_workloads.json), [failure_handling_checks.json](logs/failure_handling_checks.json).
- **Limitations:** `resnet18` runs in `random_init_benchmark` mode (no `torchvision`/cached weights) and `mnist_training` runs in `synthetic_28x28_training_benchmark` mode (no IDX files); `transformer_nlp` and `llm_inference` are lightweight synthetic FP16 PyTorch benchmarks; `distilbert` is unavailable because `transformers` and cached weights are not installed (auto-download disabled).

### 06 — `06_interference_prediction.png`
- **Scenario:** Pre-launch feature extraction, Random Forest slowdown prediction, and model comparison.
- **Demonstrates:** The 36 canonical pre-launch features, top RF split importances (`corunner_vram_gb = 0.30203`, `corunner_compute_sum = 0.11162`, `cross_compute_membw = 0.11151`), live `/api/predict` output (`ResNet18` isolated vs `TransformerNLP` co-location preview), and `#intelligence` held-out model test table & predicted-vs-actual chart.
- **Validation Type:** Live `/api/predict` inference + held-out test evaluation (`n=38`).
- **Command / Endpoints:** `POST /api/predict`, `GET /api/model`.
- **Log / Result File:** [predict_previews.json](logs/predict_previews.json), `models/interference_model.json`.
- **Limitations:** Live production execution enforces 1 active job per physical GPU; co-location interference prediction is demonstrated via `/api/predict` (`allow_colocation_preview: true`) and held-out multi-job test runs.

### 07 — `07_conformal_uncertainty.png`
- **Scenario:** Locally-weighted split conformal uncertainty estimation and SLO comparison.
- **Demonstrates:** Point prediction, calibration quantiles (`n_cal=44`, `q_normalized=1.510874`, `q_standard=0.614308`), live 90% CI bounds vs target SLO (`ResNet18-Feasible` `upper=9.3229 <= 15.0 ms` -> `ADMIT`; `LLM-TightSLO` `upper=41.8407 > 5.0 ms` -> `REJECT`), multi-alpha coverage (`94.7%` / `92.1%` / `81.6%` adaptive vs `89.5%` / `78.9%` / `76.3%` standard), and leave-one-type-out OOD shift behavior.
- **Validation Type:** Conformal calibration on held-out test (`n=38`) + live `/api/predict`.
- **Command / Endpoints:** `POST /api/predict`, `GET /api/evaluation`.
- **Log / Result File:** [predict_previews.json](logs/predict_previews.json), `results/eval/scheduler_evaluation.json`.
- **Limitations:** Under OOD workload-type shift, `matrix` drops slightly below 90% (`87.5%`), and `resnet18` drops to `58.8%` (`RESEARCH_REPORT.md`), while `llm_inference` (`95.8%`), `memory` (`100.0%`), and `mnist_training` (`100.0%`) hold coverage.

### 08 — `08_slo_admission_control.png`
- **Scenario:** Live SLO admission control (`ADMIT`, `QUEUE`, `REJECT`).
- **Demonstrates:** Three verified live outcomes under `uncertainty_aware`: (1) immediate `ADMIT` (`Live-Admit-Matrix-1` on GPU 1, `upper=2.6917 <= 10.0 ms`), (2) `QUEUE` -> FIFO dequeue (`Live-Queue-ResNet18-3` queued when both GPUs were occupied, then admitted on GPU 1 and completed at `4.908 ms`), and (3) `REJECT` (`Live-Reject-LLM-TightSLO`, `upper=41.7923 > 5.0 ms`), plus `#intelligence` decision history and `#workloads` rejected filter.
- **Validation Type:** Live scheduler decisions on running server.
- **Command / Endpoints:** `POST /api/workloads/submit`, `GET /api/workloads`, `GET /api/history`.
- **Log / Result File:** [admission_outcomes_after_completion.json](logs/admission_outcomes_after_completion.json).
- **Limitations:** None for local CUDA admission control.

### 09 — `09_historical_telemetry.png`
- **Scenario:** Causal 24h / 7d / 30d historical telemetry and weighting strategy comparison.
- **Demonstrates:** Live `HistoricalTelemetryStore` (`18,206` telemetry samples, `299` run records at capture time, `full` 24h/7d/30d coverage, effective `0.50/0.30/0.20` weights, per-GPU historical utilization/power/slowdown/category mix) alongside the full 6-strategy causal evaluation (`recent_only_100_0_0`, `weekly_only_0_100_0`, `monthly_only_0_0_100`, `balanced_50_30_20`, `recency_70_20_10`, `uniform_34_33_33`) on `183` stored runs (`12` with SLO outcomes).
- **Validation Type:** Live historical store (`/api/history/telemetry`) + causal offline replay (`scheduler_evaluation.json`).
- **Command / Endpoints:** `GET /api/history/telemetry`, `GET /api/evaluation`.
- **Log / Result File:** [api_snapshot.json](logs/api_snapshot.json), `results/eval/scheduler_evaluation.json`.
- **Limitations:** `balanced_50_30_20` (`75.0%` offline / `89.4%` live store SLO risk accuracy, `0.6164×` MAE) is not universally optimal; `recent_only_100_0_0` achieves higher SLO risk accuracy (`83.3%` / `93.6%`) at higher slowdown MAE (`0.6220×` offline), while `weekly_only`/`monthly_only` achieve lower offline MAE (`0.6133×`) with lower SLO risk accuracy (`66.7%`).

### 10 — `10_scheduler_comparison.png`
- **Scenario:** 5-policy cluster scheduling comparison.
- **Demonstrates:** Identical-condition evaluation across `k8s_default_resource`, `gpu_availability_resource`, `baseline_heuristic`, `prediction_only`, and `uncertainty_aware`, showing Admit/Queue/Reject counts, SLO violation rate, p50/p95/p99 latency, throughput, GPU utilization, queue delay, and scheduling overhead (`7.87–8.81 ms`), clearly separating **Offline Trace Replay (`n=38`)** from **Live 2-GPU Hardware Validation (`n=10`/policy)**.
- **Validation Type:** Offline trace replay + stored live 2-GPU hardware validation (explicitly separated).
- **Command / Endpoints:** `GET /api/evaluation`, `python -u -m experiments.evaluate_schedulers --seed 42 --live-trials 2`.
- **Log / Result File:** `results/eval/scheduler_evaluation.json`, `results/eval/live_scheduler_trials.csv`.
- **Limitations:** `uncertainty_aware` eliminates live SLO violations (`0.0%` vs `40.0%–50.0%` for other policies) by accepting lower immediate admission (`20%` live, `23.7%` replay) and higher queue delay (`2.02s` live, `1.25s` replay).

### 11 — `11_live_gpu_experiment.png`
- **Scenario:** Live dual-GPU concurrent execution & hardware utilization verification.
- **Demonstrates:** Simultaneous CUDA workloads executing on GPU 0 (`99%` util, `4,264 MiB`, `Capture-Busy-Memory-7s`) and GPU 1 (`94%` util, `2,244 MiB`, `Capture-Busy-Matrix-7s`) with real `/python3.12` CUDA processes in `nvidia-smi` while a 3rd workload (`Capture-Queued-ResNet18`) waits `QUEUED` in `#overview`, paired with the 5-policy live 2-GPU hardware summary.
- **Validation Type:** Live dual-GPU hardware execution.
- **Command / Endpoints:** `nvidia-smi`, `POST /api/workloads/submit`, `GET /api/overview/live`.
- **Log / Result File:** [nvidia_smi_during_live_exec.txt](logs/nvidia_smi_during_live_exec.txt), [live_busy_snapshot.json](logs/live_busy_snapshot.json), `results/eval/live_scheduler_trials.csv`.
- **Limitations:** Single workstation with two RTX 4500 Ada GPUs.

### 12 — `12_kubernetes_integration.png`
- **Scenario:** Kubernetes integration inspection, offline status, Job manifest generation, and mocked scheduler tests.
- **Demonstrates:** Genuine `OFFLINE` state of `kind-cc-gpu-cluster` (`https://127.0.0.1:64075` unreachable; Docker Desktop stopped), `#kubernetes` dashboard offline status, `#workflow` Kubernetes manifest inspector (`POST /api/k8s/manifest` producing a `batch/v1` Job requesting `nvidia.com/gpu: 1` with `cc-gpu/*` annotations), and `tests/test_k8s_scheduler.py` passing via mocked APIs.
- **Validation Type:** Live offline cluster probe + manifest generation + **mocked unit tests only**.
- **Command / Endpoints:** `GET /api/k8s/status`, `POST /api/k8s/manifest`, `unittest tests/test_k8s_scheduler.py`.
- **Log / Result File:** [k8s_status_and_manifest.json](logs/k8s_status_and_manifest.json), [unittest_all.log](logs/unittest_all.log).
- **Limitations:** Live Kubernetes Pod scheduling did not execute during this validation because Docker Desktop and `kind-cc-gpu-cluster` are offline; mocked unit tests do not substitute for live cluster execution.

### 13 — `13_failure_handling.png`
- **Scenario:** Failure handling, input validation, dependency gating, and scheduler fallback.
- **Demonstrates:** Non-crashing responses for (1) unknown `workload_type` (`HTTP 400`), (2) missing dependency `distilbert` (`HTTP 422`), (3) invalid negative SLO (`HTTP 400`), (4) offline Kubernetes submit (`HTTP 502 Connection refused`), (5) `workloads.runner` CLI failure (`rc=1`, `CC_RESULT_JSON` with `status: "FAILED"`), and (6) `SchedulerIntelligenceEngine` unavailable-telemetry fallback (`status: "ERROR"`, `reason: "GPU telemetry unavailable."`), alongside `28/28` unit tests passing.
- **Validation Type:** Live error handling & unit tests.
- **Command / Endpoints:** `POST /api/workloads/submit`, `POST /api/k8s/workloads/submit`, `python -m workloads.runner`, `unittest discover -s tests -v`.
- **Log / Result File:** [failure_handling_checks.json](logs/failure_handling_checks.json), [unittest_all.log](logs/unittest_all.log).
- **Limitations:** Intentionally avoided destructive chaos tests (e.g., killing the running control-plane server or corrupting persistent CSVs).

### 14 — `14_model_dataset_evaluation.png`
- **Scenario:** Dataset summary and 4-model held-out evaluation.
- **Demonstrates:** Expanded `v2` dataset (`182` real CUDA runs, `2,492` telemetry rows, `12` profiles, `36` features, `100/44/38` scenario-grouped split, mean slowdown across `isolated` `1.0000×` up to `colocated_3way` `2.6173×`) and all 4 predictors on `n=38` held-out test runs (`heuristic_baseline`, `ridge_regression`, `random_forest` with `MAE=0.3164, RMSE=0.4651, MAPE=25.12%, R²=0.4418`, and `gradient_boosted_trees` honestly showing negative `R²=-0.0160`).
- **Validation Type:** Stored dataset & model evaluation (`v2`).
- **Command / Endpoints:** `GET /api/dataset/summary`, `GET /api/model`, `GET /api/evaluation`.
- **Log / Result File:** [api_snapshot.json](logs/api_snapshot.json), `models/interference_model.json`, `results/eval/scheduler_evaluation.json`.
- **Limitations:** `gradient_boosted_trees` overfits on `n=100` training samples (`R²=-0.0160`), validating why `random_forest` is selected as the deployed predictor.

### 15 — `15_end_to_end_workflow.png`
- **Scenario:** Complete 12-stage scheduling architecture and live chronological execution trace.
- **Demonstrates:** Interactive `#workflow` 12-stage architecture diagram paired with the verbatim `stage_history` of `Capture-Queued-ResNet18` (`bce8cfdf97`): `SUBMITTED` (`12:41:41`) → `CHARACTERIZED` (`1088 MiB`) → `PREDICTED` → `QUEUED` (both GPUs occupied) → `ALLOCATED` (`GPU 1` at `12:41:45`) → `RUNNING` → `COMPLETED` (`p95=4.7757 ms` at `12:41:47`, `SLO=20.0 ms OK`), alongside `#overview` 7-stage pipeline UI.
- **Validation Type:** Live end-to-end execution trace.
- **Command / Endpoints:** `GET /api/workloads`, `#workflow`, `#overview`.
- **Log / Result File:** [final_session_workloads.json](logs/final_session_workloads.json).
- **Limitations:** Trace demonstrates the local CUDA execution path (stages 7–8 dispatch to local GPU slot rather than a live Kubernetes Pod binding).

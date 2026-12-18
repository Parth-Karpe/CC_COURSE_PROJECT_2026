# Research Report: Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling

**Hardware Testbed:** Dual NVIDIA RTX 4500 Ada Generation GPUs (`24,569 MiB` / `24,570 MiB` VRAM each, CUDA `13.0` / Driver `582.16`, PyTorch `2.11.0+cu128` on WSL2 Ubuntu `24.04`).  
**Scope Separation:** Strictly cluster-level placement, interference prediction, conformal uncertainty estimation, causal historical telemetry characterization, and SLO-aware admission control (independent of single-GPU CUDA execution control).

---

## 1. System Architecture & Scheduling Algorithm

### End-to-End Architecture

```mermaid
flowchart LR
  A["Workload Submission / Generator<br/>(workloads/generator.py · bursty/random/periodic)"] --> B["Workload & Cluster Characterization<br/>(scheduler/characterization.py · 36 features)"]
  H["Causal Historical Telemetry Store<br/>(scheduler/history.py · 24h/7d/30d)"] --> B
  T["Live GPU & Pod State<br/>(nvidia-smi + JOBS_LOCK / KubeRestClient)"] --> B
  B --> C["Random Forest Slowdown Predictor<br/>(scheduler/predictor.py · 45 trees)"]
  C --> D["Locally-Weighted Split Conformal<br/>(scheduler/uncertainty.py · alpha=0.10)"]
  D --> E["SLO-Aware Admission Control<br/>(scheduler/admission.py · ADMIT/QUEUE/REJECT)"]
  E --> F["Placement & Execution<br/>(run.py local CUDA or CCKubeScheduler -> K8s Job)"]
  F --> G["Actual Metrics, CSV & History Feedback<br/>(workloads.runner + /api/overview/live)"]
  G --> H
```

### Proposed Scheduling Decision Algorithm (`uncertainty_aware`)

```mermaid
flowchart TD
  S1["1. Validate workload & estimate VRAM"] --> S2["2. Fetch live GPU telemetry + active jobs + causal 24h/7d/30d history"]
  S2 --> S3["3. Filter VRAM >= req + 512 MiB & 1-job-per-GPU exclusivity"]
  S3 -->|No eligible GPU| Q1["Return QUEUED (wait for GPU slot)"]
  S3 -->|Eligible GPUs exist| S4["4. Compute 36 pre-launch features per candidate GPU"]
  S4 --> S5["5. RF predicts slowdown s_hat & spread sigma; Conformal computes 90% CI [lo, hi]"]
  S5 --> S6["6. Rank by upper_ms * (1 + 0.25 * hist_risk), uncertainty tier, util, free VRAM"]
  S6 --> S7{"SLO supplied?"}
  S7 -->|No| A1["ADMIT best ranked GPU"]
  S7 -->|Yes| S8{"Any candidate has interval_upper_ms <= SLO?"}
  S8 -->|Yes| S9{"Co-located AND uncertainty == HIGH?"}
  S9 -->|Yes| Q2["QUEUE (avoid co-location uncertainty)"]
  S9 -->|No| A2["ADMIT / RECONSIDER_OTHER_GPU"]
  S8 -->|No| S10{"All GPUs busy AND isolated_p95 <= SLO?"}
  S10 -->|Yes| Q3["QUEUE (wait for isolated GPU)"]
  S10 -->|No| R1["REJECT (SLO infeasible within 90% bound)"]
```

---

## 2. Workload Portfolio (`workloads/`)

All 7 registered workload classes in `workloads/registry.py` are validated via schema, VRAM estimation, and dependency availability checks before execution:

| `workload_type` | Category | Mode / Dependencies | Runnable on Testbed |
|---|---|---|---:|
| `matrix` | Compute Benchmark | Pure PyTorch CUDA FP16 matmul (`ready`) | Yes |
| `resnet18` | Vision Inference | Pure PyTorch ResNet-18 224×224 (`random_init_benchmark` without `torchvision`) | Yes |
| `mnist_training` | DL Training | PyTorch CNN Adam training (`synthetic_28x28_training_benchmark` without IDX files) | Yes |
| `transformer_nlp` | Transformer NLP | 6-layer FP16 `nn.TransformerEncoder` inference (`ready`) | Yes |
| `llm_inference` | LLM Inference | FP16 causal decoder prefill + KV-cache autoregressive decode (`ready`) | Yes |
| `memory` | Memory Bandwidth | FP32 multi-tensor read/write sweeps (`ready`) | Yes |
| `distilbert` | Transformer NLP | Conditional on `transformers` + locally cached weights (auto-download disabled) | No (`missing_dependency`) |

Automatic workload campaigns (`workloads/generator.py`) support `random` (Poisson exponential), `periodic`, and `bursty` arrival patterns, 5 SLO modes (`mixed`, `tight`, `moderate`, `loose`, `none`), deterministic seeds, and reproducible presets (`bursty_mixed_ai`, `periodic_balanced`, `random_poisson_stress`).

---

## 3. Dataset Evolution (v1 Baseline vs. v2 Expanded Portfolio)

Historical **v1** results (the v1 backup files were removed from the public repository) are kept strictly distinct from the current **v2** dataset and model:

| Metric | v1 Baseline (Dec 13) | v2 Expanded (Current) |
|---|---:|---:|
| Workload Families | 4 (`matrix`, `resnet18`, `mnist_training`, `memory`) | **6** (+ `transformer_nlp`, `llm_inference`) |
| Workload Profiles | 8 | **12** |
| Real CUDA Runs (`cc_runs.csv`) | 118 | **182** |
| Telemetry Samples (`cc_telemetry.csv`) | 1,864 | **2,492** |
| Pre-Launch Features | 26 | **36** (28 workload/cluster + 8 causal history) |
| Train / Calibration / Test Split | 68 / 28 / 22 | **100 / 44 / 38** (scenario-grouped) |
| Policies Evaluated | 3 | **5** |

---

## 4. Nine-Step Numerical Model Training & Inference Pipeline (`v2`)

1. **Dataset Collection:** `182` real CUDA executions across isolated, distributed, simultaneous 2-way, staggered 2-way, and 3-way scenarios on dual RTX 4500 Ada GPUs (`data/processed/cc_dataset.csv`).
2. **Leakage-Free Feature Extraction (`scheduler/characterization.py`):** Extracts `36` strictly pre-launch numeric features (`category_code`, 6 workload one-hot flags, `compute_intensity`, `memory_bw_intensity`, `training_flag`, `work_scale`, `requested_vram_gb`, 6 `nvidia-smi` pre-launch telemetry metrics, `concurrent_count`, `is_colocated`, 3 co-runner pressure sums, 3 interaction terms, `vram_request_to_free_ratio`, `gpu_index`, and 8 causal `hist_*` features).
3. **Scenario-Grouped Split (`stratified_group_split`):** Partitions by `scenario_id` stratified by `regime` with zero trial leakage across splits: `100` train, `44` calibration, `38` held-out test rows.
4. **Model Training (`scheduler/engine.py:train_and_save_model`):** Trains 4 pure-Python predictors targeting `p95_slowdown_ratio = observed_p95_ms / isolated_p95_ms`:
   - `HeuristicSlowdownBaseline`
   - `RidgeRegressor` ($\alpha = 5.0$)
   - `RandomForestRegressor` (`45` trees, `max_depth=6`, `min_samples_leaf=3`, `feature_fraction=0.65`, `seed=42`)
   - `GradientBoostedRegressor` (`45` trees, `lr=0.08`, `max_depth=3`)
5. **Point Prediction & Ensemble Spread:** At inference, `RandomForestRegressor.predict_with_spread()` produces mean slowdown $\hat{y}$ and tree-disagreement standard deviation $\hat{\sigma}(x)$.
6. **Normalized Residual Calculation (`scheduler/uncertainty.py`):** On the `44` held-out calibration points:
   $$R_i = \frac{|y_i - \hat{y}_i|}{\max(0.05, \hat{\sigma}_i)}$$
7. **Conformal Calibration ($\alpha = 0.10$, target coverage $90\%$):** Computes exact finite-sample quantile at level $\min(1, (1 - \alpha)(1 + 1/n_{\text{cal}}))$:
   - `n_cal = 44`
   - `q_normalized = 1.5109` (`1.510874`)
   - `q_standard = 0.6143` (`0.614308`)
8. **Upper-Bound Latency Estimation:** Converts slowdown interval back to milliseconds using measured isolated baselines (`baseline_lookup_p95_ms`):
   $$\text{interval\_upper\_ms} = \text{iso\_p95} \times \left(\hat{y} + q_{\text{normalized}} \cdot \max(0.05, \hat{\sigma}(x))\right)$$
9. **SLO Admission Decision (`scheduler/admission.py`):** Admits candidate GPU if `interval_upper_ms <= slo_ms` (or `RECONSIDER_OTHER_GPU` when avoiding a higher-risk device); otherwise `QUEUE`s if all GPUs are busy and isolated execution can meet the SLO, or `REJECT`s if infeasible.

### Held-Out Test Model Comparison (`n = 38` unseen scenario runs)

| Model | Slowdown MAE | Slowdown RMSE | MAPE (%) | $R^2$ | Latency MAE (ms) | Latency RMSE (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `heuristic_baseline` | 0.3722 | 0.5333 | 29.09% | 0.2661 | 1.9723 | 3.2999 |
| `ridge_regression` | 0.4084 | 0.5313 | 33.52% | 0.2714 | 2.9644 | 4.8316 |
| **`random_forest` (45 trees)** | **0.3164** | **0.4651** | **25.12%** | **0.4418** | **2.3803** | **4.6479** |
| `gradient_boosted_trees` | 0.4027 | 0.6274 | 31.84% | -0.0160 | 3.0434 | 6.3015 |

**Top RF Split Importances:** `corunner_vram_gb` (`0.3020`), `corunner_compute_sum` (`0.1116`), `cross_compute_membw` (`0.1115`), `corunner_membw_sum` (`0.0732`), `vram_request_to_free_ratio` (`0.0427`), `compute_intensity` (`0.0425`).

### Multi-Alpha Conformal Calibration & OOD Shift (`n = 38` test)

| Target Coverage ($1-\alpha$) | Adaptive Empirical Coverage | Adaptive Mean Width | Standard Conformal Coverage | Standard Mean Width |
|---:|---:|---:|---:|---:|
| **95%** ($\alpha=0.05$) | **94.7%** | **1.2229×** | 89.5% | 1.6195× |
| **90%** ($\alpha=0.10$) | **92.1%** | **1.1719×** | 78.9% | 1.2026× |
| **80%** ($\alpha=0.20$) | **81.6%** | **0.8948×** | 76.3% | 0.9979× |

At $\alpha=0.10$, locally-weighted split conformal achieves **92.1%** empirical coverage (exceeding the $90\%$ target) versus **78.9%** for standard unweighted conformal, adapting interval width from `0.494×` (`isolated`) to `1.415×` (`colocated_2way`) and `1.762×` (`colocated_staggered`). Under leave-one-type-out OOD shift (`workload_shift_eval`), unseen architectures (`resnet18`: `58.8%`, `transformer_nlp`: `81.8%`, `matrix`: `87.5%`) can drop below $90\%$ coverage, while `llm_inference` (`95.8%`), `memory` (`100.0%`), and `mnist_training` (`100.0%`) maintain coverage.

---

## 5. Causal Historical Telemetry Weighting (`scheduler/history.py`)

`HistoricalTelemetryStore` enforces strict causal filtering (`record_ts < as_of`) across `24h`, `7d`, and `30d` windows and computes 8 ML features + workload category distributions + mean requested VRAM demand. Causal evaluation across `183` historical runs (`12` with recorded SLO outcomes):

| Strategy | Weights (`24h/7d/30d`) | Prior Slowdown MAE | Prior Slowdown RMSE | Mean Risk Score | SLO Risk Accuracy ($n=12$) |
|---|---|---:|---:|---:|---:|
| `recent_only_100_0_0` | `1.00 / 0.00 / 0.00` | 0.6220× | 0.7455× | 0.08465 | **83.3%** |
| `weekly_only_0_100_0` | `0.00 / 1.00 / 0.00` | **0.6133×** | **0.7367×** | 0.08958 | 66.7% |
| `monthly_only_0_0_100` | `0.00 / 0.00 / 1.00` | **0.6133×** | **0.7367×** | 0.08958 | 66.7% |
| **`balanced_50_30_20` (Selected)** | `0.50 / 0.30 / 0.20` | 0.6164× | 0.7390× | 0.08767 | **75.0%** |
| `recency_70_20_10` | `0.70 / 0.20 / 0.10` | 0.6180× | 0.7408× | 0.08691 | 75.0% |
| `uniform_34_33_33` | `0.34 / 0.33 / 0.33` | 0.6152× | 0.7379× | 0.08828 | 75.0% |

**Selected Strategy Justification:** `recent_only_100_0_0` achieves higher short-term SLO risk accuracy (`83.3%`) during active bursts but suffers higher slowdown MAE (`0.6220×`) and falls back when 24h sessions are sparse. `weekly_only` / `monthly_only` reduce slowdown MAE (`0.6133×`) via smoothing but lag on transient SLO spikes (`66.7%`). Configurable `balanced_50_30_20` (with automatic renormalization when windows are missing) balances recency sensitivity (`75.0%` SLO risk accuracy) and long-horizon stability (`0.6164×` MAE).

---

## 6. Research Differentiation & 5-Policy Experimental Comparison

### Related-Work Differentiation

| Scheduler Class | Placement Signal | Contention Modeling | Uncertainty Bounds | SLO Admission |
|---|---|---|---|---|
| **Default K8s (`k8s_default_resource`)** | Free VRAM / `NodeResourcesFit` | None | None | No |
| **Availability / Heuristic (`gpu_availability_resource`, `baseline_heuristic`)** | Instantaneous SM util & active count | None | None | No |
| **ML Prediction-Only (`prediction_only`)** | Point latency estimate $\hat{y}$ | Learned regression | None | Optimistic ($\hat{y} \le \text{SLO}$) |
| **Proposed (`uncertainty_aware`)** | Upper conformal bound + causal 24h/7d/30d risk | 36-feature RF + co-runner pressure | Locally-weighted Split Conformal ($90\%$) | Conservative ($\text{CI}_{\text{upper}} \le \text{SLO}$) |

### A. Offline Held-Out Trace Replay — SIMULATED (`n = 38` requests per policy, `experiments/evaluate_schedulers.py`)

> **Simulated result.** This table is a trace replay, not a live run. GPU utilisation is fixed (88% / 62%), queue delay is estimated, and 9 of the 38 SLOs are set to 0.8× the isolated p95, so they are infeasible by design (best possible goodput is 29/38). **Goodput (requests whose SLO was met):** K8s default 12/38, GPU-availability 22/38, heuristic 22/38, prediction-only 11/38, uncertainty-aware 9/38.

| Policy | Admit / Q / R | SLO Viol. Rate | Mean p95 (ms) | Mean Throughput | Throughput Retention | Mean Queue Delay | Overhead (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `k8s_default_resource` | 38 / 0 / 0 (`100%`) | **68.4%** (26/38) | 17.799 | 3,458.7 | 0.6104 | 0.000s | 8.08 |
| `gpu_availability_resource` | 38 / 0 / 0 (`100%`) | **42.1%** (16/38) | 13.230 | 4,112.2 | 0.7963 | 0.000s | 7.92 |
| `baseline_heuristic` | 38 / 0 / 0 (`100%`) | **42.1%** (16/38) | 13.230 | 4,112.2 | 0.7963 | 0.000s | 7.87 |
| `prediction_only` | 11 / 8 / 19 (`28.9%`) | **0.0%** (0/11) | 9.431 | 6,107.6 | 0.9670 | 1.056s | 7.90 |
| **`uncertainty_aware`** | 9 / 10 / 19 (`23.7%`) | **0.0%** (0/9) | **6.996** | **7,115.8** | **0.9974** | 1.251s | 7.92 |

### B. Live 2-GPU Hardware Validation (`trials = 2`, `n = 10` requests per policy = `50` live tests)

| Policy | Admit / Q / R | SLO Viol. Rate | Measured p50 / p95 / p99 (ms) | Mean Throughput | Mean GPU Util | Pred MAE (ms) | 90% CI Cov. |
|---|---|---:|---|---:|---:|---:|---:|
| `k8s_default_resource` | 10 / 0 / 0 (`100%`) | **40.0%** (4/10) | 5.69 / 6.99 / 7.93 | 2,472.6 | 56.97% | 3.168 | 90.0% |
| `gpu_availability_resource` | 10 / 0 / 0 (`100%`) | **40.0%** (4/10) | 5.87 / 6.98 / 7.85 | 2,479.3 | 56.55% | 3.191 | 80.0% |
| `baseline_heuristic` | 10 / 0 / 0 (`100%`) | **40.0%** (4/10) | 5.77 / 6.82 / 11.18 | 2,487.5 | 58.27% | 3.318 | 80.0% |
| `prediction_only` | 4 / 2 / 4 (`40%`) | **50.0%** (2/4) | 4.80 / 5.20 / 5.54 | 4,850.5 | 47.74% | 1.141 | 100.0% |
| **`uncertainty_aware`** | 2 / 4 / 4 (`20%`) | **0.0%** (0/2) | **0.92 / 1.54 / 1.91** | **7,223.6** | 9.75% | **0.642** | **100.0%** |

**Experimental Conclusion:** Resource-only and heuristic baselines admit 100% of requests blindly, resulting in `40.0%` live SLO violations. `prediction_only` still suffers `50.0%` SLO violations on admitted borderline cases (`sat_resnet_slo`) because point predictions underestimate co-location variance. `uncertainty_aware` eliminates **100% of live SLO violations (`0.0%`)** at `< 9 ms` decision overhead by queuing uncertain co-located workloads and rejecting infeasible SLOs, trading lower immediate admission rate (`20%`, `2.02s` mean queue delay) for strict SLO safety.

> **Caveat on the live result.** The 0% violation rate for `uncertainty_aware` rests on only 2 admitted requests out of 10. **Goodput (SLO met / all requests):** baselines 6/10, prediction-only 2/10, uncertainty-aware 2/10. The proposed policy also turned away feasible requests (a 1.85 ms matrix SLO and a 28 ms LLM SLO) that the baselines met, because the point predictor over-estimated them. The trade-off is fewer violations for lower goodput, not a strict improvement.

### C. Earlier Live Kubernetes Cluster Validation (`kind-cc-gpu-cluster`, Dec 13)
See [docs/KUBERNETES_IMPLEMENTATION_REPORT.md](KUBERNETES_IMPLEMENTATION_REPORT.md) for the earlier live 3-node kind cluster verification (`7` Kubernetes Jobs executed through `cc-gpu-scheduler` with CDI physical GPU isolation). In the current sprint, `kind-cc-gpu-cluster` (`127.0.0.1:64075`) is offline and untouched; Kubernetes scheduling logic (`CCKubeScheduler`) is regression-tested via mocked API integration tests (`tests/test_k8s_scheduler.py`).

---

## 7. Limitations & Exact Reproduction Commands

1. **Testbed Scale:** Dual RTX 4500 Ada GPUs on one host; multi-node network scheduling relies on the 3-node `kind-cc-gpu-cluster` testbed when running.
2. **Conservative Trade-Off:** Under high co-location uncertainty, `uncertainty_aware` prioritizes zero SLO violations (`0%`) over throughput/admission rate; tunable via $\alpha$ or adaptive conformal inference (ACI).
3. **Conditional Workload:** `distilbert` requires installing `transformers` and caching model weights locally (auto-download disabled).

```bash
# 1. Run all unit, workload, API, and K8s scheduler tests
cd CC_COURSE_PROJECT_2026
.venv/bin/python -m unittest discover -s tests -v

# 2. Run reproducible 5-policy evaluation
.venv/bin/python -u -m experiments.evaluate_schedulers --seed 42 --live-trials 2

# 3. Preview or run an automatic workload campaign preset
.venv/bin/python -m workloads.generator --preset bursty_mixed_ai --dry-run

# 4. Launch dashboard server (http://localhost:8765)
.venv/bin/python -u run.py
```

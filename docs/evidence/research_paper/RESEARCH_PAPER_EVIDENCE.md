# Research Paper Proof of Execution & Experimental Evidence

**Project:** Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling  
**Captured At:** 2026-12-16 (`11:41 IST` / `06:11 UTC`)  
**Hardware Testbed:** Dual NVIDIA RTX 4500 Ada Generation GPUs (`24,570 MiB` VRAM each, Driver `582.16`, PyTorch `2.11.0+cu128`, WSL2 Ubuntu 24.04)  
**Evidence Directory:** `CC_COURSE_PROJECT_2026/docs/evidence/research_paper`  

---

## 1. Live Dashboard Screenshots

| Figure | Screenshot File | View / Evidence Captured |
|---|---|---|
| Fig. 1 | `01_overview_live_cluster.png` | Live GPU cluster overview showing both physical RTX 4500 Ada GPUs, real telemetry, prediction accuracy KPI (`2.38 ms` test p95 MAE), `0%` live SLO violation rate, and completed auto-generated workloads (`transformer_nlp`, `matrix`, `llm_inference`). |
| Fig. 2 | `02_submit_and_auto_generator.png` | Workload submission form (5 selectable policies, `local` / `kubernetes` backends) + **Automatic Workload Generator Campaign** panel showing live campaign completion status. |
| Fig. 3 | `03_workloads_lifecycle_live.png` | Live workload lifecycle table (`COMPLETED`, `REJECTED`), predicted vs. actual p95 latencies, and SLO compliance badges. |
| Fig. 4 | `04_scheduling_intelligence_5policy_history.png` | Held-out 4-model test comparison, Predicted vs. Actual chart, **5-Policy Cluster Scheduling Comparison** (Trace + Live 2-GPU), **Historical Telemetry Features (`24h`/`7d`/`30d` weighted `0.50/0.30/0.20`)**, `92.1%` conformal calibration summary, and scheduling decision explanations. |
| Fig. 5 | `05_system_workflow_12stage.png` | Interactive 12-stage system architecture & scheduling pipeline diagram. |

*(Prior Kubernetes `cc-gpu-cluster` multi-worker screenshots & Pod UUID execution logs are preserved in `docs/evidence/kubernetes/`.)*

---

## 2. Raw Proof-of-Execution Files

| Artifact | File | Contents |
|---|---|---|
| GPU Hardware Proof | `06_nvidia_smi_hardware_proof.txt` | Live `nvidia-smi` output confirming dual NVIDIA RTX 4500 Ada Generation GPUs (`24570 MiB` each, Driver `582.16`, CUDA `13.0`). |
| Automated Test Proof | `07_unit_and_api_tests.log` | Full `unittest discover -s tests -v` output (`16 / 16` tests passed in `3.535s`). |
| Live Auto-Campaign Proof | `08_live_campaign_proof.json` | Real bursty automatic workload campaign (`camp-bursty-s42-1797401412`, `seed=42`, `36 jobs/min`, `6` jobs) executed against `http://127.0.0.1:8765`. |
| Full Model & 5-Policy Evaluation | `09_model_and_5policy_evaluation.json` | Complete training, calibration, conformal shift, historical weight evaluation, 38-case trace replay, and 25-trial live 2-GPU validation JSON. |
| Live 2-GPU 5-Policy Trial CSV | `10_live_5policy_trials.csv` | Per-trial raw hardware measurements across all 5 policies (`k8s_default_resource`, `gpu_availability_resource`, `baseline_heuristic`, `prediction_only`, `uncertainty_aware`). |
| Causal Historical Telemetry Proof | `11_historical_telemetry_proof.json` | Live `/api/history/telemetry` snapshot (`3,816` telemetry samples, `239` run records, `full` 24h/7d/30d coverage, effective weights `0.50/0.30/0.20`). |
| Live API Snapshot | `12_api_live_snapshot.json` | Simultaneous `/api/health`, `/api/gpus`, `/api/workload-types`, `/api/dataset/summary`, `/api/model`, `/api/generator/status`, `/api/workloads`, and `/api/history` snapshot. |

---

## 3. Summary of Verified Experimental Results

### A. Dataset & Model Evaluation (`182` real CUDA runs, `36` features, scenario-grouped split `100 / 44 / 38`)
- **`random_forest` (deployed):** Slowdown `MAE = 0.3164`, `RMSE = 0.4651`, `R² = 0.4418`, Latency `MAE = 2.3803 ms` (`n=38` held-out test).
- **`ridge_regression`:** Slowdown `MAE = 0.4084`, `RMSE = 0.5313`, `R² = 0.2714`, Latency `MAE = 2.9644 ms`.
- **`heuristic_baseline`:** Slowdown `MAE = 0.3722`, `RMSE = 0.5333`, `R² = 0.2661`, Latency `MAE = 1.9723 ms`.
- **`gradient_boosted_trees`:** Slowdown `MAE = 0.4027`, `RMSE = 0.6274`, `R² = -0.0160`, Latency `MAE = 3.0434 ms`.
- **90% Split Conformal Coverage (`test n=38`):** Locally-weighted = **`92.11%`** (mean width `1.1719×`) vs. standard unweighted = `78.95%` (mean width `1.2026×`).

### B. 5-Policy Comparison (Identical Conditions)
1. **Trace Replay (`38` held-out cases):**
   - `k8s_default_resource`: `100%` admit, **`78.95%` SLO violation**, `p95 = 17.80 ms`, throughput `3458.7`.
   - `gpu_availability_resource`: `100%` admit, **`44.74%` SLO violation**, `p95 = 13.23 ms`, throughput `4112.2`.
   - `baseline_heuristic`: `100%` admit, **`44.74%` SLO violation**, `p95 = 13.23 ms`, throughput `4112.2`.
   - `prediction_only`: `47.4%` admit, **`0.0%` SLO violation**, `p95 = 8.06 ms`, throughput `6380.5`, queue delay `0.84s`.
   - `uncertainty_aware`: `23.7%` admit, **`0.0%` SLO violation**, `p95 = 6.996 ms`, throughput `7115.8`, pred `MAE = 0.43 ms`, queue delay `1.79s`.
2. **Live 2-GPU Hardware Validation (`5` workloads × `5` policies):**
   - `k8s_default_resource`: `40.0%` (`2/5`) SLO violation, `p95 = 7.397 ms`, `CI90 = 60%`.
   - `gpu_availability_resource`: `40.0%` (`2/5`) SLO violation, `p95 = 7.180 ms`, `CI90 = 80%`.
   - `baseline_heuristic`: `40.0%` (`2/5`) SLO violation, `p95 = 7.125 ms`, `CI90 = 60%`.
   - `prediction_only`: `33.3%` (`1/3`) SLO violation, `p95 = 4.066 ms`, `CI90 = 100%`.
   - `uncertainty_aware`: **`0.0%` (`0/1`) SLO violation**, `p95 = 1.677 ms`, `MAE = 0.199 ms`, **`CI90 = 100%`**.

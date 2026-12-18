# Controlled GPU Interference Experiment Campaign Report

- **Generated:** 2026-12-13T05:50:22+00:00
- **Measured Repetitions per Scenario:** 5 (plus 1 excluded warm-up repetition)
- **Random Seed:** 101
- **Hardware:** GPU 0 & GPU 1 — NVIDIA RTX 4500 Ada Generation (Driver CUDA 12.8, PyTorch 2.11.0+cu128)

## 1. Idle Baseline (`1_idle_baseline`)

| GPU | Repetitions | Mean GPU Util (%) | Mean Mem Ctrl Util (%) | Mean VRAM Used (MiB) | Mean Power (W) |
|---|---:|---:|---:|---:|---:|
| gpu_0 | 5 | 1.51 | 6.46 | 992.5 | 24.06 |
| gpu_1 | 5 | 0.0 | 0.0 | 0.0 | 36.17 |

## 2. Active Scenarios — Measured Performance, Prediction Error & Uncertainty Coverage

| Scenario | Workload (GPU) | n | p50 (ms) | p95 ± std (ms) | p99 (ms) | Throughput | Pred p95 (ms) | MAE (ms) | 90% CI Cov | SLO Viol % | Unc Admit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2_isolated_matrix` | `matrix_heavy` (GPU 1) | 5 | 1.383 | 1.435 ± 0.019 | 1.465 | 633.7 ops/sec | 1.432 | 0.017 | 100% | 0% | 100% |
| `3_concurrent_matrix_both_gpus` | `matrix_heavy` (GPU 0) | 5 | 1.360 | 1.576 ± 0.092 | 1.729 | 645.5 ops/sec | 1.446 | 0.146 | 60% | 20% | 40% |
| `3_concurrent_matrix_both_gpus` | `matrix_heavy` (GPU 1) | 5 | 1.413 | 1.456 ± 0.013 | 1.484 | 630.8 ops/sec | 1.429 | 0.027 | 100% | 0% | 100% |
| `4_mixed_memory_matrix_cross_gpu` | `matrix_heavy` (GPU 1) | 5 | 1.390 | 1.431 ± 0.015 | 1.461 | 630.9 ops/sec | 1.431 | 0.010 | 100% | 0% | 100% |
| `4_mixed_memory_matrix_cross_gpu` | `mem_heavy` (GPU 0) | 5 | 23.846 | 24.813 ± 0.295 | 25.146 | 230.7 GB/sec | 25.420 | 0.626 | 100% | 100% | 0% |
| `5_colocated_mixed_same_gpu` | `matrix_heavy` (GPU 1) | 5 | 3.274 | 3.328 ± 0.013 | 3.353 | 237.4 ops/sec | 2.881 | 0.447 | 100% | 100% | 0% |
| `5_colocated_mixed_same_gpu` | `mem_heavy` (GPU 1) | 5 | 23.610 | 56.880 ± 0.085 | 57.081 | 151.4 GB/sec | 50.874 | 6.005 | 100% | 100% | 0% |

## 3. Overall Campaign Findings

- **Total Measured Workload Runs:** 35
- **Overall `p95` Prediction MAE / RMSE:** `1.0397 ms` / `2.2939 ms`
- **Overall Empirical 90% Conformal Coverage:** `94.3%`
- **Limitations:** Five repetitions per scenario provide controlled descriptive evidence on two GPUs within one host; cross-GPU runs share host PCIe/CPU while same-GPU co-location contends directly for SMs, L2 cache, and VRAM bandwidth.

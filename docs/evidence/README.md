# Evidence

Proof that the system was built and run on real hardware. Every item says what kind of evidence it is. Live CUDA runs, offline trace replay (**SIMULATED**), dry-run plans and mocked Kubernetes tests are kept separate.

| Folder | Date | What it contains |
|---|---|---|
| [`final_2026_12_18/`](final_2026_12_18/) | Dec 18, 2026 | Final evidence pack: 15 composed figures (`final/`), the raw UI captures they were built from (`raw/`), API snapshots and run logs (`logs/`), the full [index](final_2026_12_18/index.md) and [test results](final_2026_12_18/test_results.md) (28/28 tests passed) |
| [`kubernetes/`](kubernetes/) | Dec 13, 2026 | Live 3-node `kind` cluster run: 7 Jobs through `cc-gpu-scheduler`, pod logs with GPU UUIDs, cluster snapshot, e2e log |
| [`research_paper/`](research_paper/) | Dec 13-17, 2026 | Earlier evidence used for the paper draft: hardware proof, campaign proof, 5-policy evaluation JSON, live trial CSV |
| [`final_validation/`](final_validation/) | Dec 2026 | Phase-5 campaign and workload-diversity proof JSON |

## Final figures (Dec 18)

| No. | Figure | Evidence type |
|---|---|---|
| 01 | [Application overview and API health](final_2026_12_18/final/01_application_overview.png) | Live application and API |
| 02 | [GPU environment](final_2026_12_18/final/02_gpu_environment.png) | Live hardware check |
| 03 | [Automatic workload generation](final_2026_12_18/final/03_automatic_workload_generation.png) | Dry-run plan + live execution |
| 04 | [Workload execution](final_2026_12_18/final/04_workload_execution.png) | Live CUDA |
| 05 | [AI workload families](final_2026_12_18/final/05_ai_workload_families.png) | Live CUDA + dependency gate |
| 06 | [Interference prediction](final_2026_12_18/final/06_interference_prediction.png) | Live inference + held-out test |
| 07 | [Conformal uncertainty](final_2026_12_18/final/07_conformal_uncertainty.png) | Calibration + live bounds |
| 08 | [SLO admission control](final_2026_12_18/final/08_slo_admission_control.png) | Live scheduler decisions |
| 09 | [Historical telemetry](final_2026_12_18/final/09_historical_telemetry.png) | Live store + causal replay |
| 10 | [Five-policy comparison](final_2026_12_18/final/10_scheduler_comparison.png) | Offline replay (**SIMULATED**) + live 2-GPU, shown separately |
| 11 | [Live dual-GPU experiment](final_2026_12_18/final/11_live_gpu_experiment.png) | Live hardware |
| 12 | [Kubernetes integration](final_2026_12_18/final/12_kubernetes_integration.png) | Cluster offline on Dec 18: adapter, manifests and mocked tests |
| 13 | [Failure handling](final_2026_12_18/final/13_failure_handling.png) | Live error handling + unit tests |
| 14 | [Model and dataset evaluation](final_2026_12_18/final/14_model_dataset_evaluation.png) | Stored evaluation |
| 15 | [End-to-end workflow](final_2026_12_18/final/15_end_to_end_workflow.png) | Architecture + live trace |

Note on test counts: the Dec 13 Kubernetes log shows 13 tests and the Dec 13-17 research log shows 16, because tests were added over time. The current suite has **28 tests**, all passing on Dec 18 ([`unittest_all.log`](final_2026_12_18/logs/unittest_all.log)).

Paths in the logs were changed from the original machine's home directory to `CC_COURSE_PROJECT_2026` and `.venv` before publishing.

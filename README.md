# Uncertainty-Aware, Interference-Aware GPU Cluster Scheduling on Kubernetes

Course project for **Cloud Computing (26ECAC301)**, KLE Technological University, 2026-27.
Guide: **Dheeraj Kumar**.

Kubernetes and the NVIDIA device plugin place GPU jobs by counting free devices and memory. Two jobs that both fit in VRAM can still slow each other down, because they compete for compute, memory bandwidth and cache. This project builds a scheduler that predicts that slowdown **before** a job is placed, puts a calibrated uncertainty bound around the prediction, and only admits a job when the bound fits its latency SLO.

![System architecture](docs/diagrams/architecture.png)

---

## Contents

- [Key results](#key-results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Proof screenshots](#proof-screenshots)
- [Deliverables](#deliverables)
- [Limitations](#limitations)
- [Team](#team)

---

## Key results

All numbers come from the files in [`results/`](results/) and the IEEE report in [`paper/`](paper/). Results marked **SIMULATED** come from an offline trace replay, not a live GPU run.

**Testbed:** 2 × NVIDIA RTX 4500 Ada (24 GB each), WSL2 Ubuntu 24.04, PyTorch 2.11 + CUDA 12.8, 3-node `kind` Kubernetes cluster.

| What | Result | Type |
|---|---|---|
| Interference is real | Same-GPU 2-way co-location raised p95 latency **1.91×** on average (n = 68), up to **3.76×** for 3-way | Live, 182 CUDA runs |
| Controlled campaign (Dec 13) | Matrix FP16 p95 1.43 → 3.33 ms (2.32×); memory sweep 24.8 → 56.9 ms (2.29×) | Live |
| Slowdown predictor | Random Forest: MAE 0.316, R² 0.44 (best on ratio). Heuristic has lower latency error (1.97 vs 2.38 ms) | Held-out test, n = 38 |
| Conformal bound (90% target) | Locally weighted: **92.1%** coverage; standard conformal: 78.9% | Held-out test |
| Under workload shift | Coverage drops to **58.8%** for an unseen family (ResNet-18) | Leave-one-family-out |
| Live 5-policy comparison | Proposed policy: **0 violations among 2 admitted** jobs; baselines 4 of 10 violated | Live, 10 requests/policy |
| Live goodput (SLO met / all requests) | Baselines **6/10**, prediction-only 2/10, proposed **2/10** | Live |
| Offline replay goodput | K8s default 12/38, GPU-availability 22/38, heuristic 22/38, prediction-only 11/38, proposed 9/38 | **SIMULATED** |
| Tests | **28 / 28** unit, API, workload and K8s-scheduler tests passed (Dec 18) | [`unittest_all.log`](docs/evidence/final_2026_12_18/logs/unittest_all.log) |

**Honest reading:** the proposed policy trades goodput for safety. It caused no SLO violations, but it admitted very few jobs and turned away two feasible ones (a 1.85 ms matrix SLO and a 28 ms LLM SLO) because the point predictor over-estimated them. The 0% violation figure rests on only 2 admitted requests.

> **About the SIMULATED offline replay:** GPU utilisation is fixed at 88% / 62%, queue delay is estimated, and 9 of the 38 SLOs are set to 0.8× the isolated p95, so they are infeasible by design (best possible goodput is 29/38). Use it to compare policies, not as a measurement.

---

## How it works

1. **Characterization** (`scheduler/characterization.py`): for every candidate GPU, build 36 features: workload type and size, requested VRAM, live `nvidia-smi` state, co-runner pressure and causal 24h / 7d / 30d history.
2. **Prediction** (`scheduler/predictor.py`): a pure-Python Random Forest (45 trees) predicts the p95 slowdown ratio versus running alone.
3. **Uncertainty** (`scheduler/uncertainty.py`): locally weighted split conformal prediction (α = 0.10) turns the prediction into an upper latency bound, using the forest's spread as the difficulty score.
4. **Admission** (`scheduler/admission.py`): ADMIT on the GPU with the lowest bound if it meets the SLO, QUEUE if the job could fit once a busy GPU frees up, otherwise REJECT.
5. **Placement**: either the local dispatcher in `run.py` (one active job per physical GPU) or the custom Kubernetes scheduler `CCKubeScheduler` (`scheduler/k8s_scheduler.py`) binding Jobs to `kind` worker nodes, each pinned to one GPU.

![Admission decision flow](docs/diagrams/admission_flow.png)

```mermaid
flowchart LR
  A[Submit job + SLO] --> B[36 features per GPU]
  H[(24h/7d/30d history)] --> B
  T[nvidia-smi + co-runners] --> B
  B --> C[Random Forest<br/>slowdown ratio]
  C --> D[Locally weighted<br/>split conformal<br/>upper bound]
  D --> E{Bound <= SLO?}
  E -- yes --> F[ADMIT<br/>local GPU or K8s bind]
  E -- "no, could fit later" --> G[QUEUE]
  E -- no --> R[REJECT]
  F --> M[Measure p95, update history]
  M --> H
```

**Five policies compared:** `k8s_default_resource`, `gpu_availability_resource`, `baseline_heuristic`, `prediction_only`, and `uncertainty_aware` (proposed).

**Kubernetes:** a 3-node `kind` cluster (`k8s/kind-cc-cluster.yaml`). Each worker is labelled `cc-gpu/gpu-slot=<n>` and sees exactly one physical GPU through NVIDIA CDI, so choosing a node also chooses a GPU. Jobs use `schedulerName: cc-gpu-scheduler`.

![Kubernetes deployment](docs/diagrams/kubernetes_deployment.png)

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md), [`docs/KUBERNETES_IMPLEMENTATION_REPORT.md`](docs/KUBERNETES_IMPLEMENTATION_REPORT.md).

---

## Repository layout

```
.
├── run.py                  # Control plane: REST API + dashboard server (ThreadingHTTPServer, port 8765)
├── app.py                  # Base HTTP server, nvidia-smi telemetry, heuristic baseline
├── gpu_worker.py           # Standalone CUDA benchmark worker
├── experiment_runner.py    # Isolated / distributed / co-located worker experiments
├── dashboard.html, ui_overrides.css   # Web dashboard
├── scheduler/              # Characterization, predictor, conformal, admission, history, K8s scheduler
├── workloads/              # CUDA workloads (matrix, memory, ResNet-18, MNIST, Transformer, LLM, DistilBERT) + generator
├── experiments/            # Dataset collection, controlled campaign, 5-policy evaluation
├── tests/                  # 28 unit / API / workload / K8s-scheduler tests
├── k8s/                    # kind cluster config, RBAC, scheduler Deployment, device plugin, Job template
├── models/                 # Trained interference model (JSON)
├── data/                   # Raw runs, telemetry, processed dataset (182 CUDA runs)
├── results/                # Evaluation outputs, Dec 13 campaign, worker run logs
├── docs/
│   ├── ARCHITECTURE.md
│   ├── RESEARCH_REPORT.md
│   ├── KUBERNETES_IMPLEMENTATION_REPORT.md
│   ├── diagrams/           # Architecture, admission flow, Kubernetes deployment
│   └── evidence/           # Screenshots, logs and JSON proof (see docs/evidence/README.md)
├── paper/                  # IEEE report (PDF + LaTeX source + figures)
├── presentation/           # Final course presentation (PPTX)
├── Dockerfile
└── requirements.txt
```

---

## Getting started

**Requirements:** Linux or WSL2 with an NVIDIA GPU and driver, Python 3.12, PyTorch with CUDA. The Kubernetes and API tests use mocks; the real-CUDA workload tests need a GPU.

```bash
git clone https://github.com/Parth-Karpe/CC_COURSE_PROJECT_2026.git
cd CC_COURSE_PROJECT_2026
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**1. Run the tests (28 tests):**
```bash
python -m unittest discover -s tests -v
```

**2. Re-run the 5-policy evaluation (trains the predictor, calibrates conformal, replays and runs live trials):**
```bash
python -u -m experiments.evaluate_schedulers --seed 42 --live-trials 2
```

**3. Preview an automatic workload campaign:**
```bash
python -m workloads.generator --preset bursty_mixed_ai --dry-run
```

**4. Start the dashboard at http://localhost:8765:**
```bash
python -u run.py
```

**5. (Optional) Collect a fresh dataset:**
```bash
python -u -m experiments.collect_cc_dataset --trials 2 --seed 42
```

**Kubernetes (optional):** see [`k8s/README.md`](k8s/README.md). The cluster scripts (`k8s/setup_cluster.ps1`, `k8s/teardown_cluster.ps1`) create a `kind` cluster with its own kubeconfig at `k8s/.cc-kubeconfig.yaml`, which is git-ignored and never committed.

**Regenerate the paper figures:**
```bash
pip install numpy pandas matplotlib
python paper/make_figures.py . paper/figures
```

---

## Proof screenshots

Fifteen evidence figures were captured on Dec 18, 2026 from the running system. Each one says whether it is a live run, a dry run, a stored evaluation or a mocked test. Full index: [`docs/evidence/README.md`](docs/evidence/README.md).

| | |
|---|---|
| ![Overview](docs/evidence/final_2026_12_18/final/01_application_overview.png) **01 Live dashboard and API health** | ![GPU environment](docs/evidence/final_2026_12_18/final/02_gpu_environment.png) **02 Dual RTX 4500 Ada + CUDA check** |
| ![Prediction](docs/evidence/final_2026_12_18/final/06_interference_prediction.png) **06 Interference prediction** | ![Conformal](docs/evidence/final_2026_12_18/final/07_conformal_uncertainty.png) **07 Conformal uncertainty bounds** |
| ![Admission](docs/evidence/final_2026_12_18/final/08_slo_admission_control.png) **08 ADMIT / QUEUE / REJECT** | ![Comparison](docs/evidence/final_2026_12_18/final/10_scheduler_comparison.png) **10 Five-policy comparison (replay is SIMULATED)** |
| ![Live GPUs](docs/evidence/final_2026_12_18/final/11_live_gpu_experiment.png) **11 Live dual-GPU experiment** | ![Kubernetes](docs/evidence/final_2026_12_18/final/12_kubernetes_integration.png) **12 Kubernetes integration** |

Live Kubernetes run (Dec 13, 7 Jobs through `cc-gpu-scheduler`):

| | |
|---|---|
| ![K8s submit](docs/evidence/kubernetes/02_submit_k8s_workload.png) **Job submitted to the custom scheduler** | ![K8s pod logs](docs/evidence/kubernetes/06_k8s_pod_logs_and_gpu_uuid.png) **Pod logs with the pinned GPU UUID** |

---

## Deliverables

- **IEEE report:** [`paper/IEEE_Project_Report.pdf`](paper/IEEE_Project_Report.pdf) (LaTeX source `paper/main.tex`, figures in `paper/figures/`)
- **Presentation:** [`presentation/GPU_Scheduling_Final_Presentation.pptx`](presentation/GPU_Scheduling_Final_Presentation.pptx)
- **Research and Kubernetes reports:** [`docs/`](docs/)

---

## Limitations

- **Small live sample.** The live comparison has 10 requests per policy; the proposed policy's 0% violation rate rests on 2 admitted jobs.
- **Goodput trade-off.** The proposed policy met fewer SLOs overall (2/10) than the resource-fit baselines (6/10).
- **Workload shift.** Conformal coverage falls to 58.8% for a workload family not seen in training.
- **Offline replay is simulated** (fixed utilisation, estimated queue delay, some SLOs infeasible by design).
- **Kubernetes** was run live once (Dec 13, 7 Jobs). Since then the scheduler has been checked with mocked API tests only.
- **Single host.** Two GPUs on one machine; the 3-node cluster is `kind` (containers), not separate physical servers.
- **DistilBERT** needs `transformers` and locally cached weights; it is skipped otherwise.

---

## Team

| Sl. No | Name | USN |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |

Guide: Dheeraj Kumar

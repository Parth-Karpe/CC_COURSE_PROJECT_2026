# Architecture

![System architecture](diagrams/architecture.png)

## Components

| Layer | Files | Role |
|---|---|---|
| Control plane | `run.py`, `app.py` | REST API and dashboard on port 8765 (Python `ThreadingHTTPServer`, not FastAPI). Enforces one active job per physical GPU and runs the queue dispatcher. |
| Dashboard | `dashboard.html`, `ui_overrides.css` | Live GPU telemetry, workload lifecycle, scheduling intelligence, Kubernetes view. |
| Characterization | `scheduler/characterization.py` | 36-feature vector per (workload, candidate GPU): workload priors, requested VRAM, live `nvidia-smi` state, co-runner terms, causal history. |
| History | `scheduler/history.py` | Causal 24h / 7d / 30d telemetry store with 50/30/20 weighting. |
| Prediction | `scheduler/predictor.py` | Scenario-grouped (leakage-free) splits; heuristic, ridge and Random Forest (45 trees) slowdown models. |
| Uncertainty | `scheduler/uncertainty.py` | Standard and locally weighted split conformal intervals; LOW / MODERATE / HIGH tiers. |
| Admission | `scheduler/admission.py` | Five policies; returns ADMIT, QUEUE, REJECT or RECONSIDER_OTHER_GPU. |
| Engine | `scheduler/engine.py` | Loads `models/interference_model.json` and isolated baselines at runtime. |
| Kubernetes | `scheduler/k8s.py`, `scheduler/k8s_scheduler.py`, `k8s/` | Kubeconfig discovery, Job manifest generation, and `CCKubeScheduler`, a custom scheduler that binds pending pods to GPU-pinned worker nodes. |
| Workloads | `workloads/` | CUDA workloads reporting p50 / p95 / p99, throughput and peak VRAM, plus a campaign generator (bursty, periodic, Poisson). |
| Experiments | `experiments/` | Dataset collection, controlled co-location campaign, five-policy evaluation. |

## Request lifecycle

```mermaid
sequenceDiagram
  participant U as User / generator
  participant CP as run.py control plane
  participant S as scheduler (features, RF, conformal)
  participant A as admission
  participant X as Executor (local GPU or K8s)
  U->>CP: POST /api/workloads/submit (workload, params, SLO)
  CP->>S: characterize every candidate GPU
  S-->>CP: predicted p95 + conformal upper bound per GPU
  CP->>A: decide(policy, candidates, SLO)
  alt bound <= SLO on a free GPU
    A-->>CP: ADMIT gpu_k
    CP->>X: launch on gpu_k (or bind pod to worker with gpu-slot=k)
    X-->>CP: measured p50/p95/p99, VRAM
    CP->>S: append run to history
  else could fit when a GPU frees up
    A-->>CP: QUEUE
  else infeasible
    A-->>CP: REJECT
  end
```

## Admission decision

![Admission flow](diagrams/admission_flow.png)

## Kubernetes deployment

![Kubernetes deployment](diagrams/kubernetes_deployment.png)

The scheduler picks a **node**, and each `kind` worker exposes exactly one physical GPU through NVIDIA CDI and the label `cc-gpu/gpu-slot`, so picking a node also picks a GPU. Manifests: `k8s/kind-cc-cluster.yaml`, `k8s/rbac.yaml`, `k8s/scheduler-deployment.yaml`, `k8s/nvidia-device-plugin-daemonset.yaml`, `k8s/gpu-workload-job-template.yaml`.

Diagrams are generated PNGs; the Mermaid blocks render directly on GitHub.

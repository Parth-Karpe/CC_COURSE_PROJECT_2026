from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from workloads.registry import WORKLOAD_REGISTRY, get_workload_class

ARRIVAL_PATTERNS = ("random", "periodic", "bursty")
SLO_MODES = ("mixed", "tight", "moderate", "loose", "none")

CAMPAIGN_PRESETS: dict[str, dict[str, Any]] = {
    "bursty_mixed_ai": {
        "description": "Bursty mixed AI/compute campaign across all 6 runnable CUDA workloads with mixed SLOs.",
        "pattern": "bursty",
        "total_jobs": 12,
        "arrival_rate_per_min": 24.0,
        "workload_types": [
            "matrix",
            "resnet18",
            "mnist_training",
            "transformer_nlp",
            "llm_inference",
            "memory",
        ],
        "slo_mode": "mixed",
        "seed": 42,
        "burst_size": 3,
        "burst_probability": 0.4,
    },
    "periodic_balanced": {
        "description": "Periodic round-robin campaign cycling evenly across all 6 runnable CUDA workloads.",
        "pattern": "periodic",
        "total_jobs": 12,
        "arrival_rate_per_min": 18.0,
        "workload_types": [
            "matrix",
            "resnet18",
            "mnist_training",
            "transformer_nlp",
            "llm_inference",
            "memory",
        ],
        "slo_mode": "moderate",
        "seed": 101,
        "burst_size": 3,
        "burst_probability": 0.35,
    },
    "random_poisson_stress": {
        "description": "High-rate Poisson random arrival stress campaign with tight SLOs.",
        "pattern": "random",
        "total_jobs": 16,
        "arrival_rate_per_min": 36.0,
        "workload_types": [
            "llm_inference",
            "transformer_nlp",
            "resnet18",
            "memory",
            "matrix",
        ],
        "slo_mode": "tight",
        "seed": 7,
        "burst_size": 3,
        "burst_probability": 0.35,
    },
}


def get_campaign_presets() -> dict[str, dict[str, Any]]:
    """Return a deep copy of predefined reproducible campaign presets."""
    return copy.deepcopy(CAMPAIGN_PRESETS)

# Realistic parameter presets for automatic campaign generation (bounded so campaigns finish cleanly).
WORKLOAD_VARIANTS: dict[str, list[dict[str, Any]]] = {
    "matrix": [
        {"matrix_dim": 2048, "duration_seconds": 2, "iterations": 600, "requested_vram_mb": 512, "_est_iso_ms": 0.19},
        {"matrix_dim": 4096, "duration_seconds": 3, "iterations": 800, "requested_vram_mb": 2048, "_est_iso_ms": 1.42},
    ],
    "resnet18": [
        {"batch_size": 16, "iterations": 80, "image_source": "sample", "requested_vram_mb": 1024, "_est_iso_ms": 4.2},
        {"batch_size": 24, "iterations": 80, "image_source": "sample", "requested_vram_mb": 1024, "_est_iso_ms": 4.82},
        {"batch_size": 48, "iterations": 70, "image_source": "sample", "requested_vram_mb": 2048, "_est_iso_ms": 10.37},
    ],
    "mnist_training": [
        {"batch_size": 32, "epochs": 6, "learning_rate": 0.001, "requested_vram_mb": 1024, "_est_iso_ms": 1.52},
        {"batch_size": 64, "epochs": 6, "learning_rate": 0.001, "requested_vram_mb": 1024, "_est_iso_ms": 1.55},
    ],
    "transformer_nlp": [
        {"batch_size": 8, "sequence_length": 128, "hidden_dim": 512, "num_layers": 6, "iterations": 100, "requested_vram_mb": 1536, "_est_iso_ms": 1.66},
        {"batch_size": 16, "sequence_length": 256, "hidden_dim": 512, "num_layers": 6, "iterations": 80, "requested_vram_mb": 2560, "_est_iso_ms": 2.62},
    ],
    "llm_inference": [
        {"batch_size": 2, "prompt_length": 64, "gen_tokens": 12, "hidden_dim": 512, "num_layers": 6, "iterations": 20, "requested_vram_mb": 1536, "_est_iso_ms": 22.18},
        {"batch_size": 4, "prompt_length": 128, "gen_tokens": 16, "hidden_dim": 512, "num_layers": 6, "iterations": 15, "requested_vram_mb": 2560, "_est_iso_ms": 31.08},
    ],
    "memory": [
        {"tensor_size_mb": 512, "num_tensors": 2, "iterations": 120, "requested_vram_mb": 1280, "_est_iso_ms": 8.99},
        {"tensor_size_mb": 1024, "num_tensors": 3, "iterations": 90, "requested_vram_mb": 3328, "_est_iso_ms": 23.94},
    ],
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class GeneratedWorkloadSpec:
    seq_index: int
    workload_name: str
    workload_type: str
    config: dict[str, Any]
    requested_vram_mb: int
    slo_ms: float | None
    slo_multiplier: float | None
    delay_before_s: float
    scheduled_offset_s: float
    burst_group: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def available_generator_workload_types(requested: list[str] | None = None) -> list[str]:
    """Return runnable CUDA workload types (filtering out unavailable optional types)."""
    candidates = requested if requested else [
        "matrix",
        "resnet18",
        "mnist_training",
        "transformer_nlp",
        "llm_inference",
        "memory",
    ]
    out: list[str] = []
    for wt in candidates:
        key = str(wt).strip().lower()
        if key not in WORKLOAD_REGISTRY:
            continue
        cls = get_workload_class(key)
        av = cls.availability()
        if av.get("available"):
            out.append(key)
    return out


def _sample_slo_multiplier(rng: random.Random, slo_mode: str) -> float | None:
    mode = (slo_mode or "mixed").strip().lower()
    if mode == "none":
        return None
    if mode == "tight":
        return rng.choice([1.15, 1.25])
    if mode == "moderate":
        return rng.choice([1.35, 1.50])
    if mode == "loose":
        return rng.choice([1.80, 2.20])
    # mixed includes tight, moderate, loose, and occasional infeasible SLO to exercise rejection
    return rng.choice([0.75, 1.20, 1.45, 1.85, 2.30])


def generate_campaign_plan(
    total_jobs: int = 12,
    arrival_rate_per_min: float = 20.0,
    pattern: str = "random",
    workload_types: list[str] | None = None,
    slo_mode: str = "mixed",
    seed: int = 42,
    burst_size: int = 3,
    burst_probability: float = 0.35,
    include_unavailable_check: bool = False,
) -> list[GeneratedWorkloadSpec]:
    """Deterministically generate a repeatable workload arrival campaign."""
    pat = (pattern or "random").strip().lower()
    if pat not in ARRIVAL_PATTERNS:
        raise ValueError(f"Unsupported arrival pattern '{pattern}'. Expected one of {ARRIVAL_PATTERNS}.")

    rate = max(1.0, float(arrival_rate_per_min))
    mean_gap_s = 60.0 / rate
    rng = random.Random(int(seed))

    if include_unavailable_check:
        wt_pool = available_generator_workload_types(workload_types)
    else:
        wt_pool = [
            wt for wt in (workload_types or list(WORKLOAD_VARIANTS.keys()))
            if wt in WORKLOAD_REGISTRY
        ]
    if not wt_pool:
        wt_pool = ["matrix", "resnet18", "memory"]

    plan: list[GeneratedWorkloadSpec] = []
    t_offset = 0.0
    burst_id = 0
    burst_remaining = 0

    for i in range(max(1, int(total_jobs))):
        wt = wt_pool[i % len(wt_pool)] if pat == "periodic" else rng.choice(wt_pool)
        variants = WORKLOAD_VARIANTS.get(wt) or [{}]
        raw_var = dict(rng.choice(variants))
        est_iso = float(raw_var.pop("_est_iso_ms", 5.0))

        cls = get_workload_class(wt)
        inst = cls()
        cfg = inst.validate_config(raw_var)
        est = inst.estimate_requirements(cfg)
        req_vram = int(est["requested_vram_mb"])

        mult = _sample_slo_multiplier(rng, slo_mode)
        slo_ms = round(est_iso * mult, 2) if mult is not None else None

        if i == 0:
            delay_s = 0.0
            cur_burst = None
        elif pat == "periodic":
            delay_s = round(mean_gap_s, 3)
            cur_burst = None
        elif pat == "bursty":
            if burst_remaining > 0:
                delay_s = round(rng.uniform(0.05, 0.25), 3)
                burst_remaining -= 1
                cur_burst = burst_id
            elif rng.random() < burst_probability:
                burst_id += 1
                burst_remaining = max(1, int(burst_size) - 1)
                delay_s = round(mean_gap_s * rng.uniform(1.4, 2.2), 3)
                cur_burst = burst_id
            else:
                delay_s = round(mean_gap_s * rng.uniform(0.7, 1.5), 3)
                cur_burst = None
        else:  # random (Poisson exponential)
            u = max(1e-6, min(0.999999, rng.random()))
            delay_s = round(min(mean_gap_s * 3.0, -mean_gap_s * math.log(u)), 3)
            cur_burst = None

        t_offset = round(t_offset + delay_s, 3)
        plan.append(
            GeneratedWorkloadSpec(
                seq_index=i,
                workload_name=f"Auto-{wt}-{i + 1:02d}-s{seed}",
                workload_type=wt,
                config=cfg,
                requested_vram_mb=req_vram,
                slo_ms=slo_ms,
                slo_multiplier=mult,
                delay_before_s=delay_s,
                scheduled_offset_s=t_offset,
                burst_group=cur_burst,
            )
        )
    return plan


class HttpWorkloadClient:
    """Submits generated workloads and tracks lifecycle via the scheduler HTTP API."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                return err.code, json.loads(raw)
            except json.JSONDecodeError:
                return err.code, {"error": raw}

    def submit(
        self,
        spec: GeneratedWorkloadSpec,
        policy: str = "uncertainty_aware",
        execution_backend: str = "local",
    ) -> dict[str, Any]:
        payload = {
            "workload_type": spec.workload_type,
            "name": spec.workload_name,
            "config": spec.config,
            "latency_slo_ms": spec.slo_ms,
            "policy": policy,
            "execution_backend": execution_backend,
        }
        code, resp = self._req("POST", "/api/workloads/submit", payload)
        resp["_http_status"] = code
        return resp

    def poll_local(self, workload_id: str) -> dict[str, Any]:
        code, resp = self._req("GET", f"/api/workloads/{workload_id}")
        resp["_http_status"] = code
        return resp

    def poll_k8s_all(self) -> list[dict[str, Any]]:
        code, resp = self._req("GET", "/api/k8s/workloads")
        if code != 200:
            return []
        return list(resp.get("workloads") or [])


class WorkloadGenerator:
    """Runs repeatable automatic workload campaigns and tracks full job lifecycles."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        submit_fn: Callable[[GeneratedWorkloadSpec, str, str], dict[str, Any]] | None = None,
        poll_fn: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.client = HttpWorkloadClient(base_url=base_url)
        self.submit_fn = submit_fn
        self.poll_fn = poll_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "running": False,
            "campaign_id": None,
            "started_at": None,
            "finished_at": None,
            "config": {},
            "planned_total": 0,
            "submitted_count": 0,
            "records": [],
            "summary": {},
            "error": None,
        }

    def _submit_one(
        self,
        spec: GeneratedWorkloadSpec,
        policy: str,
        backend: str,
    ) -> dict[str, Any]:
        if self.submit_fn is not None:
            return self.submit_fn(spec, policy, backend)
        return self.client.submit(spec, policy=policy, execution_backend=backend)

    def _poll_local_one(self, job_id: str) -> dict[str, Any]:
        if self.poll_fn is not None:
            return self.poll_fn(job_id)
        return self.client.poll_local(job_id)

    @staticmethod
    def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        if total == 0:
            return {"total": 0}
        terminal = {"COMPLETED", "FAILED", "REJECTED", "CANCELLED"}
        completed = [r for r in records if r.get("status") == "COMPLETED"]
        rejected = [r for r in records if r.get("status") == "REJECTED"]
        failed = [r for r in records if r.get("status") == "FAILED"]
        queued = [r for r in records if r.get("status") in ("QUEUED", "PENDING")]
        running = [r for r in records if r.get("status") == "RUNNING"]

        p95s = [float(r["actual_p95_ms"]) for r in completed if r.get("actual_p95_ms") is not None]
        qdelays = [float(r["queue_delay_s"]) for r in records if r.get("queue_delay_s") is not None]
        slo_checked = [r for r in completed if r.get("slo_violated") is not None]
        slo_viols = [r for r in slo_checked if r.get("slo_violated") is True]
        done_count = sum(1 for r in records if r.get("status") in terminal)
        admitted_count = total - len(rejected)

        return {
            "total": total,
            "done": done_count,
            "completed": len(completed),
            "running": len(running),
            "queued": len(queued),
            "rejected": len(rejected),
            "failed": len(failed),
            "admission_rate": round(admitted_count / total, 4),
            "slo_violations": len(slo_viols),
            "slo_violation_rate": round(len(slo_viols) / len(slo_checked), 4) if slo_checked else 0.0,
            "mean_actual_p95_ms": round(sum(p95s) / len(p95s), 4) if p95s else None,
            "mean_queue_delay_s": round(sum(qdelays) / len(qdelays), 4) if qdelays else 0.0,
        }

    def run_campaign(
        self,
        total_jobs: int = 8,
        arrival_rate_per_min: float = 24.0,
        pattern: str = "bursty",
        workload_types: list[str] | None = None,
        slo_mode: str = "mixed",
        seed: int = 42,
        policy: str = "uncertainty_aware",
        execution_backend: str = "local",
        wait_for_completion: bool = True,
        poll_interval_s: float = 0.75,
        completion_timeout_s: float = 120.0,
        max_delay_cap_s: float = 3.0,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        cid = campaign_id or f"camp-{pattern}-s{seed}-{int(time.time())}"
        with self._lock:
            self._stop_event.clear()
            self._state = {
                "running": True,
                "campaign_id": cid,
                "started_at": _now_iso(),
                "finished_at": None,
                "config": {
                    "total_jobs": total_jobs,
                    "arrival_rate_per_min": arrival_rate_per_min,
                    "pattern": pattern,
                    "workload_types": workload_types or "auto",
                    "slo_mode": slo_mode,
                    "seed": seed,
                    "policy": policy,
                    "execution_backend": execution_backend,
                },
                "planned_total": total_jobs,
                "submitted_count": 0,
                "records": [],
                "summary": {},
                "error": None,
            }
        plan = generate_campaign_plan(
            total_jobs=total_jobs,
            arrival_rate_per_min=arrival_rate_per_min,
            pattern=pattern,
            workload_types=workload_types,
            slo_mode=slo_mode,
            seed=seed,
            include_unavailable_check=(self.submit_fn is None),
        )
        with self._lock:
            self._state["planned_total"] = len(plan)

        records: list[dict[str, Any]] = []
        try:
            for spec in plan:
                if self._stop_event.is_set():
                    break
                wait_s = min(max_delay_cap_s, spec.delay_before_s)
                if wait_s > 0:
                    self._stop_event.wait(wait_s)
                    if self._stop_event.is_set():
                        break

                submit_mono = time.monotonic()
                resp = self._submit_one(spec, policy, execution_backend)
                status = str(resp.get("status") or ("PENDING" if execution_backend == "kubernetes" else "SUBMITTED")).upper()
                rec_id = resp.get("id") or resp.get("job_name") or f"seq-{spec.seq_index}"
                pf = resp.get("preflight_decision") or {}
                rec = {
                    "seq_index": spec.seq_index,
                    "id": rec_id,
                    "job_name": resp.get("job_name"),
                    "workload": spec.workload_name,
                    "workload_type": spec.workload_type,
                    "policy": policy,
                    "backend": execution_backend,
                    "slo_ms": spec.slo_ms,
                    "requested_vram_mb": spec.requested_vram_mb,
                    "admission_decision": resp.get("admission_decision") or pf.get("admission_decision"),
                    "status": status,
                    "gpu_index": resp.get("gpu_index") if resp.get("gpu_index") is not None else pf.get("gpu_index"),
                    "predicted_p95_ms": resp.get("predicted_p95_ms") or pf.get("predicted_p95_ms"),
                    "interval_upper_ms": resp.get("interval_upper_ms") or pf.get("interval_upper_ms"),
                    "uncertainty_tier": resp.get("uncertainty_tier") or pf.get("uncertainty_tier"),
                    "actual_p95_ms": None,
                    "slo_violated": None,
                    "submitted_at": _now_iso(),
                    "submitted_monotonic": submit_mono,
                    "started_monotonic": submit_mono if status == "RUNNING" else None,
                    "queue_delay_s": 0.0 if status == "RUNNING" else None,
                    "reason": resp.get("reason") or resp.get("error") or pf.get("reason"),
                }
                records.append(rec)
                with self._lock:
                    self._state["submitted_count"] = len(records)
                    self._state["records"] = [
                        {k: v for k, v in r.items() if not k.endswith("_monotonic")}
                        for r in records
                    ]
                    self._state["summary"] = self._summarize_records(self._state["records"])

            if wait_for_completion and not self._stop_event.is_set():
                deadline = time.monotonic() + completion_timeout_s
                terminal = {"COMPLETED", "FAILED", "REJECTED", "CANCELLED"}
                while time.monotonic() < deadline and not self._stop_event.is_set():
                    pending = [r for r in records if r["status"] not in terminal]
                    if not pending:
                        break
                    if execution_backend == "kubernetes":
                        k8s_wls = self.client.poll_k8s_all()
                        by_job = {w.get("job_name"): w for w in k8s_wls}
                        for r in pending:
                            kw = by_job.get(r.get("job_name"))
                            if not kw:
                                continue
                            st = str(kw.get("status") or r["status"]).upper()
                            if st == "RUNNING" and r["started_monotonic"] is None:
                                r["started_monotonic"] = time.monotonic()
                                r["queue_delay_s"] = round(r["started_monotonic"] - r["submitted_monotonic"], 3)
                            r["status"] = st
                            r["gpu_index"] = kw.get("gpu_slot", r["gpu_index"])
                            r["actual_p95_ms"] = kw.get("actual_p95_ms")
                            r["slo_violated"] = kw.get("slo_violated")
                            if st in terminal and r["queue_delay_s"] is None:
                                r["queue_delay_s"] = round(time.monotonic() - r["submitted_monotonic"], 3)
                    else:
                        for r in pending:
                            info = self._poll_local_one(str(r["id"]))
                            st = str(info.get("status") or r["status"]).upper()
                            if st == "RUNNING" and r["started_monotonic"] is None:
                                r["started_monotonic"] = time.monotonic()
                                r["queue_delay_s"] = round(r["started_monotonic"] - r["submitted_monotonic"], 3)
                            r["status"] = st
                            if info.get("gpu_index") is not None:
                                r["gpu_index"] = info.get("gpu_index")
                            if r.get("predicted_p95_ms") is None and info.get("predicted_p95_ms") is not None:
                                r["predicted_p95_ms"] = info.get("predicted_p95_ms")
                                r["interval_upper_ms"] = info.get("interval_upper_ms")
                                r["uncertainty_tier"] = info.get("uncertainty_tier")
                                r["admission_decision"] = info.get("admission_decision") or r["admission_decision"]
                            metrics = info.get("metrics") or {}
                            if metrics.get("latency_p95_ms") is not None:
                                r["actual_p95_ms"] = metrics["latency_p95_ms"]
                                if r["slo_ms"] is not None:
                                    r["slo_violated"] = float(r["actual_p95_ms"]) > float(r["slo_ms"])
                            if st in terminal and r["queue_delay_s"] is None:
                                if st == "COMPLETED" and metrics.get("execution_duration_s") is not None:
                                    total_wall = time.monotonic() - r["submitted_monotonic"]
                                    r["queue_delay_s"] = round(max(0.0, total_wall - float(metrics["execution_duration_s"])), 3)
                                else:
                                    r["queue_delay_s"] = 0.0

                    with self._lock:
                        self._state["records"] = [
                            {k: v for k, v in r.items() if not k.endswith("_monotonic")}
                            for r in records
                        ]
                        self._state["summary"] = self._summarize_records(self._state["records"])

                    if any(r["status"] not in terminal for r in records):
                        self._stop_event.wait(poll_interval_s)

        except Exception as exc:
            with self._lock:
                self._state["error"] = str(exc)
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["finished_at"] = _now_iso()
                self._state["records"] = [
                    {k: v for k, v in r.items() if not k.endswith("_monotonic")}
                    for r in records
                ]
                self._state["summary"] = self._summarize_records(self._state["records"])

        return self.status()

    def start_async(self, **kwargs: Any) -> dict[str, Any]:
        cid = f"camp-{kwargs.get('pattern', 'bursty')}-s{kwargs.get('seed', 42)}-{int(time.time())}"
        with self._lock:
            if self._state.get("running"):
                return {"started": False, "error": "A workload generator campaign is already running.", "state": json.loads(json.dumps(self._state))}
            self._stop_event.clear()
            self._state = {
                "running": True,
                "campaign_id": cid,
                "started_at": _now_iso(),
                "finished_at": None,
                "config": dict(kwargs),
                "planned_total": int(kwargs.get("total_jobs", 8)),
                "submitted_count": 0,
                "records": [],
                "summary": {},
                "error": None,
            }
        run_kwargs = dict(kwargs)
        run_kwargs["campaign_id"] = cid
        self._thread = threading.Thread(target=self.run_campaign, kwargs=run_kwargs, daemon=True)
        self._thread.start()
        return {"started": True, "state": self.status()}

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatic GPU workload campaign generator.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--preset",
        choices=tuple(CAMPAIGN_PRESETS.keys()),
        default=None,
        help="Named reproducible campaign preset.",
    )
    parser.add_argument("--pattern", choices=ARRIVAL_PATTERNS, default=None)
    parser.add_argument("--rate", type=float, default=None, help="Mean arrival rate (jobs/min)")
    parser.add_argument("--count", type=int, default=None, help="Total workloads in campaign")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--policy", default="uncertainty_aware")
    parser.add_argument("--backend", choices=("local", "kubernetes"), default="local")
    parser.add_argument("--slo-mode", choices=SLO_MODES, default=None)
    parser.add_argument("--types", default=None, help="Comma-separated workload types")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    preset_cfg = CAMPAIGN_PRESETS[args.preset] if args.preset else {}
    pattern = args.pattern if args.pattern is not None else str(preset_cfg.get("pattern", "bursty"))
    rate = args.rate if args.rate is not None else float(preset_cfg.get("arrival_rate_per_min", 24.0))
    count = args.count if args.count is not None else int(preset_cfg.get("total_jobs", 8))
    seed = args.seed if args.seed is not None else int(preset_cfg.get("seed", 42))
    slo_mode = args.slo_mode if args.slo_mode is not None else str(preset_cfg.get("slo_mode", "mixed"))
    burst_size = int(preset_cfg.get("burst_size", 3))
    burst_probability = float(preset_cfg.get("burst_probability", 0.35))

    if args.types is not None:
        wt_list = [t.strip() for t in args.types.split(",") if t.strip()] or None
    elif "workload_types" in preset_cfg:
        wt_list = list(preset_cfg["workload_types"])
    else:
        wt_list = None

    if args.dry_run:
        plan = generate_campaign_plan(
            total_jobs=count,
            arrival_rate_per_min=rate,
            pattern=pattern,
            workload_types=wt_list,
            slo_mode=slo_mode,
            seed=seed,
            burst_size=burst_size,
            burst_probability=burst_probability,
            include_unavailable_check=False,
        )
        out_payload: dict[str, Any] = {
            "dry_run": True,
            "count": len(plan),
            "plan": [p.to_dict() for p in plan],
        }
        if args.preset:
            out_payload["preset"] = args.preset
        print(json.dumps(out_payload, indent=2))
        return 0

    gen = WorkloadGenerator(base_url=args.url)
    res = gen.run_campaign(
        total_jobs=count,
        arrival_rate_per_min=rate,
        pattern=pattern,
        workload_types=wt_list,
        slo_mode=slo_mode,
        seed=seed,
        policy=args.policy,
        execution_backend=args.backend,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from collections import deque
import csv
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import app as base
from scheduler.admission import SUPPORTED_POLICIES
from scheduler.engine import DEFAULT_DATASET_PATH, SchedulerIntelligenceEngine
from scheduler.history import load_configured_weights
from scheduler.k8s import (
    build_k8s_gpu_job_manifest,
    collect_cluster_snapshot,
    delete_k8s_workload,
    fetch_k8s_workload_logs,
    inspect_kubernetes_environment,
    submit_k8s_job,
)
from workloads import ValidationError, get_workload_class, list_workload_types
from workloads.generator import WorkloadGenerator, generate_campaign_plan, get_campaign_presets

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
WORKLOAD_EXECUTIONS_CSV = RESULTS_DIR / "workload_executions.csv"
EVALUATION_JSON = RESULTS_DIR / "eval" / "scheduler_evaluation.json"
DATASET_MANIFEST_JSON = ROOT_DIR / "data" / "metadata" / "dataset_manifest.json"
WORKER = ROOT_DIR / "gpu_worker.py"
SCHEDULER_ENGINE = SchedulerIntelligenceEngine()
CAMPAIGN_GENERATOR = WorkloadGenerator(base_url=f"http://127.0.0.1:{base.PORT}")
DEFAULT_POLICY = "uncertainty_aware"

JOBS: dict[str, dict] = {}
WORKLOADS: list[dict] = []
JOBS_LOCK = threading.Lock()
CSV_LOCK = threading.Lock()
TELEMETRY_LOCK = threading.Lock()
TELEMETRY_SERIES: deque[dict] = deque(maxlen=180)
LAST_GPU_TELEMETRY: dict = {"available": False, "gpus": []}
_K8S_CACHE_LOCK = threading.Lock()
_K8S_SNAP_CACHE: tuple[float, dict] | None = None
_K8S_SYNCED_PODS: set[str] = set()
_DISPATCHER_STARTED = False
_DISPATCHER_STOP = threading.Event()

OLD_GET = base.Handler.do_GET
OLD_POST = base.Handler.do_POST

EXECUTION_CSV_FIELDS = [
    "timestamp",
    "job_id",
    "backend",
    "workload_type",
    "workload_name",
    "gpu_id",
    "configuration",
    "requested_vram_mb",
    "actual_peak_vram_mb",
    "execution_duration_s",
    "latency_p50_ms",
    "latency_p95_ms",
    "throughput",
    "throughput_unit",
    "policy",
    "slo_ms",
    "predicted_p95_ms",
    "interval_lower_ms",
    "interval_upper_ms",
    "uncertainty_tier",
    "slo_violated",
    "prediction_error_ms",
    "in_ci90",
    "p95_slowdown_ratio",
    "concurrent_count",
    "final_status",
    "error",
]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_read_tail(path_str: str | None, limit: int = 8000) -> str:
    if not path_str:
        return ""
    try:
        return Path(path_str).read_text(errors="replace")[-limit:]
    except OSError:
        return ""


def _set_entry_stage(entry: dict, stage: str, detail: str | None = None) -> None:
    entry["stage"] = stage
    hist = entry.setdefault("stage_history", [])
    if not hist or hist[-1].get("stage") != stage:
        hist.append({"stage": stage, "at": _now_iso(), "detail": detail})


def _enrich_entry_comparison(entry: dict) -> None:
    metrics = entry.get("metrics") or {}
    actual_p95 = metrics.get("latency_p95_ms")
    if actual_p95 is None:
        return
    act = float(actual_p95)
    entry["actual_p95_ms"] = round(act, 4)
    slo = entry.get("slo_ms")
    if slo is not None:
        entry["slo_violated"] = act > float(slo)
    pred = entry.get("predicted_p95_ms")
    if pred is not None:
        entry["prediction_error_ms"] = round(abs(act - float(pred)), 4)
    lo = entry.get("interval_lower_ms")
    hi = entry.get("interval_upper_ms")
    if lo is not None and hi is not None:
        entry["in_ci90"] = float(lo) <= act <= float(hi)
    iso = entry.get("isolated_p95_ms")
    if iso is not None and float(iso) > 0:
        entry["p95_slowdown_ratio"] = round(act / float(iso), 4)


def _sync_history_decision_with_entry(entry: dict) -> None:
    dec_id = entry.get("decision_id")
    if not dec_id or not hasattr(base, "HISTORY") or not hasattr(base, "LOCK"):
        return
    with base.LOCK:
        for h in base.HISTORY:
            if h.get("decision_id") == dec_id:
                h["actual_p95_ms"] = entry.get("actual_p95_ms")
                h["slo_violated"] = entry.get("slo_violated")
                h["in_ci90"] = entry.get("in_ci90")
                h["prediction_error_ms"] = entry.get("prediction_error_ms")
                h["execution_status"] = entry.get("status")
                break


def _record_entry_to_history_store(entry: dict) -> None:
    gidx = entry.get("gpu_index")
    if gidx is None:
        return
    try:
        SCHEDULER_ENGINE.history_store.record_completed_run(
            gpu_index=int(gidx),
            workload_type=entry.get("workload_type") or "matrix",
            is_colocated=bool((entry.get("concurrent_count") or 1) > 1),
            slowdown_ratio=entry.get("p95_slowdown_ratio"),
            slo_violated=entry.get("slo_violated"),
            requested_vram_mb=entry.get("vram_mb") if entry.get("vram_mb") is not None else entry.get("requested_vram_mb"),
            timestamp=entry.get("finished_at") or entry.get("timestamp"),
        )
    except Exception:
        pass


def _upgrade_execution_csv_header_locked() -> None:
    if not WORKLOAD_EXECUTIONS_CSV.exists() or WORKLOAD_EXECUTIONS_CSV.stat().st_size == 0:
        return
    with WORKLOAD_EXECUTIONS_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fields = reader.fieldnames or []
        if existing_fields == EXECUTION_CSV_FIELDS:
            return
        existing_rows = list(reader)
    with WORKLOAD_EXECUTIONS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXECUTION_CSV_FIELDS)
        writer.writeheader()
        for old_row in existing_rows:
            writer.writerow({k: old_row.get(k, "") for k in EXECUTION_CSV_FIELDS})


def _append_execution_csv(entry: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    metrics = entry.get("metrics") or {}
    row = {
        "timestamp": entry.get("finished_at") or _now_iso(),
        "job_id": entry.get("id") or entry.get("job_id"),
        "backend": entry.get("backend") or "local",
        "workload_type": entry.get("workload_type") or "matrix",
        "workload_name": entry.get("workload"),
        "gpu_id": entry.get("gpu_index") if entry.get("gpu_index") is not None else "",
        "configuration": json.dumps(entry.get("config") or {}, separators=(",", ":")),
        "requested_vram_mb": entry.get("vram_mb") if entry.get("vram_mb") is not None else entry.get("requested_vram_mb", ""),
        "actual_peak_vram_mb": metrics.get("peak_allocated_vram_mb", ""),
        "execution_duration_s": entry.get("execution_duration_s") if entry.get("execution_duration_s") is not None else metrics.get("execution_duration_s", ""),
        "latency_p50_ms": metrics.get("latency_p50_ms", ""),
        "latency_p95_ms": metrics.get("latency_p95_ms", ""),
        "throughput": metrics.get("throughput", ""),
        "throughput_unit": metrics.get("throughput_unit", ""),
        "policy": entry.get("policy") or "",
        "slo_ms": entry.get("slo_ms") if entry.get("slo_ms") is not None else "",
        "predicted_p95_ms": entry.get("predicted_p95_ms") if entry.get("predicted_p95_ms") is not None else "",
        "interval_lower_ms": entry.get("interval_lower_ms") if entry.get("interval_lower_ms") is not None else "",
        "interval_upper_ms": entry.get("interval_upper_ms") if entry.get("interval_upper_ms") is not None else "",
        "uncertainty_tier": entry.get("uncertainty_tier") or "",
        "slo_violated": "" if entry.get("slo_violated") is None else str(bool(entry.get("slo_violated"))).lower(),
        "prediction_error_ms": entry.get("prediction_error_ms") if entry.get("prediction_error_ms") is not None else "",
        "in_ci90": "" if entry.get("in_ci90") is None else str(bool(entry.get("in_ci90"))).lower(),
        "p95_slowdown_ratio": entry.get("p95_slowdown_ratio") if entry.get("p95_slowdown_ratio") is not None else "",
        "concurrent_count": entry.get("concurrent_count", 1),
        "final_status": entry.get("status"),
        "error": entry.get("error") or "",
    }
    with CSV_LOCK:
        _upgrade_execution_csv_header_locked()
        new_file = (
            not WORKLOAD_EXECUTIONS_CSV.exists()
            or WORKLOAD_EXECUTIONS_CSV.stat().st_size == 0
        )
        with WORKLOAD_EXECUTIONS_CSV.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EXECUTION_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def job_info(job: dict) -> dict:
    proc = job.get("process")
    code = proc.poll() if proc is not None else job.get("return_code")
    if job.get("cancelled"):
        status = "CANCELLED"
    elif code is None:
        status = "RUNNING"
    elif code == 0:
        status = "COMPLETED"
    else:
        status = "FAILED"

    return {
        "id": job["id"],
        "workload": job["workload"],
        "workload_type": job.get("workload_type", "matrix"),
        "gpu_index": job["gpu_index"],
        "vram_mb": job.get("vram_mb"),
        "timestamp": job.get("timestamp"),
        "status": status,
        "return_code": code,
        "output": _safe_read_tail(job.get("log")),
    }


def get_jobs() -> list[dict]:
    with JOBS_LOCK:
        return [job_info(j) for j in reversed(list(JOBS.values()))]


def _sync_job_completion_locked(entry: dict, job: dict) -> None:
    """Update workload entry when its subprocess terminates (caller holds JOBS_LOCK)."""
    if entry.get("recorded_completion"):
        return
    proc = job.get("process")
    if proc is None:
        return
    code = proc.poll()
    if code is None:
        return

    entry["return_code"] = code
    entry["finished_at"] = entry.get("finished_at") or _now_iso()
    if entry.get("started_monotonic"):
        entry["execution_duration_s"] = round(
            max(0.0, time.monotonic() - entry["started_monotonic"]), 3
        )

    if job.get("cancelled") or entry.get("status") == "CANCELLED":
        entry["status"] = "CANCELLED"
        entry["error"] = entry.get("error") or "Cancelled by user."
    else:
        result_file = job.get("result_file")
        parsed = None
        if result_file and Path(result_file).is_file():
            try:
                parsed = json.loads(Path(result_file).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                parsed = None

        if parsed and parsed.get("status") == "COMPLETED" and code == 0:
            entry["status"] = "COMPLETED"
            entry["metrics"] = parsed.get("metrics")
            if entry["metrics"] and entry["metrics"].get("execution_duration_s") is not None:
                entry["execution_duration_s"] = entry["metrics"]["execution_duration_s"]
            entry["error"] = None
            _enrich_entry_comparison(entry)
            _set_entry_stage(entry, "COMPLETED", f"p95={entry.get('actual_p95_ms')} ms")
        elif code == 0 and not result_file:
            # Legacy gpu_worker.py execution
            entry["status"] = "COMPLETED"
            entry["error"] = None
            _set_entry_stage(entry, "COMPLETED", "Worker completed")
        else:
            entry["status"] = "FAILED"
            err_msg = (parsed or {}).get("error")
            if not err_msg:
                tail = _safe_read_tail(job.get("log"), 800).strip()
                err_msg = tail.splitlines()[-1] if tail else f"Worker exited with code {code}."
            entry["error"] = err_msg
            _set_entry_stage(entry, "FAILED", err_msg)

    entry["recorded_completion"] = True
    _sync_history_decision_with_entry(entry)
    if entry.get("status") == "COMPLETED":
        _record_entry_to_history_store(entry)
    if entry.get("record_to_csv", True):
        _append_execution_csv(entry)


def _poll_running_and_dispatch(telemetry: dict | None = None) -> None:
    with JOBS_LOCK:
        for entry in WORKLOADS:
            jid = entry.get("job_id")
            if jid and jid in JOBS and entry.get("status") == "RUNNING":
                _sync_job_completion_locked(entry, JOBS[jid])

        queued_fifo = [
            w for w in reversed(WORKLOADS)
            if w.get("status") == "QUEUED" and w.get("workload_type") and w.get("full_config") is not None
        ]
        if not queued_fifo:
            return

    tel = telemetry if telemetry is not None else base.get_gpus()
    if not tel.get("available"):
        return

    for q_entry in queued_fifo:
        req_vram = int(q_entry.get("vram_mb") or 512)
        with JOBS_LOCK:
            if q_entry.get("status") != "QUEUED":
                continue
            active_by_gpu = _active_jobs_by_gpu_locked()
            pol = _normalize_policy(q_entry.get("policy"))
            decision = SCHEDULER_ENGINE.schedule(
                workload_name=q_entry["workload"],
                workload_type=q_entry.get("workload_type") or "matrix",
                requested_vram_mb=req_vram,
                telemetry=tel,
                active_jobs_by_gpu=active_by_gpu,
                config=q_entry.get("full_config") or q_entry.get("config"),
                slo_ms=q_entry.get("slo_ms"),
                policy=pol,
                safety_reserve_mb=512,
                allow_colocation=False,
            )
            if decision.get("status") == "REJECTED":
                q_entry["status"] = "REJECTED"
                q_entry["admission_decision"] = "REJECT"
                q_entry["reason"] = decision.get("reason")
                q_entry["finished_at"] = _now_iso()
                q_entry["recorded_completion"] = True
                _set_entry_stage(q_entry, "REJECTED", decision.get("reason"))
                _sync_history_decision_with_entry(q_entry)
                if q_entry.get("record_to_csv", True):
                    _append_execution_csv(q_entry)
                continue
            if decision.get("status") != "PLACEMENT_RECOMMENDED" or decision.get("gpu_index") is None:
                continue

            gpu_idx = int(decision["gpu_index"])
            cands = decision.get("candidates") or []
            sel_cand = next((c for c in cands if c.get("gpu_index") == gpu_idx), cands[0] if cands else {})
            q_entry["status"] = "RUNNING"
            q_entry["admission_decision"] = decision.get("admission_decision", "ADMIT")
            q_entry["gpu_index"] = gpu_idx
            q_entry["started_at"] = _now_iso()
            q_entry["started_monotonic"] = time.monotonic()
            q_entry["isolated_p95_ms"] = sel_cand.get("isolated_p95_ms")
            q_entry["predicted_slowdown"] = decision.get("predicted_slowdown")
            q_entry["predicted_p95_ms"] = decision.get("predicted_p95_ms")
            q_entry["interval_lower_ms"] = decision.get("interval_lower_ms")
            q_entry["interval_upper_ms"] = decision.get("interval_upper_ms")
            q_entry["uncertainty_tier"] = decision.get("uncertainty_tier")
            q_entry["reason"] = f"Queue re-evaluation: {decision.get('reason')}"
            _set_entry_stage(q_entry, "ALLOCATED", f"local-host GPU {gpu_idx}")

            _spawn_modular_worker_locked(q_entry, gpu_idx)
            _set_entry_stage(q_entry, "RUNNING", f"Executing on GPU {gpu_idx}")

        # Record re-evaluated placement decision in history
        decision_rec = {
            "status": "PLACEMENT_RECOMMENDED",
            "admission_decision": decision.get("admission_decision", "ADMIT"),
            "policy": pol,
            "gpu_index": gpu_idx,
            "gpu_name": decision.get("gpu_name"),
            "available_vram_mb": decision.get("available_vram_mb"),
            "gpu_utilization": decision.get("gpu_utilization"),
            "predicted_slowdown": decision.get("predicted_slowdown"),
            "predicted_p95_ms": decision.get("predicted_p95_ms"),
            "interval_lower_ms": decision.get("interval_lower_ms"),
            "interval_upper_ms": decision.get("interval_upper_ms"),
            "uncertainty_tier": decision.get("uncertainty_tier"),
            "workload": f"{q_entry['workload']} (dequeued)",
            "requested_vram_mb": req_vram,
            "latency_slo_ms": q_entry.get("slo_ms"),
            "mode": f"{pol}_queue_reevaluation",
            "timestamp": _now_iso(),
            "reason": q_entry["reason"],
            "slo_note": decision.get("slo_note") or "Re-evaluated automatically when GPU became available.",
        }
        if hasattr(base, "HISTORY") and hasattr(base, "LOCK"):
            with base.LOCK:
                base.HISTORY.insert(0, decision_rec)
                del base.HISTORY[100:]


def _record_telemetry_series_point(tel: dict) -> None:
    global LAST_GPU_TELEMETRY
    if not tel.get("available") or not tel.get("gpus"):
        with TELEMETRY_LOCK:
            LAST_GPU_TELEMETRY = tel
        return
    with JOBS_LOCK:
        active_by_gpu = _active_jobs_by_gpu_locked()
    sample_gpus = []
    for g in tel["gpus"]:
        gidx = int(g["index"])
        active = active_by_gpu.get(gidx) or []
        sample_gpus.append({
            "index": gidx,
            "utilization": g.get("utilization"),
            "memory_utilization": g.get("memory_utilization"),
            "memory_used_mb": g.get("memory_used_mb"),
            "memory_free_mb": g.get("memory_free_mb"),
            "memory_total_mb": g.get("memory_total_mb"),
            "power_w": g.get("power_w"),
            "temperature_c": g.get("temperature_c"),
            "active_job": active[0]["workload"] if active else None,
        })
    point = {
        "ts": _now_iso(),
        "label": datetime.now().strftime("%H:%M:%S"),
        "gpus": sample_gpus,
    }
    with TELEMETRY_LOCK:
        LAST_GPU_TELEMETRY = tel
        TELEMETRY_SERIES.append(point)


def _get_cached_k8s_snapshot(telemetry: dict | None = None, max_age_s: float = 2.5) -> dict:
    global _K8S_SNAP_CACHE
    now = time.monotonic()
    with _K8S_CACHE_LOCK:
        if _K8S_SNAP_CACHE is not None and (now - _K8S_SNAP_CACHE[0]) < max_age_s:
            return _K8S_SNAP_CACHE[1]
    tel = telemetry if telemetry is not None else base.get_gpus()
    snap = collect_cluster_snapshot(tel)
    if snap.get("connected"):
        _sync_completed_k8s_workloads(snap)
    with _K8S_CACHE_LOCK:
        _K8S_SNAP_CACHE = (now, snap)
    return snap


def _sync_completed_k8s_workloads(snap: dict) -> None:
    for w in snap.get("workloads") or []:
        st = str(w.get("status") or "").upper()
        if st not in ("COMPLETED", "FAILED"):
            continue
        pod_key = str(w.get("pod_name") or w.get("job_id") or "")
        if not pod_key:
            continue
        with _K8S_CACHE_LOCK:
            if pod_key in _K8S_SYNCED_PODS:
                continue
            _K8S_SYNCED_PODS.add(pod_key)
        pred_p95 = w.get("predicted_p95_ms")
        ci_lo = w.get("interval_lower_ms")
        ci_hi = w.get("interval_upper_ms")
        act_p95 = w.get("actual_p95_ms")
        in_ci90 = None
        if act_p95 is not None and ci_lo is not None and ci_hi is not None:
            in_ci90 = float(ci_lo) <= float(act_p95) <= float(ci_hi)
        entry = {
            "id": w.get("job_id") or pod_key,
            "workload": w.get("workload"),
            "workload_type": w.get("workload_type") or "matrix",
            "backend": "kubernetes",
            "gpu_index": w.get("gpu_slot"),
            "config": {},
            "requested_vram_mb": w.get("requested_vram_mb"),
            "policy": w.get("policy"),
            "slo_ms": w.get("slo_ms"),
            "predicted_p95_ms": pred_p95,
            "interval_lower_ms": ci_lo,
            "interval_upper_ms": ci_hi,
            "uncertainty_tier": w.get("uncertainty_tier"),
            "slo_violated": w.get("slo_violated"),
            "prediction_error_ms": w.get("prediction_error_ms"),
            "in_ci90": in_ci90,
            "execution_duration_s": w.get("execution_duration_s"),
            "finished_at": w.get("finished_at") or _now_iso(),
            "status": st,
            "error": w.get("failure_reason"),
            "concurrent_count": 1,
            "metrics": {
                "latency_p95_ms": act_p95,
                "throughput": w.get("actual_throughput"),
                "throughput_unit": w.get("throughput_unit"),
                "peak_allocated_vram_mb": w.get("peak_vram_mb"),
                "execution_duration_s": w.get("execution_duration_s"),
            },
        }
        _append_execution_csv(entry)
        if st == "COMPLETED":
            _record_entry_to_history_store(entry)


def _dispatcher_loop() -> None:
    tick = 0
    while not _DISPATCHER_STOP.is_set():
        try:
            tel = base.get_gpus()
            _poll_running_and_dispatch(telemetry=tel)
            _record_telemetry_series_point(tel)
            if tick % 3 == 0 and tel.get("available") and tel.get("gpus"):
                SCHEDULER_ENGINE.history_store.record_live_telemetry(tel["gpus"])
        except Exception as exc:
            print(f"[DISPATCHER] Error: {exc}")
        tick += 1
        _DISPATCHER_STOP.wait(1.0)


def start_dispatcher() -> None:
    global _DISPATCHER_STARTED
    if not _DISPATCHER_STARTED:
        _DISPATCHER_STARTED = True
        _DISPATCHER_STOP.clear()
        t = threading.Thread(target=_dispatcher_loop, daemon=True, name="gpu-queue-dispatcher")
        t.start()


def _spawn_modular_worker_locked(entry: dict, gpu_index: int) -> None:
    """Spawn `python -m workloads.runner` for entry on gpu_index (caller holds JOBS_LOCK)."""
    job_id = entry["id"]
    tmp_dir = Path(tempfile.gettempdir())
    log_path = str(tmp_dir / f"gpu-workload-{job_id}.log")
    cfg_path = tmp_dir / f"gpu-workload-{job_id}-cfg.json"
    res_path = tmp_dir / f"gpu-workload-{job_id}-res.json"

    cfg_path.write_text(json.dumps(entry.get("full_config") or entry.get("config") or {}), encoding="utf-8")
    if res_path.exists():
        res_path.unlink()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT_DIR) + (f":{existing_pp}" if existing_pp else "")

    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "workloads.runner",
                "--job-id",
                job_id,
                "--workload-type",
                entry["workload_type"],
                "--config-file",
                str(cfg_path),
                "--result-file",
                str(res_path),
            ],
            cwd=str(ROOT_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    entry["job_id"] = job_id
    JOBS[job_id] = {
        "id": job_id,
        "workload": entry["workload"],
        "workload_type": entry["workload_type"],
        "gpu_index": gpu_index,
        "vram_mb": entry["vram_mb"],
        "timestamp": entry.get("started_at") or entry.get("timestamp"),
        "process": process,
        "log": log_path,
        "result_file": str(res_path),
        "config_file": str(cfg_path),
        "cancelled": False,
    }


def get_workloads() -> dict:
    if not _DISPATCHER_STARTED:
        _poll_running_and_dispatch()
    with JOBS_LOCK:
        items = []
        counts = {
            "submitted": 0,
            "running": 0,
            "queued": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "rejected": 0,
            "total": 0,
        }
        for entry in WORKLOADS:
            item = {k: v for k, v in entry.items() if k not in ("full_config", "started_monotonic", "recorded_completion", "record_to_csv")}
            job_id = item.get("job_id")
            if job_id and job_id in JOBS:
                info = job_info(JOBS[job_id])
                if item.get("status") not in ("COMPLETED", "FAILED", "CANCELLED"):
                    item["status"] = info["status"]
                item["return_code"] = info["return_code"]
                item["gpu_index"] = info["gpu_index"]
                if item["status"] == "RUNNING" and entry.get("started_monotonic"):
                    item["execution_duration_s"] = round(
                        time.monotonic() - entry["started_monotonic"], 1
                    )
            status_key = str(item.get("status", "")).lower()
            if status_key in counts:
                counts[status_key] += 1
            counts["total"] += 1
            items.append(item)
        return {"counts": counts, "workloads": items}


def build_overview_live() -> dict:
    """Consolidated real-time snapshot for the Live Overview Control Center."""
    with TELEMETRY_LOCK:
        cached_tel = LAST_GPU_TELEMETRY if LAST_GPU_TELEMETRY.get("available") else None
        series = list(TELEMETRY_SERIES)[-120:]
    tel = cached_tel if (_DISPATCHER_STARTED and cached_tel is not None) else base.get_gpus()
    if not _DISPATCHER_STARTED and tel.get("available"):
        _record_telemetry_series_point(tel)
        with TELEMETRY_LOCK:
            series = list(TELEMETRY_SERIES)[-120:]

    k8s_snap = _get_cached_k8s_snapshot(telemetry=tel, max_age_s=2.5)
    k8s_conn = bool(k8s_snap.get("connected"))
    wl_data = get_workloads()
    local_items = wl_data.get("workloads") or []

    with JOBS_LOCK:
        local_active_by_gpu = _active_jobs_by_gpu_locked()

    gpus_out = []
    k8s_nodes = k8s_snap.get("nodes") or []
    k8s_workers = [n for n in k8s_nodes if n.get("role") != "control-plane"]
    for g in tel.get("gpus") or []:
        gidx = int(g["index"])
        worker = next((n for n in k8s_workers if n.get("gpu_slot") is not None and int(n["gpu_slot"]) == gidx), None)
        k8s_active = list(worker.get("active_gpu_pods") or []) if worker else []
        local_active = [j["workload"] for j in local_active_by_gpu.get(gidx, [])]
        active_names = k8s_active + local_active
        gpus_out.append({
            **g,
            "node": worker["name"] if worker else f"local-host (GPU {gidx})",
            "gpu_uuid": (worker or {}).get("gpu_uuid"),
            "active_workloads": active_names,
            "occupied": len(active_names) > 0,
        })

    if k8s_conn:
        nodes_out = k8s_workers
    else:
        nodes_out = [
            {
                "name": f"local-host (GPU {g['index']})",
                "role": "local-gpu",
                "ready": True,
                "gpu_slot": g["index"],
                "gpu_model": g.get("name"),
                "gpu_uuid": g.get("gpu_uuid"),
                "gpu_utilization_pct": g.get("utilization"),
                "vram_used_mb": g.get("memory_used_mb"),
                "vram_total_mb": g.get("memory_total_mb"),
                "active_gpu_pods": g.get("active_workloads") or [],
                "available_gpu_slots": 0 if g.get("occupied") else 1,
                "telemetry_available": True,
            }
            for g in gpus_out
        ]

    pipeline: list[dict] = []
    for kw in k8s_snap.get("workloads") or []:
        st = str(kw.get("status") or "PENDING").upper()
        stage = "COMPLETED" if st == "COMPLETED" else (
            "FAILED" if st == "FAILED" else (
                "REJECTED" if st == "REJECTED" else (
                    "RUNNING" if st == "RUNNING" else (
                        "QUEUED" if st == "QUEUED" else (
                            "ALLOCATED" if kw.get("selected_node") else "SUBMITTED"
                        )
                    )
                )
            )
        )
        ci_lo = kw.get("interval_lower_ms")
        ci_hi = kw.get("interval_upper_ms")
        act = kw.get("actual_p95_ms")
        in_ci90 = (float(ci_lo) <= float(act) <= float(ci_hi)) if (act is not None and ci_lo is not None and ci_hi is not None) else None
        pipeline.append({
            "source": "kubernetes",
            "id": kw.get("pod_name"),
            "job_name": kw.get("job_name"),
            "workload": kw.get("workload"),
            "workload_type": kw.get("workload_type"),
            "status": st,
            "stage": stage,
            "stage_history": [],
            "admission_decision": kw.get("admission_outcome"),
            "policy": kw.get("policy"),
            "node": kw.get("selected_node"),
            "gpu_slot": kw.get("gpu_slot"),
            "gpu_uuid": kw.get("allocated_gpu_uuid"),
            "requested_vram_mb": kw.get("requested_vram_mb"),
            "peak_vram_mb": kw.get("peak_vram_mb"),
            "predicted_p95_ms": kw.get("predicted_p95_ms"),
            "interval_lower_ms": ci_lo,
            "interval_upper_ms": ci_hi,
            "uncertainty_tier": kw.get("uncertainty_tier"),
            "actual_p95_ms": act,
            "slo_ms": kw.get("slo_ms"),
            "slo_violated": kw.get("slo_violated"),
            "prediction_error_ms": kw.get("prediction_error_ms"),
            "in_ci90": in_ci90,
            "execution_duration_s": kw.get("execution_duration_s"),
            "throughput": kw.get("actual_throughput"),
            "throughput_unit": kw.get("throughput_unit"),
            "created_at": kw.get("created_at") or "",
            "reason": kw.get("decision_reason"),
            "failure_reason": kw.get("failure_reason"),
            "can_logs": bool(kw.get("selected_node")),
            "can_cancel": False,
            "can_delete": st in ("COMPLETED", "FAILED", "REJECTED"),
            "delete_ref": kw.get("job_name") or kw.get("pod_name"),
        })

    for lw in local_items:
        m = lw.get("metrics") or {}
        act = lw.get("actual_p95_ms") if lw.get("actual_p95_ms") is not None else m.get("latency_p95_ms")
        slo = lw.get("slo_ms")
        slo_viol = lw.get("slo_violated")
        if slo_viol is None and act is not None and slo is not None:
            slo_viol = float(act) > float(slo)
        pred = lw.get("predicted_p95_ms")
        pred_err = lw.get("prediction_error_ms")
        if pred_err is None and act is not None and pred is not None:
            pred_err = round(abs(float(act) - float(pred)), 4)
        ci_lo = lw.get("interval_lower_ms")
        ci_hi = lw.get("interval_upper_ms")
        in_ci90 = lw.get("in_ci90")
        if in_ci90 is None and act is not None and ci_lo is not None and ci_hi is not None:
            in_ci90 = float(ci_lo) <= float(act) <= float(ci_hi)
        st = str(lw.get("status") or "SUBMITTED").upper()
        pipeline.append({
            "source": "local",
            "id": lw.get("id"),
            "job_name": lw.get("job_id") or lw.get("id"),
            "workload": lw.get("workload"),
            "workload_type": lw.get("workload_type") or "matrix",
            "status": st,
            "stage": lw.get("stage") or st,
            "stage_history": lw.get("stage_history") or [],
            "admission_decision": lw.get("admission_decision") or st,
            "policy": lw.get("policy"),
            "node": "local-host" if lw.get("gpu_index") is not None else None,
            "gpu_slot": lw.get("gpu_index"),
            "gpu_uuid": None,
            "requested_vram_mb": lw.get("vram_mb"),
            "peak_vram_mb": m.get("peak_allocated_vram_mb"),
            "predicted_p95_ms": pred,
            "interval_lower_ms": ci_lo,
            "interval_upper_ms": ci_hi,
            "uncertainty_tier": lw.get("uncertainty_tier"),
            "actual_p95_ms": act,
            "slo_ms": slo,
            "slo_violated": slo_viol,
            "prediction_error_ms": pred_err,
            "in_ci90": in_ci90,
            "execution_duration_s": lw.get("execution_duration_s"),
            "throughput": m.get("throughput"),
            "throughput_unit": m.get("throughput_unit"),
            "created_at": lw.get("timestamp") or "",
            "reason": lw.get("reason"),
            "failure_reason": lw.get("error"),
            "can_logs": bool(lw.get("job_id")),
            "can_cancel": st in ("RUNNING", "QUEUED"),
            "can_delete": False,
            "delete_ref": None,
        })

    pipeline.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)

    counts = {
        "submitted": 0,
        "queued": 0,
        "running": 0,
        "completed": 0,
        "rejected": 0,
        "failed": 0,
        "cancelled": 0,
        "total": len(pipeline),
    }
    adm_counts = {"ADMIT": 0, "RECONSIDER_OTHER_GPU": 0, "QUEUE": 0, "REJECT": 0}
    abs_errs = []
    ci_hits = []
    slo_checks = []
    for item in pipeline:
        sk = str(item.get("status") or "").lower()
        if sk == "pending":
            sk = "queued"
        if sk in counts:
            counts[sk] += 1
        adm = str(item.get("admission_decision") or "").upper()
        if adm == "ADMITTED":
            adm = "ADMIT"
        elif adm == "QUEUED":
            adm = "QUEUE"
        elif adm == "REJECTED":
            adm = "REJECT"
        if adm in adm_counts:
            adm_counts[adm] += 1
        if item.get("prediction_error_ms") is not None:
            abs_errs.append(float(item["prediction_error_ms"]))
        if item.get("in_ci90") is not None:
            ci_hits.append(bool(item["in_ci90"]))
        if item.get("slo_violated") is not None:
            slo_checks.append(bool(item["slo_violated"]))

    rf_test = (SCHEDULER_ENGINE.artifact or {}).get("test_evaluation", {}).get("random_forest") or {}
    sched_info = k8s_snap.get("scheduler") or {}
    k8s_ov = k8s_snap.get("overview") or {}
    online_gpus = sum(1 for g in gpus_out if g.get("memory_total_mb") is not None)
    avail_slots = (
        k8s_ov.get("available_gpu_slots", 0)
        if k8s_conn
        else sum(1 for g in gpus_out if not g.get("occupied"))
    )

    return {
        "timestamp": _now_iso(),
        "health": {
            "telemetry_available": bool(tel.get("available")),
            "model_loaded": bool(SCHEDULER_ENGINE.artifact),
            "default_policy": _normalize_policy(None),
            "k8s_connected": k8s_conn,
            "k8s_status_state": k8s_snap.get("status_state") or "disconnected",
            "cluster_name": k8s_snap.get("cluster_name") or "local-host",
            "scheduler_name": k8s_snap.get("scheduler_name") or "cc-gpu-scheduler",
            "scheduler_online": bool(sched_info.get("online")),
            "online_gpus": online_gpus,
            "available_gpu_slots": avail_slots,
        },
        "gpus": gpus_out,
        "telemetry_series": series,
        "nodes": nodes_out,
        "pipeline": pipeline[:40],
        "counts": counts,
        "admission_counts": adm_counts,
        "metrics": {
            "completed_with_metrics": len(abs_errs),
            "mean_abs_error_ms": round(sum(abs_errs) / len(abs_errs), 4) if abs_errs else None,
            "ci90_coverage_pct": round(100.0 * sum(1 for c in ci_hits if c) / len(ci_hits), 1) if ci_hits else None,
            "slo_checked": len(slo_checks),
            "slo_violations": sum(1 for v in slo_checks if v),
            "slo_violation_rate": round(sum(1 for v in slo_checks if v) / len(slo_checks), 4) if slo_checks else 0.0,
            "test_mae_ms": rf_test.get("latency_mae_ms"),
            "test_mae_n": rf_test.get("count"),
        },
        "generator": CAMPAIGN_GENERATOR.status(),
    }


def compute_experiments_summary() -> dict:
    csv_path = RESULTS_DIR / "experiments.csv"
    records = []
    p95_vals = []
    thr_vals = []
    if csv_path.exists():
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    records.append(row)
                    try:
                        p95_vals.append(float(row["p95_operation_latency_ms"]))
                    except (ValueError, TypeError, KeyError):
                        pass
                    try:
                        thr_vals.append(float(row["throughput_ops_sec"]))
                    except (ValueError, TypeError, KeyError):
                        pass
        except OSError:
            pass
    return {
        "available": bool(records),
        "count": len(records),
        "mean_p95_ms": (sum(p95_vals) / len(p95_vals)) if p95_vals else None,
        "mean_throughput_ops_sec": (
            (sum(thr_vals) / len(thr_vals)) if thr_vals else None
        ),
        "records": records[-30:][::-1],
    }


def _sample_std(vals: list[float]) -> float | None:
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return var ** 0.5


def compute_experiment_analysis() -> dict:
    csv_path = RESULTS_DIR / "comparison.csv"
    if not csv_path.exists():
        return {"available": False, "message": "No comparison.csv found yet."}

    groups: dict[str, list[dict]] = {}
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                scenario = row.get("scenario", "")
                try:
                    p95 = float(row["p95_operation_latency_ms"])
                    throughput = float(row["throughput_ops_sec"])
                except (ValueError, TypeError, KeyError):
                    continue
                try:
                    vram = float(row["peak_allocated_vram_mb"])
                except (ValueError, TypeError, KeyError):
                    vram = None
                groups.setdefault(scenario, []).append({
                    "p95": p95,
                    "throughput": throughput,
                    "vram": vram,
                })
    except OSError as exc:
        return {"available": False, "message": str(exc)}

    def summarize(names: list[str]) -> dict | None:
        rows = [
            item
            for name, values in groups.items()
            if name in names
            for item in values
        ]
        if not rows:
            return None
        p95s = [x["p95"] for x in rows]
        thrs = [x["throughput"] for x in rows]
        vrams = [x["vram"] for x in rows if x["vram"] is not None]
        # Aggregate throughput per concurrent scenario (sum of workloads running together in that scenario), averaged across matching scenarios.
        scenario_aggs = [
            sum(item["throughput"] for item in groups[n])
            for n in names
            if groups.get(n)
        ]
        return {
            "count": len(rows),
            "mean_p95_ms": sum(p95s) / len(p95s),
            "std_p95_ms": _sample_std(p95s),
            "mean_throughput_ops_sec": sum(thrs) / len(thrs),
            "std_throughput_ops_sec": _sample_std(thrs),
            "aggregate_throughput_ops_sec": (
                sum(scenario_aggs) / len(scenario_aggs) if scenario_aggs else None
            ),
            "mean_peak_vram_mb": (sum(vrams) / len(vrams)) if vrams else None,
        }

    isolated_names = [n for n in groups if n.startswith("isolated_")]
    colocated_names = [n for n in groups if n.startswith("co_located")]
    distributed_names = [n for n in groups if n.startswith("distributed")]

    isolated = summarize(isolated_names)
    colocated = summarize(colocated_names)
    distributed = summarize(distributed_names)

    if not isolated:
        return {
            "available": False,
            "message": "Isolated baseline measurements are needed for comparison.",
        }

    def delta(current, baseline, key):
        if not current or not baseline or not baseline.get(key):
            return None
        return (current[key] / baseline[key] - 1) * 100

    return {
        "available": True,
        "isolated": isolated,
        "colocated": colocated,
        "distributed": distributed,
        "colocated_p95_change_pct": delta(colocated, isolated, "mean_p95_ms"),
        "colocated_throughput_change_pct": delta(
            colocated, isolated, "mean_throughput_ops_sec"
        ),
        "distributed_p95_change_pct": delta(distributed, isolated, "mean_p95_ms"),
        "distributed_throughput_change_pct": delta(
            distributed, isolated, "mean_throughput_ops_sec"
        ),
        "note": (
            "Preliminary descriptive comparison of collected runs. Not statistically "
            "significant conclusions or performance guarantees; per-workload throughput "
            "measures individual job rate while aggregate throughput sums concurrent jobs."
        ),
    }


def read_workload_executions() -> dict:
    if not WORKLOAD_EXECUTIONS_CSV.exists():
        return {"available": False, "count": 0, "records": []}
    records = []
    try:
        with WORKLOAD_EXECUTIONS_CSV.open("r", newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
    except OSError:
        return {"available": False, "count": 0, "records": []}
    return {
        "available": bool(records),
        "count": len(records),
        "records": records[-50:][::-1],
    }


def _extract_gpu_metrics_from_reason(reason: str | None):
    match = re.search(
        r"has\s+([\d,]+)\s+MiB\s+free\s+and\s+([0-9.]+|None)%\s+current utilization",
        reason or "",
    )
    if not match:
        return None, None
    try:
        vram_free = int(match.group(1).replace(",", ""))
    except ValueError:
        vram_free = None
    try:
        util = None if match.group(2) == "None" else float(match.group(2))
    except ValueError:
        util = None
    return vram_free, util


def _active_jobs_by_gpu_locked() -> dict[int, list[dict]]:
    """Return active running jobs per physical GPU (caller holds JOBS_LOCK)."""
    by_gpu: dict[int, list[dict]] = {}
    for j in JOBS.values():
        proc = j.get("process")
        if proc is not None and proc.poll() is None and not j.get("cancelled"):
            gidx = int(j["gpu_index"])
            by_gpu.setdefault(gidx, []).append({
                "id": j.get("id"),
                "workload": j.get("workload"),
                "workload_type": j.get("workload_type", "matrix"),
                "vram_mb": j.get("vram_mb", 512),
            })
    return by_gpu


def _normalize_policy(raw_policy: str | None) -> str:
    if raw_policy in (None, ""):
        return DEFAULT_POLICY if SCHEDULER_ENGINE.artifact else "baseline_heuristic"
    pol = str(raw_policy).strip().lower()
    if pol not in SUPPORTED_POLICIES:
        raise ValueError(
            f"Unknown scheduling policy '{raw_policy}'. Supported: {', '.join(SUPPORTED_POLICIES)}"
        )
    return pol


def compute_dataset_summary() -> dict:
    if not DEFAULT_DATASET_PATH.is_file():
        return {"available": False, "message": "CC dataset not collected yet."}
    rows = []
    try:
        with DEFAULT_DATASET_PATH.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError as exc:
        return {"available": False, "message": str(exc)}
    if not rows:
        return {"available": False, "message": "CC dataset is empty."}

    by_regime: dict[str, list[float]] = {}
    by_pair: dict[tuple[str, str], list[float]] = {}
    by_scenario_jobs: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        reg = r.get("regime", "unknown")
        try:
            sd = float(r["p95_slowdown_ratio"])
        except (ValueError, TypeError, KeyError):
            continue
        by_regime.setdefault(reg, []).append(sd)
        by_scenario_jobs.setdefault((r.get("scenario_id", ""), r.get("trial_id", "")), []).append(r)

    for (_sid, _tid), grp in by_scenario_jobs.items():
        if len(grp) < 2:
            continue
        for job in grp:
            corunners = [
                o for o in grp
                if o.get("job_id") != job.get("job_id") and str(o.get("gpu_id")) == str(job.get("gpu_id"))
            ]
            if not corunners:
                continue
            try:
                sd = float(job["p95_slowdown_ratio"])
            except (ValueError, TypeError):
                continue
            for cor in corunners:
                key = (job.get("workload_type", "unknown"), cor.get("workload_type", "unknown"))
                by_pair.setdefault(key, []).append(sd)

    regime_summary = {
        reg: {
            "count": len(vals),
            "mean_p95_slowdown": round(sum(vals) / len(vals), 4),
            "max_p95_slowdown": round(max(vals), 4),
        }
        for reg, vals in sorted(by_regime.items())
    }
    workload_types = sorted({r.get("workload_type", "") for r in rows if r.get("workload_type")})
    matrix_rows = []
    for wt_a in workload_types:
        row_cells = []
        for wt_b in workload_types:
            vals = by_pair.get((wt_a, wt_b), [])
            row_cells.append({
                "target": wt_a,
                "corunner": wt_b,
                "count": len(vals),
                "mean_slowdown": round(sum(vals) / len(vals), 4) if vals else None,
            })
        matrix_rows.append({"target": wt_a, "cells": row_cells})

    manifest = {}
    if DATASET_MANIFEST_JSON.is_file():
        try:
            manifest = json.loads(DATASET_MANIFEST_JSON.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    return {
        "available": True,
        "count": len(rows),
        "workload_types": workload_types,
        "regimes": regime_summary,
        "pairwise_colocation_matrix": matrix_rows,
        "manifest": manifest,
    }


def read_evaluation_summary() -> dict:
    if not EVALUATION_JSON.is_file():
        return {"available": False, "message": "Scheduler evaluation report not generated yet."}
    try:
        data = json.loads(EVALUATION_JSON.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    except Exception as exc:
        return {"available": False, "message": str(exc)}


# Prediction- & uncertainty-informed wrapper preserving baseline_heuristic compatibility.
_original_recommend_gpu = base.recommend_gpu


def smart_recommend_gpu(
    name,
    vram_mb,
    slo_ms,
    record_workload=True,
    workload_type="matrix",
    config=None,
    policy=None,
    extra_active_by_gpu=None,
):
    pol = _normalize_policy(policy)
    telemetry = base.get_gpus()
    with JOBS_LOCK:
        active_by_gpu = _active_jobs_by_gpu_locked()
    if extra_active_by_gpu:
        for gidx, jobs_list in extra_active_by_gpu.items():
            active_by_gpu.setdefault(int(gidx), []).extend(jobs_list)

    decision = SCHEDULER_ENGINE.schedule(
        workload_name=name,
        workload_type=workload_type,
        requested_vram_mb=int(vram_mb),
        telemetry=telemetry,
        active_jobs_by_gpu=active_by_gpu,
        config=config,
        slo_ms=slo_ms,
        policy=pol,
        safety_reserve_mb=512,
        allow_colocation=False,
    )

    cands = decision.get("candidates") or []
    sel_gidx = decision.get("gpu_index")
    sel_cand = next((c for c in cands if c.get("gpu_index") == sel_gidx), cands[0] if cands else {})
    decision["isolated_p95_ms"] = sel_cand.get("isolated_p95_ms")

    decision_id = uuid.uuid4().hex[:10]
    decision["decision_id"] = decision_id
    decision["workload"] = name
    decision["workload_type"] = workload_type
    decision["requested_vram_mb"] = int(vram_mb)
    decision["latency_slo_ms"] = slo_ms
    decision["mode"] = pol
    decision["timestamp"] = _now_iso()
    decision.setdefault("available_vram_mb", None)
    decision.setdefault("gpu_utilization", None)

    if hasattr(base, "HISTORY") and hasattr(base, "LOCK"):
        with base.LOCK:
            base.HISTORY.insert(0, decision.copy())
            del base.HISTORY[100:]

    if record_workload:
        status_map = {
            "PLACEMENT_RECOMMENDED": "SUBMITTED",
            "QUEUED": "QUEUED",
            "REJECTED": "REJECTED",
            "ERROR": "FAILED",
        }
        entry = {
            "id": decision_id,
            "decision_id": decision_id,
            "job_id": None,
            "workload": name,
            "workload_type": workload_type,
            "config": config or {},
            "vram_mb": int(vram_mb),
            "slo_ms": slo_ms,
            "policy": pol,
            "admission_decision": decision.get("admission_decision"),
            "predicted_slowdown": decision.get("predicted_slowdown"),
            "predicted_p95_ms": decision.get("predicted_p95_ms"),
            "interval_lower_ms": decision.get("interval_lower_ms"),
            "interval_upper_ms": decision.get("interval_upper_ms"),
            "uncertainty_tier": decision.get("uncertainty_tier"),
            "gpu_index": decision.get("gpu_index"),
            "status": status_map.get(decision.get("status"), "SUBMITTED"),
            "reason": decision.get("reason", ""),
            "timestamp": decision["timestamp"],
            "metrics": None,
            "error": decision.get("reason") if decision.get("status") in ("ERROR", "REJECTED") else None,
            "record_to_csv": False,
        }
        with JOBS_LOCK:
            WORKLOADS.insert(0, entry)
            del WORKLOADS[100:]

    return decision


base.recommend_gpu = smart_recommend_gpu


def _read_json_body(handler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0 or length > 8_000_000:
        raise ValueError("Invalid request size.")
    return json.loads(handler.rfile.read(length))


def upgraded_get(self):
    path = self.path.split("?", 1)[0]

    if path == "/api/health":
        self.send_json({
            "status": "ok",
            "mode": _normalize_policy(None),
            "model_loaded": bool(SCHEDULER_ENGINE.artifact),
            "supported_policies": list(SUPPORTED_POLICIES),
            "concurrency_policy": "one_active_job_per_physical_gpu",
        })
        return

    if path == "/api/model":
        self.send_json(SCHEDULER_ENGINE.model_summary())
        return

    if path == "/api/evaluation":
        self.send_json(read_evaluation_summary())
        return

    if path == "/api/dataset/summary":
        self.send_json(compute_dataset_summary())
        return

    if path == "/api/history/telemetry":
        qs = self.path.split("?", 1)[1] if "?" in self.path else ""
        w_override = {}
        if qs:
            from urllib.parse import parse_qs
            parsed_qs = parse_qs(qs)
            for k in ("w_24h", "w_7d", "w_30d"):
                if k in parsed_qs and parsed_qs[k]:
                    try:
                        w_override[k] = float(parsed_qs[k][0])
                    except ValueError:
                        pass
        hist = SCHEDULER_ENGINE.history_store.extract_cluster_history(
            weights=w_override or None
        )
        hist["weight_evaluation"] = SCHEDULER_ENGINE.history_store.evaluate_weight_strategies()
        self.send_json(hist)
        return

    if path == "/api/generator/status":
        self.send_json(CAMPAIGN_GENERATOR.status())
        return

    if path == "/api/generator/presets":
        self.send_json({"presets": get_campaign_presets()})
        return

    if path == "/api/overview/live":
        self.send_json(build_overview_live())
        return

    if path == "/api/k8s/status":
        self.send_json(inspect_kubernetes_environment())
        return

    if path == "/api/k8s/cluster":
        self.send_json(_get_cached_k8s_snapshot(max_age_s=1.0))
        return

    if path == "/api/k8s/scheduler/status":
        snap = _get_cached_k8s_snapshot(max_age_s=1.0)
        self.send_json({
            "connected": snap.get("connected"),
            "scheduler_name": snap.get("scheduler_name"),
            "scheduler": snap.get("scheduler"),
            "decisions": snap.get("decisions"),
        })
        return

    if path == "/api/k8s/workloads":
        snap = _get_cached_k8s_snapshot(max_age_s=1.0)
        self.send_json({
            "connected": snap.get("connected"),
            "status_state": snap.get("status_state"),
            "overview": snap.get("overview"),
            "workloads": snap.get("workloads"),
            "monitoring": snap.get("monitoring"),
        })
        return

    if path.startswith("/api/k8s/workloads/") and path.endswith("/logs"):
        parts = [p for p in path.split("/") if p]
        if len(parts) == 5:
            code, data = fetch_k8s_workload_logs(parts[3])
            self.send_json(data, code)
            return

    if path == "/api/analysis":
        self.send_json(compute_experiment_analysis())
        return

    if path == "/api/experiments":
        self.send_json(compute_experiments_summary())
        return

    if path == "/api/workload-types":
        self.send_json({
            "available": True,
            "types": list_workload_types(),
            "concurrency_policy": "one_active_job_per_physical_gpu",
            "safety_reserve_mb": 512,
            "supported_policies": list(SUPPORTED_POLICIES),
            "active_default_policy": _normalize_policy(None),
        })
        return

    if path == "/api/workload-executions":
        self.send_json(read_workload_executions())
        return

    if path == "/api/workloads":
        self.send_json(get_workloads())
        return

    if path.startswith("/api/workloads/"):
        parts = [p for p in path.split("/") if p]
        # /api/workloads/{job_id} or /api/workloads/{job_id}/logs
        if len(parts) == 3:
            job_id = parts[2]
            if not _DISPATCHER_STARTED:
                _poll_running_and_dispatch()
            with JOBS_LOCK:
                entry = next((w for w in WORKLOADS if w.get("id") == job_id or w.get("job_id") == job_id), None)
                if entry is None:
                    self.send_json({"error": "Workload not found"}, 404)
                    return
                data = {k: v for k, v in entry.items() if k not in ("full_config", "started_monotonic", "recorded_completion", "record_to_csv")}
                j = JOBS.get(entry.get("job_id") or job_id)
                data["output"] = _safe_read_tail(j.get("log")) if j else ""
            self.send_json(data)
            return
        if len(parts) == 4 and parts[3] == "logs":
            job_id = parts[2]
            if not _DISPATCHER_STARTED:
                _poll_running_and_dispatch()
            with JOBS_LOCK:
                entry = next((w for w in WORKLOADS if w.get("id") == job_id or w.get("job_id") == job_id), None)
                j = JOBS.get((entry or {}).get("job_id") or job_id)
                if entry is None and j is None:
                    self.send_json({"error": "Workload not found"}, 404)
                    return
                self.send_json({
                    "id": job_id,
                    "status": (entry or {}).get("status") or job_info(j)["status"],
                    "workload_type": (entry or {}).get("workload_type") or (j or {}).get("workload_type"),
                    "gpu_index": (entry or {}).get("gpu_index") if entry else (j or {}).get("gpu_index"),
                    "output": _safe_read_tail((j or {}).get("log")),
                })
            return

    if path == "/api/jobs":
        if not _DISPATCHER_STARTED:
            _poll_running_and_dispatch()
        self.send_json(get_jobs())
        return

    if path.startswith("/api/jobs/"):
        job_id = path.rsplit("/", 1)[-1]
        if not _DISPATCHER_STARTED:
            _poll_running_and_dispatch()
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                self.send_json({"error": "Job not found"}, 404)
                return
            data = job_info(job)
        self.send_json(data)
        return

    OLD_GET(self)


def _handle_k8s_workload_submit(payload: dict) -> tuple[int, dict]:
    """Validate workload, evaluate prediction/uncertainty preflight, and submit a
    batch/v1 GPU Job routed through the custom Kubernetes scheduler `cc-gpu-scheduler`."""
    workload_type = str(payload.get("workload_type", "")).strip().lower()
    custom_name = str(payload.get("name", "")).strip()
    config_raw = payload.get("config") or {}
    slo_raw = payload.get("latency_slo_ms", payload.get("slo_ms"))
    slo = float(slo_raw) if slo_raw not in (None, "") else None
    pol = _normalize_policy(payload.get("policy"))
    if slo is not None and slo <= 0:
        raise ValidationError("Latency SLO must be positive.")

    cls = get_workload_class(workload_type)
    avail = cls.availability()
    if not avail.get("available"):
        missing = ", ".join(avail.get("missing_dependencies") or ["unavailable"])
        return 422, {"error": f"{cls.display_name} is unavailable: {missing}.", "availability": avail}

    instance = cls()
    validated_cfg = instance.validate_config(config_raw)
    est = instance.estimate_requirements(validated_cfg)
    requested_vram = int(est["requested_vram_mb"])
    display_label = custom_name[:60] if custom_name else cls.display_name

    # Incorporate live Kubernetes active GPU workloads so preflight matches CCKubeScheduler occupancy
    extra_active_k8s: dict[int, list[dict]] = {}
    try:
        k8s_snap = _get_cached_k8s_snapshot(max_age_s=1.0)
        if k8s_snap.get("connected"):
            for kw in k8s_snap.get("workloads") or []:
                if str(kw.get("status") or "").upper() == "RUNNING" and kw.get("gpu_slot") is not None:
                    extra_active_k8s.setdefault(int(kw["gpu_slot"]), []).append({
                        "id": kw.get("pod_name"),
                        "workload": kw.get("workload"),
                        "workload_type": kw.get("workload_type") or "matrix",
                        "vram_mb": kw.get("requested_vram_mb") or 512,
                    })
    except Exception:
        pass

    # Hard physical node safety limit and admission alignment before Pod creation
    bypass_preflight = bool(payload.get("bypass_preflight", False))
    preflight = smart_recommend_gpu(
        display_label,
        requested_vram,
        slo,
        record_workload=False,
        workload_type=cls.workload_type,
        config=validated_cfg,
        policy=pol,
        extra_active_by_gpu=extra_active_k8s or None,
    )
    if requested_vram > 24576 and not bypass_preflight:
        return 422, {
            "error": f"Requested VRAM ({requested_vram} MiB) exceeds cluster physical GPU capacity (24576 MiB).",
            "admission_outcome": "REJECTED",
            "preflight_decision": preflight,
        }
    if not bypass_preflight and preflight.get("status") == "REJECTED":
        return 422, {
            "error": preflight.get("reason") or "Workload rejected by SLO-aware admission control.",
            "admission_outcome": "REJECTED",
            "preflight_decision": preflight,
        }
    if not bypass_preflight and preflight.get("status") == "ERROR":
        return 503, {
            "error": preflight.get("reason") or "GPU telemetry unavailable for admission preflight.",
            "admission_outcome": "REJECTED",
            "preflight_decision": preflight,
        }

    job_id = str(payload.get("job_id") or uuid.uuid4().hex[:8])
    manifest = build_k8s_gpu_job_manifest(
        job_id=job_id,
        workload_type=cls.workload_type,
        workload_name=display_label,
        config=validated_cfg,
        decision=preflight,
        slo_ms=slo,
        requested_vram_mb=requested_vram,
    )
    code, k8s_resp = submit_k8s_job(manifest)
    if code >= 400:
        return code, k8s_resp

    job_name = (k8s_resp.get("metadata") or {}).get("name") or manifest["metadata"]["name"]
    initial_status = "QUEUED" if preflight.get("status") == "QUEUED" else "SUBMITTED"
    return 202, {
        "execution_backend": "kubernetes",
        "scheduler_name": "cc-gpu-scheduler",
        "job_id": job_id,
        "job_name": job_name,
        "namespace": manifest["metadata"]["namespace"],
        "workload": display_label,
        "workload_type": cls.workload_type,
        "policy": pol,
        "slo_ms": slo,
        "requested_vram_mb": requested_vram,
        "status": initial_status,
        "preflight_decision": {
            "decision_id": preflight.get("decision_id"),
            "admission_decision": preflight.get("admission_decision"),
            "gpu_index": preflight.get("gpu_index"),
            "predicted_p95_ms": preflight.get("predicted_p95_ms"),
            "interval_lower_ms": preflight.get("interval_lower_ms"),
            "interval_upper_ms": preflight.get("interval_upper_ms"),
            "uncertainty_tier": preflight.get("uncertainty_tier"),
            "reason": preflight.get("reason"),
        },
        "manifest": manifest,
    }


def upgraded_post(self):
    path = self.path.split("?", 1)[0]

    if path == "/api/model/reload":
        loaded = SCHEDULER_ENGINE.reload()
        self.send_json({"reloaded": loaded, "model": SCHEDULER_ENGINE.model_summary()})
        return

    if path == "/api/history/weights":
        try:
            payload = _read_json_body(self)
            new_w = load_configured_weights({
                k: float(payload[k]) for k in ("w_24h", "w_7d", "w_30d") if k in payload
            })
            SCHEDULER_ENGINE.history_store.weights = new_w
            hist = SCHEDULER_ENGINE.history_store.extract_cluster_history()
            hist["weight_evaluation"] = SCHEDULER_ENGINE.history_store.evaluate_weight_strategies()
            self.send_json({"weights": new_w, "history": hist})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        return

    if path == "/api/generator/plan":
        try:
            payload = _read_json_body(self)
            preset_name = str(payload.get("preset", "")).strip()
            preset_cfg = get_campaign_presets().get(preset_name, {}) if preset_name else {}
            plan = generate_campaign_plan(
                total_jobs=int(payload.get("total_jobs", preset_cfg.get("total_jobs", 8))),
                arrival_rate_per_min=float(payload.get("arrival_rate_per_min", preset_cfg.get("arrival_rate_per_min", 24.0))),
                pattern=str(payload.get("pattern", preset_cfg.get("pattern", "bursty"))),
                workload_types=payload.get("workload_types") or preset_cfg.get("workload_types") or None,
                slo_mode=str(payload.get("slo_mode", preset_cfg.get("slo_mode", "mixed"))),
                seed=int(payload.get("seed", preset_cfg.get("seed", 42))),
            )
            self.send_json({"count": len(plan), "preset": preset_name or None, "plan": [p.to_dict() for p in plan]})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        return

    if path == "/api/generator/start":
        try:
            payload = _read_json_body(self)
            preset_name = str(payload.get("preset", "")).strip()
            preset_cfg = get_campaign_presets().get(preset_name, {}) if preset_name else {}
            res = CAMPAIGN_GENERATOR.start_async(
                total_jobs=int(payload.get("total_jobs", preset_cfg.get("total_jobs", 6))),
                arrival_rate_per_min=float(payload.get("arrival_rate_per_min", preset_cfg.get("arrival_rate_per_min", 24.0))),
                pattern=str(payload.get("pattern", preset_cfg.get("pattern", "bursty"))),
                workload_types=payload.get("workload_types") or preset_cfg.get("workload_types") or None,
                slo_mode=str(payload.get("slo_mode", preset_cfg.get("slo_mode", "mixed"))),
                seed=int(payload.get("seed", preset_cfg.get("seed", 42))),
                policy=_normalize_policy(payload.get("policy")),
                execution_backend=str(payload.get("execution_backend", "local")).strip().lower(),
                wait_for_completion=True,
            )
            code = 202 if res.get("started") else 409
            self.send_json(res, code)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        return

    if path == "/api/generator/stop":
        self.send_json({"stopped": True, "state": CAMPAIGN_GENERATOR.stop()})
        return

    if path == "/api/predict":
        try:
            payload = _read_json_body(self)
            workload_type = str(payload.get("workload_type", "matrix")).strip().lower()
            custom_name = str(payload.get("name", "")).strip()
            config_raw = payload.get("config") or {}
            slo_raw = payload.get("latency_slo_ms", payload.get("slo_ms"))
            slo = float(slo_raw) if slo_raw not in (None, "") else None
            if slo is not None and slo <= 0:
                raise ValidationError("Latency SLO must be positive.")
            pol = _normalize_policy(payload.get("policy"))
            allow_preview = bool(payload.get("allow_colocation_preview", False))

            cls = get_workload_class(workload_type)
            inst = cls()
            validated_cfg = inst.validate_config(config_raw)
            est = inst.estimate_requirements(validated_cfg)
            requested_vram = int(est["requested_vram_mb"])
            display_label = custom_name[:60] if custom_name else cls.display_name

            telemetry = base.get_gpus()
            with JOBS_LOCK:
                active_by_gpu = _active_jobs_by_gpu_locked()

            decision = SCHEDULER_ENGINE.schedule(
                workload_name=display_label,
                workload_type=cls.workload_type,
                requested_vram_mb=requested_vram,
                telemetry=telemetry,
                active_jobs_by_gpu=active_by_gpu,
                config=validated_cfg,
                slo_ms=slo,
                policy=pol,
                safety_reserve_mb=512,
                allow_colocation=allow_preview,
            )
            decision["preview_only"] = True
            decision["allow_colocation_preview"] = allow_preview
            self.send_json(decision)
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path == "/api/k8s/manifest":
        try:
            payload = _read_json_body(self)
            workload_type = str(payload.get("workload_type", "matrix")).strip().lower()
            custom_name = str(payload.get("name", "")).strip()
            config_raw = payload.get("config") or {}
            slo_raw = payload.get("latency_slo_ms", payload.get("slo_ms"))
            slo = float(slo_raw) if slo_raw not in (None, "") else None
            pol = _normalize_policy(payload.get("policy"))

            cls = get_workload_class(workload_type)
            inst = cls()
            validated_cfg = inst.validate_config(config_raw)
            est = inst.estimate_requirements(validated_cfg)
            requested_vram = int(est["requested_vram_mb"])
            display_label = custom_name[:60] if custom_name else cls.display_name

            telemetry = base.get_gpus()
            with JOBS_LOCK:
                active_by_gpu = _active_jobs_by_gpu_locked()
            decision = SCHEDULER_ENGINE.schedule(
                workload_name=display_label,
                workload_type=cls.workload_type,
                requested_vram_mb=requested_vram,
                telemetry=telemetry,
                active_jobs_by_gpu=active_by_gpu,
                config=validated_cfg,
                slo_ms=slo,
                policy=pol,
                safety_reserve_mb=512,
                allow_colocation=False,
            )
            job_id = str(payload.get("job_id") or uuid.uuid4().hex[:8])
            manifest = build_k8s_gpu_job_manifest(
                job_id=job_id,
                workload_type=cls.workload_type,
                workload_name=display_label,
                config=validated_cfg,
                decision=decision,
                slo_ms=slo,
                requested_vram_mb=requested_vram,
            )
            self.send_json({"decision": decision, "manifest": manifest})
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path == "/api/schedule":
        try:
            payload = _read_json_body(self)
            name = str(payload.get("name", "")).strip()
            vram = int(payload.get("vram_mb", 0))
            slo_raw = payload.get("slo_ms", payload.get("latency_slo_ms"))
            slo = float(slo_raw) if slo_raw not in (None, "") else None
            wtype = str(payload.get("workload_type", "matrix")).strip().lower() or "matrix"
            cfg = payload.get("config") or {}
            pol = _normalize_policy(payload.get("policy"))
            if not name or len(name) > 60:
                raise ValueError("Workload name must contain 1–60 characters.")
            if vram < 1 or vram > 24570:
                raise ValueError("VRAM must be between 1 and 24570 MiB.")
            if slo is not None and slo <= 0:
                raise ValueError("Latency SLO must be positive.")
            self.send_json(
                smart_recommend_gpu(
                    name, vram, slo, record_workload=True, workload_type=wtype, config=cfg, policy=pol
                )
            )
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path == "/api/k8s/workloads/submit":
        try:
            payload = _read_json_body(self)
            code, resp = _handle_k8s_workload_submit(payload)
            self.send_json(resp, code)
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path.startswith("/api/k8s/workloads/") and path.endswith("/delete"):
        parts = [p for p in path.split("/") if p]
        if len(parts) == 5:
            code, data = delete_k8s_workload(parts[3])
            self.send_json(data, code)
            return

    if path == "/api/workloads/submit":
        try:
            payload = _read_json_body(self)
            backend = str(payload.get("execution_backend", "local")).strip().lower()
            if backend == "kubernetes":
                code, resp = _handle_k8s_workload_submit(payload)
                self.send_json(resp, code)
                return
            workload_type = str(payload.get("workload_type", "")).strip().lower()
            custom_name = str(payload.get("name", "")).strip()
            config_raw = payload.get("config") or {}
            slo_raw = payload.get("latency_slo_ms", payload.get("slo_ms"))
            slo = float(slo_raw) if slo_raw not in (None, "") else None
            pol = _normalize_policy(payload.get("policy"))
            if slo is not None and slo <= 0:
                raise ValidationError("Latency SLO must be positive.")

            cls = get_workload_class(workload_type)
            avail = cls.availability()
            if not avail.get("available"):
                missing = ", ".join(avail.get("missing_dependencies") or ["unavailable"])
                self.send_json({
                    "error": f"{cls.display_name} is unavailable: {missing}.",
                    "availability": avail,
                }, 422)
                return

            instance = cls()
            validated_cfg = instance.validate_config(config_raw)
            est = instance.estimate_requirements(validated_cfg)
            requested_vram = int(est["requested_vram_mb"])
            display_label = custom_name[:60] if custom_name else cls.display_name

            # Avoid storing giant raw upload strings in summary config.
            summary_cfg = {
                k: (f"<uploaded:{len(str(v))}b>" if k == "image_data" and v else v)
                for k, v in validated_cfg.items()
            }

            decision = smart_recommend_gpu(
                display_label,
                requested_vram,
                slo,
                record_workload=False,
                workload_type=cls.workload_type,
                config=validated_cfg,
                policy=pol,
            )
            job_id = uuid.uuid4().hex[:10]
            now_iso = _now_iso()

            if decision.get("status") in ("ERROR", "REJECTED"):
                final_st = "FAILED" if decision.get("status") == "ERROR" else "REJECTED"
                entry = {
                    "id": job_id,
                    "decision_id": decision.get("decision_id"),
                    "job_id": None,
                    "backend": "local",
                    "workload": display_label,
                    "workload_type": cls.workload_type,
                    "display_name": cls.display_name,
                    "config": summary_cfg,
                    "vram_mb": requested_vram,
                    "slo_ms": slo,
                    "policy": pol,
                    "admission_decision": decision.get("admission_decision", "REJECT"),
                    "isolated_p95_ms": decision.get("isolated_p95_ms"),
                    "predicted_slowdown": decision.get("predicted_slowdown"),
                    "predicted_p95_ms": decision.get("predicted_p95_ms"),
                    "interval_lower_ms": decision.get("interval_lower_ms"),
                    "interval_upper_ms": decision.get("interval_upper_ms"),
                    "uncertainty_tier": decision.get("uncertainty_tier"),
                    "gpu_index": None,
                    "status": final_st,
                    "stage": final_st,
                    "stage_history": [
                        {"stage": "SUBMITTED", "at": now_iso, "detail": display_label},
                        {"stage": "CHARACTERIZED", "at": now_iso, "detail": f"vram={requested_vram} MiB"},
                        {"stage": "PREDICTED", "at": now_iso, "detail": f"pred={decision.get('predicted_p95_ms')} ms"},
                        {"stage": final_st, "at": now_iso, "detail": decision.get("reason", "Admission denied.")},
                    ],
                    "reason": decision.get("reason", "Admission denied."),
                    "timestamp": now_iso,
                    "finished_at": now_iso,
                    "execution_duration_s": 0.0,
                    "metrics": None,
                    "error": decision.get("reason", "Admission denied."),
                    "record_to_csv": True,
                }
                with JOBS_LOCK:
                    WORKLOADS.insert(0, entry)
                    del WORKLOADS[100:]
                _append_execution_csv(entry)
                code = 503 if final_st == "FAILED" else 200
                self.send_json({k: v for k, v in entry.items() if k != "record_to_csv"}, code)
                return

            if decision.get("status") == "QUEUED":
                entry = {
                    "id": job_id,
                    "decision_id": decision.get("decision_id"),
                    "job_id": None,
                    "backend": "local",
                    "workload": display_label,
                    "workload_type": cls.workload_type,
                    "display_name": cls.display_name,
                    "config": summary_cfg,
                    "full_config": validated_cfg,
                    "vram_mb": requested_vram,
                    "slo_ms": slo,
                    "policy": pol,
                    "admission_decision": decision.get("admission_decision", "QUEUE"),
                    "isolated_p95_ms": decision.get("isolated_p95_ms"),
                    "predicted_slowdown": decision.get("predicted_slowdown"),
                    "predicted_p95_ms": decision.get("predicted_p95_ms"),
                    "interval_lower_ms": decision.get("interval_lower_ms"),
                    "interval_upper_ms": decision.get("interval_upper_ms"),
                    "uncertainty_tier": decision.get("uncertainty_tier"),
                    "gpu_index": None,
                    "status": "QUEUED",
                    "stage": "QUEUED",
                    "stage_history": [
                        {"stage": "SUBMITTED", "at": now_iso, "detail": display_label},
                        {"stage": "CHARACTERIZED", "at": now_iso, "detail": f"vram={requested_vram} MiB"},
                        {"stage": "PREDICTED", "at": now_iso, "detail": f"pred={decision.get('predicted_p95_ms')} ms"},
                        {"stage": "QUEUED", "at": now_iso, "detail": decision.get("reason")},
                    ],
                    "reason": decision.get("reason"),
                    "timestamp": now_iso,
                    "execution_duration_s": None,
                    "metrics": None,
                    "error": None,
                    "record_to_csv": True,
                }
                with JOBS_LOCK:
                    WORKLOADS.insert(0, entry)
                    del WORKLOADS[100:]
                resp = {k: v for k, v in entry.items() if k not in ("full_config", "record_to_csv")}
                self.send_json(resp, 202)
                return

            gpu_idx = decision["gpu_index"]
            entry = {
                "id": job_id,
                "decision_id": decision.get("decision_id"),
                "job_id": job_id,
                "backend": "local",
                "workload": display_label,
                "workload_type": cls.workload_type,
                "display_name": cls.display_name,
                "config": summary_cfg,
                "full_config": validated_cfg,
                "vram_mb": requested_vram,
                "slo_ms": slo,
                "policy": pol,
                "admission_decision": decision.get("admission_decision", "ADMIT"),
                "isolated_p95_ms": decision.get("isolated_p95_ms"),
                "predicted_slowdown": decision.get("predicted_slowdown"),
                "predicted_p95_ms": decision.get("predicted_p95_ms"),
                "interval_lower_ms": decision.get("interval_lower_ms"),
                "interval_upper_ms": decision.get("interval_upper_ms"),
                "uncertainty_tier": decision.get("uncertainty_tier"),
                "gpu_index": gpu_idx,
                "status": "RUNNING",
                "stage": "RUNNING",
                "stage_history": [
                    {"stage": "SUBMITTED", "at": now_iso, "detail": display_label},
                    {"stage": "CHARACTERIZED", "at": now_iso, "detail": f"vram={requested_vram} MiB"},
                    {"stage": "PREDICTED", "at": now_iso, "detail": f"pred={decision.get('predicted_p95_ms')} ms"},
                    {"stage": "ADMITTED", "at": now_iso, "detail": decision.get("admission_decision", "ADMIT")},
                    {"stage": "ALLOCATED", "at": now_iso, "detail": f"local-host GPU {gpu_idx}"},
                    {"stage": "RUNNING", "at": now_iso, "detail": f"Executing on GPU {gpu_idx}"},
                ],
                "reason": decision.get("reason"),
                "timestamp": now_iso,
                "started_at": now_iso,
                "started_monotonic": time.monotonic(),
                "execution_duration_s": 0.0,
                "metrics": None,
                "error": None,
                "record_to_csv": True,
            }
            with JOBS_LOCK:
                if any(
                    j.get("process") is not None
                    and j["process"].poll() is None
                    and not j.get("cancelled")
                    and j["gpu_index"] == gpu_idx
                    for j in JOBS.values()
                ):
                    entry["status"] = "QUEUED"
                    entry["gpu_index"] = None
                    entry["job_id"] = None
                    entry["reason"] = f"GPU {gpu_idx} became occupied; queued for next free GPU."
                    _set_entry_stage(entry, "QUEUED", entry["reason"])
                else:
                    _spawn_modular_worker_locked(entry, gpu_idx)
                WORKLOADS.insert(0, entry)
                del WORKLOADS[100:]

            resp = {k: v for k, v in entry.items() if k not in ("full_config", "started_monotonic", "record_to_csv")}
            self.send_json(resp, 202)
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path.startswith("/api/workloads/") and path.endswith("/cancel"):
        parts = [p for p in path.split("/") if p]
        if len(parts) == 4:
            job_id = parts[2]
            with JOBS_LOCK:
                entry = next(
                    (w for w in WORKLOADS if w.get("id") == job_id or w.get("job_id") == job_id),
                    None,
                )
                if entry is None:
                    self.send_json({"error": "Workload not found."}, 404)
                    return
                if entry.get("status") in ("COMPLETED", "FAILED", "CANCELLED"):
                    self.send_json(
                        {"error": f"Cannot cancel workload in {entry['status']} state."},
                        409,
                    )
                    return
                entry["status"] = "CANCELLED"
                entry["finished_at"] = _now_iso()
                entry["error"] = "Cancelled by user."
                entry["recorded_completion"] = True
                _set_entry_stage(entry, "CANCELLED", "Cancelled by user.")
                _sync_history_decision_with_entry(entry)
                jid = entry.get("job_id")
                if jid and jid in JOBS:
                    job = JOBS[jid]
                    job["cancelled"] = True
                    proc = job.get("process")
                    if proc is not None and proc.poll() is None:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        except OSError:
                            try:
                                proc.terminate()
                            except OSError:
                                pass
                if entry.get("record_to_csv", True):
                    _append_execution_csv(entry)
                resp = {k: v for k, v in entry.items() if k not in ("full_config", "started_monotonic", "recorded_completion", "record_to_csv")}
            self.send_json(resp, 200)
            return

    if path == "/api/workloads/reevaluate":
        try:
            payload = _read_json_body(self)
            replace_id = str(payload.get("id", "")).strip() or None
            name = str(payload.get("name", "")).strip()
            vram = int(payload.get("vram_mb", 0))
            slo_raw = payload.get("slo_ms")
            slo = float(slo_raw) if slo_raw not in (None, "") else None
            if not name or len(name) > 60:
                raise ValueError("Workload name must contain 1-60 characters.")
            if vram < 1 or vram > 24570:
                raise ValueError("VRAM must be between 1 and 24570 MiB.")
            if slo is not None and slo <= 0:
                raise ValueError("Latency SLO must be positive.")

            decision = smart_recommend_gpu(name, vram, slo)
            if replace_id:
                with JOBS_LOCK:
                    WORKLOADS[:] = [
                        w
                        for w in WORKLOADS
                        if not (
                            w.get("id") == replace_id
                            and w.get("decision_id") != decision.get("decision_id")
                        )
                    ]
            self.send_json(decision)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)
        return

    if path != "/api/launch":
        OLD_POST(self)
        return

    try:
        payload = _read_json_body(self)
        name = str(payload.get("name", "")).strip()
        vram = int(payload.get("vram_mb", 0))
        gpu_index = int(payload.get("gpu_index", -1))
        decision_id = str(payload.get("decision_id", "")).strip() or None

        if not name or len(name) > 60:
            raise ValueError("Invalid workload name.")
        if not 1 <= vram <= 16000:
            raise ValueError("Test VRAM must be 1-16000 MiB.")
        if gpu_index < 0:
            raise ValueError("Invalid GPU index.")
        if not WORKER.is_file():
            raise ValueError("gpu_worker.py was not found.")

        with JOBS_LOCK:
            if any(
                j.get("process") is not None
                and j["process"].poll() is None
                and not j.get("cancelled")
                and j["gpu_index"] == gpu_index
                for j in JOBS.values()
            ):
                self.send_json({
                    "error": "A CUDA test is already running on this GPU. Try the other GPU."
                }, 409)
                return

        telemetry = base.get_gpus()
        if not telemetry.get("available"):
            self.send_json({"error": "GPU telemetry unavailable."}, 503)
            return

        selected = next(
            (g for g in telemetry["gpus"] if g["index"] == gpu_index),
            None,
        )

        if selected is None:
            self.send_json({"error": "Selected GPU is unavailable."}, 409)
            return

        free = selected.get("memory_free_mb")
        if free is None or free < vram + 512:
            self.send_json({
                "error": "Insufficient free VRAM. Re-evaluate placement."
            }, 409)
            return

        job_id = uuid.uuid4().hex[:10]
        log_path = str(
            Path(tempfile.gettempdir()) / f"gpu-scheduler-{job_id}.log"
        )

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env["PYTHONUNBUFFERED"] = "1"

        with open(log_path, "w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(WORKER),
                    "--name",
                    name,
                    "--memory-mb",
                    str(vram),
                    "--seconds",
                    "45",
                ],
                cwd=str(WORKER.parent),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        now_iso = _now_iso()
        job = {
            "id": job_id,
            "workload": name,
            "workload_type": "matrix",
            "gpu_index": gpu_index,
            "vram_mb": vram,
            "timestamp": now_iso,
            "process": process,
            "log": log_path,
            "cancelled": False,
        }

        with JOBS_LOCK:
            JOBS[job_id] = job
            matched = None
            if decision_id:
                matched = next(
                    (
                        w
                        for w in WORKLOADS
                        if w.get("decision_id") == decision_id and not w.get("job_id")
                    ),
                    None,
                )
            if matched is None:
                matched = next(
                    (
                        w
                        for w in WORKLOADS
                        if w.get("workload") == name
                        and not w.get("job_id")
                        and w.get("status") in ("SUBMITTED", "QUEUED")
                    ),
                    None,
                )
            if matched is not None:
                matched["id"] = job_id
                matched["job_id"] = job_id
                matched["gpu_index"] = gpu_index
                matched["vram_mb"] = vram
                matched["status"] = "RUNNING"
                matched["timestamp"] = now_iso
                matched["started_monotonic"] = time.monotonic()
            else:
                WORKLOADS.insert(
                    0,
                    {
                        "id": job_id,
                        "decision_id": decision_id,
                        "job_id": job_id,
                        "workload": name,
                        "workload_type": "matrix",
                        "config": {"vram_mb": vram, "seconds": 45},
                        "vram_mb": vram,
                        "slo_ms": None,
                        "gpu_index": gpu_index,
                        "status": "RUNNING",
                        "reason": f"Launched directly on physical GPU {gpu_index}.",
                        "timestamp": now_iso,
                        "started_monotonic": time.monotonic(),
                        "record_to_csv": False,
                    },
                )
                del WORKLOADS[100:]

        self.send_json({
            "id": job_id,
            "status": "RUNNING",
            "gpu_index": gpu_index,
            "pid": process.pid,
            "seconds": 45,
            "message": f"CUDA test launched on physical GPU {gpu_index}.",
        }, 202)

    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        self.send_json({"error": str(exc)}, 400)
    except Exception as exc:
        self.send_json({"error": str(exc)}, 500)


def upgraded_delete(self):
    path = self.path.split("?", 1)[0]
    if path.startswith("/api/k8s/workloads/"):
        parts = [p for p in path.split("/") if p]
        if len(parts) == 4:
            code, data = delete_k8s_workload(parts[3])
            self.send_json(data, code)
            return
    self.send_json({"error": "Not found"}, 404)


base.Handler.do_GET = upgraded_get
base.Handler.do_POST = upgraded_post
base.Handler.do_DELETE = upgraded_delete


def build_dashboard_html() -> str:
    html_path = ROOT_DIR / "dashboard.html"
    css_path = ROOT_DIR / "ui_overrides.css"
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    if html_path.exists():
        template = html_path.read_text(encoding="utf-8")
        return template.replace("{{CSS}}", css, 1)
    return base.HTML


base.HTML = build_dashboard_html()


if __name__ == "__main__":
    start_dispatcher()
    print("\nGPU Multi-Workload Scheduler Console.")
    print("Dashboard: http://localhost:8765")
    print("Press Ctrl+C to stop.\n")

    server = base.ThreadingHTTPServer(
        (base.HOST, base.PORT), base.Handler
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GPU Scheduler...")
        _DISPATCHER_STOP.set()
        server.server_close()

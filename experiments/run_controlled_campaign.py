from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.collect_cc_dataset import PROFILES, _spawn_worker, query_gpus  # noqa: E402
from scheduler.admission import evaluate_admission_and_placement  # noqa: E402
from scheduler.engine import DEFAULT_MODEL_PATH, SchedulerIntelligenceEngine  # noqa: E402

CAMPAIGN_DIR = ROOT_DIR / "results" / "campaign_2026_12_13"
MAX_SAFE_TEMP_C = 88
SAFETY_RESERVE_MB = 512

# Tight SLOs chosen to test admission behavior under isolated vs concurrent/mixed conditions.
PROFILE_SLOS_MS: dict[str, float] = {
    "matrix_heavy": 1.65,
    "mem_heavy": 17.50,
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _std(vals: list[float]) -> float | None:
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _check_safety(gpus: dict[int, dict[str, Any]], tasks: list[dict[str, Any]]) -> None:
    if len(gpus) < 2:
        raise RuntimeError("Safety abort: fewer than 2 physical GPUs visible.")
    for gidx, g in gpus.items():
        temp = g.get("temperature_c")
        if temp is not None and int(temp) >= MAX_SAFE_TEMP_C:
            raise RuntimeError(f"Safety abort: GPU {gidx} temperature {temp}C >= {MAX_SAFE_TEMP_C}C.")
    vram_needed_by_gpu: dict[int, int] = {}
    for t in tasks:
        gid = int(t["gpu_id"])
        req = int(PROFILES[t["profile_id"]]["config"]["requested_vram_mb"])
        vram_needed_by_gpu[gid] = vram_needed_by_gpu.get(gid, 0) + req
    for gid, req_total in vram_needed_by_gpu.items():
        free = gpus[gid].get("memory_free_mb")
        if free is None or int(free) < req_total + SAFETY_RESERVE_MB:
            raise RuntimeError(
                f"Safety abort: GPU {gid} free VRAM {free} MiB < {req_total} + {SAFETY_RESERVE_MB} MiB."
            )


def _sample_idle_window(
    scenario_id: str,
    rep: int,
    is_warmup: bool,
    seconds: float,
    telemetry_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    samples_by_gpu: dict[int, list[dict[str, Any]]] = {}
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        snap = query_gpus()
        ts = _now_iso()
        for gidx, g in snap.items():
            row = {
                "timestamp": ts,
                "scenario_id": scenario_id,
                "repetition": rep,
                "is_warmup": is_warmup,
                "gpu_index": gidx,
                "utilization_pct": g["utilization"],
                "mem_utilization_pct": g["memory_utilization"],
                "memory_used_mb": g["memory_used_mb"],
                "memory_free_mb": g["memory_free_mb"],
                "power_w": g["power_w"],
                "temperature_c": g["temperature_c"],
            }
            telemetry_rows.append(row)
            samples_by_gpu.setdefault(gidx, []).append(row)
        time.sleep(0.5)

    summary_rows: list[dict[str, Any]] = []
    for gidx, grp in sorted(samples_by_gpu.items()):
        utils = [float(x["utilization_pct"]) for x in grp if x["utilization_pct"] is not None]
        mutils = [float(x["mem_utilization_pct"]) for x in grp if x["mem_utilization_pct"] is not None]
        vrams = [float(x["memory_used_mb"]) for x in grp if x["memory_used_mb"] is not None]
        pows = [float(x["power_w"]) for x in grp if x["power_w"] is not None]
        temps = [float(x["temperature_c"]) for x in grp if x["temperature_c"] is not None]
        summary_rows.append({
            "timestamp": _now_iso(),
            "scenario_id": scenario_id,
            "repetition": rep,
            "is_warmup": is_warmup,
            "gpu_id": gidx,
            "samples": len(grp),
            "mean_gpu_util_pct": round(_mean(utils), 2) if utils else None,
            "mean_mem_util_pct": round(_mean(mutils), 2) if mutils else None,
            "mean_vram_used_mb": round(_mean(vrams), 2) if vrams else None,
            "mean_power_w": round(_mean(pows), 2) if pows else None,
            "max_temp_c": max(temps) if temps else None,
        })
    return summary_rows


def _execute_workload_scenario(
    scenario_id: str,
    rep: int,
    is_warmup: bool,
    tasks: list[dict[str, Any]],
    engine: SchedulerIntelligenceEngine,
    telemetry_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pre_snap = query_gpus()
    _check_safety(pre_snap, tasks)

    # Pre-launch prediction, conformal intervals, and SLO policy evaluation per task
    pre_decisions: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        gid = int(t["gpu_id"])
        prof_id = t["profile_id"]
        prof = PROFILES[prof_id]
        wt = prof["workload_type"]
        cfg = dict(prof["config"])
        req_vram = int(cfg["requested_vram_mb"])
        slo_ms = PROFILE_SLOS_MS[prof_id]

        corunners = [
            {
                "workload_type": PROFILES[o["profile_id"]]["workload_type"],
                "vram_mb": int(PROFILES[o["profile_id"]]["config"]["requested_vram_mb"]),
            }
            for j, o in enumerate(tasks)
            if j != idx and int(o["gpu_id"]) == gid
        ]
        cand = engine.predict_candidate(
            workload_type=wt,
            workload_name=f"{scenario_id}_{prof_id}",
            requested_vram_mb=req_vram,
            gpu=pre_snap[gid],
            corunners=corunners,
            config=cfg,
            slo_ms=slo_ms,
            cluster_active_count=len(tasks) - 1,
        )
        cand["vram_feasible"] = True
        cand["concurrency_feasible"] = True

        adm_unc = evaluate_admission_and_placement(
            prof_id, req_vram, slo_ms, [cand], policy="uncertainty_aware", allow_colocation=True
        )
        adm_pred = evaluate_admission_and_placement(
            prof_id, req_vram, slo_ms, [cand], policy="prediction_only", allow_colocation=True
        )
        adm_base = evaluate_admission_and_placement(
            prof_id, req_vram, slo_ms, [cand], policy="baseline_heuristic", allow_colocation=True
        )
        pre_decisions.append({
            "cand": cand,
            "slo_ms": slo_ms,
            "unc_adm": adm_unc["admission_decision"],
            "pred_adm": adm_pred["admission_decision"],
            "base_adm": adm_base["admission_decision"],
        })

    launched: list[dict[str, Any]] = []
    stop_event = threading.Event()
    samples_by_gpu: dict[int, list[dict[str, Any]]] = {}

    def poll_loop():
        while not stop_event.is_set():
            try:
                snap = query_gpus()
                ts = _now_iso()
                for gidx, g in snap.items():
                    row = {
                        "timestamp": ts,
                        "scenario_id": scenario_id,
                        "repetition": rep,
                        "is_warmup": is_warmup,
                        "gpu_index": gidx,
                        "utilization_pct": g["utilization"],
                        "mem_utilization_pct": g["memory_utilization"],
                        "memory_used_mb": g["memory_used_mb"],
                        "memory_free_mb": g["memory_free_mb"],
                        "power_w": g["power_w"],
                        "temperature_c": g["temperature_c"],
                    }
                    telemetry_rows.append(row)
                    samples_by_gpu.setdefault(gidx, []).append(row)
            except Exception:
                pass
            stop_event.wait(0.5)

    poller = threading.Thread(target=poll_loop, daemon=True)
    poller.start()

    try:
        for idx, t in enumerate(tasks):
            tag = f"{'w' if is_warmup else 'm'}{rep}_{idx}_{scenario_id}"
            meta = _spawn_worker(tag, t["profile_id"], int(t["gpu_id"]))
            meta["task_idx"] = idx
            launched.append(meta)

        for item in launched:
            rc = item["process"].wait(timeout=60)
            item["return_code"] = rc
    except Exception:
        for item in launched:
            p = item["process"]
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        raise
    finally:
        stop_event.set()
        poller.join(timeout=3)

    run_rows: list[dict[str, Any]] = []
    for item in launched:
        idx = item["task_idx"]
        dec_info = pre_decisions[idx]
        cand = dec_info["cand"]
        slo_ms = dec_info["slo_ms"]

        res_file = item["res_path"]
        if not res_file.is_file():
            tail = item["log_path"].read_text(errors="replace")[-800:] if item["log_path"].is_file() else ""
            raise RuntimeError(f"Worker {item['job_id']} missing result file:\n{tail}")
        parsed = json.loads(res_file.read_text(encoding="utf-8"))
        if parsed.get("status") != "COMPLETED":
            raise RuntimeError(f"Worker {item['job_id']} failed: {parsed.get('error')}")
        m = parsed["metrics"]

        gid = item["gpu_id"]
        gsamples = samples_by_gpu.get(gid, [])
        utils = [float(s["utilization_pct"]) for s in gsamples if s["utilization_pct"] is not None]
        mutils = [float(s["mem_utilization_pct"]) for s in gsamples if s["mem_utilization_pct"] is not None]
        vrams = [float(s["memory_used_mb"]) for s in gsamples if s["memory_used_mb"] is not None]
        pows = [float(s["power_w"]) for s in gsamples if s["power_w"] is not None]
        temps = [float(s["temperature_c"]) for s in gsamples if s["temperature_c"] is not None]

        obs_p95 = float(m["latency_p95_ms"])
        pred_p95 = float(cand["predicted_p95_ms"])
        lo_ms = float(cand["interval_lower_ms"])
        hi_ms = float(cand["interval_upper_ms"])
        err_ms = pred_p95 - obs_p95
        abs_err_ms = abs(err_ms)

        run_rows.append({
            "timestamp": _now_iso(),
            "scenario_id": scenario_id,
            "repetition": rep,
            "is_warmup": is_warmup,
            "job_id": item["job_id"],
            "profile_id": item["profile_id"],
            "workload_type": item["workload_type"],
            "gpu_id": gid,
            "gpu_name": parsed.get("gpu_name", pre_snap[gid].get("name", "")),
            "concurrent_gpu_jobs": cand["active_jobs"] + 1,
            "cluster_active_jobs": len(tasks),
            "requested_vram_mb": item["requested_vram_mb"],
            "peak_allocated_vram_mb": m["peak_allocated_vram_mb"],
            "config_json": json.dumps(item["config"], separators=(",", ":")),
            "execution_duration_s": m["execution_duration_s"],
            "latency_p50_ms": m["latency_p50_ms"],
            "latency_p95_ms": obs_p95,
            "latency_p99_ms": m.get("latency_p99_ms"),
            "mean_latency_ms": m["mean_latency_ms"],
            "throughput": m["throughput"],
            "throughput_unit": m["throughput_unit"],
            "during_mean_gpu_util_pct": round(_mean(utils), 2) if utils else None,
            "during_mean_mem_util_pct": round(_mean(mutils), 2) if mutils else None,
            "during_max_vram_used_mb": max(vrams) if vrams else None,
            "during_mean_power_w": round(_mean(pows), 2) if pows else None,
            "during_max_temp_c": max(temps) if temps else None,
            "isolated_baseline_p95_ms": cand["isolated_p95_ms"],
            "predicted_slowdown": cand["predicted_slowdown"],
            "predicted_p95_ms": round(pred_p95, 4),
            "interval_lower_ms": round(lo_ms, 4),
            "interval_upper_ms": round(hi_ms, 4),
            "uncertainty_tier": cand["uncertainty_tier"],
            "prediction_error_ms": round(err_ms, 4),
            "abs_error_ms": round(abs_err_ms, 4),
            "abs_pct_error": round(abs_err_ms / max(1e-6, obs_p95) * 100.0, 2),
            "covered_by_90_ci": (lo_ms <= obs_p95 <= hi_ms),
            "slo_ms": slo_ms,
            "actual_slo_violated": (obs_p95 > slo_ms),
            "uncertainty_aware_admission": dec_info["unc_adm"],
            "prediction_only_admission": dec_info["pred_adm"],
            "baseline_heuristic_admission": dec_info["base_adm"],
        })

        for fp in (item["cfg_path"], item["res_path"], item["log_path"]):
            try:
                if fp.exists():
                    fp.unlink()
            except OSError:
                pass

    return run_rows


def build_campaign_summary(
    idle_rows: list[dict[str, Any]],
    measured_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    # Summarize idle baseline
    idle_by_gpu: dict[int, list[dict[str, Any]]] = {}
    for r in idle_rows:
        if not r["is_warmup"]:
            idle_by_gpu.setdefault(int(r["gpu_id"]), []).append(r)

    idle_summary = {}
    for gid, grp in sorted(idle_by_gpu.items()):
        idle_summary[f"gpu_{gid}"] = {
            "repetitions": len(grp),
            "mean_gpu_util_pct": round(_mean([float(x["mean_gpu_util_pct"]) for x in grp if x["mean_gpu_util_pct"] is not None]), 2),
            "mean_mem_util_pct": round(_mean([float(x["mean_mem_util_pct"]) for x in grp if x["mean_mem_util_pct"] is not None]), 2),
            "mean_vram_used_mb": round(_mean([float(x["mean_vram_used_mb"]) for x in grp if x["mean_vram_used_mb"] is not None]), 1),
            "mean_power_w": round(_mean([float(x["mean_power_w"]) for x in grp if x["mean_power_w"] is not None]), 2),
        }

    by_scen_prof: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in measured_runs:
        key = (r["scenario_id"], r["profile_id"], int(r["gpu_id"]))
        by_scen_prof.setdefault(key, []).append(r)

    scenario_stats: list[dict[str, Any]] = []
    for (sc, prof, gid), grp in sorted(by_scen_prof.items()):
        p50s = [float(x["latency_p50_ms"]) for x in grp]
        p95s = [float(x["latency_p95_ms"]) for x in grp]
        p99s = [float(x["latency_p99_ms"]) for x in grp if x["latency_p99_ms"] is not None]
        thrs = [float(x["throughput"]) for x in grp]
        utils = [float(x["during_mean_gpu_util_pct"]) for x in grp if x["during_mean_gpu_util_pct"] is not None]
        vrams = [float(x["peak_allocated_vram_mb"]) for x in grp]
        preds = [float(x["predicted_p95_ms"]) for x in grp]
        abs_errs = [float(x["abs_error_ms"]) for x in grp]
        covs = [1 if x["covered_by_90_ci"] else 0 for x in grp]
        slo_viols = [1 if x["actual_slo_violated"] else 0 for x in grp]
        widths = [float(x["interval_upper_ms"]) - float(x["interval_lower_ms"]) for x in grp]

        scenario_stats.append({
            "scenario_id": sc,
            "profile_id": prof,
            "workload_type": grp[0]["workload_type"],
            "gpu_id": gid,
            "n_repetitions": len(grp),
            "mean_p50_ms": round(_mean(p50s) or 0.0, 4),
            "mean_p95_ms": round(_mean(p95s) or 0.0, 4),
            "std_p95_ms": round(_std(p95s) or 0.0, 4),
            "mean_p99_ms": round(_mean(p99s) or 0.0, 4),
            "mean_throughput": round(_mean(thrs) or 0.0, 2),
            "throughput_unit": grp[0]["throughput_unit"],
            "mean_gpu_util_pct": round(_mean(utils) or 0.0, 2),
            "mean_peak_vram_mb": round(_mean(vrams) or 0.0, 2),
            "mean_predicted_p95_ms": round(_mean(preds) or 0.0, 4),
            "mae_p95_ms": round(_mean(abs_errs) or 0.0, 4),
            "mean_ci_width_ms": round(_mean(widths) or 0.0, 4),
            "empirical_90_ci_coverage": round(sum(covs) / len(covs), 4),
            "slo_ms": grp[0]["slo_ms"],
            "actual_slo_violation_rate": round(sum(slo_viols) / len(slo_viols), 4),
            "uncertainty_aware_admit_rate": round(sum(1 for x in grp if x["uncertainty_aware_admission"] in ("ADMIT", "RECONSIDER_OTHER_GPU")) / len(grp), 4),
            "prediction_only_admit_rate": round(sum(1 for x in grp if x["prediction_only_admission"] in ("ADMIT", "RECONSIDER_OTHER_GPU")) / len(grp), 4),
            "baseline_admit_rate": round(sum(1 for x in grp if x["baseline_heuristic_admission"] in ("ADMIT", "RECONSIDER_OTHER_GPU")) / len(grp), 4),
        })

    all_abs = [float(r["abs_error_ms"]) for r in measured_runs]
    all_sq = [float(r["prediction_error_ms"]) ** 2 for r in measured_runs]
    all_cov = [1 if r["covered_by_90_ci"] else 0 for r in measured_runs]
    return {
        "idle_baseline": idle_summary,
        "scenario_workload_stats": scenario_stats,
        "overall": {
            "total_measured_workload_runs": len(measured_runs),
            "overall_p95_mae_ms": round(_mean(all_abs) or 0.0, 4),
            "overall_p95_rmse_ms": round(math.sqrt(_mean(all_sq) or 0.0), 4),
            "overall_90_ci_empirical_coverage": round(sum(all_cov) / max(1, len(all_cov)), 4),
        },
    }


def write_campaign_report(summary: dict[str, Any], meta: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Controlled GPU Interference Experiment Campaign Report",
        "",
        f"- **Generated:** {meta['created_at']}",
        f"- **Measured Repetitions per Scenario:** {meta['repetitions']} (plus {meta['warmup_repetitions']} excluded warm-up repetition)",
        f"- **Random Seed:** {meta['seed']}",
        f"- **Hardware:** GPU 0 & GPU 1 — {meta['environment']['gpus']['0']['name']} (Driver CUDA {meta['environment']['torch_cuda_version']}, PyTorch {meta['environment']['torch_version']})",
        "",
        "## 1. Idle Baseline (`1_idle_baseline`)",
        "",
        "| GPU | Repetitions | Mean GPU Util (%) | Mean Mem Ctrl Util (%) | Mean VRAM Used (MiB) | Mean Power (W) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in sorted(summary["idle_baseline"].items()):
        lines.append(
            f"| {k} | {v['repetitions']} | {v['mean_gpu_util_pct']} | {v['mean_mem_util_pct']} | {v['mean_vram_used_mb']} | {v['mean_power_w']} |"
        )

    lines.extend([
        "",
        "## 2. Active Scenarios — Measured Performance, Prediction Error & Uncertainty Coverage",
        "",
        "| Scenario | Workload (GPU) | n | p50 (ms) | p95 ± std (ms) | p99 (ms) | Throughput | Pred p95 (ms) | MAE (ms) | 90% CI Cov | SLO Viol % | Unc Admit % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in summary["scenario_workload_stats"]:
        lines.append(
            f"| `{s['scenario_id']}` | `{s['profile_id']}` (GPU {s['gpu_id']}) | {s['n_repetitions']} | "
            f"{s['mean_p50_ms']:.3f} | {s['mean_p95_ms']:.3f} ± {s['std_p95_ms']:.3f} | {s['mean_p99_ms']:.3f} | "
            f"{s['mean_throughput']:.1f} {s['throughput_unit']} | {s['mean_predicted_p95_ms']:.3f} | "
            f"{s['mae_p95_ms']:.3f} | {s['empirical_90_ci_coverage']*100:.0f}% | "
            f"{s['actual_slo_violation_rate']*100:.0f}% | {s['uncertainty_aware_admit_rate']*100:.0f}% |"
        )

    ov = summary["overall"]
    lines.extend([
        "",
        "## 3. Overall Campaign Findings",
        "",
        f"- **Total Measured Workload Runs:** {ov['total_measured_workload_runs']}",
        f"- **Overall `p95` Prediction MAE / RMSE:** `{ov['overall_p95_mae_ms']} ms` / `{ov['overall_p95_rmse_ms']} ms`",
        f"- **Overall Empirical 90% Conformal Coverage:** `{ov['overall_90_ci_empirical_coverage']*100:.1f}%`",
        "- **Limitations:** Five repetitions per scenario provide controlled descriptive evidence on two GPUs within one host; cross-GPU runs share host PCIe/CPU while same-GPU co-location contends directly for SMs, L2 cache, and VRAM bandwidth.",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute controlled 5-rep GPU interference campaign.")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    if args.repetitions < 5:
        raise SystemExit("Campaign requires at least 5 measured repetitions per scenario.")

    import torch
    engine = SchedulerIntelligenceEngine(DEFAULT_MODEL_PATH)
    if not engine.artifact:
        raise SystemExit("Trained interference model missing at models/interference_model.json.")

    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    gpus0 = query_gpus()
    _check_safety(gpus0, [])

    scenarios = [
        {
            "scenario_id": "1_idle_baseline",
            "kind": "idle",
            "tasks": [],
        },
        {
            "scenario_id": "2_isolated_matrix",
            "kind": "workload",
            "tasks": [{"profile_id": "matrix_heavy", "gpu_id": 1}],
        },
        {
            "scenario_id": "3_concurrent_matrix_both_gpus",
            "kind": "workload",
            "tasks": [
                {"profile_id": "matrix_heavy", "gpu_id": 0},
                {"profile_id": "matrix_heavy", "gpu_id": 1},
            ],
        },
        {
            "scenario_id": "4_mixed_memory_matrix_cross_gpu",
            "kind": "workload",
            "tasks": [
                {"profile_id": "mem_heavy", "gpu_id": 0},
                {"profile_id": "matrix_heavy", "gpu_id": 1},
            ],
        },
        {
            "scenario_id": "5_colocated_mixed_same_gpu",
            "kind": "workload",
            "tasks": [
                {"profile_id": "mem_heavy", "gpu_id": 1},
                {"profile_id": "matrix_heavy", "gpu_id": 1},
            ],
        },
    ]

    idle_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []

    print("=== Warm-up pass (excluded from measured statistics) ===")
    for sc in scenarios:
        if sc["kind"] == "idle":
            idle_rows.extend(_sample_idle_window(sc["scenario_id"], 0, True, 2.0, telemetry_rows))
        else:
            print(f"[Warmup] {sc['scenario_id']}")
            run_rows.extend(_execute_workload_scenario(sc["scenario_id"], 0, True, sc["tasks"], engine, telemetry_rows))
        time.sleep(0.5)

    rng = random.Random(args.seed)
    schedule_order = []
    for rep in range(1, args.repetitions + 1):
        items = [(rep, sc) for sc in scenarios]
        rng.shuffle(items)
        schedule_order.extend(items)

    print(f"\n=== Measured Campaign ({len(schedule_order)} scenario runs: {args.repetitions} reps x {len(scenarios)} scenarios) ===")
    for idx, (rep, sc) in enumerate(schedule_order, start=1):
        print(f"[{idx}/{len(schedule_order)}] {sc['scenario_id']} (rep {rep})")
        if sc["kind"] == "idle":
            idle_rows.extend(_sample_idle_window(sc["scenario_id"], rep, False, 4.0, telemetry_rows))
        else:
            run_rows.extend(_execute_workload_scenario(sc["scenario_id"], rep, False, sc["tasks"], engine, telemetry_rows))
        time.sleep(0.5)

    measured_runs = [r for r in run_rows if not r["is_warmup"]]
    summary = build_campaign_summary(idle_rows, measured_runs)

    env_meta = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpus": {str(k): v for k, v in gpus0.items()},
    }
    meta = {
        "created_at": _now_iso(),
        "seed": args.seed,
        "repetitions": args.repetitions,
        "warmup_repetitions": 1,
        "profiles": {k: PROFILES[k] for k in ("matrix_heavy", "mem_heavy")},
        "slos_ms": PROFILE_SLOS_MS,
        "environment": env_meta,
        "counts": {
            "total_workload_rows_incl_warmup": len(run_rows),
            "measured_workload_rows": len(measured_runs),
            "idle_rows": len(idle_rows),
            "telemetry_samples": len(telemetry_rows),
        },
    }

    (CAMPAIGN_DIR / "campaign_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (CAMPAIGN_DIR / "campaign_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if run_rows:
        with (CAMPAIGN_DIR / "campaign_runs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()))
            w.writeheader()
            w.writerows(run_rows)
    if idle_rows:
        with (CAMPAIGN_DIR / "campaign_idle_telemetry.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(idle_rows[0].keys()))
            w.writeheader()
            w.writerows(idle_rows)
    if telemetry_rows:
        with (CAMPAIGN_DIR / "campaign_telemetry.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
            w.writeheader()
            w.writerows(telemetry_rows)

    write_campaign_report(summary, meta, CAMPAIGN_DIR / "CAMPAIGN_REPORT.md")
    print("\nCampaign complete. Summary:")
    print(json.dumps(summary["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

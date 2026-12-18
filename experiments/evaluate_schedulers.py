from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.collect_cc_dataset import PROFILES, query_gpus  # noqa: E402
from experiments.collect_ai_workloads import AI_PROFILES  # noqa: E402
from scheduler.admission import SUPPORTED_POLICIES  # noqa: E402
from scheduler.characterization import feature_names  # noqa: E402
from scheduler.engine import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    SchedulerIntelligenceEngine,
    load_processed_dataset,
    train_and_save_model,
)
from scheduler.history import HistoricalTelemetryStore  # noqa: E402
from scheduler.predictor import (  # noqa: E402
    RandomForestRegressor,
    compute_regression_metrics,
    stratified_group_split,
)
from scheduler.uncertainty import SplitConformalCalibrator  # noqa: E402
from workloads.registry import get_workload_class  # noqa: E402

PROFILES.update(AI_PROFILES)
EVAL_DIR = ROOT_DIR / "results" / "eval"

ALL_FIVE_POLICIES = (
    "k8s_default_resource",
    "gpu_availability_resource",
    "baseline_heuristic",
    "prediction_only",
    "uncertainty_aware",
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _mean_or_none(vals: list[float], digits: int = 4) -> float | None:
    return round(sum(vals) / len(vals), digits) if vals else None


def evaluate_conformal_calibration_and_shift(
    rows: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate multi-alpha conformal calibration and coverage under workload-type shift."""
    f_names = feature_names()
    train_rows, cal_rows, test_rows = stratified_group_split(rows, seed=seed)

    def to_xy(sub: list[dict[str, Any]]):
        X = [[float(r.get(f"feat_{fn}", 0.0)) for fn in f_names] for r in sub]
        y = [float(r["p95_slowdown_ratio"]) for r in sub]
        regs = [str(r.get("regime", "unknown")) for r in sub]
        return X, y, regs

    X_tr, y_tr, _ = to_xy(train_rows)
    X_cal, y_cal, _ = to_xy(cal_rows)
    X_te, y_te, reg_te = to_xy(test_rows)

    rf = RandomForestRegressor(n_estimators=45, max_depth=6, min_samples_leaf=3, seed=seed).fit(
        X_tr, y_tr, f_names
    )
    cal_pred, cal_spread = rf.predict_with_spread(X_cal)
    te_pred, te_spread = rf.predict_with_spread(X_te)

    alpha_curve = []
    for alpha in (0.05, 0.10, 0.20):
        cal = SplitConformalCalibrator(alpha=alpha, min_scale=0.05).fit(
            y_cal, cal_pred, spread_cal=cal_spread
        )
        res = cal.evaluate_coverage(y_te, te_pred, te_spread, regimes=reg_te)
        alpha_curve.append({
            "alpha": alpha,
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": res["empirical_coverage"],
            "mean_width": res["mean_width"],
            "standard_conformal_coverage": res["standard_conformal_coverage"],
            "standard_conformal_mean_width": res["standard_conformal_mean_width"],
            "subgroups": res["subgroups"],
        })

    # Workload-type shift test: hold out one workload_type completely as OOD shift target
    shift_results = {}
    for held_out_type in sorted({r["workload_type"] for r in rows}):
        in_dist = [r for r in rows if r["workload_type"] != held_out_type]
        ood = [r for r in rows if r["workload_type"] == held_out_type]
        if len(in_dist) < 20 or len(ood) < 4:
            continue
        tr_s, cal_s, _ = stratified_group_split(in_dist, train_frac=0.70, cal_frac=0.30, seed=seed)
        if not tr_s or not cal_s:
            continue
        Xs_tr, ys_tr, _ = to_xy(tr_s)
        Xs_cal, ys_cal, _ = to_xy(cal_s)
        Xs_ood, ys_ood, reg_ood = to_xy(ood)
        rf_s = RandomForestRegressor(n_estimators=45, max_depth=6, min_samples_leaf=3, seed=seed).fit(
            Xs_tr, ys_tr, f_names
        )
        p_cal, sp_cal = rf_s.predict_with_spread(Xs_cal)
        p_ood, sp_ood = rf_s.predict_with_spread(Xs_ood)
        cal_s_obj = SplitConformalCalibrator(alpha=0.10, min_scale=0.05).fit(
            ys_cal, p_cal, spread_cal=sp_cal
        )
        cov_ood = cal_s_obj.evaluate_coverage(ys_ood, p_ood, sp_ood, regimes=reg_ood)
        reg_ood_metrics = compute_regression_metrics(ys_ood, p_ood)
        shift_results[held_out_type] = {
            "ood_count": len(ood),
            "mae": reg_ood_metrics["mae"],
            "rmse": reg_ood_metrics["rmse"],
            "empirical_coverage_at_90": cov_ood["empirical_coverage"],
            "mean_width": cov_ood["mean_width"],
        }

    return {
        "alpha_calibration_curve": alpha_curve,
        "workload_shift_eval": shift_results,
    }


def evaluate_five_policy_trace_replay(
    engine: SchedulerIntelligenceEngine,
    rows: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """
    Replay identical held-out workload arrival scenarios across ALL 5 policies:
      1. k8s_default_resource
      2. gpu_availability_resource
      3. baseline_heuristic
      4. prediction_only
      5. uncertainty_aware (proposed)
    Uses real measured observations from `cc_dataset.csv` for ground-truth outcomes.
    """
    _, _, test_rows = stratified_group_split(rows, seed=seed)
    if not test_rows:
        test_rows = rows[-24:]

    by_prof_regime: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["profile_id"], "colocated" if "colocated" in str(r["regime"]) else "isolated")
        by_prof_regime.setdefault(key, []).append(r)

    eval_cases: list[dict[str, Any]] = []
    for idx, r in enumerate(test_rows):
        prof = r["profile_id"]
        if prof not in PROFILES:
            continue
        iso_ms = float(r["isolated_p95_ms"])
        colo_samples = by_prof_regime.get((prof, "colocated"), [r])
        iso_samples = by_prof_regime.get((prof, "isolated"), [r])
        colo_sample = colo_samples[idx % len(colo_samples)]
        iso_sample = iso_samples[idx % len(iso_samples)]

        both_busy = (idx % 2 == 1)
        slo_mult = [1.25, 1.65, 2.25, 0.80][idx % 4]
        slo_ms = round(iso_ms * slo_mult, 3)
        eval_cases.append({
            "case_id": f"replay_{idx:02d}",
            "profile_id": prof,
            "workload_type": r["workload_type"],
            "requested_vram_mb": int(float(r["feat_requested_vram_gb"]) * 1024),
            "slo_ms": slo_ms,
            "slo_mult": slo_mult,
            "both_busy": both_busy,
            "gpu0_corunner": {
                "workload_type": colo_sample.get("workload_type", "matrix"),
                "vram_mb": int(float(colo_sample.get("feat_corunner_vram_gb", 1.0)) * 1024) or 1024,
            },
            "observed_colocated_row": colo_sample,
            "observed_isolated_row": iso_sample,
        })

    results_by_policy: dict[str, Any] = {}
    for policy in ALL_FIVE_POLICIES:
        admitted = 0
        queued = 0
        rejected = 0
        reconsidered = 0
        slo_violations = 0
        covered_hits = 0
        pred_abs_errs: list[float] = []
        p50s: list[float] = []
        p95s: list[float] = []
        p99s: list[float] = []
        thrs: list[float] = []
        thr_rets: list[float] = []
        gpu_utils: list[float] = []
        vram_utils_mb: list[float] = []
        queue_delays_s: list[float] = []
        overheads_ms: list[float] = []

        for case in eval_cases:
            g0_busy = True
            g1_busy = case["both_busy"]
            corun_0 = [case["gpu0_corunner"]]
            corun_1 = [case["gpu0_corunner"]] if g1_busy else []

            # Asymmetric VRAM/util snapshot so k8s_default_resource (max free VRAM) and
            # gpu_availability_resource (min util) diverge meaningfully when GPU 0 has
            # slightly more free VRAM or lower instantaneous utilization spike than GPU 1.
            telemetry = {
                "available": True,
                "gpus": [
                    {
                        "index": 0,
                        "name": "NVIDIA RTX 4500 Ada Generation",
                        "utilization": 88.0 if g0_busy else 4.0,
                        "memory_utilization": 45.0,
                        "memory_total_mb": 24570,
                        "memory_used_mb": 2500,
                        "memory_free_mb": 22070,
                        "power_w": 175.0,
                        "temperature_c": 66,
                    },
                    {
                        "index": 1,
                        "name": "NVIDIA RTX 4500 Ada Generation",
                        "utilization": 92.0 if g1_busy else 2.0,
                        "memory_utilization": 42.0 if g1_busy else 0.0,
                        "memory_total_mb": 24570,
                        "memory_used_mb": 4200 if g1_busy else 2800,
                        "memory_free_mb": 20370 if g1_busy else 21770,
                        "power_w": 180.0 if g1_busy else 8.0,
                        "temperature_c": 67 if g1_busy else 35,
                    },
                ],
            }
            active_by_gpu = {0: corun_0, 1: corun_1}

            t0 = time.perf_counter()
            dec = engine.schedule(
                workload_name=case["profile_id"],
                workload_type=case["workload_type"],
                requested_vram_mb=case["requested_vram_mb"],
                telemetry=telemetry,
                active_jobs_by_gpu=active_by_gpu,
                config=PROFILES[case["profile_id"]]["config"],
                slo_ms=case["slo_ms"],
                policy=policy,
                allow_colocation=True,
            )
            overheads_ms.append((time.perf_counter() - t0) * 1000.0)

            adm = dec["admission_decision"]
            if adm in ("ADMIT", "RECONSIDER_OTHER_GPU"):
                admitted += 1
                if adm == "RECONSIDER_OTHER_GPU":
                    reconsidered += 1
                chosen_gpu = dec["gpu_index"]
                is_coloc = (chosen_gpu == 0) or g1_busy
                real_row = case["observed_colocated_row"] if is_coloc else case["observed_isolated_row"]
                obs_p50 = float(real_row["observed_p50_ms"])
                obs_p95 = float(real_row["observed_p95_ms"])
                obs_p99 = float(real_row["observed_p99_ms"])
                obs_thr = float(real_row["observed_throughput"])
                obs_ret = float(real_row["throughput_retention"])
                obs_vram = float(real_row["peak_allocated_vram_mb"])

                p50s.append(obs_p50)
                p95s.append(obs_p95)
                p99s.append(obs_p99)
                thrs.append(obs_thr)
                thr_rets.append(obs_ret)
                vram_utils_mb.append(obs_vram)
                gpu_utils.append(88.0 if is_coloc else 62.0)
                queue_delays_s.append(0.0)

                if dec.get("predicted_p95_ms") is not None:
                    pred_abs_errs.append(abs(float(dec["predicted_p95_ms"]) - obs_p95))
                if dec.get("interval_lower_ms") is not None and dec.get("interval_upper_ms") is not None:
                    if float(dec["interval_lower_ms"]) <= obs_p95 <= float(dec["interval_upper_ms"]):
                        covered_hits += 1
                if obs_p95 > case["slo_ms"]:
                    slo_violations += 1
            elif adm == "QUEUE":
                queued += 1
                # Queued workload waits for an active slot to drain (bounded by remaining active job duration)
                queue_delays_s.append(float(case["observed_colocated_row"].get("execution_duration_s", 2.5)) * 0.5)
            elif adm == "REJECT":
                rejected += 1

        n_cases = len(eval_cases)
        results_by_policy[policy] = {
            "total_requests": n_cases,
            "admitted": admitted,
            "queued": queued,
            "rejected": rejected,
            "reconsidered_gpu": reconsidered,
            "admission_rate": round(admitted / max(1, n_cases), 4),
            "slo_violations": slo_violations,
            "slo_violation_rate": round(slo_violations / max(1, admitted), 4) if admitted else 0.0,
            "p50_latency_ms": _mean_or_none(p50s, 4),
            "p95_latency_ms": _mean_or_none(p95s, 4),
            "p99_latency_ms": _mean_or_none(p99s, 4),
            "mean_throughput": _mean_or_none(thrs, 2),
            "mean_throughput_retention": _mean_or_none(thr_rets, 4),
            "mean_gpu_util_pct": _mean_or_none(gpu_utils, 2),
            "mean_vram_mb": _mean_or_none(vram_utils_mb, 2),
            "mean_queue_delay_s": _mean_or_none(queue_delays_s, 3) if queue_delays_s else 0.0,
            "prediction_mae_ms": _mean_or_none(pred_abs_errs, 4),
            "ci90_coverage_rate": round(covered_hits / max(1, admitted), 4) if admitted else None,
            "scheduling_overhead_ms": _mean_or_none(overheads_ms, 4),
        }

    return {
        "num_cases": len(eval_cases),
        "policies": results_by_policy,
    }


def _run_real_workload_on_gpu(job_id: str, profile_id: str, gpu_id: int) -> dict[str, Any]:
    prof = PROFILES[profile_id]
    wt = prof["workload_type"]
    cfg = dict(prof["config"])
    cls = get_workload_class(wt)
    validated = cls().validate_config(cfg)

    tmp_dir = Path(tempfile.gettempdir())
    cfg_path = tmp_dir / f"eval-{job_id}-cfg.json"
    res_path = tmp_dir / f"eval-{job_id}-res.json"
    cfg_path.write_text(json.dumps(validated), encoding="utf-8")
    if res_path.exists():
        res_path.unlink()

    env = dict(**__import__("os").environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR)

    proc = subprocess.run(
        [
            sys.executable, "-u", "-m", "workloads.runner",
            "--job-id", job_id,
            "--workload-type", wt,
            "--config-file", str(cfg_path),
            "--result-file", str(res_path),
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode != 0 or not res_path.is_file():
        raise RuntimeError(f"Live validation worker failed ({job_id}):\n{proc.stdout[-800:]}")
    parsed = json.loads(res_path.read_text(encoding="utf-8"))
    for p in (cfg_path, res_path):
        try:
            p.unlink()
        except OSError:
            pass
    return parsed["metrics"]


def run_live_two_gpu_validation(
    engine: SchedulerIntelligenceEngine,
    trials: int = 1,
) -> dict[str, Any]:
    """
    Bounded live 2-GPU hardware validation comparing ALL 5 scheduling policies:
    k8s_default_resource, gpu_availability_resource, baseline_heuristic,
    prediction_only, uncertainty_aware.
    Includes classic compute/vision workloads AND Transformer NLP / LLM Inference.
    """
    import os
    gpus = query_gpus()
    if len(gpus) < 2:
        return {"available": False, "reason": "Fewer than 2 GPUs visible."}

    test_cases = [
        {"name": "matrix_tight_slo", "profile_id": "matrix_heavy", "slo_ms": 1.85, "sat": False},
        {"name": "nlp_tight_slo", "profile_id": "nlp_light", "slo_ms": 3.50, "sat": False},
        {"name": "matrix_infeasible_slo", "profile_id": "matrix_heavy", "slo_ms": 0.40, "sat": False},
        {"name": "sat_resnet_slo", "profile_id": "resnet_light", "slo_ms": 8.00, "sat": True},
        {"name": "sat_llm_slo", "profile_id": "llm_light", "slo_ms": 28.00, "sat": True},
    ]

    live_rows: list[dict[str, Any]] = []
    for trial in range(1, trials + 1):
        for policy in ALL_FIVE_POLICIES:
            for case in test_cases:
                prof = PROFILES[case["profile_id"]]
                wt = prof["workload_type"]
                cfg = prof["config"]

                tmp_dir = Path(tempfile.gettempdir())
                bg_procs = []
                bg_files = []

                def start_bg(tag: str, gpu_idx: int, wtype: str, wcfg: dict[str, Any]):
                    jid = f"live_{policy}_t{trial}_{case['name']}_{tag}"
                    cf = tmp_dir / f"{jid}-cfg.json"
                    rf = tmp_dir / f"{jid}-res.json"
                    cf.write_text(json.dumps(wcfg), encoding="utf-8")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
                    env["PYTHONPATH"] = str(ROOT_DIR)
                    p = subprocess.Popen(
                        [
                            sys.executable, "-u", "-m", "workloads.runner",
                            "--job-id", jid, "--workload-type", wtype,
                            "--config-file", str(cf), "--result-file", str(rf),
                        ],
                        cwd=str(ROOT_DIR), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    bg_procs.append(p)
                    bg_files.extend([cf, rf])

                start_bg("agg0", 0, "matrix", {"matrix_dim": 4096, "duration_seconds": 5, "iterations": 100000, "requested_vram_mb": 2048})
                active_by_gpu: dict[int, list[dict[str, Any]]] = {
                    0: [{"workload_type": "matrix", "vram_mb": 2048}],
                    1: [],
                }
                if case["sat"]:
                    start_bg("agg1", 1, "mnist_training", {"batch_size": 32, "epochs": 15, "learning_rate": 0.001, "requested_vram_mb": 1024})
                    active_by_gpu[1] = [{"workload_type": "mnist_training", "vram_mb": 1024}]

                try:
                    time.sleep(1.2)
                    snap = query_gpus()
                    telemetry = {"available": True, "gpus": [snap[0], snap[1]]}
                    t0 = time.perf_counter()
                    dec = engine.schedule(
                        workload_name=case["name"],
                        workload_type=wt,
                        requested_vram_mb=cfg["requested_vram_mb"],
                        telemetry=telemetry,
                        active_jobs_by_gpu=active_by_gpu,
                        config=cfg,
                        slo_ms=case["slo_ms"],
                        policy=policy,
                        allow_colocation=bool(case["sat"]),
                    )
                    overhead_ms = (time.perf_counter() - t0) * 1000.0

                    measured = None
                    slo_violated = None
                    in_ci90 = None
                    abs_err_ms = None
                    queue_delay_s = 0.0
                    gpu_util_during = snap[int(dec["gpu_index"])].get("utilization") if dec.get("gpu_index") is not None else None
                    if dec["admission_decision"] in ("ADMIT", "RECONSIDER_OTHER_GPU") and dec["gpu_index"] is not None:
                        sel_gpu_idx = int(dec["gpu_index"])
                        util_samples: list[float] = []
                        stop_poll = threading.Event()

                        def _sample_util() -> None:
                            while not stop_poll.is_set():
                                try:
                                    cur = query_gpus()
                                    u = cur.get(sel_gpu_idx, {}).get("utilization")
                                    if u is not None:
                                        util_samples.append(float(u))
                                except Exception:
                                    pass
                                stop_poll.wait(0.25)

                        poll_t = threading.Thread(target=_sample_util, daemon=True)
                        poll_t.start()
                        try:
                            measured = _run_real_workload_on_gpu(
                                f"live_{policy}_t{trial}_{case['name']}", case["profile_id"], sel_gpu_idx
                            )
                        finally:
                            stop_poll.set()
                            poll_t.join(timeout=1.5)
                        if util_samples:
                            gpu_util_during = round(sum(util_samples) / len(util_samples), 2)
                        slo_violated = float(measured["latency_p95_ms"]) > float(case["slo_ms"])
                        if dec.get("predicted_p95_ms") is not None:
                            abs_err_ms = round(abs(float(dec["predicted_p95_ms"]) - float(measured["latency_p95_ms"])), 4)
                        if dec.get("interval_lower_ms") is not None and dec.get("interval_upper_ms") is not None:
                            in_ci90 = float(dec["interval_lower_ms"]) <= float(measured["latency_p95_ms"]) <= float(dec["interval_upper_ms"])
                    elif dec["admission_decision"] == "QUEUE":
                        # Measure realistic queue drain wait (background aggressor completion)
                        q_start = time.monotonic()
                        for p in bg_procs:
                            p.wait(timeout=30)
                        queue_delay_s = round(time.monotonic() - q_start, 3)

                    live_rows.append({
                        "trial": trial,
                        "policy": policy,
                        "case": case["name"],
                        "saturated_cluster": case["sat"],
                        "profile_id": case["profile_id"],
                        "slo_ms": case["slo_ms"],
                        "admission_decision": dec["admission_decision"],
                        "selected_gpu": dec["gpu_index"],
                        "predicted_p95_ms": dec.get("predicted_p95_ms"),
                        "interval_lower_ms": dec.get("interval_lower_ms"),
                        "interval_upper_ms": dec.get("interval_upper_ms"),
                        "uncertainty_tier": dec.get("uncertainty_tier"),
                        "measured_p50_ms": measured["latency_p50_ms"] if measured else None,
                        "measured_p95_ms": measured["latency_p95_ms"] if measured else None,
                        "measured_p99_ms": measured.get("latency_p99_ms") if measured else None,
                        "measured_throughput": measured["throughput"] if measured else None,
                        "measured_vram_mb": measured["peak_allocated_vram_mb"] if measured else None,
                        "gpu_util_pct": gpu_util_during,
                        "abs_error_ms": abs_err_ms,
                        "in_ci90": in_ci90,
                        "queue_delay_s": queue_delay_s,
                        "slo_violated": slo_violated,
                        "decision_overhead_ms": round(overhead_ms, 3),
                    })
                finally:
                    for p in bg_procs:
                        if p.poll() is None:
                            p.wait(timeout=30)
                    for fp in bg_files:
                        try:
                            if fp.exists():
                                fp.unlink()
                        except OSError:
                            pass

    summary: dict[str, Any] = {}
    for policy in ALL_FIVE_POLICIES:
        sub = [r for r in live_rows if r["policy"] == policy]
        adm = [r for r in sub if r["measured_p95_ms"] is not None]
        viols = [r for r in adm if r["slo_violated"]]
        ci_rows = [r for r in adm if r["in_ci90"] is not None]
        errs = [float(r["abs_error_ms"]) for r in adm if r["abs_error_ms"] is not None]
        summary[policy] = {
            "requests": len(sub),
            "admitted": len(adm),
            "rejected": sum(1 for r in sub if r["admission_decision"] == "REJECT"),
            "queued": sum(1 for r in sub if r["admission_decision"] == "QUEUE"),
            "admission_rate": round(len(adm) / max(1, len(sub)), 4),
            "slo_violations": len(viols),
            "slo_violation_rate": round(len(viols) / max(1, len(adm)), 4) if adm else 0.0,
            "mean_measured_p50_ms": _mean_or_none([float(r["measured_p50_ms"]) for r in adm], 4),
            "mean_measured_p95_ms": _mean_or_none([float(r["measured_p95_ms"]) for r in adm], 4),
            "mean_measured_p99_ms": _mean_or_none([float(r["measured_p99_ms"]) for r in adm if r["measured_p99_ms"] is not None], 4),
            "mean_measured_throughput": _mean_or_none([float(r["measured_throughput"]) for r in adm if r["measured_throughput"] is not None], 2),
            "mean_vram_mb": _mean_or_none([float(r["measured_vram_mb"]) for r in adm if r["measured_vram_mb"] is not None], 2),
            "mean_gpu_util_pct": _mean_or_none([float(r["gpu_util_pct"]) for r in adm if r["gpu_util_pct"] is not None], 2),
            "mean_queue_delay_s": _mean_or_none([float(r["queue_delay_s"]) for r in sub], 3),
            "mean_prediction_mae_ms": _mean_or_none(errs, 4),
            "ci90_coverage_rate": round(sum(1 for r in ci_rows if r["in_ci90"]) / len(ci_rows), 4) if ci_rows else None,
            "mean_decision_overhead_ms": round(sum(r["decision_overhead_ms"] for r in sub) / max(1, len(sub)), 3),
        }

    return {
        "available": True,
        "trials": trials,
        "summary": summary,
        "rows": live_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train predictor, validate uncertainty, and evaluate 5 scheduling policies.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-live-gpu", action="store_true")
    parser.add_argument("--live-trials", type=int, default=1)
    args = parser.parse_args()

    rows = load_processed_dataset(DEFAULT_DATASET_PATH)
    if not rows:
        raise SystemExit(f"Processed dataset missing at {DEFAULT_DATASET_PATH}.")

    print("1. Training interference predictors (Heuristic, Ridge, RandomForest, GradientBoosted) & split conformal...")
    artifact = train_and_save_model(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH, alpha=0.10, seed=args.seed)
    engine = SchedulerIntelligenceEngine(DEFAULT_MODEL_PATH)

    print("2. Evaluating multi-alpha conformal calibration & workload-type shift...")
    calibration_report = evaluate_conformal_calibration_and_shift(rows, seed=args.seed)

    print("3. Evaluating 24h/7d/30d historical telemetry weighting strategies...")
    history_eval = HistoricalTelemetryStore(ROOT_DIR).evaluate_weight_strategies()

    print("4. Running identical-condition 5-policy trace replay...")
    offline_replay = evaluate_five_policy_trace_replay(engine, rows, seed=args.seed)

    live_validation = {"available": False, "reason": "Skipped by flag."}
    if not args.skip_live_gpu:
        print("5. Running live 2-GPU 5-policy hardware validation...")
        live_validation = run_live_two_gpu_validation(engine, trials=args.live_trials)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": _now_iso(),
        "seed": args.seed,
        "dataset_counts": artifact["counts"],
        "model_test_evaluation": artifact["test_evaluation"],
        "actual_vs_predicted_test": artifact.get("actual_vs_predicted_test", []),
        "conformal_calibration_eval": artifact["conformal_calibration_eval"],
        "conformal_test_eval": artifact["conformal_test_eval"],
        "calibration_and_shift": calibration_report,
        "historical_weight_evaluation": history_eval,
        "offline_policy_replay": offline_replay,
        "live_two_gpu_validation": live_validation,
        "limitations": artifact.get("limitations", []),
    }
    json_path = EVAL_DIR / "scheduler_evaluation.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if live_validation.get("available") and live_validation.get("rows"):
        csv_path = EVAL_DIR / "live_scheduler_trials.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(live_validation["rows"][0].keys()))
            writer.writeheader()
            writer.writerows(live_validation["rows"])

    print("\nEvaluation saved to:", json_path)
    print("Model Test Metrics:", json.dumps(artifact["test_evaluation"], indent=2))
    print("Conformal Test Coverage:", json.dumps(artifact["conformal_test_eval"], indent=2))
    print("5-Policy Trace Replay:", json.dumps(offline_replay, indent=2))
    if live_validation.get("available"):
        print("Live 2-GPU 5-Policy Summary:", json.dumps(live_validation["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

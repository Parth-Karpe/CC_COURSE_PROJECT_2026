from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from scheduler.admission import SUPPORTED_POLICIES, evaluate_admission_and_placement
from scheduler.characterization import (
    characterize_cluster_state,
    characterize_workload,
    extract_feature_vector,
    feature_names,
)
from scheduler.history import HistoricalTelemetryStore
from scheduler.predictor import (
    GradientBoostedRegressor,
    HeuristicSlowdownBaseline,
    RandomForestRegressor,
    RidgeRegressor,
    compute_latency_metrics,
    compute_regression_metrics,
    stratified_group_split,
)
from scheduler.uncertainty import SplitConformalCalibrator

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "processed" / "cc_dataset.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "interference_model.json"


def load_processed_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    if not dataset_path.is_file():
        return []
    with dataset_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _rows_to_xy(rows: list[dict[str, Any]], f_names: list[str]) -> tuple[list[list[float]], list[float], list[str]]:
    X: list[list[float]] = []
    y: list[float] = []
    regimes: list[str] = []
    for r in rows:
        vec = [float(r.get(f"feat_{fn}", 0.0)) for fn in f_names]
        X.append(vec)
        y.append(float(r["p95_slowdown_ratio"]))
        regimes.append(str(r.get("regime", "unknown")))
    return X, y, regimes


def train_and_save_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    alpha: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Heuristic, Ridge, RandomForest, and GradientBoosted predictors + Split Conformal calibrator."""
    rows = load_processed_dataset(dataset_path)
    if len(rows) < 12:
        raise ValueError(f"Insufficient dataset rows ({len(rows)}) to train and calibrate models.")

    f_names = feature_names()
    train_rows, cal_rows, test_rows = stratified_group_split(rows, seed=seed)
    X_tr, y_tr, _ = _rows_to_xy(train_rows, f_names)
    X_cal, y_cal, reg_cal = _rows_to_xy(cal_rows, f_names)
    X_te, y_te, reg_te = _rows_to_xy(test_rows, f_names)

    heuristic = HeuristicSlowdownBaseline().fit(X_tr, y_tr, f_names)
    ridge = RidgeRegressor(alpha=5.0).fit(X_tr, y_tr)
    rf = RandomForestRegressor(n_estimators=45, max_depth=6, min_samples_leaf=3, seed=seed).fit(
        X_tr, y_tr, f_names
    )
    gbt = GradientBoostedRegressor(n_estimators=45, learning_rate=0.08, max_depth=3, min_samples_leaf=3, seed=seed).fit(
        X_tr, y_tr, f_names
    )

    # Calibrate split conformal predictor strictly on held-out calibration split using RF + ensemble spread
    cal_pred, cal_spread = rf.predict_with_spread(X_cal)
    calibrator = SplitConformalCalibrator(alpha=alpha, min_scale=0.05).fit(
        y_cal, cal_pred, spread_cal=cal_spread
    )

    # Evaluate all models on held-out test split (never seen during train or calibration)
    te_heur = heuristic.predict(X_te, f_names)
    te_ridge = ridge.predict(X_te)
    te_rf, te_spread = rf.predict_with_spread(X_te)
    te_gbt = gbt.predict(X_te)

    actual_lat_ms = [float(r["observed_p95_ms"]) for r in test_rows]

    def latency_eval(preds: list[float]) -> dict[str, Any]:
        if not test_rows:
            return {"count": 0, "mae_ms": 0.0, "rmse_ms": 0.0, "mape_pct": 0.0, "r2": 0.0, "pairs": []}
        pred_lat_ms = [float(r["isolated_p95_ms"]) * p for r, p in zip(test_rows, preds)]
        return compute_latency_metrics(actual_lat_ms, pred_lat_ms)

    eval_summary = {
        model_key: {
            **compute_regression_metrics(y_te, preds),
            "latency_mae_ms": lat_m["mae_ms"],
            "latency_rmse_ms": lat_m["rmse_ms"],
            "latency_mape_pct": lat_m["mape_pct"],
            "latency_r2": lat_m["r2"],
            "params": model_obj.get_params(),
        }
        for model_key, preds, lat_m, model_obj in (
            ("heuristic_baseline", te_heur, latency_eval(te_heur), heuristic),
            ("ridge_regression", te_ridge, latency_eval(te_ridge), ridge),
            ("random_forest", te_rf, latency_eval(te_rf), rf),
            ("gradient_boosted_trees", te_gbt, latency_eval(te_gbt), gbt),
        )
    }

    actual_vs_pred_samples = []
    for r, sd_p, lat_p in zip(test_rows, te_rf, [float(x["isolated_p95_ms"]) * p for x, p in zip(test_rows, te_rf)]):
        actual_vs_pred_samples.append({
            "scenario_id": r.get("scenario_id"),
            "workload_type": r.get("workload_type"),
            "regime": r.get("regime"),
            "actual_p95_ms": round(float(r["observed_p95_ms"]), 4),
            "predicted_p95_ms": round(lat_p, 4),
            "actual_slowdown": round(float(r["p95_slowdown_ratio"]), 4),
            "predicted_slowdown": round(sd_p, 4),
        })

    cal_eval = calibrator.evaluate_coverage(y_cal, cal_pred, cal_spread, regimes=reg_cal)
    te_eval = calibrator.evaluate_coverage(y_te, te_rf, te_spread, regimes=reg_te)

    # Isolated baseline lookup from overall measured isolated runs (for runtime ms conversion)
    iso_lookup_acc: dict[str, list[float]] = {}
    for r in rows:
        if r.get("regime") == "isolated":
            wt = r["workload_type"]
            iso_lookup_acc.setdefault(wt, []).append(float(r["isolated_p95_ms"]))
            scale_key = f"{wt}:{float(r.get('feat_work_scale', 1.0)):.2f}"
            iso_lookup_acc.setdefault(scale_key, []).append(float(r["isolated_p95_ms"]))
    baseline_lookup = {k: round(sum(v) / len(v), 5) for k, v in iso_lookup_acc.items()}

    top_features = sorted(
        rf.feature_importances.items(), key=lambda kv: kv[1], reverse=True
    )[:12]

    model_limitations = [
        "Trained on dual NVIDIA RTX 4500 Ada Generation GPUs in a single workstation; hardware-specific slowdowns may differ on other GPU SKUs.",
        "Zero-shot generalization to unseen workload architectures outside the 6 trained families can reduce conformal coverage below nominal 90%.",
        "24h historical window reflects active session density; long-term 7d/30d drift is partially weighted when recent sessions are sparse.",
    ]

    artifact = {
        "version": 2,
        "seed": seed,
        "target": "p95_slowdown_ratio",
        "split_strategy": "stratified_group_by_scenario_id",
        "counts": {
            "total_rows": len(rows),
            "train_rows": len(train_rows),
            "calibration_rows": len(cal_rows),
            "test_rows": len(test_rows),
            "num_features": len(f_names),
        },
        "feature_names": f_names,
        "baseline_lookup_p95_ms": baseline_lookup,
        "heuristic_model": heuristic.to_dict(),
        "ridge_model": ridge.to_dict(),
        "rf_model": rf.to_dict(),
        "gbt_model": gbt.to_dict(),
        "conformal_calibrator": calibrator.to_dict(),
        "test_evaluation": eval_summary,
        "actual_vs_predicted_test": actual_vs_pred_samples[:30],
        "conformal_calibration_eval": cal_eval,
        "conformal_test_eval": te_eval,
        "top_feature_importances": [
            {"feature": k, "importance": v} for k, v in top_features
        ],
        "limitations": model_limitations,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


class SchedulerIntelligenceEngine:
    """Runtime facade loading trained predictor + conformal calibrator + causal historical telemetry."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        history_store: HistoricalTelemetryStore | None = None,
    ) -> None:
        self.model_path = model_path
        self.history_store = history_store or HistoricalTelemetryStore()
        self.artifact: dict[str, Any] | None = None
        self.rf: RandomForestRegressor | None = None
        self.calibrator: SplitConformalCalibrator | None = None
        self.baseline_lookup: dict[str, float] = {}
        self.artifact_features: list[str] = feature_names()
        self.reload()

    def reload(self) -> bool:
        if not self.model_path.is_file():
            self.artifact = None
            self.rf = None
            self.calibrator = None
            self.baseline_lookup = {}
            self.artifact_features = feature_names()
            return False
        data = json.loads(self.model_path.read_text(encoding="utf-8"))
        self.artifact = data
        self.rf = RandomForestRegressor.from_dict(data["rf_model"])
        self.calibrator = SplitConformalCalibrator.from_dict(data["conformal_calibrator"])
        self.baseline_lookup = dict(data.get("baseline_lookup_p95_ms") or {})
        self.artifact_features = list(data.get("feature_names") or feature_names())
        return True

    def model_summary(self) -> dict[str, Any]:
        if not self.artifact:
            return {
                "available": False,
                "message": "No trained interference model checkpoint found yet.",
                "supported_policies": list(SUPPORTED_POLICIES),
            }
        cal_raw = self.artifact.get("conformal_calibrator") or {}
        conformal_params = {
            "alpha": cal_raw.get("alpha"),
            "min_scale": cal_raw.get("min_scale"),
            "q_standard": cal_raw.get("q_standard"),
            "q_normalized": cal_raw.get("q_normalized"),
            "n_cal": cal_raw.get("n_cal"),
        }
        return {
            "available": True,
            "version": self.artifact.get("version"),
            "target": self.artifact.get("target"),
            "split_strategy": self.artifact.get("split_strategy"),
            "counts": self.artifact.get("counts"),
            "feature_names": self.artifact_features,
            "conformal_params": conformal_params,
            "baseline_lookup_count": len(self.baseline_lookup),
            "test_evaluation": self.artifact.get("test_evaluation"),
            "actual_vs_predicted_test": self.artifact.get("actual_vs_predicted_test"),
            "conformal_calibration_eval": self.artifact.get("conformal_calibration_eval"),
            "conformal_test_eval": self.artifact.get("conformal_test_eval"),
            "top_feature_importances": self.artifact.get("top_feature_importances"),
            "limitations": self.artifact.get("limitations"),
            "supported_policies": list(SUPPORTED_POLICIES),
        }

    def predict_candidate(
        self,
        workload_type: str,
        workload_name: str,
        requested_vram_mb: int,
        gpu: dict[str, Any],
        corunners: list[dict[str, Any]] | None = None,
        config: dict[str, Any] | None = None,
        slo_ms: float | None = None,
        cluster_active_count: int = 0,
        history_weights: dict[str, float] | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        cw = characterize_workload(
            workload_type=workload_type,
            workload_name=workload_name,
            requested_vram_mb=requested_vram_mb,
            config=config,
            slo_ms=slo_ms,
            baseline_lookup=self.baseline_lookup,
        )
        gpu_state = characterize_cluster_state(
            gpu, corunners=corunners, cluster_active_count=cluster_active_count
        )
        phys_gpu_idx = int(gpu.get("physical_gpu_index", gpu_state["gpu_index"]))
        hist_summary = self.history_store.extract_gpu_history(
            phys_gpu_idx,
            as_of=as_of,
            weights=history_weights,
        )
        w_hist = hist_summary.get("weighted") or {}
        hist_risk = round(
            max(
                0.0,
                min(
                    0.25,
                    0.08 * max(0.0, float(w_hist.get("hist_interference_slowdown", 1.0)) - 1.0)
                    + 0.06 * (1.0 - float(w_hist.get("hist_availability_score", 1.0)))
                    + 0.04 * float(w_hist.get("hist_coloc_freq", 0.0)),
                ),
            ),
            5,
        )

        iso_ms = float(cw.isolated_baseline_p95_ms or 1.0)

        if self.rf is not None and self.calibrator is not None:
            full_names = feature_names()
            full_vec = extract_feature_vector(cw, gpu_state, history_summary=hist_summary)
            feat_map = dict(zip(full_names, full_vec))
            vec = [float(feat_map.get(fn, 0.0)) for fn in self.artifact_features]

            means, spreads = self.rf.predict_with_spread([vec])
            iv = self.calibrator.predict_interval(
                means[0],
                spread=spreads[0],
                telemetry_available=bool(gpu_state["telemetry_available"]),
            )
            pred_slow = iv["point_pred"]
            lo_slow = iv["lower"]
            hi_slow = iv["upper"]
            tier = iv["uncertainty_tier"]
            source = "trained_random_forest_conformal"
        else:
            pred_slow = 1.0 if gpu_state["is_colocated"] == 0 else 1.8
            lo_slow = pred_slow
            hi_slow = pred_slow
            tier = "HIGH"
            source = "untrained_fallback"

        return {
            "gpu_index": gpu_state["gpu_index"],
            "gpu_name": gpu.get("name"),
            "vram_free_mb": gpu.get("memory_free_mb"),
            "gpu_utilization_pct": gpu.get("utilization"),
            "mem_utilization_pct": gpu.get("memory_utilization"),
            "active_jobs": gpu_state["gpu_active_jobs"],
            "isolated_p95_ms": round(iso_ms, 4),
            "baseline_source": cw.baseline_source,
            "predicted_slowdown": round(pred_slow, 4),
            "predicted_p95_ms": round(iso_ms * pred_slow, 4),
            "interval_lower_ms": round(iso_ms * lo_slow, 4),
            "interval_upper_ms": round(iso_ms * hi_slow, 4),
            "uncertainty_tier": tier,
            "prediction_source": source,
            "historical_risk_score": hist_risk,
            "historical_summary": {
                "history_status": hist_summary["history_status"],
                "missing_windows": hist_summary["missing_windows"],
                "effective_weights": hist_summary["effective_weights"],
                "weighted": w_hist,
            },
            "characterization": cw.to_dict(),
        }

    def schedule(
        self,
        workload_name: str,
        workload_type: str,
        requested_vram_mb: int,
        telemetry: dict[str, Any],
        active_jobs_by_gpu: dict[int, list[dict[str, Any]]],
        config: dict[str, Any] | None = None,
        slo_ms: float | None = None,
        policy: str = "uncertainty_aware",
        safety_reserve_mb: int = 512,
        allow_colocation: bool = False,
        history_weights: dict[str, float] | None = None,
        cluster_active_override: int | None = None,
    ) -> dict[str, Any]:
        if not telemetry.get("available"):
            return evaluate_admission_and_placement(
                workload_name=workload_name,
                requested_vram_mb=requested_vram_mb,
                slo_ms=slo_ms,
                candidates=[],
                policy=policy,
                safety_reserve_mb=safety_reserve_mb,
                allow_colocation=allow_colocation,
                telemetry_available=False,
                telemetry_error=telemetry.get("error"),
            )

        gpus = telemetry.get("gpus") or []
        cluster_active = (
            int(cluster_active_override)
            if cluster_active_override is not None
            else sum(len(v) for v in active_jobs_by_gpu.values())
        )
        candidates: list[dict[str, Any]] = []

        for g in gpus:
            gidx = int(g["index"])
            corunners = active_jobs_by_gpu.get(gidx, [])
            free = g.get("memory_free_mb")
            vram_ok = free is not None and int(free) >= int(requested_vram_mb) + safety_reserve_mb
            conc_ok = len(corunners) == 0

            cand = self.predict_candidate(
                workload_type=workload_type,
                workload_name=workload_name,
                requested_vram_mb=requested_vram_mb,
                gpu=g,
                corunners=corunners,
                config=config,
                slo_ms=slo_ms,
                cluster_active_count=cluster_active,
                history_weights=history_weights,
            )
            cand["vram_feasible"] = bool(vram_ok)
            cand["concurrency_feasible"] = bool(conc_ok)
            candidates.append(cand)

        dec = evaluate_admission_and_placement(
            workload_name=workload_name,
            requested_vram_mb=requested_vram_mb,
            slo_ms=slo_ms,
            candidates=candidates,
            policy=policy,
            safety_reserve_mb=safety_reserve_mb,
            allow_colocation=allow_colocation,
            telemetry_available=True,
        )
        dec["history_weights"] = dict(self.history_store.weights if not history_weights else history_weights)
        return dec

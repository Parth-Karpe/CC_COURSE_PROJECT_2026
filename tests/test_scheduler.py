from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scheduler.admission import evaluate_admission_and_placement
from scheduler.characterization import (
    characterize_cluster_state,
    characterize_workload,
    extract_feature_vector,
    feature_names,
)
from scheduler.history import HistoricalTelemetryStore
from scheduler.k8s import build_k8s_gpu_job_manifest, parse_kubeconfig_summary
from workloads.generator import generate_campaign_plan
from scheduler.predictor import (
    HeuristicSlowdownBaseline,
    RandomForestRegressor,
    RidgeRegressor,
    compute_regression_metrics,
    stratified_group_split,
)
from scheduler.uncertainty import SplitConformalCalibrator, finite_sample_quantile


class TestCharacterization(unittest.TestCase):
    def test_workload_and_cluster_features_alignment(self):
        cw = characterize_workload(
            workload_type="resnet18",
            workload_name="ResNet-Check",
            requested_vram_mb=1536,
            config={"batch_size": 32},
            slo_ms=12.0,
            baseline_lookup={"resnet18:2.00": 6.15},
        )
        self.assertEqual(cw.baseline_source, "measured_profile")
        self.assertAlmostEqual(cw.isolated_baseline_p95_ms, 6.15, places=3)

        gpu = {
            "index": 1,
            "utilization": 40.0,
            "memory_utilization": 25.0,
            "memory_total_mb": 24570,
            "memory_used_mb": 2048,
            "memory_free_mb": 22522,
            "power_w": 85.0,
            "temperature_c": 52,
        }
        state = characterize_cluster_state(
            gpu, corunners=[{"workload_type": "matrix", "vram_mb": 1024}], cluster_active_count=1
        )
        self.assertEqual(state["is_colocated"], 1)
        self.assertEqual(state["concurrent_count_after_admit"], 2)
        vec = extract_feature_vector(cw, state)
        self.assertEqual(len(vec), len(feature_names()))


class TestPredictionAndConformal(unittest.TestCase):
    def test_group_split_has_zero_scenario_leakage(self):
        rows = []
        for s in range(10):
            regime = "isolated" if s < 4 else "colocated_2way"
            for t in (1, 2):
                rows.append({"scenario_id": f"s_{s}", "regime": regime, "trial": t})
        tr, cal, te = stratified_group_split(rows, seed=42)
        tr_g = {r["scenario_id"] for r in tr}
        cal_g = {r["scenario_id"] for r in cal}
        te_g = {r["scenario_id"] for r in te}
        self.assertEqual(len(tr_g & cal_g), 0)
        self.assertEqual(len(tr_g & te_g), 0)
        self.assertEqual(len(cal_g & te_g), 0)
        self.assertEqual(len(tr) + len(cal) + len(te), len(rows))

    def test_predictors_learn_colocation_signal(self):
        f_names = feature_names()
        coloc_idx = f_names.index("is_colocated")
        X_tr, y_tr = [], []
        for i in range(60):
            row = [0.0] * len(f_names)
            is_c = 1.0 if i % 2 == 1 else 0.0
            row[coloc_idx] = is_c
            row[5] = 0.8 if is_c else 0.3
            X_tr.append(row)
            y_tr.append(2.0 if is_c else 1.0)

        heur = HeuristicSlowdownBaseline().fit(X_tr, y_tr, f_names)
        ridge = RidgeRegressor(alpha=1.0).fit(X_tr, y_tr)
        rf = RandomForestRegressor(n_estimators=15, max_depth=4, min_samples_leaf=2, seed=7).fit(
            X_tr, y_tr, f_names
        )

        self.assertLess(compute_regression_metrics(y_tr, heur.predict(X_tr, f_names))["mae"], 0.1)
        self.assertLess(compute_regression_metrics(y_tr, ridge.predict(X_tr))["mae"], 0.1)
        self.assertLess(compute_regression_metrics(y_tr, rf.predict(X_tr))["mae"], 0.05)

    def test_split_conformal_finite_sample_coverage(self):
        q = finite_sample_quantile([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], alpha=0.10)
        self.assertEqual(q, 1.0)

        y_cal = [1.0 + 0.05 * i for i in range(20)]
        p_cal = [1.0 + 0.05 * i + (0.1 if i % 2 == 0 else -0.1) for i in range(20)]
        sp_cal = [0.1 for _ in range(20)]
        cal = SplitConformalCalibrator(alpha=0.10).fit(y_cal, p_cal, spread_cal=sp_cal)
        iv = cal.predict_interval(1.5, spread=0.1, telemetry_available=True)
        self.assertLessEqual(iv["lower"], 1.5)
        self.assertGreaterEqual(iv["upper"], 1.5)
        self.assertIn(iv["uncertainty_tier"], ("LOW", "MODERATE", "HIGH"))

        iv_notel = cal.predict_interval(1.5, spread=0.1, telemetry_available=False)
        self.assertEqual(iv_notel["uncertainty_tier"], "HIGH")


class TestAdmissionAndPlacement(unittest.TestCase):
    def _mock_candidates(self):
        return [
            {
                "gpu_index": 0,
                "gpu_name": "RTX 4500 Ada",
                "vram_free_mb": 20000,
                "gpu_utilization_pct": 10.0,
                "active_jobs": 0,
                "vram_feasible": True,
                "concurrency_feasible": True,
                "isolated_p95_ms": 5.0,
                "predicted_slowdown": 1.4,
                "predicted_p95_ms": 7.0,
                "interval_lower_ms": 5.5,
                "interval_upper_ms": 11.5,
                "uncertainty_tier": "MODERATE",
            },
            {
                "gpu_index": 1,
                "gpu_name": "RTX 4500 Ada",
                "vram_free_mb": 22000,
                "gpu_utilization_pct": 15.0,
                "active_jobs": 0,
                "vram_feasible": True,
                "concurrency_feasible": True,
                "isolated_p95_ms": 5.0,
                "predicted_slowdown": 1.1,
                "predicted_p95_ms": 5.5,
                "interval_lower_ms": 5.0,
                "interval_upper_ms": 6.5,
                "uncertainty_tier": "LOW",
            },
        ]

    def test_uncertainty_aware_prefers_tighter_bound_and_rejects_infeasible_slo(self):
        cands = self._mock_candidates()
        # Baseline picks GPU 0 (10% < 15% util)
        dec_base = evaluate_admission_and_placement(
            "test-job", 2048, slo_ms=8.0, candidates=cands, policy="baseline_heuristic"
        )
        self.assertEqual(dec_base["gpu_index"], 0)

        # Uncertainty-aware reconsiders GPU 1 because GPU 0 upper bound (11.5) > SLO (8.0)
        dec_unc = evaluate_admission_and_placement(
            "test-job", 2048, slo_ms=8.0, candidates=cands, policy="uncertainty_aware"
        )
        self.assertEqual(dec_unc["gpu_index"], 1)
        self.assertEqual(dec_unc["admission_decision"], "RECONSIDER_OTHER_GPU")

        # Tight infeasible SLO=3.0 -> REJECT
        dec_rej = evaluate_admission_and_placement(
            "test-job", 2048, slo_ms=3.0, candidates=cands, policy="uncertainty_aware"
        )
        self.assertEqual(dec_rej["admission_decision"], "REJECT")
        self.assertEqual(dec_rej["status"], "REJECTED")

    def test_telemetry_unavailable_and_vram_reserve_enforced(self):
        dec_err = evaluate_admission_and_placement(
            "job", 1024, slo_ms=10.0, candidates=[], telemetry_available=False, telemetry_error="nvidia-smi down"
        )
        self.assertEqual(dec_err["status"], "ERROR")
        self.assertEqual(dec_err["admission_decision"], "REJECT")

        cands = self._mock_candidates()
        for c in cands:
            c["vram_feasible"] = False
        dec_q = evaluate_admission_and_placement("job", 24500, slo_ms=10.0, candidates=cands)
        self.assertEqual(dec_q["status"], "QUEUED")
        self.assertEqual(dec_q["admission_decision"], "QUEUE")


class TestKubernetesOfflineIntegration(unittest.TestCase):
    def test_kubeconfig_parser_and_job_manifest_generation(self):
        sample_kc = (
            "apiVersion: v1\n"
            "current-context: kind-test\n"
            "clusters:\n"
            "- cluster:\n"
            "    server: https://127.0.0.1:6443\n"
            "  name: kind-test\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config"
            p.write_text(sample_kc, encoding="utf-8")
            parsed = parse_kubeconfig_summary(p)
            self.assertTrue(parsed["found"])
            self.assertEqual(parsed["current_context"], "kind-test")
            self.assertEqual(parsed["clusters"][0]["server"], "https://127.0.0.1:6443")

        manifest = build_k8s_gpu_job_manifest(
            job_id="abc123",
            workload_type="resnet18",
            workload_name="ResNet-K8s",
            config={"batch_size": 16},
            decision={
                "policy": "uncertainty_aware",
                "admission_decision": "ADMIT",
                "gpu_index": 1,
                "predicted_p95_ms": 6.2,
                "interval_upper_ms": 7.1,
                "uncertainty_tier": "LOW",
            },
        )
        self.assertEqual(manifest["kind"], "Job")
        res = manifest["spec"]["template"]["spec"]["containers"][0]["resources"]
        self.assertEqual(res["requests"]["nvidia.com/gpu"], "1")
        ann = manifest["metadata"]["annotations"]
        self.assertEqual(ann["cc-scheduler.research/uncertainty-tier"], "LOW")


class TestHistoryAndGenerator(unittest.TestCase):
    def test_causal_history_cutoff_and_missing_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "raw").mkdir(parents=True)
            store = HistoricalTelemetryStore(root_dir=root)
            store.record_live_telemetry(
                [{"index": 0, "utilization": 75.0, "memory_utilization": 40.0, "memory_used_mb": 4096, "memory_free_mb": 20474, "memory_total_mb": 24570, "power_w": 150.0, "temperature_c": 64}],
                timestamp="2026-12-15T10:00:00+00:00",
            )
            # Query BEFORE sample timestamp -> must strictly exclude future sample
            before = store.extract_gpu_history(0, as_of="2026-12-15T09:59:59+00:00")
            self.assertEqual(before["history_status"], "fallback_default")
            self.assertEqual(before["missing_windows"], ["24h", "7d", "30d"])
            # Query AFTER sample timestamp -> 24h window populated
            after = store.extract_gpu_history(0, as_of="2026-12-15T11:00:00+00:00")
            self.assertEqual(after["history_status"], "full")
            self.assertAlmostEqual(after["weighted"]["hist_gpu_util_pct"], 75.0, places=2)

    def test_generator_campaign_determinism(self):
        p1 = generate_campaign_plan(total_jobs=6, arrival_rate_per_min=30.0, pattern="bursty", seed=123)
        p2 = generate_campaign_plan(total_jobs=6, arrival_rate_per_min=30.0, pattern="bursty", seed=123)
        self.assertEqual([x.to_dict() for x in p1], [x.to_dict() for x in p2])

    def test_history_category_distribution_vram_and_six_presets(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "raw").mkdir(parents=True)
            store = HistoricalTelemetryStore(root_dir=root)
            for idx, (wt, sd, viol, vram) in enumerate([
                ("matrix", 1.02, False, 1024),
                ("resnet18", 1.85, True, 2048),
                ("llm_inference", 1.35, False, 1536),
                ("matrix", 1.15, False, 512),
                ("memory", 2.10, True, 3072),
                ("transformer_nlp", 1.25, False, 1536),
            ]):
                store.record_completed_run(
                    gpu_index=0,
                    workload_type=wt,
                    is_colocated=(sd > 1.3),
                    slowdown_ratio=sd,
                    slo_violated=viol,
                    requested_vram_mb=vram,
                    timestamp=f"2026-12-16T10:0{idx}:00+00:00",
                )
            h = store.extract_gpu_history(0, as_of="2026-12-16T12:00:00+00:00")
            self.assertEqual(h["category_distribution"].get("matrix"), 2)
            self.assertGreater(h["weighted"]["hist_mean_requested_vram_mb"], 0.0)
            eval_res = store.evaluate_weight_strategies()
            self.assertEqual(eval_res["evaluated_runs"], 6)
            for preset in (
                "recent_only_100_0_0",
                "weekly_only_0_100_0",
                "monthly_only_0_0_100",
                "balanced_50_30_20",
                "recency_70_20_10",
                "uniform_34_33_33",
            ):
                self.assertIn(preset, eval_res["presets"])
                self.assertIn("slo_risk_detection_accuracy", eval_res["presets"][preset])

    def test_heuristic_fallback_index_and_engine_summary(self):
        from scheduler.engine import SchedulerIntelligenceEngine

        f_names = feature_names()
        coloc_idx = f_names.index("is_colocated")
        row_iso = [0.0] * len(f_names)
        row_iso[f_names.index("pre_temp_c")] = 55.0
        row_coloc = list(row_iso)
        row_coloc[coloc_idx] = 1.0
        heur = HeuristicSlowdownBaseline().fit([row_iso, row_coloc], [1.0, 2.2], f_names)
        preds = heur.predict([row_iso, row_coloc])
        self.assertAlmostEqual(preds[0], 1.0, places=3)
        self.assertAlmostEqual(preds[1], 2.2, places=3)

        eng = SchedulerIntelligenceEngine()
        summary = eng.model_summary()
        if summary.get("available"):
            self.assertIn("conformal_params", summary)
            self.assertIn("baseline_lookup_count", summary)


if __name__ == "__main__":
    unittest.main()

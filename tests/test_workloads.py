from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workloads import runner as workload_runner
from workloads.base import BaseWorkload, ValidationError
from workloads.distilbert import DistilBertWorkload
from workloads.generator import (
    ARRIVAL_PATTERNS,
    CAMPAIGN_PRESETS,
    WorkloadGenerator,
    available_generator_workload_types,
    generate_campaign_plan,
    get_campaign_presets,
    main as generator_main,
)
from workloads.llm_inference import LlmInferenceWorkload
from workloads.registry import WORKLOAD_REGISTRY, get_workload_class, list_workload_types

ALL_WORKLOAD_TYPES = {
    "matrix",
    "resnet18",
    "mnist_training",
    "transformer_nlp",
    "llm_inference",
    "distilbert",
    "memory",
}

RUNNABLE_BOUNDED_CONFIGS: dict[str, dict] = {
    "matrix": {
        "matrix_dim": 512,
        "iterations": 15,
        "duration_seconds": 2,
        "requested_vram_mb": 256,
    },
    "resnet18": {
        "batch_size": 4,
        "iterations": 6,
        "image_source": "sample",
        "requested_vram_mb": 512,
    },
    "mnist_training": {
        "batch_size": 256,
        "epochs": 1,
        "learning_rate": 0.001,
        "requested_vram_mb": 512,
    },
    "transformer_nlp": {
        "batch_size": 2,
        "sequence_length": 32,
        "hidden_dim": 256,
        "num_layers": 2,
        "iterations": 6,
        "requested_vram_mb": 512,
    },
    "llm_inference": {
        "batch_size": 1,
        "prompt_length": 16,
        "gen_tokens": 4,
        "hidden_dim": 256,
        "num_layers": 2,
        "iterations": 5,
        "requested_vram_mb": 512,
    },
    "memory": {
        "tensor_size_mb": 64,
        "num_tensors": 2,
        "iterations": 5,
        "requested_vram_mb": 512,
    },
}


class TestWorkloadRegistryAndValidation(unittest.TestCase):
    def test_registry_completeness_and_lookup(self):
        self.assertEqual(set(WORKLOAD_REGISTRY.keys()), ALL_WORKLOAD_TYPES)
        self.assertIs(get_workload_class("llm_inference"), LlmInferenceWorkload)
        self.assertIs(get_workload_class("  LLM_INFERENCE "), LlmInferenceWorkload)
        with self.assertRaises(ValidationError):
            get_workload_class("nonexistent_workload")

    def test_list_workload_types_schemas_and_vram_estimates(self):
        items = list_workload_types()
        self.assertEqual({item["workload_type"] for item in items}, ALL_WORKLOAD_TYPES)
        for item in items:
            with self.subTest(workload_type=item["workload_type"]):
                self.assertTrue(item["display_name"])
                self.assertTrue(item["category"])
                self.assertTrue(item["description"])
                self.assertGreater(item["safety_reserve_mb"], 0)
                self.assertGreater(item["default_requested_vram_mb"], 0)
                self.assertIn("available", item["availability"])
                self.assertIsInstance(item["parameters"], list)
                self.assertGreater(len(item["parameters"]), 0)
                for param in item["parameters"]:
                    self.assertIn("name", param)
                    self.assertIn("label", param)
                    self.assertIn("type", param)
                    self.assertIn("default", param)

    def test_validate_estimate_and_availability_for_all_seven_types(self):
        for wt, cls in WORKLOAD_REGISTRY.items():
            with self.subTest(workload_type=wt):
                avail = cls.availability()
                self.assertIsInstance(avail["available"], bool)
                self.assertIsInstance(avail["mode"], str)
                self.assertIsInstance(avail["warnings"], list)
                self.assertIsInstance(avail["missing_dependencies"], list)

                inst = cls()
                cfg = inst.validate_config({})
                self.assertIsInstance(cfg, dict)
                self.assertIn("requested_vram_mb", cfg)

                est = inst.estimate_requirements(cfg)
                self.assertGreater(est["requested_vram_mb"], 0)
                self.assertEqual(est["safety_reserve_mb"], cls.safety_reserve_mb)
                self.assertGreater(est["estimated_runtime_s"], 0)
                self.assertTrue(est["notes"])

                with self.assertRaises(ValidationError):
                    inst.validate_config({"requested_vram_mb": "not-an-int"})
                with self.assertRaises(ValidationError):
                    inst.validate_config({"requested_vram_mb": -10})

    def test_distilbert_clean_unavailability_when_dependencies_missing(self):
        real_find_spec = importlib.util.find_spec

        def fake_find_spec(name: str, package: str | None = None):
            if name == "transformers":
                return None
            return real_find_spec(name, package)

        with patch("workloads.distilbert.importlib.util.find_spec", side_effect=fake_find_spec), patch(
            "workloads.distilbert._find_local_distilbert_path", return_value=None
        ):
            avail = DistilBertWorkload.availability()
            self.assertFalse(avail["available"])
            self.assertEqual(avail["mode"], "missing_dependency")
            self.assertTrue(avail["missing_dependencies"])
            self.assertTrue(avail["setup_hint"])

            inst = DistilBertWorkload()
            cfg = inst.validate_config({})
            with self.assertRaises(RuntimeError) as ctx:
                inst.execute(None, cfg)
            self.assertIn("unavailable", str(ctx.exception).lower())

    def test_available_generator_types_excludes_unavailable(self):
        avail_types = available_generator_workload_types(list(ALL_WORKLOAD_TYPES))
        for wt in RUNNABLE_BOUNDED_CONFIGS:
            self.assertIn(wt, avail_types)
        if not DistilBertWorkload.availability().get("available"):
            self.assertNotIn("distilbert", avail_types)


class TestRealCudaWorkloadExecution(unittest.TestCase):
    def test_all_available_workloads_execute_real_cuda(self):
        device = BaseWorkload.require_cuda()
        for wt, raw_cfg in RUNNABLE_BOUNDED_CONFIGS.items():
            with self.subTest(workload_type=wt):
                cls = get_workload_class(wt)
                self.assertTrue(cls.availability()["available"], f"{wt} should be available")
                wl = cls()
                cfg = wl.validate_config(raw_cfg)
                raw = wl.execute(device, cfg)
                metrics = wl.collect_metrics(raw)

                for key in (
                    "latency_p50_ms",
                    "latency_p95_ms",
                    "latency_p99_ms",
                    "mean_latency_ms",
                    "throughput",
                    "peak_allocated_vram_mb",
                    "execution_duration_s",
                ):
                    val = metrics[key]
                    self.assertIsInstance(val, (int, float), f"{wt}.{key} not numeric")
                    self.assertTrue(math.isfinite(val), f"{wt}.{key} not finite: {val}")
                    self.assertGreater(val, 0.0, f"{wt}.{key} not positive: {val}")

                self.assertLessEqual(metrics["latency_p50_ms"], metrics["latency_p95_ms"])
                self.assertLessEqual(metrics["latency_p95_ms"], metrics["latency_p99_ms"])
                self.assertTrue(metrics["throughput_unit"])
                self.assertIsInstance(metrics["extra"], dict)

    def test_runner_cli_executes_llm_inference_real_cuda(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result_path = Path(tmpdir) / "llm-result.json"
            cfg_json = json.dumps(RUNNABLE_BOUNDED_CONFIGS["llm_inference"])
            argv = [
                "workloads.runner",
                "--job-id",
                "test-llm-001",
                "--workload-type",
                "llm_inference",
                "--config-json",
                cfg_json,
                "--result-file",
                str(result_path),
            ]
            buf = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                rc = workload_runner.main()

            self.assertEqual(rc, 0)
            self.assertTrue(result_path.is_file())
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "COMPLETED")
            self.assertEqual(payload["workload_type"], "llm_inference")
            metrics = payload["metrics"]
            for key in ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput", "peak_allocated_vram_mb"):
                self.assertTrue(math.isfinite(metrics[key]))
                self.assertGreater(metrics[key], 0.0)


class TestWorkloadGeneratorCampaigns(unittest.TestCase):
    def test_campaign_presets_and_cli_dry_run(self):
        presets = get_campaign_presets()
        self.assertIn("bursty_mixed_ai", presets)
        self.assertIn("periodic_balanced", presets)
        self.assertIn("random_poisson_stress", presets)

        # Mutating returned copy must not affect CAMPAIGN_PRESETS
        presets["bursty_mixed_ai"]["workload_types"].append("mutated")
        self.assertNotIn("mutated", CAMPAIGN_PRESETS["bursty_mixed_ai"]["workload_types"])

        buf = io.StringIO()
        with patch.object(
            sys,
            "argv",
            ["workloads.generator", "--preset", "periodic_balanced", "--count", "4", "--dry-run"],
        ), contextlib.redirect_stdout(buf):
            rc = generator_main()
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["dry_run"])
        self.assertEqual(parsed["preset"], "periodic_balanced")
        self.assertEqual(parsed["count"], 4)
        self.assertEqual(len(parsed["plan"]), 4)
        expected_cycle = presets["periodic_balanced"]["workload_types"][:4]
        self.assertEqual([item["workload_type"] for item in parsed["plan"]], expected_cycle)

    def test_deterministic_campaign_plan_all_patterns(self):
        for pat in ARRIVAL_PATTERNS:
            with self.subTest(pattern=pat):
                p1 = generate_campaign_plan(
                    total_jobs=6,
                    arrival_rate_per_min=30.0,
                    pattern=pat,
                    slo_mode="mixed",
                    seed=99,
                )
                p2 = generate_campaign_plan(
                    total_jobs=6,
                    arrival_rate_per_min=30.0,
                    pattern=pat,
                    slo_mode="mixed",
                    seed=99,
                )
                self.assertEqual([x.to_dict() for x in p1], [x.to_dict() for x in p2])
                self.assertEqual(len(p1), 6)
                offsets = [x.scheduled_offset_s for x in p1]
                self.assertEqual(offsets, sorted(offsets))

    def test_end_to_end_generator_submit_and_poll_in_process(self):
        for pat in ARRIVAL_PATTERNS:
            with self.subTest(pattern=pat):
                jobs: dict[str, dict] = {}
                counter = {"n": 0}

                def fake_submit(spec, policy: str, backend: str) -> dict:
                    counter["n"] += 1
                    jid = f"mock-{pat}-{counter['n']}"
                    # Reject infeasible SLOs (e.g., < 1.0 ms) to test admission tracking
                    if spec.slo_ms is not None and spec.slo_ms < 1.0:
                        jobs[jid] = {"id": jid, "status": "REJECTED", "gpu_index": None, "polls": 0}
                        return {
                            "id": jid,
                            "status": "REJECTED",
                            "admission_decision": "REJECTED_SLO",
                            "reason": "Predicted p95 exceeds SLO",
                        }
                    jobs[jid] = {
                        "id": jid,
                        "status": "QUEUED",
                        "gpu_index": counter["n"] % 2,
                        "polls": 0,
                        "slo_ms": spec.slo_ms,
                    }
                    return {
                        "id": jid,
                        "status": "QUEUED",
                        "admission_decision": "ADMITTED",
                        "gpu_index": counter["n"] % 2,
                        "predicted_p95_ms": 5.0,
                        "interval_upper_ms": 7.0,
                        "uncertainty_tier": "low",
                    }

                def fake_poll(job_id: str) -> dict:
                    rec = jobs[job_id]
                    rec["polls"] += 1
                    if rec["status"] == "QUEUED":
                        rec["status"] = "RUNNING"
                        return {"id": job_id, "status": "RUNNING", "gpu_index": rec["gpu_index"]}
                    rec["status"] = "COMPLETED"
                    return {
                        "id": job_id,
                        "status": "COMPLETED",
                        "gpu_index": rec["gpu_index"],
                        "metrics": {
                            "latency_p95_ms": 4.5,
                            "execution_duration_s": 0.02,
                        },
                    }

                gen = WorkloadGenerator(submit_fn=fake_submit, poll_fn=fake_poll)
                res = gen.run_campaign(
                    total_jobs=5,
                    arrival_rate_per_min=1200.0,
                    pattern=pat,
                    slo_mode="mixed",
                    seed=42,
                    poll_interval_s=0.005,
                    max_delay_cap_s=0.005,
                    completion_timeout_s=5.0,
                )
                self.assertFalse(res["running"])
                self.assertIsNone(res["error"])
                self.assertEqual(res["planned_total"], 5)
                self.assertEqual(res["submitted_count"], 5)
                summary = res["summary"]
                self.assertEqual(summary["total"], 5)
                self.assertEqual(summary["done"], 5)
                self.assertEqual(summary["completed"] + summary["rejected"], 5)
                self.assertEqual(summary["failed"], 0)
                self.assertGreater(summary["completed"], 0)


if __name__ == "__main__":
    unittest.main()

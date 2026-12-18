from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as base  # noqa: E402
import run  # noqa: E402


class TestRunApiIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = base.ThreadingHTTPServer(("127.0.0.1", 0), base.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _req(self, path: str, method: str = "GET", payload: dict | None = None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8")

    def test_get_endpoints_and_dashboard_html(self):
        st, html = self._req("/")
        self.assertEqual(st, 200)
        self.assertIn("<title>GPU Cluster Scheduler</title>", html)
        self.assertNotIn("{{CSS}}", html)

        for ep in (
            "/api/health",
            "/api/gpus",
            "/api/workload-types",
            "/api/workloads",
            "/api/workload-executions",
            "/api/experiments",
            "/api/analysis",
            "/api/model",
            "/api/evaluation",
            "/api/dataset/summary",
            "/api/k8s/status",
            "/api/history",
            "/api/history/telemetry",
            "/api/generator/status",
            "/api/generator/presets",
            "/api/overview/live",
            "/api/jobs",
        ):
            code, body = self._req(ep)
            self.assertEqual(code, 200, f"Endpoint {ep} failed with {code}")
            parsed = json.loads(body)
            self.assertIsNotNone(parsed)

    def test_predict_and_schedule_with_mocked_telemetry(self):
        mock_gpus = {
            "available": True,
            "gpus": [
                {
                    "index": 0,
                    "name": "Mock RTX 4500 Ada",
                    "utilization": 90.0,
                    "memory_utilization": 45.0,
                    "memory_total_mb": 24570,
                    "memory_used_mb": 4000,
                    "memory_free_mb": 20570,
                    "power_w": 180.0,
                    "temperature_c": 65,
                },
                {
                    "index": 1,
                    "name": "Mock RTX 4500 Ada",
                    "utilization": 2.0,
                    "memory_utilization": 0.0,
                    "memory_total_mb": 24570,
                    "memory_used_mb": 0,
                    "memory_free_mb": 24570,
                    "power_w": 8.0,
                    "temperature_c": 34,
                },
            ],
        }
        with patch.object(base, "get_gpus", return_value=mock_gpus):
            code, body = self._req(
                "/api/predict",
                method="POST",
                payload={
                    "workload_type": "matrix",
                    "name": "Test-Predict",
                    "config": {"matrix_dim": 4096, "requested_vram_mb": 2048},
                    "latency_slo_ms": 3.0,
                    "policy": "uncertainty_aware",
                },
            )
            self.assertEqual(code, 200)
            pred = json.loads(body)
            self.assertTrue(pred["preview_only"])
            self.assertEqual(pred["gpu_index"], 1)
            self.assertIn("predicted_p95_ms", pred)
            self.assertIn("interval_upper_ms", pred)
            self.assertIn("uncertainty_tier", pred)
            self.assertEqual(len(pred["candidates"]), 2)

            # Infeasible SLO triggers REJECT
            code_r, body_r = self._req(
                "/api/predict",
                method="POST",
                payload={
                    "workload_type": "matrix",
                    "name": "Test-Reject",
                    "config": {"matrix_dim": 4096, "requested_vram_mb": 2048},
                    "latency_slo_ms": 0.25,
                    "policy": "uncertainty_aware",
                },
            )
            self.assertEqual(code_r, 200)
            rej = json.loads(body_r)
            self.assertEqual(rej["admission_decision"], "REJECT")
            self.assertEqual(rej["status"], "REJECTED")

            # K8s manifest generation
            code_k, body_k = self._req(
                "/api/k8s/manifest",
                method="POST",
                payload={
                    "workload_type": "resnet18",
                    "name": "ResNet-K8s-Test",
                    "config": {"batch_size": 16, "requested_vram_mb": 1024},
                    "latency_slo_ms": 15.0,
                    "policy": "uncertainty_aware",
                },
            )
            self.assertEqual(code_k, 200)
            kd = json.loads(body_k)
            self.assertEqual(kd["manifest"]["kind"], "Job")

    def test_missing_telemetry_and_validation_errors(self):
        with patch.object(base, "get_gpus", return_value={"available": False, "error": "nvidia-smi missing"}):
            code, body = self._req(
                "/api/predict",
                method="POST",
                payload={"workload_type": "matrix", "name": "FailTest", "config": {}},
            )
            self.assertEqual(code, 200)
            res = json.loads(body)
            self.assertEqual(res["status"], "ERROR")
            self.assertEqual(res["admission_decision"], "REJECT")

        code_bad, _ = self._req(
            "/api/predict",
            method="POST",
            payload={"workload_type": "matrix", "name": "BadPolicy", "policy": "nonexistent"},
        )
        self.assertEqual(code_bad, 400)

    def test_generator_plan_and_history_weights_endpoints(self):
        code_p, body_p = self._req(
            "/api/generator/plan",
            method="POST",
            payload={"total_jobs": 4, "arrival_rate_per_min": 24, "pattern": "bursty", "seed": 7},
        )
        self.assertEqual(code_p, 200)
        plan = json.loads(body_p)
        self.assertEqual(plan["count"], 4)
        self.assertEqual(len(plan["plan"]), 4)

        code_w, body_w = self._req(
            "/api/history/weights",
            method="POST",
            payload={"w_24h": 0.5, "w_7d": 0.3, "w_30d": 0.2},
        )
        self.assertEqual(code_w, 200)
        hw = json.loads(body_w)
        self.assertAlmostEqual(hw["weights"]["w_24h"], 0.5, places=3)


if __name__ == "__main__":
    unittest.main()

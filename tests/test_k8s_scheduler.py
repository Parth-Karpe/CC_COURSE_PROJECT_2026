from __future__ import annotations

import json
import sys
import tempfile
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
from scheduler.k8s_scheduler import CCKubeScheduler  # noqa: E402


def _make_node(name: str, slot: int | None, ready: bool = True, role: str = "gpu-worker", gpu_alloc: int = 2) -> dict:
    labels = {"cc-gpu/node-role": role}
    if slot is not None:
        labels["cc-gpu/gpu-slot"] = str(slot)
    if role == "control-plane":
        labels["node-role.kubernetes.io/control-plane"] = ""
    return {
        "metadata": {"name": name, "labels": labels},
        "spec": {
            "unschedulable": False,
            "taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}] if role == "control-plane" else [],
        },
        "status": {
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "capacity": {"cpu": "16", "memory": "16Gi", "nvidia.com/gpu": str(gpu_alloc if slot is not None else 0)},
            "allocatable": {"cpu": "16", "memory": "16Gi", "nvidia.com/gpu": str(gpu_alloc if slot is not None else 0)},
        },
    }


def _make_pod(
    name: str,
    uid: str,
    node_name: str | None = None,
    phase: str = "Pending",
    workload_type: str = "matrix",
    vram_mb: int = 1024,
    slo_ms: float | None = 10.0,
    policy: str = "uncertainty_aware",
    gpus: int = 1,
    created: str = "2026-12-13T10:00:00Z",
) -> dict:
    ann = {
        "cc-gpu/workload-type": workload_type,
        "cc-gpu/workload-name": name,
        "cc-gpu/policy": policy,
        "cc-gpu/requested-vram-mb": str(vram_mb),
        "cc-gpu/config-json": json.dumps({"matrix_dim": 2048, "requested_vram_mb": vram_mb}),
    }
    if slo_ms is not None:
        ann["cc-gpu/slo-ms"] = str(slo_ms)
    return {
        "metadata": {
            "name": name,
            "namespace": "gpu-cc-scheduler",
            "uid": uid,
            "creationTimestamp": created,
            "annotations": ann,
        },
        "spec": {
            "schedulerName": "cc-gpu-scheduler",
            "nodeName": node_name,
            "containers": [
                {
                    "name": "gpu-workload-runner",
                    "resources": {
                        "requests": {"cpu": "500m", "memory": "1Gi", "nvidia.com/gpu": str(gpus)},
                        "limits": {"cpu": "2", "memory": "4Gi", "nvidia.com/gpu": str(gpus)},
                    },
                }
            ],
        },
        "status": {"phase": phase},
    }


class _FakeKubeClient:
    def __init__(self, nodes: list[dict], pods: list[dict]) -> None:
        self.configured = True
        self.auth_mode = "test-mock"
        self.nodes = nodes
        self.pods = pods
        self.bindings: list[tuple[str, str]] = []
        self.events: list[tuple[str, str, str]] = []
        self.patched: list[tuple[str, dict]] = []

    def list_nodes(self) -> list[dict]:
        return self.nodes

    def list_pods(self, namespace: str | None = None) -> list[dict]:
        return self.pods

    def patch_pod_annotations(self, namespace: str, pod_name: str, annotations: dict) -> tuple[int, dict]:
        self.patched.append((pod_name, dict(annotations)))
        for p in self.pods:
            if p["metadata"]["name"] == pod_name:
                p["metadata"].setdefault("annotations", {}).update(annotations)
        return 200, {}

    def bind_pod(self, namespace: str, pod_name: str, pod_uid: str | None, node_name: str) -> tuple[int, dict]:
        self.bindings.append((pod_name, node_name))
        for p in self.pods:
            if p["metadata"]["name"] == pod_name:
                p["spec"]["nodeName"] = node_name
        return 201, {}

    def emit_pod_event(self, pod: dict, reason: str, message: str, event_type: str = "Normal") -> None:
        self.events.append((pod["metadata"]["name"], reason, event_type))

    def close(self) -> None:
        pass


def _mock_telemetry() -> dict:
    return {
        "available": True,
        "source": "mock",
        "gpus": [
            {
                "index": 0,
                "name": "RTX 4500 Ada",
                "uuid": "GPU-0000",
                "utilization": 75.0,
                "memory_utilization": 30.0,
                "memory_total_mb": 24570,
                "memory_used_mb": 2000,
                "memory_free_mb": 22570,
                "power_w": 110.0,
                "temperature_c": 58,
            },
            {
                "index": 1,
                "name": "RTX 4500 Ada",
                "uuid": "GPU-1111",
                "utilization": 1.0,
                "memory_utilization": 0.0,
                "memory_total_mb": 24570,
                "memory_used_mb": 0,
                "memory_free_mb": 24570,
                "power_w": 5.0,
                "temperature_c": 34,
            },
        ],
    }


class TestCCKubeScheduler(unittest.TestCase):
    def test_exclusivity_queueing_and_binding_across_two_workers(self):
        nodes = [
            _make_node("cp", None, role="control-plane"),
            _make_node("worker", 0, gpu_alloc=2),
            _make_node("worker2", 1, gpu_alloc=2),
        ]
        pods = [
            _make_pod("pod-1", "u1", created="2026-12-13T10:00:01Z"),
            _make_pod("pod-2", "u2", created="2026-12-13T10:00:02Z"),
            _make_pod("pod-3", "u3", created="2026-12-13T10:00:03Z"),
        ]
        client = _FakeKubeClient(nodes, pods)
        with tempfile.TemporaryDirectory() as td:
            sched = CCKubeScheduler(
                client=client,
                telemetry_fn=_mock_telemetry,
                decisions_log_path=Path(td) / "decisions.jsonl",
            )
            results = sched.schedule_once()
            self.assertEqual(len(results), 3)
            # First two Pods bind exclusively to distinct worker nodes (1 workload per physical GPU)
            self.assertEqual(results[0]["admission_outcome"], "ADMITTED")
            self.assertEqual(results[1]["admission_outcome"], "ADMITTED")
            self.assertNotEqual(results[0]["selected_node"], results[1]["selected_node"])
            self.assertEqual(len(client.bindings), 2)
            # Third Pod is held QUEUED even though device plugin reports 2 slots per worker
            self.assertEqual(results[2]["admission_outcome"], "QUEUED")
            self.assertIsNone(results[2]["selected_node"])
            self.assertTrue(any(ev[0] == "pod-3" and ev[1] == "QueuedByCCScheduler" for ev in client.events))

            # Complete pod-1 -> next cycle dequeues and binds pod-3 to the freed node
            pods[0]["status"]["phase"] = "Succeeded"
            results2 = sched.schedule_once()
            self.assertEqual(len(results2), 1)
            self.assertEqual(results2[0]["pod"], "pod-3")
            self.assertEqual(results2[0]["admission_outcome"], "ADMITTED")
            self.assertEqual(results2[0]["selected_node"], results[0]["selected_node"])

    def test_tight_slo_rejection_emits_warning_and_skips_reeval(self):
        nodes = [_make_node("worker", 0), _make_node("worker2", 1)]
        pods = [_make_pod("pod-rej", "u-rej", slo_ms=0.05)]
        client = _FakeKubeClient(nodes, pods)
        with tempfile.TemporaryDirectory() as td:
            sched = CCKubeScheduler(
                client=client,
                telemetry_fn=_mock_telemetry,
                decisions_log_path=Path(td) / "decisions.jsonl",
            )
            res = sched.schedule_once()
            self.assertEqual(res[0]["admission_outcome"], "REJECTED")
            self.assertEqual(len(client.bindings), 0)
            self.assertTrue(any(ev == ("pod-rej", "RejectedByCCScheduler", "Warning") for ev in client.events))
            # Subsequent cycle skips already-REJECTED Pod
            res2 = sched.schedule_once()
            self.assertEqual(res2, [])


class TestKubernetesApiRoutes(unittest.TestCase):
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

    def setUp(self):
        with run._K8S_CACHE_LOCK:
            run._K8S_SNAP_CACHE = None

    def tearDown(self):
        with run._K8S_CACHE_LOCK:
            run._K8S_SNAP_CACHE = None

    def _req(self, path: str, method: str = "GET", payload: dict | None = None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_k8s_endpoints_and_submission_routing(self):
        fake_snap = {
            "connected": True,
            "status_state": "healthy",
            "scheduler_name": "cc-gpu-scheduler",
            "scheduler": {"online": True, "cycles": 5, "bindings_succeeded": 1},
            "overview": {"worker_nodes": 2, "physical_gpus_exposed": 2},
            "nodes": [],
            "workloads": [],
            "decisions": [],
            "monitoring": {"completed_jobs": 0},
        }
        with patch.object(run, "collect_cluster_snapshot", return_value=fake_snap):
            for ep in ("/api/k8s/cluster", "/api/k8s/scheduler/status", "/api/k8s/workloads"):
                code, body = self._req(ep)
                self.assertEqual(code, 200)
                self.assertTrue(body["connected"])

        with (
            patch.object(base, "get_gpus", return_value=_mock_telemetry()),
            patch.object(run, "submit_k8s_job", return_value=(201, {"metadata": {"name": "cc-matrix-test1234"}})) as sub_mock,
            patch.object(run, "fetch_k8s_workload_logs", return_value=(200, {"pod_name": "p1", "log": "ok"})),
            patch.object(run, "delete_k8s_workload", return_value=(200, {"status": "Success"})),
        ):
            code, resp = self._req(
                "/api/workloads/submit",
                method="POST",
                payload={
                    "execution_backend": "kubernetes",
                    "workload_type": "matrix",
                    "name": "K8s-Route-Test",
                    "config": {"matrix_dim": 2048, "duration_seconds": 2, "requested_vram_mb": 512},
                    "latency_slo_ms": 10.0,
                    "policy": "uncertainty_aware",
                },
            )
            self.assertEqual(code, 202)
            self.assertEqual(resp["execution_backend"], "kubernetes")
            self.assertEqual(resp["scheduler_name"], "cc-gpu-scheduler")
            self.assertTrue(sub_mock.called)

            code_l, logs = self._req("/api/k8s/workloads/p1/logs")
            self.assertEqual(code_l, 200)
            self.assertEqual(logs["pod_name"], "p1")

            code_d, deleted = self._req("/api/k8s/workloads/p1", method="DELETE")
            self.assertEqual(code_d, 200)
            self.assertEqual(deleted["status"], "Success")


if __name__ == "__main__":
    unittest.main()

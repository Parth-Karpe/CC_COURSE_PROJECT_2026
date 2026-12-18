"""Custom Kubernetes scheduler ('cc-gpu-scheduler') for Uncertainty-Aware,
Interference-Aware GPU Cluster Scheduling.

Architecture Decision Record (External Scheduler vs Scheduling Framework Plugin):
    We implement 'cc-gpu-scheduler' as a dedicated external Kubernetes scheduler
    process integrated directly with `SchedulerIntelligenceEngine` instead of
    compiling a separate Go Kubernetes Scheduling Framework plugin. This keeps
    the conformal uncertainty calibration, RandomForest/Ridge interference
    model, admission control, and feature extraction in a single authoritative
    Python codebase without diverging prediction logic or maintaining two
    separate inference runtimes.

Production Execution Policy:
    - One active workload per physical GPU (`nvidia.com/gpu: 1` exclusivity).
    - Race-safe in-memory per-node reservation lock prevents back-to-back
      scheduling iterations from double-binding the same physical GPU before
      the API server reflects Pod nodeName assignments.
    - Explicit admission outcomes: ADMITTED (bound via Binding API), QUEUED
      (held Pending with reason/Event), REJECTED (denied with Warning Event).
    - Telemetry handling: real GPU telemetry queried from CC telemetry endpoint
      or host nvidia-smi; if unavailable for a node, marked UNAVAILABLE with
      conservative degraded fallback (never fabricated as live telemetry).
"""

from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timezone
import http.server
import json
import os
from pathlib import Path
import re
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from scheduler.engine import SchedulerIntelligenceEngine

SCHEDULER_NAME = os.environ.get("CC_SCHEDULER_NAME", "cc-gpu-scheduler").strip() or "cc-gpu-scheduler"
DEFAULT_NAMESPACE = os.environ.get("CC_K8S_NAMESPACE", "gpu-cc-scheduler").strip() or "gpu-cc-scheduler"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KUBECONFIG = REPO_ROOT / "k8s" / ".cc-kubeconfig.yaml"
DEFAULT_DECISIONS_LOG = Path(
    os.environ.get(
        "CC_SCHEDULER_DECISIONS_PATH",
        str(REPO_ROOT / "data" / "k8s_scheduler_decisions.jsonl")
        if (REPO_ROOT / "data").exists() and os.access(REPO_ROOT / "data", os.W_OK)
        else "/tmp/cc-gpu-scheduler-decisions.jsonl",
    )
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_cpu_cores(raw: Any) -> float:
    """Parse Kubernetes CPU quantity (e.g. '4', '500m', '250000000n') into cores."""
    s = str(raw or "0").strip()
    if not s:
        return 0.0
    try:
        if s.endswith("m"):
            return float(s[:-1]) / 1000.0
        if s.endswith("n"):
            return float(s[:-1]) / 1_000_000_000.0
        if s.endswith("u"):
            return float(s[:-1]) / 1_000_000.0
        return float(s)
    except ValueError:
        return 0.0


def parse_memory_mib(raw: Any) -> float:
    """Parse Kubernetes memory quantity (e.g. '512Mi', '8Gi', '1048576Ki') into MiB."""
    s = str(raw or "0").strip()
    if not s:
        return 0.0
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)([A-Za-z]*)$", s)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2)
    factors = {
        "": 1.0 / (1024.0 * 1024.0),
        "Ki": 1.0 / 1024.0,
        "Mi": 1.0,
        "Gi": 1024.0,
        "Ti": 1024.0 * 1024.0,
        "K": 1000.0 / (1024.0 * 1024.0),
        "M": 1_000_000.0 / (1024.0 * 1024.0),
        "G": 1_000_000_000.0 / (1024.0 * 1024.0),
        "T": 1_000_000_000_000.0 / (1024.0 * 1024.0),
    }
    return val * factors.get(unit, 1.0)


def _extract_yaml_scalar(text: str, key: str) -> str | None:
    m = re.search(rf"^\s*-?\s*{re.escape(key)}:\s*['\"]?([^\s'\"#]+)['\"]?", text, re.MULTILINE)
    return m.group(1).strip() if m else None


class KubeRestClient:
    """Minimal dependency-free Kubernetes API REST client supporting in-cluster
    ServiceAccount credentials and kubeconfig client certificates/tokens."""

    def __init__(
        self,
        kubeconfig_path: str | Path | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.timeout_s = timeout_s
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.server: str = ""
        self.headers: dict[str, str] = {"Accept": "application/json"}
        self.ssl_ctx: ssl.SSLContext | None = None
        self.auth_mode: str = "unconfigured"
        self.context_name: str = ""

        sa_token_path = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
        sa_ca_path = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
        if kubeconfig_path is None and sa_token_path.exists() and os.environ.get("KUBERNETES_SERVICE_HOST"):
            host = os.environ["KUBERNETES_SERVICE_HOST"]
            port = os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
            self.server = f"https://{host}:{port}"
            token = sa_token_path.read_text(encoding="utf-8").strip()
            self.headers["Authorization"] = f"Bearer {token}"
            ctx = ssl.create_default_context(cafile=str(sa_ca_path) if sa_ca_path.exists() else None)
            self.ssl_ctx = ctx
            self.auth_mode = "in-cluster-serviceaccount"
            self.context_name = "in-cluster"
        else:
            cfg = self._resolve_kubeconfig_path(kubeconfig_path)
            if cfg is not None and cfg.exists():
                self._init_from_kubeconfig(cfg)

    @staticmethod
    def _resolve_kubeconfig_path(explicit: str | Path | None) -> Path | None:
        if explicit:
            return Path(explicit)
        env_kc = os.environ.get("CC_KUBECONFIG", "").strip()
        if env_kc:
            return Path(env_kc)
        if DEFAULT_KUBECONFIG.exists():
            return DEFAULT_KUBECONFIG
        return None

    def _init_from_kubeconfig(self, cfg_path: Path) -> None:
        raw = cfg_path.read_text(encoding="utf-8", errors="replace")
        if raw.lstrip().startswith("{"):
            data = json.loads(raw)
            clusters = data.get("clusters", [])
            users = data.get("users", [])
            cluster_obj = clusters[0].get("cluster", {}) if clusters else {}
            user_obj = users[0].get("user", {}) if users else {}
            server = cluster_obj.get("server", "")
            ca_b64 = cluster_obj.get("certificate-authority-data")
            cert_b64 = user_obj.get("client-certificate-data")
            key_b64 = user_obj.get("client-key-data")
            token = user_obj.get("token")
            insecure = bool(cluster_obj.get("insecure-skip-tls-verify"))
            self.context_name = str(data.get("current-context") or "")
        else:
            server = _extract_yaml_scalar(raw, "server") or ""
            ca_b64 = _extract_yaml_scalar(raw, "certificate-authority-data")
            cert_b64 = _extract_yaml_scalar(raw, "client-certificate-data")
            key_b64 = _extract_yaml_scalar(raw, "client-key-data")
            token = _extract_yaml_scalar(raw, "token")
            insecure = (_extract_yaml_scalar(raw, "insecure-skip-tls-verify") or "").lower() == "true"
            self.context_name = _extract_yaml_scalar(raw, "current-context") or ""

        if not server:
            return
        self.server = server.rstrip("/")
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="cc_k8s_")
        tmp = Path(self._tmp_dir.name)

        ca_file: str | None = None
        if ca_b64:
            ca_path = tmp / "ca.crt"
            ca_path.write_bytes(base64.b64decode(ca_b64))
            ca_file = str(ca_path)

        if insecure:
            ctx = ssl._create_unverified_context()
        else:
            ctx = ssl.create_default_context(cafile=ca_file)

        if cert_b64 and key_b64:
            cert_path = tmp / "client.crt"
            key_path = tmp / "client.key"
            cert_path.write_bytes(base64.b64decode(cert_b64))
            key_path.write_bytes(base64.b64decode(key_b64))
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            self.auth_mode = "kubeconfig-client-cert"
        elif token:
            self.headers["Authorization"] = f"Bearer {token}"
            self.auth_mode = "kubeconfig-token"
        else:
            self.auth_mode = "kubeconfig-anonymous"
        self.ssl_ctx = ctx

    @property
    def configured(self) -> bool:
        return bool(self.server)

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        content_type: str = "application/json",
    ) -> tuple[int, dict[str, Any]]:
        if not self.configured:
            raise RuntimeError("Kubernetes client is not configured (no cluster kubeconfig or in-cluster SA).")
        url = f"{self.server}{path}"
        headers = dict(self.headers)
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s, context=self.ssl_ctx) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {"message": str(exc)}
            except json.JSONDecodeError:
                parsed = {"message": raw or str(exc)}
            return exc.code, parsed

    def list_nodes(self) -> list[dict[str, Any]]:
        status, data = self.request("GET", "/api/v1/nodes")
        if status >= 400:
            raise RuntimeError(f"Failed to list nodes ({status}): {data.get('message', data)}")
        return list(data.get("items") or [])

    def list_pods(self, namespace: str | None = None) -> list[dict[str, Any]]:
        path = f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods" if namespace else "/api/v1/pods"
        status, data = self.request("GET", path)
        if status >= 400:
            raise RuntimeError(f"Failed to list pods ({status}): {data.get('message', data)}")
        return list(data.get("items") or [])

    def list_jobs(self, namespace: str | None = None) -> list[dict[str, Any]]:
        path = (
            f"/apis/batch/v1/namespaces/{urllib.parse.quote(namespace)}/jobs"
            if namespace
            else "/apis/batch/v1/jobs"
        )
        status, data = self.request("GET", path)
        if status >= 400:
            raise RuntimeError(f"Failed to list jobs ({status}): {data.get('message', data)}")
        return list(data.get("items") or [])

    def list_namespaces(self) -> list[dict[str, Any]]:
        status, data = self.request("GET", "/api/v1/namespaces")
        if status >= 400:
            return []
        return list(data.get("items") or [])

    def create_namespaced_job(self, namespace: str, manifest: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.request("POST", f"/apis/batch/v1/namespaces/{urllib.parse.quote(namespace)}/jobs", manifest)

    def create_namespaced_pod(self, namespace: str, manifest: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.request("POST", f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods", manifest)

    def delete_namespaced_job(self, namespace: str, name: str) -> tuple[int, dict[str, Any]]:
        return self.request(
            "DELETE",
            f"/apis/batch/v1/namespaces/{urllib.parse.quote(namespace)}/jobs/{urllib.parse.quote(name)}?propagationPolicy=Background",
        )

    def delete_namespaced_pod(self, namespace: str, name: str) -> tuple[int, dict[str, Any]]:
        return self.request(
            "DELETE",
            f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods/{urllib.parse.quote(name)}",
        )

    def get_pod_logs(self, namespace: str, pod_name: str, tail_lines: int = 200) -> str:
        url = (
            f"{self.server}/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods/"
            f"{urllib.parse.quote(pod_name)}/log?tailLines={int(tail_lines)}"
        )
        req = urllib.request.Request(url, headers=self.headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s, context=self.ssl_ctx) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return exc.read().decode("utf-8", errors="replace") or f"Log HTTP {exc.code}: {exc}"

    def bind_pod(self, namespace: str, pod_name: str, pod_uid: str | None, node_name: str) -> tuple[int, dict[str, Any]]:
        binding = {
            "apiVersion": "v1",
            "kind": "Binding",
            "metadata": {"name": pod_name, "namespace": namespace},
            "target": {"apiVersion": "v1", "kind": "Node", "name": node_name},
        }
        if pod_uid:
            binding["metadata"]["uid"] = pod_uid
        return self.request(
            "POST",
            f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods/{urllib.parse.quote(pod_name)}/binding",
            binding,
        )

    def patch_pod_annotations(self, namespace: str, pod_name: str, annotations: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return self.request(
            "PATCH",
            f"/api/v1/namespaces/{urllib.parse.quote(namespace)}/pods/{urllib.parse.quote(pod_name)}",
            {"metadata": {"annotations": annotations}},
            content_type="application/strategic-merge-patch+json",
        )

    def emit_pod_event(
        self,
        pod: dict[str, Any],
        reason: str,
        message: str,
        event_type: str = "Normal",
    ) -> None:
        meta = pod.get("metadata") or {}
        ns = meta.get("namespace") or "default"
        name = meta.get("name") or "pod"
        uid = meta.get("uid")
        now = _now_iso()
        event_name = f"{name}.{int(time.time() * 1000)}"
        payload: dict[str, Any] = {
            "apiVersion": "v1",
            "kind": "Event",
            "metadata": {"name": event_name, "namespace": ns},
            "involvedObject": {
                "apiVersion": "v1",
                "kind": "Pod",
                "namespace": ns,
                "name": name,
            },
            "reason": reason,
            "message": message[:1000],
            "type": event_type,
            "firstTimestamp": now,
            "lastTimestamp": now,
            "count": 1,
            "source": {"component": SCHEDULER_NAME},
            "reportingComponent": SCHEDULER_NAME,
        }
        if uid:
            payload["involvedObject"]["uid"] = uid
        try:
            self.request("POST", f"/api/v1/namespaces/{urllib.parse.quote(ns)}/events", payload)
        except Exception:
            pass


def fetch_cluster_gpu_telemetry() -> dict[str, Any]:
    """Retrieve live GPU telemetry from CC HTTP endpoint or local nvidia-smi."""
    telemetry_url = os.environ.get("CC_TELEMETRY_URL", "").strip()
    candidate_urls = [telemetry_url] if telemetry_url else [
        "http://127.0.0.1:8765/api/gpus",
        "http://host.docker.internal:8765/api/gpus",
    ]
    for url in candidate_urls:
        if not url:
            continue
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("available") and data.get("gpus"):
                    return {"available": True, "source": f"http:{url}", "gpus": data["gpus"]}
        except Exception:
            continue

    # Local direct fallback (only succeeds when scheduler runs on GPU host / WSL)
    try:
        import app as base_app  # lazy import so controller image avoids side effects

        data = base_app.get_gpus()
        if data.get("available") and data.get("gpus"):
            return {"available": True, "source": "local:nvidia-smi", "gpus": data["gpus"]}
    except Exception:
        pass

    return {"available": False, "source": "unavailable", "gpus": []}


def _node_is_ready(node: dict[str, Any]) -> bool:
    spec = node.get("spec") or {}
    if spec.get("unschedulable"):
        return False
    conditions = (node.get("status") or {}).get("conditions") or []
    for cond in conditions:
        if cond.get("type") == "Ready":
            return cond.get("status") == "True"
    return False


def _pod_tolerates_node(pod: dict[str, Any], node: dict[str, Any]) -> tuple[bool, str | None]:
    taints = (node.get("spec") or {}).get("taints") or []
    tolerations = (pod.get("spec") or {}).get("tolerations") or []
    for taint in taints:
        effect = taint.get("effect", "")
        if effect not in ("NoSchedule", "NoExecute"):
            continue
        t_key = taint.get("key", "")
        t_val = taint.get("value", "")
        matched = False
        for tol in tolerations:
            tol_eff = tol.get("effect", "")
            if tol_eff and tol_eff != effect:
                continue
            op = tol.get("operator", "Equal")
            if op == "Exists" and (not tol.get("key") or tol.get("key") == t_key):
                matched = True
                break
            if op == "Equal" and tol.get("key") == t_key and tol.get("value", "") == t_val:
                matched = True
                break
        if not matched:
            return False, f"Untolerated node taint {t_key}:{effect}"
    return True, None


def _pod_requests(pod: dict[str, Any]) -> tuple[float, float, int]:
    """Return (cpu_cores, memory_mib, gpu_count) requested across Pod containers."""
    cpu = 0.0
    mem = 0.0
    gpu = 0
    for c in (pod.get("spec") or {}).get("containers") or []:
        req = (c.get("resources") or {}).get("requests") or {}
        lim = (c.get("resources") or {}).get("limits") or {}
        cpu += parse_cpu_cores(req.get("cpu") or lim.get("cpu") or 0)
        mem += parse_memory_mib(req.get("memory") or lim.get("memory") or 0)
        g_raw = lim.get("nvidia.com/gpu") if lim.get("nvidia.com/gpu") is not None else req.get("nvidia.com/gpu", 0)
        try:
            gpu += int(str(g_raw))
        except ValueError:
            pass
    return cpu, mem, gpu


def _extract_pod_workload_spec(pod: dict[str, Any]) -> dict[str, Any]:
    """Extract workload profile, config, SLO, policy, and VRAM request from Pod."""
    meta = pod.get("metadata") or {}
    ann = meta.get("annotations") or {}
    labels = meta.get("labels") or {}
    containers = (pod.get("spec") or {}).get("containers") or []
    args = list(containers[0].get("args") or []) if containers else []

    wtype = ann.get("cc-gpu/workload-type") or labels.get("cc-gpu/workload-type") or ""
    if not wtype and "--workload-type" in args:
        idx = args.index("--workload-type")
        if idx + 1 < len(args):
            wtype = args[idx + 1]
    wtype = (wtype or "matrix").strip().lower()

    wname = ann.get("cc-gpu/workload-name") or meta.get("name") or f"k8s-{wtype}"
    policy = ann.get("cc-gpu/policy") or "uncertainty_aware"
    slo_raw = ann.get("cc-gpu/slo-ms")
    slo_ms = float(slo_raw) if slo_raw not in (None, "", "none", "null") else None

    config: dict[str, Any] = {}
    if ann.get("cc-gpu/config-json"):
        try:
            config = json.loads(ann["cc-gpu/config-json"])
        except json.JSONDecodeError:
            config = {}
    elif "--config-json" in args:
        idx = args.index("--config-json")
        if idx + 1 < len(args):
            try:
                config = json.loads(args[idx + 1])
            except json.JSONDecodeError:
                config = {}

    vram_raw = ann.get("cc-gpu/requested-vram-mb") or config.get("requested_vram_mb")
    try:
        requested_vram_mb = int(vram_raw) if vram_raw not in (None, "") else 512
    except (TypeError, ValueError):
        requested_vram_mb = 512

    return {
        "workload_name": str(wname)[:60],
        "workload_type": wtype,
        "policy": str(policy).strip().lower(),
        "slo_ms": slo_ms,
        "config": config,
        "requested_vram_mb": max(1, requested_vram_mb),
    }


def _map_node_to_physical_gpu_slot(node: dict[str, Any], gpus: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    labels = (node.get("metadata") or {}).get("labels") or {}
    ann = (node.get("metadata") or {}).get("annotations") or {}
    slot_raw = labels.get("cc-gpu/gpu-slot") or ann.get("cc-gpu/gpu-slot")
    uuid_raw = ann.get("cc-gpu/gpu-uuid")

    if uuid_raw:
        for g in gpus:
            if g.get("uuid") == uuid_raw:
                return int(g["index"]), g

    if slot_raw is not None:
        try:
            slot_idx = int(slot_raw)
            for g in gpus:
                if int(g.get("index", -1)) == slot_idx:
                    return slot_idx, g
            return slot_idx, None
        except ValueError:
            pass

    node_name = (node.get("metadata") or {}).get("name", "")
    m = re.search(r"worker(\d*)$", node_name)
    if m:
        num = int(m.group(1)) - 1 if m.group(1) else 0
        for g in gpus:
            if int(g.get("index", -1)) == num:
                return num, g
        return num, None
    return (0, gpus[0]) if gpus else (None, None)


class CCKubeScheduler:
    """Uncertainty-aware, interference-aware custom Kubernetes scheduler."""

    def __init__(
        self,
        client: KubeRestClient | None = None,
        engine: SchedulerIntelligenceEngine | None = None,
        scheduler_name: str = SCHEDULER_NAME,
        telemetry_fn: Any = None,
        decisions_log_path: Path | None = None,
        reservation_ttl_s: float = 15.0,
    ) -> None:
        self.client = client if client is not None else KubeRestClient()
        self.engine = engine if engine is not None else SchedulerIntelligenceEngine()
        self.scheduler_name = scheduler_name
        self.telemetry_fn = telemetry_fn if telemetry_fn is not None else fetch_cluster_gpu_telemetry
        self.decisions_log_path = decisions_log_path or DEFAULT_DECISIONS_LOG
        self.reservation_ttl_s = reservation_ttl_s

        self._lock = threading.Lock()
        self._reserved_nodes: dict[str, dict[str, Any]] = {}
        self._last_pod_note: dict[tuple[str, str], str] = {}
        self._decisions: deque[dict[str, Any]] = deque(maxlen=250)
        self._started_at = _now_iso()
        self._last_cycle_at: str | None = None
        self._last_error: str | None = None
        self._cycles = 0
        self._bindings_succeeded = 0
        self._bindings_failed = 0
        self._queued_count = 0
        self._rejected_count = 0
        self._load_existing_decisions()

    def _load_existing_decisions(self) -> None:
        if not self.decisions_log_path.exists():
            return
        try:
            lines = self.decisions_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in lines[-200:]:
                if line.strip():
                    self._decisions.appendleft(json.loads(line))
        except Exception:
            pass

    def _record_decision(self, rec: dict[str, Any]) -> None:
        self._decisions.appendleft(rec)
        try:
            self.decisions_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.decisions_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _prune_expired_reservations_locked(self, active_pods: list[dict[str, Any]]) -> None:
        now = time.monotonic()
        active_uids = {(p.get("metadata") or {}).get("uid") for p in active_pods}
        bound_uids = {
            (p.get("metadata") or {}).get("uid")
            for p in active_pods
            if (p.get("spec") or {}).get("nodeName")
        }
        expired = [
            node
            for node, res in self._reserved_nodes.items()
            if (now - res["monotonic"]) > self.reservation_ttl_s
            or res.get("pod_uid") in bound_uids
            or res.get("pod_uid") not in active_uids
        ]
        for n in expired:
            self._reserved_nodes.pop(n, None)

    def evaluate_pod(
        self,
        pod: dict[str, Any],
        nodes: list[dict[str, Any]],
        all_pods: list[dict[str, Any]],
        telemetry_bundle: dict[str, Any],
    ) -> dict[str, Any]:
        """Filter cluster nodes, query GPU predictions/uncertainty, and produce
        an explainable ADMITTED / QUEUED / REJECTED placement decision."""
        meta = pod.get("metadata") or {}
        spec = pod.get("spec") or {}
        ns = meta.get("namespace") or "default"
        pod_name = meta.get("name") or "pod"
        pod_uid = meta.get("uid") or f"{ns}/{pod_name}"
        req_cpu, req_mem_mib, req_gpus = _pod_requests(pod)
        wspec = _extract_pod_workload_spec(pod)
        node_selector = spec.get("nodeSelector") or {}

        active_pods = [
            p
            for p in all_pods
            if (p.get("status") or {}).get("phase") not in ("Succeeded", "Failed")
            and not (p.get("metadata") or {}).get("deletionTimestamp")
        ]

        pods_by_node: dict[str, list[dict[str, Any]]] = {}
        active_gpu_slots: set[int] = set()
        node_slot_map: dict[str, int | None] = {}
        for node in nodes:
            n_name_tmp = (node.get("metadata") or {}).get("name") or ""
            slot_tmp, _ = _map_node_to_physical_gpu_slot(node, [])
            node_slot_map[n_name_tmp] = slot_tmp

        for p in active_pods:
            n_name = (p.get("spec") or {}).get("nodeName")
            if n_name:
                pods_by_node.setdefault(n_name, []).append(p)
                _, _, pg = _pod_requests(p)
                if pg > 0 and node_slot_map.get(n_name) is not None:
                    active_gpu_slots.add(int(node_slot_map[n_name]))

        gpus_list = telemetry_bundle.get("gpus") or []
        telemetry_available = bool(telemetry_bundle.get("available"))

        with self._lock:
            self._prune_expired_reservations_locked(active_pods)
            reserved_snapshot = dict(self._reserved_nodes)

        for r_node, res_info in reserved_snapshot.items():
            if res_info.get("pod_uid") != pod_uid and node_slot_map.get(r_node) is not None:
                active_gpu_slots.add(int(node_slot_map[r_node]))

        filtered_nodes: list[dict[str, Any]] = []
        eligible_nodes: list[dict[str, Any]] = []
        synth_gpus: list[dict[str, Any]] = []
        gpu_idx_to_node: dict[int, dict[str, Any]] = {}

        for synthetic_idx, node in enumerate(nodes):
            n_meta = node.get("metadata") or {}
            n_name = n_meta.get("name") or f"node-{synthetic_idx}"
            n_labels = n_meta.get("labels") or {}
            alloc = (node.get("status") or {}).get("allocatable") or {}
            cap = (node.get("status") or {}).get("capacity") or {}

            reasons: list[str] = []
            if not _node_is_ready(node):
                reasons.append("Node is not Ready or is cordoned (unschedulable)")
            ok_tol, tol_reason = _pod_tolerates_node(pod, node)
            if not ok_tol and tol_reason:
                reasons.append(tol_reason)
            for sk, sv in node_selector.items():
                if n_labels.get(sk) != sv:
                    reasons.append(f"nodeSelector mismatch ({sk}={sv})")

            try:
                alloc_gpu = int(str(alloc.get("nvidia.com/gpu", cap.get("nvidia.com/gpu", 0))))
            except ValueError:
                alloc_gpu = 0
            # Under 1-workload-per-physical-GPU exclusivity on WSL2 multi-GPU hosts,
            # each worker node is pinned to 1 dedicated physical GPU slot when labeled.
            has_slot_pin = n_labels.get("cc-gpu/gpu-slot") is not None
            effective_gpu_cap = min(alloc_gpu, 1) if (has_slot_pin and alloc_gpu > 0) else alloc_gpu
            if req_gpus > 0 and alloc_gpu < req_gpus:
                reasons.append(f"Insufficient nvidia.com/gpu allocatable ({alloc_gpu} < {req_gpus})")

            node_pods = pods_by_node.get(n_name, [])
            used_cpu = 0.0
            used_mem = 0.0
            used_gpu = 0
            for npod in node_pods:
                pc, pm, pg = _pod_requests(npod)
                used_cpu += pc
                used_mem += pm
                used_gpu += pg

            alloc_cpu = parse_cpu_cores(alloc.get("cpu", 0))
            alloc_mem = parse_memory_mib(alloc.get("memory", 0))
            if alloc_cpu > 0 and (alloc_cpu - used_cpu) < req_cpu:
                reasons.append(f"Insufficient CPU ({alloc_cpu - used_cpu:.2f} < {req_cpu:.2f})")
            if alloc_mem > 0 and (alloc_mem - used_mem) < req_mem_mib:
                reasons.append(f"Insufficient node RAM ({alloc_mem - used_mem:.0f}Mi < {req_mem_mib:.0f}Mi)")

            res_entry = reserved_snapshot.get(n_name)
            reserved_gpu = 1 if (res_entry and res_entry.get("pod_uid") != pod_uid) else 0
            gpu_slot, real_gpu = _map_node_to_physical_gpu_slot(node, gpus_list if telemetry_available else [])
            slot_busy = gpu_slot is not None and int(gpu_slot) in active_gpu_slots and (used_gpu + reserved_gpu == 0)
            if req_gpus > 0 and ((used_gpu + reserved_gpu + req_gpus) > effective_gpu_cap or slot_busy):
                reasons.append("Physical GPU occupied (1-active-workload-per-GPU exclusivity)")

            if reasons:
                filtered_nodes.append({
                    "node": n_name,
                    "gpu_slot": gpu_slot,
                    "allocatable_gpu": alloc_gpu,
                    "used_gpu": used_gpu,
                    "reasons": reasons,
                })
                continue

            # Candidate node is resource-feasible; attach real telemetry or explicit conservative unavailable entry
            node_telem_avail = bool(real_gpu is not None)
            if real_gpu is not None:
                cand_gpu = dict(real_gpu)
                cand_gpu["index"] = synthetic_idx
                cand_gpu["k8s_node"] = n_name
                cand_gpu["physical_gpu_index"] = gpu_slot
                cand_gpu["telemetry_available"] = True
            else:
                # Conservative degraded fallback when telemetry endpoint is unreachable (flagged clearly)
                cand_gpu = {
                    "index": synthetic_idx,
                    "k8s_node": n_name,
                    "physical_gpu_index": gpu_slot,
                    "name": "NVIDIA RTX 4500 Ada Generation (telemetry unavailable)",
                    "uuid": None,
                    "memory_total_mb": 24576,
                    "memory_used_mb": 12288,
                    "memory_free_mb": 12288,
                    "utilization_gpu_pct": 50.0,
                    "utilization_mem_pct": 50.0,
                    "temperature_c": None,
                    "power_w": None,
                    "telemetry_available": False,
                }
            eligible_nodes.append({
                "node": n_name,
                "gpu_slot": gpu_slot,
                "gpu_uuid": cand_gpu.get("uuid"),
                "allocatable_gpu": alloc_gpu,
                "telemetry_available": node_telem_avail,
                "free_vram_mb": cand_gpu.get("memory_free_mb") if node_telem_avail else None,
                "gpu_util_pct": (cand_gpu.get("utilization") if cand_gpu.get("utilization") is not None else cand_gpu.get("utilization_gpu_pct")) if node_telem_avail else None,
            })
            synth_gpus.append(cand_gpu)
            gpu_idx_to_node[synthetic_idx] = {
                "node": n_name,
                "gpu_slot": gpu_slot,
                "gpu_uuid": cand_gpu.get("uuid"),
                "telemetry_available": node_telem_avail,
                "telemetry": cand_gpu,
            }

        if not eligible_nodes:
            # Determine whether rejection is permanent (no matching GPU node in cluster or unready/tainted)
            # vs transient queue (matching healthy GPU nodes are occupied by active GPU workloads)
            occupied_nodes = [
                fn
                for fn in filtered_nodes
                if any("occupied" in r.lower() for r in fn["reasons"])
                and not any(
                    kw in r.lower()
                    for r in fn["reasons"]
                    for kw in ("nodeselector", "taint", "not ready", "insufficient nvidia.com/gpu", "insufficient cpu", "insufficient node ram")
                )
            ]
            occupied_only = len(occupied_nodes) > 0
            outcome = "QUEUED" if occupied_only else "REJECTED"
            reason = (
                "All healthy GPU worker nodes are currently executing active GPU workloads; "
                "holding Pending under 1-workload-per-physical-GPU exclusivity."
                if outcome == "QUEUED"
                else "No healthy cluster node satisfies GPU, CPU/memory, taint, or nodeSelector requirements."
            )
            return {
                "timestamp": _now_iso(),
                "scheduler": self.scheduler_name,
                "pod": pod_name,
                "namespace": ns,
                "pod_uid": pod_uid,
                "workload": wspec["workload_name"],
                "workload_type": wspec["workload_type"],
                "policy": wspec["policy"],
                "slo_ms": wspec["slo_ms"],
                "requested_vram_mb": wspec["requested_vram_mb"],
                "telemetry_available": telemetry_available,
                "telemetry_source": telemetry_bundle.get("source"),
                "admission_outcome": outcome,
                "selected_node": None,
                "selected_gpu_slot": None,
                "selected_gpu_uuid": None,
                "candidate_nodes": [],
                "filtered_nodes": filtered_nodes,
                "predicted_p95_ms": None,
                "interval_lower_ms": None,
                "interval_upper_ms": None,
                "uncertainty_tier": "UNAVAILABLE",
                "slo_violation_risk": None,
                "reason": reason,
            }

        # Build active GPU workload descriptors across all nodes so placement sees true cluster load
        active_jobs_by_slot: dict[int, list[dict[str, Any]]] = {}
        total_cluster_active_gpu_pods = 0
        for n_name, npods in pods_by_node.items():
            nslot = node_slot_map.get(n_name)
            for npod in npods:
                _, _, pg = _pod_requests(npod)
                if pg > 0:
                    total_cluster_active_gpu_pods += 1
                    if nslot is not None:
                        np_spec = _extract_pod_workload_spec(npod)
                        active_jobs_by_slot.setdefault(int(nslot), []).append({
                            "id": (npod.get("metadata") or {}).get("name"),
                            "workload": np_spec["workload_name"],
                            "workload_type": np_spec["workload_type"],
                            "vram_mb": np_spec["requested_vram_mb"],
                        })

        synth_active_by_gpu: dict[int, list[dict[str, Any]]] = {}
        for s_idx, n_meta in gpu_idx_to_node.items():
            slot = n_meta.get("gpu_slot")
            if slot is not None and int(slot) in active_jobs_by_slot:
                synth_active_by_gpu[s_idx] = list(active_jobs_by_slot[int(slot)])

        engine_telem = {"available": True, "gpus": synth_gpus}
        decision = self.engine.schedule(
            workload_name=wspec["workload_name"],
            workload_type=wspec["workload_type"],
            requested_vram_mb=wspec["requested_vram_mb"],
            telemetry=engine_telem,
            active_jobs_by_gpu=synth_active_by_gpu,
            config=wspec["config"],
            slo_ms=wspec["slo_ms"],
            policy=wspec["policy"],
            safety_reserve_mb=512,
            allow_colocation=False,
            cluster_active_override=total_cluster_active_gpu_pods,
        )

        # Normalize engine outcome -> explicit K8s admission state: ADMITTED / QUEUED / REJECTED
        eng_adm = str(decision.get("admission_decision") or "").upper()
        eng_status = str(decision.get("status") or "").upper()
        if eng_adm in ("ADMIT", "RECONSIDER_OTHER_GPU") and decision.get("gpu_index") is not None:
            outcome = "ADMITTED"
        elif eng_adm == "QUEUE" or eng_status == "QUEUED":
            outcome = "QUEUED"
        else:
            outcome = "REJECTED"

        sel_idx = decision.get("gpu_index")
        sel_meta = gpu_idx_to_node.get(sel_idx) if sel_idx is not None else None
        selected_node = sel_meta["node"] if (outcome == "ADMITTED" and sel_meta) else None
        selected_slot = sel_meta["gpu_slot"] if (outcome == "ADMITTED" and sel_meta) else None
        selected_uuid = sel_meta["gpu_uuid"] if (outcome == "ADMITTED" and sel_meta) else None

        # Enrich candidate breakdown with K8s node names and real physical GPU slots
        candidates_out: list[dict[str, Any]] = []
        for c in decision.get("candidates") or []:
            cm = gpu_idx_to_node.get(c.get("gpu_index"), {})
            row = dict(c)
            row["node"] = cm.get("node")
            row["gpu_slot"] = cm.get("gpu_slot")
            row["gpu_uuid"] = cm.get("gpu_uuid")
            row["telemetry_available"] = cm.get("telemetry_available", telemetry_available)
            candidates_out.append(row)

        degraded_note = ""
        if not telemetry_available:
            degraded_note = " [Telemetry UNAVAILABLE: conservative degraded node fallback used for interference estimate]"

        return {
            "timestamp": _now_iso(),
            "scheduler": self.scheduler_name,
            "decision_id": decision.get("decision_id"),
            "pod": pod_name,
            "namespace": ns,
            "pod_uid": pod_uid,
            "workload": wspec["workload_name"],
            "workload_type": wspec["workload_type"],
            "policy": wspec["policy"],
            "slo_ms": wspec["slo_ms"],
            "requested_vram_mb": wspec["requested_vram_mb"],
            "telemetry_available": telemetry_available,
            "telemetry_source": telemetry_bundle.get("source"),
            "admission_outcome": outcome,
            "selected_node": selected_node,
            "selected_gpu_slot": selected_slot,
            "selected_gpu_uuid": selected_uuid,
            "candidate_nodes": candidates_out,
            "filtered_nodes": filtered_nodes,
            "predicted_p95_ms": decision.get("predicted_p95_ms"),
            "predicted_slowdown": decision.get("predicted_slowdown"),
            "interval_lower_ms": decision.get("interval_lower_ms"),
            "interval_upper_ms": decision.get("interval_upper_ms"),
            "uncertainty_tier": decision.get("uncertainty_tier"),
            "historical_risk_score": decision.get("historical_risk_score"),
            "historical_summary": decision.get("historical_summary"),
            "slo_violation_risk": decision.get("slo_violation_risk"),
            "reason": f"{decision.get('reason', '')}{degraded_note}".strip(),
        }

    def schedule_once(self) -> list[dict[str, Any]]:
        """Execute one deterministic scheduling reconciliation pass across all pending
        Pods assigned to `cc-gpu-scheduler`."""
        self._cycles += 1
        self._last_cycle_at = _now_iso()
        if not self.client.configured:
            self._last_error = "Kubernetes API client is not configured."
            return []

        nodes = self.client.list_nodes()
        all_pods = self.client.list_pods()
        active_pods = [
            p
            for p in all_pods
            if (p.get("status") or {}).get("phase") not in ("Succeeded", "Failed")
            and not (p.get("metadata") or {}).get("deletionTimestamp")
        ]
        with self._lock:
            self._prune_expired_reservations_locked(active_pods)
        telemetry_bundle = self.telemetry_fn()

        pending = [
            p
            for p in all_pods
            if (p.get("spec") or {}).get("schedulerName") == self.scheduler_name
            and not (p.get("spec") or {}).get("nodeName")
            and not (p.get("metadata") or {}).get("deletionTimestamp")
            and ((p.get("status") or {}).get("phase") or "Pending") == "Pending"
        ]
        # FIFO by creationTimestamp so queued jobs drain deterministically
        pending.sort(key=lambda p: (p.get("metadata") or {}).get("creationTimestamp") or "")

        cycle_results: list[dict[str, Any]] = []
        for pod in pending:
            meta = pod.get("metadata") or {}
            ns = meta.get("namespace") or "default"
            pod_name = meta.get("name") or "pod"
            pod_uid = meta.get("uid") or f"{ns}/{pod_name}"
            ann = meta.get("annotations") or {}

            # If previously REJECTED and Pod annotations didn't change, do not keep re-evaluating every 1s
            if ann.get("cc-gpu/admission") == "REJECTED":
                continue

            result = self.evaluate_pod(pod, nodes, all_pods, telemetry_bundle)
            outcome = result["admission_outcome"]
            decision_compact = json.dumps(
                {
                    "decision_id": result.get("decision_id"),
                    "scheduler": self.scheduler_name,
                    "admission": outcome,
                    "selected_node": result.get("selected_node"),
                    "gpu_slot": result.get("selected_gpu_slot"),
                    "gpu_uuid": result.get("selected_gpu_uuid"),
                    "predicted_p95_ms": result.get("predicted_p95_ms"),
                    "interval_lower_ms": result.get("interval_lower_ms"),
                    "interval_upper_ms": result.get("interval_upper_ms"),
                    "uncertainty_tier": result.get("uncertainty_tier"),
                    "historical_risk_score": result.get("historical_risk_score"),
                    "slo_violation_risk": result.get("slo_violation_risk"),
                    "candidate_nodes": result.get("candidate_nodes"),
                    "filtered_nodes": result.get("filtered_nodes"),
                    "telemetry_available": result.get("telemetry_available"),
                    "reason": result.get("reason"),
                    "timestamp": result.get("timestamp"),
                }
            )

            annotations_patch = {
                "cc-gpu/scheduler-name": self.scheduler_name,
                "cc-gpu/admission": outcome,
                "cc-gpu/predicted-p95-ms": str(result.get("predicted_p95_ms") or ""),
                "cc-gpu/ci-lower-ms": str(result.get("interval_lower_ms") or ""),
                "cc-gpu/ci-upper-ms": str(result.get("interval_upper_ms") or ""),
                "cc-gpu/uncertainty-tier": str(result.get("uncertainty_tier") or ""),
                "cc-gpu/slo-risk": str(result.get("slo_violation_risk") or ""),
                "cc-gpu/decision-json": decision_compact[:32000],
            }

            if outcome == "ADMITTED" and result["selected_node"]:
                target_node = result["selected_node"]
                with self._lock:
                    existing_res = self._reserved_nodes.get(target_node)
                    if existing_res and (time.monotonic() - existing_res["monotonic"]) <= self.reservation_ttl_s:
                        # Race guard: another Pod reserved this GPU in the same pass
                        result["admission_outcome"] = "QUEUED"
                        result["selected_node"] = None
                        result["reason"] = f"Race guard held Pod Pending: {target_node} was just reserved."
                        outcome = "QUEUED"
                    else:
                        self._reserved_nodes[target_node] = {
                            "pod_uid": pod_uid,
                            "pod_name": pod_name,
                            "monotonic": time.monotonic(),
                        }

            if outcome == "ADMITTED" and result["selected_node"]:
                annotations_patch["cc-gpu/selected-node"] = result["selected_node"]
                annotations_patch["cc-gpu/gpu-slot"] = str(result.get("selected_gpu_slot") or "")
                try:
                    self.client.patch_pod_annotations(ns, pod_name, annotations_patch)
                    code, resp = self.client.bind_pod(ns, pod_name, meta.get("uid"), result["selected_node"])
                    if code < 300:
                        self._bindings_succeeded += 1
                        result["bound"] = True
                        self.client.emit_pod_event(
                            pod,
                            "ScheduledByCCScheduler",
                            f"Assigned {ns}/{pod_name} to {result['selected_node']} "
                            f"(GPU slot {result['selected_gpu_slot']}, pred p95={result['predicted_p95_ms']} ms, "
                            f"90% CI=[{result['interval_lower_ms']}, {result['interval_upper_ms']}], "
                            f"uncertainty={result['uncertainty_tier']}).",
                        )
                        # Add synthetic bound entry in all_pods for subsequent Pods in this same cycle
                        pod.setdefault("spec", {})["nodeName"] = result["selected_node"]
                        self._record_decision(result)
                    else:
                        self._bindings_failed += 1
                        with self._lock:
                            self._reserved_nodes.pop(result["selected_node"], None)
                        result["bound"] = False
                        result["bind_error"] = resp.get("message", str(resp))
                        self.client.emit_pod_event(
                            pod,
                            "FailedScheduling",
                            f"Binding failed for {result['selected_node']}: {result['bind_error']}",
                            event_type="Warning",
                        )
                except Exception as exc:
                    self._bindings_failed += 1
                    with self._lock:
                        self._reserved_nodes.pop(result["selected_node"], None)
                    result["bound"] = False
                    result["bind_error"] = str(exc)
            else:
                note_key = (pod_uid, outcome)
                if self._last_pod_note.get(note_key) != result["reason"]:
                    self._last_pod_note[note_key] = result["reason"]
                    try:
                        self.client.patch_pod_annotations(ns, pod_name, annotations_patch)
                    except Exception:
                        pass
                    if outcome == "QUEUED":
                        self._queued_count += 1
                        self.client.emit_pod_event(pod, "QueuedByCCScheduler", result["reason"], "Normal")
                    else:
                        self._rejected_count += 1
                        self.client.emit_pod_event(pod, "RejectedByCCScheduler", result["reason"], "Warning")
                    self._record_decision(result)

            cycle_results.append(result)

        self._last_error = None
        return cycle_results

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "scheduler_name": self.scheduler_name,
            "started_at": self._started_at,
            "last_cycle_at": self._last_cycle_at,
            "last_error": self._last_error,
            "cycles": self._cycles,
            "bindings_succeeded": self._bindings_succeeded,
            "bindings_failed": self._bindings_failed,
            "queued_events": self._queued_count,
            "rejected_events": self._rejected_count,
            "active_reservations": list(self._reserved_nodes.keys()),
            "kube_api_configured": self.client.configured,
            "kube_auth_mode": self.client.auth_mode,
            "recent_decisions_count": len(self._decisions),
            "decisions": list(self._decisions)[:40],
        }


def _serve_health_and_loop(scheduler: CCKubeScheduler, port: int, poll_interval_s: float) -> None:
    stop_evt = threading.Event()

    class SchedulerHandler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                ok = scheduler.client.configured
                self._send(200 if ok else 503, {"status": "ok" if ok else "unconfigured", "scheduler": scheduler.scheduler_name})
                return
            if self.path == "/readyz":
                self._send(200, {"ready": True, "cycles": scheduler._cycles})
                return
            if self.path in ("/status", "/decisions"):
                self._send(200, scheduler.status_snapshot())
                return
            self._send(404, {"error": "not found"})

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), SchedulerHandler)
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    print(f"[{_now_iso()}] cc-gpu-scheduler started (auth={scheduler.client.auth_mode}, port={port}, poll={poll_interval_s}s)")

    try:
        while not stop_evt.is_set():
            try:
                results = scheduler.schedule_once()
                for r in results:
                    print(
                        f"[{_now_iso()}] {r['namespace']}/{r['pod']} -> {r['admission_outcome']} "
                        f"node={r.get('selected_node')} p95={r.get('predicted_p95_ms')} "
                        f"unc={r.get('uncertainty_tier')}"
                    )
            except Exception as exc:
                scheduler._last_error = str(exc)
                print(f"[{_now_iso()}] scheduler cycle error: {exc}")
            time.sleep(poll_interval_s)
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        srv.shutdown()
        scheduler.client.close()


def main() -> None:
    port = int(os.environ.get("CC_SCHEDULER_PORT", "8766"))
    poll_s = float(os.environ.get("CC_SCHEDULER_POLL_SECONDS", "1.0"))
    sched = CCKubeScheduler()
    _serve_health_and_loop(sched, port=port, poll_interval_s=poll_s)


if __name__ == "__main__":
    main()

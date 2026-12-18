from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from scheduler.k8s_scheduler import (
    DEFAULT_NAMESPACE,
    SCHEDULER_NAME,
    KubeRestClient,
    _extract_pod_workload_spec,
    _map_node_to_physical_gpu_slot,
    _node_is_ready,
    _pod_requests,
    parse_cpu_cores,
    parse_memory_mib,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
K8S_MANIFESTS_DIR = ROOT_DIR / "k8s"
PROJECT_KUBECONFIG = K8S_MANIFESTS_DIR / ".cc-kubeconfig.yaml"
_POD_LOG_RESULT_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_GPU_UUID_CACHE: dict[int, str] | None = None


def _query_real_gpu_uuids() -> dict[int, str]:
    """Query host NVIDIA GPU UUIDs once via nvidia-smi -L (empty dict if unavailable)."""
    global _GPU_UUID_CACHE
    if _GPU_UUID_CACHE is not None:
        return _GPU_UUID_CACHE
    uuids: dict[int, str] = {}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=2.5)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    m = re.match(r"GPU\s+(\d+):.*?\(UUID:\s*(GPU-[^)]+)\)", line.strip())
                    if m:
                        uuids[int(m.group(1))] = m.group(2).strip()
        except Exception:
            pass
    _GPU_UUID_CACHE = uuids
    return uuids


def _candidate_kubeconfigs() -> list[Path]:
    paths: list[Path] = []
    cc_kc = os.environ.get("CC_KUBECONFIG", "").strip()
    if cc_kc:
        paths.append(Path(cc_kc))
    if PROJECT_KUBECONFIG.is_file():
        paths.append(PROJECT_KUBECONFIG)
    env_kc = os.environ.get("KUBECONFIG")
    if env_kc:
        for p in env_kc.split(os.pathsep):
            if p.strip():
                paths.append(Path(p.strip()))
    paths.append(Path.home() / ".kube" / "config")
    mnt_users = Path("/mnt/c/Users")
    if mnt_users.is_dir():
        for user_dir in mnt_users.iterdir():
            kc = user_dir / ".kube" / "config"
            if kc.is_file():
                paths.append(kc)
    return paths


def parse_kubeconfig_summary(kubeconfig_path: Path | None = None) -> dict[str, Any]:
    """Read-only parser for kubeconfig clusters, contexts, and server endpoints."""
    target = kubeconfig_path
    if target is None:
        for cand in _candidate_kubeconfigs():
            if cand.is_file():
                target = cand
                break

    if target is None or not target.is_file():
        return {
            "found": False,
            "path": None,
            "current_context": None,
            "contexts": [],
            "clusters": [],
        }

    text = target.read_text(encoding="utf-8", errors="replace")
    cur_match = re.search(r"^current-context:\s*(.+)$", text, re.MULTILINE)
    current_context = cur_match.group(1).strip().strip("'\"") if cur_match else None

    clusters: list[dict[str, str]] = []
    in_clusters = False
    cur_server = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            in_clusters = line.startswith("clusters:")
            cur_server = None
            continue
        if not in_clusters:
            continue
        m_srv = re.search(r"^\s+server:\s*(.+)$", line)
        if m_srv:
            cur_server = m_srv.group(1).strip().strip("'\"")
            continue
        m_name = re.search(r"^\s+name:\s*(.+)$", line)
        if m_name and cur_server:
            clusters.append({"name": m_name.group(1).strip().strip("'\""), "server": cur_server})
            cur_server = None

    contexts = [c["name"] for c in clusters]
    return {
        "found": True,
        "path": str(target),
        "current_context": current_context,
        "contexts": contexts,
        "clusters": clusters,
    }


def _check_tcp_reachable(server_url: str, timeout_s: float = 0.6) -> bool:
    try:
        parsed = urlparse(server_url)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _find_kubectl() -> str | None:
    return (
        shutil.which("kubectl")
        or shutil.which("kubectl.exe")
        or (
            "/mnt/c/Users/PowerX/AppData/Local/Programs/DockerDesktop/resources/bin/kubectl.exe"
            if Path("/mnt/c/Users/PowerX/AppData/Local/Programs/DockerDesktop/resources/bin/kubectl.exe").is_file()
            else None
        )
    )


def inspect_kubernetes_environment() -> dict[str, Any]:
    """Non-destructive Kubernetes discovery, custom scheduler health, and GPU readiness report."""
    kubectl_path = _find_kubectl()
    kc = parse_kubeconfig_summary()

    active_server = None
    for cl in kc.get("clusters", []):
        if cl["name"] == kc.get("current_context"):
            active_server = cl["server"]
            break
    if active_server is None and kc.get("clusters"):
        active_server = kc["clusters"][0]["server"]

    api_reachable = _check_tcp_reachable(active_server) if active_server else False
    nodes: list[dict[str, Any]] = []
    gpu_allocatable_total = 0
    gpu_worker_count = 0
    scheduler_pods: list[dict[str, Any]] = []
    probe_error = None

    if api_reachable and kc.get("path"):
        client = KubeRestClient(kubeconfig_path=kc["path"], timeout_s=3.5)
        try:
            if client.configured:
                for item in client.list_nodes():
                    meta = item.get("metadata") or {}
                    alloc = (item.get("status") or {}).get("allocatable") or {}
                    cap = (item.get("status") or {}).get("capacity") or {}
                    labels = meta.get("labels") or {}
                    gpu_alloc = int(alloc.get("nvidia.com/gpu", 0) or 0)
                    gpu_cap = int(cap.get("nvidia.com/gpu", 0) or 0)
                    gpu_allocatable_total += gpu_alloc
                    if gpu_alloc > 0:
                        gpu_worker_count += 1
                    nodes.append({
                        "name": meta.get("name"),
                        "ready": _node_is_ready(item),
                        "role": labels.get("cc-gpu/node-role") or ("control-plane" if "node-role.kubernetes.io/control-plane" in labels else "worker"),
                        "gpu_slot": labels.get("cc-gpu/gpu-slot"),
                        "nvidia_gpu_capacity": gpu_cap,
                        "nvidia_gpu_allocatable": gpu_alloc,
                    })
                for pod in client.list_pods(DEFAULT_NAMESPACE):
                    labels = (pod.get("metadata") or {}).get("labels") or {}
                    if labels.get("app") == "cc-gpu-scheduler":
                        statuses = (pod.get("status") or {}).get("containerStatuses") or []
                        ready = bool(statuses and statuses[0].get("ready"))
                        scheduler_pods.append({
                            "name": (pod.get("metadata") or {}).get("name"),
                            "phase": (pod.get("status") or {}).get("phase"),
                            "ready": ready,
                            "node": (pod.get("spec") or {}).get("nodeName"),
                        })
        except Exception as exc:
            probe_error = str(exc)
        finally:
            client.close()
    elif not api_reachable:
        probe_error = (
            f"Cluster API ({active_server or 'none'}) is unreachable "
            "(cluster is offline or not provisioned)."
        )

    manifests = sorted(p.name for p in K8S_MANIFESTS_DIR.glob("*.yaml")) if K8S_MANIFESTS_DIR.is_dir() else []
    scheduler_online = any(p.get("ready") for p in scheduler_pods)
    if api_reachable and gpu_allocatable_total > 0 and scheduler_online:
        integration_mode = "live_cluster_custom_scheduler"
    elif api_reachable and gpu_allocatable_total > 0:
        integration_mode = "live_cluster"
    elif api_reachable:
        integration_mode = "live_cluster_no_gpu_plugin"
    else:
        integration_mode = "manifests_and_adapter_ready_cluster_offline"

    return {
        "integration_mode": integration_mode,
        "scheduler_name": SCHEDULER_NAME,
        "scheduler_online": scheduler_online,
        "scheduler_pods": scheduler_pods,
        "namespace": DEFAULT_NAMESPACE,
        "kubectl_available": bool(kubectl_path),
        "kubectl_path": kubectl_path,
        "kubeconfig_found": kc["found"],
        "kubeconfig_path": kc["path"],
        "current_context": kc["current_context"],
        "discovered_clusters": kc["clusters"],
        "api_reachable": api_reachable,
        "nodes": nodes,
        "gpu_worker_count": gpu_worker_count,
        "nvidia_gpu_allocatable_total": gpu_allocatable_total,
        "gpu_device_plugin_verified": gpu_allocatable_total > 0,
        "manifests_dir": str(K8S_MANIFESTS_DIR),
        "manifests": manifests,
        "probe_note": probe_error,
    }


def _parse_result_json_from_logs(log_text: str) -> dict[str, Any] | None:
    if not log_text:
        return None
    for line in reversed(log_text.splitlines()):
        if line.startswith("CC_RESULT_JSON:"):
            raw = line[len("CC_RESULT_JSON:"):].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def _iso_duration_s(start_iso: str | None, end_iso: str | None) -> float | None:
    if not start_iso or not end_iso:
        return None
    try:
        t0 = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
        return round(max(0.0, (t1 - t0).total_seconds()), 3)
    except Exception:
        return None


def collect_cluster_snapshot(
    live_gpus_payload: dict[str, Any] | None = None,
    namespace: str = DEFAULT_NAMESPACE,
    kubeconfig_path: Path | None = None,
) -> dict[str, Any]:
    """Collect full live Kubernetes overview, node inventory, Pod/Job states,
    custom scheduler decisions, and prediction-vs-actual monitoring metrics."""
    kc = parse_kubeconfig_summary(kubeconfig_path)
    kc_path = kubeconfig_path or (Path(kc["path"]) if kc.get("path") else None)
    active_server = (kc.get("clusters") or [{}])[0].get("server")
    for cl in kc.get("clusters", []):
        if cl["name"] == kc.get("current_context"):
            active_server = cl["server"]
            break

    if not kc_path or not kc_path.is_file() or (active_server and not _check_tcp_reachable(active_server)):
        return {
            "connected": False,
            "status_state": "disconnected",
            "cluster_name": kc.get("current_context") or "cc-gpu-cluster",
            "context": kc.get("current_context"),
            "server": active_server,
            "namespace": namespace,
            "scheduler_name": SCHEDULER_NAME,
            "scheduler": {"online": False, "status": "disconnected", "decisions": []},
            "overview": {
                "worker_nodes": 0,
                "healthy_nodes": 0,
                "unhealthy_nodes": 0,
                "physical_gpus_exposed": 0,
                "device_plugin_allocatable_total": 0,
                "allocated_gpu_workloads": 0,
                "available_gpu_slots": 0,
            },
            "nodes": [],
            "workloads": [],
            "decisions": [],
            "monitoring": {
                "completed_jobs": 0,
                "failed_jobs": 0,
                "queued_jobs": 0,
                "rejected_jobs": 0,
                "slo_violations": 0,
                "mean_abs_error_ms": None,
                "ci90_coverage_pct": None,
                "comparisons": [],
            },
            "topology_note": "Cluster API is disconnected or unreachable.",
            "error": f"Kubernetes API ({active_server or 'unconfigured'}) is unreachable.",
        }

    client = KubeRestClient(kubeconfig_path=kc_path, timeout_s=4.0)
    try:
        raw_nodes = client.list_nodes()
        all_pods = client.list_pods()
        ns_jobs = client.list_jobs(namespace)

        # Query cc-gpu-scheduler HTTP proxy cleanly inside cluster
        scheduler_proxy: dict[str, Any] = {}
        try:
            code, pdata = client.request(
                "GET",
                f"/api/v1/namespaces/{namespace}/services/cc-gpu-scheduler-svc:8766/proxy/status",
            )
            if code == 200 and isinstance(pdata, dict):
                scheduler_proxy = pdata
        except Exception:
            scheduler_proxy = {}

        gpus_data = live_gpus_payload or {}
        live_gpus = list(gpus_data.get("gpus") or [])
        telemetry_ok = bool(gpus_data.get("available") and live_gpus)

        # Active Pods per node across ALL namespaces
        active_pods_by_node: dict[str, list[dict[str, Any]]] = {}
        for p in all_pods:
            phase = (p.get("status") or {}).get("phase") or "Pending"
            n_name = (p.get("spec") or {}).get("nodeName")
            if n_name and phase not in ("Succeeded", "Failed") and not (p.get("metadata") or {}).get("deletionTimestamp"):
                active_pods_by_node.setdefault(n_name, []).append(p)

        nodes_out: list[dict[str, Any]] = []
        healthy_count = 0
        unhealthy_count = 0
        worker_count = 0
        device_plugin_total = 0
        physical_slots_total = 0
        allocated_gpu_slots = 0

        for n in raw_nodes:
            meta = n.get("metadata") or {}
            labels = meta.get("labels") or {}
            status = n.get("status") or {}
            alloc = status.get("allocatable") or {}
            cap = status.get("capacity") or {}
            n_name = meta.get("name") or "node"
            ready = _node_is_ready(n)
            if ready:
                healthy_count += 1
            else:
                unhealthy_count += 1

            is_cp = "node-role.kubernetes.io/control-plane" in labels
            role = labels.get("cc-gpu/node-role") or ("control-plane" if is_cp else "worker")
            if not is_cp:
                worker_count += 1

            alloc_cpu = parse_cpu_cores(alloc.get("cpu", 0))
            alloc_mem_mib = parse_memory_mib(alloc.get("memory", 0))
            gpu_cap = int(cap.get("nvidia.com/gpu", 0) or 0)
            gpu_alloc = int(alloc.get("nvidia.com/gpu", 0) or 0)
            device_plugin_total += gpu_alloc

            n_pods = active_pods_by_node.get(n_name, [])
            req_cpu = 0.0
            req_mem = 0.0
            active_gpu_pods: list[str] = []
            for npod in n_pods:
                pc, pm, pg = _pod_requests(npod)
                req_cpu += pc
                req_mem += pm
                if pg > 0:
                    active_gpu_pods.append((npod.get("metadata") or {}).get("name") or "pod")

            has_slot_pin = labels.get("cc-gpu/gpu-slot") is not None
            effective_slots = (min(gpu_alloc, 1) if has_slot_pin else gpu_alloc) if gpu_alloc > 0 else 0
            if gpu_alloc == 0 and not has_slot_pin:
                gpu_slot = None
                real_gpu = None
            else:
                gpu_slot, real_gpu = _map_node_to_physical_gpu_slot(n, live_gpus if telemetry_ok else [])
            if ready and effective_slots > 0:
                physical_slots_total += effective_slots
            active_gpu_count = len(active_gpu_pods)
            allocated_gpu_slots += active_gpu_count
            avail_slots = max(0, effective_slots - active_gpu_count) if ready else 0

            node_telem_ok = bool(real_gpu is not None and effective_slots > 0)
            uuid_map = _query_real_gpu_uuids()
            node_uuid = (
                (real_gpu.get("uuid") if real_gpu else None)
                or (uuid_map.get(int(gpu_slot)) if (gpu_slot is not None and effective_slots > 0) else None)
            )
            nodes_out.append({
                "name": n_name,
                "role": role,
                "ready": ready,
                "unschedulable": bool((n.get("spec") or {}).get("unschedulable")),
                "cpu_allocatable": round(alloc_cpu, 2),
                "cpu_requested": round(req_cpu, 2),
                "cpu_available": round(max(0.0, alloc_cpu - req_cpu), 2),
                "memory_allocatable_mib": round(alloc_mem_mib, 0),
                "memory_requested_mib": round(req_mem, 0),
                "memory_available_mib": round(max(0.0, alloc_mem_mib - req_mem), 0),
                "gpu_slot": gpu_slot,
                "gpu_capacity_reported": gpu_cap,
                "gpu_allocatable_reported": gpu_alloc,
                "effective_gpu_slots": effective_slots,
                "active_gpu_workloads": active_gpu_count,
                "active_gpu_pods": active_gpu_pods,
                "available_gpu_slots": avail_slots,
                "gpu_model": (real_gpu.get("name") if node_telem_ok else ("None (control-plane)" if is_cp else "Telemetry unavailable")),
                "gpu_uuid": node_uuid,
                "gpu_utilization_pct": (real_gpu.get("utilization") if real_gpu.get("utilization") is not None else real_gpu.get("utilization_gpu_pct")) if node_telem_ok else None,
                "vram_used_mb": real_gpu.get("memory_used_mb") if node_telem_ok else None,
                "vram_total_mb": real_gpu.get("memory_total_mb") if node_telem_ok else None,
                "vram_free_mb": real_gpu.get("memory_free_mb") if node_telem_ok else None,
                "telemetry_available": node_telem_ok,
            })

        # Scheduler Pods status
        ns_pods = [p for p in all_pods if (p.get("metadata") or {}).get("namespace") == namespace]
        sched_pods = [p for p in ns_pods if ((p.get("metadata") or {}).get("labels") or {}).get("app") == "cc-gpu-scheduler"]
        sched_online = False
        sched_pod_summaries = []
        for sp in sched_pods:
            st = sp.get("status") or {}
            cs = (st.get("containerStatuses") or [{}])[0]
            ready = bool(cs.get("ready"))
            if ready:
                sched_online = True
            sched_pod_summaries.append({
                "name": (sp.get("metadata") or {}).get("name"),
                "phase": st.get("phase"),
                "ready": ready,
                "restarts": cs.get("restartCount", 0),
                "node": (sp.get("spec") or {}).get("nodeName"),
            })

        # Events for failure/scheduling visibility
        events_by_pod: dict[str, list[dict[str, str]]] = {}
        try:
            ev_code, ev_data = client.request("GET", f"/api/v1/namespaces/{namespace}/events")
            if ev_code == 200:
                for ev in ev_data.get("items") or []:
                    inv = ev.get("involvedObject") or {}
                    if inv.get("kind") == "Pod" and inv.get("name"):
                        events_by_pod.setdefault(inv["name"], []).append({
                            "type": ev.get("type", "Normal"),
                            "reason": ev.get("reason", ""),
                            "message": ev.get("message", ""),
                            "time": ev.get("lastTimestamp") or ev.get("firstTimestamp") or "",
                        })
        except Exception:
            pass

        # Collect workload Pods (both Job-owned Pods and standalone workload Pods targeting cc-gpu-scheduler)
        jobs_by_name = {(j.get("metadata") or {}).get("name"): j for j in ns_jobs}
        workload_pods = [
            p
            for p in ns_pods
            if ((p.get("metadata") or {}).get("labels") or {}).get("app") != "cc-gpu-scheduler"
            and (
                (p.get("spec") or {}).get("schedulerName") == SCHEDULER_NAME
                or ((p.get("metadata") or {}).get("labels") or {}).get("app") == "gpu-cc-workload"
                or ((p.get("metadata") or {}).get("ownerReferences") or [{}])[0].get("name") in jobs_by_name
            )
        ]

        workloads_out: list[dict[str, Any]] = []
        decisions_out: list[dict[str, Any]] = []
        comparisons_out: list[dict[str, Any]] = []
        completed_jobs = 0
        failed_jobs = 0
        queued_jobs = 0
        rejected_jobs = 0
        slo_violations = 0
        abs_errors: list[float] = []
        covered_flags: list[bool] = []

        for p in sorted(
            workload_pods,
            key=lambda item: (item.get("metadata") or {}).get("creationTimestamp") or "",
            reverse=True,
        ):
            meta = p.get("metadata") or {}
            spec = p.get("spec") or {}
            st = p.get("status") or {}
            ann = meta.get("annotations") or {}
            labels = meta.get("labels") or {}
            p_name = meta.get("name") or "pod"
            p_uid = meta.get("uid") or p_name
            phase = st.get("phase") or "Pending"
            owner_refs = meta.get("ownerReferences") or []
            job_name = owner_refs[0].get("name") if owner_refs and owner_refs[0].get("kind") == "Job" else None
            wspec = _extract_pod_workload_spec(p)

            decision_obj: dict[str, Any] = {}
            if ann.get("cc-gpu/decision-json"):
                try:
                    decision_obj = json.loads(ann["cc-gpu/decision-json"])
                except json.JSONDecodeError:
                    decision_obj = {}

            admission_outcome = (
                ann.get("cc-gpu/admission")
                or decision_obj.get("admission")
                or ann.get("cc-scheduler.research/admission-decision")
                or ("ADMITTED" if spec.get("nodeName") else "PENDING")
            )
            selected_node = spec.get("nodeName") or ann.get("cc-gpu/selected-node") or decision_obj.get("selected_node")
            gpu_slot = ann.get("cc-gpu/gpu-slot") or decision_obj.get("gpu_slot")

            pred_p95 = decision_obj.get("predicted_p95_ms")
            ci_lo = decision_obj.get("interval_lower_ms")
            ci_hi = decision_obj.get("interval_upper_ms")
            unc_tier = ann.get("cc-gpu/uncertainty-tier") or decision_obj.get("uncertainty_tier")
            slo_risk = ann.get("cc-gpu/slo-risk") or decision_obj.get("slo_violation_risk")

            # Container state & failure diagnostics
            c_statuses = st.get("containerStatuses") or []
            started_at = None
            finished_at = None
            failure_reason = None
            if c_statuses:
                state = c_statuses[0].get("state") or {}
                if "running" in state:
                    started_at = state["running"].get("startedAt")
                elif "terminated" in state:
                    term = state["terminated"]
                    started_at = term.get("startedAt")
                    finished_at = term.get("finishedAt")
                    if term.get("exitCode", 0) != 0:
                        failure_reason = f"{term.get('reason', 'Error')} (exit {term.get('exitCode')}): {term.get('message', '')}".strip()
                elif "waiting" in state:
                    wait = state["waiting"]
                    if wait.get("reason") not in (None, "ContainerCreating", "PodInitializing"):
                        failure_reason = f"{wait.get('reason')}: {wait.get('message', '')}".strip()

            pod_events = events_by_pod.get(p_name, [])
            if not failure_reason and phase == "Pending":
                warn_evs = [e for e in pod_events if e.get("type") == "Warning"]
                if warn_evs:
                    failure_reason = warn_evs[-1].get("message")

            parsed_result: dict[str, Any] | None = None
            if phase in ("Succeeded", "Failed"):
                cache_key = (p_uid, phase)
                if cache_key in _POD_LOG_RESULT_CACHE:
                    parsed_result = _POD_LOG_RESULT_CACHE[cache_key]
                else:
                    try:
                        log_txt = client.get_pod_logs(namespace, p_name, tail_lines=120)
                        parsed_result = _parse_result_json_from_logs(log_txt) or {}
                    except Exception:
                        parsed_result = {}
                    _POD_LOG_RESULT_CACHE[cache_key] = parsed_result
                if parsed_result and parsed_result.get("error") and not failure_reason:
                    failure_reason = str(parsed_result["error"])

            metrics = (parsed_result or {}).get("metrics") or {}
            actual_p95 = metrics.get("latency_p95_ms")
            actual_throughput = metrics.get("throughput")
            actual_vram = metrics.get("peak_allocated_vram_mb")
            allocated_uuid = (parsed_result or {}).get("gpu_uuid") or decision_obj.get("gpu_uuid")
            exec_dur_s = metrics.get("execution_duration_s") or _iso_duration_s(started_at, finished_at)

            # Determine lifecycle label clearly
            if phase == "Succeeded":
                lifecycle = "COMPLETED"
                completed_jobs += 1
            elif phase == "Failed" or (c_statuses and ((c_statuses[0].get("state") or {}).get("waiting") or {}).get("reason") in ("ImagePullBackOff", "ErrImagePull", "InvalidImageName")):
                lifecycle = "FAILED"
                failed_jobs += 1
            elif phase == "Running":
                lifecycle = "RUNNING"
            elif admission_outcome == "REJECTED":
                lifecycle = "REJECTED"
                rejected_jobs += 1
            elif admission_outcome == "QUEUED":
                lifecycle = "QUEUED"
                queued_jobs += 1
            else:
                lifecycle = "PENDING"

            slo_ms = wspec.get("slo_ms")
            slo_violated = None
            pred_err_ms = None
            in_ci90 = None
            if actual_p95 is not None:
                if slo_ms is not None:
                    slo_violated = float(actual_p95) > float(slo_ms)
                    if slo_violated:
                        slo_violations += 1
                if pred_p95 is not None:
                    pred_err_ms = round(abs(float(actual_p95) - float(pred_p95)), 4)
                    abs_errors.append(pred_err_ms)
                if ci_lo is not None and ci_hi is not None:
                    in_ci90 = float(ci_lo) <= float(actual_p95) <= float(ci_hi)
                    covered_flags.append(in_ci90)

                comparisons_out.append({
                    "pod_name": p_name,
                    "job_name": job_name,
                    "workload": wspec["workload_name"],
                    "workload_type": wspec["workload_type"],
                    "node": selected_node,
                    "gpu_uuid": allocated_uuid,
                    "predicted_p95_ms": pred_p95,
                    "actual_p95_ms": actual_p95,
                    "interval_lower_ms": ci_lo,
                    "interval_upper_ms": ci_hi,
                    "in_ci90": in_ci90,
                    "abs_error_ms": pred_err_ms,
                    "throughput": actual_throughput,
                    "throughput_unit": metrics.get("throughput_unit"),
                    "peak_vram_mb": actual_vram,
                    "slo_ms": slo_ms,
                    "slo_violated": slo_violated,
                })

            w_row = {
                "job_id": labels.get("job-id") or p_name,
                "job_name": job_name,
                "pod_name": p_name,
                "namespace": namespace,
                "workload": wspec["workload_name"],
                "workload_type": wspec["workload_type"],
                "policy": wspec["policy"],
                "slo_ms": slo_ms,
                "requested_vram_mb": wspec["requested_vram_mb"],
                "phase": phase,
                "status": lifecycle,
                "admission_outcome": admission_outcome,
                "selected_node": selected_node,
                "gpu_slot": gpu_slot,
                "allocated_gpu_uuid": allocated_uuid,
                "predicted_p95_ms": pred_p95,
                "interval_lower_ms": ci_lo,
                "interval_upper_ms": ci_hi,
                "uncertainty_tier": unc_tier,
                "slo_violation_risk": slo_risk,
                "actual_p95_ms": actual_p95,
                "actual_throughput": actual_throughput,
                "throughput_unit": metrics.get("throughput_unit"),
                "peak_vram_mb": actual_vram,
                "slo_violated": slo_violated,
                "prediction_error_ms": pred_err_ms,
                "execution_duration_s": exec_dur_s,
                "failure_reason": failure_reason,
                "created_at": meta.get("creationTimestamp"),
                "started_at": started_at,
                "finished_at": finished_at,
                "candidate_nodes": decision_obj.get("candidate_nodes") or [],
                "filtered_nodes": decision_obj.get("filtered_nodes") or [],
                "decision_reason": decision_obj.get("reason") or (pod_events[-1]["message"] if pod_events else None),
            }
            workloads_out.append(w_row)

            if decision_obj:
                decisions_out.append({
                    "pod": p_name,
                    "job_name": job_name,
                    "workload": wspec["workload_name"],
                    "workload_type": wspec["workload_type"],
                    "policy": wspec["policy"],
                    "admission_outcome": admission_outcome,
                    "selected_node": selected_node,
                    "gpu_slot": gpu_slot,
                    "gpu_uuid": allocated_uuid,
                    "predicted_p95_ms": pred_p95,
                    "interval_lower_ms": ci_lo,
                    "interval_upper_ms": ci_hi,
                    "uncertainty_tier": unc_tier,
                    "slo_violation_risk": slo_risk,
                    "candidate_nodes": decision_obj.get("candidate_nodes") or [],
                    "filtered_nodes": decision_obj.get("filtered_nodes") or [],
                    "reason": decision_obj.get("reason"),
                    "timestamp": decision_obj.get("timestamp") or meta.get("creationTimestamp"),
                })

        # Merge recent historical decisions from scheduler proxy if not already shown
        seen_pods = {d["pod"] for d in decisions_out}
        for sd in scheduler_proxy.get("decisions") or []:
            if sd.get("pod") not in seen_pods:
                decisions_out.append(sd)

        mean_err = round(sum(abs_errors) / len(abs_errors), 4) if abs_errors else None
        cov_pct = round(100.0 * sum(1 for c in covered_flags if c) / len(covered_flags), 1) if covered_flags else None

        status_state = "healthy" if (healthy_count == len(raw_nodes) and device_plugin_total > 0 and sched_online) else "degraded"
        cluster_label = kc.get("current_context") or "cc-gpu-cluster"
        return {
            "connected": True,
            "status_state": status_state,
            "cluster_name": cluster_label.replace("kind-", ""),
            "context": cluster_label,
            "server": active_server,
            "namespace": namespace,
            "auth_mode": client.auth_mode,
            "scheduler_name": SCHEDULER_NAME,
            "scheduler": {
                "online": sched_online,
                "status": "healthy" if sched_online else "unavailable",
                "pods": sched_pod_summaries,
                "cycles": scheduler_proxy.get("cycles"),
                "bindings_succeeded": scheduler_proxy.get("bindings_succeeded"),
                "bindings_failed": scheduler_proxy.get("bindings_failed"),
                "queued_events": scheduler_proxy.get("queued_events"),
                "rejected_events": scheduler_proxy.get("rejected_events"),
                "active_reservations": scheduler_proxy.get("active_reservations") or [],
                "last_cycle_at": scheduler_proxy.get("last_cycle_at"),
                "last_error": scheduler_proxy.get("last_error"),
            },
            "overview": {
                "total_nodes": len(raw_nodes),
                "worker_nodes": worker_count,
                "healthy_nodes": healthy_count,
                "unhealthy_nodes": unhealthy_count,
                "physical_gpus_exposed": physical_slots_total,
                "device_plugin_allocatable_total": device_plugin_total,
                "allocated_gpu_workloads": allocated_gpu_slots,
                "available_gpu_slots": max(0, physical_slots_total - allocated_gpu_slots),
                "telemetry_available": telemetry_ok,
            },
            "nodes": nodes_out,
            "workloads": workloads_out[:50],
            "decisions": decisions_out[:30],
            "monitoring": {
                "completed_jobs": completed_jobs,
                "failed_jobs": failed_jobs,
                "queued_jobs": queued_jobs,
                "rejected_jobs": rejected_jobs,
                "slo_violations": slo_violations,
                "mean_abs_error_ms": mean_err,
                "ci90_coverage_pct": cov_pct,
                "comparisons": comparisons_out[:25],
            },
            "topology_note": (
                "Dual-worker Kubernetes scheduling validation: cc-gpu-cluster runs 1 control-plane "
                "and 2 worker nodes backed by the workstation's 2 physical RTX 4500 Ada GPUs "
                "(worker -> GPU slot 0, worker2 -> GPU slot 1; 1 active workload per physical GPU)."
            ),
        }
    finally:
        client.close()


def build_k8s_gpu_job_manifest(
    job_id: str,
    workload_type: str,
    workload_name: str,
    config: dict[str, Any],
    decision: dict[str, Any],
    namespace: str = DEFAULT_NAMESPACE,
    image: str = "gpu-interference-scheduler:latest",
    slo_ms: float | None = None,
    requested_vram_mb: int | None = None,
    scheduler_name: str = SCHEDULER_NAME,
) -> dict[str, Any]:
    """Generate a Kubernetes batch/v1 Job spec routed through cc-gpu-scheduler."""
    safe_id = re.sub(r"[^a-z0-9-]", "-", f"cc-{workload_type}-{job_id}".lower()).strip("-")[:63]
    gpu_idx = decision.get("gpu_index")
    cfg_json = json.dumps(config, separators=(",", ":"))
    vram_val = requested_vram_mb if requested_vram_mb is not None else config.get("requested_vram_mb", 512)
    annotations = {
        "cc-gpu/workload-type": str(workload_type),
        "cc-gpu/workload-name": str(workload_name),
        "cc-gpu/policy": str(decision.get("policy", "uncertainty_aware")),
        "cc-gpu/slo-ms": "" if slo_ms is None else str(slo_ms),
        "cc-gpu/requested-vram-mb": str(vram_val),
        "cc-gpu/config-json": cfg_json,
        "cc-scheduler.research/policy": str(decision.get("policy", "uncertainty_aware")),
        "cc-scheduler.research/admission-decision": str(decision.get("admission_decision", "ADMIT")),
        "cc-scheduler.research/target-gpu-index": str(gpu_idx if gpu_idx is not None else "unassigned"),
        "cc-scheduler.research/predicted-p95-ms": str(decision.get("predicted_p95_ms", "N/A")),
        "cc-scheduler.research/interval-upper-ms": str(decision.get("interval_upper_ms", "N/A")),
        "cc-scheduler.research/uncertainty-tier": str(decision.get("uncertainty_tier", "N/A")),
        "cc-scheduler.research/workload-name": str(workload_name),
    }

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": safe_id,
            "namespace": namespace,
            "labels": {
                "app": "gpu-cc-workload",
                "workload-type": workload_type,
                "job-id": str(job_id),
            },
            "annotations": annotations,
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 1800,
            "template": {
                "metadata": {
                    "labels": {
                        "app": "gpu-cc-workload",
                        "workload-type": workload_type,
                        "job-id": str(job_id),
                    },
                    "annotations": annotations,
                },
                "spec": {
                    "restartPolicy": "Never",
                    "schedulerName": scheduler_name,
                    "containers": [
                        {
                            "name": "gpu-workload-runner",
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "command": [
                                "python3",
                                "-u",
                                "-m",
                                "workloads.runner",
                                "--job-id",
                                str(job_id),
                                "--workload-type",
                                str(workload_type),
                                "--config-json",
                                cfg_json,
                            ],
                            "env": [
                                {"name": "PYTHONUNBUFFERED", "value": "1"},
                            ],
                            "resources": {
                                "requests": {
                                    "cpu": "500m",
                                    "memory": "1Gi",
                                    "nvidia.com/gpu": "1",
                                },
                                "limits": {
                                    "cpu": "2",
                                    "memory": "4Gi",
                                    "nvidia.com/gpu": "1",
                                },
                            },
                        }
                    ],
                },
            },
        },
    }


def submit_k8s_job(
    manifest: dict[str, Any],
    namespace: str = DEFAULT_NAMESPACE,
    kubeconfig_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Submit a validated Kubernetes batch/v1 Job manifest to the active cluster."""
    kc = parse_kubeconfig_summary(kubeconfig_path)
    kc_path = kubeconfig_path or (Path(kc["path"]) if kc.get("path") else None)
    if kc_path is None or not kc_path.is_file():
        return 503, {"error": "Kubernetes cluster kubeconfig is not configured."}
    client = KubeRestClient(kubeconfig_path=kc_path, timeout_s=6.0)
    try:
        if not client.configured:
            return 503, {"error": "Kubernetes client is not configured."}
        code, resp = client.create_namespaced_job(namespace, manifest)
        return code, resp
    except Exception as exc:
        return 502, {"error": f"Kubernetes API submission failed: {exc}"}
    finally:
        client.close()


def fetch_k8s_workload_logs(
    pod_or_job_name: str,
    namespace: str = DEFAULT_NAMESPACE,
    kubeconfig_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Fetch Pod logs and parsed CC_RESULT_JSON for a Kubernetes workload Pod or Job."""
    kc = parse_kubeconfig_summary(kubeconfig_path)
    kc_path = kubeconfig_path or (Path(kc["path"]) if kc.get("path") else None)
    if kc_path is None or not kc_path.is_file():
        return 503, {"error": "Kubernetes cluster kubeconfig is not configured."}
    client = KubeRestClient(kubeconfig_path=kc_path, timeout_s=6.0)
    try:
        pods = client.list_pods(namespace)
        target_pod = None
        for p in pods:
            meta = p.get("metadata") or {}
            p_name = meta.get("name") or ""
            owners = meta.get("ownerReferences") or []
            job_owner = owners[0].get("name") if owners else None
            if p_name == pod_or_job_name or job_owner == pod_or_job_name or meta.get("labels", {}).get("job-id") == pod_or_job_name:
                target_pod = p_name
                break
        if not target_pod:
            return 404, {"error": f"Pod for '{pod_or_job_name}' not found in namespace {namespace}."}
        raw = client.get_pod_logs(namespace, target_pod, tail_lines=250)
        return 200, {
            "pod_name": target_pod,
            "namespace": namespace,
            "log": raw,
            "result": _parse_result_json_from_logs(raw),
        }
    except Exception as exc:
        return 502, {"error": str(exc)}
    finally:
        client.close()


def delete_k8s_workload(
    job_or_pod_name: str,
    namespace: str = DEFAULT_NAMESPACE,
    kubeconfig_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Delete a Kubernetes batch/v1 Job (or fallback Pod) cleanly."""
    kc = parse_kubeconfig_summary(kubeconfig_path)
    kc_path = kubeconfig_path or (Path(kc["path"]) if kc.get("path") else None)
    if kc_path is None or not kc_path.is_file():
        return 503, {"error": "Kubernetes cluster kubeconfig is not configured."}
    client = KubeRestClient(kubeconfig_path=kc_path, timeout_s=6.0)
    try:
        code, resp = client.delete_namespaced_job(namespace, job_or_pod_name)
        if code == 404:
            code, resp = client.delete_namespaced_pod(namespace, job_or_pod_name)
        return code, resp
    except Exception as exc:
        return 502, {"error": str(exc)}
    finally:
        client.close()

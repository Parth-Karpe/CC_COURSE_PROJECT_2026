from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Domain characterization priors derived from workload structure (not fabricated measurements).
# Explicit provenance distinguishes structural priors vs requested parameters vs measured telemetry.
WORKLOAD_PROFILES: dict[str, dict[str, Any]] = {
    "matrix": {
        "category": "compute_benchmark",
        "category_code": 0,
        "compute_intensity": 0.95,
        "memory_bw_intensity": 0.35,
        "training_flag": 0,
        "default_isolated_p95_ms": 1.40,
    },
    "resnet18": {
        "category": "vision_inference",
        "category_code": 1,
        "compute_intensity": 0.75,
        "memory_bw_intensity": 0.55,
        "training_flag": 0,
        "default_isolated_p95_ms": 6.20,
    },
    "mnist_training": {
        "category": "dl_training",
        "category_code": 2,
        "compute_intensity": 0.70,
        "memory_bw_intensity": 0.50,
        "training_flag": 1,
        "default_isolated_p95_ms": 1.80,
    },
    "memory": {
        "category": "memory_bandwidth",
        "category_code": 3,
        "compute_intensity": 0.25,
        "memory_bw_intensity": 0.95,
        "training_flag": 0,
        "default_isolated_p95_ms": 14.80,
    },
    "distilbert": {
        "category": "transformer_nlp",
        "category_code": 4,
        "compute_intensity": 0.85,
        "memory_bw_intensity": 0.60,
        "training_flag": 0,
        "default_isolated_p95_ms": 12.00,
    },
    "transformer_nlp": {
        "category": "transformer_nlp",
        "category_code": 5,
        "compute_intensity": 0.85,
        "memory_bw_intensity": 0.65,
        "training_flag": 0,
        "default_isolated_p95_ms": 2.40,
    },
    "llm_inference": {
        "category": "llm_inference",
        "category_code": 6,
        "compute_intensity": 0.80,
        "memory_bw_intensity": 0.85,
        "training_flag": 0,
        "default_isolated_p95_ms": 21.50,
    },
}


@dataclass
class CharacterizedWorkload:
    """Normalized workload characterization separating requested, estimated, and measured fields."""

    workload_type: str
    workload_name: str
    category: str
    category_code: int
    requested_vram_mb: int
    slo_ms: float | None
    compute_intensity: float
    memory_bw_intensity: float
    training_flag: int
    work_scale: float
    isolated_baseline_p95_ms: float | None
    baseline_source: str  # "measured_profile" | "measured_type_mean" | "prior_estimate"
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_work_scale(workload_type: str, config: dict[str, Any]) -> float:
    """Compute a normalized [0, 2+] operation scale indicator from workload parameters."""
    wt = (workload_type or "matrix").lower()
    if wt == "matrix":
        dim = float(config.get("matrix_dim", 4096) or 4096)
        return round((dim / 4096.0) ** 2, 4)
    if wt == "resnet18":
        bs = float(config.get("batch_size", 16) or 16)
        return round(bs / 16.0, 4)
    if wt == "mnist_training":
        bs = float(config.get("batch_size", 128) or 128)
        return round(bs / 128.0, 4)
    if wt == "memory":
        tsz = float(config.get("tensor_size_mb", 512) or 512)
        nt = float(config.get("num_tensors", 3) or 3)
        return round((tsz * nt) / 1536.0, 4)
    if wt == "distilbert":
        bs = float(config.get("batch_size", 4) or 4)
        seq = float(config.get("sequence_length", 128) or 128)
        return round((bs * seq) / 512.0, 4)
    if wt == "transformer_nlp":
        bs = float(config.get("batch_size", 8) or 8)
        seq = float(config.get("sequence_length", 128) or 128)
        return round((bs * seq) / 1024.0, 4)
    if wt == "llm_inference":
        bs = float(config.get("batch_size", 4) or 4)
        plen = float(config.get("prompt_length", 64) or 64)
        gtok = float(config.get("gen_tokens", 16) or 16)
        return round((bs * (plen + gtok)) / 320.0, 4)
    return 1.0


def characterize_workload(
    workload_type: str,
    workload_name: str,
    requested_vram_mb: int,
    config: dict[str, Any] | None = None,
    slo_ms: float | None = None,
    baseline_lookup: dict[str, float] | None = None,
) -> CharacterizedWorkload:
    """Create a structured characterization for an incoming or running workload."""
    wt = str(workload_type or "matrix").strip().lower()
    if wt not in WORKLOAD_PROFILES:
        wt = "matrix"
    profile = WORKLOAD_PROFILES[wt]
    cfg = dict(config or {})
    scale = _compute_work_scale(wt, cfg)

    baseline_p95: float | None = None
    baseline_source = "prior_estimate"
    if baseline_lookup:
        profile_key = f"{wt}:{scale:.2f}"
        if profile_key in baseline_lookup:
            baseline_p95 = float(baseline_lookup[profile_key])
            baseline_source = "measured_profile"
        elif wt in baseline_lookup:
            baseline_p95 = float(baseline_lookup[wt])
            baseline_source = "measured_type_mean"

    if baseline_p95 is None:
        baseline_p95 = float(profile["default_isolated_p95_ms"]) * (0.65 + 0.35 * min(2.0, scale))

    return CharacterizedWorkload(
        workload_type=wt,
        workload_name=str(workload_name or wt),
        category=profile["category"],
        category_code=int(profile["category_code"]),
        requested_vram_mb=int(requested_vram_mb),
        slo_ms=float(slo_ms) if slo_ms is not None else None,
        compute_intensity=float(profile["compute_intensity"]),
        memory_bw_intensity=float(profile["memory_bw_intensity"]),
        training_flag=int(profile["training_flag"]),
        work_scale=float(scale),
        isolated_baseline_p95_ms=round(baseline_p95, 4),
        baseline_source=baseline_source,
        config=cfg,
    )


def characterize_cluster_state(
    gpu: dict[str, Any],
    corunners: list[dict[str, Any]] | None = None,
    cluster_active_count: int = 0,
) -> dict[str, Any]:
    """Summarize candidate GPU telemetry and co-running workload contention context."""
    active = corunners or []
    corunner_vram = sum(int(c.get("vram_mb") or c.get("requested_vram_mb") or 0) for c in active)
    corunner_compute = 0.0
    corunner_membw = 0.0
    for c in active:
        cwt = str(c.get("workload_type") or "matrix").lower()
        p = WORKLOAD_PROFILES.get(cwt, WORKLOAD_PROFILES["matrix"])
        corunner_compute += float(p["compute_intensity"])
        corunner_membw += float(p["memory_bw_intensity"])

    total_mb = float(gpu.get("memory_total_mb") or 24570.0)
    free_mb = float(gpu.get("memory_free_mb") or 0.0)
    used_mb = float(gpu.get("memory_used_mb") or max(0.0, total_mb - free_mb))

    return {
        "gpu_index": int(gpu.get("index", 0)),
        "gpu_utilization_pct": float(gpu["utilization"]) if gpu.get("utilization") is not None else 0.0,
        "mem_utilization_pct": float(gpu["memory_utilization"]) if gpu.get("memory_utilization") is not None else 0.0,
        "telemetry_available": gpu.get("utilization") is not None and gpu.get("memory_free_mb") is not None,
        "vram_total_mb": total_mb,
        "vram_used_mb": used_mb,
        "vram_free_mb": free_mb,
        "vram_used_ratio": round(used_mb / max(1.0, total_mb), 4),
        "power_w": float(gpu["power_w"]) if gpu.get("power_w") is not None else 0.0,
        "temperature_c": float(gpu["temperature_c"]) if gpu.get("temperature_c") is not None else 0.0,
        "gpu_active_jobs": len(active),
        "concurrent_count_after_admit": len(active) + 1,
        "is_colocated": 1 if len(active) > 0 else 0,
        "corunner_vram_mb": corunner_vram,
        "corunner_compute_sum": round(corunner_compute, 4),
        "corunner_membw_sum": round(corunner_membw, 4),
        "cluster_active_count": int(cluster_active_count),
    }


def feature_names() -> list[str]:
    """Canonical ordered feature list shared across dataset collection, training, and inference."""
    return [
        "category_code",
        "is_matrix",
        "is_resnet",
        "is_mnist",
        "is_memory",
        "is_transformer_nlp",
        "is_llm",
        "compute_intensity",
        "memory_bw_intensity",
        "training_flag",
        "work_scale",
        "requested_vram_gb",
        "pre_gpu_util_pct",
        "pre_mem_util_pct",
        "pre_vram_used_ratio",
        "pre_vram_free_gb",
        "pre_power_w",
        "pre_temp_c",
        "concurrent_count",
        "is_colocated",
        "corunner_vram_gb",
        "corunner_compute_sum",
        "corunner_membw_sum",
        "combined_compute_pressure",
        "combined_membw_pressure",
        "cross_compute_membw",
        "vram_request_to_free_ratio",
        "gpu_index",
        "hist_gpu_util_pct",
        "hist_vram_pressure_ratio",
        "hist_power_w",
        "hist_temp_c",
        "hist_arrival_rate_hr",
        "hist_coloc_freq",
        "hist_interference_slowdown",
        "hist_availability_score",
    ]


def extract_feature_vector(
    workload: CharacterizedWorkload,
    gpu_state: dict[str, Any],
    history_summary: dict[str, Any] | None = None,
) -> list[float]:
    """Build deterministic numeric feature vector for interference prediction."""
    from scheduler.history import extract_historical_feature_vector

    wt = workload.workload_type
    req_gb = workload.requested_vram_mb / 1024.0
    free_mb = max(1.0, float(gpu_state.get("vram_free_mb") or 1.0))
    free_gb = free_mb / 1024.0
    conc = float(gpu_state.get("concurrent_count_after_admit", 1))
    cor_comp = float(gpu_state.get("corunner_compute_sum", 0.0))
    cor_mem = float(gpu_state.get("corunner_membw_sum", 0.0))
    hist_vec = extract_historical_feature_vector(history_summary)

    return [
        float(workload.category_code),
        1.0 if wt == "matrix" else 0.0,
        1.0 if wt == "resnet18" else 0.0,
        1.0 if wt == "mnist_training" else 0.0,
        1.0 if wt == "memory" else 0.0,
        1.0 if wt == "transformer_nlp" else 0.0,
        1.0 if wt == "llm_inference" else 0.0,
        float(workload.compute_intensity),
        float(workload.memory_bw_intensity),
        float(workload.training_flag),
        float(workload.work_scale),
        float(req_gb),
        float(gpu_state.get("gpu_utilization_pct", 0.0)),
        float(gpu_state.get("mem_utilization_pct", 0.0)),
        float(gpu_state.get("vram_used_ratio", 0.0)),
        float(free_gb),
        float(gpu_state.get("power_w", 0.0)),
        float(gpu_state.get("temperature_c", 0.0)),
        conc,
        float(gpu_state.get("is_colocated", 0)),
        float(gpu_state.get("corunner_vram_mb", 0.0)) / 1024.0,
        cor_comp,
        cor_mem,
        float(workload.compute_intensity) + cor_comp,
        float(workload.memory_bw_intensity) + cor_mem,
        float(workload.compute_intensity) * cor_mem + float(workload.memory_bw_intensity) * cor_comp,
        float(workload.requested_vram_mb) / free_mb,
        float(gpu_state.get("gpu_index", 0)),
        *hist_vec,
    ]

from __future__ import annotations

from typing import Any

SUPPORTED_POLICIES = (
    "k8s_default_resource",
    "gpu_availability_resource",
    "baseline_heuristic",
    "prediction_only",
    "uncertainty_aware",
)


def _historical_risk_penalty(candidate: dict[str, Any]) -> float:
    """Compute a small bounded [0, 0.25] historical risk tie-breaker/adjustment from 24h/7d/30d history."""
    risk = candidate.get("historical_risk_score")
    if risk is not None:
        return max(0.0, min(0.25, float(risk)))
    hist = candidate.get("historical_summary") or {}
    w = hist.get("weighted") or {}
    hist_sd = float(w.get("hist_interference_slowdown", 1.0))
    hist_avail = float(w.get("hist_availability_score", 1.0))
    hist_coloc = float(w.get("hist_coloc_freq", 0.0))
    raw = 0.08 * max(0.0, hist_sd - 1.0) + 0.06 * (1.0 - hist_avail) + 0.04 * hist_coloc
    return round(max(0.0, min(0.25, raw)), 5)


def evaluate_admission_and_placement(
    workload_name: str,
    requested_vram_mb: int,
    slo_ms: float | None,
    candidates: list[dict[str, Any]],
    policy: str = "uncertainty_aware",
    safety_reserve_mb: int = 512,
    allow_colocation: bool = False,
    telemetry_available: bool = True,
    telemetry_error: str | None = None,
) -> dict[str, Any]:
    """
    Decide ADMIT / QUEUE / REJECT / RECONSIDER_OTHER_GPU across candidate GPUs.

    Each entry in `candidates` is expected to contain:
      - gpu_index, gpu_name, vram_free_mb, gpu_utilization_pct, active_jobs
      - vram_feasible (bool), concurrency_feasible (bool)
      - isolated_p95_ms, predicted_slowdown, predicted_p95_ms
      - interval_lower_ms, interval_upper_ms, uncertainty_tier
    """
    pol = policy if policy in SUPPORTED_POLICIES else "uncertainty_aware"

    if not telemetry_available:
        return {
            "status": "ERROR",
            "admission_decision": "REJECT",
            "policy": pol,
            "gpu_index": None,
            "reason": telemetry_error or "GPU telemetry unavailable.",
            "slo_note": "Admission blocked: telemetry unavailable.",
            "candidates": [],
        }

    if not candidates:
        return {
            "status": "ERROR",
            "admission_decision": "REJECT",
            "policy": pol,
            "gpu_index": None,
            "reason": "No GPUs were detected.",
            "slo_note": "No GPUs available.",
            "candidates": [],
        }

    # Filter resource feasibility (VRAM + reserve, and 1-job-per-GPU unless colocation explicitly allowed)
    vram_ok = [c for c in candidates if c.get("vram_feasible")]
    if not vram_ok:
        return {
            "status": "QUEUED",
            "admission_decision": "QUEUE",
            "policy": pol,
            "gpu_index": None,
            "reason": (
                f"No GPU has the requested {requested_vram_mb} MiB plus a "
                f"{safety_reserve_mb} MiB safety reserve available."
            ),
            "slo_note": "Queued due to insufficient free VRAM across cluster.",
            "candidates": candidates,
        }

    eligible = [
        c for c in vram_ok
        if allow_colocation or c.get("concurrency_feasible", True)
    ]

    if not eligible:
        return {
            "status": "QUEUED",
            "admission_decision": "QUEUE",
            "policy": pol,
            "gpu_index": None,
            "reason": (
                "All GPUs with sufficient free VRAM are currently occupied by active "
                "application-managed workloads (one_active_job_per_physical_gpu)."
            ),
            "slo_note": "Queued for automatic FIFO re-evaluation when a GPU frees.",
            "candidates": candidates,
        }

    # 1. Non-ML resource-based baselines (Kubernetes default, GPU availability, heuristic)
    if pol in ("k8s_default_resource", "gpu_availability_resource", "baseline_heuristic"):
        if pol == "k8s_default_resource":
            # Kubernetes default resource-based scheduling: least-allocated VRAM / NodeResourcesFit
            selected = min(
                eligible,
                key=lambda c: (
                    -(c.get("vram_free_mb") or 0),
                    int(c.get("gpu_index", 0)),
                ),
            )
            reason_txt = (
                f"Kubernetes default resource scheduler selected GPU {selected['gpu_index']} "
                f"({selected['vram_free_mb']:,} MiB free, NodeResourcesFit)."
            )
            slo_txt = (
                "SLO recorded; default resource scheduling does not model GPU interference or SLO risk."
                if slo_ms is not None else "No latency SLO supplied."
            )
        elif pol == "gpu_availability_resource":
            selected = min(
                eligible,
                key=lambda c: (
                    c.get("active_jobs", 0),
                    c["gpu_utilization_pct"] if c.get("gpu_utilization_pct") is not None else 100.0,
                    -(c.get("vram_free_mb") or 0),
                ),
            )
            reason_txt = (
                f"GPU availability scheduler selected GPU {selected['gpu_index']} "
                f"({selected['gpu_utilization_pct']}% util, {selected['vram_free_mb']:,} MiB free)."
            )
            slo_txt = (
                "SLO recorded; availability scheduling ignores interference and conformal bounds."
                if slo_ms is not None else "No latency SLO supplied."
            )
        else:
            selected = min(
                eligible,
                key=lambda c: (
                    c["gpu_utilization_pct"] if c.get("gpu_utilization_pct") is not None else 100.0,
                    -(c.get("vram_free_mb") or 0),
                ),
            )
            reason_txt = (
                f"Baseline heuristic selected GPU {selected['gpu_index']} "
                f"({selected['vram_free_mb']:,} MiB free, {selected['gpu_utilization_pct']}% util)."
            )
            slo_txt = (
                "SLO recorded; baseline heuristic does not enforce predictive SLO admission."
                if slo_ms is not None else "No latency SLO supplied."
            )
        return {
            "status": "PLACEMENT_RECOMMENDED",
            "admission_decision": "ADMIT",
            "policy": pol,
            "gpu_index": selected["gpu_index"],
            "gpu_name": selected.get("gpu_name"),
            "available_vram_mb": selected.get("vram_free_mb"),
            "gpu_utilization": selected.get("gpu_utilization_pct"),
            "predicted_slowdown": selected.get("predicted_slowdown"),
            "predicted_p95_ms": selected.get("predicted_p95_ms"),
            "interval_lower_ms": selected.get("interval_lower_ms"),
            "interval_upper_ms": selected.get("interval_upper_ms"),
            "uncertainty_tier": selected.get("uncertainty_tier"),
            "historical_risk_score": selected.get("historical_risk_score"),
            "historical_summary": selected.get("historical_summary"),
            "reason": reason_txt,
            "slo_note": slo_txt,
            "candidates": candidates,
        }

    # 2. Prediction-only vs Uncertainty-aware (+ Historical Telemetry) admission & placement
    metric_key = "interval_upper_ms" if pol == "uncertainty_aware" else "predicted_p95_ms"

    def rank_key(c: dict[str, Any]):
        pred_metric = c.get(metric_key)
        if pred_metric is None:
            pred_metric = c.get("isolated_p95_ms") or 1e9
        tier_penalty = {"LOW": 0, "MODERATE": 1, "HIGH": 2}.get(str(c.get("uncertainty_tier")), 1)
        hist_penalty = _historical_risk_penalty(c) if pol == "uncertainty_aware" else 0.0
        # Incorporate historical telemetry risk into effective upper bound ordering
        effective_metric = float(pred_metric) * (1.0 + 0.25 * hist_penalty)
        return (
            0 if c.get("active_jobs", 0) == 0 else 1,
            effective_metric,
            tier_penalty if pol == "uncertainty_aware" else 0,
            hist_penalty,
            c["gpu_utilization_pct"] if c.get("gpu_utilization_pct") is not None else 100.0,
            -(c.get("vram_free_mb") or 0),
        )

    ranked = sorted(eligible, key=rank_key)
    best = ranked[0]

    # Check if SLO is provided and enforceable
    if slo_ms is not None:
        slo_passing = [
            c for c in ranked
            if c.get(metric_key) is not None and float(c[metric_key]) <= float(slo_ms)
        ]

        if not slo_passing:
            # Queue only if ALL eligible GPUs are currently occupied by co-runners and waiting for an idle GPU could satisfy SLO
            best_iso = min(
                (float(c.get("isolated_p95_ms") or 1e9) for c in vram_ok),
                default=1e9,
            )
            all_busy_coloc = all(c.get("active_jobs", 0) > 0 for c in ranked)

            if all_busy_coloc and best_iso <= float(slo_ms):
                return {
                    "status": "QUEUED",
                    "admission_decision": "QUEUE",
                    "policy": pol,
                    "gpu_index": None,
                    "predicted_slowdown": best.get("predicted_slowdown"),
                    "predicted_p95_ms": best.get("predicted_p95_ms"),
                    "interval_lower_ms": best.get("interval_lower_ms"),
                    "interval_upper_ms": best.get("interval_upper_ms"),
                    "uncertainty_tier": best.get("uncertainty_tier"),
                    "reason": (
                        f"Conservative {pol} queued '{workload_name}': best candidate GPU "
                        f"{best['gpu_index']} has {metric_key}={best.get(metric_key)} ms > SLO {slo_ms} ms "
                        f"under co-location, while isolated baseline is {best_iso:.2f} ms."
                    ),
                    "slo_note": f"Deferred to queue to avoid SLO violation (target <= {slo_ms} ms).",
                    "candidates": candidates,
                }

            return {
                "status": "REJECTED",
                "admission_decision": "REJECT",
                "policy": pol,
                "gpu_index": None,
                "predicted_slowdown": best.get("predicted_slowdown"),
                "predicted_p95_ms": best.get("predicted_p95_ms"),
                "interval_lower_ms": best.get("interval_lower_ms"),
                "interval_upper_ms": best.get("interval_upper_ms"),
                "uncertainty_tier": best.get("uncertainty_tier"),
                "reason": (
                    f"Admission rejected by {pol}: best candidate GPU {best['gpu_index']} "
                    f"{metric_key}={best.get(metric_key)} ms exceeds latency SLO {slo_ms} ms "
                    f"(uncertainty={best.get('uncertainty_tier')})."
                ),
                "slo_note": f"Rejected: predicted bound exceeds {slo_ms} ms SLO.",
                "candidates": candidates,
            }

        # Check if highest-util/lowest-idx GPU failed SLO and we reconsidered another GPU
        chosen = slo_passing[0]
        naive_first = min(
            eligible,
            key=lambda c: (
                c["gpu_utilization_pct"] if c.get("gpu_utilization_pct") is not None else 100.0,
                -(c.get("vram_free_mb") or 0),
            ),
        )
        reconsidered = chosen["gpu_index"] != naive_first["gpu_index"]
        decision_tag = "RECONSIDER_OTHER_GPU" if reconsidered else "ADMIT"

        # Conservative caution when uncertainty is HIGH even if point estimate passes
        if pol == "uncertainty_aware" and chosen.get("uncertainty_tier") == "HIGH" and chosen.get("active_jobs", 0) > 0:
            return {
                "status": "QUEUED",
                "admission_decision": "QUEUE",
                "policy": pol,
                "gpu_index": None,
                "predicted_slowdown": chosen.get("predicted_slowdown"),
                "predicted_p95_ms": chosen.get("predicted_p95_ms"),
                "interval_lower_ms": chosen.get("interval_lower_ms"),
                "interval_upper_ms": chosen.get("interval_upper_ms"),
                "uncertainty_tier": chosen.get("uncertainty_tier"),
                "reason": (
                    f"Conservative uncertainty-aware queue: GPU {chosen['gpu_index']} has HIGH "
                    f"prediction uncertainty under co-location (interval [{chosen.get('interval_lower_ms')}, "
                    f"{chosen.get('interval_upper_ms')}] ms); waiting for isolated slot."
                ),
                "slo_note": "Deferred due to HIGH co-location uncertainty.",
                "candidates": candidates,
            }

        return {
            "status": "PLACEMENT_RECOMMENDED",
            "admission_decision": decision_tag,
            "policy": pol,
            "gpu_index": chosen["gpu_index"],
            "gpu_name": chosen.get("gpu_name"),
            "available_vram_mb": chosen.get("vram_free_mb"),
            "gpu_utilization": chosen.get("gpu_utilization_pct"),
            "predicted_slowdown": chosen.get("predicted_slowdown"),
            "predicted_p95_ms": chosen.get("predicted_p95_ms"),
            "interval_lower_ms": chosen.get("interval_lower_ms"),
            "interval_upper_ms": chosen.get("interval_upper_ms"),
            "uncertainty_tier": chosen.get("uncertainty_tier"),
            "historical_risk_score": chosen.get("historical_risk_score"),
            "historical_summary": chosen.get("historical_summary"),
            "reason": (
                f"{pol} admitted '{workload_name}' on GPU {chosen['gpu_index']} "
                f"({'reconsidered over GPU ' + str(naive_first['gpu_index']) if reconsidered else 'optimal candidate'}): "
                f"pred p95={chosen.get('predicted_p95_ms')} ms, "
                f"90% CI=[{chosen.get('interval_lower_ms')}, {chosen.get('interval_upper_ms')}] ms "
                f"(uncertainty={chosen.get('uncertainty_tier')}, hist_risk={_historical_risk_penalty(chosen):.3f}, SLO={slo_ms} ms)."
            ),
            "slo_note": f"Satisfies {slo_ms} ms SLO under {pol} ({metric_key}={chosen.get(metric_key)} ms).",
            "candidates": candidates,
        }

    # No SLO supplied -> pick best ranked candidate and still attach full prediction & uncertainty
    chosen = best
    return {
        "status": "PLACEMENT_RECOMMENDED",
        "admission_decision": "ADMIT",
        "policy": pol,
        "gpu_index": chosen["gpu_index"],
        "gpu_name": chosen.get("gpu_name"),
        "available_vram_mb": chosen.get("vram_free_mb"),
        "gpu_utilization": chosen.get("gpu_utilization_pct"),
        "predicted_slowdown": chosen.get("predicted_slowdown"),
        "predicted_p95_ms": chosen.get("predicted_p95_ms"),
        "interval_lower_ms": chosen.get("interval_lower_ms"),
        "interval_upper_ms": chosen.get("interval_upper_ms"),
        "uncertainty_tier": chosen.get("uncertainty_tier"),
        "historical_risk_score": chosen.get("historical_risk_score"),
        "historical_summary": chosen.get("historical_summary"),
        "reason": (
            f"{pol} placed '{workload_name}' on GPU {chosen['gpu_index']} "
            f"({chosen['vram_free_mb']:,} MiB free, {chosen['gpu_utilization_pct']}% util): "
            f"pred p95={chosen.get('predicted_p95_ms')} ms, "
            f"90% CI=[{chosen.get('interval_lower_ms')}, {chosen.get('interval_upper_ms')}] ms "
            f"(uncertainty={chosen.get('uncertainty_tier')}, hist_risk={_historical_risk_penalty(chosen):.3f})."
        ),
        "slo_note": "No latency SLO supplied; interference prediction, historical telemetry, and uncertainty reported.",
        "candidates": candidates,
    }

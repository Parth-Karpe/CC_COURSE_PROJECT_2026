from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.collect_cc_dataset import (  # noqa: E402
    DATA_DIR,
    META_DIR,
    PROCESSED_DIR,
    PROFILES,
    RAW_DIR,
    _now_iso,
    _run_scenario,
    query_gpus,
)
from scheduler.characterization import (  # noqa: E402
    characterize_cluster_state,
    characterize_workload,
    extract_feature_vector,
    feature_names,
)
from scheduler.history import HistoricalTelemetryStore  # noqa: E402

# Extend PROFILES cleanly with bounded ~2-3s Transformer NLP & LLM Inference profiles
AI_PROFILES: dict[str, dict[str, Any]] = {
    "nlp_light": {
        "workload_type": "transformer_nlp",
        "config": {
            "batch_size": 8,
            "sequence_length": 128,
            "hidden_dim": 512,
            "num_layers": 6,
            "iterations": 250,
            "requested_vram_mb": 1536,
        },
    },
    "nlp_heavy": {
        "workload_type": "transformer_nlp",
        "config": {
            "batch_size": 16,
            "sequence_length": 256,
            "hidden_dim": 512,
            "num_layers": 6,
            "iterations": 160,
            "requested_vram_mb": 2560,
        },
    },
    "llm_light": {
        "workload_type": "llm_inference",
        "config": {
            "batch_size": 2,
            "prompt_length": 64,
            "gen_tokens": 12,
            "hidden_dim": 512,
            "num_layers": 6,
            "iterations": 80,
            "requested_vram_mb": 1536,
        },
    },
    "llm_heavy": {
        "workload_type": "llm_inference",
        "config": {
            "batch_size": 4,
            "prompt_length": 128,
            "gen_tokens": 16,
            "hidden_dim": 512,
            "num_layers": 6,
            "iterations": 60,
            "requested_vram_mb": 2560,
        },
    },
}

PROFILES.update(AI_PROFILES)


def build_ai_incremental_plan(trials: int = 2, seed: int = 101) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    plan: list[dict[str, Any]] = []

    # 1. Isolated baselines on GPU 0 and GPU 1 for all 4 new AI profiles
    for prof_id in AI_PROFILES:
        for gpu_id in (0, 1):
            plan.append({
                "scenario_id": f"iso_{prof_id}_g{gpu_id}",
                "regime": "isolated",
                "tasks": [{"profile_id": prof_id, "gpu_id": gpu_id}],
            })

    # 2. Simultaneous co-location with compute, memory-BW, vision, and each other
    colo_pairs = [
        ("nlp_heavy", "matrix_heavy", 0),
        ("nlp_light", "mem_heavy", 1),
        ("llm_heavy", "matrix_heavy", 1),
        ("llm_light", "mem_heavy", 0),
        ("nlp_heavy", "llm_light", 0),
        ("llm_heavy", "resnet_heavy", 1),
        ("nlp_light", "mnist_heavy", 0),
    ]
    for a, b, g in colo_pairs:
        plan.append({
            "scenario_id": f"colo_{a}__{b}_g{g}",
            "regime": "colocated_2way",
            "tasks": [
                {"profile_id": a, "gpu_id": g, "delay_s": 0.0},
                {"profile_id": b, "gpu_id": g, "delay_s": 0.0},
            ],
        })

    # 3. Staggered co-location (aggressor warms GPU before victim starts)
    staggered = [
        ("matrix_heavy", "nlp_heavy", 0),
        ("mem_heavy", "llm_light", 1),
        ("llm_heavy", "nlp_light", 0),
    ]
    for agg, vic, g in staggered:
        plan.append({
            "scenario_id": f"stag_{agg}__{vic}_g{g}",
            "regime": "colocated_staggered",
            "tasks": [
                {"profile_id": agg, "gpu_id": g, "delay_s": 0.0, "duration_override": 5},
                {"profile_id": vic, "gpu_id": g, "delay_s": 0.8},
            ],
        })

    # 4. Distributed across both GPUs
    for a, b in [("nlp_heavy", "llm_heavy"), ("llm_light", "resnet_heavy")]:
        plan.append({
            "scenario_id": f"dist_{a}__{b}",
            "regime": "distributed",
            "tasks": [
                {"profile_id": a, "gpu_id": 0, "delay_s": 0.0},
                {"profile_id": b, "gpu_id": 1, "delay_s": 0.0},
            ],
        })

    expanded: list[dict[str, Any]] = []
    for t in range(1, trials + 1):
        items = [dict(x, trial_id=t) for x in plan]
        rng.shuffle(items)
        expanded.extend(items)
    return expanded


def rebuild_processed_dataset_with_history(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild processed dataset with 36 causal features (workload + pre-launch + 24h/7d/30d history)."""
    iso_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in raw_rows:
        if r["regime"] == "isolated":
            iso_groups.setdefault((r["profile_id"], int(r["gpu_id"])), []).append(r)

    iso_stats: dict[tuple[str, int], dict[str, float]] = {}
    for key, grp in iso_groups.items():
        iso_stats[key] = {
            "p50": sum(float(x["latency_p50_ms"]) for x in grp) / len(grp),
            "p95": sum(float(x["latency_p95_ms"]) for x in grp) / len(grp),
            "p99": sum(float(x["latency_p99_ms"]) for x in grp) / len(grp),
            "thr": sum(float(x["throughput"]) for x in grp) / len(grp),
        }

    by_scenario_trial: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in raw_rows:
        by_scenario_trial.setdefault((r["scenario_id"], int(r["trial_id"])), []).append(r)

    history_store = HistoricalTelemetryStore(root_dir=ROOT_DIR)
    f_names = feature_names()
    processed: list[dict[str, Any]] = []

    for r in raw_rows:
        base = iso_stats.get((r["profile_id"], int(r["gpu_id"])))
        if not base:
            continue
        siblings = [
            s for s in by_scenario_trial[(r["scenario_id"], int(r["trial_id"]))]
            if s["job_id"] != r["job_id"] and int(s["gpu_id"]) == int(r["gpu_id"])
        ]
        corunners = [
            {"workload_type": s["workload_type"], "requested_vram_mb": int(s["requested_vram_mb"])}
            for s in siblings
        ]
        cfg = json.loads(r["config_json"])
        cw = characterize_workload(
            workload_type=r["workload_type"],
            workload_name=r["profile_id"],
            requested_vram_mb=int(r["requested_vram_mb"]),
            config=cfg,
        )
        cw.isolated_baseline_p95_ms = round(base["p95"], 5)
        cw.baseline_source = "measured_profile"

        gpu_dict = {
            "index": int(r["gpu_id"]),
            "utilization": float(r["pre_gpu_util_pct"]) if r.get("pre_gpu_util_pct") not in ("", None) else 0.0,
            "memory_utilization": float(r["pre_mem_util_pct"]) if r.get("pre_mem_util_pct") not in ("", None) else 0.0,
            "memory_total_mb": float(r["pre_vram_total_mb"]),
            "memory_used_mb": float(r["pre_vram_used_mb"]),
            "memory_free_mb": float(r["pre_vram_free_mb"]),
            "power_w": float(r["pre_power_w"]) if r.get("pre_power_w") not in ("", None) else 0.0,
            "temperature_c": float(r["pre_temp_c"]) if r.get("pre_temp_c") not in ("", None) else 35.0,
        }
        gpu_state = characterize_cluster_state(
            gpu_dict, corunners=corunners, cluster_active_count=max(0, int(r["cluster_active_count"]) - 1)
        )
        hist_summary = history_store.extract_gpu_history(
            gpu_index=int(r["gpu_id"]),
            as_of=r["timestamp"],
        )
        vec = extract_feature_vector(cw, gpu_state, history_summary=hist_summary)

        p95 = float(r["latency_p95_ms"])
        p99 = float(r["latency_p99_ms"])
        thr = float(r["throughput"])
        p95_slowdown = p95 / max(1e-6, base["p95"])
        p99_slowdown = p99 / max(1e-6, base["p99"])
        thr_retention = thr / max(1e-6, base["thr"])

        row_out = {
            "job_id": r["job_id"],
            "scenario_id": r["scenario_id"],
            "regime": r["regime"],
            "trial_id": r["trial_id"],
            "profile_id": r["profile_id"],
            "workload_type": r["workload_type"],
            "gpu_id": r["gpu_id"],
            "delay_s": r["delay_s"],
            "isolated_p50_ms": round(base["p50"], 5),
            "isolated_p95_ms": round(base["p95"], 5),
            "isolated_p99_ms": round(base["p99"], 5),
            "isolated_throughput": round(base["thr"], 3),
            "observed_p50_ms": r["latency_p50_ms"],
            "observed_p95_ms": p95,
            "observed_p99_ms": p99,
            "observed_throughput": thr,
            "peak_allocated_vram_mb": r["peak_allocated_vram_mb"],
            "execution_duration_s": r["execution_duration_s"],
            "p95_slowdown_ratio": round(p95_slowdown, 5),
            "p99_slowdown_ratio": round(p99_slowdown, 5),
            "throughput_retention": round(thr_retention, 5),
        }
        for name, val in zip(f_names, vec):
            row_out[f"feat_{name}"] = round(float(val), 5)
        processed.append(row_out)

    return processed


def main() -> int:
    parser = argparse.ArgumentParser(description="Incrementally collect real GPU runs for Transformer NLP & LLM Inference.")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--rebuild-only", action="store_true")
    args = parser.parse_args()

    raw_path = RAW_DIR / "cc_runs.csv"
    tel_path = RAW_DIR / "cc_telemetry.csv"
    proc_path = PROCESSED_DIR / "cc_dataset.csv"
    meta_path = META_DIR / "dataset_manifest.json"
    backups_dir = ROOT_DIR / "backups"
    backups_dir.mkdir(exist_ok=True)

    # Preserve originals safely before appending
    for src, bname in [
        (raw_path, "cc_runs.v1.csv"),
        (tel_path, "cc_telemetry.v1.csv"),
        (proc_path, "cc_dataset.v1.csv"),
        (ROOT_DIR / "models" / "interference_model.json", "interference_model.v1.json"),
    ]:
        dst = backups_dir / bname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    existing_raw: list[dict[str, Any]] = []
    if raw_path.is_file():
        with raw_path.open("r", newline="", encoding="utf-8") as fh:
            existing_raw = list(csv.DictReader(fh))

    existing_tel: list[dict[str, Any]] = []
    if tel_path.is_file():
        with tel_path.open("r", newline="", encoding="utf-8") as fh:
            existing_tel = list(csv.DictReader(fh))

    if not args.rebuild_only:
        gpus = query_gpus()
        if len(gpus) < 2:
            raise SystemExit("Both physical GPUs must be visible.")

        plan = build_ai_incremental_plan(trials=args.trials, seed=args.seed)
        print(f"Collecting real GPU data for Transformer NLP & LLM Inference: {len(plan)} scenarios ({args.trials} trials)")
        new_raw: list[dict[str, Any]] = []
        new_tel: list[dict[str, Any]] = []
        hist_store = HistoricalTelemetryStore(root_dir=ROOT_DIR)

        for i, item in enumerate(plan, start=1):
            print(f"[{i}/{len(plan)}] {item['scenario_id']} (trial {item['trial_id']}, {item['regime']})")
            rows = _run_scenario(
                scenario_id=item["scenario_id"],
                regime=item["regime"],
                trial_id=item["trial_id"],
                tasks=item["tasks"],
                telemetry_rows=new_tel,
            )
            new_raw.extend(rows)
            # Also record live telemetry snapshot into live_telemetry_history.csv so 24h window is populated
            snap = query_gpus()
            hist_store.record_live_telemetry(list(snap.values()))
            time.sleep(0.3)

        all_raw = existing_raw + new_raw
        all_tel = existing_tel + new_tel
        if all_raw:
            with raw_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_raw[0].keys()))
                w.writeheader()
                w.writerows(all_raw)
        if all_tel:
            with tel_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_tel[0].keys()))
                w.writeheader()
                w.writerows(all_tel)
    else:
        all_raw = existing_raw
        all_tel = existing_tel

    processed_rows = rebuild_processed_dataset_with_history(all_raw)
    if processed_rows:
        with proc_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(processed_rows[0].keys()))
            w.writeheader()
            w.writerows(processed_rows)

    manifest = {
        "created_at": _now_iso(),
        "seed": args.seed,
        "trials": args.trials,
        "gpus": query_gpus(),
        "profiles": PROFILES,
        "feature_names": feature_names(),
        "counts": {
            "raw_runs": len(all_raw),
            "telemetry_samples": len(all_tel),
            "processed_rows": len(processed_rows),
        },
        "files": {
            "raw_runs": str(raw_path.relative_to(ROOT_DIR)),
            "raw_telemetry": str(tel_path.relative_to(ROOT_DIR)),
            "processed_dataset": str(proc_path.relative_to(ROOT_DIR)),
        },
    }
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Rebuild complete: {len(all_raw)} raw runs, {len(processed_rows)} processed rows, {len(feature_names())} features.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

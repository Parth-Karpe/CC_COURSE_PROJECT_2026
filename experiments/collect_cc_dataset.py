from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scheduler.characterization import (  # noqa: E402
    characterize_cluster_state,
    characterize_workload,
    extract_feature_vector,
    feature_names,
)
from workloads.registry import get_workload_class  # noqa: E402

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
META_DIR = DATA_DIR / "metadata"

NVIDIA_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,utilization.gpu,utilization.memory,"
    "memory.total,memory.used,memory.free,power.draw,temperature.gpu",
    "--format=csv,noheader,nounits",
]

# Bounded ~3-4.5s profiles across all 4 locally available workload types.
PROFILES: dict[str, dict[str, Any]] = {
    "matrix_med": {
        "workload_type": "matrix",
        "config": {"matrix_dim": 2048, "duration_seconds": 4, "iterations": 100000, "requested_vram_mb": 512},
    },
    "matrix_heavy": {
        "workload_type": "matrix",
        "config": {"matrix_dim": 4096, "duration_seconds": 4, "iterations": 100000, "requested_vram_mb": 2048},
    },
    "resnet_light": {
        "workload_type": "resnet18",
        "config": {"batch_size": 24, "iterations": 450, "image_source": "sample", "requested_vram_mb": 1024},
    },
    "resnet_heavy": {
        "workload_type": "resnet18",
        "config": {"batch_size": 48, "iterations": 400, "image_source": "sample", "requested_vram_mb": 2048},
    },
    "mnist_light": {
        "workload_type": "mnist_training",
        "config": {"batch_size": 32, "epochs": 18, "learning_rate": 0.001, "requested_vram_mb": 1024},
    },
    "mnist_heavy": {
        "workload_type": "mnist_training",
        "config": {"batch_size": 24, "epochs": 20, "learning_rate": 0.001, "requested_vram_mb": 1536},
    },
    "mem_light": {
        "workload_type": "memory",
        "config": {"tensor_size_mb": 512, "num_tensors": 2, "iterations": 320, "requested_vram_mb": 1280},
    },
    "mem_heavy": {
        "workload_type": "memory",
        "config": {"tensor_size_mb": 1024, "num_tensors": 3, "iterations": 170, "requested_vram_mb": 3328},
    },
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _num(val: str, cast=float):
    s = (val or "").strip()
    if s.upper() in ("", "N/A", "[N/A]"):
        return None
    try:
        return cast(float(s))
    except (ValueError, TypeError):
        return None


def query_gpus() -> dict[int, dict[str, Any]]:
    res = subprocess.run(NVIDIA_QUERY, capture_output=True, text=True, timeout=5)
    if res.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {res.stderr.strip()}")
    gpus: dict[int, dict[str, Any]] = {}
    for row in csv.reader(res.stdout.splitlines()):
        if len(row) < 9:
            continue
        idx = _num(row[0], int)
        if idx is None:
            continue
        gpus[idx] = {
            "index": idx,
            "name": row[1].strip(),
            "utilization": _num(row[2]),
            "memory_utilization": _num(row[3]),
            "memory_total_mb": _num(row[4], int),
            "memory_used_mb": _num(row[5], int),
            "memory_free_mb": _num(row[6], int),
            "power_w": _num(row[7]),
            "temperature_c": _num(row[8], int),
        }
    return gpus


def _spawn_worker(job_id: str, profile_id: str, gpu_id: int, duration_override: int | None = None):
    prof = PROFILES[profile_id]
    wt = prof["workload_type"]
    cfg = dict(prof["config"])
    if duration_override is not None and wt == "matrix":
        cfg["duration_seconds"] = duration_override
    cls = get_workload_class(wt)
    inst = cls()
    validated = inst.validate_config(cfg)
    est = inst.estimate_requirements(validated)

    tmp_dir = Path(tempfile.gettempdir())
    cfg_path = tmp_dir / f"cc-{job_id}-cfg.json"
    res_path = tmp_dir / f"cc-{job_id}-res.json"
    log_path = tmp_dir / f"cc-{job_id}.log"
    cfg_path.write_text(json.dumps(validated), encoding="utf-8")
    if res_path.exists():
        res_path.unlink()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT_DIR) + (f":{pp}" if pp else "")

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [
                sys.executable, "-u", "-m", "workloads.runner",
                "--job-id", job_id,
                "--workload-type", wt,
                "--config-file", str(cfg_path),
                "--result-file", str(res_path),
            ],
            cwd=str(ROOT_DIR),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    return {
        "job_id": job_id,
        "profile_id": profile_id,
        "workload_type": wt,
        "config": validated,
        "requested_vram_mb": int(est["requested_vram_mb"]),
        "gpu_id": gpu_id,
        "process": proc,
        "res_path": res_path,
        "cfg_path": cfg_path,
        "log_path": log_path,
    }


def _run_scenario(
    scenario_id: str,
    regime: str,
    trial_id: int,
    tasks: list[dict[str, Any]],
    telemetry_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Execute one bounded scenario (isolated, colocated, staggered, or distributed)."""
    gpu_snapshot_0 = query_gpus()
    launched: list[dict[str, Any]] = []
    stop_event = threading.Event()
    scenario_samples: dict[int, list[dict[str, Any]]] = {}

    def poll_loop():
        while not stop_event.is_set():
            try:
                snap = query_gpus()
                ts = _now_iso()
                for gidx, gdata in snap.items():
                    sample = {
                        "timestamp": ts,
                        "scenario_id": scenario_id,
                        "regime": regime,
                        "trial_id": trial_id,
                        "gpu_index": gidx,
                        "utilization_pct": gdata["utilization"],
                        "mem_utilization_pct": gdata["memory_utilization"],
                        "memory_used_mb": gdata["memory_used_mb"],
                        "memory_free_mb": gdata["memory_free_mb"],
                        "power_w": gdata["power_w"],
                        "temperature_c": gdata["temperature_c"],
                    }
                    telemetry_rows.append(sample)
                    scenario_samples.setdefault(gidx, []).append(sample)
            except Exception:
                pass
            stop_event.wait(0.5)

    poller = threading.Thread(target=poll_loop, daemon=True)
    poller.start()

    try:
        # Sort by delay_s so staggered jobs capture live co-runner GPU telemetry before launch
        ordered_tasks = sorted(tasks, key=lambda t: t.get("delay_s", 0.0))
        t0 = time.monotonic()
        active_corunners_by_gpu: dict[int, list[dict[str, Any]]] = {}

        for idx, t in enumerate(ordered_tasks):
            delay = float(t.get("delay_s", 0.0))
            wait_needed = delay - (time.monotonic() - t0)
            if wait_needed > 0:
                time.sleep(wait_needed)

            pre_snap = query_gpus() if delay > 0 else gpu_snapshot_0
            gpu_id = int(t["gpu_id"])
            job_id = f"{scenario_id}_t{trial_id}_{idx}"

            # Corunners known at scheduling time (either already running or co-dispatched in batch)
            corunners = [
                {
                    "workload_type": PROFILES[o["profile_id"]]["workload_type"],
                    "requested_vram_mb": PROFILES[o["profile_id"]]["config"]["requested_vram_mb"],
                }
                for j, o in enumerate(ordered_tasks)
                if j != idx and int(o["gpu_id"]) == gpu_id
            ]
            cluster_active = len(ordered_tasks) - 1

            meta = _spawn_worker(job_id, t["profile_id"], gpu_id, t.get("duration_override"))
            meta["pre_gpu"] = pre_snap[gpu_id]
            meta["corunners"] = corunners
            meta["cluster_active"] = cluster_active
            meta["delay_s"] = delay
            launched.append(meta)
            active_corunners_by_gpu.setdefault(gpu_id, []).append(meta)

        for item in launched:
            rc = item["process"].wait(timeout=90)
            item["return_code"] = rc
    finally:
        stop_event.set()
        poller.join(timeout=3)

    rows: list[dict[str, Any]] = []
    for item in launched:
        res_file = item["res_path"]
        if not res_file.is_file():
            log_tail = item["log_path"].read_text(errors="replace")[-800:] if item["log_path"].is_file() else ""
            raise RuntimeError(f"Missing result file for {item['job_id']} (rc={item.get('return_code')}):\n{log_tail}")
        parsed = json.loads(res_file.read_text(encoding="utf-8"))
        if parsed.get("status") != "COMPLETED":
            raise RuntimeError(f"Job {item['job_id']} failed: {parsed.get('error')}")
        metrics = parsed["metrics"]
        gidx = item["gpu_id"]
        samples = scenario_samples.get(gidx, [])
        utils = [s["utilization_pct"] for s in samples if s["utilization_pct"] is not None]
        mutils = [s["mem_utilization_pct"] for s in samples if s["mem_utilization_pct"] is not None]
        vrams = [s["memory_used_mb"] for s in samples if s["memory_used_mb"] is not None]
        pows = [s["power_w"] for s in samples if s["power_w"] is not None]
        temps = [s["temperature_c"] for s in samples if s["temperature_c"] is not None]

        pre = item["pre_gpu"]
        corunners = item["corunners"]
        rows.append({
            "timestamp": _now_iso(),
            "scenario_id": scenario_id,
            "regime": regime,
            "trial_id": trial_id,
            "job_id": item["job_id"],
            "profile_id": item["profile_id"],
            "workload_type": item["workload_type"],
            "gpu_id": gidx,
            "gpu_name": parsed.get("gpu_name", pre.get("name", "")),
            "delay_s": item["delay_s"],
            "concurrent_count": len(corunners) + 1,
            "cluster_active_count": item["cluster_active"] + 1,
            "corunner_types": "+".join(sorted(c["workload_type"] for c in corunners)) or "none",
            "corunner_vram_mb": sum(c["requested_vram_mb"] for c in corunners),
            "requested_vram_mb": item["requested_vram_mb"],
            "config_json": json.dumps(item["config"], separators=(",", ":")),
            "pre_gpu_util_pct": pre["utilization"],
            "pre_mem_util_pct": pre["memory_utilization"],
            "pre_vram_used_mb": pre["memory_used_mb"],
            "pre_vram_free_mb": pre["memory_free_mb"],
            "pre_vram_total_mb": pre["memory_total_mb"],
            "pre_power_w": pre["power_w"],
            "pre_temp_c": pre["temperature_c"],
            "during_mean_gpu_util_pct": round(sum(utils) / len(utils), 2) if utils else None,
            "during_mean_mem_util_pct": round(sum(mutils) / len(mutils), 2) if mutils else None,
            "during_max_vram_used_mb": max(vrams) if vrams else None,
            "during_mean_power_w": round(sum(pows) / len(pows), 2) if pows else None,
            "during_max_temp_c": max(temps) if temps else None,
            "execution_duration_s": metrics["execution_duration_s"],
            "mean_latency_ms": metrics["mean_latency_ms"],
            "latency_p50_ms": metrics["latency_p50_ms"],
            "latency_p95_ms": metrics["latency_p95_ms"],
            "latency_p99_ms": metrics.get("latency_p99_ms"),
            "throughput": metrics["throughput"],
            "throughput_unit": metrics["throughput_unit"],
            "peak_allocated_vram_mb": metrics["peak_allocated_vram_mb"],
        })

        # Clean up temporary runner scratch files
        for p in (item["cfg_path"], item["res_path"], item["log_path"]):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    return rows


def build_experiment_plan(trials: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    plan: list[dict[str, Any]] = []

    # 1. Isolated baselines on GPU 0 and GPU 1
    for prof_id in PROFILES:
        for gpu_id in (0, 1):
            plan.append({
                "scenario_id": f"iso_{prof_id}_g{gpu_id}",
                "regime": "isolated",
                "tasks": [{"profile_id": prof_id, "gpu_id": gpu_id}],
            })

    # 2. Simultaneous co-location across same-type & heterogeneous pairs (GPU 0 & GPU 1)
    colo_pairs = [
        ("matrix_heavy", "matrix_heavy", 0),
        ("matrix_heavy", "mem_heavy", 1),
        ("matrix_heavy", "resnet_heavy", 0),
        ("matrix_med", "mnist_heavy", 1),
        ("resnet_heavy", "resnet_light", 0),
        ("resnet_heavy", "mem_heavy", 1),
        ("resnet_light", "mnist_light", 0),
        ("mnist_heavy", "mem_light", 1),
        ("mem_heavy", "mem_light", 0),
        ("matrix_med", "mem_light", 1),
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

    # 3. Staggered co-location: victim arrives 1.0s after aggressor so pre-launch telemetry sees live GPU load
    staggered_pairs = [
        ("matrix_heavy", "matrix_med", 1),
        ("mem_heavy", "resnet_light", 0),
        ("resnet_heavy", "matrix_med", 1),
        ("matrix_heavy", "mem_light", 0),
        ("mnist_heavy", "resnet_light", 1),
        ("mem_heavy", "mnist_light", 0),
    ]
    for agg, vic, g in staggered_pairs:
        plan.append({
            "scenario_id": f"stag_{agg}__{vic}_g{g}",
            "regime": "colocated_staggered",
            "tasks": [
                {"profile_id": agg, "gpu_id": g, "delay_s": 0.0, "duration_override": 6},
                {"profile_id": vic, "gpu_id": g, "delay_s": 1.0},
            ],
        })

    # 4. 3-way co-location on GPU 1 (24 GB VRAM)
    plan.append({
        "scenario_id": "colo3_matrix_resnet_mem_g1",
        "regime": "colocated_3way",
        "tasks": [
            {"profile_id": "matrix_med", "gpu_id": 1, "delay_s": 0.0},
            {"profile_id": "resnet_light", "gpu_id": 1, "delay_s": 0.0},
            {"profile_id": "mem_light", "gpu_id": 1, "delay_s": 0.0},
        ],
    })

    # 5. Distributed 2-GPU placement across GPU 0 and GPU 1 simultaneously
    dist_pairs = [
        ("matrix_heavy", "mem_heavy"),
        ("resnet_heavy", "mnist_heavy"),
        ("matrix_med", "resnet_light"),
        ("mem_light", "mnist_light"),
    ]
    for a, b in dist_pairs:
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
        trial_items = [dict(item, trial_id=t) for item in plan]
        rng.shuffle(trial_items)
        expanded.extend(trial_items)
    return expanded


def build_processed_dataset(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute leakage-free features and isolated-baseline slowdown targets."""
    # Isolated baseline mean per (profile_id, gpu_id)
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

    # Build lookup by (scenario_id, trial_id) so each job gets exact corunner profiles
    by_scenario_trial: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in raw_rows:
        by_scenario_trial.setdefault((r["scenario_id"], int(r["trial_id"])), []).append(r)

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
            baseline_lookup={f"{r['workload_type']}:{0.0:.2f}": base["p95"]},
        )
        # Override baseline with exact measured (profile_id, gpu_id) isolated baseline
        cw.isolated_baseline_p95_ms = round(base["p95"], 5)
        cw.baseline_source = "measured_profile"

        gpu_dict = {
            "index": int(r["gpu_id"]),
            "utilization": r["pre_gpu_util_pct"],
            "memory_utilization": r["pre_mem_util_pct"],
            "memory_total_mb": r["pre_vram_total_mb"],
            "memory_used_mb": r["pre_vram_used_mb"],
            "memory_free_mb": r["pre_vram_free_mb"],
            "power_w": r["pre_power_w"],
            "temperature_c": r["pre_temp_c"],
        }
        gpu_state = characterize_cluster_state(
            gpu_dict, corunners=corunners, cluster_active_count=int(r["cluster_active_count"]) - 1
        )
        vec = extract_feature_vector(cw, gpu_state)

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
    parser = argparse.ArgumentParser(description="Collect bounded CC multi-GPU scheduling dataset.")
    parser.add_argument("--trials", type=int, default=2, help="Number of randomized repetitions per scenario.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for scenario trial ordering.")
    args = parser.parse_args()

    gpus = query_gpus()
    if len(gpus) < 2:
        raise SystemExit("Both physical GPUs must be visible for CC dataset collection.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    plan = build_experiment_plan(args.trials, args.seed)
    print(f"Starting CC dataset collection: {len(plan)} scenarios ({args.trials} trials, seed={args.seed})")

    raw_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []

    for i, item in enumerate(plan, start=1):
        print(f"[{i}/{len(plan)}] {item['scenario_id']} (trial {item['trial_id']}, {item['regime']})")
        rows = _run_scenario(
            scenario_id=item["scenario_id"],
            regime=item["regime"],
            trial_id=item["trial_id"],
            tasks=item["tasks"],
            telemetry_rows=telemetry_rows,
        )
        raw_rows.extend(rows)
        # Brief pause so CUDA contexts and GPU clocks settle between scenarios
        time.sleep(0.5)

    raw_path = RAW_DIR / "cc_runs.csv"
    tel_path = RAW_DIR / "cc_telemetry.csv"
    proc_path = PROCESSED_DIR / "cc_dataset.csv"
    meta_path = META_DIR / "dataset_manifest.json"

    if raw_rows:
        with raw_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    if telemetry_rows:
        with tel_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
            writer.writeheader()
            writer.writerows(telemetry_rows)

    processed_rows = build_processed_dataset(raw_rows)
    if processed_rows:
        with proc_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(processed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(processed_rows)

    manifest = {
        "created_at": _now_iso(),
        "seed": args.seed,
        "trials": args.trials,
        "gpus": gpus,
        "profiles": PROFILES,
        "feature_names": feature_names(),
        "counts": {
            "scenarios": len(plan),
            "raw_runs": len(raw_rows),
            "telemetry_samples": len(telemetry_rows),
            "processed_rows": len(processed_rows),
        },
        "files": {
            "raw_runs": str(raw_path.relative_to(ROOT_DIR)),
            "raw_telemetry": str(tel_path.relative_to(ROOT_DIR)),
            "processed_dataset": str(proc_path.relative_to(ROOT_DIR)),
        },
    }
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDataset collection complete: {len(raw_rows)} raw runs, {len(telemetry_rows)} telemetry samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

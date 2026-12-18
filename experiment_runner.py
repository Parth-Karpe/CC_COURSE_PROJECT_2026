import csv
import os
import re
import sys
import time
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
from html import escape

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
WORKER = ROOT / "gpu_worker.py"
RESULTS.mkdir(exist_ok=True)

DURATION = 15
MEMORY_MB = 512

if not WORKER.is_file():
    raise SystemExit("gpu_worker.py is missing.")

check = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
if check.returncode != 0 or check.stdout.count("GPU ") < 2:
    raise SystemExit("Both NVIDIA GPUs must be visible before running this experiment.")

comparison_fields = [
    "timestamp", "scenario", "workload", "physical_gpu", "gpu_name",
    "requested_vram_mb", "duration_seconds", "operations",
    "average_latency_ms", "p50_operation_latency_ms",
    "p95_operation_latency_ms", "throughput_ops_sec",
    "peak_allocated_vram_mb"
]

experiment_fields = [
    "timestamp", "workload", "physical_gpu", "gpu_name",
    "requested_vram_mb", "duration_seconds", "operations",
    "average_latency_ms", "p50_operation_latency_ms",
    "p95_operation_latency_ms", "throughput_ops_sec",
    "peak_allocated_vram_mb"
]

telemetry_path = RESULTS / "telemetry.csv"
comparison_path = RESULTS / "comparison.csv"
experiment_path = RESULTS / "experiments.csv"


def metric(log, label):
    match = re.search(
        rf"^{re.escape(label)}\s*:\s*([0-9.]+)",
        log,
        re.MULTILINE
    )
    return float(match.group(1)) if match else None


def sample_telemetry(scenario):
    query = [
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits"
    ]
    result = subprocess.run(query, capture_output=True, text=True, timeout=5)
    if result.returncode != 0:
        return

    new_file = not telemetry_path.exists()
    with telemetry_path.open("a", newline="", encoding="utf-8") as file:
        fields = [
            "timestamp", "scenario", "gpu_index",
            "utilization_pct", "memory_used_mb", "power_w", "temperature_c"
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        if new_file:
            writer.writeheader()

        for row in csv.reader(result.stdout.splitlines()):
            if len(row) < 5:
                continue
            writer.writerow({
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "scenario": scenario,
                "gpu_index": row[0].strip(),
                "utilization_pct": row[1].strip(),
                "memory_used_mb": row[2].strip(),
                "power_w": row[3].strip(),
                "temperature_c": row[4].strip()
            })


def run_scenario(scenario, tasks):
    print("\n" + "=" * 65)
    print("SCENARIO:", scenario)
    print("=" * 65)

    processes = []
    case_dir = RESULTS / "worker_runs" / scenario
    case_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        job_dir = case_dir / task["name"]
        job_dir.mkdir(parents=True, exist_ok=True)

        worker_copy = job_dir / "gpu_worker.py"
        shutil.copy2(WORKER, worker_copy)
        log_path = job_dir / "output.log"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(task["gpu"])
        env["PYTHONUNBUFFERED"] = "1"

        log_file = log_path.open("w", encoding="utf-8")

        process = subprocess.Popen(
            [
                sys.executable, "-u", str(worker_copy),
                "--name", task["name"],
                "--memory-mb", str(MEMORY_MB),
                "--seconds", str(DURATION)
            ],
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT
        )
        log_file.close()

        processes.append({
            "task": task,
            "process": process,
            "log": log_path
        })

    # Both processes in a scenario execute concurrently.
    while any(item["process"].poll() is None for item in processes):
        sample_telemetry(scenario)
        time.sleep(1)

    sample_telemetry(scenario)

    records = []

    for item in processes:
        process = item["process"]
        log = item["log"].read_text(errors="replace")
        task = item["task"]

        if process.returncode != 0:
            raise RuntimeError(
                f"Workload {task['name']} failed:\n{log[-2000:]}"
            )

        gpu_match = re.search(r"^GPU:\s*(.+)$", log, re.MULTILINE)
        gpu_name = gpu_match.group(1).strip() if gpu_match else "Unknown GPU"

        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scenario": scenario,
            "workload": task["name"],
            "physical_gpu": task["gpu"],
            "gpu_name": gpu_name,
            "requested_vram_mb": MEMORY_MB,
            "duration_seconds": metric(log, "Execution duration"),
            "operations": metric(log, "Operations completed"),
            "average_latency_ms": metric(log, "Average latency"),
            "p50_operation_latency_ms": metric(log, "p50 operation latency"),
            "p95_operation_latency_ms": metric(log, "p95 operation latency"),
            "throughput_ops_sec": metric(log, "Throughput"),
            "peak_allocated_vram_mb": metric(log, "Peak allocated VRAM")
        }

        if record["p95_operation_latency_ms"] is None:
            raise RuntimeError(f"Metrics missing for {task['name']}:\n{log[-2000:]}")

        records.append(record)
        print(
            f"{task['name']} | GPU {task['gpu']} | "
            f"p95={record['p95_operation_latency_ms']} ms | "
            f"throughput={record['throughput_ops_sec']} ops/s"
        )

    return records


scenarios = [
    (
        "isolated_gpu0",
        [{"name": "isolated_gpu0_A", "gpu": 0}]
    ),
    (
        "isolated_gpu1",
        [{"name": "isolated_gpu1_A", "gpu": 1}]
    ),
    (
        "co_located_gpu0",
        [
            {"name": "colocated_gpu0_A", "gpu": 0},
            {"name": "colocated_gpu0_B", "gpu": 0}
        ]
    ),
    (
        "distributed_two_gpus",
        [
            {"name": "distributed_gpu0_A", "gpu": 0},
            {"name": "distributed_gpu1_B", "gpu": 1}
        ]
    )
]

all_records = []
for scenario, tasks in scenarios:
    all_records.extend(run_scenario(scenario, tasks))

# Append all measurements to the dashboard's central experiment CSV.
central_records = [
    {key: row[key] for key in experiment_fields}
    for row in all_records
]
write_header = not experiment_path.exists() or experiment_path.stat().st_size == 0

with experiment_path.open("a", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=experiment_fields)
    if write_header:
        writer.writeheader()
    writer.writerows(central_records)

# Save the scenario-labelled comparison dataset.
write_header = not comparison_path.exists() or comparison_path.stat().st_size == 0
with comparison_path.open("a", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=comparison_fields)
    if write_header:
        writer.writeheader()
    writer.writerows(all_records)

# Build a summary report from actual collected measurements.
groups = {}
for row in all_records:
    groups.setdefault(row["scenario"], []).append(row)

baseline_values = [
    row["p95_operation_latency_ms"]
    for row in all_records
    if row["scenario"].startswith("isolated_")
]
baseline = sum(baseline_values) / len(baseline_values)

summary_rows = []
for scenario, rows in groups.items():
    avg_p95 = sum(r["p95_operation_latency_ms"] for r in rows) / len(rows)
    avg_throughput = sum(r["throughput_ops_sec"] for r in rows) / len(rows)
    delta = ((avg_p95 / baseline) - 1) * 100 if baseline else 0
    summary_rows.append(
        f"<tr><td>{escape(scenario)}</td><td>{len(rows)}</td>"
        f"<td>{avg_p95:.4f} ms</td><td>{avg_throughput:.2f}</td>"
        f"<td>{delta:+.2f}%</td></tr>"
    )

report = """<!doctype html>
<html><head><meta charset="utf-8">
<title>GPU Scheduling Experiment Report</title>
<style>
body{background:#0b1220;color:#e7eefb;font-family:Segoe UI,Arial,sans-serif;
padding:35px;max-width:1100px;margin:auto}
h1{font-size:29px}p{color:#9eb0ca;line-height:1.7}
.card{background:#142136;border:1px solid #293d59;border-radius:12px;
padding:20px;margin:20px 0}
table{width:100%;border-collapse:collapse;margin-top:16px}
td,th{text-align:left;padding:13px;border-bottom:1px solid #293d59}
th{color:#82baff;font-size:12px}
small{color:#91a4bf}
</style></head><body>
<h1>GPU Scheduling ? Experiment Report</h1>
<p>Real CUDA measurements collected from two physical NVIDIA RTX 4500 Ada GPUs.</p>
<div class="card"><h2>Scenario comparison</h2>
<p>p95 values represent measured matrix-operation latency. The delta is relative
to the average of the two isolated GPU runs. Positive values indicate higher
latency than that isolated baseline.</p>
<table><thead><tr><th>Scenario</th><th>Workloads</th>
<th>Mean p95</th><th>Mean throughput</th><th>p95 change</th></tr></thead>
<tbody>""" + "".join(summary_rows) + """</tbody></table></div>
<div class="card"><h2>Interpretation</h2>
<p>Same-GPU co-location and separate-GPU execution are compared using actual
workload measurements. This is an initial controlled experiment, not a
statistical performance guarantee. Repeat trials and control for GPU clocks,
temperature and background activity before drawing strong conclusions.</p>
<p><small>Generated: """ + escape(datetime.now().astimezone().isoformat()) + """</small></p></div>
</body></html>"""

report_path = RESULTS / "comparison_report.html"
report_path.write_text(report, encoding="utf-8")

print("\n" + "=" * 65)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 65)
print("Workload result rows:", len(all_records))
print("Dashboard experiment CSV:", experiment_path)
print("Scenario comparison CSV:", comparison_path)
print("GPU telemetry CSV:", telemetry_path)
print("HTML comparison report:", report_path)

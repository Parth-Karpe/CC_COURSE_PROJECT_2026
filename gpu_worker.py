import argparse
import csv
import math
import os
import time
from datetime import datetime
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--memory-mb", type=int, default=512)
parser.add_argument("--seconds", type=int, default=45)
parser.add_argument("--name", default="CUDA Matrix Multiplication")
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable.")

torch.cuda.set_device(0)
device = torch.device("cuda:0")
physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")
gpu_name = torch.cuda.get_device_name(0)

print("=" * 55)
print("GPU SCHEDULER - WORKLOAD PROFILER")
print("=" * 55)
print("Workload:", args.name)
print("Physical GPU:", physical_gpu)
print("GPU:", gpu_name)
print("Requested memory:", args.memory_mb, "MiB")
print("Duration:", args.seconds, "seconds")

buffer = torch.empty(
    args.memory_mb * 1024 * 1024,
    dtype=torch.uint8,
    device=device
)
buffer.fill_(1)

a = torch.randn((4096, 4096), device=device, dtype=torch.float16)
b = torch.randn((4096, 4096), device=device, dtype=torch.float16)

# Warm-up operations are excluded from latency measurements.
for _ in range(5):
    result = torch.matmul(a, b)
torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats()

start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

latencies = []
start_time = time.monotonic()
last_report = start_time

print("\nWorkload started. Collecting measurements...")

while time.monotonic() - start_time < args.seconds:
    start_event.record()
    result = torch.matmul(a, b)
    end_event.record()
    end_event.synchronize()

    latency = start_event.elapsed_time(end_event)
    latencies.append(latency)
    del result

    now = time.monotonic()
    if now - last_report >= 5:
        print(
            f"Elapsed: {now-start_time:.1f}s | "
            f"Operations: {len(latencies)} | "
            f"Latest latency: {latency:.3f} ms"
        )
        last_report = now

torch.cuda.synchronize()
elapsed = time.monotonic() - start_time

if not latencies:
    raise SystemExit("No latency measurements were collected.")

ordered = sorted(latencies)

def percentile(values, percentile_value):
    index = max(0, math.ceil(percentile_value * len(values)) - 1)
    return values[index]

p50 = percentile(ordered, 0.50)
p95 = percentile(ordered, 0.95)
average = sum(latencies) / len(latencies)
throughput = len(latencies) / elapsed
peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

print("\n" + "=" * 55)
print("EXPERIMENT RESULTS")
print("=" * 55)
print(f"Operations completed : {len(latencies)}")
print(f"Execution duration   : {elapsed:.2f} seconds")
print(f"Average latency      : {average:.4f} ms")
print(f"p50 operation latency: {p50:.4f} ms")
print(f"p95 operation latency: {p95:.4f} ms")
print(f"Throughput           : {throughput:.2f} operations/sec")
print(f"Peak allocated VRAM  : {peak_memory:.2f} MiB")
print("Note: These are matrix-operation measurements, not application request latency.")

results_dir = Path(__file__).parent / "results"
results_dir.mkdir(exist_ok=True)
csv_path = results_dir / "experiments.csv"

fields = [
    "timestamp", "workload", "physical_gpu", "gpu_name",
    "requested_vram_mb", "duration_seconds", "operations",
    "average_latency_ms", "p50_operation_latency_ms",
    "p95_operation_latency_ms", "throughput_ops_sec",
    "peak_allocated_vram_mb"
]

record = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "workload": args.name,
    "physical_gpu": physical_gpu,
    "gpu_name": gpu_name,
    "requested_vram_mb": args.memory_mb,
    "duration_seconds": round(elapsed, 3),
    "operations": len(latencies),
    "average_latency_ms": round(average, 5),
    "p50_operation_latency_ms": round(p50, 5),
    "p95_operation_latency_ms": round(p95, 5),
    "throughput_ops_sec": round(throughput, 3),
    "peak_allocated_vram_mb": round(peak_memory, 2)
}

new_file = not csv_path.exists()
with csv_path.open("a", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    if new_file:
        writer.writeheader()
    writer.writerow(record)

print("\nResult saved to:", csv_path)
print("WORKLOAD COMPLETED")

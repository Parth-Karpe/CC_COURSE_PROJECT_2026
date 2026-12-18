from __future__ import annotations

import time
from typing import Any

from workloads.base import BaseWorkload, ValidationError


class MemoryBenchmarkWorkload(BaseWorkload):
    """CUDA memory-intensive tensor allocation, bandwidth sweep, and explicit release workload."""

    workload_type = "memory"
    display_name = "GPU Memory Benchmark"
    category = "Memory Bandwidth"
    description = "Allocates bounded FP32 CUDA tensors, runs elementwise sweeps, and frees VRAM cleanly."

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "tensor_size_mb",
                "label": "Tensor Size (MiB each)",
                "type": "integer",
                "default": 512,
                "min": 64,
                "max": 4096,
                "step": 64,
                "help": "Size of each allocated FP32 GPU tensor.",
            },
            {
                "name": "num_tensors",
                "label": "Concurrent Tensors",
                "type": "integer",
                "default": 3,
                "min": 1,
                "max": 8,
                "step": 1,
                "help": "Number of buffers held concurrently in VRAM.",
            },
            {
                "name": "iterations",
                "label": "Memory Sweep Iterations",
                "type": "integer",
                "default": 30,
                "min": 5,
                "max": 500,
                "step": 5,
                "help": "Number of full tensor read/write sweeps.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 2048,
                "min": 256,
                "max": 18000,
                "step": 128,
                "help": "Must cover tensor_size_mb * num_tensors plus workspace.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        tensor_mb = self.parse_int(config, "tensor_size_mb", 512, 64, 4096, "Tensor size (MiB)")
        num_tensors = self.parse_int(config, "num_tensors", 3, 1, 8, "Concurrent tensors")
        iterations = self.parse_int(config, "iterations", 30, 5, 500, "Iterations")
        min_needed = tensor_mb * num_tensors + 256
        if min_needed > 18000:
            raise ValidationError(
                f"Total tensor allocation ({tensor_mb * num_tensors} MiB) exceeds safe single-job cap (17,744 MiB)."
            )
        raw_vram = config.get("requested_vram_mb")
        requested_vram = self.parse_int(
            config,
            "requested_vram_mb",
            min_needed,
            256,
            18000,
            "Requested VRAM (MiB)",
        )
        if raw_vram not in (None, "") and requested_vram < min_needed:
            requested_vram = min_needed
        return {
            "tensor_size_mb": tensor_mb,
            "num_tensors": num_tensors,
            "iterations": iterations,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        est_mb = max(
            int(config["requested_vram_mb"]),
            int(config["tensor_size_mb"]) * int(config["num_tensors"]) + 256,
        )
        return {
            "requested_vram_mb": est_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": max(2.0, config["iterations"] * 0.08),
            "notes": f"{config['num_tensors']} x {config['tensor_size_mb']} MiB tensors, {config['iterations']} sweeps.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor_mb = config["tensor_size_mb"]
        num_tensors = config["num_tensors"]
        iterations = config["iterations"]
        required_mb = tensor_mb * num_tensors + 256

        free_mb = self.check_free_vram_mb(required_mb, self.safety_reserve_mb)
        elems_per_tensor = (tensor_mb * 1024 * 1024) // 4  # float32 = 4 bytes

        tensors: list[Any] = []
        try:
            torch.cuda.reset_peak_memory_stats(device)
            for idx in range(num_tensors):
                t = torch.ones(elems_per_tensor, dtype=torch.float32, device=device)
                tensors.append(t)
                print(f"Allocated tensor {idx + 1}/{num_tensors} ({tensor_mb} MiB); free before run: {free_mb} MiB")

            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)

            # Warm-up pass
            tensors[0].mul_(1.0001)
            torch.cuda.synchronize()

            latencies: list[float] = []
            t0 = time.monotonic()

            for it in range(iterations):
                start_ev.record()
                for idx, t in enumerate(tensors):
                    if idx == 0:
                        t.mul_(1.00001).add_(0.0001)
                    else:
                        t.copy_(tensors[0])
                end_ev.record()
                end_ev.synchronize()
                lat = float(start_ev.elapsed_time(end_ev))
                latencies.append(lat)
                if (it + 1) % max(1, iterations // 4) == 0:
                    print(f"Sweep {it + 1}/{iterations} | Step latency: {lat:.3f} ms")

            torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - t0)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

            # Explicit deallocation verification
            allocated_gb = (tensor_mb * num_tensors) / 1024.0
            # Each iteration touches every tensor (~2x read+write traffic per buffer).
            total_gb_moved = allocated_gb * 2.0 * iterations
            bandwidth_gb_s = total_gb_moved / elapsed

            del tensors[:]
            tensors.clear()
            self.cleanup_cuda()
            post_release_mb = float(torch.cuda.memory_allocated(device) / (1024 ** 2))

            ordered = sorted(latencies)
            return {
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 4),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 4),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 4),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 4),
                "throughput": round(bandwidth_gb_s, 2),
                "throughput_unit": "GB/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "post_release_vram_mb": round(post_release_mb, 2),
                "tensor_size_mb": tensor_mb,
                "num_tensors": num_tensors,
                "iterations": iterations,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA out of memory allocating {num_tensors}x{tensor_mb} MiB tensors: {exc}"
            ) from exc
        finally:
            del tensors
            self.cleanup_cuda()

    def collect_metrics(self, raw_result: dict[str, Any]) -> dict[str, Any]:
        return {
            "execution_duration_s": raw_result["execution_duration_s"],
            "latency_p50_ms": raw_result["latency_p50_ms"],
            "latency_p95_ms": raw_result["latency_p95_ms"],
            "latency_p99_ms": raw_result["latency_p99_ms"],
            "mean_latency_ms": raw_result["mean_latency_ms"],
            "throughput": raw_result["throughput"],
            "throughput_unit": raw_result["throughput_unit"],
            "peak_allocated_vram_mb": raw_result["peak_allocated_vram_mb"],
            "extra": {
                "post_release_vram_mb": raw_result["post_release_vram_mb"],
                "tensor_size_mb": raw_result["tensor_size_mb"],
                "num_tensors": raw_result["num_tensors"],
                "iterations": raw_result["iterations"],
            },
        }

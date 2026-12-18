from __future__ import annotations

import time
from typing import Any

from workloads.base import BaseWorkload


class MatrixMultiplicationWorkload(BaseWorkload):
    """CUDA FP16 matrix multiplication workload measuring p50/p95 op latency and throughput."""

    workload_type = "matrix"
    display_name = "Matrix Multiplication"
    category = "Compute Benchmark"
    description = "FP16 CUDA tensor core matrix multiplication with per-operation event timing."

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "matrix_dim",
                "label": "Matrix Dimension (N x N)",
                "type": "integer",
                "default": 4096,
                "min": 256,
                "max": 8192,
                "step": 256,
                "help": "Square matrix size for FP16 torch.matmul.",
            },
            {
                "name": "iterations",
                "label": "Max Iterations",
                "type": "integer",
                "default": 1500,
                "min": 10,
                "max": 100000,
                "step": 10,
                "help": "Stops when iterations or duration limit is reached.",
            },
            {
                "name": "duration_seconds",
                "label": "Max Duration (s)",
                "type": "integer",
                "default": 15,
                "min": 2,
                "max": 120,
                "step": 1,
                "help": "Maximum timed execution window in seconds.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 512,
                "min": 128,
                "max": 16000,
                "step": 64,
                "help": "VRAM reservation buffer plus matrix tensors.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        matrix_dim = self.parse_int(config, "matrix_dim", 4096, 256, 8192, "Matrix dimension")
        iterations = self.parse_int(config, "iterations", 1500, 10, 100000, "Iterations")
        duration = self.parse_int(
            config, "duration_seconds", 15, 2, 120, "Execution duration"
        )
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 512, 128, 16000, "Requested VRAM (MiB)"
        )
        return {
            "matrix_dim": matrix_dim,
            "iterations": iterations,
            "duration_seconds": duration,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        dim = int(config["matrix_dim"])
        # Three NxN FP16 matrices (A, B, output) + PyTorch CUDA context overhead.
        tensor_mb = max(64, int((3 * dim * dim * 2) / (1024 * 1024)) + 128)
        requested = max(int(config["requested_vram_mb"]), tensor_mb)
        return {
            "requested_vram_mb": requested,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": float(config["duration_seconds"]),
            "notes": f"{dim}x{dim} FP16 matmul up to {config['iterations']} iterations or {config['duration_seconds']}s.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch

        dim = config["matrix_dim"]
        max_iters = config["iterations"]
        max_seconds = config["duration_seconds"]
        vram_mb = config["requested_vram_mb"]

        self.check_free_vram_mb(vram_mb, self.safety_reserve_mb)

        buffer = None
        a = None
        b = None
        try:
            # Reserve buffer while leaving room for matrices and PyTorch workspace.
            tensor_est_mb = max(64, int((3 * dim * dim * 2) / (1024 * 1024)) + 64)
            reserve_buf_mb = max(0, vram_mb - tensor_est_mb)
            if reserve_buf_mb > 0:
                buffer = self.allocate_vram_buffer(reserve_buf_mb, device)

            a = torch.randn((dim, dim), device=device, dtype=torch.float16)
            b = torch.randn((dim, dim), device=device, dtype=torch.float16)

            for _ in range(5):
                warm = torch.matmul(a, b)
                del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            latencies: list[float] = []
            start_time = time.monotonic()
            last_report = start_time

            while len(latencies) < max_iters and (time.monotonic() - start_time) < max_seconds:
                start_event.record()
                out = torch.matmul(a, b)
                end_event.record()
                end_event.synchronize()
                lat = float(start_event.elapsed_time(end_event))
                latencies.append(lat)
                del out

                now = time.monotonic()
                if now - last_report >= 3.0:
                    print(
                        f"Elapsed: {now - start_time:.1f}s | Operations: {len(latencies)} | "
                        f"Latest latency: {lat:.3f} ms"
                    )
                    last_report = now

            torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - start_time)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if buffer is not None:
                peak_vram_mb = max(
                    peak_vram_mb,
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
                )

            ordered = sorted(latencies)
            return {
                "operations": len(latencies),
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 5),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 5),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 5),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 5),
                "throughput": round(len(latencies) / elapsed, 3),
                "throughput_unit": "ops/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "matrix_dim": dim,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA out of memory executing {dim}x{dim} matrix multiplication: {exc}"
            ) from exc
        finally:
            del a, b, buffer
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
                "operations": raw_result["operations"],
                "matrix_dim": raw_result["matrix_dim"],
            },
        }

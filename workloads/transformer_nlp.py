from __future__ import annotations

import time
from typing import Any

from workloads.base import BaseWorkload


class TransformerNlpWorkload(BaseWorkload):
    """BERT-style Transformer encoder NLP inference benchmark on CUDA (zero external downloads)."""

    workload_type = "transformer_nlp"
    display_name = "Transformer NLP Inference"
    category = "Transformer NLP"
    description = (
        "Multi-layer PyTorch TransformerEncoder inference (BERT-style self-attention + FFN) "
        "in FP16 on CUDA without external weight downloads."
    )

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "batch_size",
                "label": "Batch Size",
                "type": "integer",
                "default": 8,
                "min": 1,
                "max": 64,
                "step": 1,
                "help": "Sequences per inference batch.",
            },
            {
                "name": "sequence_length",
                "label": "Sequence Length",
                "type": "integer",
                "default": 128,
                "min": 32,
                "max": 512,
                "step": 32,
                "help": "Token sequence length per sample.",
            },
            {
                "name": "hidden_dim",
                "label": "Hidden Dimension",
                "type": "integer",
                "default": 512,
                "min": 256,
                "max": 1024,
                "step": 128,
                "help": "Transformer model hidden width (must be divisible by 8 heads).",
            },
            {
                "name": "num_layers",
                "label": "Encoder Layers",
                "type": "integer",
                "default": 6,
                "min": 2,
                "max": 12,
                "step": 1,
                "help": "Number of TransformerEncoder layers.",
            },
            {
                "name": "iterations",
                "label": "Inference Batches",
                "type": "integer",
                "default": 60,
                "min": 5,
                "max": 500,
                "step": 5,
                "help": "Number of timed forward passes.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 1536,
                "min": 512,
                "max": 12288,
                "step": 128,
                "help": "VRAM reservation for model weights, activations, and workspace.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = self.parse_int(config, "batch_size", 8, 1, 64, "Batch size")
        seq_len = self.parse_int(config, "sequence_length", 128, 32, 512, "Sequence length")
        hidden_dim = self.parse_int(config, "hidden_dim", 512, 256, 1024, "Hidden dimension")
        if hidden_dim % 8 != 0:
            hidden_dim = max(256, (hidden_dim // 8) * 8)
        num_layers = self.parse_int(config, "num_layers", 6, 2, 12, "Encoder layers")
        iterations = self.parse_int(config, "iterations", 60, 5, 500, "Iterations")
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 1536, 512, 12288, "Requested VRAM (MiB)"
        )
        return {
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "iterations": iterations,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        bs = int(config["batch_size"])
        seq = int(config["sequence_length"])
        h = int(config["hidden_dim"])
        layers = int(config["num_layers"])
        # Rough weight + activation footprint in MiB plus CUDA context reserve.
        est_mb = max(512, int((layers * 12 * h * h * 2 + bs * seq * h * 8) / (1024 * 1024)) + 384)
        req_mb = max(int(config["requested_vram_mb"]), est_mb)
        return {
            "requested_vram_mb": req_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": round(max(1.0, config["iterations"] * 0.015), 2),
            "notes": f"{layers}-layer TransformerEncoder (d={h}) batch={bs} seq={seq} x {config['iterations']} batches.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        bs = config["batch_size"]
        seq = config["sequence_length"]
        hidden = config["hidden_dim"]
        layers = config["num_layers"]
        iters = config["iterations"]
        vram_mb = config["requested_vram_mb"]

        self.check_free_vram_mb(vram_mb, self.safety_reserve_mb)

        buffer = None
        encoder = None
        cls_head = None
        tokens = None
        try:
            approx_model_mb = max(128, int((layers * 12 * hidden * hidden * 2) / (1024 * 1024)) + 256)
            reserve_buf_mb = max(0, vram_mb - approx_model_mb)
            if reserve_buf_mb > 0:
                buffer = self.allocate_vram_buffer(reserve_buf_mb, device)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=8,
                dim_feedforward=hidden * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                dtype=torch.float16,
            )
            encoder = nn.TransformerEncoder(enc_layer, num_layers=layers).to(device).eval()
            cls_head = nn.Linear(hidden, 2, dtype=torch.float16).to(device).eval()
            tokens = torch.randn((bs, seq, hidden), device=device, dtype=torch.float16)

            with torch.inference_mode():
                for _ in range(5):
                    out = encoder(tokens)
                    _ = cls_head(out[:, 0, :])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            latencies: list[float] = []
            t0 = time.monotonic()

            with torch.inference_mode():
                for idx in range(iters):
                    start_ev.record()
                    out = encoder(tokens)
                    logits = cls_head(out[:, 0, :])
                    end_ev.record()
                    end_ev.synchronize()
                    lat = float(start_ev.elapsed_time(end_ev))
                    latencies.append(lat)
                    del out, logits
                    if (idx + 1) % 25 == 0:
                        print(f"Batch {idx + 1}/{iters} | Latest latency: {lat:.3f} ms")

            torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - t0)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            ordered = sorted(latencies)
            return {
                "batches": iters,
                "samples_processed": bs * iters,
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 5),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 5),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 5),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 5),
                "throughput": round((bs * iters) / elapsed, 3),
                "throughput_unit": "samples/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "sequence_length": seq,
                "hidden_dim": hidden,
                "num_layers": layers,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(f"CUDA out of memory during Transformer NLP inference: {exc}") from exc
        finally:
            del tokens, cls_head, encoder, buffer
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
                "batches": raw_result["batches"],
                "samples_processed": raw_result["samples_processed"],
                "sequence_length": raw_result["sequence_length"],
                "hidden_dim": raw_result["hidden_dim"],
                "num_layers": raw_result["num_layers"],
            },
        }

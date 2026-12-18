from __future__ import annotations

import math
import time
from typing import Any

from workloads.base import BaseWorkload


class LlmInferenceWorkload(BaseWorkload):
    """Lightweight causal LLM autoregressive inference with explicit KV-cache on CUDA."""

    workload_type = "llm_inference"
    display_name = "LLM Autoregressive Inference"
    category = "LLM Inference"
    description = (
        "Causal Transformer decoder with prefill + token-by-token KV-cache decoding "
        "in FP16 on CUDA (lightweight PyTorch implementation, zero external downloads)."
    )

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "batch_size",
                "label": "Batch Size",
                "type": "integer",
                "default": 4,
                "min": 1,
                "max": 32,
                "step": 1,
                "help": "Concurrent prompts decoded in parallel.",
            },
            {
                "name": "prompt_length",
                "label": "Prompt Length",
                "type": "integer",
                "default": 64,
                "min": 16,
                "max": 512,
                "step": 16,
                "help": "Input prompt token count for prefill.",
            },
            {
                "name": "gen_tokens",
                "label": "Generated Tokens",
                "type": "integer",
                "default": 16,
                "min": 4,
                "max": 128,
                "step": 4,
                "help": "Autoregressive decode steps per request.",
            },
            {
                "name": "hidden_dim",
                "label": "Hidden Dimension",
                "type": "integer",
                "default": 512,
                "min": 256,
                "max": 1024,
                "step": 128,
                "help": "Decoder hidden size.",
            },
            {
                "name": "num_layers",
                "label": "Decoder Layers",
                "type": "integer",
                "default": 6,
                "min": 2,
                "max": 12,
                "step": 1,
                "help": "Number of causal decoder blocks.",
            },
            {
                "name": "iterations",
                "label": "Timed Requests",
                "type": "integer",
                "default": 25,
                "min": 5,
                "max": 200,
                "step": 5,
                "help": "Number of timed prefill + decode requests.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 2048,
                "min": 512,
                "max": 12288,
                "step": 128,
                "help": "VRAM reservation for decoder weights and KV cache.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = self.parse_int(config, "batch_size", 4, 1, 32, "Batch size")
        prompt_len = self.parse_int(config, "prompt_length", 64, 16, 512, "Prompt length")
        gen_tokens = self.parse_int(config, "gen_tokens", 16, 4, 128, "Generated tokens")
        hidden_dim = self.parse_int(config, "hidden_dim", 512, 256, 1024, "Hidden dimension")
        if hidden_dim % 8 != 0:
            hidden_dim = max(256, (hidden_dim // 8) * 8)
        num_layers = self.parse_int(config, "num_layers", 6, 2, 12, "Decoder layers")
        iterations = self.parse_int(config, "iterations", 25, 5, 200, "Iterations")
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 2048, 512, 12288, "Requested VRAM (MiB)"
        )
        return {
            "batch_size": batch_size,
            "prompt_length": prompt_len,
            "gen_tokens": gen_tokens,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "iterations": iterations,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        bs = int(config["batch_size"])
        seq = int(config["prompt_length"]) + int(config["gen_tokens"])
        h = int(config["hidden_dim"])
        layers = int(config["num_layers"])
        kv_bytes = layers * 2 * bs * seq * h * 2
        weights_bytes = layers * 12 * h * h * 2
        est_mb = max(768, int((kv_bytes + weights_bytes) / (1024 * 1024)) + 448)
        req_mb = max(int(config["requested_vram_mb"]), est_mb)
        return {
            "requested_vram_mb": req_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": round(max(1.5, config["iterations"] * config["gen_tokens"] * 0.004), 2),
            "notes": f"{layers}-layer causal LLM (d={h}) bs={bs} prompt={config['prompt_length']} + {config['gen_tokens']} tokens.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class CausalDecoderBlock(nn.Module):
            def __init__(self, hidden: int, n_heads: int = 8):
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = hidden // n_heads
                self.ln1 = nn.LayerNorm(hidden, dtype=torch.float16)
                self.qkv = nn.Linear(hidden, hidden * 3, bias=False, dtype=torch.float16)
                self.proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.float16)
                self.ln2 = nn.LayerNorm(hidden, dtype=torch.float16)
                self.fc1 = nn.Linear(hidden, hidden * 4, bias=False, dtype=torch.float16)
                self.fc2 = nn.Linear(hidden * 4, hidden, bias=False, dtype=torch.float16)

            def forward_prefill(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                B, S, H = x.shape
                h = self.ln1(x)
                qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
                q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, S, H))
                x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
                return x, k, v

            def forward_step(
                self,
                x: torch.Tensor,
                k_cache: torch.Tensor,
                v_cache: torch.Tensor,
                pos: int,
            ) -> torch.Tensor:
                B, _, H = x.shape
                h = self.ln1(x)
                qkv = self.qkv(h).view(B, 1, 3, self.n_heads, self.head_dim)
                q = qkv[:, :, 0].transpose(1, 2)
                k_new = qkv[:, :, 1].transpose(1, 2)
                v_new = qkv[:, :, 2].transpose(1, 2)
                k_cache[:, :, pos : pos + 1, :] = k_new
                v_cache[:, :, pos : pos + 1, :] = v_new
                k_slice = k_cache[:, :, : pos + 1, :]
                v_slice = v_cache[:, :, : pos + 1, :]
                attn = F.scaled_dot_product_attention(q, k_slice, v_slice, is_causal=False)
                x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, 1, H))
                x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
                return x

        bs = config["batch_size"]
        prompt_len = config["prompt_length"]
        gen_tokens = config["gen_tokens"]
        hidden = config["hidden_dim"]
        layers = config["num_layers"]
        iters = config["iterations"]
        vram_mb = config["requested_vram_mb"]
        max_seq = prompt_len + gen_tokens
        n_heads = 8
        head_dim = hidden // n_heads

        self.check_free_vram_mb(vram_mb, self.safety_reserve_mb)

        buffer = None
        blocks = None
        lm_head = None
        prompt_x = None
        k_caches = None
        v_caches = None
        try:
            approx_mb = max(256, int((layers * 12 * hidden * hidden * 2) / (1024 * 1024)) + 320)
            reserve_buf_mb = max(0, vram_mb - approx_mb)
            if reserve_buf_mb > 0:
                buffer = self.allocate_vram_buffer(reserve_buf_mb, device)

            blocks = nn.ModuleList([CausalDecoderBlock(hidden, n_heads=n_heads) for _ in range(layers)]).to(device).eval()
            lm_head = nn.Linear(hidden, 2048, bias=False, dtype=torch.float16).to(device).eval()
            prompt_x = torch.randn((bs, prompt_len, hidden), device=device, dtype=torch.float16)
            k_caches = [
                torch.empty((bs, n_heads, max_seq, head_dim), device=device, dtype=torch.float16)
                for _ in range(layers)
            ]
            v_caches = [
                torch.empty((bs, n_heads, max_seq, head_dim), device=device, dtype=torch.float16)
                for _ in range(layers)
            ]

            def run_one_sequence():
                x = prompt_x
                for li, blk in enumerate(blocks):
                    x, kp, vp = blk.forward_prefill(x)
                    k_caches[li][:, :, :prompt_len, :] = kp
                    v_caches[li][:, :, :prompt_len, :] = vp
                cur = x[:, -1:, :]
                for step in range(gen_tokens):
                    pos = prompt_len + step
                    for li, blk in enumerate(blocks):
                        cur = blk.forward_step(cur, k_caches[li], v_caches[li], pos)
                logits = lm_head(cur[:, -1, :])
                return logits

            with torch.inference_mode():
                for _ in range(3):
                    _ = run_one_sequence()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            latencies: list[float] = []
            t0 = time.monotonic()

            with torch.inference_mode():
                for idx in range(iters):
                    start_ev.record()
                    logits = run_one_sequence()
                    end_ev.record()
                    end_ev.synchronize()
                    lat = float(start_ev.elapsed_time(end_ev))
                    latencies.append(lat)
                    del logits
                    if (idx + 1) % 10 == 0:
                        print(f"Request {idx + 1}/{iters} | Prefill+Decode latency: {lat:.3f} ms")

            torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - t0)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            total_tokens = bs * gen_tokens * iters
            ordered = sorted(latencies)
            return {
                "requests": iters,
                "tokens_generated": total_tokens,
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 5),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 5),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 5),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 5),
                "throughput": round(total_tokens / elapsed, 3),
                "throughput_unit": "tokens/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "prompt_length": prompt_len,
                "gen_tokens": gen_tokens,
                "hidden_dim": hidden,
                "num_layers": layers,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(f"CUDA out of memory during LLM inference: {exc}") from exc
        finally:
            del k_caches, v_caches, prompt_x, lm_head, blocks, buffer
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
                "requests": raw_result["requests"],
                "tokens_generated": raw_result["tokens_generated"],
                "prompt_length": raw_result["prompt_length"],
                "gen_tokens": raw_result["gen_tokens"],
                "hidden_dim": raw_result["hidden_dim"],
                "num_layers": raw_result["num_layers"],
            },
        }

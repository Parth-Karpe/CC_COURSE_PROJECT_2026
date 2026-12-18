from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

from workloads.base import BaseWorkload, ValidationError

DEFAULT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def _find_local_distilbert_path() -> str | None:
    root = Path(__file__).resolve().parent.parent
    local_dir = root / "models" / "distilbert"
    if local_dir.is_dir() and (local_dir / "config.json").is_file():
        return str(local_dir)
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_cache.is_dir():
        for folder in hf_cache.glob("models--*distilbert*"):
            if folder.is_dir():
                return DEFAULT_MODEL_NAME
    return None


class DistilBertWorkload(BaseWorkload):
    """Conditional DistilBERT sentiment inference workload (never auto-downloads)."""

    workload_type = "distilbert"
    display_name = "DistilBERT Inference"
    category = "Transformer NLP"
    description = "Sentiment classification inference via locally cached DistilBERT weights."

    @classmethod
    def availability(cls) -> dict[str, Any]:
        base = super().availability()
        if not base["available"]:
            return base

        has_transformers = importlib.util.find_spec("transformers") is not None
        local_model = _find_local_distilbert_path()

        missing = []
        if not has_transformers:
            missing.append("transformers Python package")
        if local_model is None:
            missing.append(f"locally cached weights for {DEFAULT_MODEL_NAME}")

        if missing:
            return {
                "available": False,
                "mode": "missing_dependency",
                "warnings": [
                    "DistilBERT auto-download is disabled by policy. Install transformers and cache weights locally to enable."
                ],
                "missing_dependencies": missing,
                "setup_hint": (
                    "Run inside your project virtual environment: "
                    "pip install transformers && python -c \"from transformers import AutoTokenizer, "
                    "AutoModelForSequenceClassification; m='distilbert-base-uncased-finetuned-sst-2-english'; "
                    "AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)\""
                ),
            }

        return {
            "available": True,
            "mode": "local_cached_model",
            "warnings": [],
            "missing_dependencies": [],
            "setup_hint": None,
        }

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "text",
                "label": "Input Text",
                "type": "textarea",
                "default": "Multi-GPU workload isolation prevents latency spikes from hardware contention.",
                "help": "Text input for sentiment classification.",
            },
            {
                "name": "batch_size",
                "label": "Batch Size",
                "type": "integer",
                "default": 4,
                "min": 1,
                "max": 32,
                "step": 1,
                "help": "Repeated batch size for transformer forward passes.",
            },
            {
                "name": "sequence_length",
                "label": "Sequence Length",
                "type": "integer",
                "default": 128,
                "min": 16,
                "max": 512,
                "step": 16,
                "help": "Maximum token sequence length.",
            },
            {
                "name": "iterations",
                "label": "Inference Batches",
                "type": "integer",
                "default": 20,
                "min": 5,
                "max": 200,
                "step": 5,
                "help": "Number of timed inference batches.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 1536,
                "min": 512,
                "max": 8192,
                "step": 128,
                "help": "Minimum free VRAM required for DistilBERT.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        text = str(config.get("text", "") or "").strip()
        if not text:
            text = "Multi-GPU workload isolation prevents latency spikes from hardware contention."
        if len(text) > 1000:
            raise ValidationError("Input text must be 1000 characters or fewer.")
        batch_size = self.parse_int(config, "batch_size", 4, 1, 32, "Batch size")
        seq_len = self.parse_int(config, "sequence_length", 128, 16, 512, "Sequence length")
        iterations = self.parse_int(config, "iterations", 20, 5, 200, "Iterations")
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 1536, 512, 8192, "Requested VRAM (MiB)"
        )
        return {
            "text": text,
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "iterations": iterations,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        est_mb = max(int(config["requested_vram_mb"]), 1024 + config["batch_size"] * 32)
        return {
            "requested_vram_mb": est_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": max(2.0, config["iterations"] * 0.05),
            "notes": f"DistilBERT batch={config['batch_size']}, seq_len={config['sequence_length']}.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        avail = self.availability()
        if not avail["available"]:
            missing = ", ".join(avail["missing_dependencies"])
            raise RuntimeError(
                f"DistilBERT workload is unavailable ({missing}). "
                f"Automatic model downloads are disabled. {avail.get('setup_hint') or ''}"
            )

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_ref = _find_local_distilbert_path() or DEFAULT_MODEL_NAME
        self.check_free_vram_mb(config["requested_vram_mb"], self.safety_reserve_mb)

        model = None
        encoded = None
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_ref, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_ref, local_files_only=True
            ).to(device).eval()

            texts = [config["text"]] * config["batch_size"]
            encoded = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=config["sequence_length"],
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                for _ in range(3):
                    _ = model(**encoded)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                latencies: list[float] = []
                sentiment = None
                confidence = None

                t0 = time.monotonic()
                for idx in range(config["iterations"]):
                    start_ev.record()
                    out = model(**encoded)
                    end_ev.record()
                    end_ev.synchronize()
                    latencies.append(float(start_ev.elapsed_time(end_ev)))
                    if idx == 0:
                        probs = torch.softmax(out.logits[0], dim=-1)
                        conf_t, label_idx = torch.max(probs, dim=-1)
                        label_map = getattr(model.config, "id2label", {0: "NEGATIVE", 1: "POSITIVE"})
                        sentiment = str(label_map.get(int(label_idx.item()), str(label_idx.item())))
                        confidence = round(float(conf_t.item()), 4)
                    del out

                torch.cuda.synchronize()
                elapsed = max(1e-6, time.monotonic() - t0)

            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            ordered = sorted(latencies)
            total_seq = config["batch_size"] * config["iterations"]
            return {
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 4),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 4),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 4),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 4),
                "throughput": round(total_seq / elapsed, 2),
                "throughput_unit": "sequences/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "sentiment": sentiment,
                "confidence": confidence,
                "model_ref": model_ref,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(f"CUDA out of memory during DistilBERT inference: {exc}") from exc
        finally:
            del model, encoded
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
                "sentiment": raw_result["sentiment"],
                "confidence": raw_result["confidence"],
                "model_ref": raw_result["model_ref"],
            },
        }

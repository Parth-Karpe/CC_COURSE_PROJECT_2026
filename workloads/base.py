from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import Any


class ValidationError(ValueError):
    """Raised when workload configuration parameters are invalid."""


class BaseWorkload(ABC):
    """Common interface for all GPU-executable workloads."""

    workload_type: str = ""
    display_name: str = ""
    category: str = ""
    description: str = ""
    safety_reserve_mb: int = 512

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        """Return UI/API parameter definitions for this workload."""
        return []

    @classmethod
    def availability(cls) -> dict[str, Any]:
        """Check whether required libraries, CUDA, and optional assets exist."""
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception as exc:
            return {
                "available": False,
                "mode": "unavailable",
                "warnings": [],
                "missing_dependencies": [f"PyTorch import failed: {exc}"],
                "setup_hint": "Verify PyTorch with CUDA support is installed.",
            }

        if not cuda_ok:
            return {
                "available": False,
                "mode": "cuda_unavailable",
                "warnings": [],
                "missing_dependencies": ["CUDA device not available to PyTorch"],
                "setup_hint": "Verify NVIDIA driver and CUDA visibility.",
            }

        return {
            "available": True,
            "mode": "ready",
            "warnings": [],
            "missing_dependencies": [],
            "setup_hint": None,
        }

    @abstractmethod
    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize user configuration."""

    @abstractmethod
    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        """Estimate VRAM and runtime requirements from validated config."""

    @abstractmethod
    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        """Execute the workload on the assigned CUDA device and return raw metrics."""

    @abstractmethod
    def collect_metrics(self, raw_result: dict[str, Any]) -> dict[str, Any]:
        """Format raw measurements into standardized performance metrics."""

    @staticmethod
    def require_cuda():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable inside the worker process; silent CPU fallback is disabled."
            )
        torch.cuda.set_device(0)
        return torch.device("cuda:0")

    @staticmethod
    def check_free_vram_mb(required_mb: int, reserve_mb: int = 512) -> int:
        import torch

        free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
        free_mb = int(free_bytes / (1024 * 1024))
        if free_mb < required_mb + reserve_mb:
            raise RuntimeError(
                f"Insufficient free CUDA VRAM on assigned GPU: {free_mb} MiB free, "
                f"need {required_mb} MiB + {reserve_mb} MiB safety reserve."
            )
        return free_mb

    @staticmethod
    def allocate_vram_buffer(vram_mb: int, device: Any):
        """Allocate a safe uint8 buffer to reserve requested VRAM when configured."""
        import torch

        if vram_mb <= 0:
            return None
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_mb = int(free_bytes / (1024 * 1024))
        safe_cap_mb = max(0, free_mb - 512)
        target_mb = min(vram_mb, safe_cap_mb)
        if target_mb <= 0:
            return None
        buf = torch.empty(target_mb * 1024 * 1024, dtype=torch.uint8, device=device)
        buf.fill_(1)
        return buf

    @staticmethod
    def cleanup_cuda():
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @staticmethod
    def percentile(sorted_values: list[float], pct: float) -> float:
        import math

        if not sorted_values:
            return 0.0
        idx = max(0, math.ceil(pct * len(sorted_values)) - 1)
        return float(sorted_values[idx])

    @staticmethod
    def parse_int(
        config: dict[str, Any],
        key: str,
        default: int,
        minimum: int,
        maximum: int,
        label: str | None = None,
    ) -> int:
        name = label or key
        raw = config.get(key, default)
        if raw in (None, ""):
            raw = default
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must be an integer.") from exc
        if val < minimum or val > maximum:
            raise ValidationError(f"{name} must be between {minimum} and {maximum}.")
        return val

    @staticmethod
    def parse_float(
        config: dict[str, Any],
        key: str,
        default: float,
        minimum: float,
        maximum: float,
        label: str | None = None,
    ) -> float:
        name = label or key
        raw = config.get(key, default)
        if raw in (None, ""):
            raw = default
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must be a number.") from exc
        if val < minimum or val > maximum:
            raise ValidationError(f"{name} must be between {minimum} and {maximum}.")
        return val

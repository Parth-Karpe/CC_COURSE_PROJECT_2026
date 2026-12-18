from __future__ import annotations

from typing import Type

from workloads.base import BaseWorkload, ValidationError
from workloads.distilbert import DistilBertWorkload
from workloads.llm_inference import LlmInferenceWorkload
from workloads.matrix import MatrixMultiplicationWorkload
from workloads.memory import MemoryBenchmarkWorkload
from workloads.mnist_training import MnistTrainingWorkload
from workloads.resnet import ResNet18Workload
from workloads.transformer_nlp import TransformerNlpWorkload

WORKLOAD_REGISTRY: dict[str, Type[BaseWorkload]] = {
    MatrixMultiplicationWorkload.workload_type: MatrixMultiplicationWorkload,
    ResNet18Workload.workload_type: ResNet18Workload,
    MnistTrainingWorkload.workload_type: MnistTrainingWorkload,
    TransformerNlpWorkload.workload_type: TransformerNlpWorkload,
    LlmInferenceWorkload.workload_type: LlmInferenceWorkload,
    DistilBertWorkload.workload_type: DistilBertWorkload,
    MemoryBenchmarkWorkload.workload_type: MemoryBenchmarkWorkload,
}


def get_workload_class(workload_type: str) -> Type[BaseWorkload]:
    key = str(workload_type or "").strip().lower()
    cls = WORKLOAD_REGISTRY.get(key)
    if cls is None:
        supported = ", ".join(WORKLOAD_REGISTRY.keys())
        raise ValidationError(
            f"Unknown workload_type '{workload_type}'. Supported types: {supported}"
        )
    return cls


def list_workload_types() -> list[dict]:
    items = []
    for key, cls in WORKLOAD_REGISTRY.items():
        avail = cls.availability()
        instance = cls()
        defaults = instance.validate_config({})
        est = instance.estimate_requirements(defaults)
        items.append({
            "workload_type": key,
            "display_name": cls.display_name,
            "category": cls.category,
            "description": cls.description,
            "safety_reserve_mb": cls.safety_reserve_mb,
            "default_requested_vram_mb": est["requested_vram_mb"],
            "availability": avail,
            "parameters": cls.parameter_schema(),
        })
    return items

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from workloads.base import BaseWorkload
from workloads.registry import get_workload_class


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute a modular GPU workload.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--workload-type", required=True)
    parser.add_argument("--config-file", default="")
    parser.add_argument("--config-json", default="")
    parser.add_argument("--result-file", default="/tmp/cc-workload-result.json")
    args = parser.parse_args()

    result_path = Path(args.result_file)
    try:
        if args.config_json:
            config_raw = json.loads(args.config_json)
        elif args.config_file:
            config_raw = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
        else:
            config_raw = {}
        cls = get_workload_class(args.workload_type)
        workload = cls()
        config = workload.validate_config(config_raw)
        est = workload.estimate_requirements(config)

        device = BaseWorkload.require_cuda()
        import torch

        physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_uuid = str(getattr(props, "uuid", "unknown"))
        print("=" * 56)
        print(f"GPU WORKLOAD RUNNER | Job {args.job_id} | {cls.display_name}")
        print(f"Assigned physical GPU (CUDA_VISIBLE_DEVICES): {physical_gpu}")
        print(f"Process-local CUDA device: {device} ({gpu_name})")
        print(f"Physical GPU UUID: {gpu_uuid}")
        print(f"Estimated VRAM requirement: {est['requested_vram_mb']} MiB")
        print("=" * 56)

        raw_result = workload.execute(device, config)
        metrics = workload.collect_metrics(raw_result)

        payload = {
            "status": "COMPLETED",
            "job_id": args.job_id,
            "workload_type": cls.workload_type,
            "display_name": cls.display_name,
            "physical_gpu": physical_gpu,
            "gpu_uuid": gpu_uuid,
            "gpu_name": gpu_name,
            "metrics": metrics,
            "error": None,
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        print("=" * 56)
        print(
            f"COMPLETED | Duration: {metrics['execution_duration_s']}s | "
            f"Throughput: {metrics['throughput']} {metrics['throughput_unit']} | "
            f"Peak VRAM: {metrics['peak_allocated_vram_mb']} MiB"
        )
        print("CC_RESULT_JSON:" + json.dumps(payload, separators=(",", ":")))
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"WORKLOAD FAILED: {exc}\n{tb}")
        payload = {
            "status": "FAILED",
            "job_id": args.job_id,
            "workload_type": args.workload_type,
            "error": str(exc),
            "metrics": None,
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        print("CC_RESULT_JSON:" + json.dumps(payload, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

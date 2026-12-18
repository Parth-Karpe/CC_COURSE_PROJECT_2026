from __future__ import annotations

import base64
import importlib.util
import io
import struct
import time
from pathlib import Path
from typing import Any

from workloads.base import BaseWorkload, ValidationError


def _find_cached_resnet18_weights() -> Path | None:
    import os

    candidates = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        Path(__file__).resolve().parent.parent / "models",
    ]
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints")

    for folder in candidates:
        try:
            if folder.is_dir():
                for file in folder.glob("resnet18*.pth"):
                    if file.is_file() and file.stat().st_size > 1_000_000:
                        return file
        except OSError:
            continue
    return None


def _decode_ppm_or_bmp(raw_bytes: bytes):
    """Decode uncompressed PPM (P6) or 24-bit BMP into [3, H, W] float32 tensor in [0, 1]."""
    import torch

    if raw_bytes.startswith(b"P6"):
        tokens = []
        pos = 2
        n = len(raw_bytes)
        while len(tokens) < 3 and pos < n:
            while pos < n and chr(raw_bytes[pos]).isspace():
                pos += 1
            if pos < n and raw_bytes[pos] == ord("#"):
                while pos < n and raw_bytes[pos] != ord("\n"):
                    pos += 1
                continue
            start = pos
            while pos < n and not chr(raw_bytes[pos]).isspace():
                pos += 1
            tokens.append(raw_bytes[start:pos].decode("ascii"))
        if len(tokens) != 3:
            raise ValidationError("Invalid PPM image header.")
        w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
        if w <= 0 or h <= 0 or w > 4096 or h > 4096 or maxval <= 0:
            raise ValidationError("Unsupported PPM image dimensions.")
        pos += 1
        pixel_bytes = raw_bytes[pos : pos + w * h * 3]
        if len(pixel_bytes) < w * h * 3:
            raise ValidationError("Truncated PPM pixel payload.")
        t = torch.frombuffer(bytearray(pixel_bytes), dtype=torch.uint8).reshape(h, w, 3)
        return t.permute(2, 0, 1).float() / float(maxval)

    if raw_bytes.startswith(b"BM") and len(raw_bytes) >= 54:
        offset = struct.unpack_from("<I", raw_bytes, 10)[0]
        dib_size = struct.unpack_from("<I", raw_bytes, 14)[0]
        if dib_size < 40:
            raise ValidationError("Unsupported BMP header format.")
        w, h_signed = struct.unpack_from("<ii", raw_bytes, 18)
        bpp = struct.unpack_from("<H", raw_bytes, 28)[0]
        comp = struct.unpack_from("<I", raw_bytes, 30)[0]
        h = abs(h_signed)
        if bpp != 24 or comp != 0 or w <= 0 or h <= 0 or w > 4096 or h > 4096:
            raise ValidationError("Only uncompressed 24-bit BMP images up to 4096x4096 are supported without Pillow.")
        row_stride = ((w * 3 + 3) // 4) * 4
        if len(raw_bytes) < offset + row_stride * h:
            raise ValidationError("Truncated BMP image data.")
        rows = []
        for row_idx in range(h):
            src_row = (h - 1 - row_idx) if h_signed > 0 else row_idx
            start = offset + src_row * row_stride
            rows.append(raw_bytes[start : start + w * 3])
        buf = bytearray(b"".join(rows))
        bgr = torch.frombuffer(buf, dtype=torch.uint8).reshape(h, w, 3)
        rgb = bgr[:, :, [2, 1, 0]]
        return rgb.permute(2, 0, 1).float() / 255.0

    raise ValidationError(
        "Unsupported uploaded image format in current environment (Pillow not installed). "
        "Upload a 24-bit BMP or P6 PPM image, or select 'sample' input."
    )


def _load_image_tensor(image_source: str, image_data: str | None, batch_size: int):
    import torch
    import torch.nn.functional as F

    if image_source == "upload" and image_data:
        payload = image_data.strip()
        if payload.startswith("data:") and "," in payload:
            payload = payload.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValidationError("Uploaded image is not valid base64 data.") from exc

        if importlib.util.find_spec("PIL") is not None:
            from PIL import Image

            img = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224))
            raw_rgb = bytearray(img.tobytes())
            t = torch.frombuffer(raw_rgb, dtype=torch.uint8).reshape(224, 224, 3)
            chw = t.permute(2, 0, 1).float() / 255.0
        else:
            chw = _decode_ppm_or_bmp(raw)
            if chw.shape[1] != 224 or chw.shape[2] != 224:
                chw = F.interpolate(
                    chw.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
                ).squeeze(0)
        input_label = "uploaded_image"
    else:
        # Deterministic 224x224 RGB gradient + checkerboard sample tensor.
        ys = torch.linspace(0.0, 1.0, 224).unsqueeze(1).expand(224, 224)
        xs = torch.linspace(0.0, 1.0, 224).unsqueeze(0).expand(224, 224)
        checker = (((torch.arange(224).unsqueeze(1) // 16) + (torch.arange(224).unsqueeze(0) // 16)) % 2).float()
        chw = torch.stack([ys, xs, 0.5 * checker + 0.25], dim=0)
        input_label = "builtin_sample_224x224"

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    norm = (chw - mean) / std
    batch = norm.unsqueeze(0).repeat(batch_size, 1, 1, 1).contiguous()
    return batch, input_label


def _build_pure_pytorch_resnet18():
    import torch.nn as nn

    class BasicBlock(nn.Module):
        def __init__(self, in_planes: int, planes: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(
                planes, planes, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = None
            if stride != 1 or in_planes != planes:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)

    class ResNet18(nn.Module):
        def __init__(self, num_classes: int = 1000):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, 64, 2, stride=1)
            self.layer2 = self._make_layer(64, 128, 2, stride=2)
            self.layer3 = self._make_layer(128, 256, 2, stride=2)
            self.layer4 = self._make_layer(256, 512, 2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512, num_classes)

        @staticmethod
        def _make_layer(in_planes: int, planes: int, blocks: int, stride: int):
            layers = [BasicBlock(in_planes, planes, stride=stride)]
            for _ in range(1, blocks):
                layers.append(BasicBlock(planes, planes, stride=1))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x).flatten(1)
            return self.fc(x)

    return ResNet18()


class ResNet18Workload(BaseWorkload):
    """Real CUDA ResNet-18 inference workload (pretrained if cached, else random-init benchmark)."""

    workload_type = "resnet18"
    display_name = "ResNet-18 Inference"
    category = "Vision CNN"
    description = "224x224 CNN forward inference measuring batch latency, images/sec, and VRAM."

    @classmethod
    def availability(cls) -> dict[str, Any]:
        base = super().availability()
        if not base["available"]:
            return base
        has_tv = importlib.util.find_spec("torchvision") is not None
        cached_weights = _find_cached_resnet18_weights()
        if has_tv and cached_weights is not None:
            return {
                "available": True,
                "mode": "pretrained_cached",
                "warnings": [],
                "missing_dependencies": [],
                "setup_hint": None,
            }
        return {
            "available": True,
            "mode": "random_init_benchmark",
            "warnings": [
                "Local pretrained ImageNet weights (and torchvision) are not cached. "
                "Running in randomly initialized ResNet-18 benchmark mode; class predictions are not meaningful."
            ],
            "missing_dependencies": [] if has_tv else ["torchvision (optional for pretrained weights)"],
            "setup_hint": "To enable ImageNet classification, install torchvision and cache resnet18 weights locally.",
        }

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "batch_size",
                "label": "Batch Size",
                "type": "integer",
                "default": 16,
                "min": 1,
                "max": 64,
                "step": 1,
                "help": "Images per inference forward pass (224x224 RGB).",
            },
            {
                "name": "iterations",
                "label": "Inference Batches",
                "type": "integer",
                "default": 40,
                "min": 5,
                "max": 500,
                "step": 5,
                "help": "Number of timed forward passes.",
            },
            {
                "name": "image_source",
                "label": "Image Input",
                "type": "select",
                "default": "sample",
                "options": ["sample", "upload"],
                "help": "Use built-in 224x224 sample tensor or upload an image (BMP/PPM).",
            },
            {
                "name": "image_data",
                "label": "Upload Image (optional)",
                "type": "image_upload",
                "default": "",
                "help": "24-bit BMP or P6 PPM image file.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 1024,
                "min": 512,
                "max": 8192,
                "step": 128,
                "help": "Minimum free VRAM required for placement.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = self.parse_int(config, "batch_size", 16, 1, 64, "Batch size")
        iterations = self.parse_int(config, "iterations", 40, 5, 500, "Iterations")
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 1024, 512, 8192, "Requested VRAM (MiB)"
        )
        image_source = str(config.get("image_source", "sample")).strip().lower()
        if image_source not in ("sample", "upload"):
            raise ValidationError("image_source must be 'sample' or 'upload'.")
        image_data = str(config.get("image_data", "") or "")
        if image_source == "upload" and not image_data:
            raise ValidationError("An uploaded image payload is required when image_source is 'upload'.")
        if len(image_data) > 6_000_000:
            raise ValidationError("Uploaded image exceeds 4.5 MB limit.")
        # Validate decoding early if upload
        if image_source == "upload":
            _load_image_tensor(image_source, image_data, 1)
        return {
            "batch_size": batch_size,
            "iterations": iterations,
            "image_source": image_source,
            "image_data": image_data,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = int(config["batch_size"])
        est_mb = max(int(config["requested_vram_mb"]), 512 + batch_size * 24)
        return {
            "requested_vram_mb": est_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": max(2.0, config["iterations"] * 0.03),
            "notes": f"ResNet-18 batch={batch_size}, {config['iterations']} forward passes.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch

        batch_size = config["batch_size"]
        iterations = config["iterations"]
        vram_mb = config["requested_vram_mb"]

        self.check_free_vram_mb(vram_mb, self.safety_reserve_mb)

        model = None
        inputs = None
        try:
            cached_weights = _find_cached_resnet18_weights()
            has_tv = importlib.util.find_spec("torchvision") is not None

            if has_tv and cached_weights is not None:
                import torchvision.models as tv_models

                model = tv_models.resnet18(weights=None)
                state = torch.load(cached_weights, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                weight_mode = "pretrained_cached"
                weight_note = f"Loaded locally cached pretrained weights from {cached_weights.name}."
            else:
                model = _build_pure_pytorch_resnet18()
                weight_mode = "random_init_benchmark"
                weight_note = (
                    "Randomly initialized ResNet-18 benchmark mode (pretrained weights not cached). "
                    "Measures real CUDA CNN inference performance; class scores are random."
                )

            model = model.to(device).eval()
            inputs_cpu, input_label = _load_image_tensor(
                config["image_source"], config.get("image_data"), batch_size
            )
            inputs = inputs_cpu.to(device, non_blocking=False)

            with torch.no_grad():
                for _ in range(5):
                    _ = model(inputs)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                latencies: list[float] = []
                top_class = None
                top_prob = None

                t0 = time.monotonic()
                for idx in range(iterations):
                    start_ev.record()
                    logits = model(inputs)
                    end_ev.record()
                    end_ev.synchronize()
                    latencies.append(float(start_ev.elapsed_time(end_ev)))
                    if idx == 0:
                        probs = torch.softmax(logits[0], dim=0)
                        top_prob_t, top_idx_t = torch.max(probs, dim=0)
                        top_class = int(top_idx_t.item())
                        top_prob = round(float(top_prob_t.item()), 4)
                    del logits

                torch.cuda.synchronize()
                elapsed = max(1e-6, time.monotonic() - t0)

            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            ordered = sorted(latencies)
            total_images = batch_size * iterations
            print(
                f"ResNet-18 ({weight_mode}) completed {iterations} batches ({total_images} images) "
                f"in {elapsed:.3f}s | p95={self.percentile(ordered, 0.95):.3f} ms"
            )

            return {
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 4),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 4),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 4),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 4),
                "throughput": round(total_images / elapsed, 2),
                "throughput_unit": "images/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "weight_mode": weight_mode,
                "weight_note": weight_note,
                "input_source": input_label,
                "batch_size": batch_size,
                "iterations": iterations,
                "total_images": total_images,
                "sample_top_class_idx": top_class if weight_mode == "pretrained_cached" else None,
                "sample_top_prob": top_prob if weight_mode == "pretrained_cached" else None,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA out of memory during ResNet-18 inference (batch={batch_size}): {exc}"
            ) from exc
        finally:
            del model, inputs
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
                "weight_mode": raw_result["weight_mode"],
                "weight_note": raw_result["weight_note"],
                "input_source": raw_result["input_source"],
                "batch_size": raw_result["batch_size"],
                "total_images": raw_result["total_images"],
                "sample_top_class_idx": raw_result["sample_top_class_idx"],
                "sample_top_prob": raw_result["sample_top_prob"],
            },
        }

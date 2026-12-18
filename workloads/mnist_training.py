from __future__ import annotations

import gzip
import struct
import time
from pathlib import Path
from typing import Any

from workloads.base import BaseWorkload


def _find_mnist_dir() -> Path | None:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "data" / "MNIST" / "raw",
        Path.home() / "data" / "MNIST" / "raw",
        Path.home() / ".cache" / "mnist" / "raw",
    ]
    required = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    ]
    for folder in candidates:
        if not folder.is_dir():
            continue
        if all((folder / f).is_file() or (folder / f"{f}.gz").is_file() for f in required):
            return folder
    return None


def _read_idx(path: Path) -> bytes:
    if path.is_file():
        return path.read_bytes()
    gz_path = Path(str(path) + ".gz")
    with gzip.open(gz_path, "rb") as f:
        return f.read()


def _load_local_mnist(folder: Path):
    import torch

    def parse_images(fname: str):
        raw = _read_idx(folder / fname)
        magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image magic number: {magic}")
        buf = bytearray(raw[16:])
        t = torch.frombuffer(buf, dtype=torch.uint8).reshape(count, 1, rows, cols)
        return (t.float() / 255.0 - 0.1307) / 0.3081

    def parse_labels(fname: str):
        raw = _read_idx(folder / fname)
        magic, count = struct.unpack(">II", raw[:8])
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label magic number: {magic}")
        buf = bytearray(raw[8:])
        return torch.frombuffer(buf, dtype=torch.uint8).long()[:count]

    return (
        parse_images("train-images-idx3-ubyte"),
        parse_labels("train-labels-idx1-ubyte"),
        parse_images("t10k-images-idx3-ubyte"),
        parse_labels("t10k-labels-idx1-ubyte"),
    )


class MnistTrainingWorkload(BaseWorkload):
    """Real CUDA PyTorch CNN training workload (local MNIST if present, else synthetic 28x28 benchmark)."""

    workload_type = "mnist_training"
    display_name = "MNIST CNN Training"
    category = "Deep Learning Training"
    description = "Trains a 2-layer PyTorch CNN with Adam and CrossEntropyLoss on CUDA."

    @classmethod
    def availability(cls) -> dict[str, Any]:
        base = super().availability()
        if not base["available"]:
            return base
        mnist_dir = _find_mnist_dir()
        if mnist_dir is not None:
            return {
                "available": True,
                "mode": "local_mnist_dataset",
                "warnings": [],
                "missing_dependencies": [],
                "setup_hint": None,
            }
        return {
            "available": True,
            "mode": "synthetic_28x28_training_benchmark",
            "warnings": [
                "Local MNIST dataset files were not found (auto-download disabled). "
                "Training runs real PyTorch CUDA forward/backward steps on synthetic 28x28 tensors; test accuracy will report N/A."
            ],
            "missing_dependencies": ["Local MNIST IDX files in data/MNIST/raw (optional)"],
            "setup_hint": "Place MNIST *-idx*-ubyte(.gz) files in data/MNIST/raw to report real MNIST test accuracy.",
        }

    @classmethod
    def parameter_schema(cls) -> list[dict[str, Any]]:
        return [
            {
                "name": "batch_size",
                "label": "Batch Size",
                "type": "integer",
                "default": 128,
                "min": 16,
                "max": 512,
                "step": 16,
                "help": "Mini-batch size for CNN training.",
            },
            {
                "name": "epochs",
                "label": "Epochs",
                "type": "integer",
                "default": 3,
                "min": 1,
                "max": 20,
                "step": 1,
                "help": "Number of training epochs.",
            },
            {
                "name": "learning_rate",
                "label": "Learning Rate",
                "type": "number",
                "default": 0.001,
                "min": 0.0001,
                "max": 0.1,
                "step": 0.0005,
                "help": "Adam optimizer learning rate.",
            },
            {
                "name": "requested_vram_mb",
                "label": "Requested VRAM (MiB)",
                "type": "integer",
                "default": 1024,
                "min": 512,
                "max": 8192,
                "step": 128,
                "help": "Minimum free VRAM required for training.",
            },
        ]

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = self.parse_int(config, "batch_size", 128, 16, 512, "Batch size")
        epochs = self.parse_int(config, "epochs", 3, 1, 20, "Epochs")
        lr = self.parse_float(config, "learning_rate", 0.001, 0.0001, 0.1, "Learning rate")
        requested_vram = self.parse_int(
            config, "requested_vram_mb", 1024, 512, 8192, "Requested VRAM (MiB)"
        )
        return {
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "requested_vram_mb": requested_vram,
        }

    def estimate_requirements(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = int(config["batch_size"])
        est_mb = max(int(config["requested_vram_mb"]), 512 + batch_size * 4)
        return {
            "requested_vram_mb": est_mb,
            "safety_reserve_mb": self.safety_reserve_mb,
            "estimated_runtime_s": float(config["epochs"] * 2.5),
            "notes": f"CNN training: {config['epochs']} epochs, batch_size={batch_size}, lr={config['learning_rate']}.",
        }

    def execute(self, device: Any, config: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        batch_size = config["batch_size"]
        epochs = config["epochs"]
        lr = config["learning_rate"]
        vram_mb = config["requested_vram_mb"]

        self.check_free_vram_mb(vram_mb, self.safety_reserve_mb)

        class SmallCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(64 * 7 * 7, 128),
                    nn.ReLU(inplace=True),
                    nn.Linear(128, 10),
                )

            def forward(self, x):
                return self.classifier(self.features(x))

        model = None
        optimizer = None
        x_train = y_train = x_test = y_test = None
        try:
            mnist_dir = _find_mnist_dir()
            if mnist_dir is not None:
                x_train, y_train, x_test, y_test = _load_local_mnist(mnist_dir)
                dataset_mode = "local_mnist_dataset"
                dataset_note = f"Trained and evaluated on local MNIST dataset ({mnist_dir})."
            else:
                # Real CUDA CNN training workload using deterministic synthetic 28x28 tensors.
                gen = torch.Generator().manual_seed(42)
                sample_count = max(4096, batch_size * 32)
                x_train = torch.randn((sample_count, 1, 28, 28), generator=gen)
                y_train = torch.randint(0, 10, (sample_count,), generator=gen)
                dataset_mode = "synthetic_28x28_training_benchmark"
                dataset_note = (
                    "MNIST dataset not cached locally (auto-download disabled). "
                    "Executed real PyTorch CUDA training on synthetic 28x28 tensors; test accuracy is N/A."
                )

            model = SmallCNN().to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            epoch_losses: list[dict[str, Any]] = []
            step_latencies: list[float] = []
            total_samples = 0
            n_train = x_train.shape[0]

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            t0 = time.monotonic()

            for epoch in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(n_train)
                running_loss = 0.0
                steps = 0
                epoch_start = time.monotonic()

                for i in range(0, n_train, batch_size):
                    idx = perm[i : i + batch_size]
                    xb = x_train[idx].to(device, non_blocking=False)
                    yb = y_train[idx].to(device, non_blocking=False)

                    start_ev.record()
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    end_ev.record()
                    end_ev.synchronize()

                    step_latencies.append(float(start_ev.elapsed_time(end_ev)))
                    running_loss += float(loss.item())
                    steps += 1
                    total_samples += int(xb.shape[0])
                    del xb, yb, logits, loss

                avg_loss = running_loss / max(1, steps)
                epoch_time = time.monotonic() - epoch_start
                epoch_losses.append({
                    "epoch": epoch,
                    "loss": round(avg_loss, 5),
                    "duration_s": round(epoch_time, 3),
                })
                print(
                    f"Epoch {epoch}/{epochs} | Train loss: {avg_loss:.5f} | "
                    f"Duration: {epoch_time:.2f}s"
                )

            test_accuracy = None
            if x_test is not None and y_test is not None:
                model.eval()
                correct = 0
                total_test = 0
                with torch.no_grad():
                    for i in range(0, x_test.shape[0], batch_size):
                        xb = x_test[i : i + batch_size].to(device)
                        yb = y_test[i : i + batch_size].to(device)
                        preds = model(xb).argmax(dim=1)
                        correct += int((preds == yb).sum().item())
                        total_test += int(yb.shape[0])
                        del xb, yb, preds
                test_accuracy = round((correct / max(1, total_test)) * 100.0, 2)
                print(f"MNIST Test Accuracy: {test_accuracy:.2f}%")

            torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - t0)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            ordered = sorted(step_latencies)

            return {
                "execution_duration_s": round(elapsed, 4),
                "mean_latency_ms": round(sum(step_latencies) / max(1, len(step_latencies)), 4),
                "latency_p50_ms": round(self.percentile(ordered, 0.50), 4),
                "latency_p95_ms": round(self.percentile(ordered, 0.95), 4),
                "latency_p99_ms": round(self.percentile(ordered, 0.99), 4),
                "throughput": round(total_samples / elapsed, 2),
                "throughput_unit": "samples/sec",
                "peak_allocated_vram_mb": round(peak_vram_mb, 2),
                "epoch_losses": epoch_losses,
                "final_loss": epoch_losses[-1]["loss"] if epoch_losses else None,
                "test_accuracy_pct": test_accuracy,
                "dataset_mode": dataset_mode,
                "dataset_note": dataset_note,
                "epochs": epochs,
                "batch_size": batch_size,
            }
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA out of memory during CNN training (batch={batch_size}): {exc}"
            ) from exc
        finally:
            del model, optimizer, x_train, y_train, x_test, y_test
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
                "epoch_losses": raw_result["epoch_losses"],
                "final_loss": raw_result["final_loss"],
                "test_accuracy_pct": raw_result["test_accuracy_pct"],
                "dataset_mode": raw_result["dataset_mode"],
                "dataset_note": raw_result["dataset_note"],
                "epochs": raw_result["epochs"],
                "batch_size": raw_result["batch_size"],
            },
        }

"""
ResNet-50 Inference Benchmark

Tests realistic ML workload using standard ImageNet classification model.
Measures inference throughput and efficiency at various batch sizes.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import time
from typing import Dict


class ResNet50Benchmark:
    """ResNet-50 inference benchmark (realistic ML workload)."""

    def __init__(self, batch_size: int = 32, num_iterations: int = 100,
                 warmup_iterations: int = 10, precision: str = "fp32"):
        """
        Initialize ResNet-50 benchmark.

        Args:
            batch_size: Batch size for inference (default: 32)
            num_iterations: Number of iterations to average (default: 100)
            warmup_iterations: Warmup iterations before measurement (default: 10)
            precision: Precision level - 'fp32', 'tf32', or 'fp16' (default: 'fp32')
        """
        self.batch_size = batch_size
        self.num_iterations = num_iterations
        self.warmup_iterations = warmup_iterations
        self.precision = precision.lower()

        # Validate precision
        if self.precision not in ['fp32', 'tf32', 'fp16']:
            raise ValueError(f"Invalid precision: {precision}. Use 'fp32', 'tf32', or 'fp16'")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            raise RuntimeError("CUDA not available. GPU required for benchmarks.")

        # Input size for ImageNet (224x224 RGB)
        self.input_size = (3, 224, 224)

    def _prepare_model(self) -> nn.Module:
        """Load and prepare ResNet-50 model."""
        # Load pretrained ResNet-50
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model = model.to(self.device)
        model.eval()  # Set to evaluation mode

        # Convert to FP16 if needed
        if self.precision == 'fp16':
            model = model.half()

        return model

    def _prepare_input(self) -> torch.Tensor:
        """Prepare dummy input batch."""
        if self.precision == 'fp16':
            input_batch = torch.randn(self.batch_size, *self.input_size,
                                     device=self.device, dtype=torch.float16)
        else:
            input_batch = torch.randn(self.batch_size, *self.input_size,
                                     device=self.device, dtype=torch.float32)

        return input_batch

    def run(self) -> Dict[str, float]:
        """
        Run ResNet-50 inference benchmark.

        Returns:
            Dictionary with performance metrics
        """
        # Set TF32 mode
        original_tf32_setting = torch.backends.cuda.matmul.allow_tf32
        if self.precision == 'tf32':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # Prepare model and input
        print(f"  Loading ResNet-50 model ({self.precision.upper()})...")
        model = self._prepare_model()
        input_batch = self._prepare_input()

        # Warmup
        print(f"  Warming up ({self.warmup_iterations} iterations)...")
        with torch.no_grad():
            for _ in range(self.warmup_iterations):
                output = model(input_batch)
                torch.cuda.synchronize()

        # Benchmark
        print(f"  Running benchmark ({self.num_iterations} iterations)...")
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.no_grad():
            for _ in range(self.num_iterations):
                output = model(input_batch)

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        # Calculate metrics
        elapsed_time = end_time - start_time
        total_images = self.batch_size * self.num_iterations
        images_per_second = total_images / elapsed_time
        avg_latency_ms = (elapsed_time / self.num_iterations) * 1000

        # Restore TF32 setting
        torch.backends.cuda.matmul.allow_tf32 = original_tf32_setting
        torch.backends.cudnn.allow_tf32 = original_tf32_setting

        return {
            "benchmark": "ResNet50",
            "batch_size": self.batch_size,
            "precision": self.precision,
            "iterations": self.num_iterations,
            "total_images": total_images,
            "total_time_s": elapsed_time,
            "images_per_second": images_per_second,
            "avg_latency_ms": avg_latency_ms,
            "throughput_metric": images_per_second,
            "throughput_unit": "images/s"
        }

    def get_name(self) -> str:
        """Get benchmark name."""
        return f"ResNet50-bs{self.batch_size}-{self.precision.upper()}"


def main():
    """Test ResNet-50 benchmark."""
    print("=== ResNet-50 Benchmark Test ===\n")

    batch_sizes = [1, 8, 32]
    precision = 'fp32'

    for batch_size in batch_sizes:
        print(f"\nTesting batch size {batch_size}...")
        bench = ResNet50Benchmark(batch_size=batch_size, num_iterations=50,
                                 warmup_iterations=5, precision=precision)
        results = bench.run()

        print(f"  Batch Size: {results['batch_size']}")
        print(f"  Total Images: {results['total_images']}")
        print(f"  Total Time: {results['total_time_s']:.3f}s")
        print(f"  Throughput: {results['images_per_second']:.1f} images/s")
        print(f"  Avg Latency: {results['avg_latency_ms']:.2f}ms")

    print("\n" + "="*50)
    print("Benchmark complete!")


if __name__ == "__main__":
    main()

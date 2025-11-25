"""
Memory Bandwidth Benchmark

Tests memory-bound workload to measure GPU memory throughput.
Shows when workloads are insensitive to power capping and highlights
memory frequency impact.
"""

import torch
import time
from typing import Dict


class BandwidthBenchmark:
    """Memory bandwidth benchmark (memory-bound workload)."""

    def __init__(self, tensor_size_gb: float = 2.0, num_iterations: int = 50,
                 warmup_iterations: int = 5, precision: str = "fp32"):
        """
        Initialize bandwidth benchmark.

        Args:
            tensor_size_gb: Size of tensors in GB (default: 2.0)
            num_iterations: Number of iterations to average (default: 50)
            warmup_iterations: Warmup iterations before measurement (default: 5)
            precision: Precision level - 'fp32' or 'fp16' (default: 'fp32')
        """
        self.tensor_size_gb = tensor_size_gb
        self.num_iterations = num_iterations
        self.warmup_iterations = warmup_iterations
        self.precision = precision.lower()

        # Validate precision
        if self.precision not in ['fp32', 'fp16']:
            raise ValueError(f"Invalid precision: {precision}. Use 'fp32' or 'fp16'")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            raise RuntimeError("CUDA not available. GPU required for benchmarks.")

        # Calculate number of elements
        bytes_per_element = 4 if self.precision == 'fp32' else 2
        self.num_elements = int((self.tensor_size_gb * 1e9) / bytes_per_element)

    def _prepare_tensors(self):
        """Prepare large tensors for bandwidth test."""
        dtype = torch.float32 if self.precision == 'fp32' else torch.float16

        A = torch.randn(self.num_elements, device=self.device, dtype=dtype)
        B = torch.randn(self.num_elements, device=self.device, dtype=dtype)

        return A, B

    def run(self) -> Dict[str, float]:
        """
        Run memory bandwidth benchmark.

        Tests bandwidth via element-wise tensor addition (C = A + B).

        Returns:
            Dictionary with performance metrics
        """
        # Prepare tensors
        print(f"  Allocating {self.tensor_size_gb:.1f}GB tensors ({self.precision.upper()})...")
        A, B = self._prepare_tensors()

        # Warmup
        print(f"  Warming up ({self.warmup_iterations} iterations)...")
        for _ in range(self.warmup_iterations):
            C = A + B
            torch.cuda.synchronize()

        # Benchmark
        print(f"  Running benchmark ({self.num_iterations} iterations)...")
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        for _ in range(self.num_iterations):
            C = A + B  # Memory-bound operation

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        # Calculate metrics
        elapsed_time = end_time - start_time
        avg_time_per_iteration = elapsed_time / self.num_iterations

        # Calculate bandwidth
        # For C = A + B: Read A, Read B, Write C = 3 * data size
        bytes_per_element = 4 if self.precision == 'fp32' else 2
        bytes_per_operation = 3 * self.num_elements * bytes_per_element
        total_bytes = bytes_per_operation * self.num_iterations
        bandwidth_gbps = (total_bytes / elapsed_time) / 1e9

        return {
            "benchmark": "Bandwidth",
            "tensor_size_gb": self.tensor_size_gb,
            "precision": self.precision,
            "iterations": self.num_iterations,
            "total_time_s": elapsed_time,
            "avg_time_per_iter_ms": avg_time_per_iteration * 1000,
            "bandwidth_gbps": bandwidth_gbps,
            "throughput_metric": bandwidth_gbps,
            "throughput_unit": "GB/s"
        }

    def get_name(self) -> str:
        """Get benchmark name."""
        return f"Bandwidth-{self.tensor_size_gb}GB-{self.precision.upper()}"


def main():
    """Test bandwidth benchmark."""
    print("=== Memory Bandwidth Benchmark Test ===\n")

    # Test with different tensor sizes
    tensor_sizes = [1.0, 2.0]

    for size in tensor_sizes:
        print(f"\nTesting {size}GB tensors...")
        bench = BandwidthBenchmark(tensor_size_gb=size, num_iterations=20,
                                   warmup_iterations=3, precision='fp32')
        results = bench.run()

        print(f"  Tensor Size: {results['tensor_size_gb']:.1f}GB")
        print(f"  Iterations: {results['iterations']}")
        print(f"  Total Time: {results['total_time_s']:.3f}s")
        print(f"  Avg Time/Iter: {results['avg_time_per_iter_ms']:.2f}ms")
        print(f"  Bandwidth: {results['bandwidth_gbps']:.1f} GB/s")

    print("\n" + "="*50)
    print("Benchmark complete!")


if __name__ == "__main__":
    main()

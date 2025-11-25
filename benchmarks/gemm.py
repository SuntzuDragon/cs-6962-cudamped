"""
GEMM (General Matrix Multiply) Benchmark

Tests compute-intensive matrix multiplication to measure raw GPU throughput.
Highlights tensor core efficiency with different precision levels.
"""

import torch
import time
from typing import Dict, Tuple


class GEMMBenchmark:
    """Matrix multiplication benchmark (compute-bound)."""

    def __init__(self, matrix_size: int = 4096, num_iterations: int = 100,
                 warmup_iterations: int = 10, precision: str = "fp32"):
        """
        Initialize GEMM benchmark.

        Args:
            matrix_size: Size of square matrices (default: 4096)
            num_iterations: Number of iterations to average (default: 100)
            warmup_iterations: Warmup iterations before measurement (default: 10)
            precision: Precision level - 'fp32', 'tf32', or 'fp16' (default: 'fp32')
        """
        self.matrix_size = matrix_size
        self.num_iterations = num_iterations
        self.warmup_iterations = warmup_iterations
        self.precision = precision.lower()

        # Validate precision
        if self.precision not in ['fp32', 'tf32', 'fp16']:
            raise ValueError(f"Invalid precision: {precision}. Use 'fp32', 'tf32', or 'fp16'")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            raise RuntimeError("CUDA not available. GPU required for benchmarks.")

    def _prepare_matrices(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare input matrices based on precision."""
        if self.precision == 'fp16':
            # FP16 mixed precision
            A = torch.randn(self.matrix_size, self.matrix_size,
                          device=self.device, dtype=torch.float16)
            B = torch.randn(self.matrix_size, self.matrix_size,
                          device=self.device, dtype=torch.float16)
        else:
            # FP32 (TF32 will be handled via torch settings)
            A = torch.randn(self.matrix_size, self.matrix_size,
                          device=self.device, dtype=torch.float32)
            B = torch.randn(self.matrix_size, self.matrix_size,
                          device=self.device, dtype=torch.float32)

        return A, B

    def run(self) -> Dict[str, float]:
        """
        Run GEMM benchmark.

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

        # Prepare matrices
        print(f"  Preparing {self.matrix_size}x{self.matrix_size} matrices ({self.precision.upper()})...")
        A, B = self._prepare_matrices()

        # Warmup
        print(f"  Warming up ({self.warmup_iterations} iterations)...")
        for _ in range(self.warmup_iterations):
            C = torch.matmul(A, B)
            torch.cuda.synchronize()

        # Benchmark
        print(f"  Running benchmark ({self.num_iterations} iterations)...")
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        for _ in range(self.num_iterations):
            C = torch.matmul(A, B)

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        # Calculate metrics
        elapsed_time = end_time - start_time
        avg_time_per_iteration = elapsed_time / self.num_iterations

        # Calculate FLOPS
        # Matrix multiply: 2 * N^3 operations for NxN matrices
        flops = 2 * (self.matrix_size ** 3) * self.num_iterations
        tflops = (flops / elapsed_time) / 1e12

        # Restore TF32 setting
        torch.backends.cuda.matmul.allow_tf32 = original_tf32_setting
        torch.backends.cudnn.allow_tf32 = original_tf32_setting

        return {
            "benchmark": "GEMM",
            "matrix_size": self.matrix_size,
            "precision": self.precision,
            "iterations": self.num_iterations,
            "total_time_s": elapsed_time,
            "avg_time_per_iter_ms": avg_time_per_iteration * 1000,
            "tflops": tflops,
            "throughput_metric": tflops,
            "throughput_unit": "TFLOPS"
        }

    def get_name(self) -> str:
        """Get benchmark name."""
        return f"GEMM-{self.matrix_size}-{self.precision.upper()}"


def main():
    """Test GEMM benchmark."""
    print("=== GEMM Benchmark Test ===\n")

    precisions = ['fp32', 'tf32', 'fp16']

    for precision in precisions:
        print(f"\nTesting {precision.upper()}...")
        bench = GEMMBenchmark(matrix_size=2048, num_iterations=50,
                            warmup_iterations=5, precision=precision)
        results = bench.run()

        print(f"  Matrix Size: {results['matrix_size']}x{results['matrix_size']}")
        print(f"  Iterations: {results['iterations']}")
        print(f"  Total Time: {results['total_time_s']:.3f}s")
        print(f"  Avg Time/Iter: {results['avg_time_per_iter_ms']:.2f}ms")
        print(f"  Performance: {results['tflops']:.2f} TFLOPS")

    print("\n" + "="*50)
    print("Benchmark complete!")


if __name__ == "__main__":
    main()

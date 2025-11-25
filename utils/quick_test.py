"""
Quick Test Script - Fast Validation

Runs abbreviated benchmarks to verify setup in < 5 minutes.
Tests all major components: GPU control, power monitoring, and all benchmarks.
"""

import os
import sys
import time

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpu_control import GPUControl, check_admin_privileges
from power_monitor import PowerMonitorContext
from benchmarks.gemm import GEMMBenchmark
from benchmarks.resnet50 import ResNet50Benchmark
from benchmarks.bandwidth import BandwidthBenchmark


def print_header(text):
    """Print formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")


def test_gpu_control():
    """Test GPU control functionality."""
    print_header("Testing GPU Control")

    gpu = GPUControl(gpu_id=0)

    # Get GPU info
    print("GPU Information:")
    info = gpu.get_gpu_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    # Test power limit setting
    print("\nTesting power limit control...")
    original_power = info.get('power_default_limit', 285)

    # Try setting to 200W
    if gpu.set_power_limit(200):
        print("  [OK] Successfully set power limit to 200W")
        time.sleep(1)

        # Verify
        current = gpu.get_current_power_limit()
        print(f"  [OK] Verified current limit: {current:.1f}W")

        # Reset
        gpu.reset_power_limit()
        print(f"  [OK] Reset to default: {original_power:.1f}W")
    else:
        print("  [X] Failed to set power limit (need Administrator privileges)")
        return False

    return True


def test_power_monitoring():
    """Test power monitoring."""
    print_header("Testing Power Monitoring")

    print("Monitoring GPU power for 3 seconds...")

    with PowerMonitorContext(gpu_id=0, sample_interval=0.5) as monitor:
        time.sleep(3)

    stats = monitor.get_statistics()
    energy = monitor.calculate_energy()

    print("\nPower Monitoring Results:")
    print(f"  Samples collected: {stats.get('num_samples', 0)}")
    print(f"  Duration: {stats.get('duration_s', 0):.2f}s")
    print(f"  Average Power: {stats.get('avg_power_w', 0):.1f}W")
    print(f"  Average Temperature: {stats.get('avg_temp_c', 0):.1f}°C")
    print(f"  Total Energy: {energy:.1f}J")

    if stats.get('num_samples', 0) > 0:
        print("\n  [OK] Power monitoring working correctly")
        return True
    else:
        print("\n  [X] No power samples collected")
        return False


def test_gemm_benchmark():
    """Test GEMM benchmark."""
    print_header("Testing GEMM Benchmark")

    # Small matrix for quick test
    print("Running small GEMM benchmark (2048x2048, FP32)...")
    bench = GEMMBenchmark(matrix_size=2048, num_iterations=20,
                         warmup_iterations=2, precision='fp32')
    results = bench.run()

    print("\nGEMM Results:")
    print(f"  Matrix Size: {results['matrix_size']}x{results['matrix_size']}")
    print(f"  Performance: {results['tflops']:.2f} TFLOPS")
    print(f"  Avg Time/Iter: {results['avg_time_per_iter_ms']:.2f}ms")

    if results['tflops'] > 0:
        print("\n  [OK] GEMM benchmark working correctly")
        return True
    else:
        print("\n  [X] GEMM benchmark failed")
        return False


def test_resnet50_benchmark():
    """Test ResNet-50 benchmark."""
    print_header("Testing ResNet-50 Benchmark")

    print("Running ResNet-50 benchmark (batch=8, FP32)...")
    bench = ResNet50Benchmark(batch_size=8, num_iterations=20,
                             warmup_iterations=2, precision='fp32')
    results = bench.run()

    print("\nResNet-50 Results:")
    print(f"  Batch Size: {results['batch_size']}")
    print(f"  Throughput: {results['images_per_second']:.1f} images/s")
    print(f"  Avg Latency: {results['avg_latency_ms']:.2f}ms")

    if results['images_per_second'] > 0:
        print("\n  [OK] ResNet-50 benchmark working correctly")
        return True
    else:
        print("\n  [X] ResNet-50 benchmark failed")
        return False


def test_bandwidth_benchmark():
    """Test memory bandwidth benchmark."""
    print_header("Testing Memory Bandwidth Benchmark")

    print("Running bandwidth benchmark (1GB tensors, FP32)...")
    bench = BandwidthBenchmark(tensor_size_gb=1.0, num_iterations=10,
                              warmup_iterations=2, precision='fp32')
    results = bench.run()

    print("\nBandwidth Results:")
    print(f"  Tensor Size: {results['tensor_size_gb']:.1f}GB")
    print(f"  Bandwidth: {results['bandwidth_gbps']:.1f} GB/s")
    print(f"  Avg Time/Iter: {results['avg_time_per_iter_ms']:.2f}ms")

    if results['bandwidth_gbps'] > 0:
        print("\n  [OK] Bandwidth benchmark working correctly")
        return True
    else:
        print("\n  [X] Bandwidth benchmark failed")
        return False


def test_integrated_run():
    """Test complete workflow with power monitoring."""
    print_header("Testing Integrated Run (Benchmark + Power Monitoring)")

    gpu = GPUControl(gpu_id=0)

    # Set to 200W for test
    print("Setting power limit to 200W...")
    if not gpu.set_power_limit(200):
        print("  [X] Failed to set power limit (need Administrator)")
        return False

    time.sleep(2)

    # Run small GEMM with power monitoring
    print("\nRunning GEMM with power monitoring...")
    with PowerMonitorContext(gpu_id=0, sample_interval=0.5) as monitor:
        bench = GEMMBenchmark(matrix_size=2048, num_iterations=20,
                            warmup_iterations=2, precision='fp32')
        results = bench.run()

    power_stats = monitor.get_statistics()
    energy = monitor.calculate_energy()

    print("\nIntegrated Results:")
    print(f"  Performance: {results['tflops']:.2f} TFLOPS")
    print(f"  Average Power: {power_stats.get('avg_power_w', 0):.1f}W")
    print(f"  Total Energy: {energy:.1f}J")
    print(f"  Efficiency: {results['tflops'] / power_stats.get('avg_power_w', 1):.3f} TFLOPS/W")

    # Reset GPU
    gpu.reset_all()

    if energy > 0 and results['tflops'] > 0:
        print("\n  [OK] Integrated workflow working correctly")
        return True
    else:
        print("\n  [X] Integrated workflow failed")
        return False


def main():
    """Run all quick tests."""
    print("\n" + "="*70)
    print("  QUICK TEST SUITE - Validating Setup")
    print("="*70)

    # Check admin privileges
    if not check_admin_privileges():
        print("\n[!] WARNING: Not running as Administrator!")
        print("Some tests will fail without admin privileges.")
        print("For full validation, run as Administrator.\n")

    # Check CUDA availability
    try:
        import torch
        if not torch.cuda.is_available():
            print("\n[X] CUDA is not available!")
            print("Please ensure PyTorch with CUDA support is installed.")
            return
        print(f"\n[OK] CUDA is available: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("\n[X] PyTorch not installed!")
        print("Please install PyTorch with: uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126")
        return

    start_time = time.time()

    # Run tests
    results = {}
    results['GPU Control'] = test_gpu_control()
    results['Power Monitoring'] = test_power_monitoring()
    results['GEMM Benchmark'] = test_gemm_benchmark()
    results['ResNet-50 Benchmark'] = test_resnet50_benchmark()
    results['Bandwidth Benchmark'] = test_bandwidth_benchmark()
    results['Integrated Run'] = test_integrated_run()

    # Summary
    elapsed = time.time() - start_time

    print_header("Test Summary")
    all_passed = True
    for test_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status}: {test_name}")
        if not passed:
            all_passed = False

    print(f"\nTotal test time: {elapsed:.1f}s")

    if all_passed:
        print("\n" + "="*70)
        print("  [OK] ALL TESTS PASSED - Ready for full benchmark suite!")
        print("="*70)
        print("\nTo run full benchmarks:")
        print("  py benchmark_runner.py")
        print("\nEstimated full run time: ~3.5-4 hours")
    else:
        print("\n" + "="*70)
        print("  [!!] SOME TESTS FAILED - Please fix issues before running full suite")
        print("="*70)
        print("\nCommon issues:")
        print("  - Run as Administrator for power limiting")
        print("  - Ensure PyTorch with CUDA is installed")
        print("  - Check nvidia-smi is accessible")


if __name__ == "__main__":
    main()

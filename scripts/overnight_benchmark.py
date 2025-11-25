"""
Overnight Benchmark Runner - Extended Power Cap Sweep

Tests 7 power caps (100-285W) across all precisions for better efficiency curve.
Focused configuration for cleaner graphs:
- Power caps: 100, 125, 150, 175, 200, 250, 285W (7 levels)
- Precisions: FP32, FP16, TF32 (all 3)
- Batch size: 32 (only)
- Memory offset: 0 (only)
- Iterations: 3 per config

Expected time: ~2.1 hours (perfect for overnight)
Note: RTX 4070 Ti minimum power limit is 100W (cannot go lower)
"""

import os
import sys
import csv
import time
from datetime import datetime
from typing import List, Dict
from itertools import product

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.gpu_control import GPUControl, check_admin_privileges
from core.power_monitor import PowerMonitorContext
from benchmarks.gemm import GEMMBenchmark
from benchmarks.resnet50 import ResNet50Benchmark
from benchmarks.bandwidth import BandwidthBenchmark


class OvernightBenchmarkRunner:
    """Focused benchmark runner for extended power cap sweep."""

    def __init__(self, output_dir: str = "results"):
        """Initialize benchmark runner."""
        self.output_dir = output_dir
        self.gpu = GPUControl(gpu_id=0)

        # Create timestamped results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = os.path.join(output_dir, f"{timestamp}_overnight_9caps")
        os.makedirs(self.results_dir, exist_ok=True)

        print(f"Results will be saved to: {self.results_dir}\n")

        # Store all results
        self.all_results = []

    def generate_configurations(self) -> List[Dict]:
        """
        Generate configurations for extended power cap sweep.

        Returns:
            List of configuration dictionaries
        """
        # Extended power caps - 100W is minimum for RTX 4070 Ti
        power_caps = [100, 125, 150, 175, 200, 250, 285]

        # All precisions
        precisions = ['fp32', 'fp16', 'tf32']

        # Fixed parameters
        batch_size = 32
        mem_freq_offset = 0

        configs = []
        for power, precision in product(power_caps, precisions):
            configs.append({
                'power_cap': power,
                'precision': precision,
                'batch_size': batch_size,
                'mem_freq_offset': mem_freq_offset,
                'config_type': 'extended_power_sweep'
            })

        return configs

    def setup_gpu_config(self, config: Dict) -> bool:
        """Configure GPU for benchmark run."""
        success = True

        # Set power limit
        if not self.gpu.set_power_limit(config['power_cap']):
            print(f"  Warning: Failed to set power limit to {config['power_cap']}W")
            success = False

        # Reset memory clock to default
        self.gpu.reset_memory_clock()

        # Wait for settings to stabilize (longer for better consistency)
        time.sleep(5)
        
        # Additional cooldown to let GPU thermal state stabilize
        time.sleep(3)

        return success

    def run_single_benchmark(self, benchmark, config: Dict, iteration: int) -> Dict:
        """Run a single benchmark with power monitoring."""
        bench_name = benchmark.get_name()
        print(f"    Running {bench_name} (iteration {iteration + 1}/5)...")

        # Use faster sampling for bandwidth tests (they're very short, ~0.4s)
        # Need at least 2 samples for energy calculation, so sample every 0.1s
        is_bandwidth = 'Bandwidth' in bench_name or isinstance(benchmark, BandwidthBenchmark)
        sample_interval = 0.1 if is_bandwidth else 0.5
        
        # Run benchmark with power monitoring
        with PowerMonitorContext(gpu_id=0, sample_interval=sample_interval) as monitor:
            bench_results = benchmark.run()

        # Get power statistics
        power_stats = monitor.get_statistics()
        energy_joules = monitor.calculate_energy()

        # Combine results
        results = {
            **config,
            **bench_results,
            'iteration': iteration,
            'avg_power_w': power_stats.get('avg_power_w', 0),
            'min_power_w': power_stats.get('min_power_w', 0),
            'max_power_w': power_stats.get('max_power_w', 0),
            'avg_temp_c': power_stats.get('avg_temp_c', 0),
            'max_temp_c': power_stats.get('max_temp_c', 0),
            'avg_gpu_util_pct': power_stats.get('avg_gpu_util_pct', 0),
            'energy_j': energy_joules,
            'energy_kj': energy_joules / 1000,
        }

        # Calculate efficiency metrics
        if bench_results['benchmark'] == 'GEMM':
            results['tflops_per_watt'] = bench_results['tflops'] / power_stats.get('avg_power_w', 1)
            results['energy_per_tflop_j'] = energy_joules / bench_results['tflops'] if bench_results['tflops'] > 0 else 0
        elif bench_results['benchmark'] == 'ResNet50':
            results['images_per_joule'] = bench_results['total_images'] / energy_joules if energy_joules > 0 else 0
            results['joules_per_image'] = energy_joules / bench_results['total_images'] if bench_results['total_images'] > 0 else 0
        elif bench_results['benchmark'] == 'BandwidthTest':
            results['gb_per_joule'] = (bench_results['bandwidth_gbps'] * bench_results['total_time_s']) / energy_joules if energy_joules > 0 else 0

        # Calculate Energy-Delay Product (EDP)
        results['edp'] = energy_joules * bench_results['total_time_s']

        return results

    def run_configuration(self, config: Dict, config_num: int, total_configs: int):
        """Run all benchmarks for a single configuration."""
        print(f"\n{'='*70}")
        print(f"Configuration {config_num}/{total_configs}")
        print(f"  Power: {config['power_cap']}W | Precision: {config['precision'].upper()} | "
              f"Batch: {config['batch_size']}")
        print(f"{'='*70}")

        # Setup GPU configuration
        if not self.setup_gpu_config(config):
            print("  Warning: GPU configuration partially failed, but continuing...\n")

        # Verify current power limit
        current_power = self.gpu.get_current_power_limit()
        if current_power:
            print(f"  Verified power limit: {current_power:.1f}W\n")

        # Run each benchmark 5 times for better averaging (reduces noise)
        num_iterations = 5

        # 1. GEMM Benchmark
        print(f"  [1/3] GEMM Benchmark ({config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                gemm = GEMMBenchmark(matrix_size=4096, num_iterations=50,
                                    warmup_iterations=10, precision=config['precision'])
                results = self.run_single_benchmark(gemm, config, i)
                self.all_results.append(results)
                # Small delay between iterations for thermal stability
                if i < num_iterations - 1:
                    time.sleep(2)
            except Exception as e:
                print(f"    Error in GEMM benchmark iteration {i+1}: {e}")

        # 2. ResNet-50 Benchmark
        print(f"\n  [2/3] ResNet-50 Benchmark (batch={config['batch_size']}, {config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                resnet = ResNet50Benchmark(batch_size=config['batch_size'], num_iterations=50,
                                          warmup_iterations=10, precision=config['precision'])
                results = self.run_single_benchmark(resnet, config, i)
                self.all_results.append(results)
                # Small delay between iterations for thermal stability
                if i < num_iterations - 1:
                    time.sleep(2)
            except Exception as e:
                print(f"    Error in ResNet-50 benchmark iteration {i+1}: {e}")

        # 3. Bandwidth Benchmark
        print(f"\n  [3/3] Memory Bandwidth Benchmark ({config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                bandwidth = BandwidthBenchmark(tensor_size_gb=2.0, num_iterations=30,
                                               warmup_iterations=5, precision=config['precision'])
                results = self.run_single_benchmark(bandwidth, config, i)
                self.all_results.append(results)
                # Small delay between iterations for thermal stability
                if i < num_iterations - 1:
                    time.sleep(2)
            except Exception as e:
                print(f"    Error in Bandwidth benchmark iteration {i+1}: {e}")

    def save_results(self):
        """Save all results to CSV file."""
        if not self.all_results:
            print("No results to save.")
            return

        output_file = os.path.join(self.results_dir, "raw_data.csv")

        # Get all unique keys from results
        fieldnames = set()
        for result in self.all_results:
            fieldnames.update(result.keys())
        fieldnames = sorted(list(fieldnames))

        # Write to CSV
        with open(output_file, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.all_results)

        print(f"\n{'='*70}")
        print(f"Results saved to: {output_file}")
        print(f"Total benchmark runs: {len(self.all_results)}")
        print(f"{'='*70}\n")

    def run(self):
        """Run the overnight benchmarking suite."""
        print("\n" + "="*70)
        print("GPU POWER-LIMITING BENCHMARKS - OVERNIGHT RUN")
        print("Extended Power Cap Sweep: 9 power levels (50-285W)")
        print("="*70)

        # Check admin privileges
        if not check_admin_privileges():
            print("\n[!] WARNING: Not running as Administrator!")
            print("Power limiting will fail. Please run as Administrator.\n")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("Exiting...")
                return

        # Get GPU info
        print("\nGPU Information:")
        info = self.gpu.get_gpu_info()
        for key, value in info.items():
            print(f"  {key}: {value}")

        # Enable persistence mode
        self.gpu.enable_persistence_mode()

        # Generate configurations
        configs = self.generate_configurations()
        total_configs = len(configs)

        print(f"\nBenchmark Configuration:")
        print(f"  Power caps: 100, 125, 150, 175, 200, 250, 285W (7 levels)")
        print(f"  Note: 100W is minimum for RTX 4070 Ti")
        print(f"  Precisions: FP32, FP16, TF32 (3 types)")
        print(f"  Batch size: 32 (fixed)")
        print(f"  Iterations per benchmark: 5")
        print(f"  Benchmarks: GEMM, ResNet-50, Bandwidth")
        print(f"\nTotal configurations: {total_configs}")
        print(f"Total benchmark runs: {total_configs * 5 * 3} (configs × benchmarks × iterations)")
        print(f"Estimated time: ~{(total_configs * 3.5 / 60):.1f} hours\n")

        response = input("Start benchmarking? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            return

        # Record start time
        start_time = time.time()

        # Run all configurations
        try:
            for i, config in enumerate(configs, 1):
                self.run_configuration(config, i, total_configs)
                
                # Cooldown period between configurations for thermal stability
                if i < total_configs:
                    print(f"\n  Cooldown period (5 seconds)...")
                    time.sleep(5)

                # Save intermediate results every 5 configs
                if i % 5 == 0:
                    self.save_results()
                    elapsed = (time.time() - start_time) / 3600
                    remaining = ((total_configs - i) / i) * elapsed
                    print(f"\nIntermediate results saved.")
                    print(f"Progress: {i}/{total_configs} ({i/total_configs*100:.1f}%)")
                    print(f"Elapsed: {elapsed:.2f}h | Estimated remaining: {remaining:.2f}h\n")

        except KeyboardInterrupt:
            print("\n\nBenchmarking interrupted by user!")
        except Exception as e:
            print(f"\n\nError during benchmarking: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Reset GPU to default state
            print("\nResetting GPU to default state...")
            self.gpu.reset_all()

            # Save final results
            self.save_results()

            # Print summary
            elapsed_time = time.time() - start_time
            print(f"\n{'='*70}")
            print(f"BENCHMARKING COMPLETE")
            print(f"{'='*70}")
            print(f"Total time: {elapsed_time/3600:.2f} hours")
            print(f"Results directory: {self.results_dir}")
            print(f"\nNext steps:")
            print(f"  1. Run analysis: python analyze_correct_data.py")
            print(f"  2. Generate plots: python create_simple_plots_v2.py")
            print(f"  3. Check results: {self.results_dir}/raw_data.csv")
            print(f"{'='*70}\n")


def main():
    """Main entry point."""
    runner = OvernightBenchmarkRunner()
    runner.run()


if __name__ == "__main__":
    main()

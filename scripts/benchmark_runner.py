"""
Benchmark Runner - Main Orchestration Script

Runs comprehensive GPU benchmarking suite across all parameter combinations:
- Power caps: 100W, 150W, 200W, 250W, 285W
- Precisions: FP32, TF32, FP16
- Batch sizes: 1, 8, 32, 128
- Memory frequency: -500MHz, 0, +500MHz

Automatically manages GPU settings, power monitoring, and data collection.
"""

import os
import sys
import csv
import time
from datetime import datetime
from typing import List, Dict, Tuple
from itertools import product

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.gpu_control import GPUControl, check_admin_privileges
from core.power_monitor import PowerMonitorContext
from benchmarks.gemm import GEMMBenchmark
from benchmarks.resnet50 import ResNet50Benchmark
from benchmarks.bandwidth import BandwidthBenchmark


class BenchmarkRunner:
    """Orchestrates comprehensive GPU benchmarking suite."""

    def __init__(self, output_dir: str = "results"):
        """
        Initialize benchmark runner.

        Args:
            output_dir: Base directory for results (default: 'results')
        """
        self.output_dir = output_dir
        self.gpu = GPUControl(gpu_id=0)

        # Create timestamped results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = os.path.join(output_dir, timestamp)
        os.makedirs(self.results_dir, exist_ok=True)

        print(f"Results will be saved to: {self.results_dir}\n")

        # Store all results
        self.all_results = []

    def generate_configurations(self) -> List[Dict]:
        """
        Generate all benchmark configurations.

        Returns:
            List of configuration dictionaries
        """
        configs = []

        # Power caps to test
        power_caps = [100, 150, 200, 250, 285]

        # Core experiment: Power + Precision + Batch Size
        precisions = ['fp32', 'tf32', 'fp16']
        batch_sizes = [1, 8, 32, 128]

        # Config 1: Power cap sweep with FP32 baseline (3 batch sizes)
        for power, batch in product(power_caps, [8, 32, 128]):
            configs.append({
                'power_cap': power,
                'precision': 'fp32',
                'batch_size': batch,
                'mem_freq_offset': 0,
                'config_type': 'power_sweep'
            })

        # Config 2: Precision comparison at key power points
        key_power_points = [150, 200, 285]
        for power, precision, batch in product(key_power_points, precisions, [8, 32, 128]):
            configs.append({
                'power_cap': power,
                'precision': precision,
                'batch_size': batch,
                'mem_freq_offset': 0,
                'config_type': 'precision_comparison'
            })

        # Config 3: Batch size 1 cases (poor utilization demo)
        for power in [150, 200, 285]:
            configs.append({
                'power_cap': power,
                'precision': 'fp32',
                'batch_size': 1,
                'mem_freq_offset': 0,
                'config_type': 'batch_size_demo'
            })

        # Config 4: Memory frequency sweep (focused on bandwidth test)
        mem_freq_offsets = [-500, 0, 500]
        for power, mem_offset in product(power_caps, mem_freq_offsets):
            configs.append({
                'power_cap': power,
                'precision': 'fp32',
                'batch_size': 32,
                'mem_freq_offset': mem_offset,
                'config_type': 'memory_freq_sweep'
            })

        # Remove duplicates (some configs overlap)
        unique_configs = []
        seen = set()
        for config in configs:
            key = (config['power_cap'], config['precision'],
                   config['batch_size'], config['mem_freq_offset'])
            if key not in seen:
                seen.add(key)
                unique_configs.append(config)

        return unique_configs

    def setup_gpu_config(self, config: Dict) -> bool:
        """
        Configure GPU for benchmark run.

        Args:
            config: Configuration dictionary

        Returns:
            True if successful, False otherwise
        """
        success = True

        # Set power limit
        if not self.gpu.set_power_limit(config['power_cap']):
            print(f"  Warning: Failed to set power limit to {config['power_cap']}W")
            success = False

        # Set memory frequency offset if needed
        if config['mem_freq_offset'] != 0:
            if not self.gpu.set_memory_clock_offset(config['mem_freq_offset']):
                print(f"  Warning: Failed to set memory offset to {config['mem_freq_offset']}MHz")
                # Don't fail completely - continue with baseline memory freq
        else:
            # Reset memory clock to default
            self.gpu.reset_memory_clock()

        # Wait for settings to stabilize
        time.sleep(2)

        return success

    def run_single_benchmark(self, benchmark, config: Dict, iteration: int) -> Dict:
        """
        Run a single benchmark with power monitoring.

        Args:
            benchmark: Benchmark instance
            config: Configuration dictionary
            iteration: Iteration number

        Returns:
            Results dictionary
        """
        bench_name = benchmark.get_name()
        print(f"    Running {bench_name} (iteration {iteration + 1}/3)...")

        # Run benchmark with power monitoring
        with PowerMonitorContext(gpu_id=0, sample_interval=0.5) as monitor:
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
        elif bench_results['benchmark'] == 'Bandwidth':
            results['gb_per_joule'] = (bench_results['bandwidth_gbps'] * bench_results['total_time_s']) / energy_joules if energy_joules > 0 else 0

        # Calculate Energy-Delay Product (EDP)
        results['edp'] = energy_joules * bench_results['total_time_s']

        return results

    def run_configuration(self, config: Dict, config_num: int, total_configs: int):
        """
        Run all benchmarks for a single configuration.

        Args:
            config: Configuration dictionary
            config_num: Configuration number
            total_configs: Total number of configurations
        """
        print(f"\n{'='*70}")
        print(f"Configuration {config_num}/{total_configs}")
        print(f"  Power: {config['power_cap']}W | Precision: {config['precision'].upper()} | "
              f"Batch: {config['batch_size']} | Mem Offset: {config['mem_freq_offset']:+d}MHz")
        print(f"{'='*70}")

        # Setup GPU configuration
        if not self.setup_gpu_config(config):
            print("  Warning: GPU configuration partially failed, but continuing...\n")

        # Verify current power limit
        current_power = self.gpu.get_current_power_limit()
        if current_power:
            print(f"  Verified power limit: {current_power:.1f}W\n")

        # Run each benchmark 3 times
        num_iterations = 3

        # 1. GEMM Benchmark
        print(f"  [1/3] GEMM Benchmark ({config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                gemm = GEMMBenchmark(matrix_size=4096, num_iterations=50,
                                    warmup_iterations=5, precision=config['precision'])
                results = self.run_single_benchmark(gemm, config, i)
                self.all_results.append(results)
            except Exception as e:
                print(f"    Error in GEMM benchmark iteration {i+1}: {e}")

        # 2. ResNet-50 Benchmark
        print(f"\n  [2/3] ResNet-50 Benchmark (batch={config['batch_size']}, {config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                resnet = ResNet50Benchmark(batch_size=config['batch_size'], num_iterations=50,
                                          warmup_iterations=5, precision=config['precision'])
                results = self.run_single_benchmark(resnet, config, i)
                self.all_results.append(results)
            except Exception as e:
                print(f"    Error in ResNet-50 benchmark iteration {i+1}: {e}")

        # 3. Bandwidth Benchmark (only for memory freq sweep or baseline)
        if config['mem_freq_offset'] != 0 or config['config_type'] in ['power_sweep', 'memory_freq_sweep']:
            print(f"\n  [3/3] Memory Bandwidth Benchmark ({config['precision'].upper()})")
            for i in range(num_iterations):
                try:
                    bandwidth = BandwidthBenchmark(tensor_size_gb=2.0, num_iterations=30,
                                                   warmup_iterations=3, precision=config['precision'])
                    results = self.run_single_benchmark(bandwidth, config, i)
                    self.all_results.append(results)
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
        """Run the complete benchmarking suite."""
        print("\n" + "="*70)
        print("GPU POWER-LIMITING BENCHMARKS - FULL SUITE")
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

        print(f"\nTotal configurations to test: {total_configs}")
        print(f"Estimated time: ~{(total_configs * 2.5 / 60):.1f} hours\n")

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

                # Save intermediate results every 10 configs
                if i % 10 == 0:
                    self.save_results()
                    print(f"\nIntermediate results saved. Progress: {i}/{total_configs}\n")

        except KeyboardInterrupt:
            print("\n\nBenchmarking interrupted by user!")
        except Exception as e:
            print(f"\n\nError during benchmarking: {e}")
        finally:
            # Reset GPU to default state
            print("\nResetting GPU to default state...")
            self.gpu.reset_all()

            # Save final results
            self.save_results()

            # Print summary
            elapsed_time = time.time() - start_time
            print(f"Total benchmarking time: {elapsed_time/3600:.2f} hours")
            print(f"\nNext steps:")
            print(f"  1. Run analysis: py analyze_results.py {self.results_dir}")
            print(f"  2. Check results: {self.results_dir}/raw_data.csv")


def main():
    """Main entry point."""
    runner = BenchmarkRunner()
    runner.run()


if __name__ == "__main__":
    main()

"""
Rerun Bandwidth Benchmarks Only

Reruns only bandwidth benchmarks (FP32 and FP16, no TF32) and updates
the existing CSV file in place by replacing old bandwidth rows with new ones.
"""

import os
import sys
import csv
import time
import pandas as pd
from datetime import datetime
from typing import List, Dict
from itertools import product

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpu_control import GPUControl, check_admin_privileges
from power_monitor import PowerMonitorContext
from benchmarks.bandwidth import BandwidthBenchmark


class BandwidthRerun:
    """Reruns bandwidth benchmarks and updates existing CSV."""

    def __init__(self, results_dir: str):
        """
        Initialize bandwidth rerun.
        
        Args:
            results_dir: Path to results directory containing raw_data.csv
        """
        self.results_dir = results_dir
        self.csv_path = os.path.join(results_dir, "raw_data.csv")
        self.gpu = GPUControl(gpu_id=0)
        
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Results file not found: {self.csv_path}")
        
        print(f"Results directory: {self.results_dir}")
        print(f"CSV file: {self.csv_path}\n")
        
        # Store new results
        self.new_results = []

    def generate_configurations(self) -> List[Dict]:
        """Generate bandwidth-only configurations (FP32 and FP16 only)."""
        # Power caps from the overnight run
        power_caps = [100, 125, 150, 175, 200, 250, 285]
        
        # Only FP32 and FP16 (no TF32 for bandwidth)
        precisions = ['fp32', 'fp16']
        
        configs = []
        for power, precision in product(power_caps, precisions):
            configs.append({
                'power_cap': power,
                'precision': precision,
                'batch_size': 32,  # Fixed for overnight run
                'mem_freq_offset': 0,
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
        
        # Wait for settings to stabilize
        time.sleep(5)
        time.sleep(3)  # Additional cooldown
        
        return success

    def run_single_benchmark(self, benchmark, config: Dict, iteration: int) -> Dict:
        """Run a single benchmark with power monitoring."""
        bench_name = benchmark.get_name()
        print(f"    Running {bench_name} (iteration {iteration + 1}/5)...")

        # Use faster sampling for bandwidth tests (they're very short, ~0.4s)
        # Need at least 2 samples for energy calculation, so sample every 0.1s
        sample_interval = 0.1
        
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

        # Calculate efficiency metrics for bandwidth
        if energy_joules > 0:
            results['gb_per_joule'] = (bench_results['bandwidth_gbps'] * bench_results['total_time_s']) / energy_joules
        else:
            results['gb_per_joule'] = 0

        # Calculate Energy-Delay Product (EDP)
        results['edp'] = energy_joules * bench_results['total_time_s']

        return results

    def run_configuration(self, config: Dict, config_num: int, total_configs: int):
        """Run bandwidth benchmark for a single configuration."""
        print(f"\n{'='*70}")
        print(f"Configuration {config_num}/{total_configs}")
        print(f"  Power: {config['power_cap']}W | Precision: {config['precision'].upper()}")
        print(f"{'='*70}")

        # Setup GPU configuration
        if not self.setup_gpu_config(config):
            print("  Warning: GPU configuration partially failed, but continuing...\n")

        # Verify current power limit
        current_power = self.gpu.get_current_power_limit()
        if current_power:
            print(f"  Verified power limit: {current_power:.1f}W\n")

        # Run benchmark 5 times
        num_iterations = 5
        
        print(f"  Bandwidth Benchmark ({config['precision'].upper()})")
        for i in range(num_iterations):
            try:
                bandwidth = BandwidthBenchmark(tensor_size_gb=2.0, num_iterations=30,
                                               warmup_iterations=5, precision=config['precision'])
                results = self.run_single_benchmark(bandwidth, config, i)
                self.new_results.append(results)
                # Small delay between iterations for thermal stability
                if i < num_iterations - 1:
                    time.sleep(2)
            except Exception as e:
                print(f"    Error in Bandwidth benchmark iteration {i+1}: {e}")
        
        # Cooldown between configurations
        if config_num < total_configs:
            print(f"\n  Cooldown period (5 seconds)...")
            time.sleep(5)

    def update_csv(self):
        """Update CSV by removing old bandwidth rows and adding new ones."""
        print(f"\n{'='*70}")
        print("  UPDATING CSV FILE")
        print(f"{'='*70}\n")
        
        # Load existing CSV
        print(f"Loading existing data from: {self.csv_path}")
        df = pd.read_csv(self.csv_path)
        print(f"  Original rows: {len(df)}")
        
        # Remove old bandwidth rows
        df_clean = df[df['benchmark'] != 'Bandwidth'].copy()
        print(f"  After removing bandwidth rows: {len(df_clean)}")
        
        # Convert new results to DataFrame
        if not self.new_results:
            print("  Warning: No new results to add!")
            return
        
        df_new = pd.DataFrame(self.new_results)
        print(f"  New bandwidth rows: {len(df_new)}")
        
        # Combine
        df_updated = pd.concat([df_clean, df_new], ignore_index=True)
        print(f"  Total rows after update: {len(df_updated)}")
        
        # Get all columns (union of old and new)
        all_columns = sorted(list(set(df_clean.columns) | set(df_new.columns)))
        
        # Reorder columns to match original order as much as possible
        original_cols = list(df.columns)
        new_cols = [c for c in original_cols if c in all_columns]
        remaining_cols = [c for c in all_columns if c not in original_cols]
        final_cols = new_cols + remaining_cols
        
        # Save updated CSV
        df_updated[final_cols].to_csv(self.csv_path, index=False)
        print(f"\n  [OK] Updated CSV saved to: {self.csv_path}")
        
        # Show summary
        print(f"\n  Summary:")
        print(f"    Removed: {len(df) - len(df_clean)} old bandwidth rows")
        print(f"    Added: {len(df_new)} new bandwidth rows")
        print(f"    Net change: {len(df_new) - (len(df) - len(df_clean))} rows")

    def run(self):
        """Run the bandwidth rerun."""
        print("\n" + "="*70)
        print("  BANDWIDTH BENCHMARK RERUN")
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
        print(f"  Precisions: FP32, FP16 (2 types)")
        print(f"  Iterations per config: 5")
        print(f"  Total configurations: {total_configs}")
        print(f"  Total benchmark runs: {total_configs * 5}")
        print(f"  Estimated time: ~{(total_configs * 0.5 / 60):.1f} hours\n")
        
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
                
                # Save intermediate results every 5 configs
                if i % 5 == 0:
                    print(f"\nProgress: {i}/{total_configs} ({i/total_configs*100:.1f}%)\n")
        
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
            
            # Update CSV with new results
            if self.new_results:
                self.update_csv()
            
            # Print summary
            elapsed_time = time.time() - start_time
            print(f"\n{'='*70}")
            print(f"BENCHMARKING COMPLETE")
            print(f"{'='*70}")
            print(f"Total time: {elapsed_time/3600:.2f} hours")
            print(f"Results updated in: {self.csv_path}")
            print(f"{'='*70}\n")


def main():
    """Main entry point."""
    # Default to the most recent overnight run
    default_dir = "results/20251125_015902_overnight_9caps"
    
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        results_dir = default_dir
        print(f"Using default results directory: {results_dir}")
        print("(You can specify a different directory as an argument)\n")
    
    runner = BandwidthRerun(results_dir)
    runner.run()


if __name__ == "__main__":
    main()


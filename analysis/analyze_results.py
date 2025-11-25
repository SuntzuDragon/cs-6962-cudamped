"""
Results Analysis and Visualization

Loads benchmark results and generates comprehensive analysis plots for presentation:
1. Power vs Performance Pareto Frontier
2. Performance/Watt vs Power Cap
3. Precision Comparison
4. Batch Size Impact on Efficiency
5. Energy-Delay Product Heatmap
6. Workload Characterization
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


class ResultsAnalyzer:
    """Analyzes and visualizes benchmark results."""

    def __init__(self, results_dir: str):
        """
        Initialize analyzer.

        Args:
            results_dir: Directory containing raw_data.csv
        """
        self.results_dir = results_dir
        self.plots_dir = os.path.join(results_dir, "plots")
        os.makedirs(self.plots_dir, exist_ok=True)

        # Load data
        self.df = self.load_data()

    def load_data(self) -> pd.DataFrame:
        """Load and preprocess results data."""
        csv_path = os.path.join(self.results_dir, "raw_data.csv")

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Results file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        # Calculate averages across iterations
        groupby_cols = ['power_cap', 'precision', 'batch_size', 'mem_freq_offset', 'benchmark']
        df_avg = df.groupby(groupby_cols).agg({
            'avg_power_w': 'mean',
            'energy_j': 'mean',
            'energy_kj': 'mean',
            'throughput_metric': 'mean',
            'total_time_s': 'mean',
            'avg_temp_c': 'mean',
            'edp': 'mean',
        }).reset_index()

        # Calculate efficiency metrics
        df_avg['perf_per_watt'] = df_avg['throughput_metric'] / df_avg['avg_power_w']

        return df_avg

    def plot_power_vs_performance(self):
        """Plot 1: Power vs Performance Pareto Frontier."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        benchmarks = ['GEMM', 'ResNet50', 'Bandwidth']
        titles = ['GEMM (Compute-Bound)', 'ResNet-50 (ML Inference)', 'Memory Bandwidth']
        y_labels = ['TFLOPS', 'Images/sec', 'GB/s']

        for idx, (benchmark, title, ylabel) in enumerate(zip(benchmarks, titles, y_labels)):
            ax = axes[idx]

            # Filter data for this benchmark
            df_bench = self.df[(self.df['benchmark'] == benchmark) &
                               (self.df['mem_freq_offset'] == 0) &
                               (self.df['batch_size'] == 32)]

            for precision in ['fp32', 'tf32', 'fp16']:
                df_prec = df_bench[df_bench['precision'] == precision]
                if len(df_prec) > 0:
                    df_prec = df_prec.sort_values('power_cap')
                    ax.plot(df_prec['avg_power_w'], df_prec['throughput_metric'],
                           marker='o', label=precision.upper(), linewidth=2, markersize=8)

            ax.set_xlabel('Average Power (W)', fontsize=12, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '1_power_vs_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 1_power_vs_performance.png")

    def plot_efficiency_vs_power(self):
        """Plot 2: Performance/Watt vs Power Cap."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        benchmarks = ['GEMM', 'ResNet50', 'Bandwidth']
        titles = ['GEMM Efficiency', 'ResNet-50 Efficiency', 'Bandwidth Efficiency']
        y_labels = ['TFLOPS/Watt', 'Images/J', 'GB/J']

        for idx, (benchmark, title, ylabel) in enumerate(zip(benchmarks, titles, y_labels)):
            ax = axes[idx]

            df_bench = self.df[(self.df['benchmark'] == benchmark) &
                               (self.df['mem_freq_offset'] == 0) &
                               (self.df['batch_size'] == 32)]

            for precision in ['fp32', 'tf32', 'fp16']:
                df_prec = df_bench[df_bench['precision'] == precision]
                if len(df_prec) > 0:
                    df_prec = df_prec.sort_values('power_cap')
                    ax.plot(df_prec['power_cap'], df_prec['perf_per_watt'],
                           marker='o', label=precision.upper(), linewidth=2, markersize=8)

            # Mark optimal point
            if len(df_bench) > 0:
                optimal = df_bench.loc[df_bench['perf_per_watt'].idxmax()]
                ax.axvline(optimal['power_cap'], color='red', linestyle='--', alpha=0.5, label='Optimal')

            ax.set_xlabel('Power Cap (W)', fontsize=12, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '2_efficiency_vs_power.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 2_efficiency_vs_power.png")

    def plot_precision_comparison(self):
        """Plot 3: Precision Comparison Bar Chart."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        benchmarks = ['GEMM', 'ResNet50']
        titles = ['GEMM Performance', 'ResNet-50 Performance']

        for idx, (benchmark, title) in enumerate(zip(benchmarks, titles)):
            ax = axes[idx]

            # Filter at 200W, batch 32
            df_bench = self.df[(self.df['benchmark'] == benchmark) &
                               (self.df['power_cap'] == 200) &
                               (self.df['batch_size'] == 32) &
                               (self.df['mem_freq_offset'] == 0)]

            if len(df_bench) == 0:
                continue

            precisions = ['fp32', 'tf32', 'fp16']
            df_bench = df_bench[df_bench['precision'].isin(precisions)]

            # Create grouped bars
            x = np.arange(len(precisions))
            width = 0.35

            throughput = [df_bench[df_bench['precision'] == p]['throughput_metric'].values[0]
                         if len(df_bench[df_bench['precision'] == p]) > 0 else 0
                         for p in precisions]
            efficiency = [df_bench[df_bench['precision'] == p]['perf_per_watt'].values[0]
                         if len(df_bench[df_bench['precision'] == p]) > 0 else 0
                         for p in precisions]

            # Normalize to FP32
            throughput_norm = [t / throughput[0] * 100 if throughput[0] > 0 else 0 for t in throughput]
            efficiency_norm = [e / efficiency[0] * 100 if efficiency[0] > 0 else 0 for e in efficiency]

            bars1 = ax.bar(x - width/2, throughput_norm, width, label='Performance', alpha=0.8)
            bars2 = ax.bar(x + width/2, efficiency_norm, width, label='Efficiency', alpha=0.8)

            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.0f}%', ha='center', va='bottom', fontsize=9)

            ax.set_ylabel('% of FP32 Baseline', fontsize=12, fontweight='bold')
            ax.set_title(f'{title} (200W, Batch 32)', fontsize=13, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([p.upper() for p in precisions], fontsize=11)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(100, color='black', linestyle='--', alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '3_precision_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 3_precision_comparison.png")

    def plot_batch_size_impact(self):
        """Plot 4: Batch Size Impact on Efficiency."""
        fig, ax = plt.subplots(figsize=(12, 6))

        # ResNet-50 at different power caps
        df_resnet = self.df[(self.df['benchmark'] == 'ResNet50') &
                            (self.df['precision'] == 'fp32') &
                            (self.df['mem_freq_offset'] == 0)]

        power_caps = [150, 200, 285]
        for power in power_caps:
            df_power = df_resnet[df_resnet['power_cap'] == power]
            if len(df_power) > 0:
                df_power = df_power.sort_values('batch_size')
                # Calculate images per joule
                images_per_joule = df_power['throughput_metric'] * df_power['total_time_s'] / df_power['energy_j']
                ax.plot(df_power['batch_size'], images_per_joule,
                       marker='o', label=f'{power}W', linewidth=2, markersize=8)

        ax.set_xlabel('Batch Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('Energy Efficiency (Images/Joule)', fontsize=12, fontweight='bold')
        ax.set_title('Batch Size Impact on Energy Efficiency (ResNet-50, FP32)', fontsize=13, fontweight='bold')
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 8, 32, 128])
        ax.set_xticklabels(['1', '8', '32', '128'])
        ax.legend(title='Power Cap', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '4_batch_size_impact.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 4_batch_size_impact.png")

    def plot_edp_heatmap(self):
        """Plot 5: Energy-Delay Product Heatmap."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        benchmarks = ['GEMM', 'ResNet50']
        titles = ['GEMM EDP', 'ResNet-50 EDP']

        for idx, (benchmark, title) in enumerate(zip(benchmarks, titles)):
            ax = axes[idx]

            # Filter data
            df_bench = self.df[(self.df['benchmark'] == benchmark) &
                               (self.df['mem_freq_offset'] == 0) &
                               (self.df['precision'] == 'fp32')]

            if len(df_bench) == 0:
                continue

            # Pivot for heatmap
            pivot = df_bench.pivot_table(values='edp', index='batch_size',
                                         columns='power_cap', aggfunc='mean')

            # Normalize EDP (lower is better)
            pivot_norm = pivot / pivot.min().min()

            sns.heatmap(pivot_norm, annot=True, fmt='.2f', cmap='RdYlGn_r',
                       ax=ax, cbar_kws={'label': 'Normalized EDP (lower is better)'})

            ax.set_xlabel('Power Cap (W)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Batch Size', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=13, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '5_edp_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 5_edp_heatmap.png")

    def plot_workload_characterization(self):
        """Plot 6: Workload Characterization."""
        fig, ax = plt.subplots(figsize=(12, 6))

        # Compare performance retention at 150W vs 285W
        benchmarks = ['GEMM', 'ResNet50', 'Bandwidth']
        precisions = ['fp32', 'fp16']

        x = np.arange(len(benchmarks))
        width = 0.35

        for i, precision in enumerate(precisions):
            perf_retention = []

            for benchmark in benchmarks:
                # Get performance at 285W (baseline)
                df_high = self.df[(self.df['benchmark'] == benchmark) &
                                 (self.df['power_cap'] == 285) &
                                 (self.df['precision'] == precision) &
                                 (self.df['batch_size'] == 32) &
                                 (self.df['mem_freq_offset'] == 0)]

                # Get performance at 150W
                df_low = self.df[(self.df['benchmark'] == benchmark) &
                                (self.df['power_cap'] == 150) &
                                (self.df['precision'] == precision) &
                                (self.df['batch_size'] == 32) &
                                (self.df['mem_freq_offset'] == 0)]

                if len(df_high) > 0 and len(df_low) > 0:
                    retention = (df_low['throughput_metric'].values[0] /
                               df_high['throughput_metric'].values[0] * 100)
                    perf_retention.append(retention)
                else:
                    perf_retention.append(0)

            bars = ax.bar(x + i * width, perf_retention, width,
                         label=precision.upper(), alpha=0.8)

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=10)

        ax.set_ylabel('Performance Retention at 150W (%)', fontsize=12, fontweight='bold')
        ax.set_title('Workload Sensitivity to Power Capping (150W vs 285W)', fontsize=13, fontweight='bold')
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(benchmarks, fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(100, color='red', linestyle='--', alpha=0.5, label='100% Retention')
        ax.set_ylim(0, 110)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '6_workload_characterization.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  [OK] Saved: 6_workload_characterization.png")

    def generate_summary_report(self):
        """Generate text summary of key findings."""
        report_path = os.path.join(self.results_dir, "summary_report.txt")

        with open(report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("  GPU POWER-LIMITING BENCHMARKS - SUMMARY REPORT\n")
            f.write("="*70 + "\n\n")

            # Find optimal configurations
            f.write("KEY FINDINGS:\n")
            f.write("-" * 70 + "\n\n")

            # 1. Best efficiency point
            for benchmark in ['GEMM', 'ResNet50']:
                df_bench = self.df[(self.df['benchmark'] == benchmark) &
                                   (self.df['mem_freq_offset'] == 0) &
                                   (self.df['batch_size'] == 32)]

                if len(df_bench) > 0:
                    optimal = df_bench.loc[df_bench['perf_per_watt'].idxmax()]
                    f.write(f"{benchmark} Optimal Configuration:\n")
                    f.write(f"  Power Cap: {optimal['power_cap']:.0f}W\n")
                    f.write(f"  Precision: {optimal['precision'].upper()}\n")
                    f.write(f"  Efficiency: {optimal['perf_per_watt']:.3f} (metric/watt)\n")
                    f.write(f"  Performance: {optimal['throughput_metric']:.2f} {optimal.get('throughput_unit', '')}\n")
                    f.write(f"  Average Power: {optimal['avg_power_w']:.1f}W\n")
                    f.write("\n")

            # 2. Precision comparison
            f.write("\nPRECISION IMPACT (at 200W, Batch 32):\n")
            f.write("-" * 70 + "\n")
            for benchmark in ['GEMM', 'ResNet50']:
                df_bench = self.df[(self.df['benchmark'] == benchmark) &
                                   (self.df['power_cap'] == 200) &
                                   (self.df['batch_size'] == 32)]

                if len(df_bench) > 0:
                    fp32_perf = df_bench[df_bench['precision'] == 'fp32']['throughput_metric'].values[0] if len(df_bench[df_bench['precision'] == 'fp32']) > 0 else 0
                    fp16_perf = df_bench[df_bench['precision'] == 'fp16']['throughput_metric'].values[0] if len(df_bench[df_bench['precision'] == 'fp16']) > 0 else 0

                    if fp32_perf > 0 and fp16_perf > 0:
                        speedup = fp16_perf / fp32_perf
                        f.write(f"\n{benchmark}:\n")
                        f.write(f"  FP16 vs FP32 Speedup: {speedup:.2f}x\n")

            f.write("\n" + "="*70 + "\n")

        print(f"  [OK] Saved: summary_report.txt")

    def analyze_all(self):
        """Run all analysis and generate plots."""
        print("\n" + "="*70)
        print("  ANALYZING RESULTS AND GENERATING PLOTS")
        print("="*70 + "\n")

        print(f"Loading data from: {self.results_dir}")
        print(f"Total data points: {len(self.df)}\n")

        print("Generating plots:")
        self.plot_power_vs_performance()
        self.plot_efficiency_vs_power()
        self.plot_precision_comparison()
        self.plot_batch_size_impact()
        self.plot_edp_heatmap()
        self.plot_workload_characterization()

        print("\nGenerating summary report:")
        self.generate_summary_report()

        print("\n" + "="*70)
        print(f"  [OK] Analysis complete! Plots saved to: {self.plots_dir}")
        print("="*70 + "\n")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: py analyze_results.py <results_directory>")
        print("\nExample:")
        print("  py analyze_results.py results/20241124_153000")
        return

    results_dir = sys.argv[1]

    if not os.path.exists(results_dir):
        print(f"Error: Directory not found: {results_dir}")
        return

    analyzer = ResultsAnalyzer(results_dir)
    analyzer.analyze_all()


if __name__ == "__main__":
    main()

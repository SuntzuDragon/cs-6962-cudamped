"""
Create plots from benchmark results.

Usage:
    python create_plots_from_results.py [results_dir] [output_dir]
    
    results_dir: Path to results directory containing raw_data.csv (default: prompts)
    output_dir: Path to save plots (default: results_dir/plots)
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os


def load_data(results_dir):
    """Load raw_data.csv from results directory."""
    results_path = Path(results_dir)
    csv_path = results_path / "raw_data.csv"
    
    if not csv_path.exists():
        raise FileNotFoundError(f"Results file not found: {csv_path}")
    
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows")
    return df


def plot_power_vs_performance(df, output_dir):
    """Plot 1: Throughput vs Power (by workload) with all power caps."""
    fig_path = output_dir / "power_vs_performance.png"
    
    plt.figure(figsize=(13.5, 4.8))
    
    bench_specs = [
        ("GEMM", "tflops", "TFLOPs", "Compute-Bound"),
        ("ResNet50", "images_per_second", "Images/s", "ML Inference"),
        ("Bandwidth", "bandwidth_gbps", "GB/s", "Memory-Bound"),
    ]
    
    for i, (bench, valcol, ylabel, desc) in enumerate(bench_specs, start=1):
        ax = plt.subplot(1, 3, i)
        sub = df[df["benchmark"] == bench].dropna(subset=[valcol, "avg_power_w"])
        
        if sub.empty:
            ax.text(0.5, 0.5, f"No data for {bench}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"{bench} ({desc})")
            continue
        
        g = (
            sub.groupby(["precision", "power_cap"])[[valcol, "avg_power_w"]]
            .mean()
            .reset_index()
        )
        
        for prec, d in g.groupby("precision"):
            d = d.sort_values("power_cap")
            ax.plot(d["power_cap"], d[valcol], marker="o", label=prec.upper(), linewidth=2, markersize=6)
        
        ax.set_title(f"{bench} ({desc})", fontsize=12, fontweight='bold')
        ax.set_xlabel("Power Cap (W)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if bench == "Bandwidth" and not g.empty:
            ymax = g[valcol].max() * 1.05
            ax.set_ylim(0, ymax)
        
        if i == 1:
            ax.legend(frameon=True, fontsize=9)
    
    plt.suptitle("Performance vs Power Consumption", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220, bbox_inches='tight')
    plt.close()
    
    print(f"  [OK] Saved: {fig_path}")
    return fig_path


def plot_efficiency_vs_power(df, output_dir):
    """Plot 2: Energy Efficiency vs Power Cap (per Joule)."""
    fig_path = output_dir / "efficiency_vs_power.png"
    
    plt.figure(figsize=(13.5, 4.8))
    
    eff_specs = [
        ("GEMM", "tflops_per_watt", "TFLOPs per Joule"),
        ("ResNet50", "images_per_joule", "Images per Joule"),
        ("Bandwidth", "bandwidth_gbps", "GB per Joule"),
    ]
    
    for i, (bench, effcol, ylabel) in enumerate(eff_specs, start=1):
        ax = plt.subplot(1, 3, i)
        
        if bench == "Bandwidth":
            # Compute GB per Joule = bandwidth_gbps * total_time_s / energy_j
            sub_b = df[df["benchmark"] == bench].dropna(subset=["bandwidth_gbps", "energy_j", "total_time_s"])
            if sub_b.empty:
                ax.text(0.5, 0.5, f"No data for {bench}", 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"{bench} Efficiency", fontsize=12, fontweight='bold')
                continue
            
            # Filter out zero energy values
            sub_b = sub_b[sub_b["energy_j"] > 0]
            sub_b = sub_b.assign(gb_per_joule=sub_b["bandwidth_gbps"] * sub_b["total_time_s"] / sub_b["energy_j"])
            sub = sub_b
            effcol_local = "gb_per_joule"
        else:
            sub = df[df["benchmark"] == bench].dropna(subset=[effcol, "power_cap"])
            if sub.empty:
                ax.text(0.5, 0.5, f"No data for {bench}", 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"{bench} Efficiency", fontsize=12, fontweight='bold')
                continue
            effcol_local = effcol
        
        g = sub.groupby(["precision", "power_cap"])[effcol_local].mean().reset_index()
        
        for prec, d in g.groupby("precision"):
            d = d.sort_values("power_cap")
            ax.plot(d["power_cap"], d[effcol_local], marker="o", label=prec.upper(), linewidth=2, markersize=6)
        
        ax.set_title(f"{bench} Efficiency", fontsize=12, fontweight='bold')
        ax.set_xlabel("Power Cap (W)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if i == 1:
            ax.legend(frameon=True, fontsize=9)
    
    plt.suptitle("Energy Efficiency vs Power Cap", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220, bbox_inches='tight')
    plt.close()
    
    print(f"  [OK] Saved: {fig_path}")
    return fig_path


def main():
    """Main entry point."""
    # Parse command line arguments
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        # Prompt for results directory
        print("\nAvailable results directories:")
        results_base = Path("results")
        if results_base.exists():
            dirs = [d for d in results_base.iterdir() if d.is_dir()]
            for i, d in enumerate(dirs, 1):
                print(f"  {i}. {d.name}")
        
        results_dir = input("\nEnter results directory path (or number from list): ").strip()
        
        # If user entered a number, use that directory
        if results_dir.isdigit() and results_base.exists():
            dirs = [d for d in results_base.iterdir() if d.is_dir()]
            idx = int(results_dir) - 1
            if 0 <= idx < len(dirs):
                results_dir = str(dirs[idx])
        
        # If relative path, make it relative to results base
        if not Path(results_dir).is_absolute() and results_base.exists():
            results_dir = str(results_base / results_dir)
    
    # Determine output directory
    if len(sys.argv) > 2:
        output_dir = Path(sys.argv[2])
    else:
        # Default to plots subdirectory in results directory
        output_dir = Path(results_dir) / "plots"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("  GENERATING PLOTS FROM BENCHMARK RESULTS")
    print("="*70)
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Load data
    try:
        df = load_data(results_dir)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    
    # Generate plots
    print("\nGenerating plots:")
    plot_power_vs_performance(df, output_dir)
    plot_efficiency_vs_power(df, output_dir)
    
    print("\n" + "="*70)
    print(f"  [OK] All plots saved to: {output_dir}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()


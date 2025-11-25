# Benchmark Results

This directory stores benchmark results. Each run creates a timestamped subdirectory.

## Directory Structure

```
results/
├── YYYYMMDD_HHMMSS/           # Timestamped result directory
│   ├── raw_data.csv           # Raw benchmark measurements
│   └── plots/                 # Generated visualizations
│       ├── precision_impact.png
│       ├── power_sweet_spot.png
│       ├── combined_optimization.png
│       └── batch_size_tradeoff.png
└── README.md                  # This file
```

## Data Format

Each `raw_data.csv` contains columns:
- `power_cap` - GPU power limit (W)
- `precision` - FP32, FP16, or TF32
- `batch_size` - Batch size (1, 8, 32, 128)
- `benchmark` - GEMM, ResNet50, or BandwidthTest
- `avg_power_w` - Average power draw (W)
- `throughput_metric` - Performance (TFLOPS, img/s, or GB/s)
- `energy_j` - Total energy consumed (Joules)
- Plus many more metrics...

## Example Results

The repository does not include actual result data files (too large for git).

To generate your own results:
```powershell
# Run benchmarks (requires NVIDIA GPU)
python scripts/overnight_benchmark.py

# Generate plots
python plotting/create_simple_plots_v2.py
```

## Published Results

Key findings from this research:
1. FP16 delivers 3.2x (GEMM) and 2.3x (ResNet-50) speedup over FP32
2. 150W power cap provides 90% of max performance with best efficiency
3. Combined optimization: +122% performance, -27% power consumption

See [docs/PRESENTATION_SUMMARY.md](../docs/PRESENTATION_SUMMARY.md) for complete analysis.

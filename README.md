# GPU Power-Limiting Benchmarks

Investigating performance vs energy trade-offs for NVIDIA RTX 4070 Ti GPU under various configurations to find "sweet spots" for sustainable computing.

## Project Overview

**Course**: CS 6962 Sustainable Computing - Fall 2025
**Hardware**: RTX 4070 Ti (285W default TDP), Intel i7-14700K, 64GB DDR5-6000
**Goal**: Find optimal GPU configurations that balance performance and energy efficiency

## Parameters Tested

1. **Power Cap**: 100W, 150W, 200W, 250W, 285W (default)
2. **Precision Level**: FP32, TF32, FP16-mixed precision
3. **Batch Size**: 1, 8, 32, 128 (for inference workloads)
4. **Memory Frequency**: -500MHz, baseline, +500MHz

## Benchmarks

1. **GEMM (Matrix Multiplication)** - Compute-bound workload
   - Tests raw computational throughput
   - Highlights tensor core efficiency gains

2. **ResNet-50 Inference** - Realistic ML workload
   - Standard ImageNet classification
   - Real-world deployment scenario

3. **Memory Bandwidth Test** - Memory-bound workload
   - Shows memory subsystem efficiency
   - Identifies workloads insensitive to power capping

## Quick Start

### 1. Install Dependencies

**Install uv (if not already installed):**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Initialize project and install dependencies:**
```powershell
uv sync
```

**Or install manually:**
```powershell
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install nvidia-ml-py3 pandas matplotlib seaborn numpy
```

**Verify installation:**
```powershell
uv run python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### 2. Quick Test (< 5 minutes)

Run abbreviated benchmarks to verify everything works:

```powershell
# Run as Administrator (required for power limiting)
uv run python utils/quick_test.py
```

### 3. Run Benchmarks

**Extended Power Sweep (~2.5 hours, recommended):**
```powershell
# Right-click batch_files\RUN_OVERNIGHT.bat -> Run as Administrator
# Or run directly:
uv run python scripts/overnight_benchmark.py
```

**Full Benchmark Suite (~4 hours, all parameters):**
```powershell
# Run as Administrator
uv run python scripts/benchmark_runner.py
```

Results will be saved to `results/[timestamp]/`

### 4. Analyze Results

**Generate presentation plots:**
```powershell
uv run python plotting/create_simple_plots_v2.py
```

**Extract key numbers:**
```powershell
uv run python analysis/analyze_correct_data.py
```

**Compare different runs:**
```powershell
uv run python analysis/compare_runs.py
```

## Project Structure

```
Benchmarks/
├── benchmarks/              # Core benchmark implementations
│   ├── gemm.py             # Matrix multiplication (compute-bound)
│   ├── resnet50.py         # ML inference (ResNet-50)
│   └── bandwidth.py        # Memory bandwidth (memory-bound)
│
├── core/                   # GPU control functionality
│   ├── gpu_control.py      # NVIDIA GPU power/clock management
│   └── power_monitor.py    # Real-time power monitoring
│
├── scripts/                # Main benchmark runners
│   ├── benchmark_runner.py       # Full benchmark suite
│   └── overnight_benchmark.py    # Extended power cap sweep
│
├── analysis/               # Data analysis scripts
│   ├── analyze_correct_data.py   # Extract presentation numbers
│   ├── compare_runs.py           # Compare benchmark runs
│   └── check_*.py                # Validation scripts
│
├── plotting/               # Visualization scripts
│   ├── create_simple_plots_v2.py  # Main presentation plots
│   └── simple_analysis.py         # Quick data summaries
│
├── utils/                  # Utility scripts
│   ├── test_cuda.py        # CUDA environment verification
│   └── quick_test.py       # Quick GPU test
│
├── docs/                   # Documentation
│   ├── PRESENTATION_SUMMARY.md    # Key findings
│   ├── READY_FOR_PRESENTATION.md  # Presentation checklist
│   └── FUTURE_EXPERIMENTS.md      # Future work ideas
│
├── batch_files/            # Windows batch scripts
│   └── RUN_OVERNIGHT.bat   # Easy benchmark launcher
│
├── results/                # Benchmark data
│   ├── 20251124_174424/    # Original validated dataset
│   └── 20251125_010504_overnight_9caps/  # Extended sweep
│
├── pyproject.toml          # Package management
├── setup.py                # Setup helper
└── README.md               # This file
```

## Key Findings (Expected)

1. **Power Sweet Spot**: ~200W provides 90% performance with 30% energy savings
2. **Precision Optimization**: FP16 provides 2-3x efficiency improvement
3. **Batch Size Impact**: Larger batches (32+) improve efficiency by 5-10x
4. **Memory Frequency**: Reducing memory clock saves 10-20W on memory-bound tasks
5. **Holistic Approach**: Combined optimizations achieve 50%+ energy savings with 80%+ performance

## Requirements

- **Python**: 3.10+ (tested with 3.13.1)
- **CUDA**: 12.6 (pre-installed)
- **GPU**: NVIDIA RTX 4070 Ti
- **OS**: Windows (native, not WSL)
- **Permissions**: Administrator access for nvidia-smi power limiting

## Experimental Design

- **Total Configurations**: 60 (45 core + 15 memory frequency sweep)
- **Iterations**: 3 per config for statistical validity
- **Execution Time**: ~3.5-4 hours for full suite
- **Data Output**: CSV files with raw measurements and derived metrics

## Metrics Collected

### Primary Metrics
- Performance: TFLOPS, Images/sec, GB/s
- Power: Average GPU power draw (W)
- Energy: Total energy consumed (J)
- Latency: Per-operation time (ms)

### Derived Metrics
- Performance/Watt (efficiency)
- Energy-Delay Product (EDP)
- Normalized performance (% of max)
- Energy savings (% reduction)

## Visualization

The `analyze_results.py` script generates 6 key plots:

1. **Power vs Performance Pareto Frontier** - Identifies sweet spots
2. **Performance/Watt vs Power Cap** - Shows optimal efficiency point
3. **Precision Comparison** - FP32 vs TF32 vs FP16
4. **Batch Size Impact** - Utilization efficiency
5. **Energy-Delay Product Heatmap** - Visual optimization guide
6. **Workload Characterization** - Compare benchmark sensitivities

## Troubleshooting

### "Access Denied" for nvidia-smi
- **Solution**: Run PowerShell/Terminal as Administrator

### PyTorch CUDA not available
- **Check**: `uv run python -c "import torch; print(torch.cuda.is_available())"`
- **Solution**: Reinstall PyTorch with CUDA 12.6 support

### Memory frequency changes not working
- Some GPUs don't support memory frequency locking
- Script will warn and skip these configs

## References

- [PyTorch Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [NVIDIA Management Library (NVML)](https://developer.nvidia.com/nvidia-management-library-nvml)
- [MLPerf Inference Benchmarks](https://mlcommons.org/en/inference-edge/)

## License

MIT License - For educational use in CS 6962 Sustainable Computing

## Author

Ian McBride - University of Utah, Fall 2025

# Quick Reference Guide

**For presentation Nov 25, 2025 at noon**

## 🎯 Most Common Tasks

### Generate Presentation Plots
```powershell
python plotting\create_simple_plots_v2.py
```
Output: `results/20251124_174424/simple_plots/`

### Get Key Numbers for Presentation
```powershell
python analysis\analyze_correct_data.py
```

### Run Extended Benchmark (if needed)
```powershell
# Right-click -> Run as Administrator
batch_files\RUN_OVERNIGHT.bat
```

## 📊 Validated Datasets

### Main Dataset (Use This!)
**Path**: `results/20251124_174424/`
- 351 measurements, 3.39 hours
- Power caps: 100, 150, 200, 250, 285W
- FP32: 5 caps, FP16/TF32: 3 caps each
- **Status**: ✅ Validated, presentation-ready

### Extended Dataset (Optional)
**Path**: `results/20251125_010504_overnight_9caps/`
- 168 measurements (TF32 bandwidth failed - not critical)
- Power caps: 100, 125, 150, 175, 200, 250, 285W (7 levels)
- All precisions: 7 caps each
- **Status**: ⚠️ Missing TF32 bandwidth, but GEMM/ResNet complete

## 📈 Key Findings (from validated dataset)

1. **FP16 Speedup**: 3.12x (GEMM), 2.27x (ResNet-50)
2. **Power Sweet Spot**: 150W = 90.5% performance, best efficiency
3. **Combined Optimization**: +122% performance, -27% power

## 🗂️ Where Things Are

```
📁 Core Code
   benchmarks/     ← Benchmark implementations
   core/          ← GPU control & power monitoring
   scripts/       ← Main runners

📁 Analysis & Viz
   analysis/      ← Data analysis scripts
   plotting/      ← Plot generation

📁 Documentation
   docs/          ← All .md files (except this and README)

📁 Data
   results/       ← All benchmark results

📁 Helpers
   batch_files/   ← Easy launchers
   utils/         ← Quick tests & fixes
```

## 🚀 Common Commands

### Analysis
```powershell
# Main presentation numbers
python analysis\analyze_correct_data.py

# Check overnight run
python analysis\check_overnight_run.py

# Compare two runs
python analysis\compare_runs.py
```

### Plotting
```powershell
# Main plots (4 simple plots)
python plotting\create_simple_plots_v2.py

# Quick data summary
python plotting\simple_analysis.py
```

### Testing
```powershell
# Verify CUDA works
python utils\test_cuda.py

# Quick GPU test
python utils\quick_test.py
```

## 📝 Documentation Files

Located in `docs/`:
- **PRESENTATION_SUMMARY.md** - Key findings & talking points
- **READY_FOR_PRESENTATION.md** - Presentation checklist
- **FUTURE_EXPERIMENTS.md** - Future work ideas
- **OVERNIGHT_RUN_README.md** - Extended benchmark guide
- **DATASET_UPDATE_SUMMARY.md** - Dataset validation notes

## ⚡ Emergency Fixes

### GPU stuck at low power
```powershell
nvidia-smi -pl 285  # Reset to default
```

### Plots not generating
Check dataset path in `plotting\create_simple_plots_v2.py`:
```python
df = pd.read_csv('results/20251124_174424/raw_data.csv')  # ← Update this
```

### Import errors after reorganization
Scripts in `scripts/`, `analysis/`, and `plotting/` are already updated with correct import paths.

## 📞 Quick Help

**Script won't run?** → Make sure you're in the Benchmarks/ root directory

**Can't find a file?** → Check the folder structure in README.md

**Need to run benchmarks?** → Use `batch_files\RUN_OVERNIGHT.bat` (right-click → Run as Admin)

---

**Last Updated**: After project reorganization
**Presentation**: Nov 25, 2025 at noon

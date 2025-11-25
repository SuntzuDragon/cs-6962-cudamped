"""Compare the two benchmark runs to understand timing difference."""
import pandas as pd

print('='*70)
print('  COMPARING FIRST RUN vs SECOND RUN')
print('='*70)

# Load both datasets
df1 = pd.read_csv('results/20251124_160702/raw_data.csv')
df2 = pd.read_csv('results/20251124_174424/raw_data.csv')

print(f'\nFirst run (20251124_160702):')
print(f'  Total data points: {len(df1)}')
print(f'  Iterations per config: {df1["iteration"].max() + 1 if "iteration" in df1.columns else "N/A"}')
print(f'  Number of iterations setting: {df1["iterations"].iloc[0] if "iterations" in df1.columns else "N/A"}')

# Check if first run has timing data
if 'total_time_s' in df1.columns:
    total_time_1 = df1['total_time_s'].sum()
    print(f'  Sum of all benchmark times: {total_time_1/3600:.2f} hours')
    print(f'  Average time per benchmark: {df1["total_time_s"].mean():.2f} seconds')
else:
    print('  No timing data found')

print(f'\nSecond run (20251124_174424):')
print(f'  Total data points: {len(df2)}')
print(f'  Iterations per config: {df2["iteration"].max() + 1 if "iteration" in df2.columns else "N/A"}')
print(f'  Number of iterations setting: {df2["iterations"].iloc[0] if "iterations" in df2.columns else "N/A"}')

# Check second run timing
if 'total_time_s' in df2.columns:
    total_time_2 = df2['total_time_s'].sum()
    print(f'  Sum of all benchmark times: {total_time_2/3600:.2f} hours')
    print(f'  Average time per benchmark: {df2["total_time_s"].mean():.2f} seconds')

# Check GEMM iterations specifically
print('\n--- GEMM Benchmark Comparison ---')
gemm1 = df1[df1['benchmark'] == 'GEMM']
gemm2 = df2[df2['benchmark'] == 'GEMM']

if len(gemm1) > 0:
    sample = gemm1.iloc[0]
    print(f'First run - GEMM iterations setting: {sample["iterations"] if "iterations" in sample else "N/A"}')
    print(f'First run - GEMM avg time per iter: {sample["avg_time_per_iter_ms"]:.2f}ms' if 'avg_time_per_iter_ms' in sample else '')

if len(gemm2) > 0:
    sample = gemm2.iloc[0]
    print(f'Second run - GEMM iterations setting: {sample["iterations"] if "iterations" in sample else "N/A"}')
    print(f'Second run - GEMM avg time per iter: {sample["avg_time_per_iter_ms"]:.2f}ms' if 'avg_time_per_iter_ms' in sample else '')

# Check ResNet iterations
print('\n--- ResNet-50 Benchmark Comparison ---')
resnet1 = df1[df1['benchmark'] == 'ResNet50']
resnet2 = df2[df2['benchmark'] == 'ResNet50']

if len(resnet1) > 0:
    sample = resnet1.iloc[0]
    print(f'First run - ResNet iterations setting: {sample["iterations"] if "iterations" in sample else "N/A"}')
    print(f'First run - ResNet total time: {sample["total_time_s"]:.2f}s' if 'total_time_s' in sample else '')

if len(resnet2) > 0:
    sample = resnet2.iloc[0]
    print(f'Second run - ResNet iterations setting: {sample["iterations"] if "iterations" in sample else "N/A"}')
    print(f'Second run - ResNet total time: {sample["total_time_s"]:.2f}s' if 'total_time_s' in sample else '')

print('\n' + '='*70)
print('LIKELY EXPLANATION:')
print('='*70)
if 'total_time_s' in df1.columns and 'total_time_s' in df2.columns:
    time1 = df1['total_time_s'].sum() / 3600
    time2 = df2['total_time_s'].sum() / 3600
    if time1 < 1 and time2 > 3:
        print('The first run likely had FEWER ITERATIONS per benchmark.')
        print('Check benchmark_runner.py to see if settings were changed.')
    elif abs(time1 - time2) < 0.5:
        print('Both runs took similar total time. The "20 minutes" was likely')
        print('a display error or premature completion message.')
    else:
        print(f'First run: {time1:.2f} hours cumulative benchmark time')
        print(f'Second run: {time2:.2f} hours cumulative benchmark time')

"""Check the new benchmark results."""
import pandas as pd

df = pd.read_csv('results/20251124_174424/raw_data.csv')

print('='*70)
print('  NEW BENCHMARK RUN ANALYSIS')
print('='*70)

print(f'\nTotal rows in CSV: {len(df)}')
print(f'Unique configurations: {df.groupby(["power_cap", "precision", "batch_size", "mem_freq_offset", "benchmark"]).ngroups}')

# Check iterations
print(f'\nIterations per config: {df["iteration"].max() + 1}')

# Check what parameters were tested
print('\n--- Parameters Tested ---')
print(f'Power caps: {sorted(df["power_cap"].unique())}')
print(f'Precisions: {sorted(df["precision"].unique())}')
print(f'Batch sizes: {sorted(df["batch_size"].unique())}')
print(f'Memory offsets: {sorted(df["mem_freq_offset"].unique())}')
print(f'Benchmarks: {sorted(df["benchmark"].unique())}')

# Count by benchmark
print('\n--- Data Points by Benchmark ---')
for bench in sorted(df['benchmark'].unique()):
    count = len(df[df['benchmark'] == bench])
    unique_configs = df[df['benchmark'] == bench].groupby(['power_cap', 'precision', 'batch_size', 'mem_freq_offset']).ngroups
    print(f'{bench:12} : {count:3} data points ({unique_configs} unique configs)')

# Check temperature ranges
print('\n--- Temperature Range (safety check) ---')
print(f'Min temp: {df["avg_temp_c"].min():.1f}°C')
print(f'Max temp: {df["avg_temp_c"].max():.1f}°C')
print(f'Mean temp: {df["avg_temp_c"].mean():.1f}°C')

# Quick comparison to previous run
print('\n--- Quick Stats Comparison ---')
print('This run vs previous run (20251124_160702):')

# GEMM performance range
gemm = df[df['benchmark'] == 'GEMM']
if len(gemm) > 0:
    print(f'GEMM TFLOPS range: {gemm["tflops"].min():.2f} - {gemm["tflops"].max():.2f}')
else:
    print('GEMM: No data')

# ResNet performance range
resnet = df[df['benchmark'] == 'ResNet50']
if len(resnet) > 0:
    print(f'ResNet-50 img/s range: {resnet["throughput_metric"].min():.1f} - {resnet["throughput_metric"].max():.1f}')
else:
    print('ResNet-50: No data')

# Bandwidth performance range
bw = df[df['benchmark'] == 'Bandwidth']
if len(bw) > 0:
    print(f'Bandwidth GB/s range: {bw["bandwidth_gbps"].min():.1f} - {bw["bandwidth_gbps"].max():.1f}')
else:
    print('Bandwidth: No data')

print('\n' + '='*70)

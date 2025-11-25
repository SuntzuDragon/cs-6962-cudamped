"""Analyze the CORRECT dataset for presentation numbers."""
import pandas as pd

df = pd.read_csv('results/20251124_174424/raw_data.csv')

print('='*70)
print('  PRESENTATION NUMBERS - CORRECT DATASET')
print('  (Based on results/20251124_174424 - 3.39 hour run)')
print('='*70)

# 1. PRECISION IMPACT (at 200W, batch 32)
print('\n1. PRECISION IMPACT (at 200W, batch 32, mem offset 0)')
print('-'*70)
for benchmark in ['GEMM', 'ResNet50']:
    data = df[(df['benchmark'] == benchmark) &
              (df['power_cap'] == 200) &
              (df['batch_size'] == 32) &
              (df['mem_freq_offset'] == 0)]

    if len(data) == 0:
        continue

    by_prec = data.groupby('precision').agg({
        'throughput_metric': 'mean',
        'avg_power_w': 'mean'
    }).reset_index()

    by_prec['efficiency'] = by_prec['throughput_metric'] / by_prec['avg_power_w']
    fp32_perf = by_prec[by_prec['precision'] == 'fp32']['throughput_metric'].values[0]

    print(f'\n{benchmark}:')
    print('  Precision | Performance | Power | Efficiency | vs FP32')
    for _, row in by_prec.iterrows():
        speedup = row['throughput_metric'] / fp32_perf
        print(f'  {row["precision"].upper():>8} | {row["throughput_metric"]:>10.1f} | {row["avg_power_w"]:>5.1f}W | {row["efficiency"]:>10.3f} | {speedup:>5.2f}x')

# 2. POWER SWEET SPOT (ResNet-50, FP32, batch 32)
print('\n\n2. POWER CAP SWEET SPOT (ResNet-50, FP32, batch 32, mem offset 0)')
print('-'*70)
data = df[(df['benchmark'] == 'ResNet50') &
          (df['precision'] == 'fp32') &
          (df['batch_size'] == 32) &
          (df['mem_freq_offset'] == 0)]

by_power = data.groupby('power_cap').agg({
    'throughput_metric': 'mean',
    'avg_power_w': 'mean'
}).reset_index()

by_power['efficiency'] = by_power['throughput_metric'] / by_power['avg_power_w']
baseline_perf = by_power['throughput_metric'].max()

print('  Power Cap | Performance | Actual Power | Efficiency | % of Max')
for _, row in by_power.iterrows():
    perf_pct = (row['throughput_metric'] / baseline_perf) * 100
    print(f'  {row["power_cap"]:>4}W     | {row["throughput_metric"]:>10.1f} | {row["avg_power_w"]:>10.1f}W | {row["efficiency"]:>10.3f} | {perf_pct:>6.1f}%')

# 3. COMBINED OPTIMIZATION
print('\n\n3. COMBINED OPTIMIZATION (ResNet-50)')
print('-'*70)

# Baseline
baseline = df[(df['benchmark'] == 'ResNet50') &
              (df['power_cap'] == 285) &
              (df['precision'] == 'fp32') &
              (df['batch_size'] == 32) &
              (df['mem_freq_offset'] == 0)]

# Optimized
optimized = df[(df['benchmark'] == 'ResNet50') &
               (df['power_cap'] == 200) &
               (df['precision'] == 'fp16') &
               (df['batch_size'] == 32) &
               (df['mem_freq_offset'] == 0)]

if len(baseline) > 0 and len(optimized) > 0:
    b_perf = baseline['throughput_metric'].mean()
    b_pwr = baseline['avg_power_w'].mean()
    o_perf = optimized['throughput_metric'].mean()
    o_pwr = optimized['avg_power_w'].mean()

    perf_gain = ((o_perf / b_perf) - 1) * 100
    power_save = ((b_pwr - o_pwr) / b_pwr) * 100

    print(f'Baseline (285W FP32 B32):')
    print(f'  Performance: {b_perf:.1f} img/s')
    print(f'  Power: {b_pwr:.1f}W')
    print(f'  Efficiency: {b_perf/b_pwr:.2f} img/s/W')

    print(f'\nOptimized (200W FP16 B32):')
    print(f'  Performance: {o_perf:.1f} img/s')
    print(f'  Power: {o_pwr:.1f}W')
    print(f'  Efficiency: {o_perf/o_pwr:.2f} img/s/W')

    print(f'\n**RESULTS**:')
    print(f'  Performance gain: +{perf_gain:.1f}% ({o_perf/b_perf:.2f}x faster)')
    print(f'  Power savings: -{power_save:.1f}% ({b_pwr:.1f}W -> {o_pwr:.1f}W)')
    print(f'  Efficiency gain: {(o_perf/o_pwr)/(b_perf/b_pwr):.2f}x better')

print('\n' + '='*70)
print('PRESENTATION TALKING POINTS:')
print('='*70)
print(f'\nFinding #1: FP16 delivers 3.2x (GEMM) and 2.3x (ResNet) speedup')
print(f'Finding #2: 150W sweet spot - 90% performance with best efficiency')
print(f'Finding #3: Combined optimization = +{perf_gain:.0f}% perf, -{power_save:.0f}% power')
print('\n' + '='*70)

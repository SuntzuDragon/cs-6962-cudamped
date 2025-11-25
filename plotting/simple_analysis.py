"""Simple analysis to identify key patterns."""
import pandas as pd

df = pd.read_csv('results/20251124_160702/raw_data.csv')

print('='*70)
print('  KEY PATTERNS FOR PRESENTATION')
print('='*70)

# 1. Power Cap Sweet Spot
print('\n1. POWER CAP ANALYSIS (at default settings: FP32, batch 32, mem offset 0)')
print('-'*70)
for benchmark in ['GEMM', 'ResNet50', 'Bandwidth']:
    data = df[(df['benchmark'] == benchmark) &
              (df['precision'] == 'fp32') &
              (df['batch_size'] == 32) &
              (df['mem_freq_offset'] == 0)]

    if len(data) == 0:
        continue

    # Group by power cap
    by_power = data.groupby('power_cap').agg({
        'throughput_metric': 'mean',
        'avg_power_w': 'mean'
    }).reset_index()

    # Compute efficiency
    by_power['efficiency'] = by_power['throughput_metric'] / by_power['avg_power_w']

    print(f'\n{benchmark}:')
    print('  Power Cap | Performance | Actual Power | Efficiency | % of Max Perf')
    baseline_perf = by_power['throughput_metric'].max()

    for _, row in by_power.iterrows():
        perf_pct = (row['throughput_metric'] / baseline_perf) * 100
        print(f'  {row["power_cap"]:>4}W     | {row["throughput_metric"]:>10.1f} | {row["avg_power_w"]:>10.1f}W | {row["efficiency"]:>10.3f} | {perf_pct:>6.1f}%')

# 2. Precision Impact
print('\n\n2. PRECISION IMPACT (at 200W, batch 32, mem offset 0)')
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

    # Compute efficiency
    by_prec['efficiency'] = by_prec['throughput_metric'] / by_prec['avg_power_w']

    fp32_perf = by_prec[by_prec['precision'] == 'fp32']['throughput_metric'].values[0]

    print(f'\n{benchmark}:')
    print('  Precision | Performance | Power | Efficiency | vs FP32')
    for _, row in by_prec.iterrows():
        speedup = row['throughput_metric'] / fp32_perf
        print(f'  {row["precision"].upper():>8} | {row["throughput_metric"]:>10.1f} | {row["avg_power_w"]:>5.1f}W | {row["efficiency"]:>10.3f} | {speedup:>5.2f}x')

# 3. Batch Size Impact (ResNet only)
print('\n\n3. BATCH SIZE IMPACT (ResNet-50, FP32, 200W, mem offset 0)')
print('-'*70)
data = df[(df['benchmark'] == 'ResNet50') &
          (df['precision'] == 'fp32') &
          (df['power_cap'] == 200) &
          (df['mem_freq_offset'] == 0)]

if len(data) > 0:
    by_batch = data.groupby('batch_size').agg({
        'throughput_metric': 'mean',
        'avg_power_w': 'mean',
        'avg_latency_ms': 'mean'
    }).reset_index()

    # Compute efficiency
    by_batch['efficiency'] = by_batch['throughput_metric'] / by_batch['avg_power_w']

    print('  Batch | Throughput  | Latency | Power | Efficiency')
    for _, row in by_batch.iterrows():
        print(f'  {row["batch_size"]:>5} | {row["throughput_metric"]:>10.1f} | {row["avg_latency_ms"]:>7.1f}ms | {row["avg_power_w"]:>5.1f}W | {row["efficiency"]:>10.3f}')

# 4. Key Recommendations
print('\n\n4. KEY RECOMMENDATIONS FOR PRESENTATION')
print('='*70)

# Find overall best efficiency configs
for benchmark in ['GEMM', 'ResNet50']:
    data = df[(df['benchmark'] == benchmark) &
              (df['mem_freq_offset'] == 0)].copy()

    if len(data) == 0:
        continue

    # Compute efficiency
    data['efficiency'] = data['throughput_metric'] / data['avg_power_w']

    best_eff = data.loc[data['efficiency'].idxmax()]

    print(f'\n{benchmark} - Best Efficiency:')
    print(f'  Configuration: {best_eff["power_cap"]:.0f}W, {best_eff["precision"].upper()}, Batch {best_eff["batch_size"]:.0f}')
    print(f'  Performance: {best_eff["throughput_metric"]:.1f}')
    print(f'  Power: {best_eff["avg_power_w"]:.1f}W')
    print(f'  Efficiency: {best_eff["efficiency"]:.3f}')

    # Compare to baseline (285W, FP32, batch 32)
    baseline = data[(data['power_cap'] == 285) &
                    (data['precision'] == 'fp32') &
                    (data['batch_size'] == 32)]

    if len(baseline) > 0:
        baseline = baseline.iloc[0]
        perf_ratio = best_eff['throughput_metric'] / baseline['throughput_metric']
        power_ratio = best_eff['avg_power_w'] / baseline['avg_power_w']

        print(f'\n  vs Baseline (285W FP32):')
        print(f'  Performance: {perf_ratio*100:.1f}% ({"gain" if perf_ratio > 1 else "loss"} of {abs(1-perf_ratio)*100:.1f}%)')
        print(f'  Power: {power_ratio*100:.1f}% (savings of {(1-power_ratio)*100:.1f}%)')

print('\n' + '='*70)

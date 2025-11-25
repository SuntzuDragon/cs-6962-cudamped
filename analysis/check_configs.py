"""Check exact config numbers for plot."""
import pandas as pd

df = pd.read_csv('results/20251124_160702/raw_data.csv')
data = df[(df['benchmark']=='ResNet50') & (df['mem_freq_offset']==0)]

configs = [
    ('Baseline: 285W FP32 B32', 285, 'fp32', 32),
    ('Optimized: 200W FP16 B32', 200, 'fp16', 32)
]

print('Exact Configuration Data:')
print('='*70)
for label, power, prec, batch in configs:
    subset = data[(data['power_cap']==power) &
                  (data['precision']==prec) &
                  (data['batch_size']==batch)]
    if len(subset) > 0:
        perf = subset['throughput_metric'].mean()
        pwr = subset['avg_power_w'].mean()
        print(f'\n{label}:')
        print(f'  Throughput: {perf:.1f} img/s')
        print(f'  Power: {pwr:.1f}W')

# Calculate the exact percentages
baseline = data[(data['power_cap']==285) & (data['precision']=='fp32') & (data['batch_size']==32)]
optimized = data[(data['power_cap']==200) & (data['precision']=='fp16') & (data['batch_size']==32)]

if len(baseline) > 0 and len(optimized) > 0:
    b_perf = baseline['throughput_metric'].mean()
    b_pwr = baseline['avg_power_w'].mean()
    o_perf = optimized['throughput_metric'].mean()
    o_pwr = optimized['avg_power_w'].mean()

    perf_gain = ((o_perf / b_perf) - 1) * 100
    power_save = ((b_pwr - o_pwr) / b_pwr) * 100

    print('\n' + '='*70)
    print('EXACT PERCENTAGES:')
    print(f'  Performance gain: +{perf_gain:.1f}%')
    print(f'  Power savings: -{power_save:.1f}%')
    print('='*70)

# Check best efficiency overall
print('\n\nBEST EFFICIENCY CONFIG:')
print('='*70)
data_copy = data.copy()
data_copy['efficiency'] = data_copy['throughput_metric'] / data_copy['avg_power_w']
best = data_copy.loc[data_copy['efficiency'].idxmax()]
print(f'Config: {best["power_cap"]:.0f}W, {best["precision"]}, Batch {best["batch_size"]:.0f}')
print(f'Actual power: {best["avg_power_w"]:.1f}W')
print(f'Performance: {best["throughput_metric"]:.1f} img/s')
print(f'Efficiency: {best["efficiency"]:.2f} img/s/W')

# vs baseline
if len(baseline) > 0:
    power_save_best = ((b_pwr - best["avg_power_w"]) / b_pwr) * 100
    perf_gain_best = ((best["throughput_metric"] / b_perf) - 1) * 100
    print(f'\nvs Baseline:')
    print(f'  Performance: +{perf_gain_best:.1f}%')
    print(f'  Power savings: -{power_save_best:.1f}%')

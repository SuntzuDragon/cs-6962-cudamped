"""Quick check of overnight run results."""
import pandas as pd

df = pd.read_csv('results/20251125_010504_overnight_9caps/raw_data.csv')

print('='*70)
print('OVERNIGHT RUN ANALYSIS')
print('='*70)

print(f'\nTotal data points: {len(df)}')
print(f'Expected: 189 (21 configs × 3 benchmarks × 3 iterations)')

print('\n' + '-'*70)
print('Power caps tested:', sorted(df['power_cap'].unique()))
print('Precisions tested:', sorted(df['precision'].unique()))

print('\n' + '-'*70)
print('Data points per precision:')
for p in ['fp16', 'fp32', 'tf32']:
    power_caps = sorted(df[df['precision']==p]['power_cap'].unique())
    print(f'  {p.upper()}: {len(power_caps)} power caps - {power_caps}')

print('\n' + '-'*70)
print('Benchmarks run:')
print(df['benchmark'].value_counts())

print('\n' + '-'*70)
print('Issues found:')

# Check for missing benchmarks
expected_per_config = 9  # 3 benchmarks × 3 iterations
for (power, prec), group in df.groupby(['power_cap', 'precision']):
    count = len(group)
    if count != expected_per_config:
        print(f'  {power}W {prec.upper()}: Only {count}/9 runs (missing {9-count})')

# Check which benchmarks are missing
print('\nMissing benchmark breakdown:')
for (power, prec), group in df.groupby(['power_cap', 'precision']):
    benchmarks = group['benchmark'].value_counts()
    if len(benchmarks) < 3 or benchmarks.min() < 3:
        print(f'  {power}W {prec.upper()}:')
        for bench in ['GEMM', 'ResNet50', 'BandwidthTest']:
            count = len(group[group['benchmark'] == bench])
            if count < 3:
                print(f'    {bench}: {count}/3 iterations')

print('\n' + '='*70)
print('VERDICT:')
if len(df) == 189:
    print('✅ Perfect! All 189 runs completed successfully.')
else:
    print(f'⚠️  Got {len(df)}/189 runs. Some benchmarks may have failed.')
    print('   This is still usable data, just slightly incomplete.')
print('='*70)

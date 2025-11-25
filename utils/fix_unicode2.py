"""Fix Unicode symbols for Windows console compatibility."""
import os

files_to_fix = [
    'gpu_control.py',
    'analyze_results.py',
    'benchmark_runner.py',
    'power_monitor.py',
    'setup.py',
    'quick_test.py'
]

replacements = {
    '✓': '[OK]',
    '✗': '[X]',
    '⚠': '[!]',
    '→': '->',
}

for filename in files_to_fix:
    if not os.path.exists(filename):
        continue

    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    for old, new in replacements.items():
        content = content.replace(old, new)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"Fixed: {filename}")

print("\nAll files fixed!")

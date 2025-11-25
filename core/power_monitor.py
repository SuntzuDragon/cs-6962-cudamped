"""
Power Monitor Module - Real-time GPU Power Logging

Provides continuous monitoring of GPU power draw, temperature, and clock speeds
during benchmark execution. Uses nvidia-smi for measurements.
"""

import subprocess
import time
import threading
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class PowerSample:
    """Single power measurement sample."""
    timestamp: float
    power_draw: float  # Watts
    temperature: float  # Celsius
    gpu_clock: int  # MHz
    memory_clock: int  # MHz
    gpu_utilization: int  # Percentage


class PowerMonitor:
    """Monitors GPU power consumption in real-time."""

    def __init__(self, gpu_id: int = 0, sample_interval: float = 0.5):
        """
        Initialize power monitor.

        Args:
            gpu_id: GPU device ID (default: 0)
            sample_interval: Seconds between samples (default: 0.5)
        """
        self.gpu_id = gpu_id
        self.sample_interval = sample_interval
        self.samples: List[PowerSample] = []
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.nvidia_smi = "nvidia-smi"

    def _collect_sample(self) -> Optional[PowerSample]:
        """Collect a single power sample."""
        query = "timestamp,power.draw,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu"

        cmd = [
            self.nvidia_smi,
            f"--id={self.gpu_id}",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                   check=True, timeout=5)
            values = result.stdout.strip().split(", ")

            return PowerSample(
                timestamp=time.time(),
                power_draw=float(values[1]),
                temperature=float(values[2]),
                gpu_clock=int(values[3]),
                memory_clock=int(values[4]),
                gpu_utilization=int(values[5])
            )
        except (subprocess.CalledProcessError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring:
            sample = self._collect_sample()
            if sample:
                self.samples.append(sample)
            time.sleep(self.sample_interval)

    def start(self):
        """Start monitoring in background thread."""
        if self.monitoring:
            return

        self.samples = []
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop(self):
        """Stop monitoring and return samples."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        return self.samples

    def get_statistics(self) -> Dict[str, float]:
        """
        Calculate statistics from collected samples.

        Returns:
            Dictionary with average, min, max power, temperature, etc.
        """
        if not self.samples:
            return {}

        power_values = [s.power_draw for s in self.samples]
        temp_values = [s.temperature for s in self.samples]
        util_values = [s.gpu_utilization for s in self.samples]

        return {
            "avg_power_w": sum(power_values) / len(power_values),
            "min_power_w": min(power_values),
            "max_power_w": max(power_values),
            "avg_temp_c": sum(temp_values) / len(temp_values),
            "max_temp_c": max(temp_values),
            "avg_gpu_util_pct": sum(util_values) / len(util_values),
            "num_samples": len(self.samples),
            "duration_s": self.samples[-1].timestamp - self.samples[0].timestamp if len(self.samples) > 1 else 0
        }

    def calculate_energy(self) -> float:
        """
        Calculate total energy consumed in joules.

        Uses trapezoidal integration of power over time.

        Returns:
            Total energy in joules
        """
        if len(self.samples) < 2:
            return 0.0

        energy = 0.0
        for i in range(len(self.samples) - 1):
            dt = self.samples[i + 1].timestamp - self.samples[i].timestamp
            avg_power = (self.samples[i].power_draw + self.samples[i + 1].power_draw) / 2
            energy += avg_power * dt  # Power (W) * time (s) = energy (J)

        return energy

    def clear(self):
        """Clear all collected samples."""
        self.samples = []


class PowerMonitorContext:
    """Context manager for power monitoring."""

    def __init__(self, gpu_id: int = 0, sample_interval: float = 0.5):
        self.monitor = PowerMonitor(gpu_id, sample_interval)

    def __enter__(self):
        self.monitor.start()
        return self.monitor

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.monitor.stop()


def test_monitoring():
    """Test power monitoring functionality."""
    print("=== Power Monitor Test ===\n")
    print("Monitoring GPU power for 5 seconds...")

    with PowerMonitorContext(gpu_id=0, sample_interval=0.5) as monitor:
        # Simulate workload (just wait)
        time.sleep(5)

    # Get statistics
    stats = monitor.get_statistics()
    energy = monitor.calculate_energy()

    print("\nResults:")
    print(f"  Samples collected: {stats.get('num_samples', 0)}")
    print(f"  Duration: {stats.get('duration_s', 0):.2f}s")
    print(f"  Average Power: {stats.get('avg_power_w', 0):.1f}W")
    print(f"  Min Power: {stats.get('min_power_w', 0):.1f}W")
    print(f"  Max Power: {stats.get('max_power_w', 0):.1f}W")
    print(f"  Average Temperature: {stats.get('avg_temp_c', 0):.1f}°C")
    print(f"  Max Temperature: {stats.get('max_temp_c', 0):.1f}°C")
    print(f"  Average GPU Utilization: {stats.get('avg_gpu_util_pct', 0):.1f}%")
    print(f"  Total Energy: {energy:.1f}J ({energy/1000:.3f}kJ)")

    print("\n" + "="*50)
    print("To use this module:")
    print("  from power_monitor import PowerMonitorContext")
    print("  with PowerMonitorContext() as monitor:")
    print("      # Run benchmark here")
    print("      pass")
    print("  stats = monitor.get_statistics()")
    print("  energy = monitor.calculate_energy()")
    print("="*50)


if __name__ == "__main__":
    test_monitoring()

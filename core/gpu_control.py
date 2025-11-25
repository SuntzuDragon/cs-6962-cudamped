"""
GPU Control Module - Power and Frequency Management

Provides functions to control GPU power limits, memory frequency, and query GPU state.
Requires administrator privileges on Windows for power limiting.
"""

import subprocess
import sys
import time
from typing import Dict, Optional, Tuple


class GPUControl:
    """Manages GPU power and frequency settings via nvidia-smi."""

    def __init__(self, gpu_id: int = 0):
        """
        Initialize GPU control for specified GPU.

        Args:
            gpu_id: GPU device ID (default: 0)
        """
        self.gpu_id = gpu_id
        self.nvidia_smi = "nvidia-smi"
        self._verify_nvidia_smi()
        self._default_power_limit = None
        self._default_mem_freq = None

    def _verify_nvidia_smi(self):
        """Verify nvidia-smi is available."""
        try:
            subprocess.run([self.nvidia_smi, "-L"],
                         capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"Error: nvidia-smi not found or not accessible")
            sys.exit(1)

    def get_gpu_info(self) -> Dict[str, str]:
        """
        Get comprehensive GPU information.

        Returns:
            Dictionary with GPU name, driver version, power limits, etc.
        """
        query = "name,driver_version,power.default_limit,power.max_limit,power.min_limit,power.draw,temperature.gpu,clocks.gr,clocks.mem"

        cmd = [
            self.nvidia_smi,
            f"--id={self.gpu_id}",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            values = result.stdout.strip().split(", ")

            return {
                "name": values[0],
                "driver_version": values[1],
                "power_default_limit": float(values[2]),
                "power_max_limit": float(values[3]),
                "power_min_limit": float(values[4]),
                "power_draw": float(values[5]),
                "temperature": float(values[6]),
                "clock_graphics": int(values[7]),
                "clock_memory": int(values[8]),
            }
        except (subprocess.CalledProcessError, ValueError, IndexError) as e:
            print(f"Error querying GPU info: {e}")
            return {}

    def set_power_limit(self, power_watts: int) -> bool:
        """
        Set GPU power limit.

        Args:
            power_watts: Power limit in watts

        Returns:
            True if successful, False otherwise
        """
        # Store default power limit if not already stored
        if self._default_power_limit is None:
            info = self.get_gpu_info()
            self._default_power_limit = info.get("power_default_limit")

        cmd = [self.nvidia_smi, "-i", str(self.gpu_id), "-pl", str(power_watts)]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"[OK] Set power limit to {power_watts}W")
            time.sleep(1)  # Allow time for setting to take effect
            return True
        except subprocess.CalledProcessError as e:
            print(f"[X] Failed to set power limit to {power_watts}W")
            print(f"  Error: {e.stderr}")
            if "insufficient permissions" in e.stderr.lower() or "access denied" in e.stderr.lower():
                print("  -> Run as Administrator to change power limits")
            return False

    def set_memory_clock_offset(self, offset_mhz: int) -> bool:
        """
        Set memory clock frequency offset.

        Args:
            offset_mhz: Memory clock offset in MHz (can be negative)

        Returns:
            True if successful, False otherwise

        Note:
            Not all GPUs support memory clock offsets. This will fail gracefully.
        """
        cmd = [self.nvidia_smi, "-i", str(self.gpu_id), "-lmc", str(offset_mhz)]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"[OK] Set memory clock offset to {offset_mhz:+d}MHz")
            time.sleep(1)
            return True
        except subprocess.CalledProcessError as e:
            print(f"[X] Failed to set memory clock offset to {offset_mhz:+d}MHz")
            print(f"  Info: This GPU may not support memory clock locking")
            return False

    def reset_memory_clock(self) -> bool:
        """
        Reset memory clock to default (unlocked).

        Returns:
            True if successful, False otherwise
        """
        cmd = [self.nvidia_smi, "-i", str(self.gpu_id), "-rmc"]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            print("[OK] Reset memory clock to default")
            time.sleep(1)
            return True
        except subprocess.CalledProcessError:
            # Silently fail - not all GPUs support this
            return False

    def reset_gpu_clocks(self) -> bool:
        """
        Reset all GPU clocks to default.

        Returns:
            True if successful, False otherwise
        """
        cmd = [self.nvidia_smi, "-i", str(self.gpu_id), "-rgc"]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            print("[OK] Reset GPU clocks to default")
            return True
        except subprocess.CalledProcessError:
            return False

    def reset_power_limit(self) -> bool:
        """
        Reset power limit to default.

        Returns:
            True if successful, False otherwise
        """
        if self._default_power_limit is None:
            info = self.get_gpu_info()
            self._default_power_limit = info.get("power_default_limit", 285)

        return self.set_power_limit(int(self._default_power_limit))

    def reset_all(self):
        """Reset GPU to default state (power limit, clocks)."""
        print("\nResetting GPU to default state...")
        self.reset_power_limit()
        self.reset_memory_clock()
        self.reset_gpu_clocks()
        print("GPU reset complete\n")

    def enable_persistence_mode(self) -> bool:
        """
        Enable persistence mode for faster measurements.

        Returns:
            True if successful, False otherwise
        """
        cmd = [self.nvidia_smi, "-i", str(self.gpu_id), "-pm", "1"]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
            print("[OK] Enabled persistence mode")
            return True
        except subprocess.CalledProcessError:
            print("[X] Failed to enable persistence mode (may require admin)")
            return False

    def get_current_power_limit(self) -> Optional[float]:
        """
        Get current power limit.

        Returns:
            Current power limit in watts, or None if error
        """
        cmd = [
            self.nvidia_smi,
            f"--id={self.gpu_id}",
            "--query-gpu=power.limit",
            "--format=csv,noheader,nounits"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError):
            return None


def check_admin_privileges() -> bool:
    """
    Check if running with administrator privileges (Windows).

    Returns:
        True if admin, False otherwise
    """
    try:
        import ctypes
        return ctypes.windll.shell32.IsUserAnAdmin() != 0
    except:
        return False


def main():
    """Test GPU control functionality."""
    print("=== GPU Control Test ===\n")

    # Check admin status
    if not check_admin_privileges():
        print("[!] Warning: Not running as Administrator")
        print("  Power limiting will fail without admin privileges\n")

    # Initialize GPU control
    gpu = GPUControl(gpu_id=0)

    # Get GPU info
    print("GPU Information:")
    info = gpu.get_gpu_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("\n" + "="*50)
    print("To use this module:")
    print("  from gpu_control import GPUControl")
    print("  gpu = GPUControl()")
    print("  gpu.set_power_limit(200)  # Set to 200W")
    print("  gpu.reset_all()  # Reset to defaults")
    print("="*50)


if __name__ == "__main__":
    main()

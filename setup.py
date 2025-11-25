"""
Setup Helper Script

Guides user through dependency installation and environment verification.
"""

import os
import sys
import subprocess
import platform


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def check_python_version():
    """Check if Python version is compatible."""
    print_header("Checking Python Version")

    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major == 3 and version.minor >= 10:
        print("[OK] Python version is compatible (>= 3.10)")
        return True
    else:
        print("[X] Python version must be >= 3.10")
        print("Please install Python 3.10 or later")
        return False


def check_uv_installed():
    """Check if uv is installed."""
    print_header("Checking uv Package Manager")

    try:
        result = subprocess.run(['uv', '--version'],
                              capture_output=True, text=True, check=True)
        print(f"[OK] uv is installed: {result.stdout.strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[X] uv is not installed")
        return False


def install_uv():
    """Install uv package manager."""
    print("\nInstalling uv...")
    print("Run this command in PowerShell:")
    print("  powershell -c \"irm https://astral.sh/uv/install.ps1 | iex\"")
    print("\nAfter installation, restart your terminal and run this script again.")


def install_dependencies():
    """Install project dependencies using uv."""
    print_header("Installing Dependencies")

    print("Installing PyTorch with CUDA 12.6 support...")
    print("This may take several minutes...\n")

    # Install PyTorch with CUDA
    cmd_pytorch = [
        'uv', 'pip', 'install',
        'torch', 'torchvision',
        '--index-url', 'https://download.pytorch.org/whl/cu126'
    ]

    try:
        subprocess.run(cmd_pytorch, check=True)
        print("[OK] PyTorch installed successfully")
    except subprocess.CalledProcessError:
        print("[X] Failed to install PyTorch")
        return False

    # Install other dependencies
    print("\nInstalling other dependencies...")
    cmd_others = [
        'uv', 'pip', 'install',
        'nvidia-ml-py3', 'pandas', 'matplotlib', 'seaborn', 'numpy'
    ]

    try:
        subprocess.run(cmd_others, check=True)
        print("[OK] All dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("[X] Failed to install dependencies")
        return False


def verify_cuda():
    """Verify CUDA is accessible via PyTorch."""
    print_header("Verifying CUDA")

    try:
        import torch

        print(f"PyTorch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()

        if cuda_available:
            print(f"[OK] CUDA is available")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            return True
        else:
            print("[X] CUDA is not available")
            print("Please ensure:")
            print("  1. NVIDIA GPU drivers are installed")
            print("  2. CUDA 12.6 is installed")
            print("  3. PyTorch was installed with CUDA support")
            return False

    except ImportError:
        print("[X] PyTorch is not installed")
        return False


def check_nvidia_smi():
    """Check if nvidia-smi is accessible."""
    print_header("Checking NVIDIA SMI")

    try:
        result = subprocess.run(['nvidia-smi', '--version'],
                              capture_output=True, text=True, check=True)
        print("[OK] nvidia-smi is accessible")
        print(result.stdout.strip())
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[X] nvidia-smi not found")
        print("Please ensure NVIDIA drivers are installed")
        return False


def check_admin():
    """Check if running with admin privileges."""
    print_header("Checking Administrator Privileges")

    try:
        import ctypes
        is_admin = ctypes.windll.shell32.IsUserAnAdmin() != 0

        if is_admin:
            print("[OK] Running with Administrator privileges")
            print("  (Required for GPU power limiting)")
        else:
            print("[!] Not running with Administrator privileges")
            print("  Power limiting will not work without admin rights")
            print("  To run as admin: Right-click PowerShell -> Run as administrator")

        return is_admin
    except:
        print("[!] Unable to check admin status")
        return False


def run_quick_test():
    """Offer to run quick test."""
    print_header("Setup Complete")

    print("All dependencies are installed and verified!")
    print("\nNext steps:")
    print("  1. Run quick test: py quick_test.py")
    print("  2. Run full benchmarks (as Admin): py benchmark_runner.py")
    print("  3. Analyze results: py analyze_results.py <results_dir>")

    print("\nWould you like to run the quick test now? (y/n): ", end='')
    response = input().strip().lower()

    if response == 'y':
        print("\nRunning quick test...")
        subprocess.run([sys.executable, 'quick_test.py'])


def main():
    """Main setup flow."""
    print("\n" + "="*70)
    print("  GPU POWER-LIMITING BENCHMARKS - SETUP SCRIPT")
    print("="*70)

    # Check Python version
    if not check_python_version():
        return

    # Check uv
    if not check_uv_installed():
        install_uv()
        return

    # Check nvidia-smi
    check_nvidia_smi()

    # Check admin (warning only)
    check_admin()

    # Install dependencies
    print("\nWould you like to install/update dependencies? (y/n): ", end='')
    response = input().strip().lower()

    if response == 'y':
        if not install_dependencies():
            print("\nSetup failed. Please fix errors and try again.")
            return

    # Verify CUDA
    if not verify_cuda():
        print("\n[X] Setup incomplete - CUDA verification failed")
        return

    # Offer to run quick test
    run_quick_test()


if __name__ == "__main__":
    main()

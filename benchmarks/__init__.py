"""
Benchmarks Module

Contains GPU benchmark implementations for sustainable computing analysis.
"""

from .gemm import GEMMBenchmark
from .resnet50 import ResNet50Benchmark
from .bandwidth import BandwidthBenchmark

__all__ = ['GEMMBenchmark', 'ResNet50Benchmark', 'BandwidthBenchmark']

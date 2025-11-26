"""
ASR Adapter-Based Fine-Tuning Package

This package implements efficient adapter-based fine-tuning for
low-resource ASR using frozen pre-trained models.

Author: ASR Fellowship Candidate
Date: 2025-11-26
"""

__version__ = "1.0.0"
__author__ = "ASR Fellowship Candidate"

from src.data import ASRDataset, DataCollatorCTCWithPadding
from src.models import BottleneckAdapter, ASRModelWithAdapters
from src.evaluation import compute_metrics, calculate_wer

__all__ = [
    "ASRDataset",
    "DataCollatorCTCWithPadding",
    "BottleneckAdapter",
    "ASRModelWithAdapters",
    "compute_metrics",
    "calculate_wer",
]

"""
Model modules for ASR with adapters.
"""

from src.models.adapters import (
    BottleneckAdapter,
    AdapterLayer,
    add_adapters_to_model
)
from src.models.asr_with_adapters import ASRModelWithAdapters

__all__ = [
    "BottleneckAdapter",
    "AdapterLayer",
    "add_adapters_to_model",
    "ASRModelWithAdapters",
]

"""
Information-Optimal MRI Reconstruction

A research framework for developing and analyzing information-theoretically
optimal encoding schemes for MRI reconstruction that go beyond traditional
Fourier encoding.

Author: Optimal MRI Research Team
License: MIT
"""

__version__ = "0.1.0"

from . import physics
from . import encoding
from . import reconstruction
from . import simulation
from . import analysis
from . import visualization

__all__ = [
    "physics",
    "encoding",
    "reconstruction",
    "simulation",
    "analysis",
    "visualization",
]

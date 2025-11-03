"""
Physics module for MRI signal generation and Bloch equations.
"""

from .signal_generation import (
    mri_signal_equation,
    mri_signal_equation_adjoint,
    add_noise,
    estimate_snr,
)

__all__ = [
    "mri_signal_equation",
    "mri_signal_equation_adjoint",
    "add_noise",
    "estimate_snr",
]

"""
Simulation module for generating phantoms and test data.
"""

from .phantom_generator import (
    shepp_logan_phantom,
    brain_phantom,
    parametric_phantom,
    add_texture,
    generate_phantom_dataset,
)

__all__ = [
    "shepp_logan_phantom",
    "brain_phantom",
    "parametric_phantom",
    "add_texture",
    "generate_phantom_dataset",
]

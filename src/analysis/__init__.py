"""
Analysis module for Fisher information and encoding comparison.
"""

from .fisher_information import (
    compute_fisher_information_matrix,
    compute_fisher_information_trace,
    compute_fisher_information_eigenvalues,
    compare_encoding_fisher_information,
    cramér_rao_lower_bound,
    effective_information_content,
)

__all__ = [
    "compute_fisher_information_matrix",
    "compute_fisher_information_trace",
    "compute_fisher_information_eigenvalues",
    "compare_encoding_fisher_information",
    "cramér_rao_lower_bound",
    "effective_information_content",
]

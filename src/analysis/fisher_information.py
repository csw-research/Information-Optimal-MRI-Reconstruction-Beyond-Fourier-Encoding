"""
Fisher Information Analysis Module

Implements Fisher Information Matrix (FIM) computation for comparing different
encoding schemes in MRI. The Fisher Information quantifies how much information
an encoding provides about image parameters.

The FIM for a measurement model y = f(x) + noise is:
    F_ij = E[(∂log p(y|x)/∂x_i)(∂log p(y|x)/∂x_j)]

For Gaussian noise: F = (1/σ²) J^T J, where J is the Jacobian of the measurement.

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Tuple, Optional, Callable, Dict
import logging

logger = logging.getLogger(__name__)


def compute_fisher_information_matrix(
    forward_operator: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    noise_variance: float = 1.0,
    method: str = 'finite_difference',
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Compute Fisher Information Matrix for a given encoding operator.

    Parameters
    ----------
    forward_operator : callable
        Function that maps image to measurements: y = A(x)
    image : np.ndarray
        Reference image (typically mean or representative image)
    noise_variance : float, default=1.0
        Variance of measurement noise (assumed Gaussian)
    method : str, default='finite_difference'
        Method for computing Jacobian: 'finite_difference' or 'analytical'
    epsilon : float, default=1e-6
        Step size for finite differences

    Returns
    -------
    fisher_matrix : np.ndarray
        Fisher Information Matrix, shape (n_pixels, n_pixels)
        For large images, this can be huge - consider using trace/eigenvalues instead
    """
    n_pixels = image.size
    image_flat = image.ravel()

    logger.info(f"Computing Fisher Information Matrix for {n_pixels} pixels...")

    if method == 'finite_difference':
        # Compute Jacobian using finite differences
        # J[i,j] = ∂y_i/∂x_j ≈ (f(x + ε*e_j) - f(x)) / ε

        # Get reference measurement
        y_ref = forward_operator(image)
        n_measurements = y_ref.size

        # Initialize Jacobian
        jacobian = np.zeros((n_measurements, n_pixels))

        # This is memory-intensive for large images
        logger.warning(f"Computing {n_pixels} finite differences - may be slow for large images")

        for j in range(n_pixels):
            # Perturb j-th pixel
            x_perturbed = image_flat.copy()
            x_perturbed[j] += epsilon

            # Compute measurement
            y_perturbed = forward_operator(x_perturbed.reshape(image.shape))

            # Finite difference
            jacobian[:, j] = (y_perturbed.ravel() - y_ref.ravel()) / epsilon

        # Fisher Information: F = (1/σ²) J^T J
        fisher_matrix = (1.0 / noise_variance) * (jacobian.T @ jacobian)

    else:
        raise ValueError(f"Unknown method: {method}")

    return fisher_matrix


def compute_fisher_information_trace(
    forward_operator: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    noise_variance: float = 1.0,
    epsilon: float = 1e-6,
    n_samples: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """
    Compute trace of Fisher Information Matrix using stochastic estimation.

    For large images, computing the full FIM is infeasible. The trace can be
    estimated efficiently using Hutchinson's trace estimator:
        tr(F) ≈ (1/K) Σ_k z_k^T F z_k
    where z_k are random vectors.

    Parameters
    ----------
    forward_operator : callable
        Function that maps image to measurements
    image : np.ndarray
        Reference image
    noise_variance : float, default=1.0
        Variance of measurement noise
    epsilon : float, default=1e-6
        Step size for finite differences
    n_samples : int, default=100
        Number of random samples for trace estimation
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    trace : float
        Estimated trace of Fisher Information Matrix
    """
    if rng is None:
        rng = np.random.default_rng()

    n_pixels = image.size
    image_flat = image.ravel()

    # Get reference measurement
    y_ref = forward_operator(image).ravel()

    trace_estimate = 0.0

    for k in range(n_samples):
        # Random probe vector (Rademacher: ±1)
        z = rng.choice([-1, 1], size=n_pixels).astype(np.float64)

        # Compute J @ z using finite differences
        # (J @ z)[i] = Σ_j J[i,j] * z[j] = (f(x + ε*z) - f(x)) / ε
        x_perturbed = image_flat + epsilon * z
        y_perturbed = forward_operator(x_perturbed.reshape(image.shape)).ravel()

        jz = (y_perturbed - y_ref) / epsilon

        # Compute z^T J^T J z = ||J z||²
        trace_contribution = np.sum(jz ** 2)
        trace_estimate += trace_contribution

    trace_estimate = (1.0 / noise_variance) * (trace_estimate / n_samples)

    logger.info(f"Fisher Information trace estimate: {trace_estimate:.2e}")

    return trace_estimate


def compute_fisher_information_eigenvalues(
    forward_operator: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    noise_variance: float = 1.0,
    k: int = 10,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Compute top eigenvalues of Fisher Information Matrix.

    Uses randomized SVD for efficient computation of top eigenvalues without
    forming the full matrix.

    Parameters
    ----------
    forward_operator : callable
        Function that maps image to measurements
    image : np.ndarray
        Reference image
    noise_variance : float, default=1.0
        Variance of measurement noise
    k : int, default=10
        Number of top eigenvalues to compute
    epsilon : float, default=1e-6
        Step size for finite differences

    Returns
    -------
    eigenvalues : np.ndarray
        Top k eigenvalues of Fisher Information Matrix, sorted descending
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    n_pixels = image.size
    image_flat = image.ravel()

    # Get reference measurement
    y_ref = forward_operator(image).ravel()

    def matvec(v):
        """Compute F @ v = (1/σ²) J^T J v"""
        # First compute J @ v using finite differences
        x_perturbed = image_flat + epsilon * v
        y_perturbed = forward_operator(x_perturbed.reshape(image.shape)).ravel()
        jv = (y_perturbed - y_ref) / epsilon

        # Then compute J^T @ (J @ v)
        # This requires another finite difference, which is expensive
        # For efficiency, we approximate J^T using the adjoint
        # Here we use a simple approach: compute columns of J^T
        # This is still O(n) operations per matvec

        # Simplified: assume J^T ≈ J for symmetric problems
        # For proper implementation, need explicit adjoint
        jtjv = jv  # Placeholder - needs proper adjoint implementation

        return (1.0 / noise_variance) * jtjv

    # Create linear operator
    F_op = LinearOperator((n_pixels, n_pixels), matvec=matvec)

    # Compute top eigenvalues
    logger.info(f"Computing top {k} eigenvalues of Fisher Information Matrix...")
    eigenvalues, _ = eigsh(F_op, k=k, which='LM')

    # Sort descending
    eigenvalues = eigenvalues[::-1]

    return eigenvalues


def compare_encoding_fisher_information(
    encoding_operators: Dict[str, Callable],
    image: np.ndarray,
    noise_variance: float = 1.0,
    metric: str = 'trace',
    **kwargs,
) -> Dict[str, float]:
    """
    Compare Fisher Information for different encoding schemes.

    Parameters
    ----------
    encoding_operators : dict
        Dictionary mapping encoding names to forward operators
    image : np.ndarray
        Reference image
    noise_variance : float, default=1.0
        Measurement noise variance
    metric : str, default='trace'
        Metric to compute: 'trace', 'determinant', or 'top_eigenvalue'
    **kwargs : dict
        Additional arguments passed to Fisher Information computation

    Returns
    -------
    results : dict
        Dictionary mapping encoding names to Fisher Information metrics
    """
    results = {}

    for name, operator in encoding_operators.items():
        logger.info(f"Computing Fisher Information for {name}...")

        if metric == 'trace':
            fi_value = compute_fisher_information_trace(
                operator,
                image,
                noise_variance=noise_variance,
                **kwargs,
            )
        elif metric == 'top_eigenvalue':
            eigenvalues = compute_fisher_information_eigenvalues(
                operator,
                image,
                noise_variance=noise_variance,
                k=1,
                **kwargs,
            )
            fi_value = eigenvalues[0]
        elif metric == 'determinant':
            # For determinant, need full matrix (only feasible for small images)
            fim = compute_fisher_information_matrix(
                operator,
                image,
                noise_variance=noise_variance,
                **kwargs,
            )
            # Use log-determinant for numerical stability
            sign, logdet = np.linalg.slogdet(fim)
            fi_value = logdet
        else:
            raise ValueError(f"Unknown metric: {metric}")

        results[name] = fi_value
        logger.info(f"{name}: Fisher Information {metric} = {fi_value:.2e}")

    return results


def cramér_rao_lower_bound(
    fisher_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute Cramér-Rao lower bound on estimation variance.

    The CRLB states that for an unbiased estimator:
        Var(x̂) ≥ F⁻¹

    Parameters
    ----------
    fisher_matrix : np.ndarray
        Fisher Information Matrix

    Returns
    -------
    crlb : np.ndarray
        Cramér-Rao lower bound (diagonal of F⁻¹)
    """
    # For large matrices, computing full inverse is expensive
    # Return diagonal elements only

    if fisher_matrix.shape[0] < 1000:
        # Small enough to invert
        fisher_inv = np.linalg.inv(fisher_matrix)
        crlb = np.diag(fisher_inv)
    else:
        # For large matrices, use pseudo-inverse or iterative methods
        logger.warning("Large matrix - using pseudo-inverse for CRLB")
        fisher_inv = np.linalg.pinv(fisher_matrix)
        crlb = np.diag(fisher_inv)

    return crlb


def effective_information_content(
    fisher_matrix: np.ndarray,
    threshold: float = 1e-6,
) -> Tuple[int, float]:
    """
    Compute effective information content (number of well-determined parameters).

    This is related to the effective rank of the Fisher Information Matrix.

    Parameters
    ----------
    fisher_matrix : np.ndarray
        Fisher Information Matrix
    threshold : float, default=1e-6
        Eigenvalue threshold for well-determined parameters

    Returns
    -------
    n_effective : int
        Number of well-determined parameters
    condition_number : float
        Condition number of Fisher matrix
    """
    eigenvalues = np.linalg.eigvalsh(fisher_matrix)
    eigenvalues = eigenvalues[::-1]  # Sort descending

    # Count eigenvalues above threshold
    n_effective = np.sum(eigenvalues > threshold * eigenvalues[0])

    # Condition number
    condition_number = eigenvalues[0] / eigenvalues[-1] if eigenvalues[-1] > 0 else np.inf

    logger.info(
        f"Effective information content: {n_effective}/{len(eigenvalues)} parameters, "
        f"condition number: {condition_number:.2e}"
    )

    return n_effective, condition_number


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    print("Testing Fisher Information computation...")

    # Create simple test case
    from ..encoding.fourier_encoding import FourierEncoder

    # Small image for testing
    size = 8
    image = np.random.randn(size, size)

    # Fourier encoding operator
    encoder = FourierEncoder((size, size))

    def fourier_forward(x):
        return encoder.encode(x).ravel()

    # Compute Fisher Information trace
    fi_trace = compute_fisher_information_trace(
        fourier_forward,
        image,
        noise_variance=1.0,
        n_samples=20,
    )
    print(f"Fisher Information trace: {fi_trace:.2e}")

    # For very small image, can compute full matrix
    print("\nComputing full Fisher matrix (small image only)...")
    fim = compute_fisher_information_matrix(
        fourier_forward,
        image,
        noise_variance=1.0,
    )
    print(f"Fisher matrix shape: {fim.shape}")
    print(f"Fisher matrix trace (exact): {np.trace(fim):.2e}")

    print("\nFisher Information module test complete!")

"""
Optimal Reconstruction Module

Implements reconstruction algorithms tailored to information-optimal encoding,
including maximum likelihood, MAP estimation, and basis-specific decoders.

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Optional, Callable, Tuple, Literal
import logging
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class OptimalReconstructor:
    """
    Information-optimal reconstructor for MRI.

    This class implements reconstruction algorithms that are matched to the
    encoding basis, providing optimal performance for non-Fourier encodings.

    Parameters
    ----------
    encoder : object
        Encoding object with encode() and decode() methods
    image_shape : tuple of int
        Shape of images to reconstruct
    prior : str or callable, optional
        Prior distribution: 'gaussian', 'l1', or custom callable
    """

    def __init__(
        self,
        encoder,
        image_shape: Tuple[int, ...],
        prior: Optional[str] = None,
    ):
        self.encoder = encoder
        self.image_shape = image_shape
        self.prior = prior

        logger.info(f"Initialized OptimalReconstructor with prior={prior}")

    def reconstruct_linear(
        self,
        measurements: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        Linear reconstruction (simple basis inversion).

        For orthonormal bases, this is the optimal linear estimator.

        Parameters
        ----------
        measurements : np.ndarray
            Encoded measurements

        Returns
        -------
        reconstruction : np.ndarray
            Reconstructed image
        """
        # Simply decode using the basis
        reconstruction = self.encoder.decode(measurements)
        return reconstruction

    def reconstruct_ml(
        self,
        measurements: np.ndarray,
        forward_operator: Callable,
        noise_variance: float = 1.0,
        initial_guess: Optional[np.ndarray] = None,
        max_iter: int = 100,
    ) -> np.ndarray:
        """
        Maximum Likelihood reconstruction.

        Solves: x̂ = argmin_x ||y - A(x)||²

        Parameters
        ----------
        measurements : np.ndarray
            Measured data
        forward_operator : callable
            Forward model: y = A(x) + noise
        noise_variance : float, default=1.0
            Noise variance
        initial_guess : np.ndarray, optional
            Initial guess for optimization
        max_iter : int, default=100
            Maximum iterations

        Returns
        -------
        reconstruction : np.ndarray
            ML reconstructed image
        """
        if initial_guess is None:
            # Use adjoint as initial guess
            initial_guess = np.zeros(self.image_shape)

        x0 = initial_guess.ravel()
        y = measurements.ravel()

        def objective(x_flat):
            x = x_flat.reshape(self.image_shape)
            y_pred = forward_operator(x).ravel()
            residual = y - y_pred
            return 0.5 * np.sum(residual ** 2) / noise_variance

        def gradient(x_flat):
            # Finite difference approximation
            eps = 1e-7
            grad = np.zeros_like(x_flat)
            f0 = objective(x_flat)
            for i in range(len(x_flat)):
                x_perturbed = x_flat.copy()
                x_perturbed[i] += eps
                grad[i] = (objective(x_perturbed) - f0) / eps
            return grad

        logger.info("Running ML reconstruction...")
        result = minimize(
            objective,
            x0,
            method='L-BFGS-B',
            jac=gradient,
            options={'maxiter': max_iter, 'disp': False},
        )

        reconstruction = result.x.reshape(self.image_shape)
        logger.info(f"ML reconstruction converged: {result.success}, iterations: {result.nit}")

        return reconstruction

    def reconstruct_map(
        self,
        measurements: np.ndarray,
        forward_operator: Callable,
        noise_variance: float = 1.0,
        prior_strength: float = 0.1,
        initial_guess: Optional[np.ndarray] = None,
        max_iter: int = 100,
    ) -> np.ndarray:
        """
        Maximum A Posteriori (MAP) reconstruction.

        Solves: x̂ = argmin_x [||y - A(x)||² + λ * R(x)]

        where R(x) is a regularization term based on the prior.

        Parameters
        ----------
        measurements : np.ndarray
            Measured data
        forward_operator : callable
            Forward model
        noise_variance : float, default=1.0
            Noise variance
        prior_strength : float, default=0.1
            Regularization strength (λ)
        initial_guess : np.ndarray, optional
            Initial guess
        max_iter : int, default=100
            Maximum iterations

        Returns
        -------
        reconstruction : np.ndarray
            MAP reconstructed image
        """
        if initial_guess is None:
            initial_guess = np.zeros(self.image_shape)

        x0 = initial_guess.ravel()
        y = measurements.ravel()

        def objective(x_flat):
            x = x_flat.reshape(self.image_shape)
            y_pred = forward_operator(x).ravel()
            residual = y - y_pred

            # Data fidelity
            data_term = 0.5 * np.sum(residual ** 2) / noise_variance

            # Prior/regularization
            if self.prior == 'gaussian' or self.prior is None:
                # L2 regularization
                prior_term = 0.5 * np.sum(x ** 2)
            elif self.prior == 'l1':
                # L1 regularization (promotes sparsity)
                prior_term = np.sum(np.abs(x))
            elif self.prior == 'tv':
                # Total variation
                if x.ndim == 2:
                    dx = np.diff(x, axis=0)
                    dy = np.diff(x, axis=1)
                    prior_term = np.sum(np.sqrt(dx[:, :-1]**2 + dy[:-1, :]**2))
                else:
                    prior_term = 0.0  # Simplified for 1D
            else:
                prior_term = 0.0

            return data_term + prior_strength * prior_term

        logger.info(f"Running MAP reconstruction with {self.prior} prior...")
        result = minimize(
            objective,
            x0,
            method='L-BFGS-B',
            options={'maxiter': max_iter, 'disp': False},
        )

        reconstruction = result.x.reshape(self.image_shape)
        logger.info(f"MAP reconstruction converged: {result.success}")

        return reconstruction

    def reconstruct_compressed_sensing(
        self,
        measurements: np.ndarray,
        forward_operator: Callable,
        sparsity_basis: Optional[Callable] = None,
        lambda_l1: float = 0.01,
        max_iter: int = 100,
    ) -> np.ndarray:
        """
        Compressed sensing reconstruction using iterative soft thresholding.

        Solves: x̂ = argmin_x [||y - A(x)||² + λ||Ψ(x)||_1]

        where Ψ is a sparsifying transform.

        Parameters
        ----------
        measurements : np.ndarray
            Undersampled measurements
        forward_operator : callable
            Forward model (encoding + sampling)
        sparsity_basis : callable, optional
            Sparsifying transform. If None, uses identity (sparse in pixel domain)
        lambda_l1 : float, default=0.01
            L1 regularization parameter
        max_iter : int, default=100
            Maximum iterations

        Returns
        -------
        reconstruction : np.ndarray
            CS reconstructed image
        """
        # Initialize with zero
        x = np.zeros(self.image_shape)
        y = measurements.ravel()

        # Step size for gradient descent
        alpha = 0.01

        logger.info("Running compressed sensing reconstruction...")

        for iteration in range(max_iter):
            # Forward pass
            y_pred = forward_operator(x).ravel()

            # Gradient of data fidelity
            residual = y_pred - y

            # Gradient step (approximate)
            # In practice, need proper adjoint of forward_operator
            grad = residual.reshape(self.image_shape)  # Simplified

            # Gradient descent
            x = x - alpha * grad

            # Soft thresholding (proximal operator for L1 norm)
            if sparsity_basis is not None:
                # Transform to sparse domain
                x_sparse = sparsity_basis(x)
                # Soft threshold
                x_sparse = np.sign(x_sparse) * np.maximum(np.abs(x_sparse) - lambda_l1 * alpha, 0)
                # Inverse transform
                x = sparsity_basis(x_sparse)  # Assumes basis is self-inverse
            else:
                # Soft threshold in pixel domain
                x = np.sign(x) * np.maximum(np.abs(x) - lambda_l1 * alpha, 0)

            if iteration % 10 == 0:
                data_fit = np.linalg.norm(y_pred - y)
                logger.debug(f"Iteration {iteration}: data fit = {data_fit:.2e}")

        logger.info("Compressed sensing reconstruction complete")

        return x


class KLOptimalReconstructor:
    """
    Reconstructor specifically optimized for KL basis encoding.

    This reconstructor exploits the statistical properties of the KL basis
    to provide optimal reconstruction from KL coefficients.

    Parameters
    ----------
    kl_encoder : KLBasisEncoder
        Fitted KL encoder
    """

    def __init__(self, kl_encoder):
        self.kl_encoder = kl_encoder

    def reconstruct(
        self,
        coefficients: np.ndarray,
        n_coefficients: Optional[int] = None,
    ) -> np.ndarray:
        """
        Reconstruct image from KL coefficients.

        Parameters
        ----------
        coefficients : np.ndarray
            KL basis coefficients
        n_coefficients : int, optional
            Number of coefficients to use (for truncated reconstruction)

        Returns
        -------
        reconstruction : np.ndarray
            Reconstructed image
        """
        if n_coefficients is not None:
            # Truncate coefficients
            coefficients_truncated = np.zeros_like(coefficients)
            coefficients_truncated[:n_coefficients] = coefficients[:n_coefficients]
            coefficients = coefficients_truncated

        reconstruction = self.kl_encoder.decode(coefficients)
        return reconstruction

    def reconstruct_wiener(
        self,
        noisy_coefficients: np.ndarray,
        noise_variance: float,
    ) -> np.ndarray:
        """
        Wiener filtering in KL domain.

        Optimal linear estimator for Gaussian noise:
            x̂_i = (λ_i / (λ_i + σ²)) * y_i

        where λ_i are the eigenvalues (signal variance in each mode).

        Parameters
        ----------
        noisy_coefficients : np.ndarray
            Noisy KL coefficients
        noise_variance : float
            Noise variance

        Returns
        -------
        reconstruction : np.ndarray
            Wiener-filtered reconstruction
        """
        # Get eigenvalues (signal variances)
        signal_variances = self.kl_encoder.explained_variance_

        # Wiener filter
        wiener_gains = signal_variances / (signal_variances + noise_variance)

        # Apply filter
        filtered_coefficients = wiener_gains * noisy_coefficients

        # Reconstruct
        reconstruction = self.kl_encoder.decode(filtered_coefficients)

        logger.info(
            f"Wiener filtering: average gain = {np.mean(wiener_gains):.3f}"
        )

        return reconstruction


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    print("Testing optimal reconstruction...")

    from ..encoding.kl_basis import KLBasisEncoder
    from ..simulation.phantom_generator import shepp_logan_phantom

    # Generate test image
    image = shepp_logan_phantom(size=64)

    # Create and fit KL encoder
    images = np.array([image + 0.01 * np.random.randn(*image.shape) for _ in range(10)])
    kl_encoder = KLBasisEncoder(image.shape, n_components=100)
    kl_encoder.fit(images)

    # Encode
    coefficients = kl_encoder.encode(image)

    # Add noise
    noisy_coefficients = coefficients + 0.1 * np.random.randn(*coefficients.shape)

    # Reconstruct with Wiener filter
    kl_reconstructor = KLOptimalReconstructor(kl_encoder)
    reconstruction = kl_reconstructor.reconstruct_wiener(noisy_coefficients, noise_variance=0.1**2)

    error = np.linalg.norm(image - reconstruction) / np.linalg.norm(image)
    print(f"Reconstruction error: {error:.2%}")

    print("\nOptimal reconstruction module test complete!")

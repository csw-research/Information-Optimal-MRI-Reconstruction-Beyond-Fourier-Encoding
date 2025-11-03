"""
Karhunen-Loève (KL) Basis Module

Implements the Karhunen-Loève transform for computing information-optimal
encoding bases tailored to brain image statistics. The KL basis is optimal
in the sense of maximizing variance captured per coefficient.

The KL basis is derived from the eigendecomposition of the image covariance matrix:
    Σ = E[(x - μ)(x - μ)ᵀ]

where eigenvectors form an orthonormal basis ordered by decreasing eigenvalues.

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Optional, Tuple, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class KLBasisEncoder:
    """
    Karhunen-Loève basis encoder for information-optimal MRI.

    This encoder learns a data-driven basis from training images that captures
    the dominant modes of variation in brain images, providing more efficient
    encoding than the universal Fourier basis.

    Parameters
    ----------
    image_shape : tuple of int
        Shape of images to encode
    n_components : int, optional
        Number of KL basis components to retain. If None, keeps all components.
    center_data : bool, default=True
        Whether to subtract mean image before computing covariance

    Attributes
    ----------
    mean_image_ : np.ndarray
        Mean image computed from training data
    components_ : np.ndarray
        KL basis functions (eigenvectors), shape (n_components, n_pixels)
    explained_variance_ : np.ndarray
        Eigenvalues (variance explained by each component)
    """

    def __init__(
        self,
        image_shape: Tuple[int, ...],
        n_components: Optional[int] = None,
        center_data: bool = True,
    ):
        self.image_shape = image_shape
        self.n_pixels = int(np.prod(image_shape))
        self.n_components = n_components if n_components is not None else self.n_pixels
        self.center_data = center_data

        # To be learned from data
        self.mean_image_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.is_fitted_ = False

        logger.info(
            f"Initialized KLBasisEncoder: shape={image_shape}, "
            f"n_components={self.n_components}, center={center_data}"
        )

    def fit(self, images: np.ndarray) -> 'KLBasisEncoder':
        """
        Learn KL basis from training images.

        Parameters
        ----------
        images : np.ndarray
            Training images, shape (n_samples, *image_shape)

        Returns
        -------
        self : KLBasisEncoder
            Fitted encoder
        """
        n_samples = images.shape[0]
        if images.shape[1:] != self.image_shape:
            raise ValueError(
                f"Image shapes {images.shape[1:]} do not match expected {self.image_shape}"
            )

        logger.info(f"Fitting KL basis on {n_samples} training images...")

        # Flatten images: (n_samples, n_pixels)
        X = images.reshape(n_samples, -1)

        # Center data
        if self.center_data:
            self.mean_image_ = np.mean(X, axis=0)
            X_centered = X - self.mean_image_
        else:
            self.mean_image_ = np.zeros(self.n_pixels)
            X_centered = X

        # Compute covariance matrix
        # For efficiency, use SVD when n_samples << n_pixels
        if n_samples < self.n_pixels:
            logger.info("Using SVD for efficient covariance computation")
            # X_centered = U @ Σ @ Vᵀ
            # Cov = XᵀX / (n-1) = V @ Σ² @ Vᵀ / (n-1)
            U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
            eigenvalues = (s ** 2) / (n_samples - 1)
            eigenvectors = Vt  # Already transposed
        else:
            logger.info("Computing covariance matrix directly")
            cov_matrix = np.cov(X_centered, rowvar=False)  # (n_pixels, n_pixels)

            # Eigendecomposition
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

            # Sort by decreasing eigenvalue
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx].T  # Transpose to (n_pixels, n_pixels)

        # Keep only n_components
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.components_ = eigenvectors[:self.n_components, :]

        self.is_fitted_ = True

        # Log statistics
        total_variance = np.sum(eigenvalues)
        explained_ratio = np.sum(self.explained_variance_) / total_variance
        logger.info(
            f"KL basis fitted: {self.n_components} components explain "
            f"{explained_ratio:.2%} of variance"
        )

        return self

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode image into KL basis coefficients.

        Parameters
        ----------
        image : np.ndarray
            Input image, shape self.image_shape

        Returns
        -------
        coefficients : np.ndarray
            KL basis coefficients, shape (n_components,)
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        if image.shape != self.image_shape:
            raise ValueError(f"Image shape {image.shape} does not match {self.image_shape}")

        # Flatten and center
        x = image.ravel()
        if self.center_data:
            x = x - self.mean_image_

        # Project onto KL basis: α = Φᵀ x
        coefficients = self.components_ @ x

        return coefficients

    def decode(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Decode KL coefficients back to image.

        Parameters
        ----------
        coefficients : np.ndarray
            KL basis coefficients, shape (n_components,)

        Returns
        -------
        image : np.ndarray
            Reconstructed image, shape self.image_shape
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        # Reconstruct: x = Φ α + μ
        x_reconstructed = self.components_.T @ coefficients

        if self.center_data:
            x_reconstructed = x_reconstructed + self.mean_image_

        image = x_reconstructed.reshape(self.image_shape)

        return image

    def encode_batch(self, images: np.ndarray) -> np.ndarray:
        """
        Encode batch of images.

        Parameters
        ----------
        images : np.ndarray
            Batch of images, shape (n_samples, *image_shape)

        Returns
        -------
        coefficients : np.ndarray
            KL coefficients, shape (n_samples, n_components)
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        n_samples = images.shape[0]
        X = images.reshape(n_samples, -1)

        if self.center_data:
            X = X - self.mean_image_

        coefficients = X @ self.components_.T

        return coefficients

    def decode_batch(self, coefficients: np.ndarray) -> np.ndarray:
        """
        Decode batch of coefficients.

        Parameters
        ----------
        coefficients : np.ndarray
            KL coefficients, shape (n_samples, n_components)

        Returns
        -------
        images : np.ndarray
            Reconstructed images, shape (n_samples, *image_shape)
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        n_samples = coefficients.shape[0]
        X = coefficients @ self.components_

        if self.center_data:
            X = X + self.mean_image_

        images = X.reshape(n_samples, *self.image_shape)

        return images

    def get_basis_images(self, n_basis: Optional[int] = None) -> np.ndarray:
        """
        Get KL basis functions as images for visualization.

        Parameters
        ----------
        n_basis : int, optional
            Number of basis functions to return. If None, returns all.

        Returns
        -------
        basis_images : np.ndarray
            Basis function images, shape (n_basis, *image_shape)
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        if n_basis is None:
            n_basis = self.n_components

        basis_images = self.components_[:n_basis].reshape(n_basis, *self.image_shape)
        return basis_images

    def explained_variance_ratio(self) -> np.ndarray:
        """
        Get fraction of variance explained by each component.

        Returns
        -------
        ratio : np.ndarray
            Variance explained ratio for each component
        """
        if not self.is_fitted_:
            raise RuntimeError("KL basis not fitted. Call fit() first.")

        total_variance = np.sum(self.explained_variance_)
        return self.explained_variance_ / total_variance

    def cumulative_explained_variance_ratio(self) -> np.ndarray:
        """
        Get cumulative variance explained.

        Returns
        -------
        cumulative_ratio : np.ndarray
            Cumulative variance explained
        """
        return np.cumsum(self.explained_variance_ratio())

    def save(self, filepath: str) -> None:
        """
        Save fitted KL basis to file.

        Parameters
        ----------
        filepath : str
            Path to save file (.npz format)
        """
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted encoder")

        np.savez(
            filepath,
            image_shape=self.image_shape,
            n_components=self.n_components,
            center_data=self.center_data,
            mean_image=self.mean_image_,
            components=self.components_,
            explained_variance=self.explained_variance_,
        )
        logger.info(f"Saved KL basis to {filepath}")

    def load(self, filepath: str) -> 'KLBasisEncoder':
        """
        Load fitted KL basis from file.

        Parameters
        ----------
        filepath : str
            Path to load file (.npz format)

        Returns
        -------
        self : KLBasisEncoder
            Loaded encoder
        """
        data = np.load(filepath)

        self.image_shape = tuple(data['image_shape'])
        self.n_components = int(data['n_components'])
        self.center_data = bool(data['center_data'])
        self.mean_image_ = data['mean_image']
        self.components_ = data['components']
        self.explained_variance_ = data['explained_variance']
        self.n_pixels = int(np.prod(self.image_shape))
        self.is_fitted_ = True

        logger.info(f"Loaded KL basis from {filepath}")
        return self


def compute_compression_ratio(
    kl_encoder: KLBasisEncoder,
    images: np.ndarray,
    energy_threshold: float = 0.95,
) -> Tuple[int, float]:
    """
    Compute how many KL coefficients are needed to preserve a given energy.

    Parameters
    ----------
    kl_encoder : KLBasisEncoder
        Fitted KL encoder
    images : np.ndarray
        Test images
    energy_threshold : float, default=0.95
        Fraction of energy to preserve (0 to 1)

    Returns
    -------
    n_coefficients : int
        Number of coefficients needed
    actual_energy : float
        Actual energy preserved with n_coefficients
    """
    # Encode images
    coefficients = kl_encoder.encode_batch(images)

    # Compute energy (variance) per coefficient
    coefficient_variance = np.var(coefficients, axis=0)
    total_variance = np.sum(coefficient_variance)

    # Find number of coefficients needed
    cumulative_variance = np.cumsum(coefficient_variance)
    cumulative_ratio = cumulative_variance / total_variance

    n_coefficients = np.searchsorted(cumulative_ratio, energy_threshold) + 1
    actual_energy = cumulative_ratio[n_coefficients - 1]

    logger.info(
        f"Compression: {n_coefficients}/{len(coefficients[0])} coefficients "
        f"preserve {actual_energy:.2%} energy"
    )

    return n_coefficients, actual_energy


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    print("Testing KL basis encoder...")

    # Generate synthetic training data
    np.random.seed(42)
    n_train = 100
    image_shape = (32, 32)

    # Create structured images (not random) with correlations
    images = []
    for i in range(n_train):
        # Create images with spatial structure
        x = np.linspace(-1, 1, image_shape[0])
        y = np.linspace(-1, 1, image_shape[1])
        X, Y = np.meshgrid(x, y)

        # Random combination of basis functions
        img = (
            np.random.randn() * np.exp(-(X**2 + Y**2)) +
            np.random.randn() * np.sin(2*np.pi*X) * np.cos(2*np.pi*Y) +
            np.random.randn() * (X**2 - Y**2)
        )
        images.append(img)

    images = np.array(images)

    # Fit KL basis
    kl_encoder = KLBasisEncoder(image_shape, n_components=50)
    kl_encoder.fit(images)

    # Test encoding/decoding
    test_image = images[0]
    coefficients = kl_encoder.encode(test_image)
    reconstructed = kl_encoder.decode(coefficients)

    error = np.linalg.norm(test_image - reconstructed) / np.linalg.norm(test_image)
    print(f"Reconstruction error: {error:.2e}")

    # Check variance explained
    variance_ratio = kl_encoder.explained_variance_ratio()
    cumulative_variance = kl_encoder.cumulative_explained_variance_ratio()
    print(f"First 10 components explain {cumulative_variance[9]:.2%} of variance")

    # Test compression
    n_coefs, energy = compute_compression_ratio(kl_encoder, images[:10], energy_threshold=0.95)
    print(f"Need {n_coefs} coefficients for 95% energy preservation")

    print("\nKL basis module test complete!")

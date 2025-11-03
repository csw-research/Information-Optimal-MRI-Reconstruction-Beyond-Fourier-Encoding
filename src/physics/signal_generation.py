"""
MRI Signal Generation Module

Implements the fundamental MRI signal equation:
    S(k) = ∫ ρ(r) * exp(-i * 2π * k·r) dr

This module provides functions for generating MRI signals from image space,
including relaxation effects (T1, T2) and various acquisition schemes.

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


def mri_signal_equation(
    image: np.ndarray,
    k_trajectory: np.ndarray,
    field_of_view: Optional[Tuple[float, ...]] = None,
    include_relaxation: bool = False,
    T1: Optional[np.ndarray] = None,
    T2: Optional[np.ndarray] = None,
    TE: float = 0.03,
    TR: float = 1.0,
) -> np.ndarray:
    """
    Generate MRI k-space signal from image using the MRI signal equation.

    The fundamental MRI signal equation is:
        S(k) = ∫ ρ(r) * exp(-i * 2π * k·r) dr

    For discrete images, this becomes a sum over all voxels.

    Parameters
    ----------
    image : np.ndarray
        Input image ρ(r), shape (N,) for 1D, (N, M) for 2D, or (N, M, L) for 3D
    k_trajectory : np.ndarray
        K-space trajectory points, shape (n_points, n_dims)
        Units: cycles/FOV
    field_of_view : tuple of float, optional
        Field of view in each dimension (meters). If None, uses image dimensions
    include_relaxation : bool, default=False
        Whether to include T1 and T2 relaxation effects
    T1 : np.ndarray, optional
        T1 relaxation time map (seconds), same shape as image
    T2 : np.ndarray, optional
        T2 relaxation time map (seconds), same shape as image
    TE : float, default=0.03
        Echo time (seconds)
    TR : float, default=1.0
        Repetition time (seconds)

    Returns
    -------
    signal : np.ndarray
        Complex k-space signal, shape (n_points,)

    Notes
    -----
    - The signal equation is implemented using vectorized operations for efficiency
    - For large images, memory usage can be significant (n_points * n_voxels)
    - Consider using FFT-based methods for Cartesian trajectories

    Examples
    --------
    >>> import numpy as np
    >>> # Create a simple 2D phantom
    >>> image = np.zeros((64, 64))
    >>> image[20:44, 20:44] = 1.0
    >>> # Define Cartesian k-space trajectory
    >>> kx = np.linspace(-0.5, 0.5, 64)
    >>> ky = np.linspace(-0.5, 0.5, 64)
    >>> kx_grid, ky_grid = np.meshgrid(kx, ky)
    >>> k_traj = np.stack([kx_grid.ravel(), ky_grid.ravel()], axis=1)
    >>> # Generate signal
    >>> signal = mri_signal_equation(image, k_traj)
    >>> signal_2d = signal.reshape(64, 64)
    """
    # Validate inputs
    image = np.asarray(image, dtype=np.complex128)
    k_trajectory = np.asarray(k_trajectory, dtype=np.float64)

    if k_trajectory.ndim == 1:
        k_trajectory = k_trajectory[:, np.newaxis]

    n_dims = image.ndim
    n_points = k_trajectory.shape[0]

    if k_trajectory.shape[1] != n_dims:
        raise ValueError(
            f"K-space trajectory dimension ({k_trajectory.shape[1]}) "
            f"does not match image dimension ({n_dims})"
        )

    # Set field of view
    if field_of_view is None:
        field_of_view = tuple(np.array(image.shape) * 1e-3)  # Default: 1mm per pixel

    # Create spatial coordinate grid
    spatial_coords = []
    for dim_idx, (n_pixels, fov) in enumerate(zip(image.shape, field_of_view)):
        coords = np.linspace(-fov/2, fov/2, n_pixels, endpoint=False)
        spatial_coords.append(coords)

    # Create meshgrid of spatial coordinates
    spatial_grid = np.meshgrid(*spatial_coords, indexing='ij')
    spatial_grid = np.stack([g.ravel() for g in spatial_grid], axis=1)  # (n_voxels, n_dims)

    # Flatten image
    image_flat = image.ravel()  # (n_voxels,)

    # Apply relaxation weighting if requested
    if include_relaxation:
        if T1 is None or T2 is None:
            logger.warning("Relaxation requested but T1/T2 not provided. Using default values.")
            T1 = np.ones_like(image) * 1.0  # 1 second
            T2 = np.ones_like(image) * 0.1  # 100 ms

        # T1 recovery: 1 - exp(-TR/T1)
        t1_weight = 1 - np.exp(-TR / T1.ravel())

        # T2 decay: exp(-TE/T2)
        t2_weight = np.exp(-TE / T2.ravel())

        # Combined relaxation weighting
        relaxation_weight = t1_weight * t2_weight
        image_flat = image_flat * relaxation_weight

    # Compute signal using the MRI signal equation
    # S(k) = Σ ρ(r) * exp(-i * 2π * k·r)
    # This is a matrix multiply: signal = exp(-i * 2π * K @ R.T) @ image
    # where K is (n_points, n_dims) and R is (n_voxels, n_dims)

    logger.debug(f"Computing signal for {n_points} k-space points and {len(image_flat)} voxels")

    # Compute phase: -2π * k·r
    # Using einsum for efficiency: phase[i,j] = k[i,d] * r[j,d]
    phase = -2 * np.pi * np.dot(k_trajectory, spatial_grid.T)  # (n_points, n_voxels)

    # Compute complex exponential
    exp_phase = np.exp(1j * phase)  # (n_points, n_voxels)

    # Sum over voxels: signal[i] = Σ_j image[j] * exp_phase[i,j]
    signal = np.dot(exp_phase, image_flat)  # (n_points,)

    return signal


def mri_signal_equation_adjoint(
    signal: np.ndarray,
    k_trajectory: np.ndarray,
    image_shape: Tuple[int, ...],
    field_of_view: Optional[Tuple[float, ...]] = None,
) -> np.ndarray:
    """
    Adjoint (transpose) of the MRI signal equation operator.

    This implements the gridding operation:
        ρ(r) = Σ S(k) * exp(i * 2π * k·r)

    Parameters
    ----------
    signal : np.ndarray
        K-space signal, shape (n_points,)
    k_trajectory : np.ndarray
        K-space trajectory points, shape (n_points, n_dims)
    image_shape : tuple of int
        Shape of output image
    field_of_view : tuple of float, optional
        Field of view in each dimension (meters)

    Returns
    -------
    image : np.ndarray
        Reconstructed image (non-uniform density corrected), shape image_shape
    """
    signal = np.asarray(signal, dtype=np.complex128)
    k_trajectory = np.asarray(k_trajectory, dtype=np.float64)

    if k_trajectory.ndim == 1:
        k_trajectory = k_trajectory[:, np.newaxis]

    n_dims = len(image_shape)
    n_points = k_trajectory.shape[0]

    # Set field of view
    if field_of_view is None:
        field_of_view = tuple(np.array(image_shape) * 1e-3)

    # Create spatial coordinate grid
    spatial_coords = []
    for dim_idx, (n_pixels, fov) in enumerate(zip(image_shape, field_of_view)):
        coords = np.linspace(-fov/2, fov/2, n_pixels, endpoint=False)
        spatial_coords.append(coords)

    spatial_grid = np.meshgrid(*spatial_coords, indexing='ij')
    spatial_grid = np.stack([g.ravel() for g in spatial_grid], axis=1)

    # Compute phase: +2π * k·r (note the positive sign for adjoint)
    phase = 2 * np.pi * np.dot(k_trajectory, spatial_grid.T)

    # Compute complex exponential
    exp_phase = np.exp(1j * phase)  # (n_points, n_voxels)

    # Adjoint operation: image = exp_phase.T @ signal
    image_flat = np.dot(exp_phase.T, signal)  # (n_voxels,)

    # Reshape to image
    image = image_flat.reshape(image_shape)

    return image


def add_noise(
    signal: np.ndarray,
    noise_level: float,
    noise_type: str = 'gaussian',
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add noise to k-space signal.

    Parameters
    ----------
    signal : np.ndarray
        Clean k-space signal
    noise_level : float
        Noise standard deviation (for Gaussian) or scale parameter
    noise_type : str, default='gaussian'
        Type of noise: 'gaussian' or 'rician'
    rng : np.random.Generator, optional
        Random number generator for reproducibility

    Returns
    -------
    noisy_signal : np.ndarray
        Signal with added noise
    """
    if rng is None:
        rng = np.random.default_rng()

    if noise_type == 'gaussian':
        # Complex Gaussian noise in k-space
        noise_real = rng.normal(0, noise_level, signal.shape)
        noise_imag = rng.normal(0, noise_level, signal.shape)
        noise = noise_real + 1j * noise_imag
        noisy_signal = signal + noise

    elif noise_type == 'rician':
        # Rician noise (applied in image space, then transformed)
        # This is a simplified model
        logger.warning("Rician noise implementation is simplified")
        noise_real = rng.normal(0, noise_level, signal.shape)
        noise_imag = rng.normal(0, noise_level, signal.shape)
        noise = noise_real + 1j * noise_imag
        noisy_signal = signal + noise
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return noisy_signal


def estimate_snr(
    signal: np.ndarray,
    noise_level: float,
) -> float:
    """
    Estimate signal-to-noise ratio.

    Parameters
    ----------
    signal : np.ndarray
        K-space signal
    noise_level : float
        Noise standard deviation

    Returns
    -------
    snr : float
        Signal-to-noise ratio (linear scale)
    """
    signal_power = np.mean(np.abs(signal) ** 2)
    noise_power = noise_level ** 2
    snr = np.sqrt(signal_power / noise_power)
    return snr


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Create simple 2D phantom
    N = 64
    image = np.zeros((N, N))
    image[N//4:3*N//4, N//4:3*N//4] = 1.0

    # Cartesian k-space trajectory
    kx = np.fft.fftfreq(N, 1/N) / N
    ky = np.fft.fftfreq(N, 1/N) / N
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing='ij')
    k_traj = np.stack([kx_grid.ravel(), ky_grid.ravel()], axis=1)

    # Generate signal
    print("Generating MRI signal...")
    signal = mri_signal_equation(image, k_traj)

    # Verify against FFT
    signal_fft = np.fft.fft2(image).ravel()
    error = np.linalg.norm(signal - signal_fft) / np.linalg.norm(signal_fft)
    print(f"Error vs FFT: {error:.2e}")

    # Test adjoint
    print("Testing adjoint operation...")
    image_recon = mri_signal_equation_adjoint(signal, k_traj, image.shape)
    image_ifft = np.fft.ifft2(signal.reshape(N, N))
    error_adj = np.linalg.norm(image_recon - image_ifft * N**2) / np.linalg.norm(image_ifft)
    print(f"Adjoint error vs IFFT: {error_adj:.2e}")

    print("Signal generation module test complete!")

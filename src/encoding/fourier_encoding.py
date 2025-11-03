"""
Fourier Encoding Module

Implements standard Fourier encoding for MRI, which is the conventional approach
based on linear magnetic field gradients. This serves as the baseline for comparison
with information-optimal encoding schemes.

Key methods:
- FFT-based encoding (Cartesian k-space)
- Non-uniform FFT (NUFFT) for arbitrary trajectories
- K-space trajectory generation (Cartesian, radial, spiral)

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Tuple, Optional, Literal, Union
import logging

logger = logging.getLogger(__name__)


class FourierEncoder:
    """
    Fourier encoding operator for MRI.

    This class implements the standard Fourier encoding used in conventional MRI,
    where linear gradients produce Fourier encoding in k-space.

    Parameters
    ----------
    image_shape : tuple of int
        Shape of the image to encode
    use_nufft : bool, default=False
        Whether to use non-uniform FFT for non-Cartesian trajectories
    """

    def __init__(
        self,
        image_shape: Tuple[int, ...],
        use_nufft: bool = False,
    ):
        self.image_shape = image_shape
        self.use_nufft = use_nufft
        self.ndim = len(image_shape)

        logger.info(f"Initialized FourierEncoder for {self.ndim}D images: {image_shape}")

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode image to k-space using Fourier transform.

        Parameters
        ----------
        image : np.ndarray
            Input image, shape matching self.image_shape

        Returns
        -------
        kspace : np.ndarray
            K-space data, same shape as image
        """
        if image.shape != self.image_shape:
            raise ValueError(
                f"Image shape {image.shape} does not match encoder shape {self.image_shape}"
            )

        # Standard FFT encoding
        kspace = np.fft.fftn(image, norm='ortho')

        logger.debug(f"Encoded image to k-space, shape: {kspace.shape}")
        return kspace

    def decode(self, kspace: np.ndarray) -> np.ndarray:
        """
        Decode k-space to image using inverse Fourier transform.

        Parameters
        ----------
        kspace : np.ndarray
            K-space data

        Returns
        -------
        image : np.ndarray
            Reconstructed image
        """
        image = np.fft.ifftn(kspace, norm='ortho')

        logger.debug(f"Decoded k-space to image, shape: {image.shape}")
        return image

    def encode_with_sampling(
        self,
        image: np.ndarray,
        sampling_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Encode image and apply k-space sampling mask.

        Parameters
        ----------
        image : np.ndarray
            Input image
        sampling_mask : np.ndarray
            Binary mask indicating which k-space points to sample

        Returns
        -------
        kspace_sampled : np.ndarray
            Sampled k-space data
        """
        kspace = self.encode(image)
        kspace_sampled = kspace * sampling_mask
        return kspace_sampled


class NonUniformFourierEncoder:
    """
    Non-uniform Fourier encoding for arbitrary k-space trajectories.

    Uses NUFFT (Type 1 and Type 2) for encoding/decoding with non-Cartesian
    trajectories like radial or spiral sampling.

    Parameters
    ----------
    image_shape : tuple of int
        Shape of the image
    k_trajectory : np.ndarray
        K-space trajectory coordinates, shape (n_points, ndim)
        Values in range [-0.5, 0.5] for normalized frequency
    """

    def __init__(
        self,
        image_shape: Tuple[int, ...],
        k_trajectory: np.ndarray,
    ):
        self.image_shape = image_shape
        self.k_trajectory = np.asarray(k_trajectory, dtype=np.float64)
        self.ndim = len(image_shape)
        self.n_points = len(k_trajectory)

        # Try to import finufft
        try:
            import finufft
            self.finufft = finufft
            self.has_finufft = True
            logger.info("Using finufft for NUFFT operations")
        except ImportError:
            self.has_finufft = False
            logger.warning("finufft not available, falling back to slow direct computation")

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode image using NUFFT (Type 1).

        Parameters
        ----------
        image : np.ndarray
            Input image

        Returns
        -------
        kspace : np.ndarray
            K-space samples at trajectory points, shape (n_points,)
        """
        if self.has_finufft:
            return self._encode_finufft(image)
        else:
            return self._encode_direct(image)

    def _encode_finufft(self, image: np.ndarray) -> np.ndarray:
        """Encode using finufft library (fast)."""
        # Scale k-space trajectory to finufft convention [-π, π]
        k_scaled = self.k_trajectory * 2 * np.pi

        if self.ndim == 1:
            kspace = self.finufft.nufft1d1(
                k_scaled[:, 0],
                image.astype(np.complex128),
                self.image_shape[0],
                eps=1e-6,
            )
        elif self.ndim == 2:
            kspace = self.finufft.nufft2d1(
                k_scaled[:, 0],
                k_scaled[:, 1],
                image.ravel().astype(np.complex128),
                self.image_shape,
                eps=1e-6,
            )
        elif self.ndim == 3:
            kspace = self.finufft.nufft3d1(
                k_scaled[:, 0],
                k_scaled[:, 1],
                k_scaled[:, 2],
                image.ravel().astype(np.complex128),
                self.image_shape,
                eps=1e-6,
            )
        else:
            raise ValueError(f"NUFFT not supported for {self.ndim}D")

        return kspace

    def _encode_direct(self, image: np.ndarray) -> np.ndarray:
        """Direct (slow) computation without finufft."""
        # This is a fallback implementation using the signal equation
        from ..physics.signal_generation import mri_signal_equation

        # Convert normalized k-space to physical units
        k_physical = self.k_trajectory * np.array(self.image_shape)[:, np.newaxis].T

        kspace = mri_signal_equation(image, k_physical)
        return kspace

    def decode(self, kspace: np.ndarray) -> np.ndarray:
        """
        Decode k-space samples using NUFFT (Type 2).

        Parameters
        ----------
        kspace : np.ndarray
            K-space samples, shape (n_points,)

        Returns
        -------
        image : np.ndarray
            Reconstructed image (non-density corrected)
        """
        if self.has_finufft:
            return self._decode_finufft(kspace)
        else:
            return self._decode_direct(kspace)

    def _decode_finufft(self, kspace: np.ndarray) -> np.ndarray:
        """Decode using finufft library (fast)."""
        # Scale k-space trajectory to finufft convention
        k_scaled = self.k_trajectory * 2 * np.pi

        if self.ndim == 1:
            image = self.finufft.nufft1d2(
                k_scaled[:, 0],
                kspace.astype(np.complex128),
                eps=1e-6,
            )
        elif self.ndim == 2:
            image = self.finufft.nufft2d2(
                k_scaled[:, 0],
                k_scaled[:, 1],
                kspace.astype(np.complex128),
                eps=1e-6,
            )
            image = image.reshape(self.image_shape)
        elif self.ndim == 3:
            image = self.finufft.nufft3d2(
                k_scaled[:, 0],
                k_scaled[:, 1],
                k_scaled[:, 2],
                kspace.astype(np.complex128),
                eps=1e-6,
            )
            image = image.reshape(self.image_shape)
        else:
            raise ValueError(f"NUFFT not supported for {self.ndim}D")

        return image

    def _decode_direct(self, kspace: np.ndarray) -> np.ndarray:
        """Direct (slow) computation without finufft."""
        from ..physics.signal_generation import mri_signal_equation_adjoint

        k_physical = self.k_trajectory * np.array(self.image_shape)[:, np.newaxis].T
        image = mri_signal_equation_adjoint(kspace, k_physical, self.image_shape)
        return image


def generate_cartesian_trajectory(
    image_shape: Tuple[int, ...],
    acceleration: int = 1,
    sampling_pattern: Literal['uniform', 'center', 'random'] = 'uniform',
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Cartesian k-space sampling trajectory.

    Parameters
    ----------
    image_shape : tuple of int
        Shape of the image
    acceleration : int, default=1
        Acceleration factor (R). R=1 means fully sampled
    sampling_pattern : str, default='uniform'
        Sampling pattern: 'uniform', 'center', or 'random'
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    k_trajectory : np.ndarray
        K-space coordinates, shape (n_points, ndim)
    sampling_mask : np.ndarray
        Binary sampling mask, shape image_shape
    """
    ndim = len(image_shape)
    if rng is None:
        rng = np.random.default_rng()

    # Create full Cartesian grid
    freq_coords = [np.fft.fftfreq(n, 1/n) / n for n in image_shape]
    freq_grids = np.meshgrid(*freq_coords, indexing='ij')

    # Initialize mask (1 = sampled, 0 = not sampled)
    sampling_mask = np.zeros(image_shape, dtype=bool)

    if acceleration == 1:
        # Fully sampled
        sampling_mask[:] = True

    elif sampling_pattern == 'uniform':
        # Uniform undersampling along the first dimension
        sampling_mask[::acceleration] = True

    elif sampling_pattern == 'center':
        # Center-based sampling (commonly used in parallel imaging)
        # Sample center fully, undersample periphery
        center_fraction = 1.0 / acceleration
        center_size = int(image_shape[0] * center_fraction)
        center_start = (image_shape[0] - center_size) // 2

        # Undersample periphery
        sampling_mask[::acceleration] = True
        # Fully sample center
        sampling_mask[center_start:center_start+center_size] = True

    elif sampling_pattern == 'random':
        # Random sampling with specified acceleration
        n_samples = int(np.prod(image_shape) / acceleration)
        flat_indices = rng.choice(np.prod(image_shape), size=n_samples, replace=False)
        sampling_mask.ravel()[flat_indices] = True

    else:
        raise ValueError(f"Unknown sampling pattern: {sampling_pattern}")

    # Extract sampled k-space coordinates
    k_trajectory = np.stack([g[sampling_mask] for g in freq_grids], axis=1)

    logger.info(
        f"Generated Cartesian trajectory: {len(k_trajectory)}/{np.prod(image_shape)} samples "
        f"(R={acceleration})"
    )

    return k_trajectory, sampling_mask


def generate_radial_trajectory(
    image_shape: Tuple[int, int],
    n_spokes: int,
    n_points_per_spoke: Optional[int] = None,
) -> np.ndarray:
    """
    Generate radial k-space sampling trajectory (2D only).

    Parameters
    ----------
    image_shape : tuple of (int, int)
        Shape of 2D image
    n_spokes : int
        Number of radial spokes
    n_points_per_spoke : int, optional
        Number of points per spoke. If None, uses max(image_shape)

    Returns
    -------
    k_trajectory : np.ndarray
        K-space coordinates, shape (n_spokes * n_points_per_spoke, 2)
    """
    if len(image_shape) != 2:
        raise ValueError("Radial trajectory only supported for 2D images")

    if n_points_per_spoke is None:
        n_points_per_spoke = max(image_shape)

    # Generate angles
    angles = np.linspace(0, np.pi, n_spokes, endpoint=False)

    # Generate radial distances
    radii = np.linspace(-0.5, 0.5, n_points_per_spoke)

    k_trajectory = []
    for angle in angles:
        kx = radii * np.cos(angle)
        ky = radii * np.sin(angle)
        k_trajectory.append(np.stack([kx, ky], axis=1))

    k_trajectory = np.concatenate(k_trajectory, axis=0)

    logger.info(f"Generated radial trajectory: {n_spokes} spokes, {len(k_trajectory)} points")

    return k_trajectory


def generate_spiral_trajectory(
    image_shape: Tuple[int, int],
    n_interleaves: int = 1,
    n_points: Optional[int] = None,
) -> np.ndarray:
    """
    Generate spiral k-space sampling trajectory (2D only).

    Parameters
    ----------
    image_shape : tuple of (int, int)
        Shape of 2D image
    n_interleaves : int, default=1
        Number of spiral interleaves
    n_points : int, optional
        Total number of points. If None, uses prod(image_shape)

    Returns
    -------
    k_trajectory : np.ndarray
        K-space coordinates, shape (n_points, 2)
    """
    if len(image_shape) != 2:
        raise ValueError("Spiral trajectory only supported for 2D images")

    if n_points is None:
        n_points = np.prod(image_shape)

    n_points_per_interleave = n_points // n_interleaves

    k_trajectory = []
    for interleave in range(n_interleaves):
        # Parametric spiral: r(t) = a * t, θ(t) = b * t
        t = np.linspace(0, 1, n_points_per_interleave)
        r = 0.5 * t  # Radius goes from 0 to 0.5
        theta = 2 * np.pi * 10 * t + (2 * np.pi * interleave / n_interleaves)

        kx = r * np.cos(theta)
        ky = r * np.sin(theta)
        k_trajectory.append(np.stack([kx, ky], axis=1))

    k_trajectory = np.concatenate(k_trajectory, axis=0)

    logger.info(
        f"Generated spiral trajectory: {n_interleaves} interleaves, {len(k_trajectory)} points"
    )

    return k_trajectory


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Test Fourier encoding
    print("Testing Fourier encoding...")
    image = np.random.randn(64, 64) + 1j * np.random.randn(64, 64)
    encoder = FourierEncoder(image.shape)

    kspace = encoder.encode(image)
    image_recon = encoder.decode(kspace)

    error = np.linalg.norm(image - image_recon) / np.linalg.norm(image)
    print(f"Reconstruction error: {error:.2e}")

    # Test trajectory generation
    print("\nTesting trajectory generation...")
    k_traj, mask = generate_cartesian_trajectory((64, 64), acceleration=2)
    print(f"Cartesian: {len(k_traj)} points, undersampling: {mask.mean():.2%}")

    k_traj_radial = generate_radial_trajectory((64, 64), n_spokes=32)
    print(f"Radial: {len(k_traj_radial)} points")

    k_traj_spiral = generate_spiral_trajectory((64, 64), n_interleaves=4)
    print(f"Spiral: {len(k_traj_spiral)} points")

    print("\nFourier encoding module test complete!")

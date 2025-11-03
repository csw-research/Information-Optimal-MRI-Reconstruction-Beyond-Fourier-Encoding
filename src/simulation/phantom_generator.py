"""
Phantom Generator Module

Provides functions for generating synthetic MRI phantoms for testing and validation,
including the classic Shepp-Logan phantom and brain-like phantoms with realistic
tissue contrasts and anatomical features.

Author: Optimal MRI Research Team
License: MIT
"""

import numpy as np
from typing import Tuple, Optional, Literal
import logging

logger = logging.getLogger(__name__)


def shepp_logan_phantom(
    size: int = 256,
    dtype: type = np.float64,
) -> np.ndarray:
    """
    Generate the Shepp-Logan phantom.

    The Shepp-Logan phantom is a standard test image in medical imaging,
    consisting of ellipses with different intensities representing
    different tissue types in a head cross-section.

    Parameters
    ----------
    size : int, default=256
        Size of the phantom (size x size)
    dtype : type, default=np.float64
        Data type for the output

    Returns
    -------
    phantom : np.ndarray
        Shepp-Logan phantom, shape (size, size)
    """
    try:
        from skimage.data import shepp_logan_phantom as skimage_phantom
        phantom = skimage_phantom()
        # Resize if needed
        if phantom.shape[0] != size:
            from skimage.transform import resize
            phantom = resize(phantom, (size, size), anti_aliasing=True)
        return phantom.astype(dtype)
    except ImportError:
        logger.warning("scikit-image not available, generating custom Shepp-Logan phantom")
        return _custom_shepp_logan(size, dtype)


def _custom_shepp_logan(size: int, dtype: type = np.float64) -> np.ndarray:
    """
    Custom implementation of Shepp-Logan phantom.

    This is a fallback when scikit-image is not available.
    """
    # Ellipse parameters: [center_x, center_y, major_axis, minor_axis, angle, intensity]
    ellipses = [
        [0.0, 0.0, 0.69, 0.92, 0, 2.0],
        [0.0, -0.0184, 0.6624, 0.874, 0, -0.98],
        [0.22, 0.0, 0.11, 0.31, -18, -0.02],
        [-0.22, 0.0, 0.16, 0.41, 18, -0.02],
        [0.0, 0.35, 0.21, 0.25, 0, 0.01],
        [0.0, 0.1, 0.046, 0.046, 0, 0.01],
        [0.0, -0.1, 0.046, 0.046, 0, 0.01],
        [-0.08, -0.605, 0.046, 0.023, 0, 0.01],
        [0.0, -0.605, 0.023, 0.023, 0, 0.01],
        [0.06, -0.605, 0.023, 0.046, 0, 0.01],
    ]

    phantom = np.zeros((size, size), dtype=dtype)

    # Create coordinate grid
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)

    for ellipse in ellipses:
        cx, cy, a, b, angle, intensity = ellipse

        # Rotate coordinates
        angle_rad = np.deg2rad(angle)
        X_rot = (X - cx) * np.cos(angle_rad) + (Y - cy) * np.sin(angle_rad)
        Y_rot = -(X - cx) * np.sin(angle_rad) + (Y - cy) * np.cos(angle_rad)

        # Check if inside ellipse
        inside = (X_rot / a) ** 2 + (Y_rot / b) ** 2 <= 1

        phantom[inside] += intensity

    return phantom


def brain_phantom(
    size: int = 256,
    tissue_contrasts: Optional[dict] = None,
    add_structure: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a brain-like phantom with realistic tissue contrasts.

    Parameters
    ----------
    size : int, default=256
        Size of the phantom (size x size)
    tissue_contrasts : dict, optional
        Dictionary mapping tissue types to intensity values
        Default: {'csf': 1.0, 'gray_matter': 0.7, 'white_matter': 0.5, 'background': 0.0}
    add_structure : bool, default=True
        Whether to add fine anatomical structure (sulci, gyri)
    rng : np.random.Generator, optional
        Random number generator for reproducibility

    Returns
    -------
    phantom : np.ndarray
        Brain phantom, shape (size, size)
    """
    if tissue_contrasts is None:
        tissue_contrasts = {
            'csf': 1.0,
            'gray_matter': 0.7,
            'white_matter': 0.5,
            'background': 0.0,
        }

    if rng is None:
        rng = np.random.default_rng()

    phantom = np.zeros((size, size))

    # Create coordinate grid
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)

    # Skull/background
    skull_radius = 0.9
    brain_radius = 0.75

    # CSF (cerebrospinal fluid) - outer layer
    csf_mask = (R <= brain_radius + 0.05) & (R >= brain_radius - 0.05)
    phantom[csf_mask] = tissue_contrasts['csf']

    # Gray matter - cortex
    gray_matter_outer = brain_radius - 0.05
    gray_matter_inner = brain_radius - 0.15
    gray_matter_mask = (R <= gray_matter_outer) & (R >= gray_matter_inner)
    phantom[gray_matter_mask] = tissue_contrasts['gray_matter']

    # White matter - interior
    white_matter_mask = R <= gray_matter_inner
    phantom[white_matter_mask] = tissue_contrasts['white_matter']

    # Add ventricles (CSF-filled cavities)
    ventricle1 = ((X - 0.15)**2 / 0.08**2 + (Y - 0.0)**2 / 0.15**2) <= 1
    ventricle2 = ((X + 0.15)**2 / 0.08**2 + (Y - 0.0)**2 / 0.15**2) <= 1
    phantom[ventricle1 | ventricle2] = tissue_contrasts['csf']

    if add_structure:
        # Add sulci (grooves) in cortex - simulate folding
        n_sulci = 12
        for i in range(n_sulci):
            angle = 2 * np.pi * i / n_sulci + rng.uniform(-0.1, 0.1)
            sulcus_r = gray_matter_outer - rng.uniform(0.02, 0.08)
            sulcus_width = 0.015

            # Create radial sulcus
            angular_mask = np.abs((Theta - angle + np.pi) % (2*np.pi) - np.pi) < 0.05
            radial_mask = np.abs(R - sulcus_r) < sulcus_width
            sulcus_mask = angular_mask & radial_mask & (R <= brain_radius)

            phantom[sulcus_mask] = tissue_contrasts['csf']

    # Add smooth background outside brain
    outside_brain = R > brain_radius + 0.05
    phantom[outside_brain] = tissue_contrasts['background']

    return phantom


def parametric_phantom(
    size: int = 256,
    n_structures: int = 10,
    contrast_range: Tuple[float, float] = (0.3, 1.0),
    size_range: Tuple[float, float] = (0.05, 0.3),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a parametric phantom with random elliptical structures.

    Useful for creating diverse training data with controlled statistics.

    Parameters
    ----------
    size : int, default=256
        Size of the phantom (size x size)
    n_structures : int, default=10
        Number of random structures to add
    contrast_range : tuple of float, default=(0.3, 1.0)
        Range of intensity values for structures
    size_range : tuple of float, default=(0.05, 0.3)
        Range of structure sizes (relative to image)
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    phantom : np.ndarray
        Parametric phantom, shape (size, size)
    """
    if rng is None:
        rng = np.random.default_rng()

    phantom = np.zeros((size, size))

    # Create coordinate grid
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)

    for _ in range(n_structures):
        # Random ellipse parameters
        cx = rng.uniform(-0.5, 0.5)
        cy = rng.uniform(-0.5, 0.5)
        a = rng.uniform(*size_range)
        b = rng.uniform(*size_range)
        angle = rng.uniform(0, 180)
        intensity = rng.uniform(*contrast_range)

        # Rotate coordinates
        angle_rad = np.deg2rad(angle)
        X_rot = (X - cx) * np.cos(angle_rad) + (Y - cy) * np.sin(angle_rad)
        Y_rot = -(X - cx) * np.sin(angle_rad) + (Y - cy) * np.cos(angle_rad)

        # Check if inside ellipse
        inside = (X_rot / a) ** 2 + (Y_rot / b) ** 2 <= 1

        phantom[inside] = intensity

    return phantom


def add_texture(
    phantom: np.ndarray,
    texture_strength: float = 0.05,
    scale: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add realistic texture to phantom using Perlin-like noise.

    Parameters
    ----------
    phantom : np.ndarray
        Input phantom
    texture_strength : float, default=0.05
        Strength of texture (relative to phantom intensity)
    scale : float, default=0.1
        Spatial scale of texture features
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    textured_phantom : np.ndarray
        Phantom with added texture
    """
    if rng is None:
        rng = np.random.default_rng()

    # Generate smooth noise using Gaussian filtering
    from scipy.ndimage import gaussian_filter

    noise = rng.standard_normal(phantom.shape)
    smooth_noise = gaussian_filter(noise, sigma=scale * phantom.shape[0])

    # Normalize noise
    smooth_noise = smooth_noise / np.std(smooth_noise)

    # Add texture proportional to phantom intensity
    textured_phantom = phantom + texture_strength * phantom * smooth_noise

    return textured_phantom


def generate_phantom_dataset(
    n_samples: int,
    size: int = 256,
    phantom_type: Literal['shepp_logan', 'brain', 'parametric', 'mixed'] = 'mixed',
    add_noise: bool = True,
    noise_level: float = 0.02,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a dataset of phantoms for training.

    Parameters
    ----------
    n_samples : int
        Number of phantoms to generate
    size : int, default=256
        Size of each phantom
    phantom_type : str, default='mixed'
        Type of phantoms: 'shepp_logan', 'brain', 'parametric', or 'mixed'
    add_noise : bool, default=True
        Whether to add noise to phantoms
    noise_level : float, default=0.02
        Standard deviation of Gaussian noise (if add_noise=True)
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    phantoms : np.ndarray
        Array of phantoms, shape (n_samples, size, size)
    """
    if rng is None:
        rng = np.random.default_rng()

    phantoms = []

    for i in range(n_samples):
        if phantom_type == 'shepp_logan':
            phantom = shepp_logan_phantom(size)
        elif phantom_type == 'brain':
            phantom = brain_phantom(size, rng=rng)
        elif phantom_type == 'parametric':
            n_structures = rng.integers(5, 15)
            phantom = parametric_phantom(size, n_structures=n_structures, rng=rng)
        elif phantom_type == 'mixed':
            # Randomly select phantom type
            choice = rng.choice(['shepp_logan', 'brain', 'parametric'])
            if choice == 'shepp_logan':
                phantom = shepp_logan_phantom(size)
            elif choice == 'brain':
                phantom = brain_phantom(size, rng=rng)
            else:
                n_structures = rng.integers(5, 15)
                phantom = parametric_phantom(size, n_structures=n_structures, rng=rng)
        else:
            raise ValueError(f"Unknown phantom type: {phantom_type}")

        # Add texture
        if rng.random() > 0.5:
            phantom = add_texture(phantom, texture_strength=0.05, rng=rng)

        # Add noise
        if add_noise:
            noise = rng.normal(0, noise_level, phantom.shape)
            phantom = phantom + noise

        phantoms.append(phantom)

    phantoms = np.array(phantoms)

    logger.info(f"Generated {n_samples} {phantom_type} phantoms of size {size}x{size}")

    return phantoms


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    print("Testing phantom generators...")

    # Generate Shepp-Logan phantom
    phantom_sl = shepp_logan_phantom(size=128)
    print(f"Shepp-Logan phantom: shape={phantom_sl.shape}, range=[{phantom_sl.min():.2f}, {phantom_sl.max():.2f}]")

    # Generate brain phantom
    phantom_brain = brain_phantom(size=128)
    print(f"Brain phantom: shape={phantom_brain.shape}, range=[{phantom_brain.min():.2f}, {phantom_brain.max():.2f}]")

    # Generate parametric phantom
    phantom_param = parametric_phantom(size=128, n_structures=8)
    print(f"Parametric phantom: shape={phantom_param.shape}, range=[{phantom_param.min():.2f}, {phantom_param.max():.2f}]")

    # Generate dataset
    dataset = generate_phantom_dataset(n_samples=10, size=64, phantom_type='mixed')
    print(f"Generated dataset: shape={dataset.shape}")

    print("\nPhantom generator module test complete!")

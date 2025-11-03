"""
Unit tests for simulation module.
"""

import numpy as np
import pytest
from src.simulation import (
    shepp_logan_phantom,
    brain_phantom,
    parametric_phantom,
    generate_phantom_dataset,
)


class TestPhantomGeneration:
    """Tests for phantom generation functions."""

    def test_shepp_logan_shape(self):
        """Test Shepp-Logan phantom has correct shape."""
        phantom = shepp_logan_phantom(size=128)
        assert phantom.shape == (128, 128), "Phantom should have correct shape"

    def test_shepp_logan_value_range(self):
        """Test Shepp-Logan phantom values are in reasonable range."""
        phantom = shepp_logan_phantom(size=64)
        assert phantom.min() >= 0, "Phantom should have non-negative values"
        assert phantom.max() <= 3, "Phantom values should be reasonable"

    def test_brain_phantom_shape(self):
        """Test brain phantom has correct shape."""
        phantom = brain_phantom(size=128)
        assert phantom.shape == (128, 128), "Phantom should have correct shape"

    def test_brain_phantom_tissues(self):
        """Test brain phantom has expected tissue contrasts."""
        phantom = brain_phantom(size=64)

        # Should have background (0), white matter, gray matter, CSF
        unique_approx = len(np.unique(np.round(phantom, decimals=2)))
        assert unique_approx >= 3, "Should have at least 3 distinct tissue types"

    def test_parametric_phantom_structures(self):
        """Test parametric phantom with specified number of structures."""
        rng = np.random.default_rng(42)
        phantom = parametric_phantom(size=64, n_structures=5, rng=rng)

        assert phantom.shape == (64, 64), "Phantom should have correct shape"
        assert phantom.max() > 0, "Should have non-zero structures"

    def test_phantom_dataset_shape(self):
        """Test phantom dataset generation."""
        rng = np.random.default_rng(42)
        dataset = generate_phantom_dataset(
            n_samples=10,
            size=32,
            phantom_type='parametric',
            add_noise=False,
            rng=rng,
        )

        assert dataset.shape == (10, 32, 32), "Dataset should have correct shape"

    def test_phantom_dataset_noise(self):
        """Test that noise is added when requested."""
        rng = np.random.default_rng(42)

        # Without noise
        dataset_no_noise = generate_phantom_dataset(
            n_samples=5,
            size=32,
            phantom_type='shepp_logan',
            add_noise=False,
            rng=rng,
        )

        # With noise
        rng2 = np.random.default_rng(42)
        dataset_with_noise = generate_phantom_dataset(
            n_samples=5,
            size=32,
            phantom_type='shepp_logan',
            add_noise=True,
            noise_level=0.1,
            rng=rng2,
        )

        # They should be different (noise added)
        assert not np.allclose(dataset_no_noise, dataset_with_noise), \
            "Datasets should differ when noise is added"

    def test_reproducibility_with_seed(self):
        """Test that results are reproducible with same seed."""
        rng1 = np.random.default_rng(123)
        phantom1 = parametric_phantom(size=32, n_structures=3, rng=rng1)

        rng2 = np.random.default_rng(123)
        phantom2 = parametric_phantom(size=32, n_structures=3, rng=rng2)

        np.testing.assert_array_equal(phantom1, phantom2,
                                       err_msg="Same seed should give same phantom")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

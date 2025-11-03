"""
Unit tests for encoding modules.
"""

import numpy as np
import pytest
from src.encoding import FourierEncoder, KLBasisEncoder
from src.encoding import generate_cartesian_trajectory
from src.simulation import shepp_logan_phantom


class TestFourierEncoder:
    """Tests for FourierEncoder class."""

    def test_encode_decode_invertibility(self):
        """Test that encoding and decoding are inverses."""
        image = np.random.randn(32, 32)
        encoder = FourierEncoder(image.shape)

        kspace = encoder.encode(image)
        reconstructed = encoder.decode(kspace)

        np.testing.assert_allclose(
            image, reconstructed, rtol=1e-10,
            err_msg="Fourier encode/decode should be invertible"
        )

    def test_parseval_theorem(self):
        """Test Parseval's theorem: energy conservation."""
        image = np.random.randn(32, 32)
        encoder = FourierEncoder(image.shape)

        kspace = encoder.encode(image)

        image_energy = np.sum(np.abs(image) ** 2)
        kspace_energy = np.sum(np.abs(kspace) ** 2)

        np.testing.assert_allclose(
            image_energy, kspace_energy, rtol=1e-10,
            err_msg="Parseval's theorem should hold"
        )

    def test_encode_shape(self):
        """Test that encoding preserves shape."""
        image = np.random.randn(32, 32)
        encoder = FourierEncoder(image.shape)

        kspace = encoder.encode(image)

        assert kspace.shape == image.shape, "K-space should have same shape as image"

    def test_encode_with_sampling(self):
        """Test encoding with sampling mask."""
        image = np.random.randn(32, 32)
        encoder = FourierEncoder(image.shape)

        # Create sampling mask
        mask = np.random.rand(32, 32) > 0.5

        kspace_sampled = encoder.encode_with_sampling(image, mask)

        # Check that unsampled points are zero
        assert np.all(kspace_sampled[~mask] == 0), "Unsampled points should be zero"


class TestKLBasisEncoder:
    """Tests for KLBasisEncoder class."""

    @pytest.fixture
    def training_images(self):
        """Generate training images with structure."""
        rng = np.random.default_rng(42)
        n_train = 20
        images = []
        for _ in range(n_train):
            x = np.linspace(-1, 1, 32)
            y = np.linspace(-1, 1, 32)
            X, Y = np.meshgrid(x, y)
            img = (
                rng.normal() * np.exp(-(X**2 + Y**2)) +
                rng.normal() * np.sin(2*np.pi*X)
            )
            images.append(img)
        return np.array(images)

    def test_fit_and_encode(self, training_images):
        """Test fitting KL basis and encoding."""
        encoder = KLBasisEncoder((32, 32), n_components=10)
        encoder.fit(training_images)

        assert encoder.is_fitted_, "Encoder should be fitted"
        assert encoder.components_.shape == (10, 32*32), "Components shape incorrect"
        assert encoder.explained_variance_.shape == (10,), "Variance shape incorrect"

    def test_encode_decode_invertibility(self, training_images):
        """Test KL encoding/decoding with all components."""
        encoder = KLBasisEncoder((32, 32), n_components=32*32)
        encoder.fit(training_images)

        test_image = training_images[0]
        coefficients = encoder.encode(test_image)
        reconstructed = encoder.decode(coefficients)

        np.testing.assert_allclose(
            test_image, reconstructed, rtol=1e-10,
            err_msg="KL encode/decode should be invertible with all components"
        )

    def test_variance_explained_ordered(self, training_images):
        """Test that explained variance is in decreasing order."""
        encoder = KLBasisEncoder((32, 32), n_components=50)
        encoder.fit(training_images)

        variances = encoder.explained_variance_
        assert np.all(variances[:-1] >= variances[1:]), \
            "Explained variance should be in decreasing order"

    def test_orthonormality(self, training_images):
        """Test that KL basis functions are orthonormal."""
        encoder = KLBasisEncoder((32, 32), n_components=10)
        encoder.fit(training_images)

        # Compute Gram matrix
        gram = encoder.components_ @ encoder.components_.T

        np.testing.assert_allclose(
            gram, np.eye(10), rtol=1e-10,
            err_msg="KL basis should be orthonormal"
        )

    def test_save_load(self, training_images, tmp_path):
        """Test saving and loading KL encoder."""
        encoder = KLBasisEncoder((32, 32), n_components=10)
        encoder.fit(training_images)

        # Save
        filepath = tmp_path / "kl_encoder.npz"
        encoder.save(str(filepath))

        # Load
        encoder_loaded = KLBasisEncoder((32, 32))
        encoder_loaded.load(str(filepath))

        # Check equality
        np.testing.assert_array_equal(
            encoder.components_, encoder_loaded.components_
        )
        np.testing.assert_array_equal(
            encoder.explained_variance_, encoder_loaded.explained_variance_
        )


class TestTrajectoryGeneration:
    """Tests for trajectory generation functions."""

    def test_cartesian_trajectory_fully_sampled(self):
        """Test fully sampled Cartesian trajectory."""
        k_traj, mask = generate_cartesian_trajectory(
            (32, 32), acceleration=1, sampling_pattern='uniform'
        )

        assert len(k_traj) == 32 * 32, "Fully sampled should have all points"
        assert np.all(mask), "Fully sampled mask should be all True"

    def test_cartesian_trajectory_undersampled(self):
        """Test undersampled Cartesian trajectory."""
        k_traj, mask = generate_cartesian_trajectory(
            (32, 32), acceleration=2, sampling_pattern='uniform'
        )

        expected_points = 32 * 16  # Half the lines
        assert len(k_traj) == expected_points, \
            f"Expected {expected_points} points, got {len(k_traj)}"

    def test_trajectory_values_in_range(self):
        """Test that trajectory values are in valid range."""
        k_traj, _ = generate_cartesian_trajectory((32, 32), acceleration=1)

        # K-space coordinates should be in [-0.5, 0.5]
        assert np.all(k_traj >= -0.5) and np.all(k_traj <= 0.5), \
            "K-space coordinates should be in [-0.5, 0.5]"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

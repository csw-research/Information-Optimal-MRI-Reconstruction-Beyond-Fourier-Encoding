"""
Fourier Baseline Experiment

This script runs the baseline Fourier encoding and reconstruction experiment
to establish performance benchmarks for comparison with optimal encoding methods.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import yaml
import logging
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from src.simulation import shepp_logan_phantom, brain_phantom
from src.encoding import FourierEncoder, generate_cartesian_trajectory
from src.physics import add_noise

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load experiment configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_phantom(config):
    """Generate phantom based on config."""
    phantom_type = config['phantom']['type']
    size = config['phantom']['size']

    if phantom_type == 'shepp_logan':
        phantom = shepp_logan_phantom(size=size)
    elif phantom_type == 'brain':
        phantom = brain_phantom(size=size)
    else:
        raise ValueError(f"Unknown phantom type: {phantom_type}")

    logger.info(f"Generated {phantom_type} phantom of size {size}x{size}")
    return phantom


def compute_metrics(original, reconstruction):
    """Compute reconstruction quality metrics."""
    # Ensure real-valued for metrics
    original = np.abs(original)
    reconstruction = np.abs(reconstruction)

    # PSNR
    psnr_value = psnr(original, reconstruction, data_range=original.max() - original.min())

    # SSIM
    ssim_value = ssim(original, reconstruction, data_range=original.max() - original.min())

    # NMSE
    nmse = np.linalg.norm(original - reconstruction) ** 2 / np.linalg.norm(original) ** 2

    return {
        'psnr': psnr_value,
        'ssim': ssim_value,
        'nmse': nmse,
    }


def run_experiment(config):
    """Run the Fourier baseline experiment."""
    # Set random seed
    rng = np.random.default_rng(config['random_seed'])

    # Generate phantom
    phantom = generate_phantom(config)

    # Create output directory
    output_dir = Path(config['experiment']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create encoder
    encoder = FourierEncoder(phantom.shape)

    # Storage for results
    results = {
        'acceleration_factors': [],
        'noise_levels': [],
        'metrics': [],
    }

    # Run experiments for different acceleration factors and noise levels
    for R in config['encoding']['acceleration_factors']:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing acceleration factor R={R}")
        logger.info(f"{'='*60}")

        # Generate sampling trajectory
        k_traj, mask = generate_cartesian_trajectory(
            phantom.shape,
            acceleration=R,
            sampling_pattern='uniform',
        )

        for noise_level in config['simulation']['noise_levels']:
            logger.info(f"  Noise level: {noise_level:.3f}")

            # Encode
            kspace = encoder.encode(phantom)

            # Apply sampling
            kspace_sampled = kspace * mask

            # Add noise
            kspace_noisy = add_noise(kspace_sampled, noise_level, rng=rng)

            # Reconstruct
            reconstruction = encoder.decode(kspace_noisy)

            # Compute metrics
            metrics = compute_metrics(phantom, reconstruction)

            logger.info(f"    PSNR: {metrics['psnr']:.2f} dB")
            logger.info(f"    SSIM: {metrics['ssim']:.4f}")
            logger.info(f"    NMSE: {metrics['nmse']:.6f}")

            # Store results
            results['acceleration_factors'].append(R)
            results['noise_levels'].append(noise_level)
            results['metrics'].append(metrics)

    # Save results
    results_file = output_dir / 'results.npz'
    np.savez(
        results_file,
        acceleration_factors=np.array(results['acceleration_factors']),
        noise_levels=np.array(results['noise_levels']),
        psnr=np.array([m['psnr'] for m in results['metrics']]),
        ssim=np.array([m['ssim'] for m in results['metrics']]),
        nmse=np.array([m['nmse'] for m in results['metrics']]),
    )
    logger.info(f"\nResults saved to {results_file}")

    # Also save phantom
    phantom_file = output_dir / 'phantom.npy'
    np.save(phantom_file, phantom)
    logger.info(f"Phantom saved to {phantom_file}")

    return results


if __name__ == "__main__":
    # Load config
    config_path = Path(__file__).parent / "config.yaml"
    config = load_config(config_path)

    logger.info("="*70)
    logger.info("FOURIER BASELINE EXPERIMENT")
    logger.info("="*70)
    logger.info(f"Experiment: {config['experiment']['name']}")
    logger.info(f"Description: {config['experiment']['description']}")
    logger.info("="*70)

    # Run experiment
    results = run_experiment(config)

    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("="*70)

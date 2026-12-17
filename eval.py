import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# model.py imports conv4d from the src directory.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from model import Autoencoder, UNet, NoiseScheduler

def matrix_sqrt(A):
    """Matrix square root of a symmetric PSD matrix."""
    eigenvalues, eigenvectors = np.linalg.eigh(A)

    eigenvalues = np.clip(eigenvalues, 0, None)

    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T


def calculate_fid(X_r, X_g):
    """Calculate Frechet distance between two (samples, features) arrays."""

    X_r = np.asarray(X_r, dtype=np.float64)
    X_g = np.asarray(X_g, dtype=np.float64)
    if X_r.ndim != 2 or X_g.ndim != 2:
        raise ValueError("Expected two-dimensional feature arrays")
    if X_r.shape[1] != X_g.shape[1] or X_r.shape[1] == 0:
        raise ValueError("Feature arrays must have the same nonzero feature dimension")
    if X_r.shape[0] < 2 or X_g.shape[0] < 2:
        raise ValueError("At least two scenes are required in each feature array")
    if not np.isfinite(X_r).all() or not np.isfinite(X_g).all():
        raise ValueError("Feature arrays must contain only finite values")

    mu_r = np.mean(X_r, axis=0)
    mu_g = np.mean(X_g, axis=0)

    cov_r = np.atleast_2d(np.cov(X_r, rowvar=False))
    cov_g = np.atleast_2d(np.cov(X_g, rowvar=False))

    mean_term = np.sum((mu_r - mu_g) ** 2)

    sqrt_r = matrix_sqrt(cov_r)

    A = sqrt_r @ cov_g @ sqrt_r
    A = (A + A.T) / 2  

    cov_term = np.trace(
        cov_r + cov_g - 2 * matrix_sqrt(A)
    )

    return max(0.0, mean_term + cov_term)


@torch.no_grad()
def extract_features(model: Autoencoder, scenes: np.ndarray, batch_size: int = 4):
    """Pool encoder means over time and space into one feature vector per scene."""
    if scenes.ndim != 5 or len(scenes) == 0:
        raise ValueError("Expected nonempty scenes shaped (N, T, D, H, W)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    model_parameter = next(model.parameters())
    model.eval()
    features = []
    for start in range(0, len(scenes), batch_size):
        batch = torch.as_tensor(
            scenes[start:start + batch_size],
            device=model_parameter.device,
            dtype=model_parameter.dtype,
        )
        mu, _ = model.encoder(batch)
        pooled = mu.mean(dim=tuple(range(2, mu.ndim)))
        features.append(pooled.double().cpu().numpy())
    return np.concatenate(features, axis=0)


@torch.no_grad()
def vae_inference(model: Autoencoder,
                  test_data: np.ndarray,
                  batch_size: int = 4):
    """Reconstruct scenes in batches and concatenate the results on CPU."""
    if test_data.ndim != 5 or len(test_data) == 0:
        raise ValueError("Expected nonempty scenes shaped (N, T, D, H, W)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    model_parameter = next(model.parameters())
    model.eval()
    reconstructions = []
    for start in range(0, len(test_data), batch_size):
        test_tensor = torch.as_tensor(
            test_data[start:start + batch_size],
            device=model_parameter.device,
            dtype=model_parameter.dtype,
        )
        _, rec, _, _ = model(test_tensor)
        rec = torch.sigmoid(rec).squeeze(1)
        reconstructions.append(rec.detach().cpu().numpy())

    return np.concatenate(reconstructions, axis=0)


@torch.no_grad()
def standard_normal_inference(autoencoder: Autoencoder,
                              num_samples: int = 250,
                              latent_shape: tuple[int, int, int, int, int] = (64, 4, 4, 4, 4),
                              batch_size: int = 4):
    """Decode standard normal latents into scenes shaped (N, T, D, H, W)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")

    model_parameter = next(autoencoder.parameters())
    autoencoder.eval()
    samples = []

    for start in range(0, num_samples, batch_size):
        current_batch_size = min(batch_size, num_samples - start)
        z = torch.randn(
            (current_batch_size, *latent_shape),
            device=model_parameter.device,
            dtype=model_parameter.dtype,
        )
        decoded = torch.sigmoid(autoencoder.decoder(z)).squeeze(1)
        samples.append(decoded.cpu().numpy())

    return np.concatenate(samples, axis=0)


@torch.no_grad()
def ldm_inference(model: UNet,
                  autoencoder: Autoencoder,
                  num_samples: int = 250,
                  latent_shape: tuple[int, int, int, int, int] = (64, 4, 4, 4, 4),
                  timesteps: int = 1000,
                  batch_size: int = 4):
    """Return decoded final scenes and first-batch steps as CPU NumPy arrays.

    Final scenes have shape (N, T, D, H, W). Intermediate scenes have
    shape (steps, first_batch_size, T, D, H, W), in reverse sampling order.
    The number of steps must match the schedule used by ldm_trainer.py.
    The model receives one normalized diffusion timestep per sample.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_samples < 1 or timesteps < 1:
        raise ValueError("num_samples and timesteps must be positive")

    model_parameter = next(model.parameters())
    noise_scheduler = NoiseScheduler().to(device=model_parameter.device,
                                          dtype=model_parameter.dtype)
    if timesteps != noise_scheduler.timesteps:
        raise ValueError(
            f"timesteps must match the training schedule ({noise_scheduler.timesteps})"
        )
    model.eval()
    autoencoder.eval()
    reconstructions = []
    vis_samples = []

    for i in range(0, num_samples, batch_size):

        current_batch_size = min(batch_size, num_samples - i)
        z = torch.randn((current_batch_size, *latent_shape),
                         device=model_parameter.device,
                         dtype=model_parameter.dtype)

        for ts in reversed(range(timesteps)):

            t = torch.full((current_batch_size,), ts, device=z.device, dtype=torch.long)
            t_input = t.to(z.dtype) / noise_scheduler.timesteps

            noise_pred = model(z, t_input)
            z = noise_scheduler.p_sample(z, t, noise_pred)

            if i == 0:
                if ts % 200 == 0:
                    decoded = torch.sigmoid(autoencoder.decoder(z)).squeeze(1)
                    vis_samples.append(decoded.cpu().numpy())

        decoded = torch.sigmoid(autoencoder.decoder(z)).squeeze(1)
        reconstructions.append(decoded.cpu().numpy())

    return np.concatenate(reconstructions, axis=0), np.stack(vis_samples, axis=0)

def visualize(scenes: np.ndarray, name: str):

    output_dir = Path(__file__).with_name("plots") / name
    output_dir.mkdir(parents=True, exist_ok=True)

    scenes = scenes[:10]

    for scene_index, sequence in enumerate(scenes, start=1):
        for frame_index, frame in enumerate(sequence, start=1):
            grid = frame.transpose(2, 1, 0) >= 0.75

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")

            ax.voxels(
                grid,
                facecolors="steelblue",
                edgecolor="black",
                linewidth=0.3,
            )

            ax.set_title(
                f"Sequence {scene_index}/{len(scenes)} — "
                f"Frame {frame_index}/{len(sequence)}"
            )
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            nx, ny, nz = grid.shape
            ax.set_xlim(0, nx)
            ax.set_ylim(0, ny)
            ax.set_zlim(0, nz)
            ax.set_autoscale_on(False)
            ax.set_box_aspect((nx, ny, nz))
            ax.view_init(elev=30, azim=-60)
            ax.set_proj_type("ortho")

            fig.savefig(
                output_dir / f"sequence_{scene_index:05d}_frame_{frame_index:03d}.png",
            )
            plt.close(fig)


def visualize_vis_samples(vis_samples: np.ndarray):
    """Save denoising steps together for each sample from the first batch."""
    if vis_samples.ndim != 6 or any(size == 0 for size in vis_samples.shape):
        raise ValueError("Expected nonempty samples shaped (steps, N, T, D, H, W)")

    samples = vis_samples.swapaxes(0, 1)
    output_dir = Path(__file__).with_name("plots") / "denoising"

    for sample_index, steps in enumerate(samples[:10], start=1):
        sample_dir = output_dir / f"sample_{sample_index:05d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        for step_index, sequence in enumerate(steps, start=1):
            for frame_index, frame in enumerate(sequence, start=1):
                grid = frame.transpose(2, 1, 0) >= 0.75

                fig = plt.figure(figsize=(8, 8))
                ax = fig.add_subplot(111, projection="3d")
                ax.voxels(
                    grid,
                    facecolors="steelblue",
                    edgecolor="black",
                    linewidth=0.3,
                )
                ax.set_title(
                    f"Sample {sample_index}/{len(samples[:10])} — "
                    f"Denoising step {step_index}/{len(steps)} — "
                    f"Frame {frame_index}/{len(sequence)}"
                )
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_zlabel("Z")
                nx, ny, nz = grid.shape
                ax.set_xlim(0, nx)
                ax.set_ylim(0, ny)
                ax.set_zlim(0, nz)
                ax.set_autoscale_on(False)
                ax.set_box_aspect((nx, ny, nz))
                ax.view_init(elev=30, azim=-60)
                ax.set_proj_type("ortho")

                fig.savefig(
                    sample_dir / f"step_{step_index:05d}_frame_{frame_index:03d}.png",
                )
                plt.close(fig)


def main():

    parser = argparse.ArgumentParser(description="Train the latent diffusion UNet.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_path", "--data-path", type=Path,
                        default=Path(__file__).resolve().parent / "data_generation" / "scenes.npy",
                        help="Path to the scenes.npy dataset")
    parser.add_argument("--autoencoder_checkpoint", "--autoencoder-checkpoint", type=Path, 
                        default=Path(__file__).resolve().parent / "src" / "runs" / "vae" / "saved_checkpoint" / "best.pt",
                        help="Path to a trained autoencoder checkpoint (best.pt)")
    parser.add_argument("--unet_checkpoint", "--unet-checkpoint", type=Path,
                            default=Path(__file__).resolve().parent / "src" / "runs" / "unet" / "l4x8_runpod" / "best.pt",
                            help="Path to a trained unet checkpoint (best.pt)")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=4,
                        help="Batch size for reconstruction and feature extraction")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data_path)
    test_data = data[9750:]

    autoencoder = Autoencoder(dropout=0.1)
    checkpoint = torch.load(args.autoencoder_checkpoint, map_location="cpu", weights_only=True)
    
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    autoencoder.to(device)

    autoencoder.requires_grad_(False)
    autoencoder.eval()

    unet_ldm = UNet(dropout=0.1)
    checkpoint = torch.load(args.unet_checkpoint, map_location="cpu", weights_only=True)

    unet_ldm.load_state_dict(checkpoint["model_state_dict"])
    unet_ldm.to(device)

    unet_ldm.requires_grad_(False)
    unet_ldm.eval()

    visualize(test_data, name="real_data")

    rec = vae_inference(autoencoder, test_data, batch_size=args.batch_size)
    real_features = extract_features(autoencoder, test_data, batch_size=args.batch_size)
    reconstructed_features = extract_features(autoencoder, rec, batch_size=args.batch_size)
    fid = calculate_fid(real_features, reconstructed_features)


    print(f"Autoencoder feature Frechet distance: {fid}")
    visualize(rec, name="autoencoder")

    rec = standard_normal_inference(autoencoder, batch_size=args.batch_size)
    baseline_features = extract_features(autoencoder, rec, batch_size=args.batch_size)
    fid = calculate_fid(real_features, baseline_features)

    print(f"Standard normal baseline feature Frechet distance: {fid}")
    visualize(rec, name="standard_normal_baseline")

    rec, vis_samples = ldm_inference(unet_ldm, autoencoder, batch_size=args.batch_size)
    generated_features = extract_features(autoencoder, rec, batch_size=args.batch_size)
    fid = calculate_fid(real_features, generated_features)


    print(f"UNet Ldm feature Frechet distance: {fid}")
    visualize(rec, name="unet_ldm")
    visualize_vis_samples(vis_samples)

if __name__ == "__main__":
    main()

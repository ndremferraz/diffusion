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
from model import Autoencoder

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


def visualize(scenes: np.ndarray):

    output_dir = Path(__file__).with_name("plots")
    output_dir.mkdir(exist_ok=True)

    scenes = scenes[:10]

    for scene_index, sequence in enumerate(scenes, start=1):
        for frame_index, frame in enumerate(sequence, start=1):
            grid = frame.transpose(2, 1, 0) >= 0.5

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
            ax.set_box_aspect(grid.shape)

            fig.savefig(
                output_dir / f"sequence_{scene_index:05d}_frame_{frame_index:03d}.png",
                bbox_inches="tight",
            )
            plt.close(fig)


def main():

    parser = argparse.ArgumentParser(description="Train the latent diffusion UNet.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_path", "--data-path", type=Path,
                        default=Path(__file__).resolve().parent / "data_generation" / "scenes.npy",
                        help="Path to the scenes.npy dataset")
    parser.add_argument("--autoencoder_checkpoint", "--autoencoder-checkpoint", type=Path, 
                        default=Path(__file__).resolve().parent / "src" / "runs" / "vae" / "20261215_184435_259456" / "best.pt",
                        help="Path to a trained autoencoder checkpoint (best.pt)")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=4,
                        help="Batch size for reconstruction and feature extraction")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data_path)
    test_data = data[9750:]

    autoencoder = Autoencoder(dropout=0.1)
    checkpoint = torch.load(args.autoencoder_checkpoint, map_location="cpu", weights_only=True)
    
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    autoencoder.to(device)

    autoencoder.requires_grad_(False)
    autoencoder.eval()

    rec = vae_inference(autoencoder, test_data, batch_size=args.batch_size)
    real_features = extract_features(autoencoder, test_data, batch_size=args.batch_size)
    reconstructed_features = extract_features(autoencoder, rec, batch_size=args.batch_size)
    fid = calculate_fid(real_features, reconstructed_features)

    print(f"Autoencoder feature Frechet distance: {fid}")
    visualize(rec)

if __name__ == "__main__":
    main()

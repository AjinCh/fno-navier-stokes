import h5py
import torch
import numpy as np


class GaussianNormalizer:
    """Global Gaussian normalizer. Computes scalar mean/std from training data
    and applies z-score normalization. Preserves spatial structure unlike
    pointwise normalization, which destroys input-output correlation."""

    def __init__(self, x, eps=1e-5):
        self.mean = x.mean()
        self.std = x.std().clamp(min=eps)

    def encode(self, x):
        return (x - self.mean) / self.std

    def decode(self, x):
        return x * self.std + self.mean

    def to(self, device):
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self


def augment_periodic(x, y):
    """Random augmentation for periodic-domain data (Navier-Stokes on [0, 2pi]^2).

    Applies random flips and 90-degree rotations which are symmetry-preserving
    for periodic domains. This is a free way to effectively multiply data.
    Following the approach used in FourCastNet and other spectral PDE solvers.

    Handles both x: [B, H, W] and x: [B, H, W, T] (multi-timestep).
    y is always [B, H, W].
    """
    # Spatial dims: dim 1 = H, dim 2 = W (regardless of trailing T dim)
    # Random horizontal flip (along W)
    if torch.rand(1).item() > 0.5:
        x = torch.flip(x, dims=[2])
        y = torch.flip(y, dims=[2])

    # Random vertical flip (along H)
    if torch.rand(1).item() > 0.5:
        x = torch.flip(x, dims=[1])
        y = torch.flip(y, dims=[1])

    # Random 90-degree rotation (0, 90, 180, or 270 degrees) on H,W
    k = torch.randint(0, 4, (1,)).item()
    if k > 0:
        x = torch.rot90(x, k, dims=[1, 2])
        y = torch.rot90(y, k, dims=[1, 2])

    return x, y


def load_navier_stokes(in_path, out_path, n_samples=None):

    with h5py.File(in_path, 'r') as f:
        keys = sorted([k for k in f.keys() if isinstance(f[k], h5py.Group)])
        if n_samples is not None:
            keys = keys[:n_samples]
        print(f"Loading {len(keys)} input samples from {in_path}")
        x = torch.tensor(
            np.array([f[k]['input'][()] for k in keys], dtype=np.float32)
        )

    with h5py.File(out_path, 'r') as f:
        keys = sorted([k for k in f.keys() if isinstance(f[k], h5py.Group)])
        if n_samples is not None:
            keys = keys[:n_samples]
        print(f"Loading {len(keys)} output samples from {out_path}")
        y = torch.tensor(
            np.array([f[k]['output'][()] for k in keys], dtype=np.float32)
        )

    return x, y
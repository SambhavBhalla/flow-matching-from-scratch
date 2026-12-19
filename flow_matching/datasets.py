"""Synthetic datasets for low-dimensional generative modelling."""

import math

import torch
from torch import Tensor
from torch.utils.data import Dataset


class RingGaussianDataset(Dataset[tuple[Tensor, Tensor]]):
    """Finite samples from an equally weighted 2D Gaussian mixture on a ring."""

    def __init__(
        self,
        num_samples: int,
        num_modes: int = 8,
        radius: float = 2.0,
        std: float = 0.1,
        seed: int | None = None,
    ) -> None:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        if num_modes < 1:
            raise ValueError("num_modes must be positive")
        if radius <= 0:
            raise ValueError("radius must be positive")
        if std < 0:
            raise ValueError("std must be non-negative")

        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        angles = torch.arange(num_modes, dtype=torch.float32) * (
            2.0 * math.pi / num_modes
        )
        centers = radius * torch.stack((torch.cos(angles), torch.sin(angles)), dim=1)

        self.mode_indices = torch.randint(
            num_modes, (num_samples,), generator=generator
        )
        noise = torch.randn((num_samples, 2), generator=generator)
        self.points = centers[self.mode_indices] + std * noise

    def __len__(self) -> int:
        return self.points.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.points[index], self.mode_indices[index]

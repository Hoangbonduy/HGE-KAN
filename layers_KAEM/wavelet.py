"""Orthonormal periodized DWT ordered [a_J, d_J, ..., d_1]."""

import math

import numpy as np
import torch
from torch import nn


def analysis_matrix(horizon: int, levels: int, wavelet: str):
    if levels < 0 or horizon < 1 or horizon % (2**levels):
        raise ValueError("horizon must be positive and divisible by 2**levels")
    if wavelet == "haar":
        low = np.array([1, 1]) / math.sqrt(2)
    elif wavelet == "db2":
        root = math.sqrt(3)
        low = np.array([1 - root, 3 - root, 3 + root, 1 + root]) / (4 * math.sqrt(2))
    else:
        raise ValueError(f"Unsupported orthonormal wavelet: {wavelet}")
    high = low[::-1] * (-1) ** (np.arange(low.size) + 1)
    approximation = np.eye(horizon)
    details = []
    for _ in range(levels):
        length = len(approximation)
        positions = (2 * np.arange(length // 2)[:, None] + low.size // 2 - np.arange(low.size)) % length
        taps = approximation[positions]
        details.append(np.einsum("ijk,j->ik", taps, high))
        approximation = np.einsum("ijk,j->ik", taps, low)
    return np.concatenate([approximation, *reversed(details)])


class OrthonormalDWT(nn.Module):
    def __init__(self, horizon: int, levels: int = 4, wavelet: str = "db2"):
        super().__init__()
        self.register_buffer("matrix", torch.from_numpy(analysis_matrix(horizon, levels, wavelet)))
        self.band_sizes = (horizon >> levels,) + tuple(horizon >> level for level in range(levels, 0, -1))

    def forward(self, series):
        return series @ self.matrix.to(series).T

    def inverse(self, coefficients):
        return coefficients @ self.matrix.to(coefficients)

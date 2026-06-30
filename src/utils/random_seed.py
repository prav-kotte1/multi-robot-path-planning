"""
random_seed.py

Utilities for reproducible experiments.

This module initializes random number generators across
Python, NumPy, and optionally PyTorch.

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

from .constants import RANDOM_SEED


def set_seed(seed: int = RANDOM_SEED, deterministic: bool = True) -> int:
    """
    Set random seed for reproducibility.

    Parameters
    ----------
    seed : int
        Seed value.
    deterministic : bool
        If True, enables deterministic execution for PyTorch
        (when available).

    Returns
    -------
    int
        The seed that was used.
    """

    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    # PyTorch (optional)
    try:
        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    except ImportError:
        # PyTorch not installed
        pass

    return seed


def create_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Create an independent NumPy random number generator.

    Parameters
    ----------
    seed : int | None
        If None, RANDOM_SEED is used.

    Returns
    -------
    numpy.random.Generator
    """
    if seed is None:
        seed = RANDOM_SEED

    return np.random.default_rng(seed)


def random_float(
    low: float = 0.0,
    high: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """
    Generate a random floating-point number.
    """
    if rng is None:
        rng = create_rng()

    return float(rng.uniform(low, high))


def random_int(
    low: int,
    high: int,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    Generate a random integer in [low, high].
    """
    if rng is None:
        rng = create_rng()

    return int(rng.integers(low, high + 1))


def random_choice(sequence, rng: Optional[np.random.Generator] = None):
    """
    Randomly choose one element from a sequence.
    """
    if len(sequence) == 0:
        raise ValueError("Sequence cannot be empty.")

    if rng is None:
        rng = create_rng()

    index = rng.integers(0, len(sequence))

    return sequence[index]


def random_position(
    rows: int,
    cols: int,
    rng: Optional[np.random.Generator] = None,
) -> tuple[int, int]:
    """
    Generate a random grid position.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("Grid dimensions must be positive.")

    if rng is None:
        rng = create_rng()

    row = int(rng.integers(0, rows))
    col = int(rng.integers(0, cols))

    return row, col


def shuffle(sequence, rng: Optional[np.random.Generator] = None):
    """
    Return a shuffled copy of a sequence.
    """
    if rng is None:
        rng = create_rng()

    sequence = list(sequence)
    rng.shuffle(sequence)

    return sequence


def random_probability(rng: Optional[np.random.Generator] = None) -> float:
    """
    Generate a probability in [0, 1).
    """
    return random_float(0.0, 1.0, rng)


# Automatically initialize the global random state
set_seed()
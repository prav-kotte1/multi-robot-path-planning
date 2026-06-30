"""
math_utils.py

General mathematical utilities for the APPA project.

These functions are independent of geometry and are reused by
the reward mechanism, UCBG, KDE, ORCA, and simulator.

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Iterable

from .constants import EPSILON


# ==========================================================
# Basic Math
# ==========================================================


def clamp(value: float, minimum: float, maximum: float) -> float:
    """
    Restrict a value to the interval [minimum, maximum].
    """
    return max(minimum, min(value, maximum))


def lerp(a: float, b: float, t: float) -> float:
    """
    Linear interpolation.

    t = 0 -> a
    t = 1 -> b
    """
    return a + (b - a) * t


def normalize(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """
    Normalize value into [0,1].

    Raises:
        ValueError
    """
    if abs(maximum - minimum) < EPSILON:
        raise ValueError("Cannot normalize with zero range.")

    return (value - minimum) / (maximum - minimum)


def remap(
    value: float,
    old_min: float,
    old_max: float,
    new_min: float,
    new_max: float,
) -> float:
    """
    Remap value from one interval to another.
    """
    x = normalize(value, old_min, old_max)
    return lerp(new_min, new_max, x)


# ==========================================================
# Statistics
# ==========================================================


def average(values: Iterable[float]) -> float:
    """
    Arithmetic mean.
    """
    values = list(values)

    if not values:
        raise ValueError("Input cannot be empty.")

    return mean(values)


def variance(values: Iterable[float]) -> float:
    """
    Population variance.
    """
    values = list(values)

    if len(values) < 2:
        return 0.0

    m = average(values)

    return sum((x - m) ** 2 for x in values) / len(values)


def standard_deviation(values: Iterable[float]) -> float:
    """
    Population standard deviation.
    """
    return math.sqrt(variance(values))


# ==========================================================
# Probability
# ==========================================================


def softmax(values: Iterable[float]) -> list[float]:
    """
    Numerically stable softmax.
    """
    values = list(values)

    if not values:
        return []

    m = max(values)

    exps = [math.exp(v - m) for v in values]

    total = sum(exps)

    return [e / total for e in exps]


def entropy(probabilities: Iterable[float]) -> float:
    """
    Shannon entropy (base e).

    Zero probabilities are ignored.
    """
    h = 0.0

    for p in probabilities:
        if p > EPSILON:
            h -= p * math.log(p)

    return h


# ==========================================================
# Gaussian
# ==========================================================


def gaussian(
    x: float,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> float:
    """
    Gaussian probability density function.
    """

    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    coefficient = 1.0 / (sigma * math.sqrt(2.0 * math.pi))

    exponent = math.exp(
        -((x - mu) ** 2) / (2.0 * sigma ** 2)
    )

    return coefficient * exponent


# ==========================================================
# Kernel Functions
# ==========================================================


def gaussian_kernel(
    x: float,
) -> float:
    """
    Standard Gaussian kernel.

    Used by KDE.
    """
    return gaussian(x)


# ==========================================================
# Bandwidth Estimation
# ==========================================================


def silverman_bandwidth(
    samples: Iterable[float],
) -> float:
    """
    Silverman's Rule of Thumb.

    Used for KDE bandwidth selection.
    """
    samples = list(samples)

    n = len(samples)

    if n < 2:
        return 1.0

    sigma = standard_deviation(samples)

    if sigma < EPSILON:
        return 1.0

    return 1.06 * sigma * (n ** (-0.2))


# ==========================================================
# Running Average
# ==========================================================


def incremental_average(
    current_average: float,
    new_value: float,
    count: int,
) -> float:
    """
    Update average without storing history.

    count = number of samples AFTER inserting new_value.
    """

    if count <= 0:
        raise ValueError("Count must be positive.")

    return current_average + (
        new_value - current_average
    ) / count


# ==========================================================
# Numerical Integration
# ==========================================================


def trapezoidal_integral(
    x: list[float],
    y: list[float],
) -> float:
    """
    Numerical integration using the trapezoidal rule.
    """

    if len(x) != len(y):
        raise ValueError("Length mismatch.")

    if len(x) < 2:
        return 0.0

    area = 0.0

    for i in range(len(x) - 1):
        width = x[i + 1] - x[i]
        height = (y[i] + y[i + 1]) / 2.0

        area += width * height

    return area


# ==========================================================
# Sigmoid
# ==========================================================


def sigmoid(x: float) -> float:
    """
    Logistic sigmoid.
    """
    return 1.0 / (1.0 + math.exp(-x))


# ==========================================================
# Reward Scaling
# ==========================================================


def min_max_scale(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """
    Scale to [0,1].
    """

    if abs(maximum - minimum) < EPSILON:
        return 0.0

    return (value - minimum) / (maximum - minimum)


# ==========================================================
# Floating Point Comparison
# ==========================================================


def is_close(
    a: float,
    b: float,
    tolerance: float = EPSILON,
) -> bool:
    """
    Floating-point equality.
    """
    return abs(a - b) <= tolerance
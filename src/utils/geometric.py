"""
geometry.py

Geometry utilities for the APPA project.

This module contains reusable 2D geometric operations used by:
    - D* Lite
    - ORCA
    - Collision Detection
    - Reward Computation
    - Simulation

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

from math import atan2, hypot
from typing import Iterable

from .constants import EPSILON


# ---------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------


def euclidean_distance(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """
    Euclidean distance between two points.
    """
    return hypot(p2[0] - p1[0], p2[1] - p1[1])


def manhattan_distance(
    p1: tuple[int, int],
    p2: tuple[int, int],
) -> int:
    """
    Manhattan distance.

    Used as a heuristic for 4-connected grids.
    """
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def chebyshev_distance(
    p1: tuple[int, int],
    p2: tuple[int, int],
) -> int:
    """
    Chebyshev distance.

    Suitable for 8-connected grids.
    """
    return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))


# ---------------------------------------------------------------------
# Vector Operations
# ---------------------------------------------------------------------


def vector(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> tuple[float, float]:
    """
    Vector from p1 -> p2.
    """
    return p2[0] - p1[0], p2[1] - p1[1]


def magnitude(
    v: tuple[float, float],
) -> float:
    """
    Length of vector.
    """
    return hypot(v[0], v[1])


def normalize(
    v: tuple[float, float],
) -> tuple[float, float]:
    """
    Return unit vector.

    Zero vector returns (0,0).
    """
    mag = magnitude(v)

    if mag < EPSILON:
        return 0.0, 0.0

    return v[0] / mag, v[1] / mag


def dot(
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """
    Dot product.
    """
    return a[0] * b[0] + a[1] * b[1]


def cross(
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """
    2D cross product.
    """
    return a[0] * b[1] - a[1] * b[0]


def add(
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    return a[0] + b[0], a[1] + b[1]


def subtract(
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    return a[0] - b[0], a[1] - b[1]


def scale(
    v: tuple[float, float],
    scalar: float,
) -> tuple[float, float]:
    return scalar * v[0], scalar * v[1]


# ---------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------


def angle_of(
    v: tuple[float, float],
) -> float:
    """
    Returns angle in radians.
    """
    return atan2(v[1], v[0])


def angle_between(
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """
    Returns angle between vectors in radians.
    """

    na = normalize(a)
    nb = normalize(b)

    value = dot(na, nb)

    value = max(-1.0, min(1.0, value))

    from math import acos

    return acos(value)


# ---------------------------------------------------------------------
# Grid Utilities
# ---------------------------------------------------------------------


def is_adjacent(
    a: tuple[int, int],
    b: tuple[int, int],
) -> bool:
    """
    True if cells are 8-neighbour adjacent.
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])

    return dx <= 1 and dy <= 1 and (dx + dy) > 0


def is_diagonal(
    a: tuple[int, int],
    b: tuple[int, int],
) -> bool:
    return abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1


# ---------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------


def circles_overlap(
    center1: tuple[float, float],
    radius1: float,
    center2: tuple[float, float],
    radius2: float,
) -> bool:
    """
    Collision between two circular robots.
    """
    return euclidean_distance(center1, center2) <= radius1 + radius2


def point_inside_circle(
    point: tuple[float, float],
    center: tuple[float, float],
    radius: float,
) -> bool:
    return euclidean_distance(point, center) <= radius


# ---------------------------------------------------------------------
# Line Segment Geometry
# ---------------------------------------------------------------------


def orientation(
    p: tuple[float, float],
    q: tuple[float, float],
    r: tuple[float, float],
) -> int:
    """
    Returns

    0 -> Collinear
    1 -> Clockwise
    2 -> Counter-clockwise
    """

    value = (q[1] - p[1]) * (r[0] - q[0]) - \
            (q[0] - p[0]) * (r[1] - q[1])

    if abs(value) < EPSILON:
        return 0

    return 1 if value > 0 else 2


def line_segments_intersect(
    p1: tuple[float, float],
    q1: tuple[float, float],
    p2: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """
    General line segment intersection.
    """

    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)

    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    return o1 != o2 and o3 != o4


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------


def centroid(
    points: Iterable[tuple[float, float]],
) -> tuple[float, float]:
    """
    Centroid of points.
    """

    points = list(points)

    if not points:
        raise ValueError("Point list cannot be empty.")

    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)

    n = len(points)

    return sx / n, sy / n


def midpoint(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> tuple[float, float]:
    return (
        (p1[0] + p2[0]) / 2.0,
        (p1[1] + p2[1]) / 2.0,
    )


# ---------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------


def clamp(
    value: float,
    lower: float,
    upper: float,
) -> float:
    """
    Clamp value into [lower, upper].
    """
    return max(lower, min(value, upper))


def almost_equal(
    a: float,
    b: float,
    tolerance: float = EPSILON,
) -> bool:
    """
    Floating point comparison.
    """
    return abs(a - b) <= tolerance

@dataclass(frozen=True)
class Point:
    x: float
    y: float

@dataclass(frozen=True)
class Velocity:
    vx: float
    vy: float
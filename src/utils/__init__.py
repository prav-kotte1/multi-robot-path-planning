"""
Utilities package for the APPA project.

This package provides common functionality shared across the
entire project, including:

- Geometry operations
- Mathematical utilities
- Configuration loading
- Random seed management
- Global constants
"""

# ==========================================================
# Constants
# ==========================================================

from .constants import *

# ==========================================================
# Geometry
# ==========================================================

from .geometry import (
    euclidean_distance,
    manhattan_distance,
    chebyshev_distance,
    vector,
    magnitude,
    normalize,
    dot,
    cross,
    add,
    subtract,
    scale,
    angle_of,
    angle_between,
    is_adjacent,
    is_diagonal,
    circles_overlap,
    point_inside_circle,
    orientation,
    line_segments_intersect,
    centroid,
    midpoint,
    clamp,
    almost_equal,
)

# ==========================================================
# Math Utilities
# ==========================================================

from .math_utils import (
    lerp,
    average,
    variance,
    standard_deviation,
    softmax,
    entropy,
    gaussian,
    gaussian_kernel,
    silverman_bandwidth,
    incremental_average,
    trapezoidal_integral,
    sigmoid,
    min_max_scale,
    is_close,
)

# ==========================================================
# Configuration
# ==========================================================

from .config import Config

# ==========================================================
# Random Seed
# ==========================================================

from .random_seed import (
    set_seed,
    create_rng,
    random_float,
    random_int,
    random_choice,
    random_position,
    shuffle,
    random_probability,
)

__version__ = "0.1.0"
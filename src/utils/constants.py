"""
constants.py

Global constants used throughout the APPA project.

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

import math

# ==========================================================
# Environment
# ==========================================================

GRID_FREE: int = 0
GRID_OBSTACLE: int = 1

DEFAULT_GRID_ROWS: int = 50
DEFAULT_GRID_COLS: int = 50

CELL_SIZE: float = 1.0


# ==========================================================
# Robot
# ==========================================================

DEFAULT_ROBOT_RADIUS: float = 0.35

DEFAULT_MAX_SPEED: float = 1.0
DEFAULT_PREF_SPEED: float = 0.8

DEFAULT_SENSOR_RANGE: float = 8.0

TIME_STEP: float = 0.1


# ==========================================================
# Motion Model (8-connected)
# ==========================================================

SQRT2: float = math.sqrt(2.0)

MOVE_COST_STRAIGHT: float = 1.0
MOVE_COST_DIAGONAL: float = SQRT2


# (dx, dy)
ACTION_SPACE = (
    (-1, 0),    # UP
    (1, 0),     # DOWN
    (0, -1),    # LEFT
    (0, 1),     # RIGHT
    (-1, -1),   # UP_LEFT
    (-1, 1),    # UP_RIGHT
    (1, -1),    # DOWN_LEFT
    (1, 1),     # DOWN_RIGHT
)

ACTION_NAMES = (
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "UP_LEFT",
    "UP_RIGHT",
    "DOWN_LEFT",
    "DOWN_RIGHT",
)

NUM_ACTIONS: int = len(ACTION_SPACE)


# ==========================================================
# D* Lite
# ==========================================================

INF: float = float("inf")

EPSILON: float = 1e-9


# ==========================================================
# ORCA
# ==========================================================

DEFAULT_TIME_HORIZON: float = 5.0

DEFAULT_TIME_HORIZON_OBSTACLE: float = 5.0

DEFAULT_MAX_NEIGHBORS: int = 10


# ==========================================================
# Reward Function
# ==========================================================

DEFAULT_GOAL_WEIGHT: float = 0.7

DEFAULT_POLITE_WEIGHT: float = 0.3


# ==========================================================
# Exploration
# ==========================================================

DEFAULT_EPSILON: float = 0.10

DEFAULT_DELTA: float = 0.05

DEFAULT_UCB_C: float = 2.0

DEFAULT_SLIDING_WINDOW: int = 50

DEFAULT_DECAY_RATE: float = 0.98


# ==========================================================
# KDE
# ==========================================================

DEFAULT_KERNEL_BANDWIDTH: float = 0.4

MIN_BANDWIDTH: float = 1e-3


# ==========================================================
# Simulation
# ==========================================================

DEFAULT_NUM_ROBOTS: int = 10

MAX_EPISODE_STEPS: int = 3000

RANDOM_SEED: int = 42


# ==========================================================
# Visualization
# ==========================================================

ROBOT_COLOR = "royalblue"
GOAL_COLOR = "limegreen"
OBSTACLE_COLOR = "black"
PATH_COLOR = "red"
GRID_COLOR = "lightgray"


# ==========================================================
# File names
# ==========================================================

LOG_DIRECTORY = "results/logs"
CSV_DIRECTORY = "results/csv"
FIGURE_DIRECTORY = "results/figures"
VIDEO_DIRECTORY = "results/videos"


# ==========================================================
# Numeric tolerances
# ==========================================================

POSITION_TOLERANCE: float = 1e-3

VELOCITY_TOLERANCE: float = 1e-6


# ==========================================================
# Success criteria
# ==========================================================

GOAL_REACHED_DISTANCE: float = 0.5
COLLISION_DISTANCE_BUFFER: float = 0.05
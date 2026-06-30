"""
grid_map.py

2D Grid Map representation used by the APPA framework.

Responsibilities:
    - Store occupancy information
    - Manage obstacles
    - Validate coordinates
    - Return neighboring cells
    - Update dynamic obstacles
    - Support D* Lite replanning

Author: Pravallika
Project: APPA
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.utils.constants import (
    ACTION_SPACE,
    GRID_FREE,
    GRID_OBSTACLE,
    MOVE_COST_DIAGONAL,
    MOVE_COST_STRAIGHT,
)


@dataclass(slots=True)
class GridMap:
    """
    Two-dimensional occupancy grid.
    """

    rows: int
    cols: int

    grid: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.grid = np.full(
            (self.rows, self.cols),
            GRID_FREE,
            dtype=np.uint8,
        )

    # --------------------------------------------------------
    # Basic Properties
    # --------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    # --------------------------------------------------------
    # Coordinate Validation
    # --------------------------------------------------------

    def in_bounds(
        self,
        row: int,
        col: int,
    ) -> bool:
        """
        Check if a coordinate lies inside the map.
        """
        return (
            0 <= row < self.rows
            and
            0 <= col < self.cols
        )

    def is_free(
        self,
        row: int,
        col: int,
    ) -> bool:
        """
        True if the cell is traversable.
        """
        return (
            self.in_bounds(row, col)
            and
            self.grid[row, col] == GRID_FREE
        )

    def is_obstacle(
        self,
        row: int,
        col: int,
    ) -> bool:
        """
        True if occupied.
        """
        return (
            self.in_bounds(row, col)
            and
            self.grid[row, col] == GRID_OBSTACLE
        )

    # --------------------------------------------------------
    # Cell Manipulation
    # --------------------------------------------------------

    def add_obstacle(
        self,
        row: int,
        col: int,
    ) -> None:
        """
        Mark a cell as obstacle.
        """
        if self.in_bounds(row, col):
            self.grid[row, col] = GRID_OBSTACLE

    def remove_obstacle(
        self,
        row: int,
        col: int,
    ) -> None:
        """
        Remove obstacle.
        """
        if self.in_bounds(row, col):
            self.grid[row, col] = GRID_FREE

    def clear(self) -> None:
        """
        Remove every obstacle.
        """
        self.grid.fill(GRID_FREE)

    # --------------------------------------------------------
    # Neighbor Search
    # --------------------------------------------------------

    def neighbors(
        self,
        row: int,
        col: int,
    ) -> list[tuple[int, int]]:
        """
        Return all valid 8-connected neighbours.
        """

        result: list[tuple[int, int]] = []

        for dr, dc in ACTION_SPACE:

            nr = row + dr
            nc = col + dc

            if self.is_free(nr, nc):
                result.append((nr, nc))

        return result

    # --------------------------------------------------------
    # Edge Cost
    # --------------------------------------------------------

    def movement_cost(
        self,
        current: tuple[int, int],
        nxt: tuple[int, int],
    ) -> float:
        """
        Cost between adjacent cells.
        """

        r1, c1 = current
        r2, c2 = nxt

        if abs(r1 - r2) + abs(c1 - c2) == 1:
            return MOVE_COST_STRAIGHT

        return MOVE_COST_DIAGONAL

    # --------------------------------------------------------
    # Dynamic Updates
    # --------------------------------------------------------

    def update_obstacles(
        self,
        old_positions: list[tuple[int, int]],
        new_positions: list[tuple[int, int]],
    ) -> None:
        """
        Update dynamic obstacle positions.
        """

        for r, c in old_positions:
            self.remove_obstacle(r, c)

        for r, c in new_positions:
            self.add_obstacle(r, c)

    # --------------------------------------------------------
    # Utility
    # --------------------------------------------------------

    def copy(self) -> "GridMap":
        """
        Deep copy.
        """

        new_map = GridMap(
            self.rows,
            self.cols,
        )

        new_map.grid = self.grid.copy()

        return new_map

    def obstacle_count(self) -> int:
        """
        Total obstacle cells.
        """
        return int(np.count_nonzero(
            self.grid == GRID_OBSTACLE
        ))

    def free_count(self) -> int:
        """
        Total traversable cells.
        """
        return self.rows * self.cols - self.obstacle_count()

    def occupancy_ratio(self) -> float:
        """
        Percentage of occupied cells.
        """
        return self.obstacle_count() / (
            self.rows * self.cols
        )

    # --------------------------------------------------------
    # Representation
    # --------------------------------------------------------

    def __getitem__(
        self,
        position: tuple[int, int],
    ) -> int:

        r, c = position
        return int(self.grid[r, c])

    def __setitem__(
        self,
        position: tuple[int, int],
        value: int,
    ) -> None:

        r, c = position
        self.grid[r, c] = value

    def __str__(self) -> str:
        return str(self.grid)
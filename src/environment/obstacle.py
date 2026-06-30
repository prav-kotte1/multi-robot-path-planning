"""
obstacle.py

Obstacle definitions for the APPA project.

This module defines the base Obstacle class used by both
static and dynamic obstacles in the simulation environment.

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.utils.geometry import euclidean_distance


@dataclass(slots=True)
class Obstacle:
    """
    Represents a circular obstacle.

    Parameters
    ----------
    row : float
        X-coordinate (grid row).

    col : float
        Y-coordinate (grid column).

    radius : float
        Radius of obstacle.

    is_dynamic : bool
        Indicates whether the obstacle can move.
    """

    row: float
    col: float
    radius: float = 0.5
    is_dynamic: bool = False

    @property
    def position(self) -> tuple[float, float]:
        """Return obstacle position."""
        return (self.row, self.col)

    @position.setter
    def position(self, value: tuple[float, float]) -> None:
        self.row, self.col = value

    def distance_to(
        self,
        point: tuple[float, float],
    ) -> float:
        """
        Distance from obstacle center to a point.
        """
        return euclidean_distance(
            self.position,
            point,
        )

    def contains(
        self,
        point: tuple[float, float],
    ) -> bool:
        """
        Check whether a point lies inside the obstacle.
        """
        return self.distance_to(point) <= self.radius

    def collides_with(
        self,
        center: tuple[float, float],
        radius: float,
    ) -> bool:
        """
        Check collision with another circular object.
        """
        return (
            self.distance_to(center)
            <= self.radius + radius
        )

    def move_to(
        self,
        row: float,
        col: float,
    ) -> None:
        """
        Move obstacle to a new location.
        """
        self.row = row
        self.col = col

    def translate(
        self,
        dx: float,
        dy: float,
    ) -> None:
        """
        Translate obstacle by (dx, dy).
        """
        self.row += dx
        self.col += dy

    def grid_cell(self) -> tuple[int, int]:
        """
        Return the grid cell occupied by the obstacle.
        """
        return (
            int(round(self.row)),
            int(round(self.col)),
        )

    def occupied_cells(self) -> set[tuple[int, int]]:
        """
        Return all grid cells intersecting the obstacle.

        Uses a simple bounding-box approximation.
        """
        cells = set()

        r_min = int(self.row - self.radius)
        r_max = int(self.row + self.radius) + 1

        c_min = int(self.col - self.radius)
        c_max = int(self.col + self.radius) + 1

        for r in range(r_min, r_max):
            for c in range(c_min, c_max):
                if self.collides_with((r, c), 0.5):
                    cells.add((r, c))

        return cells

    def copy(self) -> "Obstacle":
        """
        Return a deep copy.
        """
        return Obstacle(
            row=self.row,
            col=self.col,
            radius=self.radius,
            is_dynamic=self.is_dynamic,
        )

    def __repr__(self) -> str:
        return (
            f"Obstacle("
            f"row={self.row:.2f}, "
            f"col={self.col:.2f}, "
            f"radius={self.radius:.2f}, "
            f"dynamic={self.is_dynamic}"
            f")"
        )


def obstacles_to_grid(
    obstacles: Iterable[Obstacle],
) -> set[tuple[int, int]]:
    """
    Convert a collection of obstacles into occupied grid cells.
    """
    occupied = set()

    for obstacle in obstacles:
        occupied.update(
            obstacle.occupied_cells()
        )

    return occupied
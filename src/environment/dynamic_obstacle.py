"""
dynamic_obstacle.py

Dynamic obstacle for the APPA project.

A DynamicObstacle stores its own state and updates its
position based on its velocity.

Collision handling and occupancy updates are performed
by the World class.

Author: Pravallika
Project: APPA
"""

from __future__ import annotations

from dataclasses import dataclass

from .obstacle import Obstacle


@dataclass(slots=True)
class DynamicObstacle(Obstacle):
    """
    Moving obstacle.

    Parameters
    ----------
    row : float
        Initial row coordinate.

    col : float
        Initial column coordinate.

    vx : float
        Velocity along rows.

    vy : float
        Velocity along columns.
    """

    vx: float = 0.0
    vy: float = 0.0

    def __post_init__(self) -> None:
        self.is_dynamic = True

    # -----------------------------------------------------
    # Velocity
    # -----------------------------------------------------

    @property
    def velocity(self) -> tuple[float, float]:
        return self.vx, self.vy

    @velocity.setter
    def velocity(self, value: tuple[float, float]) -> None:
        self.vx, self.vy = value

    def set_velocity(
        self,
        vx: float,
        vy: float,
    ) -> None:
        """
        Set obstacle velocity.
        """
        self.vx = vx
        self.vy = vy

    def stop(self) -> None:
        """
        Stop obstacle motion.
        """
        self.vx = 0.0
        self.vy = 0.0

    # -----------------------------------------------------
    # Motion
    # -----------------------------------------------------

    def step(
        self,
        dt: float = 1.0,
    ) -> tuple[float, float]:
        """
        Advance one simulation step.

        Returns
        -------
        tuple[float, float]
            Updated position.
        """

        self.row += self.vx * dt
        self.col += self.vy * dt

        return self.position

    def predict(
        self,
        dt: float = 1.0,
    ) -> tuple[float, float]:
        """
        Predict the next position without moving.
        """

        return (
            self.row + self.vx * dt,
            self.col + self.vy * dt,
        )

    def reverse(self) -> None:
        """
        Reverse movement direction.
        """

        self.vx *= -1
        self.vy *= -1

    def copy(self) -> "DynamicObstacle":
        """
        Return a deep copy.
        """

        return DynamicObstacle(
            row=self.row,
            col=self.col,
            radius=self.radius,
            vx=self.vx,
            vy=self.vy,
        )

    def __repr__(self) -> str:
        return (
            "DynamicObstacle("
            f"row={self.row:.2f}, "
            f"col={self.col:.2f}, "
            f"vx={self.vx:.2f}, "
            f"vy={self.vy:.2f}, "
            f"radius={self.radius:.2f}"
            ")"
        )
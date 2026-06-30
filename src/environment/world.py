"""
world.py

Simulation world for the APPA project.

Responsibilities
----------------
- Own the GridMap
- Manage robots
- Manage static and dynamic obstacles
- Advance simulation
- Update occupancy grid

Planning algorithms (D* Lite, ORCA, UCBG) are NOT implemented
here.

Author: Pravallika
Project: APPA
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dynamic_obstacle import DynamicObstacle
from .grid_map import GridMap
from .obstacle import Obstacle


@dataclass(slots=True)
class World:
    """
    Simulation world.
    """

    grid_map: GridMap

    robots: list = field(default_factory=list)

    static_obstacles: list[Obstacle] = field(default_factory=list)

    dynamic_obstacles: list[DynamicObstacle] = field(default_factory=list)

    time: float = 0.0

    step_count: int = 0

    # ---------------------------------------------------------
    # Robot Management
    # ---------------------------------------------------------

    def add_robot(self, robot) -> None:
        self.robots.append(robot)

    def remove_robot(self, robot) -> None:
        self.robots.remove(robot)

    # ---------------------------------------------------------
    # Obstacle Management
    # ---------------------------------------------------------

    def add_static_obstacle(
        self,
        obstacle: Obstacle,
    ) -> None:
        self.static_obstacles.append(obstacle)

    def add_dynamic_obstacle(
        self,
        obstacle: DynamicObstacle,
    ) -> None:
        self.dynamic_obstacles.append(obstacle)

    # ---------------------------------------------------------
    # Occupancy
    # ---------------------------------------------------------

    def rebuild_occupancy(self) -> None:
        """
        Rebuild the occupancy grid from scratch.
        """

        self.grid_map.clear()

        #
        # Static obstacles
        #

        for obstacle in self.static_obstacles:

            for row, col in obstacle.occupied_cells():

                if self.grid_map.in_bounds(row, col):
                    self.grid_map.add_obstacle(row, col)

        #
        # Dynamic obstacles
        #

        for obstacle in self.dynamic_obstacles:

            for row, col in obstacle.occupied_cells():

                if self.grid_map.in_bounds(row, col):
                    self.grid_map.add_obstacle(row, col)

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    def is_valid_position(
        self,
        obstacle: DynamicObstacle,
    ) -> bool:
        """
        Check whether a dynamic obstacle is inside the map
        and not occupying a static obstacle.
        """

        row, col = obstacle.grid_cell()

        if not self.grid_map.in_bounds(row, col):
            return False

        #
        # Check against static obstacles only.
        # Dynamic collisions are handled separately.
        #

        for static in self.static_obstacles:

            if obstacle.collides_with(
                static.position,
                static.radius,
            ):
                return False

        return True

    # ---------------------------------------------------------
    # Dynamic Obstacle Update
    # ---------------------------------------------------------

    def update_dynamic_obstacles(
        self,
        dt: float,
    ) -> None:
        """
        Update every dynamic obstacle.
        """

        for obstacle in self.dynamic_obstacles:

            previous = obstacle.position

            obstacle.step(dt)

            #
            # Boundary or obstacle collision
            #

            if not self.is_valid_position(obstacle):

                obstacle.position = previous

                obstacle.reverse()

    # ---------------------------------------------------------
    # Simulation
    # ---------------------------------------------------------

    def step(
        self,
        dt: float = 1.0,
    ) -> None:
        """
        Advance the simulation.
        """

        #
        # Move dynamic obstacles.
        #

        self.update_dynamic_obstacles(dt)

        #
        # Rebuild occupancy grid.
        #

        self.rebuild_occupancy()

        #
        # Robot updates will be added later.
        #

        self.time += dt

        self.step_count += 1

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset(self) -> None:
        """
        Reset simulation timer.
        """

        self.time = 0.0
        self.step_count = 0

        self.rebuild_occupancy()

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    @property
    def robot_count(self) -> int:
        return len(self.robots)

    @property
    def obstacle_count(self) -> int:
        return (
            len(self.static_obstacles)
            +
            len(self.dynamic_obstacles)
        )

    # ---------------------------------------------------------
    # Copy
    # ---------------------------------------------------------

    def copy(self) -> "World":
        """
        Deep copy.
        """

        new_world = World(
            grid_map=self.grid_map.copy(),
        )

        new_world.static_obstacles = [
            obstacle.copy()
            for obstacle in self.static_obstacles
        ]

        new_world.dynamic_obstacles = [
            obstacle.copy()
            for obstacle in self.dynamic_obstacles
        ]

        new_world.robots = list(self.robots)

        new_world.time = self.time

        new_world.step_count = self.step_count

        new_world.rebuild_occupancy()

        return new_world

    # ---------------------------------------------------------
    # Representation
    # ---------------------------------------------------------

    def __repr__(self) -> str:

        return (
            "World("
            f"robots={self.robot_count}, "
            f"obstacles={self.obstacle_count}, "
            f"time={self.time:.2f}, "
            f"steps={self.step_count}"
            ")"
        )
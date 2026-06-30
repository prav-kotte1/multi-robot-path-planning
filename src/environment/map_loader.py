"""
map_loader.py

Utilities for loading occupancy maps into GridMap objects.

Supported formats:
    - NumPy (.npy)
    - CSV (.csv)
    - Text (.txt)
    - Image (.png, .jpg, .jpeg)

Obstacle convention:
    0 -> Free cell
    1 -> Obstacle

Author: Pravallika
Project: APPA
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .grid_map import GridMap
from src.utils.constants import GRID_FREE, GRID_OBSTACLE

try:
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class MapLoader:
    """
    Factory class for loading GridMap objects.
    """

    @staticmethod
    def from_array(array: np.ndarray) -> GridMap:
        """
        Create GridMap from a numpy array.
        """

        if array.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        rows, cols = array.shape

        grid_map = GridMap(rows, cols)

        grid_map.grid = array.astype(np.uint8)

        return grid_map

    @staticmethod
    def from_csv(path: str | Path) -> GridMap:
        """
        Load map from CSV.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        array = np.loadtxt(
            path,
            delimiter=",",
            dtype=np.uint8,
        )

        return MapLoader.from_array(array)

    @staticmethod
    def from_txt(path: str | Path) -> GridMap:
        """
        Load map from whitespace-separated text file.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        array = np.loadtxt(
            path,
            dtype=np.uint8,
        )

        return MapLoader.from_array(array)

    @staticmethod
    def from_npy(path: str | Path) -> GridMap:
        """
        Load map from NumPy binary.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        array = np.load(path)

        return MapLoader.from_array(array)

    @staticmethod
    def from_image(
        path: str | Path,
        threshold: int = 128,
    ) -> GridMap:
        """
        Convert grayscale image to occupancy grid.

        White pixels -> free
        Black pixels -> obstacle
        """

        if not PIL_AVAILABLE:
            raise ImportError(
                "Pillow is required.\n"
                "pip install pillow"
            )

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        image = Image.open(path).convert("L")

        pixels = np.asarray(image)

        array = np.where(
            pixels > threshold,
            GRID_FREE,
            GRID_OBSTACLE,
        ).astype(np.uint8)

        return MapLoader.from_array(array)

    @staticmethod
    def save_csv(
        grid_map: GridMap,
        path: str | Path,
    ) -> None:
        """
        Save GridMap as CSV.
        """

        path = Path(path)

        np.savetxt(
            path,
            grid_map.grid,
            fmt="%d",
            delimiter=",",
        )

    @staticmethod
    def save_npy(
        grid_map: GridMap,
        path: str | Path,
    ) -> None:
        """
        Save GridMap as NumPy binary.
        """

        path = Path(path)

        np.save(
            path,
            grid_map.grid,
        )

    @staticmethod
    def validate(
        grid_map: GridMap,
    ) -> bool:
        """
        Ensure grid contains only valid occupancy values.
        """

        values = np.unique(grid_map.grid)

        valid = {
            GRID_FREE,
            GRID_OBSTACLE,
        }

        return set(values).issubset(valid)
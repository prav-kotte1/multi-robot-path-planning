"""
config.py

Configuration utilities for the APPA project.

Loads YAML configuration files and provides a convenient
dictionary-like interface.

Author: Pravallika
Project: APPA - Adaptive Path Planning Algorithm
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    """
    Wrapper around a YAML configuration dictionary.

    Example
    -------
    >>> cfg = Config("configs/default.yaml")
    >>> cfg["simulation"]["time_step"]
    >>> cfg.get("robot.max_speed")
    """

    def __init__(self, config_path: str | Path):
        self.path = Path(config_path)

        if not self.path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.path}"
            )

        with self.path.open("r", encoding="utf-8") as f:
            self.data: dict[str, Any] = yaml.safe_load(f) or {}

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        """
        Access nested keys using dot notation.

        Example
        -------
        cfg.get("simulation.time_step")
        """

        current = self.data

        for part in key.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default

        return current

    def set(self, key: str, value: Any) -> None:
        """
        Set nested values using dot notation.
        """

        parts = key.split(".")
        current = self.data

        for part in parts[:-1]:
            if part not in current:
                current[part] = {}

            current = current[part]

        current[parts[-1]] = value

    def save(self, path: str | Path | None = None) -> None:
        """
        Save configuration to disk.
        """

        output = Path(path) if path else self.path

        with output.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.data,
                f,
                sort_keys=False,
                default_flow_style=False,
            )

    def to_dict(self) -> dict[str, Any]:
        """
        Return underlying configuration dictionary.
        """
        return self.data.copy()

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def __repr__(self) -> str:
        return f"Config('{self.path}')"
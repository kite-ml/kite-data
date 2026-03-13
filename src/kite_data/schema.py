"""Canonical schema definitions for meta.json and Parquet output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DatasetSchema:
    """Schema stored in meta.json alongside episodes.parquet."""

    schema_version: str = "1.0"
    total_episodes: int = 0
    total_steps: int = 0
    fps: float = 10.0
    observation_space: dict[str, Any] = field(default_factory=dict)
    action_space: dict[str, Any] = field(default_factory=dict)
    has_rewards: bool = False
    source: dict[str, str] = field(default_factory=dict)
    robot_type: Optional[str] = None
    task: Optional[str] = None
    license: Optional[str] = None
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "total_episodes": self.total_episodes,
            "total_steps": self.total_steps,
            "fps": self.fps,
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "has_rewards": self.has_rewards,
            "source": self.source,
            "robot_type": self.robot_type,
            "task": self.task,
            "license": self.license,
            "tags": self.tags,
        }

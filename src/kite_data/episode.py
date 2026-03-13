"""Canonical Episode dataclass — the core data unit flowing through kite-data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Episode:
    """A single episode (trajectory) of robot interaction data.

    All format adapters convert source-specific layouts into this canonical
    representation.  Writers then serialize episodes to Parquet or keep them
    in memory for direct training use.

    Attributes:
        id: Integer episode index (0-based).
        observations: Mapping from observation key to array of shape (T, ...).
            - Vector observations (joint states, poses): (T, D)
            - Image observations: (T, H, W, C)
        actions: Array of shape (T, action_dim).
        rewards: Optional array of shape (T,). None for imitation-only datasets.
        dones: Optional boolean array of shape (T,). None if not available.
        fps: Sampling rate in Hz.
        metadata: Arbitrary per-episode metadata (task label, success flag, etc.).
    """

    id: int
    observations: dict[str, np.ndarray]
    actions: np.ndarray
    rewards: Optional[np.ndarray] = None
    dones: Optional[np.ndarray] = None
    fps: float = 10.0
    metadata: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Number of timesteps in this episode."""
        return len(self.actions)

    @property
    def duration(self) -> float:
        """Episode duration in seconds."""
        return self.length / self.fps if self.fps > 0 else 0.0

    def __repr__(self) -> str:
        obs_shapes = {k: v.shape for k, v in self.observations.items()}
        return (
            f"Episode(id={self.id}, length={self.length}, fps={self.fps}, "
            f"actions={self.actions.shape}, observations={obs_shapes})"
        )

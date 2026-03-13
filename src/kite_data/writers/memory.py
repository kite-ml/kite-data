"""Memory writer — collects Episodes into in-memory numpy arrays for training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from kite_data.episode import Episode


@dataclass
class MemoryDataset:
    """In-memory dataset ready for training loops.

    All episodes are concatenated into flat arrays with an episode_ids
    array to track boundaries.
    """

    observations: dict[str, np.ndarray] = field(default_factory=dict)
    actions: np.ndarray = field(default_factory=lambda: np.empty(0))
    rewards: Optional[np.ndarray] = None
    dones: Optional[np.ndarray] = None
    episode_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    episode_lengths: list[int] = field(default_factory=list)
    total_steps: int = 0

    @property
    def num_episodes(self) -> int:
        return len(self.episode_lengths)


class MemoryWriter:
    """Collect Episodes into a single MemoryDataset for direct training use."""

    def collect(self, episodes: Iterator[Episode]) -> MemoryDataset:
        """Consume all episodes and return a MemoryDataset."""
        all_obs: dict[str, list[np.ndarray]] = {}
        all_actions: list[np.ndarray] = []
        all_rewards: list[np.ndarray] = []
        all_dones: list[np.ndarray] = []
        all_ep_ids: list[np.ndarray] = []
        episode_lengths: list[int] = []
        has_rewards = False

        for ep in episodes:
            ep_len = ep.length
            episode_lengths.append(ep_len)

            for key, arr in ep.observations.items():
                if key not in all_obs:
                    all_obs[key] = []
                all_obs[key].append(arr)

            all_actions.append(ep.actions)
            all_ep_ids.append(np.full(ep_len, ep.id, dtype=np.int64))

            if ep.rewards is not None:
                all_rewards.append(ep.rewards)
                has_rewards = True
            else:
                all_rewards.append(np.zeros(ep_len))

            if ep.dones is not None:
                all_dones.append(ep.dones)
            else:
                d = np.zeros(ep_len, dtype=bool)
                d[-1] = True
                all_dones.append(d)

        if not all_actions:
            return MemoryDataset()

        return MemoryDataset(
            observations={k: np.concatenate(v) for k, v in all_obs.items()},
            actions=np.concatenate(all_actions),
            rewards=np.concatenate(all_rewards) if has_rewards else None,
            dones=np.concatenate(all_dones),
            episode_ids=np.concatenate(all_ep_ids),
            episode_lengths=episode_lengths,
            total_steps=sum(episode_lengths),
        )

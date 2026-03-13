"""D4RL format adapter — reads D4RL-style HDF5 datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from kite_data.episode import Episode
from kite_data.formats.base import BaseFormat


class D4RLFormat(BaseFormat):
    """Reads D4RL-style HDF5 files.

    D4RL stores all data concatenated in a single HDF5 file with top-level
    keys: observations, actions, rewards, terminals, timeouts.  Episodes
    are split by terminals/timeouts flags.
    """

    def detect(self, path: Path) -> bool:
        hdf5_files = list(path.glob("*.hdf5")) + list(path.glob("*.h5"))
        if not hdf5_files:
            return False

        try:
            import h5py
        except ImportError:
            return False

        for hf in hdf5_files:
            with h5py.File(hf, "r") as f:
                if "observations" in f and "actions" in f:
                    return True
        return False

    def read_episodes(self, path: Path) -> Iterator[Episode]:
        try:
            import h5py
        except ImportError:
            raise ImportError("h5py is required to read D4RL datasets: pip install h5py")

        hdf5_files = sorted(path.glob("*.hdf5")) + sorted(path.glob("*.h5"))

        for hf in hdf5_files:
            with h5py.File(hf, "r") as f:
                observations = np.array(f["observations"])
                actions = np.array(f["actions"])
                rewards = np.array(f["rewards"]) if "rewards" in f else None

                # D4RL uses "terminals" and "timeouts" to mark episode boundaries
                terminals = np.array(f["terminals"]) if "terminals" in f else np.zeros(len(actions), dtype=bool)
                timeouts = np.array(f["timeouts"]) if "timeouts" in f else np.zeros(len(actions), dtype=bool)
                dones = np.logical_or(terminals, timeouts)

                # Split into episodes at done boundaries
                ep_starts = [0]
                for i in range(len(dones)):
                    if dones[i] and i + 1 < len(dones):
                        ep_starts.append(i + 1)

                for ep_idx, start in enumerate(ep_starts):
                    if ep_idx + 1 < len(ep_starts):
                        end = ep_starts[ep_idx + 1]
                    else:
                        end = len(actions)

                    yield Episode(
                        id=ep_idx,
                        observations={"state": observations[start:end]},
                        actions=actions[start:end],
                        rewards=rewards[start:end] if rewards is not None else None,
                        dones=dones[start:end],
                    )

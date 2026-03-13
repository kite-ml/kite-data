"""LeRobot format adapter — reads LeRobot v1/v2 dataset layouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

from kite_data.episode import Episode
from kite_data.formats.base import BaseFormat


class LeRobotFormat(BaseFormat):
    """Reads datasets stored in LeRobot format.

    LeRobot v2 stores data as Parquet files with a meta/ directory containing
    info.json and episode metadata.  LeRobot v1 used HDF5.
    """

    def detect(self, path: Path) -> bool:
        # LeRobot v2: meta/info.json
        if (path / "meta" / "info.json").exists():
            return True
        # LeRobot v1: meta_data/ or data/ with .hdf5
        if (path / "meta_data").exists():
            return True
        return False

    def read_episodes(self, path: Path) -> Iterator[Episode]:
        if (path / "meta" / "info.json").exists():
            yield from self._read_v2(path)
        else:
            yield from self._read_v1(path)

    def _read_v2(self, path: Path) -> Iterator[Episode]:
        """Read LeRobot v2 format (Parquet-based)."""
        import pyarrow.parquet as pq

        with open(path / "meta" / "info.json") as f:
            info = json.load(f)

        fps = info.get("fps", 10)

        # Find all parquet data files
        data_dir = path / "data"
        if not data_dir.exists():
            return

        parquet_files = sorted(data_dir.glob("**/*.parquet"))
        if not parquet_files:
            return

        # Read and group by episode
        for pf in parquet_files:
            table = pq.read_table(pf)
            df = table.to_pandas()

            if "episode_index" not in df.columns:
                continue

            for ep_idx, ep_df in df.groupby("episode_index"):
                ep_df = ep_df.sort_values("frame_index" if "frame_index" in ep_df.columns else "index")

                # Extract observation columns (state, images, etc.)
                observations: dict[str, np.ndarray] = {}
                action_cols = [c for c in ep_df.columns if c.startswith("action")]
                obs_cols = [c for c in ep_df.columns if c.startswith("observation.") or c.startswith("state")]

                for col in obs_cols:
                    key = col.replace("observation.", "").replace("observation_", "")
                    values = ep_df[col].values
                    if hasattr(values[0], "__len__"):
                        observations[key] = np.stack(values)
                    else:
                        observations[key] = np.array(values)

                # Extract actions
                if action_cols:
                    action_data = ep_df[sorted(action_cols)].values
                    if hasattr(action_data[0, 0] if action_data.ndim > 1 else action_data[0], "__len__"):
                        actions = np.stack([np.concatenate(row) for row in action_data])
                    else:
                        actions = action_data.astype(np.float64)
                else:
                    actions = np.zeros((len(ep_df), 1), dtype=np.float64)

                # Rewards and dones (optional)
                rewards = np.array(ep_df["reward"].values, dtype=np.float64) if "reward" in ep_df.columns else None
                dones = np.array(ep_df["done"].values, dtype=bool) if "done" in ep_df.columns else None

                yield Episode(
                    id=int(ep_idx),
                    observations=observations,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                    fps=fps,
                )

    def _read_v1(self, path: Path) -> Iterator[Episode]:
        """Read LeRobot v1 format (HDF5-based)."""
        try:
            import h5py
        except ImportError:
            raise ImportError("h5py is required to read LeRobot v1 (HDF5) datasets: pip install h5py")

        data_dir = path / "data"
        if not data_dir.exists():
            data_dir = path

        hdf5_files = sorted(data_dir.glob("*.hdf5")) + sorted(data_dir.glob("*.h5"))
        if not hdf5_files:
            return

        for ep_idx, hf in enumerate(hdf5_files):
            with h5py.File(hf, "r") as f:
                observations: dict[str, np.ndarray] = {}
                actions = np.array(f["action"]) if "action" in f else np.zeros((1, 1))

                for key in f.keys():
                    if key.startswith("observation"):
                        if isinstance(f[key], h5py.Dataset):
                            obs_name = key.replace("observation.", "").replace("observation/", "")
                            observations[obs_name] = np.array(f[key])
                        elif isinstance(f[key], h5py.Group):
                            for sub_key in f[key]:
                                observations[sub_key] = np.array(f[key][sub_key])

                rewards = np.array(f["reward"]) if "reward" in f else None
                dones = np.array(f["done"]) if "done" in f else None

                yield Episode(
                    id=ep_idx,
                    observations=observations,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                )

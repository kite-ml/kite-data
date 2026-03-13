"""Raw/fallback format adapter — for unknown or custom dataset layouts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from kite_data.episode import Episode
from kite_data.formats.base import BaseFormat


class RawFormat(BaseFormat):
    """Fallback adapter for datasets that don't match any known format.

    Can read CSV files, numpy files, or directories of numpy arrays.
    Users can provide a column_map to specify which columns/keys map to
    observations, actions, rewards, and dones.
    """

    def __init__(self, column_map: Optional[dict[str, str]] = None):
        self.column_map = column_map or {}

    def detect(self, path: Path) -> bool:
        # Raw is the fallback — always returns True
        return True

    def read_episodes(self, path: Path) -> Iterator[Episode]:
        # Try CSV files
        csv_files = sorted(path.glob("*.csv"))
        if csv_files:
            yield from self._read_csv(csv_files)
            return

        # Try numpy files
        npy_files = sorted(path.glob("*.npy")) + sorted(path.glob("*.npz"))
        if npy_files:
            yield from self._read_numpy(npy_files)
            return

        # Try parquet files directly
        parquet_files = sorted(path.glob("*.parquet"))
        if parquet_files:
            yield from self._read_parquet(parquet_files)
            return

        raise ValueError(
            f"No recognized data files found in {path}. "
            "Supported raw formats: .csv, .npy, .npz, .parquet"
        )

    def _read_csv(self, files: list[Path]) -> Iterator[Episode]:
        import pyarrow.csv as pcsv

        obs_col = self.column_map.get("observations", "observations")
        action_col = self.column_map.get("actions", "actions")
        reward_col = self.column_map.get("rewards", "rewards")
        done_col = self.column_map.get("dones", "dones")
        ep_col = self.column_map.get("episode_id", "episode_id")

        for fpath in files:
            table = pcsv.read_csv(fpath)
            df = table.to_pandas()

            if ep_col in df.columns:
                groups = df.groupby(ep_col)
            else:
                groups = [(0, df)]

            for ep_idx, ep_df in groups:
                observations = {}
                if obs_col in ep_df.columns:
                    observations["state"] = np.array(ep_df[obs_col].tolist())
                actions = np.array(ep_df[action_col].tolist()) if action_col in ep_df.columns else np.zeros((len(ep_df), 1))
                rewards = np.array(ep_df[reward_col].values) if reward_col in ep_df.columns else None
                dones = np.array(ep_df[done_col].values, dtype=bool) if done_col in ep_df.columns else None

                yield Episode(
                    id=int(ep_idx),
                    observations=observations,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                )

    def _read_numpy(self, files: list[Path]) -> Iterator[Episode]:
        for ep_idx, fpath in enumerate(files):
            if fpath.suffix == ".npz":
                data = dict(np.load(fpath, allow_pickle=True))
            else:
                data = {"state": np.load(fpath, allow_pickle=True)}

            obs_key = self.column_map.get("observations", "observations")
            action_key = self.column_map.get("actions", "actions")

            observations = {}
            if obs_key in data:
                observations["state"] = data[obs_key]
            elif "state" in data:
                observations["state"] = data["state"]

            actions = data.get(action_key, data.get("actions", np.zeros((1, 1))))
            rewards = data.get("rewards") if "rewards" in data else None
            dones = data.get("dones") if "dones" in data else None

            yield Episode(
                id=ep_idx,
                observations=observations,
                actions=actions,
                rewards=rewards,
                dones=dones,
            )

    def _read_parquet(self, files: list[Path]) -> Iterator[Episode]:
        import pyarrow.parquet as pq

        for fpath in files:
            table = pq.read_table(fpath)
            df = table.to_pandas()

            ep_col = self.column_map.get("episode_id", "episode_id")
            if ep_col in df.columns:
                groups = df.groupby(ep_col)
            else:
                groups = [(0, df)]

            for ep_idx, ep_df in groups:
                # Auto-detect observation and action columns
                obs_cols = [c for c in ep_df.columns if "obs" in c.lower() or "state" in c.lower()]
                act_cols = [c for c in ep_df.columns if "action" in c.lower()]

                observations = {}
                for col in obs_cols:
                    values = ep_df[col].values
                    if hasattr(values[0], "__len__"):
                        observations[col] = np.stack(values)
                    else:
                        observations[col] = np.array(values)

                if act_cols:
                    actions = ep_df[sorted(act_cols)].values.astype(np.float64)
                else:
                    actions = np.zeros((len(ep_df), 1))

                rewards = np.array(ep_df["reward"].values) if "reward" in ep_df.columns else None
                dones = np.array(ep_df["done"].values, dtype=bool) if "done" in ep_df.columns else None

                yield Episode(
                    id=int(ep_idx),
                    observations=observations,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                )

"""Parquet writer — serializes Episodes to the canonical Parquet format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kite_data.episode import Episode
from kite_data.schema import DatasetSchema


class ParquetWriter:
    """Write Episodes to canonical Parquet + meta.json + media/ layout."""

    def write(
        self,
        episodes: Iterator[Episode],
        output_dir: Path,
        image_format: str = "png",
    ) -> DatasetSchema:
        """Write all episodes to output_dir.

        Returns the DatasetSchema for the written dataset.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict] = []
        total_episodes = 0
        total_steps = 0
        fps = 10.0
        obs_space: dict = {}
        action_shape: Optional[tuple] = None
        has_rewards = False

        for ep in episodes:
            total_episodes += 1
            fps = ep.fps

            for step in range(ep.length):
                row: dict = {
                    "episode_id": ep.id,
                    "step": step,
                    "timestamp": step / ep.fps if ep.fps > 0 else 0.0,
                }

                # Actions
                row["action"] = ep.actions[step].tolist()
                if action_shape is None:
                    action_shape = ep.actions[step].shape

                # Rewards
                if ep.rewards is not None:
                    row["reward"] = float(ep.rewards[step])
                    has_rewards = True
                else:
                    row["reward"] = 0.0

                # Dones
                row["done"] = bool(ep.dones[step]) if ep.dones is not None else (step == ep.length - 1)

                # Observations
                for key, arr in ep.observations.items():
                    val = arr[step]

                    if val.ndim >= 2:
                        # High-dimensional (image) → save to media/ sidecar
                        media_path = f"media/ep_{ep.id:04d}/frame_{step:04d}.{image_format}"
                        full_path = output_dir / media_path
                        full_path.parent.mkdir(parents=True, exist_ok=True)
                        _save_image(val, full_path)
                        row[f"obs_{key}_path"] = media_path

                        if key not in obs_space:
                            obs_space[key] = {
                                "dtype": str(val.dtype),
                                "shape": list(val.shape),
                                "storage": "media",
                            }
                    else:
                        # Scalar/vector → inline in parquet
                        row[f"obs_{key}"] = val.tolist() if hasattr(val, "tolist") else val

                        if key not in obs_space:
                            obs_space[key] = {
                                "dtype": str(arr.dtype),
                                "shape": list(arr.shape[1:]),
                            }

                rows.append(row)
                total_steps += 1

        if not rows:
            return DatasetSchema()

        # Write parquet
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, output_dir / "episodes.parquet", compression="snappy")

        # Build schema
        schema = DatasetSchema(
            total_episodes=total_episodes,
            total_steps=total_steps,
            fps=fps,
            observation_space=obs_space,
            action_space={
                "shape": list(action_shape) if action_shape else [],
            },
            has_rewards=has_rewards,
        )

        # Write meta.json
        with open(output_dir / "meta.json", "w") as f:
            json.dump(schema.to_dict(), f, indent=2)

        return schema


def _save_image(arr: np.ndarray, path: Path) -> None:
    """Save a numpy array as an image file."""
    try:
        from PIL import Image
        img = Image.fromarray(arr.astype(np.uint8))
        img.save(path)
    except ImportError:
        # Fallback: save as raw numpy
        np.save(path.with_suffix(".npy"), arr)

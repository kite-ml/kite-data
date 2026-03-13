"""Main entry point — detect source, download, detect format, yield Episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

from kite_data.episode import Episode


def load_dataset(uri: str, **kwargs: Any) -> Iterator[Episode]:
    """Load a dataset and yield Episodes.

    Supports:
        - HuggingFace repo IDs: "lerobot/pusht"
        - HuggingFace URLs: "https://huggingface.co/datasets/lerobot/pusht"
        - S3 URIs: "s3://bucket/prefix/"

    For S3, pass aws_access_key_id and aws_secret_access_key as kwargs.
    """
    source, config = _detect_source(uri, **kwargs)
    local_path = source.download(config)
    fmt = _detect_format(local_path)
    return fmt.read_episodes(local_path)


def convert_dataset(uri: str, output: str, **kwargs: Any) -> Path:
    """Load a dataset and write it to canonical Parquet format.

    Returns the output directory path.
    """
    from kite_data.writers.parquet import ParquetWriter

    episodes = load_dataset(uri, **kwargs)
    writer = ParquetWriter()
    out = Path(output)
    writer.write(episodes, out)
    return out


def inspect_dataset(uri: str, **kwargs: Any) -> dict[str, Any]:
    """Inspect a dataset's metadata without downloading the full data."""
    source, config = _detect_source(uri, **kwargs)
    return source.inspect(config)


def load_to_memory(uri: str, **kwargs: Any):
    """Load a dataset directly into memory as concatenated numpy arrays.

    Returns a MemoryDataset with .observations, .actions, .rewards, etc.
    """
    from kite_data.writers.memory import MemoryWriter

    episodes = load_dataset(uri, **kwargs)
    writer = MemoryWriter()
    return writer.collect(episodes)


def _detect_source(uri: str, **kwargs: Any) -> tuple:
    """Parse URI and return (source_instance, config_dict)."""
    from kite_data.sources.huggingface import HuggingFaceSource
    from kite_data.sources.s3 import S3Source

    uri = uri.strip()

    # S3
    if uri.startswith("s3://"):
        return S3Source(), {"uri": uri, **kwargs}

    # HuggingFace URL
    if "huggingface.co/datasets/" in uri:
        repo_id = uri.split("huggingface.co/datasets/")[1].rstrip("/")
        repo_id = repo_id.split("?")[0].split("#")[0]
        return HuggingFaceSource(), {"repo_id": repo_id, **kwargs}

    # HuggingFace shorthand (org/dataset)
    if "/" in uri and not uri.startswith("http"):
        return HuggingFaceSource(), {"repo_id": uri, **kwargs}

    raise ValueError(
        f"Unrecognized dataset URI: '{uri}'. "
        "Use a HuggingFace repo ID (e.g., 'lerobot/pusht'), "
        "a HuggingFace URL, or an S3 URI (s3://...)."
    )


def _detect_format(path: Path):
    """Auto-detect the dataset format at the given path."""
    from kite_data.formats.lerobot import LeRobotFormat
    from kite_data.formats.d4rl import D4RLFormat
    from kite_data.formats.raw import RawFormat

    for fmt_cls in [LeRobotFormat, D4RLFormat]:
        fmt = fmt_cls()
        if fmt.detect(path):
            return fmt

    return RawFormat()

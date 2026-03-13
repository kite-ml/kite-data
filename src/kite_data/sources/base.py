"""Base source protocol — knows how to download bytes, nothing about format."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseSource(ABC):
    """Abstract base for data sources (HuggingFace, S3, local, etc.)."""

    @abstractmethod
    def download(self, config: dict[str, Any]) -> Path:
        """Download/locate data and return a local path to it."""
        ...

    @abstractmethod
    def inspect(self, config: dict[str, Any]) -> dict[str, Any]:
        """Return metadata without downloading the full dataset."""
        ...

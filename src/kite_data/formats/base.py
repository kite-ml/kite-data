"""Base format protocol — reads source-specific layouts, emits canonical Episodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from kite_data.episode import Episode


class BaseFormat(ABC):
    """Abstract base for dataset format adapters."""

    @abstractmethod
    def detect(self, path: Path) -> bool:
        """Return True if the data at `path` matches this format."""
        ...

    @abstractmethod
    def read_episodes(self, path: Path) -> Iterator[Episode]:
        """Yield Episodes from the data at `path`."""
        ...

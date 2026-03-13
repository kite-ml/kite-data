"""kite-data: Dataset loading & normalization for robotics ML."""

from kite_data.loader import load_dataset, convert_dataset, inspect_dataset
from kite_data.episode import Episode

__all__ = ["load_dataset", "convert_dataset", "inspect_dataset", "Episode"]
__version__ = "0.1.0"

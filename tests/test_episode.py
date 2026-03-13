"""Tests for the Episode dataclass."""

import numpy as np

from kite_data.episode import Episode


def test_episode_length():
    ep = Episode(
        id=0,
        observations={"state": np.zeros((10, 5))},
        actions=np.zeros((10, 2)),
        fps=10.0,
    )
    assert ep.length == 10


def test_episode_duration():
    ep = Episode(
        id=0,
        observations={"state": np.zeros((20, 3))},
        actions=np.zeros((20, 2)),
        fps=10.0,
    )
    assert ep.duration == 2.0


def test_episode_repr():
    ep = Episode(
        id=1,
        observations={"state": np.zeros((5, 3)), "image": np.zeros((5, 96, 96, 3))},
        actions=np.zeros((5, 2)),
    )
    r = repr(ep)
    assert "id=1" in r
    assert "length=5" in r
    assert "state" in r
    assert "image" in r

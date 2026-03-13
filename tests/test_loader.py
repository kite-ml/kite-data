"""Tests for the loader module (source detection)."""

import pytest

from kite_data.loader import _detect_source


def test_detect_huggingface_shorthand():
    source, config = _detect_source("lerobot/pusht")
    assert config["repo_id"] == "lerobot/pusht"


def test_detect_huggingface_url():
    source, config = _detect_source("https://huggingface.co/datasets/lerobot/pusht")
    assert config["repo_id"] == "lerobot/pusht"


def test_detect_huggingface_url_with_trailing_slash():
    source, config = _detect_source("https://huggingface.co/datasets/lerobot/pusht/")
    assert config["repo_id"] == "lerobot/pusht"


def test_detect_s3():
    source, config = _detect_source("s3://my-bucket/demos/")
    assert config["uri"] == "s3://my-bucket/demos/"


def test_detect_unknown_raises():
    with pytest.raises(ValueError, match="Unrecognized"):
        _detect_source("not-a-valid-uri")

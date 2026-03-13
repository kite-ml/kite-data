"""HuggingFace Hub source — downloads datasets via huggingface_hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any


from kite_data.sources.base import BaseSource


class HuggingFaceSource(BaseSource):
    """Pull datasets from HuggingFace Hub."""

    def download(self, config: dict[str, Any]) -> Path:
        """Download a HuggingFace dataset repo to a local cache directory."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ImportError(
                "huggingface-hub is required for HuggingFace sources. "
                "Install it with: pip install kite-data[huggingface]"
            )

        repo_id = config["repo_id"]
        revision = config.get("revision")

        local_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
        )
        return Path(local_dir)

    def inspect(self, config: dict[str, Any]) -> dict[str, Any]:
        """Fetch dataset metadata from HuggingFace Hub without downloading data."""
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise ImportError(
                "huggingface-hub is required for HuggingFace sources. "
                "Install it with: pip install kite-data[huggingface]"
            )

        api = HfApi()
        repo_id = config["repo_id"]
        info = api.dataset_info(repo_id)

        # Extract useful metadata
        tags = list(info.tags) if info.tags else []
        description = info.description or info.card_data.get("description", "") if info.card_data else ""
        license_tag = None
        for tag in tags:
            if tag.startswith("license:"):
                license_tag = tag.split(":", 1)[1]
                break

        # Estimate size from siblings
        size_bytes = 0
        if info.siblings:
            size_bytes = sum(s.size or 0 for s in info.siblings)

        # Detect format from tags
        fmt = "raw"
        if any("lerobot" in t for t in tags):
            fmt = "lerobot"
        elif any("rlds" in t for t in tags):
            fmt = "rlds"

        return {
            "name": repo_id.split("/")[-1] if "/" in repo_id else repo_id,
            "repo_id": repo_id,
            "description": description,
            "format": fmt,
            "size_bytes": size_bytes,
            "license": license_tag,
            "tags": tags,
        }

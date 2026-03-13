"""Amazon S3 source — downloads datasets from S3 buckets."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from kite_data.sources.base import BaseSource


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    """Parse s3://bucket/prefix into (bucket, prefix)."""
    parsed = urlparse(uri)
    return parsed.netloc, parsed.path.lstrip("/")


class S3Source(BaseSource):
    """Pull datasets from Amazon S3."""

    def download(self, config: dict[str, Any]) -> Path:
        """Download all objects under an S3 prefix to a local temp directory."""
        try:
            import boto3
        except ImportError:
            raise ImportError(
                "boto3 is required for S3 sources. "
                "Install it with: pip install kite-data[s3]"
            )

        uri = config["uri"]
        bucket, prefix = _parse_s3_uri(uri)

        # Build S3 client with optional credentials
        client_kwargs: dict[str, Any] = {}
        if config.get("aws_access_key_id"):
            client_kwargs["aws_access_key_id"] = config["aws_access_key_id"]
            client_kwargs["aws_secret_access_key"] = config["aws_secret_access_key"]
        if config.get("aws_region"):
            client_kwargs["region_name"] = config["aws_region"]

        s3 = boto3.client("s3", **client_kwargs)

        # Download to temp directory
        local_dir = Path(tempfile.mkdtemp(prefix="kite_data_s3_"))
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                rel_path = key[len(prefix):].lstrip("/")
                if not rel_path:
                    continue
                local_file = local_dir / rel_path
                local_file.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(local_file))

        return local_dir

    def inspect(self, config: dict[str, Any]) -> dict[str, Any]:
        """Inspect S3 prefix for metadata without downloading all files."""
        try:
            import boto3
        except ImportError:
            raise ImportError(
                "boto3 is required for S3 sources. "
                "Install it with: pip install kite-data[s3]"
            )

        uri = config["uri"]
        bucket, prefix = _parse_s3_uri(uri)

        client_kwargs: dict[str, Any] = {}
        if config.get("aws_access_key_id"):
            client_kwargs["aws_access_key_id"] = config["aws_access_key_id"]
            client_kwargs["aws_secret_access_key"] = config["aws_secret_access_key"]
        if config.get("aws_region"):
            client_kwargs["region_name"] = config["aws_region"]

        s3 = boto3.client("s3", **client_kwargs)

        total_size = 0
        file_count = 0
        extensions: set[str] = set()

        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                total_size += obj.get("Size", 0)
                file_count += 1
                key = obj["Key"]
                if "." in key:
                    extensions.add(key.rsplit(".", 1)[-1].lower())

        # Detect format from file extensions
        fmt = "raw"
        if "hdf5" in extensions or "h5" in extensions:
            fmt = "hdf5"
        elif "parquet" in extensions:
            fmt = "parquet"
        elif "tfrecord" in extensions:
            fmt = "rlds"
        elif "zarr" in extensions:
            fmt = "zarr"

        name = prefix.rstrip("/").split("/")[-1] if prefix else bucket

        return {
            "name": name,
            "uri": uri,
            "format": fmt,
            "size_bytes": total_size,
            "file_count": file_count,
            "extensions": sorted(extensions),
        }

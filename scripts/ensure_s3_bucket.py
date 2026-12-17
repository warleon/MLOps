"""Creates the S3-compatible bucket DVC/MLflow use if it doesn't exist yet.

Usage: uv run python scripts/ensure_s3_bucket.py <bucket-name>
Reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_ENDPOINT_URL / AWS_REGION
from the environment, same as everything else in this template.
"""

from __future__ import annotations

import os
import sys

import boto3
from botocore.exceptions import ClientError


def main() -> None:
    bucket = sys.argv[1]
    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None,
        region_name=os.environ.get("AWS_REGION"),
    )

    try:
        client.head_bucket(Bucket=bucket)
        print(f"bucket {bucket!r} already exists")
        return
    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status != 404:
            raise

    client.create_bucket(Bucket=bucket)
    print(f"created bucket {bucket!r}")


if __name__ == "__main__":
    main()

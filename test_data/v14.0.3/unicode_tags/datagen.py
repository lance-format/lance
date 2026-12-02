# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Generate a dataset with both historical S3 spellings of one tag.

Run with uv run --no-project --with pylance==14.0.3 --with 'moto[server]' datagen.py
"""

from pathlib import Path

import boto3
import lance
import pyarrow as pa
from moto.server import ThreadedMotoServer

assert lance.__version__ == "14.0.3", lance.__version__

server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
server.start()
try:
    host, port = server.get_host_and_port()
    endpoint = f"http://{host}:{port}"
    options = {
        "aws_endpoint": endpoint,
        "aws_region": "us-east-1",
        "allow_http": "true",
        "aws_access_key_id": "test",
        "aws_secret_access_key": "test",
    }
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    bucket = "tag-fixture"
    client.create_bucket(Bucket=bucket)
    uri = f"s3://{bucket}/tags.lance"
    table = pa.table({"id": [1]})
    for mode in ("create", "append", "append"):
        dataset = lance.write_dataset(table, uri, mode=mode, storage_options=options)
    dataset.tags.create("release", 3)
    for adapter, version in [("false", 1), ("true", 2)]:
        dataset = lance.dataset(uri, storage_options={**options, "use_opendal": adapter})
        dataset.tags.create("é", version)

    root = Path(__file__).parent
    (root / "tags.lance").mkdir()
    for obj in client.list_objects_v2(Bucket=bucket)["Contents"]:
        key = obj["Key"]
        target = root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(client.get_object(Bucket=bucket, Key=key)["Body"].read())
finally:
    server.stop()

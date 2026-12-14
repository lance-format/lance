# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import datagen
import pyarrow as pa


def test_video_batches(monkeypatch):
    def download(video_id, output_dir):
        if video_id == "missing":
            return None
        path = output_dir / "sample.mp4"
        path.write_bytes(b"\x00\xff" + video_id.encode())
        return path

    monkeypatch.setattr(datagen, "download_youtube", download)
    metadata = pa.table({"video_id": ["missing", "sample"]})
    (batch,) = datagen.transform_clip(metadata)
    assert batch.schema == datagen.SCHEMA
    assert batch["video"].type == pa.large_binary()
    assert batch["video"].to_pylist() == [b"\x00\xffsample"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import json
import shutil
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance._dataset.index import VectorIndexReader
from lance.indices import PartitionArtifactBuilder


def _encoded_batch(
    row_ids: list[int],
    part_ids: list[int],
    codes: list[int],
    code_width: int,
    *,
    part_type: pa.DataType = pa.uint32(),
    nullable_list: bool = False,
    nullable_item: bool = False,
) -> pa.RecordBatch:
    code_values = pa.array(codes, type=pa.uint8())
    if nullable_item and codes:
        code_values = pa.array([None, *codes[1:]], type=pa.uint8())
    code_list = pa.FixedSizeListArray.from_arrays(code_values, code_width)
    if nullable_list and row_ids:
        code_list = pa.array([None, *code_list.to_pylist()[1:]], type=code_list.type)
    return pa.record_batch(
        {
            "_rowid": pa.array(row_ids, type=pa.uint64()),
            "__ivf_part_id": pa.array(part_ids, type=part_type),
            "__pq_code": code_list,
        }
    )


def _write_shared_dataset(path: Path, *, enable_stable_row_ids: bool):
    app_ids = [0, 1, 4, 5, 2, 3, 6]
    vectors_by_id = {
        0: [1.25, 0.0, 5.25, 0.0],
        1: [5.25, 0.0, 1.25, 0.0],
        2: [2.25, 0.0, 7.25, 0.0],
        3: [7.25, 0.0, 2.25, 0.0],
        4: None,
        5: [float("nan"), 0.0, 1.0, 0.0],
        6: [3.0, 0.0, 4.0, 0.0],
    }
    vectors = pa.array(
        [vectors_by_id[app_id] for app_id in app_ids],
        type=pa.list_(pa.float32(), 4),
    )
    table = pa.table({"id": pa.array(app_ids, type=pa.int32()), "vector": vectors})
    dataset = lance.write_dataset(
        table,
        str(path),
        max_rows_per_file=4,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    assert len(dataset.get_fragments()) == 2
    dataset.delete("id = 6")
    rows = dataset.scanner(columns=["id"], with_row_id=True).to_table()
    row_id_by_app_id = dict(zip(rows["id"].to_pylist(), rows["_rowid"].to_pylist()))
    return dataset, row_id_by_app_id


def _shared_model(num_bits: int):
    # First two centroids tie so placement proves the artifact drove assignment.
    centroids = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [100.0, 100.0, 100.0, 100.0]],
        dtype=np.float32,
    )
    num_codewords = 1 << num_bits
    entries = np.array([[j, 0.0] for j in range(num_codewords)], dtype=np.float32)
    codebook = np.stack([entries, entries], axis=0)
    return centroids, codebook


def _shared_codes(num_bits: int) -> tuple[int, list[list[int]]]:
    if num_bits == 4:
        return 1, [[0x51], [0x15], [0x72], [0x27]]
    return 2, [[1, 5], [5, 1], [2, 7], [7, 2]]


def _build_shared_artifact(
    artifact_dir: Path,
    row_id_by_app_id: dict[int, int],
    num_bits: int,
    *,
    num_partitions: int = 3,
    total_loss: float | None = 0.5,
) -> list[str]:
    width, per_row_codes = _shared_codes(num_bits)
    part_ids = [1, 0, 1, 0]
    first = _encoded_batch(
        [row_id_by_app_id[0], row_id_by_app_id[1]],
        part_ids[:2],
        per_row_codes[0] + per_row_codes[1],
        width,
    )
    second = _encoded_batch(
        [row_id_by_app_id[2], row_id_by_app_id[3]],
        part_ids[2:],
        per_row_codes[2] + per_row_codes[3],
        width,
    )
    with PartitionArtifactBuilder(str(artifact_dir), num_partitions, width) as writer:
        writer.append_batch(first)
        writer.append_batch(second)
        return writer.finish("metadata.json", total_loss)


@pytest.mark.parametrize("num_bits", [4, 8])
def test_partition_artifact_roundtrip_and_search(tmp_path: Path, num_bits: int):
    ds_dir = tmp_path / f"ds_{num_bits}"
    artifact_dir = tmp_path / f"artifact_{num_bits}"
    dataset, row_id_by_app_id = _write_shared_dataset(
        ds_dir, enable_stable_row_ids=(num_bits == 4)
    )
    files = _build_shared_artifact(artifact_dir, row_id_by_app_id, num_bits)
    assert files == [
        "manifest.json",
        "partitions/bucket-00000.lance",
        "partitions/bucket-00001.lance",
    ]
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata_file"] == "metadata.json"
    assert manifest["total_loss"] == pytest.approx(0.5)
    assert [p["num_rows"] for p in manifest["partitions"]] == [2, 2, 0]

    centroids, codebook = _shared_model(num_bits)
    dataset.create_index(
        "vector",
        "IVF_PQ",
        metric="L2",
        num_partitions=3,
        num_sub_vectors=2,
        num_bits=num_bits,
        ivf_centroids=centroids,
        pq_codebook=codebook,
        precomputed_partition_artifact_uri=str(artifact_dir),
        retrain=False,
    )
    shutil.rmtree(artifact_dir)

    reopened = lance.dataset(str(ds_dir))
    query = np.array([2.0, 0.0, 7.0, 0.0], dtype=np.float32)
    indexed = reopened.scanner(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 2,
            "minimum_nprobes": 3,
            "maximum_nprobes": 3,
            "use_index": True,
            "refine_factor": None,
        },
        fast_search=True,
    ).to_table()
    indexed_ids = indexed["id"].to_pylist()
    assert indexed_ids[0] == 2
    assert indexed["_distance"].to_pylist()[0] == pytest.approx(0.0)

    exact = reopened.scanner(
        columns=["id"],
        filter="id < 4",
        nearest={
            "column": "vector",
            "q": query,
            "k": 2,
            "use_index": False,
        },
        fast_search=False,
    ).to_table()
    exact_ids = exact["id"].to_pylist()
    assert exact["_distance"].to_pylist()[0] > 0.0
    assert len(set(indexed_ids) & set(exact_ids)) / 2 >= 0.5

    all_four = reopened.scanner(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 4,
            "minimum_nprobes": 3,
            "maximum_nprobes": 3,
            "use_index": True,
            "refine_factor": None,
        },
        fast_search=True,
    ).to_table()
    assert sorted(all_four["id"].to_pylist()) == [0, 1, 2, 3]

    reader = VectorIndexReader(reopened, "vector_idx")
    assert reader.num_partitions() == 3
    segment = reopened.describe_indices()[0].segments[0]
    expected = [
        [row_id_by_app_id[1], row_id_by_app_id[3]],
        [row_id_by_app_id[0], row_id_by_app_id[2]],
        [],
    ]
    for part_id, expected_ids in enumerate(expected):
        part = reader.read_partition(part_id)
        assert part.column(0).to_pylist() == expected_ids
        assert reader.read_partition(part_id, segment_uuid=segment.uuid).equals(part)


def test_partition_artifact_validation_and_retry(tmp_path: Path):
    artifact_dir = tmp_path / "artifact"
    with pytest.raises(ValueError):
        PartitionArtifactBuilder("", 3, 1)
    with pytest.raises(TypeError):
        PartitionArtifactBuilder(str(artifact_dir), True, 1)
    with pytest.raises(TypeError):
        PartitionArtifactBuilder(str(artifact_dir), 3, False)
    with pytest.raises(ValueError):
        PartitionArtifactBuilder(str(artifact_dir), 0, 1)
    with pytest.raises(ValueError):
        PartitionArtifactBuilder(str(artifact_dir), 3, 0)
    with pytest.raises(ValueError):
        PartitionArtifactBuilder(str(artifact_dir), 3, 1, flush_workers=0)
    with pytest.raises(TypeError):
        PartitionArtifactBuilder(str(artifact_dir), 3, 1, flush_workers=True)

    with PartitionArtifactBuilder(str(artifact_dir), 3, 1) as writer:
        # Empty properly typed batch is accepted.
        writer.append_batch(_encoded_batch([], [], [], 1))
        # Valid first row and out-of-range partition on last row must be rejected.
        with pytest.raises(ValueError, match="partition|__ivf_part_id"):
            writer.append_batch(_encoded_batch([10, 11], [0, 3], [1, 2], 1))
        # Retry with corrected batch succeeds.
        writer.append_batch(_encoded_batch([10, 11], [0, 1], [1, 2], 1))
        with pytest.raises(ValueError):
            writer.finish("metadata.json", float("nan"))
        files = writer.finish("metadata.json", 0.25)

    assert files[0] == "manifest.json"
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_loss"] == pytest.approx(0.25)
    assert [p["num_rows"] for p in manifest["partitions"]] == [1, 1, 0]

    absent_loss_dir = tmp_path / "absent_loss"
    with PartitionArtifactBuilder(str(absent_loss_dir), 2, 1) as writer:
        writer.finish("metadata.json")
    absent_manifest = json.loads(
        (absent_loss_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert absent_manifest["total_loss"] is None


@pytest.mark.parametrize(
    ("code_width", "part_type", "nullable_list", "nullable_item"),
    [
        (2, pa.uint32(), False, False),
        (1, pa.int32(), False, False),
        (1, pa.uint32(), True, False),
        (1, pa.uint32(), False, True),
    ],
)
def test_partition_artifact_rejects_bad_batches(
    tmp_path: Path,
    code_width: int,
    part_type: pa.DataType,
    nullable_list: bool,
    nullable_item: bool,
):
    with PartitionArtifactBuilder(str(tmp_path / "bad"), 3, 1) as writer:
        batch = _encoded_batch(
            [1],
            [0],
            [0x12] * code_width,
            code_width,
            part_type=part_type,
            nullable_list=nullable_list,
            nullable_item=nullable_item,
        )
        with pytest.raises(ValueError):
            writer.append_batch(batch)


def test_partition_artifact_lifecycle_and_failures(tmp_path: Path):
    abandoned_dir = tmp_path / "abandoned"
    with pytest.raises(RuntimeError, match="boom"):
        with PartitionArtifactBuilder(str(abandoned_dir), 2, 1) as writer:
            writer.append_batch(_encoded_batch([1], [0], [1], 1))
            raise RuntimeError("boom")
    assert not (abandoned_dir / "manifest.json").exists()

    closed_dir = tmp_path / "closed"
    writer = PartitionArtifactBuilder(str(closed_dir), 2, 1)
    writer.close()
    writer.close()
    with pytest.raises(RuntimeError):
        writer.append_batch(_encoded_batch([1], [0], [1], 1))
    with pytest.raises(RuntimeError):
        writer.finish("metadata.json")

    finished_dir = tmp_path / "finished"
    writer = PartitionArtifactBuilder(str(finished_dir), 2, 1)
    writer.append_batch(_encoded_batch([1], [0], [1], 1))
    writer.finish("metadata.json")
    with pytest.raises(RuntimeError):
        writer.finish("metadata.json")
    with pytest.raises(RuntimeError):
        writer.append_batch(_encoded_batch([2], [1], [2], 1))

    # Existing manifest must fail a second writer without mutating bytes.
    manifest_bytes = (finished_dir / "manifest.json").read_bytes()
    with pytest.raises((OSError, ValueError)):
        with PartitionArtifactBuilder(str(finished_dir), 2, 1) as second:
            second.append_batch(_encoded_batch([3], [0], [3], 1))
            second.finish("other.json")
    assert (finished_dir / "manifest.json").read_bytes() == manifest_bytes

    # Regular file at partitions/ causes bucket write IO failure and no manifest.
    blocked_dir = tmp_path / "blocked"
    blocked_dir.mkdir()
    (blocked_dir / "partitions").write_bytes(b"")
    with PartitionArtifactBuilder(str(blocked_dir), 2, 1) as writer:
        writer.append_batch(_encoded_batch([10], [0], [1], 1))
        with pytest.raises(OSError):
            writer.finish("metadata.json")
        with pytest.raises(ValueError, match="already finished or failed"):
            writer.finish("metadata.json")
    assert not (blocked_dir / "manifest.json").exists()


def test_partition_artifact_finalization_rejections(tmp_path: Path):
    ds_dir = tmp_path / "ds"
    dataset, row_id_by_app_id = _write_shared_dataset(
        ds_dir, enable_stable_row_ids=False
    )
    base_version = dataset.version
    base_indices = dataset.describe_indices()
    centroids, codebook = _shared_model(8)

    three_dir = tmp_path / "three"
    _build_shared_artifact(three_dir, row_id_by_app_id, 8, num_partitions=3)
    two_dir = tmp_path / "two"
    _build_shared_artifact(two_dir, row_id_by_app_id, 8, num_partitions=2)

    bad_cases = [
        (
            {"precomputed_partition_artifact_uri": str(three_dir), "pq_codebook": None},
            (
                r"precomputed_partition_artifact_uri requires "
                r"the PQ codebook used to encode it"
            ),
        ),
        (
            {"precomputed_partition_artifact_uri": str(three_dir), "retrain": True},
            r"precomputed_partition_artifact_uri cannot be used with retrain=true",
        ),
        (
            {
                "precomputed_partition_artifact_uri": str(three_dir),
                "precomputed_partitions_file": str(tmp_path / "parts.lance"),
            },
            (
                r"precomputed_partitions_file and "
                r"precomputed_partition_artifact_uri are mutually exclusive"
            ),
        ),
        (
            {"precomputed_partition_artifact_uri": str(two_dir)},
            r"partition artifact has 2 partitions, expected 3 IVF centroids",
        ),
    ]
    for overrides, expected_pattern in bad_cases:
        kwargs = {
            "metric": "L2",
            "num_partitions": 3,
            "num_sub_vectors": 2,
            "num_bits": 8,
            "ivf_centroids": centroids,
            "pq_codebook": codebook,
            "retrain": False,
            **overrides,
        }
        with pytest.raises(ValueError, match=expected_pattern):
            dataset.create_index("vector", "IVF_PQ", **kwargs)
        reopened = lance.dataset(str(ds_dir))
        assert reopened.version == base_version
        assert reopened.describe_indices() == base_indices


def test_partition_artifact_multivector_grouped(tmp_path: Path):
    ds_dir = tmp_path / "mv_ds"
    artifact_dir = tmp_path / "mv_artifact"
    num_partitions = 257

    vectors = pa.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            None,
            [],
            [None],
        ],
        type=pa.list_(pa.list_(pa.float32(), 2)),
    )
    table = pa.table({"id": pa.array([0, 1, 2, 3], type=pa.int32()), "vector": vectors})
    dataset = lance.write_dataset(table, str(ds_dir))
    rows = dataset.scanner(columns=["id"], with_row_id=True).to_table()
    row_id = dict(zip(rows["id"].to_pylist(), rows["_rowid"].to_pylist()))[0]

    with PartitionArtifactBuilder(
        str(artifact_dir),
        num_partitions,
        2,
        flush_workers=1,
        grouped_partitions=True,
    ) as writer:
        writer.append_batch(_encoded_batch([row_id, row_id], [0, 1], [0, 0, 0, 0], 2))
        files = writer.finish("metadata.json")
    assert len(files) == 2
    assert files[0] == "manifest.json"

    centroids = np.tile(np.array([1.0, 0.0], dtype=np.float32), (num_partitions, 1))
    centroids[1] = np.array([0.0, 1.0], dtype=np.float32)
    codebook = np.zeros((2, 256, 1), dtype=np.float32)
    dataset.create_index(
        "vector",
        "IVF_PQ",
        metric="cosine",
        num_partitions=num_partitions,
        num_sub_vectors=2,
        num_bits=8,
        ivf_centroids=centroids,
        pq_codebook=codebook,
        precomputed_partition_artifact_uri=str(artifact_dir),
        retrain=False,
    )
    reopened = lance.dataset(str(ds_dir))
    reader = VectorIndexReader(reopened, "vector_idx")
    assert reader.num_partitions() == num_partitions
    assert reader.read_partition(0).column(0).to_pylist() == [row_id]
    assert reader.read_partition(1).column(0).to_pylist() == [row_id]
    assert reader.read_partition(2).column(0).to_pylist() == []

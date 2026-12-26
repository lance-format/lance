# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest
from compat.venv_manager import VenvFactory


def test_legacy_string_encoding():
    dataset_dir = (
        Path(__file__).parent / "historical_datasets" / "0.13.0_string_encoding.lance"
    )
    tab = lance.dataset(dataset_dir).to_table()
    assert tab.num_rows == 3


@pytest.fixture(scope="module")
def v15_writer(tmp_path_factory):
    factory = VenvFactory(tmp_path_factory.mktemp("v15_writer"))
    try:
        yield factory.get_venv("15.0.0")
    finally:
        factory.cleanup_all()


class _RowAddressIndexWriter:
    def __init__(self, path, operation):
        self.path = path
        self.operation = operation

    def write(self):
        ds = lance.dataset(self.path)
        version = ds.version
        assert ds.to_table(columns=["id"]).num_rows == 32
        with pytest.raises(OSError, match="cannot be written by this version"):
            if self.operation == "compact":
                ds.optimize.compact_files(target_rows_per_fragment=32)
            else:
                ds.update({"other": "other + 1"}, where="id < 8")
        assert lance.dataset(self.path).version == version


@pytest.mark.compat
@pytest.mark.parametrize("index_type", ["INVERTED", "IVF_FLAT"])
@pytest.mark.parametrize("operation", ["compact", "update"])
def test_row_address_index_refuses_v15_writer(
    tmp_path, v15_writer, index_type, operation
):
    vectors = np.random.default_rng(42).random((32, 4)).astype(np.float32)
    data = pa.table(
        {
            "id": range(32),
            "other": [0] * 32,
            "text": ["hello world"] * 32,
            "vector": pa.FixedSizeListArray.from_arrays(vectors.ravel(), 4),
        }
    )
    ds = lance.write_dataset(
        data,
        tmp_path / "data.lance",
        enable_stable_row_ids=True,
        max_rows_per_file=8,
        data_storage_version="2.1",
    )
    if index_type == "INVERTED":
        ds.create_scalar_index("text", "INVERTED")
    else:
        ds.update_config({"lance.vector_index.row_addr_domain": "true"})
        ds.create_index("vector", "IVF_FLAT", num_partitions=1)
    assert len(ds.get_fragments()) == 4
    assert ds.describe_indices()[0].segments[0].index_version == 4
    # Isolate this fence from unrelated features that would also refuse v15.
    assert ds.manifest_info().writer_feature_flags & ~((1 << 23) - 1) == 1 << 27
    original_version = ds.version

    v15_writer.execute_method(_RowAddressIndexWriter(ds.uri, operation), "write")

    ds = lance.dataset(ds.uri, session=lance.Session())
    assert ds.version == original_version
    assert ds.to_table().equals(data)
    if operation == "compact":
        ds.optimize.compact_files(target_rows_per_fragment=32)
        assert len(ds.get_fragments()) == 1
    else:
        ds.update({"other": "other + 1"}, where="id < 8")
    assert ds.manifest_info().writer_feature_flags & (1 << 27)
    if index_type == "INVERTED":
        hits = ds.to_table(columns=["id"], full_text_query="hello")
        assert sorted(hits["id"].to_pylist()) == list(range(32))
    else:
        nearest = {"column": "vector", "q": vectors[7], "k": 3, "nprobes": 1}
        hits = ds.to_table(columns=["id"], nearest=nearest)["id"].to_pylist()
        exact = ds.to_table(columns=["id"], nearest={**nearest, "use_index": False})[
            "id"
        ].to_pylist()
        assert hits == exact
        assert hits[0] == 7

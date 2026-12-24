# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import lance
import pyarrow as pa
import pytest


@pytest.fixture
def table():
    return pa.table({"id": [1, 2, 3]})


@pytest.mark.parametrize(
    "options, features, file_version, min_lance_version",
    [
        ({"edition": "14"}, "14", "2.1", "14.0"),
        ({"edition": "16"}, "16", "2.2", "16.0"),
        (
            {"edition": "16", "features": ["stable_row_ids"]},
            "16 +stable_row_ids",
            "2.2",
            "16.0",
        ),
        ({"features": ["object_metadata"]}, "14 +object_metadata", "2.2", None),
        ({"edition": "16", "data_storage_version": "2.1"}, "16", "2.1", "16.0"),
    ],
)
def test_create(tmp_path, table, options, features, file_version, min_lance_version):
    lance.write_dataset(table, tmp_path, **options)
    dataset = lance.dataset(tmp_path)
    assert dataset.features == features
    assert dataset.data_storage_version == file_version
    if min_lance_version is not None:
        assert dataset.min_lance_version == min_lance_version
    assert dataset.to_table() == table


def test_create_with_unknown_names(tmp_path, table):
    with pytest.raises(ValueError, match="Unknown feature 'row_lineage_v2'"):
        lance.write_dataset(table, tmp_path / "f", features=["row_lineage_v2"])
    with pytest.raises(ValueError, match="edition '99'"):
        lance.write_dataset(table, tmp_path / "e", edition="99")
    assert list(tmp_path.iterdir()) == []


def test_append_does_not_change_features(tmp_path, table):
    lance.write_dataset(table, tmp_path, edition="14")
    with pytest.raises(ValueError, match="update_features"):
        lance.write_dataset(table, tmp_path, mode="append", edition="16")
    dataset = lance.write_dataset(table, tmp_path, mode="append")
    assert dataset.features == "14"
    assert dataset.count_rows() == 6


def test_update_features(tmp_path, table):
    dataset = lance.write_dataset(table, tmp_path, edition="14")
    dataset.update_features(edition="16", enable=["stable_row_ids"])
    assert dataset.features == "16 +stable_row_ids"
    assert dataset.has_stable_row_ids
    # Moving to an edition leaves the files alone.
    assert dataset.data_storage_version == "2.1"
    assert lance.dataset(tmp_path).features == "16 +stable_row_ids"

    version = dataset.version
    dataset.update_features(edition="16")
    assert dataset.version == version

    with pytest.raises(ValueError, match="stable_row_ids"):
        dataset.update_features(disable=["stable_row_ids"])
    assert dataset.version == version


def test_mixed_file_versions_are_opt_in(tmp_path, table):
    dataset = lance.write_dataset(table, tmp_path, edition="14")
    append = {"mode": "append", "data_storage_version": "2.2"}
    with pytest.raises(ValueError, match="needs feature mixed_data_file_versions"):
        lance.write_dataset(table, tmp_path, **append)

    dataset.update_features(enable=["mixed_data_file_versions"])
    assert lance.write_dataset(table, tmp_path, **append).count_rows() == 6

    with pytest.raises(ValueError, match="mixed_data_file_versions"):
        lance.dataset(tmp_path).update_features(disable=["mixed_data_file_versions"])

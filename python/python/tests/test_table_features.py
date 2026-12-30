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
        ({}, "no edition", "2.2", "1.0"),
        ({"edition": "17"}, "17", "2.2", "17.0"),
        (
            {"edition": "17", "features": ["stable_row_ids"]},
            "17 +stable_row_ids",
            "2.2",
            "17.0",
        ),
        (
            {"features": ["object_metadata"]},
            "no edition +object_metadata +pinned_features",
            "2.2",
            "17.0",
        ),
        ({"edition": "17", "data_storage_version": "2.1"}, "17", "2.1", "17.0"),
    ],
)
def test_create(tmp_path, table, options, features, file_version, min_lance_version):
    lance.write_dataset(table, tmp_path, **options)
    dataset = lance.dataset(tmp_path)
    assert str(dataset.features) == features
    assert dataset.data_storage_version == file_version
    assert dataset.features.min_lance_version == min_lance_version
    assert dataset.to_table() == table


def test_feature_set(tmp_path, table):
    dataset = lance.write_dataset(table, tmp_path, features=["object_metadata"])
    features = dataset.features
    assert features.edition is None
    assert sorted(features.names) == ["object_metadata", "pinned_features"]
    assert (
        repr(features) == "<FeatureSet: no edition +object_metadata +pinned_features>"
    )

    dataset.update_features(edition="17")
    assert dataset.features.edition == "17"
    assert set(features.names) < set(dataset.features.names)
    assert dataset.features != features
    assert dataset.features == lance.dataset(tmp_path).features


def test_create_with_unknown_names(tmp_path, table):
    with pytest.raises(ValueError, match="Unknown feature 'row_lineage_v2'"):
        lance.write_dataset(table, tmp_path / "f", features=["row_lineage_v2"])
    with pytest.raises(ValueError, match="edition '99'"):
        lance.write_dataset(table, tmp_path / "e", edition="99")
    assert list(tmp_path.iterdir()) == []


def test_append_does_not_change_features(tmp_path, table):
    lance.write_dataset(table, tmp_path)
    with pytest.raises(OSError, match="update_features"):
        lance.write_dataset(table, tmp_path, mode="append", edition="17")
    dataset = lance.write_dataset(table, tmp_path, mode="append")
    assert str(dataset.features) == "no edition"
    assert dataset.count_rows() == 6


def test_update_features(tmp_path, table):
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="2.1")
    dataset.update_features(edition="17", enable=["stable_row_ids"])
    assert str(dataset.features) == "17 +stable_row_ids"
    assert dataset.has_stable_row_ids
    # Only new files get the version of the edition.
    assert dataset.data_storage_version == "2.2"
    files = [
        file for fragment in dataset.get_fragments() for file in fragment.data_files()
    ]
    assert [file.file_minor_version for file in files] == [1]
    assert str(lance.dataset(tmp_path).features) == "17 +stable_row_ids"

    version = dataset.version
    dataset.update_features(edition="17")
    assert dataset.version == version

    with pytest.raises(ValueError, match="stable_row_ids"):
        dataset.update_features(disable=["stable_row_ids"])
    assert dataset.version == version


def test_mixed_file_versions_are_opt_in(tmp_path, table):
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="2.1")
    append = {"mode": "append", "data_storage_version": "2.2"}
    with pytest.raises(OSError, match="needs feature mixed_data_file_versions"):
        lance.write_dataset(table, tmp_path, **append)

    dataset.update_features(enable=["mixed_data_file_versions"])
    assert lance.write_dataset(table, tmp_path, **append).count_rows() == 6

    with pytest.raises(ValueError, match="mixed_data_file_versions"):
        lance.dataset(tmp_path).update_features(disable=["mixed_data_file_versions"])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Python entry points for persisted column groups and multi-bucket writes."""

import os
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance import (
    ColumnGroupSpec,
    CreateColumnGroupSpec,
    DatasetBasePath,
    RegroupColumnGroupsRequest,
    RegroupGroup,
)


def _require_unstable_column_groups() -> None:
    if os.environ.get("LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST") != "1":
        pytest.skip("column-group manifests are an unstable feature")


def test_write_dataset_default_has_no_column_groups(tmp_path):
    table = pa.table({"a": range(4)})
    dataset = lance.write_dataset(table, tmp_path / "plain.lance")
    assert dataset.list_column_groups() == []


def test_write_dataset_column_groups_auto(tmp_path):
    _require_unstable_column_groups()
    table = pa.table({f"c{i}": list(range(4)) for i in range(16)})
    dataset = lance.write_dataset(table, tmp_path / "auto.lance", column_groups="auto")
    groups = dataset.list_column_groups()
    assert groups
    assert all(group["base_id"] is None for group in groups)
    assert dataset.to_table() == table


def test_write_dataset_column_groups_with_reader_and_bases(tmp_path):
    _require_unstable_column_groups()
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    base1.mkdir()
    base2.mkdir()
    uri = str(tmp_path / "grouped.lance")
    table = pa.table(
        {
            "id": list(range(16)),
            "a": [i * 2 for i in range(16)],
            "b": [i * 3 for i in range(16)],
        }
    )
    dataset = lance.write_dataset(
        table,
        uri,
        max_rows_per_file=8,
        column_groups=2,
        initial_bases=[
            DatasetBasePath(str(base1), name="base1", id=1),
            DatasetBasePath(str(base2), name="base2", id=2),
        ],
    )
    initial_groups = dataset.list_column_groups()
    assert len(initial_groups) == 2
    assert all(group["base_id"] is None for group in initial_groups)

    dataset.add_columns_with_groups(
        {"tl_sql": "a * 10"},
        "traffic_light",
        "v1",
        mode="new_generation",
        base_id=1,
    )

    external = pa.table(
        {
            "tl_ext_a": [i % 2 for i in range(16)],
            "tl_ext_b": [i % 5 for i in range(16)],
        }
    )
    dataset.add_columns_with_groups(
        external.to_reader(),
        "external_labels",
        "v1",
        mode="new_generation",
        columns=["tl_ext_a", "tl_ext_b"],
        base_id=2,
    )

    named = {
        group["name"]: group
        for group in dataset.list_column_groups()
        if group["name"] is not None
    }
    assert set(named) == {"traffic_light", "external_labels"}
    assert named["traffic_light"]["base_id"] == 1
    assert named["traffic_light"]["field_names"] == ["tl_sql"]
    assert named["external_labels"]["base_id"] == 2
    assert set(named["external_labels"]["field_names"]) == {
        "tl_ext_a",
        "tl_ext_b",
    }

    values = dataset.to_table().to_pydict()
    assert values["id"] == list(range(16))
    assert values["tl_sql"] == [i * 20 for i in range(16)]
    assert values["tl_ext_a"] == [i % 2 for i in range(16)]
    assert values["tl_ext_b"] == [i % 5 for i in range(16)]

    before_move = dataset.version
    dataset.move_column_group("traffic_light", "v1", 2)
    moved = {
        group["name"]: group
        for group in dataset.list_column_groups()
        if group["name"] is not None
    }
    assert moved["traffic_light"]["base_id"] == 2
    historical = dataset.checkout_version(before_move)
    historical_groups = {
        group["name"]: group
        for group in historical.list_column_groups()
        if group["name"] is not None
    }
    assert historical_groups["traffic_light"]["base_id"] == 1
    assert dataset.to_table().to_pydict()["tl_sql"] == [i * 20 for i in range(16)]

    reopened = lance.dataset(uri)
    reopened_groups = {
        group["name"]: group
        for group in reopened.list_column_groups()
        if group["name"] is not None
    }
    assert reopened_groups["traffic_light"]["base_id"] == 2
    assert reopened.to_table() == dataset.to_table()


def test_write_dataset_grouped_overwrite_requires_explicit_specs(tmp_path):
    _require_unstable_column_groups()
    initial = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    replacement = pa.table({f"c{i}": list(range(8, 16)) for i in range(4)})
    uri = str(tmp_path / "overwrite.lance")
    created = lance.write_dataset(initial, uri, column_groups=2, max_rows_per_file=4)
    groups = created.list_column_groups()
    created.create_group_index(groups[0]["group_id"], "c0", "BTREE", name="c0_idx")
    assert [desc.name for desc in created.describe_indices()] == ["c0_idx"]
    before = created.version

    # A grouped overwrite never clears or re-creates the layout implicitly.
    # Native write errors surface as OSError (the historical write path maps
    # Lance errors to PyIOError), even when the root cause is invalid input.
    with pytest.raises(OSError, match="column_group_specs"):
        lance.write_dataset(replacement, uri, mode="overwrite", max_rows_per_file=4)
    # The legacy regroup flag is rejected with a pointer to the explicit API.
    with pytest.raises(OSError, match="automatic regrouping"):
        lance.write_dataset(
            replacement,
            uri,
            mode="overwrite",
            max_rows_per_file=4,
            column_group_specs=[
                CreateColumnGroupSpec(columns=["c0", "c1"], name="a", version="v1"),
                CreateColumnGroupSpec(columns=["c2", "c3"]),
            ],
            regroup_column_groups=True,
        )
    # The legacy flag is also rejected on a grouped append.
    with pytest.raises(OSError, match="RegroupColumnGroupsRequest"):
        lance.write_dataset(replacement, uri, mode="append", regroup_column_groups=True)
    # Rejected writes publish nothing.
    unchanged = lance.dataset(uri)
    assert unchanged.version == before
    assert [desc.name for desc in unchanged.describe_indices()] == ["c0_idx"]

    overwritten = lance.write_dataset(
        replacement,
        uri,
        mode="overwrite",
        column_group_specs=[
            CreateColumnGroupSpec(columns=["c0", "c1"], name="a", version="v1"),
            CreateColumnGroupSpec(columns=["c2", "c3"]),
        ],
        max_rows_per_file=4,
    )
    assert overwritten.version == before + 1
    final_groups = overwritten.list_column_groups()
    assert sorted(group["field_names"] for group in final_groups) == [
        ["c0", "c1"],
        ["c2", "c3"],
    ]
    named = {g["name"]: g for g in final_groups if g["name"] is not None}
    assert set(named) == {"a"}
    assert named["a"]["field_names"] == ["c0", "c1"]
    assert all(
        len(fragment.data_files()) == 2 for fragment in overwritten.get_fragments()
    )
    assert overwritten.to_table().to_pydict() == replacement.to_pydict()
    # The overwrite resets the table, so previous groups and indices are gone.
    assert overwritten.describe_indices() == []


def test_write_dataset_plain_overwrite_unchanged(tmp_path):
    initial = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    replacement = pa.table({f"c{i}": list(range(8, 16)) for i in range(4)})
    uri = str(tmp_path / "plain_overwrite.lance")
    created = lance.write_dataset(initial, uri, max_rows_per_file=4)
    overwritten = lance.write_dataset(
        replacement, uri, mode="overwrite", max_rows_per_file=4
    )
    assert overwritten.version == created.version + 1
    assert overwritten.list_column_groups() == []
    assert all(
        len(fragment.data_files()) == 1 for fragment in overwritten.get_fragments()
    )
    assert overwritten.to_table().to_pydict() == replacement.to_pydict()

    # A plain table rejects explicit group specs on overwrite.
    with pytest.raises(OSError, match="column_group_specs"):
        lance.write_dataset(
            replacement,
            uri,
            mode="overwrite",
            column_group_specs=[
                CreateColumnGroupSpec(columns=["c0", "c1", "c2", "c3"])
            ],
        )
    # The legacy regroup flag is ignored on a plain table and never activates
    # grouping implicitly.
    appended = lance.write_dataset(
        replacement, uri, mode="append", regroup_column_groups=True, max_rows_per_file=4
    )
    assert appended.list_column_groups() == []
    assert appended.to_table().num_rows == 16


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, ValueError),
        (-1, ValueError),
        ("bogus", ValueError),
        ("fixed:0", ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ],
)
def test_write_dataset_rejects_invalid_column_groups(tmp_path, value, error):
    table = pa.table({"a": range(4)})
    with pytest.raises(error, match="column_groups"):
        lance.write_dataset(table, tmp_path / "invalid.lance", column_groups=value)


def test_add_columns_with_group_specs_sql_and_bases(tmp_path):
    _require_unstable_column_groups()
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    base1.mkdir()
    base2.mkdir()
    uri = str(tmp_path / "multi_group.lance")
    dataset = lance.write_dataset(
        pa.table({"id": list(range(8)), "a": list(range(8)), "b": list(range(8))}),
        uri,
        column_groups=2,
        initial_bases=[
            DatasetBasePath(str(base1), name="base1", id=1),
            DatasetBasePath(str(base2), name="base2", id=2),
        ],
    )
    dataset.add_columns_with_group_specs(
        {
            "a1": "a + 1",
            "a2": "a + 2",
            "b1": "b + 1",
            "b2": "b + 2",
            "rest": "id + 100",
        },
        [
            ColumnGroupSpec(
                name="group_a",
                version="v1",
                columns=["a1", "a2"],
                mode="new_generation",
                base_id=1,
            ),
            {
                "name": "group_b",
                "version": "v1",
                "columns": ["b1", "b2"],
                "mode": "new_generation",
                "base_id": 2,
            },
            ColumnGroupSpec(
                name="group_rest",
                version="v1",
                columns=["rest"],
                mode="new_generation",
            ),
        ],
    )
    named = {
        group["name"]: group
        for group in dataset.list_column_groups()
        if group["name"] is not None
    }
    assert set(named) == {"group_a", "group_b", "group_rest"}
    assert named["group_a"]["base_id"] == 1
    assert set(named["group_a"]["field_names"]) == {"a1", "a2"}
    assert named["group_b"]["base_id"] == 2
    assert set(named["group_b"]["field_names"]) == {"b1", "b2"}
    assert named["group_rest"]["base_id"] is None
    assert named["group_rest"]["field_names"] == ["rest"]
    assert dataset.schema.names[-5:] == ["a1", "a2", "b1", "b2", "rest"]
    values = dataset.to_table().to_pydict()
    assert values["a1"] == [i + 1 for i in range(8)]
    assert values["a2"] == [i + 2 for i in range(8)]
    assert values["b1"] == [i + 1 for i in range(8)]
    assert values["b2"] == [i + 2 for i in range(8)]
    assert values["rest"] == [i + 100 for i in range(8)]


def test_add_columns_with_group_specs_rejects_invalid_specs(tmp_path):
    _require_unstable_column_groups()
    dataset = lance.write_dataset(
        pa.table({"id": list(range(8))}),
        tmp_path / "invalid_specs.lance",
        column_groups=1,
    )
    version = dataset.version
    invalid_specs = [
        ([], ValueError, "must not be empty"),
        ([{"name": "g", "version": "v1"}], ValueError, "columns"),
        (
            [{"name": "g", "version": "v1", "columns": "id"}],
            TypeError,
            "sequence",
        ),
        (
            [{"name": "g", "version": "v1", "columns": ["id"], "bogus": 1}],
            ValueError,
            "unknown",
        ),
        (
            [
                {
                    "name": "g",
                    "version": "v1",
                    "columns": ["id"],
                    "base_id": True,
                }
            ],
            TypeError,
            "base_id",
        ),
        (
            ColumnGroupSpec(name="g", version="v1", columns=["id"]),
            TypeError,
            "sequence",
        ),
    ]
    for specs, error, match in invalid_specs:
        with pytest.raises(error, match=match):
            dataset.add_columns_with_group_specs({"new_col": "id + 1"}, specs)
    with pytest.raises(ValueError, match="more than one column group"):
        dataset.add_columns_with_group_specs(
            {"x": "id + 1", "y": "id + 2"},
            [
                ColumnGroupSpec(name="g1", version="v1", columns=["x"]),
                ColumnGroupSpec(name="g2", version="v1", columns=["x"]),
            ],
        )
    with pytest.raises(ValueError, match="not assigned"):
        dataset.add_columns_with_group_specs(
            {"x": "id + 1", "y": "id + 2"},
            [ColumnGroupSpec(name="g1", version="v1", columns=["x"])],
        )
    assert dataset.version == version


def test_add_columns_transaction_operations(tmp_path):
    _require_unstable_column_groups()
    # On a grouped table, add-columns commits one V2 composite operation (the
    # group state is explicit in the transaction). Transaction V2 has no
    # Python surface yet, so reading it back fails explicitly instead of being
    # mis-mapped onto a legacy operation.
    uri = str(tmp_path / "composite_txn.lance")
    table = pa.table({"id": list(range(8)), "time": list(range(8))})
    dataset = lance.write_dataset(table, uri, column_groups=2)
    dataset.add_columns_with_groups(
        {"label": "id * 2"}, "labels", "v1", mode="new_generation"
    )
    assert dataset.version == 2
    assert dataset.schema.names == ["id", "time", "label"]
    assert {group["name"] for group in dataset.list_column_groups()} == {
        None,
        "labels",
    }
    with pytest.raises(ValueError, match="CompositeOperation"):
        dataset.read_transaction(dataset.version)
    with pytest.raises(ValueError, match="CompositeOperation"):
        dataset.get_transactions(recent_transactions=2)

    # The legacy ungrouped add-columns path still commits a MergeDelta when
    # the table carries the legacy pack_size config; Python reads it as before.
    plain_uri = str(tmp_path / "merge_delta_txn.lance")
    dataset = lance.write_dataset(table, plain_uri, max_rows_per_file=4)
    dataset.update_config({"lance.column_groups.pack_size": "2"})
    dataset.add_columns({"label": "id * 2"})
    assert dataset.version == 3
    assert dataset.list_column_groups() == []
    transaction = dataset.read_transaction(dataset.version)
    assert transaction is not None
    operation = transaction.operation
    assert isinstance(operation, lance.LanceOperation.MergeDelta)
    assert operation.preserves_nullability is True
    assert operation.schema.to_pyarrow().names == ["id", "time", "label"]
    # MergeDelta carries only the files this commit added to existing fragments.
    assert len(operation.fragments) == len(dataset.get_fragments())
    assert all(len(fragment.files) == 1 for fragment in operation.fragments)

    transactions = dataset.get_transactions(recent_transactions=2)
    assert any(
        isinstance(txn.operation, lance.LanceOperation.MergeDelta)
        for txn in transactions
        if txn is not None
    )


def test_grouped_add_columns_cleans_batch_udf_checkpoint(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "grouped_udf.lance")
    table = pa.table({"id": list(range(8)), "time": list(range(8))})
    dataset = lance.write_dataset(table, uri, column_groups=2)
    checkpoint = tmp_path / "cache.sqlite"

    @lance.batch_udf(
        output_schema=pa.schema([pa.field("label", pa.int64())]),
        checkpoint_file=checkpoint,
    )
    def label(batch):
        return pa.record_batch([pc.multiply(batch["id"], 2)], ["label"])

    dataset.add_columns_with_groups(
        label,
        "labels",
        "v1",
        mode="new_generation",
        read_columns=["id"],
    )
    assert dataset.schema.names == ["id", "time", "label"]
    assert "cache.sqlite" not in os.listdir(tmp_path)


def test_grouped_operations_raise_value_error_for_invalid_input(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "group_errors.lance")
    base1 = tmp_path / "base1"
    base1.mkdir()
    table = pa.table({"id": list(range(8)), "time": list(range(8))})
    dataset = lance.write_dataset(
        table,
        uri,
        column_groups=2,
        initial_bases=[DatasetBasePath(str(base1), name="base1", id=1)],
    )
    with pytest.raises(ValueError, match="does not exist"):
        dataset.add_columns_with_groups({"x": "id + 1"}, "missing", "v1", mode="append")
    with pytest.raises(ValueError, match="does not exist"):
        dataset.drop_column_group("missing", "v1")
    with pytest.raises(ValueError, match="does not exist"):
        dataset.name_column_group(9999, "renamed", "v1")
    with pytest.raises(ValueError, match="does not exist"):
        dataset.move_column_group("missing", "v1", 1)


def test_grouped_cleanup_reports_column_manifests_removed(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "grouped_cleanup.lance")
    table = pa.table({"id": list(range(8)), "time": list(range(8))})
    dataset = lance.write_dataset(table, uri, column_groups=2)
    groups = dataset.list_column_groups()
    assert groups
    live_manifest = Path(uri) / groups[0]["manifest_path"]
    orphan = Path(uri) / "_column_manifests" / "zz" / "orphan.manifest"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(live_manifest.read_bytes())

    stats = dataset.cleanup_old_versions(delete_unverified=True)
    assert stats.column_manifests_removed >= 1
    assert not orphan.exists()
    # Live group manifests and data must survive the sweep.
    assert dataset.to_table() == table
    assert live_manifest.exists()


def test_create_scalar_index_with_base_id(tmp_path):
    _require_unstable_column_groups()
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    true_base = tmp_path / "true_base"
    for base in (base1, base2, true_base):
        base.mkdir()
    uri = str(tmp_path / "base_index.lance")
    dataset = lance.write_dataset(
        pa.table({"id": list(range(8)), "time": list(range(8))}),
        uri,
        column_groups=2,
        initial_bases=[
            DatasetBasePath(str(base1), name="base1", id=1),
            DatasetBasePath(str(base2), name="base2", id=2),
            DatasetBasePath(
                str(true_base), name="true_base", is_dataset_root=True, id=3
            ),
        ],
    )
    dataset.add_columns_with_groups(
        {
            "label": "id * 2",
            "label2": "id * 3",
            "label3": "id * 4",
            "label4": "id * 5",
            "label5": "id * 6",
            "label6": "id * 7",
        },
        "labels",
        "v1",
        mode="new_generation",
        base_id=1,
    )
    labels_id = next(
        group["group_id"]
        for group in dataset.list_column_groups()
        if group["name"] == "labels"
    )
    other_id = next(
        group["group_id"]
        for group in dataset.list_column_groups()
        if group["name"] != "labels"
    )

    # Co-located group-owned index: the auto rule assigns the single group that
    # covers the column's dependencies.
    dataset.create_scalar_index("label", "BTREE", name="label_idx", base_id=1)
    descriptions = {desc.name: desc for desc in dataset.describe_indices()}
    segment = descriptions["label_idx"].segments[0]
    assert segment.base_id == 1
    assert segment.column_group_id == labels_id
    assert descriptions["label_idx"].column_group_id == labels_id
    assert segment.content_digest is not None
    assert segment.files
    assert all(index_file.digest is not None for index_file in segment.files)

    reopened = lance.dataset(uri)
    assert reopened.describe_indices()[0].segments[0].base_id == 1
    filtered = reopened.scanner(filter="label = 4").to_table()
    assert filtered.num_rows == 1
    assert filtered.to_pydict()["id"] == [2]

    # An explicit fast base is legal: ownership stays with the group while the
    # files live on another registered data-only base.
    dataset.create_scalar_index("label2", "BTREE", name="label_fast", base_id=2)
    fast = {desc.name: desc for desc in dataset.describe_indices()}["label_fast"]
    assert fast.segments[0].base_id == 2
    assert fast.segments[0].column_group_id == labels_id

    # `create_group_index` requires the group and resolves its data base when
    # no explicit base is given; an explicit false base makes it a fast index.
    dataset.create_group_index(labels_id, "label3", "BTREE", name="label_owned")
    owned = {desc.name: desc for desc in dataset.describe_indices()}["label_owned"]
    assert owned.segments[0].base_id == 1
    assert owned.segments[0].column_group_id == labels_id
    dataset.create_group_index(
        labels_id, "label4", "BTREE", name="label_group_fast", base_id=2
    )
    group_fast = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_group_fast"
    ]
    assert group_fast.segments[0].base_id == 2
    assert group_fast.segments[0].column_group_id == labels_id

    # Explicit `column_group_id=None` forces root/global ownership even on a
    # base-pinned build of a single-group column.
    dataset.create_scalar_index(
        "label5", "BTREE", name="label_global", base_id=2, column_group_id=None
    )
    global_desc = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_global"
    ]
    assert global_desc.segments[0].base_id == 2
    assert global_desc.segments[0].column_group_id is None
    assert global_desc.column_group_id is None

    # A default, unpinned build stays root/global even for grouped fields.
    dataset.create_scalar_index("label6", "BTREE", name="label_root_global")
    default_desc = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_root_global"
    ]
    assert default_desc.segments[0].base_id is None
    assert default_desc.segments[0].column_group_id is None

    # list_indices exposes owner/base/files/digest.
    with pytest.warns(DeprecationWarning):
        listed = {entry["name"]: entry for entry in dataset.list_indices()}
    assert listed["label_idx"]["column_group_id"] == labels_id
    assert listed["label_idx"]["base_id"] == 1
    assert listed["label_idx"]["content_digest"] is not None
    assert listed["label_idx"]["files"]
    assert all(entry.digest is not None for entry in listed["label_idx"]["files"])

    # A true (is_dataset_root=true) base is never an index target.
    with pytest.raises(ValueError, match="is_dataset_root=true"):
        dataset.create_scalar_index("label", "BTREE", name="bad_true", base_id=3)
    # An explicit owner must cover the complete dependency set and exist.
    with pytest.raises(ValueError, match="not a member of column group"):
        dataset.create_group_index(other_id, "label3", "BTREE", name="bad_other")
    with pytest.raises(ValueError, match="not a member of column group"):
        dataset.create_scalar_index(
            "label3",
            "BTREE",
            name="bad_other_direct",
            base_id=1,
            column_group_id=other_id,
        )
    with pytest.raises(ValueError, match="does not exist"):
        dataset.create_group_index(999, "label3", "BTREE", name="bad_missing")

    # Moving an index preserves its owner, UUID and content digest.
    before = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_owned"
    ].segments[0]
    dataset.move_index_to_base("label_owned", 2)
    moved = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_owned"
    ].segments[0]
    assert moved.base_id == 2
    assert moved.column_group_id == labels_id
    assert moved.uuid == before.uuid
    assert moved.content_digest == before.content_digest
    dataset.move_index_to_base("label_owned", 1)
    back = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_owned"
    ].segments[0]
    assert back.base_id == 1
    assert back.uuid == before.uuid
    assert back.content_digest == before.content_digest

    # A non-root group's index has no root placement.
    with pytest.raises(ValueError, match="non-root column group"):
        dataset.move_index_to_root("label_owned")

    # A root/global index moves freely between the root and data-only bases.
    global_before = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_root_global"
    ].segments[0]
    dataset.move_index_to_base("label_root_global", 2)
    global_moved = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_root_global"
    ].segments[0]
    assert global_moved.base_id == 2
    assert global_moved.column_group_id is None
    assert global_moved.uuid == global_before.uuid
    dataset.move_index_to_root("label_root_global")
    global_back = {desc.name: desc for desc in dataset.describe_indices()}[
        "label_root_global"
    ].segments[0]
    assert global_back.base_id is None
    assert global_back.column_group_id is None
    assert global_back.uuid == global_before.uuid

    # A true base is never a relocation target, and unknown names fail closed.
    with pytest.raises(ValueError, match="is_dataset_root=true"):
        dataset.move_index_to_base("label_root_global", 3)
    with pytest.raises(ValueError, match="does not exist"):
        dataset.move_index_to_base("no_such_index", 1)


def test_create_vector_index_with_base_id(tmp_path):
    base1 = tmp_path / "base1"
    base1.mkdir()
    uri = str(tmp_path / "vector_base.lance")
    table = pa.table(
        {
            "id": list(range(32)),
            "vec": pa.array(
                [[float(i), float(i + 1)] for i in range(32)],
                type=pa.list_(pa.float32(), 2),
            ),
        }
    )
    dataset = lance.write_dataset(
        table,
        uri,
        initial_bases=[DatasetBasePath(str(base1), name="base1", id=1)],
    )
    dataset.create_index("vec", "IVF_FLAT", num_partitions=1, base_id=1)
    descriptions = {desc.name: desc for desc in dataset.describe_indices()}
    assert descriptions["vec_idx"].segments[0].base_id == 1
    result = dataset.scanner(
        nearest={"column": "vec", "q": [0.0, 1.0], "k": 1}
    ).to_table()
    assert result.num_rows == 1
    assert result.to_pydict()["id"] == [0]


def test_regroup_column_groups_on_plain_table(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "regroup_plain.lance")
    table = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    dataset = lance.write_dataset(table, uri, max_rows_per_file=4)
    assert dataset.list_column_groups() == []

    # Automatic regrouping is gone: a missing request is an explicit error.
    with pytest.raises(ValueError, match="explicit RegroupColumnGroupsRequest"):
        dataset.regroup_column_groups(None)
    with pytest.raises(TypeError):
        dataset.regroup_column_groups()
    # A plain table has no column groups to regroup.
    with pytest.raises(ValueError, match="does not exist"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[0], groups=[RegroupGroup(columns=["c0"])]
            )
        )
    assert dataset.version == 1
    assert dataset.to_table() == table


def test_regroup_column_groups_explicit_request(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "regroup.lance")
    table = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    dataset = lance.write_dataset(table, uri, column_groups=2, max_rows_per_file=4)
    groups = dataset.list_column_groups()
    first = next(group for group in groups if group["field_names"] == ["c0", "c1"])
    second = next(group for group in groups if group["field_names"] == ["c2", "c3"])
    g0, g1 = first["group_id"], second["group_id"]

    # Split one group: retain it for c0 and mint a new group for c1.
    metrics = dataset.regroup_column_groups(
        RegroupColumnGroupsRequest(
            source_groups=[g0],
            groups=[
                RegroupGroup(columns=["c0"], retain=g0),
                RegroupGroup(columns=["c1"]),
            ],
        )
    )
    assert metrics == {"fragments": 2, "files_added": 4, "files_removed": 2}
    after_split = dataset.list_column_groups()
    assert sorted(group["field_names"] for group in after_split) == [
        ["c0"],
        ["c1"],
        ["c2", "c3"],
    ]
    retained = next(group for group in after_split if group["group_id"] == g0)
    assert retained["field_names"] == ["c0"]
    new_group = next(group for group in after_split if group["field_names"] == ["c1"])
    assert new_group["group_id"] not in {g0, g1}
    assert new_group["name"] is None
    assert new_group["base_id"] is None
    assert dataset.to_table() == table

    # An identity plan commits nothing and returns None.
    identity = dataset.regroup_column_groups(
        {
            "source_groups": [g0],
            "groups": [{"columns": ["c0"], "retain": g0}],
        }
    )
    assert identity is None

    # A multi-source result group must state its base explicitly.
    with pytest.raises(ValueError, match="does not state a base"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0, g1],
                groups=[RegroupGroup(columns=["c0", "c2", "c3"], retain=g0)],
            )
        )

    # Merge two groups into one retained group, stating the root base explicitly
    # with clear_base. The unretained source is dropped, so each fragment is
    # rewritten into one file per result group on the result base: the merged
    # file is added and both old source files are replaced.
    merge_metrics = dataset.regroup_column_groups(
        {
            "source_groups": [g0, g1],
            "groups": [
                {
                    "columns": ["c0", "c2", "c3"],
                    "retain": g0,
                    "clear_base": True,
                }
            ],
        }
    )
    assert merge_metrics == {"fragments": 2, "files_added": 2, "files_removed": 4}
    merged = dataset.list_column_groups()
    assert sorted(group["field_names"] for group in merged) == [
        ["c0", "c2", "c3"],
        ["c1"],
    ]
    merged_owner = next(
        group for group in merged if group["field_names"] == ["c0", "c2", "c3"]
    )
    assert merged_owner["group_id"] == g0
    assert dataset.to_table() == table

    # Rename without touching data.
    renamed = dataset.regroup_column_groups(
        RegroupColumnGroupsRequest(
            source_groups=[g0],
            groups=[
                RegroupGroup(
                    columns=["c0", "c2", "c3"],
                    retain=g0,
                    name="wide",
                    version="v1",
                )
            ],
        )
    )
    assert renamed == {"fragments": 0, "files_added": 0, "files_removed": 0}
    named = {
        group["name"]: group
        for group in dataset.list_column_groups()
        if group["name"] is not None
    }
    assert named["wide"]["group_id"] == g0
    assert named["wide"]["field_names"] == ["c0", "c2", "c3"]


def test_regroup_column_groups_rejects_invalid_requests(tmp_path):
    _require_unstable_column_groups()
    uri = str(tmp_path / "regroup_invalid.lance")
    table = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    dataset = lance.write_dataset(table, uri, column_groups=2, max_rows_per_file=4)
    initial = dataset.list_column_groups()
    g0 = next(g["group_id"] for g in initial if g["field_names"] == ["c0", "c1"])
    g1 = next(g["group_id"] for g in initial if g["field_names"] == ["c2", "c3"])
    before = dataset.version

    with pytest.raises(ValueError, match="explicit RegroupColumnGroupsRequest"):
        dataset.regroup_column_groups(None)
    with pytest.raises(ValueError, match="more than once"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0, g0],
                groups=[RegroupGroup(columns=["c0", "c1"], retain=g0)],
            )
        )
    with pytest.raises(ValueError, match="does not exist"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[999], groups=[RegroupGroup(columns=["c0"])]
            )
        )
    with pytest.raises(ValueError, match="at least one result group"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(source_groups=[g0], groups=[])
        )
    with pytest.raises(ValueError, match="do not cover every field"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[RegroupGroup(columns=["c0"], retain=g0)],
            )
        )
    with pytest.raises(ValueError, match="not a top-level column"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[RegroupGroup(columns=["c0", "c1", "nope"])],
            )
        )
    with pytest.raises(ValueError, match="not a member of any source group"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0], groups=[RegroupGroup(columns=["c2"])]
            )
        )
    # A retained group must keep at least one of its own fields.
    with pytest.raises(ValueError, match="keeps none of its fields"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0, g1],
                groups=[
                    RegroupGroup(columns=["c2", "c3"], retain=g0),
                    RegroupGroup(columns=["c0", "c1"]),
                ],
            )
        )
    # A source group can be retained at most once.
    with pytest.raises(ValueError, match="retained by both"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0, g1],
                groups=[
                    RegroupGroup(columns=["c0"], retain=g0),
                    RegroupGroup(columns=["c1"], retain=g0),
                    RegroupGroup(columns=["c2", "c3"]),
                ],
            )
        )
    with pytest.raises(ValueError, match="sets both base_id"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[
                    RegroupGroup(
                        columns=["c0", "c1"],
                        retain=g0,
                        base_id=1,
                        clear_base=True,
                    )
                ],
            )
        )
    with pytest.raises(ValueError, match="sets clear_base without retain"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[
                    RegroupGroup(columns=["c0", "c1"], clear_base=True),
                ],
            )
        )
    # Bad request shapes are rejected at the API boundary.
    with pytest.raises(TypeError, match="groups"):
        dataset.regroup_column_groups({"source_groups": [g0], "groups": "bad"})
    with pytest.raises(ValueError, match="unknown field"):
        dataset.regroup_column_groups(
            {
                "source_groups": [g0],
                "groups": [{"columns": ["c0", "c1"], "colour": "red"}],
            }
        )
    with pytest.raises(ValueError, match="at least one source group"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[], groups=[RegroupGroup(columns=["c0"])]
            )
        )
    # Rejected plans publish nothing.
    assert dataset.version == before
    assert dataset.to_table() == table


def test_regroup_refuses_to_change_index_ownership(tmp_path):
    _require_unstable_column_groups()
    base1 = tmp_path / "base1"
    base1.mkdir()
    uri = str(tmp_path / "regroup_index.lance")
    table = pa.table({f"c{i}": list(range(8)) for i in range(4)})
    dataset = lance.write_dataset(
        table,
        uri,
        column_groups=2,
        max_rows_per_file=4,
        initial_bases=[DatasetBasePath(str(base1), name="base1", id=1)],
    )
    initial = dataset.list_column_groups()
    g0 = next(g["group_id"] for g in initial if g["field_names"] == ["c0", "c1"])
    g1 = next(g["group_id"] for g in initial if g["field_names"] == ["c2", "c3"])
    dataset.create_group_index(g0, "c0", "BTREE", name="c0_idx")

    # Dropping the owning group is refused.
    with pytest.raises(ValueError, match="drops the group"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0, g1],
                groups=[
                    RegroupGroup(
                        columns=["c0", "c1", "c2", "c3"], retain=g1, clear_base=True
                    )
                ],
            )
        )
    # Moving an index dependency column to another result group is refused.
    with pytest.raises(ValueError, match="would change owner or coverage"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[
                    RegroupGroup(columns=["c1"], retain=g0),
                    RegroupGroup(columns=["c0"]),
                ],
            )
        )
    # Changing the owning group's base is not part of an explicit regroup.
    with pytest.raises(ValueError, match="relocating group-owned indices"):
        dataset.regroup_column_groups(
            RegroupColumnGroupsRequest(
                source_groups=[g0],
                groups=[
                    RegroupGroup(columns=["c0", "c1"], retain=g0, base_id=1),
                ],
            )
        )
    # Keeping the owner and its dependency columns while splitting off an
    # unrelated column is allowed.
    metrics = dataset.regroup_column_groups(
        RegroupColumnGroupsRequest(
            source_groups=[g0],
            groups=[
                RegroupGroup(columns=["c0"], retain=g0),
                RegroupGroup(columns=["c1"]),
            ],
        )
    )
    assert metrics is not None
    owner = next(
        group for group in dataset.list_column_groups() if group["group_id"] == g0
    )
    assert owner["field_names"] == ["c0"]
    descriptions = {desc.name: desc for desc in dataset.describe_indices()}
    assert descriptions["c0_idx"].segments[0].column_group_id == g0
    assert dataset.to_table() == table


def test_index_artifacts_and_diff_json(tmp_path):
    _require_unstable_column_groups()
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    base1.mkdir()
    base2.mkdir()
    uri = str(tmp_path / "artifacts.lance")
    table = pa.table({"id": list(range(8)), "label": list(range(8))})
    dataset = lance.write_dataset(
        table,
        uri,
        column_group_specs=[
            CreateColumnGroupSpec(columns=["id"], name="ids", version="v1"),
            CreateColumnGroupSpec(
                columns=["label"], name="labels", version="v1", base_id=1
            ),
        ],
        initial_bases=[
            DatasetBasePath(str(base1), name="base1", id=1),
            DatasetBasePath(str(base2), name="base2", id=2),
        ],
        max_rows_per_file=4,
    )
    start = dataset.version
    labels_id = next(
        group["group_id"]
        for group in dataset.list_column_groups()
        if group["name"] == "labels"
    )
    dataset.create_group_index(labels_id, "label", "BTREE", name="label_idx")
    created = dataset.version
    assert created == start + 1

    artifacts = dataset.index_artifacts()
    assert artifacts["schema_version"] == 1
    assert artifacts["dataset"]["version"] == created
    assert artifacts["dataset"]["layout"] == "LB"
    assert [group["name"] for group in artifacts["groups"]] == ["ids", "labels"]
    assert artifacts["groups"][1]["index_names"] == ["label_idx"]
    logical = {entry["name"]: entry for entry in artifacts["logical_indices"]}
    assert logical["label_idx"]["column_group_id"] == labels_id
    assert logical["label_idx"]["base_id"] == 1
    assert logical["label_idx"]["content_digest"]
    segment = logical["label_idx"]["segments"][0]
    assert segment["files"] and segment["files"][0]["digest"]
    assert artifacts["warnings"] == []

    # Read-only: listing a version never commits or advances the dataset.
    assert dataset.index_artifacts(version=created)["dataset"]["version"] == created
    assert dataset.version == created
    history = dataset.index_artifacts(version=start)
    assert history["logical_indices"] == []

    # Diff: a new index is "added"; equal and reversed versions are supported.
    added_diff = dataset.index_artifact_diff(start, created)
    assert added_diff["schema_version"] == 1
    assert added_diff["from_available"] is True
    assert [entry["name"] for entry in added_diff["added"]] == ["label_idx"]
    assert added_diff["changed"] == []
    assert added_diff["added"][0]["column_group_id"] == labels_id
    assert dataset.index_artifact_diff(created, created)["added"] == []
    assert [
        entry["name"]
        for entry in dataset.index_artifact_diff(created, start)["removed"]
    ] == ["label_idx"]

    # Relocation keeps UUID and digest and is classified as a relocation with a
    # prewarm suggestion.
    dataset.move_index_to_base("label_idx", 2)
    moved = dataset.version
    diff = dataset.index_artifact_diff(created, moved)
    assert diff["added"] == []
    assert diff["removed"] == []
    [change] = diff["changed"]
    assert change["uuid"] == segment["uuid"]
    assert change["change_kind"] == "relocation"
    assert change["suggested_action"] == "prewarm"
    assert change["old"]["base_id"] == 1
    assert change["new"]["base_id"] == 2
    assert change["old_content_digest"] == change["new_content_digest"]

    # Q4 intermediate: move the index back so it is co-located with the group,
    # then move the group. The version between the data commit and the index
    # relocation commit is flagged q4_intermediate in the diff.
    dataset.move_index_to_base("label_idx", 1)
    q4_before = dataset.version
    dataset.move_column_group("labels", "v1", 2)
    q4_after = dataset.version
    assert q4_after == q4_before + 2
    q4_diff = dataset.index_artifact_diff(q4_before, q4_before + 1)
    assert "q4_intermediate" in {w["code"] for w in q4_diff["warnings"]}
    settled = dataset.index_artifact_diff(q4_before, q4_after)
    assert "q4_intermediate" not in {w["code"] for w in settled["warnings"]}
    final = dataset.index_artifacts()
    final_segment = {entry["name"]: entry for entry in final["logical_indices"]}[
        "label_idx"
    ]["segments"][0]
    assert final_segment["base_id"] == 2
    assert final_segment["uuid"] == segment["uuid"]
    assert final_segment["content_digest"] == segment["content_digest"]


def test_index_artifacts_legacy_layout(tmp_path):
    uri = str(tmp_path / "artifacts_plain.lance")
    table = pa.table({"a": list(range(8))})
    dataset = lance.write_dataset(table, uri)
    dataset.create_scalar_index("a", "BTREE", name="a_idx")
    artifacts = dataset.index_artifacts()
    assert artifacts["schema_version"] == 1
    assert artifacts["dataset"]["layout"] == "L0"
    assert artifacts["groups"] == []
    assert artifacts["ungrouped_field_ids"] is None
    assert "legacy_L0" in {warning["code"] for warning in artifacts["warnings"]}
    assert {entry["name"] for entry in artifacts["logical_indices"]} == {"a_idx"}
    diff = dataset.index_artifact_diff(1, 2)
    assert [entry["name"] for entry in diff["added"]] == ["a_idx"]
    assert "legacy_L0" in {warning["code"] for warning in diff["warnings"]}


MB_E15_BUCKET_A = [
    "label_062",
    "label_047",
    "label_055",
    "label_069",
    "label_006",
    "label_083",
    "label_091",
    "label_033",
    "label_021",
    "label_000",
]
MB_E15_BUCKET_B = [
    "label_054",
    "label_024",
    "label_067",
    "label_096",
    "label_053",
    "label_025",
    "label_034",
    "label_066",
    "label_020",
    "label_068",
]
_MB_E15_ASSIGNED = set(MB_E15_BUCKET_A + MB_E15_BUCKET_B)
MB_E15_ROOT = [
    f"label_{index:03d}"
    for index in range(100)
    if f"label_{index:03d}" not in _MB_E15_ASSIGNED
]


def test_mb_e15_python_etl_100_labels(tmp_path):
    _require_unstable_column_groups()
    rows = 16
    labels = [f"label_{index:03d}" for index in range(100)]
    source_data = {
        "id": list(range(rows)),
        "asset_time": [1_700_000_000 + i for i in range(rows)],
    }
    for label_index, label in enumerate(labels):
        source_data[label] = [
            (label_index * 37 + row * 3) % 10_000 for row in range(rows)
        ]
    source_table = pa.table(source_data)
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    base1.mkdir()
    base2.mkdir()
    source_uri = str(tmp_path / "mb_e15_source.lance")
    target_uri = str(tmp_path / "mb_e15_target.lance")
    source = lance.write_dataset(source_table, source_uri, max_rows_per_file=8)
    source_version = source.version

    target = lance.write_dataset(
        source.to_table(columns=["id", "asset_time"]),
        target_uri,
        max_rows_per_file=8,
        column_groups=2,
        initial_bases=[
            DatasetBasePath(str(base1), name="base1", id=1),
            DatasetBasePath(str(base2), name="base2", id=2),
        ],
    )
    target_base_version = target.version
    target.add_columns_with_group_specs(
        source.to_table(columns=labels),
        [
            ColumnGroupSpec(
                name="etl_bucket_a",
                version="v1",
                columns=MB_E15_BUCKET_A,
                mode="new_generation",
                base_id=1,
            ),
            ColumnGroupSpec(
                name="etl_bucket_b",
                version="v1",
                columns=MB_E15_BUCKET_B,
                mode="new_generation",
                base_id=2,
            ),
            ColumnGroupSpec(
                name="etl_unmigrated",
                version="v1",
                columns=MB_E15_ROOT,
                mode="new_generation",
            ),
        ],
    )
    target_labels_version = target.version
    target.create_scalar_index(MB_E15_BUCKET_A[0], "BTREE", name="etl_a_idx", base_id=1)
    target.create_scalar_index(MB_E15_BUCKET_B[0], "BTREE", name="etl_b_idx", base_id=2)

    reopened = lance.dataset(target_uri)
    named = {
        group["name"]: group
        for group in reopened.list_column_groups()
        if group["name"] is not None
    }
    assert set(named) == {"etl_bucket_a", "etl_bucket_b", "etl_unmigrated"}
    assert named["etl_bucket_a"]["base_id"] == 1
    assert set(named["etl_bucket_a"]["field_names"]) == set(MB_E15_BUCKET_A)
    assert named["etl_bucket_b"]["base_id"] == 2
    assert set(named["etl_bucket_b"]["field_names"]) == set(MB_E15_BUCKET_B)
    assert named["etl_unmigrated"]["base_id"] is None
    assert set(named["etl_unmigrated"]["field_names"]) == set(MB_E15_ROOT)

    target_schema = reopened.schema
    assert target_schema.names == source_table.schema.names
    for actual, expected in zip(target_schema, source_table.schema):
        assert actual.name == expected.name
        assert actual.type == expected.type
        assert actual.nullable == expected.nullable
    assert reopened.to_table().to_pydict() == source_table.to_pydict()

    source_after = lance.dataset(source_uri)
    assert source_after.version == source_version
    assert source_after.to_table().to_pydict() == source_table.to_pydict()

    descriptions = {desc.name: desc for desc in reopened.describe_indices()}
    assert descriptions["etl_a_idx"].segments[0].base_id == 1
    assert descriptions["etl_b_idx"].segments[0].base_id == 2
    first_a_value = source_table.column(MB_E15_BUCKET_A[0])[0].as_py()
    filtered = reopened.scanner(
        filter=f"{MB_E15_BUCKET_A[0]} = {first_a_value}"
    ).to_table()
    assert filtered.num_rows > 0

    projected = reopened.to_table(
        columns=[MB_E15_BUCKET_A[0], MB_E15_BUCKET_B[0], MB_E15_ROOT[0]]
    )
    assert (
        projected.to_pydict()
        == source_table.select(
            [MB_E15_BUCKET_A[0], MB_E15_BUCKET_B[0], MB_E15_ROOT[0]]
        ).to_pydict()
    )

    base_old = reopened.checkout_version(target_base_version)
    assert base_old.schema.names == ["id", "asset_time"]
    labels_old = reopened.checkout_version(target_labels_version)
    assert labels_old.describe_indices() == []
    assert labels_old.to_table().num_rows == rows

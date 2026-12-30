# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import lance
import pyarrow as pa
import pytest
from lance.commit import CommitConflictError


def _table(rows=8):
    return pa.table(
        {
            "id": range(rows),
            "a": [10 * i for i in range(rows)],
            "b": range(100, 100 + rows),
        }
    )


def _stage_replacement(ds, groups, *, data_change=True):
    replacements = []
    for fragment_id, column, values in groups:
        fragment = ds.get_fragment(fragment_id)
        start = fragment_id << 32
        addresses = pa.array(range(start, start + len(values)), type=pa.uint64())
        metadata, fields = fragment.update_columns_from_stream(
            pa.table({"_rowaddr": addresses, column: values})
        )
        file = metadata.files[-1]
        assert file.fields == fields == [ds.schema.get_field_index(column)]
        replacements.append(
            lance.LanceOperation.DataReplacementGroup(fragment_id, file)
        )
    return lance.Transaction(
        ds.version,
        lance.LanceOperation.DataReplacement(replacements, data_change=data_change),
    )


def _stage_overlay(ds, groups):
    staged = []
    for fragment_id, rows in groups:
        columns = sorted({column for _, values in rows for column in values})
        with ds.get_fragment(fragment_id).write_overlay(columns) as writer:
            for offset, values in rows:
                batch = {
                    "_rowaddr": pa.array(
                        [(fragment_id << 32) | offset], type=pa.uint64()
                    )
                }
                for name, value in values.items():
                    batch[name] = pa.array([value], type=ds.schema.field(name).type)
                writer.write_batch(pa.table(batch))
            staged.append(writer.finish())
    return lance.Transaction(ds.version, lance.LanceOperation.DataOverlay(staged))


@pytest.mark.parametrize("reverse", [False, True], ids=["a-first", "b-first"])
@pytest.mark.parametrize("overlap", [False, True], ids=["crossed", "one-shared-pair"])
def test_replacement_conflicts_on_fragment_and_field_pair(tmp_path, overlap, reverse):
    original = _table()
    base = lance.write_dataset(original, tmp_path, max_rows_per_file=4)
    other_column = "b" if overlap else "a"
    a = [(0, "a", [101] * 4), (1, "b", [102] * 4)]
    b = [(0, "b", [201] * 4), (1, other_column, [202] * 4)]
    first, second = (b, a) if reverse else (a, b)
    winner, pending = (_stage_replacement(base, groups) for groups in (first, second))

    def expected(groups):
        data = original.to_pydict()
        for fragment_id, column, values in groups:
            start = fragment_id * 4
            data[column][start : start + 4] = values
        return pa.table(data)

    first_commit = lance.LanceDataset.commit(tmp_path, winner)
    if overlap:
        with pytest.raises(CommitConflictError) as error:
            lance.LanceDataset.commit(tmp_path, pending)
        assert error.value.retryable
        current = lance.dataset(tmp_path)
        assert current.version == first_commit.version
        assert current.to_table() == expected(first)
    else:
        lance.LanceDataset.commit(tmp_path, pending)
        current = lance.dataset(tmp_path)
        assert current.version == first_commit.version + 1
        assert current.to_table() == expected(a + b)
    assert first_commit.to_table() == expected(first)
    assert base.to_table() == original


@pytest.mark.parametrize(
    "one_commit", [False, True], ids=["two-commits", "same-commit"]
)
@pytest.mark.parametrize("reverse", [False, True], ids=["a-first", "b-first"])
def test_sparse_overlays_share_only_one_cell(
    tmp_path, enable_unstable_data_overlay_files, reverse, one_commit
):
    base = lance.write_dataset(_table(), tmp_path, max_rows_per_file=4)
    base.delete("id = 0")
    # Local offset 1 in fragment 0 now refers to the first visible row.
    a = _stage_overlay(
        base,
        [(0, [(1, {"b": None}), (3, {"a": 13})]), (1, [(1, {"a": 15})])],
    )
    b = _stage_overlay(
        base,
        [(0, [(1, {"a": 21}), (3, {"a": 23})]), (1, [(1, {"b": 25})])],
    )
    first, second = (b, a) if reverse else (a, b)
    if one_commit:
        both = lance.LanceOperation.DataOverlay(
            first.operation.groups + second.operation.groups
        )
        lance.LanceDataset.commit(tmp_path, both, read_version=base.version)
    else:
        winner = lance.LanceDataset.commit(tmp_path, first)
        assert winner.to_table().to_pydict() == {
            "id": list(range(1, 8)),
            "a": [21, 20, 23, 40, 50, 60, 70]
            if reverse
            else [10, 20, 13, 40, 15, 60, 70],
            "b": [101, 102, 103, 104, 25, 106, 107]
            if reverse
            else [None, 102, 103, 104, 105, 106, 107],
        }
        lance.LanceDataset.commit(tmp_path, second)
    latest = lance.dataset(tmp_path)
    assert latest.version == base.version + (1 if one_commit else 2)
    assert latest.to_table().to_pydict() == {
        "id": list(range(1, 8)),
        "a": [21, 20, 13 if reverse else 23, 40, 15, 60, 70],
        "b": [None, 102, 103, 104, 25, 106, 107],
    }
    assert base.to_table() == _table().slice(1)


@pytest.mark.parametrize("data_change", [False, True], ids=["repack", "new-values"])
def test_replacement_respects_overlay_read_version(
    tmp_path, enable_unstable_data_overlay_files, data_change
):
    original = _table()
    base = lance.write_dataset(
        original, tmp_path, max_rows_per_file=4, enable_stable_row_ids=True
    )
    base.create_scalar_index("a", "BTREE", name="by_a")
    old = _stage_overlay(
        base,
        [
            (0, [(0, {"a": 700}), (1, {"a": 701, "b": 801}), (3, {"b": 803})]),
            (1, [(0, {"a": 704})]),
        ],
    )
    read = lance.LanceDataset.commit(tmp_path, old)
    values = [900, 901, 902, 903] if data_change else [0, 10, 20, 30]
    replacement = _stage_replacement(read, [(0, "a", values)], data_change=data_change)
    new = _stage_overlay(read, [(0, [(1, {"a": 711}), (2, {"a": 712})])])
    winner = lance.LanceDataset.commit(tmp_path, new)
    lance.LanceDataset.commit(tmp_path, replacement)
    latest = lance.dataset(tmp_path)
    assert latest.version == winner.version + 1

    def expected(a):
        return pa.table(
            {
                "id": range(8),
                "a": a + [704, 50, 60, 70],
                "b": [100, 801, 102, 803, 104, 105, 106, 107],
            }
        )

    assert read.to_table() == expected([700, 701, 20, 30])
    assert winner.to_table() == expected([700, 711, 712, 30])
    assert latest.to_table() == expected(
        [values[0] if data_change else 700, 711, 712, values[3]]
    )
    version_col = "_row_last_updated_at_version"
    previous_stamps = winner.to_table(columns=[version_col])[version_col].to_pylist()
    assert latest.to_table(columns=[version_col])[version_col].to_pylist() == (
        [latest.version] * 4 + previous_stamps[4:] if data_change else previous_stamps
    )
    predicate = "a IN (700, 704, 711, 712)"
    expected_ids = [1, 2, 4] if data_change else [0, 1, 2, 4]
    scan = latest.scanner(columns=["id"], filter=predicate)
    assert "@by_a" in scan.explain_plan()
    flat = latest.to_table(columns=["id"], filter=predicate, use_scalar_index=False)
    assert sorted(scan.to_table()["id"].to_pylist()) == expected_ids
    assert sorted(flat["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize("stable", [False, True], ids=["row-address", "stable-id"])
@pytest.mark.parametrize(
    "shared", [False, True], ids=["disjoint", "last-field-overlaps"]
)
def test_row_move_after_staging_sparse_overlays(
    tmp_path, enable_unstable_data_overlay_files, shared, stable
):
    original = _table()
    base = lance.write_dataset(
        original, tmp_path, max_rows_per_file=4, enable_stable_row_ids=stable
    )
    overlay = _stage_overlay(
        base,
        [
            (0, [(0, {"a": 300}), (2, {"b": 302})]),
            (1, [(1, {"a": 305}), (3, {"b": 307})]),
        ],
    )
    # Each moved offset is covered in the *other* fragment in the disjoint case.
    moved = [1, 7 if shared else 6]
    source = pa.table({"id": moved, "a": [-1, -2], "b": [-3, -4]})
    txn, stats = (
        base.merge_insert("id")
        .when_matched_update_all()
        .write_mode("rewrite_rows")
        .execute_uncommitted(source)
    )
    assert stats["num_updated_rows"] == 2
    winner = lance.LanceDataset.commit(tmp_path, txn)
    expected = original.to_pydict()
    for i, key in enumerate(moved):
        expected["a"][key] = source["a"][i].as_py()
        expected["b"][key] = source["b"][i].as_py()
    assert winner.to_table().sort_by("id") == pa.table(expected)
    if shared:
        with pytest.raises(CommitConflictError) as error:
            lance.LanceDataset.commit(tmp_path, overlay)
        assert error.value.retryable
        assert lance.dataset(tmp_path).version == winner.version
    else:
        committed = lance.LanceDataset.commit(tmp_path, overlay)
        assert committed.version == winner.version + 1
        expected["a"][0], expected["b"][2] = 300, 302
        expected["a"][5], expected["b"][7] = 305, 307
    assert lance.dataset(tmp_path).to_table().sort_by("id") == pa.table(expected)
    assert base.to_table() == original


@pytest.mark.parametrize("reverse", [False, True], ids=["a-first", "b-first"])
def test_delete_union_empties_only_one_fragment(tmp_path, reverse):
    original = _table(12)
    start = lance.write_dataset(original, tmp_path, max_rows_per_file=4)
    base = lance.dataset(tmp_path)
    base.delete("id = 0")
    winner = lance.dataset(tmp_path)
    pending = lance.dataset(tmp_path)
    # Both deletes leave live rows in both target fragments.
    a, b = [1, 2, 4, 5], [2, 3, 5, 6]
    first, second = (b, a) if reverse else (a, b)
    assert winner.delete(f"id IN {tuple(first)}")["num_deleted_rows"] == 4
    assert pending.version == base.version < winner.version
    result = pending.delete(f"id IN {tuple(second)}", conflict_retries=1)
    assert result["num_deleted_rows"] == 2
    latest = lance.dataset(tmp_path)
    assert latest.version == winner.version + 1
    assert latest.to_table() == original.slice(7)
    assert winner.to_table() == original.take(
        [i for i in range(1, 12) if i not in first]
    )
    assert base.to_table() == original.slice(1)
    assert start.to_table() == original

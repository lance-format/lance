# Table Features and Editions

A table uses a feature of the Lance format only after you enable it. Older versions of
Lance refuse a table with a feature they do not know, so enabling a feature decides which
versions of Lance can use the table.

An **edition** is a named set of features and a default data file version. Its name is the
first major version of Lance that supports it: every client from Lance 17.0 on can read and
write a table with edition `17`. Older clients refuse the table, and no client can take
features of the edition away.

Use an edition once all your clients support it. Until then, leave the table without one.

## Creating a table

```python
import lance
import pyarrow as pa

data = pa.table({"id": [1, 2, 3]})
ds = lance.write_dataset(
    data, "./editions.lance", edition="17", features=["stable_row_ids"]
)
assert str(ds.features) == "17 +stable_row_ids"
assert ds.features.edition == "17"
assert "object_metadata" in ds.features.names
assert ds.features.min_lance_version == "17.0"
```

If you leave out `edition`, the table has no edition and only the features you ask for.
Tables with Blob v2 columns also get `managed_blobs`.

## Changing the features of a table

Upgrade every client that uses the table first, including maintenance jobs.

```python
ds = lance.write_dataset(data, "./upgrade.lance")
assert str(ds.features) == "no edition"

# Move to an edition. Extra features are kept.
ds.update_features(edition="17")
assert str(ds.features) == "17"
```

Moving to an edition never rewrites data files. New files get the default data file version of
the edition, unless the table already writes a newer one. You cannot move a table back out of
edition `17`, because some of its features can never be disabled. To leave it, write the data
to a new table.

Writers can keep running while you move a table to edition `17`. Only enabling `stable_row_ids`
conflicts with every write that runs at the same time. If it fails with a conflict, call
`update_features` again. You cannot restore a version from before the table had edition `17`.

### Single features

Enable single features if you cannot move to an edition yet:

```python
ds = lance.write_dataset(data, "./single.lance")
ds.update_features(enable=["object_metadata"])
assert str(ds.features) == "no edition +object_metadata +pinned_features"

# This fails while the table uses the feature.
ds.update_features(disable=["object_metadata"])
```

Versions of Lance before 17 drop some features that are enabled but not used yet. Enabling one
of those also enables `pinned_features`, which makes older versions refuse to write the table
instead. They can still read it if they know its other features. To let them write, leave it
out: `ds.update_features(enable=["object_metadata"], disable=["pinned_features"])`.

Enabling `stable_row_ids` also enables `row_addr_indices` and `index_minor_versions`, so Lance 15
and older cannot write the table. Tables that got stable row IDs from an older version may lack
these two. They can be read and written, but new scalar and full-text indexes are refused, and
index maintenance leaves the existing ones as they are, until you enable `row_addr_indices`.

## What happens without a feature

Appends, deletes, compaction and index maintenance never enable a feature. When a table does
not have one, an operation either does the work another way or fails with an error that names
the feature. For example, small deletions go to a deletion file unless the table has
`inline_deletions`, and writing files of another version fails:

```text
Writing file version 2.2 into this table needs feature mixed_data_file_versions, which it has
not enabled. Move the table to edition 17 with update_features(edition="17"), or enable only this
feature with update_features(enable=["mixed_data_file_versions"]). To write the table's default
(2.1) instead, omit data_storage_version
```

The error suggests an edition first, because a single version is easier to match with the
versions of your clients. Enable single features when you can't move to the whole edition yet.

Some options and calls need a feature and enable it too:

- `enable_stable_row_ids=True` when you create a table, and `defer_index_remap=True` when you
  compact it
- setting `lance.deletions.inline_max_bytes` or `lance.row_lineage.spill`
- defining a clustering
- creating a table with a `decimal32` or `decimal64` column

The [list of features](../format/features.md) shows what each one needs.

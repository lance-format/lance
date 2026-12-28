# Table Features and Editions

A table uses a feature of the Lance format only after you enable it. Older versions of
Lance refuse a table with a feature they do not know, so enabling a feature decides which
versions of Lance can use the table.

An **edition** is a named set of features and a default data file version. Its name is the
first major version of Lance that supports it: every client from Lance 15.0 on can read and
write a table with edition `15`.

## Creating a table

```python
import lance
import pyarrow as pa

data = pa.table({"id": [1, 2, 3]})
ds = lance.write_dataset(
    data, "./editions.lance", edition="15", features=["stable_row_ids"]
)
assert ds.features == "15 +stable_row_ids"
assert ds.min_lance_version == "15.0"
```

If you leave out `edition`, the table gets edition `12`, and a table with Blob v2 columns also
gets `managed_blobs`. Name an older edition if older clients have to use the table: edition `1`
works with every client from Lance 1.0 on.

## Changing the features of a table

Upgrade every client that uses the table first, including maintenance jobs.

```python
ds = lance.write_dataset(data, "./upgrade.lance", edition="12")

# Move to a newer edition. Extra features are kept.
ds.update_features(edition="15")

# Add one feature.
ds.update_features(enable=["pinned_features"])
assert ds.features == "15 +pinned_features"

# Remove it again. This fails while the table uses the feature.
ds.update_features(disable=["pinned_features"])
```

Moving to another edition never rewrites data files. New files get the default data file
version of the edition, unless the table already writes a newer one. A table with older files
then holds several versions, which needs `mixed_data_file_versions`. Edition `12` and later
have it; moving a table with 2.0 files to edition `6` fails.

To drop a feature that belongs to an edition, move the table to an older edition.
`zone_write_seeds` can never be disabled, so leaving edition `15` means keeping it:
`ds.update_features(edition="12", enable=["zone_write_seeds"])`.

Enabling `stable_row_ids` or `non_reusable_field_ids` is permanent. Both are one commit, but
it conflicts with every write that runs at the same time. If it fails with a conflict, call
`update_features` again. To get rid of either feature, write the data to a new table.

Tables that got stable row IDs before editions may lack `row_addr_indices`. They can be read and
written, but new scalar and full-text indexes are refused, and index maintenance leaves the
existing ones as they are, until you enable it. Every writer then needs Lance 15.

Versions of Lance from before editions can drop a feature that is enabled but not used yet.
Enable `pinned_features` to make them refuse the table instead.

## What happens without a feature

Appends, deletes, compaction and index maintenance never enable a feature. When a table does
not have one, an operation either does the work another way or fails with an error that names
the feature. For example, small deletions go to a deletion file unless the table has
`inline_deletions`, and writing files of another version fails:

```text
Writing file version 2.2 into this table needs feature mixed_data_file_versions, which it has
not enabled. Move the table to edition 12 with update_features(edition="12"), or enable only this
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

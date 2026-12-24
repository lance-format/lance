# Table Features

A table records the features it has enabled in its
[feature flags](table/versioning.md#feature-flags). An edition is a named set of features and a
default data file version. Its name is the first major version of Lance that supports it. A table
does not record an edition: software shows the enabled features relative to the newest edition
that they include, such as `15 +stable_row_ids`.

[Table Features and Editions](../guide/table_features.md) explains how to choose and change them.

## Editions

These editions are placeholders while the feature is a prototype.

| Edition | Adds | Data file version | Lance |
|---------|------|-------------------|-------|
| `12` | `deletion_files`, `table_config`, `base_paths`, `covered_index_metadata`, `row_addr_indices` | 2.1 | 12.0 and later |
| `15` | `inline_deletions`, `deletion_file_paths`, `object_metadata`, `managed_blobs`, `zone_write_seeds` | 2.2 | 15.0 and later |

An edition also has every feature of the editions before it. New tables that name neither an
edition nor a data file version get edition `12` and the `stable` data file version of the
library that creates them. Lance 12 to 14 cannot write a table that uses `row_addr_indices`; that
needs Lance 15.

## Features

*Enable* tells how a table gets the feature:

- **always**: every table has it. Its flag is only set while the table uses the feature.
- **yes**: with one metadata commit.
- **migration**: with one commit that also prepares the rows or the schema. It conflicts with
  every concurrent write.
- **at creation**: only when the table is created.
- **no**: it cannot be chosen by name.

*Disable* tells when a table can drop the feature again. A feature that belongs to an edition is
dropped by moving the table to an older edition.

*Lance* is the first major version that supports the feature. `12` means 12 or earlier.

| Feature | Bit | Edition | Enable | Disable | Lance | Meaning |
|---------|-----|---------|--------|---------|-------|---------|
| `deletion_files` | 0 | 12 | always | — | 12 | Soft-deleted rows are recorded in deletion files. |
| `stable_row_ids` | 1 | | migration | never | 12 | Rows keep their ID when they are moved or updated. |
| `use_v2_format_deprecated` | 2 | | no | — | 12 | Deprecated and not used. |
| `table_config` | 3 | 12 | always | — | 12 | The table stores configuration. |
| `base_paths` | 4 | 12 | always | — | 12 | Files of the table are in more than one place, as in a shallow clone. |
| `disable_transaction_file` | 5 | | no | — | 12 | Transactions are only recorded in the manifest. Set by the writer option of that name. |
| `unstable_data_overlay_files` | 6 | | no | — | — | Updated values are stored in overlay files. Unstable. |
| `covered_index_metadata` | 7 | 12 | always | — | 12 | An index can carry the values of extra columns. |
| `mixed_data_file_versions` | 8 | | yes | when unused | 12 | The table can hold data files of different versions. |
| `frag_reuse_with_stable_row_ids` | 9 | | yes | when unused | 17 | A table with stable row IDs has a fragment reuse index. |
| `fragment_reuse_index` | 10 | | yes | when no retained version uses it | 13 | Compaction can put off remapping indexes. |
| `spilled_row_lineage` | 11 | | yes | when unused | 14 | Row IDs and row versions can be stored in data files instead of the manifest. |
| `fragment_tree` | 12 | | no | — | — | Reserved. |
| `independent_covering_fields` | 13 | | yes | when unused | 15 | An index declares the columns it is keyed on and the columns it carries separately. |
| `managed_blobs` | 14 | 15 | yes | when no retained version uses it | 14 | Blob objects are stored independently of the data file that refers to them. |
| `non_reusable_field_ids` | 15 | | migration | never | 14 | The ID of a dropped column is never given to another column. |
| `zone_write_seeds` | 16 | 15 | yes | never | 15 | Data files contain statistics that speed up building zone maps. |
| `object_metadata` | 17 | 15 | yes | when unused | 15 | The table stores clustering definitions, or metadata on fragments and index segments. |
| `row_addr_indices` | 18 | 12 | always | — | 15 | A table with stable row IDs has an index that stores row addresses. |
| `inline_deletions` | 19 | 15 | yes | when unused | 15 | Small deletions are stored in the manifest. |
| `local_fragment_aliases` | 20 | | yes | when unused | 16 | An index segment can use its own fragment IDs. |
| `deletion_file_paths` | 21 | 15 | yes | when no retained version uses it | 15 | A fragment can refer to a deletion file by path. |
| `btree_key_layout` | 22 | | no | — | — | Reserved. |
| `decimal32_and_decimal64` | 23 | | yes | when no retained version uses it | 16 | The schema can have 32-bit and 64-bit decimals. |
| `index_feature_flags` | 24 | | no | — | — | Reserved. |
| `index_minor_versions` | 25 | | yes | never | 16 | The table records minor versions of its indexes. |
| `table_uuid` | 26 | | at creation | never | 17 | The table has a persistent UUID. |
| `pinned_features` | 27 | | yes | when unused | 17 | Writers from before editions refuse the table instead of recomputing its features. |

# Table Features

A table records the features it has enabled in its
[feature flags](table/versioning.md#feature-flags). An edition is a named set of features and a
default data file version. Its name is the first major version of Lance that supports it. A table
does not record an edition: software shows the enabled features relative to the newest edition
that they include, such as `15 +stable_row_ids`.

[Table Features and Editions](../guide/table_features.md) explains how to choose and change them.

## Editions

| Edition | Adds | Data file version | Lance |
|---------|------|-------------------|-------|
| `1` | `deletion_files`, `table_config`, `base_paths` | 2.0 | 1.0 and later |
| `6` | | 2.1 | 6.0 and later |
| `12` | `covered_index_metadata`, `mixed_data_file_versions` | 2.2 | 12.0 and later |
| `15` | `inline_deletions`, `object_metadata`, `managed_blobs`, `zone_write_seeds`, `fragment_reuse_index`, `spilled_row_lineage`, `row_addr_indices`, `independent_covering_fields` | 2.2 | 15.0 and later |
| `16` | `deletion_file_paths`, `local_fragment_aliases`, `index_minor_versions`, `non_reusable_field_ids` | 2.2 | 16.0 and later |

An edition also has every feature of the editions before it. New tables that name neither an
edition nor a data file version get edition `12`. Every table has at least edition `1`,
including tables from before editions. Editions `1` and `6` have the same features, so only
the default data file version of a table tells them apart.

When a table uses a feature without its flag, which older releases allowed in some cases, the
next commit sets the flag.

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

*Lance* is the first major version that supports the feature. `1` means 1 or earlier.

| Feature | Bit | Edition | Enable | Disable | Lance | Meaning |
|---------|-----|---------|--------|---------|-------|---------|
| `deletion_files` | 0 | 1 | always | — | 1 | Soft-deleted rows are recorded in deletion files. |
| `stable_row_ids` | 1 | | migration | never | 1 | Rows keep their ID when they are moved or updated. Enabling it also enables `row_addr_indices`. |
| `use_v2_format_deprecated` | 2 | | no | — | 1 | Deprecated and not used. |
| `table_config` | 3 | 1 | always | — | 1 | The table stores configuration. |
| `base_paths` | 4 | 1 | always | — | 1 | Files of the table are in more than one place, as in a shallow clone. |
| `disable_transaction_file` | 5 | | no | — | 1 | Transactions are only recorded in the manifest. Set by the writer option of that name. |
| `unstable_data_overlay_files` | 6 | | no | — | — | Updated values are stored in overlay files. Unstable. |
| `covered_index_metadata` | 7 | 12 | yes | when unused | 11 | An index can carry the values of extra columns. |
| `mixed_data_file_versions` | 8 | 12 | yes | when unused | 12 | The table can hold data files of different versions. |
| `frag_reuse_with_stable_row_ids` | 9 | | yes | when unused | 17 | A table with stable row IDs has a fragment reuse index. |
| `fragment_reuse_index` | 10 | 15 | yes | when no retained version uses it | 13 | Compaction can put off remapping indexes. |
| `spilled_row_lineage` | 11 | 15 | yes | when unused | 14 | Row IDs and row versions can be stored in data files instead of the manifest. |
| `fragment_tree` | 12 | | no | — | — | Reserved. |
| `independent_covering_fields` | 13 | 15 | yes | when unused | 15 | An index declares the columns it is keyed on and the columns it carries separately. |
| `managed_blobs` | 14 | 15 | yes | when no retained version uses it | 14 | Blob objects are stored independently of the data file that refers to them. |
| `non_reusable_field_ids` | 15 | 16 | migration | never | 14 | The ID of a dropped column is never given to another column. |
| `zone_write_seeds` | 16 | 15 | yes | never | 15 | Data files contain statistics that speed up building zone maps. |
| `object_metadata` | 17 | 15 | yes | when unused | 15 | The table stores clustering definitions, or metadata on fragments and index segments. |
| `row_addr_indices` | 18 | 15 | yes | when unused | 15 | A table with stable row IDs can have indexes that store row addresses, as new scalar and full-text indexes do. |
| `inline_deletions` | 19 | 15 | yes | when unused | 15 | Small deletions are stored in the manifest. |
| `local_fragment_aliases` | 20 | 16 | yes | when unused | 16 | An index segment can use its own fragment IDs. |
| `deletion_file_paths` | 21 | 16 | yes | when no retained version uses it | 15 | A fragment can refer to a deletion file by path. |
| `btree_key_layout` | 22 | | no | — | — | Reserved. |
| `decimal32_and_decimal64` | 23 | | yes | when no retained version uses it | 16 | The schema can have 32-bit and 64-bit decimals. |
| `index_feature_flags` | 24 | | no | — | — | Reserved. |
| `index_minor_versions` | 25 | 16 | yes | never | 16 | The table records minor versions of its indexes. |
| `table_uuid` | 26 | | at creation | never | 17 | The table has a persistent UUID. |
| `pinned_features` | 27 | | yes | when unused | 17 | Writers from before editions refuse the table instead of recomputing its features. |

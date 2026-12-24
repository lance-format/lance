# Table Features

A table records the features it has enabled in its
[feature flags](table/versioning.md#feature-flags). An edition is a named set of features and a
default data file version. Its name is the first major version of Lance that supports it. A table
does not record an edition: software shows the enabled features relative to the newest edition
that they include, such as `16 +stable_row_ids`.

[Table Features and Editions](../guide/table_features.md) explains how to choose and change them.

## Editions

| Edition | Adds | Data file version | Lance |
|---------|------|-------------------|-------|
| `14` | `deletion_files`, `table_config`, `base_paths`, `covered_index_metadata`, `row_addr_indices` | 2.1 | 14.0 and later |
| `16` | `inline_deletions`, `deletion_file_paths`, `object_metadata`, `managed_blobs`, `zone_write_seeds` | 2.2 | 16.0 and later |

An edition also has every feature of the editions before it. New tables that name neither an
edition nor a data file version get edition `14` and the `stable` data file version of the
library that creates them.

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

| Feature | Bit | Edition | Enable | Disable | Meaning |
|---------|-----|---------|--------|---------|---------|
| `deletion_files` | 0 | 14 | always | — | Soft-deleted rows are recorded in deletion files. |
| `stable_row_ids` | 1 | | migration | never | Rows keep their ID when they are moved or updated. |
| `use_v2_format_deprecated` | 2 | | no | — | Deprecated and not used. |
| `table_config` | 3 | 14 | always | — | The table stores configuration. |
| `base_paths` | 4 | 14 | always | — | Files of the table are in more than one place, as in a shallow clone. |
| `disable_transaction_file` | 5 | | no | — | Transactions are only recorded in the manifest. Set by the writer option of that name. |
| `unstable_data_overlay_files` | 6 | | no | — | Updated values are stored in overlay files. Unstable. |
| `covered_index_metadata` | 7 | 14 | always | — | An index can carry the values of extra columns. |
| `mixed_data_file_versions` | 8 | | yes | when unused | The table can hold data files of different versions. |
| `frag_reuse_with_stable_row_ids` | 9 | | yes | when unused | A table with stable row IDs has a fragment reuse index. |
| `fragment_reuse_index` | 10 | | yes | when no retained version uses it | Compaction can put off remapping indexes. |
| `spilled_row_lineage` | 11 | | yes | when unused | Row IDs and row versions can be stored in data files instead of the manifest. |
| `fragment_tree` | 12 | | no | — | Reserved. |
| `independent_covering_fields` | 13 | | yes | when unused | An index declares the columns it is keyed on and the columns it carries separately. |
| `managed_blobs` | 14 | 16 | yes | when no retained version uses it | Blob objects are stored independently of the data file that refers to them. |
| `non_reusable_field_ids` | 15 | | migration | never | The ID of a dropped column is never given to another column. |
| `zone_write_seeds` | 16 | 16 | yes | while the table is empty | Data files contain statistics that speed up building zone maps. |
| `object_metadata` | 17 | 16 | yes | when unused | The table stores clustering definitions, or metadata on fragments and index segments. |
| `row_addr_indices` | 18 | 14 | always | — | A table with stable row IDs has an index that stores row addresses. |
| `inline_deletions` | 19 | 16 | yes | when unused | Small deletions are stored in the manifest. |
| `local_fragment_aliases` | 20 | | yes | when unused | An index segment can use its own fragment IDs. |
| `deletion_file_paths` | 21 | 16 | yes | when no retained version uses it | A fragment can refer to a deletion file by path. |
| `btree_key_layout` | 22 | | no | — | Reserved. |
| `decimal32_and_decimal64` | 23 | | yes | when no retained version uses it | The schema can have 32-bit and 64-bit decimals. |
| `index_feature_flags` | 24 | | no | — | Reserved. |
| `index_minor_versions` | 25 | | yes | never | The table records minor versions of its indexes. |
| `table_uuid` | 26 | | at creation | never | The table has a persistent UUID. |
| `pinned_features` | 27 | | yes | when unused | Marks that the features were chosen explicitly. Writers from before editions refuse the table instead of recomputing its features. |

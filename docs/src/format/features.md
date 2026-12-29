# Table Features

A table records the features it has enabled in its
[feature flags](table/versioning.md#feature-flags). An edition is a named set of features and a
default data file version. Its name is the first major version of Lance that supports it. A table
does not record an edition: it has the newest edition whose features are all enabled. Software
shows the other features next to it, as in `17 +stable_row_ids`.

## Editions

| Edition | Features | Data file version | Lance |
|---------|----------|-------------------|-------|
| `17` | `covered_index_metadata`, `mixed_data_file_versions`, `fragment_reuse_index`, `spilled_row_lineage`, `independent_covering_fields`, `managed_blobs`, `non_reusable_field_ids`, `zone_write_seeds`, `object_metadata`, `row_addr_indices`, `inline_deletions`, `local_fragment_aliases`, `deletion_file_paths`, `index_minor_versions`, `pinned_features` | 2.2 | 17.0 and later |

A table that lacks one of these features has no edition. That includes new tables, unless their
creator names an edition.

`17` is the first edition because older versions of Lance drop features that are enabled but
unused. `pinned_features` makes them refuse the table instead, so a table keeps its edition.

When a table uses a feature without its flag, which older releases allowed in some cases, the
next commit sets the flag.

## Features

*Enable* tells how a table gets the feature:

- **always**: every table has it. Its flag is only set while the table uses the feature.
- **yes**: with one metadata commit.
- **migration**: with one commit that also prepares the rows. It conflicts with every concurrent write.
- **at creation**: only when the table is created.
- **no**: it cannot be chosen by name.

*Disable* tells when a table can drop the feature again. A table cannot drop a feature of the
edition it has, or a feature that another enabled feature also enables.

*Lance* is the first major version that supports the feature. `1` means 1 or earlier.

| Feature | Bit | Edition | Enable | Disable | Lance | Meaning |
|---------|-----|---------|--------|---------|-------|---------|
| `deletion_files` | 0 | | always | — | 1 | Soft-deleted rows are recorded in deletion files. |
| `stable_row_ids` | 1 | | migration | never | 1 | Rows keep their ID when they are moved or updated. Also enables `row_addr_indices`. |
| `use_v2_format_deprecated` | 2 | | no | — | 1 | Deprecated and not used. |
| `table_config` | 3 | | always | — | 1 | The table stores configuration. |
| `base_paths` | 4 | | always | — | 1 | Files of the table are in more than one place, as in a shallow clone. |
| `disable_transaction_file` | 5 | | no | — | 1 | Transactions are only recorded in the manifest. Set by the writer option of that name. |
| `unstable_data_overlay_files` | 6 | | no | — | — | Updated values are stored in overlay files. Unstable. |
| `covered_index_metadata` | 7 | 17 | yes | when unused | 11 | An index can carry the values of extra columns. |
| `mixed_data_file_versions` | 8 | 17 | yes | when unused | 12 | The table can hold data files of different versions. |
| `frag_reuse_with_stable_row_ids` | 9 | | yes | when unused | 17 | A table with stable row IDs has a fragment reuse index. |
| `fragment_reuse_index` | 10 | 17 | yes | when no retained version uses it | 13 | Compaction can put off remapping indexes. |
| `spilled_row_lineage` | 11 | 17 | yes | when unused | 14 | Row IDs and row versions can be stored in data files instead of the manifest. |
| `fragment_tree` | 12 | | no | — | — | Reserved. |
| `independent_covering_fields` | 13 | 17 | yes | when unused | 15 | An index declares the columns it is keyed on and the columns it carries separately. |
| `managed_blobs` | 14 | 17 | yes | when no retained version uses it | 14 | Blob objects are stored independently of the data file that refers to them. |
| `non_reusable_field_ids` | 15 | 17 | yes | never | 14 | The ID of a dropped column is never given to another column. |
| `zone_write_seeds` | 16 | 17 | yes | never | 15 | Data files contain statistics that speed up building zone maps. |
| `object_metadata` | 17 | 17 | yes | when unused | 15 | The table stores clustering definitions, or metadata on fragments and index segments. |
| `row_addr_indices` | 18 | 17 | yes | when unused | 15 | A table with stable row IDs can have indexes that store row addresses, as new scalar and full-text indexes do. Also enables `index_minor_versions`. |
| `inline_deletions` | 19 | 17 | yes | when unused | 15 | Small deletions are stored in the manifest. |
| `local_fragment_aliases` | 20 | 17 | yes | when unused | 16 | An index segment can use its own fragment IDs. |
| `deletion_file_paths` | 21 | 17 | yes | when no retained version uses it | 15 | A fragment can refer to a deletion file by path. |
| `btree_key_layout` | 22 | | no | — | — | Reserved. |
| `decimal32_and_decimal64` | 23 | | yes | when no retained version uses it | 16 | The schema can have 32-bit and 64-bit decimals. |
| `index_feature_flags` | 24 | | no | — | — | Reserved. |
| `index_minor_versions` | 25 | 17 | yes | never | 16 | The table records minor versions of its indexes. It also keeps out Lance 15, which corrupts full-text and vector indexes that store row addresses. |
| `table_uuid` | 26 | | at creation | never | 17 | The table has a persistent UUID. |
| `pinned_features` | 27 | 17 | yes | when unused | 17 | Writers older than Lance 17 refuse the table instead of dropping features it does not use. Enabled along with any feature they would drop. |

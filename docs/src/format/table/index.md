# Lance Table Format

## Overview

The Lance table format organizes datasets as versioned collections of fragments, data files, deletion files, and indices. Each version is described by an immutable manifest that references the physical data for that snapshot.

The format is designed for machine learning and highly selective workloads where column additions, index maintenance, and partial rewrites must be cheap. It supports ACID transactions, schema evolution, time travel, and efficient incremental updates through Multi-Version Concurrency Control (MVCC).

## Design Goals

### Two-Dimensional Storage

Rows are partitioned into fragments, and each fragment can contain multiple data files that each provide one or more columns. This lets writers add or backfill columns by attaching new data files to existing fragments instead of rewriting the full table.

### First-Class Indices

Indices are part of the table format lifecycle. The table metadata describes index discovery and transactional coordination, while the detailed search structures remain separate index formats. This gives engines a uniform way to create, drop, update, and query indices without coupling the table format to any single indexing algorithm.

### External Manifest Store

Lance can commit directly to object storage, but deployments may also coordinate commits through an external manifest store. In that model, the external system helps serialize commits and apply governance checks, while the canonical table state is still persisted in the Lance table format.

## Manifest

![Overview](../../images/table_overview.png)

A manifest describes a single version of the dataset.
It contains the complete schema definition including nested fields, the list of data fragments comprising this version, 
a monotonically increasing version number, and an optional reference to the index section that describes a list of index metadata.

`max_allocated_field_id` is optional. If a manifest sets it, the dataset uses non-reusable field IDs from
that version onward. See [Field IDs](schema.md#field-ids).

The field is a high-water mark. It starts at the largest field ID that the activation manifest
references. It then records the largest ID assigned after activation. When a manifest sets it:

- Every field ID of 0 or greater in the manifest schema, a `DataFile.fields` mapping, or an overlay
  mapping must be less than or equal to `max_allocated_field_id`.
- A writer must not lower `max_allocated_field_id` from the value in the previous manifest.
- A writer must not assign a previously allocated field ID to another field.
- A writer that adds fields must assign IDs greater than the previous `max_allocated_field_id` and
  set the new high-water mark to at least the largest ID it assigned. The writer must fail if an
  assigned ID does not fit in an `int32`.

<details>
<summary>Manifest protobuf message</summary>

```protobuf
%%% proto.message.Manifest %%%
```

</details>

The manifest also has a `config` map for table-level configuration. Keys prefixed with
`lance.` are reserved for the Lance library; conforming readers and writers are expected
to recognize and honor them. See the [Table Config Specification](table_config.md) for
the full list of known `lance.` configuration keys and their meanings.

### Table UUID

`table_uuid` is an optional, persistent identifier for a table, independent of its
location and version.

Table UUIDs are opt-in at creation. When enabled, writers must generate a new random
UUID for the first committed manifest. The nil UUID is invalid. Readers must accept
any non-nil UUID.

The manifest must contain `table_uuid` if and only if the [writer flag](versioning.md)
`FLAG_TABLE_UUID` is set. Bit 26 of `reader_feature_flags` must be clear.

All subsequent versions and branches must preserve the UUID or its absence.
Shallow and deep clones inherit whether the feature is enabled. Each enabled clone
must generate its own random UUID.

If a writer observes that the latest manifest's `table_uuid` differs from that of
the version the transaction read, including when exactly one is absent, it must
reject the commit.

A restore must preserve the current table's UUID or its absence. It must fail
if the target has a UUID and the current table has a different UUID or none. Otherwise a manifest left by a previous table at the same location could be restored under the new table's identity.

Two absent UUIDs do not establish table identity.
This specification does not yet define how to add a UUID to an existing table.

### Manifest File Layout

A manifest file holds the `Manifest` message, optional sections that the message points to,
and a 16-byte footer. All integers are little-endian.

```
[u32 length][IndexSection]     <- Manifest.index_section (optional)
[u32 length][Transaction]      <- Manifest.transaction_section (optional)
[u32 length][Manifest]         <- position in the footer
[i64 position][i16 major version][i16 minor version]["LANC"]
```

Each position is a byte offset from the start of the file to a length prefix. The length
counts the message bytes and excludes the prefix itself. Readers must locate sections by
position: the order of the sections is not significant, and other data may precede them.

Writers must place the footer immediately after the `Manifest` message.

A writer must encode each non-repeated field of `Manifest` at most once. Protobuf otherwise
lets a later occurrence override an earlier one, so a reader could not trust a value until it
had read the whole message.

### Partial Reads

A reader may decode only some fields of a manifest, for example to find the index section
without decoding the fragments. Fields may appear in any order, so a reader must not infer
from one field that another is absent.

A reader that does this must follow these rules:

- All bytes, including those of the sections, must come from the same object. The object at a
  path can be replaced, for example when a table is dropped and recreated. A reader that
  issues more than one request must ensure that they all read the same object, for example
  with requests conditional on its ETag.
- `version` must be nonzero and must match the version the reader requested.
- The reader must check `reader_feature_flags` before it interprets any other field or
  section. If it uses the result to modify the table or delete its files, it must also check
  `writer_feature_flags`. See [Format Versioning](versioning.md).
- The reader must reach the end of the message before it treats a field it has not seen as
  absent or at its default value, or a repeated or map field as complete. If it stops earlier
  for any reason, the state of an unseen field is unknown, not absent.
- The reader must also read every field that this specification requires to interpret the
  fields it uses. For example, `base_paths` is required to resolve a `base_id`.
- The reader must read every field that can reference a file before it decides that a file is
  unreferenced.
- A writer must decode the whole message before it writes a manifest derived from it.

## Schema & Fields

The schema of the table is written as a series of fields, plus a schema metadata map.
The data types generally have a 1-1 correspondence with the Apache Arrow data types.
Each field, including nested fields, have a unique integer id. At initial table creation time, fields are assigned ids in depth-first order.
Afterwards, field IDs are assigned incrementally for newly added fields.

Column encoding configurations are specified through field metadata using the `lance-encoding:` prefix.
See [File Format Encoding Specification](../file/encoding.md) for details on available encodings, compression schemes, and configuration options.

For complete schema specification details including supported data types, field ID assignment, and metadata handling,
see the [Schema Format Specification](schema.md).

<details>
<summary>Field protobuf message</summary>

```protobuf
%%% proto.message.lance.file.Field %%%
```

</details>

### Unenforced Primary Key

Lance supports defining an unenforced primary key through field metadata.
This is useful for deduplication during merge-insert operations and other use cases that benefit from logical row identity.
The primary key is "unenforced" meaning Lance does not always validate uniqueness constraints.
Users can use specific workloads like merge-insert to enforce it if necessary.
The primary key is fixed after initial setting and must not be updated or removed.

A primary key field must satisfy:

- The field, and all its ancestors, must not be nullable.
- The field must be a leaf field (primitive data type without children).
- The field must not be within a list or map type.

When using an Arrow schema to create a Lance table, add the following metadata to the Arrow field to mark it as part of the primary key:

- `lance-schema:unenforced-primary-key`: Set to `true`, `1`, or `yes` (case-insensitive) to indicate the field is part of the primary key.
- `lance-schema:unenforced-primary-key:position` (optional): A 1-based integer specifying the position within a composite primary key.

For composite primary keys with multiple columns, the position determines the primary key field ordering:

- When positions are specified, fields are ordered by their position values (1, 2, 3, ...).
- When positions are not specified, fields are ordered by their schema field id.
- Fields with explicit positions are ordered before fields without.

## Fragments

![Fragment Structure](../../images/fragment_structure.png)

A fragment represents a horizontal partition of the dataset containing a subset of rows.
Each fragment has a unique `uint32` identifier assigned incrementally based on the dataset's maximum fragment ID.
Each fragment consists of one or more data files storing columns, plus an optional deletion file.
If present, the deletion file stores the positions (0-based) of the rows that have been deleted from the fragment.
The fragment tracks the total row count including deleted rows in its physical rows field.
Column subsets can be read without accessing all data files, and each data file is independently compressed and encoded.

<details>
<summary>DataFragment protobuf message</summary>

```protobuf
%%% proto.message.DataFragment %%%
```

</details>

### Data Evolution

This fragment design enables a new concept called data evolution, which means efficient schema evolution (add column, update column, drop column) with backfill.
For example, when adding a new column, new column data are added by appending new data files to each fragment, with values computed for all existing rows in the fragment.
There is no need to rewrite the entire table to just add data for a single column.
This enables efficient feature engineering and embedding updates for ML/AI workloads.

Each data file should contain a distinct set of field ids. 
It is not required that all field ids in the dataset schema are found in one of the data files. 
If there is no corresponding data file, that column should be read as entirely `NULL`.

Field ids might be replaced with `-2`, a tombstone value. 
In this case that column should be ignored. This used, for example, when rewriting a column: 
The old data file replaces the field id with `-2` to ignore the old data, and a new data file is appended to the fragment.

Every negative field id is reserved for system use and never names a field of the
dataset schema. A reader MUST skip any negative id when it projects the dataset schema
onto a data file, rather than treat it as a schema field or reject the file. Besides
`-1` (not yet assigned; only ever exists in memory and must not be written) and the
`-2` tombstone above, `-3`, `-4` and `-5` are the hidden `_rowid`,
`_row_created_at_version` and `_row_last_updated_at_version` columns that hold a
fragment's row lineage sequences when they are not stored in the manifest; see
[Row ID and Lineage](row_id_lineage.md). Such a column always lives in one of the
fragment's `files`, next to user columns or in a file holding nothing else, and at
most one file of a fragment may carry each of these ids.

### Fragment Metadata

Like `Manifest.table_metadata`, `DataFragment.metadata` is a `map<string, string>`
for arbitrary metadata associated with the fragment. It may be empty. Use namespaced
keys and small values. Any metadata stored here must remain valid regardless of
operations on the same fragment, including column replacement, overlays, and deletions.

- Changes to the same fragment preserve all entries, including unknown ones.
- New fragments do not automatically inherit metadata from their inputs.

A nonempty map requires `FLAG_OBJECT_METADATA` (`1 << 17`) in
`writer_feature_flags`. Readers may ignore it.

## Data Files

Data files store column data for a fragment using the Lance file format.
Each data file stores a subset of the columns in the fragment.
Field IDs are assigned either sequentially based on schema position (for Lance file format v1) 
or independently of column indices due to variable encoding widths (for Lance file format v2).

<details>
<summary>DataFile protobuf message</summary>

```protobuf
%%% proto.message.DataFile %%%
```

</details>

!!! note "Field-to-column mapping differs between data storage versions"

    In **2.0**, all fields (including non-leaf fields like struct and list containers) are assigned
    sequential column indices in `column_indices`.

    In **2.1+**, non-leaf fields (unpacked structs, list containers) are assigned `-1` in
    `column_indices` because their validity information is folded into repetition/definition
    levels. Only leaf fields and packed structs have column indices.

    See the [5.0.0 migration guide](../../guide/migration.md#500) for a detailed example.

### File Metadata Size Hints

`DataFile.file_metadata_size_bytes` and `IndexFile.file_metadata_size_bytes`
record the size in bytes of a file's metadata suffix, or 0 if unknown. For a
Lance file of format version 2.0 or later, this is the file size minus the
position of global buffer 0, which holds the file's `FileDescriptor`. That
position is stored in the first entry of the global buffer offset table, which
the footer locates; see the [file layout](../file/index.md#detailed-overview).
It is always 0 for legacy (0.1) files and for index files in other formats.
Writers record either this exact value or 0.

The hint is advisory: it lets a reader fetch the last
`file_metadata_size_bytes` bytes of the file before decoding the footer. The
footer stays authoritative. Readers must ignore a value larger than the file
and read any metadata the footer references outside the hinted range.

## Deletion Files

Deletion files (a.k.a. deletion vectors) track deleted rows without rewriting data files.
Each fragment can have at most one deletion file per version. Files live under the dataset
root selected by `base_id` (or the current dataset root when `base_id` is unset).

A deletion vector can be stored in three ways, and `path` and `inline` cannot both be set.

When `path` and `inline` are unset, the file path is derived from the fragment metadata as
`{root}/_deletions/{fragment_id}-{read_version}-{id}.{extension}` (requires `FLAG_DELETION_FILES`).
Because `fragment_id` is part of the filename, a fragment with a derived deletion file cannot be
assigned a different `fragment_id` at commit time.

When `DeletionFile.path` is set, the file is at `{root}/{path}`. The path must be a normalized relative
object path under `_deletions/` (no leading or trailing `/`, and no empty, `.`, or `..` segments). Its
extension must match `file_type`, using `.arrow` for the Arrow IPC format and `.bin` for the Roaring bitmap
format. Because the path does not depend on `fragment_id`, it stays valid if the fragment is renumbered.
Each new deletion file is written to a new, unique path (for example, derived from a UUID), so existing
files are never overwritten. Setting `path` requires `FLAG_DELETION_FILE_PATHS` (`2^21`) in both reader and
writer feature flags, and the writer flag remains set on subsequent versions.

When `DeletionFile.inline` is set, the deletion vector is stored directly in the manifest as a
Roaring bitmap with no external file (requires `FLAG_INLINE_DELETIONS`).

Deletion files support two storage formats.
The Arrow IPC format (`.arrow` extension) stores a flat UInt32Array of deleted row offsets and is efficient for sparse deletions.
The Roaring Bitmap format (`.bin` extension) stores a compressed roaring bitmap and is efficient for dense deletions.
Readers must filter rows whose offsets appear in the deletion file for the fragment.

Deletions can be materialized by rewriting data files with deleted rows removed.
However, this invalidates row addresses and requires rebuilding indices, which can be expensive.

<details>
<summary>DeletionFile protobuf message</summary>

```protobuf
%%% proto.message.DeletionFile %%%
```

</details>

## Data Overlay Files

!!! warning "Experimental"

    This feature is currently experimental and not yet supported in any library.

<!-- TODO: When overlay file support is implemented, update this note to state
     the released version that first supports the feature. -->

!!! note "Overlay files require feature flag 64 (data overlay files)"

Overlay files supply new values for a subset of cells within
a fragment without rewriting the base data files. They make updates cheap when only
a small percentage of rows and/or columns change: a writer appends a small file
carrying just the changed cells instead of rewriting whole columns or moving rows
to a new fragment.

For the full specification — coverage and resolution rules, dense vs. sparse layout,
versioning, index integration, compaction, and a worked example — see the
[Data Overlay Files Specification](data_overlay_file.md).



## Related Specifications

### Blob v2

Logical blob inputs, physical descriptors, payload objects, and snapshot ownership.

See [Blob v2 Specification](blob.md)

### Table Config

Standard `lance.`-prefixed table configuration keys and their meanings.

See [Table Config Specification](table_config.md)

### Storage Layout

File organization, base path system, and multi-location storage.

See [Storage Layout Specification](layout.md)

### Transactions

MVCC, commit protocol, transaction types, and conflict resolution.

See [Transaction Specification](transaction.md)

### Row Lineage

Row address, Stable row ID, row version tracking, and change data feed.

See [Row ID & Lineage Specification](row_id_lineage.md)

### Indices

Vector indices, scalar indices, full-text search, and index management.

See [Index Formats](../index/index.md)

### Versioning

Feature flags and format version compatibility.

See [Format Versioning Specification](versioning.md)

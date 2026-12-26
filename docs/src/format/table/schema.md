# Schema Format Specification

## Overview

The schema describes the structure of a Lance table, including all fields, their data types, and metadata.
Schemas use a logical type system where data types are represented as strings that map to Apache Arrow data types.
Each field in the schema has a unique identifier (field ID) that enables robust schema evolution and version tracking.

!!! note

    Logical types are currently being simplified through discussion [#5864](https://github.com/lance-format/lance/discussions/5864).
    Proposed changes include consolidating encoding-specific variants (e.g., `large_string` and `string`, `large_binary` and `binary`)
    into single logical types with runtime optimization. Additionally, [#5817](https://github.com/lance-format/lance/discussions/5817) proposes adding
    `string_view` and `binary_view` types. This document describes the current implementation.

## Data Types

Lance supports a comprehensive set of data types that map to Apache Arrow types.
Data types are represented as strings in the schema and can be grouped into several categories.

### Primitive Types

| Logical Type | Arrow Type | Description |
|---|---|---|
| `null` | `Null` | Null type (no values) |
| `bool` | `Boolean` | Boolean (true/false) |
| `int8` | `Int8` | Signed 8-bit integer |
| `uint8` | `UInt8` | Unsigned 8-bit integer |
| `int16` | `Int16` | Signed 16-bit integer |
| `uint16` | `UInt16` | Unsigned 16-bit integer |
| `int32` | `Int32` | Signed 32-bit integer |
| `uint32` | `UInt32` | Unsigned 32-bit integer |
| `int64` | `Int64` | Signed 64-bit integer |
| `uint64` | `UInt64` | Unsigned 64-bit integer |

### Floating Point Types

| Logical Type | Arrow Type | Description |
|---|---|---|
| `halffloat` | `Float16` | IEEE 754 half-precision floating point (16-bit) |
| `float` | `Float32` | IEEE 754 single-precision floating point (32-bit) |
| `double` | `Float64` | IEEE 754 double-precision floating point (64-bit) |

### String and Binary Types

| Logical Type | Arrow Type | Description |
|---|---|---|
| `string` | `Utf8`, `Utf8View` | Variable-length UTF-8 encoded string |
| `binary` | `Binary`, `BinaryView` | Variable-length binary data |
| `large_string` | `LargeUtf8` | Variable-length UTF-8 string (supports large offsets) |
| `large_binary` | `LargeBinary` | Variable-length binary data (supports large offsets) |

### Decimal Types

Decimal types support arbitrary-precision numeric values. The format is: `decimal:<bit_width>:<precision>:<scale>`

| Logical Type | Arrow Type | Precision | Example |
|---|---|---|---|
| `decimal:32:P:S` | `Decimal32` | Up to 9 digits | `decimal:32:9:2` |
| `decimal:64:P:S` | `Decimal64` | Up to 18 digits | `decimal:64:18:4` |
| `decimal:128:P:S` | `Decimal128` | Up to 38 digits | `decimal:128:10:2` (10 total digits, 2 after decimal) |
| `decimal:256:P:S` | `Decimal256` | Up to 76 digits | `decimal:256:20:5` |

- **Precision (P)**: Total number of digits (1-9 for Decimal32, 1-18 for Decimal64, 1-38 for Decimal128, up to 76 for Decimal256)
- **Scale (S)**: Number of digits after the decimal point. For `decimal:32` and `decimal:64`,
  0 ≤ S ≤ P, so an Arrow `Decimal32` or `Decimal64` with a negative scale has no Lance logical type
  and writers reject it. For `decimal:128` and `decimal:256`, -128 ≤ S ≤ P; a negative scale is
  allowed, as in Arrow, and implementations must round-trip it.

#### Decimal32 and Decimal64

`decimal:32` and `decimal:64` require format version 2.3 or later. The rules below apply to any
field, at any nesting depth, whose logical type is one of them or is a `fixed_size_list`, possibly
nested, whose element type is one of them:

- A Lance file whose schema contains such a field, including an index file, must use file version
  2.3 or later.
- A table whose schema contains such a field must have data storage version
  (`Manifest.data_format.version`) 2.3 or later and must set `FLAG_DECIMAL32_AND_DECIMAL64` (`2^23`)
  in both `reader_feature_flags` and `writer_feature_flags`; see
  [Feature Flags](versioning.md#feature-flags). A writer sets both bits in every commit whose schema
  contains such a field. Once set, dropping the field, overwriting the table, or restoring an older
  version does not clear them, and a clone of a version that sets them also sets them.

Readers reject as invalid a `decimal:32` or `decimal:64` type whose precision or scale is out of
range, a file below version 2.3 whose schema contains such a field, and a manifest whose schema
contains such a field but has a data storage version below 2.3 or does not set both bits.

Lance releases that predate these logical types cannot parse them. A data storage version of 2.3
alone does not tell a client whether it can read the table, and older releases do not reject a
commit on that basis. The feature flag does both: a client that does not implement these types
refuses to read or write a table that sets it, including an append that would leave the new fields
null. This guarantee covers only clients that enforce feature flags.

### Date and Time Types

| Logical Type | Arrow Type | Description |
|---|---|---|
| `date32:day` | `Date32` | Date (days since epoch) |
| `date64:ms` | `Date64` | Date (milliseconds since epoch) |
| `time32:s` | `Time32` | Time (seconds since midnight) |
| `time32:ms` | `Time32` | Time (milliseconds since midnight) |
| `time64:us` | `Time64` | Time (microseconds since midnight) |
| `time64:ns` | `Time64` | Time (nanoseconds since midnight) |
| `duration:s` | `Duration` | Duration (seconds) |
| `duration:ms` | `Duration` | Duration (milliseconds) |
| `duration:us` | `Duration` | Duration (microseconds) |
| `duration:ns` | `Duration` | Duration (nanoseconds) |

### Timestamp Types

A timestamp uses `timestamp:<unit>:<timezone>`. The unit is `s` (seconds), `ms` (milliseconds),
`us` (microseconds), or `ns` (nanoseconds).

The timezone is the entire suffix after the second colon. It can be a timezone name or a fixed
offset. Use `-` when the timestamp has no timezone.

- `timestamp:us:UTC` - Microsecond precision timestamp in UTC
- `timestamp:ms:America/New_York` - Millisecond precision timestamp in America/New_York timezone
- `timestamp:us:+08:00` - Microsecond precision timestamp with a fixed UTC offset of +08:00
- `timestamp:ns:-` - Nanosecond precision timestamp with no timezone

### Complex Types

#### Struct Type

A struct is a container for named fields with heterogeneous types.

| Logical Type | Arrow Type | Description |
|---|---|---|
| `struct` | `Struct` | Composite type containing multiple named fields |

Each child follows the struct in the flat field list and references the struct's `id` through
`parent_id`. See [Nested Structure](#nested-structure).

#### List Types

Lists represent variable-length arrays of a single type.

| Logical Type | Arrow Type | Description |
|---|---|---|
| `list` | `List` | Variable-length list of values |
| `list.struct` | `List(Struct)` | Variable-length list of struct values |
| `large_list` | `LargeList` | Variable-length list (supports large offsets) |
| `large_list.struct` | `LargeList(Struct)` | Variable-length list of struct values (large offsets) |

The element type is specified as a child field.

#### Fixed-Size List Types

Fixed-size lists have a predetermined size known at schema definition time.
Format: `fixed_size_list:<element_type>:<size>`

| Logical Type | Description | Example |
|---|---|---|
| `fixed_size_list:float:128` | Fixed-size list of 128 floats | Vector embeddings (128-dimensional) |
| `fixed_size_list:int32:10` | Fixed-size list of 10 integers | |

Special extension types:
- `fixed_size_list:lance.bfloat16:256` - Fixed-size list of bfloat16 values

#### Fixed-Size Binary Type

Fixed-size binary data with a predetermined size in bytes.
Format: `fixed_size_binary:<size>`

| Logical Type | Description | Example |
|---|---|---|
| `fixed_size_binary:16` | Fixed-size binary of 16 bytes | MD5 hash |
| `fixed_size_binary:32` | Fixed-size binary of 32 bytes | SHA-256 hash |

#### Dictionary Type

Dictionary-encoded data with separate keys and values.
Format: `dict:<value_type>:<key_type>:<ordered>`

- **Value type**: The type of dictionary values
- **Key type**: The type used for dictionary indices (typically int8, int16, or int32)
- **Ordered**: Boolean indicating if dictionary values are sorted (currently not fully supported)

Example: `dict:string:int16:false` - Dictionary-encoded strings with int16 keys

#### Map Type

Key-value pairs stored in a structured format.

| Logical Type | Arrow Type | Description |
|---|---|---|
| `map` | `Map` | Key-value pairs (currently supports unordered keys only) |

Maps have key and value types specified as child fields.

### Extension Types

Lance supports custom extension types that provide semantic meaning on top of Arrow types.

#### Blob Type

Blob v2 uses the `lance.blob.v2` Arrow extension marker on a struct field.
Its accepted logical schemas and stored descriptor are defined in the
[Blob v2 Specification](blob.md). The `blob` logical type below describes the
earlier binary blob representation.

Represents large binary data stored externally.

| Logical Type | Description |
|---|---|
| `blob` | Large binary data with external storage reference |
| `json` | JSON-encoded data stored as binary |

Blob types are stored as large binary data with metadata describing storage location.

#### BFloat16 Type

Brain float (bfloat16) is a 16-bit floating point format optimized for ML.
Used within fixed-size lists: `fixed_size_list:lance.bfloat16:SIZE`

## Field IDs

Field IDs are unique integer identifiers assigned to each field in a schema.
They are essential for robust schema evolution, as they allow fields to be renamed or reordered without breaking references.

### Field ID Assignment

**Initial assignment:**
When a table is created, a writer either assigns every field an ID in depth-first order, starting
from 0, or takes the IDs supplied with the input schema, such as the Arrow field metadata
`lance:field_id`. When the input supplies IDs, a field without one receives an ID greater than the
largest supplied ID, in depth-first order.

A negative supplied ID counts as no ID. Supplied IDs must be unique across all fields including
nested fields, and every field ID of the new table must be less than 2^30 (1073741824), which
leaves room for about a billion fields added later. A writer that takes supplied IDs rejects input
that breaks these rules instead of renumbering it. It cannot tell where they came from: a schema
copied from another table carries that table's IDs, so a caller that does not intend them must not
supply them. The limit covers IDs a caller supplies. A MemWAL generation keeps its base table's IDs,
which can be larger because an existing table may assign IDs past the limit.

These rules apply only when a table is created. A field added to an existing table receives its ID
as described under "New field assignment", and an Overwrite assigns IDs as described in
[Schema Evolution](#schema-evolution).

Nested fields are linked via the `parent_id` field in the protobuf message. For example, if field "c" (id: 2) is a struct containing fields "x", "y", "z", those child fields will have `parent_id: 2`. Top-level fields have `parent_id: -1`.

Example with nested structure:
```
Field order: a, b, c.x, c.y, c.z, d

Assigned IDs with parent relationships:
- a: 0 (parent_id: -1)
- b: 1 (parent_id: -1)
- c: 2 (parent_id: -1, struct type)
- c.x: 3 (parent_id: 2)
- c.y: 4 (parent_id: 2)
- c.z: 5 (parent_id: 2)
- d: 6 (parent_id: -1)
```

Note: A `parent_id` of -1 indicates a top-level field. For nested fields, `parent_id` references the ID of the parent field. Child fields reference their parent via `parent_id` rather than being stored as separate "children" arrays in the protobuf message (though the Rust in-memory representation maintains a children vector for convenience).

**New field assignment (incremental):**

`Manifest.max_allocated_field_id` selects between two behaviors:

- If the manifest does not set the field, the dataset uses the legacy behavior. A writer may choose
  the next ID from fields the current version still references. It may therefore reuse the ID of a
  dropped field.
- If the manifest sets the field, the dataset uses non-reusable field IDs. A writer assigns each new field
  an ID greater than `max_allocated_field_id`. It does not reuse an ID dropped or replaced after
  activation.

For non-reusable field IDs, a caller cannot choose the ID of a field added to an existing table. An
Arrow schema may carry field-ID metadata, but the writer discards that metadata for new fields and
assigns the IDs. The IDs do not have to be consecutive, which leaves room for a future reservation
mechanism.

The first manifest that sets `max_allocated_field_id` initializes it to the largest field ID of 0
or greater in the manifest schema, base data files, and overlay files. Earlier versions keep the
legacy behavior. Activation cannot recover an ID that an earlier version dropped or reused.

`max_allocated_field_id` stores the allocator state. `FLAG_NON_REUSABLE_FIELD_IDS` tells writers that they
must honor that state. A legacy manifest sets neither value. An activated manifest sets both. A manifest
that sets only one is invalid. The reader flag for non-reusable field IDs must remain unset because the
feature does not change read behavior.

A dataset changes to non-reusable field IDs through an explicit migration commit or atomically
when allocating a clustering definition. The latter commit also sets `FLAG_OBJECT_METADATA`.
Deployments that meet its [writer-compatibility requirement](clustering.md#reader-and-writer-compatibility)
already satisfy the operator precondition for this implicit activation. Before activation,
operators must ensure that all clients that can write to the dataset enforce writer feature flags,
rejecting writes when they do not support a required flag. Clients that ignore these flags must no
longer write to the dataset: they may discard the high-water mark and allow field IDs to be reused.

A dataset cannot return to the legacy behavior. After activation, a restore must fail if it targets
a version that does not set `max_allocated_field_id`. Before activation, different fields may have
used the same ID in different versions. For example, an old version may assign ID 1 to an integer
field `x`, while the activation version assigns it to a string field `y`. Restoring the old version
would make ID 1 refer to `x` again. Keeping the current high-water mark prevents future allocation
from reusing IDs, but does not resolve this existing conflict. Reading old versions remains supported.

### Field ID Properties

- **Preserved**: A field keeps the same ID for as long as the field exists.
- **Unique**: No two fields in one dataset version have the same ID.
- **Sparse**: The field IDs in one version do not have to be consecutive.

When `max_allocated_field_id` is set, two more properties apply:

- **Not reassigned**: After activation, a writer must not assign a field's ID to another field,
  even after the original field is dropped or replaced.
- **Increasing**: Every new ID is greater than the activation high-water mark and every ID assigned
  after activation.

A field ID is unique within one branch of one dataset. It is not unique across datasets or across
branches that changed independently. A reference stored outside the dataset must name the dataset
and branch as well as the field ID.

Two branches can assign the same field ID after they diverge. Lance does not yet merge branches. A
future merge operation must fail if the branches assigned the same ID to different fields. It must
not pick one field, change an ID stored by an existing version, or match the fields by name.

### Using Field IDs

When referencing fields internally within the format, use the field ids rather than field names or positions.

## Field Metadata

Fields can carry additional metadata as key-value pairs to configure encoding, primary key behavior, and other properties.

### Primary Key Metadata

Primary key configuration is handled by two protobuf fields in the Field message:
- **unenforced_primary_key** (bool): Whether this field is part of the primary key
- **unenforced_primary_key_position** (uint32): Position in primary key ordering (1-based for ordered, 0 for unordered)

For detailed discussion on primary key configuration, see [Unenforced Primary Key](index.md#unenforced-primary-key) in the table format overview.

### Clustering Key Metadata

Clustering key configuration uses a single protobuf field in the Field message:
- **unenforced_clustering_key_position** (uint32): 1-based position in clustering key ordering. 0 means not a clustering key field.

Clustering keys hint at the physical ordering of data within a table. Unlike primary keys,
clustering key fields may be nullable. This metadata enables query engines to perform
optimizations such as storage-partitioned joins.

### Encoding Metadata

Column encoding configurations are specified with the `lance-encoding:` prefix.
See [File Format Encoding Specification](../file/encoding.md) for complete details on available encodings.

### Arrow Extension Type Metadata

Custom Arrow extension types may have metadata under the `ARROW:extension:` namespace
(e.g., `ARROW:extension:name`).

## Schema Protobuf Definition

The schema is serialized using protobuf messages. Key messages include:

### Field Message

```protobuf
%%% proto.message.lance.file.Field %%%
```

When `type` is omitted, it decodes as `PARENT` (0), even for scalar and list fields.
Use `logical_type` for the data type and `parent_id` for nesting.

- **id**: Unique field identifier (int32)
- **name**: Field name (string)
- **type**: Field type enum (PARENT, REPEATED, or LEAF)
- **logical_type**: Logical type string representation (string) - e.g., "int64", "struct", "list"
- **nullable**: Whether the field can be null (bool)
- **parent_id**: Parent field ID for nested fields; -1 for top-level fields (int32)
- **metadata**: Key-value pairs for additional configuration (map<string, bytes>)
- **unenforced_primary_key**: Whether this field is part of the primary key (bool)
- **unenforced_primary_key_position**: Position in primary key ordering (uint32, 0 = unordered)

### Schema Message

The complete schema is represented as a collection of top-level fields plus metadata.

## Schema Evolution

Field IDs enable efficient schema evolution:

- **Add Column**: Assign a new field ID and add to schema
- **Drop Column**: Remove the field from the schema; when `max_allocated_field_id` is set, later
  versions must not reuse its ID
- **Rename Column**: Change field name; ID remains the same
- **Reorder Columns**: Change field order in schema; IDs remain the same
- **Metadata or Nullability Change**: Preserve the field ID
- **Type Replacement**: A cast creates a replacement field with a new ID and retires the old
  identity. Only [type promotion](#table-level-type-promotion) may change a live field's type in place
- **Overwrite**: When `max_allocated_field_id` is set, replace all fields and assign every field,
  including nested fields, a new ID above the previous high-water mark. This applies even when
  names and types are unchanged. References to old field IDs do not identify the replacement fields

The use of field IDs ensures that data files can be correctly interpreted even as the schema changes over time.

### Table-Level Type Promotion

Type promotion widens a top-level primitive field while preserving its
ID, name, position, nullability and metadata. These rules apply regardless
of the transaction API used to commit the change. Readers can interpret
a promoted field from the snapshot and its files alone, even after the
transaction history expires.

#### Supported conversions

Both types use the [`Field.logical_type` encoding](#data-types).
Readers and writers must reject empty or malformed types and any pair
outside this table.

| Source | Target | Conversion |
|---|---|---|
| `int32` | `int64` | Sign-extend the value. |
| `float` | `double` | Convert finite values exactly, including subnormals. Preserve the sign of zero and infinity. Convert a NaN to a NaN with the same sign. |
| `decimal:W:P:S` | `decimal:W:Q:S` | Require `1 <= P < Q`. Keep the unscaled integer, bit width and scale unchanged. |

Both decimal types must meet the [decimal rules](#decimal-types),
including the version and flag requirements for Decimal32 and Decimal64.
All conversions preserve nulls. Converting through a supported intermediate
type must give the same logical result as converting directly to the target.
A promotion produces no row changes, does not advance the field ID allocator
and does not change row versions.

Changing timestamp resolution is not a promotion. Finer units can
overflow the timestamp's integer range and coarser units can lose precision.
Adding a pair and its conversion rules needs no new feature flag because
older readers and writers reject unknown pairs. Changing the meaning of
an existing pair requires a separate compatibility flag.

#### Publishing a promotion

The table must already use [non-reusable field IDs](#field-id-assignment).
The field's current logical type and the requested target must form a
[supported pair](#supported-conversions). With no active entry, record
the current type as `FieldPromotion.source_logical_type`. With an active
entry, keep the original source type and require that it also form a
supported pair with the new target. For example, after widening
`decimal:64:9:2` to `decimal:64:12:2` and then to `decimal:64:15:2`,
the entry still records `decimal:64:9:2`. Files at any precision from 9
through 15 with the same bit width and scale remain readable.

Check each live binding against the [file mapping and type rules](#reading-and-writing-files)
using the field's type and any existing entry before the promotion.
Each binding must select a top-level primitive in a data file of version
2.1 or later. Without an entry, its stored type must match the current
type. Each binding carried forward must also satisfy the stored type
rule for the original source and the new target. Files that do not bind
the field impose no version requirement.

In one atomic commit, the writer must change the logical type to the
target, publish the entry in `Manifest.field_promotions`, set
`FLAG_TYPE_PROMOTION` in both [feature words](versioning.md#current-feature-flags)
and apply the [index coverage rules](../index/index.md#type-promotion).
Only files and segments carried over from the preceding snapshot may
use a narrower type. New data and index segments must use the field's
logical type in the resulting snapshot. Reject writes to the field
prepared before an intervening promotion, even if the entry has since
been removed and the field ID and file paths are unchanged.

#### Manifest invariants

Each `FieldPromotion` requires a distinct, present, nonnegative `field_id`
that names a top-level primitive in the manifest. Its `source_logical_type`
and the field's current `logical_type` must form a
[supported pair](#supported-conversions), with the latter as the target.
Readers and writers must reject a manifest that violates these rules or the
[feature flag requirements](versioning.md#current-feature-flags).

<details>
<summary>FieldPromotion protobuf message</summary>

```protobuf
%%% proto.message.FieldPromotion %%%
```

</details>

#### Writer restrictions and entry lifetime

When publishing or retaining an entry, the writer must ensure the table
has no MemWAL state. The field must have no metadata keys beginning with
`ARROW:extension:` or `lance-encoding:`. It must have `unenforced_primary_key`
false and `unenforced_clustering_key_position` zero. No clustering definition
or live overlay mapping may reference it. Readers must not reject a
manifest solely for violating these writer restrictions.

Track the entry by ID across renames, reordering and rewrites. A writer
may remove it only after verifying that every live data file binding uses
the target type and no retained index segment stores narrower keys,
carried values or statistics for the field. This includes intermediate
types and segments with empty coverage. A
[covering declaration](../index/index.md#serving-carried-columns) alone
does not imply that the segment stores the field. If the writer cannot
verify a retained segment, it must keep the entry.

Removing the entry lifts these writer restrictions for the field.
The MemWAL restriction ends when the last entry is removed. Both feature
bits remain set.

Remove the entry when dropping or replacing the field, including on
overwrite. Never transfer it by name. A clone or restore inherits the
selected snapshot's schema, entries, files and indices together. Its
files and segments count as carried over from the selected snapshot.
Restore still obeys the [field ID rules](#field-id-assignment) and retains
the required feature bits. Reading an earlier version uses its own schema.

#### Reading and writing files

Apply the following steps to each entry in `Manifest.field_promotions`.

1. For each fragment, find the live binding of the promoted ID in
   `DataFile.fields`. A missing binding still yields a column of nulls
   in the target type. Reject duplicate live bindings.
2. For a bound field, require a data file of version 2.1 or later.
   Reject the binding unless the [field-to-column mapping](index.md#field-to-column-mapping)
   unambiguously selects a top-level primitive.
3. Accept a stored type `T` if it is the source or the target, or if both
   `(source, T)` and `(T, target)` are [supported pairs](#supported-conversions).
   Reject all other types. Decode each file using its stored type and
   convert directly from that type to the target unless they already
   match. Without an entry, no such widening is permitted.
4. Evaluate predicates and return values in the target type. Use file
   statistics for pruning only when their interpretation in the target
   type proves that no matching row can be skipped. Otherwise read the
   candidate rows. Never narrow a predicate operand to the source type.

While the entry is present, writers must enforce the same version and
mapping requirements for new and rewritten files. New and rewritten
data for the promoted field must use the target type.
Copying encoded source pages under a target-type descriptor is invalid.
Compaction must decode and widen such pages before writing them.

#### Indexing a promoted field

A new index may use the field as a key or covering field under the same
rules as if the field had been created with the target type. This applies
in the promotion commit and in later commits. For existing segments,
apply the [index coverage rules](../index/index.md#type-promotion).

For new and rewritten segments, use the field's target type when
computing keys, carried values and statistics, even when a data file
still stores a narrower type. Reuse statistics such as
[zone write seeds](../index/scalar/zone_write_seeds.md) only if the
writer can verify that the converted statistics satisfy the index
format's rules for the target type. Otherwise recompute them from the
widened values.

Converting the same `float` NaN can produce different `double` NaN bit
patterns. A reader may use statistics or an index to skip or serve rows
only if the result is correct for every allowed NaN of that sign. This
also applies to indices built for the target type. Otherwise scan the
affected rows. When rewriting data, invalidate or rebuild any coverage
that would disagree with the stored values.

### Blob Identity Namespace

The field ID rules apply to a Blob field in the manifest schema and to its logical children. For
example, assume `image` has field ID 0, `data` has ID 1, and `uri` has ID 2. Writer input and the
manifest schema have this logical shape:

```python
pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("data", pa.large_binary()),
            pa.field("uri", pa.string()),
        ]),
        metadata={b"ARROW:extension:name": b"lance.blob.v2"},
    ),
])
```

The writer may temporarily add `kind`, `blob_id`, `blob_size`, and `position`. A Lance data file
stores this descriptor shape:

```python
pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("kind", pa.uint8(), nullable=False),
            pa.field("position", pa.uint64(), nullable=False),
            pa.field("size", pa.uint64(), nullable=False),
            pa.field("blob_id", pa.uint32(), nullable=False),
            pa.field("blob_uri", pa.string(), nullable=False),
        ]),
    ),
])
```

The entire descriptor is encoded in one physical column. The data file maps it with
`DataFile.fields = [0]` and `DataFile.column_indices = [k]`, where `k` is that column's index in the
Lance file. The reader locates column `k` and decodes the descriptor using its Blob page layout;
the descriptor children do not have separate entries in either mapping. Their IDs may be `-1` or
file-local, and they do not change `max_allocated_field_id`.

A descriptor scan returns the stored struct. A materialized scan returns this public shape:

```python
pa.schema([pa.field("image", pa.large_binary())])
```

Both scans refer to the top-level field ID 0. The synthetic descriptor children do not become
dataset fields. The `blob_id` value identifies a stored Blob object; it is not a field ID.

## Example Schemas

The examples below omit `type` and show each field's data type in `logical_type`.

### Simple Table

```
Field {
    id: 0
    name: "id"
    logical_type: "int64"
    nullable: false
    parent_id: -1
}
Field {
    id: 1
    name: "name"
    logical_type: "string"
    nullable: true
    parent_id: -1
}
Field {
    id: 2
    name: "created_at"
    logical_type: "timestamp:us:UTC"
    nullable: true
    parent_id: -1
}
```

### Nested Structure

```
Field {
    id: 0
    name: "id"
    logical_type: "int64"
    nullable: false
    parent_id: -1  // Top-level field
}
Field {
    id: 1
    name: "user"
    logical_type: "struct"
    nullable: true
    parent_id: -1  // Top-level field
}
Field {
    id: 2
    name: "name"
    logical_type: "string"
    nullable: true
    parent_id: 1  // Nested under "user" struct (id: 1)
}
Field {
    id: 3
    name: "email"
    logical_type: "string"
    nullable: true
    parent_id: 1  // Nested under "user" struct (id: 1)
}
Field {
    id: 4
    name: "tags"
    logical_type: "list"
    nullable: true
    parent_id: -1  // Top-level field
}
Field {
    id: 5
    name: "item"
    logical_type: "string"
    nullable: true
    parent_id: 4  // Nested under "tags" list (id: 4)
}
```

### With Vector Embeddings

```
Field {
    id: 0
    name: "id"
    logical_type: "int64"
    nullable: false
    parent_id: -1  // Top-level field
    unenforced_primary_key: true
    unenforced_primary_key_position: 1  // Ordered position in primary key
}
Field {
    id: 1
    name: "text"
    logical_type: "string"
    nullable: true
    parent_id: -1  // Top-level field
}
Field {
    id: 2
    name: "embedding"
    logical_type: "fixed_size_list:lance.bfloat16:384"
    nullable: true
    parent_id: -1  // Top-level field
}
```

## Type Conversion Reference

When converting between logical types and Arrow types, Lance uses the following mappings:

| Arrow Type | Logical Type Format |
|---|---|
| `Arrow::Null` | `null` |
| `Arrow::Boolean` | `bool` |
| `Arrow::Int8` to `Int64` | `int8`, `int16`, `int32`, `int64` |
| `Arrow::UInt8` to `UInt64` | `uint8`, `uint16`, `uint32`, `uint64` |
| `Arrow::Float16` | `halffloat` |
| `Arrow::Float32` | `float` |
| `Arrow::Float64` | `double` |
| `Arrow::Utf8`, `Arrow::Utf8View` | `string` |
| `Arrow::LargeUtf8` | `large_string` |
| `Arrow::Binary`, `Arrow::BinaryView` | `binary` |
| `Arrow::LargeBinary` | `large_binary` |
| `Arrow::Decimal32(p, s)` | `decimal:32:p:s` |
| `Arrow::Decimal64(p, s)` | `decimal:64:p:s` |
| `Arrow::Decimal128(p, s)` | `decimal:128:p:s` |
| `Arrow::Decimal256(p, s)` | `decimal:256:p:s` |
| `Arrow::Date32` | `date32:day` |
| `Arrow::Date64` | `date64:ms` |
| `Arrow::Time32(TimeUnit)` | `time32:s`, `time32:ms` |
| `Arrow::Time64(TimeUnit)` | `time64:us`, `time64:ns` |
| `Arrow::Timestamp(unit, tz)` | `timestamp:unit:tz` |
| `Arrow::Duration(unit)` | `duration:s`, `duration:ms`, `duration:us`, `duration:ns` |
| `Arrow::Struct` | `struct` |
| `Arrow::List(Element)` | `list` or `list.struct` if element is Struct |
| `Arrow::LargeList(Element)` | `large_list` or `large_list.struct` |
| `Arrow::FixedSizeList(Element, Size)` | `fixed_size_list:type:size` |
| `Arrow::FixedSizeBinary(Size)` | `fixed_size_binary:size` |
| `Arrow::Dictionary(KeyType, ValueType)` | `dict:value_type:key_type:false` |
| `Arrow::Map` | `map` |

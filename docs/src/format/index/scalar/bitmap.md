# Bitmap Index

Bitmap indices use bit arrays to represent the presence or absence of values,
providing extremely fast query performance for low-cardinality columns.

## Index Details

```protobuf
%%% proto.message.BitmapIndexDetails %%%
```

## Storage Layout

The bitmap index consists of a single file `bitmap_page_lookup.lance` that stores the mapping from values to their bitmaps.

### File Schema

| Column    | Type       | Nullable | Description                                                             |
|-----------|------------|----------|-------------------------------------------------------------------------|
| `keys`    | {DataType} | true     | The unique value from the indexed column                                |
| `bitmaps` | Binary     | true     | Serialized RowAddrTreeMap of physical row addresses (`fragment_id << 32 \| offset`) where this value appears. A segment persisted before format version 1 (`IndexMetadata::index_version`) stores row ids here instead. |

## Promoted Integer Keys

An [`int32` to `int64` promotion](../../table/schema.md#table-level-type-promotion)
can retain a Bitmap only when every segment has that field as its sole
key and has no covering fields. Before promotion, the writer must check
every segment that uses or carries the field. Reject promotion if the
writer cannot verify the segment's type, version and feature flags, or
if its stored keys are not `int32`. Promotion leaves the segment files,
UUIDs, row sets and coverage unchanged.

Readers follow the usual [index compatibility rules](../index.md#index-compatibility)
and scan uncovered fragments when a segment is unsupported. For each
usable segment, read the type of `keys` from `bitmap_page_lookup.lance`.
Sign-extend `int32` keys to `int64` and use `int64` keys directly. Reject
other types. Preserve the null entry and each key's bitmap. Evaluate
lookups and range bounds in `int64`, including bounds outside the
`int32` range. Apply the usual coverage and row address rules.

New and rewritten segments, including remapped segments, must store
`int64` keys. When merging segments, widen keys before grouping equal
values and combining their row sets. A cached dictionary of widened
keys is valid only for the promoted type.

## Accelerated Queries

| Query Type | Description               | Operation                                  |
|------------|---------------------------|--------------------------------------------|
| **Equals** | `column = value`          | Returns the bitmap for the specific value  |
| **Range**  | `column BETWEEN a AND b`  | Unions all bitmaps for values in the range |
| **IsIn**   | `column IN (v1, v2, ...)` | Unions bitmaps for all specified values    |
| **IsNull** | `column IS NULL`          | Returns the pre-computed null bitmap       |

# JSON Index

The JSON index indexes a single path within a JSON column. It is a wrapper: it
decodes the value at that path out of each JSONB document, converts the decoded
values into one Arrow array, and hands that array to an ordinary scalar index —
the *target index* — which does all of the storage and searching.

A JSON value at a given path has no fixed type, so the wrapper has to pick one
Arrow type for the whole column before the target index can be built:

| JSONB type tag    | `JsonTargetDataType`                 | Value stored in the target index      |
|-------------------|--------------------------------------|---------------------------------------|
| `Boolean`         | `JSON_TARGET_DATA_TYPE_BOOLEAN`      | The decoded boolean                   |
| `Int64`           | `JSON_TARGET_DATA_TYPE_INT64`        | The decoded integer                   |
| `Float64`         | `JSON_TARGET_DATA_TYPE_FLOAT64`      | The decoded float                     |
| `String`          | `JSON_TARGET_DATA_TYPE_UTF8`         | The decoded string, unquoted          |

A JSON null, or a document whose path is absent, is indexed as a null.

The chosen type is recorded in the index details as `target_data_type`. It is
`JSON_TARGET_DATA_TYPE_UNSPECIFIED` for an index written before the details
carried the type, and for one whose type a later rewrite of the details could
not recover.

### Target Version

Every index has a version that is stored in the `IndexMetadata`. A JSON-wrapped
target has no `IndexMetadata` entry of its own to record a version in, and
most target types do not otherwise self-describe their version inside their
own files (MinHash LSH, which stamps `minhash_lsh_index_version` into its
own file metadata, is one exception). So the target's own version has to be
recorded somewhere in `JsonIndexDetails` itself.  The field
`target_index_version`, holds the version the target was actually built with
-- the same number that would sit in `IndexMetadata::index_version` for a
standalone instance of that type.

If `target_index_version` is absent on a JSON index then we assume that
index was built before this field existed.  Readers should use version 1
for a label list index and version 0 for all other indexes.

`target_index_version` does not affect the wrapper's `IndexMetadata::index_version`
itself, which tracks the JSON wrapper's own on-disk format and is unrelated
to the target's version; nor does it change how an old reader decides whether
it can safely skip a JSON index whose target it does not understand. That
decision is based on the target plugin's own declared maximum version.

## Index Details

```protobuf
%%% proto.message.JsonIndexDetails %%%
```

The target index is identified by the `type_url` of `target_details`, which is
read to select the target index implementation before `target_details` itself is
decoded as that implementation's own details message.

## Storage Layout

The JSON index writes no files of its own. Its files are exactly the files of
its target index, written with that index's names and schemas into the same
index directory, and the target's format documentation describes them: for
example [BTree](btree.md) or [Bitmap](bitmap.md).

Reader navigation therefore has two steps. Decode `JsonIndexDetails` to recover
`path` and `target_details`, select the target implementation from the
`type_url` of `target_details`, then navigate the target index exactly as a
standalone index of that type, using `target_details` as its details and
`target_index_version` as its version.

## Query semantics

A target lookup compares native Arrow values extracted at the indexed path.
A reader using the index for a predicate on serialized JSON text must account
for JSON quoting, escaping, and numeric formatting. Native key order can differ
from serialized text order. A null key can represent either a missing path or
an explicit JSON null, which serializes as the text `null`.

Older UTF8 targets can also contain the serialized text of a non-string value.
A row-level check of the original predicate distinguishes these keys from strings
with the same contents.

See [JSON indexing](../../../guide/json.md#json-indexing) for the predicates
supported by the query engine.

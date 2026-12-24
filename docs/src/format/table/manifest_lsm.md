# Manifest LSM

!!! warning "Experimental proposal"

    Flat manifests remain the default. This draft leaves the manifest field,
    paired feature bit and transaction tag unassigned. The existing
    [Fragment Metadata Tree](fragment_metadata.md) is unchanged.

Appending one fragment to a flat table rewrites the entire fragment list.
With Manifest LSM, the writer can reuse the old list and put just the new
fragment in the next version manifest. A reader can reconstruct that version
without opening any earlier manifest.

Fragment and index metadata each have a sorted base (L2), sorted runs of
changes (L1) and a tail of recent changes (L0). They share one publication
point, the version manifest. A writer can compact either independently.

```text
_versions/<encoded-version>.manifest
+-- schema inline or _meta/schema/<id>.pb.zst
+-- ManifestLsmMetadata
    +-- superblock inline or _meta/sb/<id>.sb
    |   +-- frag_root    L2 fragment packs, leaf directory and L1 runs
    |   +-- idx_root     L2 index packs and L1 runs
    |   +-- optional receipt index _meta/txidx/<id>.pb
    +-- frag_l0_tail     inline changes or references to _meta/sst/<id>.sst
    +-- idx_l0_tail      inline changes or references to _meta/sst/<id>.sst
```

## Opening a version

The proposed `Manifest.manifest_lsm` field holds `ManifestLsmMetadata` from
`protos/manifest_lsm.proto`. Its `format_version` is 1. Its presence requires
the Manifest LSM bit in **both** [feature words](versioning.md) and vice versa.
`Manifest.fragments` must be empty and `fragment_tree` and `index_section`
must be absent.

Check the feature words before interpreting the fragment list, even for a
count, a partial read or a historical version. Unknown required features or
layout versions are unsupported. Inconsistent fields are corrupt. Neither
case permits falling back to the empty outer list.

`parent_version` identifies the immediate parent, if any. `total_fragments`
is exact. `total_rows` counts physical rows and `visible_rows` excludes
deletions. Each optional count distinguishes zero from unknown. A reader
must resolve an unknown count before returning an exact result.

If `schema_ref` is present, the referenced object is a Zstandard-compressed
`LsmSchemaSnapshot`. The outer `fields` and `schema_metadata` must be empty.
Otherwise the [schema](schema.md) is inline. All other manifest fields retain
their existing meaning.

### Object references

A `RelativeObjectRef` identifies an immutable object by its normalized relative
path, positive byte length and 32-byte BLAKE3 hash of the stored bytes. Reject
absolute paths, empty components, `.` or `..` components, backslashes and NULs.
An explicit `base_id`, including zero, selects `BasePath.id` in the manifest.
An absent ID inherits the containing object's base, starting at the table root.
Preserve the effective base of nested references when moving or cloning records.

Exactly one superblock is required. An external `.sb` contains a serialized
`LsmSuperblock`. An `InlineLsmSuperblock` can also carry the base records as
`DataFragment` messages and serialized `IndexMetadata` messages. For each
domain use either the inline list or external L2 packs. An empty base has
neither. Moving the superblock out of the manifest must preserve **both**
domains, including the inline records of the domain that did not change.

## Reconstructing a snapshot

Fragment keys are unsigned fragment IDs in ascending order. They must fit
the fragment component of a [row address](row_id_lineage.md) and respect
`max_fragment_id` and reservations. Index keys are the UTF-8 bytes of the
index name, a zero byte and the 16 UUID bytes, compared lexicographically
as unsigned bytes. Split at the byte 17 positions from the end. Segments
with the same name and different UUIDs are distinct records.

For each domain, start with the base. Apply L1 runs in order, then L0
entries in order. A key untouched by a change retains its previous value.

1. **L2** contains at most one record per key, in strictly increasing order.
   External base packs have disjoint, increasing inclusive key ranges.
2. **L1** runs cover disjoint, increasing intervals `[min_seq, max_seq]`.
   Each run contains sorted partitions with disjoint key ranges and at most
   one action per key. Its effect must equal replay of the changes it covers.
3. **L0** contains strictly increasing commit versions greater than the
   domain's `materialized_seq` and at most `Manifest.version`. Gaps are valid.
   `materialized_seq` bounds changes already folded into L1 or L2. Each entry
   contains one nonempty set of actions for its domain, inline or in a
   single pack with `min_seq = max_seq = seq`. Duplicate keys are invalid.

For a point lookup, search the ranges covering the key in each layer
and apply the matching actions in the same order. A scan merges the sorted
keys, including insertions in the runs and tails. Inline actions can be
unsorted, so order them by key before merging. Both paths must yield the
same record or absence. A deletion-file change still needs the previous
fragment to recover its files.

### Actions

An action must select exactly one variant. A fragment upsert supplies a
complete `DataFragment` or, in a pack with a layout dictionary, an
`LsmCompactFragment`. Its ID must match the action key.
`ReplaceDeletionFile` replaces the deletion descriptor or clears it when
absent. Both replacement and removal require a live fragment.

The `prev_*` and `new_*` summaries describe the fragment before and after
the action. A present count is exact and requires a clear unknown flag. With
no count, a set flag means a live fragment of unknown size and a clear flag
means no fragment. A deletion digest is present exactly when that side has
a deletion descriptor. Validate each transition before combining changes.
The combined action retains the first precondition and the final result.
If a key is absent at both ends of the interval, omit the action. For
example, an append followed by removal can cancel out. If all actions
cancel, advance `materialized_seq` without writing an empty run.

An index upsert supplies a serialized `IndexMetadata`. Its name and UUID
must match the action and encoded key. Removal requires `remove_index = true`
and removes only that segment. Preserve segment coverage, feature flags,
aliases and all other index metadata.

### Counts and offsets

Subtract the deletion count from the physical count to get visible rows.
No deletion file means zero deletions. An unknown count in a deletion file
requires resolution. In the existing `DataFragment.physical_rows` and
`DeletionFile.num_deleted_rows` fields, zero denotes unknown. A writer must
preserve known counts or reject a conversion that would lose that distinction.

Update each total by subtracting the old contribution and adding the new
one. A missing fragment contributes zero. A deletion-only edit does not
change the physical total. If an input is unknown, resolve it or omit the
affected total. Reject overflow, underflow and visible counts above physical
counts.

The fragment root's `l2_leaves` lists every base leaf exactly once in key
order. Each `pack_idx` selects a zero-based entry in `l2_packs`. Offsets,
lengths, hashes, key bounds and entry counts must match the pack directory.
Both copies of `leaf_visible_rows` and `has_unknown_visible_rows` must agree
with the leaf records. Set the flag if any count is unknown and store zero
for the leaf count in that case. Otherwise store the sum of visible counts.

- The directory's exclusive visible-row prefix starts at zero in each pack.
  From the first unknown leaf in that pack onward, store zero for the prefix.
- The root's exclusive prefix spans all packs. If any leaf has unknown
  visibility, store zero for every global prefix and disable direct routing.
- Delta leaves store a signed visible-row change and an unknown flag.
  Their base counts and prefixes are zero. Ignore a change marked unknown
  until the affected counts have been resolved.

With known counts and no pending changes, find the leaf whose interval
`[prefix, prefix + leaf_visible_rows)` contains the requested offset.
Subtract the prefix, walk the fragment counts and skip deleted positions
within the selected fragment. With changes, correct the prefixes first or
walk the resolved fragments. An out-of-range offset is an error.

## Packed sorted tables

Each `_meta/sst/<id>.sst` contains consecutive leaves starting at byte zero,
then an optional Zstandard-compressed `LsmLayoutDict`, a required
Zstandard-compressed `LsmLeafDirectory`, an optional filter and a 48-byte
trailer. The filter is a portable Roaring bitmap of fragment IDs for fragment
delta packs only. It must include every touched ID, including removals.

All trailer integers are unsigned little-endian. Offsets are absolute and
lengths count stored bytes. An absent optional section has length zero.

```text
Byte     Width    Meaning
 0        8       dictionary offset
 8        4       dictionary length
12        8       directory offset
20        4       directory length
24        8       filter offset
32        4       filter length
36        4       leaf count
40        4       pack version, 2
44        4       ASCII LSST
```

Each pack holds one domain and one leaf schema. Fragment ranges use
`min_frag_id` and `max_frag_id`. Index ranges use `min_key` and `max_key`.
Directory entries are numbered from zero in physical order. Each leaf has
positive length, a positive row count and exact inclusive bounds. Keys
increase strictly within and across leaves. Reject overlapping or out-of-bounds
ranges, arithmetic overflow and disagreement between a reference, trailer
and directory. Unknown pack versions are unsupported.

On a whole-object read, verify the size and hash against the reference.
On a leaf range read, verify the 32-byte BLAKE3 hash over the exact stored
stream bytes before decoding. A separately fetched dictionary, directory or
filter has no independent hash in this draft. Validate its range and contents
before using it. A reader requiring verification of those bytes must fetch
and verify the whole object.

### Leaf schemas

Each leaf is a complete Arrow IPC stream with the indicated schema, one
record batch using IPC Zstandard buffer compression and an end-of-stream
marker. The batch length must match the directory count. Reject trailing
bytes and any schema mismatch.

```python
import pyarrow as pa

file_descriptor = pa.struct([
    pa.field("path", pa.string(), nullable=False),
    pa.field("layout_shape_id", pa.uint32(), nullable=False),
    pa.field("file_size_bytes", pa.uint64(), nullable=False),
    pa.field("file_metadata_size_bytes", pa.uint64()),
    pa.field("base_id", pa.uint32()),
])

frag_base = pa.schema([
    pa.field("frag_id", pa.uint64(), nullable=False),
    pa.field("visible_rows", pa.uint64()),
    pa.field("physical_rows", pa.uint64()),
    pa.field("files", pa.list_(pa.field("item", file_descriptor, nullable=False)), nullable=False),
    pa.field("deletion_file_pb", pa.binary()),
    pa.field("overlays_pb", pa.list_(pa.field("item", pa.binary(), nullable=False))),
    pa.field("row_id_kind", pa.uint8()),
    pa.field("row_id_inline", pa.binary()),
    pa.field("created_at_kind", pa.uint8()),
    pa.field("created_at_inline", pa.binary()),
    pa.field("updated_at_kind", pa.uint8()),
    pa.field("updated_at_inline", pa.binary()),
    pa.field("clustering_id", pa.uint32()),
    pa.field("meta_keys", pa.list_(pa.field("item", pa.string(), nullable=False))),
    pa.field("meta_vals", pa.list_(pa.field("item", pa.string(), nullable=False))),
])

frag_delta = pa.schema([
    pa.field("frag_id", pa.uint64(), nullable=False),
    pa.field("action_pb", pa.binary(), nullable=False),
])

idx_base = pa.schema([
    pa.field("index_key", pa.binary(), nullable=False),
    pa.field("index_pb", pa.binary(), nullable=False),
])

idx_delta = pa.schema([
    pa.field("index_key", pa.binary(), nullable=False),
    pa.field("action_pb", pa.binary(), nullable=False),
])
```

A `layout_shape_id` is a zero-based index into the pack dictionary. Each
shape preserves the ordered field IDs, column indices and file format
version of a `DataFile`. Remap IDs when repacking. Zero file size means
unknown. Preserve file order, hidden columns, dropped-field markers and
[overlay precedence](data_overlay_file.md). `deletion_file_pb` encodes a
`DeletionFile` and each `overlays_pb` item encodes a `DataOverlayFile`.

For each lineage sequence, a null kind means absent, 0 means column-backed
and 1 means inline. Only kind 1 carries non-null inline bytes. Column-backed
sequences use the [reserved lineage fields](row_id_lineage.md).
`meta_keys` and `meta_vals` must both be null or have equal lengths and
unique keys. An unknown row count is null.

`index_pb` encodes `IndexMetadata`. `action_pb` encodes `LsmFragDeltaAction`
or `LsmIdxDeltaAction` according to the domain. The key in the message must
match the Arrow key. All protobuf payloads in Arrow binary fields are raw
message bytes.

## Committing a version

A [transaction](transaction.md) applies to the resolved snapshot. The same
validation, conflict and rebase rules apply to flat and LSM tables. For
example, dropping an indexed column must remove the affected index segments
in the same commit. An update preserves the creation version of a carried
row ID and stamps its last update with the version that actually commits.

1. Validate against the current parent. On retry, revalidate changes and
   compute IDs, versions, counts and feature flags for the winning attempt.
2. Write the new immutable objects. Reuse unchanged references. Use the
   same `Transaction.uuid` in `ManifestLsmMetadata.tx_uuid` and each new
   L0 entry. A commit can change both domains.
3. Publish one version manifest through the table's atomic commit protocol.
   Readers must pin all roots and tails to that version.

`recent_tx_index_ref` optionally points to a serialized `LsmRecentTxIndex`
mapping transaction UUIDs to committed versions over an inclusive interval.
A missing entry outside that interval cannot prove a failed commit. Preserve
retained receipts across metadata rewrites, overwrite and restore. On an
ambiguous publication outcome, retain the new objects until ownership is
resolved.

### Metadata compaction

`CompactMetadata` changes one domain's physical representation. It must
preserve the logical snapshot, the other domain and the shared receipts.
Only LSM snapshots can use this operation. A reader of the transaction
history that cannot interpret it must treat it as a conflict barrier.

- `from_seq` must equal the domain's current `materialized_seq`. A flush
  consumes all L0 entries through `to_seq`, the last consumed sequence,
  advances `materialized_seq` to that value and retains later entries.
- If `from_seq = to_seq`, no L0 entries are consumed. A merge can combine
  adjacent L1 runs or fold an oldest prefix of runs into L2. A removal can
  be discarded only when no older record can become visible.
- Before publication compare the target domain root, that domain's inline
  base records and the consumed L0 prefix with the current parent. A change
  to any of these invalidates the plan. Preserve later L0 entries, reuse the
  current sibling domain and recheck or rebuild the shared receipts.

For example, start with fragments 0 and 1 containing 100 and 80 visible
rows. Append fragment 2 with 50 rows, then delete 10 rows from fragment 0.
Offset 175 initially selected row 75 in fragment 1. It now selects row 5
in fragment 2. Flushing both edits into L1 and then merging them into L2
must leave the result unchanged. The earlier version still returns row 75.

### Upgrade, restore and cleanup

An upgrade preserves fragment order, row IDs, lineage, schema, indices and
base paths. Reject an input with duplicate or out-of-order fragment IDs.
Subsequent overwrites and restores keep the LSM layout, including restores
to a pre-upgrade flat snapshot. Preserve the required feature flags and
allocation watermarks across that transition.

Trace all retained versions, branches, tags, detached versions and shared
clone bases. Mark the referenced metadata objects and the data, overlays,
deletions, lineage, indices and transactions needed by each snapshot.
Identify objects by effective base and relative path. A failed traversal
must stop cleanup for that root. Never delete an inherited object as part
of rolling back a failed attempt.

## Open format decisions

- Allocate `Manifest.manifest_lsm`, the paired feature bit and
  `Transaction.compact_metadata`. Field 22 and bit 12 currently identify
  the experimental fragment tree.
- Define portable digest inputs for deletion descriptors, domain roots and
  consumed L0 prefixes. The root digest must cover any inline base records.
  Protobuf reserialization alone does not define a canonical byte sequence.
- Decide whether to store independent hashes for the dictionary, directory
  and filter so a range reader can verify each without reading the pack.

Inline thresholds, target leaf sizes, pack sizes and compaction schedules
are writer policy.

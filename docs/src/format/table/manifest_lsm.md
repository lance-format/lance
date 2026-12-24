# Manifest LSM

!!! warning "Experimental proposal"

    Flat manifests remain the default. This proposal is an alternative to the
    experimental [Fragment Metadata Tree](fragment_metadata.md) (#9060). The
    enclosing `Manifest` field tag, paired feature bit, and `Transaction`
    operation tag are left unassigned pending review, and the existing
    [Fragment Metadata Tree](fragment_metadata.md) specification is unchanged.

In Lance's flat manifest format, every commit serializes the entire fragment
list and index section into `_versions/<encoded-version>.manifest`. On a table
with tens of thousands of fragments, appending one fragment rewrites megabytes
of unchanged metadata, and opening the table downloads the full list even for a
row count or a single-fragment point lookup.

Manifest LSM avoids rewriting unchanged metadata by storing fragment and index
metadata in immutable external objects under `_meta/` and recording recent
commits in a small L0 tail inside the version manifest. A reader can still
reconstruct any version directly from its manifest and referenced `_meta/`
objects without walking earlier versions.

### Relationship to the Fragment Metadata Tree

Both Manifest LSM and the B-epsilon [Fragment Metadata Tree](fragment_metadata.md)
solve the flat-manifest rewrite problem by moving settled metadata into
immutable external objects. Manifest LSM takes a different point in the design
space along three axes:

- **Flat leaf directory instead of interior routing nodes**: Rather than
  traversing a multi-level tree of `.node` objects on object storage, the
  fragment domain promotes `l2_leaves` -- a flat sorted list of
  `FragmentLeafPointer` entries -- directly into the superblock. Once a reader
  has the superblock, a fragment-ID lookup or row-offset lookup (`take`) runs
  one binary search to locate the target pack and leaf byte range with zero
  interior-node hops. When the pack's `LayoutDictionary` is already cached,
  reading the leaf is a single byte-range GET; under this draft, a cold
  verifying reader downloads the L2 pack to verify its BLAKE3 hash before
  trusting the dictionary (or fetches dictionary and leaf in parallel if
  [Open format decisions](#open-format-decisions) #3 adds per-section hashes).
- **Zero-`_meta/`-read table counts**: `total_fragments`, `total_rows`, and
  `visible_rows` are stored directly in `ManifestLsmMetadata`, so opening a
  table or calling `count_rows` reads only the version manifest and never
  touches `_meta/`.
- **Unified publication point for fragments and indices**: Fragment metadata
  and index metadata live in two independent LSM domains inside the same
  superblock and version manifest. Transactions that update both domains (for
  example, dropping an indexed column or publishing an index build) commit
  atomically, while background compaction can flush or merge either domain
  independently.

The main tradeoff is superblock size and rewrite scope. Because `l2_leaves`
scales linearly with the number of L2 fragment leaves (roughly 70 to 80 bytes
per leaf -- around 20 KB for 65,536 fragments at 256 fragments per leaf),
fetching an external superblock on a cold lookup transfers more bytes than a
fixed-fanout tree root, though still far less than a flat manifest. Likewise,
merging runs into L2 rewrites the superblock rather than a single branch of
interior nodes, and readers with non-empty L1 runs or L0 tails must overlay
matching deltas on top of the target L2 leaf.

### Three-layer structure

Each domain (fragments and indices) organizes its records into three layers:

- **L0 (`fragment_l0_tail` / `index_l0_tail`)** absorbs fresh commits cheaply
  inside the version manifest (or in a single spilled `.sst` pack for a large
  commit) without rewriting the superblock or older packs.
- **L1 (`l1_runs`)** holds flushed L0 intervals as sorted, key-partitioned
  delta runs. Fragment delta packs can also carry an uncompressed 32-bit
  portable Roaring bitmap filter so point lookups skip partitions that do not
  touch the requested fragment ID.
- **L2 (`l2_packs` and `l2_leaves` for fragments, `l2_packs` for indices)**
  holds the settled sorted base state in immutable `.sst` packs, using a
  per-pack `LayoutDictionary` to deduplicate repeated column-mapping arrays
  across fragments.

```text
_versions/<encoded-version>.manifest
+-- schema inline or _meta/schema/<id>.pb.zst
+-- ManifestLsmMetadata
    +-- superblock inline or _meta/sb/<id>.sb
    |   +-- fragment_root           L2 fragment packs, l2_leaves, and L1 runs
    |   +-- index_root              L2 index packs and L1 runs
    |   +-- recent_transactions_ref optional _meta/txidx/<id>.pb
    +-- fragment_l0_tail            inline deltas or _meta/sst/<id>.sst refs
    +-- index_l0_tail               inline deltas or _meta/sst/<id>.sst refs
```

## Opening a version

The proposed `Manifest.manifest_lsm` field carries `ManifestLsmMetadata` from
`protos/manifest_lsm.proto`, with `format_version` set to `1`. Presence of
`Manifest.manifest_lsm` requires the Manifest LSM feature bit in **both**
`reader_feature_flags` and `writer_feature_flags` (see [versioning](versioning.md)),
and setting that bit requires `Manifest.manifest_lsm` to be present. When
Manifest LSM is active, `Manifest.fragments` must be empty, and both
`Manifest.fragment_tree` and `Manifest.index_section` must be absent.

Readers must inspect the feature words before reading the fragment list, even
for row counts, partial reads, or historical versions. Unrecognized required
feature bits or an unknown `format_version` must be rejected as unsupported;
contradictory fields (such as a non-empty `Manifest.fragments` alongside the
Manifest LSM feature bit) must be rejected as corrupt. Readers must never fall
back to interpreting the empty outer `Manifest.fragments` list as an empty
table.

`parent_version` records the immediate parent version in the table lineage and
is absent only for the initial snapshot. `transaction_uuid` records the UUID of
the commit that published this version. `total_fragments` is always exact.
`total_rows` (physical rows before deletions) and `visible_rows` (rows
excluding deletions) are optional so that an exact zero is distinct from an
unknown count; if a needed count is absent, the reader must resolve the unknown
fragments before returning an exact answer.

If `schema_ref` is set, the referenced object at `_meta/schema/<id>.pb.zst`
contains a Zstandard-compressed `SchemaSnapshot`, and `Manifest.fields` and
`Manifest.schema_metadata` must be empty. Otherwise, the [schema](schema.md) is
stored inline on `Manifest` as usual. All other `Manifest` fields retain their
existing semantics.

### Object references

Every external metadata file under `_meta/` is addressed by a
`RelativeObjectRef` containing a normalized relative path, a positive stored
byte length (`file_size_bytes`), and a 32-byte BLAKE3 `content_hash` over the
exact stored bytes before any decompression. `relative_path` must start with
`_meta/`; readers must reject paths outside `_meta/`, absolute paths, empty
path segments, `.` or `..` segments, backslashes, and NUL bytes.

If `base_id` is set, it must select an entry with matching `BasePath.id` in
`Manifest.base_paths` that has `is_dataset_root = true` (`0` is a valid ID,
distinct from absent; readers must reject unknown IDs or non-root entries). If
`base_id` is absent, the reference inherits the resolved base of its containing
object, starting at the table root for the version manifest. Fragment- and
index-owned file references (`DataFile`, `CompactDataFile`, `DeletionFile`,
`DataOverlayFile`, and `IndexMetadata`) stored inside `.sst` packs follow the
same inheritance rule: an absent `base_id` inherits the pack's resolved base.
Writers moving or cloning records across datasets must preserve the effective
base of every nested reference.

`ManifestLsmMetadata.superblock` must select either `inline_superblock` or
`external_superblock`. An external `.sb` object stores a raw serialized
`LsmSuperblock` protobuf. An `InlineLsmSuperblock` embeds `LsmSuperblock`
directly in the manifest and may additionally carry the base records inline in
`inline_fragments` (`DataFragment` messages in strictly increasing ID order)
and `inline_index_metadata` (raw serialized `IndexMetadata` protobufs in
strictly increasing encoded key order). For each domain, either the inline base
list or external L2 packs may be used, never both; an empty base has neither.
When externalizing the superblock out of the manifest, the writer must preserve
both domains, including any inline base records belonging to a domain that did
not change in that commit.

## Reconstructing a snapshot

The two domains use independent key spaces:

- **Fragment keys** are unsigned `uint64` fragment IDs sorted in ascending
  order. Every fragment ID must fit in the `u32` fragment component of a
  [row address](row_id_lineage.md) and must respect `Manifest.max_fragment_id`
  and fragment-ID reservations.
- **Index keys** are encoded as `utf8(index_name) || 0x00 || uuid_bytes(16)`
  and compared lexicographically as unsigned bytes. Index names must be valid
  UTF-8 and must not contain NUL bytes. To decode an `index_key`, a reader must
  verify that `len >= 17`, `index_key[len - 17] == 0x00`, and
  `index_key[0..len - 17]` is valid UTF-8 with no `0x00` bytes, then take
  `index_key[0..len - 17]` as the UTF-8 index name and
  `index_key[len - 16..len]` as the 16-byte UUID. Multiple index segments that
  share a name have distinct UUIDs and are therefore distinct records.

To reconstruct a domain's logical state, start from its L2 base (inline or
external), apply `l1_runs` in order from oldest to newest, and then apply the
domain's L0 tail (`fragment_l0_tail` or `index_l0_tail`) in order from oldest
to newest. Any key not touched by a delta retains its previous value.

1. **L2 (base)** holds at most one record per key in strictly increasing key
   order. External base packs (`l2_packs` in both `FragmentDomainRoot` and
   `IndexDomainRoot`) must have disjoint, strictly increasing inclusive key
   ranges.
2. **L1 (`l1_runs`)** consists of runs covering disjoint, strictly increasing
   inclusive sequence intervals `[min_seq, max_seq]`, all at or below
   `materialized_seq`. Each run's `partitions` have disjoint, strictly
   increasing key ranges and at most one action per key. Replaying an L1 run
   must produce the exact same logical state as replaying the individual
   commits it covers.
3. **L0 (`fragment_l0_tail` / `index_l0_tail`)** consists of `L0Entry` records
   with strictly increasing `seq`, all strictly greater than the domain's
   `materialized_seq` and at most `Manifest.version` (gaps are normal when
   commits do not touch that domain). Each entry carries a nonempty set of
   actions for its domain, either inline in `L0InlineDelta` or spilled to a
   single `.sst` delta pack with `min_seq = max_seq = seq`. Duplicate keys
   within a single `L0Entry` are invalid.

A point lookup searches only the packs and leaves whose inclusive key bounds
cover the target key, checks any optional Roaring filter on fragment delta
packs, and replays matching actions in L2 -> L1 -> L0 order. A full scan merges
the sorted keys across L2, L1, and L0 (sorting inline L0 actions by key first,
since `L0InlineDelta` is not required to be sorted on disk). Point lookups and
scans must agree on every key. Because a deletion-file update does not repeat
the fragment's data files, resolving a fragment touched by
`replace_deletion_file` still reads the underlying fragment record from an
earlier layer.

### Actions

Every delta action must select exactly one variant in its `oneof action`:

- **`FragmentDeltaAction`** targets `fragment_id`:
  - `upsert_fragment` installs a full `DataFragment`; `upsert_compact_fragment`
    installs a `CompactFragment` using the containing `.sst` pack's
    `LayoutDictionary` (valid only inside a pack with a dictionary). In both
    cases, the embedded fragment's `id` must equal `fragment_id`.
  - `replace_deletion_file` replaces the deletion descriptor of an existing
    live fragment, or clears it when `ReplaceDeletionFile.deletion_file` is
    absent.
  - `remove_fragment` removes an existing live fragment. Both
    `replace_deletion_file` and `remove_fragment` are invalid if no live
    fragment exists at `fragment_id`.
- **`IndexDeltaAction`** targets `index_key`, `index_uuid`, and `index_name`,
  which must agree under the key encoding rule above:
  - `upsert_index_metadata` carries a raw serialized `IndexMetadata` protobuf
    whose name and UUID must match the action fields. Writers must preserve all
    `IndexMetadata` fields including fragment coverage, feature flags, and
    aliases.
  - `remove_index` (`RemoveIndex`) removes only the segment identified by
    `index_key`.

Each `FragmentDeltaAction` carries before/after summaries
(`previous_visible_rows`, `previous_has_unknown_rows`,
`previous_deletion_digest` and `new_visible_rows`, `new_has_unknown_rows`,
`new_deletion_digest`). For either side, a present row count is exact and
requires the corresponding `*_has_unknown_rows` flag to be `false`; when the
count is absent, a `true` unknown flag means a live fragment of unknown size,
while a `false` flag means no fragment exists on that side. A deletion digest
is present if and only if that side has a deletion descriptor.

When compaction folds multiple deltas for the same `fragment_id` into one
action, it must validate that each step's `previous_*` state matches the prior
step's `new_*` state, keep the earliest precondition and final result, and omit
the key altogether if the fragment is absent at both ends of the interval (for
example, an append followed by a removal cancels out). If every action in a
flushed interval cancels out, compaction advances `materialized_seq` without
writing an empty L1 run.

### Counts and offsets

A fragment's visible row count is its physical row count minus its deleted row
count; an absent deletion file means zero deletions, while a deletion file with
an unknown count makes the fragment's visible count unknown until resolved.
Because legacy `DataFragment.physical_rows` and `DeletionFile.num_deleted_rows`
use `0` to mean unknown, writers must preserve known zero counts explicitly
where optional fields are available and reject conversions that would silently
conflate zero with unknown.

To maintain manifest-level `total_rows` and `visible_rows`, subtract the old
contribution of each touched fragment (zero if previously absent) and add the
new contribution (zero if removed). Deletion-only edits leave `total_rows`
unchanged. If any required count is unknown, resolve it before committing or
leave the affected manifest total absent. Overflow, underflow, or a visible
count exceeding the physical count is corrupt.

In `FragmentDomainRoot`, `l2_leaves` lists every leaf across all `l2_packs`
exactly once in strictly increasing fragment-ID order. Each entry's
`pack_index` is a zero-based index into `l2_packs`, and its `offset`, `length`,
`content_hash`, key bounds, `num_entries`, `leaf_visible_rows`, and
`has_unknown_visible_rows` must match both the pack's `LeafDirectoryEntry` and
the leaf records themselves. If any fragment in a leaf has an unknown visible
row count, `has_unknown_visible_rows` must be `true` and `leaf_visible_rows`
must be `0`; otherwise `leaf_visible_rows` is the exact sum of visible rows in
that leaf.

- Inside a fragment base pack's `LeafDirectory`, `visible_rows_prefix_sum` is
  the exclusive sum of preceding leaves within that pack, starting at `0`. From
  the first leaf with `has_unknown_visible_rows = true` onward, store `0` for
  the prefix.
- In `FragmentDomainRoot.l2_leaves`, `visible_rows_prefix_sum` is the global
  exclusive sum across all `l2_packs`. If **any** leaf in `l2_leaves` has
  `has_unknown_visible_rows = true`, store `0` for every global prefix to
  disable direct offset routing.
- In fragment delta packs, `LeafDirectoryEntry.visible_rows_delta` records the
  signed net visible-row change across the leaf (or `0` when
  `has_unknown_visible_rows = true`), while `visible_rows_prefix_sum` and
  `leaf_visible_rows` are `0`. Readers must not rely on a delta marked unknown
  without resolving the affected fragments.

When all counts are known and no L1/L0 deltas apply, resolving a logical row
offset (`take(offset)`) binary-searches `l2_leaves` for the unique leaf whose
half-open interval `[visible_rows_prefix_sum, visible_rows_prefix_sum + leaf_visible_rows)`
contains the offset, reads that single leaf, subtracts the leaf prefix, walks
fragment visible counts to locate the target fragment, and skips deleted row
positions within it. When deltas are present, the reader adjusts effective
prefixes using the deltas or walks the resolved fragments. Any offset at or
above the snapshot's total visible rows is out of range.

## Packed sorted tables

Each `_meta/sst/<id>.sst` pack stores a single domain and a single leaf schema.
Its physical layout is contiguous from byte 0:

1. One or more Arrow IPC leaf streams back-to-back starting at offset 0.
2. An optional Zstandard-compressed `LayoutDictionary` protobuf (fragment packs
   only).
3. A required Zstandard-compressed `LeafDirectory` protobuf.
4. An optional uncompressed 32-bit portable Roaring bitmap filter (fragment delta
   packs only), containing every fragment ID touched by the pack, including
   removals.
5. A fixed 48-byte little-endian trailer.

All trailer integers are unsigned little-endian. Offsets are absolute byte
offsets from the start of the `.sst` file, lengths count exact stored bytes,
and an absent optional section has offset `0` and length `0`.

```text
Byte     Width    Meaning
 0        8       dictionary_offset
 8        4       dictionary_length
12        8       directory_offset
20        4       directory_length
24        8       filter_offset
32        4       filter_length
36        4       leaf_count
40        4       pack_version (1)
44        4       ASCII magic "LSST"
```

Directory entries are numbered `0..leaf_count - 1` in physical file order. Each
leaf must have a positive byte length, a positive `num_entries`, and exact
inclusive key bounds. Keys must increase strictly within every leaf and across
consecutive leaves. Readers must reject overlapping or out-of-bounds ranges,
arithmetic overflow, unknown `pack_version` values, and any disagreement among
the enclosing reference (`FragmentBasePackRef` or `SstRef`), the 48-byte
trailer, and the `LeafDirectory`.

### Per-domain pack reference rules

`FragmentBasePackRef` is used only for external L2 fragment base packs, while
`SstRef` is shared across fragment delta packs, index base packs, and index
delta packs. Unused fields must be zero or absent as follows:

| Pack role | Reference type | Key bounds | Row summary fields | Optional pack sections |
|---|---|---|---|---|
| Fragment L2 base | `FragmentBasePackRef` | `min_fragment_id`, `max_fragment_id` | `visible_rows` (present when exact, absent if unknown) | `dictionary_*` optional; no filter |
| Fragment delta (L0/L1) | `SstRef` | `min_fragment_id`, `max_fragment_id`; `min_key`, `max_key` empty | `visible_rows_delta` (0 if unknown); `has_unknown_visible_rows` | `dictionary_*` optional (required if any `upsert_compact_fragment`); `filter_*` optional |
| Index L2 base | `SstRef` (`min_seq = max_seq`) | `min_key`, `max_key` non-empty; `min_fragment_id`, `max_fragment_id` = 0 | `visible_rows_delta` = 0; `has_unknown_visible_rows` = false | `dictionary_*` = 0; `filter_*` = 0 |
| Index delta (L0/L1) | `SstRef` | `min_key`, `max_key` non-empty; `min_fragment_id`, `max_fragment_id` = 0 | `visible_rows_delta` = 0; `has_unknown_visible_rows` = false | `dictionary_*` = 0; `filter_*` = 0 |

The same domain rules apply to `LeafDirectoryEntry`: fragment packs populate
`min_fragment_id` / `max_fragment_id` and leave `min_key` / `max_key` empty;
index packs populate non-empty `min_key` / `max_key` and leave fragment IDs and
all visible-row fields at zero/`false`.

### Integrity verification

When reading an entire `.sst` object, readers verify `file_size_bytes` and the
32-byte BLAKE3 `content_hash` from `RelativeObjectRef` before decoding. When
performing a byte-range read of a single leaf (for example via
`FragmentLeafPointer`), readers verify the leaf's 32-byte BLAKE3 `content_hash`
over the exact stored bytes `[offset, offset + length)` before decoding the
Arrow IPC stream.

In this draft, separately range-read `LayoutDictionary`, `LeafDirectory`, and
Roaring filter sections do not carry independent hashes; a reader that fetches
them via byte-range requests must still validate their offsets, lengths, and
decoded invariants, and a reader that requires cryptographic verification of
those sections must fetch and verify the full `.sst` object (see
[Open format decisions](#open-format-decisions)).

### Leaf schemas

Each leaf is a complete Arrow IPC stream matching the schema for its pack role,
containing exactly one record batch with Arrow IPC Zstandard buffer compression
and a trailing end-of-stream marker. The batch row count must equal
`num_entries` in the directory (and `FragmentLeafPointer`, if applicable).
Readers must reject trailing bytes, multiple batches, or any schema mismatch
(including field order, types, and nullability).

```python
import pyarrow as pa

file_descriptor = pa.struct([
    pa.field("path", pa.string(), nullable=False),
    pa.field("layout_shape_id", pa.uint32(), nullable=False),
    pa.field("file_size_bytes", pa.uint64(), nullable=False),
    pa.field("file_metadata_size_bytes", pa.uint64()),
    pa.field("base_id", pa.uint32()),
])

fragment_base = pa.schema([
    pa.field("fragment_id", pa.uint64(), nullable=False),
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
    pa.field("metadata_keys", pa.list_(pa.field("item", pa.string(), nullable=False))),
    pa.field("metadata_values", pa.list_(pa.field("item", pa.string(), nullable=False))),
])

fragment_delta = pa.schema([
    pa.field("fragment_id", pa.uint64(), nullable=False),
    pa.field("action_pb", pa.binary(), nullable=False),
])

index_base = pa.schema([
    pa.field("index_key", pa.binary(), nullable=False),
    pa.field("index_metadata_pb", pa.binary(), nullable=False),
])

index_delta = pa.schema([
    pa.field("index_key", pa.binary(), nullable=False),
    pa.field("action_pb", pa.binary(), nullable=False),
])
```

Most fragments in a table share the exact same `DataFile.fields`,
`DataFile.column_indices`, and `(file_major_version, file_minor_version)` tuple.
In `fragment_base` (and in `CompactDataFile`), `layout_shape_id` indexes into
the containing pack's `LayoutDictionary.shapes` (zero-based) so those arrays
are stored once per pack rather than repeated for every file of every fragment.
Writers must remap `layout_shape_id` when repacking fragments into a new pack.
`file_size_bytes` of `0` denotes an unknown file size, matching `DataFile`.
Readers and writers must preserve file list order, negative system field IDs
(hidden columns and tombstoned fields), and
[overlay precedence](data_overlay_file.md).

In `fragment_base`, null `visible_rows` or `physical_rows` means unknown.
`deletion_file_pb` holds a raw serialized `DeletionFile` protobuf, and each
element of `overlays_pb` holds a raw serialized `DataOverlayFile` protobuf.
For each row-lineage sequence (`row_id`, `created_at`, `updated_at`), a null
`*_kind` means the sequence is absent, `0` means column-backed (using the
[reserved lineage field IDs](row_id_lineage.md)), and `1` means inline. Readers
must reject any `*_kind` value other than null, `0`, or `1`, must reject
`*_kind == 1` with null `*_inline`, and must reject non-null `*_inline` when
`*_kind` is null or `0`. `metadata_keys` and `metadata_values` must either both
be null or have equal lengths with unique keys.

In `index_base`, `index_metadata_pb` holds a raw serialized `IndexMetadata`
protobuf whose name and UUID must match `index_key`. In `fragment_delta` and
`index_delta`, `action_pb` holds a raw serialized `FragmentDeltaAction` or
`IndexDeltaAction`, respectively, and the key inside the protobuf must match
the Arrow key column. All protobuf payloads in Arrow binary columns are raw
wire-format messages without length prefixes or extra compression.

## Committing a version

Every [transaction](transaction.md) validates against the resolved snapshot and
follows the same conflict-detection and rebase rules on flat and Manifest LSM
tables. For example, dropping an indexed column must remove the affected index
segments in the same commit, and an update preserves the creation version of a
carried row ID while stamping its last-updated version with the version that
actually commits.

1. Validate the transaction against the current parent snapshot. On a commit
   conflict and retry, revalidate against the new parent and recompute IDs,
   versions, counts, and feature flags for the winning attempt.
2. Write any new immutable `_meta/` objects first and reuse unchanged
   references from the parent. Record the same `Transaction.uuid` in
   `ManifestLsmMetadata.transaction_uuid` and in each new `L0Entry` produced by
   this commit. A single commit may append to both `fragment_l0_tail` and
   `index_l0_tail`.
3. Publish one version manifest through the table's atomic commit protocol.
   Readers must pin both domain roots and both L0 tails to that single
   manifest.

`LsmSuperblock.recent_transactions_ref` optionally points to a raw serialized
`TransactionReceiptIndex` at `_meta/txidx/<id>.pb` mapping committed
transaction UUIDs to their committed versions over the inclusive interval
`[min_covered_version, max_covered_version]`. Absence of a UUID outside that
covered interval does not prove a commit failed. Writers must preserve retained
receipts across metadata compaction, overwrite, and restore. After an ambiguous
publication outcome, retain newly written `_meta/` objects until commit
ownership is resolved.

### Metadata compaction

`CompactMetadata` is a layout-only transaction that reorganizes a single domain
(`LSM_DOMAIN_FRAGMENT` or `LSM_DOMAIN_INDEX`) without changing the logical
snapshot, the sibling domain, or the shared transaction receipts. Only Manifest
LSM snapshots may commit `CompactMetadata`. A transaction-history reader that
does not recognize `CompactMetadata` must treat it as a conflict barrier.

- `from_seq` must equal the target domain's current `materialized_seq`, and
  `to_seq >= from_seq` is required. A flush consumes all L0 entries in
  `(from_seq, to_seq]`, advances `materialized_seq` to `to_seq`, and retains
  any newer L0 entries (`seq > to_seq`).
- When `from_seq == to_seq`, no L0 entries are consumed; compaction may merge
  adjacent L1 runs or fold an oldest prefix of L1 runs into L2. A removal
  tombstone may be dropped only when no older layer can still expose a record
  for that key.
- Before publishing, verify `expected_domain_root_hash` (covering the target
  domain root and its inline base records, if any) and `expected_l0_digest`
  (covering the consumed L0 entries in sequence order) against the current
  parent. Any change to the target domain root or consumed L0 prefix
  invalidates the compaction plan; concurrent commits that only append newer
  L0 entries (`seq > to_seq`) or touch only the sibling domain can be rebased
  by keeping those newer L0 entries, reusing the current sibling domain, and
  rechecking or rebuilding the shared receipts.

As a concrete example, suppose L2 contains fragments 0 and 1 with 100 and 80
visible rows, respectively. Commit A appends fragment 2 with 50 rows, and
commit B deletes 10 rows from fragment 0. Before commits A and B, logical
offset 175 resolved to row 75 of fragment 1; after both commits, fragment 0 has
90 visible rows and fragment 1 has 80, so offset 175 resolves to row 5 of
fragment 2. Flushing commits A and B into an L1 run and later merging that run
into L2 must keep offset 175 resolving to row 5 of fragment 2 at the latest
version while leaving the pre-commit snapshot returning row 75 of fragment 1.

### Upgrade, restore, and cleanup

Upgrading a flat table to Manifest LSM must preserve fragment order, row IDs,
row lineage, schema, index metadata, and `base_paths`. Writers must reject an
upgrade input containing duplicate or out-of-order fragment IDs. Once a lineage
upgrades to Manifest LSM, subsequent overwrites and restores stay in the
Manifest LSM layout -- including restoring to a pre-upgrade flat snapshot --
while preserving required feature flags and allocation watermarks such as
`max_fragment_id` and `next_row_id`.

Garbage collection must trace every retained version, branch, tag, detached
version, and shared clone base. For each retained snapshot, mark all reachable
`_meta/` objects (schema snapshot, external superblock, receipt index, L2
packs, L1 partitions, and spilled L0 packs) as well as all data files,
overlays, deletion files, lineage files, index files, and transactions
referenced by the resolved state. Identify objects by `(effective_base,
relative_path)`. Any traversal error must abort cleanup for that root, and
rolling back a failed commit attempt must never delete an object inherited from
an earlier version.

## Open format decisions

Three format details are intentionally left open for review before starting a
format vote:

1. **Tag and feature-bit allocation**: Allocate `Manifest.manifest_lsm`, the
   paired reader/writer feature bit, and `Transaction.compact_metadata`.
   Manifest field 22 and feature bit 12 currently identify the experimental
   [Fragment Metadata Tree](fragment_metadata.md).
2. **Canonical digest inputs**: Specify exact byte encodings for
   `previous_deletion_digest` / `new_deletion_digest`,
   `expected_domain_root_hash` (including inline base records), and
   `expected_l0_digest`, since protobuf reserialization alone is not canonical.
3. **Independent verification of pack auxiliary sections**: Decide whether
   `FragmentBasePackRef` and `SstRef` should carry independent BLAKE3 hashes
   for the `LayoutDictionary`, `LeafDirectory`, and Roaring filter sections so
   a cold range reader can cryptographically verify a fetched dictionary,
   directory, or filter without downloading the entire `.sst` pack.

Writer policies -- including inline thresholds, target leaf sizes, pack sizes,
and compaction schedules -- are intentionally outside the on-disk format
contract.

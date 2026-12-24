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

Manifest LSM avoids rewriting unchanged metadata by storing settled fragment
and index metadata in immutable external objects under `_meta/` and recording
recent commits in a small L0 tail inside the version manifest. Any version can
still be opened directly from its manifest and referenced `_meta/` objects
without walking earlier versions.

Readers must treat any violation of a requirement on this page as a corrupt
snapshot unless explicitly marked as an unsupported feature or version.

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
  interior-node hops. Each pack reference carries `footer_size_bytes` and
  `footer_hash`, so a cold lookup fetches and cryptographically verifies the
  target leaf and pack footer (containing the `LayoutDictionary`) in one
  parallel range-GET stage without downloading the entire pack.
- **Zero-`_meta/`-read table counts and open**: The schema remains on the outer
  `Manifest`, and exact `total_fragments`, `total_rows`, and `visible_rows`
  totals are stored directly in `ManifestLsmMetadata`. Opening a table or
  calling `count_rows` reads only the version manifest and never touches
  `_meta/`.
- **Unified publication point for fragments and indices**: Fragment metadata
  and index metadata live in two independent LSM domains inside the same
  superblock and version manifest. Transactions that update both domains (for
  example, dropping an indexed column or publishing an index build) commit
  atomically, while background compaction can flush or merge either domain
  independently.

The main tradeoff is superblock size and rewrite scope. Because `l2_leaves`
scales linearly with the number of L2 fragment leaves (roughly 65 bytes per
leaf -- around 17 KB for 65,536 fragments at 256 fragments per leaf), fetching
an external superblock on a cold lookup transfers more bytes than a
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
  per-pack `LayoutDictionary` on L2 fragment packs to deduplicate repeated
  column-mapping arrays across fragments.

```text
{dataset_root}/
    _meta/
        sb/<id>.sb      Raw serialized LsmSuperblock protobuf
        sst/<id>.sst    Packed sorted table (Arrow IPC leaves + footer + trailer)

_versions/<encoded-version>.manifest
+-- schema inline on Manifest (fields, schema_metadata)
+-- ManifestLsmMetadata (total_fragments, total_rows, visible_rows)
    +-- superblock inline or _meta/sb/<id>.sb
    |   +-- fragment_root           L2 packs + l2_leaves (or inline_fragments), L1 runs
    |   +-- index_root              L2 packs (or inline_index_metadata), L1 runs
    +-- fragment_l0_tail            inline deltas or _meta/sst/<id>.sst refs
    +-- index_l0_tail               inline deltas or _meta/sst/<id>.sst refs
```

## Opening a version

The proposed `Manifest.manifest_lsm` field carries `ManifestLsmMetadata` from
`protos/manifest_lsm.proto`, with `format_version` set to `1`. Presence of
`Manifest.manifest_lsm` requires the Manifest LSM feature bit in **both**
`reader_feature_flags` and `writer_feature_flags` (see [versioning](versioning.md)),
and setting that bit requires `Manifest.manifest_lsm` to be present. A half-set
manifest is invalid. When Manifest LSM is active, `Manifest.fragments` must be
empty, and both `Manifest.fragment_tree` and `Manifest.index_section` must be
absent.

Readers must inspect the feature words before reading the fragment list, even
for row counts, partial reads, or historical versions. Unrecognized required
feature bits or an unknown `format_version` must be rejected as unsupported;
contradictory fields (such as a non-empty `Manifest.fragments` alongside the
Manifest LSM feature bit) must be rejected as corrupt. Readers must never fall
back to interpreting the empty outer `Manifest.fragments` list as an empty
table.

`total_fragments`, `total_rows` (physical rows before deletions), and
`visible_rows` (rows excluding deletions) are always exact. Manifest LSM
requires known physical and deleted row counts on all fragments; `0`
unambiguously means zero rows, and `visible_rows` must not exceed `total_rows`.
All other `Manifest` fields, including `fields` and `schema_metadata`, retain
their existing semantics.

`ManifestLsmMetadata.superblock` must select either `inline_superblock` or
`external_superblock`. An unset `superblock` is corrupt. An external `.sb`
object stores a raw serialized `LsmSuperblock` protobuf with no extra header or
footer. Each domain root (`FragmentDomainRoot` and `IndexDomainRoot`) carries
its base state either inline (`inline_fragments` in strictly increasing
`DataFragment.id` order; `inline_index_metadata` as raw serialized
`IndexMetadata` protobufs in strictly increasing encoded key order) or
externally (`l2_packs` and `l2_leaves` for fragments; `l2_packs` for indices),
never both; an empty base has neither. Because inline base lists live directly
on the domain roots, even an external `.sb` may keep a small index catalog
inline in `index_root.inline_index_metadata` without writing an index `.sst`
pack.

Readers must reject any Manifest LSM envelope message (defined in
`protos/manifest_lsm.proto`) that has an unset or unrecognized `oneof` arm
(`superblock`, `FragmentL0Entry.payload`, `IndexL0Entry.payload`,
`FragmentDeltaAction.action`, `IndexDeltaAction.action`) or unrecognized
unknown protobuf fields. Embedded `DataFragment`, `DeletionFile`,
`DataOverlayFile`, and `IndexMetadata` payloads are exempt from this
unknown-field rejection and follow standard `Manifest` feature-flag rules
(preserving forward compatibility for writer-only flags such as
`FLAG_OBJECT_METADATA` and `FLAG_INDEX_MINOR_VERSIONS`).

### Feature flags

Dynamic index-domain feature flags defined in [Index Format](../index/index.md)
-- `FLAG_LOCAL_FRAGMENT_ALIASES` (`2^20`) and `FLAG_INDEX_FEATURE_FLAGS`
(`2^24`) -- keep their exact semantics from [versioning](versioning.md): writers
must set both reader and writer bits while any retained index segment uses the
feature, clear both bits as soon as no retained segment uses it, and recompute
them on clone, overwrite, and restore.

Fragment-domain dynamic flags -- `FLAG_INLINE_DELETIONS` (`2^19`), the
`FLAG_DELETION_FILE_PATHS` reader bit (`2^21`), and `FLAG_OBJECT_METADATA`
(`2^17`) when set by fragment metadata -- do not require an O(N) scan across
all fragments on incremental L0 removals. A writer must set the required flag
whenever a commit introduces a record that uses the feature, and may keep the
flag set across incremental fragment removals until a full fragment scan or
full L2 compaction confirms no live record requires it (at which point paired
bits may be cleared together, while `FLAG_DELETION_FILE_PATHS` retains its
sticky writer bit).

As noted in [versioning](versioning.md), Lance writers before 12.0.0 did not
check writer feature flags on every commit path (including restore and
compaction). Upgrade all writers and maintenance jobs before enabling Manifest
LSM on a table.

### Object references

Every external metadata object under `_meta/` is immutable and addressed by a
`RelativeObjectRef` containing a normalized `relative_path`, a positive stored
byte length (`file_size_bytes`), and a 32-byte BLAKE3 `content_hash` over the
exact stored bytes before any decompression.

Object paths must match `_meta/sb/<id>.sb` for external superblocks and
`_meta/sst/<id>.sst` for packs, where `<id>` is a unique immutable object
identifier (such as a lowercase hyphenated UUID or hex-encoded content hash).
Writers must generate unique `<id>` values and must never overwrite an existing
`_meta/` object. Readers must reject paths outside those two prefixes, paths
with a leading or trailing `/`, empty segments, `.` or `..` segments,
backslashes, NUL bytes, or non-normalized paths.

`BasePath.id` values in `Manifest.base_paths` must be unique. Readers must look
up entries by `BasePath.id`, never by array position (`0` is a valid ID,
distinct from an absent `base_id`), and must reject any unknown ID.

- For `RelativeObjectRef` (objects under `_meta/`), when `base_id` is set, it
  must identify a `BasePath` in `Manifest.base_paths` with
  `is_dataset_root = true`; readers must reject non-root entries. When
  `base_id` is absent, the reference inherits the resolved dataset root of its
  containing object, starting at the current table root for the version
  manifest. The resolved path is `{resolved_dataset_root}/{relative_path}`.
- Fragment- and index-owned file references (`DataFile`, overlay `DataFile`,
  `DeletionFile`, and `IndexMetadata`) stored inside `.sst` packs or inline
  metadata follow the same `base_id` inheritance rule when `base_id` is absent
  (inheriting the containing pack's or manifest's resolved dataset root). When
  `base_id` is explicitly set on a `DataFile` or overlay `DataFile`, it follows
  [Storage Layout](layout.md#base-path-system) and continues to allow
  `is_dataset_root = false` for imported files.

New `_meta/` objects must belong to the current dataset, and `_meta/` objects
owned by another dataset must never be modified. A shallow clone may reference
the source dataset's immutable external superblock (`external_superblock` with
`base_id` set) or unchanged `.sst` packs without copying them. A shallow
clone's `Manifest.base_paths` must include a dataset-root `BasePath` for the
source dataset and must preserve every `BasePath.id` referenced by any shared
immutable `_meta/` object at the exact same ID. New base paths must allocate
previously unused IDs. If a `BasePath.id` would collide with a different base,
the writer must copy the affected `_meta/` objects and remap their references
(or reject the operation); it must never repurpose an ID used by a shared
immutable object. When copying a `_meta/` object into another dataset, any
nested reference with absent `base_id` that previously inherited the source
dataset must be rewritten with an explicit `base_id` naming that source
dataset.

Two paths inside `FragmentReuseIndexDetails` (embedded in
`IndexMetadata.index_details`) need special handling on shallow clones:

- **Stable partitions:** Per
  [Fragment Reuse Index](../index/system/frag_reuse.md#stable-partition), a
  `StablePartition` with an unset `base_id` resolves
  `_fri/<map_id>/stable_partition.lance` under the dataset root rather than the
  containing `.sst` pack's inherited `effective_base`. A shallow clone must not
  share a source index pack unchanged when its `FragmentReuseIndexDetails`
  contains any `StablePartition` with an unset `base_id`. Instead, the clone
  must rewrite each affected FRI `IndexMetadata` entry (for example via an
  index L0 upsert or a new index pack in the clone) with every unset
  `StablePartition.base_id` explicitly set to the source dataset's
  `BasePath.id`, while preserving already-set `StablePartition.base_id` values
  under the same `Manifest.base_paths` IDs.
- **External files:** An `ExternalFile` inside `FragmentReuseIndexDetails` has
  no `base_id` field; its path resolves relative to the resolved dataset of the
  containing `IndexMetadata` (its `base_id` if set, otherwise the resolved
  dataset of the containing `.sst` pack or version manifest). When cloning or
  copying that index metadata into a different dataset where the inherited
  dataset would change, the writer must copy the referenced `ExternalFile` into
  the target dataset and rewrite its path before publication, or fail if it
  cannot be preserved.

## Reconstructing a snapshot

### Key spaces and Fragment IDs

The two domains use independent key spaces:

- **Fragment keys** are unsigned `uint64` fragment IDs sorted in ascending
  order. `Manifest.max_fragment_id` is authoritative for fragment ID
  allocation; Manifest LSM has no separate allocator. `max_fragment_id` is
  absent only before the first allocation or reservation in the lineage, and it
  never decreases (deletion does not reuse IDs, and restore must not lower it).
  Every fragment ID stored or targeted across L2, L1, and L0 must fit in `u32`
  (`<= 2^32 - 1`) and be at most `Manifest.max_fragment_id`; if
  `max_fragment_id` is absent, the fragment domain must be empty.
  `ReserveFragments` advances `Manifest.max_fragment_id` without appending a
  `FragmentL0Entry`.
- **Index keys** are encoded as `utf8(index_name) || 0x00 || uuid_bytes(16)`
  and compared lexicographically as unsigned bytes. Index names must be
  non-empty valid UTF-8 with no `0x00` bytes, and UUIDs must be 16 non-nil
  bytes (not all zero). To decode an `index_key`, a reader must verify that
  `len > 17`, `index_key[len - 17] == 0x00`, `index_key[0..len - 17]` is valid
  UTF-8 with no `0x00` bytes, and `index_key[len - 16..len]` is not all zero;
  it then takes `index_key[0..len - 17]` as `index_name` and
  `index_key[len - 16..len]` as the 16-byte UUID. Multiple segments sharing an
  index name have distinct UUIDs and are distinct records. Across all live
  segments in a resolved snapshot, `IndexMetadata.uuid` must be globally unique
  even across different index names.

### Layer ordering and structural invariants

To reconstruct a domain's logical state, start from its L2 base (inline or
external), apply `l1_runs` in order from oldest to newest, and then apply the
domain's L0 tail (`fragment_l0_tail` or `index_l0_tail`) in order from oldest
to newest. Any key not touched by a delta retains its previous value.

1. **Sequence watermark (`materialized_seq`)**: For each domain,
   `materialized_seq <= Manifest.version`. An empty initial table starts with
   `materialized_seq = 0`. A fresh base created by `Overwrite`, `ResetTable`,
   or flat-to-LSM upgrade sets `materialized_seq = Manifest.version` with empty
   `l1_runs` and empty L0 tail.
2. **L2 (base)**: Holds at most one record per key in strictly increasing key
   order. External base packs (`l2_packs`) must have disjoint, strictly
   increasing inclusive key ranges (`min <= max` per pack, and
   `packs[i - 1].max < packs[i].min`). In `FragmentDomainRoot`, `l2_packs` is
   empty if and only if `l2_leaves` is empty; every `l2_packs[i]` must have at
   least one entry in `l2_leaves`, with `l2_packs[i].min_fragment_id` equal to
   its first leaf's `min_fragment_id`, `max_fragment_id` equal to its last
   leaf's `max_fragment_id`, `visible_rows` equal to the sum of its leaves'
   `leaf_visible_rows`, and `num_entries` equal to the sum of row counts across
   its leaves.
3. **L1 (`l1_runs`)**: Consists of `FragmentL1Run` or `IndexL1Run` records
   covering disjoint, strictly increasing inclusive sequence intervals
   `[min_seq, max_seq]` with `1 <= min_seq <= max_seq <= materialized_seq`.
   Each run's `partitions` must be nonempty, with disjoint, strictly increasing
   inclusive key ranges and at most one action per key. Replaying an L1 run
   must produce the exact same logical state as replaying the individual
   commits it covers.
4. **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Consists of
   `FragmentL0Entry` or `IndexL0Entry` records with strictly increasing `seq`,
   all satisfying `materialized_seq < seq <= Manifest.version` (gaps are normal
   when commits do not touch that domain). Each entry carries a nonempty set of
   actions for its domain, either inline (`FragmentL0InlineDelta` /
   `IndexL0InlineDelta`) or spilled to a single `.sst` delta pack
   (`spilled_pack`). Duplicate keys within a single L0 entry are invalid.

A point lookup searches only the packs and leaves whose inclusive key bounds
cover the target key, checks any optional Roaring filter on fragment delta
packs, and replays matching actions in L2 -> L1 -> L0 order. A full scan merges
the sorted keys across L2, L1, and L0 (sorting inline L0 actions by key first,
since inline L0 deltas are not required to be sorted on disk). Point lookups
and scans must agree on every key. Because `replace_deletion_file` does not
repeat the fragment's data files, resolving a fragment touched by
`replace_deletion_file` still reads the underlying fragment record from an
earlier layer.

### Actions

Every delta action must select exactly one variant in its `oneof action`, and
any message payload required by that variant must be present.

| Action | Precondition | Effect |
|---|---|---|
| `FragmentDeltaAction.upsert_fragment` | None (`upsert_fragment.id == fragment_id`, known row counts) | Install or replace the complete `DataFragment` at `fragment_id`. |
| `FragmentDeltaAction.replace_deletion_file` | Live fragment exists at `fragment_id`, else corrupt | Replace `deletion_file` (or clear it when `ReplaceDeletionFile.deletion_file` is absent), leaving all other `DataFragment` fields unchanged. |
| `FragmentDeltaAction.remove_fragment` (`RemoveFragment`) | Live fragment exists at `fragment_id`, else corrupt | Remove the live fragment at `fragment_id`. |
| `IndexDeltaAction.upsert_index_metadata` | Valid `IndexMetadata` matching `index_key`, globally unique UUID across live segments | Install or replace the index segment at `index_key`, preserving all `IndexMetadata` fields (coverage, feature flags, aliases, minor version, details). |
| `IndexDeltaAction.remove_index` (`RemoveIndex`) | Live index segment exists at `index_key`, else corrupt | Remove the index segment at `index_key`. |

Each `FragmentDeltaAction` carries `visible_rows_delta`: the exact signed
change in visible rows (`after_visible_rows - before_visible_rows`, where an
absent fragment counts as `0`). When the prior fragment state is available
during replay or validation, readers must verify that the recomputed delta
matches `visible_rows_delta`.

When compaction folds multiple deltas for the same key across a sequence
interval into one action:

- Folding two actions sums their `visible_rows_delta` with overflow checking
  and keeps the resulting net action (`upsert` + `replace_deletion_file`
  becomes `upsert` with the updated deletion descriptor;
  `replace_deletion_file` + `replace_deletion_file` keeps the newer deletion
  descriptor; any action followed by `upsert` becomes that `upsert`).
- If an interval ends with `remove_fragment` (or `remove_index`) and the key
  did not exist in any older layer prior to the interval (for example, an
  insert followed by a removal within the interval), compaction must omit the
  key altogether rather than emitting a removal against an absent key.
- If every action in a flushed interval cancels out, compaction advances
  `materialized_seq` to `to_seq` without writing an empty L1 run.
- A removal tombstone (`remove_fragment` / `remove_index`) may be dropped once
  folded into L2, where no older layer can still expose a record for that key.

### Counts and offsets

Every live fragment stored in Manifest LSM must have a known `physical_rows`
(`0` means zero rows) and, when `deletion_file` is present, a known
`num_deleted_rows` (`<= physical_rows`). A fragment's visible row count is
`physical_rows - num_deleted_rows` (with `0` deleted when `deletion_file` is
absent). Overflow, underflow, or `num_deleted_rows > physical_rows` is corrupt.

To maintain manifest-level `total_rows` and `visible_rows`, subtract the old
contribution of each touched fragment (zero if previously absent) and add the
new contribution (zero if removed). Deletion-only edits leave `total_rows`
unchanged.

In `FragmentDomainRoot`, `l2_leaves` lists every leaf across all `l2_packs`
exactly once in strictly increasing fragment-ID order. Each entry's
`pack_index` is a zero-based index into `l2_packs`, and its `offset`, `length`,
`content_hash`, key bounds, and `leaf_visible_rows` must match the leaf stream
inside `l2_packs[pack_index]`. On superblock load, readers compute the
exclusive visible-row prefix sum in memory:

```text
prefix[0] = 0
prefix[i] = prefix[i - 1] + l2_leaves[i - 1].leaf_visible_rows
```

When no L1/L0 deltas apply, resolving a logical row offset (`take(offset)`)
first checks `offset < ManifestLsmMetadata.visible_rows` (any offset at or
above `visible_rows` is out of range). Because a leaf whose fragments are all
soft-deleted has `leaf_visible_rows == 0` -- giving it an empty interval
`[prefix, prefix)` that shares `prefix` with its successor -- binary search
must select the unique leaf satisfying:

```text
prefix[i] <= offset < prefix[i] + l2_leaves[i].leaf_visible_rows
```

Equivalently, binary-search for the first index `i` where
`prefix[i] + l2_leaves[i].leaf_visible_rows > offset`. The reader then fetches
that single leaf, subtracts `prefix[i]`, walks the leaf's `visible_rows` column
to locate the target fragment, and skips deleted row positions within it. When
L1/L0 deltas are present, the reader uses `visible_rows_delta` from
`FragmentDeltaPackRef`, `FragmentDeltaLeafEntry`, and `FragmentDeltaAction` to
adjust region prefixes and skip unaffected leaves, resolving only the straddling
region.

## Packed sorted tables

Each `_meta/sst/<id>.sst` pack stores a single domain and a single leaf schema.
Its physical layout is strictly contiguous from byte `0` to `file_size_bytes`
with zero gaps or padding:

1. One or more Arrow IPC leaf streams (`leaf_count >= 1`) back-to-back starting
   at offset `0`.
2. Footer suffix `[footer_offset, file_size_bytes)` of exact length
   `footer_size_bytes` (`48 <= footer_size_bytes < file_size_bytes`),
   consisting of:
   1. Optional `LayoutDictionary` (single RFC 8878 Zstandard frame, L2 fragment
      base packs only).
   2. Optional leaf directory (single RFC 8878 Zstandard frame:
      `FragmentDeltaLeafDirectory` on fragment delta packs, or
      `IndexLeafDirectory` on index base and index delta packs; omitted on L2
      fragment base packs).
   3. Optional Roaring bitmap filter (uncompressed 32-bit portable Roaring
      bitmap, fragment delta packs only).
   4. Fixed 48-byte little-endian trailer at `file_size_bytes - 48`.

All trailer integers are unsigned little-endian. Offsets are absolute byte
offsets from the start of the `.sst` file, lengths count exact stored bytes,
and an absent optional section must have offset `0` and length `0`.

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

### Contiguity and per-role section rules

Let `leaves_end = leaf[leaf_count - 1].offset + leaf[leaf_count - 1].length`
and `footer_offset = file_size_bytes - footer_size_bytes`. Every pack must
satisfy all of the following exact byte equations:

- `leaf[0].offset == 0`, `leaf[i].length > 0`, and
  `leaf[i].offset == leaf[i - 1].offset + leaf[i - 1].length` for all
  `1 <= i < leaf_count`.
- `leaves_end == footer_offset`, `48 <= footer_size_bytes < file_size_bytes`,
  and `dictionary_length + directory_length + filter_length + 48 == footer_size_bytes`.
- Whenever `dictionary_length > 0`, `dictionary_offset == footer_offset`.
- Whenever `directory_length > 0`,
  `directory_offset == footer_offset + dictionary_length`.
- Whenever `filter_length > 0`,
  `filter_offset == footer_offset + dictionary_length + directory_length`.
- `leaf_count >= 1`, `pack_version == 1`, and the trailing 4 bytes equal ASCII
  `"LSST"`.

Per-role section rules (disallowed sections must have offset `0` and length `0`):

| Pack role | Reference message | Leaf schema | `LayoutDictionary` | Leaf directory | Roaring filter |
|---|---|---|---|---|---|
| Fragment L2 base | `FragmentBasePackRef` | `fragment_base` | Optional (required if any file or overlay exists) | Forbidden (`0`; `l2_leaves` is authoritative) | Forbidden (`0`) |
| Fragment delta (L0/L1) | `FragmentDeltaPackRef` | `fragment_delta` | Forbidden (`0`) | Required (`FragmentDeltaLeafDirectory`) | Optional (exact touched IDs) |
| Index L2 base | `IndexPackRef` | `index_base` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |
| Index delta (L0/L1) | `IndexPackRef` | `index_delta` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |

Additional section wire rules:

- **Zstandard framing**: `LayoutDictionary`, `FragmentDeltaLeafDirectory`, and
  `IndexLeafDirectory` must each be encoded as a single standard RFC 8878
  Zstandard frame with no trailing bytes (concatenated frames must be
  rejected).
- **Roaring filter**: When present on a fragment delta pack, the filter uses
  the uncompressed 32-bit portable Roaring bitmap format and must record the
  exact set of `fragment_id`s present in the pack's leaves (including
  removals), with no false positives and no false negatives.
- **Directory agreement**: On L2 fragment base packs, `leaf_count` must equal
  the number of `FragmentDomainRoot.l2_leaves` entries referencing that pack.
  On delta and index packs, `leaf_count` must equal `entries.len()` in the
  decoded leaf directory (`FragmentDeltaLeafEntry` or `IndexLeafEntry`
  records), the directory entries must match the pack's inclusive key bounds,
  and for fragment delta packs the sum of leaf `visible_rows_delta` values must
  equal `FragmentDeltaPackRef.visible_rows_delta`.
- **Key ordering**: Keys must increase strictly within every leaf and across
  consecutive leaves. Readers must reject overlapping or out-of-bounds ranges,
  arithmetic overflow, unknown `pack_version` values, and any disagreement
  between the enclosing pack reference, the trailer, the directory, and the
  decoded leaves.

### Integrity verification

- **Full-pack reads** (full scans or compaction) verify `file_size_bytes` and
  the 32-byte BLAKE3 `RelativeObjectRef.content_hash` over the entire file
  before decoding, and verify `footer_hash` and contiguity against the trailer.
- **Cold range reads of an L2 fragment base leaf** fetch two byte ranges in one
  parallel stage: the target leaf `[offset, offset + length)` (verified against
  `FragmentLeafPointer.content_hash`) and the pack footer
  `[file_size_bytes - footer_size_bytes, file_size_bytes)` (verified against
  `FragmentBasePackRef.footer_hash`). Once the `LayoutDictionary` is cached by
  pack identity, subsequent lookups in the same pack fetch only the target leaf
  range.
- **Cold range reads of a delta or index pack** first fetch and verify the pack
  footer `[file_size_bytes - footer_size_bytes, file_size_bytes)` against
  `footer_hash` in 1 RTT (yielding the trailer, leaf directory, and optional
  Roaring filter), and then fetch and verify only the matching leaf range
  against its directory entry's `content_hash`.

### Leaf schemas

Each leaf is a complete Arrow IPC stream using **Arrow IPC Metadata Version
V5**, containing one schema message, zero dictionary batches, exactly one
nonempty record batch (`num_rows >= 1`), and a trailing end-of-stream marker.
Both schema-level and field-level custom metadata must be empty. The record
batch must use Arrow IPC Zstandard buffer compression
(`BodyCompressionMethod.BUFFER` with `CompressionType.ZSTD`); readers must
reject uncompressed batches, LZ4, or any unknown compression codec. Readers
must also reject trailing bytes, multiple batches, dictionary batches, or any
schema mismatch (including field order, types, and nullability).

```python
import pyarrow as pa

file_descriptor = pa.struct([
    pa.field("path", pa.utf8(), nullable=False),
    pa.field("layout_shape_id", pa.uint32(), nullable=False),
    pa.field("file_size_bytes", pa.uint64(), nullable=True),
    pa.field("file_metadata_size_bytes", pa.uint64(), nullable=True),
    pa.field("base_id", pa.uint32(), nullable=True),
])

overlay_descriptor = pa.struct([
    pa.field("data_file", file_descriptor, nullable=False),
    pa.field("overlay_meta", pa.binary(), nullable=False),
])

fragment_base = pa.schema([
    pa.field("fragment_id", pa.uint64(), nullable=False),
    pa.field("visible_rows", pa.uint64(), nullable=False),
    pa.field("files", pa.list_(pa.field("item", file_descriptor, nullable=False)), nullable=False),
    pa.field("overlays", pa.list_(pa.field("item", overlay_descriptor, nullable=False)), nullable=False),
    pa.field("fragment_meta", pa.binary(), nullable=False),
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
In `fragment_base`, both `files` and `overlays[].data_file` use
`layout_shape_id` to index zero-based into the containing pack's
`LayoutDictionary.shapes` (`LayoutShape` entries) so those column-mapping
arrays are stored once per pack rather than repeated for every file of every
fragment. Writers must remap `layout_shape_id` when repacking fragments into a
new pack.

Field rules for `fragment_base`:

- `file_descriptor.path` must be non-empty. `file_size_bytes` and
  `file_metadata_size_bytes` use `null` for unknown (mapping to `0` on
  `DataFile`); when non-null, both must be positive (`> 0`), and readers must
  reject `0`. `base_id` of `null` inherits the pack's resolved dataset root.
- `overlay_descriptor.overlay_meta` holds a raw serialized `DataOverlayFile`
  protobuf with `data_file` omitted. Readers must reject a populated
  `data_file` inside `overlay_meta`, then restore `data_file` from the sibling
  `data_file` struct. `coverage` (`shared_offset_bitmap` or `field_coverage`)
  and `committed_version` retain their `DataOverlayFile` protobuf semantics.
- `fragment_meta` holds a raw serialized `DataFragment` protobuf with `id` set
  to `0` and `files` and `overlays` empty. Readers must reject a nonzero
  protobuf `id` or nonempty `files` or `overlays`, then restore those fields
  from the row. All other `DataFragment` fields -- including `deletion_file`,
  row-lineage sequences, `physical_rows`, `clustering_id` (non-zero when
  present), `metadata`, and any future fields added to `DataFragment` -- retain
  their protobuf representation and semantics.
- `visible_rows` must equal `physical_rows - deletion_file.num_deleted_rows`
  (with `0` deleted if `deletion_file` is absent). Readers must verify this
  equality on decode and verify that the leaf sum equals
  `FragmentLeafPointer.leaf_visible_rows`.
- Empty `files` or `overlays` are represented as empty lists `[]`. Readers and
  writers must preserve file and overlay list order, duplicate `DataFile.path`
  entries, negative system field IDs (hidden lineage and tombstoned fields),
  and [overlay precedence](data_overlay_file.md).

In `index_base`, `index_metadata_pb` holds a raw serialized `IndexMetadata`
protobuf whose `name` and 16-byte `uuid` must match `index_key`. In
`fragment_delta` and `index_delta`, `action_pb` holds a raw serialized
`FragmentDeltaAction` or `IndexDeltaAction`, respectively, and the key inside
the protobuf must match the Arrow key column. All protobuf payloads in Arrow
binary columns are raw wire-format messages without length prefixes or extra
compression.

## Committing a version

Every [transaction](transaction.md) validates against the resolved snapshot and
follows the same conflict-detection and rebase rules on flat and Manifest LSM
tables. For example, dropping an indexed column must remove the affected index
segments in the same commit, and an update preserves the creation version of a
carried row ID while stamping its last-updated version with the version that
actually commits.

1. Validate the transaction against the current parent snapshot.
2. Write any new immutable `_meta/` objects first and reuse unchanged
   references from the parent. A single commit may append to both
   `fragment_l0_tail` and `index_l0_tail`.
3. Publish one version manifest through the table's atomic commit protocol.
   Readers must pin both domain roots and both L0 tails to that single
   manifest.

When two non-conflicting data or index writers race for the next version, the
loser reads the winning manifest and intervening transaction(s), verifies
compatibility under normal transaction rules, recomputes version-dependent
fields (IDs, versions, counts, feature flags), appends its `FragmentL0Entry`
and/or `IndexL0Entry` to the winner's L0 tail while reusing the winner's
superblock, and retries -- requiring zero `_meta/` rewrites unless its own
delta spills to a new `.sst` pack. After an ambiguous publication outcome,
retain newly written `_meta/` objects until commit ownership is resolved
through the table's transaction record.

### Metadata compaction

`CompactMetadata` is a top-level layout-only `Transaction` operation (not a
step inside Transaction V2's `CompositeOperation`) that reorganizes a single
domain (`LSM_DOMAIN_FRAGMENT` or `LSM_DOMAIN_INDEX`) without changing the
logical snapshot or the sibling domain. Only Manifest LSM snapshots may commit
`CompactMetadata`. A transaction-history reader that does not recognize
`CompactMetadata` must treat it as a conflict barrier.

- `from_seq` must equal the target domain's current `materialized_seq`, and
  `to_seq >= from_seq` is required. A flush consumes all L0 entries in
  `(from_seq, to_seq]`, advances `materialized_seq` to `to_seq`, and retains
  any newer L0 entries (`seq > to_seq`).
- When `from_seq == to_seq`, no L0 entries are consumed; compaction may merge
  adjacent L1 runs or fold an oldest prefix of L1 runs into L2.

Bidirectional conflict matrix for `CompactMetadata`:

| Incoming operation | Committed operation | Result |
|---|---|---|
| Normal operation (`Append`, `Delete`, `Update`, `CreateIndex`, `Rewrite`, `Merge`, `Project`, `DataOverlay`, `DataReplacement`, `UpdateConfig`, `UpdateBases`, `ReserveFragments`, `UpdateMemWalState`, `CompositeOperation` without `ResetTable`) | `CompactMetadata` | **No conflict (rebase)**: treat `CompactMetadata` as a logical no-op and rebase onto the compacted superblock. |
| `Overwrite`, `Restore`, or `CompositeOperation` containing `ResetTable` | `CompactMetadata` | **No conflict (rebase)**: `CompactMetadata` does not alter logical state. |
| `CompactMetadata` | Normal operation (above, excluding `ResetTable`) | **Compatible (rebase)**: preserve all non-compacted manifest state from the committed parent (including `fields`, `schema_metadata`, `base_paths`, `config`, `table_metadata`, `clustering`, `data_format`, `total_fragments`, `total_rows`, `visible_rows`, all watermarks, and feature flags), the sibling domain (root and L0 tail), and any newer L0 entries (`seq > to_seq`) on the compacted domain. |
| `CompactMetadata` (domain A) | `CompactMetadata` (domain B != A) | **Compatible (rebase)**: preserve sibling domain B's compacted root and L0 tail. |
| `CompactMetadata` (domain A) | `CompactMetadata` (domain A) | **Conflict**: abort or replan from the latest manifest. |
| `CompactMetadata` | `Overwrite`, `Restore`, or `CompositeOperation` containing `ResetTable` | **Conflict**: abort or replan from the latest manifest. |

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
row lineage, schema, index metadata, and `base_paths`. Writers must resolve any
legacy unknown `physical_rows` or `num_deleted_rows` counts during upgrade so
that every fragment in the resulting Manifest LSM snapshot has known counts.
Writers must reject an upgrade input containing duplicate or out-of-order
fragment IDs because flat manifests define logical row order (`take(offset)`)
by the order of `Manifest.fragments`, whereas Manifest LSM orders fragments by
ascending `fragment_id`; sorting an out-of-order flat list would silently
reorder logical row offsets.

Manifest LSM is strictly one-way: once a table lineage uses Manifest LSM,
subsequent commits -- including `Overwrite`, `Restore`, and Transaction V2
`ResetTable` -- remain in the Manifest LSM layout (there is no downgrade back
to flat manifests).

`Overwrite`, `Restore`, and `ResetTable` must preserve all allocation
watermarks and sticky table metadata across the lineage: `max_fragment_id`,
`next_row_id`, `max_allocated_field_id`, `max_clustering_id`, `table_uuid`
(including [table UUID](index.md#table-uuid) restore rejection rules), and all
sticky or one-way feature flags (`FLAG_MANAGED_BLOBS`, `FLAG_ZONE_WRITE_SEEDS`,
`FLAG_DECIMAL32_AND_DECIMAL64`, `FLAG_MIXED_DATA_FILE_VERSIONS`,
`FLAG_DELETION_FILE_PATHS` writer bit, `FLAG_INDEX_MINOR_VERSIONS`,
`FLAG_TABLE_UUID`, `FLAG_NON_REUSABLE_FIELD_IDS`, and the Manifest LSM flag
itself).

- Restoring to an earlier Manifest LSM version `V_old` on the same monotonic
  timeline where `V_old < V_new` may reuse `V_old`'s superblock (inline or
  external) and L0 tails directly, preserving their original `materialized_seq`
  and `seq <= V_old < V_new`.
- Restoring from a Manifest LSM snapshot whose version does not satisfy
  `V_old < V_new` -- for example, restoring a detached snapshot (whose version
  has the high bit set, so `V_old > V_new`) into main -- must not reuse
  `materialized_seq` or L0 entries stamped with `seq > V_new`; the writer must
  materialize the restored state into a fresh Manifest LSM base at
  `materialized_seq = V_new` with empty `l1_runs` and empty L0 tails.
- Restoring to a pre-upgrade flat snapshot likewise converts that snapshot into
  a fresh Manifest LSM base at `materialized_seq = V_new` with empty `l1_runs`
  and empty L0 tails.
- `Overwrite` and `ResetTable` similarly write a fresh base at
  `materialized_seq = V_new` with empty `l1_runs` and empty L0 tails.

Garbage collection must trace every retained version, branch, tag, detached
version, and shared clone base. For each retained snapshot, mark all reachable
`_meta/` objects (external superblocks, L2 packs, L1 partitions, and spilled L0
packs) together with the full standard table-object reachability set derived
from the resolved fragment and index states (including data files, overlays,
deletion files, row-lineage files, index files, Managed Blobs under `_blobs/`,
Fragment Reuse Index files under `_fri/`, and transaction files). Identify
objects by `(effective_base, relative_path)`.

Unreferenced `_meta/` objects under the current dataset root must follow the
same age and in-progress grace window as `data/` files before deletion, so
cleanup does not delete objects belonging to an in-flight writer or compactor.
Cleanup must never delete objects whose `effective_base` is an external
`BasePath`; `_meta/` object lifetime across shallow clones follows the same
contract as shared `data/` files. Any traversal error must abort cleanup for
that root, and rolling back a failed commit attempt must never delete an object
inherited from an earlier version.

## Non-goals and deliberate tradeoffs

- **Minimal delta action set**: `FragmentDeltaAction` intentionally provides
  only `upsert_fragment`, `replace_deletion_file`, and `remove_fragment`
  (omitting fine-grained `add_data_file` / `replace_data_file` variants). This
  keeps delta replay and compaction folding small and self-contained at the
  cost of writing a full `DataFragment` in `upsert_fragment` for column-append
  or file-replacement commits.
- **Deferred orthogonal extensions**: Externalizing wide table schemas and
  indexing committed transaction receipts apply equally to flat and LSM tables;
  both are intentionally left out of Manifest LSM v1 so they can be evaluated
  as independent `Manifest`-level proposals if needed.
- **Writer policies**: Inline thresholds, target leaf sizes, pack sizes, and
  compaction schedules are outside the on-disk format contract.

## Open format decisions

Two format details are intentionally left open for review before starting a
format vote:

1. **Tag, feature-bit, and `IndexMetadata` placement**: Decide whether to
   retire the experimental [Fragment Metadata Tree](fragment_metadata.md) and
   reuse `Manifest` field 22 and feature bit 12 or allocate a new field/bit
   pair alongside `Transaction.compact_metadata`, and decide whether to extract
   `IndexMetadata` (and `UUID`) out of `protos/table.proto` into a shared proto
   file so `protos/manifest_lsm.proto` can use typed `IndexMetadata` instead of
   raw `bytes`.
2. **BLAKE3 integrity hashes vs object-store integrity**: This proposal keeps
   32-byte BLAKE3 hashes on `RelativeObjectRef.content_hash`, pack
   `footer_hash`, and leaf `content_hash` so cold range reads are
   cryptographically verified in 1 RTT and cacheable by content hash. Decide
   whether to keep these hashes in v1 or rely on object-store integrity like
   the rest of the Lance table format (which would cut `FragmentLeafPointer`
   and external superblock size roughly in half).

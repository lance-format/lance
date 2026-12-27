# Manifest LSM

!!! note "Manifest LSM requires feature flag 4096, `FLAG_MANIFEST_LSM`"

    Flat manifests remain the default. Manifest LSM is selected by setting
    `FLAG_MANIFEST_LSM` (`2^12`) in both `reader_feature_flags` and
    `writer_feature_flags`.

In Lance's flat manifest format, every commit rewrites the full fragment list
and index section into `_versions/<encoded-version>.manifest`. On tables with
tens of thousands of fragments, appending one fragment rewrites megabytes of
unchanged metadata, and opening the table downloads the full list even for a
row count or a single-fragment lookup.

Manifest LSM moves settled fragment and index metadata into immutable objects
under `_meta/` and appends recent commits to small L0 tails inside the version
manifest. Every version still opens directly from its manifest and referenced
`_meta/` objects without walking older versions.

Readers must treat any violation of a requirement on this page as a corrupt
snapshot unless explicitly marked as an unsupported feature or version.

## Layout overview

Manifest LSM keeps the table schema (`Manifest.fields`, `schema_metadata`) and
exact table counts (`total_fragments`, `total_rows`, `visible_rows`) directly
on the version manifest, so opening a table or running `count_rows` requires
zero `_meta/` reads.

Fragment metadata and index metadata live in two independent LSM domains under
a single superblock and version manifest. Transactions touching both domains
(such as dropping an indexed column or publishing an index) commit atomically,
while background compaction can flush or merge either domain independently.

Each domain organizes its records into three layers:

- **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Fresh commits stored inline in
  the version manifest, or spilled to a single `.sst` delta pack for large
  commits, without rewriting the superblock or older packs.
- **L1 (`l1_runs`)**: Flushed L0 intervals stored as sorted, key-partitioned
  delta packs. Fragment delta packs may carry an uncompressed 32-bit portable
  Roaring bitmap filter so point lookups skip untouched partitions (required on
  spilled L0 packs).
- **L2 (`l2_packs`, plus `l2_leaves` for fragments)**: Settled sorted base
  state in immutable `.sst` packs. In the fragment domain, `l2_leaves` is a
  flat sorted directory of every L2 leaf promoted directly into the superblock,
  so fragment-ID and row-offset lookups locate the target pack and leaf byte
  range with one binary search and zero interior-node hops. Fragment packs can
  carry a per-pack `LayoutDictionary` to deduplicate repeated column-mapping
  arrays across files.

```text
{dataset_root}/
    _meta/
        sb/<id>.sb      Raw serialized LsmSuperblock protobuf
        sst/<id>.sst    Packed sorted table (Arrow IPC leaves + footer + trailer)

_versions/<encoded-version>.manifest
+-- schema inline on Manifest (fields, schema_metadata)
+-- Manifest.manifest_lsm (field 22: ManifestLsmMetadata)
    +-- total_fragments, total_rows, visible_rows
    +-- superblock inline or _meta/sb/<id>.sb
    |   +-- fragment_root   L2 packs + l2_leaves (or inline_fragments), L1 runs
    |   +-- index_root      L2 packs (or inline_index_metadata), L1 runs
    +-- fragment_l0_tail    inline deltas or _meta/sst/<id>.sst refs
    +-- index_l0_tail       inline deltas or _meta/sst/<id>.sst refs
```

Protobuf schemas live in `protos/manifest_lsm.proto` (`ManifestLsmMetadata` and
pack/superblock messages), `protos/index_metadata.proto` (`UUID`,
`IndexMetadata`, `IndexFile`), `protos/table.proto` (`Manifest.manifest_lsm =
22`), and `protos/transaction/transaction.proto`
(`Transaction.compact_metadata = 117`).

## Opening a version

`Manifest.manifest_lsm` (field 22) carries `ManifestLsmMetadata` with
`format_version = 1`. Presence of `Manifest.manifest_lsm` requires
`FLAG_MANIFEST_LSM` (`2^12`) in **both** `reader_feature_flags` and
`writer_feature_flags` (see [versioning](versioning.md)), and setting either
bit requires both bits and `Manifest.manifest_lsm` to be present. A half-set
manifest is corrupt. When Manifest LSM is active, `Manifest.fragments` must be
empty and `Manifest.index_section` must be absent.

Readers must inspect the feature words before reading `Manifest.fragments`,
even for row counts, partial reads, or historical versions. Unrecognized
required feature bits or an unknown `format_version` must be rejected as
unsupported; contradictory fields (such as non-empty `Manifest.fragments` or a
present `Manifest.index_section` alongside `FLAG_MANIFEST_LSM`) must be
rejected as corrupt. Readers must never interpret an empty outer
`Manifest.fragments` list as an empty table.

`total_fragments`, `total_rows` (physical rows before deletions), and
`visible_rows` (rows excluding deletions) are always exact. Manifest LSM
requires known physical and deleted row counts on every live fragment; `0`
unambiguously means zero rows, and `visible_rows <= total_rows`. All other
`Manifest` fields retain their existing semantics.

`ManifestLsmMetadata.superblock` must select either `inline_superblock` or
`external_superblock`; an unset `superblock` is corrupt. An external `.sb`
object stores a raw serialized `LsmSuperblock` protobuf with no extra header or
footer.

Inside `LsmSuperblock`, either `fragment_root` (`FragmentDomainRoot`) or
`index_root` (`IndexDomainRoot`) may be omitted when that domain is empty; an
absent domain root is treated identically to an empty domain root with
`materialized_seq = 0`. Each domain root stores its base
state either inline (`inline_fragments` in strictly increasing
`DataFragment.id` order; `inline_index_metadata` in strictly increasing encoded
key order) or externally (`l2_packs` and `l2_leaves` for fragments; `l2_packs`
for indices), never both; an empty base has neither. An external `.sb` may keep
a small index catalog inline in `index_root.inline_index_metadata` without
writing an index `.sst` pack.

Readers must reject any Manifest LSM envelope message (defined in
`protos/manifest_lsm.proto`) with an unset or unrecognized `oneof` arm
(`superblock`, `FragmentL0Entry.payload`, `IndexL0Entry.payload`,
`FragmentDeltaAction.action`, `IndexDeltaAction.action`) or unrecognized
unknown protobuf fields. Embedded `DataFragment`, `DeletionFile`,
`DataOverlayFile`, and `IndexMetadata` payloads are exempt from unknown-field
rejection and follow standard `Manifest` feature-flag rules, preserving forward
compatibility for writer-only flags such as `FLAG_OBJECT_METADATA` and
`FLAG_INDEX_MINOR_VERSIONS`.

### Feature flags

Dynamic index-domain feature flags (`FLAG_LOCAL_FRAGMENT_ALIASES`, `2^20`, and
`FLAG_INDEX_FEATURE_FLAGS`, `2^24`) keep their exact semantics from
[versioning](versioning.md) and [Index Format](../index/index.md): writers must
set both reader and writer bits while any retained index segment uses the
feature, clear both bits as soon as none do, and recompute them on clone,
overwrite, and restore.

Fragment-domain dynamic flags (such as `FLAG_DELETION_FILES` (`2^0`),
`FLAG_UNSTABLE_DATA_OVERLAY_FILES` (`2^6`), `FLAG_SPILLED_ROW_LINEAGE`
(`2^11`), `FLAG_INLINE_DELETIONS` (`2^19`), the `FLAG_DELETION_FILE_PATHS`
reader bit (`2^21`), and fragment-driven `FLAG_OBJECT_METADATA` (`2^17`)) do
not require an O(N) scan across all fragments on incremental L0 removals. A writer must set the required flag
whenever a commit introduces a record that uses the feature, and may leave it
set across incremental removals. A writer may clear a dynamic fragment flag
only when the **post-rebase** snapshot has no live records requiring it, after
inspecting both the compacted state and every retained `seq > to_seq` entry in
`fragment_l0_tail` (or only when `fragment_l0_tail` is empty after rebase).
When clearing, paired bits clear together while `FLAG_DELETION_FILE_PATHS`
keeps its sticky writer bit.

As noted in [versioning](versioning.md), Lance writers before 12.0.0 did not
check writer flags on every commit path (including restore and compaction).
Upgrade all writers and maintenance jobs before enabling Manifest LSM.

### Object references

Every external metadata object under `_meta/` is immutable and addressed by a
`RelativeObjectRef` containing a normalized `relative_path`, an optional
`base_id`, and a positive `file_size_bytes` covering the exact stored bytes
before decompression. Manifest LSM relies on object-store integrity and unique
immutable object paths like the rest of the Lance table format rather than
per-object or per-leaf content hashes.

Object paths must match `_meta/sb/<id>.sb` for external superblocks and
`_meta/sst/<id>.sst` for packs, where `<id>` is a unique immutable identifier
(such as a lowercase hyphenated UUID). Writers must generate unique `<id>`
values and must never overwrite an existing `_meta/` object. Readers must
reject paths outside those two prefixes, paths with leading or trailing `/`,
empty segments, `.` or `..` segments, backslashes, NUL bytes, or non-normalized
paths.

`BasePath.id` values in `Manifest.base_paths` must be unique. Readers must look
up entries by `BasePath.id`, never by array position (`0` is a valid ID,
distinct from an absent `base_id`), and must reject any unknown ID.

- **Metadata objects (`RelativeObjectRef`)**: When `base_id` is set, it must
  name a `BasePath` in `Manifest.base_paths` with `is_dataset_root = true`;
  non-root entries must be rejected. When `base_id` is absent, the reference
  inherits the resolved dataset root of its containing object, starting at the
  current table root for the version manifest. The resolved path is
  `{resolved_dataset_root}/{relative_path}`.
- **Fragment and index file references**: `DataFile`, overlay `DataFile`,
  `DeletionFile`, and `IndexMetadata` stored inside `.sst` packs or inline
  metadata follow the same inheritance rule when `base_id` is absent. When
  `base_id` is explicitly set on a `DataFile` or overlay `DataFile`, it follows
  [Storage Layout](layout.md#base-path-system) and continues to allow
  `is_dataset_root = false` for imported files.

New `_meta/` objects must belong to the current dataset, and `_meta/` objects
owned by another dataset must never be modified. A shallow clone may reference
the source dataset's immutable `external_superblock` (with `base_id` set) or
unchanged `.sst` packs without copying them. The clone's `Manifest.base_paths`
must include a dataset-root `BasePath` for the source dataset and preserve
every `BasePath.id` referenced by any shared `_meta/` object at the exact same
ID. New base paths must allocate unused IDs. If an ID would collide with a
different base, the writer must copy the affected `_meta/` objects and remap
their references (or reject the operation). When copying a `_meta/` object into
another dataset, any nested reference with absent `base_id` that previously
inherited the source dataset must be rewritten with an explicit `base_id`
naming that source dataset.

Two paths inside `FragmentReuseIndexDetails` (in `IndexMetadata.index_details`)
require special handling on shallow clones:

- **Stable partitions**: Per
  [Fragment Reuse Index](../index/system/frag_reuse.md#stable-partition), a
  `StablePartition` with an unset `base_id` resolves
  `_fri/<map_id>/stable_partition.lance` under the dataset root rather than the
  containing `.sst` pack's inherited base. A shallow clone must not share a
  source index pack unchanged when its `FragmentReuseIndexDetails` contains any
  `StablePartition` with an unset `base_id`; it must rewrite each affected FRI
  `IndexMetadata` entry (via an index L0 upsert or a new index pack) with every
  unset `StablePartition.base_id` set to the source dataset's `BasePath.id`,
  while keeping already-set values under the same `Manifest.base_paths` IDs.
- **External files**: `ExternalFile` has no `base_id` and resolves relative to
  the resolved dataset of its containing `IndexMetadata` (its `base_id` if set,
  otherwise the resolved dataset of the containing `.sst` pack or manifest).
  When cloning or copying that entry into a dataset where the inherited root
  would change, the writer must copy the `ExternalFile` into the target dataset
  and rewrite its path before publication, or fail if it cannot be preserved.

## Reconstructing a snapshot

### Key spaces and Fragment IDs

- **Fragment keys**: Unsigned `uint64` fragment IDs sorted in ascending order.
  `Manifest.max_fragment_id` is the sole fragment ID allocator; it is absent
  only before the first allocation or reservation and never decreases
  (including after deletion or restore). Every fragment ID across L2, L1, and
  L0 must fit in `u32` (`<= 2^32 - 1`) and be at most
  `Manifest.max_fragment_id`; if `max_fragment_id` is absent, the fragment
  domain must be empty. `ReserveFragments` advances `Manifest.max_fragment_id`
  without appending a `FragmentL0Entry`.
- **Index keys**: Encoded as `utf8(index_name) || 0x00 || uuid_bytes(16)` and
  compared lexicographically as unsigned bytes. Index names must be non-empty
  valid UTF-8 with no `0x00` bytes, and UUIDs must be 16 non-nil bytes (not all
  zero). To decode an `index_key`, verify `len > 17`,
  `index_key[len - 17] == 0x00`, `index_key[0..len - 17]` is valid UTF-8 with
  no `0x00` bytes, and `index_key[len - 16..len]` is not all zero; then take
  `index_key[0..len - 17]` as `index_name` and `index_key[len - 16..len]` as
  the 16-byte UUID. Multiple segments sharing a name have distinct UUIDs and
  are distinct records. Across all live segments in a snapshot,
  `IndexMetadata.uuid` must be globally unique even across different index
  names.

### Layer ordering and structural invariants

To reconstruct a domain's logical state, start from its L2 base (inline or
external), apply `l1_runs` from oldest to newest, then apply its L0 tail
(`fragment_l0_tail` or `index_l0_tail`) from oldest to newest. Any key not
touched by a delta retains its previous value.

1. **Sequence watermark (`materialized_seq`)**: For each domain,
   `materialized_seq <= Manifest.version`. An empty initial table starts at
   `materialized_seq = 0`. A fresh base written by `Overwrite`, `ResetTable`,
   or flat-to-LSM upgrade sets `materialized_seq = Manifest.version` with empty
   `l1_runs` and empty L0 tail.
2. **L2 (base)**: Holds at most one record per key in strictly increasing key
   order. External base packs (`l2_packs`) must have disjoint, strictly
   increasing inclusive key ranges (`min <= max` per pack and
   `packs[i - 1].max < packs[i].min`). In `FragmentDomainRoot`, `l2_packs` is
   empty if and only if `l2_leaves` is empty; every `l2_packs[i]` must have at
   least one entry in `l2_leaves`, with `min_fragment_id` matching its first
   leaf, `max_fragment_id` matching its last leaf, `visible_rows` matching the
   sum of its leaves' `leaf_visible_rows`, and `num_entries` matching the sum
   of row counts across its leaves.
3. **L1 (`l1_runs`)**: Consists of `FragmentL1Run` or `IndexL1Run` records
   covering disjoint, strictly increasing inclusive sequence intervals
   `[min_seq, max_seq]` with `1 <= min_seq <= max_seq <= materialized_seq`.
   Each run's `partitions` must be nonempty with disjoint, strictly increasing
   inclusive key ranges and at most one action per key. Replaying an L1 run
   must produce the exact same logical state as replaying the flushed L0
   entries in ascending `seq` order.
4. **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Entries have strictly
   increasing `seq` with `materialized_seq < seq <= Manifest.version` (gaps are
   normal when commits do not touch that domain). Each entry carries a nonempty
   set of actions either inline (`FragmentL0InlineDelta` /
   `IndexL0InlineDelta`) or in a single `.sst` delta pack (`spilled_pack`).
   Duplicate keys within one L0 entry are invalid.

A point lookup reads only packs and leaves whose inclusive key bounds cover the
target key, skips fragment delta packs whose optional Roaring filter excludes
the target ID, and replays matching actions in L2 -> L1 -> L0 order. A full
scan merges sorted keys across L2, L1, and L0 (sorting inline L0 actions first,
since inline L0 deltas are not required to be sorted on disk). Point lookups
and scans must agree on every key. Because `replace_deletion_file` omits data
files, resolving a fragment touched by `replace_deletion_file` still reads its
base `DataFragment` from an earlier layer.

### Actions

Every delta action must select one variant in `oneof action` and populate its
payload.

| Action | Precondition | Effect |
|---|---|---|
| `FragmentDeltaAction.upsert_fragment` | `upsert_fragment.id == fragment_id`, known row counts | Install or replace the complete `DataFragment` at `fragment_id`. |
| `FragmentDeltaAction.replace_deletion_file` | Live fragment exists at `fragment_id`, else corrupt | Replace `deletion_file` (or clear it when `deletion_file` is absent), leaving all other fields unchanged. |
| `FragmentDeltaAction.remove_fragment` | Live fragment exists at `fragment_id`, else corrupt | Remove the live fragment at `fragment_id`. |
| `IndexDeltaAction.upsert_index_metadata` | Valid `IndexMetadata` matching `index_key`, unique live UUID | Install or replace the index segment at `index_key`, preserving all `IndexMetadata` fields. |
| `IndexDeltaAction.remove_index` | Live index segment exists at `index_key`, else corrupt | Remove the index segment at `index_key`. |

`FragmentDeltaAction.visible_rows_delta` records the exact signed visible-row
change (`after_visible_rows - before_visible_rows`, treating an absent fragment
as `0`). Whenever the prior fragment state is available during replay or
validation, readers must verify that the recomputed delta matches
`visible_rows_delta`.

When compaction folds multiple deltas for the same key across a sequence
interval:

- Sum `visible_rows_delta` with overflow checking and keep the net action
  (`upsert` + `replace_deletion_file` becomes `upsert` with the updated
  deletion descriptor; `replace_deletion_file` + `replace_deletion_file` keeps
  the newer descriptor; any action followed by `upsert` becomes that `upsert`).
- If an interval ends with `remove_fragment` or `remove_index` for a key that
  did not exist prior to the interval (such as an insert followed by a removal
  in the same interval), omit the key rather than emitting a removal against an
  absent key.
- If every action in a flushed interval cancels out, advance `materialized_seq`
  to `to_seq` without writing an empty L1 run.
- Drop removal tombstones once folded into L2, where no older layer can still
  expose a record for that key.

### Counts and offsets

Every live fragment in Manifest LSM must have known `physical_rows` (`0` means
zero rows) and, when `deletion_file` is present, known `num_deleted_rows`
(`<= physical_rows`). Visible rows equal `physical_rows - num_deleted_rows`
(with `0` deleted when `deletion_file` is absent). Overflow, underflow, or
`num_deleted_rows > physical_rows` is corrupt.

To maintain manifest-level `total_rows` and `visible_rows`, subtract the old
contribution of each touched fragment (zero if absent) and add the new
contribution (zero if removed). Deletion-only edits leave `total_rows`
unchanged.

In `FragmentDomainRoot`, `l2_leaves` lists every leaf across all `l2_packs`
once in strictly increasing fragment-ID order. Each entry's `pack_index`,
`offset`, `length`, key bounds, and `leaf_visible_rows` must match the leaf
stream inside `l2_packs[pack_index]`. On superblock load, readers derive
exclusive visible-row prefix sums in memory:

```text
prefix[0] = 0
prefix[i] = prefix[i - 1] + l2_leaves[i - 1].leaf_visible_rows
```

When no L1/L0 deltas apply, resolving logical row offset `offset` first checks
`offset < ManifestLsmMetadata.visible_rows` (otherwise out of range). A leaf
whose fragments are all soft-deleted has `leaf_visible_rows == 0` and an empty
interval `[prefix, prefix)`, so binary search must select the unique leaf `i`
satisfying:

```text
prefix[i] <= offset < prefix[i] + l2_leaves[i].leaf_visible_rows
```

Equivalently, binary-search for the first `i` where
`prefix[i] + l2_leaves[i].leaf_visible_rows > offset`. The reader fetches that
single leaf, subtracts `prefix[i]`, walks the leaf's `visible_rows` column to
find the fragment, and skips deleted row positions within it. When L1/L0 deltas
are present, readers use `visible_rows_delta` on `FragmentDeltaPackRef`,
`FragmentDeltaLeafEntry`, and `FragmentDeltaAction` to adjust region prefixes
and skip unaffected leaves.

### Live fragment IDs

`FragmentDomainRoot.live_fragment_ids` holds the ID of every fragment live at
`materialized_seq`, so readers can compute index coverage, check membership, and
list fragment IDs without reading fragment leaves. For example, comparing an
index that covers fragments `{0, 1, 2, 3}` with live fragments `{0, 1, 2, 5}`
shows that `5` needs a scan and `3` no longer exists.

It is an uncompressed 32-bit portable Roaring bitmap. It must be set when
`l2_packs` or `l1_runs` is nonempty. Otherwise it must be empty, and the live set
at `materialized_seq` is the IDs in `inline_fragments`.

To get the live set of a snapshot, start from the set at `materialized_seq` and
apply `fragment_l0_tail` from oldest to newest:

- **Inline entries**: add the ID of each `upsert_fragment` and remove the ID of
  each `remove_fragment`. `replace_deletion_file` changes nothing.
- **Spilled entries**: read the pack footer, then compute
  `live = (live | filter) - removed_fragment_ids`, where `filter` is the pack's
  Roaring filter. IDs touched only by `replace_deletion_file` are already live.

The result must contain exactly `ManifestLsmMetadata.total_fragments` IDs.

Commits that only append to the L0 tail do not change `live_fragment_ids`. A
flush that advances `materialized_seq` applies the consumed L0 entries to it the
same way, without reading L2. Merging L1 runs or folding them into L2 leaves it
unchanged.

### Stable row ID bounds

On tables with stable row IDs, `RowIdBounds` on `FragmentLeafPointer`,
`FragmentDeltaPackRef`, and `FragmentDeltaLeafEntry` gives a conservative range
of the row IDs found there, so a row ID lookup can skip metadata that cannot
contain the row.

| `row_id_bounds` | Meaning | Reader |
|---|---|---|
| Absent | Unknown | Must not skip |
| Present, neither field set | Introduces no row IDs | May skip |
| Present, both fields set | All row IDs are within `[min_row_id, max_row_id]` | May skip IDs outside the range |

Rules for writers:

- Cover the full row ID sequence of every fragment in an L2 leaf, or of every
  `upsert_fragment` in a delta leaf or pack, including soft-deleted rows.
- Leave `row_id_bounds` absent on tables without stable row IDs (including
  removal-only or deletion-only delta packs and leaves), and whenever any
  covered fragment stores its row IDs outside the manifest and the writer does
  not know their range.
- On tables with stable row IDs, when every action in a delta leaf or pack is
  `remove_fragment` or `replace_deletion_file`, write a present `RowIdBounds`
  with neither field set. Otherwise, on tables without stable row IDs,
  `row_id_bounds` is absent.
- `max_row_id` must be less than `Manifest.next_row_id`. A pack's bounds must
  contain the bounds of all its leaves, and must be absent if any leaf's are.
- Recompute bounds from the output records when writing L1 or L2.

Bounds only select candidates. A row ID can appear in more than one live
fragment, because an update moves the row and soft-deletes the old copy. For a
row ID lookup, readers must:

1. Collect the IDs of fragments whose row ID sequence contains the row, from
   the L2 base (inline or external), L1 packs, and L0 entries, except those the
   bounds allow skipping.
2. Resolve each candidate through all layers to its current `DataFragment`.
   Drop it if it was removed or no longer contains the row ID.
3. Return the copy whose row is not soft-deleted.

Stopping at the first match can return a deleted copy.

## Packed sorted tables

Each `_meta/sst/<id>.sst` pack stores one domain and one leaf schema, laid out
contiguously from byte `0` to `file_size_bytes` with zero gaps or padding:

1. One or more Arrow IPC leaf streams (`leaf_count >= 1`) back-to-back starting
   at offset `0`.
2. Footer suffix `[footer_offset, file_size_bytes)` of exact length
   `footer_size_bytes` (`48 <= footer_size_bytes < file_size_bytes`), holding:
   1. Optional `LayoutDictionary` (single RFC 8878 Zstandard frame; fragment
      base and fragment delta packs).
   2. Optional leaf directory (single RFC 8878 Zstandard frame:
      `FragmentDeltaLeafDirectory` or `IndexLeafDirectory`; omitted on L2
      fragment base packs).
   3. Optional Roaring bitmap filter (uncompressed 32-bit portable Roaring
      bitmap; fragment delta packs only).
   4. Fixed 48-byte little-endian trailer at `file_size_bytes - 48`.

All trailer integers are unsigned little-endian. Offsets are absolute byte
offsets from the start of the `.sst` file, lengths count exact stored bytes,
and any absent optional section must have offset `0` and length `0`.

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

### Contiguity and per-role rules

Let `leaves_end = leaf[leaf_count - 1].offset + leaf[leaf_count - 1].length`
and `footer_offset = file_size_bytes - footer_size_bytes`. Every pack must
satisfy:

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

Per-role section rules (forbidden sections must have offset `0` and length `0`):

| Pack role | Reference message | Leaf schema | `LayoutDictionary` | Leaf directory | Roaring filter |
|---|---|---|---|---|---|
| Fragment L2 base | `FragmentBasePackRef` | `fragment_base` | Optional (required if any file or overlay exists) | Forbidden (`0`; `l2_leaves` is authoritative) | Forbidden (`0`) |
| Fragment delta (L0/L1) | `FragmentDeltaPackRef` | `fragment_delta` | Optional (required if any row sets `upsert_files` or `upsert_overlays`) | Required (`FragmentDeltaLeafDirectory`) | Required on spilled L0 packs, optional on L1 (exact touched IDs) |
| Index L2 base | `IndexPackRef` | `index_base` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |
| Index delta (L0/L1) | `IndexPackRef` | `index_delta` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |

Wire rules:

- **Zstandard framing**: `LayoutDictionary`, `FragmentDeltaLeafDirectory`, and
  `IndexLeafDirectory` must each be a single RFC 8878 Zstandard frame with no
  trailing bytes (concatenated frames must be rejected).
- **Roaring filter**: When present on a fragment delta pack, it uses the
  uncompressed 32-bit portable Roaring bitmap format and must record the exact
  set of `fragment_id`s in the pack's leaves (including removals), with no
  false positives or false negatives.
- **Removed IDs**: `FragmentDeltaLeafDirectory.removed_fragment_ids` must record
  exactly the `fragment_id`s of the pack's `remove_fragment` actions, and must be
  empty bytes when there are none.
- **Directory agreement**: On L2 fragment base packs, `leaf_count` must equal
  the number of `l2_leaves` entries referencing that pack. On delta and index
  packs, `leaf_count` must equal `entries.len()` in the decoded leaf directory
  (`FragmentDeltaLeafEntry` or `IndexLeafEntry` records), directory bounds must
  match the pack reference's bounds, and for fragment delta packs the sum of
  leaf `visible_rows_delta` values must equal
  `FragmentDeltaPackRef.visible_rows_delta`.
- **Key ordering**: Keys must increase strictly within every leaf and across
  consecutive leaves. Readers must reject overlapping or out-of-bounds ranges,
  arithmetic overflow, unknown `pack_version` values, and any disagreement
  between pack reference, trailer, directory, and leaves.

### Range reads

`footer_size_bytes` on `FragmentBasePackRef`, `FragmentDeltaPackRef`, and
`IndexPackRef` lets cold readers fetch the entire footer suffix
`[file_size_bytes - footer_size_bytes, file_size_bytes)` in 1 RTT without a
separate 48-byte trailer read:

- **Cold L2 fragment base lookup**: Fetch the target leaf `[offset, offset +
  length)` and the pack footer in one parallel stage (yielding the
  `LayoutDictionary`). Once the dictionary is cached by pack path, subsequent
  lookups in that pack issue a single range read for the leaf.
- **Cold delta or index pack lookup**: Fetch the pack footer in 1 RTT (yielding
  the trailer, leaf directory, optional `LayoutDictionary`, and optional
  Roaring filter), then fetch only the matching leaf range if the key is
  covered.

### Leaf schemas

Each leaf is a complete Arrow IPC stream using **Arrow IPC Metadata Version
V5**, containing one schema message, zero dictionary batches, exactly one
nonempty record batch (`num_rows >= 1`), and a trailing end-of-stream marker.
Schema-level and field-level custom metadata must be empty. The record batch
must use Arrow IPC Zstandard buffer compression
(`BodyCompressionMethod.BUFFER` with `CompressionType.ZSTD`); readers must
reject uncompressed batches, LZ4, or any unknown codec, as well as trailing
bytes, multiple batches, dictionary batches, or any schema mismatch (field
names, order, types, or nullability).

```python
import pyarrow as pa

file_descriptor = pa.struct([
    pa.field("path", pa.utf8(), nullable=False),
    pa.field("layout_shape_id", pa.uint32(), nullable=False),
    pa.field("file_size_bytes", pa.uint64(), nullable=True),
    pa.field("file_metadata_size_bytes", pa.uint64(), nullable=True),
    pa.field("base_id", pa.uint32(), nullable=True),
    pa.field("file_meta", pa.binary(), nullable=True),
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
    pa.field("upsert_files", pa.list_(pa.field("item", file_descriptor, nullable=False)), nullable=True),
    pa.field("upsert_overlays", pa.list_(pa.field("item", overlay_descriptor, nullable=False)), nullable=True),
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

Most fragments share identical `DataFile.fields`, `DataFile.column_indices`,
and `(file_major_version, file_minor_version)` tuples. `file_descriptor`
stores a zero-based `layout_shape_id` indexing into the containing pack's
`LayoutDictionary.shapes` (`LayoutShape` entries) so those arrays are stored
once per pack. Writers must remap `layout_shape_id` when repacking fragments
into a new pack.

Field rules for `file_descriptor`, `overlay_descriptor`, and `fragment_base`:

- `file_descriptor.path` must be non-empty. `file_size_bytes` and
  `file_metadata_size_bytes` use `null` for unknown (mapping to `0` on
  `DataFile`); when non-null, both must be positive (`> 0`), and readers must
  reject `0`. `base_id` of `null` inherits the pack's resolved dataset root.
- `file_descriptor.file_meta` is `null` when no extra `DataFile` fields beyond
  the lifted struct and `LayoutShape` fields are present. When non-null, it
  must be non-empty bytes holding a raw serialized `DataFile` protobuf with all
  lifted fields cleared (`path` empty, `fields` empty, `column_indices` empty,
  `file_major_version == 0`, `file_minor_version == 0`, `file_size_bytes == 0`,
  `base_id` absent, `file_metadata_size_bytes == 0`). Readers must reject empty
  bytes or any populated lifted field in `file_meta`, then combine the lifted
  fields with any additional `DataFile` fields from `file_meta`. This lets
  future `DataFile` fields round-trip without bumping `pack_version`.
- `overlay_descriptor.overlay_meta` holds a raw serialized `DataOverlayFile`
  protobuf with `data_file` omitted. Readers must reject a populated
  `data_file` inside `overlay_meta`, then restore `data_file` from the sibling
  `data_file` struct.
- `fragment_meta` holds a raw serialized `DataFragment` protobuf with `id == 0`
  and `files` and `overlays` empty. Readers must reject a nonzero `id` or
  nonempty `files` or `overlays`, then restore those fields from the row. All
  other `DataFragment` fields (including `deletion_file`, row lineage,
  `physical_rows`, `clustering_id`, `metadata`, and future fields) retain their
  protobuf representation.
- `visible_rows` must equal `physical_rows - deletion_file.num_deleted_rows`
  (`0` deleted if absent), and the leaf sum must equal
  `FragmentLeafPointer.leaf_visible_rows`.
- Empty `files` or `overlays` are represented as empty lists `[]`. Readers and
  writers must preserve list order, duplicate `DataFile.path` entries, negative
  system field IDs, and [overlay precedence](data_overlay_file.md).

Field rules for `fragment_delta`:

- `action_pb` holds a raw serialized `FragmentDeltaAction` whose `fragment_id`
  matches the Arrow `fragment_id` column.
- When `dictionary_length == 0`, both `upsert_files` and `upsert_overlays` must
  be `null` on every row, and any `upsert_fragment` carries its `files` and
  `overlays` inline inside `DataFragment` in `action_pb`.
- When `dictionary_length > 0`, every `upsert_fragment` row must have non-null
  `upsert_files` and `upsert_overlays` (`[]` if empty) referencing the pack's
  `LayoutDictionary`, with `upsert_fragment.files` and
  `upsert_fragment.overlays` empty in `action_pb`. Readers must reject null
  `upsert_files`/`upsert_overlays` or populated `files`/`overlays` in
  `action_pb` on an `upsert_fragment` row, and restore them from the Arrow
  columns using the `file_descriptor` and `overlay_descriptor` rules above.
- On `replace_deletion_file` and `remove_fragment` rows, both `upsert_files`
  and `upsert_overlays` must always be `null`.

In `index_base`, `index_metadata_pb` holds a raw serialized `IndexMetadata`
protobuf whose `name` and 16-byte `uuid` match `index_key`. In `index_delta`,
`action_pb` holds a raw serialized `IndexDeltaAction` whose `index_key` matches
the Arrow `index_key` column. All protobuf binary columns contain raw
wire-format messages without length prefixes or extra compression.

## Committing a version

Every [transaction](transaction.md) validates against the resolved snapshot and
uses the same conflict-detection and rebase rules on flat and Manifest LSM
tables:

1. Validate the transaction against the current parent snapshot.
2. Write any new immutable `_meta/` objects first and reuse unchanged
   references from the parent. A single commit may append to both
   `fragment_l0_tail` and `index_l0_tail`.
3. Publish one version manifest through the table's atomic commit protocol.
   Readers pin both domain roots and both L0 tails to that single manifest.

When two non-conflicting writers race, the loser reads the winning manifest and
intervening transactions, checks compatibility, recomputes version-dependent
fields (IDs, versions, counts, feature flags), appends its L0 entries onto the
winner's L0 tails while reusing the winner's superblock, and retries without
rewriting `_meta/` objects (unless its own delta spills to a new `.sst` pack).
After an ambiguous publication outcome, retain newly written `_meta/` objects
until commit ownership is resolved through the transaction record.

### Metadata compaction

`CompactMetadata` (`Transaction.compact_metadata`, field 117) is a top-level
layout-only `Transaction` operation (not a Transaction V2 `CompositeOperation`
step) that reorganizes one domain (`LSM_DOMAIN_FRAGMENT` or `LSM_DOMAIN_INDEX`)
without changing the logical snapshot or the sibling domain. Only Manifest LSM
snapshots may commit `CompactMetadata`. A reader that does not recognize
`CompactMetadata` must treat it as a conflict barrier.

- `from_seq` must equal the target domain's current `materialized_seq`.
- `to_seq` must satisfy
  `from_seq <= to_seq <= read_version < committed_version`, where
  `read_version` is `Transaction.read_version` (the base snapshot the
  compaction read from) and `committed_version` is the new `Manifest.version`.
  Bounding `to_seq <= read_version` guarantees that rebasing over a concurrent
  commit at `committed_version - 1` cannot advance `materialized_seq` past that
  concurrent commit's L0 entry and drop it.
- A flush consumes all L0 entries in `(from_seq, to_seq]`, sets
  `materialized_seq = to_seq`, and preserves all newer L0 entries
  (`seq > to_seq`). When `from_seq == to_seq`, no L0 entries are consumed and
  compaction only merges adjacent L1 runs or folds an oldest prefix of L1 runs
  into L2.

Bidirectional conflict matrix for `CompactMetadata`:

| Incoming operation | Committed operation | Result |
|---|---|---|
| Normal operation (`Append`, `Delete`, `Update`, `CreateIndex`, `Rewrite`, `Merge`, `Project`, `DataOverlay`, `DataReplacement`, `UpdateConfig`, `UpdateBases`, `ReserveFragments`, `UpdateMemWalState`, `CompositeOperation` without `ResetTable`) | `CompactMetadata` | **No conflict (rebase)**: treat `CompactMetadata` as a logical no-op and rebase onto the compacted superblock. |
| `Overwrite`, `Restore`, or `CompositeOperation` containing `ResetTable` | `CompactMetadata` | **No conflict (rebase)**: `CompactMetadata` does not alter logical state. |
| `CompactMetadata` | Normal operation (above, excluding `ResetTable`) | **Compatible (rebase)**: preserve all non-compacted manifest state from the committed parent (`fields`, `schema_metadata`, `base_paths`, `config`, `table_metadata`, `clustering`, `data_format`, `total_fragments`, `total_rows`, `visible_rows`, watermarks, and feature flags), the sibling domain (root and L0 tail), and any newer L0 entries (`seq > to_seq`) on the compacted domain. Re-check any dynamic fragment flag clearing against the post-rebase snapshot. |
| `CompactMetadata` (domain A) | `CompactMetadata` (domain B != A) | **Compatible (rebase)**: preserve sibling domain B's compacted root and L0 tail. |
| `CompactMetadata` (domain A) | `CompactMetadata` (domain A) | **Conflict**: abort or replan from the latest manifest. |
| `CompactMetadata` | `Overwrite`, `Restore`, or `CompositeOperation` containing `ResetTable` | **Conflict**: abort or replan from the latest manifest. |

### Upgrade, restore, and cleanup

Upgrading a flat table to Manifest LSM must preserve fragment order, row IDs,
row lineage, schema, index metadata, and `base_paths`, and must resolve any
legacy unknown `physical_rows` or `num_deleted_rows` counts so every fragment
has known counts. Writers must reject an upgrade input with duplicate or
out-of-order fragment IDs because flat manifests define logical row order by
`Manifest.fragments` order whereas Manifest LSM orders by ascending
`fragment_id`.

Manifest LSM is one-way: once a table lineage uses Manifest LSM, subsequent
commits (including `Overwrite`, `Restore`, and Transaction V2 `ResetTable`)
stay in Manifest LSM.

`Overwrite`, `Restore`, and `ResetTable` must preserve all allocation
watermarks and sticky table metadata across the lineage: `max_fragment_id`,
`next_row_id`, `max_allocated_field_id`, `max_clustering_id`, `table_uuid`
(including [table UUID](index.md#table-uuid) restore rejection rules), and all
sticky or one-way feature flags (`FLAG_MIXED_DATA_FILE_VERSIONS`,
`FLAG_FRAGMENT_REUSE_INDEX`, `FLAG_MANIFEST_LSM`, `FLAG_MANAGED_BLOBS`,
`FLAG_NON_REUSABLE_FIELD_IDS`, `FLAG_ZONE_WRITE_SEEDS`,
`FLAG_DELETION_FILE_PATHS` writer bit, `FLAG_DECIMAL32_AND_DECIMAL64`,
`FLAG_INDEX_MINOR_VERSIONS`, and `FLAG_TABLE_UUID`).

- Restoring to an earlier Manifest LSM version `V_old` on the same monotonic
  timeline (`V_old < V_new`) may reuse `V_old`'s superblock and L0 tails
  directly, keeping their original `materialized_seq` and `seq <= V_old < V_new`.
- Restoring from a Manifest LSM snapshot that does not satisfy `V_old < V_new`
  (such as restoring a detached snapshot, whose high bit makes `V_old > V_new`,
  into main) must materialize the restored state into a fresh base at
  `materialized_seq = V_new` with empty `l1_runs` and empty L0 tails.
- Restoring to a pre-upgrade flat snapshot, or running `Overwrite` or
  `ResetTable`, likewise writes a fresh base at `materialized_seq = V_new` with
  empty `l1_runs` and empty L0 tails.

Garbage collection must trace every retained version, branch, tag, detached
version, and shared clone base. For each retained snapshot, mark all reachable
`_meta/` objects (external superblocks, L2 packs, L1 partitions, and spilled L0
packs) plus the full standard table-object reachability set derived from the
resolved fragment and index states (data files, overlays, deletion files,
row-lineage files, index files, Managed Blobs under `_blobs/`, Fragment Reuse
Index files under `_fri/`, and transaction files), keyed by
`(effective_base, relative_path)`.

Unreferenced `_meta/` objects under the current dataset root follow the same
age and in-progress grace window as `data/` files before deletion. Cleanup must
never delete objects whose `effective_base` is an external `BasePath`. Any
traversal error must abort cleanup for that root, and rolling back a failed
commit must never delete an object inherited from an earlier version.

## Non-goals and tradeoffs

- **Superblock scaling**: Because `l2_leaves` scales linearly with the number
  of L2 fragment leaves (roughly 32 bytes per leaf, or ~8 KB for 65,536
  fragments at 256 fragments per leaf), an external superblock is larger than a
  fixed-fanout tree root and L2 compaction rewrites it, in exchange for zero
  interior-node hops on cold lookups.
- **Row ID bounds get wider with updates**: Appends give each leaf its own range
  of row IDs. Updated rows keep their IDs when they move, so leaves holding them
  cover wider, overlapping ranges and lookups skip less. A separate row ID index
  is left out of Manifest LSM v1.
- **Minimal delta action set**: `FragmentDeltaAction` provides only
  `upsert_fragment`, `replace_deletion_file`, and `remove_fragment` (omitting
  fine-grained `add_data_file` / `replace_data_file` variants). This keeps
  delta replay and compaction folding compact at the cost of writing a full
  `DataFragment` on column-append or file-replacement commits.
- **Deferred orthogonal extensions**: Externalizing wide table schemas and
  indexing committed transaction receipts apply equally to flat and LSM tables
  and are left out of Manifest LSM v1.
- **Writer policies**: Inline thresholds, target leaf sizes, pack sizes, and
  compaction schedules are outside the on-disk format contract.

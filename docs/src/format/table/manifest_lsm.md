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

## Layout overview

Manifest LSM keeps the table schema (`Manifest.fields`, `schema_metadata`) and
exact table counts (`total_fragments`, `total_rows`, `visible_rows`) directly
on the version manifest, so opening a table or running `count_rows` requires
zero `_meta/` reads.

Fragment metadata and index metadata live in two independent LSM domains under
a single superblock and version manifest:

- **Fragment domain** (keyed by ascending `uint64` fragment ID): stores
  `DataFragment` records, `l2_leaves` for O(log N) leaf/offset lookup, and
  `live_fragment_ids` for O(1) index-coverage checks.
- **Index domain** (keyed by `utf8(name) || 0x00 || uuid(16)`): stores
  `IndexMetadata` segments.

Transactions touching both domains commit atomically, while background
compaction can flush or merge either domain independently.

```text
{dataset_root}/
    _meta/
        sb/<id>.sb      Raw serialized LsmSuperblock protobuf
        sst/<id>.sst    Packed sorted table (Arrow IPC leaves + footer + trailer)

_versions/<encoded-version>.manifest
  ├── schema + table metadata + Manifest.manifest_lsm (field 22)
  │     ├── total_fragments, total_rows, visible_rows
  │     ├── fragment_l0_tail  (inline deltas or _meta/sst/<id>.sst refs)
  │     ├── index_l0_tail     (inline deltas or _meta/sst/<id>.sst refs)
  │     └── superblock ──▶ inline OR _meta/sb/<id>.sb
  │           ├── fragment_root
  │           │     ├── live_fragment_ids (RoaringBitmap at materialized_seq)
  │           │     ├── l2_packs[] + l2_leaves[] ──▶ _meta/sst/<id>.sst (base)
  │           │     └── l1_runs[]                  ──▶ _meta/sst/<id>.sst (delta)
  │           └── index_root
  │                 ├── inline_index_metadata[] OR l2_packs[]
  │                 └── l1_runs[]

Cold point lookup (fragment_id = F or row offset = O):
  .manifest ─▶ .sb ─▶ binary-search l2_leaves (by ID or prefix-sum of leaf_visible_rows)
                         └─▶ 1 range read for leaf + 1 for footer ─▶ replay L1 ─▶ replay L0
```

Each domain organizes its records into three layers:

- **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Fresh commits stored inline in
  the version manifest, or spilled to a single `.sst` delta pack for large
  commits, without rewriting the superblock or older packs.
- **L1 (`l1_runs`)**: Flushed L0 intervals stored as sorted, key-partitioned
  delta packs. Fragment delta packs may carry a Roaring bitmap filter so point
  lookups skip untouched partitions (required on spilled L0 packs).
- **L2 (`l2_packs`, plus `l2_leaves` for fragments)**: Settled base state in
  immutable `.sst` packs (or inline on small tables). In the fragment domain,
  `l2_leaves` promotes the flat sorted leaf directory into the superblock so
  lookups locate the target pack and byte range with one binary search and zero
  interior-node hops. Fragment packs can carry a `LayoutDictionary` to
  deduplicate repeated column-mapping arrays across files.

Protobuf definitions live in `protos/manifest_lsm.proto`,
`protos/index_metadata.proto`, `protos/table.proto` (`Manifest.manifest_lsm =
22`), and `protos/transaction/transaction.proto`
(`Transaction.compact_metadata = 117`).

## Conformance and error semantics

- **Unsupported vs. corrupt**: Unknown required feature flags or an unknown
  `format_version` (`!= 1`) must be rejected as **unsupported**. Any other
  violation of a structural, ordering, arithmetic, or wire rule on this page
  must be rejected as **corrupt**.
- **Feature-flag check first**: Readers must inspect feature words before
  reading `Manifest.fragments`, even for row counts, partial reads, or
  historical versions, and must never interpret an empty outer
  `Manifest.fragments` list as an empty table when `FLAG_MANIFEST_LSM` is set.
- **Manifest pairing**: `Manifest.manifest_lsm` requires `FLAG_MANIFEST_LSM`
  (`2^12`) in both `reader_feature_flags` and `writer_feature_flags`, with
  `Manifest.fragments` empty and `Manifest.index_section` absent.
- **Strict envelopes, forward-compatible payloads**: Manifest LSM wrapper
  messages in `protos/manifest_lsm.proto` must have a recognized `oneof` arm and
  no unrecognized unknown fields. Embedded `DataFragment`, `DeletionFile`,
  `DataOverlayFile`, and `IndexMetadata` payloads remain exempt from
  unknown-field rejection and follow standard `Manifest` feature-flag rules
  (preserving writer-only flags such as `FLAG_OBJECT_METADATA` and
  `FLAG_INDEX_MINOR_VERSIONS`).

## Snapshot reconstruction and contracts

### Layer ordering

To reconstruct a domain's logical state, start from its L2 base (inline or
external), apply `l1_runs` from oldest to newest, then apply its L0 tail
(`fragment_l0_tail` or `index_l0_tail`) from oldest to newest. Unmentioned keys
keep their prior state.

1. **`materialized_seq`**: For each domain, `materialized_seq <= Manifest.version`
   (`0` on an empty initial table; `Manifest.version` after `Overwrite`,
   `ResetTable`, or flat-to-LSM upgrade).
2. **L2 base**: Either inline (`inline_fragments` / `inline_index_metadata`) or
   external (`l2_packs` + `l2_leaves` for fragments; `l2_packs` for indices),
   never both; an absent domain root is equivalent to an empty root at
   `materialized_seq = 0`. An external `.sb` may keep a small index catalog
   inline in `index_root.inline_index_metadata`. Keys are strictly increasing
   with disjoint pack ranges (`packs[i - 1].max < packs[i].min`).
3. **L1 (`l1_runs`)**: Nonempty disjoint sequence intervals `[min_seq, max_seq]`
   with `1 <= min_seq <= max_seq <= materialized_seq` and disjoint sorted
   partitions (at most one action per key). Replaying an L1 run must match
   replaying the flushed L0 entries in ascending `seq` order.
4. **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Strictly increasing `seq` with
   `materialized_seq < seq <= Manifest.version` (gaps are normal when commits
   only touch the other domain). Each entry holds a nonempty action set with no
   duplicate keys.

Point lookups read only packs/leaves whose inclusive key bounds cover the target
(skipping fragment delta packs whose Roaring filter excludes the ID) and replay
L2 -> L1 -> L0. Full scans merge sorted keys across L2, L1, and sorted L0
actions. Because `replace_deletion_file` omits data files, resolving a fragment
touched by it still reads the base `DataFragment` from an earlier layer.

### Row counts and visible-row offsets

Every live fragment must have known `physical_rows` (`0` means zero rows) and,
when `deletion_file` is present, known `num_deleted_rows` (`<= physical_rows`).
Visible rows equal `physical_rows - num_deleted_rows` (`0` deleted if absent),
and `ManifestLsmMetadata` maintains exact `total_fragments`, `total_rows`, and
`visible_rows` (`<= total_rows`) by subtracting each touched fragment's old
contribution and adding its new contribution (with overflow/underflow rejected).

On superblock load, readers compute exclusive visible-row prefix sums from
`l2_leaves`:

```text
prefix[0] = 0
prefix[i] = prefix[i - 1] + l2_leaves[i - 1].leaf_visible_rows
```

When no L1/L0 deltas apply, resolving logical row offset `offset` checks
`offset < visible_rows` and binary-searches for the unique leaf `i` where
`prefix[i] <= offset < prefix[i] + l2_leaves[i].leaf_visible_rows` (skipping
all-deleted `0`-row leaves), then reads that single leaf and skips deleted row
positions within the matching fragment. When L1/L0 deltas are present, readers
adjust region prefixes using `visible_rows_delta` on `FragmentDeltaPackRef`,
`FragmentDeltaLeafEntry`, and `FragmentDeltaAction`.

### Live fragment IDs

`FragmentDomainRoot.live_fragment_ids` stores an uncompressed 32-bit portable
Roaring bitmap of every fragment live at `materialized_seq` so index coverage
checks, membership tests, and fragment listings avoid reading fragment leaves.
It must be set whenever `l2_packs` or `l1_runs` is nonempty, and empty otherwise
(where the live set is `inline_fragments`).

To compute the live set of a snapshot, start at `materialized_seq` and apply
`fragment_l0_tail` oldest to newest:

- **Inline entries**: insert `upsert_fragment` IDs, remove `remove_fragment` IDs,
  and ignore `replace_deletion_file`.
- **Spilled entries**: read the pack footer and compute
  `live = (live | filter) - removed_fragment_ids`.

The resulting cardinality must equal `ManifestLsmMetadata.total_fragments`.
L0-only commits leave `live_fragment_ids` unchanged; flushing L0 into L1 updates
it using the consumed L0 entries without reading L2; merging L1 into L2 leaves
it unchanged.

### Feature flags

- **Index dynamic flags** (`FLAG_LOCAL_FRAGMENT_ALIASES`,
  `FLAG_INDEX_FEATURE_FLAGS`): retain exact [versioning](versioning.md) and
  [Index Format](../index/index.md) rules — set both reader and writer bits while
  any retained index segment uses the feature, clear both when none do, and
  recompute on clone, overwrite, and restore.
- **Fragment dynamic flags** (`FLAG_DELETION_FILES`,
  `FLAG_UNSTABLE_DATA_OVERLAY_FILES`, `FLAG_SPILLED_ROW_LINEAGE`,
  `FLAG_INLINE_DELETIONS`, `FLAG_DELETION_FILE_PATHS` reader bit, and
  fragment-driven `FLAG_OBJECT_METADATA`): set on commit when introduced, without
  scanning all fragments on incremental removals. A writer may clear a dynamic
  fragment flag only after confirming no live records require it across the
  compacted state and all retained `seq > to_seq` L0 entries (or when
  `fragment_l0_tail` is empty post-rebase). Paired bits clear together;
  `FLAG_DELETION_FILE_PATHS` keeps its sticky writer bit.

Lance writers before 12.0.0 did not check writer flags on every commit path
(including restore and compaction); upgrade all writers and maintenance jobs
before enabling Manifest LSM.

### Object references and shallow clones

External metadata objects are immutable, uniquely named (`_meta/sb/<id>.sb` or
`_meta/sst/<id>.sst`), and never overwritten. Each `RelativeObjectRef` carries a
normalized `relative_path` (no leading/trailing `/`, empty/`.`/`..` segments,
backslashes, or NULs), positive `file_size_bytes`, and optional `base_id`.

`BasePath.id` values in `Manifest.base_paths` must be unique (`0` is valid and
distinct from absent) and always resolved by ID, never array position:

- When `base_id` is set on a `RelativeObjectRef`, it must name a `BasePath` with
  `is_dataset_root = true`. When absent, it inherits the resolved dataset root
  of its containing object (starting at the current table root for the manifest).
- Fragment and index file references inside `.sst` packs or inline metadata
  follow the same inheritance rule when `base_id` is absent; explicit `base_id`
  on `DataFile` or overlay `DataFile` follows
  [Storage Layout](layout.md#base-path-system) and continues to allow
  `is_dataset_root = false`.

New `_meta/` objects belong to the current dataset. A shallow clone may share
the source's immutable superblock or `.sst` packs by preserving the source
dataset-root `BasePath.id` in `Manifest.base_paths` (allocating fresh IDs for
new bases, or copying/remapping if IDs collide). When copying a `_meta/` object
to another dataset, any nested reference with an absent `base_id` that
inherited the source root must be rewritten with an explicit `base_id` naming
that source root.

Two `FragmentReuseIndexDetails` paths require explicit clone handling:

- **`StablePartition`**: An unset `base_id` resolves relative to the table root
  rather than the containing `.sst` pack. A shallow clone must rewrite affected
  FRI `IndexMetadata` entries so every unset `StablePartition.base_id` names
  the source dataset's `BasePath.id`.
- **`ExternalFile`**: Has no `base_id` and resolves against its containing
  `IndexMetadata`'s resolved dataset. If cloning or copying would change that
  inherited root, copy the `ExternalFile` into the target dataset and rewrite its
  path (or fail).

## Committing, compaction, and lifecycle

Every [transaction](transaction.md) validates against the resolved snapshot and
uses the same conflict-detection and rebase rules on flat and Manifest LSM
tables:

1. Validate against the current parent snapshot.
2. Write new immutable `_meta/` objects first, reusing unchanged parent refs.
3. Publish one version manifest atomically; after an ambiguous outcome, retain
   new `_meta/` objects until ownership is resolved via the transaction record.

On a CAS race, a non-conflicting loser refreshes, checks compatibility,
recomputes version-dependent fields, and appends its L0 entries onto the
winner's L0 tails while reusing the winner's superblock.

### Metadata compaction

`CompactMetadata` (`Transaction.compact_metadata`, field 117) is a top-level
layout-only `Transaction` operation (not a Transaction V2 `CompositeOperation`
step) that reorganizes one domain (`LSM_DOMAIN_FRAGMENT` or `LSM_DOMAIN_INDEX`)
without altering logical state or the sibling domain. Readers that do not
recognize `CompactMetadata` must treat it as a conflict barrier.

- `from_seq` must equal the target domain's current `materialized_seq`.
- `from_seq <= to_seq <= read_version < committed_version`, ensuring a rebase
  over a concurrent commit at `committed_version - 1` never advances
  `materialized_seq` past that commit's L0 entry.
- Flushing consumes L0 entries in `(from_seq, to_seq]`, advances
  `materialized_seq = to_seq`, and keeps `seq > to_seq`. When `from_seq ==
  to_seq`, compaction only merges L1 runs or folds L1 into L2.

Conflict rules for `CompactMetadata`:

- **Compatible (rebase both ways)**: Any normal data/index/config/MemWAL/V2
  operation (excluding `ResetTable`), or a `CompactMetadata` on the *other*
  domain. Normal operations treat `CompactMetadata` as a logical no-op;
  `CompactMetadata` preserves the concurrent winner's non-compacted manifest
  fields, sibling domain, newer `seq > to_seq` L0 entries, and re-checks any
  dynamic fragment flag clearing.
- **Conflict (abort or replan)**: Concurrent `CompactMetadata` on the *same*
  domain, `Overwrite`, `Restore`, or `CompositeOperation` containing
  `ResetTable` (though `Overwrite`/`Restore`/`ResetTable` themselves rebase over
  an already-committed `CompactMetadata`).

### Upgrade, restore, and cleanup

- **Flat-to-LSM upgrade**: Must preserve fragment order, row IDs, lineage,
  schema, indices, and `base_paths`, and resolve any legacy unknown
  `physical_rows` or `num_deleted_rows` counts. Reject inputs with duplicate or
  out-of-order fragment IDs (since LSM orders by ascending `fragment_id`).
- **One-way lineage & sticky metadata**: Once a table uses Manifest LSM, all
  subsequent commits (`Overwrite`, `Restore`, `ResetTable`) stay in Manifest LSM
  and preserve `max_fragment_id`, `next_row_id`, `max_allocated_field_id`,
  `max_clustering_id`, `table_uuid` (including
  [table UUID](index.md#table-uuid) restore rejection rules), and all sticky
  feature flags (`FLAG_MIXED_DATA_FILE_VERSIONS`, `FLAG_FRAGMENT_REUSE_INDEX`,
  `FLAG_MANIFEST_LSM`, `FLAG_MANAGED_BLOBS`, `FLAG_NON_REUSABLE_FIELD_IDS`,
  `FLAG_ZONE_WRITE_SEEDS`, `FLAG_DELETION_FILE_PATHS` writer bit,
  `FLAG_DECIMAL32_AND_DECIMAL64`, `FLAG_INDEX_MINOR_VERSIONS`, `FLAG_TABLE_UUID`).
- **Restore**: Restoring an earlier LSM version `V_old < V_new` on the same
  monotonic timeline may reuse `V_old`'s superblock and L0 tails directly.
  Restoring across a non-monotonic timeline (such as a detached snapshot where
  `V_old > V_new`), restoring a pre-upgrade flat snapshot, `Overwrite`, or
  `ResetTable` materializes a fresh base at `materialized_seq = V_new` with
  empty L1 and L0.
- **Garbage collection**: Trace every retained version, branch, tag, detached
  version, and shared clone base to mark all reachable `_meta/` objects and
  standard table objects (`(effective_base, relative_path)`). Unreferenced
  `_meta/` objects under the current root follow the standard `data/` grace
  window; never delete objects with an external `effective_base`, abort cleanup
  on any traversal error, and never delete inherited objects when rolling back a
  failed commit.

---

## Wire and validation reference

### Key encoding and delta actions

- **Fragment keys**: `uint64` IDs, `<= u32::MAX` (`2^32 - 1`), at most
  `Manifest.max_fragment_id` (fragment domain must be empty if
  `max_fragment_id` is absent; `max_fragment_id` never decreases;
  `ReserveFragments` advances it without an L0 entry).
- **Index keys**: `utf8(index_name) || 0x00 || uuid_bytes(16)` compared
  lexicographically. To decode, require `len > 17`, `key[len - 17] == 0x00`,
  `key[0..len - 17]` valid UTF-8 with no `0x00` bytes, and `key[len - 16..len]`
  non-nil. Live `IndexMetadata.uuid` values must be globally unique across all
  index names.

| Action | Precondition | Effect |
|---|---|---|
| `FragmentDeltaAction.upsert_fragment` | `upsert_fragment.id == fragment_id`, known counts | Install or replace full `DataFragment`. |
| `FragmentDeltaAction.replace_deletion_file` | Live fragment exists at `fragment_id` | Replace or clear `deletion_file`, preserving other fields. |
| `FragmentDeltaAction.remove_fragment` | Live fragment exists at `fragment_id` | Remove live fragment. |
| `IndexDeltaAction.upsert_index_metadata` | Matches `index_key`, unique live UUID | Install or replace `IndexMetadata`. |
| `IndexDeltaAction.remove_index` | Live segment exists at `index_key` | Remove index segment. |

`FragmentDeltaAction.visible_rows_delta` records exact `after_visible_rows -
before_visible_rows` (treating absent as `0`) and must match recomputation
whenever prior state is available. When compaction folds deltas across an
interval: sum `visible_rows_delta` with overflow checking; keep the net action
(`upsert` + `replace_deletion_file` -> `upsert` with new deletion file;
`replace_deletion_file` + `replace_deletion_file` -> newer; `*` + `upsert` ->
`upsert`); omit keys inserted and removed within the same interval when absent
before the interval (and advance `materialized_seq = to_seq` without an empty
L1 run if everything cancels); drop removal tombstones once folded into L2.

### Packed sorted tables (`.sst`)

Each `_meta/sst/<id>.sst` pack is laid out contiguously from byte `0` to
`file_size_bytes` with zero gaps or padding:

1. One or more Arrow IPC leaf streams (`leaf_count >= 1`) starting at offset `0`
   (`leaf[0].offset == 0`, `leaf[i].length > 0`, contiguous up to
   `footer_offset = file_size_bytes - footer_size_bytes`).
2. Footer suffix `[footer_offset, file_size_bytes)` of exact length
   `footer_size_bytes` (`48 <= footer_size_bytes < file_size_bytes`):
   - Optional `LayoutDictionary` (single RFC 8878 Zstd frame, no trailing bytes)
     at `footer_offset`.
   - Optional leaf directory (`FragmentDeltaLeafDirectory` or
     `IndexLeafDirectory`, single RFC 8878 Zstd frame, no trailing bytes) at
     `footer_offset + dictionary_length`.
   - Optional Roaring filter (uncompressed 32-bit portable Roaring bitmap) at
     `footer_offset + dictionary_length + directory_length`.
   - Fixed 48-byte little-endian trailer at `file_size_bytes - 48`:
     `u64 dict_off | u32 dict_len | u64 dir_off | u32 dir_len | u64 filter_off | u32 filter_len | u32 leaf_count | u32 pack_version (1) | [u8;4] "LSST"`.

Absent optional sections must have offset `0` and length `0`, and
`dictionary_length + directory_length + filter_length + 48 == footer_size_bytes`.

| Pack role | Ref message | Leaf schema | `LayoutDictionary` | Leaf directory | Roaring filter |
|---|---|---|---|---|---|
| Fragment L2 base | `FragmentBasePackRef` | `fragment_base` | Optional (required if any file/overlay) | Forbidden (`0`; `l2_leaves` is authoritative) | Forbidden (`0`) |
| Fragment delta (L0/L1) | `FragmentDeltaPackRef` | `fragment_delta` | Optional (required if any `upsert_files`/`upsert_overlays`) | Required (`FragmentDeltaLeafDirectory`) | Required on spilled L0, optional on L1 |
| Index L2 base | `IndexPackRef` | `index_base` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |
| Index delta (L0/L1) | `IndexPackRef` | `index_delta` | Forbidden (`0`) | Required (`IndexLeafDirectory`) | Forbidden (`0`) |

Additional pack checks:
- **Roaring filter & removed IDs**: When present, the filter must record the
  exact set of `fragment_id`s in the pack's leaves (no false
  positives/negatives). `FragmentDeltaLeafDirectory.removed_fragment_ids` must
  record exact `remove_fragment` IDs (empty bytes when none).
- **Directory agreement**: On L2 fragment base packs, `leaf_count` must equal
  the `l2_leaves` count for that pack, with matching `min_fragment_id`,
  `max_fragment_id`, `visible_rows`, and `num_entries`. On delta/index packs,
  `leaf_count == entries.len()`, directory bounds must match the pack ref, and
  delta `visible_rows_delta` sums must match `FragmentDeltaPackRef`.
- **Range reads**: `footer_size_bytes` lets cold readers fetch the entire
  footer suffix in 1 RTT (in parallel with the target leaf for L2 base packs,
  or before selecting the matching leaf for delta/index packs).

### Arrow IPC leaf schemas

Each leaf is a complete **Arrow IPC Metadata Version V5** stream with empty
schema/field custom metadata, one schema message, zero dictionary batches,
exactly one nonempty record batch (`num_rows >= 1`) compressed with
`BodyCompressionMethod.BUFFER` + `CompressionType.ZSTD`, and an end-of-stream
marker.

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

`file_descriptor.layout_shape_id` indexes into `LayoutDictionary.shapes` to
deduplicate `DataFile.fields`, `column_indices`, and `(file_major_version,
file_minor_version)` (remapped when repacking). Protobuf columns hold raw
wire-format messages with no length prefix or extra compression:

- **`file_descriptor`**: non-empty `path`; `file_size_bytes` /
  `file_metadata_size_bytes` are `null` for unknown or `> 0`; `file_meta` is
  `null` or non-empty `DataFile` protobuf with all lifted fields cleared.
- **`overlay_descriptor`**: `overlay_meta` is `DataOverlayFile` protobuf with
  `data_file` omitted.
- **`fragment_base`**: `fragment_meta` is `DataFragment` protobuf with `id == 0`
  and `files` / `overlays` empty; list order, duplicate `DataFile.path`s,
  negative system field IDs, and [overlay precedence](data_overlay_file.md) are
  preserved.
- **`fragment_delta`**: `action_pb` is `FragmentDeltaAction` matching
  `fragment_id`. When `dictionary_length == 0`, `upsert_files`/`upsert_overlays`
  are `null` and `upsert_fragment` keeps `files`/`overlays` inline in
  `action_pb`; when `dictionary_length > 0`, `upsert_fragment` sets non-null
  `upsert_files`/`upsert_overlays` (`[]` if empty) and leaves `files`/`overlays`
  empty in `action_pb`. `replace_deletion_file` and `remove_fragment` always
  set both to `null`.
- **`index_base` / `index_delta`**: `index_metadata_pb` / `action_pb` match
  `index_key`.

## Non-goals and tradeoffs

- **Superblock scaling**: `l2_leaves` scales linearly with L2 fragment leaves
  (~32 B/leaf, ~8 KB for 65,536 fragments at 256/leaf) so cold lookups avoid
  interior-node hops, at the cost of rewriting the superblock on L2 compaction.
- **Stable row ID lookups**: Leaves are sorted by fragment ID, so resolving a
  stable row ID reads the fragment list as in flat manifests.
- **Minimal delta actions**: `FragmentDeltaAction` omits `add_data_file` /
  `replace_data_file` variants, writing a full `DataFragment` on column-append
  or file-replacement commits to keep compaction folding simple.
- **Deferred extensions & writer policies**: Wide-schema externalization,
  transaction receipt indexing, inline thresholds, pack sizes, and compaction
  schedules are outside Manifest LSM v1.

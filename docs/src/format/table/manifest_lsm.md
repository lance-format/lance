# Manifest LSM

!!! warning "Experimental"

    This layout is unstable. Readers and writers may change it without
    keeping compatibility with earlier unstable revisions.

!!! note "Manifest LSM requires feature flag 4096, `FLAG_MANIFEST_LSM`"

    Flat manifests remain the default. Writers select Manifest LSM by setting
    `FLAG_MANIFEST_LSM` (`2^12`) in both `reader_feature_flags` and
    `writer_feature_flags`.

In Lance's flat manifest format, each version contains the complete list of
fragments and index metadata in `_versions/<encoded-version>.manifest`.
Appending a single fragment requires rewriting this metadata, even when the rest
of the table has not changed.

Manifest LSM allows multiple versions of a table to share fragment and index
metadata. Writers store existing metadata in immutable files under `_meta/`,
record recent changes directly in the version manifest, and reference the
shared metadata files. Readers can open any version of the table without
reading previous versions.

## Overview

A version manifest keeps the table schema (`Manifest.fields`,
`schema_metadata`) and table counts (`total_fragments`, `total_rows`,
`visible_rows`, `total_data_files`, `total_data_file_bytes`,
`total_deletion_files`) directly in the manifest file. Opening a table, running
an unfiltered `count_rows`, or listing versions with their sizes therefore
requires zero `_meta/` reads.

### Superblock

A superblock describes where the fragment and index metadata for a table is
stored. It contains two roots: one for fragments and one for indices.

Multiple versions of a table can reference the same superblock. For example,
appending a fragment only requires adding an entry to the new version's
manifest. The existing superblock and metadata files can be reused.

A superblock can be stored inline in the manifest or in a separate file under
`_meta/sb/`.

```mermaid
flowchart TD
    M[Version Manifest]
    M --> H[Schema and table counts]
    M --> F0[Fragment L0]
    M --> I0[Index L0]
    M --> S[Superblock]
    S --> F[Fragment Root]
    S --> I[Index Root]
    F --> F1[Fragment L1 runs]
    F --> F2[Fragment L2 packs]
    I --> I1[Index L1 runs]
    I --> I2[Index L2 packs]
```

A version manifest references a single superblock shared by the fragment and
index domains. Recent changes remain in the manifest's L0 tails until metadata
compaction incorporates them into the superblock. Small tables can keep their
base metadata inline instead of writing external `.sb` or `.sst` files.

```mermaid
flowchart TD
    subgraph Flat["Flat Manifest"]
        direction TB
        A["Version 42<br/>Fragments 0–99,999"]
        B["Version 43<br/>Fragments 0–100,000"]
        A -->|"Rewrite full fragment list"| B
    end

    subgraph LSM["Manifest LSM"]
        direction TB
        C["Version 42<br/>Empty L0"]
        D["Version 43<br/>L0 adds fragment 100,000"]
        E["Shared superblock"]
        F["Existing fragment packs<br/>Fragments 0–99,999"]
        C --> E
        D --> E
        E --> F
    end
```

### Domains and layers

Fragment metadata and index metadata live in two independent domains:

- **Fragment domain**: Stores `DataFragment` records ordered by ascending
  `uint64` fragment ID. The superblock stores `l2_leaves` (a sorted leaf
  directory for fragment and row-offset lookups) and `live_fragment_ids` (a
  Roaring bitmap of live fragment IDs for index-coverage checks).
- **Index domain**: Stores `IndexMetadata` segments ordered by
  `utf8(name) || 0x00 || uuid(16)`.

Transactions touching both domains commit atomically, while background
compaction can flush or merge either domain independently. Each domain
organizes its records into three layers:

| Level | What it contains | Where it is stored |
|---|---|---|
| L0 (`fragment_l0_tail` / `index_l0_tail`) | Recent changes to fragments or indices | In the version manifest, or a single `.sst` file for large changes |
| L1 (`l1_runs`) | Changes combined from earlier L0 entries | Immutable sorted `.sst` files under `_meta/sst/` |
| L2 (`l2_packs`, plus `l2_leaves` for fragments) | The base fragment or index records | Immutable sorted `.sst` files, or inline for small tables |

To determine the current state of a fragment or index, a reader starts with its
L2 base record and applies any matching changes in L1 and L0, in sequence order.
Metadata compaction moves changes from L0 into L1 and combines L1 changes with
the L2 base. Compaction does not change the logical contents of the table.

Fragment delta packs in L1 may carry a Roaring bitmap filter so point lookups
skip packs that do not contain a target fragment ID (this filter is required on
spilled L0 packs). In the fragment domain, `l2_leaves` stores the sorted leaf
directory in the superblock so readers locate the target pack and byte range
with one binary search without reading intermediate nodes. Fragment packs can
also carry a `LayoutDictionary` to deduplicate repeated column-mapping arrays
across data files.

### File layout

```text
{dataset_root}/
    _meta/
        sb/<id>.sb      Raw serialized LsmSuperblock protobuf
        sst/<id>.sst    Packed sorted table (Arrow IPC leaves + footer + trailer)

_versions/<encoded-version>.manifest
  ├── schema + table metadata + Manifest.manifest_lsm (field 22)
  │     ├── total_fragments, total_rows, visible_rows
  │     ├── total_data_files, total_data_file_bytes, total_deletion_files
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
```

Protobuf definitions live in `protos/manifest_lsm.proto`,
`protos/index_metadata.proto`, `protos/table.proto` (`Manifest.manifest_lsm =
22`), and `protos/transaction/transaction.proto`
(`Transaction.compact_metadata = 117`).

### Example

Consider a table with 100,000 fragments at version 42. All fragment metadata
has been compacted into L2, and both L0 tails are empty.

Appending a fragment creates version 43. The writer reuses the existing
superblock and adds an `upsert_fragment` action for fragment 100,000 to
`fragment_l0_tail`. The index domain remains unchanged.

A subsequent delete against fragment 12 creates version 44 and adds a
`replace_deletion_file` action to the same tail. Version 45 flushes the
fragment L0 tail into L1 through `CompactMetadata.flush` without changing the
logical contents of the table.

| Version | Fragment L0 | Fragment L1 | Fragment L2 |
|---|---|---|---|
| 42 | Empty | Empty | Fragments 0–99,999 |
| 43 | Add 100,000 | Empty | Unchanged |
| 44 | Add 100,000, update deletion file for 12 | Empty | Unchanged |
| 45 | Empty | Changes from versions 43–44 | Unchanged |

A reader opening version 44 still resolves that version directly from version
44's manifest and referenced `_meta/` objects.

## Validation

- **Unsupported vs. corrupt**: Readers must reject unknown required feature
  flags or an unknown `format_version` (`!= 1`) as **unsupported**. Readers must
  reject any other violation of a structural, ordering, arithmetic, or wire rule
  on this page as **corrupt** when the affected metadata is read or validated
  (readers are not required to eagerly download and validate every referenced
  `.sst` pack when opening a version).
- **Feature-flag check first**: Readers must inspect feature words before
  reading `Manifest.fragments`, even for row counts, partial reads, or
  historical versions. A reader must never interpret an empty outer
  `Manifest.fragments` list as an empty table when `FLAG_MANIFEST_LSM` is set.
- **Manifest pairing**: `Manifest.manifest_lsm` requires `FLAG_MANIFEST_LSM`
  (`2^12`) in both `reader_feature_flags` and `writer_feature_flags`, with
  `Manifest.fragments` empty and `Manifest.index_section` absent.
- **Unknown fields**: Manifest LSM wrapper messages in
  `protos/manifest_lsm.proto` must have no unknown fields, and every `oneof` in
  them must have a recognized arm set. The one exception is
  `PatchDataFiles.last_updated_at_version_sequence`, which is optional. Leaving
  it unset is valid and preserves the prior sequence. A reader must reject
  unknown fields before applying this rule, so an arm it doesn't recognize is
  never treated as unset. Embedded messages from other proto files, such as
  `DataFragment`, `DataFile`, `DeletionFile`, `DataOverlayFile`,
  `RowLineageColumn` and `IndexMetadata`, remain exempt from unknown-field
  rejection and follow standard `Manifest` feature-flag rules (preserving
  writer-only flags such as `FLAG_OBJECT_METADATA` and
  `FLAG_INDEX_MINOR_VERSIONS`).

## Reading a version

### Reading fragments and indices

To reconstruct a domain's logical state, a reader starts from its L2 base
(inline or external), applies `l1_runs` from oldest to newest, and then applies
its L0 tail (`fragment_l0_tail` or `index_l0_tail`) from oldest to newest.
Records that are not updated remain unchanged.

1. **`materialized_seq`**: For each domain, `materialized_seq <= Manifest.version`
   (`0` on an empty initial table; `Manifest.version` after `Overwrite`,
   `ResetTable`, or flat-to-LSM upgrade).
2. **L2 base**: Either inline (`inline_fragments` / `inline_index_metadata`) or
   external (`l2_packs` + `l2_leaves` for fragments; `l2_packs` for indices),
   never both. An absent domain root is equivalent to an empty root at
   `materialized_seq = 0`. An external `.sb` may keep a small index catalog
   inline in `index_root.inline_index_metadata`. Keys are strictly increasing
   with disjoint pack ranges (`packs[i - 1].max < packs[i].min`).
3. **L1 (`l1_runs`)**: Nonempty disjoint sequence intervals `[min_seq, max_seq]`
   with `1 <= min_seq <= max_seq <= materialized_seq` and disjoint sorted
   partitions (at most one action per key). A fragment partition must not cross
   an L2 pack boundary: its IDs are all in one pack's range, or all in the same
   gap before, between, or after the packs. Replaying an L1 run must match
   replaying the flushed L0 entries in ascending `seq` order.
4. **L0 (`fragment_l0_tail` / `index_l0_tail`)**: Strictly increasing `seq` with
   `materialized_seq < seq <= Manifest.version` (gaps are normal when commits
   only touch the other domain). Each entry holds a nonempty action set with no
   duplicate keys.

When looking up a fragment or index without cached metadata, a reader loads the
superblock (if external) and binary searches `l2_leaves` (or `l2_packs` for
indices) to fetch only the matching L2 leaf and pack footer. It then inspects
covering L1 and L0 delta packs (skipping fragment delta packs whose Roaring
filter excludes the target ID) and replays L2 -> L1 -> L0. Full scans merge
sorted keys across L2, L1, and sorted L0 actions. Both `replace_deletion_file` and
`patch_data_files` require a live `DataFragment` from an earlier layer.

### Row counts and offsets

Every live fragment must have known `physical_rows` (`0` means zero rows) and,
when `deletion_file` is present, known `num_deleted_rows` (`<= physical_rows`).
Visible rows equal `physical_rows - num_deleted_rows` (`0` deleted if absent).
Every file in `DataFragment.files` must have a recorded `file_size_bytes`, so
writers look up any missing size before they commit.

`ManifestLsmMetadata` maintains exact `total_fragments`, `total_rows`,
`visible_rows` (`<= total_rows`), `total_data_files`, `total_data_file_bytes`,
and `total_deletion_files` (`<= total_fragments`) by subtracting each touched
fragment's old contribution and adding its new contribution (with overflow and
underflow rejected). Overlay files and inline deletion vectors are not counted
as files.

On superblock load, readers compute exclusive visible-row prefix sums from
`l2_leaves`:

```text
prefix[0] = 0
prefix[i] = prefix[i - 1] + l2_leaves[i - 1].leaf_visible_rows
```

When no L1 or L0 deltas apply, resolving logical row offset `offset` checks
`offset < visible_rows` and binary searches for the unique leaf `i` where
`prefix[i] <= offset < prefix[i] + l2_leaves[i].leaf_visible_rows` (skipping
all-deleted `0`-row leaves), then reads that single leaf and skips deleted row
positions within the matching fragment. When L1 or L0 deltas are present,
readers adjust region prefixes using `visible_rows_delta` on
`FragmentDeltaPackRef`, `FragmentDeltaLeafEntry`, and `FragmentDeltaAction`.

### Live fragment IDs

`FragmentDomainRoot.live_fragment_ids` stores an uncompressed 32-bit portable
Roaring bitmap of every fragment live at `materialized_seq`. Without it,
indexed queries and filtered counts that compare index coverage against the
table's live fragments would have to read every fragment `.sst` leaf just to
discover which fragment IDs exist. It must be set whenever `l2_packs` or
`l1_runs` is nonempty, and empty otherwise (where the live set is
`inline_fragments`).

To compute the live set of a version, a reader starts at `materialized_seq`
and applies `fragment_l0_tail` oldest to newest:

- **Inline entries**: insert `upsert_fragment` IDs, remove `remove_fragment` IDs,
  and ignore `replace_deletion_file` and `patch_data_files`.
- **Spilled entries**: check the counts on `FragmentDeltaPackRef` first. Two
  common cases don't need the pack footer:
    - **Changes to existing fragments only** (`added_fragments == 0` and
      `removed_fragments == 0`): the live set stays the same.
    - **Appends only** (`removed_fragments == 0`,
      `added_fragments == num_entries`, and
      `max_fragment_id - min_fragment_id + 1 == added_fragments`): insert every
      ID from `min_fragment_id` through `max_fragment_id`.

    Otherwise, read the pack footer and compute
    `live = (live | filter) - removed_fragment_ids`.

The resulting cardinality must equal `ManifestLsmMetadata.total_fragments` (the
version's post-L0 fragment count). L0-only commits leave `live_fragment_ids`
unchanged. Flushing L0 into L1 updates it using the consumed L0 entries without
reading L2. Merging L1 into L2 leaves it unchanged.

## Writing a version

Manifest LSM changes how table metadata is stored and retrieved. The same
transaction applied to equivalent Flat and Manifest LSM versions must produce
equivalent logical table state.

### Committing changes

Every [transaction](transaction.md) validates against the resolved parent
version and uses the same conflict-detection and rebase rules on flat and
Manifest LSM tables:

1. Validate against the current parent version.
2. Write new immutable `_meta/` objects first, reusing unchanged parent refs.
3. Publish one version manifest atomically. After an ambiguous outcome, the
   writer retains new `_meta/` objects until it determines whether its commit
   succeeded via the transaction record.

If two writers attempt to commit changes against the same table version, only
one can succeed. The other writer must refresh the table and determine whether
its changes are compatible with the new version. If the changes are compatible,
the writer can retry the commit against the new version. For incremental
commits, the writer reuses the latest superblock and adds its changes to the
latest L0 entries. Any fields that depend on the committed version must be
recomputed before retrying.

### Feature flags

- **Index dynamic flags** (`FLAG_LOCAL_FRAGMENT_ALIASES`,
  `FLAG_INDEX_FEATURE_FLAGS`): retain exact [versioning](versioning.md) and
  [Index Format](../index/index.md) rules: set both reader and writer bits while
  any retained index segment uses the feature, clear both when none do, and
  recompute on clone, overwrite, and restore.
- **Fragment dynamic flags** (`FLAG_DELETION_FILES`,
  `FLAG_UNSTABLE_DATA_OVERLAY_FILES`, `FLAG_SPILLED_ROW_LINEAGE`,
  `FLAG_INLINE_DELETIONS`, `FLAG_DELETION_FILE_PATHS` reader bit, and
  fragment-driven `FLAG_OBJECT_METADATA`): writers set these on commit when
  introduced, without scanning all fragments on incremental removals. A writer
  may clear a dynamic fragment flag only after confirming that no live record in
  the version it publishes needs it. That covers L2, every L1 run it keeps, and
  the L0 tail. A rebase can bring in new L1 runs and L0 entries, so check again
  after one. Paired bits clear together;
  `FLAG_DELETION_FILE_PATHS` keeps its sticky writer bit.

Lance writers before 12.0.0 did not check writer flags on every commit path
(including restore and compaction); upgrade all writers and maintenance jobs
before enabling Manifest LSM.

### Metadata compaction

`CompactMetadata` (`Transaction.compact_metadata`, field 117) is a top-level
layout-only `Transaction` operation (not a Transaction V2 `CompositeOperation`
step) that reorganizes one domain (`LSM_DOMAIN_FRAGMENT` or `LSM_DOMAIN_INDEX`)
without altering logical state or the other domain. Readers that do not
recognize `CompactMetadata` must treat it as a conflict barrier.

A `CompactMetadata` records one or both of these steps:

- **`flush`**: moves the L0 entries in `(from_seq, to_seq]` into one new L1 run
  and advances `materialized_seq` to `to_seq`. L2, the existing L1 runs, and L0
  entries with `seq > to_seq` stay as they are. `from_seq < to_seq <=
  read_version < committed_version`, so a rebase over a concurrent commit at
  `committed_version - 1` never advances `materialized_seq` past that commit's
  L0 entry.
- **`merge`**: rewrites L1 runs, L2, or both. It can combine L1 runs with each
  other or into L2, combine small L2 packs, or move inline L2 records into packs.
  When it changes the L2 packs, it splits any fragment partition it keeps that
  would cross a new pack boundary. `[min_seq, max_seq]` covers the L1 runs it
  reads, including any it only reads to split, and both are `0` when it reads
  none. Folding a key range into L2 must include every older change to that
  range. `materialized_seq`, the live fragment IDs, L0, and the changes in newer
  L1 runs stay the same.

When both are set, the flush applies first and the merge may also read the run
it creates. A run that the merge uses up completely doesn't have to be written.

A normal commit may flush or merge a domain while it publishes, for example when
its L0 tail is full. The version records only the normal operation.

Conflict rules for `CompactMetadata`:

- **Compatible (rebase both ways)**: Any normal data, index, config, MemWAL, or
  V2 operation (excluding `ResetTable`), a `CompactMetadata` on the *other*
  domain, or a flush and a merge on the same domain. Normal operations treat
  `CompactMetadata` as a logical no-op.
- **Conflict (abort or replan)**: Two flushes or two merges on the same domain (a
  transaction with both steps conflicts with either one), `Overwrite`,
  `Restore`, or `CompositeOperation` containing `ResetTable` (though
  `Overwrite`, `Restore`, and `ResetTable` themselves rebase over an
  already-committed `CompactMetadata`).

Normal commits can flush and merge too, so checking the transactions in between
isn't enough. A `CompactMetadata` must also check the version it lands on:

- **A flush** needs `materialized_seq` to still equal `from_seq`. It adds its run
  after the L1 runs in that version, even if a merge replaced the older ones.
- **A merge** needs L2 and the L1 runs it read to be unchanged. It replaces only
  those and keeps that version's `materialized_seq`, live fragment IDs, L0 tail,
  and newer L1 runs.

If a check fails, the writer must plan the compaction again. Otherwise it keeps
that version's other manifest fields and the other domain. When a flush and a
merge land on top of each other, the writer splits any fragment partition that
would cross one of the new L2 pack boundaries. It also checks again before
clearing any dynamic fragment flag.

### Upgrade and restore

- **Flat-to-LSM upgrade**: Writers must preserve fragment order, row IDs,
  lineage, schema, indices, and `base_paths`, and resolve any legacy unknown
  `physical_rows`, `num_deleted_rows`, or data file size. Writers must reject
  inputs with duplicate or out-of-order fragment IDs (since LSM orders by
  ascending `fragment_id`). An upgrade commit must record a fresh `Transaction`
  (never reusing the parent version's transaction UUID, operation, or
  transaction file reference). Its operation is a `CompositeOperation` with no
  actions, which other commits treat as a no-op.
- **Metadata preserved across versions**: Once a table uses Manifest LSM, all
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
  Restoring across a non-monotonic timeline (such as a detached version where
  `V_old > V_new`), restoring a pre-upgrade flat version, `Overwrite`, or
  `ResetTable` materializes a fresh base at `materialized_seq = V_new` with
  empty L1 and L0.

## Object lifecycle

### File references and shallow clones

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
  follow the same inheritance rule when `base_id` is absent. Explicit `base_id`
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

### Garbage collection

Garbage collection traces every retained version, branch, tag, detached
version, and shared clone base to mark all reachable `_meta/` objects and
standard table objects (`(resolved_base, relative_path)`). As with data files, it
doesn't find shallow clones at other URIs, so the source version has to stay
retained while one uses it (see
[Shallow clones and cleanup](../../guide/tags_and_branches.md#shallow-clones-and-cleanup)).
Unreferenced `_meta/` objects under the current root follow the standard `data/`
grace window. Cleanup must never delete objects with an external
`resolved_base`, must abort on any traversal error, and must never delete
inherited objects when rolling back a failed commit.

---

## File format

This section defines the normative wire layout and validation rules for parsers
and validators.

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
| `FragmentDeltaAction.patch_data_files` | Live fragment exists at `fragment_id` | Apply positional file changes and any last-updated version or deletion change, preserving other fields. |
| `FragmentDeltaAction.remove_fragment` | Live fragment exists at `fragment_id` | Remove live fragment. |
| `IndexDeltaAction.upsert_index_metadata` | Matches `index_key`, unique live UUID | Install or replace `IndexMetadata`. |
| `IndexDeltaAction.remove_index` | Live segment exists at `index_key` | Remove index segment. |

A writer may use `patch_data_files` for one or more in-place changes and
appends. Include every changed or appended file, omitting unchanged files.
Removing a file or moving an existing file (identified by base and path) to
another position requires `upsert_fragment`. Apply the nonempty `files` list
in strictly increasing zero-based position order. Each entry must carry a
complete `DataFile` with known size. Replace the file at that position, append
at the current length, and reject gaps.

Include `last_updated_at_version_sequence` only when it changes. It replaces
the entire sequence with the same inline bytes or hidden-column marker and
feature flag rules as `DataFragment`. Absence preserves the prior sequence.
Clearing the sequence or changing other fragment metadata requires a full
upsert. An absent `deletion` preserves the deletion descriptor. A present one
applies `replace_deletion_file`, including clearing the descriptor when its
`deletion_file` is absent.

During compaction, independently retain the latest file per position, the
latest explicit last-updated sequence and the latest explicit deletion
change. Fold these into a preceding upsert. A subsequent upsert or removal
supersedes them. A patch following a removal without an intervening upsert
is invalid.

`FragmentDeltaAction.visible_rows_delta` records exact `after_visible_rows -
before_visible_rows` (treating absent as `0`) and must match recomputation
whenever prior state is available. When compaction combines changes across an
interval: sum `visible_rows_delta` with overflow checking; keep the net action
(`upsert` + `replace_deletion_file` -> `upsert` with new deletion file;
`replace_deletion_file` + `replace_deletion_file` -> newer; `*` + `upsert` ->
`upsert`); omit keys inserted and removed within the same interval when absent
before the interval (and advance `materialized_seq = to_seq` without an empty
L1 run if everything cancels); drop removal tombstones once combined into L2.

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
- **Roaring filter & removed IDs**: Spilled L0 fragment delta packs must carry
  a Roaring filter (L1 packs may omit it). When present, the filter must record
  the exact set of `fragment_id`s in the pack's leaves (no false
  positives/negatives). `FragmentDeltaLeafDirectory.removed_fragment_ids` must
  record exact `remove_fragment` IDs (empty bytes when none).
- **Added and removed counts**: `FragmentDeltaPackRef.removed_fragments` must
  equal the number of `removed_fragment_ids`, and
  `added_fragments + removed_fragments <= num_entries`.
- **Directory agreement**: On L2 fragment base packs, `leaf_count` must equal
  the `l2_leaves` count for that pack, with matching `min_fragment_id`,
  `max_fragment_id`, `visible_rows`, and `num_entries`. On delta/index packs,
  `leaf_count == entries.len()`, directory bounds must match the pack ref, and
  delta `visible_rows_delta` sums must match `FragmentDeltaPackRef`.
- **Range reads**: `footer_size_bytes` lets readers without cached metadata
  fetch the entire footer suffix in one round trip (in parallel with the target
  leaf for L2 base packs, or before selecting the matching leaf for delta/index
  packs).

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
  `file_metadata_size_bytes` are `null` for unknown or `> 0` (entries in `files`
  always have `file_size_bytes`); `file_meta` is `null` or non-empty `DataFile`
  protobuf with all lifted fields cleared.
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
  empty in `action_pb`. All other actions set both to `null` and keep their
  entire payload in `action_pb`.
- **`index_base` / `index_delta`**: `index_metadata_pb` / `action_pb` match
  `index_key`.

## Limitations

- **Superblock scaling**: `l2_leaves` scales linearly with L2 fragment leaves
  (~32 B/leaf, ~8 KB for 65,536 fragments at 256/leaf) so lookups avoid reading
  intermediate nodes, at the cost of rewriting the superblock on L2 compaction.
- **Deferred extensions & writer policies**: Wide-schema externalization,
  transaction receipt indexing, inline thresholds, pack sizes, and compaction
  schedules are outside Manifest LSM v1.

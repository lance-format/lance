# Column-Group Manifests (Unstable)

!!! warning "Provisional and not frozen"

    This page specifies a provisional storage layout. Manifest field numbers,
    feature-flag bits, and transaction action tags are pending maintainer
    allocation and may change without compatibility with earlier revisions.
    A build that does not recognize the layout flag must refuse a dataset that
    uses it. Earlier column-group prototype layouts are not supported and are
    not migrated; see [Compatibility and migration](#compatibility-and-migration).

    Nothing on this page establishes a stable format contract or release
    readiness.

## Motivation

A Lance manifest stores the complete file list for every fragment. On a wide
table the manifest grows as `O(columns × fragments)`, even when a commit adds a
single column. The column-group layout splits that persisted snapshot into:

- a **root manifest** that keeps the schema (or a top-level field directory),
  the row and fragment dimension, explicit group definitions, the group-ID
  high-water mark, and one storage reference per group; and
- immutable **group manifests** that hold the data files and group-owned index
  metadata for a subset of top-level fields.

The in-memory `Manifest` stays complete. Splitting happens only at the storage
boundary, and a reader reassembles the groups before using the manifest. Scans,
deletes, compaction, and index metadata keep a single data model.

## Objects and Authority

| Object | Role |
|---|---|
| `ColumnGroupDefinition` (root) | Authoritative group identity (`group_id`, optional `name`/`version`), members (`field_ids`), and data base (`base_id`). |
| `ColumnManifestRef` (root) | Storage pointer only: `group_id`, `manifest_path`, `manifest_size`, and a `has_indices` hint. It carries neither members nor a base. |
| `ColumnManifest` (group object) | Immutable, content-addressed object holding the group's data files per fragment, field definitions for nested or sharded groups, and index segments owned by the group. |
| `Manifest.max_column_group_id` | High-water mark for allocated group IDs. |
| Root `Manifest.indices` | Root/global index segments only (`column_group_id` absent). |
| `IndexMetadata.column_group_id` | Ownership of an index segment: absent means root/global, present names the owning group. |

The layout maintains these invariants:

- **One-to-one group state.** Every definition has exactly one reference and one
  group object; every reference and object belongs to a definition. Group
  objects are immutable. An empty group is materialized as an empty object so
  the relation always holds.
- **Stable IDs.** `group_id` is assigned by the writer's group-ID allocator. It
  is unique within the dataset, never reused (including after a drop), and 0 is
  a valid ID. It does not derive from member field IDs. Member changes,
  renames, and base moves preserve it.
- **Members.** `field_ids` is non-empty, distinct, and lists live top-level
  schema fields. Groups are disjoint. Top-level fields may remain ungrouped, but
  ungrouped fields' data files live only at the dataset root. Schema sharding
  requires every top-level field to belong to a group. A group placed on a
  non-root base contains no blob field and no spilled row-lineage field.
- **High-water mark.** `max_column_group_id` is present once any group ID has
  been allocated and never decreases. It is required when definitions or
  references are present and must be at least the highest group ID. It survives
  dropping every group, `ResetTable`, and restore. `Some(0)` is a valid
  allocated mark distinct from absence.
- **Empty layout.** A manifest with the layout flag and a high-water mark but no
  definitions or references is a valid column-group layout with no groups. It
  is not the legacy ungrouped layout and must not be downgraded to it.
- **Names.** `name` and `version` are both empty (anonymous) or both non-empty
  (named). A non-empty `(name, version)` pair is unique within the dataset.
  Names are metadata; they never select a group for a write.
- **Bases.** `ColumnGroupDefinition.base_id` is the single authority for where a
  group's data files and group object live: absent means the dataset root;
  present must name a registered base with `is_dataset_root = false`.
  `IndexMetadata.base_id` independently places index files, and
  `column_group_id` independently assigns ownership. Co-location is only the
  predicate `IndexMetadata.base_id == ColumnGroupDefinition.base_id`.

## Manifest Wire Format

The `Manifest` additions (field numbers are provisional):

```protobuf
message Manifest {
  // Existing fields omitted.
  repeated ColumnGroupDefinition column_groups = 29;
  optional uint32 max_column_group_id = 30;
  repeated ColumnManifestRef column_manifests = 31;
  repeated SchemaFieldDirectory schema_directory = 32;
}
```

Field 28 is not part of this layout: it is claimed by type promotion
(`field_promotions`, upstream `#12768`). Earlier prototypes used different
manifest fields (including fields 28 and 29) for messages with different
semantics; that wire encoding is not compatible with this layout and is not
decoded as these fields.

Definitions and references:

```protobuf
message ColumnGroupDefinition {
  optional uint32 group_id = 1;   // required; 0 is valid
  string name = 2;
  string version = 3;
  repeated int32 field_ids = 4;   // top-level field ids
  optional uint32 base_id = 5;    // absent = dataset root
}

message ColumnManifestRef {
  optional uint32 group_id = 1;   // required; 0 is valid
  reserved 2, 4;
  reserved "field_ids", "base_id";
  string manifest_path = 3;       // relative to the group's data base root
  optional uint64 manifest_size = 5;
  optional bool has_indices = 6;
}

message SchemaFieldDirectory {
  string name = 1;
  int32 id = 2;
}
```

Group manifests and fragment entries:

```protobuf
message ColumnManifest {
  uint32 group_id = 1;
  repeated int32 field_ids = 2;
  repeated ColumnFragmentData fragments = 3;
  repeated lance.file.Field fields = 4;
  repeated IndexMetadata indices = 5;
}

message ColumnFragmentData {
  uint64 fragment_id = 1;
  repeated DataFile files = 2;
}
```

Field semantics:

- `ColumnGroupDefinition.group_id` and `ColumnManifestRef.group_id` are
  `optional` because 0 is a valid group ID. Absence is corruption, not 0.
- `max_column_group_id` is `optional` so "never allocated" is distinct from 0.
  A manifest with definitions or references must set it.
- `ColumnManifest.group_id` and `field_ids` must match the root definition and
  reference for that group.
- `ColumnManifest.fields` is the flat, pre-order list of the group's top-level
  fields and all their descendants. It is present when the root omits `fields`
  (schema sharding) and when the group owns a nested field (struct or list); it
  may be empty for a flat group in an unsharded layout. When non-empty, its
  top-level field IDs equal `field_ids`.
- `ColumnManifest.fragments` has at most one entry per fragment, strictly
  ordered by `fragment_id`, and every fragment ID must exist in the root
  manifest.
- `ColumnManifest.indices` only contains segments whose `column_group_id`
  equals `group_id`.
- `ColumnManifestRef.manifest_path` is relative to the root of the group's data
  base (`base_id` absent means the dataset root). It must start with
  `_column_manifests/`, must be relative, and must not contain backslashes,
  empty segments, `.`, or `..`. Group IDs and manifest paths are unique across
  references.
- `manifest_size`, when present, is the exact size in bytes of the framed group
  object. A reader rejects a mismatch; it is not treated as an advisory hint.
- `has_indices` is a commit-bookkeeping hint: `Some(false)` means the object
  holds no index segments and need not be read to carry group indices forward;
  absent means unknown and is read conservatively. The object's `indices` list
  is authoritative, and when the hint is present it must equal
  `!indices.is_empty()`.

## Feature Flags

| Bit (provisional) | Constant | Meaning |
|---|---|---|
| 27 | `FLAG_TYPE_PROMOTION` | Claimed by upstream `#12768`; not used by this layout. Builds that do not implement type promotion refuse it. |
| 28 | — | Unassigned gap; not used by this layout and refused. |
| 29 | `FLAG_COLUMN_GROUP_LAYOUT` | The layout-recognition flag. Paired and sticky. |
| 30+ | `FLAG_UNKNOWN = 1 << 30` and above | Unknown; refused. |

- `FLAG_COLUMN_GROUP_LAYOUT` is the only recognition bit. There are no separate
  manifest, schema-sharding, or group-index flags. It is **paired** (set in both
  `reader_feature_flags` and `writer_feature_flags`; a half-set is invalid) and
  **sticky** (inherited across derived versions, resets, and restore). Removing
  every group leaves the flag and high-water mark in place: an empty layout, not
  a downgrade.
- A manifest that carries definitions, a high-water mark, references, or a
  schema directory must set the layout flag. A manifest that sets the layout
  flag with no group state is a valid empty layout. Any group state without the
  flag is invalid.
- A reader or writer that does not understand the layout flag must refuse the
  dataset rather than treat grouped files as absent. Bit 29 is at or above the
  unknown boundary of earlier prototype readers (`1 << 29`), so they refuse it.
- Bits 27 and 28 are not evidence of an earlier prototype: bit 27 belongs to
  `#12768` and field 28 to its promotions. Once `#12768` is implemented, a valid
  layout may carry bit 27 and field 28. A build that implements neither refuses
  them.
- Earlier prototype flags (per-aspect flags at bits 26–28 and their temporary
  alignment renumbering) are retired and treated as unsupported. This layout
  never sets them.

## Group Object Encoding

A group object is an immutable, content-addressed manifest object.

**Framing.** Like other manifest-section objects, an object is framed as:

```text
[payload length: u32 LE][canonical payload][position: i64 LE = 0][major: i16 LE][minor: i16 LE][magic: 4 bytes]
```

The payload is the canonical protobuf encoding of a `ColumnManifest`.
`position` is 0, the version is 0.1, and the magic is `LANC`. The framing adds
no payload fields.

**Object path.** Let `h` be the lowercase hex encoding of the 32-byte
BLAKE3-256 hash of the raw payload bytes (not of the framed object). The object
path relative to the group's data base root is
`_column_manifests/{first two hex digits of h}/{h}.manifest`. The root reference
records this path in `manifest_path`.

**Canonical payload.** Canonicalization is deterministic and independent of map
iteration order:

- protobuf fields are emitted in ascending field-number order; repeated fields
  keep their relative order; unknown fields are preserved verbatim and remain
  covered by the content address;
- for every known map field reachable from `ColumnManifest` (today
  `Field.metadata`, `IndexMetadata.metadata`, and
  `IndexMetadata.local_fragment_aliases`), entries are gathered and sorted by
  their raw encoded bytes; nested messages that can contain maps are
  canonicalized recursively;
- a message with no reachable map uses its normal protobuf encoding.

**Writing.** A writer computes the canonical payload, writes exactly those bytes
as the payload, and only publishes a payload that decodes and re-encodes through
the canonical form to the same bytes. Retrying the same group produces the same
object path and bytes. A group whose content and data base are unchanged reuses
the existing object; a content or base change writes a new object. Group
objects are written before the root manifest; the root manifest commit is the
atomic visibility point. Old objects remain for older versions and are reclaimed
when no retained version references them.

**Reading.** Before decoding, a reader verifies:

1. framing: length prefix, payload length plus header and trailer equal the
   object size, payload position is 0, magic matches, and the payload is
   non-empty;
2. when `manifest_size` is present, the object size equals it exactly;
3. content address: BLAKE3-256 of the raw payload equals the hash in
   `manifest_path`, and the resolved object path ends with that content address;
4. canonical form: canonical re-encoding of the raw payload reproduces the raw
   payload;
5. structure: `group_id` and `field_ids` match the root definition, files cover
   only group fields, fragments are known and ordered, and no file appears in
   both the root and a group object.

Tampered, truncated, misaddressed, non-canonical, or structurally inconsistent
objects fail closed. Unknown protobuf fields remain readable because canonical
re-encoding preserves them verbatim and the content address covers them.

**Reassembly.** The complete manifest is rebuilt by merging each group's files
into the fragment with the same `fragment_id`. A file may appear only once across
the root and all groups. Definitions and references must cover the same groups
one-to-one; duplicate group IDs, duplicate object paths, missing objects, and
extra objects are rejected.

## Index Metadata, Ownership, and Digests

Provisional wire fields:

```protobuf
message IndexMetadata {
  // Existing fields omitted; field 9 is the existing base_id.
  optional uint32 column_group_id = 17;  // absent = root/global
  optional bytes content_digest = 18;    // 32-byte BLAKE3-256
}

message IndexFile {
  // Existing fields 1-3 omitted.
  optional bytes digest = 4;             // 32-byte BLAKE3-256
}
```

`AddIndexSegment.column_group = 16` (provisional) is the transaction-action
field that assigns the same ownership; see [Transactions and Lifecycle](#transactions-and-lifecycle).

### Ownership and placement

- `column_group_id` is the only ownership authority. Absent means root/global; a
  present value names the owning group, and 0 is valid. Root `Manifest.indices`
  contains only global segments; a group object contains only segments owned by
  that group. Ownership is never inferred from `base_id` or fields, and a
  segment cannot change owner (a relocation keeps it; any other change is a
  rebuild under a new UUID).
- `base_id` places index files and is independent of ownership. A root/global
  segment may live at the root or on a registered `is_dataset_root = false`
  base and may cover fields from any number of groups. A group-owned segment of
  a non-root group must name a registered `is_dataset_root = false` base; a root
  group's co-located index uses no `base_id`. A group-owned index may also live
  on a different false base than its group's data (explicit fast placement)
  while keeping its owner. Group-owned segments of one logical index share the
  same owner and base.
- `is_dataset_root = true` bases are not write or relocation targets for this
  layout. A root/global segment already placed on such a base is read-only
  compatible and may be moved out to the root or a false base. Deletion files are
  root or inline only; overlay, blob, and spilled row-lineage data stay at the
  root.
- `AdjustIndexCoverage` reuses a committed UUID for a coverage-only change: the
  fragment bitmap changes while files, digests, owner, and base stay the same.
  It is allowed for digest-less legacy or imported segments too, because their
  files do not change.
- A relocation reuses a committed UUID only when content and identity are
  unchanged: both sides must record a `content_digest`, the digests are equal,
  owner and all identity, field, coverage, and build metadata are unchanged, and
  the `files` entries `(path, size_bytes, file_metadata_size_bytes, digest)` are
  the same set. Only `base_id` and the materialization of `files` (relative to
  the new base) may change. Digest-less legacy or imported segments cannot
  relocate or be overwritten. Any content, field, owner, or coverage change
  requires a new UUID.
- A relocation may materialize `files` when the previous entry did not record
  them, as long as the digests are equal; once files are recorded, a relocation
  must keep the same set.

### UUIDs and new segments

- Segment UUIDs are unique across the root index section and every group object.
  On a column-group layout, a read, write, or seal that finds a duplicate UUID
  fails closed. Root/global segments may use per-segment bases; imported or
  external segments are global only and may be digest-less.
- A new segment in this layout, root/global or group-owned, must persist its
  `files` list, a 32-byte `digest` for every file, and a matching
  `content_digest`. New segments use a server-generated UUID, and the target
  directory `(base, uuid)` must not already exist. Caller-supplied new UUIDs,
  `create_index_uncommitted`, and distributed caller-UUID builds are not
  supported for this layout.
- A committed UUID may be reused only for a relocation (same UUID, same content
  digest, same owner, only base and file materialization changed) or an
  `AdjustIndexCoverage` coverage-only change. Rebuilds, remaps, merges, and
  rewrites use a new UUID.
- Moving a group across bases has one transient placement exception: after the
  data commit moves a root group from the root to a false base and before the
  index-relocation commit, a co-located group-owned segment may remain at
  `base_id = None`. The root index section carries no copy. The final state must
  place the segment on the target base.

### Digest encoding

`content_digest` is the BLAKE3-256 hash of this exact byte string:

```text
encode = b"lance.index.content_digest.v1"
       || u32_le(files.len())
       || for each file, sorted by UTF-8 path bytes ascending:
            u32_le(path.len()) || path_utf8
            || u64_le(size_bytes)
            || u64_le(file_metadata_size_bytes or 0)
            || file_digest (32 bytes)
content_digest = BLAKE3-256(encode)
```

Every file must record a 32-byte `digest` of its raw bytes, and file paths must
be unique within the segment. `base_id` is deliberately excluded, so relocation
preserves the digest. An empty file list is accepted only when `content_digest`
equals the digest of the empty encoding, for example an untrained vector index
that writes no files. All digests are exactly 32 bytes; any other length is
invalid.

Test vectors (lowercase hex; the content-digest vectors were computed
independently from this encoding):

```text
empty file list (domain || u32_le(0)):
  84ca891fdcd8a10b273c7afe3c957b70cfc12010174c0acc5a28f6fd73145ff3
one file: path "index.idx", size_bytes 1024, file_metadata_size_bytes 64,
digest bytes 0x00..0x1f:
  b8c8b474c39eec5ee2ef87f51d4700a24278b922821d5b3375a5365ed7c5b750
three files, in any input order: "z.idx" (size 4096, metadata absent, digest
0xAA repeated 32 times), "a.idx" (size 17, metadata 9, digest 0xBB repeated
32 times), "索引.idx" (size 1, metadata 2, digest 0xCC repeated 32 times);
sorted by UTF-8 path bytes:
  7e4d61cf650546ead4a8b0296f1ef359975aeaf80a2bf4b961bff7bd69f4ea71
raw-file digest: BLAKE3-256("") =
  af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262
raw-file digest: BLAKE3-256("abc") =
  6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85
```

## Storage Split Rules

A storage split of a column-group manifest follows these rules.

**Authoritative definitions.** The split uses only `column_groups`:

- each group's members are exactly its `field_ids`; every member must be a live
  top-level schema field, and a stale member is an error until an
  `UpdateColumnGroup` or `DropColumnGroup` action removes it;
- zero-member definitions are invalid;
- `group_id`, name/version, and data base come from the definition. A split
  never mints IDs, derives names or bases from field metadata or files, or packs
  fields by width;
- `lance.column_groups.pack_size` is writer configuration and does not create or
  change group definitions;
- field metadata is never consulted for group membership or identity.

**File placement.**

- Data files record physical column IDs. The split maps those IDs to their
  top-level schema field, using the group's `fields` when the group owns nested
  fields.
- A file whose top-level fields all belong to one group is stored in that
  group's object. It must already live on that group's definition base; a file
  on a different base is an error that directs the writer to move the group
  explicitly.
- A file that spans multiple groups, covers an ungrouped field, names an
  unknown or dropped field or spilled row-lineage column, or contains a blob
  column stays in the root manifest. Blob and spilled row-lineage groups must be
  root groups. A root file may not carry live data for a field of a group whose
  data base is non-root.
- Spanning or ungrouped files from an older or imported layout are
  read-compatible in the root, but writers do not create new spanning files for
  grouped data.
- Every definition is persisted even when no file moves: the group is
  materialized as an empty object and the one-to-one relation is preserved.
  Groups are never dropped, cleared, or packed implicitly.
- Data for ungrouped top-level fields stays at the root. A field on a non-root
  base must belong to a group. When schema sharding is enabled, every top-level
  field must belong to a group; a split with uncovered fields fails.
- `column_manifests` and `column_groups` are emitted in the same order, one
  reference per definition. The writer fills each reference as it writes the
  object. Group objects are written before the root manifest.

**Empty layout.** A manifest with the layout flag but no definitions produces no
group objects: the root carries the empty layout state (flag and high-water
mark), and ungrouped data files stay at the root. The empty layout is not
regrouped from files or from `pack_size`. Schema sharding still requires every
top-level field to belong to a group, so an uncovered field is rejected even for
an empty layout.

**Schema sharding.** With `lance.column_groups.shard_schema = true` and no
dictionary-typed fields, the root manifest omits `fields` and carries an ordered
`schema_directory` of `(name, id)` entries for all top-level fields; each group
object carries the definitions of its members and their descendants. A root with
a directory must have references, and every top-level field must belong to
exactly one group. Dictionary-encoded schemas keep the full schema in the root.
A sharded root is rebuilt from the directory and group `fields`; a missing or
mismatched entry is an error.

**Nested fields.** Membership is decided at the top level: a group's `field_ids`
and `schema_directory` list top-level field IDs only. Files store leaf physical
column IDs, so mapping goes through the field tree; a struct or list file that
covers only one top-level field moves into that field's group. A nested
descendant cannot belong to a different group than its top-level ancestor.
Groups owning a struct or list carry their field definitions so leaf IDs can be
resolved even when the root carries the full schema; flat groups in an unsharded
layout may keep `fields` empty. All-null or empty groups are ordinary empty
groups and are not derived from files.

## Reading

A reader of the layout reassembles the complete manifest from the root manifest
and the referenced group objects before exposing data:

1. Load the root manifest and resolve each reference against its definition's
   base and `manifest_path`, verifying the group object as described in
   [Group Object Encoding](#group-object-encoding).
2. Rebuild the schema from `schema_directory` and the group `fields` lists when
   the root omits `fields`.
3. Merge group files back into their fragments, then validate definitions,
   members, file ownership, bases, index ownership, digest rules, UUID
   uniqueness, and placement policy.
4. Reject the dataset if validation fails. Missing or unreadable referenced
   objects fail closed.

A projection-scoped or lazy read may load only the groups needed for its
columns, but it must not be used for writes, maintenance, or scans of other
columns. A version-keyed manifest cache stores only complete manifests; group
objects are cached by data base and content address. Projection-scoped reads of
a sharded dataset resolve column names through `schema_directory`.

## Placement and Bases

- The dataset root (`base_id` absent) holds `data/...`, `_column_manifests/...`,
  `_indices/<uuid>/...`, `_deletions/...`, and root-resident overlay, blob, and
  row-lineage data.
- A data-only base (`is_dataset_root = false`) uses the base root for data
  files, group objects (`<base>/_column_manifests/...`), and index directories
  (`<base>/<uuid>/...`). Deletion files, overlay, managed blobs, and spilled
  row-lineage data are not placed there.
- A dataset-root-layout base (`is_dataset_root = true`) is not a write or
  relocation target for this layout. It may hold root/global segments from an
  earlier or legacy layout; those are read-only compatible and may be relocated
  out. Group data, group objects, and group-owned indices are never placed on
  such a base.
- Each data-only base path belongs exclusively to its dataset, and registered
  base paths for one dataset must not overlap or be prefixes of one another. A
  shared fast pool is accessed through per-dataset registered data-only
  prefixes; sharing one physical prefix between datasets is not supported.
- Every manifest resolves paths and base IDs against its own `base_paths`,
  including versions that reference a base no longer registered in the current
  version.

**`#12148` placement policy.** `table_metadata["lance.column_groups.placement"]`
is the upstream placement policy and must not coexist with this layout:
`ColumnGroupDefinition.base_id` is the only placement authority here. A
column-group manifest that carries the key fails closed. Switching a table that
carries the key to this layout is refused until the key is removed. A legacy
table with the key is not interpreted as group definitions and keeps `#12148`
semantics.

## Transactions and Lifecycle

### Actions and IDs

Group state changes only through V2 action transactions (`CompositeOperation`):
`AddColumnGroup` (action tag 30), `UpdateColumnGroup` (31), and
`DropColumnGroup` (32); the tags are provisional:

```protobuf
message Action {
  oneof action {
    // Existing actions omitted.
    AddColumnGroup add_column_group = 30;        // provisional
    UpdateColumnGroup update_column_group = 31;  // provisional
    DropColumnGroup drop_column_group = 32;      // provisional
  }
}
```

Schema, data, group, and index actions in one `CompositeOperation` commit
atomically. Legacy operations that
replace the schema or table post-image cannot express group state and are
refused on a column-group table (`Merge`, `MergeDelta`, `Project`, `Overwrite`,
`Clone`, and unknown operations); a grouped overwrite is executed with explicit
specs through V2 actions, not the legacy `Overwrite` operation. `Restore` is
the group-aware exception. Legacy
data and index operations (`Append`, `Delete`, `Update`, `DataReplacement`,
`DataOverlay`, `Rewrite`, `CreateIndex`), `UpdateConfig`, `UpdateBases`,
`ReserveFragments`, and `UpdateMemWalState` are admitted only if they do not
change schema or group state; apply, seal, and publish enforce the invariants.

- **References.** `Ref.committed` names a group ID that existed at the read
  version and is still live at apply. `Ref.local` names a group minted earlier
  in the same operation. The read version's `max_column_group_id` and its
  definitions are read marks: a committed group ID must be at most the mark and
  must name a definition the read version had. Replaying onto a newer version
  allocates fresh IDs and resolves local tokens again. A committed ID removed by
  a concurrent drop, or one that only appeared after the read, is refused.
- **Allocation.** The first allocated group ID is 0. Each `AddColumnGroup`
  allocates `max_column_group_id + 1` and advances the mark in the same commit;
  allocation fails when the uint32 ID space is exhausted. `ResetTable` clears
  definitions and references but keeps the mark. IDs are never reused.
- **`AddColumnGroup`.** Members are non-empty, distinct, live top-level,
  non-system fields that belong to no other group, including groups minted
  earlier in the same operation. A named key must be unique. The base is absent
  (root) or a registered `is_dataset_root = false` base. Blob or spilled
  row-lineage groups must be at the root. The group object is written at
  publish, not by apply.
- **`UpdateColumnGroup`.** The group ID never changes. Absent `name`/`version`
  stay unchanged; empty values clear the key to anonymous, and both must end up
  empty or both non-empty. Added fields must be ungrouped; removed fields must
  belong to the group; a field cannot be added and removed in one action; an
  update cannot empty the member list (use `DropColumnGroup`). `base` and
  `clear_base` are mutually exclusive. The resulting group obeys the same base
  and placement rules. An update that leaves the definition unchanged is
  rejected.
- **`DropColumnGroup`.** The group must exist, own no index segments in the
  resulting index list, and have no remaining data files for its members in the
  resulting manifest. Data files must be removed or rebound by data actions in
  the same operation first; group-owned indices must be dropped first. Member
  fields become ungrouped; the ID is not reused and the high-water mark stays.
- **`AddIndexSegment.column_group`.** Absent means root/global; present means
  group-owned, and every keyed and carried field must belong to that group. For
  a non-root group, the segment base is explicit and shared with the group's
  other segments; relocation keeps the previous placement rules. New segments
  obey the digest and UUID rules above.
- **Index actions.** `AdjustIndexCoverage` changes only coverage for the same
  UUID. `RemoveIndexSegment` and `DropIndex` remove segments; removed group
  indices are not revived by carry-forward. A rebuilt segment (`RewrittenIndex`)
  inherits the logical index's owner and base and uses a new UUID with new
  digests.
- **Atomicity.** Group actions are metadata-only (`data_change = false`); data
  movement is expressed by data actions in the same operation. A failed
  operation publishes no root manifest, so the previous version remains
  visible. Group objects written before a failed commit are unreferenced and are
  handled by cleanup.

### Lifecycle

| Event | Effect |
|---|---|
| Create with groups | Explicit create specs, or a create width mode, define the initial groups in the create commit. IDs are allocated; named specs keep their key; groupable top-level fields are covered; blob and row-lineage fields stay ungrouped. |
| Append, update, compaction, merge-insert, repack | Must preserve persisted definitions, group bases, and co-located placement. Files are written per group; a legacy cross-group layout may be repaired where possible. A write that cannot be grouped or placed fails closed instead of producing a cross-group or wrong-base file. No automatic regroup or split. Compaction consolidation may merge files within one group without changing definitions. |
| Plain `add_columns` | Never fills an existing group. `Auto` creates one new anonymous root group for the call's new top-level columns; `Fixed(n)` creates anonymous root groups of at most `n` columns; `Disabled` (leave new fields ungrouped) is refused on a grouped table. |
| Named `add_columns` | Explicit specs use `Append` (key must exist), `Ensure` (append or create), or `NewGeneration` (key must not exist). Keyed modes require both name and version; new groups default to the root, and an explicit base must be a registered false base. |
| Drop fields | Dropping a non-last member removes it from its group; dropping the last member drops the group and must remove its owned indices in the same operation. |
| Overwrite | Requires explicit whole-table group specs. The commit resets the table, clears old definitions, references, fragments, and indices, keeps the high-water mark and layout flag, and mints new group IDs from the high-water mark. Old indices are not migrated. |
| Explicit regroup | A request partitions existing source groups into result groups, optionally retaining group IDs, renaming, or changing bases, in one atomic commit. Groups are never split or merged without a request. |
| Move group across bases | Data and, when present, co-located group-owned indices move in two idempotent commits: a data commit updates the definition base, then an index relocation commit moves the co-located indices with the same UUID and digest. Explicit fast indices and root/global indices stay. The target must be a registered false base. |
| Restore | Sticky: a column-group table restores to a column-group layout. A pre-group target publishes an empty layout with the current high-water mark and layout flag. A column-group target restores its definitions, objects, indices, and bases; the high-water mark is the maximum of current and target. Missing or corrupt objects, earlier prototypes, and unsupported targets fail closed. |
| Branch or clone | Refused, including shallow and deep clone. |
| Staged transactions | Refused for column-group tables; legacy tables keep upstream behavior. |
| Strip or serialize without groups | Refused for column-group tables; an ungrouped table is unchanged. |

## Cleanup and Garbage Collection

Cleanup is versioned and base-aware:

- Each inspected manifest contributes references from its own state: group
  definitions, references, and objects; group-owned and root/global index
  segments and files; data files; deletion, overlay, and transaction files; and
  its own `base_paths`. Reference keys include the base (`(base, relative path)`
  and `(base, uuid)`).
- Bases come from each manifest's own `base_paths`, including bases referenced
  only by older versions. Data-only bases use their root layout; dataset-root
  bases and `is_dataset_root = true` bases are protected or skipped.
- Only verified expired references that are not retained by a protected version,
  tag, or branch are candidates for deletion. Objects that no manifest
  references are kept while younger than the unverified retention threshold
  (seven days by default); they become eligible after aging past it, or sooner
  only when `delete_unverified` is explicitly requested. Unreferenced index
  directories follow the same age and reference rules.
- A referenced group object that is missing or unreadable while inspecting a
  retained, tagged, or protected version is fail-safe: no deletion is made from
  that state. A missing object of an expired version is recorded as incomplete
  evidence and does not authorize deletion of unknown objects.
- Cleanup never deletes by blindly scanning all objects under
  `_column_manifests/` or index directories. Objects belonging to unsupported
  earlier prototypes are not treated as deletable.
- Distributed cleanup is refused for datasets with column-group state or
  base-scoped references until base references are transported; single-node
  cleanup is required.
- A failed commit reclaims only objects created by that attempt that were not
  published and are not referenced by the latest manifest. Pre-existing,
  retained, tagged, and ambiguous unpublished objects are left for normal GC.

## Compatibility and Migration

- **Earlier prototypes.** Layouts written by earlier column-group prototypes,
  including their temporary alignment builds, are not supported. They used
  different flags, manifest fields, reference fields, group IDs derived from
  member field IDs, and non-canonical group-object addresses. A reader of this
  layout refuses them instead of migrating or reinterpreting them. There is no
  in-place migration; rebuild such a dataset into a new table. Ungrouped legacy
  tables are unaffected.
- **Sticky layout.** Once a manifest carries the layout flag, every later
  version of that table is a column-group layout, including empty layouts and
  restore results. Downgrading to the ungrouped layout is refused.
- **No in-place plain conversion.** A plain ungrouped table is not converted to
  this layout by appending or regrouping. Create a grouped table, or overwrite
  an existing column-group table with explicit specs. A column-group table with
  an empty layout can be rebuilt by append or explicit overwrite.
- **Readers without support.** A reader or writer that does not recognize the
  layout flag must refuse the dataset. A manifest with group state but without
  the flag is invalid. Unknown feature bits at or above 30 are refused.
- **`#12148`.** The upstream placement policy must not coexist with this layout;
  see [Placement and Bases](#placement-and-bases).
- **Other boundaries.** Branch and clone (shallow or deep), staged transactions,
  `create_index_uncommitted`, caller-supplied new index UUIDs, and distributed
  cleanup are not supported for this layout. `is_dataset_root = true` bases are
  read-only compatible for existing root/global indices and are not write or
  relocation targets.
- **Provisional numbering.** Manifest field numbers 29–32, index fields 17–18
  and 4, `AddIndexSegment.column_group` 16, action tags 30–32, flag bit 29,
  `FLAG_UNKNOWN = 1 << 30`, and bits 27–28 are provisional pending maintainer
  allocation. Do not rely on them as a stable contract or describe the layout as
  stable until allocation and format review are complete. Debug builds enable
  the layout automatically; release builds require
  `LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST=1` to opt in and otherwise refuse
  manifests that carry the layout flag.

## Not Yet Stable

The following are known gaps before this layout can be declared stable:

- maintainer allocation and confirmation of the provisional field, flag, and
  action numbers;
- an explicit conversion or migration path for datasets created by earlier
  prototypes (by design, none is provided; rebuild them);
- write or migration support for `is_dataset_root = true` bases;
- branch and clone support, and staged transactions;
- `create_index_uncommitted` and caller-supplied new index UUIDs;
- distributed cleanup for datasets with column-group or base-scoped references;
- an in-place plain-to-grouped conversion and the `#12148` coexistence question.

The design rationale and review records are maintained outside this repository's
format documentation.

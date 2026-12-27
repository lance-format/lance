# Column-Group Manifest: Implementation Notes (Unstable)

!!! warning "Provisional"

    These notes describe the current implementation that accompanies the
    [format specification](column_group_manifest.md). They are not part of the
    stable format contract. Manifest field numbers, feature-flag bits, and
    transaction action tags are provisional pending maintainer allocation, and
    the layout is not frozen. Nothing here claims stability or release
    readiness.

    The design rationale and review records for the layout are maintained
    outside this repository's format documentation.

## State Recognition

A manifest is treated as a column-group table when it carries any group state:
`column_groups`, `max_column_group_id`, `column_manifests`,
`schema_directory`, or the paired layout flag. An empty layout (layout flag
plus a high-water mark, no definitions or references) is still a column-group
table and is not treated as an ungrouped table.

- `FLAG_COLUMN_GROUP_LAYOUT` (provisional bit 29) is the only recognition bit.
  It is paired in the reader and writer feature words and is sticky: derived
  versions, `ResetTable`, and restore keep it; removing every group leaves an
  empty layout rather than downgrading to the legacy layout.
- Debug builds always read and write the provisional layout. Release builds
  require `LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST=1` to opt in (mirroring
  the data-overlay flag); without it a release build refuses a manifest that
  carries the layout flag. The opt-in does not promise compatibility while the
  format is provisional.
- Earlier prototype feature flags are retired. Bit 27 is reserved for upstream
  `#12768` and bit 28 is an unassigned gap; both are refused by this build.
  This build does not misclassify a bare bit 27 (or bit 27 with the layout
  flag) as an earlier prototype.
- `ColumnGroupDefinition` is the single authority for group IDs, names,
  versions, members, and data bases. `ColumnManifestRef` is a pointer only; its
  reserved numbers 2 and 4 (the earlier prototype's `field_ids` and `base_id`)
  are neither written nor read. Group IDs come from the high-water allocator,
  not from the smallest member field ID.
- The group object's `indices` list is authoritative for index ownership.
  `ColumnManifestRef.has_indices` is a hint: the writer sets it to
  `Some(!indices.is_empty())`; `Some(false)` lets commit bookkeeping skip reading
  the object, while absence is read conservatively. The loader rejects a hint
  that disagrees with the object.
- Field metadata keys `lance.column_group` and `lance.column_group_version` are
  legacy hints and are never read for identity, membership, or placement. Some
  write paths may still stamp them on newly added fields; the commit split and
  readers ignore them.

## Write Gate

The gate applies to a table that already carries column-group state. It admits
or refuses each commit operation before build/apply; table creation and
ungrouped tables are not gated.

| Operation | Column-group table | Notes |
|---|---|---|
| `CompositeOperation` | Admitted | Action-based transaction; group invariants are enforced by apply, seal, and publish. |
| `Restore` | Admitted | Group-aware exception; restore performs its own validation. |
| `Append`, `Delete`, `Update`, `DataReplacement`, `DataOverlay`, `Rewrite`, `CreateIndex` | Admitted | Must not change schema or group definitions; apply, seal, and publish enforce placement, ownership, and digests. These operations conflict with concurrent group changes. |
| `UpdateConfig` | Admitted | Group state is untouched; `#12148` placement-policy rules apply. |
| `UpdateBases` | Admitted | Group actions validate that referenced bases are registered data-only bases. |
| `ReserveFragments`, `UpdateMemWalState` | Admitted | Do not touch group state. |
| `Merge`, `MergeDelta` | Refused (`NotSupported`) | Cannot express explicit definitions and base placement; use V2 schema and group actions. |
| `Project` | Refused (`NotSupported`) | Would change schema and group objects outside explicit group actions. |
| `Overwrite` | Refused at the legacy gate | Grouped overwrite is a reset plus V2 group actions with explicit specs. |
| `Clone` | Refused (`NotSupported`) | Branch/clone of grouped data is not supported. |
| Unknown operation | Refused (`NotSupported`) | A transaction from a newer version cannot be committed. |

Additional refusals on a column-group table:

- **Copy and branch operations.** Branch creation, branch reservation, shallow
  clone, deep clone, and resumable deep clone are refused, including for an
  empty layout.
- **Staged transactions.** All public staged-transaction entry points and
  staged action pushes are refused for column-group tables; legacy tables keep
  upstream staged behavior.
- **Uncommitted index builds.** `create_index_uncommitted` is refused because it
  bypasses the UUID, absent-target-directory, and digest guarantees new segments
  must satisfy.
- **Stripping group state.** `without_column_groups` refuses any grouped
  manifest, including an empty layout. Paths that serialize a manifest or pickle
  a dataset by stripping group state fail for a grouped table.
- **Automatic regrouping.** `WriteParams.regroup_column_groups = true` is
  refused on a grouped create, append, or overwrite. On an ungrouped table the
  flag is ignored and grouping is never activated implicitly.
- **Plain table inputs.** Explicit group specs are refused on an overwrite of an
  ungrouped table and on grouped column-add entry points when the table has no
  column groups. A plain table is not converted in place to the layout.
- **Whole-group deletion on a non-root base.** Dropping the last member of a
  group whose data lives on a non-root base is refused conservatively until the
  group object can be inspected and removed on that base. Dropping part of its
  fields, moving the group back to the root with an explicit regroup, or
  dropping an empty S2 group is allowed.
- **Cast.** Type-changing `alter_columns` on a grouped table is refused with a
  message that points to rename/nullability changes or a rewrite path. Rename,
  nullability, and metadata alterations use V2 field actions and keep group
  definitions unchanged.

### `#12148` placement policy

`table_metadata["lance.column_groups.placement"]` is the upstream `#12148`
column-group placement policy.

- A column-group manifest that carries the key fails closed on read. Group
  definitions are the only placement authority on this layout, so the key is
  rejected rather than interpreted.
- Creating the first group, adding or updating groups, moving groups, and
  restoring are refused when the resulting manifest would carry the key. A
  commit that sets the key in the same operation is also refused.
- On a legacy table the key is left to `#12148` and is not interpreted as
  definitions.
- Removing the key with `UpdateConfig` is allowed only on a table that is not
  currently a column-group table. Because a grouped table carrying the key
  cannot be opened, the key must be removed while the table is still on the
  legacy layout, before switching it to this layout.

## Group Actions, Allocator, and Replay

Group actions carry provisional tags in the `Action` oneof:
`AddColumnGroup = 30`, `UpdateColumnGroup = 31`, `DropColumnGroup = 32`.

- **Allocator.** The first allocated group ID is 0. Each allocation takes
  `max_column_group_id + 1` and advances the mark in the same commit. Exhausting
  the uint32 space is an error; IDs are never reused. Dropping a group,
  `ResetTable`, restore, and an empty layout keep the mark, and a manifest may
  never lower it. Restore sets the mark to the maximum of the current and target
  marks.
- **Read marks.** The read version contributes its `max_column_group_id` and
  the set of group IDs in its definitions. A `Ref::Committed` group ID must be
  at most the read mark, must name a definition the read version had, and must
  still be live at apply (a group ID from a concurrent drop is refused). A
  `Ref::Local` token must be minted by an earlier `AddColumnGroup` in the same
  operation and the group must not be dropped before use. Duplicate local tokens
  are rejected. Replay onto a newer version allocates fresh IDs and resolves
  local tokens against the newer state.
- **Apply checks.** `AddColumnGroup` checks members (live top-level, non-system,
  not in any group, non-empty, distinct), key uniqueness and pairing, and base
  registration/type. `UpdateColumnGroup` checks member add/remove rules, key
  rules, base/clear-base exclusivity, that the member list stays non-empty, and
  rejects a no-op (definition unchanged). `DropColumnGroup` rejects a group that
  still owns index segments or has remaining member data files in the resulting
  manifest; when group state is known to be complete, an empty committed group
  on a false base can be dropped.
- **Group objects at publish.** Apply is pure and writes no objects. It records
  definitions and placeholder references; publish computes each group object's
  canonical address, writes it if its content or data base changed, and fills
  `manifest_path`, `manifest_size`, and `has_indices`. A group whose previous
  reference lives on the same base and already has the same content address is
  reused. A direct write must supply the complete group state (definitions,
  references, high-water mark, and layout flags) and must leave a reference path
  empty or name the content address; an existing object is validated for size,
  hash, canonical form, and structure before the root is written. A failure
  before publication writes no root; objects created by that attempt and not
  published are reclaimed (see [Cleanup and Commit Artifacts](#cleanup-and-commit-artifacts)).
- **No-op handling.** `name_column_group` with the current key returns without
  committing. A move to the current base and an identity regroup plan likewise
  produce no version.

## Write Paths

### Create

A create uses the column-group layout when `WriteParams.column_groups` is
`Auto` or `Fixed(n)`, or when `column_group_specs` is non-empty.

- `Auto` derives a width from the schema: a power of two targeting about 16
  groups, narrowed when the average top-level column expands into many physical
  columns (leaf budget 256), and clamped to 8–128. `Fixed(n)` uses `n` columns
  per group. The width is persisted as `lance.column_groups.pack_size`.
- `Auto` and `Fixed(n)` create anonymous root groups over the groupable
  top-level columns in schema order. Blob and row-lineage fields stay ungrouped
  at the root. A schema with no groupable top-level field cannot be grouped this
  way.
- Explicit specs must cover each groupable top-level column exactly once;
  blob and row-lineage columns stay ungrouped and are not named by a spec.
  Each spec gives columns, optional `name` and `version` (both empty or both
  non-empty), and an optional `base_id` that must name a false base in
  `initial_bases`. A create with explicit specs may combine them with a mode;
  the mode then only decides whether a `pack_size` is persisted for routing.
- The writer emits one file per group when there is more than one group or a
  non-root group. A single root group is served by the normal all-column file;
  if that file also covers ungrouped fields it stays at the root and the group
  is an empty group. V1 and dictionary-typed creates use the single-file writer,
  so all groups must be root groups.
- A create persists its definitions even when it has no rows. Empty groups are
  materialized as empty objects; the first write fills them. There is no
  post-write regrouping pass.

### Overwrite

Overwriting a column-group table requires non-empty
`WriteParams.column_group_specs`.

- The specs are the complete new layout: every groupable top-level column must
  appear in exactly one spec, and blob or row-lineage columns stay ungrouped.
  Each base must already be registered on the dataset as a false base;
  `initial_bases` is rejected on overwrite.
- The commit is one V2 composite: `ResetTable`, field additions, config updates,
  `AddColumnGroup` actions, and new fragments and data files. Old definitions,
  references, fragments, and indices are cleared; the group-ID high-water mark,
  layout flag, config, base paths, and clustering state are retained. New groups
  get new IDs from the high-water mark. Old indices are cleared, not migrated.
- `ColumnGroupMode` is ignored on overwrite. `regroup_column_groups = true` is
  refused on a grouped overwrite.
- A plain table keeps upstream overwrite behavior and rejects group specs.

### Append, update, compaction, and merge-insert

- Once a table has persisted groups, the grouped writer writes one file per
  group per fragment to the group's definition base, plus root files for
  ungrouped, blob, and spilled row-lineage fields. The persisted definitions,
  IDs, and bases are authoritative; maintenance does not re-derive them.
- A write that cannot produce per-group files fails before writing data instead
  of falling back to one all-column file. Fallbacks refused on a grouped table
  include a preassigned output file name, explicit target/output bases, V1 data
  files, and dictionary-typed schemas.
- An empty layout with no definitions allows root appends of ungrouped files and
  keeps the empty layout and high-water mark. If schema sharding is enabled,
  uncovered top-level fields are refused even for an empty layout.
- Compaction, update, merge-insert, and repack keep group definitions and bases.
  They never split, merge, or drop groups automatically, and they never change a
  group's base; a plan that would produce a cross-group file, move a group's
  file to another base, or place ungrouped fields on a false base is refused.
  Explicit compaction output bases are refused on a grouped table; moving a
  group across bases is a separate explicit operation.
- Compaction consolidation may merge several files of one group within a
  fragment into one file. It is controlled by
  `CompactionOptions::max_data_files_per_column_group` (default 8) or the
  dataset key `lance.compaction.max_data_files_per_column_group` (`none`
  disables it). Writes never consolidate on their own, and a group with one file
  is not rewritten.
- A partial-schema merge-insert patch that updates a false-base group, or spans
  more than one root group, is refused. Full-schema merge-insert uses the
  grouped writer.
- A legacy or imported cross-group layout may be repaired by update or
  compaction when the affected fragments can be rewritten per group. If repair
  is impossible (for example V1 files, blob files on a false base, or no live
  repackable field), the operation fails closed with the fragment and reason.
  Normal maintenance on a clean layout publishes one version; repair may add a
  version.
- The 256-file-per-fragment limit is enforced when a layout is derived or
  changed (create, overwrite, explicit regroup). `add_columns` enforces the
  group-count limit. A persisted layout is honored by later writes even if it
  sits at the limit. Regroup checks its result against the limit and can merge
  groups; an oversized layout must be merged or reduced explicitly.

### `add_columns`

On a table carrying column-group state, `add_columns` commits one V2 composite:
new fields, group actions, and per-group files land atomically.

- Plain `add_columns` never fills an existing group. `Auto` (the default) puts
  all new top-level columns of the call into one new anonymous root group;
  `Fixed(n)` splits them, in order, into anonymous root groups of at most `n`
  columns; `Disabled` is refused because ungrouped new columns are not supported
  on a grouped table in this path.
- `add_columns_with_groups` (one spec) and `add_columns_with_group_specs`
  (several specs) place new columns in named groups. The spec modes are:
  - `Append`: the `(name, version)` key must exist; fields join that group
    without changing its ID, key, or base. An explicit base must match the
    existing base.
  - `Ensure`: append when the key exists, otherwise create the named group. A
    new group defaults to the root; an explicit base must be a registered false
    base.
  - `NewGeneration`: the key must not exist; a new named group is created with a
    new group ID. Old groups with other versions are untouched.
- Keyed modes require both name and version. Every new top-level column must be
  assigned to exactly one group; all specs commit atomically. A single spec may
  omit its column list, which then means all new top-level columns of the call.
- Existing groups and their data files are not rewritten. A call that only adds
  nested children under existing top-level fields creates no group; the children
  inherit their top-level parent's group.
- On an ungrouped table, `add_columns` keeps the legacy path and group-spec
  entry points are refused.
- The column-add path may still stamp the legacy `lance.column_group` and
  `lance.column_group_version` field metadata on new columns. The layout does
  not read those keys; group identity comes from the definitions and actions.

### Drop, rename, and alter

- `drop_columns` on a grouped table uses V2 actions. Dropping a non-last member
  updates the group; dropping the last member drops the group after dropping its
  owned indices. Dropping part of a group's fields is allowed; dropping a whole
  group on a non-root base is refused as described in [Write Gate](#write-gate).
  Removed fields leave the schema; a group action that only drops a group
  definition leaves its former members ungrouped.
- `drop_column_group(name, version)` drops every field of a named group as a
  metadata operation: the fields leave the schema, data files become unreachable
  from the new version and are reclaimed by cleanup, and other groups are
  untouched. It uses the same drop rules, including removing the group's owned
  indices first.
- `name_column_group(group_id, name, version)` changes only the definition's
  key. It rejects a key already used by another group and returns without a
  commit when the key is unchanged. It never rewrites a group object or moves
  data.
- Rename, nullability, and metadata alterations use V2 field actions and keep
  the group ID, members, and base. Type-changing casts are refused; a rewrite
  that reallocates field IDs must update groups explicitly.

### Explicit regroup

`Dataset::regroup_column_groups(request)` implements split, merge, rename, and
rebase as one explicit V2 composite. There is no automatic regroup or split.

- A `RegroupColumnGroupsRequest` names non-empty, unique, existing
  `source_groups` and a list of result groups. Each result group lists its
  `columns` (a top-level field name list), an optional `retain` source group
  ID, optional `name`/`version`, and optional base changes (`base_id` or
  `clear_base`).
- The result groups must partition the union of the source groups' member
  fields exactly; they may not include fields outside the sources. Each source
  is retained at most once, a retained group must keep at least one of its own
  current fields, and an unretained source is dropped. Unspecified retention,
  width-based packing, and derived names are not inferred.
- A new group defaults to the root and gets a new group ID; a retained group
  keeps its ID. A result group that merges fields from multiple sources must
  state its base explicitly; a retained group keeps its base unless the request
  changes it; every base must be registered and data-only, and blob fields stay
  at the root.
- Fragments whose files are not already one file per result group on the result
  base are rewritten without moving rows (fragment IDs, row addresses,
  deletions, overlays, and index coverage are preserved). Identity plans return
  `None` without committing. A rejected or failed plan publishes no version.
- Group-owned indices are checked before anything is written: an index's owner
  group must be uniquely retained, all of its dependency top-level fields must
  remain in that retained group, and the owner's base must not change. Root and
  global indices are untouched. Otherwise the request is refused; drop or
  rebuild the index first.
- A plain table has no groups to regroup and is refused.

### Move a group across bases

`move_column_group(name, version, target_base)` relocates a group's data and its
co-located group-owned indices in two idempotent commits.

- The target must be a registered `is_dataset_root = false` base; true and
  unregistered bases are refused. A root group may move to a false base.
- The data commit tombstones the old bindings and adds the group's files on the
  target base, then updates the definition's base in one V2 composite. Blob or
  spilled row-lineage groups cannot move. Legacy V1 cross-group files, files
  containing fields from other groups, and files with unknown live fields are
  refused.
- A second commit relocates co-located group-owned indices with the same UUID,
  owner, and content digest; only the base and file materialization change.
  Explicit fast indices and root/global indices stay where they are. If there is
  no co-located index, only the data commit is made.
- Re-running the operation converges: after the data commit, only the index
  relocation remains; after both, it is a no-op. Old objects remain for older
  versions and are reclaimed by cleanup.
- A plan whose data actions exceed the per-move action limit (4096 actions) is
  rejected before writing.

## Index Ownership and Maintenance

- `create_index` (no base and no owner argument) always records a root/global
  segment (`column_group_id` absent), even when the indexed fields belong to a
  group. It does not co-locate automatically.
- `create_index_on_base` (or a base-pinned builder) computes ownership from the
  complete dependency set, including key, covering, plugin, and nested
  top-level fields. If the complete set belongs to exactly one group, including
  a root group, the segment is owned by that group; if it spans groups or
  includes an ungrouped or unresolved dependency, ownership is root/global
  without rejecting the build.
- `CreateIndexBuilder::column_group_id(Some(g))` and `create_group_index`
  require the complete dependency set to belong to `g`; otherwise the build is
  refused. `column_group_id(None)` forces root/global ownership. Group-owned
  index files may be placed on the group's data base or on another registered
  false base (explicit fast placement); ownership is unchanged. A true base is
  rejected.
- `move_index_to_base` relocates an index to a registered false base with the
  same UUID and digest, preserving ownership; `move_index_to_root` moves a
  root/global index or a root group's index back to the root. A non-root group's
  index cannot be moved to the root. Digest-less legacy or imported segments
  cannot be relocated.
- `AddIndexSegment.column_group` (field 16) assigns ownership on the action
  path: absent means root/global; present requires every keyed and carried field
  to belong to the group, and a non-root group names its data base explicitly.
  New segments are checked for complete dependency ownership and digest rules.
- `AdjustIndexCoverage` reuses the UUID for a coverage-only change and preserves
  owner, base, files, and digest; `RemoveIndexSegment` and `DropIndex` remove
  segments (and drop a logical index's group-owned segments with it). Rebuilt
  segments inherit the logical index's owner and base and use a new UUID with
  new digests.
- New segments in the column-group layout, root/global and group-owned, carry a
  complete `files` list, a 32-byte digest per file, and a matching
  `content_digest` computed as specified in the format page (which includes test
  vectors). New builds use
  server-generated UUIDs and require the target `(base, uuid)` directory not to
  exist. Caller-supplied new UUIDs, `create_index_uncommitted`, and distributed
  caller-UUID builds are refused. Caller-supplied UUIDs on an ungrouped table
  keep upstream behavior.
- A relocation target may already hold part or all of the same content from an
  interrupted attempt. Existing objects are checked against the expected file
  set and digest, missing expected files are written, and mismatched or
  unexpected objects are refused.
- Duplicate segment UUIDs across the root index section and group objects fail
  closed on read and are rejected on write/seal. Imported or external segments
  are root/global only, may be digest-less, and remain read-only until rebuilt;
  a digest-less segment may receive coverage-only adjustments but cannot be
  relocated or overwritten.
- The data commit that starts a group move from the root to a false base can
  leave a co-located group-owned segment of a root group at `base_id = None`
  until the index-relocation commit. Publish and the loader accept this
  transient state; the root index section holds no copy, and the final state
  must move the segment to the target base.
- Index discovery merges the root index section with group-owned segments from
  loaded group objects. A projection or lazy read loads the group objects needed
  for its columns. The group object's index list is the authority; the
  `has_indices` hint only avoids unnecessary reads.
- Raw V2 action construction is an internal/trusted boundary. Apply cannot prove
  that a raw action's new UUID came from the server, so callers that hand-build
  actions must follow the same UUID, directory, and digest rules as public
  builders. Commit and seal still enforce current-manifest UUID uniqueness,
  ownership, base, digest, relocation, and object checks.

## Schema Sharding and Nested Fields

- `lance.column_groups.shard_schema = true` makes the next commit omit the root
  `fields` list and write an ordered `schema_directory` of top-level
  `(name, id)` pairs. Each group object carries `ColumnManifest.fields` for its
  members and descendants. Dictionary-encoded schemas keep the unsharded layout.
- Sharding requires every top-level field to belong to a group and fails if any
  top-level field is ungrouped. This includes all-null or empty columns: a
  sharded layout needs an explicit group for them (a group can be empty).
- Create width modes and create specs leave blob and row-lineage fields
  ungrouped and reject them as members, so a schema containing such fields
  cannot satisfy sharding coverage through those create paths; keep sharding
  off for such a schema.
- `schema_directory` entries must match the group fields' names and IDs; a
  missing or mismatched entry fails reassembly. Adding columns, dropping
  columns, and compaction keep the sharded layout and rebuild the directory and
  group field lists from the schema.
- Group membership is always by top-level field. A group that owns a struct or
  list carries its field definitions in its group object even when the root
  keeps the full schema, so leaf column IDs in files can be mapped back to the
  top-level owner. A flat group in an unsharded layout may keep `fields` empty.
- For a sharded dataset, projection-scoped and lazy reads resolve names through
  `schema_directory` and assemble only the projected fields; full opens rebuild
  the complete schema.

## Read Paths and Caching

| API | Behavior |
|---|---|
| `Dataset::open` | Loads every group and reassembles the complete manifest. Eager open remains the default. |
| `ProjectedDataset::open(uri, columns)` | Loads only groups intersecting `columns`; read-only. |
| `LazyDataset::open(uri)` | Reads the root manifest and loads groups per scan. |
| `Dataset::open_lazy(uri)` | Convenience wrapper for `LazyDataset::open`. |
| `DatasetBuilder::load_lazy()` | Configurable root-only open (version, session, options, branches). |
| `DatasetBuilder::load_projected(columns)` | Configurable projection-scoped open. |
| `LazyDataset::scan_with_filter` / `ProjectedDataset::scan_with_filter` | Filter columns must be part of the scan projection. |

- Projection-scoped scans narrow the schema to the requested columns. A filter
  on any other column fails during planning rather than reading absent files as
  nulls.
- Group objects are cached by data base and content address. Version-keyed
  manifest caches store only complete manifests; a partial manifest from a
  projected read is never inserted there.
- A projected read only needs the root manifest and one or more group objects.
  Group objects dominate projected-open cost when a group has many small files;
  schema sharding moves field definitions out of the root and into group
  objects, reducing the root manifest size while leaving total schema bytes
  similar.

## Index Artifacts and Version Diffs

- `Dataset::index_artifacts(version)` returns a read-only `IndexArtifacts`
  listing (`schema_version = 1`): dataset identity and layout, registered bases,
  groups and ungrouped fields, logical indices with owner/base/fields/digests,
  segments with files and coverage, system indices, and warnings. It reads
  persisted manifests and group objects, not index file contents; it does not
  write, pin versions, call index loading/coverage inference, or execute
  prewarming.
- `Dataset::index_artifact_diff(from, to)` compares two listings by segment
  UUID. Entries are reported as added, removed, changed, unchanged, or rebuilt,
  with `group_changes` and warnings. Change kinds are `relocation` (same digest
  and owner, with a base or file-materialization change; a change that also
  updates metadata is still classified as relocation with a note so it
  prewarms at the new location), `owner_changed` (same content, new owner),
  `coverage_only` (files/digest/owner/base unchanged, coverage changed),
  `metadata_only`, and `unknown` (insufficient digest information).
- `IndexArtifactDiff::prewarm_plan()` maps changes to prewarm actions:
  added/rebuilt, relocation, owner change, and `unknown` need prewarming;
  `coverage_only` and `metadata_only` do not; unchanged keeps and removed
  invalidates. `IndexArtifacts::cache_keys()` emits file cache keys with dataset
  identity, logical name, segment UUID, relative path, size, and digest; base is
  excluded so a relocation keeps the same keys.
- Listings include `warnings` for an ungrouped legacy layout, an intermediate
  placement between a group move's data and index commits (when detectable),
  hidden-lineage residual files (a false-base data file holding only hidden
  row-lineage slots), and digest unavailability. `fast_role` is always `None`;
  object existence is not probed.
- A column-group dataset with duplicate segment UUIDs or earlier prototype
  layouts fails the listing. On an ungrouped table, duplicates keep upstream
  behavior. Bindings expose the listing and diff as Python dictionaries or Java
  JSON strings; the JSON shape is provisional while the layout is unfrozen.
- There is no persistent ETag or cache-invalidation API and no prewarm execution
  entry point in this implementation.

## Restore

Restore on a column-group table is group-aware and keeps the layout sticky:

- Restoring to a pre-group version publishes a column-group layout with no
  definitions or references, the retained high-water mark, and the paired
  layout flag. The target's schema, data, root indices, and other fields are
  restored; no group objects are written. The target version itself remains
  readable as an ungrouped version.
- Restoring to a column-group version restores the target's definitions,
  references, group objects, group-owned indices, root indices, and base paths.
  The high-water mark is the maximum of the current and target marks and never
  decreases. Root `Manifest.indices` contains only global segments; group-owned
  indices stay in their group objects.
- Restoring to an intermediate state where the definition base has changed but
  a co-located index has not yet been relocated restores that state as-is; a
  later move retry can converge it.
- Restore refuses an earlier prototype target, a target with missing, corrupt,
  or misaddressed group objects, an unregistered base, and a pre-group target
  that carries `is_dataset_root = true` data, deletion, overlay, blob, or
  row-lineage state. If the current table uses non-reusable field IDs and the
  target lacks `max_allocated_field_id`, restore follows the upstream rule and
  is refused.
- A target carrying the `#12148` placement policy while the result is a
  column-group layout is refused. A failure during restore publishes no version
  and leaves the current state intact.
- Restore loads group objects from the target's bases and validates content
  addressing, definitions, membership, ownership, and base rules before
  publishing.

## Cleanup and Commit Artifacts

- Cleanup is versioned and per base. Each inspected manifest contributes
  references from its own state, including its own `base_paths`: data files,
  deletion and transaction files, group objects per base, group-owned index
  directories per base, and root/global index directories. A base-scoped
  reference key includes its base so equal paths on different bases do not
  collide.
- Data-only bases use their root layout (`<base>/_column_manifests/...` for
  group objects and `<base>/<uuid>/...` for index directories). Dataset-root and
  `is_dataset_root = true` bases are protected or skipped. References from
  versions that recorded a base no longer in the current manifest are still
  honored.
- Only verified expired references not retained by any protected version, tag,
  or branch are deleted. Unreferenced objects younger than the unverified
  retention threshold (seven days by default) are kept; aged unreferenced
  objects are eligible after reference checks, and `delete_unverified`
  explicitly admits recent unreferenced objects. Unreferenced index directories
  follow the same rules. Cleanup does not blindly delete everything under
  `_column_manifests/`.
- A referenced group object that is missing or unreadable while inspecting a
  retained, tagged, or protected version fails the cleanup with no deletions.
  A missing object of an expired version is recorded as incomplete evidence;
  incomplete base evidence holds unverified objects on that base unless
  `delete_unverified` is explicitly requested.
- Distributed cleanup refuses datasets with column-group state or data-only
  base references, because the distributed scan/reduce protocol does not
  transport group and base references. Use single-node cleanup.
- Removal counts include `RemovalStats.column_manifests_removed`. Explain mode
  reports candidates; execute mode re-evaluates references before deleting.
- Commit artifacts are tracked per base. A failed or unpublished attempt
  reclaims only objects it created and found absent before writing, only when
  the result is known to be unpublished; ambiguous outcomes are not reclaimed.
  Pre-existing, retained, tagged, and concurrently written content-addressed
  objects are left for normal cleanup. Object writes are content-addressed and
  retries are idempotent; cleanup relies on reference checks and age rules
  rather than leases or conditional writes.

## Python and Java Entry Points

### Python

- `write_dataset(..., column_groups="auto" | "disabled" | <positive int>)`
  forwards the create mode; `column_group_specs` supplies explicit create or
  grouped-overwrite specs; `initial_bases` registers create-time bases.
- `write_dataset(..., regroup_column_groups=True)` is refused on grouped writes
  and ignored on plain writes.
- `LanceDataset.add_columns_with_groups` and `add_columns_with_group_specs`
  accept explicit specs and `base_id`; the spec modes are
  `NewGeneration`/`Append`/`Ensure`.
- `LanceDataset.list_column_groups()`, `drop_column_group(name, version)`,
  `name_column_group(group_id, name, version)`, and
  `move_column_group(name, version, target_base)` expose lifecycle operations.
- `LanceDataset.regroup_column_groups(request)` accepts a
  `RegroupColumnGroupsRequest` (or mapping) and returns `None` or
  `{"fragments", "files_added", "files_removed"}`.
- `create_index` / `create_scalar_index` accept `base_id` and
  `column_group_id` (default automatic; explicit `None` forces global; an
  integer requires that group). `create_group_index(group_id, column,
  index_type, ...)` creates a group-owned index. `move_index_to_base` and
  `move_index_to_root` relocate an index with the same UUID and digest.
- `Dataset.index_artifacts(version=None)` and
  `Dataset.index_artifact_diff(from_version, to_version)` return dictionaries.
- `list_indices()` exposes `column_group_id`, `content_digest`, and `files` with
  per-file digests. `create_index_uncommitted` is refused on grouped tables.
- Pickling or serializing a grouped dataset through the manifest-stripping path
  fails; it is supported for ungrouped tables only. Debug builds enable the
  layout automatically; release builds require
  `LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST=1`.

### Java

- `WriteParams.withColumnGroupSpecs` / `WriteDatasetBuilder.columnGroupSpecs`
  pass explicit specs for grouped create and overwrite; `ColumnGroupMode` and
  `regroupColumnGroups(boolean)` keep the same create-only and legacy-flag
  behavior as Python.
- `Dataset.regroupColumnGroups(RegroupColumnGroupsRequest)` takes an explicit
  request.
- `IndexOptions.withColumnGroupId(int)` and `withGlobalOwnership()` select
  ownership; `Dataset.createGroupIndex`, `moveIndexToBase`, and
  `moveIndexToRoot` expose the ownership APIs. `Index` and `IndexFile` expose
  owner, base, and digest.
- `Dataset.listColumnGroups`, `dropColumnGroup`, `nameColumnGroup`, and
  `moveColumnGroup` expose lifecycle operations.
- `Dataset.indexArtifactsJson(Optional<Long>)` and
  `Dataset.indexArtifactDiffJson(long, long)` return the JSON documents; the
  shape is provisional.
- `ColumnGroupMode` is create-only. A grouped overwrite requires explicit specs
  and ignores the mode; a plain overwrite keeps upstream behavior.

## Defaults and Current Limits

- Eager open remains the default. `Dataset` exposes synchronous manifest
  accessors; root-only and projection-scoped views are explicit APIs.
- The grouped writer emits per-group files when the persisted layout requires
  it; there is no automatic post-write regrouping. Layout changes require an
  explicit regroup request.
- A plain ungrouped table is not converted to the grouped layout in place.
  Create a grouped table, or overwrite an existing grouped table with explicit
  specs; a grouped table with no groups can be repopulated by append or explicit
  overwrite.
- `lance.column_groups.pack_size` configures create-time grouping; it does not
  derive or change groups on an existing or empty layout. Schema sharding
  requires complete group coverage.
- A whole-group drop on a non-root base, type-changing casts, partial-schema
  merge-insert patches on false-base or cross-group targets, and compaction or
  repack output-base changes are refused; they need an explicit rewrite, move,
  or regroup.
- Branch and clone, staged transactions, `create_index_uncommitted`,
  caller-supplied new index UUIDs, distributed cleanup, and writes to
  `is_dataset_root = true` bases are not supported.
- `#12148` placement policy coexistence remains an external question; this
  layout fails closed when the policy key is present.
- Earlier prototype layouts are not readable and are not migrated.
- The index-artifacts JSON shape is provisional; `fast_role` is always `None`,
  object existence is not probed, and there is no prewarm execution or
  persistent ETag/cache API.
- No test counts or verification evidence are recorded on this page. Evidence
  for the provisional implementation is maintained outside the repository's
  format documentation.

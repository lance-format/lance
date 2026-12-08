# Clustering Metadata

Clustering metadata lets providers persist their configuration and record which
clustering definition was used to organize a fragment or index segment.

## What Lance Stores

### Table Configuration

A table can retain multiple clustering definitions. Different fragments and
index segments can reference different definitions.

`Manifest.clustering` is a repeated list of immutable definitions. Each contains:

- `id`: a unique, non-zero table-local ID, not a position in the list.
- `columns`: the ordered, non-empty list of distinct clustering column field IDs.
- `provider`: a unique, non-empty, case-sensitive identifier for the clustering
  implementation, for example `com.example.zorder`.
- `version`: a non-zero version assigned by the provider to these layout rules.

The ID identifies the whole definition, including its provider and version.

`Manifest.max_clustering_id` records the highest ID ever allocated in this
lineage, or 0 before the first allocation. A new definition gets
`max_clustering_id + 1`, starting at 1, and updates the value in the same commit.
Allocate against the latest manifest on each commit attempt. Removing definitions
or restoring an older snapshot must not lower the value or make IDs reusable.
Every definition's ID must be at most this value; `2^32 - 1` exhausts the ID space.

Providers may store extra information in `Manifest.table_metadata`, using keys
such as `<provider>.<clustering_id>.<key>`. Each provider defines its keys and values.

### Fragment and Index Segment Information

Each fragment and index segment may set `clustering_id` to a definition in the
same manifest.

Providers can store extra per-object information in the generic metadata maps. See
[Fragment Metadata](index.md#fragment-metadata) and
[Index Segment Metadata](../index/index.md#index-segment-metadata) for their
definitions and maintenance rules.

## Reader and Writer Compatibility

Set `FLAG_OBJECT_METADATA` (`1 << 17`) in a snapshot's `writer_feature_flags`
if it contains any of the following:

- Table clustering definitions or a nonzero `max_clustering_id`.
- Fragment clustering IDs, including records in a fragment metadata tree.
- Index segment clustering IDs, including records in the index section.

This prevents older writers from dropping information they do not understand.
No clustering reader flag is required: readers can ignore clustering metadata
and use valid statistics and index coverage for pruning. Nonempty generic metadata
maps require the same flag; see
[Fragment Metadata](index.md#fragment-metadata) and
[Index Segment Metadata](../index/index.md#index-segment-metadata).

## Enforced Clustering Providers

A snapshot with active enforced providers sets both `FLAG_OBJECT_METADATA`
(`1 << 17`) and `FLAG_ENFORCED_CLUSTERING` (`1 << 28`) in
`Manifest.writer_feature_flags`. Its `Manifest.table_metadata` entry
`lance.clustering.enforced` is a JSON array of distinct nonzero unsigned
32-bit clustering IDs. The array must be nonempty. Each ID must resolve to
exactly one valid definition in `Manifest.clustering`. Other definitions remain
available as passive clustering metadata.

The enforced bit, active list, and required provider configuration must be
published together. A snapshot with an enforced bit but no valid active list,
an active list or reserved enforced-provider configuration without both writer
bits, or invalid provider configuration is invalid. A provider configuration
reserved for active use must identify an active definition.

Before publishing a mutation, a writer must validate the current commit parent
and the proposed manifest. It must support every active `(provider, version)`
in either snapshot and enforce their operation, evolution, and data invariants.
Missing, invalid, and unsupported metadata must cause the mutation to fail.
This applies to detached commits and to every commit attempt, including after
rebasing or retrying against a new parent. Older writers must refuse a mutation
if they do not support the enforced bit. Before enabling this feature, all
writers that can publish to the dataset must enforce writer feature flags.

Readers may ignore enforced-provider metadata and read data using the standard
[base path](layout.md#base-path-system) rules. This capability does not require
a reader feature bit.

## Enforced Identity Clustering Provider

The `lance.clustering.identity` provider at version `1` binds one top-level,
non-Blob scalar field by its field ID. The definition's `columns` contains just
that ID. Version 1 supports `Utf8`, `Int32`, and `Int64`. Each snapshot may
have at most one active identity v1 definition.

### Table Configuration and Evolution

`Manifest.table_metadata["lance.clustering.identity"]` stores a JSON object
reserved for active identity v1. It contains these members:

- `clustering_id` is required. It identifies the active identity v1 definition
  and must appear in `lance.clustering.enforced`.
- `routes` maps canonical key strings to distinct nonzero unsigned 32-bit base
  IDs registered in `Manifest.base_paths`. It defaults to an empty map when
  omitted.
- `allow_unrouted_values` is a Boolean that defaults to `false`. When false,
  keys absent from `routes` are rejected. An empty route map requires this
  field to be true.

Unknown configuration members and duplicate JSON member names in the
configuration or route map are invalid.
A canonical `Utf8` key is the exact string, without normalization. A canonical
integer key is `0`, or a nonzero sequence of ASCII decimal digits with no
leading zero, optionally preceded by a minus sign. Its value must be in range
for the bound field type. A null key is invalid.

Activate identity v1 on an empty V2 dataset with no fragments. Activation must
be a single non-detached commit containing the definition, active ID,
configuration, and writer bits. Once active, the identity ID, definition,
field ID, field type, and `allow_unrouted_values` are immutable. Version 1
does not allow deactivation or replacement of the active identity definition.

`UpdateConfig` may add a route for a previously unmapped value. Existing
routes and their base definitions must be preserved, and new targets must be
registered and unused by other routes. A route addition changes the inherited
destination for subsequent writes. Existing data files retain their recorded
locations. A writer rebasing staged output must revalidate the applicable
placement against the new parent and replan any output whose required
destination changes before publishing it.

### Fragment Invariant and File Placement

Every committed fragment sets `clustering_id` to the active identity definition
and stores its canonical key in
`Fragment.metadata["lance.clustering.identity.value"]`. Every physical row,
including soft-deleted rows, has that non-null value in the bound field.
Admission is independent of placement. An explicit destination cannot admit
a key that the identity configuration rejects.

For each newly written data file, a row append or row rewrite resolves its
destination in this order:

1. An explicit **primary** placement uses the dataset root and leaves
   `DataFile.base_id` absent. An explicit **registered base** placement uses the
   specified registered ID and records it as `DataFile.base_id`.
2. An **inherited** placement uses the row key's registered route when present.
3. If there is no route and unrouted keys are allowed, inherited placement uses
   primary storage.

The absence of a column-group placement assignment means inherit. An explicit
primary assignment overrides the row route even though the final data file
also omits `DataFile.base_id`. Columns written together must resolve to the
same destination. If they resolve to different destinations, write separate
files or reject the incompatible file group. This precedence does not specify
a column-group policy encoding.

A one-off column repack uses its explicitly requested file destinations and
does not set placement for later writes. Readers resolve existing locations
from the data files' recorded `base_id` values. Commit validation must check
the key invariant and the applicable destinations of newly written files.
A fragment may contain files with different base IDs, and the row key does not
imply the locations of files already in the snapshot.

### Supported Operations

Version 1 operates on V2 data files and supports the following mutations:

- `Append` publishes verified single-key fragments with the active identity ID.
- Each `Rewrite` group replaces source fragments of one key with fragments of
  that same key. Verify newly written fragment labels and key values before
  publication.
- `DataReplacement` may replace column files if it preserves the bound key
  values at the same physical row offsets and preserves fragment clustering
  metadata. A `data_change: false` marker alone does not establish key
  preservation.
- `Merge` may add columns to existing fragments. Each supplied post-image
  must identify a distinct existing fragment and preserve its physical rows,
  bound key values, and fragment clustering metadata. It must not change an
  overlay of the key field or introduce a fragment.
- `Delete` may remove rows or fragments. `CreateIndex` and `ReserveFragments`
  preserve the identity invariant. `UpdateBases` may register new bases.
  `UpdateConfig` may extend routes as described above.

Version 1 rejects other mutations to an enforced snapshot, including operations
that update row values, overwrite or restore a snapshot, derive a new
dataset by cloning it, or publish a composite transaction. MemWAL is unsupported. Blob v2 columns cannot be written
to non-primary bases by the v1 row write path.

### Scan Planning and Prefiltering

Readers must verify all of the following in the selected snapshot before
using identity v1 metadata to prune a fragment:

1. Both writer bits are present, and the active-ID list is valid.
2. Exactly one active definition is recognized as identity v1, binds a
   supported field, and has matching, valid identity configuration.
3. The candidate is the selected snapshot's authoritative fragment record.
   A caller-supplied record must match that record. A missing fragment ID or
   differing record cannot supply a trusted label.
4. The fragment's `clustering_id` matches the active identity definition.
   Its key label is canonical for the bound field type and admitted by the
   configured routes or unrouted-key policy.

The reader must keep the fragment as an identity-pruning candidate if any
check fails. An unrelated active provider whose definition is present but
whose rules a reader does not implement does not invalidate a verified
identity definition. Identity pruning never derives a key from a file path
or `base_id`.

Using the verified key, a reader may exclude a fragment if the row predicate
cannot evaluate to true for that key. Identity compares `Utf8` by byte order
and integers by signed order. Apply a predicate to the label only when its
filter semantics agree with that comparison, including type conversions.
Equality, inequality, `IN`, inclusive `BETWEEN`, and ordered comparisons can
yield bounds. For `AND`, one impossible term is sufficient to exclude a
fragment. For `OR`, every term must be impossible. If an exclusion cannot be
proven, keep the fragment. Apply the original row predicate on the selected
fragments. Intersect the resulting scope with other proven bounds such as a
[zone map](../index/scalar/zonemap.md) or `_rowaddr` selection.

For vector and full-text search, identity pruning may reduce the search scope
for prefiltering. Postfiltering ranks the original search scope before
applying the filter.

### Legacy Column-Level Hints

`Field.unenforced_clustering_key_position` and `Field.unenforced_clustering_key`
are **legacy column-level hints**. Keep their existing rules. Do not remove them
or change them to match the new configuration.

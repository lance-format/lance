# Indices in Lance

Lance treats indices as independent, redundant data structures layered on top of table row identifiers. This keeps the file format free of built-in search structures and lets index formats evolve independently from the table layout.

Lance supports three main categories of indices to accelerate data access: scalar
indices, vector indices, and system indices.

**Scalar indices** accelerate queries on scalar data types such as integers, timestamps,
and strings. This includes primary skipping structures such as [zone maps](scalar/zonemap.md)
as well as secondary structures such as [B-trees](scalar/btree.md), [bitmap indices](scalar/bitmap.md),
and [full-text search indices](scalar/fts.md). They typically accept predicates such as equality,
range, set-membership, or token matches and return matching row identifiers.

<figure markdown="span">
  ![](./scalar_index.drawio.svg)
</figure>

**[Vector indices](./vector/index.md)** are specialized for approximate nearest neighbor search on
high-dimensional embeddings. Examples include IVF-based layouts and HNSW graphs. Instead of scalar
predicates, vector indices receive a query vector and return row identifiers plus distance scores.

**System indices** are auxiliary structures that support internal table maintenance and row-identifier
resolution. They are not queried directly by end users. Examples include the [Fragment Reuse Index](system/frag_reuse.md),
which supports efficient remapping after compaction.

## Design

Lance indices are designed with the following design choices in mind:

1. **Indices are loaded on demand**: A dataset can be loaded and read without loading any indices.
   Indices are only loaded when a query can benefit from them.
   This design minimizes memory usage and speeds up dataset opening time.
2. **Indices can be loaded progressively**: indices are designed so that only the necessary parts
   are loaded into memory during query execution. For example, when querying a B-tree index,
   it loads a small page table to figure out which pages of the index to load for the given query,
   and then only loads those pages to perform the indexed search. This amortizes the cost of
   cold index queries, since each query only needs to load a small portion of the index.
3. **Indices can be coalesced to larger units than fragments.** Indices are much smaller than
   data files, so it is efficient to coalesce index segments to cover multiple fragments.
   This reduces the number of index files that need to be opened during query execution and
   then number of unique index data structures that need to be queried.
4. **Index files are immutable once written, similar to data files.** They can be modified only
   by creating new files. This means they can be safely cached in memory or on disk without
   worrying about consistency issues.

## Basic Concepts

An index in Lance is defined over a specific column (or multiple columns) of a dataset.
It is identified by its name.

An index is made up of multiple **index segments**, identified by their unique UUIDs.
Each segment is an independent, self-contained index covering a subset of the data.

Each index segment covers a disjoint subset of fragments in the dataset. The segments must cover
all rows in the fragments they cover, with one exception: if a fragment has delete markers at the time
of index creation, the index segment is allowed to not contain the deleted rows. The fragments an index
covers are the committed fragment IDs recorded in the `fragment_bitmap` field.

Index segments together **do not** need to cover all fragments. This means an index isn't required to
be fully up-to-date. When this happens, engines can split their queries into indexed and unindexed
subplans and merge the results.

<figure markdown="span">
  ![](./starter-example.drawio.svg)
  <figcaption>Abstract layout of a typical dataset, with three fragments and two indices.
  </figcaption>
</figure>

Consider the example dataset in the figure above:

- The dataset contains three fragments with ids 0, 1, 2. Fragment 1 has 10 deleted rows, indicated
  by the deletion file.
- There is an index called "id_idx", which has two segments: one covering fragments 0 and another covering
  fragment 1. Fragment 2 is not covered by the index. Queries using this index will need to query both
  segments and then scan fragment 2 directly. Additionally, when querying the segment covering fragment 1,
  the engine will need to filter out the 10 deleted rows.
- There is another index called "vec_idx", which has a single segment covering all three fragments.
  Because it covers all fragments, queries using this index do not need to scan any fragments directly.
  They do, however, need to filter out the 10 deleted rows from fragment 1.

## Index Storage

The content of each index is stored at the `_indices/{UUID}` directory under the [base path](../table/layout.md#base-path-system).
We call this location the **index directory**.
The actual content stored in the index directory depends on the index type. These can be
arbitrary files defined by the index implementation. However, often they are made up of
Lance files containing the index data structures. This allows reuse of the existing Lance
file format code for reading and writing index data.

## Creating and Updating Index Segments

Index segments are created and updated through a transactional process:

1. **Build the index data**: Read the relevant column data from the fragments to be indexed
   and construct the index data structures. Write these to files in a new `_indices/{UUID}`
   directory, where `{UUID}` is a newly generated unique identifier.

2. **Prepare the metadata**: Create an `IndexMetadata` message with:
   - `uuid`: The newly generated UUID
   - `name`: The index name (must match existing segments if adding to an existing index)
   - `fields`: The columns the index is keyed on, in key order.
   - `covering_fields`: An independent declaration of the columns whose values the index carries,
     letting a query that only projects those columns be answered without a fragment take. A field
     may appear in both lists when the index carries a value it is also keyed on. Empty for an index
     that carries no extra columns. Declaring a column here does not by itself make it servable --
     see [Serving carried columns](#serving-carried-columns).
   - `fragment_bitmap`: The committed fragment IDs covered by this segment
   - `local_fragment_aliases`: fragment IDs referenced by the segment's files, mapped
     to committed fragment IDs. An empty map means no mapping
     (see [Local fragment aliases](#local-fragment-aliases)).
   - `index_details`: Index-specific configuration and parameters
   - `version`: The format version of this index type
   - `index_feature_flags`: The capabilities a client needs to use this segment that are
     independent of its version.
   - `minor_version`: The segment's [minor version](#minor-version) within `version`
   - See the full protobuf definition in [table.proto](https://github.com/lance-format/lance/blob/main/protos/table.proto).

3. **Commit the transaction**: Write a new manifest that includes the new index segment
   in its `IndexSection`. This is done atomically using the same transaction mechanism
   as data writes.

When updating a column in place (without deleting the row), the engine must remove the
affected fragment IDs from the `fragment_bitmap` field of any index segment whose `fields`
or `covering_fields` include that column. This marks those fragments as needing re-indexing
without invalidating the entire segment and prevents invalid data from being read from the
index.

The update rule above and the overlay exclusion in
[Handling deleted and invalidated rows](#handling-deleted-and-invalidated-rows) treat a changed
field as affecting an index dependency when the two fields are the same or either is nested in
the other. Thus changing `s.a` affects a segment that depends on `s`, and changing `s` affects a
segment that depends on `s.a`.

### Removed and replaced fields

A manifest that removes a field from the schema also removes every index segment whose
dependency set, the union of `fields` and `covering_fields`, contains the id of the removed
field or of any field that the removed field is nested in. The removal happens in the same
manifest as the schema change. Dropping a field removes its nested fields too. Removing `s.b`
leaves a segment keyed on `s.a` in place, because neither field is nested in the other. A type
replacement removes the old field and adds one with a new id (see
[Schema Evolution](../table/schema.md#schema-evolution)), so the rule applies to the old field.
A writer may instead refuse the schema change, for example a cast of a column that an index
depends on. The rule does not apply to the system indices, the
[Fragment Reuse Index](system/frag_reuse.md) and the [MemWAL Index](system/mem_wal.md),
which hold table state instead of field values.

The removal keeps a segment from serving old values for a reused id, either the id of a removed
field that a writer gives to a new field (see
[Field ID Assignment](../table/schema.md#field-id-assignment)) or the id of a struct after a new
child replaces a removed one.

## Index Compatibility

Before using an index segment, engines must verify they support it:

1. **Check the index type**: The `index_details` field contains a protobuf `Any` message
   whose type URL identifies the index type (e.g., B-tree, IVF, HNSW). If the engine
   does not recognize the type, it should skip this index segment.

2. **Check the version**: The `version` field in `IndexMetadata` indicates the format
   version of the index segment. If the engine does not support this version, it should
   skip this index segment. This allows index formats to evolve over time while
   maintaining backwards compatibility. Readers do not check `minor_version`.

3. **Check the feature flags**: The `index_feature_flags` field in `IndexMetadata` is a
   bitmap of capabilities the segment requires that are independent of its version. If
   the engine does not recognize every set bit, it should skip this index segment. See
   [Index feature flags](#index-feature-flags).

When an engine cannot use an index segment, it should fall back to scanning the
fragments that would have been covered by that segment.

### Index feature flags

`IndexMetadata.index_feature_flags` (field 15) is a 64-bit word declaring the
capabilities a client must implement to use that one segment. It is the segment-level
counterpart of the manifest's `reader_feature_flags` and `writer_feature_flags`, and it
is checked *in addition to* `index_version`, never instead of it.

Zero, the default, means the segment requires nothing beyond its `index_details` type and
its `index_version`. That is what every segment written before this field existed
requires, so an absent field and a zero field are the same statement.

**No bits are defined yet.** Every bit position is reserved.

#### Why a word rather than a version bump

Supporting backwards compatibility requires that new features remain opt-in for some amount of time.  To support rapid development we often implement many new features either concurrently or back-to-back.

As indexes develop multiple opt-in features we need some way to turn capabilities on individually.  For example, if we add features A and B we might have users that want to use "just feature A" and other users that want "just feature B".  If we only have a version number then we can't handle both scenarios.

#### Client rules

A client that does not recognize every set bit of a segment's `index_feature_flags`:

- must not answer queries from the segment;
- must not rewrite, merge, or remap it;
- must not extend its `fragment_bitmap`.

It may carry the segment forward unchanged, and it may drop the segment. A reader that
skips a segment falls back to scanning the fragments that segment covers, exactly as for
an unsupported `index_version`.

A client that does recognize every set bit must preserve the word on any segment it
carries forward. A new segment does not inherit the word from the segments it was built
from: its writer declares what the segment it actually wrote requires.

#### Manifest fence

A nonzero `index_feature_flags` on any retained segment requires
`FLAG_INDEX_FEATURE_FLAGS` (`2^24`) in both the `reader_feature_flags` and the
`writer_feature_flags` of every manifest that retains it, set in the commit that first
stores the value. Both bits are cleared once no retained segment declares flags. The bit
is not sticky: it follows the segments, so a derived snapshot, including a clone or a
restore, recomputes it from the segments that snapshot retains.

The fence exists because the field is additive: a client written before it ignores an
unknown proto field, so it would use a segment whose requirements it cannot honor and
return wrong results with no error. The manifest bit is the only thing such a client
does check. A client without the bit therefore refuses the whole table, while a client
with the bit refuses only the individual segments whose declared flags it does not
recognize.

Setting a segment-level flag raises a table's reader requirements, so every
`index_feature_flags` bit ships default-off: no default setting produces it, and
maintenance operations such as compaction, optimize, and incremental indexing preserve a
segment's existing form rather than introducing a flag on a table that does not already
carry one. Turning a bit on by default is a breaking change.

### Covering-field contracts

A manifest that uses independent key and covering declarations must set
`FLAG_COVERED_INDEX_METADATA` and `FLAG_INDEPENDENT_COVERING_FIELDS` in both its reader
and writer feature flags. In this contract, `fields` contains only the key fields and
`covering_fields` separately contains the carried fields. The lists have no positional
relationship and may overlap. The index dependency set is their union.

For backwards compatibility, a manifest with `FLAG_COVERED_INDEX_METADATA` but without
`FLAG_INDEPENDENT_COVERING_FIELDS` uses the legacy contract: the carried columns form the
trailing suffix of `fields` in emission order, so `covering_fields` equals
`fields[len(fields) - len(covering_fields)..]`. A column the index is both keyed on and
carries appears twice, once as a key and once in the carried suffix: `fields = [1, 1]` with
`covering_fields = [1]` is keyed on `1` and carries `1`. Readers must select the contract
from the manifest flags before interpreting any `IndexMetadata`.

### Activating independent declarations

Setting `FLAG_INDEPENDENT_COVERING_FIELDS` reinterprets every `IndexMetadata` in the
manifest's index section, so a writer must not set it while any entry remains in legacy
form. A legacy `fields = [vector, payload]` with `covering_fields = [payload]` reads
under the new contract as keyed on both columns, and a query on `payload` would then be
planned against an index that is really keyed on `vector`.

Activation is therefore a single atomic manifest change. A writer that sets the flag must
normalize every entry of the index section in that same manifest to the key prefix:
replace `fields` with `fields[..len(fields) - len(covering_fields)]` and leave
`covering_fields` unchanged. For example, `fields = [1, 1]` with `covering_fields = [1]`
becomes `fields = [1]` with `covering_fields = [1]`. A
writer that cannot normalize an entry must not set the flag; it may instead set the flag
only on a manifest in which no entry declares covering fields at all. No committed
manifest may set the flag while holding a legacy-form entry.

A commit that loses a conflict and retries must normalize the index section of the
manifest it is retrying against rather than the one it first read, so an entry another
writer committed in between is never carried forward unnormalized.

Derived manifests retain the flag. Every manifest built from one that sets it keeps the
bit set, unless a writer converts every entry back to the legacy contract in one atomic
change of its own. Because `FLAG_COVERED_INDEX_METADATA` is recomputed from covering
declarations on every commit, a writer that sets `FLAG_INDEPENDENT_COVERING_FIELDS` must
also keep `FLAG_COVERED_INDEX_METADATA` set in both feature words whenever the independent
bit is set, including manifests with no covering entries and manifests that drop the last
covering index. The two bits are retained together until an atomic reverse conversion
clears them together.

### Covering fields in transactions

A serialized `Transaction` records no covering-field contract, whether a transaction file
stores it or a manifest embeds it in its inline transaction section (see
[Transaction Files](../table/transaction.md#transaction-files) and
[Inline Transaction Sections](../table/transaction.md#inline-transaction-sections)). Every
`IndexMetadata` that it holds, such as the `new_indices` and `removed_indices` of
`CreateIndex`, uses the legacy contract, whatever the feature flags of any manifest,
including the manifest that embeds it. This holds for every index type. In
such an entry, `fields` lists the keys in key order, then the entries of `covering_fields`
in order, so a column that the index is keyed on and carries appears twice. A reader takes
the keys of such an entry as `fields[..len(fields) - len(covering_fields)]`. An entry is
invalid when its `covering_fields` is not empty and is not a trailing slice of `fields`
that leaves at least one key. A reader never picks a contract from the lengths or the
contents of the lists.

A writer converts each entry to the contract of the manifest that it builds, every time it
builds one. That includes a commit that retries against a manifest whose flags differ from
those of the manifest it first read. Under the independent contract the writer stores the
key prefix as `fields`, as an activation normalizes an entry. Under the legacy contract it
stores the entry unchanged.

### Serving carried columns

`IndexMetadata.covering_fields` records the columns an index segment *declares* it
carries. It does not establish that the segment's storage holds their values.

**The segment's storage schema is authoritative.** Before answering a query from a
carried column, an engine must confirm that column is present and bound to the declared
logical field in the storage it opened, and fall back to a take against the base table
when it cannot. A segment whose metadata identifies a column its storage does not hold is
a legal state, not corruption: a maintenance operation that cannot carry the payload
through a rebuild is permitted to withdraw it and leave the `covering_fields` listed in
the metadata.

!!! note "Capability varies by segment"

    Whether a segment's storage holds a declared column depends on the index type, on the
    writer that produced the segment, and on what later maintenance did to it, so one
    logical index may hold values for some of its segments and not others. An engine
    therefore verifies each selected segment rather than inferring capability from the
    index type, the writer version, or the `covering_fields` metadata alone, and serves
    from the base table every column it cannot verify.

## Loading an index

When loading an index:

1. Get the offset to the index section from the `index_section` field in the [manifest](../table/index.md#manifest).
2. Read the index section from the manifest file. This is a protobuf message of type `IndexSection`, which
   contains a list of `IndexMetadata` messages, each describing an index segment.
3. Read the index files from the `_indices/{UUID}` directory under the dataset directory,
   where `{UUID}` is the UUID of the index segment.

!!! tip "Optimizing manifest loading"

    When the manifest file is small, you can read and cache the index section eagerly. This avoids
    an extra file read when loading indices.

The `IndexMetadata` message contains important information about the index segment:

- `uuid`: the unique identifier of the index segment.
- `fields`: the columns the index is keyed on, in key order.
- `covering_fields`: the independently declared columns whose values the index carries alongside
  its own data. A field may also occur in `fields`. Empty for an index that carries no extra
  columns. Every id in `covering_fields` names a top-level field. Covering a struct column
  carries the whole struct, its children included, as one column. This declaration is not
  authoritative for what the segment can serve -- see
  [Serving carried columns](#serving-carried-columns) and the legacy interpretation under
  [Covering-field contracts](#covering-field-contracts).
- `fragment_bitmap`: the committed fragment IDs covered by this index segment.
- `local_fragment_aliases`: fragment IDs referenced by the segment's files, mapped
  to committed fragment IDs. An empty map means no mapping
  (see [Local fragment aliases](#local-fragment-aliases)).
- `index_details`: a protobuf `Any` message that contains index-specific details, such as index type,
  parameters, and storage format. This allows different index types to store their own metadata.
- `index_feature_flags`: capabilities required to use this segment that are independent of
  its `index_version`. Zero means the segment requires nothing beyond its details type and
  version. A client that does not recognize every set bit must skip the segment
  (see [Index feature flags](#index-feature-flags)).

<details>
  <summary>Full protobuf definitions</summary>

There are both part of the `table.proto` file in the Lance source code.

```protobuf
%%% proto.message.IndexSection %%%

%%% proto.message.IndexMetadata %%%
```

</details>

### Local fragment aliases

`IndexMetadata.local_fragment_aliases` (field 14) translates fragment IDs
referenced by a segment's files so a commit retry can reuse prepared index
files when fragment allocation changes. An empty map means no mapping. An
entry `{17: 42}` maps fragment 17 to 42, and any unmapped fragment ID keeps
its original ID. Translation is not transitive: with `{17: 42, 42: 43}`,
stored 17 resolves to 42, not 43.

The map applies to fragment IDs referenced by the segment's files.
Apply it once, before any later transformation, including
[Fragment Reuse Index (FRI)](system/frag_reuse.md) remap. A physical row
address keeps its 32-bit row offset. Stable logical row IDs and user column
values are unchanged. With entry `17 -> 42` and FRI translation
`(42, 5) -> (60, 3)`, stored address `(17, 5)` resolves to `(60, 3)`.
Retargeting the map directly to fragment 60 would lose the row offset change.

A segment whose files store stable row IDs must not carry local fragment
aliases. A commit retry can reassign row IDs as well as fragment IDs, and the
map cannot translate row IDs.

`fragment_bitmap` must hold committed dataset fragment IDs, not local IDs.
When a commit or rebase changes the committed ID of a fragment referenced
through `local_fragment_aliases`, it must update `fragment_bitmap` and the
aliases together. The index files do not need to be rewritten. For example,
local fragment 17 committing as dataset fragment 42 records
`local_fragment_aliases: {17: 42}` and `fragment_bitmap: {42}`. If conflict
resolution rebases that fragment to 43, the manifest updates to
`local_fragment_aliases: {17: 43}` and `fragment_bitmap: {43}`.

Operations that retain index files must retain their aliases. Index rewrites
and merges must resolve aliases before writing replacement files.

Keys and values must be less than `2^32 - 1`. `u32::MAX` (`2^32 - 1`) is
reserved for `RowAddress::TOMBSTONE_FRAG`. Two stored fragment IDs in the same
segment must not resolve to the same final fragment ID. `{17: 42}` is invalid
when the segment also stores 42 and leaves 42 unmapped.

A nonempty map requires `FLAG_LOCAL_FRAGMENT_ALIASES` (`2^20`) in both reader
and writer [feature flags](../table/versioning.md#feature-flags). Both bits
are set while any retained segment has a nonempty map, including when
`fragment_bitmap` is empty, and cleared when none do.

A reader must translate every fragment ID it decodes from a segment's files
through the segment's map before applying fragment reuse. A reader that cannot
apply the map for a segment's index type or stored row-ID domain must fail to
open that segment. It must not ignore the map, because the segment would then
return rows from the wrong fragments.

### Index Segment Metadata

Like `Manifest.table_metadata`, `IndexMetadata.metadata` is a `map<string, string>`
for arbitrary metadata associated with the index segment.
It may be empty. Use namespaced keys and small values. Any metadata stored here
must remain valid after changes to the segment.

- Changed segments preserve all entries, including unknown ones.
- New segments do not automatically inherit metadata.

A nonempty map requires `FLAG_OBJECT_METADATA` (`1 << 17`) in
`writer_feature_flags`. Readers may ignore it.

### Minor version

`IndexMetadata.minor_version` tells maintenance that a segment is stale. It is not a
capability declaration: readers must ignore it, and must not reject a segment for its minor
version, lower or higher than they know. An absent value reads as 0.

Each index type numbers minor versions within each `version`. The minor version starts at
0, never decreases, and increments with each change to the layout the type's writer
produces that every reader of that `version` can still read, such as an added optional
column or a writer fix. It resets to 0 when `version` is raised. Segments of one index are
rebuilt independently, so segments at every minor version of one `version` must remain
usable together in one index; a layout that cannot be queried beside the earlier ones
raises `version` instead.

A type may compute its latest minor version from a segment's `index_details`, so that a
change to one layout the details select, such as a full text search posting format, leaves
segments with other details current.

A writer records the minor version of the layout it wrote; callers do not choose it.

- A segment built from source rows records the latest minor version for its `version` and
  details.
- A segment built from the contents of other segments without rereading source rows, such
  as a remap after compaction or a merge of segments, records the lowest minor version
  among them, or the latest one the writer produces if that is lower: a writer may
  re-encode the contents in its own layout. A writer that rewrote the contents in its
  latest layout records that minor version instead. A `Rewrite` transaction states it in
  `RewrittenIndex.new_minor_version`; a remapped segment whose transaction states none
  records 0.

A segment is **behind** when its minor version is lower than the latest one the writer
produces for its `version` and details. An engine may rebuild a behind segment, keeping its
`version` and details, and should bound how much it rebuilds at a time.

A table records minor versions when `FLAG_INDEX_MINOR_VERSIONS` (`1 << 25`) is set in
`writer_feature_flags`, which refuses writers that do not record minor versions. A writer
sets the flag when the application asks for it, and also in every commit that leaves a
table with stable row IDs holding a full text search or vector segment that stores
physical row addresses. A writer does not clear the flag. In a manifest without the flag,
writers leave `minor_version` absent and maintenance does not use it.

The second condition does not concern minor versions. Lance 15 writers accept
`FLAG_ROW_ADDR_INDICES` (`1 << 18`), but treat full text search and vector segments as
storing stable row IDs at every index version. On such a table they extend a segment's
`fragment_bitmap` to rewritten fragments without remapping the addresses it stores, so
queries silently lose those rows. Lance 15 writers refuse `FLAG_INDEX_MINOR_VERSIONS`
and Lance 16 writers accept it, so the flag keeps Lance 15 writers out of the table
without spending a new feature bit. A commit that sets the flag for this reason records
the minor versions of the segments it writes, as any commit to a table with the flag does.

## Handling deleted and invalidated rows

Since index segments are immutable, they may contain references to rows that have been deleted
or updated. These should be filtered out during query execution.

<figure markdown="span">
  ![](./indices-fragment handling.drawio.svg)
  <figcaption>Representation of index segment covering fragments that have deleted rows,
  completely deleted fragments, and updated fragments.
  </figcaption>
</figure>

There are four situations to consider:

1. **A fragment has some deleted rows.** A few of the rows in the fragment have been marked
   as deleted, but some of the rows are still present. The row addresses from the deletion
   file should be used to filter out results from the index.
2. **A fragment has been completely deleted.** This can be detected by checking if a
   fragment ID present in the fragment bitmap is missing from the dataset.
   Any row addresses from this fragment should be filtered out.
3. **A fragment has had one of the index's columns updated in place.** This cannot be detected
   just by examining metadata. To prevent reading invalid data, the engine should filter out any
   row addresses that are not in the index's current `fragment_bitmap`.
   The column need not be one the index is keyed on: every column in the union of `fields` and
   `covering_fields` counts. A carried column can be updated while the keyed column is untouched,
   and a segment left covering that fragment would answer from an obsolete carried value.
4. **A fragment has an updated value in an [overlay file](../table/data_overlay_file.md).**
   This can be detected by checking if any of the fragments in the index's `fragment_bitmap`
   have overlay files. For each overlay whose `committed_version` is greater than the index
   segment's `dataset_version`, the overlay carries updated values not reflected in the index,
   so its covered rows must be excluded from index results. Excluded rows are re-evaluated
   against their current (overlaid) values on the flat path — dropping them without
   re-evaluation would silently lose rows that match under the new value. Exclusion is
   field-aware: only overlays covering a column in the union of the index's `fields` and
   `covering_fields` matter. Restricting this to the keyed columns would leave a fragment
   covered after an overlay updated a carried one, and the index would then serve a stale
   carried value.
   You may exclude just the affected rows or the whole fragment; the latter is simpler and
   safer but re-evaluates more rows than necessary.
   See [Data Overlay Files](../table/data_overlay_file.md#index-integration)
   for the exclusion set, re-evaluation, and correctness invariant.

## Compaction and remapping

When fragments are compacted, the row addresses of the rows in the fragments change.
This means that any index segments referencing those fragments will no longer point
to existing row addresses. There are three ways to handle this:

<figure markdown="span">
![](./indices-compaction.drawio.svg)
</figure>

1. Do nothing and let the index segment not cover those fragments anymore. This approach is
   simple and valid, but it means compaction can immediately make an index out-of-date. This
   is the worst options for query performance.

2. Immediately rewrite the index segments with the row addresses remapped. This approach
   ensures the index is kept up-to-date, but it incurs significant write amplification
   during compaction.

3. Create a [Fragment Reuse Index](system/frag_reuse.md) that maps old row addresses to new
   row addresses. This allows readers to remap the row addresses in memory upon reading
   the index segments. This approach adds some IO and computation overhead during query
   execution, but avoids write amplification during compaction.

## Stable Row ID for Index

Indices can optionally use stable row IDs instead of row addresses. A stable row ID is a
logical identifier that remains constant even when rows are moved during compaction.

**Benefits:**

- No remapping needed after compaction
- Updates only invalidate the index if data in the union of its `fields` and
  `covering_fields` changes

**Tradeoffs:**

- Requires an additional lookup to translate stable row IDs to physical row addresses
  at query time

This feature is currently experimental. Performance evaluation is ongoing to determine
when the tradeoff is worthwhile.

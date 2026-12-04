# Format Versioning

## Feature Flags

As the table format evolves, new feature flags are added to the format.
There are two separate fields for checking for feature flags,
depending on whether you are trying to read or write the table.
Readers should check the `reader_feature_flags` to see if there are any flag it is not aware of.
Writers should check `writer_feature_flags`. If either sees a flag they don't know,
they should return an "unsupported" error on any read or write operation.

## Current Feature Flags

<style>
.feature-flags-table th:nth-child(2),
.feature-flags-table td:nth-child(2) {
  white-space: nowrap;
  min-width: 250px;
}
</style>

<div class="feature-flags-table" markdown="1">

| Bit Mask | Flag Name                       | Reader Required | Writer Required | Description                                                                                                 |
|----------|---------------------------------|-----------------|-----------------|-------------------------------------------------------------------------------------------------------------|
| `2^0`    | `FLAG_DELETION_FILES`           | Yes             | Yes             | Fragments may contain deletion files, which record the tombstones of soft-deleted rows.                     |
| `2^1`    | `FLAG_STABLE_ROW_IDS`           | Yes             | Yes             | Row IDs are stable for both moves and updates. Fragments contain an index mapping row IDs to row addresses. |
| `2^2`    | `FLAG_USE_V2_FORMAT_DEPRECATED` | No              | No              | Files are written with the new v2 format. This flag is deprecated and no longer used.                       |
| `2^3`    | `FLAG_TABLE_CONFIG`             | No              | Yes             | Table config is present in the manifest.                                                                    |
| `2^4`    | `FLAG_BASE_PATHS`               | Yes             | Yes             | Dataset uses multiple base paths (for shallow clones or multi-base datasets).                               |
| `2^5`    | `FLAG_DISABLE_TRANSACTION_FILE` | No              | Yes             | Transactions are recorded in the manifest rather than in a separate transaction file.                       |
| `2^6`    | `FLAG_UNSTABLE_DATA_OVERLAY_FILES` | Yes          | Yes             | Fragments may carry data overlay files. Unstable: release builds reject it unless explicitly opted in.      |
| `2^7`    | `FLAG_COVERED_INDEX_METADATA`   | Yes             | Yes             | Some index declares covering columns (`IndexMetadata.covering_fields`). Without `FLAG_INDEPENDENT_COVERING_FIELDS`, the carried columns form the trailing suffix of `fields`. An implementation without this flag may select or maintain an index using the wrong fields. |
| `2^8`    | `FLAG_MIXED_DATA_FILE_VERSIONS` | Yes             | Yes             | The snapshot may reference recognized V2 data files with different exact versions. Both bits must be set and remain set on later versions. |
| `2^9`    | `FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS` | Yes       | Yes             | The table uses stable row IDs and carries a [Fragment Reuse Index](../index/system/frag_reuse.md). |
| `2^10`   | `FLAG_FRAGMENT_REUSE_INDEX`     | Yes             | Yes             | The fragment reuse index records tagged transitions (`IndexMetadata.index_version >= 1`). Readers must translate row addresses through them; writers must preserve them. An implementation without this flag would decode the details as the legacy format and silently drop the transitions when it next rewrites the fragment reuse index. See [FRI index versions](../index/system/frag_reuse.md#fri-index-versions). |
| `2^11`   | `FLAG_SPILLED_ROW_LINEAGE` | Yes         | Yes             | Some fragment stores its row ids or row version sequences as hidden columns of a data file rather than inline. A reader without this flag would see the fragment as having no row ids. Readers and writers that do not support this flag must refuse the dataset. Spilling remains opt-in through table configuration. |
| `2^12`   | `FLAG_FRAGMENT_TREE`            | Yes             | Yes             | Fragment records live in a [fragment tree](fragment_metadata.md). `Manifest.fragments` is empty. |
| `2^13`   | `FLAG_INDEPENDENT_COVERING_FIELDS` | Yes          | Yes             | Requires `FLAG_COVERED_INDEX_METADATA` and is retained together with it. `IndexMetadata.fields` contains only key fields, while `covering_fields` independently declares carried fields and may overlap `fields`. Implementations that only support the legacy suffix contract must reject the dataset. |
| `2^14`   | `FLAG_MANAGED_BLOBS`            | Yes             | Yes             | Blob descriptors independently address owned objects. Readers resolve the descriptor's base and path; cleanup preserves objects referenced by protected snapshots, independently of the original data file. Both bits remain set on later versions, including restores. See [Blob v2 capability and compatibility](blob.md#capability-and-compatibility). |
| `2^15`   | `FLAG_NON_REUSABLE_FIELD_IDS`    | No              | Yes             | The manifest sets `max_allocated_field_id`, and a writer must assign new field IDs above it. Before activation, all clients that can write to the dataset must enforce writer feature flags. See [Field IDs](schema.md#field-ids). |
| `2^16`   | `FLAG_ZONE_WRITE_SEEDS`         | Yes             | Yes             | Referenced data files contain version 1 [zone write seeds](../index/scalar/zone_write_seeds.md). Both bits remain set in derived snapshots, including clone and restore. |
| `2^17`   | `FLAG_OBJECT_METADATA`         | No              | Yes             | The snapshot contains [clustering definitions, references, or a nonzero allocation high-water mark](clustering.md), nonempty [fragment metadata](index.md#fragment-metadata), or nonempty [index segment metadata](../index/index.md#index-segment-metadata). Readers may ignore this metadata. |
| `2^18`   | `FLAG_ROW_ADDR_INDICES`         | No              | Yes             | A stable-row-ID table contains an index that stores physical row addresses. Older writers could treat its entries as stable row IDs and silently extend coverage without indexing rewritten fragments. |
| `2^19`   | `FLAG_INLINE_DELETIONS`         | Yes             | Yes             | Some fragment stores its deletion vector in the manifest (`DeletionFile.inline`) rather than in a file under `_deletions/`. A reader without this flag would look for a file that does not exist. |
| `2^20`   | `FLAG_LOCAL_FRAGMENT_ALIASES`   | Yes             | Yes             | An index segment may set `IndexMetadata.local_fragment_aliases` to translate fragment IDs stored in its files. `fragment_bitmap` stores the committed fragment IDs. Both bits are set while any retained segment has a nonempty map, including when `fragment_bitmap` is empty, and both are cleared when none do. Unsupported until readers and index maintenance implement aliases. See [Local fragment aliases](../index/index.md#local-fragment-aliases). |
| `2^21`   | `FLAG_DELETION_FILE_PATHS`     | Yes             | Yes             | Some fragment sets `DeletionFile.path` instead of deriving the deletion file path from `fragment_id`. The reader bit is set while any fragment sets `path`, and the writer bit remains set on later versions (see [Deletion Files](index.md#deletion-files)). |
| `2^22`   | `FLAG_BTREE_KEY_LAYOUT`        | No              | Yes             | Some BTree index segment has a [key layout](../index/scalar/btree.md#key-layout) (`BTreeIndexDetails.key_layout`). Older writers could extend its coverage without indexing rewritten rows. See [Compatibility With Released Versions](../index/scalar/btree.md#compatibility-with-released-versions) for the reader and writer rules. Reserved, unsupported until key layouts are implemented. |
| `2^23`   | `FLAG_DECIMAL32_AND_DECIMAL64` | Yes            | Yes             | The schema contains, or a snapshot this one derives from contained, a `decimal:32` or `decimal:64` field, or a `fixed_size_list`, possibly nested, of them. A client that does not implement these [logical types](schema.md#decimal32-and-decimal64) cannot parse the schema. Both bits are set in every commit whose schema contains such a field and remain set in derived snapshots, including clones and restores. Reserved, unsupported until these logical types are implemented. |
| `2^25`   | `FLAG_VERSIONED_INVERTED_INDEX` | No              | Yes             | The index section contains an inverted index with declared index version 3 or later. Writers must preserve unsupported index segments or refuse the operation. See [Versioned inverted indices](#versioned-inverted-indices). Reserved and unsupported until implemented. |

</div>

Bits 12, 20, 22, 23, and 25 are reserved and remain unsupported; bit 24 is currently unallocated and remains unsupported. Bits 13, 16, and 17 are supported. Bits at positions 26 and above are unknown. Unknown or unsupported flags cause implementations to reject the corresponding read or write operation with an "unsupported" error. The paired mixed-version, Managed Blob, zone write-seed, local fragment alias, and Decimal32/Decimal64 reader and writer bits must each either both be set or both be clear. A half-set manifest is invalid. `FLAG_DELETION_FILE_PATHS` requires the writer bit whenever the reader bit is set.

Committing schema metadata `lance.blob.managed = "true"` activates the Managed Blob capability, even without new blob files. Ordinary Blob v2 writes without this opt-in do not activate it. Once activated, removing the opt-in, removing Blob fields, or restoring an older snapshot does not clear it. Before activation, all maintenance clients must support Managed Blobs: the flag cannot revoke old handles or prevent older clients from running cleanup through an unflagged historical snapshot. See [client compatibility](../../guide/blob.md#managed-objects-and-client-compatibility).

## Versioned Inverted Indices

A writer implementing this capability must set `FLAG_VERSIONED_INVERTED_INDEX` in `writer_feature_flags`
whenever the index section contains a segment whose `index_details` identifies
`lance.table.InvertedIndexDetails` and whose `IndexMetadata.index_version` is at
least 3. The index type is identified using the existing case-insensitive type
URL convention. This condition uses the declared index version, not
`InvertedIndexDetails.posting_format_version`, and does not apply to other index
types with the same version number.

The bit must be published atomically with the affected index metadata. Every
operation that publishes a manifest, including append, index maintenance,
clone, and restore, must derive the requirement from the complete index
section being committed, including segments it cannot use for queries.
Unsupported segments must not be omitted merely because the writer cannot
decode them. A writer that cannot preserve them correctly must refuse the
operation. An explicit index drop, replacement, or restore may remove segments;
the bit may be cleared only when the complete resulting index section contains
no affected segment.

This is a writer-only capability. It must not be set in `reader_feature_flags`;
it does not change index encodings or grant a reader support for an otherwise
unsupported index version. Ordinary reads remain subject to the existing
reader flags and index-version checks. Even a client that can read index
version 3 must refuse writes if it does not recognize this writer flag.

The flag does not retroactively protect existing unflagged snapshots or revoke
old client handles. Before publishing protected snapshots, deployments must
upgrade or stop all writers that do not enforce this capability, including
long-lived writers opened before activation. Readers may be upgraded separately.

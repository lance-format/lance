# Format Versioning

## Feature Flags

As the table format evolves, new feature flags are added to the format.
There are two separate fields for checking for feature flags,
depending on whether you are trying to read or write the table.
Readers should check the `reader_feature_flags` to see if there are any flag it is not aware of.
Writers should check `writer_feature_flags`. If either sees a flag they don't know,
they should return an "unsupported" error on any read or write operation.

A set flag means that the feature is *enabled*, not that the table uses it. Writers must follow
these rules:

- A commit may only use features that are enabled. If it uses another feature, the writer must
  refuse it.
- Only an explicit request enables or disables a feature. All other commits, including restores,
  keep the flags of the version they replace.
- Enabling stable row IDs also enables `FLAG_ROW_ADDR_INDICES`, which also enables
  `FLAG_INDEX_MINOR_VERSIONS`. Neither can be disabled while the feature that enabled it stays
  enabled. Tables from older writers may lack them.
- A clone starts with the flags of its source.
- `FLAG_DELETION_FILES`, `FLAG_TABLE_CONFIG` and `FLAG_BASE_PATHS` are enabled in
  every table. A writer sets their flags in every version that uses them, and clears them in the
  others.
- Older writers could use a feature without setting its flag. If a table already uses a feature
  whose flag is missing, the next commit sets the flag.
- A feature may only be disabled when no data that the table keeps depends on it.

Writers that predate these rules recompute the flags from the content of the table. They can
drop a flag of a feature that is enabled but unused. `FLAG_PINNED_FEATURES` makes them refuse the
table instead.

[Table Features](../features.md) lists the editions, and how each feature is enabled and disabled.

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
| `2^8`    | `FLAG_MIXED_DATA_FILE_VERSIONS` | Yes             | Yes             | The snapshot may reference recognized V2 data files with different exact versions. Both bits must be set. |
| `2^9`    | `FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS` | Yes       | Yes             | The table uses stable row IDs and carries a [Fragment Reuse Index](../index/system/frag_reuse.md). |
| `2^10`   | `FLAG_FRAGMENT_REUSE_INDEX`     | Yes             | Yes             | The fragment reuse index records tagged transitions (`IndexMetadata.index_version >= 1`). Readers must translate row addresses through them; writers must preserve them. An implementation without this flag would decode the details as the legacy format and silently drop the transitions when it next rewrites the fragment reuse index. See [FRI index versions](../index/system/frag_reuse.md#fri-index-versions). |
| `2^11`   | `FLAG_SPILLED_ROW_LINEAGE` | Yes         | Yes             | Some fragment stores its row ids or row version sequences as hidden columns of a data file rather than inline. A reader without this flag would see the fragment as having no row ids. Readers and writers that do not support this flag must refuse the dataset. Spilling remains opt-in through table configuration. |
| `2^12`   | `FLAG_FRAGMENT_TREE`            | Yes             | Yes             | Fragment records live in a [fragment tree](fragment_metadata.md). `Manifest.fragments` is empty. |
| `2^13`   | `FLAG_INDEPENDENT_COVERING_FIELDS` | Yes          | Yes             | Requires `FLAG_COVERED_INDEX_METADATA` and is retained together with it. `IndexMetadata.fields` contains only key fields, while `covering_fields` independently declares carried fields and may overlap `fields`. Implementations that only support the legacy suffix contract must reject the dataset. |
| `2^14`   | `FLAG_MANAGED_BLOBS`            | Yes             | Yes             | Blob descriptors independently address owned objects. Readers resolve the descriptor's base and path; cleanup preserves objects referenced by protected snapshots, independently of the original data file. See [Blob v2 capability and compatibility](blob.md#capability-and-compatibility). |
| `2^15`   | `FLAG_NON_REUSABLE_FIELD_IDS`    | No              | Yes             | The manifest sets `max_allocated_field_id`, and a writer must assign new field IDs above it. Before activation, all clients that can write to the dataset must enforce writer feature flags. See [Field IDs](schema.md#field-ids). |
| `2^16`   | `FLAG_ZONE_WRITE_SEEDS`         | Yes             | Yes             | Referenced data files contain version 1 [zone write seeds](../index/scalar/zone_write_seeds.md). |
| `2^17`   | `FLAG_OBJECT_METADATA`         | No              | Yes             | The snapshot contains [clustering definitions, references, or a nonzero allocation high-water mark](clustering.md), nonempty [fragment metadata](index.md#fragment-metadata), or nonempty [index segment metadata](../index/index.md#index-segment-metadata). Readers may ignore this metadata. |
| `2^18`   | `FLAG_ROW_ADDR_INDICES`         | No              | Yes             | A stable-row-ID table contains an index that stores physical row addresses. Older writers could treat its entries as stable row IDs and silently extend coverage without indexing rewritten fragments. |
| `2^19`   | `FLAG_INLINE_DELETIONS`         | Yes             | Yes             | Some fragment stores its deletion vector in the manifest (`DeletionFile.inline`) rather than in a file under `_deletions/`. A reader without this flag would look for a file that does not exist. |
| `2^20`   | `FLAG_LOCAL_FRAGMENT_ALIASES`   | Yes             | Yes             | An index segment may set `IndexMetadata.local_fragment_aliases` to translate fragment IDs stored in its files. `fragment_bitmap` stores the committed fragment IDs. Both bits are required while any retained segment has a nonempty map, including when `fragment_bitmap` is empty. See [Local fragment aliases](../index/index.md#local-fragment-aliases). |
| `2^21`   | `FLAG_DELETION_FILE_PATHS`     | Yes             | Yes             | Some fragment sets `DeletionFile.path` instead of deriving the deletion file path from `fragment_id`. Older writers cleared the reader bit when no fragment set `path` and kept the writer bit. See [Deletion Files](index.md#deletion-files). |
| `2^22`   | `FLAG_BTREE_KEY_LAYOUT`        | No              | Yes             | Some BTree index segment has a [key layout](../index/scalar/btree.md#key-layout) (`BTreeIndexDetails.key_layout`). Older writers could extend its coverage without indexing rewritten rows. See [Compatibility With Released Versions](../index/scalar/btree.md#compatibility-with-released-versions) for the reader and writer rules. Reserved, unsupported until key layouts are implemented. |
| `2^23`   | `FLAG_DECIMAL32_AND_DECIMAL64` | Yes            | Yes             | The schema contains a `decimal:32` or `decimal:64` field, or a `fixed_size_list`, possibly nested, of them. A client that does not implement these [logical types](schema.md#decimal32-and-decimal64) cannot parse the schema. |
| `2^24`   | `FLAG_INDEX_FEATURE_FLAGS`     | Yes             | Yes             | Some retained index segment declares a nonzero `IndexMetadata.index_feature_flags`, the segment-level word naming the capabilities a client needs to use that segment.  See [Index feature flags](../index/index.md#index-feature-flags). |
| `2^25`   | `FLAG_INDEX_MINOR_VERSIONS`    | No              | Yes             | The table records index [minor versions](../index/index.md#minor-version) (`IndexMetadata.minor_version`). Required while a table with stable row IDs holds a full text search or vector segment that stores physical row addresses. Also set when `FLAG_ROW_ADDR_INDICES` is enabled; never cleared. Writers that do not record minor versions could leave a stale value on a rewritten segment. Lance 15 writers would also corrupt those address-domain segments (see [Minor version](../index/index.md#minor-version)). Readers ignore minor versions. |
| `2^26`   | `FLAG_TABLE_UUID`              | No              | Yes             | The table opted into a persistent [table UUID](index.md#table-uuid) at creation. A writer that does not preserve `table_uuid` would make the table look like one created without a UUID. |
| `2^27`   | `FLAG_PINNED_FEATURES`         | No              | Yes             | Set only on request. A writer must follow the rules above and must not derive the flags from the content of the table. |

</div>

Bits 12, 22, and 24 are reserved and remain unsupported. Bits 13, 16, 17, 20, 23, 25, 26, and 27 are supported. Bits at positions 28 and above are unknown. Unknown or unsupported flags cause implementations to reject the corresponding read or write operation with an "unsupported" error. For every flag that both readers and writers must understand, the reader and writer bits must either both be set or both be clear. A half-set manifest is invalid. The one exception is `FLAG_DELETION_FILE_PATHS`, whose writer bit may be set alone; its reader bit still requires the writer bit. This exception is a historical accident, kept only so that existing tables stay valid. It is not a precedent: new flags must not rely on a half-set state.

Lance writers before 12.0.0 did not check writer flags on every commit path. Operations such
as restore and compaction can silently clear unknown flags. Upgrade all writers, including
maintenance jobs, before relying on a writer flag.

Once `FLAG_MANAGED_BLOBS` is activated, removing Blob fields or restoring an older snapshot does not clear it. Before activation, all maintenance clients must support Managed Blobs: the flag cannot revoke old handles or prevent older clients from running cleanup through an unflagged historical snapshot. Writer defaults and configuration controls are described in [client compatibility](../../guide/blob.md#managed-objects-and-client-compatibility).

# Migration Guides

Lance aims to avoid breaking changes when possible. The Python API is stable, and breaking changes are generally
communicated via deprecation warnings for 1–2 months before removal. The Rust public API is still evolving, and any
breaking change across the Rust crates (`lance*`), Python package (`pylance`), or Java SDK (`org.lance:lance-core`)
increments the shared major version number.

### Release and Format Versioning

- **Shared package versions (`1.0.0` and later)**: Following `0.39`, Lance adopted strict [semantic versioning](../community/release.md#release-versioning) starting at `1.0.0`. All language SDKs share the same release version. This guide highlights changes that require action. For complete changelogs, see the [GitHub Releases](https://github.com/lance-format/lance/releases).
- **On-disk format versions (`2.0`, `2.1`, `2.2`, `2.3`)**: Package release versions are independent of the dataset `data_storage_version`. Upgrading the SDK does not rewrite existing tables or force a file format upgrade. See [Choosing a data file version](read_and_write.md#choosing-a-data-file-version) for format compatibility details.

### Upgrade Writers Before Using Newer Indices

Before you create, rebuild, or optimize an index with a newer release, upgrade every process that writes to the table to Lance 12.0.0 or later, including compaction jobs. Lance 11 and older can commit to a table that has an index they cannot read, and that commit removes the index without an error. Lance 12.0.0 and later [keep the index](https://github.com/lance-format/lance/pull/8427).

Indices that older writers remove include:

- **Full-text indices in format v3**, such as code indices: removed by Lance 8 and older.
- **`ZONEMAP` indices built by Lance 15 or later**: removed by Lance 11 and older.
- **Indices that store row addresses on tables with [stable row IDs](row_ids.md)**, such as `BTREE` built by Lance 14 or later, and `BITMAP`, `LABEL_LIST`, and `NGRAM` built by Lance 15 or later: removed by Lance 11 and older. Once Lance 15 or later has committed to a table that holds such an index, these writers refuse to insert, but a delete, update, or compaction still removes the index.

The 12.0.0 minimum only prevents removal. On tables with stable row IDs, Lance 12 and 13 can compact a table whose `BTREE` index was built by Lance 14. The index stays, but filters that use it then miss rows until it is rebuilt. Keep every writer at least as new as the release that built the index, and read [Maintenance Across Lance Versions](scalar_indexing.md#maintenance-across-lance-versions) before you mix writer releases.

After a scalar index is removed, filters return the same rows by default, but scan the data. After a full-text index is removed, a search that names no column skips that column. It can return fewer rows if another `INVERTED` index is left, and fails with `Cannot perform full text search unless an INVERTED index has been created on at least one column` if none is left. A search that names the column scans it with the default tokenizer, which can match fewer rows than the removed index's analyzer did.

To recover, upgrade the writers, then rebuild the index with its original options. In Python, call `create_scalar_index(column, index_type, name=index_name, replace=True, ...)`.

## Unreleased

* A write no longer enables a table feature on its own. Features are enabled with
  `update_features`, an edition, or an option that needs one; see
  [Table Features and Editions](table_features.md). Tables keep the features they
  have. These operations used to enable a feature and now fail on a table that does
  not have it:

    | Operation | Feature to enable |
    |-----------|-------------------|
    | Writing data files of another version than the table's default | `mixed_data_file_versions` |
    | Creating an index with covering columns | `covered_index_metadata` |
    | Creating most scalar and full-text indexes on a table with stable row IDs | `row_addr_indices` |
    | Adding a `decimal32` or `decimal64` column to an existing table, or overwriting it with one | `decimal32_and_decimal64` |
    | Setting metadata on a fragment or an index segment | `object_metadata` |
    | Creating a full-text index with covering columns | `object_metadata` and `independent_covering_fields` |
    | Committing another index whose covering columns are not the last of its `fields` | `independent_covering_fields` |
    | Committing an index segment with local fragment aliases | `local_fragment_aliases` |
    | Committing a deletion file with an explicit path | `deletion_file_paths` |
    | Restoring a version that uses a feature the table no longer has | The feature named in the error |

    ```python
    ds.update_features(enable=["mixed_data_file_versions"])
    ```

    New tables get no edition and only the features you ask for. If all your clients use
    Lance 17 or later, create them with `edition="17"`, which has every feature above except
    `decimal32_and_decimal64`.

    New tables with stable row IDs also get `row_addr_indices` and `index_minor_versions`.
    Lance 15 and older cannot write them, even before they have an index.

    Tables that already set `lance.deletions.inline_max_bytes` or
    `lance.row_lineage.spill` keep using it only if their current version holds inline
    deletions or spilled lineage. Otherwise the setting is ignored, without an error,
    until you set it again or enable `inline_deletions` or `spilled_row_lineage`.

    Rust code that writes manifests itself calls `finalize_feature_flags`, which replaces
    `apply_local_fragment_alias_flag`, `apply_row_addr_index_feature_flag`,
    `apply_index_object_metadata_flag` and `inherit_sticky_feature_flags`.

* A table fails to open as corrupt if its manifest sets only the reader or only the
  writer bit of a feature that both must understand, such as `stable_row_ids`. Lance
  writes both bits, so tables written by Lance releases need no action. If another
  writer produced the table, fix it to
  [set both bits](../format/table/versioning.md) and write the manifest again.

* **Rust:** `Manifest::reader_feature_flags` and `Manifest::writer_feature_flags` are no
  longer public fields. Read a feature with
  `manifest.feature_set().contains(Feature::StableRowIds)`. Deprecated methods with the
  old names still return the raw integers, and nothing replaces assigning them. The
  `apply_*_flag` helpers and `apply_index_minor_versions` now return a `Result`; add `?`
  to calls. Decoding a manifest whose reader and writer flags contradict each other now
  fails, where only opening the table did before. Python and Java APIs are unchanged.

* Merge analysis can now report `MergeInsertJoinStrategy::Index` for an indexed
  merge. Rust callers that match `MergeInsertJoinStrategy` exhaustively must add
  an `Index` arm. Python callers that validate the `strategy` field in
  `analyze_plan_report()` should accept `"index"` with `partition_mode` set to `None`.

  **Known limitation for partially indexed tables.** IndexJoin builds an in-memory
  map of unindexed rows and rows whose indexed keys are stale. The 50 MiB
  planning threshold applies to the estimated size. When the key width is
  unknown, Lance assumes 256 bytes per variable-width key. Long keys can push
  the actual map above the estimate. The map cannot spill, so a merge that
  previously succeeded can exhaust a bounded pool or consume excessive memory
  with an unbounded pool.

  Run `optimize_indices` to improve index coverage, or retry the merge with
  `.use_index_join(false)` in Rust or `.use_index_join(False)` in Python to keep
  the legacy index probe available.

* The `simple`, `code`, and `icu/split` full-text tokenizers now keep Unicode combining
  marks inside words. If your indexed text contains such marks, rebuild each affected
  partitioned index after upgrading. Index optimization retains the old word
  fragments, so searches can miss older rows until the rebuild. For example,
  searching for `नमस्ते` now looks for one term where an older index stored two.
  Historical unpartitioned indices continue to use their original word boundaries.
  Use any one of the SDKs below with the original column, index name, and options.

    === "Python"

        ```python
        dataset.create_scalar_index(
            column, "INVERTED", name=index_name, replace=True, **original_options
        )
        ```

    === "Rust"

        ```rust
        use lance::index::DatasetIndexExt;
        use lance_index::IndexType;

        dataset
            .create_index_builder(&[column], IndexType::Inverted, &original_params)
            .name(index_name.to_owned())
            .replace(true)
            .await?;
        ```

    === "Java"

        ```java
        import java.util.List;
        import org.lance.index.IndexOptions;
        import org.lance.index.IndexType;

        dataset.createIndex(
            IndexOptions.builder(List.of(column), IndexType.INVERTED, originalIndexParams)
                .withIndexName(indexName)
                .replace(true)
                .build());
        ```

* With `analyzer="code"` and `split_identifiers=True`, full-text search now
  finds `__init__` by its subword `init`. Rebuild existing indices that use
  identifier splitting after upgrading so searches for `init` include older
  rows. If the index also uses `preserve_original=False`, even a query for
  `__init__` can miss older rows until the rebuild. With the default
  `preserve_original=True`, the original spelling still matches. Call
  `create_scalar_index(column, "INVERTED", name=index_name, replace=True, ...)`
  with the original options. Indices with the default `split_identifiers=False`
  need no rebuild. See [Maintain full-text indexes](full_text_search.md#maintain-full-text-indexes).

* The code analyzer also keeps plural acronyms together when splitting
  identifiers. A query for `user_ids` now matches `userIDs`, and both `URL`
  and `URLs` match `parseURLs`. It also keeps `IPv` together in `IPv6Address`.
  Rebuild existing code indices with `split_identifiers=True` and the same
  options as above. With either value of `preserve_original`, AND and phrase
  queries can miss older rows until the rebuild because their stored subwords
  and positions differ.

* If a code index uses `index_operators=True`, rebuild it after upgrading.
  The analyzer now splits operators that start with an angle bracket, such as
  `>>`, `>=`, and `<-`, and recognizes `?.`, `..`, `..=`, and `...`. Searches for
  affected terms can miss older rows until the rebuild. For example, a
  phrase query for `Vec<i32>` can miss older rows containing `Vec<Vec<i32>>`.
  Update readers before rebuilding so they generate the same terms as the
  index. Call `create_scalar_index(column, "INVERTED", name=index_name, replace=True, ...)`
  with the original options. Incremental optimization keeps existing postings.

* With `analyzer="code"` and `split_identifiers=True`, a search for
  `variable` now matches `日本語Variable`. Numeric splitting also recognizes
  Unicode numbers, so an ASCII phrase query for `utf8` matches `ｕｔｆ８` with
  the default ASCII folding. If your data contains affected identifiers,
  upgrade readers and fully rebuild the index with its original options.
  Until then, AND and phrase queries can miss older rows even when
  `preserve_original=True`. Follow the rebuild examples above.

* Full-text dataset searches previously treated Python's `fuzziness=None` and
  Java's `Optional.empty()` as exact matching. These values now choose the
  edit distance for each analyzed term based on its length. To keep exact
  matching, pass `fuzziness=0` to Python's `MatchQuery` or `Optional.of(0)`
  to Java's `FullTextQuery.match`. Omitting the fuzziness argument in either
  language also selects exact matching. See
  [Boolean and fuzzy queries](full_text_search.md#boolean-and-fuzzy-queries).

* In Python, an exception raised by a UDF passed to `add_columns` or
  `LanceFragment.merge_columns` now reaches the caller as that exception,
  instead of `OSError` (`add_columns`) or `ValueError` (`merge_columns`).
  Code that catches `OSError`/`ValueError` around these calls to handle UDF
  failures needs to catch the UDF's exception type instead.

## Unreleased: Rust Storage API

This is a source-level breaking change with no deprecated aliases. Update
imports and call sites together. Dataset files, URI schemes, storage option
keys, and `LANCE_OBJECT_STORE_*` environment variables are unchanged.

| Previous name | New name |
| --- | --- |
| `lance_io::object_store` | [`lance_io::storage`](https://github.com/lance-format/lance/blob/main/rust/lance-io/src/storage.rs) |
| `ObjectStore` | `Storage` |
| `ObjectStoreExt` | `StorageExt` (for `exists`) |
| `ObjectStore::list`, `ObjectStore::list_objects` | `Storage::list(prefix)` with `Option<&Path>` |
| `ObjectStore::read_dir_all(dir, None)` | `Storage::list(Some(dir))` |
| `ObjectStore::read_dir_all(dir, cutoff)` | `Storage::list_with_options(Some(dir), ListOptions::default().with_unmodified_since(cutoff))` |
| `ObjectStore::list_with_offset(prefix, &key)` | `Storage::list_with_options(prefix, ListOptions::default().with_offset(key))` |
| `ObjectStore::read_one_range` | `Storage::read_range` with `Range<u64>` |
| `ObjectStore::read_range` | `Storage::read_range_raw` |
| `ObjectStoreParams` | `StorageParams` |
| `ObjectStoreProvider` | `StorageProvider` |
| `ObjectStoreRegistry` | `StorageRegistry` |
| `ObjectStoreRegistryStats` | `StorageRegistryStats` |
| `WrappingObjectStore` | `BackendWrapper` |
| `calculate_object_store_prefix` | `calculate_storage_prefix` |
| `calculate_object_store_prefix_for_match` | `calculate_storage_prefix_for_match` |
| `ReadParams::store_options` | `ReadParams::store_params` (matches `WriteParams::store_params`) |
| `object_store` field on `CloudObjectReader`, `TableStorage`, `TableState`, `TargetBaseInfo`, `GenerationWrite` and `FsFixture` | `storage` |
| `Dataset::object_store`, `Dataset::with_object_store` | `Dataset::storage`, `Dataset::with_storage` |
| `object_store` method on `Table`, `TableStorage` and `BlobFile` | `storage` |
| `CommitBuilder::with_object_store` (dataset and table) | `CommitBuilder::with_storage` |
| `DatasetBuilder::build_object_store`, `TableBuilder::build_object_store` | `DatasetBuilder::build_storage`, `TableBuilder::build_storage` |
| `TableView::storage()` | `TableView::table_storage()` (returns `TableStorage`) |
| `TableView::object_store(base_id)` | `TableView::storage(base_id)` (returns an `Arc<Storage>` on success) |
| `resolved_object_store` on `TableStorage` and `TableView` | `resolved_storage` |
| `TableState::set_object_store` | `TableState::set_storage` |
| `TableState::clear_base_object_stores` | `TableState::clear_base_stores` |
| `with_object_store_wrappers` on `Dataset`, `Table` and `TableView` | `with_backend_wrappers` |
| `StorageOptions::object_store_cache_prune_threshold` | `StorageOptions::storage_cache_prune_threshold` |
| `lance_io::utils::testing::TestObjectStoreProvider` | `lance_io::utils::testing::TestStorageProvider` |
| `OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION` | `STORAGE_CACHE_PRUNE_THRESHOLD_OPTION` |

Import `ListOptions` from `lance_io::storage`. Both recursive listings return
a stream of files that owns its prefix. They retry transient failures from
the initial offset until the first file arrives. After that, ordered stores
resume after the last scanned key. Unordered stores propagate the error to
avoid skipping files. The offset is an exclusive full key. The modification
cutoff includes files modified exactly at the cutoff. Use
`Storage::list_with_delimiter` for immediate children and directory prefixes.

Both range methods take half-open byte ranges. **Existing calls to
`read_range` can still compile with different behavior.** Use `read_range_raw`
to preserve the backend response, including possible short reads at EOF.
The new `read_range` uses `Storage::open` for native local reads, remote
reader retries and reader I/O accounting. For repeated reads, reuse the
reader returned by `open` and call `get_range_u64`.

All fallible `Storage` methods now return `lance_io::storage::Result<T>`.
Listing and removal streams yield that result for each item. Match
`storage::Error` before converting it to `lance_core::Error` if you need
to distinguish invalid paths, permission failures, or write conflicts.
Conversion preserves `NotFound`, `InvalidInput` and `NotSupported`. For example,
`Dataset::deep_clone` now reports a missing managed blob payload as
`lance_core::Error::NotFound` (previously `IO`). Malformed paths in caller
URIs produce `InvalidInput`. Other storage errors become `IO`, including
`InvalidPath` for an invalid key returned by a backend and `External` errors
from readers and callbacks.

Python and Java callers can keep their existing exception handlers for
invalid configuration. For example, a `block_size` of `"64KiB"` still raises
`ValueError` in Python's `LanceFileReader` and `IllegalArgumentException` in
Java's `Dataset.open`. Specify the number of bytes as `"65536"`. Unsupported
options raise `NotImplementedError` in Python and `UnsupportedOperationException`
in Java.

Custom providers implement `StorageProvider::new_backend` and return a
`BackendConfig` containing a `StorageBackend`. Wrap this backend with
`BackendWrapper` or adapt an existing Arrow store as described in the
[Rust storage API](object_store.md#rust-storage-api).

### Refreshing AWS credentials

Replace `DatasetBuilder::with_aws_credentials_provider` with
`DatasetBuilder::with_storage_options_provider`. If you previously set
`ObjectStoreParams::aws_credentials` or called `ObjectStoreParams::with_aws_credentials`,
set `StorageParams::storage_options_accessor` to
`Some(Arc::new(StorageOptionsAccessor::with_provider(provider)))`.

Have the provider fetch a fresh session on each call. Return the expiration
as a decimal Unix timestamp in milliseconds so Lance can refresh the session
before it expires. In this example, `fetch_session` is your credential service
and `role` identifies the credential scope for caching.

```rust
use std::{collections::HashMap, sync::Arc};
use lance::dataset::builder::DatasetBuilder;
use lance_io::storage::StorageOptionsProvider;

#[derive(Debug)]
struct Credentials { role: String }

#[async_trait::async_trait]
impl StorageOptionsProvider for Credentials {
    fn provider_id(&self) -> String {
        self.role.clone()
    }

    async fn fetch_storage_options(&self) -> lance_core::Result<Option<HashMap<String, String>>> {
        let session = fetch_session(&self.role).await?;
        Ok(Some(HashMap::from([
            ("aws_access_key_id".into(), session.access_key_id),
            ("aws_secret_access_key".into(), session.secret_access_key),
            ("aws_session_token".into(), session.session_token),
            ("expires_at_millis".into(), session.expires_at_millis.to_string()),
        ])))
    }
}

let provider = Arc::new(Credentials { role: "reader".into() });
let dataset = DatasetBuilder::from_uri("s3://bucket/table.lance")
    .with_storage_options_provider(provider)
    .load().await?;
```

### Python provider wheels

Use `lance.StorageRegistry` in place of `lance.ObjectStoreRegistry`. The
extension classes are now `_StorageRegistry` and `_StorageProvider`.
External wheels using `_StorageProvider.from_capsule` must name their Rust
trait-object capsule `lance_storage_provider.v<version>`, where `<version>`
is the exact Lance Cargo package version exposed as `lance.__version__`.
A mismatched name raises `ValueError`. Both wheels must still use identical
Rust toolchains, source, features, and dependency versions. The experimental
C ABI v1 protocol retains `__lance_object_store_provider__()` and
`lance_object_store_provider_abi_v1`.

## 15.0.0

* `DirectoryNamespace` and `RestNamespace` `create_table_version`,
  `describe_table_version`, and `batch_delete_table_versions` now always return the
  corresponding `lance_namespace` response model. In v14, a dict request returned a
  dict; the same dict request is still accepted, but the return type is now a model.
  Read fields through attributes (`response.version.version`,
  `response.version.manifest_path`, and `response.deleted_count` for
  `batch_delete_table_versions`), or call `model_dump()` when a dict is needed.

    ```python
    described = namespace.describe_table_version({"id": table_id, "version": 1})
    manifest_path = described.version.manifest_path
    assert described.version.version == 1
    ```

* Before using [independent covering fields](https://github.com/lance-format/lance/pull/10662),
  upgrade all readers and writers to Lance 15 or later. In Rust, a key on
  field 7 that also carries field 11 can now use `fields: vec![7]` and
  `covering_fields: vec![11]`. The [13.0 suffix layout](#1300) remains
  valid. Use `IndexMetadata::keyed_fields()` to get the keys and
  `dependency_fields()` for all columns the index depends on.

## 14.0.0

* On tables with [stable row IDs](row_ids.md), new `BTREE` indices store row
  addresses. External builders must supply physical addresses in `_rowaddr`
  in place of stable IDs in `_rowid`. Upgrade all writers to Lance 14 or
  later, including compaction jobs, before building or replacing one.
  If a Lance 12 or 13 writer already compacted the table, rebuild the
  affected index after upgrading. See
  [Upgrade Writers Before Using Newer Indices](#upgrade-writers-before-using-newer-indices).

* In a Rust `ScalarIndexPlugin`, add `index_version: u32` after
  `index_details` in `load_index`. Use the supplied version to select the
  reader for the stored index.

* Rust callers of `lance_linalg::distance` should replace
  `l2_distance_batch` and `dot_distance_batch` with
  `l2_distance_batch_into` and `dot_distance_batch_into`. Pass a mutable
  `f32` slice with one slot per vector as the last argument. The corresponding
  trait methods are `L2::l2_batch_into` and `Dot::dot_batch_into`. For
  `lance_index::vector::kmeans::compute_partition`, provide one scratch slot
  per centroid.

* If your Rust code names the type of a parsed JSON path, switch from
  `jsonb::jsonpath::JsonPath` to `lance_jsonb::jsonpath::JsonPath` when
  calling Lance's JSON functions.

## 13.0.0

* Rust callers constructing `WriteParams` with a complete struct literal
  should add `file_writer_options: None` to keep the previous defaults.
  If you set `max_page_bytes`, use a positive value.

* Remove the `max_field_id` argument from Rust `FileFragment::merge_columns`.
  Lance derives the field IDs from the dataset manifest. The Python and Java
  calls are unchanged.

* When constructing Rust `IndexMetadata` in Lance 13 or 14, set
  `covering_fields: vec![]` if the index carries no extra columns.
  Otherwise append the carried column IDs after the keys in `fields` and
  repeat that suffix in `covering_fields`. For example, an index keyed on
  field 7 that carries field 11 needs `fields: vec![7, 11]` and
  `covering_fields: vec![11]`. At least one key must precede the suffix.

* In Rust full-text extensions, replace `JsonTextStream::new` with
  `JsonTextStream::try_new(stream, column)?`. It now rejects a column
  that does not contain JSON. Add a `FtsQuery::CombinedFields` arm to
  exhaustive matches on full-text queries.

## 12.0.0

* Upgrade writers before creating indices that older writers cannot read.
  Lance 12 is the first release that preserves these indices on commit.
  See [Upgrade Writers Before Using Newer Indices](#upgrade-writers-before-using-newer-indices)
  for the limits of this protection.

* To use a JSON path index, compare a typed value. For an indexed string,
  use `json_get_string(data, 'kind') = 'click'` in place of
  `json_extract(data, 'kind') = '"click"'`. For an indexed integer, use
  `json_get_int(data, 'age') = 25`. Keep `json_extract` if you need
  serialized JSON text. Lance evaluates that expression without the path index.

* Namespace clients constructing a `MergeInsertIntoTableRequest` should pass
  a nonempty list of distinct field paths in `on`, even for one key
  (`["id"]`). In an HTTP query string, repeat the parameter for a composite
  key, for example `on=region&on=id`.

* Rust `WrappingObjectStore` implementations must provide `wrap_paginated`.
  Return `Some(original)` if paginated listings can pass through unchanged.
  Return `None` if the wrapper filters or rewrites paths so that listings go
  through `wrap`.

* When constructing a Rust `ManifestLocation`, set `identity: None` if
  the store does not issue record identities. Stores that issue identities
  must check the predecessor atomically when reserving a new version in
  `put_if_predecessor` and check the identity before removing a record in
  `forget_version`.

* Rust distributed writers should replace `DataFileTarget::open_part` with
  `Dataset::write_data_file_part` and assemble the returned parts with
  `Dataset::concat_data_file_parts`. Keep the same dataset and base mapping
  across workers. Stop all users of the parts before removing staging files.
  After committing the file, call `target.finish(dataset).await?`.
  Reserve `target.cleanup(dataset).await?` for abandoned writes because it
  also removes the final file and blob payloads.

* Rust code reading MemWAL shard manifests should use
  `ShardManifestStore::latest` for a cached read and `refresh_latest` for
  a fresh one. Replace direct calls to `write` with `initialize_shard`,
  `claim_epoch`, or `commit_update` as appropriate for the operation.

## 11.0.0

* `document_granularity="list_element"` requires v3 reader capability,
  independently of the posting format. See
  [Upgrade Writers Before Using Newer Indices](#upgrade-writers-before-using-newer-indices).

## 10.0.0

* Blob reads retain nulls and preserve request order by default. In Python, handle
  `None` in the payload returned by `read_blobs` and `read_blob_ranges`,
  and in the file list returned by `take_blobs`. A valid empty payload is
  still `b""`. Use `data is None` instead of a truthiness check to tell
  them apart. In Rust, handle `Option<BlobFile>` and `Option<Bytes>`.
  In Java, check each element returned by `takeBlobs` for `null`.

* Rust compaction extensions must make `IndexRemapperOptions::create_remapper`
  async. Await the result and handle `Ok(None)` when there are no indices to
  remap. A rewrite can then omit `row_addrs`.

* Custom Rust cache backends should store `InternalCacheKey` directly or
  persist the 16 bytes from `into_bytes()` and restore them with
  `InternalCacheKey::from_bytes`. Replace `with_backend_and_prefix` with
  `with_backend(...).with_key_prefix(...)`.

## 9.0.0

* Unless overridden, newly created FTS indexes use format v2. The code analyzer
  and `block_size=256` require format v3, so readers must support v3 before an
  index using either option is created. Lance 9.0.0 and later support format
  v3. Writers on 12.0.0 or later never remove an index they cannot read. See
  [Upgrade Writers Before Using Newer Indices](#upgrade-writers-before-using-newer-indices).

* To keep new indexes readable by nodes that support at most format v1 or v2,
  set `format_version` in the index creation parameters, or set
  `LANCE_FTS_FORMAT_VERSION` for a rollout-wide override. Formats v1 and v2
  require the text analyzer and `block_size=128`. A code index cannot use
  format v1 or v2: when `LANCE_FTS_FORMAT_VERSION` is set to `1` or `2`,
  creating a code index fails unless `format_version=3` is passed explicitly,
  because an explicit `format_version` takes precedence over the environment
  variable.

* Operations that maintain an existing FTS index, including append, incremental
  indexing, optimize, and mem-wal maintained-index flush, preserve its format
  version.

## 8.0.0

* Upgrade readers to Lance 8 or later before creating or rewriting an
  `IVF_RQ` index, including a one-bit index. New indices use a raw-query
  distance estimator at every bit width. An older reader can return an
  incorrect ranking even when the query succeeds. Multi-bit indices
  (`num_bits >= 2`) also use a new blocked code layout. Lance 8 can still
  read existing one-bit indices that use the residual-query estimator.

* In Rust `Query` literals, set `approx_mode: ApproxMode::Normal` for the
  default search mode. Regenerate ANN protobuf bindings to include the
  new `approx_mode` field.

* Before changing an indexed column's type with `alter_columns`, record its
  index options and call `drop_index` for each attached index. Cast the
  column, then recreate the indices with compatible options. The cast now
  fails if an index is still attached.

* In Python, compare `describe_indices()` field names against full paths.
  For a nested field, match `meta.lang` instead of `lang`. The deprecated
  `list_indices()` reports these paths in each segment's `fields` list.

* For distributed `BTREE` and `BITMAP` builds, replace the shard and
  `merge_index_metadata` workflow. On each worker, call
  `create_index_uncommitted(column, index_type, fragment_ids=...)` for
  disjoint fragments. Pass the returned segments to
  `commit_existing_index_segments(index_name, column, segments)` on the driver.

* Rust file writers now return a summary. Replace
  `let rows = writer.finish().await?;` with
  `let rows = writer.finish().await?.num_rows;`. Python's
  `lance.file.LanceFileWriter.close()` still returns the row count on the
  first call. Subsequent calls return `None`. Custom Rust
  `IndexWriter` implementations must return an `IndexFile` from both
  `finish` and `finish_with_metadata`.

* Code using the generated FM index protobuf type should replace
  `FMIndexIndexDetails` with `FMIndexDetails`.

* The `IndexSegmentBuilder` API has been removed from Rust, Python, and Java.
  This API was deprecated by the distributed indexing flow based on
  `create_index_uncommitted`, `merge_existing_index_segments`, and
  `commit_existing_index_segments`, but remained in the codebase as a parallel
  way to plan and publish staged index segments.

* Callers should now publish staged segment outputs directly with
  `commit_existing_index_segments(...)`. If multiple staged outputs should be
  combined into a larger physical segment first, callers should explicitly group
  those outputs and call `merge_existing_index_segments(...)` for each group
  before committing the final segment list.

* The old builder's `target_segment_bytes` automatic size-based grouping has no
  direct replacement. Distributed index drivers that used it should choose
  segment groups themselves, then pass each group to
  `merge_existing_index_segments(...)`.

## 6.0.0

* When using the Rust `FileReader` API, await `read_tasks`,
  `read_stream_projected`, and `read_stream` before consuming the stream.
  For example, use
  `reader.read_stream(params, batch_size, batch_readahead, filter).await?`.
  Initialization now runs on the awaiting task.

* Rust code passing tokenizer types to Lance should import them from
  `lance_tokenizer`, for example `lance_tokenizer::TextAnalyzer` and
  `lance_tokenizer::Language`. Existing full-text indices need no rebuild
  for this change.

## 5.0.0

* The default data storage version changed from 2.0 to 2.1. This affects the `column_indices`
  field in the `DataFile` protobuf message. In 2.0, every field (including non-leaf fields like
  struct containers and list containers) was assigned a sequential column index. In 2.1, non-leaf
  fields (unpacked structs, list containers) are assigned `-1` instead since their validity
  information is now folded into repetition/definition levels. Only leaf fields and packed structs
  are assigned column indices.

    For example, given the schema:

    ```
    x: i32, y: [f32], z: { a: i32 }
    ```

    The fields (in depth-first order) are:

    | Field ID | Field         |
    |----------|---------------|
    | 0        | `x` (i32)     |
    | 1        | `y` (list)    |
    | 2        | `y.item` (f32)|
    | 3        | `z` (struct)  |
    | 4        | `z.a` (i32)   |

    In **2.0**, `column_indices` = `[0, 1, 2, 3, 4]` — every field gets a column.

    In **2.1**, `column_indices` = `[0, -1, 1, -1, 2]` — non-leaf fields (`y` and `z`) get `-1`.

* This change only affects advanced users who construct `DataFile` messages directly, for example
  when building operations by hand for `Dataset.commit`. Normal read and write paths are
  unaffected.

* To opt back to 2.0 format, set `data_storage_version="2.0"` when creating a dataset.

## 4.0.0

* Distributed vector index builders should stop sharing a staging UUID
  and merging worker metadata with `merge_index_metadata`. Each worker
  writes a separate segment with `create_index_uncommitted`. In Lance 4,
  the Python driver calls
  `dataset.create_index_segment_builder().with_segments(segments).build_all()`
  and passes the result to `commit_existing_index_segments`. If you are
  upgrading to Lance 8 or later, use the [segment publishing steps for Lance 8](#800).

* If you tune full-text index builds, review the memory budget per worker.
  The default `LANCE_FTS_PARTITION_SIZE` rose from 256 to 2048 MiB.
  To retain the previous limit, set `LANCE_FTS_PARTITION_SIZE=256`.
  The builder no longer uses `LANCE_FTS_TARGET_SIZE`.

## 3.0.0

* In Java, pass a string instead of a `WriteParams.LanceFileVersion`
  constant. For example, use
  `builder.withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_0)`.
  Read an existing dataset's version with `dataset.getLanceFileFormatVersion()`.

* Namespace implementations must support `declare_table` (Java
  `declareTable`). Replace calls to `create_empty_table` and
  `createEmptyTable`. The SDK no longer falls back to the old operation.

* Rust callers of index builders that now require a progress callback can
  pass `Arc::new(lance::index::NoopIndexBuildProgress)` to keep progress
  reporting disabled. Remove calls to `IvfShuffler::with_buffer_size`.
  The shuffler no longer buffers batches for each partition.

## 2.0.0

* New datasets use V2 manifest paths by default. If a reader predates
  Lance 0.17.0, upgrade it or create the dataset with
  `lance.write_dataset(data, uri, enable_v2_manifest_paths=False)`.
  Existing datasets keep their naming scheme.

* Vector searches with no distance metric use the index metric, or L2
  without an index. An explicit metric that differs from the index metric
  triggers a flat search. In Rust, set the `metric_type` field on
  `Query` to `None` to use the default or
  `Some(DistanceType::L2)` to require L2.

* If you rely on a generated index name, use the returned metadata or
  specify a name when building the index. Rust `create_index` now returns
  `IndexMetadata` and Java `createIndex` returns an `Index`. Python
  `create_index` still returns the dataset.

* Update plan parsers that read `cumulative_cpu`. The new `elapsed`
  field measures wall time, including I/O. Timings of parallel operators
  can overlap.

* Rust scalar indices must return `NullableRowAddrSet::new(selected, nulls)`
  in `SearchResult` variants. Include rows where the predicate evaluates
  to null so that negating the predicate does not select them.

* When constructing Rust `ObjectStoreParams`, use
  `storage_options_accessor` for static options and dynamic providers.
  For example, set it to
  `Some(Arc::new(StorageOptionsAccessor::with_static_options(options)))`
  for a fixed set of options.

## 1.0.0

* Lance SDKs now use a [shared semantic version](../community/release.md#release-versioning).
  Keep the package version separate from the on-disk format version.

## 0.39

* The `lance` crate no longer re-exports utilities from `lance-arrow` such as `RecordBatchExt` or `SchemaExt`.  In the
short term, if you are relying on these utilities,  you can add a dependency on the `lance-arrow` crate.  However, we
do not expect `lance-arrow` to ever be stable, and you may want to consider forking these utilities.

* Previously, we exported `Error` and `Result` as both `lance::Error` and `lance::error::Error`.  We have now reduced
this to just `lance::Error`.  We have also removed some internal error utilities (such as `OptionExt`) from the public
API and do not plan on reintroducing these.

* The Python and Rust `dataset::diff_meta` API has been removed in favor of `dataset::delta`, 
which returns a `DatasetDelta` that offers both metadata diff through `list_transactions` and data diff 
through `get_inserted_rows` and `get_updated_rows`.

* Some other minor utilities which had previously been public are now private.  It is unlikely anyone was utilizing
these.  Please open an issue if you were relying on any of these.

* The `lance-namespace` Rust crate now splits into `lance-namespace` that contains the main `LanceNamespace` trait 
and data models, and `lance-namespace-impls` that has different implementations of the namespace. 
The `DirectoryNamespace` and `RestNamespace` interfaces have been refactored to be more user friendly.
The `DirectoryNamespace` also now uses Lance ObjectStore for IO instead of directly depending on Apache OpenDAL.

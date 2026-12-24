# Migration Guides

Lance aims to avoid breaking changes when possible. The Python API is stable, and breaking changes are generally
communicated via deprecation warnings for 1–2 months before removal. The Rust public API is still evolving, and any
breaking change across the Rust crates (`lance*`), Python package (`pylance`), or Java SDK (`org.lance:lance-core`)
increments the shared major version number.

### Release and Format Versioning

- **Shared package versions (`1.0.0` and later)**: Following `0.39`, Lance adopted strict [semantic versioning](../community/release.md#release-versioning) starting at `1.0.0`. All language SDKs share the same release version. Major versions not listed on this page contained breaking changes limited to narrow or internal Rust traits that do not require migration steps for standard SDK callers (see the [GitHub Releases](https://github.com/lance-format/lance/releases) for full changelogs).
- **On-disk format versions (`2.0`, `2.1`, `2.2`, `2.3`)**: Package release versions are independent of the dataset `data_storage_version`. Upgrading the SDK does not rewrite existing tables or force a file format upgrade. See [Choosing a data file version](read_and_write.md#choosing-a-data-file-version) for format compatibility details.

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
    | Adding a `decimal32` or `decimal64` column to an existing table | `decimal32_and_decimal64` |
    | Setting metadata on a fragment or an index segment | `object_metadata` |
    | Creating a full-text index with covering columns | `object_metadata` and `independent_covering_fields` |
    | Committing another index whose covering columns are not the last of its `fields` | `independent_covering_fields` |
    | Committing an index segment with local fragment aliases | `local_fragment_aliases` |
    | Committing a deletion file with an explicit path | `deletion_file_paths` |

    ```python
    ds.update_features(enable=["mixed_data_file_versions"])
    ```

    New tables get edition 12, which has `mixed_data_file_versions` and
    `covered_index_metadata`. Versions of Lance before 12.0 cannot open them. Create
    a table with `edition="1"` or `edition="6"` to keep older versions working.

    A table that has `lance.deletions.inline_max_bytes` or `lance.row_lineage.spill`
    set but has not used it yet now ignores the setting without an error. Set it again,
    or enable `inline_deletions` or `spilled_row_lineage`, to turn it back on.

* The `simple` and `code` full-text tokenizers now keep Unicode combining marks
  inside words. If your indexed text contains such marks, rebuild each affected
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

## 11.0.0

* `document_granularity="list_element"` requires v3 reader capability,
  independently of the posting format.

## 9.0.0

* Unless overridden, newly created FTS indexes use format v2. The code analyzer
  and `block_size=256` require format v3, so readers must support v3 before an
  index using either option is created.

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

## 7.2.0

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

## 1.0.0

* The `SearchResult` returned by scalar indices must now output information about null values.
  Instead of containing a `RowIdTreeMap`, it now contains a `NullableRowIdSet`. Expressions that
  resolve to null values must be included in search results in the null set. This ensures that
  `NOT` can be applied to index search results correctly.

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

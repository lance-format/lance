# Lance Test data

Most test cases can be generated from previous versions of Lance format. However
some require files written by previous versions of Lance.

The folders correspond to the versions of Lance that generated the files. Each
folder contains a `datagen.py` script that generates one or more lance datasets.

## List of datasets

* `v15.0.0/json_text/json_text.lance`: A table written by Lance 15.0.0 whose
  `lance.json` column holds the JSON documents themselves instead of the JSONB
  encoding. `@lancedb/lancedb` 0.42.1, which embeds Lance 15.0.0, writes this
  shape. A reader must return the documents and still reject bytes that are not
  JSON. `datagen.py` regenerates it with pylance 15.0.0.

* `v14.0.3/blobs/promoted_lists.lance`: A 2.2 table created by promoting
  legacy Blob items inside `List` and `LargeList`. Its manifest retains the
  original list tags alongside the promoted Blob v2 items.

* `v14.0.2/stable_row_id_*.lance`: Seven datasets written by Lance 14.0.2 with
  stable row IDs enabled. They cover a contiguous `Range`, sparse
  `RangeWithHoles`, dense `RangeWithBitmap`, `SortedArray` with both 16-bit and
  32-bit offsets, an unsorted `Array` from a reverse-order merge, and inline
  row version sequences with multiple update versions. `expected.json` records
  the exact `_rowid`, `_row_created_at_version`, and
  `_row_last_updated_at_version` values plus the `next_row_id` high-water mark
  of the writer. `datagen.py` regenerates the datasets and expected values with
  pylance 14.0.2.

* `v14.0.2/blob_v2_raw_reader/blob_v2_raw.lance`: A raw v2.2 file written by
  the Lance 14.0.2 `LanceFileWriter` with two top-level Blob v2 columns and one
  nested Blob v2 column. It contains an ordinary `id` column, inline payloads,
  nulls, and empty values. The writer stores each Blob's descriptor children as
  anonymous root fields, so the fixture reproduces the released raw-reader
  failure. `datagen.py` regenerates it with pylance 14.0.2 and asserts that the
  released reader still rejects the footer.

* `v7.1.0/btree_range.lance`: A range-partitioned BTree written by Lance 7.1.0.
  Two page files share one lookup. The value 2 spans the partition boundary.

* `v7.0.0/ivf_rq8_fast.lance` and `v0.38.0/ivf_rq4_matrix.lance`: Multi-bit
  IVF_RQ datasets written before split ex-code columns existed (Lance 0.38.0
  through 7.0.0). Both store 80 normalized vectors across two fragments as
  1-bit sign codes over `dim * num_bits` rotated dimensions with the residual
  query estimator and four storage columns (`_rowid`, `_rabit_codes`,
  `__add_factors`, `__scale_factors`). `v7.0.0` uses fast rotation with
  `num_bits=8` and `code_dim=128`; `v0.38.0` uses dense matrix rotation with
  `num_bits=4` and omits `code_dim` from its JSON metadata.

* `v6.0.1/wrapped_bitpacked_levels.lance`: Synthetic nullable half-float lists
  with a dense prefix and a long null run. The legacy writer wraps a mini-block
  structural count at 65,536; its out-of-line bitpacked buffers retain all levels.
  `test_data/v6.0.1/datagen.py`, run with pylance 6.0.1, regenerates it.

* `v0.7.5/with_deletions`: This is a simple table created with deletions. It is
  written in a version of Lance that did not record the `Fragment.physical_rows`
  or `DeletionFile.num_deleted_rows`, so these values are not present in the
  file. Writers can copy this table and migrate it by filling in those new
  fields.
* `v0.8.0/migrated_from_v0.7.5`: This table was originally as above, but was
  **incorrectly** migrated from v0.7.5. The `Fragment.physical_rows` field is
  incorrect, as it was filled in with the row count (after deletions). Readers
  should know to ignore these stats. Writers should correct the statistics.
* `v0.8.14/corrupt_index`: This dataset has a vector index whose fragment
  bitmap is incorrect and cannot be trusted.  If the writer version is 0.8.14
  or older then bugs may occur when searching this kind of dataset.  There is
  no good workaround for readers.  Writers should make sure to recompute the
  fragment bitmap when updating indices that were sourced from old versions.
* `v0.10.5/corrupt_schema`: This dataset had `add_columns` and `drop_columns`
  applied to it. In earlier versions of Lance, the field ids were not handled
  correctly, so there are duplicate field ids in the schema. There aren't great
  workarounds for readers. Writers should make sure to check the field ids in
  the schema and re-compute them if necessary.
* `v0.10.15/non_divisible_pq`: This dataset has an 8-bit IVF-PQ index whose
  64-dimensional vectors were divided into 14 sub-vectors. Writers at this
  version silently omitted the final eight dimensions from the PQ codebook.
  Readers should preserve that prefix-only search behavior.
* `v0.18.2/ivf_hnsw_sq` and `v0.24.1/ivf_flat_single_partition`: v3 vector
  indices whose `auxiliary.idx` file retains the legacy `__ivf_part_id`
  column (`_rowid`, `__ivf_part_id`, code/vector). Releases before 0.21.0
  wrote it for all shuffled partitions; releases 0.23.0 through 0.25.0 wrote
  it for single-partition indices when shuffling was skipped. Readers drop
  `__ivf_part_id` on load so search, compaction, and index optimization merge
  cleanly with newly written 2-column batches.
* `v0.16.1/legacy_ivf_hnsw_pq`, `v0.18.2/ivf_hnsw_pq` and
  `v0.24.1/ivf_hnsw_pq`: IVF_HNSW_PQ indices from releases before 0.25, whose
  PQ storage metadata names the bit width `num_bits` instead of `nbits` and has
  no `transposed` key before 0.19.2. 0.16.1 wrote the legacy v1 file (0, 2),
  with an L2 and a Dot index; readers refuse it and ask for a rebuild. 0.18.2
  and 0.24.1 wrote the v3 index layout in a Lance 2.0 file (0, 3), in two
  fragments. 0.24.1 also recorded empty index details, which readers fill in
  from that metadata.
* `v0.19.2/legacy_ivf_pq_4bit_unpacked` and `v0.24.1/legacy_ivf_pq_4bit`:
  Legacy (v1) IVF-PQ indices built with `num_bits=4` over the same 512 rows,
  split over four fragments so compaction has to remap the index. Before
  0.25.0, `create_index("IVF_PQ")` wrote this file version by default. 0.24.1
  packs two 4-bit codes per byte, as every writer since 0.20.0 does; 0.19.2
  wrote one code per byte. Readers should search the packed layout, and refuse
  the other with a request to rebuild while compaction keeps its bytes.
* `v0.24.1/legacy_ivf_pq_4bit_unpacked_appended`: The
  `v0.19.2/legacy_ivf_pq_4bit_unpacked` dataset after Lance 0.24.1 appended 64
  rows and an append-only optimize, which added a packed delta segment next to
  the unpacked one. Readers should refuse search, and an optimize that indexes
  new rows next to the unpacked segment or merges it, as they do on the 0.19.2
  layout.
* `v14.0.3/legacy_ivf_pq_4bit_misremapped`: The `v0.24.1/legacy_ivf_pq_4bit`
  dataset after a delete and a compaction on Lance 14.0.3. Releases from
  0.20.0 through 14.0.3 read packed 4-bit pages at one byte per code, so the
  compaction wrote misread codes and row ids into the remapped index, at one
  byte per code. Readers should treat it like the 0.19.2 layout.
* `v0.27.1/pq_in_schema`: This dataset uses the old method of storing the PQ
  metadata in the schema metadata in the index file. We switched to storing them
  in a global buffer in https://github.com/lancedb/lance/pull/3829, but still
  need to be able to read the old format.
* `v0.34.0/fts_blank_details`: A partitioned FTS index (`ws_idx` with
  `base_tokenizer="whitespace"`, `lower_case=False`, `stem=False`,
  `with_position=True`) written by Lance 0.34.0. The manifest carries a blank
  `InvertedIndexDetails` message (pre-#4584), while `metadata.lance` stores the
  real parameters.
* `v3.0.1/fts_v1` and `v4.0.1/fts_v2`: These datasets cover the supported FTS
  layouts written by stable Lance releases. Each fixture contains posting lists
  that cross the layout's block boundary and positions used by phrase queries.
  The v1 fixture also retains the retired `skip_merge` parameter written by Lance
  3.0.1.
* `v8.0.0/decimal_zonemap`: This dataset has a Decimal128 ZoneMap whose non-null
  values have null min/max statistics because Decimal extrema were not computed
  by Lance 8.0.0.
* `v8.0.0/blobs/v2.0.lance` and `v8.0.0/blobs/v2.1.lance`: Legacy Blob
  columns containing a payload, null, and empty bytes. These fixtures cover
  reading released files alongside newly appended Blob v2 files.
* `v8.0.0/blobs/v2.2_nulls.lance`: Blob v2 nulls next to empty bytes, at the top
  level and first in a struct at two depths, plus a fragment with only null
  blobs. Lance 8.0 and older stored one more validity layer per page than later
  releases.
* `v10.0.0/null_slot_v2_0.lance` and `v10.0.0/disjoint_v2_1.lance`: Int8
  dictionary columns whose pages store 32-bit indices. Lance 10.0.0 widened
  them for the null slot it appended past the last Int8 key, and for two
  chunks whose dictionaries did not fit Int8 together.
* `v4.0.1/merge_insert_padded_control_words.lance` and
  `v11.0.0/fullzip_padded_control_words.lance`: full-zip pages whose layout
  records no control-word bits but which hold a zero byte before each value.
  Lance 4.0.1 wrote them for a binary column updated by a merge_insert of some
  columns (#6338); Lance 11.0.0 still wrote them for `FixedSizeList<Struct>`
  columns, binary and fixed-width, in a file whose slice of the list validity
  bitmap had no nulls.

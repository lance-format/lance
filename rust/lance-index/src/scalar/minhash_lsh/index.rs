// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! One segment of a MinHash LSH index: opening its files, candidate lookup
//! through the page table, refining candidates against the signature table,
//! prewarming, and the rebuilds that update, remap or merge segments.

use super::*;
use crate::metrics::{get_cached, get_reserved, is_resident, reserve_index_load, reserve_with};
use crate::progress::{IndexBuildProgress, noop_progress};
use crate::scalar::RowAddrTranslatorRef;
use lance_arrow::deepcopy::deep_copy_batch_sliced;
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheLoadOrigin,
};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_io::read_budget::{BudgetReader, Reservation};

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// A heap pays for itself only when enough buckets have mostly distinct heads.
/// The bounded sample delays heap construction until there are enough emitted
/// candidates to estimate overlap. Every window is reconsidered so dense
/// clusters cannot permanently disable the heap; the wider return threshold
/// avoids bouncing between strategies.
const HEAP_MIN_BUCKETS: usize = 32;
const HEAP_SAMPLE_CANDIDATES: usize = 64;

use arrow_array::BooleanArray;
use arrow_select::filter::filter_record_batch;
use futures::future::try_join_all;
use smallvec::SmallVec;

/// One logical page of `bands.lance`, cached per page.
#[derive(Debug, DeepSizeOf)]
pub(super) struct BandPage {
    batch: RecordBatch,
}

impl BandPage {
    fn try_from_batch(batch: &RecordBatch) -> Result<Self> {
        let page = Self {
            // A page read with other pages must not pin their buffers in the cache.
            batch: deep_copy_batch_sliced(batch)?,
        };
        page.columns()?;
        Ok(page)
    }

    fn columns(&self) -> Result<(&[u64], &[u32])> {
        let corrupt = |message: String| Error::corrupt_file_named(BANDS_FILENAME, message);
        let keys = self
            .batch
            .column_by_name(BAND_KEY_COL)
            .and_then(|column| column.as_primitive_opt::<UInt64Type>())
            .filter(|keys| keys.null_count() == 0)
            .ok_or_else(|| corrupt(format!("{BAND_KEY_COL} is not a non-null UInt64 column")))?;
        let doc_ids = self
            .batch
            .column_by_name(DOC_ID_COL)
            .and_then(|column| column.as_primitive_opt::<UInt32Type>())
            .filter(|doc_ids| doc_ids.null_count() == 0)
            .ok_or_else(|| corrupt(format!("{DOC_ID_COL} is not a non-null UInt32 column")))?;
        Ok((keys.values(), doc_ids.values()))
    }
}

impl CacheCodecImpl for BandPage {
    const TYPE_ID: &'static str = "lance.scalar.MinHashLshBandPage";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        writer.write_ipc(&self.batch)
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let page = Self {
            batch: reader.read_ipc()?,
        };
        page.columns()?;
        Ok(page)
    }
}

#[derive(Debug, Clone)]
struct BandPageKey {
    page: u32,
}

impl CacheKey for BandPageKey {
    type ValueType = BandPage;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("band-page-{}", self.page).into()
    }

    fn type_name() -> &'static str {
        "MinHashLshBandPage"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<BandPage>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.minhashlsh.band-page-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.page);
    }
}

/// `signature_chunk_docs` consecutive documents of the signature table,
/// resident after a prewarm.
#[derive(Debug, DeepSizeOf)]
pub(super) struct SignatureChunk {
    batch: RecordBatch,
}

impl CacheCodecImpl for SignatureChunk {
    const TYPE_ID: &'static str = "lance.scalar.MinHashLshSignatureChunk";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        writer.write_ipc(&self.batch)
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let batch = reader.read_ipc()?;
        let num_hashes = batch
            .column_by_name(SIGNATURE_COL)
            .and_then(|column| column.as_fixed_size_list_opt())
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    SIGNATURES_FILENAME,
                    format!("missing FixedSizeList column {SIGNATURE_COL}"),
                )
            })?
            .value_length() as usize;
        signature_columns(&batch, num_hashes)?;
        Ok(Self { batch })
    }
}

#[derive(Debug, Clone)]
struct SignatureChunkKey {
    chunk: u32,
}

impl CacheKey for SignatureChunkKey {
    type ValueType = SignatureChunk;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("signature-chunk-{}", self.chunk).into()
    }

    fn type_name() -> &'static str {
        "MinHashLshSignatureChunk"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<SignatureChunk>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.minhashlsh.signature-chunk-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.chunk);
    }
}

/// A single segment of a MinHash LSH index.
pub struct MinHashLshIndex {
    params: MinHashLshIndexParams,
    generator: SignatureGenerator,
    bands: Arc<dyn IndexReader>,
    signatures: Arc<dyn IndexReader>,
    page_rows: usize,
    /// Largest band key of each logical page of `bands.lance`.
    page_max_keys: Arc<Vec<u64>>,
    num_docs: usize,
    /// Documents per resident signature chunk; see [`RESIDENT_CHUNK_BYTES`].
    signature_chunk_docs: usize,
    /// Candidates held per level of a search and rows per signature read:
    /// one IO batch of signature rows.
    pub(super) candidate_batch: usize,
    /// Pages a walk reads per round: one IO batch of band rows, shared by the
    /// buckets not yet walked to their end.
    pub(super) window_pages: usize,
    cache: WeakLanceCache,
    frag_reuse_index: Option<MinHashRemapper>,
    signatures_version: u32,
    /// Whether this segment's stored row identifiers are physical row
    /// addresses (format version [`MINHASH_LSH_ROW_ADDR_DOMAIN_VERSION`] or
    /// later) or row ids (an older segment, still supported for reading).
    results_are_row_addresses: bool,
}

impl std::fmt::Debug for MinHashLshIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MinHashLshIndex")
            .field("params", &self.params)
            .field("num_docs", &self.num_docs)
            .field("num_pages", &self.page_max_keys.len())
            .finish()
    }
}

impl DeepSizeOf for MinHashLshIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Pages and signature chunks live in the index cache, which sizes them
        // itself; the parameters are a few strings, not worth counting.
        self.page_max_keys.deep_size_of_children(context)
    }
}

fn metadata_value<'a>(
    metadata: &'a HashMap<String, String>,
    file: &str,
    key: &str,
) -> Result<&'a String> {
    metadata.get(key).ok_or_else(|| {
        Error::corrupt_file_named(file, format!("missing schema metadata key {key}"))
    })
}

/// Checks that `reader` is `file` of a segment built from `params`: the exact
/// schema, the details repeated in the metadata and a supported layout
/// version. Returns the parsed version.
///
/// `expected_schema` takes whether the reader's own schema already has a
/// `_rowaddr` field (vs `_rowid`) -- the signatures file's row-identifier
/// field name depends on the segment's format version, but inspecting the
/// schema directly sidesteps needing the version (from metadata, checked
/// only after the schema itself) to pick which schema to check against.
fn check_index_file(
    reader: &dyn IndexReader,
    file: &str,
    expected_schema: impl Fn(bool) -> SchemaRef,
    params: &MinHashLshIndexParams,
) -> Result<u32> {
    let corrupt = |message: String| Error::corrupt_file_named(file, message);
    let row_addr_domain = reader.schema().field(ROW_ADDR).is_some();
    let expected =
        lance_core::datatypes::Schema::try_from(expected_schema(row_addr_domain).as_ref())?;
    reader
        .schema()
        .check_compatible(&expected, &SchemaCompareOptions::default())
        .map_err(|err| corrupt(format!("schema does not match the expected schema: {err}")))?;
    let metadata = &reader.schema().metadata;
    let index_version: u32 = metadata_value(metadata, file, INDEX_VERSION_META_KEY)?
        .parse()
        .map_err(|err| corrupt(format!("invalid {INDEX_VERSION_META_KEY}: {err}")))?;
    if index_version > MINHASH_LSH_INDEX_VERSION {
        return Err(Error::not_supported(format!(
            "MinHash LSH index version {index_version} is newer than the supported version {MINHASH_LSH_INDEX_VERSION}"
        )));
    }
    let file_params =
        MinHashLshIndexParams::from_details_hex(metadata_value(metadata, file, DETAILS_META_KEY)?)?;
    if file_params != *params {
        return Err(corrupt(format!(
            "index file details {file_params:?} do not match index details {params:?}"
        )));
    }
    Ok(index_version)
}

struct ValidatedFiles {
    bands: Arc<dyn IndexReader>,
    signatures: Arc<dyn IndexReader>,
    signatures_version: u32,
    page_rows: usize,
    page_table_buffer: u32,
    num_docs: usize,
    params: MinHashLshIndexParams,
}

async fn open_validated_files(
    store: &dyn IndexStore,
    details: &prost_types::Any,
) -> Result<ValidatedFiles> {
    let params = MinHashLshIndexParams::from_details_any(details)?;
    let (bands, signatures) = futures::try_join!(
        store.open_index_file(BANDS_FILENAME),
        store.open_index_file(SIGNATURES_FILENAME)
    )?;

    let bands_version = check_index_file(
        bands.as_ref(),
        BANDS_FILENAME,
        |_| BANDS_SCHEMA.clone(),
        &params,
    )?;
    let signatures_version = check_index_file(
        signatures.as_ref(),
        SIGNATURES_FILENAME,
        |row_addr_domain| signatures_schema(params.num_hashes as i32, row_addr_domain),
        &params,
    )?;
    if bands_version != signatures_version {
        return Err(Error::corrupt_file_named(
            SIGNATURES_FILENAME,
            format!(
                "format version {signatures_version} does not match {BANDS_FILENAME}'s version {bands_version}"
            ),
        ));
    }
    let signatures_has_row_addr = signatures.schema().field(ROW_ADDR).is_some();
    let expected_row_addr = signatures_version >= MINHASH_LSH_ROW_ADDR_DOMAIN_VERSION;
    if signatures_has_row_addr != expected_row_addr {
        return Err(Error::corrupt_file_named(
            SIGNATURES_FILENAME,
            format!(
                "format version {signatures_version} requires {} column, but found {}",
                if expected_row_addr { ROW_ADDR } else { ROW_ID },
                if signatures_has_row_addr {
                    ROW_ADDR
                } else {
                    ROW_ID
                }
            ),
        ));
    }

    let metadata = &bands.schema().metadata;
    let corrupt = |message: String| Error::corrupt_file_named(BANDS_FILENAME, message);
    let page_rows: usize = metadata_value(metadata, BANDS_FILENAME, PAGE_ROWS_META_KEY)?
        .parse()
        .map_err(|err| corrupt(format!("invalid {PAGE_ROWS_META_KEY}: {err}")))?;
    if page_rows == 0 {
        return Err(corrupt(format!("{PAGE_ROWS_META_KEY} must be positive")));
    }
    let num_docs: usize = metadata_value(metadata, BANDS_FILENAME, NUM_DOCS_META_KEY)?
        .parse()
        .map_err(|err| corrupt(format!("invalid {NUM_DOCS_META_KEY}: {err}")))?;
    if num_docs != signatures.num_rows() {
        return Err(corrupt(format!(
            "bands file records {num_docs} documents but {SIGNATURES_FILENAME} has {} rows",
            signatures.num_rows()
        )));
    }
    let page_table_buffer: u32 =
        metadata_value(metadata, BANDS_FILENAME, PAGE_TABLE_BUFFER_META_KEY)?
            .parse()
            .map_err(|err| corrupt(format!("invalid {PAGE_TABLE_BUFFER_META_KEY}: {err}")))?;
    Ok(ValidatedFiles {
        bands,
        signatures,
        signatures_version,
        page_rows,
        page_table_buffer,
        num_docs,
        params,
    })
}

/// Stored settings and signature count of a native MinHash LSH segment.
pub struct MinHashScanSummary {
    pub num_hashes: u64,
    pub num_bands: u64,
    pub shingle_size: u64,
    pub num_signatures: u64,
}

/// Inspect validated file metadata without opening the band page table.
pub async fn read_minhash_scan_summary(
    store: &dyn IndexStore,
    details: &prost_types::Any,
) -> Result<Option<MinHashScanSummary>> {
    let files = match open_validated_files(store, details).await {
        Err(Error::NotSupported { .. }) => return Ok(None),
        result => result?,
    };
    Ok(Some(MinHashScanSummary {
        num_hashes: u64::from(files.params.num_hashes),
        num_bands: u64::from(files.params.num_bands),
        shingle_size: u64::from(files.params.shingle_size),
        num_signatures: files.num_docs as u64,
    }))
}

impl MinHashLshIndex {
    pub async fn load(
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Self::load_internal(
            store,
            details,
            None,
            frag_reuse_index.map(MinHashRemapper::Legacy),
            cache,
        )
        .await
    }

    pub(super) async fn load_with_declared_version(
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        declared_version: u32,
        frag_reuse_index: Option<MinHashRemapper>,
        cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Self::load_internal(
            store,
            details,
            Some(declared_version),
            frag_reuse_index,
            cache,
        )
        .await
    }

    async fn load_internal(
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        declared_version: Option<u32>,
        frag_reuse_index: Option<MinHashRemapper>,
        cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        if let Some(declared_version) = declared_version
            && declared_version > MINHASH_LSH_INDEX_VERSION
        {
            return Err(Error::not_supported(format!(
                "MinHash LSH index version {declared_version} is newer than the supported version {MINHASH_LSH_INDEX_VERSION}"
            )));
        }
        let ValidatedFiles {
            bands,
            signatures,
            signatures_version,
            page_rows,
            page_table_buffer,
            num_docs,
            params,
        } = open_validated_files(store.as_ref(), details).await?;
        if let Some(declared_version) = declared_version
            && declared_version != signatures_version
        {
            return Err(Error::corrupt_file_named(
                SIGNATURES_FILENAME,
                format!(
                    "declared MinHash LSH index version {declared_version} does not match file format version {signatures_version}"
                ),
            ));
        }
        let results_are_row_addresses = signatures_version >= MINHASH_LSH_ROW_ADDR_DOMAIN_VERSION;
        let corrupt = |message: String| Error::corrupt_file_named(BANDS_FILENAME, message);
        let page_table = bands.read_global_buffer(page_table_buffer).await?;
        if page_table.len() % 8 != 0 {
            return Err(corrupt(format!(
                "page table buffer length {} is not a multiple of 8",
                page_table.len()
            )));
        }
        let page_max_keys: Vec<u64> = page_table
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| u64::from_le_bytes(*bytes))
            .collect();
        let expected_pages = bands.num_rows().div_ceil(page_rows);
        if page_max_keys.len() != expected_pages {
            return Err(corrupt(format!(
                "page table has {} entries but {} rows at {page_rows} rows per page need {expected_pages}",
                page_max_keys.len(),
                bands.num_rows()
            )));
        }

        let generator = SignatureGenerator::try_new(&params)?;
        let row_bytes = signature_row_bytes(params.num_hashes as usize);
        let signature_chunk_docs = (RESIDENT_CHUNK_BYTES / row_bytes).max(1);
        let candidate_batch = rows_per_batch(row_bytes);
        Ok(Arc::new(Self {
            params,
            generator,
            bands,
            signatures,
            page_rows,
            page_max_keys: Arc::new(page_max_keys),
            num_docs,
            signature_chunk_docs,
            candidate_batch,
            window_pages: (rows_per_batch(BAND_ROW_BYTES) / page_rows).max(1),
            cache: WeakLanceCache::from(cache),
            frag_reuse_index,
            signatures_version,
            results_are_row_addresses,
        }))
    }

    /// Share this index's page table with another request, which reads and
    /// remaps through its own store, remapper and cache handle.
    pub(super) async fn rebind_for_request(
        &self,
        store: &dyn IndexStore,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Self> {
        let (bands, signatures) = futures::try_join!(
            store.open_index_file(BANDS_FILENAME),
            store.open_index_file(SIGNATURES_FILENAME)
        )?;
        let bands_version = check_index_file(
            bands.as_ref(),
            BANDS_FILENAME,
            |_| BANDS_SCHEMA.clone(),
            &self.params,
        )?;
        let signatures_version = check_index_file(
            signatures.as_ref(),
            SIGNATURES_FILENAME,
            |row_addr_domain| signatures_schema(self.params.num_hashes as i32, row_addr_domain),
            &self.params,
        )?;
        let signatures_has_row_addr = signatures.schema().field(ROW_ADDR).is_some();
        let expected_row_addr = signatures_version >= MINHASH_LSH_ROW_ADDR_DOMAIN_VERSION;
        if bands_version != signatures_version
            || signatures_version != self.signatures_version
            || signatures_has_row_addr != expected_row_addr
        {
            return Err(Error::corrupt_file_named(
                SIGNATURES_FILENAME,
                format!(
                    "rebound MinHash LSH files (bands v{bands_version}, signatures v{signatures_version}, row_addr={signatures_has_row_addr}) do not match cached version {}",
                    self.signatures_version
                ),
            ));
        }
        Ok(Self {
            params: self.params.clone(),
            generator: self.generator.clone(),
            bands,
            signatures,
            page_rows: self.page_rows,
            page_max_keys: self.page_max_keys.clone(),
            num_docs: self.num_docs,
            signature_chunk_docs: self.signature_chunk_docs,
            candidate_batch: self.candidate_batch,
            window_pages: self.window_pages,
            cache: WeakLanceCache::from(cache),
            frag_reuse_index: frag_reuse_index.map(MinHashRemapper::Legacy),
            signatures_version: self.signatures_version,
            results_are_row_addresses: self.results_are_row_addresses,
        })
    }

    pub fn params(&self) -> &MinHashLshIndexParams {
        &self.params
    }

    /// Number of documents (rows with at least one token) in this segment.
    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// Stream the stored signatures selected by `mask`, without reading text.
    ///
    /// Batches contain a non-null [`ROW_ID`] column and [`SIGNATURE_COL`] as
    /// `FixedSizeList<UInt16, num_hashes>`. Rows with no tokens were not indexed.
    /// Deferred row-ID remapping is applied before the mask, as in similarity
    /// search. The caller supplies a mask for its pinned dataset snapshot;
    /// this segment does not discover later deletions or unindexed rows.
    /// Reads and output batches are bounded independently of the segment size.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use futures::TryStreamExt;
    /// # use lance_index::scalar::minhash_lsh::MinHashLshIndex;
    /// # use lance_select::RowAddrMask;
    /// # async fn example(index: &MinHashLshIndex, live: Arc<RowAddrMask>) -> lance_core::Result<()> {
    /// let mut signatures = index.scan_signatures(live);
    /// while let Some(batch) = signatures.try_next().await? {
    ///     // Consume each batch before requesting the next one.
    ///     assert!(batch.column_by_name("signature").is_some());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn scan_signatures(
        &self,
        mask: Arc<RowAddrMask>,
    ) -> Pin<Box<dyn Stream<Item = Result<RecordBatch>> + Send>> {
        let num_hashes = self.params.num_hashes as usize;
        let remapper = self.frag_reuse_index.clone();
        scan_rows(
            self.signatures.clone(),
            0,
            self.num_docs,
            rows_per_batch(signature_row_bytes(num_hashes)),
            None,
        )
        .then(move |batch| {
            let mask = mask.clone();
            let remapper = remapper.clone();
            async move {
                let (batch, _) = batch?;
                let id_col = signature_id_col(&batch)?;
                let (stored_ids, _) = signature_columns(&batch, num_hashes)?;
                let mut row_ids = Vec::with_capacity(batch.num_rows());
                let selected = match remapper.as_ref() {
                    Some(MinHashRemapper::Batch(batch_remapper)) => {
                        let mut flags = Vec::with_capacity(batch.num_rows());
                        for chunk in stored_ids.values().chunks(MINHASH_BATCH_REMAP_CHUNK_SIZE) {
                            let mapped =
                                remap_row_ids_async(batch_remapper.as_ref(), chunk).await?;
                            for remapped in mapped {
                                let keep = remapped.filter(|&row_id| mask.selected(row_id));
                                if let Some(row_id) = keep {
                                    row_ids.push(row_id);
                                }
                                flags.push(keep.is_some());
                            }
                        }
                        BooleanArray::from(flags)
                    }
                    Some(MinHashRemapper::Legacy(legacy)) => {
                        BooleanArray::from_iter(stored_ids.values().iter().map(|&stored| {
                            let keep = legacy
                                .remap_row_id(stored)
                                .filter(|&row_id| mask.selected(row_id));
                            if let Some(row_id) = keep {
                                row_ids.push(row_id);
                            }
                            Some(keep.is_some())
                        }))
                    }
                    None => BooleanArray::from_iter(stored_ids.values().iter().map(|&stored| {
                        let keep = mask.selected(stored);
                        if keep {
                            row_ids.push(stored);
                        }
                        Some(keep)
                    })),
                };
                let filtered = filter_record_batch(&batch, &selected)?;
                let mut columns = filtered.columns().to_vec();
                columns[filtered.schema().index_of(id_col)?] = Arc::new(UInt64Array::from(row_ids));
                Ok(RecordBatch::try_new(filtered.schema(), columns)?)
            }
        })
        .boxed()
    }

    /// Merge segments into one new segment in `dest_store`, keeping only the rows
    /// each segment's filter selects. Every segment must have been built with the
    /// same parameters. If `new_data` is provided, its text and physical row
    /// addresses are indexed in the same segment.
    ///
    /// Like [`ScalarIndex::update`] and [`ScalarIndex::remap`], this always writes
    /// the current (row-address-domain) format and copies each source's stored
    /// identifiers as-is. A source persisted before
    /// [`MINHASH_LSH_ROW_ADDR_DOMAIN_VERSION`] stores row ids, which equal row
    /// addresses only on a dataset without stable row ids; on a dataset with
    /// stable row ids the caller must rebuild such a segment instead of passing it
    /// here, or its matches are silently lost.
    ///
    /// `progress` reports when the merge starts and when the output is ready.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use lance_core::Result;
    /// use lance_index::progress::noop_progress;
    /// use lance_index::scalar::{IndexStore, OldIndexDataFilter};
    /// use lance_index::scalar::minhash_lsh::MinHashLshIndex;
    ///
    /// async fn consolidate(
    ///     sources: &[(&MinHashLshIndex, Option<&OldIndexDataFilter>)],
    ///     destination: &dyn IndexStore,
    /// ) -> Result<()> {
    ///     MinHashLshIndex::merge_segments(sources, None, destination, noop_progress()).await?;
    ///     Ok(())
    /// }
    /// ```
    pub async fn merge_segments(
        sources: &[(&Self, Option<&OldIndexDataFilter>)],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("MinHash LSH segment merge")?;
        let Some((first, _)) = sources.first() else {
            return Err(Error::invalid_input(
                "merging MinHash LSH segments requires at least one segment".to_string(),
            ));
        };
        for (index, _) in sources {
            if index.params != first.params {
                return Err(Error::invalid_input(format!(
                    "MinHash LSH segments were built with different parameters and cannot be merged: {:?} vs {:?}; rebuild the index with replace=true instead",
                    first.params, index.params
                )));
            }
        }
        let total_docs: u64 = sources.iter().map(|(index, _)| index.num_docs as u64).sum();
        if total_docs > u32::MAX as u64 + 1 {
            return Err(Error::invalid_input(format!(
                "merging these MinHash LSH segments would produce {total_docs} documents but a segment holds at most {}; keep the segments separate",
                u32::MAX as u64 + 1
            )));
        }
        let signature_sources = sources
            .iter()
            .map(|(index, filter)| {
                index.signature_source(match filter {
                    Some(filter) => RowIdTransform::Filter(filter),
                    None => RowIdTransform::Keep,
                })
            })
            .collect();
        let builder = MinHashLshIndexBuilder::try_new(first.params.clone())?;
        progress
            .stage_start("merge_minhash_segments", None, "documents")
            .await?;
        let files = builder
            .rebuild_from(signature_sources, new_data, dest_store)
            .await?;
        let created = first.created_index(files)?;
        progress.stage_complete("merge_minhash_segments").await?;
        Ok(created)
    }

    fn signature_source<'a>(&self, transform: RowIdTransform<'a>) -> SignatureSource<'a> {
        SignatureSource {
            reader: self.signatures.clone(),
            num_docs: self.num_docs,
            frag_reuse_index: self.frag_reuse_index.clone(),
            transform,
        }
    }

    fn created_index(&self, files: Vec<IndexFile>) -> Result<CreatedIndex> {
        Ok(CreatedIndex {
            index_details: self.params.details_any()?,
            // `rebuild_from` (the sole writer behind remap/update/merge)
            // always stamps the file itself with MINHASH_LSH_INDEX_VERSION,
            // regardless of this segment's own domain -- unlike NGram/RTree,
            // there is no legacy physical layout it can reproduce. Report
            // that same version here instead of `self.results_are_row_addresses`'s
            // (possibly stale, pre-rebuild) domain, so the manifest entry
            // never disagrees with the file a loader actually reads.
            index_version: MINHASH_LSH_INDEX_VERSION,
            files,
        })
    }

    fn page_range(&self, page: u32) -> Range<usize> {
        let start = page as usize * self.page_rows;
        start..(start + self.page_rows).min(self.bands.num_rows())
    }

    /// Signature and band keys of `text`, or `None` when the text has no
    /// tokens and therefore matches nothing.
    pub fn query_signature(&self, text: &str) -> Option<QuerySignature> {
        QuerySignature::compute(&mut self.generator.clone(), text)
    }

    /// Return the `limit` rows with the smallest Jaccard distance to `text`
    /// among rows selected by `mask`, ordered by ascending distance and then
    /// row id. Which rows are returned among equal distances is not specified.
    pub async fn search_text(
        &self,
        text: &str,
        limit: usize,
        mask: &RowAddrMask,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<MinHashHit>> {
        match self.query_signature(text) {
            Some(query) => self.search_signature(&query, limit, mask, metrics).await,
            None => Ok(Vec::new()),
        }
    }

    /// Like [`Self::search_text`] for a signature computed by
    /// [`Self::query_signature`] on any segment with the same parameters.
    ///
    /// The index stores physical row addresses, so `mask` selects addresses
    /// and the hits report them.
    pub async fn search_signature(
        &self,
        query: &QuerySignature,
        limit: usize,
        mask: &RowAddrMask,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<MinHashHit>> {
        self.search_signature_impl(query, limit, mask, None, metrics)
            .await
    }

    /// Like [`Self::search_signature`] for a caller whose `mask` and results
    /// are in the row-id domain (a dataset with stable row ids).
    ///
    /// `row_addr_to_row_id` translates each candidate's stored row address,
    /// before `mask` is applied, into the row id it is filtered and reported
    /// by; a candidate it translates to `None` (e.g. a deleted row) is
    /// skipped, so it never displaces a live row from the top `limit`.
    pub async fn search_signature_as_row_ids(
        &self,
        query: &QuerySignature,
        limit: usize,
        mask: &RowAddrMask,
        row_addr_to_row_id: &RowAddrToRowId,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<MinHashHit>> {
        self.search_signature_impl(query, limit, mask, Some(row_addr_to_row_id), metrics)
            .await
    }

    async fn search_signature_impl(
        &self,
        query: &QuerySignature,
        limit: usize,
        mask: &RowAddrMask,
        row_addr_to_row_id: Option<&RowAddrToRowId>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<MinHashHit>> {
        if query.signature.len() != self.params.num_hashes as usize {
            return Err(Error::invalid_input(format!(
                "query signature has {} values but the index uses num_hashes={}",
                query.signature.len(),
                self.params.num_hashes
            )));
        }
        if limit == 0 || self.num_docs == 0 {
            return Ok(Vec::new());
        }
        let mut buckets = self.open_buckets(&query.band_keys, metrics).await?;
        if buckets.cursors.is_empty() {
            return Ok(Vec::new());
        }
        self.refine(
            &mut buckets,
            &query.signature,
            limit,
            mask,
            row_addr_to_row_id,
            metrics,
        )
        .await
    }

    /// Locate the bucket of every band key and position a cursor at its
    /// first row.
    ///
    /// A bucket is a run of equal keys in the sorted bands file, and the page
    /// table locates it without probing: its pages run from the first page
    /// whose max key reaches the key through the first page whose max key
    /// exceeds it, and the pages strictly between hold nothing else. The two
    /// boundary pages of each bucket are fetched through the cache and give
    /// the exact row range by binary search; the cursor then walks the rows
    /// one window of pages at a time, through the cache as well.
    async fn open_buckets(
        &self,
        band_keys: &[u64],
        metrics: &dyn MetricsCollector,
    ) -> Result<BucketScan> {
        let num_pages = self.page_max_keys.len();
        let located: Vec<(u64, usize, usize)> = band_keys
            .iter()
            .filter_map(|&key| {
                let first = self.page_max_keys.partition_point(|&max_key| max_key < key);
                // `first == num_pages` means the key is larger than every stored key.
                (first < num_pages).then(|| {
                    let end = self
                        .page_max_keys
                        .partition_point(|&max_key| max_key <= key);
                    (key, first, end)
                })
            })
            .collect();
        metrics.record_comparisons(band_keys.len());
        let mut boundary_pages: Vec<u32> = located
            .iter()
            .flat_map(|&(_, first, end)| [first as u32, end as u32])
            .filter(|&page| (page as usize) < num_pages)
            .collect();
        boundary_pages.sort_unstable();
        boundary_pages.dedup();
        let (pages, _charges) = self.load_pages(&boundary_pages, metrics).await?;
        let page = |page: usize| {
            pages.get(&(page as u32)).cloned().ok_or_else(|| {
                Error::internal(format!("band page {page} was requested but not loaded"))
            })
        };
        let mut cursors = Vec::with_capacity(located.len());
        for (key, first_page, end_page) in located {
            let first = page(first_page)?;
            let page_start = first_page * self.page_rows;
            let (keys, doc_ids) = first.columns()?;
            let row = page_start + keys.partition_point(|&k| k < key);
            let end = if end_page < num_pages {
                end_page * self.page_rows
                    + page(end_page)?.columns()?.0.partition_point(|&k| k <= key)
            } else {
                // The bucket reaches the end of the file
                self.bands.num_rows()
            };
            if row < end {
                // The first window is the bucket's rows of the page in hand,
                // all of them for the usual bucket within one page
                let window = doc_ids
                    [row - page_start..end.min(page_start + doc_ids.len()) - page_start]
                    .to_vec();
                cursors.push(BucketCursor {
                    next: row,
                    end,
                    window: window.into_iter(),
                });
            }
        }
        Ok(BucketScan::new(cursors))
    }

    /// Fetch pages through the cache; the pages missing from the cache are
    /// read with scattered reads of at most [`IO_BATCH_BYTES`] each. The
    /// reads' charges come back with the pages, for the caller to keep while
    /// it uses them: a cache may keep them below RAM or not at all.
    pub(super) async fn load_pages(
        &self,
        pages: &[u32],
        metrics: &dyn MetricsCollector,
    ) -> Result<(HashMap<u32, Arc<BandPage>>, Vec<Reservation>)> {
        let mut loaded = HashMap::with_capacity(pages.len());
        let mut charges = Vec::new();
        let mut missing = Vec::new();
        for &page in pages {
            match get_cached(&self.cache, &BandPageKey { page }, metrics).await {
                Some(cached) => {
                    metrics.record_index_cache_hit();
                    loaded.insert(page, cached);
                }
                None => missing.push(page),
            }
        }
        let pages_per_read = (rows_per_batch(BAND_ROW_BYTES) / self.page_rows).max(1);
        for chunk in missing.chunks(pages_per_read) {
            let reserved: Vec<Range<usize>> =
                chunk.iter().map(|&page| self.page_range(page)).collect();
            let charge =
                reserve_index_load(metrics, || self.bands.estimate_read(&reserved, None)).await;
            let mut missing = Vec::with_capacity(chunk.len());
            for &page in chunk {
                match get_reserved(&self.cache, &BandPageKey { page }, metrics).await {
                    Some(cached) => {
                        metrics.record_index_cache_hit();
                        loaded.insert(page, cached);
                    }
                    None => missing.push(page),
                }
            }
            if !missing.is_empty() {
                metrics.record_index_cache_misses(missing.len());
                metrics.record_parts_loaded(missing.len());
                tracing::info!(
                    target: TRACE_IO_EVENTS,
                    r#type = IO_TYPE_LOAD_SCALAR_PART,
                    index_type = "minhashlsh",
                    num_parts = missing.len(),
                );
                let ranges: Vec<Range<usize>> =
                    missing.iter().map(|&page| self.page_range(page)).collect();
                let batch = self.bands.read_ranges(&ranges, None).await?;
                let mut offset = 0;
                for (&page, range) in missing.iter().zip(&ranges) {
                    let band_page =
                        Arc::new(BandPage::try_from_batch(&batch.slice(offset, range.len()))?);
                    offset += range.len();
                    self.cache
                        .insert_with_key(&BandPageKey { page }, band_page.clone())
                        .await;
                    loaded.insert(page, band_page);
                }
            }
            // The caller holds the only RAM copy of a page the cache keeps
            // below RAM or not at all.
            let mut kept_in_ram = true;
            for &page in chunk {
                kept_in_ram &= is_resident(&self.cache, &BandPageKey { page }).await;
            }
            if !kept_in_ram {
                charges.extend(charge);
            }
        }
        Ok((loaded, charges))
    }

    async fn load_signature_chunk(&self, chunk: usize) -> Result<SignatureChunk> {
        let num_hashes = self.params.num_hashes as usize;
        let start = chunk * self.signature_chunk_docs;
        let end = (start + self.signature_chunk_docs).min(self.num_docs);
        let batch = self.signatures.read_range(start..end, None).await?;
        let (row_ids, _) = signature_columns(&batch, num_hashes)?;
        if row_ids.len() != end - start {
            return Err(Error::corrupt_file_named(
                SIGNATURES_FILENAME,
                format!(
                    "read of docs {start}..{end} returned {} rows",
                    row_ids.len()
                ),
            ));
        }
        Ok(SignatureChunk {
            batch: deep_copy_batch_sliced(&batch)?,
        })
    }

    /// The doc ids of the `pages` pages of `cursor`'s bucket that follow the
    /// rows it holds, fetched through the page cache (the pages missing from
    /// it are read together).
    async fn load_window(
        &self,
        cursor: &BucketCursor,
        pages: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<u32>> {
        let row = cursor.next + cursor.window.as_slice().len();
        let first_page = row / self.page_rows;
        let last_page = ((cursor.end - 1) / self.page_rows).min(first_page + pages - 1);
        let pages: Vec<u32> = (first_page..=last_page).map(|page| page as u32).collect();
        let (loaded, _charges) = self.load_pages(&pages, metrics).await?;
        let to = cursor.end.min((last_page + 1) * self.page_rows);
        let mut window = Vec::with_capacity(to - row);
        for page in pages {
            let band_page = loaded.get(&page).ok_or_else(|| {
                Error::internal(format!("band page {page} was requested but not loaded"))
            })?;
            let page_start = page as usize * self.page_rows;
            let from = row.max(page_start) - page_start;
            let (_, doc_ids) = band_page.columns()?;
            let until = to.min(page_start + doc_ids.len()) - page_start;
            window.extend_from_slice(&doc_ids[from..until]);
        }
        Ok(window)
    }

    /// The next doc id in any bucket of `scan`, in ascending order, with the
    /// number of buckets (bands) it appears in; `None` once every bucket is
    /// exhausted. The buckets are sorted by doc id, so this is a merge of
    /// their cursors, each refilled with a bounded window as it runs out.
    async fn next_candidate(
        &self,
        scan: &mut BucketScan,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<(u32, u32)>> {
        if scan.needs_refill() {
            // The page budget is shared by the buckets still being walked, so
            // a walk that outlives the others reads in full batches.
            let live_cursors = if scan.heap.is_some() {
                scan.live_cursors
            } else {
                scan.cursors
                    .iter()
                    .filter(|cursor| cursor.next < cursor.end)
                    .count()
            };
            let pages = (self.window_pages / live_cursors.max(1)).max(1);
            let window_rows = pages * self.page_rows;
            // One round tops up every bucket that is running low, not only the
            // drained one, so buckets advancing together cost one concurrent
            // read per round rather than one read each. A bucket the merge has
            // not reached yet keeps its window and stops reading, so no bucket
            // holds more than two windows.
            let refills: Vec<usize> = scan
                .cursors
                .iter()
                .enumerate()
                .filter(|(_, cursor)| {
                    let held = cursor.window.as_slice().len();
                    held < window_rows && cursor.next + held < cursor.end
                })
                .map(|(index, _)| index)
                .collect();
            let windows = try_join_all(
                refills
                    .iter()
                    .map(|&index| self.load_window(&scan.cursors[index], pages, metrics)),
            )
            .await?;
            for (&index, window) in refills.iter().zip(windows) {
                let cursor = &mut scan.cursors[index];
                if cursor.window.as_slice().is_empty() {
                    cursor.window = window.into_iter();
                } else {
                    let mut held = cursor.window.as_slice().to_vec();
                    held.extend(window);
                    cursor.window = held.into_iter();
                }
            }
            scan.refresh_heads();
        }
        let Some((min_doc, shared)) = scan.pop_candidate() else {
            return Ok(None);
        };
        if min_doc as usize >= self.num_docs {
            return Err(Error::corrupt_file_named(
                BANDS_FILENAME,
                format!(
                    "posting references doc id {min_doc} but the segment has {} documents",
                    self.num_docs
                ),
            ));
        }
        Ok(Some((min_doc, shared)))
    }

    /// Walk the buckets from the cursors' positions, sorting every doc id met
    /// into the level of its shared band count. Each level keeps its first
    /// `cap` doc ids and remembers where the scan stood when it filled up, so
    /// the level can be continued from there. Returns when level
    /// `pause_level` fills up or when the buckets are exhausted.
    async fn scan_levels(
        &self,
        scan: &mut BucketScan,
        levels: &mut CandidateLevels,
        pause_level: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        while let Some((doc_id, shared)) = self.next_candidate(scan, metrics).await? {
            let shared = shared as usize;
            levels.counts[shared] += 1;
            let list = &mut levels.lists[shared];
            if list.len() < levels.cap {
                list.push(doc_id);
                if list.len() == levels.cap {
                    levels.resume[shared] = Some(scan.positions());
                    if shared == pause_level {
                        return Ok(());
                    }
                }
            }
        }
        levels.complete = true;
        Ok(())
    }

    /// The next doc id of level `shared` from the cursors' positions.
    async fn next_in_level(
        &self,
        scan: &mut BucketScan,
        shared: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<u32>> {
        while let Some((doc_id, count)) = self.next_candidate(scan, metrics).await? {
            if count as usize == shared {
                return Ok(Some(doc_id));
            }
        }
        Ok(None)
    }

    /// Up to `cap` further doc ids of level `shared`, and whether the buckets
    /// are exhausted.
    async fn next_level_chunk(
        &self,
        scan: &mut BucketScan,
        shared: usize,
        cap: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<(Vec<u32>, bool)> {
        let mut doc_ids = Vec::new();
        while doc_ids.len() < cap {
            match self.next_in_level(scan, shared, metrics).await? {
                Some(doc_id) => doc_ids.push(doc_id),
                None => return Ok((doc_ids, true)),
            }
        }
        Ok((doc_ids, false))
    }

    /// Score the candidates of the buckets against the query signature and
    /// keep the best `limit` rows selected by `mask`.
    ///
    /// A candidate sharing `m` of the `b` bands differs from the query in at
    /// least one value of every other band, so its distance is at least
    /// `(b - m) / k`. Candidates are therefore queued by decreasing shared
    /// bands in [`Pending`]: the top level as the walk finds it, then every
    /// lower level, its first batch held by the walk and the rest walked again
    /// from where it overflowed. Nothing is materialized beyond what the
    /// results miss plus one batch per level. Which rows are returned among
    /// equal distances is not specified.
    async fn refine(
        &self,
        scan: &mut BucketScan,
        query: &[SignatureValue],
        limit: usize,
        mask: &RowAddrMask,
        row_addr_to_row_id: Option<&RowAddrToRowId>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<MinHashHit>> {
        let num_hashes = query.len();
        let num_bands = self.params.num_bands as usize;
        let cap = self.candidate_batch;
        let legacy_remapper = match &self.frag_reuse_index {
            Some(MinHashRemapper::Legacy(remapper)) => Some(remapper.as_ref()),
            _ => None,
        };
        let mut scorer = Scorer {
            hits: TopHits::new(limit),
            query,
            mask,
            remapper: legacy_remapper,
            row_addr_to_row_id,
        };
        let mut levels = CandidateLevels::new(num_bands, cap);
        let missing = scorer.hits.missing();
        let mut pending = Pending {
            candidates: VecDeque::new(),
            must: missing,
            batch_rows: missing.max(MIN_REFINE_READ_ROWS).min(cap),
        };

        // Top level: candidates sharing every band, at distance zero unless a
        // band hash collided. The walk pauses whenever a batch of them is
        // held, so a large cluster can end the search without being walked.
        loop {
            self.scan_levels(scan, &mut levels, num_bands, metrics)
                .await?;
            pending.queue(0.0, std::mem::take(&mut levels.lists[num_bands]));
            if !self
                .read_queued(&mut pending, false, false, &mut scorer, metrics)
                .await?
            {
                return Ok(scorer.hits.into_sorted());
            }
            if levels.complete {
                break;
            }
        }

        // Lower levels, complete counts known.
        for shared in (1..num_bands).rev() {
            let floor = (num_bands - shared) as f32 / num_hashes as f32;
            if scorer.done(pending.floor().unwrap_or(floor)) {
                return Ok(scorer.hits.into_sorted());
            }
            pending.queue(floor, std::mem::take(&mut levels.lists[shared]));
            if let Some(positions) = levels.resume[shared].take() {
                scan.seek(&positions);
                let remaining = levels.counts[shared] - cap as u64;
                if remaining.saturating_mul(100)
                    > (self.num_docs as u64).saturating_mul(SPARSE_REFINE_READ_PERCENT)
                {
                    if !self
                        .read_queued(&mut pending, true, true, &mut scorer, metrics)
                        .await?
                    {
                        return Ok(scorer.hits.into_sorted());
                    }
                    self.score_level_dense(scan, shared, floor, &mut scorer, metrics)
                        .await?;
                    // The scan read far more than the results missed
                    pending.must = 0;
                    continue;
                }
                loop {
                    if !self
                        .read_queued(&mut pending, false, false, &mut scorer, metrics)
                        .await?
                        || scorer.done(pending.floor().unwrap_or(floor))
                    {
                        return Ok(scorer.hits.into_sorted());
                    }
                    let (doc_ids, exhausted) =
                        self.next_level_chunk(scan, shared, cap, metrics).await?;
                    pending.queue(floor, doc_ids);
                    if exhausted {
                        break;
                    }
                }
            }
            if !self
                .read_queued(&mut pending, true, false, &mut scorer, metrics)
                .await?
            {
                return Ok(scorer.hits.into_sorted());
            }
        }
        self.read_queued(&mut pending, true, true, &mut scorer, metrics)
            .await?;
        Ok(scorer.hits.into_sorted())
    }

    /// Read what `pending` holds as far as its plan allows: first the
    /// candidates the results were missing when the search started, without
    /// a stop check in between, and every queued one when the queue ends at
    /// a level boundary (`level_end`), the only place a search usually stops;
    /// then batches of doubling size, each only while its first candidate can
    /// still improve the results. With `flush`, whatever is queued is read.
    /// Returns false once the search can stop.
    async fn read_queued(
        &self,
        pending: &mut Pending,
        level_end: bool,
        flush: bool,
        scorer: &mut Scorer<'_>,
        metrics: &dyn MetricsCollector,
    ) -> Result<bool> {
        while let Some(floor) = pending.floor() {
            let queued = pending.candidates.len();
            let rows = if pending.must > 0 {
                if queued < pending.must && !flush {
                    return Ok(true);
                }
                if level_end || flush {
                    queued
                } else {
                    pending.must
                }
            } else {
                if scorer.done(floor) {
                    return Ok(false);
                }
                if queued < pending.batch_rows && !flush {
                    return Ok(true);
                }
                pending.batch_rows.min(queued)
            };
            // Sorted as a whole before it is split into IO batches, so that
            // neighbouring rows share a batch and their requests coalesce
            let mut doc_ids: Vec<u32> = pending
                .candidates
                .drain(..rows)
                .map(|(doc_id, _)| doc_id)
                .collect();
            doc_ids.sort_unstable();
            for batch in doc_ids.chunks(self.candidate_batch) {
                self.score_batch(batch, scorer, metrics).await?;
            }
            if pending.must > 0 {
                pending.must = pending.must.saturating_sub(rows);
            } else {
                pending.batch_rows = (pending.batch_rows * 2).min(self.candidate_batch);
            }
        }
        Ok(true)
    }

    /// Score one batch of ascending `doc_ids`: those in resident signature
    /// chunks from memory, the rest with one scattered read.
    async fn score_batch(
        &self,
        doc_ids: &[u32],
        scorer: &mut Scorer<'_>,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let num_hashes = self.params.num_hashes as usize;
        let chunk_docs = self.signature_chunk_docs;
        metrics.record_comparisons(doc_ids.len());
        let mut pending: Vec<u32> = Vec::new();
        let mut start = 0;
        while start < doc_ids.len() {
            let chunk = doc_ids[start] as usize / chunk_docs;
            let end = start
                + doc_ids[start..].partition_point(|&doc_id| doc_id as usize / chunk_docs == chunk);
            let group = &doc_ids[start..end];
            start = end;
            // A chunk that is not resident is read, not loaded, so only a
            // hit is a cache event.
            let Some(resident) = get_cached(
                &self.cache,
                &SignatureChunkKey {
                    chunk: chunk as u32,
                },
                metrics,
            )
            .await
            else {
                pending.extend_from_slice(group);
                continue;
            };
            metrics.record_index_cache_hit();
            let (row_ids, signatures) = signature_columns(&resident.batch, num_hashes)?;
            let first_doc = chunk * chunk_docs;
            if let Some(MinHashRemapper::Batch(batch_remapper)) = &self.frag_reuse_index {
                let mut raw_ids =
                    Vec::with_capacity(group.len().min(MINHASH_BATCH_REMAP_CHUNK_SIZE));
                for sub_group in group.chunks(MINHASH_BATCH_REMAP_CHUNK_SIZE) {
                    raw_ids.clear();
                    for &doc_id in sub_group {
                        let offset = doc_id as usize - first_doc;
                        let Some(&row_id) = row_ids.values().get(offset) else {
                            return Err(Error::corrupt_file_named(
                                SIGNATURES_FILENAME,
                                format!("resident signature chunk {chunk} has no doc {doc_id}"),
                            ));
                        };
                        raw_ids.push(row_id);
                    }
                    let mapped = remap_row_ids_async(batch_remapper.as_ref(), &raw_ids).await?;
                    for (remapped, &doc_id) in mapped.into_iter().zip(sub_group) {
                        let offset = doc_id as usize - first_doc;
                        scorer.score_resolved(
                            remapped,
                            &signatures[offset * num_hashes..(offset + 1) * num_hashes],
                        );
                    }
                }
            } else {
                for &doc_id in group {
                    let offset = doc_id as usize - first_doc;
                    let Some(row_id) = row_ids.values().get(offset) else {
                        return Err(Error::corrupt_file_named(
                            SIGNATURES_FILENAME,
                            format!("resident signature chunk {chunk} has no doc {doc_id}"),
                        ));
                    };
                    scorer.score(
                        *row_id,
                        &signatures[offset * num_hashes..(offset + 1) * num_hashes],
                    );
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        metrics.record_part_load();
        tracing::info!(
            target: TRACE_IO_EVENTS,
            r#type = IO_TYPE_LOAD_SCALAR_PART,
            index_type = "minhashlsh",
            part_id = "signatures",
        );
        let ranges = doc_id_ranges(pending.iter().copied());
        let _reservation =
            reserve_index_load(metrics, || self.signatures.estimate_read(&ranges, None)).await;
        let batch = self.signatures.read_ranges(&ranges, None).await?;
        if batch.num_rows() != pending.len() {
            return Err(Error::corrupt_file_named(
                SIGNATURES_FILENAME,
                format!(
                    "scattered read returned {} rows for {} candidates",
                    batch.num_rows(),
                    pending.len()
                ),
            ));
        }
        let (row_ids, signatures) = signature_columns(&batch, num_hashes)?;
        if let Some(MinHashRemapper::Batch(batch_remapper)) = &self.frag_reuse_index {
            for chunk_start in (0..row_ids.len()).step_by(MINHASH_BATCH_REMAP_CHUNK_SIZE) {
                let chunk_end = (chunk_start + MINHASH_BATCH_REMAP_CHUNK_SIZE).min(row_ids.len());
                let mapped = remap_row_ids_async(
                    batch_remapper.as_ref(),
                    &row_ids.values()[chunk_start..chunk_end],
                )
                .await?;
                for (remapped, signature) in mapped.into_iter().zip(
                    signatures[chunk_start * num_hashes..chunk_end * num_hashes]
                        .chunks_exact(num_hashes),
                ) {
                    scorer.score_resolved(remapped, signature);
                }
            }
        } else {
            for (row_id, signature) in row_ids
                .values()
                .iter()
                .zip(signatures.chunks_exact(num_hashes))
            {
                scorer.score(*row_id, signature);
            }
        }
        Ok(())
    }

    /// Score the rest of level `shared` by walking the buckets and the
    /// signature table together in doc id order, both sequentially: cheaper
    /// than scattered reads once the level covers much of the segment.
    async fn score_level_dense(
        &self,
        scan: &mut BucketScan,
        shared: usize,
        floor: f32,
        scorer: &mut Scorer<'_>,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let num_hashes = self.params.num_hashes as usize;
        let Some(mut pending) = self.next_in_level(scan, shared, metrics).await? else {
            return Ok(());
        };
        metrics.record_part_load();
        tracing::info!(
            target: TRACE_IO_EVENTS,
            r#type = IO_TYPE_LOAD_SCALAR_PART,
            index_type = "minhashlsh",
            part_id = "signatures",
        );
        let mut first_row = pending as usize;
        let mut stream = std::pin::pin!(scan_rows(
            self.signatures.clone(),
            first_row,
            self.num_docs,
            rows_per_batch(signature_row_bytes(num_hashes)),
            metrics.read_budget(),
        ));
        if let Some(MinHashRemapper::Batch(batch_remapper)) = &self.frag_reuse_index {
            let mut matched_offsets: Vec<usize> = Vec::new();
            let mut matched_raw_ids: Vec<u64> = Vec::new();
            while let Some((batch, _reservation)) = stream.try_next().await? {
                let end_row = first_row + batch.num_rows();
                let (row_ids, signatures) = signature_columns(&batch, num_hashes)?;
                let mut scored = 0usize;
                let mut exhausted = false;
                matched_offsets.clear();
                matched_raw_ids.clear();
                while (pending as usize) < end_row {
                    let offset = pending as usize - first_row;
                    matched_offsets.push(offset);
                    matched_raw_ids.push(row_ids.value(offset));
                    if matched_raw_ids.len() >= MINHASH_BATCH_REMAP_CHUNK_SIZE {
                        let mapped =
                            remap_row_ids_async(batch_remapper.as_ref(), &matched_raw_ids).await?;
                        for (&off, remapped) in matched_offsets.iter().zip(mapped) {
                            scorer.score_resolved(
                                remapped,
                                &signatures[off * num_hashes..(off + 1) * num_hashes],
                            );
                        }
                        scored += matched_raw_ids.len();
                        matched_offsets.clear();
                        matched_raw_ids.clear();
                    }
                    match self.next_in_level(scan, shared, metrics).await? {
                        Some(doc_id) => pending = doc_id,
                        None => {
                            exhausted = true;
                            break;
                        }
                    }
                }
                if !matched_raw_ids.is_empty() {
                    let mapped =
                        remap_row_ids_async(batch_remapper.as_ref(), &matched_raw_ids).await?;
                    for (&off, remapped) in matched_offsets.iter().zip(mapped) {
                        scorer.score_resolved(
                            remapped,
                            &signatures[off * num_hashes..(off + 1) * num_hashes],
                        );
                    }
                    scored += matched_raw_ids.len();
                    matched_offsets.clear();
                    matched_raw_ids.clear();
                }
                metrics.record_comparisons(scored);
                if exhausted || scorer.done(floor) {
                    return Ok(());
                }
                first_row = end_row;
            }
            return Ok(());
        }
        while let Some((batch, _reservation)) = stream.try_next().await? {
            let end_row = first_row + batch.num_rows();
            let (row_ids, signatures) = signature_columns(&batch, num_hashes)?;
            let mut scored = 0;
            while (pending as usize) < end_row {
                let offset = pending as usize - first_row;
                scorer.score(
                    row_ids.value(offset),
                    &signatures[offset * num_hashes..(offset + 1) * num_hashes],
                );
                scored += 1;
                match self.next_in_level(scan, shared, metrics).await? {
                    Some(doc_id) => pending = doc_id,
                    None => {
                        metrics.record_comparisons(scored);
                        return Ok(());
                    }
                }
            }
            metrics.record_comparisons(scored);
            if scorer.done(floor) {
                return Ok(());
            }
            first_row = end_row;
        }
        Ok(())
    }
}

/// One bucket of a search: the rows of one band key, walked in doc id order
/// through a bounded window.
struct BucketCursor {
    /// Absolute row of the head: the next doc id to yield.
    next: usize,
    /// Row after the bucket's last row.
    end: usize,
    /// Doc ids of the rows from `next`: up to two windows of pages, topped
    /// up whenever any bucket runs dry.
    window: std::vec::IntoIter<u32>,
}

/// The cursors of a search's buckets, merged in doc id order by
/// [`MinHashLshIndex::next_candidate`].
struct BucketScan {
    cursors: Vec<BucketCursor>,
    heap: Option<BinaryHeap<Reverse<(u32, usize)>>>,
    strategy: SelectionStrategy,
    sampled: usize,
    shared_total: usize,
    live_cursors: usize,
    drained: bool,
}

#[derive(Clone, Copy)]
enum SelectionStrategy {
    Sampling,
    Heap,
    Linear,
}

impl BucketScan {
    fn new(cursors: Vec<BucketCursor>) -> Self {
        let live_cursors = cursors
            .iter()
            .filter(|cursor| cursor.next < cursor.end)
            .count();
        Self {
            cursors,
            heap: None,
            strategy: if live_cursors >= HEAP_MIN_BUCKETS {
                SelectionStrategy::Sampling
            } else {
                SelectionStrategy::Linear
            },
            sampled: 0,
            shared_total: 0,
            live_cursors,
            drained: false,
        }
    }

    fn needs_refill(&self) -> bool {
        match self.strategy {
            SelectionStrategy::Heap => self.drained,
            _ => self
                .cursors
                .iter()
                .any(|cursor| cursor.next < cursor.end && cursor.window.as_slice().is_empty()),
        }
    }

    fn refresh_heads(&mut self) {
        self.drained = false;
        if let Some(heap) = &mut self.heap {
            let mut has_head = vec![false; self.cursors.len()];
            for head in heap.iter() {
                has_head[head.0.1] = true;
            }
            for (index, cursor) in self.cursors.iter().enumerate() {
                if cursor.next < cursor.end && cursor.window.as_slice().is_empty() {
                    self.drained = true;
                }
                // A refill only adds a head for cursors which had no window.
                if !has_head[index]
                    && let Some(&doc_id) = cursor.window.as_slice().first()
                {
                    heap.push(Reverse((doc_id, index)));
                }
            }
        }
    }

    fn build_heap(&mut self) {
        self.live_cursors = self
            .cursors
            .iter()
            .filter(|cursor| cursor.next < cursor.end)
            .count();
        self.heap = Some(
            self.cursors
                .iter()
                .enumerate()
                .filter_map(|(index, cursor)| {
                    cursor
                        .window
                        .as_slice()
                        .first()
                        .map(|&doc_id| Reverse((doc_id, index)))
                })
                .collect(),
        );
        self.drained = self
            .cursors
            .iter()
            .any(|cursor| cursor.next < cursor.end && cursor.window.as_slice().is_empty());
        self.strategy = SelectionStrategy::Heap;
    }

    fn advance(&mut self, index: usize) {
        let cursor = &mut self.cursors[index];
        cursor.window.next();
        cursor.next += 1;
        if cursor.next == cursor.end {
            self.live_cursors -= 1;
        } else if cursor.window.as_slice().is_empty() {
            self.drained = true;
        }
    }

    #[inline]
    fn pop_candidate(&mut self) -> Option<(u32, u32)> {
        if matches!(self.strategy, SelectionStrategy::Linear) {
            return self.pop_linear_candidate();
        }
        let (doc_id, shared) = if let Some(heap) = &mut self.heap {
            let Reverse((doc_id, index)) = heap.pop()?;
            let mut indices = SmallVec::<[usize; 4]>::new();
            indices.push(index);
            while heap.peek().is_some_and(|head| head.0.0 == doc_id) {
                let Reverse((_, index)) = heap.pop()?;
                indices.push(index);
            }
            let shared = indices.len() as u32;
            for index in indices {
                self.advance(index);
                if let Some(&next_doc) = self.cursors[index].window.as_slice().first() {
                    self.heap.as_mut()?.push(Reverse((next_doc, index)));
                }
            }
            (doc_id, shared)
        } else {
            self.pop_linear_candidate()?
        };
        if matches!(
            self.strategy,
            SelectionStrategy::Sampling | SelectionStrategy::Heap
        ) {
            self.sampled += 1;
            self.shared_total += shared as usize;
            if self.sampled == HEAP_SAMPLE_CANDIDATES {
                let active_cursors = if self.heap.is_some() {
                    self.live_cursors
                } else {
                    self.cursors
                        .iter()
                        .filter(|cursor| cursor.next < cursor.end)
                        .count()
                };
                if active_cursors < HEAP_MIN_BUCKETS {
                    // Cursors only become exhausted during a walk. Sampling
                    // cannot lead to another heap until a seek resets it.
                    self.heap = None;
                    self.strategy = SelectionStrategy::Linear;
                } else {
                    match self.strategy {
                        SelectionStrategy::Sampling
                            if self.shared_total
                                <= active_cursors * HEAP_SAMPLE_CANDIDATES / 32 =>
                        {
                            self.build_heap();
                        }
                        SelectionStrategy::Heap
                            if self.shared_total >= active_cursors * HEAP_SAMPLE_CANDIDATES / 8 =>
                        {
                            self.heap = None;
                            self.strategy = SelectionStrategy::Sampling;
                        }
                        _ => {}
                    }
                }
                self.sampled = 0;
                self.shared_total = 0;
            }
        }
        Some((doc_id, shared))
    }
    // Low-bucket scans cannot use the heap. Keep their per-candidate path
    // independent of heap dispatch and overlap sampling.
    #[inline]
    fn pop_linear_candidate(&mut self) -> Option<(u32, u32)> {
        let mut doc_id = u32::MAX;
        let mut shared = 0;
        let mut first_idx = 0;
        let mut last_idx = 0;
        for (idx, cursor) in self.cursors.iter().enumerate() {
            if let Some(&head) = cursor.window.as_slice().first() {
                if shared == 0 || head < doc_id {
                    doc_id = head;
                    shared = 1;
                    first_idx = idx;
                    last_idx = idx;
                } else if head == doc_id {
                    shared += 1;
                    last_idx = idx;
                }
            }
        }
        if shared == 0 {
            return None;
        }
        if shared == 1 {
            let cursor = &mut self.cursors[first_idx];
            cursor.window.next();
            cursor.next += 1;
            return Some((doc_id, 1));
        }
        let mut remaining = shared;
        for cursor in &mut self.cursors[first_idx..=last_idx] {
            if cursor.window.as_slice().first() == Some(&doc_id) {
                cursor.window.next();
                cursor.next += 1;
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
        Some((doc_id, shared))
    }

    /// The absolute row each cursor stands at.
    fn positions(&self) -> Vec<usize> {
        self.cursors.iter().map(|cursor| cursor.next).collect()
    }

    /// Move every cursor to `positions`, dropping the windows held.
    fn seek(&mut self, positions: &[usize]) {
        for (cursor, &row) in self.cursors.iter_mut().zip(positions) {
            cursor.next = row;
            cursor.window = Vec::new().into_iter();
        }
        self.heap = None;
        self.sampled = 0;
        self.shared_total = 0;
        self.live_cursors = self
            .cursors
            .iter()
            .filter(|cursor| cursor.next < cursor.end)
            .count();
        self.strategy = if self.live_cursors >= HEAP_MIN_BUCKETS {
            SelectionStrategy::Sampling
        } else {
            SelectionStrategy::Linear
        };
        self.drained = false;
    }
}

/// Candidates sorted by the number of bands they share with the query, each
/// level holding at most `cap` doc ids in ascending order.
struct CandidateLevels {
    cap: usize,
    /// Indexed by shared band count; index 0 is unused.
    lists: Vec<Vec<u32>>,
    /// Candidates met per level, including those beyond `cap`.
    counts: Vec<u64>,
    /// Cursor positions right after a level reached `cap`, where a walk
    /// continuing that level starts.
    resume: Vec<Option<Vec<usize>>>,
    /// Whether the buckets were walked to the end, making `counts` exact.
    complete: bool,
}

impl CandidateLevels {
    fn new(num_bands: usize, cap: usize) -> Self {
        Self {
            cap,
            lists: vec![Vec::new(); num_bands + 1],
            counts: vec![0; num_bands + 1],
            resume: vec![None; num_bands + 1],
            complete: false,
        }
    }
}

/// Candidates waiting for their signatures, in refine order (by decreasing
/// shared bands, each level in doc id order) with the smallest distance each
/// can have, and how much to read at once (see [`MinHashLshIndex::read_queued`]).
struct Pending {
    candidates: VecDeque<(u32, f32)>,
    /// Candidates still to read before the first stop check.
    must: usize,
    /// Candidates of the next read once `must` is read.
    batch_rows: usize,
}

impl Pending {
    /// Queue the doc ids of one level, whose candidates are at least `floor`
    /// away from the query.
    fn queue(&mut self, floor: f32, doc_ids: Vec<u32>) {
        self.candidates
            .extend(doc_ids.into_iter().map(|doc_id| (doc_id, floor)));
    }

    /// The smallest distance the next candidate to read can have.
    fn floor(&self) -> Option<f32> {
        self.candidates.front().map(|&(_, floor)| floor)
    }
}

/// Scores candidate rows against the query signature into a bounded result.
struct Scorer<'a> {
    hits: TopHits,
    query: &'a [SignatureValue],
    mask: &'a RowAddrMask,
    remapper: Option<&'a dyn RowIdRemapper>,
    row_addr_to_row_id: Option<&'a RowAddrToRowId>,
}

impl Scorer<'_> {
    fn score(&mut self, row_addr: u64, signature: &[SignatureValue]) {
        let row_addr = match self.remapper {
            Some(remapper) => remapper.remap_row_id(row_addr),
            None => Some(row_addr),
        };
        self.score_resolved(row_addr, signature);
    }

    fn score_resolved(&mut self, remapped_addr: Option<u64>, signature: &[SignatureValue]) {
        let Some(row_addr) = remapped_addr else {
            return;
        };
        let row_id = match self.row_addr_to_row_id {
            Some(row_addr_to_row_id) => match row_addr_to_row_id(row_addr) {
                Some(row_id) => row_id,
                None => return,
            },
            None => row_addr,
        };
        if !self.mask.selected(row_id) {
            return;
        }
        self.hits.push(MinHashHit {
            row_id,
            distance: OrderedFloat(1.0 - estimate_jaccard(self.query, signature)),
        });
    }

    /// Whether no candidate at distance `floor` or more can improve the
    /// results held.
    fn done(&self, floor: f32) -> bool {
        self.hits.cutoff().is_some_and(|cutoff| cutoff <= floor)
    }
}

/// Coalesce ascending doc ids into contiguous row ranges.
fn doc_id_ranges(doc_ids: impl Iterator<Item = u32>) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for doc_id in doc_ids {
        let doc_id = doc_id as usize;
        match ranges.last_mut() {
            Some(last) if last.end == doc_id => last.end += 1,
            _ => ranges.push(doc_id..doc_id + 1),
        }
    }
    ranges
}

/// Extract the row id column and the flattened signature values of a batch
/// read from `signatures.lance`.
/// The row-identifier column of a `signatures.lance` batch: `_rowaddr` from
/// format version 1 onward, `_rowid` for a segment persisted before it.
/// Determined from the batch itself (each segment carries exactly one of the
/// two), not from the caller, so every reader of a resident or cached batch
/// uses the name that batch actually has.
fn signature_id_col(batch: &RecordBatch) -> Result<&'static str> {
    let corrupt = |message: String| Error::corrupt_file_named(SIGNATURES_FILENAME, message);
    match (
        batch.column_by_name(ROW_ADDR).is_some(),
        batch.column_by_name(ROW_ID).is_some(),
    ) {
        (true, false) => Ok(ROW_ADDR),
        (false, true) => Ok(ROW_ID),
        (true, true) => Err(corrupt(format!(
            "both {ROW_ADDR} and {ROW_ID} columns present"
        ))),
        (false, false) => Err(corrupt(format!(
            "missing UInt64 column {ROW_ADDR} or {ROW_ID}"
        ))),
    }
}

pub(super) fn signature_columns(
    batch: &RecordBatch,
    num_hashes: usize,
) -> Result<(&UInt64Array, &[SignatureValue])> {
    let corrupt = |message: String| Error::corrupt_file_named(SIGNATURES_FILENAME, message);
    if !(1..=MAX_NUM_HASHES as usize).contains(&num_hashes) {
        return Err(corrupt(format!(
            "num_hashes {num_hashes} is outside 1..={MAX_NUM_HASHES}"
        )));
    }
    let id_col = signature_id_col(batch)?;
    let row_ids = batch
        .column_by_name(id_col)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .filter(|row_ids| row_ids.null_count() == 0)
        .ok_or_else(|| corrupt(format!("{id_col} is not a non-null UInt64 column")))?;
    let signatures = batch
        .column_by_name(SIGNATURE_COL)
        .and_then(|column| column.as_fixed_size_list_opt())
        .filter(|signatures| signatures.null_count() == 0)
        .ok_or_else(|| {
            corrupt(format!(
                "{SIGNATURE_COL} is not a non-null FixedSizeList column"
            ))
        })?;
    if signatures.value_length() as usize != num_hashes {
        return Err(corrupt(format!(
            "signature width {} does not match num_hashes {num_hashes}",
            signatures.value_length()
        )));
    }
    let values = signatures
        .values()
        .as_primitive_opt::<UInt16Type>()
        .filter(|values| values.null_count() == 0)
        .ok_or_else(|| corrupt(format!("{SIGNATURE_COL} values are not non-null UInt16")))?;
    Ok((row_ids, values.values()))
}

/// Stream rows `first_row..num_rows` of `reader` as `rows_per_read` batches
/// with a few reads in flight.
/// Each read reserves from `budget` before it starts; its reservation comes
/// with its batch, to hold until the batch is consumed.
pub(super) fn scan_rows(
    reader: Arc<dyn IndexReader>,
    first_row: usize,
    num_rows: usize,
    rows_per_read: usize,
    budget: Option<BudgetReader>,
) -> impl Stream<Item = Result<(RecordBatch, Option<Reservation>)>> + Send {
    let ranges = (first_row..num_rows)
        .step_by(rows_per_read.max(1))
        .map(move |start| start..(start + rows_per_read).min(num_rows));
    futures::stream::iter(ranges)
        .map(move |range| {
            let reader = reader.clone();
            let budget = budget.as_ref().map(BudgetReader::sibling);
            async move {
                let rows = [range.clone()];
                let reservation = reserve_with(budget, || reader.estimate_read(&rows, None)).await;
                Ok((reader.read_range(range, None).await?, reservation))
            }
        })
        .buffered(READ_CONCURRENCY)
}

#[async_trait]
impl Index for MinHashLshIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        // Load what the cache can hold, signature chunks first: a scattered
        // signature read costs a query far more than a page read.
        let capacity = self.cache.capacity_bytes();
        if capacity == Some(0) {
            return Ok(());
        }
        let mut budget = capacity.unwrap_or(usize::MAX);
        let num_chunks = self.num_docs.div_ceil(self.signature_chunk_docs);
        let mut chunks_loaded = 0;
        while chunks_loaded < num_chunks {
            let start = chunks_loaded * self.signature_chunk_docs;
            let docs = self.signature_chunk_docs.min(self.num_docs - start);
            let bytes = docs * signature_row_bytes(self.params.num_hashes as usize);
            if bytes > budget {
                break;
            }
            budget -= bytes;
            self.cache
                .with_load_origin(CacheLoadOrigin::Warm)
                .get_or_insert_with_key(
                    SignatureChunkKey {
                        chunk: chunks_loaded as u32,
                    },
                    || self.load_signature_chunk(chunks_loaded),
                )
                .await?;
            chunks_loaded += 1;
        }

        let num_rows = self.bands.num_rows();
        let num_pages = self.page_max_keys.len();
        let page_bytes = self.page_rows * BAND_ROW_BYTES;
        let pages_to_load = (budget / page_bytes).min(num_pages);
        let pages_per_read = (RESIDENT_CHUNK_BYTES / page_bytes).max(1);
        for first_page in (0..pages_to_load).step_by(pages_per_read) {
            let last_page = (first_page + pages_per_read).min(pages_to_load);
            let rows = first_page * self.page_rows..(last_page * self.page_rows).min(num_rows);
            let batch = self.bands.read_range(rows, None).await?;
            for page in first_page..last_page {
                let range = self.page_range(page as u32);
                let page_batch =
                    batch.slice(range.start - first_page * self.page_rows, range.len());
                let band_page = Arc::new(BandPage::try_from_batch(&page_batch)?);
                self.cache
                    .with_load_origin(CacheLoadOrigin::Warm)
                    .insert_with_key(&BandPageKey { page: page as u32 }, band_page)
                    .await;
            }
        }

        if chunks_loaded < num_chunks || pages_to_load < num_pages {
            log::warn!(
                "MinHash LSH prewarm kept {chunks_loaded} of {num_chunks} signature chunks and {pages_to_load} of {num_pages} band pages: the index cache capacity is {} bytes",
                capacity.unwrap_or(0)
            );
        }
        Ok(())
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "type": "MinHashLsh",
            "num_docs": self.num_docs,
            "num_pages": self.page_max_keys.len(),
            "num_hashes": self.params.num_hashes,
            "num_bands": self.params.num_bands,
            "shingle_size": self.params.shingle_size,
            "signature_version": SIGNATURE_VERSION,
        }))
    }

    fn index_type(&self) -> IndexType {
        IndexType::MinHashLsh
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        // The signature table stores row ids, which no longer identify a
        // fragment once stable row ids are enabled; coverage is recorded in
        // the index metadata when a segment is committed.
        Err(Error::not_supported(
            "MinHash LSH indices do not recalculate fragment coverage from their files; the fragment bitmap of the index metadata is authoritative".to_string(),
        ))
    }
}

impl MinHashLshIndex {
    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("MinHash LSH remap")?;
        let files = MinHashLshIndexBuilder::try_new(self.params.clone())?
            .rebuild_from(
                vec![self.signature_source(RowIdTransform::Remap(mapping))],
                None,
                dest_store,
            )
            .await?;
        self.created_index(files)
    }
}

#[async_trait]
impl ScalarIndex for MinHashLshIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        _metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        Err(Error::not_supported(format!(
            "MinHash LSH index cannot evaluate scalar filter {query:?}; query it with a MinHash similarity search instead"
        )))
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest_store).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("MinHash LSH update")?;
        let transform = match &old_data_filter {
            Some(filter) => RowIdTransform::Filter(filter),
            None => RowIdTransform::Keep,
        };
        let files = MinHashLshIndexBuilder::try_new(self.params.clone())?
            .rebuild_from(
                vec![self.signature_source(transform)],
                Some(new_data),
                dest_store,
            )
            .await?;
        self.created_index(files)
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(TrainingCriteria::new(TrainingOrdering::None).with_row_addr())
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh).with_params(&self.params))
    }
}

/// Merge existing MinHash LSH segments into one segment in `dest_store`.
///
/// See [`MinHashLshIndex::merge_segments`] for the source requirements.
#[deprecated(note = "use MinHashLshIndex::merge_segments with new_data = None")]
pub async fn merge_minhash_indices(
    sources: &[(&MinHashLshIndex, Option<&OldIndexDataFilter>)],
    dest_store: &dyn IndexStore,
) -> Result<CreatedIndex> {
    crate::resources::admission::check_unscoped_index_build("MinHash LSH segment merge")?;
    MinHashLshIndex::merge_segments(sources, None, dest_store, noop_progress()).await
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use arrow_array::record_batch;
    use lance_core::cache::{CacheDecode, CacheEntry};
    use lance_core::utils::tempfile::TempDir;
    use rstest::rstest;

    fn signature_batch(row_ids: Vec<u64>, signatures: Vec<u16>, num_hashes: i32) -> RecordBatch {
        RecordBatch::try_new(
            signatures_schema(num_hashes, true),
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", DataType::UInt16, false)),
                    num_hashes,
                    Arc::new(UInt16Array::from(signatures)),
                    None,
                )),
            ],
        )
        .unwrap()
    }

    fn disk_roundtrip(codec: CacheCodec, entry: CacheEntry) -> (CacheEntry, Bytes) {
        let dir = TempDir::default();
        let path = dir.std_path().join("minhash.cache");
        codec
            .serialize(&entry, &mut std::fs::File::create(&path).unwrap())
            .unwrap();
        drop(entry);
        let payload = std::fs::read(path).unwrap();
        // Model a backend reading into aligned storage. Misaligned IPC buffers
        // may be copied by Arrow even though the codec itself does not copy.
        let mut storage = vec![0; payload.len() + 64];
        let offset = (storage.as_ptr() as usize).next_multiple_of(64) - storage.as_ptr() as usize;
        storage[offset..offset + payload.len()].copy_from_slice(&payload);
        let bytes = Bytes::from(storage).slice(offset..offset + payload.len());
        let result = codec.deserialize(&bytes).hit().unwrap();
        // IPC permits EOF after a complete batch instead of the 8-byte EOS marker.
        let without_eos = bytes.len() - 8;
        assert!(
            codec
                .deserialize(&bytes.slice(..without_eos))
                .hit()
                .is_some()
        );
        for len in 0..bytes.len() {
            if len == without_eos {
                continue;
            }
            assert!(
                matches!(codec.deserialize(&bytes.slice(..len)), CacheDecode::Miss(_)),
                "accepted truncated entry of {len} bytes"
            );
        }
        (result, bytes)
    }

    fn assert_zero_copy(batch: &RecordBatch, bytes: &Bytes) {
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        let mut arrays: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| column.to_data())
            .collect();
        while let Some(array) = arrays.pop() {
            for buffer in array.buffers().iter().filter(|buffer| !buffer.is_empty()) {
                let ptr = buffer.as_ptr() as usize;
                assert!(
                    ptr >= start && ptr + buffer.len() <= end,
                    "buffer was copied"
                );
            }
            arrays.extend(array.child_data().iter().cloned());
        }
    }

    #[rstest]
    #[case::empty(vec![], vec![], 0..0)]
    #[case::repeated_keys(vec![0, 0, u64::MAX], vec![0, u32::MAX, 42], 0..3)]
    #[case::sliced(vec![0, 1, 1, u64::MAX], vec![0, u32::MAX, 42, 9], 1..3)]
    fn band_page_cache_codec(
        #[case] keys: Vec<u64>,
        #[case] doc_ids: Vec<u32>,
        #[case] rows: Range<usize>,
    ) {
        let batch = record_batch!(
            (BAND_KEY_COL, UInt64, keys.clone()),
            (DOC_ID_COL, UInt32, doc_ids.clone())
        )
        .unwrap()
        .slice(rows.start, rows.len());
        let (restored, bytes) = disk_roundtrip(
            BandPageKey::codec().expect("band pages must support disk caching"),
            Arc::new(BandPage { batch }),
        );
        let restored = restored.downcast_ref::<BandPage>().unwrap();
        assert_zero_copy(&restored.batch, &bytes);
        drop(bytes);
        let (restored_keys, restored_doc_ids) = restored.columns().unwrap();
        assert_eq!(restored_keys, &keys[rows.clone()]);
        assert_eq!(restored_doc_ids, &doc_ids[rows]);
    }

    #[rstest]
    #[case::empty(vec![], vec![], 128, 0..0)]
    #[case::one_hash(vec![0, u64::MAX], vec![0, u16::MAX], 1, 0..2)]
    #[case::two_hashes(vec![7, 1_u64 << 32], vec![0, 1, u16::MAX, 32768], 2, 0..2)]
    #[case::sliced(vec![99, 7, 1_u64 << 32, 9], vec![9, 9, 0, 1, u16::MAX, 32768, 8, 8], 2, 1..3)]
    #[case::max_width(vec![u64::MAX], vec![u16::MAX; MAX_NUM_HASHES as usize], MAX_NUM_HASHES as i32, 0..1)]
    fn signature_chunk_cache_codec(
        #[case] row_ids: Vec<u64>,
        #[case] signatures: Vec<u16>,
        #[case] num_hashes: i32,
        #[case] rows: Range<usize>,
    ) {
        let batch = signature_batch(row_ids.clone(), signatures.clone(), num_hashes)
            .slice(rows.start, rows.len());
        let (restored, bytes) = disk_roundtrip(
            SignatureChunkKey::codec().expect("signature chunks must support disk caching"),
            Arc::new(SignatureChunk { batch }),
        );
        let restored = restored.downcast_ref::<SignatureChunk>().unwrap();
        assert_zero_copy(&restored.batch, &bytes);
        drop(bytes);
        let (restored_row_ids, restored_signatures) =
            signature_columns(&restored.batch, num_hashes as usize).unwrap();
        assert_eq!(restored_row_ids.values().as_ref(), &row_ids[rows.clone()]);
        assert_eq!(
            restored_signatures,
            &signatures[rows.start * num_hashes as usize..rows.end * num_hashes as usize]
        );
    }

    #[test]
    fn band_page_owns_only_its_slice() {
        let batch = record_batch!(
            (BAND_KEY_COL, UInt64, (0..10_000).collect::<Vec<u64>>()),
            (DOC_ID_COL, UInt32, (0..10_000).collect::<Vec<u32>>())
        )
        .unwrap();
        let page = BandPage::try_from_batch(&batch.slice(123, 2)).unwrap();
        assert_eq!(page.columns().unwrap(), (&[123, 124][..], &[123, 124][..]));
        assert!(page.deep_size_of() < 1024, "page retained the source batch");
    }

    fn assert_invalid_batch<T: CacheCodecImpl + std::fmt::Debug>(
        batch: RecordBatch,
        message: &str,
    ) {
        let mut body = Vec::new();
        CacheEntryWriter::new(&mut body).write_ipc(&batch).unwrap();
        let bytes = Bytes::from(body);
        let error = T::deserialize(&mut CacheEntryReader::new(&bytes, 0, 1)).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::missing_keys(record_batch!((DOC_ID_COL, UInt32, [1])).unwrap(), BAND_KEY_COL)]
    #[case::wrong_key_type(record_batch!((BAND_KEY_COL, UInt32, [1]), (DOC_ID_COL, UInt32, [1])).unwrap(), BAND_KEY_COL)]
    #[case::wrong_doc_type(record_batch!((BAND_KEY_COL, UInt64, [1]), (DOC_ID_COL, UInt64, [1])).unwrap(), DOC_ID_COL)]
    #[case::null_keys(record_batch!((BAND_KEY_COL, UInt64, [None]), (DOC_ID_COL, UInt32, [1])).unwrap(), BAND_KEY_COL)]
    #[case::null_docs(record_batch!((BAND_KEY_COL, UInt64, [1]), (DOC_ID_COL, UInt32, [None])).unwrap(), DOC_ID_COL)]
    fn band_page_cache_rejects_invalid_columns(#[case] batch: RecordBatch, #[case] message: &str) {
        assert_invalid_batch::<BandPage>(batch, message);
    }

    #[rstest]
    #[case::zero_width(0)]
    #[case::too_wide(MAX_NUM_HASHES as i32 + 1)]
    fn signature_chunk_cache_rejects_invalid_width(#[case] num_hashes: i32) {
        assert_invalid_batch::<SignatureChunk>(
            RecordBatch::new_empty(signatures_schema(num_hashes, true)),
            "num_hashes",
        );
    }

    #[rstest]
    #[case::null_row_ids(vec![None], vec![Some(vec![Some(1), Some(2)])], ROW_ID)]
    #[case::null_signatures(vec![Some(1)], vec![None], SIGNATURE_COL)]
    #[case::null_values(vec![Some(1)], vec![Some(vec![Some(1), None])], SIGNATURE_COL)]
    fn signature_chunk_cache_rejects_nulls(
        #[case] row_ids: Vec<Option<u64>>,
        #[case] signatures: Vec<Option<Vec<Option<u16>>>>,
        #[case] message: &str,
    ) {
        let batch = RecordBatch::try_from_iter(vec![
            (ROW_ID, Arc::new(UInt64Array::from(row_ids)) as ArrayRef),
            (
                SIGNATURE_COL,
                Arc::new(FixedSizeListArray::from_iter_primitive::<UInt16Type, _, _>(
                    signatures, 2,
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        assert_invalid_batch::<SignatureChunk>(batch, message);
    }

    #[rstest]
    #[case::missing_signature(record_batch!((ROW_ID, UInt64, [1])).unwrap(), SIGNATURE_COL)]
    #[case::wrong_signature_type(record_batch!((ROW_ID, UInt64, [1]), (SIGNATURE_COL, UInt16, [1])).unwrap(), SIGNATURE_COL)]
    fn signature_chunk_cache_rejects_invalid_columns(
        #[case] batch: RecordBatch,
        #[case] message: &str,
    ) {
        assert_invalid_batch::<SignatureChunk>(batch, message);
    }

    #[test]
    fn signature_chunk_cache_batches_writes() {
        #[derive(Default)]
        struct CountWrites(usize);

        impl std::io::Write for CountWrites {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 += 1;
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let chunk: CacheEntry = Arc::new(SignatureChunk {
            batch: signature_batch((0..32).collect(), vec![12345; 32 * 128], 128),
        });
        let mut writer = CountWrites::default();
        SignatureChunkKey::codec()
            .unwrap()
            .serialize(&chunk, &mut writer)
            .unwrap();
        assert!(writer.0 < 100, "issued {} small writes", writer.0);
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    use arrow_array::StringArray;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_io::storage::Storage;
    use rstest::rstest;
    use std::collections::{BTreeMap, HashSet};

    use crate::metrics::NoOpMetricsCollector;
    use crate::scalar::lance_format::LanceIndexStore;

    #[rstest]
    #[case::sparse(0)]
    #[case::dense(1)]
    #[case::skewed(2)]
    #[case::partial_overlap(3)]
    #[case::sparse_then_dense(4)]
    #[case::dense_prefix(5)]
    #[case::dense_then_sparse(6)]
    #[case::sparse_dense_sparse(7)]
    fn test_bucket_selection_matches_all_postings_across_refills_and_seek(#[case] shape: usize) {
        let buckets: Vec<Vec<u32>> = (0..64)
            .map(|band| match shape {
                0 => (0..128).map(|row| (row * 64 + band) as u32).collect(),
                1 => (0..128).map(|row| row as u32).collect(),
                2 if band == 0 => (0..512).map(|row| row as u32).collect(),
                2 => (0..16).map(|row| (row * 64 + band) as u32).collect(),
                4 => (0..64)
                    .map(|row| (row * 64 + band) as u32)
                    .chain(10_000..10_128)
                    .collect(),
                5 | 6 => (0..if shape == 5 { 8 } else { 128 })
                    .chain((0..128).map(|row| 10_000 + row * 64 + band as u32))
                    .collect(),
                7 => (0..128)
                    .map(|row| (row * 64 + band) as u32)
                    .chain(10_000..10_128)
                    .chain((0..128).map(|row| 20_000 + row * 64 + band as u32))
                    .collect(),
                _ => (0..128).map(|row| (row * 32 + band / 2) as u32).collect(),
            })
            .collect();
        let expected: Vec<(u32, u32)> = {
            let mut counts = BTreeMap::new();
            for bucket in &buckets {
                for &doc_id in bucket {
                    *counts.entry(doc_id).or_insert(0) += 1;
                }
            }
            counts.into_iter().collect()
        };
        let cursors = buckets
            .iter()
            .map(|bucket| {
                let mut window = Vec::with_capacity(2);
                window.extend_from_slice(&bucket[..bucket.len().min(2)]);
                BucketCursor {
                    next: 0,
                    end: bucket.len(),
                    window: window.into_iter(),
                }
            })
            .collect();
        let mut scan = BucketScan::new(cursors);
        let mut actual = Vec::new();
        let mut saved = None;
        let mut has_heap_after_dense = false;
        let mut has_sampling_after_heap = false;
        loop {
            if scan.needs_refill() {
                for (cursor, bucket) in scan.cursors.iter_mut().zip(&buckets) {
                    let held = cursor.window.as_slice().len();
                    if held < 4 && cursor.next + held < cursor.end {
                        let mut window = cursor.window.as_slice().to_vec();
                        window.extend_from_slice(
                            &bucket[cursor.next + held..(cursor.next + held + 2).min(cursor.end)],
                        );
                        cursor.window = window.into_iter();
                    }
                }
                scan.refresh_heads();
            }
            let Some(candidate) = scan.pop_candidate() else {
                break;
            };
            if (shape == 5 || shape == 6) && candidate.0 >= 10_000
                || shape == 7 && candidate.0 >= 20_000
            {
                has_heap_after_dense |= matches!(scan.strategy, SelectionStrategy::Heap);
            }
            if shape == 7 && (10_000..10_128).contains(&candidate.0) {
                has_sampling_after_heap |= matches!(scan.strategy, SelectionStrategy::Sampling);
            }
            actual.push(candidate);
            if actual.len() == 80 {
                assert_eq!(
                    matches!(scan.strategy, SelectionStrategy::Heap),
                    !matches!(shape, 1 | 5 | 6),
                    "shape {shape} selected the wrong strategy"
                );
                saved = Some(scan.positions());
            }
        }
        assert_eq!(actual, expected);
        if matches!(shape, 5..=7) {
            assert!(
                has_heap_after_dense,
                "shape {shape} did not return to heap merging"
            );
        }
        if shape == 7 {
            assert!(
                has_sampling_after_heap,
                "dense cluster did not leave heap merging"
            );
        }
        if shape == 4 {
            assert!(matches!(scan.strategy, SelectionStrategy::Linear));
        }
        let positions = saved.unwrap();
        scan.seek(&positions);
        let resumed = expected[80..].to_vec();
        let mut actual = Vec::new();
        while actual.len() < resumed.len() {
            if scan.needs_refill() {
                for (cursor, bucket) in scan.cursors.iter_mut().zip(&buckets) {
                    let held = cursor.window.as_slice().len();
                    if held < 4 && cursor.next + held < cursor.end {
                        let mut window = cursor.window.as_slice().to_vec();
                        window.extend_from_slice(
                            &bucket[cursor.next + held..(cursor.next + held + 2).min(cursor.end)],
                        );
                        cursor.window = window.into_iter();
                    }
                }
                scan.refresh_heads();
            }
            actual.push(scan.pop_candidate().unwrap());
        }
        assert_eq!(actual, resumed);
    }

    #[rstest]
    #[case::empty(0)]
    #[case::default(16)]
    #[case::below_threshold(31)]
    #[case::at_threshold(32)]
    fn test_sampling_only_when_heap_is_possible(#[case] bands: usize) {
        let cursors = (0..bands)
            .map(|band| BucketCursor {
                next: 0,
                end: 128,
                window: (0..128)
                    .map(|row| (row * bands + band) as u32)
                    .collect::<Vec<_>>()
                    .into_iter(),
            })
            .collect();
        let mut scan = BucketScan::new(cursors);
        for doc_id in 0..HEAP_SAMPLE_CANDIDATES {
            if bands == 0 {
                assert_eq!(scan.pop_candidate(), None);
            } else {
                assert_eq!(scan.pop_candidate(), Some((doc_id as u32, 1)));
            }
        }
        assert_eq!(
            matches!(scan.strategy, SelectionStrategy::Heap),
            bands >= HEAP_MIN_BUCKETS
        );
        assert_eq!(scan.sampled, 0);
        assert_eq!(scan.shared_total, 0);
        scan.seek(&vec![0; bands]);
        assert_eq!(
            matches!(scan.strategy, SelectionStrategy::Sampling),
            bands >= HEAP_MIN_BUCKETS
        );
        assert!(scan.heap.is_none());
    }

    #[tokio::test]
    async fn test_real_sparse_postings_enter_heap_and_refill_windows() {
        let query = (0..40)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let texts: Vec<String> = (0..300)
            .map(|row| {
                (0..40)
                    .map(|word| {
                        if word < 4 {
                            format!("word{}", (row % 37) + word)
                        } else {
                            format!("unique{row}_{word}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let params = MinHashLshIndexParams {
            num_hashes: 256,
            num_bands: 256,
            ..Default::default()
        };
        let builder = MinHashLshIndexBuilder::try_new(params)
            .unwrap()
            .with_page_rows(1)
            .unwrap();
        let details = builder.params().details_any().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    texts.iter().map(String::as_str).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(UInt64Array::from_iter_values(0..texts.len() as u64)) as ArrayRef,
            ],
        )
        .unwrap();
        let input = RecordBatchStreamAdapter::new(schema, futures::stream::iter([Ok(batch)]));
        builder
            .train(Box::pin(input), store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::no_cache();
        let mut loaded = MinHashLshIndex::load(store, &details, None, &cache)
            .await
            .unwrap();
        // One row per page and one page per refill make every later row of a
        // bucket prove that the production window path read another page.
        Arc::get_mut(&mut loaded).unwrap().window_pages = 1;
        let index = loaded;
        let signature = index.query_signature(&query).unwrap();
        let query_keys: HashSet<u64> = signature.band_keys.iter().copied().collect();
        let expected = {
            let batch = index
                .bands
                .read_range(0..index.bands.num_rows(), None)
                .await
                .unwrap();
            let page = BandPage::try_from_batch(&batch).unwrap();
            let (keys, doc_ids) = page.columns().unwrap();
            let mut counts = BTreeMap::new();
            for (&key, &doc_id) in keys.iter().zip(doc_ids) {
                if query_keys.contains(&key) {
                    *counts.entry(doc_id).or_insert(0u32) += 1;
                }
            }
            counts.into_iter().collect::<Vec<_>>()
        };

        let mut scan = index
            .open_buckets(&signature.band_keys, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(index.page_max_keys.len() > 1);
        assert!(scan.cursors.len() >= HEAP_MIN_BUCKETS);
        let initial = scan
            .cursors
            .iter()
            .map(|cursor| (cursor.next, cursor.window.as_slice().len()))
            .collect::<Vec<_>>();
        let mut actual = Vec::new();
        let mut heap_admitted = false;
        let mut refilled = false;
        while let Some(candidate) = index
            .next_candidate(&mut scan, &NoOpMetricsCollector)
            .await
            .unwrap()
        {
            actual.push(candidate);
            if actual.len() == HEAP_SAMPLE_CANDIDATES {
                assert!(
                    matches!(scan.strategy, SelectionStrategy::Heap),
                    "fixture did not admit the heap after {HEAP_SAMPLE_CANDIDATES} candidates"
                );
                heap_admitted = true;
            }
            refilled |= scan
                .cursors
                .iter()
                .zip(&initial)
                .any(|(cursor, &(start, initial_len))| cursor.next > start + initial_len);
        }
        assert!(heap_admitted);
        assert!(refilled, "the scan never consumed a refilled window");
        assert_eq!(actual, expected);
    }

    fn scan_with_windows(windows: Vec<Vec<u32>>) -> BucketScan {
        let cursors = windows
            .into_iter()
            .map(|w| BucketCursor {
                next: 0,
                end: w.len(),
                window: w.into_iter(),
            })
            .collect();
        BucketScan::new(cursors)
    }

    #[test]
    fn test_pop_linear_candidate_empty_and_single() {
        let mut empty = scan_with_windows(vec![]);
        assert_eq!(empty.pop_linear_candidate(), None);

        let mut all_empty = scan_with_windows(vec![vec![], vec![]]);
        assert_eq!(all_empty.pop_linear_candidate(), None);

        let mut single = scan_with_windows(vec![vec![7, 9]]);
        assert_eq!(single.pop_linear_candidate(), Some((7, 1)));
        assert_eq!(single.cursors[0].next, 1);
        assert_eq!(single.pop_linear_candidate(), Some((9, 1)));
        assert_eq!(single.cursors[0].next, 2);
        assert_eq!(single.pop_linear_candidate(), None);
    }

    #[test]
    fn test_pop_linear_candidate_sparse_positions() {
        // Unique minimum at start, middle, and end.
        let mut at_start = scan_with_windows(vec![vec![1, 10], vec![5], vec![9]]);
        assert_eq!(at_start.pop_linear_candidate(), Some((1, 1)));
        assert_eq!(at_start.positions(), vec![1, 0, 0]);

        let mut at_middle = scan_with_windows(vec![vec![5], vec![1, 10], vec![9]]);
        assert_eq!(at_middle.pop_linear_candidate(), Some((1, 1)));
        assert_eq!(at_middle.positions(), vec![0, 1, 0]);

        let mut at_end = scan_with_windows(vec![vec![5], vec![9], vec![1, 10]]);
        assert_eq!(at_end.pop_linear_candidate(), Some((1, 1)));
        assert_eq!(at_end.positions(), vec![0, 0, 1]);
    }

    #[test]
    fn test_pop_linear_candidate_dense_with_gaps_and_all_match() {
        // Matching cursors at indices 1 and 3 with non-matching cursors before,
        // between, and after.
        let mut gapped =
            scan_with_windows(vec![vec![10], vec![2, 20], vec![5], vec![2, 30], vec![8]]);
        assert_eq!(gapped.pop_linear_candidate(), Some((2, 2)));
        assert_eq!(gapped.positions(), vec![0, 1, 0, 1, 0]);
        assert_eq!(gapped.cursors[1].window.as_slice(), &[20]);
        assert_eq!(gapped.cursors[3].window.as_slice(), &[30]);

        // All cursors matching the same minimum doc id.
        let mut all_match = scan_with_windows(vec![vec![4, 5], vec![4, 6], vec![4, 7]]);
        assert_eq!(all_match.pop_linear_candidate(), Some((4, 3)));
        assert_eq!(all_match.positions(), vec![1, 1, 1]);
        assert_eq!(all_match.pop_linear_candidate(), Some((5, 1)));
        assert_eq!(all_match.positions(), vec![2, 1, 1]);
    }

    #[test]
    fn test_pop_linear_candidate_u32_max_head() {
        let mut scan = scan_with_windows(vec![vec![], vec![u32::MAX], vec![u32::MAX]]);
        assert_eq!(scan.pop_linear_candidate(), Some((u32::MAX, 2)));
        assert_eq!(scan.positions(), vec![0, 1, 1]);
        assert_eq!(scan.pop_linear_candidate(), None);
    }
}

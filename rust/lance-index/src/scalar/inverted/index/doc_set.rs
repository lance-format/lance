// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::documents::docs_identity_column_of;

#[derive(Debug, Clone, DeepSizeOf, Copy)]
pub enum DocInfo {
    Located(LocatedDocInfo),
    Raw(RawDocInfo),
}

impl DocInfo {
    pub fn doc_id(&self) -> u64 {
        match self {
            Self::Raw(info) => info.doc_id as u64,
            Self::Located(info) => info.row_id,
        }
    }

    pub fn frequency(&self) -> u32 {
        match self {
            Self::Raw(info) => info.frequency,
            Self::Located(info) => info.frequency as u32,
        }
    }
}

impl Eq for DocInfo {}

impl PartialEq for DocInfo {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id() == other.doc_id()
    }
}

impl PartialOrd for DocInfo {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DocInfo {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.doc_id().cmp(&other.doc_id())
    }
}

#[derive(Debug, Clone, Default, DeepSizeOf, Copy)]
pub struct LocatedDocInfo {
    pub row_id: u64,
    pub frequency: f32,
}

impl LocatedDocInfo {
    pub fn new(row_id: u64, frequency: f32) -> Self {
        Self { row_id, frequency }
    }
}

impl Eq for LocatedDocInfo {}

impl PartialEq for LocatedDocInfo {
    fn eq(&self, other: &Self) -> bool {
        self.row_id == other.row_id
    }
}

impl PartialOrd for LocatedDocInfo {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LocatedDocInfo {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.row_id.cmp(&other.row_id)
    }
}

#[derive(Debug, Clone, Default, DeepSizeOf, Copy)]
pub struct RawDocInfo {
    pub doc_id: u32,
    pub frequency: u32,
}

impl RawDocInfo {
    pub fn new(doc_id: u32, frequency: u32) -> Self {
        Self { doc_id, frequency }
    }
}

impl Eq for RawDocInfo {}

impl PartialEq for RawDocInfo {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id
    }
}

impl PartialOrd for RawDocInfo {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RawDocInfo {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.doc_id.cmp(&other.doc_id)
    }
}

/// Lucene SmallFloat-style document-length quantization for 256-document-block scoring and impact
/// norms: a 4-mantissa-bit float-like byte code. Values 0-7 are exact; larger
/// values keep their top four significand bits (relative error <= 6.25%) and
/// decode to their bucket floor. The floor only ever shortens a doc, so impact
/// bounds remain conservative for exact scoring as well as quantized scoring.
pub(in super::super) fn quantize_doc_length(value: u32) -> u8 {
    let num_bits = 32 - value.leading_zeros();
    if num_bits < 4 {
        value as u8
    } else {
        let shift = num_bits - 4;
        (((value >> shift) as u8) & 0x07) | (((shift + 1) as u8) << 3)
    }
}

#[inline]
pub(in super::super) fn dequantize_doc_length(code: u8) -> u32 {
    DEQUANTIZED_DOC_LENGTHS[code as usize]
}

pub(in super::super) static DEQUANTIZED_DOC_LENGTHS: [u32; 256] = build_dequantized_doc_lengths();

pub(super) const fn build_dequantized_doc_lengths() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut code = 0usize;
    while code < 256 {
        let bits = (code & 0x07) as u64;
        let shift = (code >> 3) as i64 - 1;
        let decoded = if shift < 0 {
            bits
        } else {
            (bits | 0x08) << shift
        };
        // Codes past the largest u32 encoding are never produced; saturate so
        // the table stays total.
        table[code] = if decoded > u32::MAX as u64 {
            u32::MAX
        } else {
            decoded as u32
        };
        code += 1;
    }
    table
}

#[derive(Debug, Clone)]
pub(super) enum NumTokens {
    Owned(Vec<u32>),
    Shared(ScalarBuffer<u32>),
}

impl Default for NumTokens {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl std::ops::Deref for NumTokens {
    type Target = [u32];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(values) => values,
            Self::Shared(values) => values,
        }
    }
}

impl DeepSizeOf for NumTokens {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Owned(values) => values.deep_size_of_children(context),
            Self::Shared(values) => values.deep_size_of_children(context),
        }
    }
}

impl NumTokens {
    fn with_capacity(capacity: usize) -> Self {
        Self::Owned(Vec::with_capacity(capacity))
    }

    fn into_owned(self) -> Vec<u32> {
        match self {
            Self::Owned(values) => values,
            Self::Shared(values) => values.to_vec(),
        }
    }

    fn push(&mut self, value: u32) {
        match self {
            Self::Owned(values) => values.push(value),
            Self::Shared(values) => {
                let mut owned = values.to_vec();
                owned.push(value);
                *self = Self::Owned(owned);
            }
        }
    }

    fn memory_size(&self) -> usize {
        match self {
            Self::Owned(values) => values.capacity() * std::mem::size_of::<u32>(),
            Self::Shared(values) => values.inner().capacity(),
        }
    }

    fn as_mut_vec(&mut self) -> &mut Vec<u32> {
        if let Self::Shared(values) = self {
            *self = Self::Owned(values.to_vec());
        }
        match self {
            Self::Owned(values) => values,
            Self::Shared(_) => unreachable!(),
        }
    }
}

// DocSet is a mapping from row ids to the number of tokens in the document
// It's used to sort the documents by the bm25 score
#[derive(Debug, Clone, Default)]
pub struct DocSet {
    pub(super) row_ids: Vec<u64>,
    pub(super) num_tokens: NumTokens,
    // One flat u32 column per list boundary. This avoids a Vec allocation per
    // document while preserving the full logical document coordinate.
    pub(super) doc_indices: Vec<Vec<u32>>,
    // (row_id, doc_id) pairs sorted by row_id
    pub(super) inv: Vec<(u64, u32)>,

    pub(super) total_tokens: u64,

    // 256-document-block partitions score with quantized document lengths: the
    // flag is set at partition load and the byte-norm slab bakes lazily on
    // first scoring use (shared by clones of the loaded set). 128-block
    // partitions never set the flag and keep exact scoring.
    pub(super) scoring_quantized: bool,
    pub(super) norms: Arc<std::sync::OnceLock<Box<[u8]>>>,
    // Memoized answer to `row_ids_strictly_ascending`. Filled on first query use;
    // build-time appends happen before any query touches it.
    row_ids_ascending: Arc<std::sync::OnceLock<bool>>,
    /// The column this set's identities were read from, carried so a builder
    /// derived from it rewrites them under the same name. A set built from
    /// scratch keeps the legacy default until the build is told otherwise.
    pub(super) identity_column: &'static str,
}

impl DocSet {
    /// The column this set's documents are (or will be) stored under.
    pub(crate) fn identity_column(&self) -> &'static str {
        self.identity_column
    }
}

impl DeepSizeOf for DocSet {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.row_ids.deep_size_of_children(context)
            + self.num_tokens.deep_size_of_children(context)
            + self.doc_indices.deep_size_of_children(context)
            + self.inv.deep_size_of_children(context)
            + self
                .norms
                .get()
                .map(|slab| std::mem::size_of_val(slab.as_ref()))
                .unwrap_or(0)
    }
}

/// Count the runs of equal values in a sequence sorted by row id, i.e. the
/// number of distinct row ids it contains. Row addresses sort the same way, so
/// the address-keyed document view shares it.
pub(in crate::scalar::inverted) fn count_row_id_runs(row_ids: impl Iterator<Item = u64>) -> usize {
    let mut distinct = 0;
    let mut previous = None;
    for row_id in row_ids {
        if previous != Some(row_id) {
            distinct += 1;
            previous = Some(row_id);
        }
    }
    distinct
}

impl DocSet {
    pub(crate) fn with_coordinate_rank(coordinate_rank: usize) -> Self {
        Self {
            doc_indices: (0..coordinate_rank).map(|_| Vec::new()).collect(),
            ..Default::default()
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        // Use num_tokens instead of row_ids so the deferred-row_ids
        // scoring path (which constructs a DocSet via
        // [`Self::from_num_tokens_only`]) still reports the right doc
        // count.
        self.num_tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True iff the per-doc `row_id` array is populated. The
    /// deferred-row_id scoring path constructs DocSets with the array
    /// left empty so wand can skip the load; callers that need to do
    /// row_id lookups in the inner loop must check this and fall back
    /// to async resolution otherwise.
    #[inline]
    pub fn has_row_ids(&self) -> bool {
        !self.row_ids.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&u64, &u32)> {
        self.row_ids.iter().zip(self.num_tokens.iter())
    }

    pub fn row_id(&self, doc_id: u32) -> u64 {
        self.row_ids[doc_id as usize]
    }

    pub fn doc_index(&self, doc_id: u32) -> Vec<u32> {
        self.doc_indices
            .iter()
            .map(|coordinates| coordinates[doc_id as usize])
            .collect()
    }

    pub fn coordinate(&self, doc_id: u32, rank: usize) -> u32 {
        self.doc_indices[rank][doc_id as usize]
    }

    pub fn coordinate_rank(&self) -> usize {
        self.doc_indices.len()
    }

    /// True iff `row_id(doc_id)` is strictly increasing in `doc_id`, i.e. the
    /// per-doc `row_ids` array is sorted with no duplicates. This is the exact
    /// condition the combined_fields read-pruning fast path requires: doc-id
    /// order equals row-id order (so a posting block's row-id span is an
    /// interval, letting a row-id seek skip whole blocks) and every row owns a
    /// single doc (no list-element or legacy list multiplicity, so a term
    /// contributes at most one posting per partition per row).
    ///
    /// This checks ascension only, not liveness. A tombstoned slot holds
    /// [`RowAddress::TOMBSTONE_ROW`] (`u64::MAX`), which breaks ascension wherever
    /// another slot follows it but not when it is the last one, so a set whose
    /// final document is tombstoned still reports `true`. Only the build-side sets
    /// (`PartitionDocuments::load_build_docset`) tombstone in place, and
    /// `combined_fields_search` forces the full-read fallback for legacy
    /// partitions regardless of this answer.
    ///
    /// Computed once per loaded set and memoized (shared across clones). An empty
    /// set is vacuously ascending, matching the modern side's
    /// `ResidentAddressProjection::dense_and_strictly_ascending`.
    pub fn row_ids_strictly_ascending(&self) -> bool {
        *self
            .row_ids_ascending
            .get_or_init(|| self.row_ids.windows(2).all(|w| w[0] < w[1]))
    }

    /// Number of distinct row ids this set covers, which row-granularity BM25F
    /// statistics need.
    ///
    /// Equal to [`Self::len`] whenever each row owns a single document, and
    /// strictly smaller on an `inv`-keyed set where a row owns a run of documents
    /// (see [`Self::doc_ids`]).
    ///
    /// Linear in the number of documents, over an already-loaded set: both `inv`
    /// and the legacy `row_ids` array are sorted by row id, so the documents of
    /// one row form a contiguous run. Tombstoned (frag-reuse deleted) documents
    /// are absent from `inv` and therefore uncounted, matching
    /// [`Self::doc_length_by_row_id`], which reports 0 for them.
    pub fn num_distinct_rows(&self) -> usize {
        // Memoized and shared with the combined_fields fast-path check, so the
        // one-document-per-row case answers without a scan after the first query.
        if self.row_ids_strictly_ascending() {
            return self.len();
        }
        if !self.inv.is_empty() {
            return count_row_id_runs(self.inv.iter().map(|entry| entry.0));
        }
        count_row_id_runs(self.row_ids.iter().copied())
    }

    /// Resolve a `row_id` to every `doc_id` it owns.
    ///
    /// Row-document indexes map each row to a single document. Element-document
    /// indexes (and older list indexes) can map one row to several documents,
    /// so a single `row_id` may own multiple `doc_id`s sharing that key in `inv`.
    /// The prefilter path (`flat_search`) walks an allow-list of row_ids and
    /// must evaluate all of those documents for that row.
    ///
    /// Only the `inv` branch answers with several. A no-metadata legacy set
    /// holds one document per row, so the branch below resolves it with a single
    /// binary search.
    pub fn doc_ids(&self, row_id: u64) -> impl Iterator<Item = u64> + '_ {
        if self.inv.is_empty() {
            // in legacy format, the row id is doc id (one document per row)
            let found = self.row_ids.binary_search(&row_id).is_ok();
            Either::Left(found.then_some(row_id).into_iter())
        } else {
            // `inv` is sorted by row_id, so the entries sharing this key form a
            // contiguous run; yield the doc_id of each.
            let lo = self.inv.partition_point(|entry| entry.0 < row_id);
            let hi = self.inv.partition_point(|entry| entry.0 <= row_id);
            Either::Right(self.inv[lo..hi].iter().map(|entry| entry.1 as u64))
        }
    }
    pub fn total_tokens_num(&self) -> u64 {
        self.total_tokens
    }

    #[inline]
    pub fn average_length(&self) -> f32 {
        self.total_tokens as f32 / self.len() as f32
    }

    pub fn calculate_block_max_scores<'a>(
        &self,
        doc_ids: impl Iterator<Item = &'a u32>,
        freqs: impl Iterator<Item = &'a u32>,
    ) -> Vec<f32> {
        self.calculate_block_max_scores_with_block_size(doc_ids, freqs, LEGACY_BLOCK_SIZE)
    }

    pub fn calculate_block_max_scores_with_block_size<'a>(
        &self,
        doc_ids: impl Iterator<Item = &'a u32>,
        freqs: impl Iterator<Item = &'a u32>,
        block_size: usize,
    ) -> Vec<f32> {
        validate_block_size(block_size).expect("invalid posting list block size");
        let avgdl = self.average_length();
        let length = doc_ids.size_hint().0;
        let num_blocks = length.div_ceil(block_size);
        let mut block_max_scores = Vec::with_capacity(num_blocks);
        let idf_scale = posting_idf(length, self.len()) * (K1 + 1.0);
        let mut max_score = f32::MIN;
        for (i, (doc_id, freq)) in doc_ids.zip(freqs).enumerate() {
            let doc_norm = bm25_length_norm(self.num_tokens(*doc_id) as f32, avgdl);
            let freq = *freq as f32;
            let score = freq / (freq + doc_norm);
            if score > max_score {
                max_score = score;
            }
            if (i + 1) % block_size == 0 {
                max_score *= idf_scale;
                block_max_scores.push(max_score);
                max_score = f32::MIN;
            }
        }
        if !length.is_multiple_of(block_size) {
            max_score *= idf_scale;
            block_max_scores.push(max_score);
        }
        block_max_scores
    }

    pub(crate) fn clear_reverse_lookup(&mut self) {
        self.inv.clear();
        self.inv.shrink_to_fit();
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.row_ids.shrink_to_fit();
        self.num_tokens.as_mut_vec().shrink_to_fit();
        for col in &mut self.doc_indices {
            col.shrink_to_fit();
        }
        self.inv.shrink_to_fit();
    }

    pub(crate) fn batch_schema_for(
        identity_column: &str,
        coord_rank: usize,
    ) -> Arc<arrow_schema::Schema> {
        let mut fields = vec![
            arrow_schema::Field::new(identity_column, DataType::UInt64, false),
            arrow_schema::Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
        ];
        for rank in 0..coord_rank {
            fields.push(arrow_schema::Field::new(
                doc_index_storage_column(rank),
                DataType::UInt32,
                false,
            ));
        }
        Arc::new(arrow_schema::Schema::new(fields))
    }

    pub(crate) fn coord_rank(&self) -> usize {
        self.doc_indices.len()
    }

    pub(crate) fn batch_schema(&self, identity_column: &str) -> Arc<arrow_schema::Schema> {
        Self::batch_schema_for(identity_column, self.doc_indices.len())
    }

    pub(crate) fn to_batch_range(
        &self,
        identity_column: &str,
        range: std::ops::Range<usize>,
    ) -> Result<RecordBatch> {
        let schema = self.batch_schema(identity_column);
        if range.start > range.end
            || range.end > self.row_ids.len()
            || range.end > self.num_tokens.len()
            || self.doc_indices.iter().any(|c| range.end > c.len())
        {
            return Err(Error::invalid_input(format!(
                "DocSet::to_batch_range({}..{}) out of bounds for row_ids={}, num_tokens={}, doc_indices={:?}",
                range.start,
                range.end,
                self.row_ids.len(),
                self.num_tokens.len(),
                self.doc_indices.iter().map(Vec::len).collect::<Vec<_>>(),
            )));
        }
        let row_id_col = UInt64Array::from_iter_values(self.row_ids[range.clone()].iter().copied());
        let num_tokens_col =
            UInt32Array::from_iter_values(self.num_tokens[range.clone()].iter().copied());

        let mut columns = Vec::with_capacity(2 + self.doc_indices.len());
        columns.push(Arc::new(row_id_col) as ArrayRef);
        columns.push(Arc::new(num_tokens_col) as ArrayRef);
        for coordinates in &self.doc_indices {
            columns.push(Arc::new(UInt32Array::from_iter_values(
                coordinates[range.clone()].iter().copied(),
            )) as ArrayRef);
        }

        let batch = RecordBatch::try_new(schema, columns)?;
        Ok(batch)
    }

    /// `identity_column` names the column the documents' identities are
    /// written under: [`ROW_ADDR`](lance_core::ROW_ADDR) from
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`](crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION)
    /// onward, [`ROW_ID`](lance_core::ROW_ID) for a segment written to be read
    /// as a legacy one.
    /// The name has to match the version the segment will be labelled with --
    /// see `docs_identity_column_of`.
    pub fn to_batch(&self, identity_column: &str) -> Result<RecordBatch> {
        self.to_batch_range(identity_column, 0..self.len())
    }

    // Compaction and legacy queries can need the entire scoring DocSet.
    // Its row identities, lengths, and element coordinates never require stored payloads.
    async fn read_scoring_columns(
        reader: &dyn IndexReader,
        identity: &'static str,
    ) -> Result<RecordBatch> {
        let mut columns = vec![identity, NUM_TOKEN_COL];
        columns.extend(
            super::super::stored_document_coordinates(reader.schema())
                .iter()
                .map(|field| field.name.as_str()),
        );
        reader
            .read_range(0..reader.num_rows(), Some(&columns))
            .await
    }

    pub async fn load(
        reader: Arc<dyn IndexReader>,
        is_legacy: bool,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let identity = docs_identity_column_of(reader.as_ref())?;
        let batch = Self::read_scoring_columns(reader.as_ref(), identity).await?;
        let row_id_col = batch[identity].as_primitive::<datatypes::UInt64Type>();
        let num_tokens_col = batch[NUM_TOKEN_COL].as_primitive::<datatypes::UInt32Type>();
        let mut doc_indices = Vec::new();
        for rank in 0.. {
            let column_name = doc_index_storage_column(rank);
            let Some(column) = batch.column_by_name(&column_name) else {
                break;
            };
            doc_indices.push(column.as_primitive::<datatypes::UInt32Type>());
        }
        let mut docs = Self::from_columns_with_doc_indices(
            row_id_col,
            num_tokens_col,
            &doc_indices,
            is_legacy,
            frag_reuse_index,
        )?;
        docs.identity_column = identity;
        Ok(docs)
    }

    /// Load scoring columns for remap in bounded 65,536-row windows without
    /// building or sorting the reverse `inv` lookup table (16 B/doc + sort
    /// scratch), which remap never reads, and without holding the entire Arrow
    /// input batch simultaneously with the output vectors.
    pub(crate) async fn load_for_remap(reader: Arc<dyn IndexReader>) -> Result<Self> {
        const DOC_LOAD_WINDOW_ROWS: usize = 65_536;

        let identity = docs_identity_column_of(reader.as_ref())?;
        let coord_fields = super::super::stored_document_coordinates(reader.schema());
        let coord_names: Vec<&str> = coord_fields.iter().map(|f| f.name.as_str()).collect();
        let mut columns = Vec::with_capacity(2 + coord_names.len());
        columns.push(identity);
        columns.push(NUM_TOKEN_COL);
        columns.extend(coord_names.iter().copied());

        let total_rows = reader.num_rows();
        let mut row_ids = Vec::with_capacity(total_rows);
        let mut num_tokens = Vec::with_capacity(total_rows);
        let mut doc_indices: Vec<Vec<u32>> = (0..coord_names.len())
            .map(|_| Vec::with_capacity(total_rows))
            .collect();
        let mut total_tokens = 0u64;

        for win_start in (0..total_rows).step_by(DOC_LOAD_WINDOW_ROWS) {
            let win_end = (win_start + DOC_LOAD_WINDOW_ROWS).min(total_rows);
            let batch = reader
                .read_range(win_start..win_end, Some(&columns))
                .await?;
            let row_id_col = batch[identity].as_primitive::<datatypes::UInt64Type>();
            let num_tokens_col = batch[NUM_TOKEN_COL].as_primitive::<datatypes::UInt32Type>();
            let batch_rows = row_id_col.len();
            if num_tokens_col.len() != batch_rows {
                return Err(Error::index(format!(
                    "FTS doc_set length mismatch: {} row ids vs {} num_tokens",
                    batch_rows,
                    num_tokens_col.len()
                )));
            }
            row_ids.extend_from_slice(row_id_col.values());
            let tokens_slice = num_tokens_col.values();
            num_tokens.extend_from_slice(tokens_slice);
            for &t in tokens_slice.iter() {
                total_tokens = total_tokens.saturating_add(t as u64);
            }
            for (rank, col_name) in coord_names.iter().enumerate() {
                let column = batch.column_by_name(col_name).ok_or_else(|| {
                    Error::index(format!("FTS doc_set missing coordinate column {col_name}"))
                })?;
                let values = column.as_primitive::<datatypes::UInt32Type>();
                if values.len() != batch_rows {
                    return Err(Error::index(format!(
                        "FTS doc_set coordinate column {col_name} length mismatch: expected {batch_rows}, got {}",
                        values.len()
                    )));
                }
                doc_indices[rank].extend_from_slice(values.values());
            }
        }

        Ok(Self {
            row_ids,
            num_tokens: NumTokens::Owned(num_tokens),
            doc_indices,
            inv: Vec::new(),
            total_tokens,
            scoring_quantized: false,
            norms: Arc::new(std::sync::OnceLock::new()),
            row_ids_ascending: Arc::new(std::sync::OnceLock::new()),
            identity_column: identity,
        })
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    pub(crate) async fn load_with_remapping(
        reader: Arc<dyn IndexReader>,
        is_legacy: bool,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Self> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let identity = docs_identity_column_of(reader.as_ref())?;
        let batch = Self::read_scoring_columns(reader.as_ref(), identity).await?;
        let (batch, frag_reuse_index) = match remapping {
            Some(remapping) => {
                let row_id_idx = batch.schema().index_of(identity)?;
                let (batch, remapper) =
                    remap_row_ids_preserving_layout_async(remapping.as_ref(), batch, row_id_idx)
                        .await?;
                (batch, Some(remapper))
            }
            None => (batch, None),
        };
        let row_id_col = batch[identity].as_primitive::<datatypes::UInt64Type>();
        let num_tokens_col = batch[NUM_TOKEN_COL].as_primitive::<datatypes::UInt32Type>();
        let mut doc_indices = Vec::new();
        for rank in 0.. {
            let column_name = doc_index_storage_column(rank);
            let Some(column) = batch.column_by_name(&column_name) else {
                break;
            };
            doc_indices.push(column.as_primitive::<datatypes::UInt32Type>());
        }
        let mut docs = Self::from_columns_with_doc_indices(
            row_id_col,
            num_tokens_col,
            &doc_indices,
            is_legacy,
            frag_reuse_index,
        )?;
        // Same as `load`: a rewrite derived from this set keeps the source's
        // `index_version`, so it has to keep the column that version names.
        docs.identity_column = identity;
        Ok(docs)
    }

    /// Build a `DocSet` carrying only the per-doc `num_tokens` array;
    /// `row_ids` and `inv` are left empty. Used by the deferred-row_id
    /// scoring path: wand checks `has_row_ids()` to skip `row_id` /
    /// `num_tokens_by_row_id` calls, and the per-partition caller
    /// resolves doc_id → row_id for the surviving top-K post-wand.
    pub fn from_num_tokens_only(num_tokens_col: &arrow_array::UInt32Array) -> Self {
        let total_tokens = num_tokens_col.values().iter().map(|&n| n as u64).sum();
        Self::from_cached_num_tokens(num_tokens_col, total_tokens)
    }

    /// Build a zero-copy num-tokens-only view from an Arrow column and its
    /// already-computed total. The caller must guarantee that `total_tokens`
    /// is the sum of `num_tokens_col`.
    pub(crate) fn from_cached_num_tokens(
        num_tokens_col: &arrow_array::UInt32Array,
        total_tokens: u64,
    ) -> Self {
        Self {
            row_ids: Vec::new(),
            num_tokens: NumTokens::Shared(num_tokens_col.values().clone()),
            doc_indices: Vec::new(),
            inv: Vec::new(),
            total_tokens,
            scoring_quantized: false,
            norms: Arc::new(std::sync::OnceLock::new()),
            row_ids_ascending: Arc::new(std::sync::OnceLock::new()),
            identity_column: ROW_ID,
        }
    }

    /// Build a `DocSet` from already-loaded `row_id` and `num_tokens`
    /// Arrow columns without re-reading either column.
    pub fn from_columns(
        row_id_col: &UInt64Array,
        num_tokens_col: &arrow_array::UInt32Array,
        is_legacy: bool,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        Self::from_columns_with_doc_indices(
            row_id_col,
            num_tokens_col,
            &[],
            is_legacy,
            frag_reuse_index,
        )
    }

    pub fn from_columns_with_doc_indices(
        row_id_col: &UInt64Array,
        num_tokens_col: &arrow_array::UInt32Array,
        doc_index_cols: &[&arrow_array::UInt32Array],
        is_legacy: bool,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        if doc_index_cols
            .iter()
            .any(|column| column.len() != row_id_col.len())
        {
            return Err(Error::index(
                "FTS document coordinate columns must have the same length as row ids".to_string(),
            ));
        }
        let doc_indices = doc_index_cols
            .iter()
            .map(|column| column.values().to_vec())
            .collect::<Vec<_>>();
        // for legacy format, the row id is doc id; sorting keeps binary search viable
        if is_legacy {
            let (row_ids, num_tokens): (Vec<_>, Vec<_>) = row_id_col
                .values()
                .iter()
                .filter_map(|id| {
                    if let Some(frag_reuse_index_ref) = frag_reuse_index.as_ref() {
                        frag_reuse_index_ref.remap_row_id(*id)
                    } else {
                        Some(*id)
                    }
                })
                .zip(num_tokens_col.values().iter())
                .sorted_unstable_by_key(|x| x.0)
                .unzip();

            let total_tokens = num_tokens.iter().map(|&x| x as u64).sum();
            return Ok(Self {
                row_ids,
                num_tokens: NumTokens::Owned(num_tokens),
                doc_indices,
                inv: Vec::new(),
                total_tokens,
                scoring_quantized: false,
                norms: Arc::new(std::sync::OnceLock::new()),
                row_ids_ascending: Arc::new(std::sync::OnceLock::new()),
                identity_column: ROW_ID,
            });
        }

        // If frag reuse happened, remap the row_ids through it. Crucially we
        // must NOT drop the rows the reuse index deleted, because the posting
        // lists reference doc_ids *positionally* (a doc_id is an index into
        // these arrays, fixed at build time). Dropping deleted rows would
        // renumber every later doc_id and desync the posting lists, so wand
        // would index `num_tokens`/`row_ids` out of bounds or score the wrong
        // doc. Instead we tombstone deleted rows in place: their slot survives
        // (so doc_ids stay aligned with the posting lists) carrying
        // `RowAddress::TOMBSTONE_ROW`, which wand skips, and they are left out
        // of `inv` so a row_id lookup never resolves to a deleted doc. The
        // heavyweight physical remap (`DocSet::remap`) is what actually
        // renumbers and compacts; this load-time path only has to stay
        // consistent until then.
        if let Some(frag_reuse_index_ref) = frag_reuse_index.as_ref() {
            let mut row_ids = Vec::with_capacity(row_id_col.len());
            let num_tokens = num_tokens_col.values().to_vec();
            let mut inv = Vec::with_capacity(row_id_col.len());
            for (doc_id, row_id) in row_id_col.values().iter().enumerate() {
                match frag_reuse_index_ref.remap_row_id(*row_id) {
                    Some(new_row_id) => {
                        row_ids.push(new_row_id);
                        inv.push((new_row_id, doc_id as u32));
                    }
                    None => {
                        // Deleted: keep the slot (doc_ids must not shift) but
                        // tombstone it and leave it out of `inv`.
                        row_ids.push(RowAddress::TOMBSTONE_ROW);
                    }
                }
            }
            inv.sort_unstable_by_key(|entry| entry.0);

            let total_tokens = num_tokens.iter().map(|&x| x as u64).sum();
            return Ok(Self {
                row_ids,
                num_tokens: NumTokens::Owned(num_tokens),
                doc_indices,
                inv,
                total_tokens,
                scoring_quantized: false,
                norms: Arc::new(std::sync::OnceLock::new()),
                row_ids_ascending: Arc::new(std::sync::OnceLock::new()),
                identity_column: ROW_ID,
            });
        }

        let row_ids = row_id_col.values().to_vec();
        let num_tokens = num_tokens_col.values().to_vec();
        let mut inv: Vec<(u64, u32)> = row_ids
            .iter()
            .enumerate()
            .map(|(doc_id, row_id)| (*row_id, doc_id as u32))
            .collect();
        if !row_ids.is_sorted() {
            inv.sort_unstable_by_key(|entry| entry.0);
        }
        let total_tokens = num_tokens.iter().map(|&x| x as u64).sum();
        Ok(Self {
            row_ids,
            num_tokens: NumTokens::Owned(num_tokens),
            doc_indices,
            inv,
            total_tokens,
            scoring_quantized: false,
            norms: Arc::new(std::sync::OnceLock::new()),
            row_ids_ascending: Arc::new(std::sync::OnceLock::new()),
            identity_column: ROW_ID,
        })
    }

    // remap the row ids to the new row ids
    // returns the removed doc ids
    /// The row id of every document, in doc id order.
    pub fn row_ids(&self) -> &[u64] {
        &self.row_ids
    }

    pub fn remap(&mut self, mapping: &RowAddrRemap) -> Vec<u32> {
        let mut removed = Vec::new();
        let len = self.len();
        let row_ids = std::mem::replace(&mut self.row_ids, Vec::with_capacity(len));
        let num_tokens =
            std::mem::replace(&mut self.num_tokens, NumTokens::with_capacity(len)).into_owned();
        let doc_indices = std::mem::take(&mut self.doc_indices);
        self.doc_indices = doc_indices
            .iter()
            .map(|_| Vec::with_capacity(len))
            .collect();
        self.invalidate_norms();
        self.invalidate_row_ids_ascending();
        self.total_tokens = 0;
        for (doc_id, (row_id, num_token)) in std::iter::zip(row_ids, num_tokens).enumerate() {
            match mapping.get(row_id) {
                Some(Some(new_row_id)) => {
                    self.row_ids.push(new_row_id);
                    self.num_tokens.push(num_token);
                    for (new_coordinates, old_coordinates) in
                        self.doc_indices.iter_mut().zip(&doc_indices)
                    {
                        new_coordinates.push(old_coordinates[doc_id]);
                    }
                    self.total_tokens += num_token as u64;
                }
                Some(None) => {
                    removed.push(doc_id as u32);
                }
                None => {
                    self.row_ids.push(row_id);
                    self.num_tokens.push(num_token);
                    for (new_coordinates, old_coordinates) in
                        self.doc_indices.iter_mut().zip(&doc_indices)
                    {
                        new_coordinates.push(old_coordinates[doc_id]);
                    }
                    self.total_tokens += num_token as u64;
                }
            }
        }
        removed
    }

    /// Remap row identities in place without allocating duplicate `DocSet`
    /// arrays or a whole-partition translation `HashMap`.
    ///
    /// Returns `(removed_doc_ids, row_ids_changed)` where `row_ids_changed` is
    /// true when any surviving document's identity changed or any document was
    /// removed.
    pub(crate) async fn remap_streaming_with_changed(
        &mut self,
        mapping: crate::scalar::RowAddrTranslatorRef<'_>,
    ) -> Result<(Vec<u32>, bool)> {
        const TRANSLATION_CHUNK_ROWS: usize = 65_536;

        let len = self.row_ids.len();
        let mut removed = Vec::new();
        let mut row_ids_changed = false;
        let mut write_idx = 0usize;
        let mut total_tokens = 0u64;

        // Grow `removed` in amortized O(1) steps while clamping capacity to
        // `<= len` (never geometrically overshooting the `len * 4` byte budget
        // and allocating 0 bytes when no documents are removed).
        let push_removed = |vec: &mut Vec<u32>, doc_id: u32| {
            if vec.len() == vec.capacity() {
                let remaining = len.saturating_sub(vec.len()).max(1);
                let grow = vec.capacity().max(1024).min(remaining);
                vec.reserve_exact(grow);
            }
            vec.push(doc_id);
        };

        self.invalidate_norms();
        self.invalidate_row_ids_ascending();
        self.inv.clear();
        self.inv.shrink_to_fit();

        let num_tokens = self.num_tokens.as_mut_vec();
        match mapping {
            crate::scalar::RowAddrTranslatorRef::Sync(remap) => {
                for read_idx in 0..len {
                    let row_id = self.row_ids[read_idx];
                    match remap.get(row_id) {
                        Some(None) => {
                            push_removed(&mut removed, read_idx as u32);
                            row_ids_changed = true;
                        }
                        Some(Some(new_row_id)) => {
                            if new_row_id != row_id {
                                row_ids_changed = true;
                            }
                            self.row_ids[write_idx] = new_row_id;
                            let nt = num_tokens[read_idx];
                            num_tokens[write_idx] = nt;
                            for coords in &mut self.doc_indices {
                                coords[write_idx] = coords[read_idx];
                            }
                            total_tokens += nt as u64;
                            write_idx += 1;
                        }
                        None => {
                            if write_idx != read_idx {
                                self.row_ids[write_idx] = row_id;
                                let nt = num_tokens[read_idx];
                                num_tokens[write_idx] = nt;
                                for coords in &mut self.doc_indices {
                                    coords[write_idx] = coords[read_idx];
                                }
                                total_tokens += nt as u64;
                            } else {
                                total_tokens += num_tokens[read_idx] as u64;
                            }
                            write_idx += 1;
                        }
                    }
                }
            }
            other => {
                for chunk_start in (0..len).step_by(TRANSLATION_CHUNK_ROWS) {
                    let chunk_end = (chunk_start + TRANSLATION_CHUNK_ROWS).min(len);
                    let translated = other
                        .remap_row_addrs(&self.row_ids[chunk_start..chunk_end])
                        .await?;
                    if translated.len() != chunk_end - chunk_start {
                        return Err(Error::internal(format!(
                            "row-ID remapper returned {} results for {} inputs",
                            translated.len(),
                            chunk_end - chunk_start
                        )));
                    }
                    for (offset, target) in translated.into_iter().enumerate() {
                        let read_idx = chunk_start + offset;
                        let old_row_id = self.row_ids[read_idx];
                        match target {
                            None => {
                                push_removed(&mut removed, read_idx as u32);
                                row_ids_changed = true;
                            }
                            Some(new_row_id) => {
                                if new_row_id != old_row_id {
                                    row_ids_changed = true;
                                }
                                if write_idx != read_idx || new_row_id != old_row_id {
                                    self.row_ids[write_idx] = new_row_id;
                                }
                                let nt = num_tokens[read_idx];
                                if write_idx != read_idx {
                                    num_tokens[write_idx] = nt;
                                    for coords in &mut self.doc_indices {
                                        coords[write_idx] = coords[read_idx];
                                    }
                                }
                                total_tokens += nt as u64;
                                write_idx += 1;
                            }
                        }
                    }
                }
            }
        }

        self.row_ids.truncate(write_idx);
        num_tokens.truncate(write_idx);
        for coords in &mut self.doc_indices {
            coords.truncate(write_idx);
        }
        self.total_tokens = total_tokens;
        Ok((removed, row_ids_changed))
    }

    /// Filter surviving documents in place without allocating an auxiliary
    /// deletion `HashMap` or reverse lookup (`inv`), returning sorted removed
    /// original `doc_id`s with capacity strictly bounded to `<= orig_len`.
    pub(crate) fn retain_in_place(&mut self, mut keep: impl FnMut(u64) -> bool) -> Vec<u32> {
        let len = self.row_ids.len();
        let mut removed = Vec::new();
        let mut write_idx = 0usize;
        let mut total_tokens = 0u64;

        let push_removed = |vec: &mut Vec<u32>, doc_id: u32| {
            if vec.len() == vec.capacity() {
                let remaining = len.saturating_sub(vec.len()).max(1);
                let grow = vec.capacity().max(1024).min(remaining);
                vec.reserve_exact(grow);
            }
            vec.push(doc_id);
        };

        self.invalidate_norms();
        self.invalidate_row_ids_ascending();
        self.inv.clear();
        self.inv.shrink_to_fit();

        let num_tokens = self.num_tokens.as_mut_vec();
        for read_idx in 0..len {
            let row_id = self.row_ids[read_idx];
            if !keep(row_id) {
                push_removed(&mut removed, read_idx as u32);
                continue;
            }
            let nt = num_tokens[read_idx];
            if write_idx != read_idx {
                self.row_ids[write_idx] = row_id;
                num_tokens[write_idx] = nt;
                for coords in &mut self.doc_indices {
                    coords[write_idx] = coords[read_idx];
                }
            }
            total_tokens += nt as u64;
            write_idx += 1;
        }

        self.row_ids.truncate(write_idx);
        num_tokens.truncate(write_idx);
        for coords in &mut self.doc_indices {
            coords.truncate(write_idx);
        }
        self.total_tokens = total_tokens;
        removed
    }

    /// Translate `row_ids` in place via a synchronous remapper while keeping
    /// `doc_id` positions aligned (tombstoning deleted entries as
    /// `RowAddress::TOMBSTONE_ROW` and leaving `inv` empty).
    pub(crate) fn remap_row_ids_in_place_tombstoning(&mut self, remapper: &dyn RowIdRemapper) {
        self.invalidate_row_ids_ascending();
        self.inv.clear();
        self.inv.shrink_to_fit();
        for row_id in &mut self.row_ids {
            *row_id = remapper
                .remap_row_id(*row_id)
                .unwrap_or(RowAddress::TOMBSTONE_ROW);
        }
    }

    /// Translate `row_ids` in place in bounded 65,536-row chunks via an
    /// asynchronous batch remapper while keeping `doc_id` positions aligned
    /// (tombstoning deleted entries as `RowAddress::TOMBSTONE_ROW` and leaving
    /// `inv` empty).
    pub(crate) async fn remap_row_ids_batch_in_place_tombstoning(
        &mut self,
        remapper: &dyn BatchRowIdRemapper,
    ) -> Result<()> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        self.invalidate_row_ids_ascending();
        self.inv.clear();
        self.inv.shrink_to_fit();
        const DOC_LOAD_WINDOW_ROWS: usize = 65_536;
        let len = self.row_ids.len();
        for chunk_start in (0..len).step_by(DOC_LOAD_WINDOW_ROWS) {
            let chunk_end = (chunk_start + DOC_LOAD_WINDOW_ROWS).min(len);
            let remapped = remapper
                .remap_row_ids(&self.row_ids[chunk_start..chunk_end])
                .await?;
            if remapped.len() != chunk_end - chunk_start {
                return Err(Error::internal(format!(
                    "batch row-ID remapper returned {} results for {} inputs",
                    remapped.len(),
                    chunk_end - chunk_start
                )));
            }
            for (slot, target) in self.row_ids[chunk_start..chunk_end]
                .iter_mut()
                .zip(remapped)
            {
                *slot = target.unwrap_or(RowAddress::TOMBSTONE_ROW);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn num_tokens(&self, doc_id: u32) -> u32 {
        self.num_tokens[doc_id as usize]
    }

    /// Enable quantized document-length scoring for 256-document-block partitions.
    pub fn set_quantized_scoring(&mut self, quantized: bool) {
        self.scoring_quantized = quantized;
    }

    /// The quantized document-length slab when this set scores quantized,
    /// baked on first use; `None` for exact-scoring sets.
    pub fn scoring_norms(&self) -> Option<&[u8]> {
        if !self.scoring_quantized {
            return None;
        }
        Some(
            self.norms
                .get_or_init(|| {
                    self.num_tokens
                        .iter()
                        .map(|&n| quantize_doc_length(n))
                        .collect()
                })
                .as_ref(),
        )
    }

    /// Document length as scoring sees it: the quantized bucket floor for
    /// 256-document-block partitions, the exact value otherwise.
    #[inline]
    pub fn scoring_num_tokens(&self, doc_id: u32) -> u32 {
        match self.scoring_norms() {
            Some(norms) => dequantize_doc_length(norms[doc_id as usize]),
            None => self.num_tokens[doc_id as usize],
        }
    }

    // this can be used only if it's a legacy format,
    // which store the sorted row ids so that we can use binary search
    #[inline]
    pub fn num_tokens_by_row_id(&self, row_id: u64) -> u32 {
        self.row_ids
            .binary_search(&row_id)
            .map(|idx| self.num_tokens[idx])
            .unwrap_or(0)
    }

    /// Total document length of `row_id`: the sum of `num_tokens` over every
    /// document the row owns, or `0` when the row is absent (e.g. an empty or
    /// null field that was never indexed).
    ///
    /// Lets cross-field BM25F read a candidate's per-column length with a
    /// targeted lookup instead of scanning the whole `DocSet`. The result is
    /// exact against a full `iter()` scan filtered to the row: every document
    /// the row owns contributes, whether the row is resolved through the sorted
    /// `inv` index or, on a legacy set, through the run of equal `row_ids`.
    ///
    /// A row owns several documents only on the `inv` path (see [`Self::doc_ids`]).
    /// A no-metadata legacy set cannot reach that state, because the writer of that
    /// era keyed its documents by row id in a map, so the elements of one row
    /// collapsed before they were written. The legacy branch below sums a run
    /// anyway, so the two paths answer alike whatever they are handed.
    #[inline]
    pub fn doc_length_by_row_id(&self, row_id: u64) -> u64 {
        if self.inv.is_empty() {
            // Legacy: row id == doc id, `row_ids` is sorted; duplicate row ids
            // (one per indexed list element) form a contiguous run.
            let lo = self.row_ids.partition_point(|&id| id < row_id);
            let hi = self.row_ids.partition_point(|&id| id <= row_id);
            (lo..hi).map(|doc_id| self.num_tokens[doc_id] as u64).sum()
        } else {
            // Compressed: `inv` is sorted by row id and holds one entry per
            // document owned by the row.
            let lo = self.inv.partition_point(|entry| entry.0 < row_id);
            let hi = self.inv.partition_point(|entry| entry.0 <= row_id);
            self.inv[lo..hi]
                .iter()
                .map(|entry| self.num_tokens[entry.1 as usize] as u64)
                .sum()
        }
    }

    // append a document to the doc set
    // returns the doc_id (the number of documents before appending)
    pub fn append(&mut self, row_id: u64, num_tokens: u32) -> u32 {
        self.row_ids.push(row_id);
        self.num_tokens.push(num_tokens);
        self.total_tokens += num_tokens as u64;
        self.invalidate_norms();
        self.invalidate_row_ids_ascending();
        self.row_ids.len() as u32 - 1
    }

    pub fn append_with_doc_index(
        &mut self,
        row_id: u64,
        num_tokens: u32,
        doc_index: &[u32],
    ) -> Result<u32> {
        if self.row_ids.is_empty() && self.doc_indices.is_empty() {
            self.doc_indices = (0..doc_index.len()).map(|_| Vec::new()).collect();
        }
        if self.doc_indices.len() != doc_index.len() {
            return Err(Error::index(format!(
                "all documents in an FTS partition must have the same coordinate rank: expected {}, got {}",
                self.doc_indices.len(),
                doc_index.len()
            )));
        }
        self.row_ids.push(row_id);
        self.num_tokens.push(num_tokens);
        for (coordinates, value) in self.doc_indices.iter_mut().zip(doc_index) {
            coordinates.push(*value);
        }
        self.total_tokens += num_tokens as u64;
        self.invalidate_norms();
        self.invalidate_row_ids_ascending();
        Ok(self.row_ids.len() as u32 - 1)
    }

    // Drop the baked norm slab after a mutation; it re-bakes on the next
    // scoring use.
    fn invalidate_norms(&mut self) {
        if self.norms.get().is_some() {
            self.norms = Arc::new(std::sync::OnceLock::new());
        }
    }

    // Drop the memoized ascending-row_ids answer after a mutation; it
    // recomputes on the next query use.
    fn invalidate_row_ids_ascending(&mut self) {
        if self.row_ids_ascending.get().is_some() {
            self.row_ids_ascending = Arc::new(std::sync::OnceLock::new());
        }
    }

    pub(crate) fn memory_size(&self) -> usize {
        self.row_ids.capacity() * std::mem::size_of::<u64>()
            + self.num_tokens.memory_size()
            + self
                .doc_indices
                .iter()
                .map(|coordinates| coordinates.capacity() * std::mem::size_of::<u32>())
                .sum::<usize>()
            + self.inv.capacity() * std::mem::size_of::<(u64, u32)>()
    }

    #[inline]
    pub(in super::super) fn append_growth_bound(&self, added_docs: usize) -> usize {
        if added_docs == 0 {
            return 0;
        }
        let row_ids_growth = super::super::builder::memory_pool::vec_growth_bound_bytes::<u64>(
            self.row_ids.len(),
            self.row_ids.capacity(),
            added_docs,
        );
        let num_tokens_growth = match &self.num_tokens {
            NumTokens::Owned(values) => {
                super::super::builder::memory_pool::vec_growth_bound_bytes::<u32>(
                    values.len(),
                    values.capacity(),
                    added_docs,
                )
            }
            NumTokens::Shared(values) => {
                let needed = values.len().saturating_add(added_docs);
                needed
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX)
                    .saturating_mul(std::mem::size_of::<u32>())
            }
        };
        let doc_indices_growth: usize = self
            .doc_indices
            .iter()
            .map(|coordinates| {
                super::super::builder::memory_pool::vec_growth_bound_bytes::<u32>(
                    coordinates.len(),
                    coordinates.capacity(),
                    added_docs,
                )
            })
            .fold(0usize, usize::saturating_add);
        row_ids_growth
            .saturating_add(num_tokens_growth)
            .saturating_add(doc_indices_growth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::ROW_ADDR;

    #[test]
    fn test_from_num_tokens_only_to_batch_returns_error() {
        let docs = DocSet::from_num_tokens_only(&UInt32Array::from(vec![3u32, 5]));
        let err = docs
            .to_batch(ROW_ADDR)
            .expect_err("DocSet without row identities must return an error from to_batch");
        assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");

        let empty = DocSet::from_num_tokens_only(&UInt32Array::from(Vec::<u32>::new()));
        let batch = empty
            .to_batch(ROW_ADDR)
            .expect("empty DocSet should convert");
        assert_eq!(batch.num_rows(), 0);
    }
}

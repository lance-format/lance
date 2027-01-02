// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! In-memory HNSW index for vector similarity search.
//!
//! This is the MemWAL adapter around the local HNSW graph. Vectors are
//! retained by reference from the writer's Arrow batches, inserts are
//! published under a multi-reader / single-writer contract, and flush
//! snapshots are emitted in Lance's on-disk HNSW + FLAT storage format.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float16Type, Float32Type};
use arrow_array::{Array, FixedSizeListArray, Float16Array, Float32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, ROW_ID, Result};
use lance_encoding::constants::{STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY};
use lance_file::versions as file_versions;
use lance_file::writer::FileWriterOptions;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
use lance_index::vector::flat::storage::FLAT_COLUMN;
use lance_index::vector::hnsw::builder::HNSW_METADATA_KEY;
use lance_index::vector::hnsw::{HNSW, builder::HnswBuildParams};
use lance_index::vector::ivf::storage::{IVF_METADATA_KEY, IvfModel};
use lance_index::vector::sq::ScalarQuantizer;
use lance_index::vector::sq::storage::{SQ_METADATA_KEY, ScalarQuantizationMetadata};
use lance_index::vector::storage::STORAGE_METADATA_KEY;
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_index::vector::{DISTANCE_TYPE_KEY, SQ_CODE_COLUMN};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY,
    IndexMetadata as IndexMetaSchema, IndexType, pb,
};
use lance_io::storage::Path;
use lance_linalg::distance::DistanceType;
use prost::Message;

use super::super::hnsw::{
    ArrowFixedSizeListVectorStore, BuildParams, HnswElement, HnswGraph, SearchParams,
    count_fsl_eligible_rows, is_f32_slice_eligible, validate_fsl_batch,
};
use super::super::memtable::batch_store::StoredBatch;
use super::super::scanner::coerce_f16_query;
use super::plugin::{
    FlushContext, FlushOutcome, GenerationWrite, MemIndex, MemIndexBuildContext, MemIndexPlugin,
    MemIndexSpec, ResolveContext, ResolvedIndex,
};
use super::query::{MemMatches, MemQuery, RankedMatch, SearchContext, VectorMemQuery};
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::details::{vector_index_details_default, vector_params_from_details};

pub use super::RowPosition;

/// Write-optimized default HNSW build parameters for MemTable indexes.
///
/// MemTable HNSW graphs are rebuilt on every flush, so build speed matters more
/// than for a static base-table index. A dbpedia-1M (1536-d) sweep showed
/// `num_edges = 16, ef_construction = 100` is the best fast-write/good-recall
/// point: ~27% faster to flush than the generic `HnswBuildParams::default()`
/// (`num_edges = 20, ef_construction = 150`) with an equal-or-better recall
/// ceiling (~0.95 at ef=256, the SQ8-quantization limit). Lower `num_edges`
/// (e.g. 12) flushes faster still but drops the recall ceiling below 0.95.
pub fn mem_wal_hnsw_default() -> HnswBuildParams {
    HnswBuildParams::default()
        .num_edges(16)
        .ef_construction(100)
}

/// Search breadth a memtable graph uses when the query sets no `ef` (raised to
/// `k` when `k` is larger).
pub const DEFAULT_SEARCH_EF: usize = 64;

/// In-memory HNSW index queryable while building.
pub struct HnswMemIndex {
    field_id: i32,
    column: String,
    distance_type: DistanceType,
    /// Capacity (max vectors) for both the HNSW graph and vector store.
    capacity: usize,
    /// Maximum number of Arrow batches retained by reference.
    max_batches: usize,
    build_params: HnswBuildParams,
    state: OnceLock<HnswState>,
}

struct HnswState {
    storage: HnswStorage,
    graph: HnswGraph,
}

enum HnswStorage {
    Float16(Arc<ArrowFixedSizeListVectorStore<Float16Type>>),
    Float32(Arc<ArrowFixedSizeListVectorStore>),
}

impl HnswStorage {
    fn shape(&self) -> (DataType, usize) {
        match self {
            Self::Float16(store) => (DataType::Float16, store.dim()),
            Self::Float32(store) => (DataType::Float32, store.dim()),
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Float16(store) => store.resident_bytes(),
            Self::Float32(store) => store.resident_bytes(),
        }
    }

    fn to_record_batch(&self, total_rows: Option<u64>) -> Result<RecordBatch> {
        match self {
            Self::Float16(store) => store.to_record_batch(total_rows),
            Self::Float32(store) => store.to_record_batch(total_rows),
        }
    }

    #[cfg(test)]
    fn committed_len(&self) -> usize {
        match self {
            Self::Float16(store) => store.committed_len(),
            Self::Float32(store) => store.committed_len(),
        }
    }
}

impl std::fmt::Debug for HnswMemIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HnswMemIndex")
            .field("field_id", &self.field_id)
            .field("column", &self.column_name())
            .field("distance_type", &self.distance_type)
            .field("dim", &self.dim())
            .field("capacity", &self.capacity)
            .field("len", &self.len())
            .finish()
    }
}

impl HnswMemIndex {
    pub fn with_capacity(
        field_id: i32,
        column: String,
        distance_type: DistanceType,
        build_params: HnswBuildParams,
        capacity: usize,
        max_batches: usize,
    ) -> Self {
        Self {
            field_id,
            column,
            distance_type,
            capacity,
            max_batches,
            build_params,
            state: OnceLock::new(),
        }
    }

    pub fn field_id(&self) -> i32 {
        self.field_id
    }

    pub fn column_name(&self) -> &str {
        &self.column
    }

    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    pub fn build_params(&self) -> &HnswBuildParams {
        &self.build_params
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Vector dimension. Returns 0 before the first insert.
    pub fn dim(&self) -> usize {
        self.state.get().map_or(0, |state| state.storage.shape().1)
    }

    pub fn len(&self) -> usize {
        self.state.get().map(|s| s.graph.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Upper bound on heap bytes held. The first insert allocates the graph's
    /// fixed part, sized by `capacity`, so that part is reported before the
    /// insert too; each node's neighbor lists are charged as it is inserted.
    pub(crate) fn resident_bytes(&self) -> usize {
        match self.state.get() {
            Some(s) => s.graph.resident_bytes() + s.storage.resident_bytes(),
            None => {
                HnswGraph::reserved_bytes(self.capacity, &BuildParams::from(&self.build_params))
                    + ArrowFixedSizeListVectorStore::<Float32Type>::reserved_bytes(
                        self.capacity,
                        self.max_batches,
                    )
                    .max(
                        ArrowFixedSizeListVectorStore::<Float16Type>::reserved_bytes(
                            self.capacity,
                            self.max_batches,
                        ),
                    )
            }
        }
    }

    fn batch_vectors<'a>(&self, batch: &'a RecordBatch) -> Result<&'a FixedSizeListArray> {
        let column = batch.column_by_name(self.column_name()).ok_or_else(|| {
            Error::invalid_input(format!(
                "HNSW index column '{}' is not in the inserted batch schema",
                self.column_name()
            ))
        })?;
        column.as_fixed_size_list_opt().ok_or_else(|| {
            Error::invalid_input(format!(
                "Column '{}' is not a FixedSizeList, got {:?}",
                self.column_name(),
                column.data_type()
            ))
        })
    }

    fn validate_shape(
        &self,
        (element, dim): &(DataType, usize),
        expected: Option<&(DataType, usize)>,
    ) -> Result<()> {
        if !matches!(element, DataType::Float16 | DataType::Float32) {
            return Err(Error::invalid_input(format!(
                "Column '{}' must be FixedSizeList<Float16> or FixedSizeList<Float32>, got values type {element:?}",
                self.column_name()
            )));
        }
        if *dim == 0 {
            return Err(Error::invalid_input("dim must be greater than 0"));
        }
        if let Some((expected_element, expected_dim)) = expected {
            if expected_element != element {
                return Err(Error::invalid_input(format!(
                    "HNSW index column '{}' element type changed: expected {expected_element}, got {element}",
                    self.column_name()
                )));
            }
            if expected_dim != dim {
                return Err(Error::invalid_input(format!(
                    "HNSW index column '{}' dimension changed: expected {expected_dim}, got {dim}",
                    self.column_name()
                )));
            }
        }
        Ok(())
    }

    fn last_row_position(&self) -> Option<RowPosition> {
        match &self.state.get()?.storage {
            HnswStorage::Float16(store) => store.last_row_id(),
            HnswStorage::Float32(store) => store.last_row_id(),
        }
    }

    /// A search limited to `max_row_position` reads a prefix of the inserted
    /// vectors, so a batch out of row order would hide rows from it.
    fn validate_row_order(&self, last: Option<RowPosition>, row_offset: RowPosition) -> Result<()> {
        if let Some(last) = last
            && row_offset <= last
        {
            return Err(Error::invalid_input(format!(
                "HNSW index column '{}' must be inserted in row order: batch starts at row {row_offset}, not after row {last}",
                self.column_name()
            )));
        }
        Ok(())
    }

    fn ensure_state(&self, shape: &(DataType, usize)) -> Result<&HnswState> {
        if self.state.get().is_none() {
            let (element, dim) = shape;
            let storage = match element {
                DataType::Float16 => HnswStorage::Float16(Arc::new(
                    ArrowFixedSizeListVectorStore::<Float16Type>::try_new_typed(
                        self.capacity,
                        self.max_batches,
                        *dim,
                        self.distance_type,
                    )?,
                )),
                DataType::Float32 => {
                    HnswStorage::Float32(Arc::new(ArrowFixedSizeListVectorStore::try_new(
                        self.capacity,
                        self.max_batches,
                        *dim,
                        self.distance_type,
                    )?))
                }
                _ => unreachable!("validated HNSW vector element type"),
            };
            let state = HnswState {
                storage,
                graph: HnswGraph::try_new(self.capacity, BuildParams::from(&self.build_params))?,
            };
            // The shard writer is single-writer. If a standalone caller raced
            // the initializer, check the winning store's shape below.
            let _ = self.state.set(state);
        }

        let state = self
            .state
            .get()
            .ok_or_else(|| Error::internal("HNSW state was not installed after initialization"))?;
        self.validate_shape(shape, Some(&state.storage.shape()))?;
        Ok(state)
    }

    /// Insert vectors from a single batch.
    ///
    /// Batches must arrive in row order: a `row_offset` at or before the last
    /// indexed row is an error.
    ///
    /// The vector column is appended by reference; the Arrow values buffer is
    /// not copied for null-free or outer-null-only batches (surviving rows keep
    /// their original offsets in the retained buffer). Cosine batches with null
    /// components inside outer-valid rows materialize a zero-filled copy that
    /// is charged to `resident_bytes`. Inside a MemTable, referenced buffers
    /// are already owned and charged by the `BatchStore`; standalone callers
    /// without a `BatchStore` keep the input's backing values buffer pinned
    /// until the index is dropped (all-null batches retain nothing). The graph
    /// then indexes the dense id range assigned to this batch.
    pub fn insert(&self, batch: &RecordBatch, row_offset: u64) -> Result<()> {
        let vectors = self.batch_vectors(batch)?;
        if vectors.is_empty() {
            return Ok(());
        }
        let shape = (vectors.value_type(), vectors.value_length() as usize);
        self.validate_shape(&shape, None)?;
        self.validate_row_order(self.last_row_position(), row_offset)?;
        let state = self.ensure_state(&shape)?;
        match &state.storage {
            HnswStorage::Float16(store) => {
                Self::append_and_index(store, &state.graph, vectors, row_offset)
            }
            HnswStorage::Float32(store) => {
                Self::append_and_index(store, &state.graph, vectors, row_offset)
            }
        }
    }

    fn append_and_index<T: HnswElement>(
        store: &Arc<ArrowFixedSizeListVectorStore<T>>,
        graph: &HnswGraph,
        vectors: &FixedSizeListArray,
        row_offset: u64,
    ) -> Result<()> {
        let ids = store.append_batch(Arc::new(vectors.clone()), row_offset)?;
        if ids.is_empty() {
            return Ok(());
        }
        graph.insert_batch(ids, &store.snapshot())
    }

    /// Insert vectors from multiple batches, in the row order
    /// [`Self::insert`] requires.
    pub fn insert_batches(&self, batches: &[StoredBatch]) -> Result<()> {
        // Validate the entire group's shape and order before publishing any batch.
        let mut validated = Vec::with_capacity(batches.len());
        let mut expected_shape = self.state.get().map(|state| state.storage.shape());
        let mut last_position = self.last_row_position();
        for stored in batches {
            let vectors = self.batch_vectors(&stored.data)?;
            if vectors.is_empty() {
                continue;
            }
            let shape = (vectors.value_type(), vectors.value_length() as usize);
            self.validate_shape(&shape, expected_shape.as_ref())?;
            expected_shape.get_or_insert(shape);
            self.validate_row_order(last_position, stored.row_offset)?;
            last_position = Some(stored.row_offset.saturating_add(vectors.len() as u64 - 1));
            validated.push((vectors, stored.row_offset));
        }
        if validated.is_empty() {
            return Ok(());
        }

        let shape = expected_shape.expect("non-empty group has a validated vector shape");
        let state = self.ensure_state(&shape)?;
        match &state.storage {
            HnswStorage::Float16(store) => Self::append_group(store, &state.graph, &validated),
            HnswStorage::Float32(store) => Self::append_group(store, &state.graph, &validated),
        }
    }

    fn append_group<T: HnswElement>(
        store: &Arc<ArrowFixedSizeListVectorStore<T>>,
        graph: &HnswGraph,
        validated: &[(&FixedSizeListArray, u64)],
    ) -> Result<()> {
        let dim = store.dim();
        let mut total_raw_non_null_rows = 0usize;
        let mut raw_non_empty_batches = 0usize;
        let mut raw_overflow = false;
        for &(fsl_ref, _) in validated {
            let non_null = validate_fsl_batch::<T>(fsl_ref, dim)?;
            if non_null > 0 {
                match total_raw_non_null_rows.checked_add(non_null) {
                    Some(sum) => total_raw_non_null_rows = sum,
                    None => raw_overflow = true,
                }
                raw_non_empty_batches += 1;
            }
        }

        if raw_overflow || !store.fits_upper_bound(total_raw_non_null_rows, raw_non_empty_batches) {
            let mut total_eligible_rows = 0usize;
            let mut total_eligible_batches = 0usize;
            for &(fsl_ref, _) in validated {
                let eligible = count_fsl_eligible_rows::<T>(fsl_ref, dim, store.distance_type())?;
                if eligible > 0 {
                    total_eligible_rows =
                        total_eligible_rows.checked_add(eligible).ok_or_else(|| {
                            Error::internal("HNSW batch eligible vector count overflow".to_string())
                        })?;
                    total_eligible_batches += 1;
                }
            }
            store.check_capacity(total_eligible_rows, total_eligible_batches)?;
        }

        let mut combined_range: Option<std::ops::Range<u32>> = None;
        for &(fsl_ref, row_offset) in validated {
            let vectors = Arc::new(fsl_ref.clone());
            let id_range = store.append_batch(vectors, row_offset)?;
            if id_range.is_empty() {
                continue;
            }

            match &mut combined_range {
                Some(range) if range.end == id_range.start => {
                    range.end = id_range.end;
                }
                Some(range) => {
                    return Err(Error::internal(format!(
                        "non-contiguous HNSW vector id range while inserting batches: existing={:?}, next={:?}",
                        range, id_range
                    )));
                }
                None => {
                    combined_range = Some(id_range);
                }
            }
        }

        if let Some(id_range) = combined_range {
            graph.insert_batch(id_range, &store.snapshot())?;
        }
        Ok(())
    }

    /// Search for nearest neighbors of `query` with MVCC visibility.
    ///
    /// Distances are exact because the in-memory graph is backed by FLAT
    /// vectors. Rows with positions greater than `max_row_position` never take
    /// a place in the search beam, so they cannot hide a visible neighbor.
    pub fn search(
        &self,
        query: &FixedSizeListArray,
        k: usize,
        ef: Option<usize>,
        max_row_position: RowPosition,
    ) -> Result<Vec<(f32, RowPosition)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if query.len() != 1 {
            return Err(Error::invalid_input(format!(
                "Query must have exactly 1 vector, got {}",
                query.len()
            )));
        }
        if query.null_count() > 0 {
            return Err(Error::invalid_input("HNSW query vector must not be null"));
        }
        let query_values = query.value(0);
        if query_values.null_count() > 0 {
            return Err(Error::invalid_input(
                "HNSW query vector values must not be null",
            ));
        }
        if !matches!(
            query_values.data_type(),
            DataType::Float16 | DataType::Float32
        ) {
            return Err(Error::invalid_input(format!(
                "HNSW query must contain Float16 or Float32 values, got {:?}",
                query_values.data_type()
            )));
        }
        let Some(state) = self.state.get() else {
            return Ok(Vec::new());
        };
        let dim = state.storage.shape().1;
        if query.value_length() as usize != dim {
            return Err(Error::invalid_input(format!(
                "HNSW query dimension mismatch: expected {dim}, got {}",
                query.value_length()
            )));
        }

        let ef_actual = ef.unwrap_or(k.max(DEFAULT_SEARCH_EF)).max(k);
        let params = SearchParams::new(ef_actual, ef_actual);
        let results = match &state.storage {
            HnswStorage::Float16(store) => {
                let query = coerce_f16_query(query_values)?;
                let values = query.as_primitive::<Float16Type>().values();
                if !Float16Type::row_eligible(values, self.distance_type) {
                    return Ok(Vec::new());
                }
                state
                    .graph
                    .search_up_to_row(values, params, &store.snapshot(), max_row_position)?
            }
            HnswStorage::Float32(store) => {
                let values = query_values
                    .as_primitive_opt::<Float32Type>()
                    .ok_or_else(|| {
                        Error::invalid_input(
                            "HNSW query for a Float32 column must contain Float32 values",
                        )
                    })?
                    .values();
                if !is_f32_slice_eligible(values, self.distance_type) {
                    return Ok(Vec::new());
                }
                state
                    .graph
                    .search_up_to_row(values, params, &store.snapshot(), max_row_position)?
            }
        };
        let mut out: Vec<_> = results
            .into_iter()
            .filter_map(|result| {
                if result.row_id <= max_row_position && result.distance.is_finite() {
                    Some((result.distance, result.row_id))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        out.truncate(k);
        Ok(out)
    }

    /// Snapshot the in-memory HNSW into the Lance on-disk representation:
    /// returns the graph + the FLAT vector storage record batch.
    pub fn to_lance_hnsw(&self, total_rows: Option<u64>) -> Result<Option<(HNSW, RecordBatch)>> {
        let Some(state) = self.state.get() else {
            return Ok(None);
        };
        if state.graph.is_empty() {
            return Ok(None);
        }
        // Bound the graph by storage, and only in that direction. A graph past
        // storage names rows the batch has no vector for, which is the defect
        // this fixes. Storage past the graph is left whole on purpose: those
        // rows are unreachable by traversal either way, but `HNSW::search`
        // brute-forces the storage domain under a narrow prefilter
        // (`flat_search`), so dropping them would lose results this export
        // previously returned. Closing that gap means finishing index
        // application before export, not trimming storage to match.
        let storage_batch = state.storage.to_record_batch(total_rows)?;
        let hnsw_batch = state
            .graph
            .to_lance_hnsw_batch(Some(storage_batch.num_rows()))?;
        let hnsw = HNSW::load(hnsw_batch)?;
        Ok(Some((hnsw, storage_batch)))
    }
}

impl From<&HnswBuildParams> for BuildParams {
    fn from(params: &HnswBuildParams) -> Self {
        Self {
            max_level: params.max_level,
            m: params.m,
            ef_construction: params.ef_construction,
            prefetch_distance: params.prefetch_distance,
            ..Self::default()
        }
    }
}

#[lance_derive::async_trait]
impl MemIndex for HnswMemIndex {
    fn columns(&self) -> &[String] {
        std::slice::from_ref(&self.column)
    }

    /// Declines a search in another metric than the graph was built with.
    fn can_answer(&self, query: &dyn MemQuery) -> bool {
        self.vector_query(query).is_some()
    }

    fn insert(&self, batch: &RecordBatch, row_offset: RowPosition) -> Result<()> {
        Self::insert(self, batch, row_offset)
    }

    // One graph insertion over every batch handed over, not one per batch.
    fn insert_batches(&self, batches: &[StoredBatch]) -> Result<()> {
        Self::insert_batches(self, batches)
    }

    fn resident_bytes(&self) -> usize {
        Self::resident_bytes(self)
    }

    fn search(&self, query: &dyn MemQuery, ctx: &SearchContext) -> Result<Option<MemMatches>> {
        let Some(query) = self.vector_query(query) else {
            return Ok(None);
        };
        let neighbours = Self::search(self, &query.vector, query.k, query.ef, ctx.max_visible)?;
        Ok(Some(MemMatches::ranked(
            neighbours
                .into_iter()
                .map(|(distance, position)| RankedMatch::new(position, distance))
                .collect(),
        )))
    }

    /// Writes the graph and its storage itself.
    async fn flush(&self, ctx: &FlushContext<'_>) -> Result<FlushOutcome> {
        let generation = ctx.generation()?;
        // Forward-written data: graph row ids line up 1:1 with the data file.
        let Some((hnsw, storage)) = self.to_lance_hnsw(None)? else {
            // No vector was inserted, or every one was null.
            return Ok(FlushOutcome::Skip);
        };
        let dim = self.dim();
        let (uuid, dir) = generation.new_index_dir();
        // The reader routes every query through IVF; with one partition the
        // centroid's value is irrelevant.
        let centroid = match storage[FLAT_COLUMN].as_fixed_size_list().value_type() {
            DataType::Float16 => FixedSizeListArray::try_new_from_values(
                Float16Array::from(vec![Float16Type::default_value(); dim]),
                dim as i32,
            )?,
            DataType::Float32 => FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![0.0f32; dim]),
                dim as i32,
            )?,
            _ => unreachable!("HNSW storage contains a validated vector element type"),
        };
        write_sq_storage(
            generation,
            &dir,
            &storage,
            dim,
            self.distance_type,
            &centroid,
        )
        .await?;
        write_graph(generation, &dir, &hnsw, self.distance_type, centroid).await?;
        Ok(FlushOutcome::Wrote(Box::new(generation.index_metadata(
            uuid,
            vec![self.field_id],
            vector_index_details_default(),
            1,
        ))))
    }
}

impl HnswMemIndex {
    /// `query` as a vector search this graph answers.
    fn vector_query<'a>(&self, query: &'a dyn MemQuery) -> Option<&'a VectorMemQuery> {
        query
            .as_any()
            .downcast_ref::<VectorMemQuery>()
            .filter(|query| {
                query
                    .distance_type
                    .is_none_or(|wanted| wanted == self.distance_type)
            })
    }
}

/// One IVF model holding every row in a single partition.
fn single_partition_ivf(centroid: FixedSizeListArray, rows: usize) -> Result<pb::Ivf> {
    let mut ivf = IvfModel::new(centroid, None);
    ivf.add_partition(rows as u32);
    pb::Ivf::try_from(&ivf)
}

/// Quantize every vector to SQ8 in one pass and write the storage file.
async fn write_sq_storage(
    generation: &GenerationWrite<'_>,
    dir: &Path,
    storage: &RecordBatch,
    dim: usize,
    distance_type: DistanceType,
    centroid: &FixedSizeListArray,
) -> Result<()> {
    let column = |name: &str| {
        storage
            .column_by_name(name)
            .cloned()
            .ok_or_else(|| Error::internal(format!("{name} missing from HNSW storage batch")))
    };
    let row_ids = column(ROW_ID)?;
    let vectors = column(FLAT_COLUMN)?;
    // Cosine search ranks L2 against a normalized query, so stored vectors must
    // be normalized. The graph is unaffected: raw cosine and normalized L2 order
    // neighbors identically.
    let vectors: Arc<dyn Array> = if distance_type == DistanceType::Cosine {
        Arc::new(lance_linalg::kernels::normalize_fsl(
            vectors.as_fixed_size_list(),
        )?)
    } else {
        vectors
    };
    let vectors = vectors.as_fixed_size_list();
    let mut sq = ScalarQuantizer::new(8, dim);
    let (bounds, codes): (Range<f64>, _) = match vectors.value_type() {
        DataType::Float16 => (
            sq.update_bounds::<Float16Type>(vectors)?,
            sq.transform::<Float16Type>(vectors)?,
        ),
        DataType::Float32 => (
            sq.update_bounds::<Float32Type>(vectors)?,
            sq.transform::<Float32Type>(vectors)?,
        ),
        _ => unreachable!("HNSW storage contains a validated vector element type"),
    };

    let schema = ArrowSchema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new(
            SQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                dim as i32,
            ),
            true,
        ),
    ]);
    let batch = RecordBatch::try_new(Arc::new(schema.clone()), vec![row_ids, codes])?;

    let mut writer = file_versions::create_writer(
        generation.storage_version,
        generation
            .storage
            .create(&dir.clone().join(INDEX_AUXILIARY_FILE_NAME))
            .await?,
        (&schema).try_into()?,
        FileWriterOptions::default(),
    )?;
    writer.write_batch(&batch).await?;
    writer.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());
    let ivf = single_partition_ivf(centroid.clone(), batch.num_rows())?;
    let ivf_position = writer.add_global_buffer(ivf.encode_to_vec().into()).await?;
    writer.add_schema_metadata(IVF_METADATA_KEY, ivf_position.to_string());

    // The reader reads the SQ metadata whole-file and per partition; with one
    // partition both hold the same value.
    let sq_metadata = serde_json::to_string(&ScalarQuantizationMetadata {
        dim,
        num_bits: 8,
        bounds,
    })?;
    writer.add_schema_metadata(
        STORAGE_METADATA_KEY,
        serde_json::to_string(&[&sq_metadata])?,
    );
    writer.add_schema_metadata(SQ_METADATA_KEY, sq_metadata);
    writer.finish().await?;
    Ok(())
}

/// Write the graph file.
async fn write_graph(
    generation: &GenerationWrite<'_>,
    dir: &Path,
    hnsw: &HNSW,
    distance_type: DistanceType,
    centroid: FixedSizeListArray,
) -> Result<()> {
    let batch = hnsw.to_batch()?;
    let hnsw_metadata = batch
        .schema_ref()
        .metadata()
        .get(HNSW_METADATA_KEY)
        .cloned()
        .ok_or_else(|| Error::internal("HNSW graph batch has no HNSW metadata"))?;
    // Fullzip: the miniblock list codec decodes the graph's dense-then-empty
    // neighbour lists wrongly, and at 2.1 overflows its chunk cap.
    let fullzip = HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        STRUCTURAL_ENCODING_FULLZIP.to_string(),
    )]);
    let schema = ArrowSchema::new(
        HNSW::schema()
            .fields()
            .iter()
            .map(|field| match field.data_type() {
                DataType::List(_) => {
                    Arc::new(field.as_ref().clone().with_metadata(fullzip.clone()))
                }
                _ => field.clone(),
            })
            .collect::<Vec<_>>(),
    );
    let mut writer = file_versions::create_writer(
        generation.storage_version,
        generation
            .storage
            .create(&dir.clone().join(INDEX_FILE_NAME))
            .await?,
        (&schema).try_into()?,
        FileWriterOptions::default(),
    )?;
    writer.write_batch(&batch).await?;

    // The loader's name for HNSW over SQ8; the IVF layer is a one-partition
    // placeholder.
    writer.add_schema_metadata(
        INDEX_METADATA_SCHEMA_KEY,
        serde_json::to_string(&IndexMetaSchema {
            index_type: "IVF_HNSW_SQ".to_string(),
            distance_type: distance_type.to_string(),
        })?,
    );
    let ivf = single_partition_ivf(centroid, batch.num_rows())?;
    let ivf_position = writer.add_global_buffer(ivf.encode_to_vec().into()).await?;
    writer.add_schema_metadata(IVF_METADATA_KEY, ivf_position.to_string());
    writer.add_schema_metadata(
        HNSW::metadata_key(),
        serde_json::to_string(&[hnsw_metadata])?,
    );
    writer.finish().await?;
    Ok(())
}

/// What an in-memory HNSW index needs before it takes a row.
#[derive(Debug, Clone, PartialEq)]
pub struct HnswParams {
    /// The metric the base index was built with.
    pub distance_type: DistanceType,
    /// Graph parameters, defaulted unless the writer overrode them.
    pub build_params: HnswBuildParams,
}

/// Declares the built-in HNSW memtable index.
#[derive(Debug, Default)]
pub struct HnswMemIndexPlugin;

#[lance_derive::async_trait]
impl MemIndexPlugin for HnswMemIndexPlugin {
    fn name(&self) -> &str {
        "Hnsw"
    }

    fn details_message(&self) -> &str {
        "VectorIndexDetails"
    }

    fn flush_index_type(&self) -> IndexType {
        IndexType::IvfHnswSq
    }

    fn training_criteria(&self) -> TrainingCriteria {
        // Unused: this index writes its own file at flush.
        TrainingCriteria::new(TrainingOrdering::None)
    }

    async fn resolve(&self, ctx: &ResolveContext<'_>) -> Result<ResolvedIndex> {
        let [column] = ctx.columns else {
            return Err(Error::invalid_input(format!(
                "index '{}' covers {} columns, but this kind covers exactly one",
                ctx.name,
                ctx.columns.len()
            )));
        };

        // Inherit the base metric so distances compare across tiers; a flushed
        // graph stores it, so a failed open is an error, never a default.
        let recorded = ctx
            .index_meta
            .index_details
            .as_deref()
            .and_then(vector_params_from_details)
            .map(|params| params.metric_type);
        let distance_type = match recorded {
            Some(distance_type) => distance_type,
            None => ctx
                .dataset
                .open_vector_index(column, &ctx.index_meta.uuid, &NoOpMetricsCollector)
                .await
                .map_err(|e| {
                    Error::invalid_input(format!(
                        "failed to open base vector index '{}' to inherit its distance type: {e}",
                        ctx.name
                    ))
                })?
                .metric_type(),
        };

        Ok(ResolvedIndex::with_params(
            ctx.columns.to_vec(),
            HnswParams {
                distance_type,
                build_params: ctx
                    .overrides::<HnswBuildParams>()?
                    .cloned()
                    .unwrap_or_else(mem_wal_hnsw_default),
            },
        ))
    }

    fn validate(&self, ctx: &MemIndexBuildContext<'_>) -> Result<()> {
        let (column, _) = ctx.single_column()?;
        ctx.check_top_level_columns()?;
        let not_a_vector = |found: String| {
            Error::invalid_input(format!(
                "HNSW index '{}' requires a FixedSizeList<Float16> or FixedSizeList<Float32> column with dimension > 0; \
                 column '{column}' is {found}",
                ctx.name
            ))
        };
        let field = ctx
            .schema
            .field(column)
            .ok_or_else(|| Error::internal(format!("column '{column}' passed validation")))?;
        match field.data_type() {
            DataType::FixedSizeList(item, dim)
                if matches!(item.data_type(), DataType::Float16 | DataType::Float32) =>
            {
                // Checked here because an insert runs after its row is durable.
                if dim <= 0 {
                    return Err(not_a_vector(format!("of dimension {dim}")));
                }
                BuildParams::from(&ctx.params::<HnswParams>()?.build_params).validate()
            }
            other => Err(not_a_vector(format!("{other:?}"))),
        }
    }

    fn create(&self, ctx: &MemIndexBuildContext<'_>) -> Result<Arc<dyn MemIndex>> {
        let (column, field_id) = ctx.single_column()?;
        let params = ctx.params::<HnswParams>()?;
        Ok(Arc::new(HnswMemIndex::with_capacity(
            field_id,
            column.to_string(),
            params.distance_type,
            params.build_params.clone(),
            ctx.capacity_rows,
            ctx.capacity_batches,
        )))
    }
}

impl MemIndexSpec {
    /// An HNSW graph over one vector column, with default graph parameters.
    pub fn hnsw(
        name: impl Into<String>,
        field_id: i32,
        column: impl Into<String>,
        distance_type: DistanceType,
    ) -> Self {
        Self::hnsw_with_params(
            name,
            field_id,
            column,
            distance_type,
            mem_wal_hnsw_default(),
        )
    }

    /// An HNSW graph over one vector column.
    pub fn hnsw_with_params(
        name: impl Into<String>,
        field_id: i32,
        column: impl Into<String>,
        distance_type: DistanceType,
        build_params: HnswBuildParams,
    ) -> Self {
        Self::single_column(
            name,
            field_id,
            column,
            Arc::new(HnswMemIndexPlugin),
            Arc::new(HnswParams {
                distance_type,
                build_params,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    use arrow_array::{Float32Array, Int32Array};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_arrow::FixedSizeListArrayExt;

    /// Runs `insert` on a single Rayon thread.
    ///
    /// Inserts build the graph in parallel, and which links survive depends on
    /// how the threads interleave: now and then a node keeps no incoming edge,
    /// and no search can reach it. A test that needs one particular row found
    /// must build the same graph every run.
    fn on_one_thread<R: Send>(insert: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(insert)
    }

    #[test]
    fn test_index_rejects_unallocatable_m_at_insert_boundary() {
        let m = usize::MAX / 2;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(m).ef_construction(m),
            1,
            1,
        );

        let error = index.insert(&make_batch(0, 1, 8), 0).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("neighbor_capacity"),
            "unexpected error: {error}"
        );
        assert_eq!(index.len(), 0);
    }

    fn make_batch(start_id: i32, n: usize, dim: usize) -> RecordBatch {
        let ids: Vec<i32> = (start_id..start_id + n as i32).collect();
        let mut flat: Vec<f32> = Vec::with_capacity(n * dim);
        for &id in &ids {
            for d in 0..dim {
                flat.push((id as f32 * 0.01) + (d as f32 * 0.001));
            }
        }
        batch_of(ids, flat, dim)
    }

    /// `ids` with their vectors, `dim` values each, laid out row after row.
    fn batch_of(ids: Vec<i32>, flat: Vec<f32>, dim: usize) -> RecordBatch {
        let inner = Float32Array::from(flat);
        let fsl = FixedSizeListArray::try_new_from_values(inner, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids)), Arc::new(fsl)]).unwrap()
    }

    /// The graph's fixed part is sized from `capacity` and committed by the
    /// first row, so it is charged before that row arrives. Neighbor lists are
    /// allocated per inserted node, so a slot never filled costs only its share
    /// of the fixed part, and the charge grows with the rows.
    #[test]
    fn test_resident_bytes_charges_capacity_up_front_and_neighbors_per_row() {
        let dim = 8;
        let capacity = 4_000;
        let index = || {
            HnswMemIndex::with_capacity(
                1,
                "vector".to_string(),
                DistanceType::L2,
                HnswBuildParams::default().num_edges(16).ef_construction(64),
                capacity,
                64,
            )
        };
        let filled = |rows: usize| {
            let index = index();
            index.insert(&make_batch(0, rows, dim), 0).unwrap();
            index.resident_bytes()
        };

        let untouched = index().resident_bytes();
        let one_row = filled(1);
        let half = filled(capacity / 2);
        let all_rows = filled(capacity);

        // The fixed part is visible before the row that commits it, and close
        // enough to the real thing to admit against. The reservation walks the
        // level ladder in expectation where the graph samples it, so allow a
        // 25% band either way rather than demanding equality.
        assert!(
            untouched.abs_diff(one_row) * 4 < one_row,
            "reserved {untouched} should track the one-row graph {one_row}"
        );
        // Slots that were never filled do not carry neighbor lists, so the
        // charge follows the rows.
        assert!(
            one_row < half && half < all_rows,
            "the charge should grow with rows: {one_row} < {half} < {all_rows}"
        );
        assert!(
            all_rows > one_row * 3,
            "a full index ({all_rows}) should owe several times a one-row index ({one_row})"
        );
    }

    #[test]
    fn test_index_insert_and_search() {
        let dim = 8;
        let n = 200;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(16).ef_construction(64),
            n,
            64,
        );

        let batch = make_batch(0, n, dim);
        on_one_thread(|| index.insert(&batch, 0)).unwrap();
        assert_eq!(index.len(), n);

        let fsl = batch.column_by_name("vector").unwrap().as_fixed_size_list();
        let query_inner =
            Float32Array::from(fsl.value(5).as_primitive::<Float32Type>().values().to_vec());
        let query = FixedSizeListArray::try_new_from_values(query_inner, dim as i32).unwrap();

        let results = index.search(&query, 5, Some(32), u64::MAX).unwrap();
        assert!(!results.is_empty());
        let (best_dist, best_pos) = results[0];
        assert!(
            best_dist < 1e-4,
            "expected near-zero distance, got {}",
            best_dist
        );
        assert_eq!(best_pos, 5);
    }

    /// A dot index ranks the larger product first and reports `1 - dot`, the
    /// distance the base table's dot index reports.
    #[test]
    fn test_dot_index_ranks_the_larger_product_first() {
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::Dot,
            HnswBuildParams::default(),
            2,
            64,
        );
        let batch = batch_of(vec![0, 1], vec![1.0, 1.0, 1.0, 10.0, 10.0, 10.0], 3);
        index.insert(&batch, 0).unwrap();

        let query =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 1.0, 1.0]), 3)
                .unwrap();
        // Products 3 and 30.
        assert_eq!(
            index.search(&query, 2, None, u64::MAX).unwrap(),
            vec![(-29.0, 1), (-2.0, 0)]
        );
    }

    #[test]
    fn test_index_insert_batches_combines_hnsw_insert_range() {
        let dim = 8;
        let n = 200;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(16).ef_construction(64),
            n,
            64,
        );

        let first = make_batch(0, 75, dim);
        let second = make_batch(75, 125, dim);
        let stored = vec![
            StoredBatch::new(first, 0, 0),
            StoredBatch::new(second.clone(), 75, 1),
        ];
        on_one_thread(|| index.insert_batches(&stored)).unwrap();
        assert_eq!(index.len(), n);

        let fsl = second
            .column_by_name("vector")
            .unwrap()
            .as_fixed_size_list();
        let query_inner =
            Float32Array::from(fsl.value(7).as_primitive::<Float32Type>().values().to_vec());
        let query = FixedSizeListArray::try_new_from_values(query_inner, dim as i32).unwrap();

        let results = index.search(&query, 5, Some(32), u64::MAX).unwrap();
        assert!(!results.is_empty());
        assert!(
            results.iter().any(|&(dist, pos)| pos == 82 && dist < 1e-4),
            "expected exact row position 82 in top-5 candidates, got {:?}",
            results
        );
    }

    /// Rows lie on a line with the query at its end. Whenever the limit hides
    /// any, it hides more rows near the query than the beam holds.
    #[rstest::rstest]
    #[case::none_visible(0)]
    #[case::fewer_visible_than_k(3)]
    #[case::few_visible(10)]
    #[case::most_visible(350)]
    #[case::all_visible(u64::MAX)]
    fn test_index_visibility_filter(
        #[case] max_row_position: RowPosition,
        #[values(DataType::Float16, DataType::Float32)] data_type: DataType,
    ) {
        let dim = 8;
        let n = 400;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
            n,
            64,
        );
        let values = Float32Array::from_iter_values((0..n * dim).map(|value| (value / dim) as f32));
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", data_type.clone(), true)),
            dim as i32,
            arrow_cast::cast(&values, &data_type).unwrap(),
            None,
        )
        .unwrap();
        let query = vectors.slice(n - 1, 1);
        let batch =
            RecordBatch::try_from_iter([("vector", Arc::new(vectors) as arrow_array::ArrayRef)])
                .unwrap();
        // The first row has position 1, so that limit 0 hides them all.
        on_one_thread(|| index.insert(&batch, 1)).unwrap();

        let results = index.search(&query, 5, Some(32), max_row_position).unwrap();
        let positions: Vec<_> = results.iter().map(|&(_, position)| position).collect();
        let nearest_visible: Vec<_> = (1..=max_row_position.min(n as u64)).rev().take(5).collect();
        assert_eq!(positions, nearest_visible);
    }

    #[test]
    fn test_index_empty_search() {
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default(),
            16,
            16,
        );
        let inner = Float32Array::from(vec![0.0; 4]);
        let query = FixedSizeListArray::try_new_from_values(inner, 4).unwrap();
        let results = index.search(&query, 5, None, u64::MAX).unwrap();
        assert!(results.is_empty());
    }

    /// Storage leading the graph must keep its rows.
    ///
    /// `insert_batches` appends storage before it builds and publishes the
    /// graph, so storage can lead. Those rows are unreachable by traversal
    /// either way, but `HNSW::search` brute-forces the storage domain under a
    /// narrow prefilter, so trimming storage to the graph would drop results
    /// this export used to return. The graph still may not exceed storage.
    #[test]
    fn to_lance_hnsw_keeps_storage_rows_the_graph_has_not_reached() {
        let dim = 8;
        let n = 32;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
            n * 2,
            4,
        );
        index.insert(&make_batch(0, n, dim), 0).unwrap();

        // Reproduce the interval: storage takes the next batch, the graph does
        // not see it yet.
        let state = index.state.get().expect("state is initialized");
        let extra = make_batch(n as i32, n, dim);
        let vectors = extra
            .column_by_name("vector")
            .unwrap()
            .as_fixed_size_list_opt()
            .unwrap()
            .clone();
        let HnswStorage::Float32(store) = &state.storage else {
            panic!("expected Float32 store");
        };
        store.append_batch(Arc::new(vectors), n as u64).unwrap();
        assert!(
            state.storage.committed_len() > state.graph.len(),
            "the test needs storage ahead of the graph"
        );

        let Some((hnsw, storage_batch)) = index.to_lance_hnsw(None).unwrap() else {
            panic!("expected HNSW snapshot");
        };
        assert_eq!(
            storage_batch.num_rows(),
            n * 2,
            "storage keeps every committed row; a narrow prefilter scans them"
        );
        assert_eq!(hnsw.len(), n, "the graph covers only what it indexed");
        assert!(
            hnsw.len() <= storage_batch.num_rows(),
            "the graph must never name a row storage has no vector for"
        );
    }

    #[test]
    fn test_to_lance_hnsw_reverses_row_ids() {
        let dim = 8;
        let n = 32;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
            n,
            4,
        );
        let batch = make_batch(0, n, dim);
        index.insert(&batch, 10).unwrap();

        let Some((hnsw, storage_batch)) = index.to_lance_hnsw(Some(100)).unwrap() else {
            panic!("expected HNSW snapshot");
        };
        assert_eq!(hnsw.len(), n);
        let row_ids = storage_batch
            .column_by_name(lance_core::ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(row_ids.value(0), 89);
        assert_eq!(row_ids.value(n - 1), 58);
    }

    #[test]
    fn test_index_concurrent_insert_and_search() {
        use std::sync::Arc as StdArc;
        use std::sync::atomic::{AtomicBool, Ordering as StdOrdering};
        use std::thread;

        let dim = 16;
        let n = 500;
        let index = StdArc::new(HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
            n,
            256,
        ));

        let initial = make_batch(-1, 1, dim);
        index.insert(&initial, 0).unwrap();

        let stop = StdArc::new(AtomicBool::new(false));
        let mut reader_handles = Vec::new();
        for _ in 0..4 {
            let index = index.clone();
            let stop = stop.clone();
            reader_handles.push(thread::spawn(move || {
                let inner = Float32Array::from(vec![0.5_f32; dim]);
                let query = FixedSizeListArray::try_new_from_values(inner, dim as i32).unwrap();
                let mut iters = 0u64;
                while !stop.load(StdOrdering::Relaxed) {
                    let _ = index.search(&query, 5, Some(32), u64::MAX).unwrap();
                    // Nearer rows keep arriving, but only the first is visible.
                    let visible = index.search(&query, 5, Some(32), 0).unwrap();
                    assert_eq!(visible.len(), 1);
                    assert_eq!(visible[0].1, 0);
                    iters += 1;
                }
                iters
            }));
        }

        let writer_index = index.clone();
        let writer_handle = thread::spawn(move || {
            for i in 1..(n / 5) {
                let batch = make_batch(i as i32 * 5, 5, dim);
                let row_offset = (i as u64) * 5 + 1;
                writer_index.insert(&batch, row_offset).unwrap();
            }
        });

        writer_handle.join().unwrap();
        stop.store(true, StdOrdering::Release);
        let mut total_reader_iters = 0u64;
        for h in reader_handles {
            total_reader_iters += h.join().unwrap();
        }

        assert!(index.len() > 1);
        assert!(total_reader_iters > 0);
    }

    /// Build a 3-row batch whose middle vector row is null at the list level.
    fn batch_with_null_middle(dim: usize) -> RecordBatch {
        let mut values: Vec<f32> = Vec::new();
        values.extend(std::iter::repeat_n(1.0f32, dim)); // row 0
        values.extend(std::iter::repeat_n(0.0f32, dim)); // row 1 (null placeholder)
        values.extend(std::iter::repeat_n(3.0f32, dim)); // row 2
        let inner = Arc::new(Float32Array::from(values)) as arrow_array::ArrayRef;
        let nulls = arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from(vec![
            true, false, true,
        ]));
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            inner,
            Some(nulls),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(fsl)],
        )
        .unwrap()
    }

    #[test]
    fn test_index_skips_null_vector_row() {
        // A null vector row gets no graph node; the surviving rows keep their
        // original positions (the tombstone-enabling fix).
        let dim = 4;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(16).ef_construction(64),
            16,
            16,
        );
        index.insert(&batch_with_null_middle(dim), 0).unwrap();
        assert_eq!(index.len(), 2, "the null row is skipped");

        let query = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![3.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        let results = index.search(&query, 2, Some(16), u64::MAX).unwrap();
        assert!(!results.is_empty());
        let (best_dist, best_pos) = results[0];
        assert!(best_dist < 1e-4, "got {}", best_dist);
        assert_eq!(
            best_pos, 2,
            "row 2 resolves to its original offset, not 1, after the skip"
        );
        assert!(
            results.iter().all(|(_, pos)| *pos != 1),
            "the skipped null row must never be returned"
        );
    }

    #[test]
    fn test_index_all_null_batch_adds_no_nodes() {
        // An all-null batch (e.g. an all-tombstone memtable) inserts cleanly and
        // adds no nodes.
        let dim = 4;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default(),
            8,
            8,
        );
        let inner = Arc::new(Float32Array::from(vec![0.0f32; dim * 2])) as arrow_array::ArrayRef;
        let nulls =
            arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from(vec![false, false]));
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            inner,
            Some(nulls),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(fsl)],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();
        assert_eq!(index.len(), 0, "no nodes for an all-null batch");
    }

    fn batch_with_opt_vectors(ids: &[i32], rows: &[Option<Vec<f32>>], dim: usize) -> RecordBatch {
        assert_eq!(ids.len(), rows.len());
        let mut values: Vec<f32> = Vec::with_capacity(rows.len() * dim);
        let mut validity: Vec<bool> = Vec::with_capacity(rows.len());
        for row in rows {
            match row {
                Some(v) => {
                    assert_eq!(v.len(), dim);
                    values.extend_from_slice(v);
                    validity.push(true);
                }
                None => {
                    values.extend(std::iter::repeat_n(0.0f32, dim));
                    validity.push(false);
                }
            }
        }
        let inner = Arc::new(Float32Array::from(values)) as arrow_array::ArrayRef;
        let nulls = validity
            .iter()
            .any(|&v| !v)
            .then(|| arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from(validity)));
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            inner,
            nulls,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(ids.to_vec())), Arc::new(fsl)],
        )
        .unwrap()
    }

    #[test]
    fn test_index_mixed_null_sliced_visibility_and_save_parity() {
        let dim = 4;
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::L2,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
            64,
            16,
        );

        // 1. Leading all-null batch adds nothing.
        let all_null = batch_with_opt_vectors(&[0, 1], &[None, None], dim);
        on_one_thread(|| index.insert(&all_null, 98)).unwrap();
        assert_eq!(index.len(), 0);

        // 2. Single mixed-null batch `[A, null, B]` at row_offset = 100:
        //    A -> row position 100, B -> row position 102.
        let first_mixed = batch_with_opt_vectors(
            &[100, 101, 102],
            &[Some(vec![1.0; dim]), None, Some(vec![10.0; dim])],
            dim,
        );
        on_one_thread(|| index.insert(&first_mixed, 100)).unwrap();
        assert_eq!(index.len(), 2);

        let query_b = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![10.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        // Capping visibility at 101 must exclude B (at 102) and return only A (at 100).
        let capped = index.search(&query_b, 2, Some(16), 101).unwrap();
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].1, 100);
        // Raising visibility to 102 must return B as the exact top hit.
        let uncapped = index.search(&query_b, 2, Some(16), 102).unwrap();
        assert_eq!(uncapped[0].1, 102);
        assert!(uncapped[0].0 < 1e-4);

        // 3. Sliced mixed-null batch (non-byte-aligned bit offset 1) + all-valid batch.
        let parent = batch_with_opt_vectors(
            &[0, 1, 2, 3, 4, 5],
            &[
                Some(vec![-5.0; dim]), // 0 (sliced away)
                None,                  // 1 -> local 0
                Some(vec![20.0; dim]), // 2 -> local 1 (row_offset 201)
                None,                  // 3 -> local 2
                Some(vec![30.0; dim]), // 4 -> local 3 (row_offset 203)
                Some(vec![40.0; dim]), // 5 -> local 4 (row_offset 204)
            ],
            dim,
        );
        let sliced = parent.slice(1, 5);
        let all_valid = batch_with_opt_vectors(
            &[300, 301],
            &[Some(vec![50.0; dim]), Some(vec![60.0; dim])],
            dim,
        );
        on_one_thread(|| {
            index.insert(&sliced, 200).unwrap();
            index.insert(&all_valid, 300).unwrap();
        });
        assert_eq!(index.len(), 7);

        let query_20 = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![20.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        let hit = index.search(&query_20, 1, Some(32), u64::MAX).unwrap();
        assert_eq!(hit[0].1, 201);
        assert!(hit[0].0 < 1e-4);

        // 4. `to_lance_hnsw` save parity (forward and reversed row IDs + dense values).
        let (hnsw, storage_batch) = index.to_lance_hnsw(None).unwrap().unwrap();
        assert_eq!(hnsw.len(), 7);
        let row_ids = storage_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(
            row_ids.values().as_ref(),
            &[100u64, 102, 201, 203, 204, 300, 301]
        );
        let flat = storage_batch
            .column_by_name(FLAT_COLUMN)
            .unwrap()
            .as_fixed_size_list();
        assert_eq!(flat.null_count(), 0);
        let expected_scalars = [1.0f32, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        for (i, &scalar) in expected_scalars.iter().enumerate() {
            assert_eq!(
                flat.value(i)
                    .as_primitive::<Float32Type>()
                    .values()
                    .as_ref(),
                &vec![scalar; dim]
            );
        }

        let (_hnsw_rev, rev_batch) = index.to_lance_hnsw(Some(400)).unwrap().unwrap();
        let rev_ids = rev_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(
            rev_ids.values().as_ref(),
            &[299u64, 297, 198, 196, 195, 99, 98]
        );
    }

    #[tokio::test]
    async fn test_index_mixed_null_flush_round_trip() {
        use crate::Dataset;
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::manifest::ShardManifestStore;
        use crate::dataset::mem_wal::memtable::MemTable;
        use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
        use crate::index::DatasetIndexExt;
        use futures::TryStreamExt;
        use lance_io::storage::{Storage, StorageParams};
        use uuid::Uuid;

        let dim = 4;
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("file://{}", temp_dir.path().display());
        let (store, base_path) =
            Storage::from_uri_and_params(Default::default(), &base_uri, &StorageParams::default())
                .await
                .unwrap();

        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let batch1 = batch_with_opt_vectors(
            &[0, 1, 2],
            &[Some(vec![1.0; dim]), None, Some(vec![10.0; dim])],
            dim,
        );
        let parent = batch_with_opt_vectors(
            &[99, 3, 4, 5, 6],
            &[
                Some(vec![-9.0; dim]), // sliced away
                None,
                Some(vec![20.0; dim]),
                None,
                Some(vec![30.0; dim]),
            ],
            dim,
        );
        let batch2 = parent.slice(1, 4);
        let batch3 = batch_with_opt_vectors(&[7, 8], &[None, None], dim);

        let schema = batch1.schema();
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let specs = vec![MemIndexSpec::hnsw("vec_idx", 1, "vector", DistanceType::L2)];

        let mut memtable = MemTable::new(schema, 1, vec![]).unwrap();
        memtable.set_indexes(IndexStore::from_specs(&specs, &lance_schema, 100, 16).unwrap());
        memtable.insert(batch1).await.unwrap();
        memtable.insert(batch2).await.unwrap();
        let durable = memtable.insert(batch3).await.unwrap() + 1;

        let result = MemTableFlusher::new(
            store,
            base_path,
            base_uri.clone(),
            "",
            shard_id,
            manifest_store,
        )
        .flush_with_indexes(&memtable, epoch, &specs, 1, durable)
        .await
        .unwrap();

        let generation = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            result.sstable.path
        ))
        .await
        .unwrap();

        let indices = generation.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1, "flushed HNSW index metadata must exist");

        let query = Float32Array::from(vec![20.0f32; dim]);
        let mut scanner = generation.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .nearest("vector", &query, 4)
            .unwrap()
            .use_index(true);
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(
            ids[0], 4,
            "flushed HNSW index must resolve sliced mixed-null row to id=4, got {ids:?}"
        );
        assert!(
            !ids.contains(&1)
                && !ids.contains(&3)
                && !ids.contains(&5)
                && !ids.contains(&7)
                && !ids.contains(&8),
            "null-vector rows must never appear in flushed HNSW results: {ids:?}"
        );
    }

    #[test]
    fn test_f16_hnsw_rejects_mixed_group_before_publication() {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![f16::ONE, f16::ZERO, f16::ZERO, f16::ONE]),
            2,
        )
        .unwrap();
        let half_batch = StoredBatch::new(
            RecordBatch::try_from_iter([("vector", Arc::new(vectors) as arrow_array::ArrayRef)])
                .unwrap(),
            10,
            0,
        );
        let single_precision =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 1.0]), 2).unwrap();
        let float_batch = StoredBatch::new(
            RecordBatch::try_from_iter([(
                "vector",
                Arc::new(single_precision) as arrow_array::ArrayRef,
            )])
            .unwrap(),
            12,
            1,
        );
        let index = HnswMemIndex::with_capacity(
            0,
            "vector".into(),
            DistanceType::Cosine,
            mem_wal_hnsw_default(),
            4,
            4,
        );

        let error = index
            .insert_batches(&[half_batch.clone(), float_batch.clone()])
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("element type changed"),
            "{error}"
        );
        assert_eq!(index.dim(), 0);

        index.insert_batches(&[half_batch]).unwrap();
        let error = index.insert_batches(&[float_batch]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("element type changed"),
            "{error}"
        );
        assert_eq!(index.len(), 2);
        let query = |values: Vec<f32>| {
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap()
        };
        let results = index
            .search(&query(vec![1.0, 0.0]), 1, None, u64::MAX)
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(
            results[0].0.abs() <= 1e-6,
            "expected a near-zero cosine distance, got {}",
            results[0].0
        );
        assert_eq!(results[0].1, 10);
        for values in [vec![1e-12, 0.0], vec![1e8, 1.0]] {
            assert!(
                index
                    .search(&query(values), 1, None, u64::MAX)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_index_nonfinite_child_null_and_cosine_zero_flush_and_coverage_gaps(
        #[values(DataType::Float16, DataType::Float32)] element_type: DataType,
    ) {
        use crate::Dataset;
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::manifest::ShardManifestStore;
        use crate::dataset::mem_wal::memtable::MemTable;
        use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
        use crate::index::{DatasetIndexExt, IndexScanStatisticsOptions};
        use futures::TryStreamExt;
        use lance_io::storage::{Storage, StorageParams};
        use uuid::Uuid;

        for metric in [DistanceType::L2, DistanceType::Cosine, DistanceType::Dot] {
            let dim = 4usize;
            let temp_dir = tempfile::tempdir().unwrap();
            let base_uri = format!("file://{}", temp_dir.path().display());
            let (store, base_path) = Storage::from_uri_and_params(
                Default::default(),
                &base_uri,
                &StorageParams::default(),
            )
            .await
            .unwrap();

            let shard_id = Uuid::new_v4();
            let manifest_store = Arc::new(ShardManifestStore::new(
                store.clone(),
                &base_path,
                "",
                shard_id,
                2,
            ));
            let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

            let make_batch = |ids: &[i32], rows: Vec<Option<[Option<f32>; 4]>>| {
                let vectors =
                    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(rows, dim as i32);
                let vector_type = DataType::FixedSizeList(
                    Arc::new(Field::new("item", element_type.clone(), true)),
                    dim as i32,
                );
                let vectors = arrow::compute::cast(&vectors, &vector_type).unwrap();
                let schema = Arc::new(ArrowSchema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("vector", vector_type, true),
                ]));
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(arrow_array::Int32Array::from_iter_values(
                            ids.iter().copied(),
                        )),
                        vectors,
                    ],
                )
                .unwrap()
            };

            // Batch 1 starts with non-finite / zero / child-null rows at id=0..5 (entry-point region)
            // plus 64 finite rows so parallel Rayon HNSW build + SQ8 flush both run at non-trivial degree.
            let mut b1_ids = vec![0, 1, 2, 3, 4, 5, 6];
            let mut b1_vecs: Vec<Option<[Option<f32>; 4]>> = vec![
                Some([Some(f32::NEG_INFINITY); 4]), // id 0: -inf (Cosine panic repro on main)
                Some([Some(f32::INFINITY); 4]),     // id 1: +inf (L2 SQ8 null JSON repro on main)
                Some([Some(f32::NAN), Some(1.0), Some(1.0), Some(1.0)]), // id 2: partial NaN
                Some([Some(0.0); 4]), // id 3: zero (eligible under L2/Dot, skipped under Cosine)
                Some([Some(3.0), None, Some(4.0), Some(0.0)]), // id 4: child null (eligible under Cosine -> [0.6, 0, 0.8, 0], skipped under L2/Dot)
                None,                                          // id 5: outer null
                Some([None, None, None, None]), // id 6: all-child-null (skipped on all metrics)
            ];
            for i in 0..64 {
                b1_ids.push(100 + i);
                let base = 1.0 + i as f32 * 0.1;
                b1_vecs.push(Some([Some(base), Some(base * 0.5), Some(1.0), Some(0.25)]));
            }
            let batch1 = make_batch(&b1_ids, b1_vecs);

            // Batch 2 is 100% ineligible (NaN / +inf / outer null).
            let batch2 = make_batch(
                &[200, 201, 202],
                vec![
                    Some([Some(f32::NAN); 4]),
                    Some([Some(f32::INFINITY); 4]),
                    None,
                ],
            );

            // Batch 3 has exact target [10.0, 0.0, 0.0, 0.0] at id=301 after a leading -inf row.
            let batch3 = make_batch(
                &[300, 301],
                vec![
                    Some([Some(f32::NEG_INFINITY), Some(1.0), Some(0.0), Some(0.0)]),
                    Some([Some(10.0), Some(0.0), Some(0.0), Some(0.0)]),
                ],
            );

            let schema = batch1.schema();
            let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
            let specs = vec![MemIndexSpec::hnsw("vec_idx", 1, "vector", metric)];

            let mut memtable = MemTable::new(schema, 1, vec![0]).unwrap();
            memtable.set_indexes(IndexStore::from_specs(&specs, &lance_schema, 256, 8).unwrap());
            memtable.insert(batch1).await.unwrap();
            memtable.insert(batch2).await.unwrap();
            let durable = memtable.insert(batch3).await.unwrap() + 1;

            let result = MemTableFlusher::new(
                store,
                base_path,
                base_uri.clone(),
                "",
                shard_id,
                manifest_store,
            )
            .flush_with_indexes(&memtable, epoch, &specs, 1, durable)
            .await
            .unwrap();

            let generation = Dataset::open(&format!(
                "{}/_mem_wal/{}/{}",
                base_uri.trim_end_matches('/'),
                shard_id,
                result.sstable.path
            ))
            .await
            .unwrap();

            // 1. All 76 rows remain intact in SSTable data storage.
            assert_eq!(generation.count_rows(None).await.unwrap(), 76);

            // 2. Flushed `IVF_HNSW_SQ` vector search on the untouched flushed SSTable succeeds
            // without SQ metadata JSON errors and never returns NaN/±inf/outer-null rows,
            // while honoring Cosine vs L2/Dot child-null parity.
            let query_child = Float32Array::from(vec![3.0_f32, 0.0, 4.0, 0.0]);
            let mut scanner = generation.scan();
            scanner
                .project(&["id"])
                .unwrap()
                .nearest("vector", &query_child, 76)
                .unwrap()
                .ef(76)
                .use_index(true)
                .fast_search();
            let plan = scanner.explain_plan(false).await.unwrap();
            assert!(plan.contains("ANNSubIndex: name=vec_idx"), "{plan}");
            let batches: Vec<RecordBatch> = scanner
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let ids: Vec<i32> = batches
                .iter()
                .flat_map(|b| {
                    b.column_by_name("id")
                        .unwrap()
                        .as_primitive::<arrow_array::types::Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            for forbidden in [0, 1, 2, 5, 6, 200, 201, 202, 300] {
                assert!(
                    !ids.contains(&forbidden),
                    "metric={metric:?}: ineligible row id={forbidden} leaked into SSTable index: {ids:?}"
                );
            }
            assert!(
                ids.contains(&301),
                "metric={metric:?}: finite row 301 missing"
            );
            if metric == DistanceType::Cosine {
                assert!(
                    ids.contains(&4),
                    "Cosine must retain child-null row id=4 matching normalize_fsl/coverage_gaps"
                );
                assert!(!ids.contains(&3), "Cosine must exclude zero-norm row id=3");
            } else {
                assert!(
                    !ids.contains(&4),
                    "metric={metric:?} must exclude child-null row id=4"
                );
                assert!(
                    ids.contains(&3),
                    "metric={metric:?} must retain all-zero finite row id=3"
                );
            }

            // 3. Persist the inferred `VectorIndexDetails` from `load_indices()` and run
            // `index_scan_statistics` with `with_coverage_gaps(true)` to prove `missing_live_rows == Some(0)`
            // (100% row-eligibility parity with `coverage_gaps::eligible_live_rows` across all 3 metrics).
            let inferred = (*generation.load_indices().await.unwrap()).clone();
            let read_version = generation.manifest.version;
            let with_details = Dataset::commit(
                crate::dataset::WriteDestination::Dataset(Arc::new(generation)),
                crate::dataset::transaction::Operation::CreateIndex {
                    new_indices: inferred.clone(),
                    removed_indices: inferred,
                },
                Some(read_version),
                None,
                None,
                Arc::new(Default::default()),
                false,
            )
            .await
            .unwrap();
            let stats = with_details
                .index_scan_statistics(
                    "vec_idx",
                    IndexScanStatisticsOptions::default()
                        .with_segment_stats(true)
                        .with_coverage_gaps(true),
                )
                .await
                .unwrap();
            let coverage = stats.coverage.expect("coverage must be populated");
            assert_eq!(
                coverage.missing_live_rows,
                Some(0),
                "metric={metric:?}: flushed SSTable HNSW coverage disagreed with coverage_gaps: {:?}",
                coverage
            );
            assert_eq!(
                stats.segments[0]
                    .ivf
                    .as_ref()
                    .map(|ivf| ivf.indexed_vector_entries),
                Some(66),
                "metric={metric:?}: expected exactly 66 eligible vectors stored in flushed SSTable"
            );
        }
    }

    #[tokio::test]
    async fn test_cosine_memtable_flush_zero_fills_child_null_garbage() {
        use crate::Dataset;
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::manifest::ShardManifestStore;
        use crate::dataset::mem_wal::memtable::MemTable;
        use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
        use crate::index::{DatasetIndexExt, IndexScanStatisticsOptions};
        use arrow_array::types::Int32Type;
        use arrow_buffer::{NullBuffer, ScalarBuffer};
        use futures::TryStreamExt;
        use lance_index::vector::DIST_COL;
        use lance_io::storage::{Storage, StorageParams};
        use uuid::Uuid;

        let dim = 4usize;
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("file://{}", temp_dir.path().display());
        let (store, base_path) =
            Storage::from_uri_and_params(Default::default(), &base_uri, &StorageParams::default())
                .await
                .unwrap();

        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let mut ids = vec![0i32, 1];
        let mut raw = vec![
            0.0f32, 100.0, 0.0, 0.0, // id=0: logical zero with garbage behind null
            3.0, 100.0, 4.0, 0.0, // id=1: logical [3, 0, 4, 0] with garbage behind null
        ];
        let mut valid = vec![true, false, true, true, true, false, true, true];
        for i in 0..64 {
            ids.push(100 + i);
            let t = (i as f32) * 0.05;
            raw.extend_from_slice(&[0.2, 0.2, 0.2, 0.9 + 0.05 * t.sin()]);
            valid.extend_from_slice(&[true, true, true, true]);
        }
        let child = Float32Array::new(ScalarBuffer::from(raw), Some(NullBuffer::from(valid)));
        let vector_type = DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        );
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(child),
            None,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", vector_type, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from_iter_values(ids)),
                Arc::new(vectors),
            ],
        )
        .unwrap();

        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let specs = vec![MemIndexSpec::hnsw(
            "vec_idx",
            1,
            "vector",
            DistanceType::Cosine,
        )];
        let mut memtable = MemTable::new(schema, 1, vec![0]).unwrap();
        memtable.set_indexes(IndexStore::from_specs(&specs, &lance_schema, 256, 8).unwrap());
        let durable = memtable.insert(batch).await.unwrap() + 1;

        let result = MemTableFlusher::new(
            store,
            base_path,
            base_uri.clone(),
            "",
            shard_id,
            manifest_store,
        )
        .flush_with_indexes(&memtable, epoch, &specs, 1, durable)
        .await
        .unwrap();

        let generation = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            result.sstable.path
        ))
        .await
        .unwrap();

        // Query [0, 1, 0, 0]: neither id=0 (excluded) nor id=1 (zero-filled) may rank #1.
        let q_y = Float32Array::from(vec![0.0_f32, 1.0, 0.0, 0.0]);
        let mut scan_y = generation.scan();
        scan_y
            .project(&["id"])
            .unwrap()
            .nearest("vector", &q_y, 66)
            .unwrap()
            .ef(66)
            .use_index(true)
            .fast_search();
        let batches_y: Vec<RecordBatch> = scan_y
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids_y: Vec<i32> = batches_y
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert!(!ids_y.contains(&0), "logical zero id=0 leaked: {ids_y:?}");
        assert!(ids_y.contains(&1), "logical finite id=1 missing: {ids_y:?}");
        assert_ne!(ids_y[0], 0);
        assert_ne!(ids_y[0], 1);

        // Query [0.6, 0.0, 0.8, 0.0]: id=1 must rank #1 with near-zero Cosine distance.
        let q_target = Float32Array::from(vec![0.6_f32, 0.0, 0.8, 0.0]);
        let mut scan_target = generation.scan();
        scan_target
            .project(&["id"])
            .unwrap()
            .nearest("vector", &q_target, 1)
            .unwrap()
            .ef(66)
            .use_index(true)
            .fast_search();
        let res_target: Vec<RecordBatch> = scan_target
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            res_target[0]
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            1
        );
        let dist = res_target[0]
            .column_by_name(DIST_COL)
            .unwrap()
            .as_primitive::<Float32Type>()
            .value(0);
        assert!(dist < 0.05, "unexpected SQ8 cosine distance {dist}");

        let inferred = (*generation.load_indices().await.unwrap()).clone();
        let read_version = generation.manifest.version;
        let with_details = Dataset::commit(
            crate::dataset::WriteDestination::Dataset(Arc::new(generation)),
            crate::dataset::transaction::Operation::CreateIndex {
                new_indices: inferred.clone(),
                removed_indices: inferred,
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
        let stats = with_details
            .index_scan_statistics(
                "vec_idx",
                IndexScanStatisticsOptions::default()
                    .with_segment_stats(true)
                    .with_coverage_gaps(true),
            )
            .await
            .unwrap();
        assert_eq!(
            stats
                .coverage
                .expect("coverage must be populated")
                .missing_live_rows,
            Some(0)
        );
    }

    #[test]
    fn test_insert_batches_prevalidation_atomicity_and_search_query_validation() {
        let index = HnswMemIndex::with_capacity(
            1,
            "vector".to_string(),
            DistanceType::Cosine,
            mem_wal_hnsw_default(),
            8,
            4,
        );

        let good_vec = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), Some(0.0)]), Some([Some(0.0), Some(1.0)])],
            2,
        );
        let good_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            good_vec.data_type().clone(),
            true,
        )]));
        let good_batch = StoredBatch::new(
            RecordBatch::try_new(good_schema, vec![Arc::new(good_vec)]).unwrap(),
            0,
            0,
        );

        let wrong_dim_vec = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), Some(0.0), Some(0.0)])],
            3,
        );
        let wrong_dim_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            wrong_dim_vec.data_type().clone(),
            true,
        )]));
        let wrong_dim_batch = StoredBatch::new(
            RecordBatch::try_new(wrong_dim_schema, vec![Arc::new(wrong_dim_vec)]).unwrap(),
            2,
            1,
        );

        // Second batch fails validation -> batch 0 must NOT have mutated storage!
        let err = index
            .insert_batches(&[good_batch.clone(), wrong_dim_batch])
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            index.state.get().is_none(),
            "failed prevalidation must not initialize or partially populate HnswState"
        );

        // Insert good_batch cleanly, then test capacity-overflow batch pair atomicity.
        index
            .insert_batches(std::slice::from_ref(&good_batch))
            .unwrap();
        assert_eq!(index.state.get().unwrap().storage.committed_len(), 2);
        assert_eq!(index.state.get().unwrap().graph.indexed_len(), 2);

        let big_vec = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..6).map(|i| Some([Some(1.0 + i as f32), Some(1.0)])),
            2,
        );
        let big_batch_1 = StoredBatch::new(
            RecordBatch::try_new(
                good_batch.data.schema(),
                vec![Arc::new(big_vec.slice(0, 4))],
            )
            .unwrap(),
            2,
            1,
        );
        let big_batch_2 = StoredBatch::new(
            RecordBatch::try_new(
                good_batch.data.schema(),
                vec![Arc::new(big_vec.slice(2, 4))],
            )
            .unwrap(),
            6,
            2,
        );
        // Remaining row capacity is 6, but big_batch_1 (4) + big_batch_2 (4) = 8 > 6:
        // neither batch may commit to storage.
        assert!(index.insert_batches(&[big_batch_1, big_batch_2]).is_err());
        assert_eq!(index.state.get().unwrap().storage.committed_len(), 2);
        assert_eq!(index.state.get().unwrap().graph.indexed_len(), 2);

        // Rows 0 and 1 are indexed, so the next batch starts at row 2 or later,
        // and the batches of one group follow each other.
        let at = |row_offset| StoredBatch::new(good_batch.data.clone(), row_offset, 1);
        for (error, expected) in [
            (
                index.insert(&good_batch.data, 1),
                "at row 1, not after row 1",
            ),
            (index.insert_batches(&[at(1)]), "at row 1, not after row 1"),
            (
                index.insert_batches(&[at(4), at(5)]),
                "at row 5, not after row 5",
            ),
        ] {
            let error = error.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains(expected), "{error}");
            assert_eq!(index.len(), 2);
        }

        // Query validation on HnswMemIndex::search:
        // 1. Outer null -> InvalidInput
        let outer_null_q = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [None::<[Option<f32>; 2]>],
            2,
        );
        assert!(matches!(
            index.search(&outer_null_q, 2, None, 10),
            Err(Error::InvalidInput { .. })
        ));
        // 2. Child null -> InvalidInput
        let child_null_q = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), None])],
            2,
        );
        assert!(matches!(
            index.search(&child_null_q, 2, None, 10),
            Err(Error::InvalidInput { .. })
        ));
        // 3. Non-finite (NaN / ±inf) and Cosine zero-norm -> Ok(empty)
        for bad_q in [
            [f32::NAN, 1.0],
            [f32::INFINITY, 1.0],
            [f32::NEG_INFINITY, 1.0],
            [0.0, 0.0],
        ] {
            let q = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                [Some([Some(bad_q[0]), Some(bad_q[1])])],
                2,
            );
            assert!(index.search(&q, 2, None, 10).unwrap().is_empty());
        }
    }
}

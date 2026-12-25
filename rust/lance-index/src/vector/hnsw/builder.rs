// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Builder of Hnsw Graph.

use arrow::array::{AsArray, ListBuilder, UInt32Builder};
use arrow::datatypes::{DataType, UInt32Type};
use arrow_array::{Array, ArrayRef, Float32Array, ListArray, RecordBatch, UInt64Array};
use crossbeam_queue::ArrayQueue;
use itertools::Itertools;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::row_addr_remap::RowAddrRemap;

use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_linalg::distance::DistanceType;
use rayon::prelude::*;
use std::cmp::min;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::instrument;

use lance_core::{Error, Result};
use rand::{Rng, SeedableRng, rngs::SmallRng};
use serde::{Deserialize, Serialize};

use super::super::graph::beam_search;
use super::remap::remap_graph_connected;
use super::{
    HNSW_TYPE, HnswMetadata, VECTOR_ID_COL, VECTOR_ID_FIELD, select_neighbors_heuristic_owned,
};
use crate::metrics::MetricsCollector;
use crate::prefilter::{PreFilter, sample_blocked_share};
use crate::vector::flat::storage::{FlatBinStorage, FlatFloatStorage};
use crate::vector::graph::builder::GraphBuilderNode;
use crate::vector::graph::{
    BorrowingGraph, DISTS_FIELD, Graph, NEIGHBORS_COL, NEIGHBORS_FIELD, OrderedFloat, OrderedNode,
    VisitedGenerator,
};
use crate::vector::graph::{
    Visited, beam_search_acorn, beam_search_borrowed, greedy_search, greedy_search_borrowed,
    range_filter,
};
use crate::vector::storage::{DistCalculator, QueryResidual, QueryScratch, VectorStore};
use crate::vector::v3::subindex::IvfSubIndex;
use crate::vector::{
    ApproxMode, PartitionSearchCandidate, PartitionSearchResult, Query, RqGraphScoring,
    VECTOR_RESULT_SCHEMA,
};

/// Rows [`HNSW::search_past_deletions`] samples to size its over-fetch.
const DELETION_SAMPLES: usize = 64;
/// Above this sampled share of deleted rows the over-fetch costs more than
/// applying the mask during traversal.
const MAX_DELETED_SHARE: f64 = 0.75;
/// Candidates fetched beyond the sampled estimate, to absorb its error.
const MIN_DELETION_OVERFETCH: usize = 8;

pub const HNSW_METADATA_KEY: &str = "lance:hnsw";

fn build_prefilter_bitset<'a>(
    storage: &impl VectorStore,
    prefilter: &dyn PreFilter,
    generator: &'a mut VisitedGenerator,
) -> Option<Visited<'a>> {
    if prefilter.is_mask_equivalent()
        && let Some(mask) = prefilter.prepared_mask()
        && mask.is_dense_selection_eligible(storage.row_ids().size_hint().0)
    {
        // Scan the accepted prefix once; on the first rejected row, switch to
        // writing selected positions without revisiting that prefix.
        let mut rows = storage.row_ids();
        let mut prefix = 0;
        let rejected = loop {
            match rows.next() {
                Some(&row_id) if mask.selected(row_id) => prefix += 1,
                Some(_) => break true,
                None => break false,
            }
        };
        // Prove all actual positions, rather than inferring All from metadata
        // or mask cardinality. The all-pass path need not generate a bitmap.
        if !rejected && prefix == storage.len() {
            return None;
        }
        let mut bitset = generator.generate(storage.len());
        for position in 0..prefix {
            bitset.insert(position as u32);
        }
        if rejected {
            // The first rejected row has already been consumed. Continue once
            // from the next position; never rescan the accepted prefix.
            for (offset, &row_id) in rows.enumerate() {
                if mask.selected(row_id) {
                    bitset.insert((prefix + 1 + offset) as u32);
                }
            }
        }
        return Some(bitset);
    }

    // Keep fragment-run selection for masks and partitions that cannot use
    // the prepared view. Per-row mask lookups are expensive for sparse filters.
    let indices = prefilter.filter_row_ids(Box::new(storage.row_ids()));
    let mut bitset = generator.generate(storage.len());
    for index in indices {
        bitset.insert(index as u32);
    }
    (bitset.count_ones() != storage.len()).then_some(bitset)
}

/// How a search whose prefilter passes some rows of a partition reaches them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilteredSearch {
    /// Score every passing row of the storage once.
    Flat,
    /// Traverse the graph through the neighborhoods of rejected nodes.
    Acorn,
    /// Traverse the graph, scoring rejected nodes on the way.
    Basic,
}

/// Picks the cheaper way to search `passing` of the `storage_len` rows of a
/// partition whose graph holds `graph_len` nodes on `upper_levels` levels
/// above level zero, each with up to `m` neighbors.
fn filtered_search_strategy(
    passing: usize,
    storage_len: usize,
    graph_len: usize,
    upper_levels: usize,
    m: usize,
    ef: usize,
    use_acorn: bool,
) -> FilteredSearch {
    // Upper layers visit neighborhoods on descent. At level zero,
    // neighboring nodes often share edges, especially within a tenant
    // cluster. Charge once per beam slot plus the descent estimate.
    let graph_work = ef.saturating_add(upper_levels.saturating_mul(m));
    // A dispersed mask with pass rate p also takes about ef / p graph
    // visits to fill the beam. Basic scores rejected nodes and ACORN
    // examines their neighborhoods. The flat scan scores each set bit
    // once in storage order. Compare without dividing by a tiny p.
    let scan_cheaper_than_filling_beam =
        (passing as u128).pow(2) <= ef as u128 * storage_len as u128;
    // Basic traversal can score an entire rejected cluster before it
    // reaches the passing rows. Keep its sparse-mask scan safeguard
    // even when the dispersed-mask estimate favors traversal.
    let sparse_basic_mask = !use_acorn && passing < storage_len / 10;
    // Only a storage scan can see matching rows beyond the graph.
    let rows_beyond_graph = graph_len < storage_len;
    if passing <= graph_work
        || scan_cheaper_than_filling_beam
        || sparse_basic_mask
        || rows_beyond_graph
    {
        FilteredSearch::Flat
    } else if use_acorn {
        FilteredSearch::Acorn
    } else {
        FilteredSearch::Basic
    }
}

/// Fixed seed for HNSW node-level assignment.
///
/// A constant seed makes graph construction reproducible (same data + params =>
/// same graph), which keeps index builds deterministic and tests stable. Recall
/// is statistically unaffected — the level distribution is identical, only the
/// random draws become fixed. Shared by the offline ([`HNSWBuilder`]) and online
/// ([`super::online::OnlineHnswBuilder`]) builders so both produce comparable graphs.
pub(crate) const HNSW_LEVEL_RNG_SEED: u64 = 42;

/// Minimum edge count that avoids severely fragmented graphs during parallel
/// construction while still allowing deliberately small test and index sizes.
pub(crate) const MIN_HNSW_M: usize = 4;

/// Draw a node level using the distribution from Algorithm 1.
pub(crate) fn random_level_with<R: Rng + ?Sized>(params: &HnswBuildParams, rng: &mut R) -> u16 {
    let ml = 1.0 / (params.m as f32).ln();
    min(
        (-rng.random::<f32>().ln() * ml) as u16,
        params.max_level - 1,
    )
}

/// Parameters of building HNSW index
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, DeepSizeOf)]
pub struct HnswBuildParams {
    /// Maximum number of levels in the graph.
    pub max_level: u16,

    /// number of connections to establish while inserting new element
    pub m: usize,

    /// size of the dynamic list for the candidates
    pub ef_construction: usize,

    /// number of vectors ahead to prefetch while building the graph
    pub prefetch_distance: Option<usize>,
}

impl From<&HnswBuildParams> for crate::pb::HnswParameters {
    fn from(params: &HnswBuildParams) -> Self {
        Self {
            max_connections: params.m as u32,
            construction_ef: params.ef_construction as u32,
            max_level: params.max_level as u32,
        }
    }
}

impl Default for HnswBuildParams {
    fn default() -> Self {
        Self {
            max_level: 7,
            m: 20,
            ef_construction: 150,
            prefetch_distance: Some(2),
        }
    }
}

impl HnswBuildParams {
    /// The maximum level of the graph.
    /// The default value is `7`.
    pub fn max_level(mut self, max_level: u16) -> Self {
        self.max_level = max_level;
        self
    }

    /// The number of connections to establish while inserting new element
    ///
    /// Must be at least 4. Smaller values produce severely fragmented graphs
    /// during parallel construction.
    /// The default value is `20`.
    pub fn num_edges(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Number of candidates to be considered when searching for the nearest neighbors
    /// during the construction of the graph.
    ///
    /// The default value is `150`.
    pub fn ef_construction(mut self, ef_construction: usize) -> Self {
        self.ef_construction = ef_construction;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_level == 0 {
            return Err(Error::invalid_input(format!(
                "HnswBuildParams::max_level must be greater than 0, got {}",
                self.max_level
            )));
        }
        if self.m < MIN_HNSW_M {
            return Err(Error::invalid_input(format!(
                "HnswBuildParams::m must be at least {MIN_HNSW_M} to avoid severely fragmented graphs, got {}",
                self.m,
            )));
        }
        if self.m > usize::MAX / 2 {
            return Err(Error::invalid_input(format!(
                "HnswBuildParams::m must be at most {} so the level-0 reciprocal limit can be represented, got {}",
                usize::MAX / 2,
                self.m
            )));
        }
        if self.ef_construction < self.m {
            return Err(Error::invalid_input(format!(
                "HnswBuildParams::ef_construction must be at least m ({}), got {}",
                self.m, self.ef_construction
            )));
        }
        Ok(())
    }

    /// Build the HNSW index from the given data.
    ///
    /// # Parameters
    /// - `data`: A FixedSizeList to build the HNSW.
    /// - `distance_type`: The distance type to use.
    pub async fn build(self, data: ArrayRef, distance_type: DistanceType) -> Result<HNSW> {
        crate::resources::admission::check_unscoped_index_build("HNSW build")?;
        let vectors = data.as_fixed_size_list().clone();
        match (vectors.value_type(), distance_type) {
            (DataType::UInt8, DistanceType::Hamming) => {
                let vec_store = Arc::new(FlatBinStorage::new(vectors, distance_type));
                HNSW::index_vectors(vec_store.as_ref(), self)
            }
            (DataType::UInt8, _) => Err(Error::invalid_input(format!(
                "HNSW only supports hamming distance for UInt8 vectors, got {}",
                distance_type
            ))),
            (_, DistanceType::Hamming) => Err(Error::invalid_input(format!(
                "HNSW hamming distance only supports UInt8 vectors, got {}",
                vectors.value_type()
            ))),
            _ => {
                let vec_store = Arc::new(FlatFloatStorage::new(vectors, distance_type));
                HNSW::index_vectors(vec_store.as_ref(), self)
            }
        }
    }
}

/// Build a HNSW graph.
///
/// Currently, the HNSW graph is fully built in memory.
///
/// During the build, the graph is built layer by layer.
///
/// Each node in the graph has a global ID which is the index on the base layer.
#[derive(Clone, DeepSizeOf)]
pub struct HNSW {
    inner: Arc<HnswCore>,
}

struct HnswCore {
    params: HnswBuildParams,
    graph: HnswGraph,
    level_count: Vec<usize>,
    entry_point: u32,
    visited_generator_queue: Arc<ArrayQueue<VisitedGenerator>>,
}

impl DeepSizeOf for HnswCore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.params.deep_size_of_children(context)
            + self.graph.deep_size_of_children(context)
            + self.level_count.deep_size_of_children(context)
        // Skipping the visited_generator_queue
    }
}

impl HnswCore {
    fn max_level(&self) -> u16 {
        self.level_count
            .iter()
            .rposition(|count| *count != 0)
            .map_or(0, |level| level + 1) as u16
    }

    fn num_nodes(&self, level: usize) -> usize {
        self.level_count[level]
    }
}

impl Debug for HNSW {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HNSW(max_layers: {})", self.inner.max_level() as usize,)
    }
}

impl HNSW {
    fn search_nodes(
        &self,
        query: ArrayRef,
        k: usize,
        params: HnswQueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<OrderedNode>> {
        if params.ef < k {
            return Err(Error::invalid_input(format!(
                "ef must be greater than or equal to k: ef={}, k={k}",
                params.ef
            )));
        }

        if self.is_empty() {
            return Ok(Vec::new());
        }

        let rerank_query = query.clone();
        // A reranking search keeps `ef` candidates on every path for `VectorStore::rerank`.
        let (top_k, k) = (k, if params.reranks() { params.ef } else { k });
        let (past_deletions, deletion_comparisons) =
            if !prefilter.is_empty() && prefilter.deletions_only() {
                self.search_past_deletions(&query, k, &params, storage, prefilter.as_ref())?
            } else {
                (None, 0)
            };
        let (mut results, comparisons) = if let Some(results) = past_deletions {
            (results, 0)
        } else if prefilter.is_empty() {
            self.search_basic(query, k, &params, None, storage)?
        } else {
            let mut prefilter_generator = self
                .inner
                .visited_generator_queue
                .pop()
                .unwrap_or_else(|| VisitedGenerator::new(storage.len()));
            let filtered_results = if let Some(prefilter_bitset) =
                build_prefilter_bitset(storage, prefilter.as_ref(), &mut prefilter_generator)
            {
                let strategy = filtered_search_strategy(
                    prefilter_bitset.count_ones(),
                    storage.len(),
                    self.len(),
                    self.max_level().saturating_sub(1) as usize,
                    self.inner.params.m,
                    params.ef,
                    params.use_acorn,
                );
                match strategy {
                    FilteredSearch::Flat => {
                        self.flat_search(storage, query, k, prefilter_bitset, &params)
                    }
                    FilteredSearch::Acorn => {
                        self.search_acorn(query, k, &params, &prefilter_bitset, storage)?
                    }
                    FilteredSearch::Basic => {
                        self.search_basic(query, k, &params, Some(prefilter_bitset), storage)?
                    }
                }
            } else {
                self.search_basic(query, k, &params, None, storage)?
            };
            // Another search can already have returned a generator to the queue.
            let _ = self.inner.visited_generator_queue.push(prefilter_generator);
            filtered_results
        };
        metrics.record_comparisons(deletion_comparisons + comparisons);
        if params.reranks() && storage.rerank(rerank_query, params.dist_q_c, &mut results) {
            // The search applied the bounds to the scores rerank replaced.
            let lower = params.lower_bound.unwrap_or(f32::MIN);
            let upper = params.upper_bound.unwrap_or(f32::MAX);
            results.retain(|node| node.dist.0 >= lower && node.dist.0 < upper);
        }
        results.truncate(top_k);

        Ok(results)
    }

    /// Construct an HNSW from its constituent parts. Used by the online
    /// builder when finalizing.
    pub(crate) fn from_parts(
        params: HnswBuildParams,
        nodes: Vec<GraphBuilderNode>,
        level_count: Vec<usize>,
        entry_point: u32,
    ) -> Self {
        let queue_size = get_num_compute_intensive_cpus().max(1) * 2;
        let visited_generator_queue = Arc::new(ArrayQueue::new(queue_size));
        for _ in 0..queue_size {
            let _ = visited_generator_queue.push(VisitedGenerator::new(0));
        }
        Self {
            inner: Arc::new(HnswCore {
                params,
                graph: HnswGraph::Built(Arc::new(nodes)),
                level_count,
                entry_point,
                visited_generator_queue,
            }),
        }
    }

    pub fn empty() -> Self {
        Self {
            inner: Arc::new(HnswCore {
                params: HnswBuildParams::default(),
                graph: HnswGraph::Built(Arc::new(Vec::new())),
                level_count: Vec::new(),
                entry_point: 0,
                visited_generator_queue: Arc::new(ArrayQueue::new(1)),
            }),
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner.graph {
            HnswGraph::Built(nodes) => nodes.len(),
            // `level_count[0]` is the bottom-level (== total) node count.
            HnswGraph::Loaded(graph) => graph.level_count[0],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn build_params(&self) -> &HnswBuildParams {
        &self.inner.params
    }

    pub(crate) fn entry_point(&self) -> u32 {
        self.inner.entry_point
    }

    /// A top-level node for a merge to descend from, or `None` if the graph must
    /// be rebuilt: older versions wrote level offsets short of the rows (#5156)
    /// or left the entry point below the top level.
    pub fn top_level_node(&self) -> Option<u32> {
        if self.is_empty() {
            return None;
        }
        if let HnswGraph::Loaded(graph) = &self.inner.graph
            && graph.level_count.iter().sum::<usize>() != graph.batch.num_rows()
        {
            return None;
        }
        let top = self.max_level() as usize;
        std::iter::once(self.entry_point())
            .chain(0..self.len() as u32)
            .find(|id| self.node_num_levels(*id) == top)
    }

    /// This graph serialized the way versions before #5156 was fixed wrote it:
    /// every upper level's count omits the entry point.
    #[cfg(any(test, feature = "test-oracle"))]
    pub fn to_legacy_batch(&self) -> Result<RecordBatch> {
        let batch = self.to_batch()?;
        let mut metadata = self.metadata();
        let mut legacy_offsets = vec![0];
        for level in 0..self.max_level() as usize {
            let level_count = metadata.level_offsets[level + 1] - metadata.level_offsets[level];
            legacy_offsets.push(legacy_offsets[level] + level_count - usize::from(level > 0));
        }
        metadata.level_offsets = legacy_offsets;
        let mut schema_metadata = batch.schema_ref().metadata().clone();
        schema_metadata.insert(
            HNSW_METADATA_KEY.to_string(),
            serde_json::to_string(&metadata)?,
        );
        let schema = batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(schema_metadata);
        Ok(RecordBatch::try_new(
            Arc::new(schema),
            batch.columns().to_vec(),
        )?)
    }

    /// Number of levels node `id` is a member of, level 0 included.
    pub(crate) fn node_num_levels(&self, id: u32) -> usize {
        match &self.inner.graph {
            HnswGraph::Built(nodes) => nodes[id as usize].level_neighbors.len(),
            HnswGraph::Loaded(graph) => graph
                .level_lookup
                .iter()
                .take_while(|lookup| match lookup {
                    LevelLookup::Dense => (id as usize) < graph.level_count[0],
                    LevelLookup::Sparse(id_to_row) => id_to_row.contains_key(&id),
                })
                .count(),
        }
    }

    /// Neighbor ids of node `id` at `level`; empty if it is not a member there.
    pub(crate) fn neighbors_at(&self, level: usize, id: u32) -> Vec<u32> {
        match &self.inner.graph {
            HnswGraph::Built(nodes) => nodes[id as usize]
                .level_neighbors
                .get(level)
                .map(|neighbors| neighbors.to_vec())
                .unwrap_or_default(),
            HnswGraph::Loaded(graph) if level < graph.level_lookup.len() => {
                graph.neighbors_at(level, id).to_vec()
            }
            HnswGraph::Loaded(_) => Vec::new(),
        }
    }

    pub fn max_level(&self) -> u16 {
        self.inner.max_level()
    }

    pub fn num_nodes(&self, level: usize) -> usize {
        self.inner.num_nodes(level)
    }

    /// Returns the in-memory builder nodes, if this graph was freshly built.
    ///
    /// A disk-loaded graph is Arrow-backed and has no `GraphBuilderNode`s,
    /// so this returns `None` for it.
    pub fn nodes(&self) -> Option<Arc<Vec<GraphBuilderNode>>> {
        match &self.inner.graph {
            HnswGraph::Built(nodes) => Some(nodes.clone()),
            HnswGraph::Loaded(_) => None,
        }
    }

    /// Refuse a graph whose nodes outrun the vectors behind them.
    ///
    /// Node ids are row numbers into `storage`, so a graph with more nodes than
    /// storage has rows holds ids no vector backs. Scoring one indexes past the
    /// storage buffer and panics, which takes the worker rather than the query,
    /// and the entry point is scored before any traversal decision -- so this has
    /// to run first.
    ///
    /// Only that direction is refused. Storage with rows the graph never reached
    /// is safe and common: those rows are simply unreachable by traversal, and a
    /// sparse-prefilter search still brute-forces them.
    ///
    /// Written before the export bounded the pair, such an index cannot be
    /// searched at all -- the vectors are not on disk -- so it is refused with a
    /// message naming it rather than left to fault.
    fn ensure_storage_covers_graph(&self, storage: &impl VectorStore) -> Result<()> {
        let nodes = self.len();
        let rows = storage.len();
        if nodes > rows {
            return Err(Error::index(format!(
                "HNSW graph has {nodes} nodes but its vector storage has {rows} \
                 rows, so {} node(s) have no vector to score; the index predates \
                 the export bound and has to be rebuilt",
                nodes - rows
            )));
        }
        Ok(())
    }

    /// Returns the top-`k` results and the number of distances computed.
    #[allow(clippy::too_many_arguments)]
    pub fn search_inner(
        &self,
        query: ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        bitset: Option<Visited>,
        visited_generator: &mut VisitedGenerator,
        storage: &impl VectorStore,
        prefetch_distance: Option<usize>,
    ) -> Result<(Vec<OrderedNode>, usize)> {
        self.ensure_storage_covers_graph(storage)?;
        let dist_calc = params.dist_calculator(storage, query);
        let entry = self.inner.entry_point;
        let ep = OrderedNode::new(entry, dist_calc.distance(entry).into());

        // The level descent + bottom beam search are identical across
        // graph backends; only the view types differ. `run_search` is
        // generic over those view types so the loop is single-sourced:
        // each backend supplies a per-level view closure and a
        // bottom-level view.
        let (result, comparisons) = match &self.inner.graph {
            HnswGraph::Built(nodes) => {
                let nodes = nodes.as_slice();
                self.run_search(
                    ep,
                    k,
                    params,
                    bitset.as_ref(),
                    visited_generator,
                    storage.len(),
                    prefetch_distance,
                    &dist_calc,
                    |level| ImmutableHnswLevelView::new(level, nodes),
                    ImmutableHnswBottomView::new(nodes),
                )
            }
            HnswGraph::Loaded(graph) => {
                let graph = graph.as_ref();
                self.run_search(
                    ep,
                    k,
                    params,
                    bitset.as_ref(),
                    visited_generator,
                    storage.len(),
                    prefetch_distance,
                    &dist_calc,
                    |level| LoadedHnswLevelView::new(level, graph),
                    LoadedHnswBottomView::new(graph),
                )
            }
        };
        // the entry point distance is computed above, outside the traversal
        Ok((result, comparisons + 1))
    }

    /// Drives the shared HNSW query path over backend-specific graph
    /// views: a per-level view produced by `make_level` and a
    /// bottom-level view `bottom`. The views borrow their backing store
    /// and are created, used, and dropped entirely within this call;
    /// only the owned result escapes. Monomorphizing over `L`/`B` is the
    /// single seam that lets the in-memory and disk-loaded backends
    /// share one search loop.
    #[allow(clippy::too_many_arguments)]
    fn run_search<L, B>(
        &self,
        ep: OrderedNode,
        k: usize,
        params: &HnswQueryParams,
        bitset: Option<&Visited>,
        visited_generator: &mut VisitedGenerator,
        storage_len: usize,
        prefetch_distance: Option<usize>,
        dist_calc: &impl DistCalculator,
        make_level: impl Fn(u16) -> L,
        bottom: B,
    ) -> (Vec<OrderedNode>, usize)
    where
        L: BorrowingGraph,
        B: BorrowingGraph,
    {
        // Greedy descent stops at level 1 (HNSW paper, Algorithm 2): level 0
        // is searched only by the ef-bounded beam below. Greedily descending
        // into level 0 first collapses the entry point into a deep local
        // minimum, which costs extra distance computations and measurably
        // hurts recall at low ef (https://github.com/lance-format/lance/issues/5208).
        let entry = ep.clone();
        let mut ep = ep;
        let mut comparisons = 0;
        for level in (1..self.max_level()).rev() {
            let cur_level = make_level(level);
            let (next, level_comparisons) = greedy_search_borrowed(
                &cur_level,
                ep,
                dist_calc,
                self.inner.params.prefetch_distance,
            );
            ep = next;
            comparisons += level_comparisons;
        }
        let mut visited = visited_generator.generate(storage_len);
        let (mut results, beam_comparisons) = beam_search_borrowed(
            &bottom,
            &ep,
            params,
            dist_calc,
            bitset,
            prefetch_distance,
            &mut visited,
        );
        comparisons += beam_comparisons;
        // A beam that stops short of `ef` has expanded everything reachable
        // from `ep`. Level 0 is directed, so that can be a closed cluster; the
        // build only guarantees that the entry point reaches every node (see
        // `connect_stranded_level0`). If it was not visited, continue from it
        // with the same visited set, which scores each remaining node once.
        if results.len() < params.ef && !visited.contains(entry.id) {
            let (rest, rest_comparisons) = beam_search_borrowed(
                &bottom,
                &entry,
                params,
                dist_calc,
                bitset,
                prefetch_distance,
                &mut visited,
            );
            comparisons += rest_comparisons;
            results.extend(rest);
            results.sort_unstable();
        }
        (
            results.into_iter().take(k).collect::<Vec<OrderedNode>>(),
            comparisons,
        )
    }

    /// Uses the deletion sample to size a speculative traversal. The caller
    /// supplies the number of live candidates needed before any reranking.
    fn search_past_deletions(
        &self,
        query: &ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        storage: &impl VectorStore,
        prefilter: &dyn PreFilter,
    ) -> Result<(Option<Vec<OrderedNode>>, usize)> {
        // A bounded search needs its range predicate during traversal. Also
        // keep the masked path when a sparse flat scan can reach storage rows
        // outside the graph (or the graph and storage are misaligned).
        if params.lower_bound.is_some()
            || params.upper_bound.is_some()
            || self.len() != storage.len()
        {
            return Ok((None, 0));
        }
        let mask = prefilter.mask();
        let deleted_share = sample_blocked_share(&mask, storage.len(), DELETION_SAMPLES, |id| {
            storage.row_id(id)
        });
        if deleted_share > MAX_DELETED_SHARE {
            return Ok((None, 0));
        }
        // Widen the beam so that about `ef` of its candidates survive the mask,
        // as they would if the mask were applied during traversal.
        let widen = 1.0 / (1.0 - deleted_share);
        let beam = HnswQueryParams {
            ef: ((params.ef as f64 * widen).ceil() as usize).min(storage.len()),
            ..*params
        };
        let fetch = ((k as f64 * widen).ceil() as usize).saturating_add(MIN_DELETION_OVERFETCH);
        let (mut results, comparisons) =
            self.search_basic(query.clone(), fetch, &beam, None, storage)?;
        // Unfiltered traversal also admits NaN, infinities and f32::MAX.
        // Let the regular dispatch decide whether this partition's mask
        // restricts any row before applying its score predicate.
        if results
            .iter()
            .any(|node| !(f32::MIN..f32::MAX).contains(&node.dist.0))
        {
            return Ok((None, comparisons));
        }
        let examined_all = results.len() == storage.len();
        results.retain(|node| mask.selected(storage.row_id(node.id)));
        // Exhausting the entry component does not exhaust all candidates:
        // masked ACORN can seed other components, and flat search scans storage.
        if results.len() < k && !examined_all {
            return Ok((None, comparisons));
        }
        results.truncate(k);
        Ok((Some(results), comparisons))
    }

    #[instrument(level = "debug", skip(self, query, bitset, storage))]
    pub fn search_basic(
        &self,
        query: ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        bitset: Option<Visited>,
        storage: &impl VectorStore,
    ) -> Result<(Vec<OrderedNode>, usize)> {
        let mut visited_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(storage.len()));
        let result =
            self.search_basic_with(query, k, params, bitset, &mut visited_generator, storage);

        match self.inner.visited_generator_queue.push(visited_generator) {
            Ok(_) => {}
            Err(_) => {
                log::warn!("visited_generator_queue is full");
            }
        }

        result
    }

    /// [`Self::search_basic`] with a visited set the caller owns, for a caller
    /// that runs many searches in a row on one thread: taking a set from the
    /// shared pool and returning it on every search contends across threads.
    pub fn search_basic_with(
        &self,
        query: ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        bitset: Option<Visited>,
        visited_generator: &mut VisitedGenerator,
        storage: &impl VectorStore,
    ) -> Result<(Vec<OrderedNode>, usize)> {
        self.search_inner(
            query,
            k,
            params,
            bitset,
            visited_generator,
            storage,
            self.inner.params.prefetch_distance,
        )
    }

    /// Like [Self::search_basic] but the bottom level runs
    /// [beam_search_acorn], which only scores mask-passing nodes.
    ///
    /// Also returns the number of distances computed.
    pub fn search_acorn(
        &self,
        query: ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        bitset: &Visited,
        storage: &impl VectorStore,
    ) -> Result<(Vec<OrderedNode>, usize)> {
        let mut visited_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(storage.len()));
        let mut expanded_generator = self
            .inner
            .visited_generator_queue
            .pop()
            .unwrap_or_else(|| VisitedGenerator::new(storage.len()));

        let result = self.search_acorn_inner(
            query,
            k,
            params,
            bitset,
            &mut visited_generator,
            &mut expanded_generator,
            storage,
            self.inner.params.prefetch_distance,
        );

        // if the queue is full, we just don't push it back, so ignore the error here
        let _ = self.inner.visited_generator_queue.push(visited_generator);
        let _ = self.inner.visited_generator_queue.push(expanded_generator);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn search_acorn_inner(
        &self,
        query: ArrayRef,
        k: usize,
        params: &HnswQueryParams,
        bitset: &Visited,
        visited_generator: &mut VisitedGenerator,
        expanded_generator: &mut VisitedGenerator,
        storage: &impl VectorStore,
        prefetch_distance: Option<usize>,
    ) -> Result<(Vec<OrderedNode>, usize)> {
        self.ensure_storage_covers_graph(storage)?;
        let dist_calc = params.dist_calculator(storage, query);
        let entry = self.inner.entry_point;
        let ep = OrderedNode::new(entry, dist_calc.distance(entry).into());

        let (result, comparisons) = match &self.inner.graph {
            HnswGraph::Built(nodes) => {
                let nodes = nodes.as_slice();
                self.run_search_acorn(
                    ep,
                    params,
                    bitset,
                    visited_generator,
                    expanded_generator,
                    storage.len(),
                    prefetch_distance,
                    &dist_calc,
                    |level| ImmutableHnswLevelView::new(level, nodes),
                    ImmutableHnswBottomView::new(nodes),
                )
            }
            HnswGraph::Loaded(graph) => {
                let graph = graph.as_ref();
                self.run_search_acorn(
                    ep,
                    params,
                    bitset,
                    visited_generator,
                    expanded_generator,
                    storage.len(),
                    prefetch_distance,
                    &dist_calc,
                    |level| LoadedHnswLevelView::new(level, graph),
                    LoadedHnswBottomView::new(graph),
                )
            }
        };
        // the entry point distance is computed above, outside the traversal
        Ok((result.into_iter().take(k).collect(), comparisons + 1))
    }

    /// [Self::run_search] for the ACORN traversal: same level descent, but
    /// the bottom level runs [beam_search_acorn].
    #[allow(clippy::too_many_arguments)]
    fn run_search_acorn<L, B>(
        &self,
        ep: OrderedNode,
        params: &HnswQueryParams,
        bitset: &Visited,
        visited_generator: &mut VisitedGenerator,
        expanded_generator: &mut VisitedGenerator,
        storage_len: usize,
        prefetch_distance: Option<usize>,
        dist_calc: &impl DistCalculator,
        make_level: impl Fn(u16) -> L,
        bottom: B,
    ) -> (Vec<OrderedNode>, usize)
    where
        L: BorrowingGraph,
        B: BorrowingGraph,
    {
        // Same level descent as [Self::run_search]: greedy stops at level 1
        // (see the comment there); level 0 is left to the beam below.
        let mut ep = ep;
        let mut comparisons = 0;
        for level in (1..self.max_level()).rev() {
            let cur_level = make_level(level);
            let (next, level_comparisons) = greedy_search_borrowed(
                &cur_level,
                ep,
                dist_calc,
                self.inner.params.prefetch_distance,
            );
            ep = next;
            comparisons += level_comparisons;
        }
        let mut visited = visited_generator.generate(storage_len);
        let mut expanded = expanded_generator.generate(storage_len);
        let (results, beam_comparisons) = beam_search_acorn(
            &bottom,
            &ep,
            params,
            dist_calc,
            bitset,
            prefetch_distance,
            &mut visited,
            &mut expanded,
        );
        (results, comparisons + beam_comparisons)
    }

    #[instrument(level = "debug", skip(self, storage, query, prefilter_bitset))]
    fn flat_search(
        &self,
        storage: &impl VectorStore,
        query: ArrayRef,
        k: usize,
        prefilter_bitset: Visited,
        params: &HnswQueryParams,
    ) -> (Vec<OrderedNode>, usize) {
        // every set bit gets exactly one distance on both branches below
        let comparisons = prefilter_bitset.count_ones();

        let dist_calc = params.dist_calculator(storage, query);
        let in_range = range_filter(params, &dist_calc);
        let mut heap = BinaryHeap::<OrderedNode>::with_capacity(k.min(comparisons));

        match self.inner.params.prefetch_distance {
            Some(ahead) if ahead > 0 => {
                let mut ids_iter = prefilter_bitset.iter_ones().map(|i| i as u32);
                let mut buffer = VecDeque::with_capacity(ahead + 1);
                for _ in 0..=ahead {
                    if let Some(id) = ids_iter.next() {
                        buffer.push_back(id);
                    } else {
                        break;
                    }
                }

                while let Some(node_id) = buffer.pop_front() {
                    if let Some(&prefetch_id) = buffer.get(ahead - 1) {
                        dist_calc.prefetch(prefetch_id);
                    }
                    if let Some(next) = ids_iter.next() {
                        buffer.push_back(next);
                    }

                    let dist: OrderedFloat = dist_calc.distance(node_id).into();
                    if !in_range(node_id, dist) {
                        continue;
                    }
                    if heap.len() < k {
                        heap.push((dist, node_id).into());
                    } else if dist < heap.peek().unwrap().dist {
                        heap.pop();
                        heap.push((dist, node_id).into());
                    }
                }
            }
            _ => {
                for node_id in prefilter_bitset.iter_ones().map(|i| i as u32) {
                    let dist: OrderedFloat = dist_calc.distance(node_id).into();
                    if !in_range(node_id, dist) {
                        continue;
                    }
                    if heap.len() < k {
                        heap.push((dist, node_id).into());
                    } else if dist < heap.peek().unwrap().dist {
                        heap.pop();
                        heap.push((dist, node_id).into());
                    }
                }
            }
        };
        (heap.into_sorted_vec(), comparisons)
    }

    /// Returns the metadata of this [`HNSW`].
    pub fn metadata(&self) -> HnswMetadata {
        // Version-1 readers use params.max_level as the number of level
        // batches and index them directly. Preserve that configured shape,
        // padding levels above the sampled graph height with empty ranges.
        let configured_levels = self.inner.params.max_level as usize;
        let mut level_offsets = Vec::with_capacity(configured_levels + 1);
        let mut offset = 0;
        level_offsets.push(0);
        for level in 0..configured_levels {
            let level_count = self.inner.level_count.get(level).copied().unwrap_or(0);
            offset += level_count;
            level_offsets.push(offset);
        }

        HnswMetadata {
            entry_point: self.inner.entry_point,
            params: self.inner.params.clone(),
            level_offsets,
        }
    }
}

struct HnswBuilder {
    params: HnswBuildParams,

    nodes: Arc<Vec<RwLock<GraphBuilderNode>>>,
    level_count: Vec<AtomicUsize>,

    entry_point: u32,

    visited_generator_queue: Arc<ArrayQueue<VisitedGenerator>>,
}

impl DeepSizeOf for HnswBuilder {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.params.deep_size_of_children(context)
            + self.nodes.deep_size_of_children(context)
            + self.level_count.deep_size_of_children(context)
        // Skipping the visited_generator_queue
    }
}

impl HnswBuilder {
    fn finish(self) -> HNSW {
        let nodes: Vec<GraphBuilderNode> = match Arc::try_unwrap(self.nodes) {
            Ok(nodes) => nodes
                .into_iter()
                .map(|node| node.into_inner().expect("builder lock poisoned"))
                .collect(),
            Err(nodes) => nodes
                .iter()
                .map(|node| node.read().expect("builder lock poisoned").clone())
                .collect(),
        };

        let actual_levels = nodes
            .get(self.entry_point as usize)
            .map(|node| node.level_neighbors.len())
            .unwrap_or(0);
        let level_count = self
            .level_count
            .into_iter()
            .take(actual_levels)
            .map(|count| count.load(Ordering::Relaxed))
            .collect();

        HNSW {
            inner: Arc::new(HnswCore {
                params: self.params,
                graph: HnswGraph::Built(Arc::new(nodes)),
                level_count,
                entry_point: self.entry_point,
                visited_generator_queue: self.visited_generator_queue,
            }),
        }
    }

    /// Create a new [`HNSWBuilder`] with prepared params and in memory vector storage.
    pub fn with_params(params: HnswBuildParams, storage: &impl VectorStore) -> Self {
        let len = storage.len();
        let max_level = params.max_level;

        let level_count = (0..max_level)
            .map(|_| AtomicUsize::new(0))
            .collect::<Vec<_>>();

        let visited_generator_queue = Arc::new(ArrayQueue::new(get_num_compute_intensive_cpus()));
        for _ in 0..get_num_compute_intensive_cpus() {
            visited_generator_queue
                .push(VisitedGenerator::new(0))
                .unwrap();
        }
        let mut builder = Self {
            params,
            nodes: Arc::new(Vec::new()),
            level_count,
            entry_point: 0,
            visited_generator_queue,
        };

        if storage.is_empty() {
            return builder;
        }

        let mut nodes = Vec::with_capacity(len);
        let mut level_rng = SmallRng::seed_from_u64(HNSW_LEVEL_RNG_SEED);
        let mut highest_level = 0;
        for i in 0..len {
            let target_level = random_level_with(&builder.params, &mut level_rng);
            if target_level > highest_level {
                highest_level = target_level;
                builder.entry_point = i as u32;
            }
            nodes.push(RwLock::new(GraphBuilderNode::new(
                i as u32,
                target_level as usize + 1,
            )));
        }
        builder.nodes = Arc::new(nodes);

        builder
    }

    /// Insert one node.
    fn insert(
        &self,
        node: u32,
        visited_generator: &mut VisitedGenerator,
        storage: &impl VectorStore,
    ) {
        let nodes = &self.nodes;
        let target_level = nodes[node as usize].read().unwrap().level_neighbors.len() as u16 - 1;
        let entry_level = nodes[self.entry_point as usize]
            .read()
            .unwrap()
            .level_neighbors
            .len() as u16
            - 1;
        let dist_calc = storage.dist_calculator_from_id(node);
        let mut ep = OrderedNode::new(
            self.entry_point,
            dist_calc.distance(self.entry_point).into(),
        );

        //
        // Search for entry point in paper.
        // ```
        //   for l_c in (L..l+1) {
        //     W = Search-Layer(q, ep, ef=1, l_c)
        //    ep = Select-Neighbors(W, 1)
        //  }
        // ```
        for level in (target_level + 1..=entry_level).rev() {
            let cur_level = HnswLevelView::new(level, nodes);
            ep = greedy_search(&cur_level, ep, &dist_calc, self.params.prefetch_distance).0;
        }

        let mut pruned_neighbors_per_level: Vec<Vec<_>> =
            vec![Vec::new(); (target_level + 1) as usize];
        {
            let mut current_node = nodes[node as usize].write().unwrap();
            for level in (0..=target_level).rev() {
                self.level_count[level as usize].fetch_add(1, Ordering::Relaxed);

                let neighbors = self.search_level(&ep, level, &dist_calc, nodes, visited_generator);
                for neighbor in &neighbors {
                    current_node.add_neighbor(neighbor.id, neighbor.dist, level);
                }
                // Algorithm 1 selects M neighbors for the new node. Mmax0 is
                // reserved for reciprocal edges on existing level-0 nodes.
                self.prune(storage, &mut current_node, level, self.params.m);
                pruned_neighbors_per_level[level as usize]
                    .clone_from(&current_node.level_neighbors_ranked[level as usize]);

                ep = neighbors[0].clone();
            }
        }
        for (level, pruned_neighbors) in pruned_neighbors_per_level.iter().enumerate() {
            let level = level as u16;
            let reciprocal_limit = if level == 0 {
                self.params.m * 2
            } else {
                self.params.m
            };
            for selected_edge in pruned_neighbors {
                // Algorithm 1 adds the reciprocal candidate before applying
                // SELECT-NEIGHBORS. A distance-only cutoff would incorrectly
                // discard farther candidates that improve directional diversity.
                let mut chosen_node = nodes[selected_edge.id as usize].write().unwrap();
                chosen_node.add_neighbor(node, selected_edge.dist, level);
                self.prune(storage, &mut chosen_node, level, reciprocal_limit);
            }
        }
    }

    fn search_level(
        &self,
        ep: &OrderedNode,
        level: u16,
        dist_calc: &impl DistCalculator,
        nodes: &[RwLock<GraphBuilderNode>],
        visited_generator: &mut VisitedGenerator,
    ) -> Vec<OrderedNode> {
        let cur_level = HnswLevelView::new(level, nodes);
        let mut visited = visited_generator.generate(nodes.len());
        beam_search(
            &cur_level,
            ep,
            &HnswQueryParams {
                ef: self.params.ef_construction,
                lower_bound: None,
                upper_bound: None,
                dist_q_c: 0.0,
                use_acorn: false,
                rq_graph_scoring: Default::default(),
            },
            dist_calc,
            None,
            self.params.prefetch_distance,
            &mut visited,
        )
        .0
    }

    /// Give every node an inbound path from the entry point on level 0.
    ///
    /// See [`connect_stranded_level0`]. Called after the parallel insert.
    /// Remap repair calls that function on the repaired level-0 edges.
    fn connect_stranded_nodes(&self, storage: &impl VectorStore) {
        let mut level0 = BuilderLevel0 {
            nodes: self.nodes.as_slice(),
        };
        connect_stranded_level0(
            &mut level0,
            self.entry_point,
            self.params.ef_construction,
            storage,
        );
    }

    fn prune(
        &self,
        storage: &impl VectorStore,
        builder_node: &mut GraphBuilderNode,
        level: u16,
        max_connections: usize,
    ) {
        let neighbors_ranked = &mut builder_node.level_neighbors_ranked[level as usize];
        if neighbors_ranked.len() <= max_connections {
            builder_node.update_from_ranked_neighbors(level);
            return;
        }

        let level_neighbors = std::mem::take(neighbors_ranked);
        *neighbors_ranked =
            select_neighbors_heuristic_owned(storage, level_neighbors, max_connections);
        builder_node.update_from_ranked_neighbors(level);
    }
}

/// Level-0 graph [`connect_stranded_level0`] reads and extends.
///
/// `neighbors` returns the list search walks. `ranked` returns those edges
/// with distances. `link` appends one edge and does not drop a neighbor.
pub(crate) trait Level0Links {
    fn len(&self) -> usize;
    fn neighbors(&self, id: u32) -> Arc<Vec<u32>>;
    fn ranked(&self, id: u32) -> Vec<OrderedNode>;
    fn link(&mut self, anchor: OrderedNode, node: u32);
}

pub(crate) struct BuilderLevel0<'a> {
    pub(crate) nodes: &'a [RwLock<GraphBuilderNode>],
}

impl Level0Links for BuilderLevel0<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, id: u32) -> Arc<Vec<u32>> {
        self.nodes[id as usize].read().unwrap().level_neighbors[0].clone()
    }

    fn ranked(&self, id: u32) -> Vec<OrderedNode> {
        self.nodes[id as usize]
            .read()
            .unwrap()
            .level_neighbors_ranked[0]
            .clone()
    }

    fn link(&mut self, anchor: OrderedNode, node: u32) {
        let mut anchor_node = self.nodes[anchor.id as usize].write().unwrap();
        anchor_node.add_neighbor(node, anchor.dist, 0);
        anchor_node.update_from_ranked_neighbors(0);
    }
}

/// Give every node an inbound path from the entry point on level 0.
///
/// A query only ever enumerates level 0, so a node without a level-0 path
/// from the entry point can never be returned by a graph traversal.
/// Parallel insertion cannot rule that out: a node picks its neighbors
/// from the graph it searched, and by the time its reciprocal edges are
/// written those neighbors may have filled up with closer nodes and pruned
/// it straight back out, leaving it with no inbound edge at all. A node
/// inserted while the graph was still nearly empty is the usual victim:
/// its only neighbors are the first few hubs, and hubs fill up first.
/// Nothing inserted afterwards can rediscover such a node, since discovery
/// only happens by traversal. Remap repair can open the same hole when it
/// trims a reciprocal edge that was a node's only inbound link.
///
/// The level-0 graph is walked once from the entry point, and every stranded
/// node is linked from a reachable node near it. The work is bounded
/// explicitly, because degenerate data (many identical vectors) can strand
/// most of the graph and an unbounded per-node search would then cost more
/// than the build itself:
///
/// - The audit and the bookkeeping are `O(N + E)`: a stranded node is
///   anchored on its nearest reachable out-neighbor, and a node whose
///   out-neighbors are all stranded waits until one of them is linked.
/// - The anchor is refined by a greedy walk over reachable nodes of at
///   most `ef_construction` hops, so a node costs at most
///   `ef_construction * 2 * m` distance computations.
/// - Every node anchors at most one stranded node, so a level-0 list never
///   exceeds `2 * m + 1`. Once the candidates near a node are all taken, it
///   chains onto the most recently linked node instead, which has room by
///   construction.
///
/// The anchor is allowed that one extra edge rather than evicting a
/// neighbor, which could strand that neighbor in turn.
pub(crate) fn connect_stranded_level0<G: Level0Links, S: VectorStore>(
    graph: &mut G,
    entry_point: u32,
    ef_construction: usize,
    storage: &S,
) {
    let n = graph.len();
    let mut reachable = vec![false; n];
    mark_level0_reachable(graph, entry_point, &mut reachable);

    let stranded: Vec<u32> = (0..n as u32)
        .filter(|node| !reachable[*node as usize])
        .collect();
    if stranded.is_empty() {
        return;
    }

    // Stranded nodes keyed by the stranded out-neighbors they wait on.
    let mut waiting_on: HashMap<u32, Vec<u32>> = HashMap::new();
    for &node in &stranded {
        for &neighbor in graph.neighbors(node).iter() {
            if !reachable[neighbor as usize] {
                waiting_on.entry(neighbor).or_default().push(node);
            }
        }
    }

    let mut anchored = vec![false; n];
    // The most recently linked node that has not anchored anything yet.
    let mut chain_tail: Option<u32> = None;
    let mut isolated = Vec::new();
    let mut ready: VecDeque<u32> = stranded.iter().copied().collect();
    while let Some(node) = ready.pop_front() {
        if reachable[node as usize] {
            continue;
        }
        let dist_calc = storage.dist_calculator_from_id(node);
        let mut candidates: Vec<OrderedNode> = graph
            .ranked(node)
            .into_iter()
            .filter(|neighbor| reachable[neighbor.id as usize])
            .collect();
        let Some(nearest) = candidates.iter().min().cloned() else {
            isolated.push(node);
            continue;
        };

        // Walk toward the node over reachable nodes only; the walk is
        // capped so that it cannot degenerate into a graph-wide search.
        let mut closest = nearest.clone();
        for _ in 0..ef_construction {
            let step = graph
                .neighbors(closest.id)
                .iter()
                .filter(|neighbor| reachable[**neighbor as usize])
                .map(|&neighbor| OrderedNode::new(neighbor, dist_calc.distance(neighbor).into()))
                .min();
            match step {
                Some(step) if step.dist < closest.dist => closest = step,
                _ => break,
            }
        }

        candidates.sort_unstable();
        let anchor = std::iter::once(closest)
            .chain(candidates)
            .find(|candidate| !anchored[candidate.id as usize])
            .or_else(|| {
                chain_tail.map(|tail| OrderedNode::new(tail, dist_calc.distance(tail).into()))
            })
            .unwrap_or(nearest);
        graph.link(anchor.clone(), node);
        anchored[anchor.id as usize] = true;
        chain_tail = Some(node);
        for newly_reachable in mark_level0_reachable(graph, node, &mut reachable) {
            if let Some(waiting) = waiting_on.remove(&newly_reachable) {
                ready.extend(waiting);
            }
        }
    }

    // Nodes whose out-edges never lead back to the entry point have no
    // nearby anchor to offer; chain them onto the last linked node.
    for node in isolated {
        if reachable[node as usize] {
            continue;
        }
        let anchor = chain_tail.unwrap_or(entry_point);
        let anchor = OrderedNode::new(anchor, storage.dist_between(anchor, node).into());
        graph.link(anchor.clone(), node);
        anchored[anchor.id as usize] = true;
        chain_tail = Some(node);
        mark_level0_reachable(graph, node, &mut reachable);
    }

    log::debug!(
        "Linked {} HNSW node(s) that had no level-0 path from the entry point",
        stranded.len()
    );
}

/// Marks everything the walk reaches from `start` and returns the nodes that
/// were not reachable before.
fn mark_level0_reachable<G: Level0Links>(
    graph: &G,
    start: u32,
    reachable: &mut [bool],
) -> Vec<u32> {
    let mut newly_reachable = Vec::new();
    if reachable[start as usize] {
        return newly_reachable;
    }
    let mut queue = VecDeque::new();
    reachable[start as usize] = true;
    queue.push_back(start);
    while let Some(current) = queue.pop_front() {
        newly_reachable.push(current);
        for &neighbor in graph.neighbors(current).iter() {
            if !reachable[neighbor as usize] {
                reachable[neighbor as usize] = true;
                queue.push_back(neighbor);
            }
        }
    }
    newly_reachable
}

// View of a level in HNSW graph.
// This is used to iterate over neighbors in a specific level.
pub(crate) struct HnswLevelView<'a> {
    level: u16,
    nodes: &'a [RwLock<GraphBuilderNode>],
}

impl<'a> HnswLevelView<'a> {
    pub fn new(level: u16, nodes: &'a [RwLock<GraphBuilderNode>]) -> Self {
        Self { level, nodes }
    }
}

impl Graph for HnswLevelView<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, key: u32) -> Arc<Vec<u32>> {
        let node = &self.nodes[key as usize];
        node.read().unwrap().level_neighbors[self.level as usize].clone()
    }
}

pub(crate) struct ImmutableHnswLevelView<'a> {
    level: u16,
    nodes: &'a [GraphBuilderNode],
}

impl<'a> ImmutableHnswLevelView<'a> {
    pub fn new(level: u16, nodes: &'a [GraphBuilderNode]) -> Self {
        Self { level, nodes }
    }
}

impl Graph for ImmutableHnswLevelView<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, key: u32) -> Arc<Vec<u32>> {
        self.nodes[key as usize].level_neighbors[self.level as usize].clone()
    }
}

impl BorrowingGraph for ImmutableHnswLevelView<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.nodes[key as usize].level_neighbors[self.level as usize].as_slice()
    }
}

pub(crate) struct ImmutableHnswBottomView<'a> {
    nodes: &'a [GraphBuilderNode],
}

impl<'a> ImmutableHnswBottomView<'a> {
    pub fn new(nodes: &'a [GraphBuilderNode]) -> Self {
        Self { nodes }
    }
}

impl Graph for ImmutableHnswBottomView<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, key: u32) -> Arc<Vec<u32>> {
        self.nodes[key as usize].bottom_neighbors.clone()
    }
}

impl BorrowingGraph for ImmutableHnswBottomView<'_> {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.nodes[key as usize].bottom_neighbors.as_slice()
    }
}

/// Per-level node-id -> row-index lookup for a disk-loaded HNSW graph.
enum LevelLookup {
    /// `row == node id`. Used only for level 0, where [`HNSW::to_batch`]
    /// writes every node once in ascending `__vector_id` (== node id) order,
    /// so the level-0 slice is exactly `[0, N)` with `row == id`.
    Dense,
    /// Upper level: an explicit `node_id -> row` map built from the level's
    /// `__vector_id` column.
    ///
    /// We do *not* assume the column is sorted or that the slice is aligned
    /// to a true level boundary. Indices written before issue #5156 was fixed
    /// omitted the entry point from every upper-level count, so their slices
    /// start progressively earlier than the true boundaries. Keying by the
    /// `__vector_id` value -- exactly what the old per-node `load` did --
    /// preserves their behavior bit-for-bit. Upper levels shrink
    /// geometrically, so this map stays tiny.
    Sparse(HashMap<u32, u32>),
}

/// Drop neighbor ids that name no node in this graph.
///
/// A writer that read adjacency live while snapshotting a node count could
/// persist edges past its own node count, and those indices are already on
/// disk. Traversal scores a neighbor id before it is ever looked up as a node,
/// so a guard at the lookup is too late -- the id has to be gone before search
/// begins.
///
/// Returns the original array untouched when every id is in domain, which is
/// the only case that matters for cost: the ids stay zero-copy views of the
/// loaded batch and nothing is allocated. `to_batch()` still returns the
/// retained batch verbatim, so a filtered edge is dropped for this reader
/// without rewriting what is on disk.
fn neighbors_within_domain(neighbors: &ListArray, node_count: usize) -> (ListArray, usize) {
    // Ids are `u32` on the wire, so a node count past `u32::MAX` cannot be
    // addressed by one; clamping keeps every id in domain rather than wrapping.
    let node_count = u32::try_from(node_count).unwrap_or(u32::MAX);
    let values = neighbors.values().as_primitive::<UInt32Type>();
    // Each level is a slice of the concatenated batch and `values()` hands back
    // the whole child array regardless, so bound the scan to this array's own
    // offset window. Scanning all of it would count another level's ids, put a
    // clean level on the rebuild path, and report a count that is not this
    // level's.
    let offsets = neighbors.offsets();
    let start = offsets[0] as usize;
    let end = offsets[offsets.len() - 1] as usize;
    let raw_values = values.values();
    let dropped = raw_values[start..end]
        .iter()
        .filter(|&&id| id >= node_count)
        .count();
    if dropped == 0 {
        return (neighbors.clone(), 0);
    }

    let has_nulls = neighbors.null_count() > 0;
    let mut builder = if has_nulls {
        ListBuilder::with_capacity(UInt32Builder::new(), neighbors.len())
    } else {
        let kept_cap = (end - start).saturating_sub(dropped);
        ListBuilder::with_capacity(UInt32Builder::with_capacity(kept_cap), neighbors.len())
    };
    for row in 0..neighbors.len() {
        if has_nulls && neighbors.is_null(row) {
            builder.append_null();
            continue;
        }
        let row_start = offsets[row] as usize;
        let row_end = offsets[row + 1] as usize;
        let values_builder = builder.values();
        for &id in &raw_values[row_start..row_end] {
            if id < node_count {
                values_builder.append_value(id);
            }
        }
        builder.append(true);
    }
    (builder.finish(), dropped)
}

/// A search-only HNSW graph backed directly by the Arrow buffers of the
/// on-disk `RecordBatch`.
///
/// Loading performs no per-node reconstruction: neighbor adjacency is served
/// as `&[u32]` slices straight out of the `__neighbors` `ListArray` value
/// buffer (zero copy). The full `batch` is retained so [`HNSW::to_batch`] is a
/// near-free passthrough -- required, because the IVF partition cache
/// re-serializes loaded indices through `to_batch()`
/// (`lance/src/index/vector/ivf/partition_serde.rs`) -- and so a future
/// zero-copy `CacheCodec` (#6745) can write/read it through
/// `lance_arrow::ipc` without rebuilding the graph.
struct LoadedHnswGraph {
    /// The full loaded batch (all levels concatenated, level 0 first),
    /// retained verbatim for `to_batch()` and #6745.
    batch: RecordBatch,
    /// Per-level `__neighbors` `List<UInt32>`, zero-copy slices of `batch`.
    level_neighbors: Vec<ListArray>,
    /// Per-level node-id -> row lookup (see [`LevelLookup`]).
    level_lookup: Vec<LevelLookup>,
    /// Number of nodes present at each level (`level_count[0]` == total).
    level_count: Vec<usize>,
    /// Bytes in `level_neighbors` that are *not* views into `batch`, from a
    /// level rebuilt to drop out-of-domain ids. Zero for a clean index, which
    /// keeps every level zero-copy.
    owned_neighbor_bytes: usize,
}

impl DeepSizeOf for LoadedHnswGraph {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        // `level_neighbors` are zero-copy views into `batch`, so counting
        // `batch` alone avoids double counting (mirrors
        // `vector/flat/storage.rs`). The upper-level `level_lookup` maps are
        // sized to the geometrically-shrinking node counts above level 0 --
        // negligible next to the batch and not separately accounted here.
        //
        // A level rebuilt to drop out-of-domain ids owns its buffers instead,
        // so those bytes are counted on top: they are real and the cache sizes
        // itself from this number.
        self.batch.get_array_memory_size() + self.owned_neighbor_bytes
    }
}

impl LoadedHnswGraph {
    /// Borrow the neighbor ids of `key` at `level` directly from the Arrow
    /// `ListArray` value buffer -- no allocation, no copy.
    #[inline]
    fn neighbors_at(&self, level: usize, key: u32) -> &[u32] {
        let row = match &self.level_lookup[level] {
            // `Dense` means row == id, so an id at or beyond the level's row
            // count addresses nothing. The writers now bound what they emit to
            // the prefix they publish, but indices written before that are
            // already on disk, and following such an edge panicked the search
            // instead of degrading it. Treat it exactly like an absent node: no
            // neighbors, so greedy search stays put and descends, losing one
            // edge rather than the whole query.
            LevelLookup::Dense if key as usize >= self.level_count[level] => return &[],
            LevelLookup::Dense => key as usize,
            LevelLookup::Sparse(id_to_row) => match id_to_row.get(&key) {
                Some(&row) => row as usize,
                // The node is absent at this level -- e.g. an empty upper
                // level the search descends through, or a node that only
                // exists at lower levels. Mirror the old representation
                // (`level_neighbors[level]` defaulted to empty): no
                // neighbors here, so greedy search stays put and descends.
                None => return &[],
            },
        };
        let list = &self.level_neighbors[level];
        let offsets = list.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        // The `__neighbors` list child is `UInt32` per `HNSW::schema()`.
        // Validity bitmap is ignored on purpose: `to_batch` never writes null
        // neighbor lists, matching the previous `.unwrap()`-based load.
        let values = list.values().as_primitive::<UInt32Type>();
        &values.values()[start..end]
    }
}

/// Per-level search view over a disk-loaded [`LoadedHnswGraph`].
pub(crate) struct LoadedHnswLevelView<'a> {
    level: usize,
    graph: &'a LoadedHnswGraph,
}

impl<'a> LoadedHnswLevelView<'a> {
    fn new(level: u16, graph: &'a LoadedHnswGraph) -> Self {
        Self {
            level: level as usize,
            graph,
        }
    }
}

impl Graph for LoadedHnswLevelView<'_> {
    fn len(&self) -> usize {
        // Mirrors `ImmutableHnswLevelView::len` (total node count).
        self.graph.level_count[0]
    }

    fn neighbors(&self, key: u32) -> Arc<Vec<u32>> {
        // Non-hot fallback: HNSW search goes through `BorrowingGraph`. Kept
        // only so the `Graph` trait / legacy `greedy_search` need no
        // special-casing for loaded graphs.
        Arc::new(self.graph.neighbors_at(self.level, key).to_vec())
    }
}

impl BorrowingGraph for LoadedHnswLevelView<'_> {
    fn len(&self) -> usize {
        self.graph.level_count[0]
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.graph.neighbors_at(self.level, key)
    }
}

/// Bottom-level (level 0) search view over a disk-loaded [`LoadedHnswGraph`].
pub(crate) struct LoadedHnswBottomView<'a> {
    graph: &'a LoadedHnswGraph,
}

impl<'a> LoadedHnswBottomView<'a> {
    fn new(graph: &'a LoadedHnswGraph) -> Self {
        Self { graph }
    }
}

impl Graph for LoadedHnswBottomView<'_> {
    fn len(&self) -> usize {
        self.graph.level_count[0]
    }

    fn neighbors(&self, key: u32) -> Arc<Vec<u32>> {
        Arc::new(self.graph.neighbors_at(0, key).to_vec())
    }
}

impl BorrowingGraph for LoadedHnswBottomView<'_> {
    fn len(&self) -> usize {
        self.graph.level_count[0]
    }

    fn neighbors(&self, key: u32) -> &[u32] {
        self.graph.neighbors_at(0, key)
    }
}

/// The graph backing an [`HNSW`]: either built in memory or disk-loaded.
enum HnswGraph {
    /// Built in memory by the (online) builder / `index_vectors` /
    /// `from_parts`. Mutable-shaped `GraphBuilderNode`s; `to_batch()`
    /// re-encodes from these (it needs the per-node ranked distances).
    Built(Arc<Vec<GraphBuilderNode>>),
    /// Loaded from disk, Arrow-backed, search-only.
    Loaded(Arc<LoadedHnswGraph>),
}

impl DeepSizeOf for HnswGraph {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Built(nodes) => nodes.deep_size_of_children(context),
            Self::Loaded(graph) => graph.deep_size_of_children(context),
        }
    }
}

/// Default beam floor when the graph has at least this many nodes.
pub const DEFAULT_MIN_EF: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct HnswQueryParams {
    pub ef: usize,
    pub lower_bound: Option<f32>,
    pub upper_bound: Option<f32>,
    pub dist_q_c: f32,
    pub use_acorn: bool,
    pub rq_graph_scoring: RqGraphScoring,
}

impl From<&Query> for HnswQueryParams {
    fn from(query: &Query) -> Self {
        Self::from_query(query, query.dist_q_c, DEFAULT_MIN_EF)
    }
}

impl HnswQueryParams {
    fn from_query(query: &Query, dist_q_c: f32, beam_floor: usize) -> Self {
        let k = query
            .k
            .saturating_mul(query.refine_factor.unwrap_or(1) as usize);
        Self {
            ef: query
                .ef
                .unwrap_or_else(|| k.saturating_add(k / 2).max(beam_floor)),
            lower_bound: query.lower_bound,
            upper_bound: query.upper_bound,
            dist_q_c,
            use_acorn: query.approx_mode == ApproxMode::Fast,
            rq_graph_scoring: query.rq_graph_scoring,
        }
    }

    /// Whether the search walks with [`VectorStore::graph_dist_calculator`]
    /// and lets [`VectorStore::rerank`] replace its scores.
    fn reranks(&self) -> bool {
        self.rq_graph_scoring == RqGraphScoring::OneBitRerank
    }

    /// The calculator that scores the nodes a search visits.
    pub(crate) fn dist_calculator<'a, S: VectorStore>(
        &self,
        storage: &'a S,
        query: ArrayRef,
    ) -> S::DistanceCalculator<'a> {
        if self.reranks() {
            storage.graph_dist_calculator(query, self.dist_q_c)
        } else {
            storage.dist_calculator(query, self.dist_q_c)
        }
    }
}

impl IvfSubIndex for HNSW {
    type BuildParams = HnswBuildParams;
    type QueryParams = HnswQueryParams;

    fn clone_for_query(&self) -> Result<Self> {
        Ok(self.clone())
    }

    fn query_params(query: &Query, _query_key: &ArrayRef, dist_q_c: f32) -> Self::QueryParams {
        Self::QueryParams::from_query(query, dist_q_c, DEFAULT_MIN_EF)
    }

    fn partition_query_params(
        &self,
        query: &Query,
        _query_key: &ArrayRef,
        dist_q_c: f32,
    ) -> Self::QueryParams {
        // A graph beam can contain at most one candidate per node. For one-bit
        // reranking, ef also controls the shortlist on the storage scan path,
        // which can include rows beyond the graph.
        let beam_floor = if query.rq_graph_scoring == RqGraphScoring::OneBitRerank {
            DEFAULT_MIN_EF
        } else {
            DEFAULT_MIN_EF.min(self.len())
        };
        Self::QueryParams::from_query(query, dist_q_c, beam_floor)
    }

    fn empty_partition_metadata(build_params: Option<&Self::BuildParams>) -> Option<String> {
        let params = build_params.cloned().unwrap_or_default();
        let max_level = params.max_level;
        let metadata = HnswMetadata {
            entry_point: 0,
            params,
            level_offsets: vec![0; max_level as usize + 1],
        };
        Some(serde_json::to_string(&metadata).expect("valid HnswMetadata always serializes"))
    }

    fn load(data: RecordBatch) -> Result<Self>
    where
        Self: Sized,
    {
        if data.num_rows() == 0 {
            return Ok(Self::empty());
        }

        let hnsw_metadata = data
            .schema_ref()
            .metadata()
            .get(HNSW_METADATA_KEY)
            .ok_or(Error::index(format!("{} not found", HNSW_METADATA_KEY)))?;
        let hnsw_metadata: HnswMetadata = serde_json::from_str(hnsw_metadata).map_err(|e| {
            Error::index(format!(
                "Failed to decode HNSW metadata: {}, json: {}",
                e, hnsw_metadata
            ))
        })?;

        // Slice the concatenated batch into one (zero-copy) view per level.
        let level_batches: Vec<RecordBatch> = hnsw_metadata
            .level_offsets
            .iter()
            .tuple_windows()
            .map(|(start, end)| data.slice(*start, end - start))
            .collect();

        let level_count = level_batches
            .iter()
            .map(|b| b.num_rows())
            .collect::<Vec<_>>();

        // No per-node reconstruction: keep the Arrow adjacency buffers as-is
        // and only build the tiny per-upper-level id->row lookups. The
        // `__distance` column is never materialized here -- search doesn't
        // need it, and `to_batch()` returns the retained `data` verbatim.
        let mut level_neighbors = Vec::with_capacity(level_batches.len());
        let mut level_lookup = Vec::with_capacity(level_batches.len());
        let mut dropped_edges = 0usize;
        let mut owned_neighbor_bytes = 0usize;
        for (level, batch) in level_batches.iter().enumerate() {
            // `.clone()` on an Arrow array bumps a refcount; buffers stay
            // shared with `data` (zero copy).
            let neighbors = batch[NEIGHBORS_COL].as_list::<i32>().clone();
            let (neighbors, dropped) = neighbors_within_domain(&neighbors, level_count[0]);
            if dropped > 0 {
                // Rebuilt, so it no longer borrows `batch`; see `DeepSizeOf`.
                owned_neighbor_bytes += neighbors.get_array_memory_size();
            }
            dropped_edges += dropped;
            let ids = batch[VECTOR_ID_COL].as_primitive::<UInt32Type>();
            if level == 0 {
                // `to_batch` writes every node at level 0 exactly once in
                // ascending `__vector_id` (== node id) order, so the level-0
                // slice is exactly `[0, N)` and the row index *is* the node
                // id. The `Dense` lookup below depends on this: in a release
                // build a violated invariant would silently make search read
                // the wrong neighbor list, so enforce it at load time (not via
                // `debug_assert!`) and reject a malformed or version-
                // incompatible batch.
                if let Some((row, id)) = ids
                    .values()
                    .iter()
                    .enumerate()
                    .find(|&(row, id)| *id != row as u32)
                {
                    return Err(Error::index(format!(
                        "HNSW level-0 __vector_id must equal the row index, but \
                         row {row} has __vector_id {id}; the on-disk batch is \
                         malformed or was written by an incompatible version"
                    )));
                }
                level_lookup.push(LevelLookup::Dense);
            } else {
                // Upper levels: explicit id -> row map. No ordering/alignment
                // assumption (see `LevelLookup::Sparse`). On the rare
                // duplicate id (a misaligned slice can repeat one across a
                // level boundary) the last wins, matching the old load's
                // `nodes[id].level_neighbors[level] = ...` last-write.
                let id_to_row: HashMap<u32, u32> = ids
                    .values()
                    .iter()
                    .enumerate()
                    .map(|(row, id)| (*id, row as u32))
                    .collect();
                level_lookup.push(LevelLookup::Sparse(id_to_row));
            }
            level_neighbors.push(neighbors);
        }

        if dropped_edges > 0 {
            // Dropped, not rejected: an edge to a node this graph does not hold
            // costs one edge, where refusing the batch costs every query over
            // it. The entry point below is refused instead, because search
            // cannot start without it.
            log::warn!(
                "HNSW batch carried {dropped_edges} neighbor id(s) outside its                  {} nodes; dropping them for this reader",
                level_count[0]
            );
        }

        // `entry_point` is read from untrusted metadata and indexes the `Dense`
        // level-0 lookup directly; an out-of-range value would read past the
        // level-0 neighbor buffer during search. Validate it under the same
        // persisted-format invariant as the level-0 ids above.
        let num_nodes = level_count[0];
        if hnsw_metadata.entry_point as usize >= num_nodes {
            return Err(Error::index(format!(
                "HNSW entry_point {} is out of range for a graph with {num_nodes} \
                 nodes; the on-disk batch is malformed or was written by an \
                 incompatible version",
                hnsw_metadata.entry_point
            )));
        }

        let visited_generator_queue =
            Arc::new(ArrayQueue::new(get_num_compute_intensive_cpus() * 2));
        for _ in 0..get_num_compute_intensive_cpus() * 2 {
            visited_generator_queue
                .push(VisitedGenerator::new(0))
                .unwrap();
        }

        let graph = LoadedHnswGraph {
            batch: data,
            level_neighbors,
            level_lookup,
            level_count: level_count.clone(),
            owned_neighbor_bytes,
        };
        let inner = HnswCore {
            params: hnsw_metadata.params,
            graph: HnswGraph::Loaded(Arc::new(graph)),
            level_count,
            entry_point: hnsw_metadata.entry_point,
            visited_generator_queue,
        };

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn name() -> &'static str {
        HNSW_TYPE
    }

    fn metadata_key() -> &'static str {
        "lance:hnsw"
    }

    /// Return the schema of the sub index
    fn schema() -> arrow_schema::SchemaRef {
        arrow_schema::Schema::new(vec![
            VECTOR_ID_FIELD.clone(),
            NEIGHBORS_FIELD.clone(),
            DISTS_FIELD.clone(),
        ])
        .into()
    }

    // `schema()` governs the on-disk index file, and readers older than v8.0.0
    // index the distance column there unconditionally, panicking when it is
    // absent, so it cannot be dropped from what we write. Skipping it on read
    // costs nothing in compatibility and keeps most of the graph bytes off the
    // wire.
    fn read_columns() -> Option<&'static [&'static str]> {
        Some(&[VECTOR_ID_COL, NEIGHBORS_COL])
    }

    fn positional_rows(metadata: &str) -> Result<Option<usize>> {
        // Legacy files may leave an empty partition's metadata blank; such a
        // partition has no graph to realign.
        if metadata.is_empty() {
            return Ok(None);
        }
        let metadata: HnswMetadata = serde_json::from_str(metadata).map_err(|e| {
            Error::index(format!(
                "Failed to decode HNSW metadata: {e}, json: {metadata}"
            ))
        })?;
        Ok(Some(match metadata.level_offsets.as_slice() {
            [start, end, ..] => end.saturating_sub(*start),
            _ => 0,
        }))
    }

    /// Dropping the removed nodes can strand survivors whose every path from
    /// the entry point ran through them; only then is the graph repaired.
    fn remap_positions(
        data: RecordBatch,
        new_ids: &[Option<u32>],
        storage: &impl VectorStore,
    ) -> Result<RecordBatch> {
        remap_graph_connected(&data, new_ids, storage)
    }

    #[instrument(level = "debug", skip(self, query, storage, prefilter, metrics))]
    fn search(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        let schema = VECTOR_RESULT_SCHEMA.clone();
        let results = self.search_nodes(query, k, params, storage, prefilter, metrics)?;

        // need to unique by row ids in case of searching multivector
        let (row_ids, dists): (Vec<_>, Vec<_>) = results
            .into_iter()
            .map(|r| (storage.row_id(r.id), r.dist.0))
            .unique_by(|r| r.0)
            .unzip();
        let row_ids = Arc::new(UInt64Array::from(row_ids));
        let distances = Arc::new(Float32Array::from(dists));

        Ok(RecordBatch::try_new(schema, vec![distances, row_ids])?)
    }

    fn search_with_candidates_with_scratch(
        &self,
        query: ArrayRef,
        candidate_limit: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        partition_id: u32,
        _residual: Option<QueryResidual<'_>>,
        _scratch: &mut QueryScratch,
    ) -> Result<PartitionSearchResult> {
        let results =
            self.search_nodes(query, candidate_limit, params, storage, prefilter, metrics)?;
        let mut candidates = Vec::with_capacity(results.len());
        let mut row_ids = Vec::with_capacity(results.len());
        let mut distances = Vec::with_capacity(results.len());
        for result in results {
            candidates.push(PartitionSearchCandidate {
                partition_id,
                offset_in_partition: result.id,
            });
            row_ids.push(storage.row_id(result.id));
            distances.push(result.dist.0);
        }
        let batch = RecordBatch::try_new(
            VECTOR_RESULT_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )?;
        Ok(PartitionSearchResult { batch, candidates })
    }

    /// Given a vector storage, containing all the data for the IVF partition, build the sub index.
    fn index_vectors(storage: &impl VectorStore, params: Self::BuildParams) -> Result<Self>
    where
        Self: Sized,
    {
        params.validate()?;
        let builder = HnswBuilder::with_params(params, storage);

        log::debug!(
            "Building HNSW graph: num={}, max_levels={}, m={}, ef_construction={}, distance_type:{}",
            storage.len(),
            builder.params.max_level,
            builder.params.m,
            builder.params.ef_construction,
            storage.distance_type(),
        );

        if storage.is_empty() {
            return Ok(builder.finish());
        }

        let len = storage.len();
        let entry_levels = builder.nodes[builder.entry_point as usize]
            .read()
            .unwrap()
            .level_neighbors
            .len();
        for count in builder.level_count.iter().take(entry_levels) {
            count.fetch_add(1, Ordering::Relaxed);
        }
        (0..len)
            .into_par_iter()
            .filter(|node| *node as u32 != builder.entry_point)
            .for_each_init(
                || VisitedGenerator::new(len),
                |visited_generator, node| {
                    builder.insert(node as u32, visited_generator, storage);
                },
            );

        assert_eq!(builder.level_count[0].load(Ordering::Relaxed), len);
        builder.connect_stranded_nodes(storage);
        Ok(builder.finish())
    }

    fn remap(
        &self,
        _mapping: &RowAddrRemap, // we don't need the mapping here because we rebuild the graph from remapped storage
        store: &impl VectorStore,
    ) -> Result<Self> {
        // We can't simply remap the row ids in the graph because the vectors are changed,
        // so the graph needs to be rebuilt.
        Self::index_vectors(store, self.inner.params.clone())
    }

    /// Encode the sub index into a record batch
    fn to_batch(&self) -> Result<RecordBatch> {
        let nodes = match &self.inner.graph {
            HnswGraph::Built(nodes) => nodes,
            HnswGraph::Loaded(graph) => {
                // A loaded graph is already Arrow-backed: return the retained
                // batch verbatim, re-stamped with up-to-date HNSW metadata.
                // The IVF partition cache re-serializes loaded indices through
                // here (`ivf/partition_serde.rs`), so this must round-trip.
                //
                // Merge into (not replace) the existing schema metadata: a
                // disk-loaded batch inherits other keys from the index file
                // schema (e.g. `INDEX_METADATA_SCHEMA_KEY`, `IVF_METADATA_KEY`),
                // and `RecordBatch::with_schema` requires the new metadata to be
                // a superset of the current one. Dropping those keys here makes
                // the new schema a non-superset and fails the round-trip with
                // "target schema is not superset of current schema".
                let metadata = serde_json::to_string(&self.metadata())?;
                let mut schema_metadata = graph.batch.schema_ref().metadata().clone();
                schema_metadata.insert(HNSW_METADATA_KEY.to_string(), metadata);
                let schema = graph
                    .batch
                    .schema()
                    .as_ref()
                    .clone()
                    .with_metadata(schema_metadata);
                return Ok(graph.batch.clone().with_schema(Arc::new(schema))?);
            }
        };

        let max_level = self.max_level() as usize;
        let total_rows: usize = self.inner.level_count.iter().take(max_level).sum();
        let (total_neighbors, total_distances) =
            nodes.iter().fold((0usize, 0usize), |(n_acc, d_acc), node| {
                let levels = node.level_neighbors.len().min(max_level);
                let n: usize = node.level_neighbors[..levels].iter().map(|v| v.len()).sum();
                let d: usize = node.level_neighbors_ranked[..levels]
                    .iter()
                    .map(|v| v.len())
                    .sum();
                (n_acc + n, d_acc + d)
            });

        let mut vector_id_builder = UInt32Builder::with_capacity(total_rows);
        let mut neighbors_builder =
            ListBuilder::with_capacity(UInt32Builder::with_capacity(total_neighbors), total_rows);
        let mut distances_builder = ListBuilder::with_capacity(
            arrow_array::builder::Float32Builder::with_capacity(total_distances),
            total_rows,
        );
        for level in 0..max_level {
            for (id, node) in nodes.iter().enumerate() {
                if level >= node.level_neighbors.len() {
                    continue;
                }
                vector_id_builder.append_value(id as u32);
                neighbors_builder
                    .values()
                    .append_slice(&node.level_neighbors[level]);
                neighbors_builder.append(true);
                let dist_values = distances_builder.values();
                for neighbor in &node.level_neighbors_ranked[level] {
                    dist_values.append_value(neighbor.dist.0);
                }
                distances_builder.append(true);
            }
        }

        let metadata = self.metadata();
        let metadata = serde_json::to_string(&metadata)?;
        let schema = Self::schema()
            .as_ref()
            .clone()
            .with_metadata(HashMap::from_iter(vec![(
                HNSW_METADATA_KEY.to_string(),
                metadata,
            )]));
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(vector_id_builder.finish()),
                Arc::new(neighbors_builder.finish()),
                Arc::new(distances_builder.finish()),
            ],
        )?;
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow::array::{ListBuilder, UInt32Builder};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, UInt32Type, UInt64Type};
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, ListArray, RecordBatch, UInt8Array,
        UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::utils::address::RowAddress;
    use lance_core::{Error, Result, deepsize::DeepSizeOf};
    use lance_derive::async_trait;
    use lance_file::versions::v1::{
        reader::FileReader as V1FileReader,
        writer::{FileWriter as V1FileWriter, FileWriterOptions as V1FileWriterOptions},
    };
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use lance_linalg::distance::DistanceType;
    use lance_select::{PreparedRowAddrMask, RowAddrMask, RowAddrTreeMap};
    use lance_table::format::SelfDescribingFileReader;
    use lance_table::io::manifest::ManifestDescribing;
    use lance_testing::datagen::{generate_random_array, generate_random_array_with_seed};
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use rstest::rstest;

    use super::{
        FilteredSearch, HNSW_LEVEL_RNG_SEED, HNSW_METADATA_KEY, HnswBuilder, HnswGraph,
        ImmutableHnswBottomView, ImmutableHnswLevelView, MIN_HNSW_M, build_prefilter_bitset,
        filtered_search_strategy, neighbors_within_domain, random_level_with,
    };
    use crate::metrics::{LocalMetricsCollector, NoOpMetricsCollector};
    use crate::prefilter::{NoFilter, PreFilter, sample_blocked_share};
    use crate::vector::Query;
    use crate::vector::graph::builder::GraphBuilderNode;
    use crate::vector::quantizer::QuantizerStorage;
    use crate::vector::sq::storage::ScalarQuantizationStorage;
    use crate::vector::storage::{DistCalculator, QueryScratch, VectorStore};
    use crate::vector::v3::subindex::IvfSubIndex;
    use crate::vector::{
        flat::{
            index::FlatMetadata,
            storage::{FlatBinStorage, FlatFloatDistanceCalc, FlatFloatStorage},
        },
        graph::{DISTS_FIELD, NEIGHBORS_FIELD, OrderedNode, VisitedGenerator},
        hnsw::{
            HNSW, HnswMetadata, VECTOR_ID_FIELD,
            builder::{DEFAULT_MIN_EF, HnswBuildParams, HnswQueryParams},
        },
    };

    fn with_hnsw_metadata(batch: &RecordBatch, hnsw_metadata: HnswMetadata) -> RecordBatch {
        let mut metadata = batch.schema_ref().metadata().clone();
        metadata.insert(
            HNSW_METADATA_KEY.to_string(),
            serde_json::to_string(&hnsw_metadata).unwrap(),
        );
        let schema = batch.schema().as_ref().clone().with_metadata(metadata);
        RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap()
    }

    struct MaskPreFilter {
        mask: Arc<RowAddrMask>,
        deletions_only: bool,
        row_id_scans: AtomicUsize,
        prepared: Option<Arc<PreparedRowAddrMask>>,
    }

    #[async_trait]
    impl PreFilter for MaskPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<RowAddrMask> {
            self.mask.clone()
        }

        fn deletions_only(&self) -> bool {
            self.deletions_only
        }

        fn is_mask_equivalent(&self) -> bool {
            true
        }

        fn prepared_mask(&self) -> Option<Arc<PreparedRowAddrMask>> {
            self.prepared.clone()
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.row_id_scans.fetch_add(1, Ordering::Relaxed);
            self.mask.selected_indices(row_ids)
        }
    }

    struct LegacyPreFilter {
        mask: Arc<RowAddrMask>,
    }

    #[async_trait]
    impl PreFilter for LegacyPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<RowAddrMask> {
            // Custom hooks may enforce restrictions beyond their exposed mask.
            Arc::new(RowAddrMask::all_rows())
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.mask.selected_indices(row_ids)
        }
    }

    fn prefilter_test_storage(row_ids: Vec<u64>) -> FlatFloatStorage {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0; row_ids.len()]),
            1,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                lance_core::ROW_ID,
                Arc::new(UInt64Array::from(row_ids)) as ArrayRef,
            ),
            ("flat", Arc::new(vectors) as ArrayRef),
        ])
        .unwrap();
        FlatFloatStorage::try_from_batch(batch, &FlatMetadata { dim: 1 }, DistanceType::L2, None)
            .unwrap()
    }

    #[rstest]
    #[case::empty(vec![], vec![], false, vec![])]
    #[case::all((0..8).collect(), (0..8).collect(), false, (0..8).collect())]
    #[case::none((0..8).collect(), vec![], false, vec![])]
    #[case::prefix((0..8).collect(), vec![0, 1, 2], false, vec![0, 1, 2])]
    #[case::suffix((0..8).collect(), vec![5, 6, 7], false, vec![5, 6, 7])]
    #[case::middle_gap(
        (0..8).collect(), vec![0, 1, 2, 4, 5, 6, 7], false, vec![0, 1, 2, 4, 5, 6, 7]
    )]
    #[case::last_rejected((0..8).collect(), (0..7).collect(), false, (0..7).collect())]
    #[case::holes((0..8).collect(), vec![1, 3, 5], false, vec![1, 3, 5])]
    #[case::block_list((0..8).collect(), vec![2, 4], true, vec![0, 1, 3, 5, 6, 7])]
    #[case::duplicate_unordered(vec![7, 2, 7, 3, 2, 9], vec![2, 7], false, vec![0, 1, 2, 4])]
    #[case::duplicate_all(vec![7, 2, 7, 3], vec![2, 3, 7], false, vec![0, 1, 2, 3])]
    #[case::equal_mask_cardinality(
        (0..8).collect(), vec![0, 1, 2, 3, 4, 5, 6, 99], false, (0..7).collect()
    )]
    #[case::noncontiguous_fragments(
        vec![
            u64::from(RowAddress::new_from_parts(7, 5)),
            u64::from(RowAddress::new_from_parts(1, 9)),
            u64::from(RowAddress::new_from_parts(17, 2)),
            u64::from(RowAddress::new_from_parts(7, 5)),
        ],
        vec![
            u64::from(RowAddress::new_from_parts(1, 9)),
            u64::from(RowAddress::new_from_parts(7, 5)),
        ],
        false,
        vec![0, 1, 3]
    )]
    fn test_fused_prefilter_positions(
        #[case] row_ids: Vec<u64>,
        #[case] mask_rows: Vec<u64>,
        #[case] is_block_list: bool,
        #[case] expected: Vec<u64>,
    ) {
        let storage = prefilter_test_storage(row_ids);
        let rows = RowAddrTreeMap::from_iter(mask_rows);
        let mask = Arc::new(if is_block_list {
            RowAddrMask::from_block(rows)
        } else {
            RowAddrMask::from_allowed(rows)
        });
        let fused = MaskPreFilter {
            mask: mask.clone(),
            deletions_only: false,
            row_id_scans: AtomicUsize::new(0),
            prepared: None,
        };
        let legacy = LegacyPreFilter { mask };
        assert!(fused.is_mask_equivalent());
        assert!(!legacy.is_mask_equivalent());
        assert_eq!(legacy.filter_row_ids(Box::new(storage.row_ids())), expected);

        for filter in [&fused as &dyn PreFilter, &legacy as &dyn PreFilter] {
            let mut generator = VisitedGenerator::new(0);
            for _ in 0..2 {
                {
                    let bitset = build_prefilter_bitset(&storage, filter, &mut generator);
                    assert_eq!(bitset.is_none(), expected.len() == storage.len());
                    if let Some(bitset) = bitset {
                        assert_eq!(bitset.count_ones(), expected.len());
                        assert_eq!(
                            bitset
                                .iter_ones()
                                .map(|position| position as u64)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        for position in 0..storage.len() {
                            assert_eq!(
                                bitset.contains(position as u32),
                                expected.contains(&(position as u64))
                            );
                        }
                    }
                }
                let clean = generator.generate(storage.len());
                assert_eq!(clean.count_ones(), 0);
                assert!((0..storage.len()).all(|position| !clean.contains(position as u32)));
            }
        }
    }

    #[test]
    fn prepared_membership_reaches_hnsw_bitset_once() {
        struct Filter {
            mask: Arc<RowAddrMask>,
            view: Arc<lance_select::PreparedRowAddrMask>,
            lookups: std::sync::atomic::AtomicUsize,
        }
        #[async_trait]
        impl PreFilter for Filter {
            async fn wait_for_ready(&self) -> Result<()> {
                Ok(())
            }
            fn is_empty(&self) -> bool {
                false
            }
            fn mask(&self) -> Arc<RowAddrMask> {
                self.mask.clone()
            }
            fn is_mask_equivalent(&self) -> bool {
                true
            }
            fn prepared_mask(&self) -> Option<Arc<lance_select::PreparedRowAddrMask>> {
                self.lookups.fetch_add(1, Ordering::SeqCst);
                Some(self.view.clone())
            }
            fn filter_row_ids<'a>(
                &self,
                _rows: Box<dyn Iterator<Item = &'a u64> + 'a>,
            ) -> Vec<u64> {
                panic!("the prepared HNSW consumer must not use the legacy selection hook")
            }
        }
        let rows: Vec<u64> = (0..32)
            .flat_map(|key| {
                (0..128).map(move |offset| u64::from(RowAddress::new_from_parts(key, offset)))
            })
            .collect();
        let storage = prefilter_test_storage(rows.clone());
        let mask = Arc::new(RowAddrMask::from_allowed(
            rows.iter()
                .copied()
                .filter(|row| (*row as u32) < 64)
                .collect(),
        ));
        let view = Arc::new(
            lance_select::PreparedRowAddrMask::try_new(mask.clone(), [rows.len()]).unwrap(),
        );
        let expected = mask.selected_indices(rows.iter());
        let filter = Filter {
            mask,
            view,
            lookups: std::sync::atomic::AtomicUsize::new(0),
        };
        let mut generator = VisitedGenerator::new(0);
        let bits = build_prefilter_bitset(&storage, &filter, &mut generator).unwrap();
        assert_eq!(
            bits.iter_ones()
                .map(|position| position as u64)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(filter.lookups.load(Ordering::SeqCst), 1);
    }

    #[rstest]
    #[case::all(256, vec![])]
    #[case::first_rejected(256, vec![0])]
    #[case::second_rejected(256, vec![1])]
    #[case::middle_rejected(256, vec![127])]
    #[case::last_rejected(256, vec![255])]
    #[case::rejected_suffix(256, (128..256).collect())]
    #[case::alternating(256, (0..256).step_by(2).collect())]
    #[case::none_selected(256, (0..256).collect())]
    #[case::small_partition_fallback(16, vec![0, 15])]
    #[case::empty_partition_fallback(0, vec![])]
    fn test_prepared_prefilter_prefix_boundary(#[case] count: usize, #[case] rejected: Vec<usize>) {
        let mask = Arc::new(RowAddrMask::from_allowed(
            (0..32)
                .flat_map(|fragment| {
                    (1..=3)
                        .map(move |offset| u64::from(RowAddress::new_from_parts(fragment, offset)))
                })
                .collect(),
        ));
        let row_ids = (0..count)
            .map(|position| {
                // Duplicate, unordered row addresses must still select positions.
                let fragment = ((position * 7) % 32) as u32;
                let offset = if rejected.contains(&position) { 4 } else { 2 };
                u64::from(RowAddress::new_from_parts(fragment, offset))
            })
            .collect();
        let storage = prefilter_test_storage(row_ids);
        let legacy = LegacyPreFilter { mask: mask.clone() };
        let expected = legacy.filter_row_ids(Box::new(storage.row_ids()));
        struct PreparedFilter {
            mask: Arc<RowAddrMask>,
            view: Option<Arc<lance_select::PreparedRowAddrMask>>,
            bulk_calls: AtomicUsize,
        }
        #[async_trait]
        impl PreFilter for PreparedFilter {
            async fn wait_for_ready(&self) -> Result<()> {
                Ok(())
            }
            fn is_empty(&self) -> bool {
                false
            }
            fn mask(&self) -> Arc<RowAddrMask> {
                self.mask.clone()
            }
            fn prepared_mask(&self) -> Option<Arc<lance_select::PreparedRowAddrMask>> {
                self.view.clone()
            }
            fn is_mask_equivalent(&self) -> bool {
                true
            }
            fn filter_row_ids<'a>(&self, rows: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
                self.bulk_calls.fetch_add(1, Ordering::Relaxed);
                self.mask.selected_indices(rows)
            }
        }
        // Another initial partition can fund the shared view for a small one.
        let view =
            Arc::new(lance_select::PreparedRowAddrMask::try_new(mask.clone(), [4096]).unwrap());
        let eligible = view.is_dense_selection_eligible(storage.row_ids().size_hint().0);
        let mut generator = VisitedGenerator::new(0);
        for (view, expected_bulk_calls) in [(None, 2), (Some(view), if eligible { 0 } else { 2 })] {
            let filter = PreparedFilter {
                mask: mask.clone(),
                view,
                bulk_calls: AtomicUsize::new(0),
            };
            for _ in 0..2 {
                {
                    let bitset = build_prefilter_bitset(&storage, &filter, &mut generator);
                    assert_eq!(bitset.is_none(), expected.len() == count);
                    if let Some(bitset) = bitset {
                        assert_eq!(
                            bitset
                                .iter_ones()
                                .map(|position| position as u64)
                                .collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
                let clean = generator.generate(count);
                assert_eq!(clean.count_ones(), 0);
            }
            assert_eq!(
                filter.bulk_calls.load(Ordering::Relaxed),
                expected_bulk_calls
            );
        }
    }

    #[tokio::test]
    async fn test_builder_write_load() {
        const DIM: usize = 32;
        const TOTAL: usize = 512;
        const NUM_EDGES: usize = 8;
        let data = generate_random_array(TOTAL * DIM);
        let fsl = FixedSizeListArray::try_new_from_values(data, DIM as i32).unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default()
                .num_edges(NUM_EDGES)
                .ef_construction(32),
        )
        .unwrap();

        let storage = Storage::memory();
        let path = Path::from("test_builder_write_load");
        let writer = storage.create(&path).await.unwrap();
        let schema = Schema::new(vec![
            VECTOR_ID_FIELD.clone(),
            NEIGHBORS_FIELD.clone(),
            DISTS_FIELD.clone(),
        ]);
        let schema = lance_core::datatypes::Schema::try_from(&schema).unwrap();
        let mut writer = V1FileWriter::<ManifestDescribing>::with_object_writer(
            writer,
            schema,
            &V1FileWriterOptions::default(),
        )
        .unwrap();
        let batch = builder.to_batch().unwrap();
        let metadata = batch.schema_ref().metadata().clone();
        writer.write(&[batch]).await.unwrap();
        writer.finish_with_metadata(&metadata).await.unwrap();

        let reader = V1FileReader::try_new_self_described(&storage, &path, None)
            .await
            .unwrap();
        let batch = reader
            .read_range(0..reader.len(), reader.schema())
            .await
            .unwrap();
        let loaded_hnsw = HNSW::load(batch).unwrap();

        let query = fsl.value(0);
        let k = 10;
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let (builder_results, _) = builder
            .search_basic(query.clone(), k, &params, None, store.as_ref())
            .unwrap();
        let (loaded_results, _) = loaded_hnsw
            .search_basic(query, k, &params, None, store.as_ref())
            .unwrap();
        assert_eq!(builder_results, loaded_results);
    }

    #[tokio::test]
    async fn test_builder_write_load_binary_hamming() {
        const DIM: usize = 8;
        const TOTAL: usize = 256;
        const NUM_EDGES: usize = 20;
        let data = UInt8Array::from_iter_values((0..TOTAL * DIM).map(|v| (v % 16) as u8));
        let fsl = FixedSizeListArray::try_new_from_values(data, DIM as i32).unwrap();
        let store = Arc::new(FlatBinStorage::new(fsl.clone(), DistanceType::Hamming));
        let builder = HnswBuildParams::default()
            .num_edges(NUM_EDGES)
            .ef_construction(50)
            .build(Arc::new(fsl.clone()), DistanceType::Hamming)
            .await
            .unwrap();

        let storage = Storage::memory();
        let path = Path::from("test_builder_write_load_binary_hamming");
        let writer = storage.create(&path).await.unwrap();
        let schema = Schema::new(vec![
            VECTOR_ID_FIELD.clone(),
            NEIGHBORS_FIELD.clone(),
            DISTS_FIELD.clone(),
        ]);
        let schema = lance_core::datatypes::Schema::try_from(&schema).unwrap();
        let mut writer = V1FileWriter::<ManifestDescribing>::with_object_writer(
            writer,
            schema,
            &V1FileWriterOptions::default(),
        )
        .unwrap();
        let batch = builder.to_batch().unwrap();
        let metadata = batch.schema_ref().metadata().clone();
        writer.write(&[batch]).await.unwrap();
        writer.finish_with_metadata(&metadata).await.unwrap();

        let reader = V1FileReader::try_new_self_described(&storage, &path, None)
            .await
            .unwrap();
        let batch = reader
            .read_range(0..reader.len(), reader.schema())
            .await
            .unwrap();
        let loaded_hnsw = HNSW::load(batch).unwrap();

        let query = fsl.value(0);
        let k = 10;
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let (builder_results, _) = builder
            .search_basic(query.clone(), k, &params, None, store.as_ref())
            .unwrap();
        let (loaded_results, _) = loaded_hnsw
            .search_basic(query, k, &params, None, store.as_ref())
            .unwrap();
        assert_eq!(builder_results, loaded_results);
    }

    /// Brute-force top-`k` node ids by distance -- recall ground truth.
    fn brute_force_topk(store: &FlatFloatStorage, query: ArrayRef, k: usize) -> Vec<u32> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut all: Vec<(f32, u32)> = (0..store.len() as u32)
            .map(|id| (dist_calc.distance(id), id))
            .collect();
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        all.into_iter().take(k).map(|(_, id)| id).collect()
    }

    #[test]
    fn search_rejects_ef_below_k_as_input_error() {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..16).map(|value| value as f32).collect::<Vec<_>>()),
            2,
        )
        .unwrap();
        let store = FlatFloatStorage::new(vectors.clone(), DistanceType::L2);
        let index = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(4).ef_construction(8),
        )
        .unwrap();
        let query = vectors.value(0);
        let search = |ef| {
            index.search(
                query.clone(),
                8,
                HnswQueryParams {
                    ef,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
        };

        let error = search(1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("ef=1, k=8"),
            "unexpected error: {error}"
        );

        let result = search(8).unwrap();
        let rows = result
            .column_by_name(lance_core::ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>();
        let expected = brute_force_topk(&store, query, 8)
            .into_iter()
            .map(u64::from)
            .collect::<Vec<_>>();
        assert_eq!(rows.values().as_ref(), expected.as_slice());
    }

    #[rstest]
    #[case::built(false)]
    #[case::loaded(true)]
    fn candidate_search_preserves_storage_offsets(
        #[case] loaded: bool,
        #[values(8, 16)] ef: usize,
    ) {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..32).map(|v| v as f32 / 32.0).collect::<Vec<_>>()),
            2,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                lance_core::ROW_ID,
                Arc::new(arrow_array::UInt64Array::from(
                    (0..16)
                        .map(|v| 1000 + ((v * 7) % 16) as u64)
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                crate::vector::SQ_CODE_COLUMN,
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(
                            (0..32).map(|value| (value * 8) as u8).collect::<Vec<_>>(),
                        ),
                        2,
                    )
                    .unwrap(),
                ) as ArrayRef,
            ),
        ])
        .unwrap();
        let store =
            ScalarQuantizationStorage::try_new(8, DistanceType::L2, 0.0..1.0, [batch], None)
                .unwrap();
        let built = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(4).ef_construction(16),
        )
        .unwrap();
        let index = if loaded {
            HNSW::load(built.to_batch().unwrap()).unwrap()
        } else {
            built
        };
        let params = HnswQueryParams {
            ef,
            lower_bound: Some(0.0),
            upper_bound: Some(1.0),
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let query = vectors.value(4);
        let expected = index
            .search(
                query.clone(),
                8,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let result = index
            .search_with_candidates_with_scratch(
                query.clone(),
                8,
                params,
                &store,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
                3,
                None,
                &mut QueryScratch::default(),
            )
            .unwrap();
        assert_eq!(result.batch, expected);
        assert_eq!(result.batch.num_rows(), 8);
        assert_eq!(result.candidates.len(), result.batch.num_rows());
        let calculator = store.dist_calculator(query, 0.0);
        for (row, candidate) in result.candidates.iter().enumerate() {
            assert_eq!(candidate.partition_id, 3);
            assert_eq!(
                store.row_id(candidate.offset_in_partition),
                result.batch[lance_core::ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .value(row)
            );
            assert_eq!(
                calculator.distance(candidate.offset_in_partition),
                result.batch[crate::vector::DIST_COL]
                    .as_primitive::<Float32Type>()
                    .value(row)
            );
        }
        assert_eq!(result.candidates[0].offset_in_partition, 4);
        let mut truth: Vec<_> = (0..store.len() as u32).collect();
        truth.sort_unstable_by(|&a, &b| calculator.distance(a).total_cmp(&calculator.distance(b)));
        let overlap = result
            .candidates
            .iter()
            .filter(|candidate| truth[..8].contains(&candidate.offset_in_partition))
            .count();
        assert!(overlap >= 4, "recall={overlap}/8");
    }

    #[rstest]
    #[case::zero_max_level(
        HnswBuildParams::default().max_level(0),
        "max_level must be greater than 0"
    )]
    #[case::zero_m(
        HnswBuildParams::default().num_edges(0),
        "m must be at least 4"
    )]
    #[case::one_m(
        HnswBuildParams::default().num_edges(1),
        "m must be at least 4"
    )]
    #[case::three_m(
        HnswBuildParams::default().num_edges(3),
        "m must be at least 4"
    )]
    #[case::small_ef(
        HnswBuildParams::default().num_edges(20).ef_construction(19),
        "ef_construction must be at least m (20)"
    )]
    #[case::overflowing_level_zero_limit(
        HnswBuildParams::default()
            .num_edges(usize::MAX)
            .ef_construction(usize::MAX),
        "level-0 reciprocal limit can be represented"
    )]
    fn test_rejects_invalid_build_params(
        #[case] params: HnswBuildParams,
        #[case] expected_message: &str,
    ) {
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 0.0]), 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);

        let error = HNSW::index_vectors(&store, params).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains(expected_message),
            "unexpected error: {error}"
        );
    }

    /// Every node must have a level-0 path from the entry point, which is what
    /// [HnswBuilder::connect_stranded_nodes] guarantees after a build.
    fn assert_all_reachable_on_level0(hnsw: &HNSW) {
        let nodes = hnsw.nodes().unwrap();
        let mut reachable = vec![false; nodes.len()];
        let mut queue = std::collections::VecDeque::from([hnsw.metadata().entry_point]);
        reachable[hnsw.metadata().entry_point as usize] = true;
        while let Some(current) = queue.pop_front() {
            for &neighbor in nodes[current as usize].bottom_neighbors.iter() {
                if !reachable[neighbor as usize] {
                    reachable[neighbor as usize] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        let stranded: Vec<usize> = (0..nodes.len()).filter(|id| !reachable[*id]).collect();
        assert!(
            stranded.is_empty(),
            "nodes {stranded:?} are unreachable from the entry point on level 0"
        );
    }

    /// Every level-0 list stays within `2 * m` plus the one edge a repair may
    /// add, which is what bounds the degree of repaired graphs.
    fn assert_level0_degree_bound(hnsw: &HNSW, m: usize) {
        for (id, node) in hnsw.nodes().unwrap().iter().enumerate() {
            let degree = node.level_neighbors[0].len();
            assert!(
                degree <= 2 * m + 1,
                "node {id} has {degree} level-0 neighbors, more than 2 * {m} + 1"
            );
        }
    }

    /// A node that parallel construction left without any inbound level-0
    /// edge is linked from a reachable node near it: its nearest reachable
    /// out-neighbor, refined by walking toward the node. A full anchor takes
    /// the one extra edge. Nodes that only become reachable through a repaired
    /// node need no link of their own, and a node whose out-edges all lead to
    /// stranded nodes waits for one of them to be linked, or is chained onto
    /// the last repaired node when none ever is.
    #[test]
    fn test_connect_stranded_nodes_links_from_nearby_reachable_node() {
        // Points on a line at x = id, except node 4 sits at 4.5 so that node 2
        // is strictly the nearest reachable node to node 3.
        let mut xs: Vec<f32> = (0..16).map(|id| id as f32).collect();
        xs[4] = 4.5;
        let values = Float32Array::from(xs.into_iter().flat_map(|x| [x, 0.0]).collect::<Vec<_>>());
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let params = HnswBuildParams::default()
            .num_edges(MIN_HNSW_M)
            .max_level(1);
        let builder = HnswBuilder::with_params(params, &store);
        assert_eq!(builder.entry_point, 0);
        let set_neighbors = |id: u32, neighbors: &[u32]| {
            let mut node = builder.nodes[id as usize].write().unwrap();
            for &neighbor in neighbors {
                node.add_neighbor(neighbor, store.dist_between(id, neighbor).into(), 0);
            }
            node.update_from_ranked_neighbors(0);
        };
        // Reachable: 0, 1, 2 and 4..=9. Node 2 is full (2 * MIN_HNSW_M edges).
        set_neighbors(0, &[1]);
        set_neighbors(1, &[0, 2]);
        set_neighbors(2, &[1, 0, 4, 5, 6, 7, 8, 9]);
        for id in 4..=9 {
            set_neighbors(id, &[2]);
        }
        // Stranded, nearest reachable node is the full node 2.
        set_neighbors(3, &[2]);
        // Stranded pair: 10 is anchored on 9, 11 is reached through 10.
        set_neighbors(10, &[9, 11]);
        set_neighbors(11, &[10]);
        // Stranded, only out-neighbor is 9, but walking from 9 reaches 11.
        set_neighbors(12, &[9]);
        // Stranded pair whose out-edges never lead back to the entry point.
        set_neighbors(13, &[14]);
        set_neighbors(14, &[13]);
        // Stranded, only out-neighbor is the entry point, far away.
        set_neighbors(15, &[0]);

        builder.connect_stranded_nodes(&store);

        let hnsw = builder.finish();
        assert_all_reachable_on_level0(&hnsw);
        assert_level0_degree_bound(&hnsw, MIN_HNSW_M);
        let nodes = hnsw.nodes().unwrap();
        let level0 = |id: usize| nodes[id].level_neighbors[0].as_slice().to_vec();
        let inbound = |id: u32| -> Vec<usize> {
            (0..nodes.len())
                .filter(|other| nodes[*other].level_neighbors[0].contains(&id))
                .collect()
        };
        // 3: the full node 2 takes the extra edge.
        assert_eq!(level0(2), vec![1, 0, 4, 5, 6, 7, 8, 9, 3]);
        // 10: anchored on 9; 11 becomes reachable through 10 with no new edge.
        assert_eq!(level0(9), vec![2, 10]);
        assert_eq!(inbound(11), vec![10]);
        // 12: the walk from 9 continues through 10 to 11.
        assert_eq!(level0(11), vec![10, 12]);
        // 15: the walk from the entry point ends at 12, the closest reachable node.
        assert_eq!(level0(12), vec![9, 15]);
        // 13: never reachable through its own edges, chained onto the last
        // repaired node; 14 becomes reachable through 13 with no new edge.
        assert_eq!(level0(15), vec![0, 13]);
        assert_eq!(inbound(14), vec![13]);
    }

    /// Every node anchors at most one stranded node. When the nodes near a
    /// stranded node have all anchored one already, it chains onto the most
    /// recently repaired node instead of growing an anchor further.
    #[test]
    fn test_connect_stranded_nodes_anchors_each_node_once() {
        let values = Float32Array::from(vec![
            0.0, 0.0, // entry point
            1.0, 0.0, // reachable
            0.0, 5.0, // stranded, anchored on 0
            5.0, 0.0, // stranded, anchored on 1
            0.0, -5.0, // stranded, 0 is the closest node but already an anchor
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let params = HnswBuildParams::default()
            .num_edges(MIN_HNSW_M)
            .max_level(1);
        let builder = HnswBuilder::with_params(params, &store);
        assert_eq!(builder.entry_point, 0);
        let set_neighbors = |id: u32, neighbors: &[u32]| {
            let mut node = builder.nodes[id as usize].write().unwrap();
            for &neighbor in neighbors {
                node.add_neighbor(neighbor, store.dist_between(id, neighbor).into(), 0);
            }
            node.update_from_ranked_neighbors(0);
        };
        set_neighbors(0, &[1]);
        set_neighbors(1, &[0]);
        for id in 2..=4 {
            set_neighbors(id, &[0]);
        }

        builder.connect_stranded_nodes(&store);

        let hnsw = builder.finish();
        assert_all_reachable_on_level0(&hnsw);
        let nodes = hnsw.nodes().unwrap();
        assert_eq!(*nodes[0].level_neighbors[0], vec![1, 2]);
        assert_eq!(*nodes[1].level_neighbors[0], vec![0, 3]);
        assert_eq!(*nodes[3].level_neighbors[0], vec![0, 4]);
    }

    /// Identical or nearly identical vectors strand most of the graph, since
    /// pruning keeps the same few ids everywhere. The repair still has to
    /// finish in linear time and keep every level-0 list within `2 * m + 1`.
    #[rstest]
    #[case::identical(1)]
    #[case::few_distinct(3)]
    fn test_degenerate_vectors_stay_reachable_within_degree_bound(#[case] distinct: usize) {
        const TOTAL: usize = 2000;
        let values = Float32Array::from(
            (0..TOTAL)
                .flat_map(|id| [(id % distinct) as f32, 0.0])
                .collect::<Vec<_>>(),
        );
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default()
                .num_edges(MIN_HNSW_M)
                .ef_construction(MIN_HNSW_M),
        )
        .unwrap();
        assert_all_reachable_on_level0(&hnsw);
        assert_level0_degree_bound(&hnsw, MIN_HNSW_M);
    }

    /// The lowest accepted construction settings keep every node reachable on
    /// level 0, and the greedy descent still lands close enough for a full
    /// enumeration to cover nearly all of them.
    #[test]
    fn test_minimum_params_reachability() {
        const DIM: usize = 32;
        const TOTAL: usize = 2048;
        let mut rng = SmallRng::seed_from_u64(0);
        let values = Float32Array::from(
            (0..TOTAL * DIM)
                .map(|_| rng.random::<f32>())
                .collect::<Vec<_>>(),
        );
        let vectors = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();
        let store = FlatFloatStorage::new(vectors.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default()
                .num_edges(MIN_HNSW_M)
                .ef_construction(MIN_HNSW_M),
        )
        .unwrap();
        assert_all_reachable_on_level0(&hnsw);
        let (results, _) = hnsw
            .search_basic(
                vectors.value(0),
                TOTAL,
                &HnswQueryParams {
                    ef: TOTAL,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                None,
                &store,
            )
            .unwrap();

        let minimum_reachable = TOTAL * 90 / 100;
        assert!(
            results.len() >= minimum_reachable,
            "minimum HNSW construction settings reached only {} of {TOTAL} nodes; expected at least {minimum_reachable}",
            results.len(),
        );
    }

    /// Algorithm 1 limits a newly inserted node to M connections even on
    /// level 0. The larger Mmax0 limit only applies when old nodes receive
    /// reciprocal connections.
    #[test]
    fn test_new_node_uses_m_connections() {
        // Four equidistant, mutually diverse points around the final point.
        // With the old shared Mmax0 limit, node 4 retained all four.
        let values = Float32Array::from(vec![
            1.0, 0.0, // east
            0.0, 1.0, // north
            -1.0, 0.0, // west
            0.0, -1.0, // south
            0.0, 0.0, // final node
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let params = HnswBuildParams::default()
            .max_level(1)
            .num_edges(2)
            .ef_construction(5);
        let builder = HnswBuilder::with_params(params, &store);
        let mut visited_generator = VisitedGenerator::new(store.len());

        for node in 1..store.len() as u32 {
            builder.insert(node, &mut visited_generator, &store);
        }

        let final_node = builder.nodes[4].read().unwrap();
        assert_eq!(final_node.level_neighbors_ranked[0].len(), 2);
        assert!(
            builder
                .nodes
                .iter()
                .all(|node| node.read().unwrap().level_neighbors_ranked[0].len() <= 4),
            "existing level-0 nodes must remain bounded by Mmax0"
        );
    }

    /// Offline construction pre-assigns the same random node heights as the
    /// online builder and uses the first globally highest node as the anchor
    /// for parallel insertion. This matches the final entry point produced by
    /// sequential dynamic promotion without forcing node 0 to full height.
    #[test]
    fn test_offline_entry_point_uses_random_node_levels() {
        const TOTAL: usize = 2048;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * 2), 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);
        let params = HnswBuildParams::default();
        let builder = HnswBuilder::with_params(params.clone(), &store);

        let mut level_rng = SmallRng::seed_from_u64(HNSW_LEVEL_RNG_SEED);
        let expected_levels = (0..TOTAL)
            .map(|_| random_level_with(&params, &mut level_rng))
            .collect::<Vec<_>>();
        let highest_level = *expected_levels.iter().max().unwrap();
        let expected_entry = expected_levels
            .iter()
            .position(|level| *level == highest_level)
            .unwrap() as u32;

        for (node, expected_level) in builder.nodes.iter().zip(expected_levels) {
            assert_eq!(
                node.read().unwrap().level_neighbors.len(),
                expected_level as usize + 1
            );
        }
        assert_eq!(builder.entry_point, expected_entry);
    }

    /// The Arrow-backed loaded graph must search bit-identically to the
    /// in-memory build, across distance types and graph sizes (single node,
    /// pair, and a multi-level graph exercising the sparse upper-level
    /// id->row lookup).
    #[rstest]
    #[case::l2_single(DistanceType::L2, 1)]
    #[case::l2_pair(DistanceType::L2, 2)]
    #[case::l2_multi_level(DistanceType::L2, 512)]
    #[case::dot_multi_level(DistanceType::Dot, 512)]
    #[tokio::test]
    async fn test_loaded_search_parity_and_recall(
        #[case] distance_type: DistanceType,
        #[case] total: usize,
    ) {
        const DIM: usize = 32;
        // Seeded so the data and query are fixed across runs.
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(total * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), distance_type));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        assert!(!matches!(builder.inner.graph, HnswGraph::Loaded(_)));

        let loaded = HNSW::load(builder.to_batch().unwrap()).unwrap();
        assert!(matches!(loaded.inner.graph, HnswGraph::Loaded(_)));
        assert_eq!(loaded.len(), total);

        let k = total.min(10);
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let query = fsl.value(0);

        let (builder_results, _) = builder
            .search_basic(query.clone(), k, &params, None, store.as_ref())
            .unwrap();
        let (loaded_results, _) = loaded
            .search_basic(query.clone(), k, &params, None, store.as_ref())
            .unwrap();
        assert_eq!(builder_results, loaded_results);

        // Recall vs brute-force ground truth (project rule: >= 0.5).
        let truth: std::collections::HashSet<u32> = brute_force_topk(store.as_ref(), query, k)
            .into_iter()
            .collect();
        let hits = loaded_results
            .iter()
            .filter(|n| truth.contains(&n.id))
            .count();
        let recall = hits as f32 / k as f32;
        assert!(recall >= 0.5, "recall {recall} below 0.5 (k={k})");
    }

    /// A [`DistCalculator`] over fixed per-node distances that counts how
    /// many distances it computes, so a test can assert exactly which search
    /// phases ran.
    struct CountingDistCalculator<'a> {
        distances: &'a [f32],
        calls: &'a AtomicUsize,
    }

    impl DistCalculator for CountingDistCalculator<'_> {
        fn distance(&self, id: u32) -> f32 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.distances[id as usize]
        }

        fn distance_all(&self, _k_hint: usize) -> Vec<f32> {
            self.distances.to_vec()
        }
    }

    /// Regression test for <https://github.com/lance-format/lance/issues/5208>:
    /// the query-time greedy descent must stop at level 1 (HNSW paper,
    /// Algorithm 2); level 0 must be searched only by the ef-bounded beam.
    ///
    /// Drives [`HNSW::run_search`] / [`HNSW::run_search_acorn`] directly over
    /// a hand-built graph: node 0 is the entry point and the only node at
    /// level 1 (with no level-1 neighbors), so the greedy descent over
    /// levels >= 1 computes no distances, and with ef == N the bottom beam
    /// visits every level-0 node exactly once. A greedy step at level 0
    /// would show up as 10 extra distance computations: the level-0 degrees
    /// along the path are 1,2,2,2,2,1 and the strictly decreasing distances
    /// make greedy walk it end to end.
    #[test]
    fn test_greedy_descent_stops_before_level_0() {
        const N: usize = 6;
        // Strictly decreasing along the path; the true top-3 is nodes 5,4,3.
        let distances: Vec<f32> = (0..N).map(|id| (N - id) as f32).collect();

        // Level 0 is the path 0-1-...-5, mirrored into both the bottom view
        // and the level-0 view (only the bottom view may be used at query
        // time, which is what this test asserts).
        let mut nodes: Vec<GraphBuilderNode> = (0..N as u32)
            .map(|id| GraphBuilderNode::new(id, 2))
            .collect();
        for (id, node) in nodes.iter_mut().enumerate() {
            let mut adjacency = Vec::new();
            if id > 0 {
                adjacency.push(id as u32 - 1);
            }
            if id + 1 < N {
                adjacency.push(id as u32 + 1);
            }
            let adjacency = Arc::new(adjacency);
            node.bottom_neighbors = adjacency.clone();
            node.level_neighbors[0] = adjacency;
        }

        let build_params = HnswBuildParams {
            max_level: 2,
            m: 4,
            ef_construction: 10,
            prefetch_distance: None,
        };
        let hnsw = HNSW::from_parts(build_params, nodes.clone(), vec![N, 1], 0);
        let query_params = HnswQueryParams {
            ef: N,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };

        let calls = AtomicUsize::new(0);
        let dist_calc = CountingDistCalculator {
            distances: &distances,
            calls: &calls,
        };
        // The entry-point distance (1 call) mirrors `search_inner`.
        let ep = OrderedNode::new(0, dist_calc.distance(0).into());
        let mut visited_generator = VisitedGenerator::new(N);

        let (results, _) = hnsw.run_search(
            ep.clone(),
            3,
            &query_params,
            None,
            &mut visited_generator,
            N,
            None,
            &dist_calc,
            |level| ImmutableHnswLevelView::new(level, &nodes),
            ImmutableHnswBottomView::new(&nodes),
        );
        assert_eq!(
            results.iter().map(|node| node.id).collect::<Vec<_>>(),
            vec![5, 4, 3]
        );
        // Exactly 1 entry-point distance + 5 beam visits (one per remaining
        // node); the pre-fix level-0 greedy step brought this to 16.
        assert_eq!(calls.load(Ordering::Relaxed), N);

        // The ACORN traversal shares the descent. Its beam additionally seeds
        // mask-passing nodes with distance computations, so only bound the
        // total: a level-0 greedy step would push it past one call per node.
        let mut mask_generator = VisitedGenerator::new(N);
        let mut mask = mask_generator.generate(N);
        for id in 0..N as u32 {
            mask.insert(id);
        }
        let mut expanded_generator = VisitedGenerator::new(N);
        calls.store(0, Ordering::Relaxed);
        let (results, _) = hnsw.run_search_acorn(
            ep,
            &query_params,
            &mask,
            &mut visited_generator,
            &mut expanded_generator,
            N,
            None,
            &dist_calc,
            |level| ImmutableHnswLevelView::new(level, &nodes),
            ImmutableHnswBottomView::new(&nodes),
        );
        assert_eq!(
            results
                .iter()
                .take(3)
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![5, 4, 3]
        );
        assert!(
            calls.load(Ordering::Relaxed) <= N,
            "level-0 greedy descent adds distance computations beyond the \
             beam's one per node"
        );
    }

    /// Brute-force top-`k` restricted to mask-passing ids.
    fn brute_force_topk_masked(
        store: &FlatFloatStorage,
        query: ArrayRef,
        k: usize,
        passes: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        let dist_calc = store.dist_calculator(query, 0.0);
        let mut matching: Vec<(f32, u32)> = (0..store.len() as u32)
            .filter(|id| passes(*id))
            .map(|id| (dist_calc.distance(id), id))
            .collect();
        matching.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        matching.into_iter().take(k).map(|(_, id)| id).collect()
    }

    /// ACORN returns only mask-passing nodes, searches built and loaded
    /// graphs identically, and holds recall vs brute force over the mask.
    #[tokio::test]
    async fn test_acorn_filtered_search() {
        const DIM: usize = 32;
        const TOTAL: usize = 512;
        // Seeded so the data and query are fixed across runs.
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        let loaded = HNSW::load(builder.to_batch().unwrap()).unwrap();

        let mut mask_generator = VisitedGenerator::new(TOTAL);
        let k = 10;
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let query = fsl.value(0);
        let truth: std::collections::HashSet<u32> =
            brute_force_topk_masked(store.as_ref(), query.clone(), k, |id| id % 2 == 0)
                .into_iter()
                .collect();

        let mut all_results = vec![];
        for hnsw in [&builder, &loaded] {
            let mut bitset = mask_generator.generate(TOTAL);
            for id in (0..TOTAL as u32).step_by(2) {
                bitset.insert(id);
            }
            let (results, _) = hnsw
                .search_acorn(query.clone(), k, &params, &bitset, store.as_ref())
                .unwrap();
            assert_eq!(results.len(), k);
            assert!(results.iter().all(|node| node.id % 2 == 0));
            assert!(results.windows(2).all(|w| w[0].dist <= w[1].dist));
            let hits = results.iter().filter(|n| truth.contains(&n.id)).count();
            let recall = hits as f32 / k as f32;
            assert!(recall >= 0.5, "recall {recall} below 0.5 (k={k})");
            all_results.push(results);
        }
        assert_eq!(all_results[0], all_results[1]);

        // the pre-floor default and a deletion-style mask
        let default_ef_params = HnswQueryParams {
            ef: k + k / 2,
            ..params
        };
        for excluded_stride in [2, 400] {
            let passes = |id: u32| id % excluded_stride != 1;
            let mut bitset = mask_generator.generate(TOTAL);
            for id in (0..TOTAL as u32).filter(|id| passes(*id)) {
                bitset.insert(id);
            }
            let truth: std::collections::HashSet<u32> =
                brute_force_topk_masked(store.as_ref(), query.clone(), k, passes)
                    .into_iter()
                    .collect();
            let (results, _) = builder
                .search_acorn(
                    query.clone(),
                    k,
                    &default_ef_params,
                    &bitset,
                    store.as_ref(),
                )
                .unwrap();
            assert_eq!(results.len(), k);
            assert!(results.iter().all(|node| passes(node.id)));
            let hits = results.iter().filter(|n| truth.contains(&n.id)).count();
            let recall = hits as f32 / k as f32;
            assert!(recall >= 0.5, "recall {recall} below 0.5 (k={k})");
        }
    }

    fn masked_prefilter(allowed: Vec<u64>) -> Arc<dyn PreFilter> {
        Arc::new(MaskPreFilter {
            mask: Arc::new(lance_select::RowAddrMask::from_allowed(
                lance_select::RowAddrTreeMap::from_iter(allowed),
            )),
            deletions_only: false,
            row_id_scans: AtomicUsize::new(0),
            prepared: None,
        })
    }

    fn deletion_prefilter(deleted: Vec<u64>) -> Arc<MaskPreFilter> {
        Arc::new(MaskPreFilter {
            mask: Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter(deleted))),
            deletions_only: true,
            row_id_scans: AtomicUsize::new(0),
            prepared: None,
        })
    }

    /// Counts the distances a search actually computes, so a reported metric
    /// can be checked against an independent oracle instead of a bound.
    /// Prefetches are forwarded uncounted: they compute no distance, and the
    /// default `prefetch_distance` keeps that path live.
    #[derive(Clone)]
    struct CountingStorage {
        inner: FlatFloatStorage,
        calls: Arc<AtomicUsize>,
        reranked: Arc<AtomicUsize>,
    }

    impl CountingStorage {
        fn new(inner: FlatFloatStorage) -> Self {
            Self {
                inner,
                calls: Arc::new(AtomicUsize::new(0)),
                reranked: Arc::new(AtomicUsize::new(0)),
            }
        }

        /// Distances computed since the previous call.
        fn take(&self) -> usize {
            self.calls.swap(0, Ordering::Relaxed)
        }
    }

    struct CountingDistCalc<'a> {
        inner: FlatFloatDistanceCalc<'a>,
        calls: Arc<AtomicUsize>,
    }

    impl DistCalculator for CountingDistCalc<'_> {
        fn distance(&self, id: u32) -> f32 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.distance(id)
        }

        fn distance_all(&self, k_hint: usize) -> Vec<f32> {
            let dists = self.inner.distance_all(k_hint);
            self.calls.fetch_add(dists.len(), Ordering::Relaxed);
            dists
        }

        fn prefetch(&self, id: u32) {
            self.inner.prefetch(id);
        }
    }

    impl VectorStore for CountingStorage {
        type DistanceCalculator<'a> = CountingDistCalc<'a>;

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn schema(&self) -> &SchemaRef {
            self.inner.schema()
        }

        fn to_batches(&self) -> lance_core::Result<impl Iterator<Item = RecordBatch> + Send> {
            self.inner.to_batches()
        }

        fn len(&self) -> usize {
            self.inner.len()
        }

        fn distance_type(&self) -> DistanceType {
            self.inner.distance_type()
        }

        fn row_id(&self, id: u32) -> u64 {
            self.inner.row_id(id)
        }

        fn row_ids(&self) -> impl Iterator<Item = &u64> {
            self.inner.row_ids()
        }

        fn append_batch(
            &self,
            batch: RecordBatch,
            vector_column: &str,
        ) -> lance_core::Result<Self> {
            Ok(Self {
                inner: self.inner.append_batch(batch, vector_column)?,
                calls: self.calls.clone(),
                reranked: self.reranked.clone(),
            })
        }

        fn dist_calculator(&self, query: ArrayRef, dist_q_c: f32) -> Self::DistanceCalculator<'_> {
            CountingDistCalc {
                inner: self.inner.dist_calculator(query, dist_q_c),
                calls: self.calls.clone(),
            }
        }

        fn rerank(&self, query: ArrayRef, dist_q_c: f32, results: &mut [OrderedNode]) -> bool {
            self.reranked.store(results.len(), Ordering::Relaxed);
            self.inner.rerank(query, dist_q_c, results)
        }

        fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
            CountingDistCalc {
                inner: self.inner.dist_calculator_from_id(id),
                calls: self.calls.clone(),
            }
        }
    }

    /// Dispatch: dense prefilters take the graph traversal, sparse ones the
    /// exact flat scan, and both return only mask-passing row ids.
    #[tokio::test]
    async fn test_subindex_prefilter_dispatch() {
        const DIM: usize = 32;
        const ROWS_PER_FRAGMENT: usize = 16;
        const TOTAL: usize = 32 * ROWS_PER_FRAGMENT;
        let rows = (0..TOTAL)
            .map(|i| {
                RowAddress::new_from_parts(
                    (i / ROWS_PER_FRAGMENT + 100) as u32,
                    (i % ROWS_PER_FRAGMENT) as u32,
                )
                .into()
            })
            .collect::<Vec<u64>>();
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                lance_core::ROW_ID,
                Arc::new(UInt64Array::from(rows.clone())) as ArrayRef,
            ),
            ("flat", Arc::new(fsl.clone()) as ArrayRef),
        ])
        .unwrap();
        let store = FlatFloatStorage::try_from_batch(
            batch,
            &FlatMetadata { dim: DIM },
            DistanceType::L2,
            None,
        )
        .unwrap();
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();

        let k = 10;
        let query_key = fsl.value(0);

        let search_row_ids = |allowed: Vec<u64>, use_acorn: bool, expect_prepared: bool| {
            let params = HnswQueryParams {
                ef: 20,
                lower_bound: None,
                upper_bound: None,
                dist_q_c: 0.0,
                use_acorn,
                rq_graph_scoring: Default::default(),
            };
            let mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                allowed,
            )));
            let prepared = PreparedRowAddrMask::try_new(mask.clone(), [TOTAL]).map(Arc::new);
            assert_eq!(prepared.is_some(), expect_prepared);
            if let Some(view) = &prepared {
                assert!(view.is_dense_selection_eligible(store.row_ids().size_hint().0));
            }
            let filter = Arc::new(MaskPreFilter {
                mask: mask.clone(),
                deletions_only: false,
                row_id_scans: AtomicUsize::new(0),
                prepared,
            });
            let batch = hnsw
                .search(
                    query_key.clone(),
                    k,
                    params,
                    &store,
                    filter.clone(),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            let legacy = hnsw
                .search(
                    query_key.clone(),
                    k,
                    params,
                    &store,
                    Arc::new(LegacyPreFilter { mask }),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            assert_eq!(
                filter.row_id_scans.load(Ordering::Relaxed),
                usize::from(!expect_prepared)
            );
            // Array equality covers row IDs, distances and their ordering.
            assert_eq!(batch, legacy);
            batch[lance_core::ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .to_vec()
        };

        // Dense mask (50% of rows), in both modes.
        let dense: Vec<u64> = rows
            .as_chunks::<ROWS_PER_FRAGMENT>()
            .0
            .iter()
            .flat_map(|fragment| fragment[..ROWS_PER_FRAGMENT / 2].iter().copied())
            .collect();
        for use_acorn in [false, true] {
            let row_ids = search_row_ids(dense.clone(), use_acorn, true);
            assert_eq!(row_ids.len(), k);
            assert!(row_ids.iter().all(|id| dense.contains(id)));
        }

        // All-pass mask: shortcuts to the unfiltered path.
        let (unfiltered, _) = hnsw
            .search_basic(
                query_key.clone(),
                k,
                &HnswQueryParams {
                    ef: 20,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                None,
                &store,
            )
            .unwrap();
        let row_ids = search_row_ids(rows.clone(), true, true);
        assert_eq!(
            row_ids,
            unfiltered
                .iter()
                .map(|n| rows[n.id as usize])
                .collect::<Vec<_>>()
        );

        // This sparse mask rejects preparation and costs fewer distances to
        // scan exactly than to fill the graph beam.
        let sparse: Vec<u64> = rows.iter().copied().step_by(25).collect();
        let row_ids = search_row_ids(sparse.clone(), true, false);
        assert_eq!(row_ids.len(), k);
        let truth = brute_force_topk_masked(&store, query_key.clone(), k, |id| {
            sparse.contains(&rows[id as usize])
        });
        let mut got = row_ids;
        got.sort_unstable();
        let mut expected = truth
            .into_iter()
            .map(|id| rows[id as usize])
            .collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(got, expected);
    }

    #[rstest]
    #[case::prefetch(Some(2))]
    #[case::no_prefetch(None)]
    fn test_distance_range_prefilter_dispatch(#[case] prefetch_distance: Option<usize>) {
        const DIM: usize = 32;
        const TOTAL: usize = 1024;

        let mut values = vec![0.0; TOTAL * DIM];
        for row in 1..TOTAL {
            values[row * DIM] = row as f32;
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
            .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), DistanceType::L2));
        let hnsw = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams {
                prefetch_distance,
                ..HnswBuildParams::default()
            },
        )
        .unwrap();
        let query = fsl.value(0);

        let search_row_ids = |allowed: Vec<u64>| {
            let mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                allowed,
            )));
            let params = HnswQueryParams {
                ef: 20,
                lower_bound: Some(0.0),
                upper_bound: Some(1.0),
                dist_q_c: 0.0,
                use_acorn: false,
                rq_graph_scoring: Default::default(),
            };
            let batch = hnsw
                .search(
                    query.clone(),
                    10,
                    params,
                    store.as_ref(),
                    Arc::new(MaskPreFilter {
                        mask: mask.clone(),
                        deletions_only: false,
                        row_id_scans: AtomicUsize::new(0),
                        prepared: None,
                    }),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            let legacy = hnsw
                .search(
                    query.clone(),
                    10,
                    params,
                    store.as_ref(),
                    Arc::new(LegacyPreFilter { mask }),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            assert_eq!(batch, legacy);
            batch[lance_core::ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .to_vec()
        };

        // Sparse masks take the exact flat scan, while dense masks traverse
        // the graph. Both must include the lower bound and exclude the upper.
        assert_eq!(search_row_ids(vec![0, 1, 2]), vec![0]);
        assert_eq!(search_row_ids((0..600).collect()), vec![0]);

        // A deletions-only mask is not searched past under a range bound: a
        // short beam there does not mean the graph is exhausted.
        let filter = deletion_prefilter(vec![5]);
        let batch = hnsw
            .search(
                query.clone(),
                10,
                HnswQueryParams {
                    ef: 20,
                    lower_bound: Some(0.0),
                    upper_bound: Some(1.0),
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                store.as_ref(),
                filter.clone(),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let row_ids = batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(row_ids.values().to_vec(), vec![0]);
        assert_eq!(filter.row_id_scans.load(Ordering::Relaxed), 1);
    }

    /// Every dispatch path reports exactly the distances it computed: the
    /// metric is compared against a [CountingStorage] oracle, so a dropped or
    /// double-counted call fails even though the reported number itself is
    /// graph-dependent.
    #[tokio::test]
    async fn test_search_reports_distance_comparisons() {
        const DIM: usize = 32;
        const TOTAL: usize = 512;
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let store = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        // build through the plain storage, search through the counting one, so
        // only query-time distances reach the oracle
        let counting = CountingStorage::new(store);

        let k = 10;
        let query_key = fsl.value(0);
        let reported = |prefilter: Arc<dyn PreFilter>, use_acorn: bool| {
            counting.take();
            let metrics = LocalMetricsCollector::default();
            hnsw.search(
                query_key.clone(),
                k,
                HnswQueryParams {
                    ef: 20,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn,
                    rq_graph_scoring: Default::default(),
                },
                &counting,
                prefilter,
                &metrics,
            )
            .unwrap();
            let reported = metrics.comparisons.load(Ordering::Relaxed);
            let computed = counting.take();
            assert_eq!(
                reported, computed,
                "reported {reported} distances, computed {computed} (use_acorn={use_acorn})"
            );
            reported
        };

        // Unfiltered graph traversal: exact against the oracle, and the point
        // of the graph is to stay under a full scan.
        let unfiltered = reported(Arc::new(NoFilter), false);
        assert!(
            (k..TOTAL).contains(&unfiltered),
            "unfiltered comparisons {unfiltered} outside [{k}, {TOTAL})"
        );

        // A mask that passes every row is dispatched as unfiltered, so it must
        // cost exactly the same.
        let all: Vec<u64> = (0..TOTAL as u64).collect();
        assert_eq!(reported(masked_prefilter(all), false), unfiltered);

        // Sparse mask takes the exact flat scan, which scores every passing row
        // once, so the count is also known up front.
        let sparse: Vec<u64> = (0..TOTAL as u64).step_by(25).collect();
        assert_eq!(
            reported(masked_prefilter(sparse.clone()), false),
            sparse.len()
        );

        // Dense mask, both graph traversals.
        let dense: Vec<u64> = (0..TOTAL as u64).step_by(2).collect();
        for use_acorn in [false, true] {
            reported(masked_prefilter(dense.clone()), use_acorn);
        }

        // Deletions-only masks. Sparse deletions are searched past. Deleting the
        // query's nearest rows misleads the sample, so that search is abandoned
        // for the masked traversal and both are reported.
        let sparse: Vec<u64> = (0..TOTAL as u64).step_by(200).collect();
        reported(deletion_prefilter(sparse), false);
        let nearest = brute_force_topk_masked(&counting.inner, query_key.clone(), 60, |_| true);
        let nearest: Vec<u64> = nearest.into_iter().map(u64::from).collect();
        let rest: Vec<u64> = (0..TOTAL as u64)
            .filter(|id| !nearest.contains(id))
            .collect();
        assert!(
            reported(deletion_prefilter(nearest), false) > reported(masked_prefilter(rest), false)
        );
    }

    // A directed line with monotonically increasing vector values gives a known
    // candidate order and lets tests choose exactly which nodes are reachable.
    fn line_graph(rows: u32, reachable: u32) -> HNSW {
        let nodes = (0..rows)
            .map(|id| {
                let mut node = GraphBuilderNode::new(id, 1);
                if id + 1 < reachable {
                    node.add_neighbor(id + 1, 1.0.into(), 0);
                    node.update_from_ranked_neighbors(0);
                }
                node
            })
            .collect();
        HNSW::from_parts(HnswBuildParams::default(), nodes, vec![rows as usize], 0)
    }

    fn scalar_storage(values: Vec<f32>, metric: DistanceType) -> FlatFloatStorage {
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap();
        FlatFloatStorage::new(vectors, metric)
    }

    #[test]
    fn deletion_search_seeds_beyond_the_entry_component() {
        let hnsw = line_graph(100, 9);
        let store = scalar_storage((0..100).map(|id| id as f32).collect(), DistanceType::L2);
        let query = query_with(10, Some(10), None);
        let params = HnswQueryParams {
            use_acorn: true,
            ..(&query).into()
        };
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![0.0])),
                10,
                params,
                &store,
                deletion_prefilter(vec![99]),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let ids = batch[lance_core::ROW_ID].as_primitive::<UInt64Type>();
        assert_eq!(ids.values().len(), 10);
        assert!(ids.values().iter().any(|&id| id >= 9));
        assert!(ids.values().iter().all(|&id| id < 99));
    }

    #[test]
    fn deletion_search_finds_live_storage_tail_outside_graph() {
        const NODES: u32 = 1024;
        let hnsw = line_graph(NODES, NODES);
        let values = (1..=NODES).map(|id| id as f32).chain([0.0]).collect();
        let store = scalar_storage(values, DistanceType::L2);
        // Keep every sample and row 0 so a speculative traversal would find
        // a complete-looking top-1. The sparse masked scan also sees the tail.
        let mut keep = std::collections::HashSet::from([0, u64::from(NODES)]);
        for sample in 0..64_u64 {
            let offset = (sample.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % store.len() as u64;
            keep.insert(offset);
        }
        let deleted = (0..store.len() as u64)
            .filter(|id| !keep.contains(id))
            .collect();
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![0.0])),
                1,
                (&query_with(1, Some(8), None)).into(),
                &store,
                deletion_prefilter(deleted),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(
            batch[lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[u64::from(NODES)]
        );
    }

    #[rstest]
    #[case::finite_l2_overflow(2.0e20, DistanceType::L2)]
    #[case::positive_infinity(f32::INFINITY, DistanceType::Dot)]
    #[case::negative_infinity(f32::NEG_INFINITY, DistanceType::Dot)]
    #[case::nan(f32::NAN, DistanceType::L2)]
    #[case::excluded_upper_endpoint(-f32::MAX, DistanceType::Dot)]
    fn deletion_search_preserves_masked_score_range(
        #[case] key: f32,
        #[case] metric: DistanceType,
    ) {
        let hnsw = line_graph(32, 32);
        let store = scalar_storage(vec![1.0; 32], metric);
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![key])),
                2,
                (&query_with(2, Some(8), None)).into(),
                &store,
                deletion_prefilter(vec![31]),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(batch.num_rows(), 0);
    }

    #[rstest]
    #[case::deleted_near_query((1..7).collect())]
    #[case::deleted_far_from_query((256..512).collect())]
    fn deletion_search_preserves_rerank_finalists(#[case] deleted: Vec<u64>) {
        const EF: usize = 32;
        let hnsw = line_graph(512, 512);
        let store = CountingStorage::new(scalar_storage(
            (0..512).map(|id| id as f32).collect(),
            DistanceType::L2,
        ));
        let params = HnswQueryParams {
            rq_graph_scoring: crate::vector::RqGraphScoring::OneBitRerank,
            ..(&query_with(2, Some(EF), None)).into()
        };
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![0.0])),
                2,
                params,
                &store,
                deletion_prefilter(deleted),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(store.reranked.load(Ordering::Relaxed), EF);
        assert_eq!(batch.num_rows(), 2);
    }

    /// Deleting candidates the sample misses must not shorten the result: the
    /// speculative search is abandoned for the masked one, which returns `k`.
    #[rstest]
    #[case::ef_equals_k(10, 1)]
    #[case::larger_ef(50, 9)]
    fn test_deletion_sample_miss_keeps_k(#[case] ef: usize, #[case] deleted_count: usize) {
        const TOTAL: usize = 1024;
        const DIM: usize = 32;
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let store = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        let query = fsl.value(0);
        let params = HnswQueryParams {
            ef,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let sampled: Vec<u64> = (0..64_u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % TOTAL as u64)
            .collect();
        let (candidates, _) = hnsw
            .search_basic(query.clone(), 18, &params, None, &store)
            .unwrap();
        let deleted: Vec<u64> = candidates
            .iter()
            .map(|node| store.row_id(node.id))
            .filter(|id| !sampled.contains(id))
            .take(deleted_count)
            .collect();
        assert_eq!(deleted.len(), deleted_count);
        let filter = deletion_prefilter(deleted.clone());
        let share = sample_blocked_share(&filter.mask(), TOTAL, 64, |id| store.row_id(id));
        assert_eq!(share, 0.0);

        let (_, speculative_comparisons) = hnsw
            .search_past_deletions(&query, 10, &params, &store, filter.as_ref())
            .unwrap();
        assert!(speculative_comparisons > 0);
        let fallback_metrics = LocalMetricsCollector::default();
        let fallback = masked_prefilter(
            (0..TOTAL as u64)
                .filter(|id| !deleted.contains(id))
                .collect(),
        );
        let expected = hnsw
            .search(
                query.clone(),
                10,
                params,
                &store,
                fallback,
                &fallback_metrics,
            )
            .unwrap();
        let metrics = LocalMetricsCollector::default();
        let batch = hnsw
            .search(query, 10, params, &store, filter.clone(), &metrics)
            .unwrap();
        assert_eq!(batch.num_rows(), 10);
        assert_eq!(batch, expected);
        assert_eq!(
            metrics.comparisons.load(Ordering::Relaxed),
            speculative_comparisons + fallback_metrics.comparisons.load(Ordering::Relaxed)
        );
        let row_ids = batch[lance_core::ROW_ID]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values();
        assert!(row_ids.iter().all(|id| !deleted.contains(id)));
        assert_eq!(filter.row_id_scans.load(Ordering::Relaxed), 1);
    }

    /// A deletions-only mask is checked on the candidates of an unfiltered
    /// search whose beam is widened by the sampled share of deleted rows. Only
    /// dense deletions fall back to scanning the partition's row ids. The
    /// query is row 0, itself deleted in the sparse and moderate cases.
    #[rstest]
    #[case::sparse(|id| id % 200 != 0, 0)]
    #[case::moderate(|id| id % 10 >= 3, 0)]
    #[case::dense(|id| id % 8 == 7, 1)]
    fn test_search_past_deletions(#[case] passes: fn(u32) -> bool, #[case] row_id_scans: usize) {
        const DIM: usize = 32;
        const TOTAL: usize = 1024;
        let fsl = FixedSizeListArray::try_new_from_values(
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIM, [42; 32]),
            DIM as i32,
        )
        .unwrap();
        let store = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &store,
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        let k = 10;
        let query = fsl.value(0);
        let filter =
            deletion_prefilter((0..TOTAL as u64).filter(|id| !passes(*id as u32)).collect());

        let batch = hnsw
            .search(
                query.clone(),
                k,
                HnswQueryParams {
                    ef: 50,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                &store,
                filter.clone(),
                &NoOpMetricsCollector,
            )
            .unwrap();

        let row_ids = batch[lance_core::ROW_ID]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values();
        assert_eq!(row_ids.len(), k);
        assert!(row_ids.iter().all(|id| passes(*id as u32)));
        let truth = brute_force_topk_masked(&store, query, k, passes);
        let hits = row_ids
            .iter()
            .filter(|id| truth.contains(&(**id as u32)))
            .count();
        assert!(hits * 2 >= k, "recall {hits}/{k} below 0.5");
        assert_eq!(filter.row_id_scans.load(Ordering::Relaxed), row_id_scans);
    }

    /// The graph consists entirely of disconnected components. After the
    /// initial seeds, only a fresh passing component can supply each result.
    #[test]
    fn acorn_continues_in_unseen_components() {
        const ROWS: u32 = 1024;
        const K: usize = 20;
        let hnsw = line_graph(ROWS, 1);
        let store = CountingStorage::new(scalar_storage(
            (0..ROWS).map(|id| id as f32).collect(),
            DistanceType::L2,
        ));
        let metrics = LocalMetricsCollector::default();
        let params = HnswQueryParams {
            use_acorn: true,
            ..(&query_with(K, Some(K), None)).into()
        };
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![0.0])),
                K,
                params,
                &store,
                masked_prefilter((0..u64::from(ROWS)).step_by(2).collect()),
                &metrics,
            )
            .unwrap();
        let ids = batch[lance_core::ROW_ID]
            .as_primitive::<UInt64Type>()
            .values();
        assert_eq!(ids.len(), K);
        assert_eq!(ids[0], 0);
        assert!(ids.windows(2).all(|ids| ids[0] < ids[1]));
        assert!(ids.iter().all(|id| id % 2 == 0));
        // Every result was scored exactly once, including the entry point.
        assert_eq!(metrics.comparisons.load(Ordering::Relaxed), K);
        assert_eq!(store.take(), K);
    }

    /// Each case sits on the boundary of one reason to scan: one more passing
    /// row, or one more graph node, tips the choice to traversal. The graph
    /// has 2 upper levels, `m = 20` and `ef = 32`.
    #[rstest]
    // `ef` plus the upper levels' neighborhoods fill the beam with every passing row.
    #[case::beam_holds_every_passing_row(72, 100, 100, true, FilteredSearch::Flat)]
    #[case::beam_misses_a_passing_row(73, 100, 100, true, FilteredSearch::Acorn)]
    // 724^2 <= 32 * 16384 < 725^2.
    #[case::scan_cheaper_than_filling_beam(724, 16384, 16384, true, FilteredSearch::Flat)]
    #[case::filling_beam_cheaper(725, 16384, 16384, true, FilteredSearch::Acorn)]
    // Below a tenth of the rows, basic traversal scans instead.
    #[case::sparse_basic_mask(1637, 16384, 16384, false, FilteredSearch::Flat)]
    #[case::basic_mask_at_a_tenth(1638, 16384, 16384, false, FilteredSearch::Basic)]
    // ACORN has no sparse-mask safeguard.
    #[case::sparse_acorn_mask_traverses(1024, 16384, 16384, true, FilteredSearch::Acorn)]
    #[case::rows_beyond_graph(2000, 16384, 16383, true, FilteredSearch::Flat)]
    #[case::graph_covers_rows(2000, 16384, 16384, true, FilteredSearch::Acorn)]
    fn filtered_search_strategy_scans_when_cheaper(
        #[case] passing: usize,
        #[case] storage_len: usize,
        #[case] graph_len: usize,
        #[case] use_acorn: bool,
        #[case] expected: FilteredSearch,
    ) {
        assert_eq!(
            filtered_search_strategy(passing, storage_len, graph_len, 2, 20, 32, use_acorn),
            expected
        );
    }

    /// The passing rows sit at the far end of the graph from its entry point,
    /// so basic traversal would score every rejected row before reaching them.
    /// The sparse mask scans the passing rows instead, in both the built and the
    /// reloaded graph.
    #[test]
    fn sparse_tail_mask_bounds_basic_search_work() {
        const ROWS: u32 = 16_384;
        const PASSING: u32 = 1024;
        const K: usize = 10;
        let built = line_graph(ROWS, ROWS);
        let loaded = HNSW::load(built.to_batch().unwrap()).unwrap();
        let storage = CountingStorage::new(scalar_storage(
            (0..ROWS).map(|id| id as f32).collect(),
            DistanceType::L2,
        ));
        let query = query_with(K, Some(32), None);
        let tail = u64::from(ROWS - PASSING)..u64::from(ROWS);
        for graph in [&built, &loaded] {
            let metrics = LocalMetricsCollector::default();
            let batch = graph
                .search(
                    Arc::new(Float32Array::from(vec![0.0])),
                    K,
                    (&query).into(),
                    &storage,
                    masked_prefilter(tail.clone().collect()),
                    &metrics,
                )
                .unwrap();
            let ids = batch[lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values();
            assert_eq!(ids.as_ref(), tail.clone().take(K).collect::<Vec<_>>());
            assert_eq!(storage.take(), PASSING as usize);
            assert_eq!(
                metrics.comparisons.load(Ordering::Relaxed),
                PASSING as usize
            );
        }
    }

    #[rstest]
    #[case::small_beam(1024, 2, 4, false)]
    #[case::wide_beam(1024, 2, 300, true)]
    #[case::nearby_matches(16384, 5, 256, false)]
    #[case::sparse_mask(8192, 64, 4, true)]
    #[case::sparse_basic_mask_on_larger_partition(32768, 64, 4, true)]
    #[case::basic_graph_above_sparse_cutoff(2048, 8, 4, false)]
    fn filtered_search_cost_depends_on_beam_and_density(
        #[case] rows: u32,
        #[case] stride: usize,
        #[case] ef: usize,
        #[case] exact_scan: bool,
    ) {
        let hnsw = line_graph(rows, rows);
        let store = CountingStorage::new(scalar_storage(
            (0..rows).map(|id| id as f32).collect(),
            DistanceType::L2,
        ));
        let batch = hnsw
            .search(
                Arc::new(Float32Array::from(vec![0.0])),
                4,
                (&query_with(4, Some(ef), None)).into(),
                &store,
                masked_prefilter((0..u64::from(rows)).step_by(stride).collect()),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let ids = batch[lance_core::ROW_ID]
            .as_primitive::<UInt64Type>()
            .values();
        let stride_id = stride as u64;
        assert_eq!(ids.as_ref(), &[0, stride_id, 2 * stride_id, 3 * stride_id]);
        let passing = (rows as usize).div_ceil(stride);
        let scored = store.take();
        if exact_scan {
            assert_eq!(scored, passing);
        } else {
            assert!(scored < passing);
        }
    }

    /// Every fresh `level_offsets` range must exactly delimit the rows emitted
    /// for that HNSW level (issue #5156).
    #[test]
    fn test_level_offsets_match_serialized_levels() {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;

        const DIM: usize = 32;
        const TOTAL: usize = 512;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();

        // The scenario only exists on a multi-level graph.
        assert!(
            builder.max_level() >= 2,
            "expected a multi-level graph (got max_level {})",
            builder.max_level()
        );

        let batch = builder.to_batch().unwrap();
        let metadata = builder.metadata();
        assert_eq!(
            *metadata.level_offsets.last().unwrap(),
            batch.num_rows(),
            "level offsets must cover every serialized row",
        );

        let nodes = builder.nodes().unwrap();
        for level in 0..builder.max_level() as usize {
            let start = metadata.level_offsets[level];
            let end = metadata.level_offsets[level + 1];
            let level_batch = batch.slice(start, end - start);
            let ids = level_batch.column(0).as_primitive::<UInt32Type>();
            let expected_ids = nodes
                .iter()
                .enumerate()
                .filter_map(|(id, node)| (level < node.level_neighbors.len()).then_some(id as u32))
                .collect::<Vec<_>>();

            assert_eq!(
                ids.values().as_ref(),
                expected_ids.as_slice(),
                "serialized ids do not match level {level}",
            );
            assert_eq!(builder.num_nodes(level), expected_ids.len());
        }
    }

    /// Version-1 readers use the configured max level to index serialized
    /// level batches directly. Empty trailing ranges keep that persisted
    /// shape while current readers use only the sampled, non-empty height.
    #[test]
    fn test_metadata_preserves_configured_empty_levels() {
        const CONFIGURED_LEVELS: usize = 7;
        let params = HnswBuildParams::default().max_level(CONFIGURED_LEVELS as u16);
        let hnsw = HNSW::from_parts(params, vec![GraphBuilderNode::new(0, 1)], vec![1], 0);

        assert_eq!(hnsw.max_level(), 1);
        let metadata = hnsw.metadata();
        assert_eq!(metadata.level_offsets.len(), CONFIGURED_LEVELS + 1);
        assert_eq!(metadata.level_offsets[0], 0);
        assert!(
            metadata.level_offsets[1..]
                .iter()
                .all(|offset| *offset == 1)
        );

        let loaded = HNSW::load(hnsw.to_batch().unwrap()).unwrap();
        assert_eq!(loaded.max_level(), 1);
        match &loaded.inner.graph {
            HnswGraph::Loaded(graph) => {
                assert_eq!(graph.level_neighbors.len(), CONFIGURED_LEVELS);
                assert_eq!(graph.level_count[0], 1);
                assert!(graph.level_count[1..].iter().all(|count| *count == 0));
            }
            HnswGraph::Built(_) => panic!("expected an Arrow-backed loaded graph"),
        }
    }

    /// Indices written before issue #5156 was fixed omitted the entry point
    /// from every upper-level count. Loading those misaligned slices must keep
    /// the previous id-keyed, last-write-wins behavior.
    #[test]
    fn test_load_legacy_misaligned_level_offsets() {
        const DIM: usize = 32;
        const TOTAL: usize = 512;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        assert!(builder.max_level() >= 2);

        let loaded = HNSW::load(builder.to_legacy_batch().unwrap()).unwrap();
        assert!(matches!(loaded.inner.graph, HnswGraph::Loaded(_)));
        assert!(loaded.top_level_node().is_none());
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let entry_point = builder.inner.entry_point as usize;
        let query_indices = [0, 1, TOTAL / 3, TOTAL - 1]
            .into_iter()
            .filter(|query_index| *query_index != entry_point)
            .take(3)
            .collect::<Vec<_>>();
        assert_eq!(query_indices.len(), 3);
        for query_index in query_indices {
            let query = fsl.value(query_index);
            let (builder_results, _) = builder
                .search_basic(query.clone(), 10, &params, None, store.as_ref())
                .unwrap();
            let (loaded_results, _) = loaded
                .search_basic(query, 10, &params, None, store.as_ref())
                .unwrap();
            assert_eq!(builder_results, loaded_results);
        }
    }

    /// `load()` must reject a batch whose level-0 `__vector_id` no longer
    /// matches the row index. The `LevelLookup::Dense` fast path relies on
    /// `row == id`, and the old `debug_assert!` was compiled out of release
    /// builds -- so a corrupt batch must fail at the `load()` boundary instead
    /// of silently searching the wrong neighbor lists.
    #[tokio::test]
    async fn test_load_rejects_misaligned_level0_id() {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;

        const DIM: usize = 16;
        const TOTAL: usize = 256;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(20).ef_construction(50),
        )
        .unwrap();

        let batch = builder.to_batch().unwrap();
        // Row 0 is always a level-0 node; break its `__vector_id == row`
        // invariant while preserving the (metadata-bearing) schema.
        let mut ids = batch
            .column(0)
            .as_primitive::<UInt32Type>()
            .values()
            .to_vec();
        ids[0] = ids.len() as u32;
        let mut columns = batch.columns().to_vec();
        columns[0] = Arc::new(UInt32Array::from(ids));
        let corrupted = RecordBatch::try_new(batch.schema(), columns).unwrap();

        assert!(
            HNSW::load(corrupted).is_err(),
            "load() must reject a misaligned level-0 __vector_id"
        );
    }

    /// A graph whose nodes outrun its storage must be refused, not faulted.
    ///
    /// Node ids are storage row numbers, so scoring a node past the last row
    /// indexes out of bounds and panics the worker rather than failing the
    /// query. The entry point is scored before any traversal decision, so the
    /// refusal has to come first. Storage with rows the graph never reached is
    /// left alone -- that direction is safe and ordinary.
    #[test]
    fn search_refuses_a_graph_its_storage_cannot_cover() {
        const DIM: usize = 16;
        const NODES: usize = 256;
        let build_store = |rows: usize| {
            let fsl = FixedSizeListArray::try_new_from_values(
                generate_random_array(rows * DIM),
                DIM as i32,
            )
            .unwrap();
            Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2))
        };

        let full = build_store(NODES);
        let hnsw = HNSW::index_vectors(
            full.as_ref(),
            HnswBuildParams::default().num_edges(20).ef_construction(50),
        )
        .unwrap();
        assert_eq!(hnsw.len(), NODES);

        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let query = Arc::new(generate_random_array(DIM)) as ArrayRef;

        // Storage short of the graph: refused with a message, never scored.
        let short = build_store(NODES / 4);
        let refused = hnsw.search_basic(query.clone(), 10, &params, None, short.as_ref());
        let message = refused
            .expect_err("a graph its storage cannot cover must be refused")
            .to_string();
        assert!(
            message.contains("no vector to score"),
            "the error has to name the defect, got: {message}"
        );

        // The safe direction, and the matching one, both still search.
        let over = build_store(NODES * 2);
        for storage in [full.as_ref(), over.as_ref()] {
            let (results, _) = hnsw
                .search_basic(query.clone(), 10, &params, None, storage)
                .expect("storage that covers the graph must search");
            assert!(!results.is_empty());
        }
    }

    /// The domain scan must see only the rows it was handed.
    ///
    /// Each level is a slice of the concatenated batch, and `ListArray::values()`
    /// hands back the whole child array regardless of the slice, so a scan over
    /// it would count another level's ids.
    #[test]
    fn neighbors_within_domain_counts_only_the_sliced_rows() {
        use arrow::array::{ListBuilder, UInt32Builder};
        use arrow_array::Array;

        use super::neighbors_within_domain;

        const NODE_COUNT: usize = 4;
        let mut builder = ListBuilder::with_capacity(UInt32Builder::new(), 4);
        // Rows 0..2 stay inside the domain; rows 2..4 do not.
        builder.append_value([Some(0u32), Some(1)]);
        builder.append_value([Some(2u32), Some(3)]);
        builder.append_value([Some(99u32)]);
        builder.append_value([Some(100u32)]);
        let all = builder.finish();

        let clean = all.slice(0, 2);
        let (out, dropped) = neighbors_within_domain(&clean, NODE_COUNT);
        assert_eq!(dropped, 0, "a clean slice must report no dropped ids");
        assert_eq!(out.len(), 2);
        assert_eq!(out.value(0).len(), 2, "a clean slice keeps its ids");

        let dirty = all.slice(2, 2);
        let (out, dropped) = neighbors_within_domain(&dirty, NODE_COUNT);
        assert_eq!(dropped, 2, "both out-of-domain ids are counted");
        assert_eq!(out.value(0).len(), 0, "the bad id is gone");
        assert_eq!(out.value(1).len(), 0);
    }

    #[test]
    fn neighbors_within_domain_handles_nulls_slices_and_capacity() {
        fn assert_neighbors(
            name: &str,
            out: &ListArray,
            expected_offsets: &[i32],
            expected_values: &[u32],
            expected_nulls: Option<&[bool]>,
        ) {
            assert_eq!(out.offsets().as_ref(), expected_offsets, "{name}: offsets");
            let values = out.values().as_primitive::<UInt32Type>();
            assert_eq!(values.null_count(), 0, "{name}: child nulls");
            assert_eq!(values.values(), expected_values, "{name}: values");
            match expected_nulls {
                None => assert!(out.nulls().is_none(), "{name}: expected no null buffer"),
                Some(valid) => {
                    let nulls = out.nulls().expect("expected null buffer");
                    let actual: Vec<bool> = (0..out.len()).map(|i| nulls.is_valid(i)).collect();
                    assert_eq!(actual.as_slice(), valid, "{name}: nulls");
                }
            }
        }

        // Empty ListArray.
        let empty = ListBuilder::new(UInt32Builder::new()).finish();
        let (out, dropped) = neighbors_within_domain(&empty, 4);
        assert_eq!(dropped, 0);
        assert_neighbors("empty", &out, &[0], &[], None);

        // Partial dropped without row nulls.
        let mut b = ListBuilder::new(UInt32Builder::new());
        b.append_value([Some(0u32), Some(9), Some(1)]);
        b.append_value([Some(2u32), Some(3)]);
        b.append_value([Some(10u32)]);
        let (out, dropped) = neighbors_within_domain(&b.finish(), 4);
        assert_eq!(dropped, 2);
        assert_neighbors("partial_dropped", &out, &[0, 2, 4, 4], &[0, 1, 2, 3], None);

        // Partial row nulls.
        let mut b = ListBuilder::new(UInt32Builder::new());
        b.append_null();
        b.append_value([Some(1u32), Some(99), Some(2)]);
        b.append_null();
        b.append_value([Some(3u32)]);
        let (out, dropped) = neighbors_within_domain(&b.finish(), 4);
        assert_eq!(dropped, 1);
        assert_neighbors(
            "partial_row_nulls",
            &out,
            &[0, 0, 2, 2, 3],
            &[1, 2, 3],
            Some(&[false, true, false, true]),
        );

        // All row nulls.
        let mut b = ListBuilder::new(UInt32Builder::new());
        b.append_null();
        b.append_null();
        let (out, dropped) = neighbors_within_domain(&b.finish(), 4);
        assert_eq!(dropped, 0);
        assert_neighbors(
            "all_row_nulls",
            &out,
            &[0, 0, 0],
            &[],
            Some(&[false, false]),
        );

        // Null row spanning a large non-empty child range must not inflate output capacity.
        const NULL_SPAN: usize = 65_536;
        let mut raw = vec![0u32; NULL_SPAN + 1];
        raw[NULL_SPAN] = 2; // single out-of-domain id on the valid row
        let list_with_large_null_span = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt32, true)),
            OffsetBuffer::new(vec![0i32, NULL_SPAN as i32, (NULL_SPAN + 1) as i32].into()),
            Arc::new(UInt32Array::from(raw)),
            Some(NullBuffer::from(vec![false, true])),
        );
        let (out, dropped) = neighbors_within_domain(&list_with_large_null_span, 2);
        assert_eq!(dropped, 1);
        assert_neighbors(
            "large_null_span",
            &out,
            &[0, 0, 0],
            &[],
            Some(&[false, true]),
        );
        assert!(
            out.values().to_data().buffers()[0].capacity() < NULL_SPAN * std::mem::size_of::<u32>(),
            "output buffer must not reserve capacity for null-row values"
        );

        // Sliced ListArray with non-zero offsets[0] and an all-true validity bitmap.
        let mut b = ListBuilder::new(UInt32Builder::new());
        b.append_value([Some(0u32)]); // ensure offsets[0] > 0 after slicing
        b.append_null(); // ensure the backing array has a validity buffer
        b.append_value([Some(0u32), Some(10)]);
        b.append_value([Some(2u32), Some(20), Some(3)]);
        let sliced_all_valid = b.finish().slice(2, 2);
        assert!(sliced_all_valid.offsets()[0] > 0);
        assert_eq!(sliced_all_valid.null_count(), 0);
        assert!(sliced_all_valid.nulls().is_some());
        let (out, dropped) = neighbors_within_domain(&sliced_all_valid, 4);
        assert_eq!(dropped, 2);
        assert_neighbors(
            "sliced_all_valid_bitmap",
            &out,
            &[0, 1, 3],
            &[0, 2, 3],
            None,
        );

        // Sliced ListArray with non-zero offsets[0] and actual row nulls.
        let mut b = ListBuilder::new(UInt32Builder::new());
        b.append_value([Some(0u32)]); // ensure offsets[0] > 0 after slicing
        b.append_null();
        b.append_value([Some(1u32), Some(99), Some(2)]);
        b.append_null();
        b.append_value([Some(3u32)]);
        let sliced_with_nulls = b.finish().slice(1, 4);
        assert!(sliced_with_nulls.offsets()[0] > 0);
        assert!(sliced_with_nulls.null_count() > 0);
        let (out, dropped) = neighbors_within_domain(&sliced_with_nulls, 4);
        assert_eq!(dropped, 1);
        assert_neighbors(
            "sliced_with_nulls",
            &out,
            &[0, 0, 2, 2, 3],
            &[1, 2, 3],
            Some(&[false, true, false, true]),
        );

        // Child UInt32Array containing null elements (previous behavior ignores child null bitmap).
        let child = UInt32Array::from(vec![Some(0), None, Some(10), Some(2), Some(99)]);
        let list_with_child_nulls = ListArray::new(
            Arc::new(Field::new("item", DataType::UInt32, true)),
            OffsetBuffer::new(vec![0i32, 3, 5].into()),
            Arc::new(child),
            None::<NullBuffer>,
        );
        let (out, dropped) = neighbors_within_domain(&list_with_child_nulls, 4);
        assert_eq!(dropped, 2);
        assert_neighbors("child_nulls", &out, &[0, 2, 3], &[0, 0, 2], None);
    }

    /// A dangling neighbor id must be gone before search, not caught at lookup.
    ///
    /// Traversal scores a neighbor before it is ever looked up as a node, so a
    /// guard inside the node lookup runs too late -- the id has already reached
    /// the distance calculator. Indices written before the writer bounded its
    /// own snapshot carry such edges, so `load()` drops them and the query
    /// still answers.
    #[tokio::test]
    async fn test_load_drops_neighbor_ids_outside_the_graph() {
        use arrow::array::{AsArray, ListBuilder, UInt32Builder};
        use arrow::datatypes::UInt32Type;
        use arrow_array::Array;

        const DIM: usize = 16;
        const TOTAL: usize = 256;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(20).ef_construction(50),
        )
        .unwrap();
        let batch = builder.to_batch().unwrap();

        // Put an out-of-domain edge on every node, the shape a writer that
        // snapshotted a node count while reading adjacency live would persist.
        // Every node, so whichever ones traversal expands, it scores the bad id
        // -- `FlatFloatStorage::dist_calculator` panics on an id past its rows.
        let neighbors = batch.column(1).as_list::<i32>();
        let mut rebuilt = ListBuilder::with_capacity(UInt32Builder::new(), neighbors.len());
        for row in 0..neighbors.len() {
            let ids = neighbors.value(row);
            let ids = ids.as_primitive::<UInt32Type>();
            let mut ids: Vec<u32> = ids.values().to_vec();
            ids.insert(0, TOTAL as u32 + 7);
            rebuilt.append_value(ids.into_iter().map(Some));
        }
        let mut columns = batch.columns().to_vec();
        columns[1] = Arc::new(rebuilt.finish());
        // `__distance` is now shorter than `__neighbors` per row, which search
        // does not read; the ids are what traversal follows.
        let corrupted = RecordBatch::try_new(batch.schema(), columns).unwrap();

        let corrupted_bytes = corrupted.get_array_memory_size();
        let clean_loaded = HNSW::load(batch.clone()).expect("the clean batch loads");
        let loaded = HNSW::load(corrupted).expect("a dangling edge must not fail the load");
        // A clean load borrows every level from its batch, so it charges little
        // beyond it. A repaired level owns its buffers, and they have to be
        // charged too or the index cache sizes itself from memory it is not
        // holding. Measured: ~0.3 KiB over for clean, ~38 KiB for repaired.
        let clean_over = clean_loaded.deep_size_of() - batch.get_array_memory_size();
        let repaired_over = loaded.deep_size_of() - corrupted_bytes;
        assert!(
            clean_over < 1024,
            "a clean load keeps its levels zero-copy, but charged {clean_over} bytes over its batch"
        );
        assert!(
            repaired_over > 16 * 1024,
            "a repaired load must charge the buffers it owns, but charged only \
             {repaired_over} bytes over its batch"
        );

        assert_eq!(loaded.len(), TOTAL);
        // Searching has to answer rather than panic on the out-of-domain id.
        let query = Arc::new(generate_random_array(DIM)) as ArrayRef;
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let (results, _) = loaded
            .search_basic(query, 10, &params, None, store.as_ref())
            .expect("search must survive a dropped edge");
        assert!(!results.is_empty(), "the query still returns neighbors");
    }

    /// `load()` must reject metadata whose `entry_point` is out of range for
    /// the node count: it indexes the `Dense` level-0 lookup directly, so an
    /// out-of-range value would read past the level-0 neighbor buffer at search
    /// time.
    #[tokio::test]
    async fn test_load_rejects_out_of_range_entry_point() {
        const DIM: usize = 16;
        const TOTAL: usize = 256;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(20).ef_construction(50),
        )
        .unwrap();

        let batch = builder.to_batch().unwrap();
        let mut md: HnswMetadata = serde_json::from_str(
            batch
                .schema_ref()
                .metadata()
                .get(HNSW_METADATA_KEY)
                .unwrap(),
        )
        .unwrap();
        // Valid entry points are `[0, N)`; `level_offsets[1]` == N is one past.
        let n = md.level_offsets[1];
        md.entry_point = n as u32;
        let corrupted = with_hnsw_metadata(&batch, md);

        assert!(
            HNSW::load(corrupted).is_err(),
            "load() must reject an out-of-range entry_point"
        );
    }

    /// An empty index round-trips: 0-row `to_batch` -> `load` -> empty graph.
    #[tokio::test]
    async fn test_loaded_empty_index() {
        const DIM: usize = 16;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(0), DIM as i32).unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(store.as_ref(), HnswBuildParams::default()).unwrap();
        assert!(builder.is_empty());

        let batch = builder.to_batch().unwrap();
        assert_eq!(batch.num_rows(), 0);

        let loaded = HNSW::load(batch).unwrap();
        assert!(loaded.is_empty());
        assert_eq!(loaded.len(), 0);
        // A 0-row load short-circuits to the empty (Built) graph.
        assert!(!matches!(loaded.inner.graph, HnswGraph::Loaded(_)));
        assert_eq!(loaded.to_batch().unwrap().num_rows(), 0);
    }

    /// build -> `to_batch` (b1) -> `load` -> `to_batch` (b2) must satisfy
    /// `b1 == b2`, and the round-tripped batch must reload and search
    /// identically. This is exactly the IVF partition-cache path:
    /// `ivf/partition_serde.rs` calls `to_batch()` on a *loaded* index.
    #[tokio::test]
    async fn test_to_batch_roundtrip_loaded() {
        const DIM: usize = 24;
        const TOTAL: usize = 1500;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl.clone(), DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(16).ef_construction(50),
        )
        .unwrap();

        let b1 = builder.to_batch().unwrap();
        let loaded = HNSW::load(b1.clone()).unwrap();
        assert!(matches!(loaded.inner.graph, HnswGraph::Loaded(_)));
        let b2 = loaded.to_batch().unwrap();
        assert_eq!(b1, b2);

        let reloaded = HNSW::load(b2).unwrap();
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let query = fsl.value(7);
        let (a, _) = builder
            .search_basic(query.clone(), 10, &params, None, store.as_ref())
            .unwrap();
        let (b, _) = reloaded
            .search_basic(query, 10, &params, None, store.as_ref())
            .unwrap();
        assert_eq!(a, b);
    }

    /// Regression for the IVF partition-cache round-trip: a disk-loaded batch
    /// inherits extra schema metadata keys from the index file (e.g.
    /// `INDEX_METADATA_SCHEMA_KEY`, `IVF_METADATA_KEY`). `to_batch()` on the
    /// loaded graph must *merge* the HNSW key into that metadata rather than
    /// replacing it -- otherwise the new schema is not a superset of the
    /// current one and `RecordBatch::with_schema` fails with "target schema is
    /// not superset of current schema".
    #[tokio::test]
    async fn test_to_batch_loaded_preserves_extra_schema_metadata() {
        use super::HNSW_METADATA_KEY;

        const DIM: usize = 24;
        const TOTAL: usize = 512;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(16).ef_construction(50),
        )
        .unwrap();

        // Simulate the disk-load path (`ivf/v2.rs::load_partition_entry`):
        // the batch reaching `HNSW::load` carries the index file's schema
        // metadata in addition to the HNSW key.
        let built_batch = builder.to_batch().unwrap();
        let mut metadata = built_batch.schema_ref().metadata().clone();
        metadata.insert(
            "lance:index_metadata".to_string(),
            "{\"distance_type\":\"l2\"}".to_string(),
        );
        metadata.insert("lance:ivf".to_string(), "42".to_string());
        let schema = built_batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(metadata);
        let batch_with_extra =
            RecordBatch::try_new(Arc::new(schema), built_batch.columns().to_vec()).unwrap();

        let loaded = HNSW::load(batch_with_extra).unwrap();
        assert!(matches!(loaded.inner.graph, HnswGraph::Loaded(_)));

        // Before the fix this fails: the re-stamped schema dropped the extra
        // keys, so `with_schema`'s superset check rejected the round-trip.
        let out = loaded.to_batch().unwrap();
        let out_metadata = out.schema_ref().metadata();
        assert!(out_metadata.contains_key(HNSW_METADATA_KEY));
        assert_eq!(
            out_metadata.get("lance:index_metadata").map(String::as_str),
            Some("{\"distance_type\":\"l2\"}"),
        );
        assert_eq!(
            out_metadata.get("lance:ivf").map(String::as_str),
            Some("42")
        );

        // The HNSW key must still decode to valid metadata after the merge.
        let reloaded = HNSW::load(out).unwrap();
        assert_eq!(reloaded.len(), loaded.len());
    }

    /// The loaded graph shares the Arrow batch and reconstructs no per-node
    /// `Vec<GraphBuilderNode>` / `Vec<OrderedNode>`, so it is strictly
    /// lighter than the in-memory build representation.
    #[tokio::test]
    async fn test_loaded_graph_is_arrow_backed() {
        const DIM: usize = 32;
        const TOTAL: usize = 512;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let store = Arc::new(FlatFloatStorage::new(fsl, DistanceType::L2));
        let builder = HNSW::index_vectors(
            store.as_ref(),
            HnswBuildParams::default().num_edges(8).ef_construction(32),
        )
        .unwrap();
        assert!(!matches!(builder.inner.graph, HnswGraph::Loaded(_)));

        let loaded = HNSW::load(builder.to_batch().unwrap()).unwrap();
        assert!(matches!(loaded.inner.graph, HnswGraph::Loaded(_)));
        assert!(
            loaded.deep_size_of() < builder.deep_size_of(),
            "loaded graph ({}) should be lighter than built ({})",
            loaded.deep_size_of(),
            builder.deep_size_of(),
        );
    }

    fn query_with(k: usize, ef: Option<usize>, refine_factor: Option<u32>) -> Query {
        Query {
            column: "vector".to_string(),
            key: Arc::new(Float32Array::from(vec![0.0; 8])),
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef,
            refine_factor,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        }
    }

    #[rstest]
    #[case::floor_binds_at_search_shaped_k(10, None, None, DEFAULT_MIN_EF)]
    #[case::floor_stops_binding_by_k(1000, None, None, 1500)]
    #[case::floor_stops_binding_by_refine(10, None, Some(100), 1500)]
    #[case::explicit_ef_wins_below_the_floor(10, Some(15), None, 15)]
    #[case::explicit_ef_wins_above_the_floor(10, Some(4096), None, 4096)]
    fn default_ef_is_floored_but_never_overrides_the_caller(
        #[case] k: usize,
        #[case] ef: Option<usize>,
        #[case] refine_factor: Option<u32>,
        #[case] expected: usize,
    ) {
        let params = HnswQueryParams::from(&query_with(k, ef, refine_factor));
        assert_eq!(params.ef, expected);
    }

    #[rstest]
    #[case::partition_default(8192, None, None, DEFAULT_MIN_EF)]
    #[case::small_graph(128, None, None, 128)]
    #[case::refine_factor_dominates(1024, None, Some(100), 1500)]
    #[case::explicit_ef(8192, Some(31), None, 31)]
    fn resolve_ef_for_loaded_partition(
        #[case] rows: u32,
        #[case] ef: Option<usize>,
        #[case] refine: Option<u32>,
        #[case] expected: usize,
    ) {
        let index = line_graph(rows, rows);
        let query = query_with(10, ef, refine);
        let params = index.partition_query_params(&query, &query.key, 0.0);
        assert_eq!(params.ef, expected);
    }

    /// Wraps [FlatFloatStorage] so tests can observe whether the search path
    /// issued prefetches, which is otherwise invisible in the results.
    #[derive(Clone)]
    struct PrefetchCountingStorage {
        inner: FlatFloatStorage,
        prefetch_calls: Arc<AtomicUsize>,
    }

    struct PrefetchCountingCalc<'a> {
        inner: <FlatFloatStorage as VectorStore>::DistanceCalculator<'a>,
        prefetch_calls: &'a AtomicUsize,
    }

    impl DistCalculator for PrefetchCountingCalc<'_> {
        fn distance(&self, id: u32) -> f32 {
            self.inner.distance(id)
        }

        fn distance_all(&self, k_hint: usize) -> Vec<f32> {
            self.inner.distance_all(k_hint)
        }

        fn prefetch(&self, id: u32) {
            self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.prefetch(id);
        }
    }

    impl VectorStore for PrefetchCountingStorage {
        type DistanceCalculator<'a> = PrefetchCountingCalc<'a>;

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn schema(&self) -> &arrow_schema::SchemaRef {
            self.inner.schema()
        }

        fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch> + Send> {
            self.inner.to_batches()
        }

        fn len(&self) -> usize {
            self.inner.len()
        }

        fn distance_type(&self) -> DistanceType {
            self.inner.distance_type()
        }

        fn row_id(&self, id: u32) -> u64 {
            self.inner.row_id(id)
        }

        fn row_ids(&self) -> impl Iterator<Item = &u64> {
            self.inner.row_ids()
        }

        fn append_batch(&self, _batch: RecordBatch, _vector_column: &str) -> Result<Self> {
            unreachable!("not used by search tests")
        }

        fn dist_calculator(&self, query: ArrayRef, dist_q_c: f32) -> Self::DistanceCalculator<'_> {
            PrefetchCountingCalc {
                inner: self.inner.dist_calculator(query, dist_q_c),
                prefetch_calls: &self.prefetch_calls,
            }
        }

        fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
            PrefetchCountingCalc {
                inner: self.inner.dist_calculator_from_id(id),
                prefetch_calls: &self.prefetch_calls,
            }
        }
    }

    /// `search_basic` used to hardcode its bottom-level prefetch distance to
    /// `Some(2)`, so `prefetch_distance: None` silently kept prefetching
    /// (issue #8275). The counting storage observes what the results cannot.
    #[rstest]
    #[case::disabled(None, false)]
    #[case::enabled(Some(2), true)]
    fn test_search_basic_honors_prefetch_distance(
        #[case] prefetch_distance: Option<usize>,
        #[case] expect_prefetch: bool,
    ) {
        const DIM: usize = 16;
        const TOTAL: usize = 256;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let storage = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(
            &storage,
            HnswBuildParams {
                prefetch_distance,
                ..HnswBuildParams::default()
            },
        )
        .unwrap();

        let counting = PrefetchCountingStorage {
            inner: storage,
            prefetch_calls: Arc::new(AtomicUsize::new(0)),
        };
        let (results, _) = hnsw
            .search_basic(
                fsl.value(0),
                10,
                &HnswQueryParams {
                    ef: 50,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                },
                None,
                &counting,
            )
            .unwrap();
        assert_eq!(results.len(), 10);
        assert_eq!(
            counting.prefetch_calls.load(Ordering::Relaxed) > 0,
            expect_prefetch
        );
    }

    /// Prefetch is a pure cache hint: any distance (and any `do_prefetch`
    /// internals, such as its cache-line cap) must leave results identical.
    #[test]
    fn test_prefetch_distance_does_not_change_results() {
        const DIM: usize = 16;
        const TOTAL: usize = 256;
        const K: usize = 10;
        let fsl =
            FixedSizeListArray::try_new_from_values(generate_random_array(TOTAL * DIM), DIM as i32)
                .unwrap();
        let storage = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
        let hnsw = HNSW::index_vectors(&storage, HnswBuildParams::default()).unwrap();
        let params = HnswQueryParams {
            ef: 50,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };

        let mut visited_generator = VisitedGenerator::new(storage.len());
        let baseline: Vec<(u32, f32)> = hnsw
            .search_inner(
                fsl.value(1),
                K,
                &params,
                None,
                &mut visited_generator,
                &storage,
                None,
            )
            .unwrap()
            .0
            .iter()
            .map(|node| (node.id, node.dist.0))
            .collect();

        for prefetch_distance in [Some(1), Some(2), Some(64)] {
            let with_prefetch: Vec<(u32, f32)> = hnsw
                .search_inner(
                    fsl.value(1),
                    K,
                    &params,
                    None,
                    &mut visited_generator,
                    &storage,
                    prefetch_distance,
                )
                .unwrap()
                .0
                .iter()
                .map(|node| (node.id, node.dist.0))
                .collect();
            assert_eq!(
                baseline, with_prefetch,
                "results changed with prefetch_distance={prefetch_distance:?}"
            );
        }
    }

    /// Single-pass `HNSW::to_batch()` must produce byte-for-byte identical
    /// columns and metadata to per-level `RecordBatch` construction +
    /// `concat_batches` across empty, single-level, and multi-level graphs,
    /// and must round-trip cleanly through `HNSW::load`.
    #[test]
    fn test_hnsw_to_batch_single_pass_matches_per_level_and_roundtrips() {
        use std::collections::HashMap;

        use arrow::array::{ListBuilder, UInt32Builder};
        use arrow::compute::concat_batches;

        fn reference_per_level_to_batch(hnsw: &HNSW) -> RecordBatch {
            let HnswGraph::Built(nodes) = &hnsw.inner.graph else {
                panic!("expected freshly built HNSW graph");
            };
            let mut vector_id_builder = UInt32Builder::with_capacity(hnsw.len());
            let mut neighbors_builder =
                ListBuilder::with_capacity(UInt32Builder::new(), hnsw.len());
            let mut distances_builder =
                ListBuilder::with_capacity(arrow_array::builder::Float32Builder::new(), hnsw.len());
            let mut batches = Vec::with_capacity(hnsw.max_level() as usize);
            for level in 0..hnsw.max_level() {
                let level = level as usize;
                for (id, node) in nodes.iter().enumerate() {
                    if level >= node.level_neighbors.len() {
                        continue;
                    }
                    let neighbors = node.level_neighbors[level].iter().map(|n| Some(*n));
                    let distances = node.level_neighbors_ranked[level]
                        .iter()
                        .map(|n| Some(n.dist.0));
                    vector_id_builder.append_value(id as u32);
                    neighbors_builder.append_value(neighbors);
                    distances_builder.append_value(distances);
                }
                batches.push(
                    RecordBatch::try_new(
                        HNSW::schema(),
                        vec![
                            Arc::new(vector_id_builder.finish()),
                            Arc::new(neighbors_builder.finish()),
                            Arc::new(distances_builder.finish()),
                        ],
                    )
                    .unwrap(),
                );
            }
            let metadata = hnsw.metadata();
            let metadata = serde_json::to_string(&metadata).unwrap();
            let schema = HNSW::schema()
                .as_ref()
                .clone()
                .with_metadata(HashMap::from([(HNSW_METADATA_KEY.to_string(), metadata)]));
            let batch = concat_batches(&HNSW::schema(), batches.iter()).unwrap();
            batch.with_schema(Arc::new(schema)).unwrap()
        }

        const DIM: usize = 16;
        for (label, total, max_level) in [
            ("empty", 0usize, 1u16),
            ("single_level", 64usize, 1u16),
            ("multi_level", 256usize, 7u16),
        ] {
            let fsl = FixedSizeListArray::try_new_from_values(
                generate_random_array(total * DIM),
                DIM as i32,
            )
            .unwrap();
            let storage = FlatFloatStorage::new(fsl.clone(), DistanceType::L2);
            let hnsw = HNSW::index_vectors(
                &storage,
                HnswBuildParams {
                    max_level,
                    ..HnswBuildParams::default()
                },
            )
            .unwrap();

            let actual = hnsw.to_batch().unwrap();
            let expected = reference_per_level_to_batch(&hnsw);

            assert_eq!(
                actual.schema(),
                expected.schema(),
                "{label}: schema mismatch"
            );
            assert_eq!(
                actual.num_rows(),
                expected.num_rows(),
                "{label}: row count mismatch"
            );
            for col in 0..expected.num_columns() {
                assert_eq!(
                    actual.column(col).as_ref(),
                    expected.column(col).as_ref(),
                    "{label}: column {col} mismatch"
                );
            }

            let loaded = HNSW::load(actual).unwrap();
            assert_eq!(loaded.len(), hnsw.len(), "{label}: loaded len mismatch");
            if total > 0 {
                let query_params = HnswQueryParams {
                    ef: 32,
                    lower_bound: None,
                    upper_bound: None,
                    dist_q_c: 0.0,
                    use_acorn: false,
                    rq_graph_scoring: Default::default(),
                };
                let (built_res, _) = hnsw
                    .search_basic(fsl.value(0), 5, &query_params, None, &storage)
                    .unwrap();
                let (loaded_res, _) = loaded
                    .search_basic(fsl.value(0), 5, &query_params, None, &storage)
                    .unwrap();
                assert_eq!(built_res, loaded_res, "{label}: loaded search mismatch");
            }
        }
    }

    /// A graph in which every node is reachable from the entry point (the
    /// guarantee of [`connect_stranded_level0`]) but the level-1 descent ends
    /// inside a closed cluster with no level-0 edge leading out of it.
    ///
    /// Node 0 is the entry point at x = 100, nodes 1..=5 form the closed
    /// cluster at x = 0..=4, and nodes 6..20 are a chain at x = 10..=23.
    fn closed_cluster_graph() -> (HNSW, FlatFloatStorage) {
        const N: u32 = 20;
        let xs = (0..N).flat_map(|id| {
            let x = match id {
                0 => 100.0,
                1..=5 => (id - 1) as f32,
                _ => (id + 4) as f32,
            };
            [x, 0.0]
        });
        let values = Float32Array::from(xs.collect::<Vec<_>>());
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let store = FlatFloatStorage::new(fsl, DistanceType::L2);

        let nodes = (0..N)
            .map(|id| {
                let mut node = GraphBuilderNode::new(id, 2);
                let bottom: Vec<u32> = match id {
                    0 => vec![1, 6],
                    1..=5 => (1..=5).filter(|other| *other != id).collect(),
                    6 => vec![7],
                    19 => vec![18],
                    _ => vec![id - 1, id + 1],
                };
                node.bottom_neighbors = Arc::new(bottom);
                node.level_neighbors[0] = node.bottom_neighbors.clone();
                node.level_neighbors[1] = Arc::new(match id {
                    0 => vec![1],
                    1 => vec![0],
                    _ => vec![],
                });
                node
            })
            .collect();
        let params = HnswBuildParams {
            max_level: 2,
            m: 4,
            ef_construction: 10,
            prefetch_distance: None,
        };
        let hnsw = HNSW::from_parts(params, nodes, vec![N as usize, 2], 0);
        (hnsw, store)
    }

    fn closed_cluster_search(
        k: usize,
        ef: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        prefilter: Arc<dyn PreFilter>,
    ) -> Vec<u64> {
        let (hnsw, store) = closed_cluster_graph();
        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.0, 0.0]));
        let params = HnswQueryParams {
            ef,
            lower_bound,
            upper_bound,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let row_ids = |hnsw: &HNSW| {
            let batch = hnsw
                .search(
                    query.clone(),
                    k,
                    params,
                    &store,
                    prefilter.clone(),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            batch[lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec()
        };
        // Queries run against the graph as read back from disk.
        let loaded = HNSW::load(hnsw.to_batch().unwrap()).unwrap();
        let results = row_ids(&loaded);
        assert_eq!(results, row_ids(&hnsw), "built and loaded graphs differ");
        results
    }

    #[rstest]
    // The cluster holds fewer than k rows.
    #[case::underfilled_k(8, 8, (1..=8).collect())]
    // The cluster holds k rows but cannot fill the beam.
    #[case::underfilled_beam(3, 16, vec![1, 2, 3])]
    // Fewer rows exist than were asked for: return each of them once.
    #[case::fewer_rows_than_k(50, 50, (1..20).chain([0]).collect())]
    fn test_search_leaves_closed_cluster(
        #[case] k: usize,
        #[case] ef: usize,
        #[case] expected: Vec<u64>,
    ) {
        let results = closed_cluster_search(k, ef, None, None, Arc::new(NoFilter));
        assert_eq!(results, expected);
    }

    #[rstest]
    // Squared distances: [9, 169) admits x = 3, 4, 10, 11 and 12.
    #[case::range(Some(9.0), Some(169.0), vec![4, 5, 6, 7, 8])]
    // Only rows of the closed cluster are in range: nothing is padded.
    #[case::range_inside_cluster(None, Some(5.0), vec![1, 2, 3])]
    fn test_search_leaves_closed_cluster_within_distance_range(
        #[case] lower_bound: Option<f32>,
        #[case] upper_bound: Option<f32>,
        #[case] expected: Vec<u64>,
    ) {
        let results = closed_cluster_search(8, 8, lower_bound, upper_bound, Arc::new(NoFilter));
        assert_eq!(results, expected);
    }

    #[rstest]
    // Deletions of rows on both sides of the cluster boundary.
    #[case::deletions(true, vec![2, 7], vec![1, 3, 4, 5, 6, 8, 9, 10])]
    // A filter leaving fewer than k rows returns exactly those.
    #[case::filter_shortage(false, (0..20).filter(|id| ![2, 4, 9, 15].contains(id)).collect(), vec![2, 4, 9, 15])]
    // A filter dense enough to traverse the graph instead of scanning it.
    #[case::filter(false, vec![1, 6], vec![2, 3, 4, 5, 7, 8, 9, 10])]
    fn test_search_leaves_closed_cluster_with_prefilter(
        #[case] deletions_only: bool,
        #[case] blocked: Vec<u64>,
        #[case] expected: Vec<u64>,
    ) {
        let prefilter = MaskPreFilter {
            mask: Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter(blocked))),
            deletions_only,
            row_id_scans: AtomicUsize::new(0),
            prepared: None,
        };
        let results = closed_cluster_search(8, 8, None, None, Arc::new(prefilter));
        assert_eq!(results, expected);
    }
}

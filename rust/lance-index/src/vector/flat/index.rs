// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Flat Vector Index.
//!

use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::collections::BinaryHeap;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, ROW_ID_FIELD, Result};
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::DistanceType;
use serde::{Deserialize, Serialize};

use crate::{
    metrics::{IndexTimer, IndexTiming, MetricsCollector},
    prefilter::PreFilter,
    vector::{
        ApproxMode, DIST_COL, PartitionSearchCandidate, PartitionSearchResult, Query,
        graph::{OrderedFloat, OrderedNode},
        quantizer::{Quantization, QuantizationType, Quantizer, QuantizerMetadata},
        storage::{
            DistCalculator, DistanceCalculatorOptions, QueryResidual, QueryScratch, VectorStore,
        },
        v3::subindex::IvfSubIndex,
    },
};

use super::storage::{FLAT_COLUMN, FlatBinStorage, FlatFloatStorage};

/// Collect partition offsets for the scoring kernels. When a prepared
/// interval view covers the partition, it avoids the generic bitmap lookup.
/// Other masks and short partitions retain bulk bitmap selection.
fn select_partition_offsets(
    prefilter: &dyn PreFilter,
    storage: &impl VectorStore,
    offsets: &mut Vec<u32>,
) {
    let row_ids = storage.row_ids();
    if let Some(prepared) = prefilter
        .is_mask_equivalent()
        .then(|| prefilter.prepared_mask())
        .flatten()
        .filter(|view| view.is_dense_selection_eligible(row_ids.size_hint().0))
    {
        offsets.clear();
        // An index partition contains fewer than u32::MAX rows.
        offsets.extend(row_ids.enumerate().filter_map(|(position, &row_id)| {
            prepared.selected(row_id).then_some(position as u32)
        }));
    } else if let Some(rows) = storage.row_ids_slice() {
        prefilter.filter_row_offsets_into(rows, offsets);
    } else {
        prefilter.mask().selected_offsets_into(row_ids, offsets);
    }
}

#[cfg(test)]
#[inline(always)]
fn push_candidate_local<T: Eq>(
    res: &mut BinaryHeap<OrderedNode<T>>,
    k: usize,
    candidate: T,
    dist: OrderedFloat,
) {
    if k == 0 {
        return;
    }
    if res.len() < k {
        res.push(OrderedNode::new(candidate, dist));
    } else if res.peek().is_some_and(|node| node.dist > dist) {
        res.pop();
        res.push(OrderedNode::new(candidate, dist));
    }
}

/// Inserts a candidate into `res` using a register-cached rejection threshold
/// while preserving the exact `pop` + `push` heap replacement order for tied
/// distances.
#[inline(always)]
fn push_candidate_with_threshold<T: Eq>(
    res: &mut BinaryHeap<OrderedNode<T>>,
    k: usize,
    max_dist: &mut Option<OrderedFloat>,
    candidate: impl FnOnce() -> T,
    dist: OrderedFloat,
) {
    if k == 0 {
        return;
    }
    if let Some(worst) = *max_dist {
        if dist < worst {
            res.pop();
            res.push(OrderedNode::new(candidate(), dist));
            *max_dist = res.peek().map(|node| node.dist);
        }
    } else {
        res.push(OrderedNode::new(candidate(), dist));
        if res.len() == k {
            *max_dist = res.peek().map(|node| node.dist);
        }
    }
}

/// A Flat index is any index that stores no metadata, and
/// during query, it simply scans over the storage and returns the top k results
#[derive(Debug, Clone, Default, DeepSizeOf)]
pub struct FlatIndex {}

use std::sync::LazyLock;

static ANN_SEARCH_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Schema::new(vec![
        Field::new(DIST_COL, DataType::Float32, true),
        ROW_ID_FIELD.clone(),
    ])
    .into()
});

/// A partition goes through the screened top-k scan only when it has more
/// than this many rows per result. Screening computes a quantized sum for every
/// row and then rescores its candidates exactly, in SIMD chunks of 16; with few
/// rows per result most rows end up rescored, so the quantization and sums
/// cost more than the scoring they skip. With 4-bit PQ at m=96 it lost to the
/// bulk scan at 2.5 rows per result on x86 (won on Graviton3), and won on both
/// at 5. Those ratios were measured when this routing was added, before later
/// changes to candidate selection and the kernels, and have not been re-tuned.
const MIN_ROWS_PER_RESULT_FOR_TOPK_SCAN: usize = 4;

/// Marker schema for the flat index, which stores no data of its own.
static FLAT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Schema::new(vec![Field::new("__flat_marker", DataType::UInt64, false)]).into()
});

#[derive(Default)]
pub struct FlatQueryParams {
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    dist_q_c: f32,
    approx_mode: ApproxMode,
}

impl From<&Query> for FlatQueryParams {
    fn from(q: &Query) -> Self {
        Self::from_query(q, q.dist_q_c)
    }
}

impl FlatQueryParams {
    pub(crate) fn from_query(q: &Query, dist_q_c: f32) -> Self {
        Self {
            lower_bound: q.lower_bound,
            upper_bound: q.upper_bound,
            dist_q_c,
            approx_mode: q.approx_mode,
        }
    }
}

fn visit_filtered_rows(
    storage: &impl VectorStore,
    prefilter: &dyn PreFilter,
    calculator: &impl DistCalculator,
    params: &FlatQueryParams,
    offsets: &mut Vec<u32>,
    distances: &mut Vec<f32>,
    mut visit: impl FnMut(u32, OrderedFloat),
) {
    select_partition_offsets(prefilter, storage, offsets);
    let bounds = (params.lower_bound.is_some() || params.upper_bound.is_some()).then(|| {
        (
            OrderedFloat(params.lower_bound.unwrap_or(f32::MIN)),
            OrderedFloat(params.upper_bound.unwrap_or(f32::MAX)),
        )
    });
    let mut consider = |offset, score| {
        let score = OrderedFloat(score);
        if bounds.is_none_or(|(lower, upper)| score >= lower && score < upper) {
            visit(offset, score);
        }
    };
    if !calculator.try_visit_selected_distances(offsets, distances, &mut consider) {
        for &offset in offsets.iter() {
            consider(offset, calculator.distance(offset));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search_candidates_with_scratch(
    query: ArrayRef,
    candidate_limit: usize,
    params: &FlatQueryParams,
    storage: &impl VectorStore,
    prefilter: Arc<dyn PreFilter>,
    metrics: &dyn MetricsCollector,
    residual: Option<QueryResidual<'_>>,
    scratch: &mut QueryScratch,
) -> Result<BinaryHeap<OrderedNode<(u32, u64)>>> {
    if storage.len() > u32::MAX as usize {
        return Err(Error::index(format!(
            "flat partition contains {} rows, exceeding the u32 local-offset limit",
            storage.len()
        )));
    }

    let is_range_query = params.lower_bound.is_some() || params.upper_bound.is_some();
    let row_ids = storage.row_ids();
    let dist_calc = storage.dist_calculator_with_scratch(
        query,
        params.dist_q_c,
        residual,
        &mut scratch.query_f32,
        DistanceCalculatorOptions {
            approx_mode: params.approx_mode,
        },
    );
    let mut candidates = BinaryHeap::with_capacity(candidate_limit.min(storage.len()));
    metrics.record_comparisons(storage.len());

    if prefilter.is_empty() {
        dist_calc.distance_all_with_scratch(
            candidate_limit,
            &mut scratch.distances,
            &mut scratch.u16,
            &mut scratch.u8,
            &mut scratch.u32,
        );
        if candidate_limit > 0 {
            let mut max_dist = None;
            if let Some(row_ids_slice) = storage.row_ids_slice() {
                let len = row_ids_slice.len().min(scratch.distances.len());
                if is_range_query {
                    let lower_bound = params.lower_bound.unwrap_or(f32::MIN).into();
                    let upper_bound = params.upper_bound.unwrap_or(f32::MAX).into();
                    for (offset, &distance) in scratch.distances[..len].iter().enumerate() {
                        let distance: OrderedFloat = distance.into();
                        if distance < lower_bound || distance >= upper_bound {
                            continue;
                        }
                        push_candidate_with_threshold(
                            &mut candidates,
                            candidate_limit,
                            &mut max_dist,
                            || (offset as u32, row_ids_slice[offset]),
                            distance,
                        );
                    }
                } else {
                    for (offset, &distance) in scratch.distances[..len].iter().enumerate() {
                        push_candidate_with_threshold(
                            &mut candidates,
                            candidate_limit,
                            &mut max_dist,
                            || (offset as u32, row_ids_slice[offset]),
                            distance.into(),
                        );
                    }
                }
            } else {
                let distances = scratch.distances.iter().copied();
                if is_range_query {
                    let lower_bound = params.lower_bound.unwrap_or(f32::MIN).into();
                    let upper_bound = params.upper_bound.unwrap_or(f32::MAX).into();
                    for (offset, (&row_id, distance)) in row_ids.zip(distances).enumerate() {
                        let distance = distance.into();
                        if distance < lower_bound || distance >= upper_bound {
                            continue;
                        }
                        push_candidate_with_threshold(
                            &mut candidates,
                            candidate_limit,
                            &mut max_dist,
                            || (offset as u32, row_id),
                            distance,
                        );
                    }
                } else {
                    for (offset, (&row_id, distance)) in row_ids.zip(distances).enumerate() {
                        push_candidate_with_threshold(
                            &mut candidates,
                            candidate_limit,
                            &mut max_dist,
                            || (offset as u32, row_id),
                            distance.into(),
                        );
                    }
                }
            }
        }
    } else {
        let mut max_dist = None;
        visit_filtered_rows(
            storage,
            prefilter.as_ref(),
            &dist_calc,
            params,
            &mut scratch.u32,
            &mut scratch.distances,
            |offset, distance| {
                push_candidate_with_threshold(
                    &mut candidates,
                    candidate_limit,
                    &mut max_dist,
                    || (offset, storage.row_id(offset)),
                    distance,
                )
            },
        );
    }

    Ok(candidates)
}

impl IvfSubIndex for FlatIndex {
    type QueryParams = FlatQueryParams;
    type BuildParams = ();

    fn clone_for_query(&self) -> Result<Self> {
        Ok(self.clone())
    }

    fn query_params(query: &Query, _query_key: &ArrayRef, dist_q_c: f32) -> Self::QueryParams {
        Self::QueryParams::from_query(query, dist_q_c)
    }

    fn name() -> &'static str {
        "FLAT"
    }

    fn metadata_key() -> &'static str {
        "lance:flat"
    }

    fn schema() -> arrow_schema::SchemaRef {
        FLAT_SCHEMA.clone()
    }

    fn search(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        let mut scratch = QueryScratch::new();
        self.search_with_scratch(
            query,
            k,
            params,
            storage,
            prefilter,
            metrics,
            None,
            &mut scratch,
        )
    }

    fn search_with_scratch(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        residual: Option<QueryResidual<'_>>,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        let is_range_query = params.lower_bound.is_some() || params.upper_bound.is_some();
        let row_ids = storage.row_ids();
        let query_timer = IndexTimer::new(metrics, IndexTiming::QueryPrepare);
        let dist_calc = storage.dist_calculator_with_scratch(
            query,
            params.dist_q_c,
            residual,
            &mut scratch.query_f32,
            DistanceCalculatorOptions {
                approx_mode: params.approx_mode,
            },
        );
        drop(query_timer);
        let mut res = BinaryHeap::with_capacity(k.min(storage.len()));
        metrics.record_comparisons(storage.len());
        // Filtering, distance evaluation and heap updates are fused in fast-scan paths.
        let distance_timer = IndexTimer::new(metrics, IndexTiming::DistanceTopK);

        match prefilter.is_empty() {
            // The calculator certifies that its top-k scan keeps every row the
            // push below would, so it can skip scoring most rows.
            true if storage.len() > k.saturating_mul(MIN_ROWS_PER_RESULT_FOR_TOPK_SCAN)
                && dist_calc.has_exact_topk_scan() =>
            {
                dist_calc.accumulate_topk_with_scratch(
                    k,
                    params.lower_bound,
                    params.upper_bound,
                    |id| storage.row_id(id),
                    &mut res,
                    &mut scratch.distances,
                    &mut scratch.u16,
                    &mut scratch.u8,
                    &mut scratch.u32,
                );
            }
            true => {
                dist_calc.distance_all_with_scratch(
                    k,
                    &mut scratch.distances,
                    &mut scratch.u16,
                    &mut scratch.u8,
                    &mut scratch.u32,
                );
                if k > 0 {
                    let mut max_dist = None;
                    if let Some(row_ids_slice) = storage.row_ids_slice() {
                        let len = row_ids_slice.len().min(scratch.distances.len());
                        if is_range_query {
                            let lower_bound = params.lower_bound.unwrap_or(f32::MIN).into();
                            let upper_bound = params.upper_bound.unwrap_or(f32::MAX).into();
                            for (offset, &dist) in scratch.distances[..len].iter().enumerate() {
                                let dist: OrderedFloat = dist.into();
                                if dist < lower_bound || dist >= upper_bound {
                                    continue;
                                }
                                push_candidate_with_threshold(
                                    &mut res,
                                    k,
                                    &mut max_dist,
                                    || row_ids_slice[offset],
                                    dist,
                                );
                            }
                        } else {
                            for (offset, &dist) in scratch.distances[..len].iter().enumerate() {
                                push_candidate_with_threshold(
                                    &mut res,
                                    k,
                                    &mut max_dist,
                                    || row_ids_slice[offset],
                                    dist.into(),
                                );
                            }
                        }
                    } else {
                        let dists = scratch.distances.iter().copied();
                        if is_range_query {
                            let lower_bound = params.lower_bound.unwrap_or(f32::MIN).into();
                            let upper_bound = params.upper_bound.unwrap_or(f32::MAX).into();

                            for (&row_id, dist) in row_ids.zip(dists) {
                                let dist = dist.into();
                                if dist < lower_bound || dist >= upper_bound {
                                    continue;
                                }
                                push_candidate_with_threshold(
                                    &mut res,
                                    k,
                                    &mut max_dist,
                                    || row_id,
                                    dist,
                                );
                            }
                        } else {
                            for (&row_id, dist) in row_ids.zip(dists) {
                                push_candidate_with_threshold(
                                    &mut res,
                                    k,
                                    &mut max_dist,
                                    || row_id,
                                    dist.into(),
                                );
                            }
                        }
                    }
                }
            }
            false => {
                let mut max_dist = None;
                visit_filtered_rows(
                    storage,
                    prefilter.as_ref(),
                    &dist_calc,
                    &params,
                    &mut scratch.u32,
                    &mut scratch.distances,
                    |offset, distance| {
                        push_candidate_with_threshold(
                            &mut res,
                            k,
                            &mut max_dist,
                            || storage.row_id(offset),
                            distance,
                        )
                    },
                );
            }
        };

        drop(distance_timer);
        let _result_timer = IndexTimer::new(metrics, IndexTiming::ResultMaterialize);
        // we don't need to sort the results by distances here
        // because there's a SortExec node in the query plan which sorts the results from all partitions
        let (row_ids, dists): (Vec<_>, Vec<_>) = res
            .into_iter()
            .map(|candidate| (candidate.id, candidate.dist.0))
            .unzip();
        let (row_ids, dists) = (UInt64Array::from(row_ids), Float32Array::from(dists));

        Ok(RecordBatch::try_new(
            ANN_SEARCH_SCHEMA.clone(),
            vec![Arc::new(dists), Arc::new(row_ids)],
        )?)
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
        residual: Option<QueryResidual<'_>>,
        scratch: &mut QueryScratch,
    ) -> Result<PartitionSearchResult> {
        let results = search_candidates_with_scratch(
            query,
            candidate_limit,
            &params,
            storage,
            prefilter,
            metrics,
            residual,
            scratch,
        )?;
        let mut candidates = Vec::with_capacity(results.len());
        let mut row_ids = Vec::with_capacity(results.len());
        let mut distances = Vec::with_capacity(results.len());
        for result in results {
            candidates.push(PartitionSearchCandidate {
                partition_id,
                offset_in_partition: result.id.0,
            });
            row_ids.push(result.id.1);
            distances.push(result.dist.0);
        }
        let batch = RecordBatch::try_new(
            ANN_SEARCH_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )?;
        Ok(PartitionSearchResult { batch, candidates })
    }

    fn supports_global_topk_heap() -> bool {
        true
    }

    fn try_load_empty() -> Option<Self> {
        Some(Self::default())
    }

    fn accumulate_topk(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let mut scratch = QueryScratch::new();
        self.accumulate_topk_with_scratch(
            query,
            k,
            params,
            storage,
            prefilter,
            res,
            None,
            &mut scratch,
            metrics,
        )
    }

    fn accumulate_topk_with_scratch(
        &self,
        query: ArrayRef,
        k: usize,
        params: Self::QueryParams,
        storage: &impl VectorStore,
        prefilter: Arc<dyn PreFilter>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        residual: Option<QueryResidual<'_>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let query_timer = IndexTimer::new(metrics, IndexTiming::QueryPrepare);
        let dist_calc = storage.dist_calculator_with_scratch(
            query,
            params.dist_q_c,
            residual,
            &mut scratch.query_f32,
            DistanceCalculatorOptions {
                approx_mode: params.approx_mode,
            },
        );
        drop(query_timer);
        metrics.record_comparisons(storage.len());
        // Filtering, distance evaluation and heap updates are fused in fast-scan paths.
        let distance_timer = IndexTimer::new(metrics, IndexTiming::DistanceTopK);

        if prefilter.is_empty() {
            dist_calc.accumulate_topk_with_scratch(
                k,
                params.lower_bound,
                params.upper_bound,
                |id| storage.row_id(id),
                res,
                &mut scratch.distances,
                &mut scratch.u16,
                &mut scratch.u8,
                &mut scratch.u32,
            );
        } else if prefilter.deletions_only() {
            // A full heap rejects most distances before they need a mask lookup.
            // Keep dense scoring even when many rows are deleted.
            let mask = prefilter.mask();
            dist_calc.accumulate_topk_with_mask(
                k,
                params.lower_bound,
                params.upper_bound,
                |id| storage.row_id(id),
                Some(&mask),
                res,
                &mut scratch.distances,
                &mut scratch.u16,
                &mut scratch.u8,
                &mut scratch.u32,
            );
        } else {
            // The selection and the calculator's candidate buffer share the
            // u32 scratch: take it for the selection and keep the larger of
            // the two afterwards.
            select_partition_offsets(prefilter.as_ref(), storage, &mut scratch.u32);
            let selected = std::mem::take(&mut scratch.u32);
            dist_calc.accumulate_selected_topk_with_scratch(
                k,
                params.lower_bound,
                params.upper_bound,
                &selected,
                |id| storage.row_id(id),
                res,
                &mut scratch.distances,
                &mut scratch.u16,
                &mut scratch.u8,
                &mut scratch.u32,
            );
            if selected.capacity() > scratch.u32.capacity() {
                scratch.u32 = selected;
            }
        }
        drop(distance_timer);
        Ok(())
    }

    fn load(_: RecordBatch) -> Result<Self> {
        Ok(Self {})
    }

    fn index_vectors(_: &impl VectorStore, _: Self::BuildParams) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(Self {})
    }

    fn remap(&self, _: &RowAddrRemap, _: &impl VectorStore) -> Result<Self> {
        Ok(self.clone())
    }

    fn to_batch(&self) -> Result<RecordBatch> {
        Ok(RecordBatch::new_empty(Schema::empty().into()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, DeepSizeOf)]
pub struct FlatMetadata {
    pub dim: usize,
}

#[lance_derive::async_trait]
impl QuantizerMetadata for FlatMetadata {
    async fn load(_: &V1FileReader) -> Result<Self> {
        unimplemented!("Flat will be used in new index builder which doesn't require this")
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub struct FlatQuantizer {
    dim: usize,
    distance_type: DistanceType,
}

impl FlatQuantizer {
    pub fn new(dim: usize, distance_type: DistanceType) -> Self {
        Self { dim, distance_type }
    }
}

impl Quantization for FlatQuantizer {
    type BuildParams = ();
    type Metadata = FlatMetadata;
    type Storage = FlatFloatStorage;

    fn build(data: &dyn Array, distance_type: DistanceType, _: &Self::BuildParams) -> Result<Self> {
        let dim = data.as_fixed_size_list().value_length();
        Ok(Self::new(dim as usize, distance_type))
    }

    fn retrain(&mut self, _: &dyn Array) -> Result<()> {
        Ok(())
    }

    fn code_dim(&self) -> usize {
        self.dim
    }

    fn column(&self) -> &'static str {
        FLAT_COLUMN
    }

    fn from_metadata(metadata: &Self::Metadata, distance_type: DistanceType) -> Result<Quantizer> {
        Ok(Quantizer::Flat(Self {
            dim: metadata.dim,
            distance_type,
        }))
    }

    fn metadata(&self, _: Option<crate::vector::quantizer::QuantizationMetadata>) -> FlatMetadata {
        FlatMetadata { dim: self.dim }
    }

    fn metadata_key() -> &'static str {
        "flat"
    }

    fn quantization_type() -> QuantizationType {
        QuantizationType::Flat
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef> {
        Ok(vectors.slice(0, vectors.len()))
    }

    fn field(&self) -> Field {
        Field::new(
            FLAT_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                self.dim as i32,
            ),
            true,
        )
    }
}

impl From<FlatQuantizer> for Quantizer {
    fn from(value: FlatQuantizer) -> Self {
        Self::Flat(value)
    }
}

impl TryFrom<Quantizer> for FlatQuantizer {
    type Error = Error;

    fn try_from(value: Quantizer) -> Result<Self> {
        match value {
            Quantizer::Flat(quantizer) => Ok(quantizer),
            _ => Err(Error::invalid_input("quantizer is not FlatQuantizer")),
        }
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub struct FlatBinQuantizer {
    dim: usize,
    distance_type: DistanceType,
}

impl FlatBinQuantizer {
    pub fn new(dim: usize, distance_type: DistanceType) -> Self {
        Self { dim, distance_type }
    }
}

impl Quantization for FlatBinQuantizer {
    type BuildParams = ();
    type Metadata = FlatMetadata;
    type Storage = FlatBinStorage;

    fn build(data: &dyn Array, distance_type: DistanceType, _: &Self::BuildParams) -> Result<Self> {
        let dim = data.as_fixed_size_list().value_length();
        Ok(Self::new(dim as usize, distance_type))
    }

    fn retrain(&mut self, _: &dyn Array) -> Result<()> {
        Ok(())
    }

    fn code_dim(&self) -> usize {
        self.dim
    }

    fn column(&self) -> &'static str {
        FLAT_COLUMN
    }

    fn from_metadata(metadata: &Self::Metadata, distance_type: DistanceType) -> Result<Quantizer> {
        Ok(Quantizer::FlatBin(Self {
            dim: metadata.dim,
            distance_type,
        }))
    }

    fn metadata(&self, _: Option<crate::vector::quantizer::QuantizationMetadata>) -> FlatMetadata {
        FlatMetadata { dim: self.dim }
    }

    fn metadata_key() -> &'static str {
        "flat"
    }

    fn quantization_type() -> QuantizationType {
        QuantizationType::FlatBin
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef> {
        Ok(vectors.slice(0, vectors.len()))
    }

    fn field(&self) -> Field {
        Field::new(
            FLAT_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                self.dim as i32,
            ),
            true,
        )
    }
}

impl From<FlatBinQuantizer> for Quantizer {
    fn from(value: FlatBinQuantizer) -> Self {
        Self::FlatBin(value)
    }
}

impl TryFrom<Quantizer> for FlatBinQuantizer {
    type Error = Error;

    fn try_from(value: Quantizer) -> Result<Self> {
        match value {
            Quantizer::FlatBin(quantizer) => Ok(quantizer),
            _ => Err(Error::invalid_input("quantizer is not FlatBinQuantizer")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    use arrow_array::{FixedSizeListArray, UInt32Array};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_derive::async_trait;
    use lance_select::{PreparedRowAddrMask, RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;

    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use crate::vector::bq::RQRotationType;
    use crate::vector::bq::builder::RabitQuantizer;
    use crate::vector::bq::storage::{
        RabitQuantizationMetadata, RabitQuantizationStorage, RabitQueryEstimator,
    };
    use crate::vector::bq::transform::RQTransformer;
    use crate::vector::quantizer::QuantizerStorage;
    use crate::vector::transform::Transformer;
    use crate::vector::{CENTROID_DIST_COLUMN, PART_ID_COLUMN};

    #[test]
    fn test_schema_is_initialized_once() {
        // The subindex schema is requested per call, so it is shared rather
        // than rebuilt. Pointer equality is what distinguishes a shared schema
        // from an equal-but-freshly-allocated one.
        assert!(Arc::ptr_eq(&FlatIndex::schema(), &FlatIndex::schema()));
        assert_eq!(FlatIndex::schema().field(0).name(), "__flat_marker");
    }

    struct MaskPreFilter {
        mask: Arc<RowAddrMask>,
        deletions_only: bool,
        offset_calls: AtomicUsize,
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
            self.mask.selected_indices(row_ids)
        }

        fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
            self.offset_calls.fetch_add(1, Ordering::Relaxed);
            self.mask.selected_offsets_into(row_ids.iter(), out);
        }
    }

    #[rstest::rstest]
    #[case::topk(false)]
    #[case::range(true)]
    fn prepared_membership_matches_all_flat_consumers(#[case] range_query: bool) {
        // Every row address differs from its partition offset, including the
        // nearest candidates returned by this fixture.
        let rows: Vec<u64> = (1..=32)
            .flat_map(|key| {
                (0..128).map(move |offset| {
                    u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                        key, offset,
                    ))
                })
            })
            .collect();
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..rows.len())
                    .flat_map(|i| [i as f32 / 16.0, 0.0])
                    .collect::<Vec<_>>(),
            ),
            2,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                lance_core::ROW_ID,
                Arc::new(UInt64Array::from(rows.clone())) as ArrayRef,
            ),
            (FLAT_COLUMN, Arc::new(vectors) as ArrayRef),
        ])
        .unwrap();
        let storage = FlatFloatStorage::try_from_batch(
            batch,
            &FlatMetadata { dim: 2 },
            DistanceType::L2,
            None,
        )
        .unwrap();
        let mask = Arc::new(RowAddrMask::from_allowed(
            rows.iter()
                .copied()
                .filter(|row| (*row as u32) < 64)
                .collect(),
        ));
        let view = Arc::new(PreparedRowAddrMask::try_new(mask.clone(), [rows.len()]).unwrap());
        assert!(view.is_dense_selection_eligible(storage.row_ids().size_hint().0));
        let legacy = Arc::new(MaskPreFilter {
            mask: mask.clone(),
            deletions_only: false,
            offset_calls: AtomicUsize::new(0),
            prepared: None,
        });
        let prepared = Arc::new(MaskPreFilter {
            mask: mask.clone(),
            deletions_only: false,
            offset_calls: AtomicUsize::new(0),
            prepared: Some(view),
        });
        let params = || FlatQueryParams {
            lower_bound: range_query.then_some(0.125),
            upper_bound: range_query.then_some(100.0),
            ..Default::default()
        };
        let key = || Arc::new(Float32Array::from(vec![0.0, 0.0])) as ArrayRef;
        let index = FlatIndex::default();
        let a = index
            .search(
                key(),
                8,
                params(),
                &storage,
                legacy.clone(),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let b = index
            .search(
                key(),
                8,
                params(),
                &storage,
                prepared.clone(),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(a, b);
        let expected: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &row)| {
                let distance = (i as f32 / 16.0).powi(2);
                (mask.selected(row) && (!range_query || (0.125..100.0).contains(&distance)))
                    .then_some(row)
            })
            .take(8)
            .collect();
        assert_eq!(
            batch_results(a).iter().map(|x| x.0).collect::<Vec<_>>(),
            expected
        );
        let mut a = BinaryHeap::new();
        let mut b = BinaryHeap::new();
        index
            .accumulate_topk(
                key(),
                8,
                params(),
                &storage,
                legacy.clone(),
                &mut a,
                &NoOpMetricsCollector,
            )
            .unwrap();
        index
            .accumulate_topk(
                key(),
                8,
                params(),
                &storage,
                prepared.clone(),
                &mut b,
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(heap_results(a), heap_results(b));
        let a = search_candidates_with_scratch(
            key(),
            16,
            &params(),
            &storage,
            legacy.clone(),
            &NoOpMetricsCollector,
            None,
            &mut QueryScratch::default(),
        )
        .unwrap()
        .into_sorted_vec();
        let b = search_candidates_with_scratch(
            key(),
            16,
            &params(),
            &storage,
            prepared.clone(),
            &NoOpMetricsCollector,
            None,
            &mut QueryScratch::default(),
        )
        .unwrap()
        .into_sorted_vec();
        assert_eq!(a, b);
        assert_eq!(legacy.offset_calls.load(Ordering::Relaxed), 3);
        assert_eq!(prepared.offset_calls.load(Ordering::Relaxed), 0);
        assert_eq!(a.len(), 16);
        for candidate in b {
            let (offset, row_id) = candidate.id;
            assert_eq!(row_id, rows[offset as usize]);
            assert!(mask.selected(row_id));
        }
    }

    fn test_storage() -> FlatFloatStorage {
        let values = Float32Array::from(vec![
            0.0, 0.0, // row 0
            1.0, 0.0, // row 1
            1.0, 1.0, // row 2
            3.0, 3.0, // row 3
            4.0, 4.0, // row 4
        ]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        FlatFloatStorage::new(vectors, DistanceType::L2)
    }

    fn query() -> ArrayRef {
        Arc::new(Float32Array::from(vec![1.0, 1.0]))
    }

    fn batch_results(batch: RecordBatch) -> Vec<(u64, f32)> {
        let dists = batch
            .column(0)
            .as_primitive::<arrow_array::types::Float32Type>();
        let row_ids = batch
            .column(1)
            .as_primitive::<arrow_array::types::UInt64Type>();
        let mut results = row_ids
            .values()
            .iter()
            .zip(dists.values().iter())
            .map(|(row_id, dist)| (*row_id, *dist))
            .collect::<Vec<_>>();
        results.sort_by_key(|left| left.0);
        results
    }

    fn heap_results(heap: BinaryHeap<OrderedNode<u64>>) -> Vec<(u64, f32)> {
        let mut results = heap
            .into_iter()
            .map(|node| (node.id, node.dist.0))
            .collect::<Vec<_>>();
        results.sort_by_key(|left| left.0);
        results
    }

    #[rstest]
    #[case::unfiltered(None, None)]
    #[case::filtered(Some(vec![0, 2, 4]), None)]
    #[case::range(None, Some((1.0, 10.0)))]
    #[case::empty_filter(Some(vec![]), None)]
    fn test_flat_search_large_k(
        #[case] allowed: Option<Vec<u64>>,
        #[case] bounds: Option<(f32, f32)>,
        #[values(2, usize::MAX)] k: usize,
        #[values(false, true)] collect_candidates: bool,
    ) {
        let index = FlatIndex::default();
        let storage = test_storage();
        let mut expected = vec![(0, 2.0_f32), (1, 1.0), (2, 0.0), (3, 8.0), (4, 18.0)];
        expected.retain(|(id, distance)| {
            allowed.as_ref().is_none_or(|ids| ids.contains(id))
                && bounds.is_none_or(|(lower, upper)| *distance >= lower && *distance < upper)
        });
        expected.sort_by(|left, right| left.1.total_cmp(&right.1));
        expected.truncate(k);
        expected.sort_by_key(|row| row.0);

        let filter: Arc<dyn PreFilter> = match allowed {
            Some(ids) => Arc::new(MaskPreFilter {
                mask: Arc::new(RowAddrMask::from_allowed(ids.into_iter().collect())),
                deletions_only: false,
                offset_calls: AtomicUsize::new(0),
                prepared: None,
            }),
            None => Arc::new(NoFilter),
        };
        let params = FlatQueryParams {
            lower_bound: bounds.map(|(lower, _)| lower),
            upper_bound: bounds.map(|(_, upper)| upper),
            ..Default::default()
        };
        // This is a valid request for all available matches. An overflowing
        // capacity fails immediately instead of requiring a large allocation.
        let batch = if collect_candidates {
            let result = index
                .search_with_candidates_with_scratch(
                    query(),
                    k,
                    params,
                    &storage,
                    filter,
                    &NoOpMetricsCollector,
                    7,
                    None,
                    &mut QueryScratch::new(),
                )
                .unwrap();
            assert_eq!(result.candidates.len(), result.batch.num_rows());
            let row_ids =
                result.batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
            for (candidate, &id) in result.candidates.iter().zip(row_ids.values()) {
                assert_eq!(candidate.partition_id, 7);
                assert_eq!(u64::from(candidate.offset_in_partition), id);
            }
            result.batch
        } else {
            index
                .search(query(), k, params, &storage, filter, &NoOpMetricsCollector)
                .unwrap()
        };
        assert_eq!(batch_results(batch), expected);
    }

    #[test]
    fn test_flat_search_matches_accumulate_topk_without_prefilter() {
        let index = FlatIndex::default();
        let storage = test_storage();
        let k = 3;
        let search_results = batch_results(
            index
                .search(
                    query(),
                    k,
                    FlatQueryParams::default(),
                    &storage,
                    Arc::new(NoFilter),
                    &NoOpMetricsCollector,
                )
                .unwrap(),
        );

        let mut heap = BinaryHeap::with_capacity(k);
        index
            .accumulate_topk(
                query(),
                k,
                FlatQueryParams::default(),
                &storage,
                Arc::new(NoFilter),
                &mut heap,
                &NoOpMetricsCollector,
            )
            .unwrap();

        assert_eq!(search_results, heap_results(heap));
    }

    #[test]
    fn test_flat_search_matches_accumulate_topk_with_prefilter() {
        let index = FlatIndex::default();
        let storage = test_storage();
        let k = 2;
        let filter = Arc::new(MaskPreFilter {
            mask: Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                0_u64, 3, 4,
            ]))),
            deletions_only: false,
            offset_calls: AtomicUsize::new(0),
            prepared: None,
        });
        let search_results = batch_results(
            index
                .search(
                    query(),
                    k,
                    FlatQueryParams::default(),
                    &storage,
                    filter.clone(),
                    &NoOpMetricsCollector,
                )
                .unwrap(),
        );

        let mut heap = BinaryHeap::with_capacity(k);
        index
            .accumulate_topk(
                query(),
                k,
                FlatQueryParams::default(),
                &storage,
                filter.clone(),
                &mut heap,
                &NoOpMetricsCollector,
            )
            .unwrap();

        assert_eq!(search_results, heap_results(heap));
        assert_eq!(
            search_results.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 3]
        );
        let candidates = index
            .search_with_candidates_with_scratch(
                query(),
                k,
                FlatQueryParams::default(),
                &storage,
                filter.clone(),
                &NoOpMetricsCollector,
                7,
                None,
                &mut QueryScratch::new(),
            )
            .unwrap();
        assert_eq!(batch_results(candidates.batch), search_results);
        assert_eq!(filter.offset_calls.load(Ordering::Relaxed), 3);
    }

    #[rstest]
    #[case::only_deletions(true)]
    #[case::selected_offsets(false)]
    fn filtered_range_preserves_row_ids_and_candidate_offsets(#[case] deletions_only: bool) {
        let row_id = |i: u32| (7 << 32) + u64::from(319 - i);
        let values = Float32Array::from_iter_values((0..320).map(|i| i as f32));
        let vectors = FixedSizeListArray::try_new_from_values(values, 1).unwrap();
        let batch = RecordBatch::try_from_iter([
            (FLAT_COLUMN, Arc::new(vectors) as ArrayRef),
            (
                lance_core::ROW_ID,
                Arc::new(UInt64Array::from_iter_values((0..320).map(row_id))) as ArrayRef,
            ),
        ])
        .unwrap();
        let storage = FlatFloatStorage::try_from_batch(
            batch,
            &FlatMetadata { dim: 1 },
            DistanceType::L2,
            None,
        )
        .unwrap();
        // First half dense with holes, second half sparse. The range includes
        // offset 6 exactly and excludes offset 303 exactly.
        let selected = |i: u32| {
            if i < 150 {
                i % 11 != 2
            } else {
                i.is_multiple_of(3)
            }
        };
        let blocked = (0..320).filter(|&i| !selected(i)).map(row_id).collect();
        let filter = Arc::new(MaskPreFilter {
            mask: Arc::new(RowAddrMask::from_block(blocked)),
            deletions_only,
            offset_calls: AtomicUsize::new(0),
            prepared: None,
        });
        let params = || FlatQueryParams {
            lower_bound: Some(36.0),
            upper_bound: Some(303.0 * 303.0),
            ..Default::default()
        };
        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.0]));
        let index = FlatIndex::default();
        let mut expected: Vec<_> = (6..303)
            .filter(|&i| selected(i))
            .map(|i| (row_id(i), (i * i) as f32))
            .collect();
        expected.sort_by_key(|r| r.0);
        let search = index
            .search(
                query.clone(),
                320,
                params(),
                &storage,
                filter.clone(),
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(batch_results(search), expected);
        let mut heap = BinaryHeap::new();
        index
            .accumulate_topk(
                query.clone(),
                320,
                params(),
                &storage,
                filter.clone(),
                &mut heap,
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(heap_results(heap), expected);
        let result = index
            .search_with_candidates_with_scratch(
                query,
                320,
                params(),
                &storage,
                filter,
                &NoOpMetricsCollector,
                5,
                None,
                &mut QueryScratch::new(),
            )
            .unwrap();
        let ids = result.batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
        for (candidate, &id) in result.candidates.iter().zip(ids.values()) {
            assert_eq!(candidate.partition_id, 5);
            assert_eq!(row_id(candidate.offset_in_partition), id);
        }
        assert_eq!(batch_results(result.batch), expected);
    }

    /// Scanning past a deletions-only mask returns what the masked scan
    /// returns, whether the deleted row misses the top k, lands in it, or the
    /// heap already holds a row from an earlier partition.
    #[rstest]
    #[case::deleted_row_outside_top_k(4, vec![], vec![1, 2])]
    #[case::deleted_row_in_top_k(2, vec![], vec![0, 1])]
    #[case::heap_from_earlier_partition(2, vec![(100, 0.5)], vec![1, 100])]
    fn test_accumulate_topk_past_deletions(
        #[case] deleted: u64,
        #[case] carried: Vec<(u64, f32)>,
        #[case] expected: Vec<u64>,
    ) {
        let index = FlatIndex::default();
        let storage = test_storage();
        let topk = |deletions_only| {
            let mut heap = BinaryHeap::from_iter(carried.iter().map(|(id, dist)| OrderedNode {
                id: *id,
                dist: OrderedFloat(*dist),
            }));
            let filter = Arc::new(MaskPreFilter {
                mask: Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([
                    deleted,
                ]))),
                deletions_only,
                offset_calls: AtomicUsize::new(0),
                prepared: None,
            });
            index
                .accumulate_topk(
                    query(),
                    2,
                    FlatQueryParams::default(),
                    &storage,
                    filter,
                    &mut heap,
                    &NoOpMetricsCollector,
                )
                .unwrap();
            heap_results(heap)
        };

        let past_deletions = topk(true);
        assert_eq!(past_deletions, topk(false));
        let row_ids = past_deletions.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert_eq!(row_ids, expected);
    }

    #[test]
    fn test_push_candidate_with_threshold_preserves_exact_tie_order() {
        // Explicit tied-score counterexample where peek_mut diverges from pop+push.
        for &(k, scores) in &[
            (2usize, &[2.0f32, 1.0, 1.0, 0.0][..]),
            (2, &[1.0, 1.0, 1.0, 0.5, 0.5, 0.25]),
            (3, &[5.0, 2.0, 2.0, 2.0, 1.0, 1.0, 0.0, f32::NAN, -0.0, 0.0]),
            (0, &[1.0, 0.5, 0.0]),
            (1, &[3.0, 3.0, 2.0, 2.0, 1.0]),
        ] {
            let mut expected = BinaryHeap::with_capacity(k);
            let mut actual = BinaryHeap::with_capacity(k);
            let mut max_dist = None;
            for (idx, &d) in scores.iter().enumerate() {
                let candidate = (idx as u32, idx as u64 + 100);
                let dist: OrderedFloat = d.into();
                push_candidate_local(&mut expected, k, candidate, dist);
                push_candidate_with_threshold(&mut actual, k, &mut max_dist, || candidate, dist);
            }
            let expected_vec: Vec<_> = expected
                .into_iter()
                .map(|n| (n.id, n.dist.0.to_bits()))
                .collect();
            let actual_vec: Vec<_> = actual
                .into_iter()
                .map(|n| (n.id, n.dist.0.to_bits()))
                .collect();
            assert_eq!(actual_vec, expected_vec, "k={k} scores={scores:?}");
        }
    }

    /// A temporary deleted heap winner used to prune the nearest live row
    /// before a third row evicted it, leaving a clean but incorrect heap.
    #[test]
    fn test_deleted_row_cannot_tighten_rabit_pruning_threshold() {
        const DIM: usize = 64;
        let identity = Float32Array::from_iter_values(
            (0..DIM * DIM).map(|i| if i / DIM == i % DIM { 1.0 } else { 0.0 }),
        );
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(
                FixedSizeListArray::try_new_from_values(identity, DIM as i32).unwrap(),
            ),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: DIM as u32,
            num_bits: 4,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let metric = DistanceType::L2;
        let Quantizer::Rabit(rq) = RabitQuantizer::from_metadata(&metadata, metric).unwrap() else {
            unreachable!()
        };
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM]), DIM as i32)
                .unwrap();
        let mut values = vec![0.0; 3 * DIM];
        values[DIM..2 * DIM].fill(1.0);
        values[DIM] = 15.0;
        values[2 * DIM..].fill(0.25);
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                .unwrap();
        let batch = RecordBatch::try_from_iter([
            ("vector", Arc::new(vectors) as ArrayRef),
            (
                PART_ID_COLUMN,
                Arc::new(UInt32Array::from(vec![0; 3])) as ArrayRef,
            ),
            (
                CENTROID_DIST_COLUMN,
                Arc::new(Float32Array::from(vec![0.0, 288.0, 4.0])) as ArrayRef,
            ),
            (
                ROW_ID_FIELD.name().as_str(),
                Arc::new(UInt64Array::from(vec![100, 101, 102])) as ArrayRef,
            ),
        ])
        .unwrap();
        let batch = RQTransformer::new(rq, metric, centroids, "vector")
            .unwrap()
            .transform(&batch)
            .unwrap();
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, metric, None).unwrap();
        let mut query = vec![0.0; DIM];
        query[0] = 15.0;
        let query = Arc::new(Float32Array::from(query)) as ArrayRef;

        // The full-code distances in index order are 225, 63, and 221.5.
        // Row 101's sign-only lower estimate (~228.6) loses to the deleted
        // row's 225, even though its full-code distance is the smallest.
        for deletions_only in [false, true] {
            let filter = Arc::new(MaskPreFilter {
                mask: Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([100]))),
                deletions_only,
                offset_calls: AtomicUsize::new(0),
                prepared: None,
            });
            let mut heap = BinaryHeap::new();
            FlatIndex::default()
                .accumulate_topk(
                    query.clone(),
                    1,
                    FlatQueryParams {
                        dist_q_c: 225.0,
                        ..Default::default()
                    },
                    &storage,
                    filter,
                    &mut heap,
                    &NoOpMetricsCollector,
                )
                .unwrap();
            let winner = heap.pop().unwrap();
            assert_eq!(winner.id, 101);
            assert!((winner.dist.0 - 63.0).abs() < 0.001);
        }
    }

    #[test]
    fn test_flat_candidate_search_preserves_partition_offsets() {
        let index = FlatIndex::default();
        let storage = test_storage();
        let mut scratch = QueryScratch::new();
        let result = index
            .search_with_candidates_with_scratch(
                query(),
                3,
                FlatQueryParams::default(),
                &storage,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
                7,
                None,
                &mut scratch,
            )
            .unwrap();

        assert_eq!(result.batch.num_rows(), result.candidates.len());
        let row_ids =
            result.batch[lance_core::ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
        for (&row_id, candidate) in row_ids.values().iter().zip(&result.candidates) {
            assert_eq!(candidate.partition_id, 7);
            assert_eq!(row_id, candidate.offset_in_partition as u64);
        }
    }
}

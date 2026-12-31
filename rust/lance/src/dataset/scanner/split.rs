// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Division of a scan into size-bounded splits of physical rows, planned from
//! the manifest so that every index search and filter evaluation stays on the
//! workers that scan the splits.

use std::collections::HashSet;

use datafusion::common::tree_node::TreeNode;
use datafusion::logical_expr::{Expr, Volatility};
use lance_core::datatypes::{OnMissing, Projection};
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;
use lance_index::scalar::expression::create_filter_plan;
use lance_table::format::IndexMetadata;
use lance_table_runtime::fragment::trusted_manifest_physical_rows;
use roaring::RoaringBitmap;

use super::{ExprFilter, FragmentSlice, Scanner, TakeOperation};
use crate::dataset::fragment::FileFragment;
use crate::index::loading::ScalarIndexPlanning;
use crate::io::exec::scalar_index::ScalarIndexExec;

/// Most splits [`Scanner::plan_splits`] returns.
const MAX_SPLITS: u64 = 100_000;

/// Caps for [`Scanner::plan_splits`] and [`Scanner::plan_aggregate_splits`].
///
/// With neither cap, each candidate fragment is one split. A cap must be positive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SplitOptions {
    /// Most physical rows in a split, deleted rows included; `None` sets no row cap.
    pub max_rows: Option<u64>,
    /// Cap on each split's share, prorated by physical rows, of the sizes of
    /// the base data files holding a column the scan projects or filters on
    /// (for aggregate splits, group and aggregate inputs replace the projection).
    /// `None` sets no byte cap. The estimate excludes overlay files, deletion
    /// files and separately stored Blob V2 payloads. Sizes come from the
    /// manifest without file IO. A split holds at least one row, so its
    /// estimate can exceed this cap.
    pub max_bytes: Option<u64>,
}

/// Size consecutive fragments separately by scalar index coverage.
///
/// Set any cap to keep fragments covered by all the scan filter's chosen
/// indices separate from the rest. Unknown coverage and overlaid fragments
/// use the unindexed caps. So do scans with a [row ID mask](Scanner::with_row_id_prefilter),
/// since workers apply the filter to the masked rows without a scalar index
/// search. This is a scheduling hint only. Workers still apply the original
/// filter to every candidate split.
///
/// [`SplitOptions`] applies to both classes. A class without any effective
/// caps gets one split per nonempty fragment. The default policy preserves
/// the boundaries of [`Scanner::plan_splits`].
///
/// ```
/// use lance::dataset::scanner::IndexSplitPolicy;
/// let policy = IndexSplitPolicy::default()
///     .with_indexed_max_fragments(3_000)
///     .with_unindexed_max_fragments(100)
///     .with_unindexed_max_rows(1_000_000)
///     .with_unindexed_max_bytes(256 << 20);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[must_use]
pub struct IndexSplitPolicy {
    indexed_max_fragments: Option<u64>,
    unindexed_max_fragments: Option<u64>,
    unindexed_max_rows: Option<u64>,
    unindexed_max_bytes: Option<u64>,
}

impl IndexSplitPolicy {
    /// Limit the number of fragments in an indexed split. Must be positive.
    pub fn with_indexed_max_fragments(mut self, limit: u64) -> Self {
        self.indexed_max_fragments = Some(limit);
        self
    }

    /// Limit the number of fragments in an unindexed split. Must be positive.
    pub fn with_unindexed_max_fragments(mut self, limit: u64) -> Self {
        self.unindexed_max_fragments = Some(limit);
        self
    }

    /// Limit physical rows per unindexed split. Must be positive and no
    /// greater than [`SplitOptions::max_rows`] when set.
    pub fn with_unindexed_max_rows(mut self, limit: u64) -> Self {
        self.unindexed_max_rows = Some(limit);
        self
    }

    /// Limit estimated bytes per unindexed split. Must be positive and no
    /// greater than [`SplitOptions::max_bytes`] when set. A single row can exceed it.
    pub fn with_unindexed_max_bytes(mut self, limit: u64) -> Self {
        self.unindexed_max_bytes = Some(limit);
        self
    }

    pub(super) fn validate(&self, options: &SplitOptions) -> Result<()> {
        for (name, cap) in [
            ("max_rows", options.max_rows),
            ("max_bytes", options.max_bytes),
            ("indexed_max_fragments", self.indexed_max_fragments),
            ("unindexed_max_fragments", self.unindexed_max_fragments),
            ("unindexed_max_rows", self.unindexed_max_rows),
            ("unindexed_max_bytes", self.unindexed_max_bytes),
        ] {
            if cap == Some(0) {
                return Err(Error::invalid_input(format!(
                    "cannot plan splits with {name}=0; a cap must be positive"
                )));
            }
        }
        for (name, limit, global) in [
            ("max_rows", self.unindexed_max_rows, options.max_rows),
            ("max_bytes", self.unindexed_max_bytes, options.max_bytes),
        ] {
            if let (Some(limit), Some(global)) = (limit, global)
                && limit > global
            {
                return Err(Error::invalid_input(format!(
                    "cannot plan splits with unindexed_{name}={limit} exceeding {name}={global}"
                )));
            }
        }
        Ok(())
    }

    fn limits(&self, options: SplitOptions, indexed: bool) -> (SplitOptions, Option<u64>) {
        if indexed {
            (options, self.indexed_max_fragments)
        } else {
            (
                SplitOptions {
                    max_rows: self.unindexed_max_rows.or(options.max_rows),
                    max_bytes: self.unindexed_max_bytes.or(options.max_bytes),
                },
                self.unindexed_max_fragments,
            )
        }
    }
}

impl Scanner {
    /// Divide this scan into splits of fragment slices that workers scan independently.
    ///
    /// The splits cover, in manifest order and each physical row once, the
    /// fragments of the [`Self::with_fragments`] scope that may match the filter.
    /// Scalar index pruning respects [`Self::use_scalar_index`] and
    /// [`Self::with_ignored_scalar_indices`]. Physical `_rowaddr` predicates
    /// can still prune fragments without a scalar index. With
    /// [`Self::include_deleted_rows`], scoped fragments with a deletion file
    /// are kept even when pruning rules them out. Consecutive fragments share
    /// a split while they fit the [`SplitOptions`] caps, and a larger fragment
    /// is cut into cap-sized ranges. Beyond that pruning, planning reads only
    /// the manifest, and a data file's length for a fragment whose row count
    /// the manifest cannot vouch for.
    ///
    /// Each worker scans a split with [`Self::with_fragment_slices`] on a scanner
    /// with the same dataset version, filter, columns and optional [row ID
    /// mask](Self::with_row_id_prefilter). Splits carry only physical ranges.
    /// The mask does not affect the row or byte estimates. A fragment scope
    /// must hold that version's fragment metadata.
    ///
    /// Searches, limits, offsets, ordering, aggregates, physical row selections,
    /// filters or projections calling functions such as `now()` that can change
    /// between planning and the scans, legacy (v1) storage and candidate fragments
    /// that share an ID are refused, as is a plan of more than 100,000 splits.
    /// For aggregates, use [`Self::plan_aggregate_splits`] to combine partial states.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::{RowAddrMask, SplitOptions};
    /// # async fn example(dataset: &Dataset, mask: RowAddrMask) -> Result<()> {
    /// let mut planner = dataset.scan();
    /// planner.project(&["id"])?.filter("id > 10")?.with_row_id_prefilter(mask);
    /// let options = SplitOptions {
    ///     max_rows: Some(1 << 20),
    ///     max_bytes: Some(256 << 20),
    /// };
    /// for split in planner.plan_splits(&options).await? {
    ///     // A local worker can reuse the planner's mask and scan options.
    ///     let mut scan = planner.clone();
    ///     scan.with_fragment_slices(&split).await?;
    ///     let batch = scan.try_into_batch().await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_splits(&self, options: &SplitOptions) -> Result<Vec<Vec<FragmentSlice>>> {
        self.plan_splits_by_index(options, &IndexSplitPolicy::default())
            .await
    }

    /// Divide a scan as in [`Self::plan_splits`], sizing splits according to
    /// [`IndexSplitPolicy`] without searching for matching rows.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::{IndexSplitPolicy, SplitOptions};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut scan = dataset.scan();
    /// scan.filter("id LIKE 'abc%'")?;
    /// let policy = IndexSplitPolicy::default()
    ///     .with_indexed_max_fragments(3_000)
    ///     .with_unindexed_max_fragments(100);
    /// let splits = scan.plan_splits_by_index(&SplitOptions::default(), &policy).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_splits_by_index(
        &self,
        options: &SplitOptions,
        policy: &IndexSplitPolicy,
    ) -> Result<Vec<Vec<FragmentSlice>>> {
        policy.validate(options)?;
        if self.aggregate.is_some() {
            return Err(Error::not_supported(
                "cannot plan splits of a scan that sets aggregate: use plan_aggregate_splits to merge partial states",
            ));
        }
        self.validate_split_scan()?;
        self.plan_fragment_slices(options, policy, &self.projection_plan.physical_projection)
            .await
    }

    pub(super) fn validate_split_scan(&self) -> Result<()> {
        let refused = [
            (
                "scalar_index_policy=require_full",
                self.scalar_index_policy == super::ScalarIndexPolicy::RequireFull,
            ),
            ("nearest", self.nearest.is_some()),
            ("full_text_search", self.full_text_query.is_some()),
            ("minhash_search", self.minhash_query.is_some()),
            ("filter_query", self.filter.query_filter.is_some()),
            ("limit", self.limit.is_some()),
            ("offset", self.offset.is_some()),
            ("order_by", self.ordering.is_some()),
            ("paginate", self.pagination.is_some()),
            (
                "a physical row selection (fragment_slices)",
                self.physical_row_addr_prefilter.is_some(),
            ),
        ];
        if let Some((option, _)) = refused.into_iter().find(|(_, set)| *set) {
            return Err(Error::not_supported(format!(
                "cannot plan splits of a scan that sets {option}: scanning the splits \
                 separately would not return the rows of the unsplit scan"
            )));
        }
        let dataset = &self.dataset;
        if !dataset.supports_physical_row_selection() {
            return Err(Error::not_supported(format!(
                "cannot plan splits of dataset {}: legacy storage cannot read fragment slices",
                dataset.uri()
            )));
        }

        // The planner and each worker would fold `now()` at different times.
        let raw_filter = self.get_raw_expr_filter()?;
        for expr in raw_filter
            .iter()
            .chain(self.projection_plan.raw_output_exprs())
            .chain(
                self.aggregate
                    .iter()
                    .flat_map(|agg| agg.group_by.iter().chain(&agg.aggregates)),
            )
        {
            if expr.exists(|node| {
                Ok(matches!(node, Expr::ScalarFunction(f)
                    if f.func.signature().volatility != Volatility::Immutable))
            })? {
                return Err(Error::not_supported(format!(
                    "cannot plan splits of a scan that evaluates {expr}: it calls a function \
                     whose result can change before the workers scan; bind its value as a literal"
                )));
            }
        }

        Ok(())
    }

    // Follow the worker's predicate routing, but only with information already
    // available in the snapshot. Even OR needs coverage of every search.
    async fn indexed_fragments(
        &self,
        filter: &Expr,
        indices: &[IndexMetadata],
        candidates: &RoaringBitmap,
    ) -> Result<RoaringBitmap> {
        // A row ID mask supplies the rows. The worker applies the predicate as a refine.
        if !self.use_scalar_index
            || self.use_external_mask()
            || self.include_deleted_rows
            || self.has_missing_row_counts()
        {
            return Ok(RoaringBitmap::new());
        }
        let expr = Planner::new(self.filterable_schema()?).optimize_expr(filter.clone())?;
        let (early, _) = self.split_row_offset_predicate(expr);
        let indices = self
            .scalar_index_selection
            .as_ref()
            .map_or(indices, |selection| selection.segments.as_slice());
        let info = self
            .dataset
            .scalar_index_info_from_listing(
                &early,
                indices,
                &self.ignored_scalar_index_names,
                ScalarIndexPlanning::MetadataOnly,
            )
            .await?;
        let plan = create_filter_plan(early, &info, true)?;
        let Some(query) = plan.index_query else {
            return Ok(RoaringBitmap::new());
        };
        // A take by row ID, address or offset bypasses the scalar search.
        if plan
            .full_expr
            .as_ref()
            .and_then(TakeOperation::try_from_expr)
            .is_some()
        {
            return Ok(RoaringBitmap::new());
        }
        let mut covered = candidates.clone();
        for search in ScalarIndexExec::unique_index_searches(&query) {
            let Some(bitmap) = &search.fragment_bitmap else {
                return Ok(RoaringBitmap::new());
            };
            covered &= bitmap;
        }
        Ok(covered)
    }

    pub(super) async fn plan_fragment_slices(
        &self,
        options: &SplitOptions,
        policy: &IndexSplitPolicy,
        projection: &Projection,
    ) -> Result<Vec<Vec<FragmentSlice>>> {
        let dataset = &self.dataset;
        let mut candidates = match &self.fragments {
            None => dataset.table_view().current_fragment_bitmap().into_owned(),
            Some(fragments) => {
                let mut scope = RoaringBitmap::new();
                for fragment in fragments {
                    let current = dataset.find_fragment(fragment.id).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "cannot plan splits: with_fragments names fragment_id={}, which is \
                             not in version {} of dataset {}",
                            fragment.id,
                            dataset.version().version,
                            dataset.uri()
                        ))
                    })?;
                    let fragment_id = current.id as u32;
                    if !scope.insert(fragment_id) {
                        return Err(Error::invalid_input(format!(
                            "cannot plan splits: with_fragments names fragment_id={fragment_id} \
                             more than once"
                        )));
                    }
                }
                scope
            }
        };
        let filter = self.get_expr_filter()?;
        let mut indexed = RoaringBitmap::new();
        let mut all_fragments = None;
        if !candidates.is_empty()
            && let Some(filter) = &filter
        {
            let (mut kept, indices) = dataset
                .candidates_and_indices(
                    ExprFilter::Datafusion(filter.clone()),
                    self.use_scalar_index,
                    &self.ignored_scalar_index_names,
                )
                .await?;
            if self.include_deleted_rows {
                // Index statistics leave out deleted rows, which this scan returns.
                let loaded = dataset.table_view().load_all_fragments().await?;
                kept.extend(
                    loaded
                        .iter()
                        .filter(|fragment| fragment.deletion_file.is_some())
                        .filter_map(|fragment| u32::try_from(fragment.id).ok()),
                );
                all_fragments = Some(loaded);
            }
            candidates &= kept;
            if *policy != IndexSplitPolicy::default()
                && !candidates.is_empty()
                && let Some(indices) = indices
            {
                indexed = self
                    .indexed_fragments(filter, &indices, &candidates)
                    .await?;
            }
        }
        let read_fields = match options.max_bytes.or(policy.unindexed_max_bytes) {
            None => HashSet::new(),
            Some(_) => {
                dataset
                    .empty_projection()
                    .union_columns(
                        filter.iter().flat_map(Planner::column_names_in_expr),
                        OnMissing::Ignore,
                    )?
                    .union_projection(projection)
                    .field_ids
            }
        };

        let mut fragments = Vec::with_capacity(candidates.len() as usize);
        if !candidates.is_empty() {
            let all_fragments = match all_fragments {
                Some(fragments) => fragments,
                None => dataset.table_view().load_all_fragments().await?,
            };
            let mut planned = RoaringBitmap::new();
            for fragment in all_fragments.iter() {
                let Some(fragment_id) = u32::try_from(fragment.id)
                    .ok()
                    .filter(|id| candidates.contains(*id))
                else {
                    continue;
                };
                // Manifests from Lance 0.16 and earlier can reuse an ID, and a
                // slice names its rows by fragment ID.
                if !planned.insert(fragment_id) {
                    return Err(Error::invalid_input(format!(
                        "cannot plan splits: version {} of dataset {} has more than one fragment \
                         with fragment_id={fragment_id}",
                        dataset.version().version,
                        dataset.uri()
                    )));
                }
                let indexed = indexed.contains(fragment_id) && fragment.overlays.is_empty();
                let mut bytes = 0_u128;
                let count_bytes = options.max_bytes.is_some()
                    || (!indexed && policy.unindexed_max_bytes.is_some());
                for file in &fragment.files {
                    if !count_bytes || !file.fields.iter().any(|id| read_fields.contains(id)) {
                        continue;
                    }
                    let size = file.file_size_bytes.get().ok_or_else(|| {
                        let cap = if options.max_bytes.is_some() {
                            "max_bytes"
                        } else {
                            "unindexed_max_bytes"
                        };
                        Error::invalid_input(format!(
                            "cannot plan splits with {cap}: data file {} of fragment_id={} has \
                             no recorded size in the manifest",
                            file.path, fragment_id
                        ))
                    })?;
                    bytes += u128::from(size.get());
                }
                // A count the manifest cannot vouch for is read from a data file,
                // so a missing file size is reported first.
                let rows = match trusted_manifest_physical_rows(dataset.manifest(), fragment) {
                    Some(rows) => rows,
                    None => {
                        FileFragment::new(dataset.clone(), fragment.clone())
                            .physical_rows()
                            .await?
                    }
                };
                fragments.push(FragmentSize {
                    fragment_id,
                    rows: rows as u64,
                    bytes,
                    indexed,
                });
            }
        }
        pack(&fragments, *options, *policy)
    }
}

/// A candidate fragment's physical rows and estimated scan bytes.
#[derive(Debug, Clone, Copy)]
struct FragmentSize {
    fragment_id: u32,
    rows: u64,
    bytes: u128,
    indexed: bool,
}

/// How a fragment with rows joins the splits.
struct Cut {
    fragment_id: u32,
    rows: u64,
    /// Whether the open split closes before this fragment.
    closes_open: bool,
    /// The fragment's leading `full_ranges` ranges of `range_rows` rows each
    /// become splits of their own. The rest of the fragment joins the open split.
    full_ranges: u64,
    range_rows: u64,
}

/// The cut of each fragment with rows, in order. Counting and building the
/// splits both follow these cuts, so the count is exact.
fn cuts(
    fragments: &[FragmentSize],
    options: SplitOptions,
    policy: IndexSplitPolicy,
) -> impl Iterator<Item = Cut> + '_ {
    // The original planner saturates each estimate and sum at u64::MAX.
    // Preserve its boundaries even when the global cap is that exact value.
    let estimate_limit = if policy == IndexSplitPolicy::default() {
        u128::from(u64::MAX)
    } else {
        u128::MAX
    };
    let mut open_rows = 0_u128;
    let mut open_bytes = 0_u128;
    let mut open_fragments = 0_u64;
    let mut open_indexed = false;
    fragments
        .iter()
        .filter(|fragment| fragment.rows > 0)
        .map(move |fragment| {
            let FragmentSize {
                fragment_id,
                rows,
                bytes,
                indexed,
            } = *fragment;
            let bytes = bytes.min(estimate_limit);
            let (limits, max_fragments) = policy.limits(options, indexed);
            let fragment_limit = max_fragments.unwrap_or_else(|| {
                if limits == SplitOptions::default() {
                    1
                } else {
                    u64::MAX
                }
            });
            let joined_rows = (open_rows + u128::from(rows)).min(estimate_limit);
            let joined_bytes = (open_bytes + bytes).min(estimate_limit);
            if open_fragments > 0
                && indexed == open_indexed
                && open_fragments < fragment_limit
                && limits
                    .max_rows
                    .is_none_or(|cap| joined_rows <= u128::from(cap))
                && limits
                    .max_bytes
                    .is_none_or(|cap| joined_bytes <= u128::from(cap))
            {
                open_rows = joined_rows;
                open_bytes = joined_bytes;
                open_fragments += 1;
                return Cut {
                    fragment_id,
                    rows,
                    closes_open: false,
                    full_ranges: 0,
                    range_rows: rows,
                };
            }
            // Bytes are spread evenly over the fragment's rows.
            let max_rows = limits.max_rows.unwrap_or(rows).min(rows);
            let rows_within_bytes = limits
                .max_bytes
                .and_then(|cap| (u128::from(cap) * u128::from(rows)).checked_div(bytes))
                .unwrap_or(u128::from(rows));
            let range_rows = rows_within_bytes.min(u128::from(max_rows)).max(1) as u64;
            let full_ranges = (rows - 1) / range_rows;
            let tail_rows = rows - full_ranges * range_rows;
            // For a multi-row range the product is bounded by cap * rows.
            let tail_bytes = (bytes * u128::from(tail_rows)).div_ceil(u128::from(rows));
            let cut = Cut {
                fragment_id,
                rows,
                closes_open: open_fragments > 0,
                full_ranges,
                range_rows,
            };
            open_indexed = indexed;
            open_fragments = 1;
            open_rows = u128::from(tail_rows);
            open_bytes = tail_bytes;
            cut
        })
}

/// Pack `fragments`, in scan order, into splits, refusing more than
/// [`MAX_SPLITS`] before building any.
fn pack(
    fragments: &[FragmentSize],
    options: SplitOptions,
    policy: IndexSplitPolicy,
) -> Result<Vec<Vec<FragmentSlice>>> {
    let closed = cuts(fragments, options, policy).fold(0_u64, |count, cut| {
        count.saturating_add(u64::from(cut.closes_open) + cut.full_ranges)
    });
    let count = closed.saturating_add(u64::from(fragments.iter().any(|f| f.rows > 0)));
    if count > MAX_SPLITS {
        let cap = |cap: Option<u64>| cap.map_or_else(|| "None".to_string(), |cap| cap.to_string());
        let policy = if policy == IndexSplitPolicy::default() {
            String::new()
        } else {
            format!(", {policy:?}")
        };
        return Err(Error::invalid_input(format!(
            "cannot plan {count} splits with max_rows={}, max_bytes={}{policy}: a plan holds at most \
             {MAX_SPLITS} splits, so raise a cap",
            cap(options.max_rows),
            cap(options.max_bytes)
        )));
    }

    let slice = |fragment_id, row_offset, row_count| FragmentSlice {
        fragment_id,
        row_offset,
        row_count,
    };
    let mut splits = Vec::with_capacity(count as usize);
    let mut open = Vec::new();
    for cut in cuts(fragments, options, policy) {
        if cut.closes_open {
            splits.push(std::mem::take(&mut open));
        }
        splits.extend((0..cut.full_ranges).map(|range| {
            vec![slice(
                cut.fragment_id,
                range * cut.range_rows,
                cut.range_rows,
            )]
        }));
        let tail_offset = cut.full_ranges * cut.range_rows;
        open.push(slice(cut.fragment_id, tail_offset, cut.rows - tail_offset));
    }
    if !open.is_empty() {
        splits.push(open);
    }
    Ok(splits)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::{Arc, Mutex};

    use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
    use arrow_array::cast::AsArray;
    use arrow_array::types::{
        Decimal128Type, DurationNanosecondType, Float32Type, Float64Type, Int32Type, Int64Type,
        UInt64Type,
    };
    use arrow_array::{
        Array, ArrayRef, Decimal128Array, DurationNanosecondArray, Float32Array, Int32Array,
        RecordBatch, RecordBatchIterator, record_batch,
    };
    use arrow_ipc::{reader::StreamReader, writer::StreamWriter};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema, TimeUnit};
    use datafusion::common::ScalarValue;
    use datafusion::functions::core::named_struct;
    use datafusion::functions::math::expr_fn::random;
    use datafusion::functions_aggregate::{
        array_agg::{array_agg, array_agg_udaf},
        average::{avg, avg_distinct},
        count::{count, count_distinct, count_udaf},
        first_last::{first_value, first_value_udaf, last_value, last_value_udaf},
        min_max::{max, min},
        string_agg::{string_agg, string_agg_udaf},
        sum::{sum, sum_distinct, sum_udaf},
    };
    use datafusion::logical_expr::{ExprFunctionExt, cast, col, expr::NullTreatment, lit};
    use futures::{StreamExt, TryStreamExt, stream};
    use lance_arrow::json::{JsonArray, is_arrow_json_field, is_json_field, json_field};
    use lance_datafusion::utils::SCALAR_INDEX_EVALUATIONS_METRIC;
    use lance_datagen::{Dimension, array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::minhash_lsh::MinHashQuery;
    use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
    use lance_io::stream::RecordBatchStream;
    use lance_io::utils::CachedFileSize;
    use lance_table::format::Fragment;
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::scanner::test_dataset::{
        TestVectorDataset, batch_row_ids, find_filtered_read,
    };
    use crate::dataset::scanner::{
        AggregateExpr, AggregateSplitPlan, ColumnOrdering, PageRequest, QueryFilter, RowAddrMask,
        RowAddrTreeMap,
    };
    use crate::dataset::{NewColumnTransform, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    fn slice(fragment_id: u32, row_offset: u64, row_count: u64) -> FragmentSlice {
        FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        }
    }

    #[rstest]
    #[case::one_split_per_fragment(
        &[(0, 30, 0), (1, 70, 0)],
        None,
        None,
        vec![vec![slice(0, 0, 30)], vec![slice(1, 0, 70)]]
    )]
    #[case::fragments_under_the_cap(
        &[(0, 30, 0), (1, 40, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 30)], vec![slice(1, 0, 40)]]
    )]
    #[case::packs_small_fragments(
        &[(0, 10, 0), (1, 20, 0), (2, 20, 0), (3, 30, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 10), slice(1, 0, 20), slice(2, 0, 20)], vec![slice(3, 0, 30)]]
    )]
    #[case::tail_joins_next_fragment(
        &[(0, 120, 0), (1, 10, 0), (2, 40, 0)],
        Some(50),
        None,
        vec![
            vec![slice(0, 0, 50)],
            vec![slice(0, 50, 50)],
            vec![slice(0, 100, 20), slice(1, 0, 10)],
            vec![slice(2, 0, 40)],
        ]
    )]
    #[case::exact_multiple_of_the_cap(
        &[(0, 100, 0), (1, 10, 0)],
        Some(50),
        None,
        vec![vec![slice(0, 0, 50)], vec![slice(0, 50, 50)], vec![slice(1, 0, 10)]]
    )]
    #[case::skips_zero_row_fragments(
        &[(0, 0, 0), (1, 10, 0), (2, 0, 0), (3, 10, 0)],
        Some(50),
        None,
        vec![vec![slice(1, 0, 10), slice(3, 0, 10)]]
    )]
    // Fragment 0 has 10 bytes per row, so bytes bind first; fragment 2 needs
    // no bytes, so rows bind.
    #[case::both_caps(
        &[(0, 40, 400), (1, 30, 30), (2, 30, 0), (3, 20, 0)],
        Some(50),
        Some(100),
        vec![
            vec![slice(0, 0, 10)],
            vec![slice(0, 10, 10)],
            vec![slice(0, 20, 10)],
            vec![slice(0, 30, 10)],
            vec![slice(1, 0, 30)],
            vec![slice(2, 0, 30), slice(3, 0, 20)],
        ]
    )]
    // A row over the byte cap is a split of its own.
    #[case::row_over_byte_cap(
        &[(0, 2, 300), (1, 1, 1)],
        None,
        Some(100),
        vec![vec![slice(0, 0, 1)], vec![slice(0, 1, 1)], vec![slice(1, 0, 1)]]
    )]
    fn packs_fragments(
        #[case] fragments: &[(u32, u64, u128)],
        #[case] max_rows: Option<u64>,
        #[case] max_bytes: Option<u64>,
        #[case] expected: Vec<Vec<FragmentSlice>>,
    ) {
        let fragments = fragments
            .iter()
            .map(|&(fragment_id, rows, bytes)| FragmentSize {
                fragment_id,
                rows,
                bytes,
                indexed: false,
            })
            .collect::<Vec<_>>();
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        assert_eq!(
            pack(&fragments, options, IndexSplitPolicy::default()).unwrap(),
            expected
        );
    }

    #[test]
    fn index_caps_compare_totals_wider_than_u64() {
        let limit = u128::from(u64::MAX);
        let fragments = [
            FragmentSize {
                fragment_id: 0,
                rows: 1,
                bytes: limit,
                indexed: false,
            },
            FragmentSize {
                fragment_id: 1,
                rows: 2,
                bytes: limit + 1,
                indexed: false,
            },
        ];
        let options = SplitOptions {
            max_rows: None,
            max_bytes: Some(u64::MAX),
        };
        let default = IndexSplitPolicy::default();
        assert_eq!(
            pack(&fragments, options, default).unwrap(),
            vec![vec![slice(0, 0, 1), slice(1, 0, 2)]]
        );
        let policy = default.with_unindexed_max_bytes(u64::MAX);
        assert_eq!(
            pack(&fragments, options, policy).unwrap(),
            vec![
                vec![slice(0, 0, 1)],
                vec![slice(1, 0, 1)],
                vec![slice(1, 1, 1)]
            ]
        );
    }

    #[test]
    fn groups_large_indexed_run_and_small_unindexed_tail() {
        let fragments = (0..10_000)
            .map(|fragment_id| FragmentSize {
                fragment_id,
                rows: 1,
                bytes: 0,
                indexed: fragment_id < 9_000,
            })
            .collect::<Vec<_>>();
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(3_000)
            .with_unindexed_max_fragments(100);
        let splits = pack(&fragments, SplitOptions::default(), policy).unwrap();
        assert_eq!(splits.len(), 13);
        assert!(splits[..3].iter().all(|s| s.len() == 3_000));
        assert!(splits[3..].iter().all(|s| s.len() == 100));
        assert!(
            splits
                .into_iter()
                .flatten()
                .eq((0..10_000).map(|i| slice(i, 0, 1)))
        );
    }

    #[test]
    fn class_changes_count_towards_one_split_budget() {
        let fragments = (0..=MAX_SPLITS as u32)
            .map(|fragment_id| FragmentSize {
                fragment_id,
                rows: 1,
                bytes: 0,
                indexed: fragment_id % 2 == 0,
            })
            .collect::<Vec<_>>();
        let policy = IndexSplitPolicy::default().with_indexed_max_fragments(10);
        let options = row_cap(Some(u64::MAX));
        assert_eq!(
            pack(&fragments[..MAX_SPLITS as usize], options, policy)
                .unwrap()
                .len() as u64,
            MAX_SPLITS
        );
        let err = pack(&fragments, options, policy).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("100001 splits"),
            "{err}"
        );
    }

    #[test]
    fn cuts_respect_class_caps_and_count_tails_as_fragments() {
        let fragments = [
            (true, 1, 1),
            (false, 5, 10),
            (false, 1, 1),
            (false, 1, 1),
            (true, 0, 0),
            (false, 1, 1),
            (true, 2, 1),
        ]
        .into_iter()
        .enumerate()
        .map(|(id, (indexed, rows, bytes))| FragmentSize {
            fragment_id: id as u32,
            rows,
            bytes,
            indexed,
        })
        .collect::<Vec<_>>();
        let policy = IndexSplitPolicy::default()
            .with_unindexed_max_fragments(2)
            .with_unindexed_max_bytes(5)
            .with_unindexed_max_rows(3);
        assert_eq!(
            pack(&fragments, row_cap(Some(10)), policy).unwrap(),
            vec![
                vec![slice(0, 0, 1)],
                vec![slice(1, 0, 2)],
                vec![slice(1, 2, 2)],
                vec![slice(1, 4, 1), slice(2, 0, 1)],
                vec![slice(3, 0, 1), slice(5, 0, 1)],
                vec![slice(6, 0, 2)],
            ]
        );
    }

    #[rstest]
    #[case::at_budget(MAX_SPLITS * 10, None)]
    #[case::over_budget(
        MAX_SPLITS * 10 + 1,
        Some("cannot plan 100001 splits with max_rows=10, max_bytes=None")
    )]
    #[case::far_over_budget(1_000_000_000, Some("cannot plan 100000000 splits"))]
    fn refuses_split_count_over_budget(#[case] rows: u64, #[case] expected: Option<&str>) {
        let fragment = FragmentSize {
            fragment_id: 0,
            rows,
            bytes: 0,
            indexed: false,
        };
        let options = SplitOptions {
            max_rows: Some(10),
            max_bytes: None,
        };
        match (
            pack(&[fragment], options, IndexSplitPolicy::default()),
            expected,
        ) {
            (Ok(splits), None) => assert_eq!(splits.len() as u64, MAX_SPLITS),
            (Err(err), Some(expected)) => assert!(
                matches!(err, Error::InvalidInput { .. })
                    && err.to_string().contains(expected)
                    && err.to_string().contains("at most 100000 splits"),
                "{err}"
            ),
            (result, expected) => panic!("planned {result:?}, expected {expected:?}"),
        }
    }

    /// Four 30-row fragments whose zone map lets `id` predicates prune them.
    /// Fragment 0 keeps 10 live rows.
    async fn pruned_fragments() -> Dataset {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(30))
            .await
            .unwrap();
        dataset.delete("id < 20").await.unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    fn id_scan(dataset: &Dataset, filter: Option<&str>) -> Scanner {
        let mut scanner = dataset.scan();
        scanner.project(&["id", "_rowaddr"]).unwrap();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        scanner
    }

    fn row_cap(max_rows: Option<u64>) -> SplitOptions {
        SplitOptions {
            max_rows,
            max_bytes: None,
        }
    }

    #[rstest]
    #[case::one_split_per_fragment(
        None,
        None,
        None,
        vec![
            vec![slice(0, 0, 30)],
            vec![slice(1, 0, 30)],
            vec![slice(2, 0, 30)],
            vec![slice(3, 0, 30)],
        ]
    )]
    // Counting only live rows would put fragments 0, 1 and 2 in one split.
    #[case::deleted_rows_count_toward_the_cap(
        None,
        None,
        Some(70),
        vec![vec![slice(0, 0, 30), slice(1, 0, 30)], vec![slice(2, 0, 30), slice(3, 0, 30)]]
    )]
    #[case::pruned_by_zone_map(
        None,
        Some("id >= 75"),
        None,
        vec![vec![slice(2, 0, 30)], vec![slice(3, 0, 30)]]
    )]
    #[case::scope_intersects_candidates(
        Some(vec![3, 0]),
        Some("id >= 75"),
        None,
        vec![vec![slice(3, 0, 30)]]
    )]
    #[case::empty_scope(Some(vec![]), None, None, vec![])]
    #[tokio::test]
    async fn plans_candidate_fragments(
        #[case] scope: Option<Vec<usize>>,
        #[case] filter: Option<&str>,
        #[case] max_rows: Option<u64>,
        #[case] expected: Vec<Vec<FragmentSlice>>,
    ) {
        let dataset = pruned_fragments().await;
        let mut scanner = id_scan(&dataset, filter);
        if let Some(scope) = scope {
            scanner.with_fragments(
                scope
                    .into_iter()
                    .map(|id| dataset.get_fragment(id).unwrap().metadata().clone())
                    .collect(),
            );
        }
        let options = row_cap(max_rows);
        let splits = scanner.plan_splits(&options).await.unwrap();
        assert_eq!(splits, expected);
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(2)
            .with_unindexed_max_fragments(2);
        let grouped = scanner
            .plan_splits_by_index(&options, &policy)
            .await
            .unwrap();
        assert!(grouped.iter().flatten().eq(splits.iter().flatten()));
    }

    async fn row_addrs(scanner: &Scanner) -> Vec<u64> {
        let batch = scanner.try_into_batch().await.unwrap();
        batch["_rowaddr"]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec()
    }

    #[rstest]
    #[case::default(true, &[], vec![vec![slice(2, 0, 2)], vec![slice(3, 0, 2)]])]
    #[case::disabled(false, &["id_zones"], vec![
        vec![slice(0, 0, 2)], vec![slice(1, 0, 2)], vec![slice(2, 0, 2)], vec![slice(3, 0, 2)]
    ])]
    #[case::ignore_one(true, &["id_zones"], vec![vec![slice(1, 0, 2), slice(2, 0, 2)], vec![slice(3, 0, 2)]])]
    #[tokio::test]
    async fn split_pruning_respects_scalar_index_options(
        #[case] use_index: bool,
        #[case] ignored_names: &[&str],
        #[case] expected: Vec<Vec<FragmentSlice>>,
    ) -> Result<()> {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("other", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(2))
            .await?;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        for (field, fragments) in [("id", vec![0, 1, 2, 3]), ("other", vec![0, 1, 2])] {
            dataset
                .create_index_builder(&[field], IndexType::ZoneMap, &params)
                .name(format!("{field}_zones"))
                .fragments(fragments)
                .await?;
        }
        let mut scan = dataset.scan();
        scan.filter("id >= 4 AND other >= 2")?
            .use_scalar_index(use_index)
            .with_ignored_scalar_indices(ignored_names.iter().copied());
        let options = SplitOptions::default();
        assert_eq!(
            scan.plan_splits(&options).await?,
            expected
                .iter()
                .flatten()
                .map(|&s| vec![s])
                .collect::<Vec<_>>()
        );
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(2)
            .with_unindexed_max_fragments(1);
        let splits = scan.plan_splits_by_index(&options, &policy).await?;
        assert_eq!(splits, expected);
        let mut rows = scan.clone();
        scan.aggregate(AggregateExpr::builder().count_star().alias("n").build())?;
        let plan = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await?;
        assert_eq!(plan.splits(), splits);
        if !use_index || ignored_names.is_empty() {
            return Ok(());
        }

        rows.with_row_address();
        let mut scanned = Vec::new();
        for split in &splits {
            let mut worker = rows.clone();
            worker.with_fragment_slices(split).await?;
            scanned.extend(row_addrs(&worker).await);
        }
        let mut unsplit = row_addrs(&rows).await;
        scanned.sort_unstable();
        unsplit.sort_unstable();
        assert_eq!(unsplit.len(), 4);
        assert_eq!(scanned, unsplit);

        assert_eq!(
            merged_splits(&scan, &plan).await,
            scan.try_into_batch().await?
        );
        Ok(())
    }

    #[rstest]
    #[case::unfiltered(None, false)]
    #[case::filtered(Some("id % 3 = 0"), false)]
    #[case::pruned(Some("id >= 50"), false)]
    // The zone map leaves out fragment 0's deleted rows, which this scan returns.
    #[case::deleted_rows(Some("id < 5 OR id >= 50"), true)]
    #[tokio::test]
    async fn splits_return_the_unsplit_scan(
        #[case] filter: Option<&str>,
        #[case] include_deleted_rows: bool,
    ) {
        let dataset = pruned_fragments().await;
        let scan = || {
            let mut scanner = id_scan(&dataset, filter);
            if include_deleted_rows {
                scanner
                    .project(&["id", "_rowid", "_rowaddr"])
                    .unwrap()
                    .include_deleted_rows()
                    .use_scalar_index(false);
            }
            scanner
        };
        let mut expected = row_addrs(&scan()).await;
        expected.sort_unstable();
        assert_eq!(include_deleted_rows, expected.contains(&0));

        let options = row_cap(Some(25));
        let splits = scan().plan_splits(&options).await.unwrap();
        let policy = IndexSplitPolicy::default().with_unindexed_max_rows(25);
        assert_eq!(
            scan()
                .plan_splits_by_index(&options, &policy)
                .await
                .unwrap(),
            splits
        );
        assert!(splits.len() > 1);
        let mut scanned = Vec::new();
        for split in &splits {
            assert!(split.iter().map(|slice| slice.row_count).sum::<u64>() <= 25);
            let mut worker = scan();
            worker.with_fragment_slices(split).await.unwrap();
            scanned.extend(row_addrs(&worker).await);
        }
        scanned.sort_unstable();
        assert_eq!(scanned, expected);
    }

    fn track_index_evaluations(scan: &mut Scanner) -> Arc<Mutex<Vec<usize>>> {
        let evaluations = Arc::new(Mutex::new(Vec::new()));
        let captured = evaluations.clone();
        scan.scan_stats_callback(Arc::new(move |stats| {
            let count = stats
                .all_counts
                .get(SCALAR_INDEX_EVALUATIONS_METRIC)
                .copied()
                .unwrap_or(0);
            captured.lock().unwrap().push(count);
        }));
        evaluations
    }

    #[rstest]
    #[case::indexed(&[slice(1, 198, 2)], &[1], (200, 200), &[398, 399])]
    #[case::unindexed(&[slice(2, 1, 3)], &[], (0, 10), &[401])]
    #[case::mixed(&[slice(1, 199, 1), slice(2, 0, 3)], &[1], (200, 210), &[399, 400, 401])]
    #[case::disjoint(&[slice(0, 0, 1)], &[], (0, 0), &[])]
    #[case::empty(&[], &[], (0, 0), &[])]
    #[tokio::test]
    async fn scalar_index_scope_follows_fragment_slices(
        #[case] slices: &[FragmentSlice],
        #[case] indexed: &[u32],
        #[case] coverage: (u64, u64),
        #[case] expected: &[i32],
    ) -> Result<()> {
        let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true).await?;
        fixture.make_scalar_index().await?;
        fixture.append_new_data().await?;

        // Fragment 0 is outside the scan, 1 is indexed and 2 was appended.
        let mut scan = fixture.dataset.scan();
        scan.with_fragments(fixture.dataset.fragments()[1..].to_vec());
        scan.filter("i < 402")?.project(&["i"])?;
        scan.with_fragment_slices(slices).await?;
        let plan = scan.create_plan().await?;
        let index = find_filtered_read(plan.as_ref())
            .and_then(|read| read.index_input())
            .and_then(|input| input.downcast_ref::<ScalarIndexExec>())
            .unwrap();
        let expected_scope = RoaringBitmap::from_iter(indexed.iter().copied());
        assert_eq!(index.fragment_scope(), Some(&expected_scope));
        assert_eq!(index.row_coverage(), Some(coverage));

        let evaluations = track_index_evaluations(&mut scan);
        let batch = scan.try_into_batch().await?;
        assert_eq!(batch["i"].as_primitive::<Int32Type>().values(), expected);
        assert_eq!(
            *evaluations.lock().unwrap(),
            [usize::from(!indexed.is_empty())]
        );
        Ok(())
    }

    #[rstest]
    #[case::indexed_fragments(IndexSplitPolicy::default().with_indexed_max_fragments(0), "indexed_max_fragments=0")]
    #[case::unindexed_fragments(IndexSplitPolicy::default().with_unindexed_max_fragments(0), "unindexed_max_fragments=0")]
    #[case::rows(IndexSplitPolicy::default().with_unindexed_max_rows(0), "unindexed_max_rows=0")]
    #[case::bytes(IndexSplitPolicy::default().with_unindexed_max_bytes(0), "unindexed_max_bytes=0")]
    #[case::rows_above_limit(IndexSplitPolicy::default().with_unindexed_max_rows(3), "unindexed_max_rows=3 exceeding max_rows=2")]
    #[case::bytes_above_limit(IndexSplitPolicy::default().with_unindexed_max_bytes(4), "unindexed_max_bytes=4 exceeding max_bytes=3")]
    #[tokio::test]
    async fn validates_index_caps_before_planning_an_empty_scope(
        #[case] policy: IndexSplitPolicy,
        #[case] message: &str,
    ) -> Result<()> {
        let dataset = dataset_from_batch(record_batch!(("id", Int32, [1])).unwrap()).await;
        let store = dataset.storage(None).await?;
        let options = SplitOptions {
            max_rows: Some(2),
            max_bytes: Some(3),
        };
        let mut scan = id_scan(&dataset, Some("id = 1"));
        scan.with_fragments(vec![]);
        store.io_stats_incremental();
        let read = scan
            .plan_splits_by_index(&options, &policy)
            .await
            .unwrap_err();
        scan.aggregate(AggregateExpr::builder().count_star().build())?;
        let aggregate = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await
            .unwrap_err();
        for error in [read, aggregate] {
            assert!(
                matches!(error, Error::InvalidInput { .. }) && error.to_string().contains(message),
                "{error}"
            );
        }
        assert_eq!(store.io_stats_incremental().read_iops, 0);
        Ok(())
    }

    #[rstest]
    #[case::both("a > 1 AND b < 14", &[1, 2])]
    #[case::either("a = 3 OR b = 10", &[1, 2])]
    #[case::negated("NOT (a = 3)", &[0, 1, 2])]
    #[case::refine("a = 3 AND b % 2 = 1", &[0, 1, 2])]
    #[case::unindexed_branch("a = 3 OR b % 2 = 1", &[])]
    #[case::take("_rowid = 3 AND a = 3", &[])]
    #[case::offset("_rowoffset = 3 AND a = 3", &[])]
    #[tokio::test]
    async fn split_coverage_follows_worker_searches(
        #[case] filter: &str,
        #[case] covered: &[u32],
    ) -> Result<()> {
        let mut dataset = gen_batch()
            .col("a", array::step::<Int32Type>())
            .col("b", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(4))
            .await?;
        let params = ScalarIndexParams::default();
        for (field, ids) in [("a", vec![0, 1, 2]), ("b", vec![1, 2, 3])] {
            dataset
                .create_index_builder(&[field], IndexType::BTree, &params)
                .fragments(ids)
                .await?;
        }
        let mut scan = dataset.scan();
        scan.with_row_id().filter(filter)?;
        let indices = dataset.load_indices().await?;
        let expr = scan.get_expr_filter()?.unwrap();
        let actual = scan
            .indexed_fragments(&expr, &indices, dataset.fragment_bitmap())
            .await?;
        assert_eq!(actual, RoaringBitmap::from_iter(covered.iter().copied()));
        if !covered.is_empty() {
            let worker = scan.create_filter_plan(true, None, None).await?;
            let query = worker.expr_filter_plan.index_query.unwrap();
            assert_eq!(
                actual,
                ScalarIndexExec::fragments_covered_by_index_query(&query, &dataset).await?
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn split_sizing_only_considers_fts_for_matching_predicates() -> Result<()> {
        use lance_index::scalar::inverted::InvertedIndexParams;

        let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true).await?;
        fixture.make_scalar_index().await?;
        let params = InvertedIndexParams::default()
            .max_token_length(None)
            .stem(false);
        fixture
            .dataset
            .create_index(&["s"], IndexType::Inverted, None, &params, true)
            .await?;
        let policy = IndexSplitPolicy::default().with_indexed_max_fragments(2);
        let options = SplitOptions::default();
        let mut scan = fixture.dataset.scan();
        // String equality cannot use the inverted index. Its publication
        // history has no bearing on the BTree search for i.
        scan.filter("i = 1 AND s = 's-1'")?;
        assert_eq!(
            scan.plan_splits_by_index(&options, &policy).await?,
            vec![vec![slice(0, 0, 200), slice(1, 0, 200)]]
        );
        // A token search would need to verify historical coverage.
        scan.filter("contains_tokens(s, 'word')")?;
        let store = fixture.dataset.storage(None).await?;
        store.io_stats_incremental();
        assert_eq!(scan.plan_splits_by_index(&options, &policy).await?.len(), 2);
        assert_eq!(store.io_stats_incremental().read_iops, 0);
        Ok(())
    }

    #[tokio::test]
    async fn split_sizing_uses_only_visible_segment_metadata() -> Result<()> {
        let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        fixture.make_segmented_scalar_index().await?;
        let version = fixture.dataset.version().version;
        fixture.append_new_data().await?;
        let dataset = Dataset::open(fixture.dataset.uri()).await?;
        let store = dataset.storage(None).await?;
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(2)
            .with_unindexed_max_fragments(3);
        let options = SplitOptions::default();
        let mut scan = dataset.scan();
        store.io_stats_incremental();
        assert_eq!(scan.plan_splits_by_index(&options, &policy).await?.len(), 1);
        assert_eq!(store.io_stats_incremental().read_iops, 0);
        scan.filter("i >= 0 AND i < 402")?;
        let expected = vec![
            vec![slice(0, 0, 200), slice(1, 0, 200)],
            vec![slice(2, 0, 10)],
        ];
        let evaluations = track_index_evaluations(&mut scan);
        assert_eq!(
            scan.plan_splits_by_index(&options, &policy).await?,
            expected
        );
        for request in store.io_stats_incremental().requests {
            assert!(
                !request
                    .path
                    .parts()
                    .any(|part| matches!(part.as_ref(), "_indices" | "data")),
                "{}",
                request.path
            );
        }
        assert_eq!(
            scan.plan_splits_by_index(&row_cap(Some(1)), &policy)
                .await?
                .len(),
            410
        );
        assert_eq!(store.io_stats_incremental().read_iops, 0);
        assert!(evaluations.lock().unwrap().is_empty());

        let mut deleted = scan.clone();
        deleted.with_row_id().include_deleted_rows();
        assert_eq!(
            deleted.plan_splits_by_index(&options, &policy).await?.len(),
            1
        );
        let mut old = dataset.checkout_version(version).await?.scan();
        old.filter("i >= 0")?;
        assert_eq!(
            old.plan_splits_by_index(&options, &policy).await?,
            expected[..1]
        );
        let mut segments = dataset.load_indices_by_name("i_idx").await?;
        segments.sort_by_key(|s| s.fragment_bitmap.as_ref().unwrap().min());
        let mut selected = scan.clone();
        selected.with_scalar_index_selection("i_idx".into(), vec![segments[0].clone()], None);
        assert_eq!(
            selected.plan_splits_by_index(&options, &policy).await?,
            vec![
                vec![slice(0, 0, 200)],
                vec![slice(1, 0, 200), slice(2, 0, 10)]
            ]
        );
        for missing_details in [false, true] {
            let mut incomplete = segments.clone();
            if missing_details {
                incomplete[0].index_details = None;
            } else {
                incomplete[0].fragment_bitmap = None;
            }
            selected.with_scalar_index_selection("i_idx".into(), incomplete, None);
            assert_eq!(
                selected
                    .plan_splits_by_index(&options, &policy)
                    .await?
                    .len(),
                1
            );
        }
        assert_eq!(
            scan.clone()
                .fast_search()
                .plan_splits_by_index(&options, &policy)
                .await?,
            expected
        );
        assert_eq!(
            scan.clone()
                .with_ignored_scalar_indices(["i_idx"])
                .plan_splits_by_index(&options, &policy)
                .await?
                .len(),
            1
        );
        assert_eq!(
            scan.use_scalar_index(false)
                .plan_splits_by_index(&options, &policy)
                .await?
                .len(),
            1
        );
        Ok(())
    }

    #[rstest]
    #[case::physical(false)]
    #[case::stable(true)]
    #[tokio::test]
    async fn index_sizing_reduces_worker_searches(#[case] stable: bool) -> Result<()> {
        let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, stable).await?;
        fixture.make_scalar_index().await?;
        fixture.append_new_data().await?;
        let mut scan = fixture.dataset.scan();
        scan.filter("i >= 2")?.project(&["i"])?;
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(2)
            .with_unindexed_max_rows(5);
        let options = SplitOptions::default();
        let splits = scan.plan_splits_by_index(&options, &policy).await?;
        assert_eq!(
            splits,
            vec![
                vec![slice(0, 0, 200), slice(1, 0, 200)],
                vec![slice(2, 0, 5)],
                vec![slice(2, 5, 5)],
            ]
        );
        let bounded = scan
            .plan_splits_by_index(&row_cap(Some(125)), &policy)
            .await?;
        assert_eq!(
            bounded,
            vec![
                vec![slice(0, 0, 125)],
                vec![slice(0, 125, 75)],
                vec![slice(1, 0, 125)],
                vec![slice(1, 125, 75)],
                vec![slice(2, 0, 5)],
                vec![slice(2, 5, 5)],
            ]
        );
        let baseline = scan.plan_splits(&row_cap(Some(100))).await?;
        assert_eq!(
            scan.plan_splits_by_index(&row_cap(Some(100)), &IndexSplitPolicy::default())
                .await?,
            baseline
        );
        for (plan, expected) in [(&baseline, 4), (&splits, 1)] {
            let mut worker = scan.clone();
            let evaluations = track_index_evaluations(&mut worker);
            let mut values = Vec::new();
            for split in plan {
                let mut worker = worker.clone();
                worker.with_fragment_slices(split).await?;
                let batch = worker.try_into_batch().await?;
                values.extend_from_slice(batch["i"].as_primitive::<Int32Type>().values());
            }
            assert!(values.into_iter().eq(2..410));
            assert_eq!(evaluations.lock().unwrap().iter().sum::<usize>(), expected);
        }
        scan.aggregate(AggregateExpr::builder().count_star().alias("n").build())?;
        let grouped = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await?;
        assert_eq!(grouped.splits(), splits);
        let baseline = scan.plan_aggregate_splits(&row_cap(Some(100))).await?;
        for (plan, expected) in [(baseline, 4), (grouped, 1)] {
            let evaluations = track_index_evaluations(&mut scan);
            let merged = merged_splits(&scan, &plan).await;
            assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 408);
            assert_eq!(evaluations.lock().unwrap().iter().sum::<usize>(), expected);
        }
        Ok(())
    }

    #[rstest]
    #[case::allow(RowAddrMask::from_allowed, &[0, 5, 6, 10, 16])]
    #[case::block(RowAddrMask::from_block, &[4, 7, 11, 12, 17])]
    #[case::empty(|_| RowAddrMask::allow_nothing(), &[])]
    #[tokio::test]
    async fn row_id_mask_splits_use_unindexed_limits(
        #[values(false, true)] stable: bool,
        #[case] mask: fn(RowAddrTreeMap) -> RowAddrMask,
        #[case] expected: &[i32],
    ) -> Result<()> {
        let data = record_batch!(
            ("id", Int32, (0..18).collect::<Vec<_>>()),
            (
                "k",
                Int32,
                [Some(1), Some(1), None, Some(0), Some(1), Some(1)].repeat(3)
            )
        )?;
        let schema = data.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: stable,
                max_rows_per_file: 6,
                ..Default::default()
            }),
        )
        .await?;
        // Use the dataset's own _rowids, including two that will be deleted.
        let selected = dataset
            .scan()
            .with_row_id()
            .filter("id IN (0, 1, 2, 3, 5, 6, 9, 10, 13, 16)")?
            .try_into_batch()
            .await?;
        let mask = mask(RowAddrTreeMap::from_iter(batch_row_ids(&selected)));
        dataset
            .create_index(
                &["k"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await?;
        dataset.delete("id IN (1, 13)").await?;

        let options = SplitOptions::default();
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(2)
            .with_unindexed_max_rows(3);
        let mut scan = dataset.scan();
        scan.filter("k = 1")?.project(&["id"])?;
        assert_eq!(scan.plan_splits_by_index(&options, &policy).await?.len(), 2);
        scan.with_row_id_prefilter(mask);
        let splits = scan.plan_splits_by_index(&options, &policy).await?;
        assert_eq!(splits.len(), 6);
        assert_eq!(splits, scan.plan_splits(&row_cap(Some(3))).await?);
        let evaluations = track_index_evaluations(&mut scan);
        for (i, split) in splits.iter().enumerate() {
            let mut worker = scan.clone();
            worker.with_fragment_slices(split).await?;
            let rows = worker.try_into_batch().await?;
            let in_split = expected
                .iter()
                .copied()
                .filter(|id| *id as usize / 3 == i)
                .collect::<Vec<_>>();
            assert_eq!(
                rows["id"].as_primitive::<Int32Type>().values().as_ref(),
                in_split.as_slice()
            );
        }
        assert_eq!(*evaluations.lock().unwrap(), [0; 6]);

        scan.aggregate(
            AggregateExpr::builder()
                .count_star()
                .alias("n")
                .sum("id")
                .build(),
        )?;
        let plan = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await?;
        assert_eq!(plan.splits(), splits);
        let evaluations = track_index_evaluations(&mut scan);
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(*evaluations.lock().unwrap(), [0; 6]);
        assert_eq!(merged, scan.try_into_batch().await?);
        assert_eq!(
            merged["n"].as_primitive::<Int64Type>().value(0),
            expected.len() as i64
        );
        Ok(())
    }

    #[rstest]
    #[case::prefix(IndexType::BTree, "id LIKE 'abc%'", true)]
    #[case::bitmap(IndexType::Bitmap, "id LIKE 'abc%'", true)]
    #[case::bitmap_contains(IndexType::Bitmap, "id LIKE '%bc%'", true)]
    #[case::bitmap_suffix(IndexType::Bitmap, "id LIKE '%bc0'", false)]
    #[case::suffix(IndexType::BTree, "id LIKE '%bc0'", false)]
    #[tokio::test]
    async fn size_splits_for_the_chosen_like_parser(
        #[case] index: IndexType,
        #[case] filter: &str,
        #[case] indexed: bool,
    ) -> Result<()> {
        let ids = [
            Some("abc0"),
            Some("x"),
            None,
            Some("abc1"),
            Some("x"),
            Some("abc2"),
            Some("abc3"),
            None,
            Some("abc4"),
            Some("abc4"),
            Some("x"),
            Some("y"),
            None,
            Some("z"),
            Some("abc5"),
            Some("abc6"),
            Some("x"),
            Some("abc7"),
            None,
            Some("abc8"),
            Some("abc9"),
            Some("y"),
            Some("abc10"),
            None,
        ];
        let data = record_batch!(
            ("id", Utf8, ids.to_vec()),
            ("seq", Int32, (0..24).collect::<Vec<_>>()),
            ("grp", Int32, (0..24).map(|i| i % 2).collect::<Vec<_>>())
        )?;
        let batches =
            |start, len| RecordBatchIterator::new([Ok(data.slice(start, len))], data.schema());
        let params = || {
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            })
        };
        let mut dataset = Dataset::write(batches(0, 16), "memory://", params()).await?;
        let index_params = match index {
            IndexType::Bitmap => ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            _ => ScalarIndexParams::default(),
        };
        dataset
            .create_index(&["id"], index, None, &index_params, true)
            .await?;
        dataset.append(batches(16, 8), params()).await?;
        dataset.delete("seq IN (5, 20)").await?;
        let fragments = dataset.fragments();
        assert_eq!(fragments.len(), 6);
        let whole = |i: usize| slice(fragments[i].id as u32, 0, 4);
        let policy = IndexSplitPolicy::default()
            .with_indexed_max_fragments(3)
            .with_unindexed_max_fragments(1);
        let options = SplitOptions::default();
        let mut scan = id_scan(&dataset, Some(filter));
        scan.project(&["_rowaddr", "seq", "id"])?;
        let splits = scan.plan_splits_by_index(&options, &policy).await?;
        if !indexed {
            assert_eq!(splits, scan.plan_splits(&options).await?);
            return Ok(());
        }
        assert_eq!(
            splits,
            vec![
                vec![whole(0), whole(1), whole(2)],
                vec![whole(3)],
                vec![whole(4)],
                vec![whole(5)]
            ]
        );
        let policy = policy.with_unindexed_max_rows(2);
        let splits = scan.plan_splits_by_index(&options, &policy).await?;
        let mut expected = vec![vec![whole(0), whole(1), whole(2)], vec![whole(3)]];
        for f in &fragments[4..] {
            expected.extend([
                vec![slice(f.id as u32, 0, 2)],
                vec![slice(f.id as u32, 2, 2)],
            ]);
        }
        assert_eq!(splits, expected);
        let mut batches = Vec::with_capacity(splits.len());
        for split in &splits {
            let mut worker = scan.clone();
            worker.with_fragment_slices(split).await?;
            batches.push(worker.try_into_batch().await?);
        }
        let sorted = |batch: &RecordBatch, key: &str| {
            take_record_batch(batch, &sort_to_indices(&batch[key], None, None).unwrap()).unwrap()
        };
        let rows = sorted(&concat_batches(&batches[0].schema(), &batches)?, "seq");
        assert_eq!(rows, sorted(&scan.try_into_batch().await?, "seq"));
        assert_eq!(
            rows,
            sorted(&scan.use_scalar_index(false).try_into_batch().await?, "seq")
        );
        let seq = [0, 3, 6, 8, 9, 14, 15, 17, 19, 22];
        assert_eq!(rows["seq"].as_primitive::<Int32Type>().values(), &seq);
        for (i, n) in seq.into_iter().enumerate() {
            let address = (fragments[n as usize / 4].id << 32) | (n % 4) as u64;
            assert_eq!(
                rows["_rowaddr"].as_primitive::<UInt64Type>().value(i),
                address
            );
            assert_eq!(
                rows["id"].as_string::<i32>().value(i),
                ids[n as usize].unwrap()
            );
        }

        let mut scan = dataset.scan();
        scan.filter(filter)?.aggregate(
            AggregateExpr::builder()
                .count_star()
                .alias("n")
                .count_distinct("id")
                .alias("distinct_ids")
                .sum("seq")
                .alias("total")
                .avg("seq")
                .alias("mean")
                .build(),
        )?;
        let plan = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await?;
        assert_eq!(plan.splits(), splits);
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await?);
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 10);
        assert_eq!(
            merged["distinct_ids"].as_primitive::<Int64Type>().value(0),
            9
        );
        assert_eq!(merged["total"].as_primitive::<Int64Type>().value(0), 113);
        assert_eq!(merged["mean"].as_primitive::<Float64Type>().value(0), 11.3);

        scan.aggregate(
            AggregateExpr::builder()
                .group_by("grp")
                .count_star()
                .alias("n")
                .sum("seq")
                .alias("total")
                .build(),
        )?;
        let plan = scan
            .plan_aggregate_splits_by_index(&options, &policy)
            .await?;
        let groups = sorted(&merged_splits(&scan, &plan).await, "grp");
        assert_eq!(groups, sorted(&scan.try_into_batch().await?, "grp"));
        assert_eq!(groups["n"].as_primitive::<Int64Type>().values(), &[5, 5]);
        assert_eq!(
            groups["total"].as_primitive::<Int64Type>().values(),
            &[50, 63]
        );
        Ok(())
    }

    #[tokio::test]
    async fn aggregate_workers_skip_unrelated_scalar_indices() -> Result<()> {
        let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        fixture.make_scalar_index().await?;
        fixture.append_new_data().await?;
        let mut scan = fixture.dataset.scan();
        scan.filter("i >= 2")?
            .aggregate(AggregateExpr::builder().count_star().alias("n").build())?;
        let plan = scan.plan_aggregate_splits(&SplitOptions::default()).await?;
        let evaluations = track_index_evaluations(&mut scan);

        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 408);
        // merged_splits runs the appended fragment first, then the two indexed ones.
        assert_eq!(*evaluations.lock().unwrap(), [0, 1, 1]);
        Ok(())
    }

    async fn dataset_from_batch(data: RecordBatch) -> Dataset {
        let schema = data.schema();
        Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap()
    }

    async fn merged_splits(scan: &Scanner, plan: &AggregateSplitPlan) -> RecordBatch {
        let worker = scan.clone();
        let partials = stream::iter(plan.splits().to_vec().into_iter().rev())
            .then(move |split| {
                let worker = worker.clone();
                async move { worker.execute_aggregate_split(&split).await }
            })
            .try_flatten();
        let results = plan.merge(partials).unwrap();
        let schema = results.schema();
        concat_batches(&schema, &results.try_collect::<Vec<_>>().await.unwrap()).unwrap()
    }

    #[rstest]
    #[case::global(false, None)]
    #[case::grouped(true, None)]
    #[case::masked_groups(true, Some(RowAddrMask::from_block(RowAddrTreeMap::from_iter([0]))))]
    #[tokio::test]
    async fn aggregate_splits_match_unsplit_scan(
        #[case] grouped: bool,
        #[case] mask: Option<RowAddrMask>,
    ) {
        // Unequal numbers of non-null values per split, a NULL group key and a
        // group (2) with only NULL values. Averaging worker averages is incorrect.
        let data = record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            (
                "key",
                Int32,
                [
                    Some(1),
                    Some(1),
                    None,
                    Some(2),
                    Some(1),
                    Some(1),
                    None,
                    Some(2),
                    Some(1),
                    None,
                    None,
                    Some(2)
                ]
            ),
            (
                "v",
                Int32,
                [
                    Some(5),
                    Some(7),
                    Some(42),
                    None,
                    None,
                    Some(77),
                    Some(20),
                    None,
                    Some(100),
                    Some(2),
                    Some(10),
                    None
                ]
            )
        )
        .unwrap();
        let schema = data.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id IN (2, 9)").await.unwrap();
        let mut agg = AggregateExpr::builder();
        if grouped {
            agg = agg.group_by("key");
        }
        let mut scan = dataset.scan();
        if let Some(mask) = mask {
            scan.with_row_id_prefilter(mask);
        }
        scan.batch_size(2)
            .filter("id != 5")
            .unwrap()
            .aggregate(
                agg.count_star()
                    .alias("rows")
                    .count("v")
                    .alias("present")
                    .sum("v")
                    .alias("total")
                    .min("v")
                    .alias("lo")
                    .max("v")
                    .alias("hi")
                    .avg("v")
                    .alias("mean")
                    .build(),
            )
            .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(3))).await.unwrap();
        assert_eq!(plan.splits().len(), 6);
        let expected = scan.try_into_batch().await.unwrap();
        // AVG has separate count and sum fields in the partial schema.
        assert_eq!(
            plan.partial_schema().fields().len(),
            expected.num_columns() + 1
        );
        let merged = merged_splits(&scan, &plan).await;
        if grouped {
            let sorted = |batch: &RecordBatch| {
                let order = sort_to_indices(&batch["key"], None, None).unwrap();
                take_record_batch(batch, &order).unwrap()
            };
            assert_eq!(merged.num_rows(), 3);
            assert_eq!(sorted(&merged), sorted(&expected));
            assert_eq!(
                sorted(&merge_splits_via_ipc(&scan, 3).await),
                sorted(&expected)
            );
        } else {
            assert_eq!(merged, expected);
            assert_eq!(merged["rows"].as_primitive::<Int64Type>().value(0), 9);
            assert_eq!(merged["present"].as_primitive::<Int64Type>().value(0), 5);
            assert_eq!(merged["total"].as_primitive::<Int64Type>().value(0), 142);
            assert_eq!(merged["lo"].as_primitive::<Int32Type>().value(0), 5);
            assert_eq!(merged["hi"].as_primitive::<Int32Type>().value(0), 100);
            assert_eq!(merged["mean"].as_primitive::<Float64Type>().value(0), 28.4);
        }
    }

    async fn aggregate_split_dataset() -> Dataset {
        // Group A's first 4 fails the filter, the second passes. B has only
        // null values. The scan excludes the deleted 100 and the filtered 200.
        // The first 4 still contributes to COUNT(x) despite its null sort key.
        let rows = [
            (Some("A"), Some(2), Some(true), Some("a")),
            (Some("A"), Some(4), Some(false), Some("b")),
            (Some("A"), Some(2), Some(true), Some("c")),
            (Some("B"), None, Some(true), None),
            (Some("A"), Some(4), Some(true), Some("b")),
            (Some("A"), Some(12), Some(true), Some("d")),
            (Some("B"), None, None, None),
            (None, Some(5), Some(true), Some("a")),
            (Some("A"), None, Some(true), Some("é")),
            (Some("A"), Some(100), Some(true), Some("deleted")),
            (None, Some(5), Some(false), Some("a")),
            (Some("A"), Some(200), Some(true), Some("outside")),
        ];
        let data = record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            ("k", Utf8, rows.map(|row| row.0).to_vec()),
            ("x", Int32, rows.map(|row| row.1).to_vec()),
            ("keep", Boolean, rows.map(|row| row.2).to_vec()),
            ("tag", Utf8, rows.map(|row| row.3).to_vec()),
            (
                "t",
                Int32,
                [
                    Some(30),
                    None,
                    Some(10),
                    Some(5),
                    Some(10),
                    Some(20),
                    Some(40),
                    Some(15),
                    Some(5),
                    Some(0),
                    Some(25),
                    None
                ]
            )
        )
        .unwrap();
        let schema = data.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id = 9").await.unwrap();
        dataset
    }

    async fn merge_splits_via_ipc(scan: &Scanner, cap: u64) -> RecordBatch {
        let plan = scan
            .plan_aggregate_splits(&row_cap(Some(cap)))
            .await
            .unwrap();
        assert_eq!(plan.splits().iter().any(|split| split.len() > 1), cap == 8);
        assert_eq!(
            plan.splits().iter().flatten().any(|s| s.row_offset > 0),
            cap == 3
        );
        // Exchange all states through a single Arrow IPC stream, including
        // multiple batches of the same group and variable-width list fields.
        let mut writer = StreamWriter::try_new(Vec::new(), &plan.partial_schema()).unwrap();
        for split in plan.splits().iter().rev() {
            let mut worker = scan.execute_aggregate_split(split).await.unwrap();
            while let Some(batch) = worker.try_next().await.unwrap() {
                assert_eq!(batch.schema(), plan.partial_schema());
                writer.write(&batch).unwrap();
            }
        }
        let bytes = writer.into_inner().unwrap();
        let reader = StreamReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
        let output = plan
            .merge(stream::iter(reader.map(|b| Ok(b.unwrap()))))
            .unwrap();
        concat_batches(
            &output.schema(),
            &output.try_collect::<Vec<_>>().await.unwrap(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn mixed_type_aggregate_expressions() {
        let dataset = aggregate_split_dataset().await;
        let mut scan = dataset.scan();
        // The columns are Int32, while unoptimized SQL plans use Int64 literals.
        scan.aggregate(AggregateExpr::datafusion(
            vec![(col("id") % lit(2_i64)).alias("parity")],
            vec![
                count(lit(1))
                    .filter(col("id").lt(lit(1_i64)))
                    .build()
                    .unwrap()
                    .alias("early"),
                sum((col("x") + lit(1_i64)) * lit(2_i32)).alias("total"),
                first_value(col("id"), vec![(col("t") + lit(1_i64)).sort(true, false)])
                    .alias("first_id"),
            ],
        ))
        .unwrap();

        let sort = |batch: &RecordBatch| {
            let order = sort_to_indices(&batch["parity"], None, None).unwrap();
            take_record_batch(batch, &order).unwrap()
        };
        let single = sort(&scan.try_into_batch().await.unwrap());
        let merged = sort(&merge_splits_via_ipc(&scan, 3).await);
        let expected = record_batch!(
            ("parity", Int64, [0, 1]),
            ("early", Int64, [1, 0]),
            ("total", Int64, [34, 450]),
            ("first_id", Int32, [8, 3])
        )
        .unwrap();
        assert_eq!(single.columns(), expected.columns());
        assert_eq!(merged, single);
    }

    #[rstest]
    #[case::whole_files(4)]
    #[case::cut_files(3)]
    #[case::packed_files(8)]
    #[tokio::test]
    async fn distinct_aggregates_merge_values_per_group_and_filter(
        #[case] cap: u64,
        #[values(false, true)] grouped: bool,
    ) {
        let dataset = aggregate_split_dataset().await;
        let pairs = count_udaf().call(vec![col("x"), col("tag")]);
        let ordered = |expr: Expr| {
            expr.order_by(vec![
                col("t").sort(true, false),
                (col("id") + lit(1)).sort(false, true),
            ])
            .build()
            .unwrap()
        };
        let mut scan = dataset.scan();
        scan.batch_size(2)
            .filter("id < 11")
            .unwrap()
            .aggregate(AggregateExpr::datafusion(
                if grouped { vec![col("k")] } else { vec![] },
                vec![
                    count(lit(1)).alias("rows"),
                    ordered(count(col("x"))),
                    count_distinct(col("x")).alias("unique_x"),
                    sum(col("x")).alias("total"),
                    ordered(sum(col("x"))).alias("ordered_total"),
                    ordered(avg(col("x"))).alias("mean"),
                    ordered(min(col("x"))).alias("lo"),
                    ordered(max(col("x"))).alias("hi"),
                    sum_distinct(col("x")).alias("unique_total"),
                    avg_distinct(col("x")).alias("unique_mean"),
                    sum(col("x"))
                        .filter(col("keep"))
                        .build()
                        .unwrap()
                        .alias("kept"),
                    sum(col("x"))
                        .distinct()
                        .filter(col("keep"))
                        .order_by(vec![col("x").sort(false, true)])
                        .build()
                        .unwrap()
                        .alias("unique_kept"),
                    sum(col("x"))
                        .distinct()
                        .filter(col("id").lt(lit(4)))
                        .build()
                        .unwrap()
                        .alias("early"),
                    count_distinct(col("k")).alias("keys"),
                    pairs.clone().distinct().build().unwrap().alias("pairs"),
                    pairs
                        .clone()
                        .distinct()
                        .filter(col("id").lt(lit(4)))
                        .build()
                        .unwrap()
                        .alias("early_pairs"),
                    pairs
                        .distinct()
                        .filter(col("keep"))
                        .order_by(vec![col("tag").sort(true, false)])
                        .build()
                        .unwrap()
                        .alias("kept_pairs"),
                    count_udaf()
                        .call(vec![col("x"), col("tag"), col("keep")])
                        .distinct()
                        .build()
                        .unwrap()
                        .alias("triples"),
                    // A valid struct with a null field is still a single non-null argument.
                    count_distinct(named_struct().call(vec![
                        lit("x"),
                        col("x"),
                        lit("tag"),
                        col("tag"),
                    ]))
                    .alias("structs"),
                ],
            ))
            .unwrap();
        let merged = merge_splits_via_ipc(&scan, cap).await;
        let single = scan.try_into_batch().await.unwrap();
        if grouped {
            let sort = |batch: &RecordBatch| {
                let order = sort_to_indices(&batch["k"], None, None).unwrap();
                take_record_batch(batch, &order).unwrap()
            };
            let merged = sort(&merged);
            assert_eq!(merged, sort(&single));
            let expected = record_batch!(
                ("k", Utf8, [None, Some("A"), Some("B")]),
                ("rows", Int64, [2, 6, 2]),
                ("present", Int64, [2, 5, 0]),
                ("unique_x", Int64, [1, 3, 0]),
                ("total", Int64, [Some(10), Some(24), None]),
                ("ordered_total", Int64, [Some(10), Some(24), None]),
                ("mean", Float64, [Some(5.), Some(4.8), None]),
                ("lo", Int32, [Some(5), Some(2), None]),
                ("hi", Int32, [Some(5), Some(12), None]),
                ("unique_total", Int64, [Some(5), Some(18), None]),
                ("unique_mean", Float64, [Some(5.), Some(6.), None]),
                ("kept", Int64, [Some(5), Some(20), None]),
                ("unique_kept", Int64, [Some(5), Some(18), None]),
                ("early", Int64, [None, Some(6), None]),
                ("keys", Int64, [0, 1, 1]),
                ("pairs", Int64, [1, 4, 0]),
                ("early_pairs", Int64, [0, 3, 0]),
                ("kept_pairs", Int64, [1, 4, 0]),
                ("triples", Int64, [2, 5, 0]),
                ("structs", Int64, [1, 5, 1])
            )
            .unwrap();
            assert_eq!(merged.columns(), expected.columns());
        } else {
            assert_eq!(merged, single);
            let expected = record_batch!(
                ("rows", Int64, [10]),
                ("present", Int64, [7]),
                ("unique_x", Int64, [4]),
                ("total", Int64, [34]),
                ("ordered_total", Int64, [34]),
                ("mean", Float64, [34.0 / 7.0]),
                ("lo", Int32, [2]),
                ("hi", Int32, [12]),
                ("unique_total", Int64, [23]),
                ("unique_mean", Float64, [5.75]),
                ("kept", Int64, [25]),
                ("unique_kept", Int64, [23]),
                ("early", Int64, [6]),
                ("keys", Int64, [2]),
                ("pairs", Int64, [5]),
                ("early_pairs", Int64, [3]),
                ("kept_pairs", Int64, [5]),
                ("triples", Int64, [7]),
                ("structs", Int64, [7])
            )
            .unwrap();
            assert_eq!(merged.columns(), expected.columns());
        }
    }

    async fn check_collection_splits(
        scan: &Scanner,
        grouped: bool,
        cap: u64,
    ) -> Result<RecordBatch> {
        let sort = |batch: RecordBatch| -> Result<RecordBatch> {
            if !grouped {
                assert_eq!(batch.num_rows(), 1);
                return Ok(batch);
            }
            let order = sort_to_indices(&batch["k"], None, None)?;
            let sorted = take_record_batch(&batch, &order)?;
            assert_eq!(
                sorted["k"].as_string::<i32>().iter().collect::<Vec<_>>(),
                [None, Some("A"), Some("B")]
            );
            Ok(sorted)
        };
        let single = sort(scan.try_into_batch().await?)?;
        let merged = sort(merge_splits_via_ipc(scan, cap).await)?;
        assert_eq!(merged, single);
        Ok(merged)
    }

    fn assert_collection_pair(
        batch: &RecordBatch,
        row: usize,
        array: &str,
        string: &str,
        expected: &[Option<&str>],
    ) {
        let values = batch[array].as_list::<i32>();
        assert!(values.is_valid(row));
        assert_eq!(
            values
                .value(row)
                .as_string::<i32>()
                .iter()
                .collect::<Vec<_>>(),
            expected
        );
        let present = expected.iter().copied().flatten().collect::<Vec<_>>();
        let strings = batch[string].as_string::<i64>();
        assert_eq!(strings.is_null(row), present.is_empty());
        if !present.is_empty() {
            assert_eq!(strings.value(row), present.join(","));
        }
    }

    #[rstest]
    #[case::whole_files(4)]
    #[case::cut_files(3)]
    #[case::packed_files(8)]
    #[tokio::test]
    async fn ordered_collections_merge_interleaved_values(
        #[case] cap: u64,
        #[values(false, true)] grouped: bool,
    ) -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let order = vec![col("t").sort(true, false), col("id").sort(true, false)];
        let tags = array_agg(col("tag"));
        let joined = string_agg(col("tag"), lit(","));
        let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let measures = vec![
            tags.clone().order_by(order.clone()).build()?.alias("tags"),
            array_agg(cast(col("tag"), dictionary.clone()))
                .order_by(order.clone())
                .build()?
                .alias("encoded_tags"),
            array_agg(cast(
                col("tag"),
                DataType::new_large_list(DataType::Utf8, true),
            ))
            .order_by(order.clone())
            .build()?
            .alias("tag_lists"),
            joined
                .clone()
                .order_by(order.clone())
                .build()?
                .alias("joined"),
            tags.clone()
                .order_by(order.clone())
                .filter(col("keep"))
                .build()?
                .alias("kept"),
            joined
                .order_by(order.clone())
                .filter(col("keep"))
                .build()?
                .alias("kept_joined"),
            tags.order_by(order)
                .null_treatment(NullTreatment::IgnoreNulls)
                .build()?
                .alias("present"),
            count(lit(1)).alias("n"),
        ];
        let mut scan = dataset.scan();
        scan.batch_size(2)
            .filter("id < 11")?
            .aggregate(AggregateExpr::datafusion(
                if grouped { vec![col("k")] } else { vec![] },
                measures,
            ))?;
        let merged = check_collection_splits(&scan, grouped, cap).await?;
        let check = |i: usize, tags: &[Option<&str>], kept: &[Option<&str>]| {
            assert_eq!(
                merged["n"].as_primitive::<Int64Type>().value(i),
                tags.len() as i64
            );
            assert_collection_pair(&merged, i, "tags", "joined", tags);
            assert_collection_pair(&merged, i, "kept", "kept_joined", kept);
            let encoded = merged["encoded_tags"].as_list::<i32>();
            assert!(encoded.is_valid(i));
            assert_eq!(encoded.values().data_type(), &dictionary);
            let decoded = arrow::compute::cast(&encoded.value(i), &DataType::Utf8).unwrap();
            assert_eq!(decoded.as_string::<i32>().iter().collect::<Vec<_>>(), tags);
            let lists = merged["tag_lists"].as_list::<i32>().value(i);
            let lists = lists.as_list::<i64>();
            assert_eq!(lists.len(), tags.len());
            for (list, tag) in lists.iter().zip(tags) {
                let list = list.unwrap();
                assert_eq!(list.as_string::<i32>().iter().collect::<Vec<_>>(), [*tag]);
            }
            let present = merged["present"].as_list::<i32>();
            let expected = tags
                .iter()
                .copied()
                .filter(Option::is_some)
                .collect::<Vec<_>>();
            assert_eq!(present.is_null(i), expected.is_empty());
            assert_eq!(
                present
                    .value(i)
                    .as_string::<i32>()
                    .iter()
                    .collect::<Vec<_>>(),
                expected
            );
        };
        let [a, b, c, d, e] = ["a", "b", "c", "d", "é"].map(Some);
        if grouped {
            check(0, &[a, a], &[a]);
            check(1, &[e, c, b, d, a, b], &[e, c, b, d, a]);
            check(2, &[None, None], &[None]);
        } else {
            check(
                0,
                &[None, e, c, b, a, d, a, a, None, b],
                &[None, e, c, b, a, d, a],
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::global(false)]
    #[case::grouped(true)]
    #[tokio::test]
    async fn distinct_collections_keep_each_measures_order(#[case] grouped: bool) -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let mut measures = Vec::new();
        for (suffix, asc) in [("asc", true), ("desc", false)] {
            let order = vec![col("tag").sort(asc, !asc)];
            measures.push(
                array_agg(col("tag"))
                    .distinct()
                    .order_by(order.clone())
                    .build()?
                    .alias(format!("array_{suffix}")),
            );
            measures.push(
                string_agg(col("tag"), lit(","))
                    .distinct()
                    .order_by(order)
                    .build()?
                    .alias(format!("string_{suffix}")),
            );
        }
        let mut scan = dataset.scan();
        scan.filter("id < 11")?
            .aggregate(AggregateExpr::datafusion(
                if grouped { vec![col("k")] } else { vec![] },
                measures,
            ))?;
        let merged = check_collection_splits(&scan, grouped, 3).await?;
        let check = |row, values: &[Option<&str>]| {
            assert_collection_pair(&merged, row, "array_asc", "string_asc", values);
            let reverse = values.iter().rev().copied().collect::<Vec<_>>();
            assert_collection_pair(&merged, row, "array_desc", "string_desc", &reverse);
        };
        let [a, b, c, d, e] = ["a", "b", "c", "d", "é"].map(Some);
        if grouped {
            check(0, &[a]);
            check(1, &[a, b, c, d, e]);
            check(2, &[None]);
        } else {
            check(0, &[a, b, c, d, e, None]);
        }
        Ok(())
    }

    #[rstest]
    #[case::multi(lit("::").alias("separator"), "::a,b::é::")]
    #[case::in_value(lit(","), ",a,b,é,")]
    #[case::empty(lit(""), "a,bé")]
    #[case::null(lit(ScalarValue::Null), "a,bé")]
    #[tokio::test]
    async fn ordered_strings_preserve_empty_values(
        #[case] delimiter: Expr,
        #[case] expected: &str,
    ) -> Result<()> {
        let data = record_batch!(
            ("id", Int32, [2, 4, 1, 3, 0]),
            (
                "v",
                Utf8,
                [Some("a,b"), Some(""), None, Some("é"), Some("")]
            )
        )?;
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        let order = vec![col("id").sort(true, false)];
        let joined = string_agg(col("v"), delimiter);
        scan.aggregate(AggregateExpr::datafusion(
            vec![],
            vec![
                joined
                    .clone()
                    .order_by(order.clone())
                    .build()?
                    .alias("joined"),
                joined
                    .order_by(order)
                    .null_treatment(NullTreatment::IgnoreNulls)
                    .filter(col("id").eq(lit(0)))
                    .build()?
                    .alias("empty"),
            ],
        ))?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(2))).await?;
        assert!(
            matches!(plan.partial_schema().field(0).data_type(), DataType::List(item)
            if item.data_type() == &DataType::LargeUtf8)
        );
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await?);
        assert_eq!(
            merged["joined"]
                .as_string::<i64>()
                .iter()
                .collect::<Vec<_>>(),
            [Some(expected)]
        );
        assert_eq!(
            merged["empty"]
                .as_string::<i64>()
                .iter()
                .collect::<Vec<_>>(),
            [Some("")]
        );
        Ok(())
    }

    #[tokio::test]
    async fn ordered_dictionary_values_share_keys_across_splits() -> Result<()> {
        // A key for each occurrence would overflow Int8. Only two keys are needed.
        let values = ["a", "b"].repeat(65);
        let data = record_batch!(
            ("v", Utf8, values.clone()),
            ("id", Int32, (0..130).collect::<Vec<_>>())
        )?;
        let dataset = dataset_from_batch(data).await;
        let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let mut scan = dataset.scan();
        let array = array_agg(cast(col("v"), dictionary.clone()))
            .order_by(vec![col("id").sort(true, false)])
            .build()?;
        scan.aggregate(AggregateExpr::datafusion(vec![], vec![array]))?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(65))).await?;
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await?);
        let result = merged.column(0).as_list::<i32>().value(0);
        assert_eq!(result.data_type(), &dictionary);
        let decoded = arrow::compute::cast(&result, &DataType::Utf8)?;
        assert_eq!(
            decoded
                .as_string::<i32>()
                .iter()
                .flatten()
                .collect::<Vec<_>>(),
            values
        );
        Ok(())
    }

    #[tokio::test]
    async fn ordered_collection_keys_use_wide_offsets() -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let keys = vec![
            col("tag").sort(true, false),
            cast(col("tag"), DataType::LargeUtf8).sort(false, true),
            named_struct()
                .call(vec![lit("x"), col("x")])
                .sort(false, true),
            col("id").sort(true, false),
        ];
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(
            vec![],
            vec![array_agg(col("id")).order_by(keys).build()?],
        ))?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(3))).await?;
        let schema = plan.partial_schema();
        let DataType::List(keys) = schema.field(1).data_type() else {
            panic!("expected a list of keys")
        };
        let DataType::Struct(fields) = keys.data_type() else {
            panic!("expected one struct per key")
        };
        assert_eq!(
            fields.iter().map(|f| f.data_type()).collect::<Vec<_>>(),
            [
                &DataType::LargeUtf8,
                &DataType::LargeBinary,
                &DataType::Int32
            ]
        );
        assert_eq!(
            merged_splits(&scan, &plan).await,
            scan.try_into_batch().await?
        );
        Ok(())
    }

    #[tokio::test]
    async fn ordered_collections_preserve_ties_and_nested_values() -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let mut scan = dataset.scan();
        let order = vec![col("t").sort(false, true)];
        let row = named_struct().call(vec![lit("id"), col("id"), lit("tag"), col("tag")]);
        scan.filter("k = 'A' AND id < 11")?
            .aggregate(AggregateExpr::datafusion(
                vec![],
                vec![
                    array_agg(row).order_by(order).build()?.alias("rows"),
                    array_agg(cast(col("tag"), DataType::Binary))
                        .order_by(vec![col("id").sort(true, false)])
                        .build()?
                        .alias("bytes"),
                ],
            ))?;
        for batch in [
            scan.try_into_batch().await?,
            merge_splits_via_ipc(&scan, 4).await,
        ] {
            let rows = batch["rows"].as_list::<i32>().value(0);
            let ids = rows
                .as_struct()
                .column(0)
                .as_primitive::<Int32Type>()
                .values();
            assert!(matches!(
                ids.as_ref(),
                [1, 0, 5, 2, 4, 8] | [1, 0, 5, 4, 2, 8]
            ));
            let tags = rows.as_struct().column(1).as_string::<i32>();
            assert_eq!(
                (tags.value(3), tags.value(4)),
                if ids[3] == 2 { ("c", "b") } else { ("b", "c") }
            );
            let bytes = batch["bytes"].as_list::<i32>().value(0);
            assert_eq!(
                bytes.as_binary::<i32>().iter().collect::<Vec<_>>(),
                ["a", "b", "c", "b", "d", "é"].map(|s| Some(s.as_bytes()))
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::whole_files(4)]
    #[case::cut_files(3)]
    #[case::packed_files(8)]
    #[tokio::test]
    async fn first_last_merge_candidates_by_key(
        #[case] cap: u64,
        #[values(false, true)] grouped: bool,
    ) -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let keys = vec![col("t").sort(true, false), col("id").sort(true, false)];
        let reverse = vec![col("t").sort(false, true), col("id").sort(false, true)];
        let measures = vec![
            first_value(col("id"), keys.clone()).alias("first_id"),
            last_value(col("id"), keys.clone()).alias("last_id"),
            first_value(col("x"), keys.clone()).alias("first_x"),
            last_value(col("x"), keys.clone()).alias("last_x"),
            first_value_udaf()
                .call(vec![col("x")])
                .order_by(keys.clone())
                .null_treatment(NullTreatment::IgnoreNulls)
                .build()?
                .alias("first_present"),
            last_value_udaf()
                .call(vec![col("x")])
                .order_by(keys.clone())
                .filter(col("keep"))
                .build()?
                .alias("last_kept"),
            first_value(col("tag"), keys).alias("first_tag"),
            first_value(col("id"), reverse.clone()).alias("reverse_id"),
            last_value_udaf()
                .call(vec![col("x")])
                .order_by(reverse)
                .null_treatment(NullTreatment::IgnoreNulls)
                .build()?
                .alias("reverse_present"),
        ];
        let mut scan = dataset.scan();
        scan.batch_size(2)
            .filter("id < 11")?
            .aggregate(AggregateExpr::datafusion(
                if grouped { vec![col("k")] } else { vec![] },
                measures,
            ))?;
        let merged = merge_splits_via_ipc(&scan, cap).await;
        let single = scan.try_into_batch().await?;
        // A starts with a real null at row 8. Ignoring nulls breaks the tie
        // between rows 2 and 4 by id. Row 1 wins last despite its null key.
        if grouped {
            let sort = |batch: &RecordBatch| {
                let order = sort_to_indices(&batch["k"], None, None).unwrap();
                take_record_batch(batch, &order).unwrap()
            };
            let merged = sort(&merged);
            assert_eq!(merged, sort(&single));
            let expected = record_batch!(
                ("k", Utf8, [None, Some("A"), Some("B")]),
                ("first_id", Int32, [7, 8, 3]),
                ("last_id", Int32, [10, 1, 6]),
                ("first_x", Int32, [Some(5), None, None]),
                ("last_x", Int32, [Some(5), Some(4), None]),
                ("first_present", Int32, [Some(5), Some(2), None]),
                ("last_kept", Int32, [Some(5), Some(2), None]),
                ("first_tag", Utf8, [Some("a"), Some("é"), None]),
                ("reverse_id", Int32, [10, 1, 6]),
                ("reverse_present", Int32, [Some(5), Some(2), None])
            )?;
            assert_eq!(merged.columns(), expected.columns());
        } else {
            assert_eq!(merged, single);
            let expected = record_batch!(
                ("first_id", Int32, [3]),
                ("last_id", Int32, [1]),
                ("first_x", Int32, [None::<i32>]),
                ("last_x", Int32, [4]),
                ("first_present", Int32, [2]),
                ("last_kept", Int32, [2]),
                ("first_tag", Utf8, [None::<&str>]),
                ("reverse_id", Int32, [1]),
                ("reverse_present", Int32, [2])
            )?;
            assert_eq!(merged.columns(), expected.columns());
        }
        Ok(())
    }

    #[rstest]
    #[case::pruned("id > 200", true, 0)]
    #[case::empty_workers("id % 2 = 3", false, 0)]
    #[case::no_eligible_rows("id >= 20", false, 1)]
    #[tokio::test]
    async fn ordered_aggregates_without_candidates(
        #[case] filter: &str,
        #[case] pruned: bool,
        #[case] expected_groups: usize,
        #[values(false, true)] grouped: bool,
    ) -> Result<()> {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        let order = vec![col("id").sort(true, false)];
        let groups = if grouped {
            vec![col("id").gt(lit(0u64))]
        } else {
            vec![]
        };
        scan.filter(filter)?.aggregate(AggregateExpr::datafusion(
            groups,
            vec![
                first_value_udaf()
                    .call(vec![col("id")])
                    .order_by(order.clone())
                    .filter(lit(false))
                    .build()?
                    .alias("a"),
                array_agg(col("id"))
                    .order_by(order.clone())
                    .filter(lit(false))
                    .build()?
                    .alias("arr"),
                string_agg(lit("x"), lit(","))
                    .order_by(order.clone())
                    .filter(lit(false))
                    .build()?
                    .alias("joined"),
                last_value_udaf()
                    .call(vec![col("id")])
                    .order_by(order)
                    .filter(lit(ScalarValue::Boolean(None)))
                    .build()?
                    .alias("z"),
            ],
        ))?;
        let plan = scan.plan_aggregate_splits(&SplitOptions::default()).await?;
        assert_eq!(plan.splits().is_empty(), pruned);
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await?);
        // A group survives when only its aggregate filters discard every row.
        assert_eq!(merged.num_rows(), if grouped { expected_groups } else { 1 });
        for name in ["a", "z", "arr", "joined"] {
            assert_eq!(merged[name].null_count(), merged.num_rows());
        }
        Ok(())
    }

    #[rstest]
    #[case::global(false)]
    #[case::grouped(true)]
    #[tokio::test]
    async fn repeated_sort_keys_preserve_names_and_tiebreakers(
        #[case] grouped: bool,
    ) -> Result<()> {
        let data = record_batch!(
            ("k", Int32, [1, 1, 1, 1]),
            ("id", Int32, [0, 1, 2, 3]),
            ("t", Int32, [1, 0, 0, 1])
        )?;
        let dataset = dataset_from_batch(data).await;
        let keys = vec![
            col("t").sort(true, false),
            col("t").sort(false, true),
            col("id").sort(false, true),
        ];
        let first = first_value(col("id"), keys.clone());
        let last = last_value(col("id"), keys.clone());
        // A worker can see unsorted input even if the incoming UDAF was
        // configured for an already ordered input by another planner.
        let hinted = array_agg_udaf()
            .as_ref()
            .clone()
            .with_beneficial_ordering(true)?
            .unwrap();
        let ids = Arc::new(hinted)
            .call(vec![col("id")])
            .order_by(keys)
            .build()?;
        let names = [
            first.schema_name().to_string(),
            last.schema_name().to_string(),
        ];
        let mut scan = dataset.scan();
        // Without grouping, the extra filter column shifts the worker's key positions.
        scan.filter("k = 1")?;
        scan.aggregate(AggregateExpr::datafusion(
            if grouped { vec![col("k")] } else { vec![] },
            vec![first, last, ids.alias("ids")],
        ))?;
        let single = scan.try_into_batch().await?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(2))).await?;
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, single);
        assert_eq!(
            merged["ids"]
                .as_list::<i32>()
                .value(0)
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[2, 1, 3, 0]
        );
        for (name, id) in names.iter().zip([2, 0]) {
            assert_eq!(
                merged[name.as_str()].as_primitive::<Int32Type>().value(0),
                id
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::global(false)]
    #[case::grouped(true)]
    #[tokio::test]
    async fn first_last_nested_keys_compare_null_children_across_batches(
        #[case] grouped: bool,
    ) -> Result<()> {
        let data = record_batch!(
            ("id", Int32, [0, 1]),
            ("t", Int32, [None, Some(1)]),
            ("k", Int32, [0, 0])
        )?;
        let dataset = dataset_from_batch(data).await;
        let key = named_struct().call(vec![lit("v"), col("t")]);
        let keys = vec![key.clone().sort(true, false), col("id").sort(true, false)];
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(
            if grouped { vec![col("k")] } else { vec![] },
            vec![
                first_value(col("id"), keys.clone()).alias("first"),
                last_value(col("id"), keys.clone()).alias("last"),
                last_value(key, keys).alias("payload"),
            ],
        ))?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(1))).await?;
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await?);
        assert_eq!(merged["first"].as_primitive::<Int32Type>().value(0), 1);
        assert_eq!(merged["last"].as_primitive::<Int32Type>().value(0), 0);
        assert!(merged["payload"].as_struct().column(0).is_null(0));
        Ok(())
    }

    #[rstest]
    #[case::global(false)]
    #[case::grouped(true)]
    #[tokio::test]
    async fn distinct_tuple_keys_preserve_boundaries_and_groups(#[case] grouped: bool) {
        // Neither concatenation nor a separator distinguishes all of these pairs.
        let rows = [
            (Some("ab"), Some("c"), 1),
            (Some("a"), Some("bc"), 1),
            (Some("a|"), Some("b"), 1),
            (Some("a"), Some("|b"), 2),
            (Some(""), Some(""), 2),
            (Some("ab"), Some("c"), 2),
            (None, Some("c"), 2),
            (Some("x"), None, 1),
        ];
        let data = record_batch!(
            ("a", Utf8, rows.map(|row| row.0).to_vec()),
            ("b", Utf8, rows.map(|row| row.1).to_vec()),
            ("k", Int32, rows.map(|row| row.2).to_vec())
        )
        .unwrap();
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        let mut agg = AggregateExpr::builder();
        if grouped {
            agg = agg.group_by("k");
        }
        scan.aggregate(
            agg.count_distinct_columns("a", "b", [])
                .count_distinct_columns("a", "k", ["b"])
                .alias("triples")
                .count_distinct_columns("a", "a", [])
                .alias("repeated")
                .build(),
        )
        .unwrap();
        let single = scan.try_into_batch().await.unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(4))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        for name in ["count(DISTINCT a,b)", "triples", "repeated"] {
            assert!(!merged.schema().field_with_name(name).unwrap().is_nullable());
        }
        if grouped {
            let sort = |batch: &RecordBatch| {
                let order = sort_to_indices(&batch["k"], None, None).unwrap();
                take_record_batch(batch, &order).unwrap()
            };
            let merged = sort(&merged);
            assert_eq!(merged, sort(&single));
            let expected = record_batch!(
                ("k", Int32, [1, 2]),
                ("count(DISTINCT a,b)", Int64, [3, 3]),
                ("triples", Int64, [3, 3]),
                ("repeated", Int64, [4, 3])
            )
            .unwrap();
            assert_eq!(merged.columns(), expected.columns());
        } else {
            assert_eq!(merged, single);
            for (name, count) in [("count(DISTINCT a,b)", 5), ("triples", 6), ("repeated", 5)] {
                assert_eq!(merged[name].as_primitive::<Int64Type>().value(0), count);
            }
        }
    }

    #[rstest]
    #[case::reordered("k", "a", vec!["b"])]
    #[case::missing("a", "k", vec![])]
    #[case::different_type("a", "k", vec!["k"])]
    #[tokio::test]
    async fn merge_rejects_incompatible_tuple_fields(
        #[case] first: &str,
        #[case] second: &str,
        #[case] rest: Vec<&str>,
    ) {
        let data =
            record_batch!(("a", Utf8, ["a"]), ("k", Int32, [1]), ("b", Utf8, ["b"])).unwrap();
        let dataset = dataset_from_batch(data).await;
        let count = |first, second, rest: Vec<&str>| {
            AggregateExpr::builder()
                .count_distinct_columns(first, second, rest)
                .alias("tuples")
                .build()
        };
        let mut scan = dataset.scan();
        scan.aggregate(count("a", "k", vec!["b"])).unwrap();
        let plan = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        let mut worker = dataset.scan();
        worker.aggregate(count(first, second, rest)).unwrap();
        let batches = worker
            .execute_aggregate_split(&plan.splits()[0])
            .await
            .unwrap();
        let mut output = plan.merge(batches).unwrap();
        let err = output.try_next().await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("state schema mismatch"),
            "{err}"
        );
    }

    #[rstest]
    #[case::pruned_global(false, "id > 200", true)]
    #[case::pruned_groups(true, "id > 200", true)]
    #[case::empty_workers(false, "id % 2 = 3", false)]
    #[case::empty_grouped_workers(true, "id % 2 = 3", false)]
    #[tokio::test]
    async fn empty_aggregate_splits(
        #[case] grouped: bool,
        #[case] filter: &str,
        #[case] pruned: bool,
    ) {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        let mut agg = AggregateExpr::builder();
        if grouped {
            agg = agg.group_by("id");
        }
        scan.filter(filter)
            .unwrap()
            .aggregate(
                agg.count_star()
                    .alias("n")
                    .count_distinct("id")
                    .alias("unique")
                    .count_distinct_columns("id", "id", [])
                    .alias("pairs")
                    .sum("id")
                    .avg("id")
                    .min("id")
                    .max("id")
                    .sum_distinct("id")
                    .avg_distinct("id")
                    .min_distinct("id")
                    .max_distinct("id")
                    .build(),
            )
            .unwrap();
        let plan = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        assert_eq!(plan.splits().is_empty(), pruned);
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged.num_rows(), usize::from(!grouped));
        if !grouped {
            assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 0);
            assert_eq!(merged["unique"].as_primitive::<Int64Type>().value(0), 0);
            assert_eq!(merged["pairs"].as_primitive::<Int64Type>().value(0), 0);
            assert!(merged.columns()[3..].iter().all(|column| column.is_null(0)));
        }
    }

    #[rstest]
    #[case::unfiltered(None, 1)]
    #[case::empty(Some("id > 200"), 0)]
    #[tokio::test]
    async fn distinct_literal_is_not_a_row_count(
        #[case] filter: Option<&str>,
        #[case] expected: i64,
        #[values(false, true)] tuple: bool,
    ) {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
        }
        let measure = if tuple {
            count_udaf()
                .call(vec![lit(1), lit("x")])
                .distinct()
                .build()
                .unwrap()
        } else {
            count_distinct(lit(1))
        };
        scan.aggregate(AggregateExpr::datafusion(vec![], vec![measure.alias("n")]))
            .unwrap();
        let plan = scan
            .plan_aggregate_splits(&row_cap(Some(17)))
            .await
            .unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), expected);
    }

    #[tokio::test]
    async fn aggregate_splits_respect_scope_pruning_and_per_aggregate_filters() {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        scan.with_fragments(
            vec![0, 1, 3]
                .into_iter()
                .map(|id| dataset.get_fragment(id).unwrap().metadata().clone())
                .collect(),
        );
        scan.filter("id >= 42")
            .unwrap()
            .aggregate(AggregateExpr::datafusion(
                vec![],
                vec![
                    count(lit(1))
                        .filter(col("id").lt(lit(51u64)))
                        .build()
                        .unwrap()
                        .alias("n"),
                    sum(col("id")).alias("total"),
                ],
            ))
            .unwrap();
        let plan = scan
            .plan_aggregate_splits(&row_cap(Some(17)))
            .await
            .unwrap();
        assert_eq!(
            plan.splits(),
            &[
                vec![slice(1, 0, 17)],
                vec![slice(1, 17, 13)],
                vec![slice(3, 0, 17)],
                vec![slice(3, 17, 13)],
            ]
        );
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 9);
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
    }

    #[tokio::test]
    async fn aggregate_splits_convert_json_keys_only_after_merge() {
        let schema = Arc::new(ArrowSchema::new(vec![json_field("meta", true)]));
        let keys = JsonArray::try_from_iter([Some("1"), Some("1")]).unwrap();
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(keys.into_inner())]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let mut scan = dataset.scan();
        scan.aggregate(
            AggregateExpr::builder()
                .group_by("meta")
                .count_star()
                .build(),
        )
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(1))).await.unwrap();
        assert!(is_json_field(plan.partial_schema().field(0)));
        let merged = merged_splits(&scan, &plan).await;
        assert!(is_arrow_json_field(merged.schema().field(0)));
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
    }

    #[rstest]
    #[case::nan([1., 2., f64::NAN, 5.], 1., f64::NAN)]
    #[case::negative_nan([1., 2., -f64::NAN, 5.], -f64::NAN, 5.)]
    #[case::infinity([f64::INFINITY; 4], f64::INFINITY, f64::INFINITY)]
    #[case::negative_infinity([f64::NEG_INFINITY; 4], f64::NEG_INFINITY, f64::NEG_INFINITY)]
    #[case::signed_zero([-0., -0., 0., 0.], -0., 0.)]
    #[tokio::test]
    async fn grouped_extrema_use_arrow_order(
        #[case] values: [f64; 4],
        #[case] lo: f64,
        #[case] hi: f64,
    ) {
        let data = record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("key", Int32, [1, 1, 1, 1]),
            ("v", Float64, values.to_vec())
        )
        .unwrap();
        let schema = data.schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(
            vec![col("key")],
            vec![
                min(col("v")).alias("lo"),
                max(col("v")).alias("hi"),
                min(col("v"))
                    .distinct()
                    .build()
                    .unwrap()
                    .alias("distinct_lo"),
                max(col("v"))
                    .distinct()
                    .build()
                    .unwrap()
                    .alias("distinct_hi"),
                max(col("v"))
                    .filter(col("id").not_eq(lit(2)))
                    .build()
                    .unwrap()
                    .alias("filtered"),
                min(col("v"))
                    .filter(col("id").lt(lit(0)))
                    .build()
                    .unwrap()
                    .alias("absent"),
            ],
        ))
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(2))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        for (column, expected) in [
            ("lo", lo),
            ("hi", hi),
            ("distinct_lo", lo),
            ("distinct_hi", hi),
            ("filtered", values[3]),
        ] {
            assert_eq!(
                merged[column]
                    .as_primitive::<Float64Type>()
                    .value(0)
                    .to_bits(),
                expected.to_bits()
            );
        }
        assert!(merged["absent"].is_null(0));
    }

    #[rstest]
    #[case::cancellation(vec![Some(-i64::MAX), Some(i64::MAX), Some(3)], Some(1))]
    #[case::maximum(vec![Some(i64::MAX), None, Some(i64::MAX)], Some(i64::MAX))]
    #[case::minimum(vec![Some(i64::MIN), Some(i64::MIN)], Some(i64::MIN))]
    #[case::truncate(vec![Some(-2), Some(-3)], Some(-2))]
    #[case::nulls(vec![None, None], None)]
    #[tokio::test]
    async fn duration_average_uses_a_wide_sum(
        #[case] values: Vec<Option<i64>>,
        #[case] expected: Option<i64>,
        #[values(false, true)] grouped: bool,
    ) {
        let data = RecordBatch::try_from_iter([
            (
                "key",
                Arc::new(Int32Array::from_value(1, values.len())) as ArrayRef,
            ),
            ("d", Arc::new(DurationNanosecondArray::from(values))),
        ])
        .unwrap();
        let schema = data.schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let mut scan = dataset.scan();
        let mut agg = AggregateExpr::builder();
        if grouped {
            agg = agg.group_by("key");
        }
        scan.aggregate(agg.avg("d").alias("mean").build()).unwrap();
        // Merging in reverse order adds 3 to i64::MAX before cancellation.
        let plan = scan.plan_aggregate_splits(&row_cap(Some(1))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(
            merged["mean"]
                .as_primitive::<DurationNanosecondType>()
                .iter()
                .collect::<Vec<_>>(),
            vec![expected]
        );
    }

    #[rstest]
    #[case::minimum(min(cast(col("s"), DataType::Float64)).filter(col("keep")).build().unwrap())]
    #[case::tuple(count_udaf().call(vec![col("key"), cast(col("s"), DataType::Float64)]).distinct().filter(col("keep")).build().unwrap())]
    #[tokio::test]
    async fn grouped_aggregates_preserve_argument_errors_before_filtering(#[case] measure: Expr) {
        let data = record_batch!(
            ("key", Int32, [1, 1]),
            ("s", Utf8, ["2", "bad"]),
            ("keep", Boolean, [true, false])
        )
        .unwrap();
        let schema = data.schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(vec![col("key")], vec![measure]))
            .unwrap();
        let plan = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        let mut worker = scan
            .execute_aggregate_split(&plan.splits()[0])
            .await
            .unwrap();
        for err in [
            scan.try_into_batch().await.unwrap_err(),
            worker.try_next().await.unwrap_err(),
        ] {
            assert!(
                matches!(err, Error::Arrow { .. })
                    && err.to_string().contains("Cannot cast string 'bad'"),
                "{err}"
            );
        }
    }

    #[rstest]
    #[case::global(false)]
    #[case::grouped(true)]
    #[tokio::test]
    async fn struct_aggregates_preserve_null_children_across_splits(#[case] grouped: bool) {
        let data = record_batch!(("k", Int32, [1, 1]), ("v", Int32, [None, Some(5)])).unwrap();
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        let value = named_struct().call(vec![lit("v"), col("v")]);
        scan.aggregate(AggregateExpr::datafusion(
            if grouped { vec![col("k")] } else { vec![] },
            vec![
                min(value.clone()).alias("lo"),
                max(value.clone()).alias("hi"),
                count_udaf()
                    .call(vec![value.clone(), col("k")])
                    .distinct()
                    .build()
                    .unwrap()
                    .alias("pairs"),
                min(value.clone())
                    .distinct()
                    .build()
                    .unwrap()
                    .alias("distinct_lo"),
                max(value).distinct().build().unwrap().alias("distinct_hi"),
            ],
        ))
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(1))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged["pairs"].as_primitive::<Int64Type>().value(0), 2);
        for name in ["lo", "distinct_lo"] {
            assert!(merged[name].is_valid(0));
            assert!(merged[name].as_struct().column(0).is_null(0));
        }
        for name in ["hi", "distinct_hi"] {
            assert_eq!(
                merged[name]
                    .as_struct()
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .value(0),
                5
            );
        }
    }

    #[tokio::test]
    async fn distinct_counts_merge_dictionary_values_with_wide_offsets() {
        let data = record_batch!((
            "s",
            Utf8,
            [
                Some("red"),
                Some("blue"),
                None,
                Some("blue"),
                Some("green"),
                None
            ]
        ))
        .unwrap();
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        // Each worker encodes "blue" with a different dictionary key.
        let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        scan.aggregate(AggregateExpr::datafusion(
            vec![],
            vec![
                count_distinct(col("s")),
                count_distinct(cast(col("s"), dictionary.clone())).alias("encoded"),
                count_distinct(cast(col("s"), DataType::Binary)).alias("bytes"),
                count_udaf()
                    .call(vec![cast(col("s"), dictionary), lit(1)])
                    .distinct()
                    .build()
                    .unwrap()
                    .alias("tuples"),
            ],
        ))
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(3))).await.unwrap();
        for (field, expected) in plan.partial_schema().fields().iter().zip([
            DataType::LargeUtf8,
            DataType::LargeUtf8,
            DataType::LargeBinary,
        ]) {
            assert!(
                matches!(field.data_type(), DataType::List(item) if item.data_type() == &expected),
                "{field:?}"
            );
        }
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        for name in ["count(DISTINCT s)", "encoded", "bytes", "tuples"] {
            assert_eq!(merged[name].as_primitive::<Int64Type>().value(0), 3);
        }
    }

    #[tokio::test]
    async fn distinct_average_uses_the_single_scan_input_type() {
        let n = 1_i64 << 53;
        let data = record_batch!(("x", Int64, [0, n, n + 1])).unwrap();
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        scan.aggregate(
            AggregateExpr::builder()
                .count_distinct("x")
                .alias("n")
                .sum_distinct("x")
                .alias("total")
                .avg_distinct("x")
                .alias("mean")
                .min_distinct("x")
                .max_distinct("x")
                .build(),
        )
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(1))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 3);
        assert_eq!(
            merged["total"].as_primitive::<Int64Type>().value(0),
            2 * n + 1
        );
        // AVG coerces to Float64 before DISTINCT, where n and n + 1 coincide.
        assert_eq!(
            merged["mean"].as_primitive::<Float64Type>().value(0),
            n as f64 / 2.
        );
        assert_eq!(
            merged["min(DISTINCT x)"]
                .as_primitive::<Int64Type>()
                .value(0),
            0
        );
        assert_eq!(
            merged["max(DISTINCT x)"]
                .as_primitive::<Int64Type>()
                .value(0),
            n + 1
        );
    }

    #[tokio::test]
    async fn distinct_decimal_states_preserve_scale_and_reject_incompatible_fields() {
        let data = RecordBatch::try_from_iter([(
            "x",
            Arc::new(
                Decimal128Array::from(vec![125, 250, 250, 125])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ) as ArrayRef,
        )])
        .unwrap();
        let dataset = dataset_from_batch(data).await;
        let mut scan = dataset.scan();
        scan.aggregate(
            AggregateExpr::builder()
                .sum_distinct("x")
                .alias("total")
                .avg_distinct("x")
                .alias("mean")
                .build(),
        )
        .unwrap();
        let plan = scan.plan_aggregate_splits(&row_cap(Some(2))).await.unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(
            merged["total"].as_primitive::<Decimal128Type>().value(0),
            375
        );
        assert_eq!(
            merged["mean"].as_primitive::<Decimal128Type>().value(0),
            1_875_000
        );

        let schema = plan.partial_schema();
        let changed_item = |ty| {
            let item = Arc::new(Field::new_list_field(ty, true));
            let first = schema.field(0).clone().with_data_type(DataType::List(item));
            ArrowSchema::new(vec![first, schema.field(1).clone()])
        };
        for wrong in [
            schema.project(&[1, 0]).unwrap(),
            changed_item(DataType::Int64),
            changed_item(DataType::Decimal128(20, 3)),
        ] {
            let input = RecordBatch::new_empty(Arc::new(wrong));
            let mut output = plan.merge(stream::iter([Ok(input)])).unwrap();
            let err = output.try_next().await.unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. })
                    && err.to_string().contains("state schema mismatch"),
                "{err}"
            );
        }
    }

    #[rstest]
    #[case::distinct(AggregateExpr::builder()
        .avg("id")
        .count_distinct("id")
        .count_distinct_columns("id", "id", [])
        .build())]
    #[case::collections(AggregateExpr::datafusion(vec![], vec![
        array_agg(col("id")).order_by(vec![col("id").sort(true, false)]).build().unwrap(),
        string_agg(lit("v"), lit(",")).order_by(vec![col("id").sort(false, true)]).build().unwrap(),
    ]))]
    #[case::ordered(AggregateExpr::datafusion(vec![], vec![
        last_value(col("id"), vec![col("id").sort(false, true)]),
    ]))]
    #[tokio::test]
    async fn aggregate_split_merge_rejects_final_values_and_propagates_errors(
        #[case] aggregate: AggregateExpr,
    ) {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        scan.aggregate(aggregate).unwrap();
        let plan = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        let finalized = scan.try_into_batch().await.unwrap();
        let mut worker = scan
            .execute_aggregate_split(&plan.splits()[0])
            .await
            .unwrap();
        let valid = worker.try_next().await.unwrap().unwrap();
        for (input, message) in [
            (Ok(valid.project(&[0, 1]).unwrap()), "state schema mismatch"),
            (Ok(finalized), "state schema mismatch"),
            (Err(Error::invalid_input("worker failed")), "worker failed"),
        ] {
            let mut output = plan
                .merge(stream::iter([Ok(valid.clone()), input]))
                .unwrap();
            let err = output.try_next().await.unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
                "{err}"
            );
        }
    }

    #[tokio::test]
    async fn ordered_collection_rejects_mismatched_value_and_key_lengths() -> Result<()> {
        let dataset = aggregate_split_dataset().await;
        let mut scan = dataset.scan();
        let tags = array_agg(col("tag"))
            .order_by(vec![col("id").sort(true, false)])
            .build()?;
        scan.aggregate(AggregateExpr::datafusion(vec![], vec![tags]))?;
        let plan = scan.plan_aggregate_splits(&row_cap(Some(3))).await?;
        // A global worker can emit empty states for idle partitions. Use
        // an actual non-empty key list and replace the paired values with null.
        let partial = scan
            .execute_aggregate_split(&plan.splits()[0])
            .await?
            .try_filter(|batch| {
                futures::future::ready(batch.column(0).null_count() == 0 && batch.num_rows() > 0)
            })
            .try_next()
            .await?
            .unwrap();
        let missing =
            arrow_array::new_null_array(partial.column(0).data_type(), partial.num_rows());
        let broken = RecordBatch::try_new(
            plan.partial_schema(),
            vec![missing, partial.column(1).clone()],
        )?;
        let mut out = plan.merge(stream::iter([Ok(broken)]))?;
        let err = out.try_next().await.unwrap_err();
        assert!(
            matches!(err, Error::Execution { .. }) && err.to_string().contains("same size"),
            "{err}"
        );
        Ok(())
    }

    #[rstest]
    #[case::union(ScalarValue::Union(
        Some((5, Box::new(ScalarValue::Int32(Some(7))))),
        [(5, Arc::new(Field::new("x", DataType::Int32, true)))].into_iter().collect(),
        arrow_schema::UnionMode::Dense,
    ))]
    #[case::empty_binary(ScalarValue::FixedSizeBinary(0, Some(vec![])))]
    #[case::empty_list(ScalarValue::try_new_null(&DataType::new_fixed_size_list(DataType::Int32, 0, true)).unwrap())]
    #[tokio::test]
    async fn distinct_aggregates_reject_unsupported_types_before_execution(
        #[case] value: ScalarValue,
        #[values(false, true)] array: bool,
    ) {
        let ty = value.data_type().to_string();
        let measure = if array {
            array_agg(lit(value.clone()))
                .distinct()
                .order_by(vec![lit(value).sort(true, false)])
                .build()
                .unwrap()
        } else {
            count_udaf()
                .call(vec![col("id"), lit(value)])
                .distinct()
                .build()
                .unwrap()
        };
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(vec![], vec![measure]))
            .unwrap();
        for err in [
            scan.try_into_batch().await.unwrap_err(),
            scan.plan_aggregate_splits(&SplitOptions::default())
                .await
                .unwrap_err(),
            scan.execute_aggregate_split(&[slice(0, 0, 1)])
                .await
                .err()
                .unwrap(),
        ] {
            assert!(
                matches!(err, Error::NotSupported { .. }) && err.to_string().contains(&ty),
                "{err}"
            );
        }
    }

    #[rstest]
    #[case::volatile_tuple(vec![], count_udaf().call(vec![col("id"), random()]).distinct().build().unwrap(), "random")]
    #[case::distinct_duration(vec![], avg_distinct(cast(col("id"), DataType::Duration(TimeUnit::Nanosecond))), "Duration")]
    #[case::negative_scale(vec![col("id")], avg_distinct(lit(ScalarValue::Decimal128(Some(1), 10, -1))), "negative scale")]
    #[case::distinct_sum_string(vec![], sum_distinct(lit("text")), "Utf8")]
    #[case::distinct_avg_string(vec![], avg_distinct(lit("text")), "Utf8")]
    #[case::volatile_sort_key(vec![], sum(col("id")).order_by(vec![random().sort(true, false)]).build().unwrap(), "random")]
    #[case::nested_aggregate(vec![], count(lit(1)).order_by(vec![sum(col("id")).sort(true, false)]).build().unwrap(), "AggregateFunction")]
    #[case::short_run_ends(vec![], array_agg(lit(ScalarValue::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int16, false)),
        Arc::new(Field::new("values", DataType::Int32, true)),
        Box::new(ScalarValue::Int32(Some(1))),
    ))).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "RunEndEncoded")]
    #[case::custom_array(vec![], datafusion_expr::create_udaf(
        "array_agg", vec![DataType::UInt64], Arc::new(DataType::UInt64), Volatility::Immutable,
        Arc::new(|_| unreachable!()), Arc::new(vec![DataType::UInt64]),
    ).call(vec![col("id")]).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "cannot split aggregate")]
    #[case::unordered_array(vec![], array_agg(col("id")), "require ORDER BY")]
    #[case::unordered_string(vec![], string_agg(lit("x"), lit(",")), "require ORDER BY")]
    #[case::varying_delimiter(vec![], string_agg(lit("x"), cast(col("id"), DataType::Utf8)).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "delimiter must be a string literal")]
    #[case::respect_null_strings(vec![], string_agg(lit("x"), lit(",")).order_by(vec![col("id").sort(true, false)]).null_treatment(NullTreatment::RespectNulls).build().unwrap(), "cannot respect nulls")]
    #[case::distinct_variance(vec![], datafusion::functions_aggregate::variance::var_sample(col("id")).distinct().build().unwrap(), "do not support DISTINCT or ORDER BY")]
    #[case::ordered_stddev(vec![], datafusion::functions_aggregate::stddev::stddev(col("id")).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "do not support DISTINCT or ORDER BY")]
    #[case::grouped_correlation(vec![col("id")], datafusion::functions_aggregate::correlation::corr(col("id"), col("id")), "CORR is only supported without GROUP BY")]
    #[case::distinct_correlation(vec![], datafusion::functions_aggregate::correlation::corr(col("id"), col("id")).distinct().build().unwrap(), "do not support DISTINCT or ORDER BY")]
    #[case::ordered_covariance(vec![], datafusion::functions_aggregate::covariance::covar_pop(col("id"), col("id")).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "do not support DISTINCT or ORDER BY")]
    #[case::unordered_first(vec![], first_value(col("id"), vec![]), "require ORDER BY")]
    #[case::unordered_last(vec![], last_value(col("id"), vec![]), "require ORDER BY")]
    #[case::distinct_first(vec![], first_value_udaf().call(vec![col("id")]).distinct().order_by(vec![col("id").sort(true, false)]).build().unwrap(), "do not support DISTINCT")]
    #[case::distinct_last(vec![], last_value_udaf().call(vec![col("id")]).distinct().order_by(vec![col("id").sort(true, false)]).build().unwrap(), "do not support DISTINCT")]
    #[case::union_key(vec![], first_value(col("id"), vec![lit(ScalarValue::Union(
        Some((0, Box::new(ScalarValue::Int32(Some(1))))),
        [(0, Arc::new(Field::new("x", DataType::Int32, true)))].into_iter().collect(),
        arrow_schema::UnionMode::Dense,
    )).sort(false, true)]), "Arrow unions")]
    #[case::volatile_last(vec![], last_value(col("id"), vec![(random() + lit(1.)).sort(true, false)]), "random")]
    #[case::unsupported_input(vec![], avg(lit("text")), "cannot split aggregate")]
    #[case::volatile_group(vec![random()], count(lit(1)), "random")]
    #[case::volatile_argument(vec![], sum(random()).alias("total"), "random")]
    #[tokio::test]
    async fn unsupported_aggregate_splits(
        #[case] keys: Vec<Expr>,
        #[case] aggregate: Expr,
        #[case] expected: &str,
    ) {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(keys, vec![aggregate]))
            .unwrap();
        let planning = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap_err();
        let execution = scan
            .execute_aggregate_split(&[slice(0, 0, 1)])
            .await
            .err()
            .unwrap();
        for err in [planning, execution] {
            assert!(
                matches!(err, Error::NotSupported { .. }) && err.to_string().contains(expected),
                "{err}"
            );
        }
    }

    #[rstest]
    #[case::missing_argument(count_udaf().call(vec![]).distinct().build().unwrap(), "requires an argument")]
    #[case::missing_column(count_distinct(col("missing")), "missing")]
    #[case::missing_sort_key(count(col("id")).distinct().order_by(vec![col("missing").sort(true, false)]).build().unwrap(), "missing")]
    #[case::missing_tuple_column(count_udaf().call(vec![col("id"), col("missing")]).distinct().build().unwrap(), "missing")]
    #[case::invalid_filter(sum(col("id")).distinct().filter(col("id")).build().unwrap(), "Boolean FILTER")]
    #[case::malformed_sum(sum_udaf().call(vec![col("id"), lit(1)]).distinct().build().unwrap(), "DISTINCT requires one argument")]
    #[case::array_no_args(array_agg_udaf().call(vec![]).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "expected one argument")]
    #[case::string_missing_delimiter(string_agg_udaf().call(vec![lit("x")]).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "expected two arguments")]
    #[case::distinct_array_key(array_agg(col("id")).distinct().order_by(vec![lit(1).sort(true, false)]).build().unwrap(), "value expression alone")]
    #[case::distinct_string_keys(string_agg(lit("x"), lit(",")).distinct().order_by(vec![lit("x").sort(true, false),col("id").sort(false,true)]).build().unwrap(), "value expression alone")]
    #[case::invalid_array_filter(array_agg(col("id")).order_by(vec![col("id").sort(true, false)]).filter(col("id")).build().unwrap(), "Boolean FILTER")]
    #[case::first_no_args(first_value_udaf().call(vec![]).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "expected one argument, got 0")]
    #[case::last_two_args(last_value_udaf().call(vec![col("id"), lit(1)]).order_by(vec![col("id").sort(true, false)]).build().unwrap(), "expected one argument, got 2")]
    #[case::missing_first_key(first_value(col("id"), vec![col("missing").sort(true, false)]), "missing")]
    #[case::invalid_last_filter(last_value_udaf().call(vec![col("id")]).order_by(vec![col("id").sort(true, false)]).filter(col("id")).build().unwrap(), "Boolean FILTER")]
    #[tokio::test]
    async fn invalid_aggregate_splits(#[case] expr: Expr, #[case] message: &str) {
        let dataset = pruned_fragments().await;
        let mut scan = dataset.scan();
        scan.aggregate(AggregateExpr::datafusion(vec![col("id")], vec![expr]))
            .unwrap();
        let planning = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap_err();
        let worker = scan
            .execute_aggregate_split(&[slice(0, 0, 1)])
            .await
            .err()
            .unwrap();
        for err in [planning, worker] {
            assert!(
                matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
                "{err}"
            );
        }
    }

    #[tokio::test]
    async fn aggregate_splits_require_an_aggregate_and_an_unsliced_scan() {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(30))
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        let mut scan = dataset.scan();
        let err = scan
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("Scanner::aggregate"),
            "{err}"
        );
        // The whole scan can count the index mask. A worker must only count
        // matches inside its own physical slice.
        scan.filter("id >= 7")
            .unwrap()
            .aggregate(AggregateExpr::builder().count_star().alias("n").build())
            .unwrap();
        for err in [
            scan.plan_splits(&row_cap(Some(0))).await.unwrap_err(),
            scan.plan_aggregate_splits(&row_cap(Some(0)))
                .await
                .unwrap_err(),
        ] {
            assert!(
                matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("max_rows=0"),
                "{err}"
            );
        }
        let plan = scan
            .plan_aggregate_splits(&row_cap(Some(13)))
            .await
            .unwrap();
        let merged = merged_splits(&scan, &plan).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 53);
        scan.with_fragment_slices(&[slice(0, 0, 2)]).await.unwrap();
        let err = scan
            .execute_aggregate_split(&plan.splits()[0])
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("physical row selection"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn counts_bytes_of_read_columns() {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(100))
            .await
            .unwrap();
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("wide".into(), "id * 2".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        // One fragment's `id` file fits the cap, but not with its `wide` file.
        let max_bytes = dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.files[0].file_size_bytes.get().unwrap().get())
            .max();
        let options = SplitOptions {
            max_rows: None,
            max_bytes,
        };
        let plan = async |dataset: &Dataset, columns: &[&str], filter: Option<&str>| {
            let mut scanner = dataset.scan();
            scanner.project(columns).unwrap();
            if let Some(filter) = filter {
                scanner.filter(filter).unwrap();
            }
            scanner.plan_splits(&options).await
        };
        let storage = dataset.storage(None).await.unwrap();
        storage.io_stats_incremental();
        let narrow = plan(&dataset, &["id"], None).await.unwrap();
        let wide = plan(&dataset, &["id", "wide"], None).await.unwrap();
        // Without a filter to prune with, planning reads only the manifest.
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        let policy = IndexSplitPolicy::default().with_unindexed_max_bytes(max_bytes.unwrap());
        let mut hidden = dataset.scan();
        hidden
            .project(&["id"])
            .unwrap()
            .filter("wide >= 0")
            .unwrap();
        assert_eq!(
            hidden
                .plan_splits_by_index(&SplitOptions::default(), &policy)
                .await
                .unwrap(),
            wide
        );
        assert_eq!(narrow.len(), 3);
        assert!(wide.len() > narrow.len(), "{wide:?}");
        assert_eq!(
            plan(&dataset, &["id"], Some("wide >= 0")).await.unwrap(),
            wide
        );

        // Aggregate input columns replace the output projection for sizing.
        storage.io_stats_incremental();
        let mut aggregate = dataset.scan();
        aggregate
            .aggregate(AggregateExpr::builder().sum("id").build())
            .unwrap();
        assert_eq!(
            aggregate
                .plan_aggregate_splits(&options)
                .await
                .unwrap()
                .splits(),
            narrow
        );
        // A column used only by ORDER BY still contributes to the byte cap.
        let order = vec![col("wide").sort(true, false)];
        for measure in [
            sum(col("id")).order_by(order.clone()).build().unwrap(),
            first_value(col("id"), order),
        ] {
            aggregate
                .aggregate(AggregateExpr::datafusion(vec![], vec![measure]))
                .unwrap();
            assert_eq!(
                aggregate
                    .plan_aggregate_splits(&options)
                    .await
                    .unwrap()
                    .splits(),
                wide
            );
            assert_eq!(
                aggregate
                    .plan_aggregate_splits_by_index(&SplitOptions::default(), &policy)
                    .await
                    .unwrap()
                    .splits(),
                wide
            );
        }
        aggregate
            .project(&["id"])
            .unwrap()
            .aggregate(AggregateExpr::builder().group_by("wide").sum("id").build())
            .unwrap();
        assert_eq!(
            aggregate
                .plan_aggregate_splits(&options)
                .await
                .unwrap()
                .splits(),
            wide
        );
        aggregate
            .aggregate(
                AggregateExpr::builder()
                    .count_distinct_columns("id", "wide", [])
                    .build(),
            )
            .unwrap();
        assert_eq!(
            aggregate
                .plan_aggregate_splits(&options)
                .await
                .unwrap()
                .splits(),
            wide
        );
        assert_eq!(storage.io_stats_incremental().read_iops, 0);

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        // An overlay is not counted, and only read files need a size.
        let mut manifest = dataset.manifest.as_ref().clone();
        let fragments = Arc::make_mut(&mut manifest.fragments);
        let data_file = fragments[0].files[0].clone();
        fragments[0].overlays.push(DataOverlayFile {
            data_file,
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0u32]))),
            committed_version: dataset.version().version,
        });
        let file = &mut fragments[1].files[1];
        file.file_size_bytes = CachedFileSize::unknown();
        let path = file.path.clone();
        dataset.manifest = Arc::new(manifest);
        assert_eq!(plan(&dataset, &["id"], None).await.unwrap(), narrow);
        // Fragment 1 is indexed, so its missing size is irrelevant until
        // the filter loses access to that index.
        let mut scan = dataset.scan();
        scan.project(&["wide"]).unwrap().filter("id >= 1").unwrap();
        let uncapped = SplitOptions::default();
        let splits = scan.plan_splits_by_index(&uncapped, &policy).await.unwrap();
        assert!(splits.contains(&vec![slice(1, 0, 100)]));
        let err = scan
            .use_scalar_index(false)
            .plan_splits_by_index(&uncapped, &policy)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("unindexed_max_bytes")
                && err.to_string().contains(&path),
            "{err}"
        );
        let err = plan(&dataset, &["id", "wide"], None).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains(&format!("data file {path} of fragment_id=1")),
            "{err}"
        );
    }

    #[rstest]
    #[case::zero_rows(|_: &Dataset| vec![], Some(0), None, "max_rows=0")]
    #[case::zero_bytes(|_: &Dataset| vec![], None, Some(0), "max_bytes=0")]
    #[case::repeated_fragment(
        |dataset: &Dataset| vec![dataset.manifest.fragments[1].clone(); 2],
        None,
        None,
        "fragment_id=1 more than once"
    )]
    #[case::unknown_fragment(
        |_: &Dataset| vec![Fragment::new(7)],
        None,
        None,
        "fragment_id=7, which is not in version"
    )]
    #[tokio::test]
    async fn rejects_invalid_requests(
        #[case] scope: fn(&Dataset) -> Vec<Fragment>,
        #[case] max_rows: Option<u64>,
        #[case] max_bytes: Option<u64>,
        #[case] expected: &str,
    ) {
        let dataset = pruned_fragments().await;
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        let mut scanner = dataset.scan();
        let scope = scope(&dataset);
        if !scope.is_empty() {
            scanner.with_fragments(scope);
        }
        let err = scanner.plan_splits(&options).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(expected),
            "{err}"
        );
    }

    /// Manifests from Lance 0.16 and earlier stay readable with a reused fragment ID.
    #[tokio::test]
    async fn rejects_duplicate_fragment_ids() {
        let mut dataset = pruned_fragments().await;
        let mut manifest = dataset.manifest.as_ref().clone();
        Arc::make_mut(&mut manifest.fragments)[2].id = 1;
        let location = dataset.manifest_location().clone();
        dataset.set_manifest(Arc::new(manifest), location);
        let err = dataset
            .scan()
            .plan_splits(&SplitOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains("more than one fragment with fragment_id=1"),
            "{err}"
        );
    }

    #[rstest]
    #[case::nearest(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.nearest("vec", &Float32Array::from(vec![0.0; 4]), 1).unwrap();
    }, "nearest")]
    #[case::full_text_search(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.full_text_search(FullTextSearchQuery::new("a".into())).unwrap();
    }, "full_text_search")]
    #[case::minhash_search(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.minhash_search(MinHashQuery::new("a", "id")).unwrap();
    }, "minhash_search")]
    #[case::filter_query(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        // No worker will validate the filter if the coordinator accepts this scan.
        scanner.with_fragments(vec![]).filter_query(QueryFilter::Fts(FullTextSearchQuery::new("a".into()))).unwrap();
    }, "filter_query")]
    #[case::limit(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.limit(Some(1), None).unwrap();
    }, "limit")]
    #[case::offset(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.limit(None, Some(1)).unwrap();
    }, "offset")]
    #[case::order_by(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.order_by(Some(vec![ColumnOrdering::asc_nulls_first("id".into())])).unwrap();
    }, "order_by")]
    #[case::aggregate(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.aggregate(AggregateExpr::builder().count_star().build()).unwrap();
    }, "aggregate")]
    #[case::paginate(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.paginate(PageRequest::new(NonZeroUsize::MIN));
    }, "paginate")]
    #[case::both_row_selections(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.with_row_id_prefilter(RowAddrMask::allow_nothing())
            .with_physical_row_addr_prefilter(RowAddrTreeMap::new());
    }, "a physical row selection")]
    #[case::physical_row_selection(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.with_physical_row_addr_prefilter(RowAddrTreeMap::new());
    }, "a physical row selection")]
    #[case::time_dependent_filter(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.filter("id < 5 AND now() IS NOT NULL").unwrap();
    }, "now()")]
    #[case::time_dependent_projection(LanceFileVersion::Stable, |scanner: &mut Scanner| {
        scanner.project_with_transform(&[("id", "id"), ("started_at", "now()")]).unwrap();
    }, "now()")]
    #[case::time_dependent_projection_named_like_a_column(
        LanceFileVersion::Stable,
        |scanner: &mut Scanner| {
            scanner.project_with_transform(&[("id", "now()")]).unwrap();
        },
        "now()"
    )]
    #[case::legacy_storage(LanceFileVersion::Legacy, |_: &mut Scanner| {}, "legacy storage")]
    #[tokio::test]
    async fn refuses_what_splitting_would_change(
        #[case] storage: LanceFileVersion,
        #[case] configure: fn(&mut Scanner),
        #[case] expected: &str,
    ) {
        let dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    data_storage_version: Some(storage),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        let check = |err: Error| {
            assert!(
                matches!(err, Error::NotSupported { .. }) && err.to_string().contains(expected),
                "{err}"
            );
        };
        check(scanner.plan_splits(&row_cap(Some(5))).await.unwrap_err());
        if scanner.aggregate.is_none() {
            scanner
                .aggregate(AggregateExpr::builder().count_star().build())
                .unwrap();
            check(
                scanner
                    .plan_aggregate_splits(&row_cap(Some(5)))
                    .await
                    .unwrap_err(),
            );
            check(
                scanner
                    .execute_aggregate_split(&[slice(0, 0, 1)])
                    .await
                    .err()
                    .unwrap(),
            );
        }
    }
}

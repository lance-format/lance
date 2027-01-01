// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_expr::{Expr, Operator};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::BinaryExpr;
use lance_arrow::DataTypeExt;
use lance_core::datatypes::{Field, OnMissing, Projection, format_field_path_minimal};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;
use lance_file::reader::FileReaderOptions;
use lance_index::scalar::expression::FilterPlan;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::Fragment;
use lance_table_runtime::fragment::read_defaults::{self, fragment_readahead_for_budget};

use crate::Dataset;
use crate::io::exec::FragmentIdColumn;

use super::dynamic_filter::remap_physical_expr_columns;
use super::public_blob_v2_binary_projection_schema;
#[cfg(test)]
use super::row_stream;
use super::stream::indexed_fragment_window;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilteredReadThreadingMode {
    /// This mode allows for multi-threading to be used even if there is only a single
    /// partition.  In this mode, readahead will be added via the try_buffered method.
    ///
    /// This mode is slightly less efficient as it is unlikely the decode will happen
    /// on the same thread as any downstream logic.  However, it is simple, and the reads
    /// are sequential.
    ///
    /// The number of threads is specified by the parameter
    OnePartitionMultipleThreads(usize),

    /// This mode will use a single thread per partition.  This is more traditional for
    /// DataFusion and should give better performance for complex queries that have a
    /// lot of downstream processing.  However, you will want to make sure to create the
    /// node with enough partitions or else you will not get any parallelism.
    ///
    /// The number of partitions is specified by the parameter.
    MultiplePartitions(usize),
}

/// The I/O buffer of a filtered read, which a session read memory limit
/// admits: see [`read_defaults::io_buffer_size`].
pub fn io_buffer_size(dataset: &Dataset, options: &FilteredReadOptions) -> Option<u64> {
    read_defaults::io_buffer_size(
        options.io_buffer_size_bytes,
        dataset.session.read_budget().is_some(),
    )
}

/// Columns a filter needs read, with a column that appears only as the operand
/// of `IS NULL` / `IS NOT NULL` replaced by its narrowest fixed-width leaf.
///
/// A nested column's validity is carried by every leaf under it, so the check
/// is answered from one narrow leaf instead of the whole column. A column with
/// no such leaf (a bare `large_binary`, a blob) is read whole.
pub fn filter_read_columns(filter: &Expr, projection: &Projection) -> Vec<String> {
    let null_checked = null_check_only_columns(filter);
    let schema = projection.base_schema();
    Planner::read_columns_in_expr(filter, projection.base())
        .into_iter()
        .map(|column| {
            if !null_checked.contains(&column) {
                return column;
            }
            schema
                .resolve(&column)
                .and_then(|fields| validity_leaf(fields.last()?))
                .map(|leaf| format!("{column}.{leaf}"))
                .unwrap_or(column)
        })
        .collect()
}

/// Columns referenced only as the direct operand of a null check.
fn null_check_only_columns(filter: &Expr) -> HashSet<String> {
    let mut null_checked = HashSet::new();
    let mut other = HashSet::new();
    filter
        .apply(|expr| {
            match expr {
                Expr::IsNull(inner) | Expr::IsNotNull(inner) => {
                    if let Expr::Column(column) = inner.as_ref() {
                        null_checked.insert(column.name.clone());
                        return Ok(TreeNodeRecursion::Jump);
                    }
                }
                Expr::Column(column) => {
                    other.insert(column.name.clone());
                }
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("infallible visitor");
    null_checked.difference(&other).cloned().collect()
}

/// Path, relative to `field`, of its narrowest fixed-width leaf, preferring
/// leaves under fewer list levels. `None` when `field` is a leaf, is stored as
/// one physical column (blob, packed struct, map), or has no such leaf.
fn validity_leaf(field: &Field) -> Option<String> {
    field
        .validity_leaf_path()
        .map(|path| format_field_path_minimal(&path))
}

/// Top-level names of the projected fields, listing a partially projected
/// nested field by the paths of its projected leaves.
pub fn projected_column_names(projection: &Projection) -> Vec<String> {
    fn leaf_count(field: &Field) -> usize {
        if field.children.is_empty() {
            1
        } else {
            field.children.iter().map(leaf_count).sum()
        }
    }
    fn leaf_paths<'a>(field: &'a Field, prefix: &mut Vec<&'a str>, names: &mut Vec<String>) {
        prefix.push(&field.name);
        if field.children.is_empty() {
            names.push(format_field_path_minimal(prefix));
        } else {
            for child in &field.children {
                leaf_paths(child, prefix, names);
            }
        }
        prefix.pop();
    }
    let base = projection.base_schema();
    let mut names = Vec::new();
    for field in &projection.to_bare_schema().fields {
        let whole = field.is_blob()
            || base
                .field_by_id(field.id)
                .is_none_or(|base_field| leaf_count(base_field) == leaf_count(field));
        if whole {
            names.push(field.name.clone());
        } else {
            leaf_paths(field, &mut Vec::new(), &mut names);
        }
    }
    names
}

#[derive(Debug, Clone)]
pub(super) struct PushedStaticPruneState {
    bound_full_filter: Option<Expr>,
    bound_refine_filter: Option<Expr>,
    predicates: Vec<Expr>,
}

/// Options for a filtered read.
#[derive(Debug, Clone)]
pub struct FilteredReadOptions {
    pub(super) scoped_io_stats: Option<Arc<dyn IoStatsRecorder>>,
    /// A terminal ranked page may attach columns in storage or completion order.
    pub(crate) unordered_row_stream: bool,
    /// Whether `index_input` is an explicitly cost-gated, reconstructible scalar-index
    /// prefilter eligible for post-evaluation working-set fallback in `FilteredReadExec`.
    /// Must remain `false` for literal external masks (`with_row_id_prefilter`) and
    /// `ScalarIndexPolicy::RequireFull`.
    pub(crate) scalar_index_cost_gated: bool,
    /// Upper bound on already selected, reorderable search hits, when known.
    pub(crate) selected_page_rows: Option<usize>,
    #[cfg(test)]
    pub(super) decode_probe: Option<Arc<row_stream::DecodeProbe>>,
    #[cfg(test)]
    pub(super) gather_probe: Option<Arc<row_stream::GatherProbe>>,
    /// The range of rows to read before applying the filter.
    pub scan_range_before_filter: Option<Range<u64>>,
    /// The range of rows to read after applying the filter.
    pub scan_range_after_filter: Option<Range<u64>>,
    /// Include deleted rows in the scan; they are returned with a null row id
    pub with_deleted_rows: bool,
    pub(crate) fragment_id_column: Option<FragmentIdColumn>,
    /// The maximum number of rows per batch
    pub batch_size: Option<u32>,
    /// File reader options to use when reading data files.
    pub file_reader_options: Option<FileReaderOptions>,
    /// Controls how many fragments to read ahead
    pub fragment_readahead: Option<usize>,
    /// The fragments to read
    pub fragments: Option<Arc<Vec<Fragment>>>,
    /// Physical `(fragment_id, row_offset)` allow-list applied before filters.
    pub(crate) physical_row_addr_prefilter: Option<Arc<RowAddrTreeMap>>,
    /// The projection to use for the scan
    pub projection: Projection,
    /// If there is a scalar index input, and the index result we get from that input is exact,
    /// then we will only apply the refine filter to batches covered by the result.
    pub refine_filter: Option<Expr>,
    /// The filter to apply during the read.  If possible we will try and use the scalar index
    /// result to avoid applying this (and instead only apply the refine filter) but in some cases
    /// the index result does not cover all fragments or is not exact.
    pub full_filter: Option<Expr>,
    pub(super) physical_filters: Vec<(Expr, Arc<dyn PhysicalExpr>)>,
    /// Advisory dynamic filters pushed down from parent operators (e.g. `HashJoinExec`,
    /// `SortExec` TopK). Evaluated post-projection on the node's output schema and used
    /// for execute-time whole-fragment pruning; never encoded on the protobuf wire.
    pub(super) pushed_dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// Wire-safe static logical predicates pushed down after planning, bound to the
    /// exact `(full_filter, refine_filter)` pair active when merged so direct field
    /// replacement or clearing on a cloned `FilteredReadOptions` invalidates stale
    /// pruning predicates.
    pub(super) pushed_static_prune: Option<PushedStaticPruneState>,
    /// Scanner scalar-index policy threaded into execute-time fragment pruning.
    pub(crate) use_scalar_index: bool,
    /// Scanner ignored scalar index names threaded into execute-time fragment pruning.
    pub(crate) ignored_scalar_index_names: Arc<HashSet<String>>,
    /// The threading mode to use for the scan
    pub threading_mode: FilteredReadThreadingMode,
    /// The size of the I/O buffer to use for the scan
    pub io_buffer_size_bytes: Option<u64>,
    /// Total memory budget for asynchronously materialized blob v2 batches
    pub materialization_readahead_bytes: Option<u64>,
    /// If true, skip fragments that are not covered by the scalar index result.
    pub only_indexed_fragments: bool,
    /// Row IDs whose index entries may be stale because an overlay committed after the
    /// index was built touches an indexed field. They are blocked from the index result so the
    /// index never emits them; the scanner re-evaluates just these rows against their current
    /// (overlay-merged) values on a targeted take path. Their fragments stay in the covered set,
    /// so non-stale rows keep the index. This must be a block list in the index result's
    /// identifier domain: stable row IDs on stable-ID datasets, physical addresses otherwise.
    /// `None` on the common no-overlay fast path.
    pub overlay_block: Option<RowAddrMask>,
}

impl FilteredReadOptions {
    /// Recognize fragment-scoped vector + row-id reads, including KNN residuals,
    /// using the same options available on a remote executor.
    pub(super) fn vector_row_bytes(&self) -> Option<usize> {
        if self.fragments.is_none()
            || self.full_filter.is_none()
            || self.with_deleted_rows
            || !self.projection.with_row_id
        {
            return None;
        }
        let schema = self.projection.to_bare_schema();
        let [field] = schema.fields.as_slice() else {
            return None;
        };
        let data_type = field.data_type();
        if !matches!(data_type, arrow_schema::DataType::FixedSizeList(_, _)) {
            return None;
        }
        data_type.byte_width_opt().filter(|width| *width != 0)
    }

    pub(super) fn fragment_window<'a>(
        &self,
        env_override: Option<usize>,
        bytes: u64,
        slots: usize,
        indexed_scan: bool,
        fragments: impl ExactSizeIterator<Item = (&'a Projection, Option<usize>)>,
    ) -> usize {
        self.fragment_readahead
            .or(env_override)
            .unwrap_or_else(|| {
                if indexed_scan && !self.with_deleted_rows {
                    indexed_fragment_window(bytes, slots, fragments)
                } else {
                    fragment_readahead_for_budget(bytes)
                }
            })
            .max(1)
    }

    /// Create a basic full scan of the dataset
    ///
    /// This will read all data, without any filters, and will read all
    /// columns (but not the row id or row address).  Deleted rows will
    /// not be included and the default batch size will be used.
    ///
    /// This is the default behavior and you can use the various builder
    /// methods on this type to modify the behavior.
    pub fn basic_full_read(dataset: &Arc<Dataset>) -> Self {
        Self::new(dataset.full_projection())
    }

    pub fn new(projection: Projection) -> Self {
        Self {
            scoped_io_stats: None,
            unordered_row_stream: false,
            scalar_index_cost_gated: false,
            selected_page_rows: None,
            #[cfg(test)]
            decode_probe: None,
            #[cfg(test)]
            gather_probe: None,
            scan_range_before_filter: None,
            scan_range_after_filter: None,
            with_deleted_rows: false,
            fragment_id_column: None,
            batch_size: None,
            file_reader_options: None,
            fragment_readahead: None,
            fragments: None,
            physical_row_addr_prefilter: None,
            projection,
            refine_filter: None,
            full_filter: None,
            physical_filters: Vec::new(),
            pushed_dynamic_filters: Vec::new(),
            pushed_static_prune: None,
            use_scalar_index: true,
            ignored_scalar_index_names: Arc::new(HashSet::new()),
            io_buffer_size_bytes: None,
            materialization_readahead_bytes: None,
            only_indexed_fragments: false,
            overlay_block: None,
            threading_mode: FilteredReadThreadingMode::OnePartitionMultipleThreads(
                get_num_compute_intensive_cpus(),
            ),
        }
    }

    /// Attribute row-stream file reads to the enclosing operation.
    pub(crate) fn with_row_stream_io_stats(mut self, io_stats: Arc<dyn IoStatsRecorder>) -> Self {
        self.scoped_io_stats = Some(io_stats);
        self
    }

    pub(super) fn has_any_filter(&self) -> bool {
        self.full_filter.is_some()
            || self.refine_filter.is_some()
            || !self.pushed_dynamic_filters.is_empty()
    }

    pub(super) fn with_fragment_id_schema(&self, schema: SchemaRef) -> SchemaRef {
        match &self.fragment_id_column {
            Some(column) => Arc::new(column.add_to_schema(&schema)),
            None => schema,
        }
    }

    /// Block the given stale overlay row addresses (see the `overlay_block` field) from the
    /// scalar index result so the index never emits them.
    pub fn with_overlay_block(mut self, block: RowAddrMask) -> Self {
        self.overlay_block = Some(block);
        self
    }

    /// Include deleted rows in the scan
    ///
    /// This is currently only supported if there is no scan_range specified
    ///
    /// The projection will be updated to always include the row id column.  The
    /// row id column will be null for all deleted rows.
    ///
    /// This function only materializes deleted rows that are masked by a deletion
    /// vector.  If the deleted row has been materialized via compaction, or if an
    /// entire fragment was deleted, it will not be read by this function.
    pub fn with_deleted_rows(mut self) -> Result<Self> {
        if self.scan_range_before_filter.is_some() || self.scan_range_after_filter.is_some() {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        self.with_deleted_rows = true;
        Ok(self)
    }

    /// Specify the range of rows to read before applying the filter.
    ///
    /// This can be used to pushdown a limit/offset when there is no filter.
    ///
    /// It's also possible to specify this when there is a filter, in order to only scan
    /// a subset of the data (and apply the filter on this subset).  For example, if the
    /// data as a column `count` that steps from 0 to 1000 and the filter is `count > 200`
    /// and the range is 100..300, then scan will read rows 100..300 and return rows 200..300
    pub fn with_scan_range_before_filter(mut self, scan_range: Range<u64>) -> Result<Self> {
        if self.physical_row_addr_prefilter.is_some() {
            return Err(Error::invalid_input(
                "scan_range_before_filter cannot be combined with physical row selection",
            ));
        }
        if self.with_deleted_rows {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        if scan_range.start > scan_range.end {
            return Err(Error::invalid_input_source(
                format!(
                    "scan range start ({}) is greater than its end ({})",
                    scan_range.start, scan_range.end
                )
                .into(),
            ));
        }
        self.scan_range_before_filter = Some(scan_range);
        Ok(self)
    }

    /// The range of rows to read after applying the filter.
    ///
    /// In many cases we are not able to push this down and the range will be applied after-the-fact.
    ///
    /// However, if there is a scalar index on the column, and that scalar index returns an exact
    /// match, then we can use this to skip reading the data entirely.
    ///
    /// We currently do not support setting this when there is more than one partition.
    pub fn with_scan_range_after_filter(mut self, scan_range: Range<u64>) -> Result<Self> {
        if self.with_deleted_rows {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        if scan_range.start > scan_range.end {
            return Err(Error::invalid_input_source(
                format!(
                    "scan range start ({}) is greater than its end ({})",
                    scan_range.start, scan_range.end
                )
                .into(),
            ));
        }
        self.scan_range_after_filter = Some(scan_range);
        Ok(self)
    }

    pub(crate) fn selected_fragments(&self, dataset: &Dataset) -> Arc<Vec<Fragment>> {
        let fragments = self
            .fragments
            .clone()
            .unwrap_or_else(|| dataset.fragments().clone());
        self.retain_selected_fragments(fragments)
    }

    /// [`Self::selected_fragments`], loading the fragments if the options name none.
    pub(crate) async fn load_selected_fragments(
        &self,
        dataset: &Dataset,
    ) -> crate::Result<Arc<Vec<Fragment>>> {
        let fragments = self.load_fragments(dataset).await?;
        Ok(self.retain_selected_fragments(fragments))
    }

    /// The fragments these options name, or every fragment of `dataset`.
    pub(super) async fn load_fragments(
        &self,
        dataset: &Dataset,
    ) -> crate::Result<Arc<Vec<Fragment>>> {
        match &self.fragments {
            Some(fragments) => Ok(fragments.clone()),
            None => dataset.load_all_fragments().await,
        }
    }

    fn retain_selected_fragments(&self, fragments: Arc<Vec<Fragment>>) -> Arc<Vec<Fragment>> {
        match &self.physical_row_addr_prefilter {
            Some(rows) => Arc::new(
                fragments
                    .iter()
                    .filter(|fragment| rows.get(&(fragment.id as u32)).is_some())
                    .cloned()
                    .collect(),
            ),
            None => fragments,
        }
    }

    /// Whether a read without an index can take every live row of the selected
    /// fragments, so that its plan does not need to know which rows are deleted.
    pub(super) fn reads_all_live_rows(&self) -> bool {
        self.scan_range_before_filter.is_none()
            && self.physical_row_addr_prefilter.is_none()
            && !self.with_deleted_rows
            && !self.only_indexed_fragments
    }

    /// The filter of every selected fragment when no index answers a part of it.
    pub(super) async fn filters_without_index(
        &self,
        dataset: &Dataset,
    ) -> crate::Result<HashMap<u32, Arc<Expr>>> {
        let Some(filter) = &self.full_filter else {
            return Ok(HashMap::new());
        };
        let filter = Arc::new(filter.clone());
        Ok(self
            .load_selected_fragments(dataset)
            .await?
            .iter()
            .map(|fragment| (fragment.id as u32, filter.clone()))
            .collect())
    }

    /// Specify the fragments to read.
    ///
    /// Scan results will be returned in the order of the fragments given here.
    pub fn with_fragments(mut self, fragments: Arc<Vec<Fragment>>) -> Self {
        self.fragments = Some(fragments);
        self
    }

    pub(crate) fn with_physical_row_addr_prefilter(mut self, rows: Arc<RowAddrTreeMap>) -> Self {
        self.physical_row_addr_prefilter = Some(rows);
        self
    }

    /// Specify the batch size to use for the read
    ///
    /// This will be a maximum number of rows per batch.  It is possible for batches to be smaller
    /// either due to filtering or because we have reached the end of a fragment (we do not combine
    /// batches across fragments).
    ///
    /// A CoalesceBatchesExec can (and often should) be used to merge together tiny batches
    pub fn with_batch_size(mut self, batch_size: u32) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Specify the file reader options to use when reading data files.
    pub fn with_file_reader_options(mut self, file_reader_options: FileReaderOptions) -> Self {
        self.file_reader_options = Some(file_reader_options);
        self
    }

    /// Controls how many fragments to read ahead.
    ///
    /// Defaults to `LANCE_DEFAULT_FRAGMENT_READAHEAD`, then a window sized from
    /// the scan's I/O byte budget. Indexed scans can widen that window using
    /// physical row counts and the projected primitive columns.
    pub fn with_fragment_readahead(mut self, fragment_readahead: usize) -> Self {
        self.fragment_readahead = Some(fragment_readahead);
        self
    }

    /// Specify the filter plan to use for the scan.
    ///
    /// This consists of up to two filters.  The full filter is the filter that needs to be satisfied
    /// by the read.
    ///
    /// The refine filter is a smaller filter that is applied to batches that have exact matches from the
    /// index search.  Since these batches matched the index exactly we already know some predicates about
    /// the rows in the batch and may not have to apply the full filter.
    ///
    /// If the full_filter is None then the refine_filter must be None.
    ///
    /// If the full_filter is Some and the refine_filter is None then that means the filter is completely
    /// satisfied by the index search.  If we get an exact match from the index search we can skip filtering
    /// entirely.
    pub fn with_filter(
        mut self,
        refine_filter: Option<Expr>,
        full_filter: Option<Expr>,
    ) -> Result<Self> {
        if refine_filter.is_some() && full_filter.is_none() {
            return Err(Error::invalid_input_source(
                "refine_filter is set but full_filter is not".into(),
            ));
        }
        self.physical_filters.clear();
        self.pushed_static_prune = None;
        self.refine_filter = refine_filter;
        self.full_filter = full_filter;
        Ok(self)
    }

    /// An alternative to [`Self::with_filter`] to set the filters from a FilterPlan if you already have one
    pub fn with_filter_plan(mut self, filter_plan: FilterPlan) -> Self {
        // This infallible setter does not validate the refine/full pairing, so
        // statistics must check for refine filters even without a full filter.
        self.physical_filters.clear();
        self.pushed_static_prune = None;
        self.refine_filter = filter_plan.refine_expr;
        self.full_filter = filter_plan.full_expr;
        self
    }

    /// Merge a wire-safe static filter pushed down by DataFusion into `full_filter`
    /// (and `refine_filter` when an index input is present), preserving any
    /// session-bound `physical_filters` under the merged logical expression keys.
    pub(super) fn merge_pushed_static_filter(
        &mut self,
        pushed_logical: Expr,
        pushed_physical: Arc<dyn PhysicalExpr>,
        has_index_input: bool,
    ) -> Result<()> {
        let old_full = self.full_filter.take();
        let old_refine = self.refine_filter.take();
        let old_physical_filters = std::mem::take(&mut self.physical_filters);
        let mut predicates = match self.pushed_static_prune.take() {
            Some(state)
                if state.bound_full_filter == old_full
                    && state.bound_refine_filter == old_refine =>
            {
                state.predicates
            }
            _ => Vec::new(),
        };

        let find_old_phys = |expr: &Expr| -> Option<Arc<dyn PhysicalExpr>> {
            old_physical_filters
                .iter()
                .find(|(planned, _)| planned == expr)
                .map(|(_, phys)| phys.clone())
        };

        let new_full = match &old_full {
            Some(old) => old.clone().and(pushed_logical.clone()),
            None => pushed_logical.clone(),
        };
        let new_refine = if has_index_input {
            Some(match &old_refine {
                Some(old) => old.clone().and(pushed_logical.clone()),
                None => pushed_logical.clone(),
            })
        } else {
            None
        };

        let mut new_physical_filters = Vec::new();
        if let Some(old_full_expr) = &old_full
            && let Some(old_full_phys) = find_old_phys(old_full_expr)
        {
            let read_proj = self.projection.clone().union_columns(
                filter_read_columns(&new_full, &self.projection),
                OnMissing::Error,
            )?;
            let read_schema = public_blob_v2_binary_projection_schema(&read_proj);
            let combined = Arc::new(BinaryExpr::new(
                remap_physical_expr_columns(old_full_phys, &read_schema)?,
                Operator::And,
                remap_physical_expr_columns(pushed_physical.clone(), &read_schema)?,
            )) as Arc<dyn PhysicalExpr>;
            new_physical_filters.push((new_full.clone(), combined));
        }

        if let Some(new_refine_expr) = &new_refine
            && let Some(old_refine_expr) = &old_refine
            && let Some(old_refine_phys) = find_old_phys(old_refine_expr)
            && !new_physical_filters
                .iter()
                .any(|(planned, _)| planned == new_refine_expr)
        {
            let read_proj = self.projection.clone().union_columns(
                filter_read_columns(new_refine_expr, &self.projection),
                OnMissing::Error,
            )?;
            let read_schema = public_blob_v2_binary_projection_schema(&read_proj);
            let combined = Arc::new(BinaryExpr::new(
                remap_physical_expr_columns(old_refine_phys, &read_schema)?,
                Operator::And,
                remap_physical_expr_columns(pushed_physical, &read_schema)?,
            )) as Arc<dyn PhysicalExpr>;
            new_physical_filters.push((new_refine_expr.clone(), combined));
        }

        self.full_filter = Some(new_full);
        self.refine_filter = new_refine;
        self.physical_filters = new_physical_filters;
        predicates.push(pushed_logical);
        self.pushed_static_prune = Some(PushedStaticPruneState {
            bound_full_filter: self.full_filter.clone(),
            bound_refine_filter: self.refine_filter.clone(),
            predicates,
        });
        Ok(())
    }

    /// Return the conjunction of pushed static predicates only when they remain
    /// bound to the current `(full_filter, refine_filter)` pair.
    pub(super) fn active_pushed_static_filter_expr(&self) -> Option<Expr> {
        let state = self.pushed_static_prune.as_ref()?;
        if state.bound_full_filter == self.full_filter
            && state.bound_refine_filter == self.refine_filter
        {
            state.predicates.iter().cloned().reduce(Expr::and)
        } else {
            None
        }
    }

    /// Plan configured filters with the supplied DataFusion session.
    pub(crate) fn with_physical_filters(mut self, session: &dyn Session) -> Result<Self> {
        for filter in [&self.full_filter, &self.refine_filter]
            .into_iter()
            .flatten()
        {
            if self
                .physical_filters
                .iter()
                .any(|(planned_filter, _)| planned_filter == filter)
            {
                continue;
            }

            let filter_columns = filter_read_columns(filter, &self.projection);
            let projection = self
                .projection
                .clone()
                .union_columns(filter_columns, OnMissing::Error)?;
            let schema = public_blob_v2_binary_projection_schema(&projection);
            let physical_filter =
                Planner::new(schema).create_physical_expr_with_session(filter, session)?;
            self.physical_filters
                .push((filter.clone(), physical_filter));
        }
        Ok(self)
    }

    pub(super) fn physical_filter(&self, filter: &Expr) -> Option<Arc<dyn PhysicalExpr>> {
        self.physical_filters
            .iter()
            .find(|(planned_filter, _)| planned_filter == filter)
            .map(|(_, physical_filter)| physical_filter.clone())
    }

    /// Plan `filter` for a read: returns the projection to read (the scan's
    /// projection plus the columns the filter needs) and the physical filter,
    /// reusing the one planned by [`Self::with_physical_filters`] if any.
    pub(super) fn plan_filter(&self, filter: &Expr) -> Result<(Projection, Arc<dyn PhysicalExpr>)> {
        let read_projection = self.projection.clone().union_columns(
            filter_read_columns(filter, &self.projection),
            OnMissing::Error,
        )?;
        let physical_filter = match self.physical_filter(filter) {
            Some(physical_filter) => physical_filter,
            None => Planner::new(public_blob_v2_binary_projection_schema(&read_projection))
                .create_physical_expr(filter)?,
        };
        Ok((read_projection, physical_filter))
    }

    /// Specify the projection to use for the scan
    ///
    /// If the row id or row address are requested then they will be placed at the end
    /// of the output schema.  If both are requested then the row id will come before
    /// the row address.
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.physical_filters.clear();
        self.pushed_dynamic_filters.clear();
        self.projection = projection;
        self
    }

    /// [`Self::with_projection`], keeping the filters planned by
    /// [`Self::with_physical_filters`] (and their session bindings) and any
    /// pushed dynamic filters rebound to the new projection.
    pub(crate) fn with_projection_keeping_filters(
        mut self,
        projection: Projection,
    ) -> Result<Self> {
        self.projection = projection;
        for (filter, physical_filter) in &mut self.physical_filters {
            let projection = self.projection.clone().union_columns(
                filter_read_columns(filter, &self.projection),
                OnMissing::Error,
            )?;
            let schema = public_blob_v2_binary_projection_schema(&projection);
            *physical_filter = remap_physical_expr_columns(physical_filter.clone(), &schema)?;
        }
        if !self.pushed_dynamic_filters.is_empty() {
            let output_schema = self
                .with_fragment_id_schema(public_blob_v2_binary_projection_schema(&self.projection));
            for dynamic_filter in &mut self.pushed_dynamic_filters {
                *dynamic_filter =
                    remap_physical_expr_columns(dynamic_filter.clone(), &output_schema)?;
            }
        }
        Ok(self)
    }

    /// Specify the size of the I/O buffer (in bytes) to use for the scan
    ///
    /// See [`crate::dataset::scanner::Scanner::io_buffer_size`] for more details.
    pub fn with_io_buffer_size(mut self, io_buffer_size: u64) -> Self {
        self.io_buffer_size_bytes = Some(io_buffer_size);
        self
    }

    /// Specify the memory budget for asynchronous blob v2 materialization.
    pub fn with_materialization_readahead_bytes(mut self, size: u64) -> Self {
        self.materialization_readahead_bytes = Some(size);
        self
    }

    /// Only read fragments covered by a scalar index result.
    pub fn with_only_indexed_fragments(mut self) -> Self {
        self.only_indexed_fragments = true;
        self
    }

    /// Specify the threading mode to use for the scan.
    ///
    /// This controls how decode work is parallelized.  For the default single-partition
    /// scan, the parameter of [`FilteredReadThreadingMode::OnePartitionMultipleThreads`]
    /// bounds how many batch-decode tasks are buffered in flight (via `try_buffered`).
    ///
    /// The parallelism must be greater than 0.  A value of 0 is rejected by
    /// [`super::FilteredReadExec::try_new`].
    pub fn with_threading_mode(mut self, threading_mode: FilteredReadThreadingMode) -> Self {
        self.threading_mode = threading_mode;
        self
    }
}

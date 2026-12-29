// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Schema validation, projection planning, and scan-plan assembly.
//!
//! This module validates cross-option invariants, selects the query source, and
//! adds the final projection, ordering, and limit stages. Filter pushdown,
//! scalar-index coverage, row identity, deletion masks, and overlay visibility
//! must remain consistent with the source selected by the specialized modules.
//! Tests live below and in `dataset/tests/dataset_scanner_plans.rs` and
//! `dataset/tests/dataset_scanner_read.rs`.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow_array::{Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef, SortOptions};
use arrow_select::concat::concat_batches;
use datafusion::catalog::Session;
use datafusion::common::{ScalarValue, exec_datafusion_err};
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{
    Expr, Operator, lit,
    utils::{conjunction, split_conjunction_owned},
};
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_optimizer::output_requirements::OutputRequirementExec;
use datafusion::physical_plan::aggregates::AggregateMode;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::projection::ProjectionExec as DFProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions, SendableRecordBatchStream,
    expressions,
};
use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion_physical_expr::{Distribution, LexOrdering, PhysicalExpr};
use futures::future::BoxFuture;
use futures::stream::StreamExt;
use futures::{FutureExt, TryFutureExt, TryStreamExt};
use lance_arrow::DataTypeExt;
use lance_core::datatypes::{BlobHandling, Field, OnMissing, Projection};
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID, ROW_OFFSET};
use lance_datafusion::exec::{
    LanceExecutionOptions, StrictBatchSizeExec, analyze_plan, execute_plan, into_single_partition,
};
use lance_datafusion::projection::inlinable_derived_columns;
use lance_file::version::ConcreteFileVersion;
use lance_index::scalar::expression::create_filter_plan;
use lance_index::scalar::inverted::{
    DOC_INDEX_COL, DOC_INDEX_FIELD, DocumentGranularity, SCORE_COL,
};
use lance_index::vector::DIST_COL;
use lance_io::stream::RecordBatchStream;
use lance_select::MaskDomain;
use tracing::instrument;

use crate::dataset::blob::BlobV2BatchRewritePlan;
use crate::dataset::fragment_slice::has_repeated_fragment_ids;
use crate::datatypes::Schema;
use crate::index::fts_covering::FtsCoveringExec;
use crate::io::exec::filtered_read::{FilteredReadExec, filter_read_columns};
use crate::io::exec::knn::{ANNIvfSubIndexExec, AnnTopK, QUERY_INDEX_COL, query_index_field};
use crate::io::exec::{
    AddRowOffsetExec, FilterPlan as ExprFilterPlan, LanceScanExec, Planner, optimizer_config,
    physical_optimizer, project,
};
use crate::{Dataset, Error, Result};

use super::aggregate::AggregateExpr;
use super::pagination_exec::field_contains_blob;
use super::sort_view::{bound_sort_input, sort_with_byte_views};
use super::source::TakeOperation;
use super::{
    ColumnOrdering, DatasetRecordBatchStream, FilterPlan, MaterializationStyle,
    OrderedIndexDecline, OrderedIndexMode, QueryFilter, ScalarIndexPolicy, ScanRangePlan, Scanner,
    SearchIndexPolicy, validate_batch_size,
};

type PlanWithDecline = (Arc<dyn ExecutionPlan>, Option<OrderedIndexDecline>);

pub(super) enum PlanTarget {
    External,
    Native,
    AggregateSplit,
}

/// The workload range evaluated for the ordered selector.
const ORDERED_ANN_BLOCK_K: std::ops::RangeInclusive<usize> = 100_001..=1_000_000;

static DISTANCE_AUTOPROJECTION_WARNED: AtomicBool = AtomicBool::new(false);
static SCORE_AUTOPROJECTION_WARNED: AtomicBool = AtomicBool::new(false);

fn replace_ann_sort(
    plan: &Arc<dyn ExecutionPlan>,
    select: impl FnOnce(&SortExec) -> Option<AnnTopK>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // The cosine score projection sits above the ANN sort. Keep it when the
    // native selector replaces the sort underneath it.
    let projection = plan.downcast_ref::<DFProjectionExec>();
    let input = projection.map_or(plan, DFProjectionExec::input);
    let Some(selection) = input.downcast_ref::<SortExec>().and_then(select) else {
        return Ok(None);
    };
    let selection = Arc::new(selection) as Arc<dyn ExecutionPlan>;
    if projection.is_some() {
        Ok(Some(plan.clone().replace_children(
            vec![selection],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?))
    } else {
        Ok(Some(selection))
    }
}

fn claim_autoprojection_warning(warned: &AtomicBool) -> bool {
    // Leave the warning available if the logger filters out this target.
    !warned.load(Ordering::Relaxed)
        && log::log_enabled!(log::Level::Warn)
        && warned
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// Drop the children of `field` that a partial projection left out of the scan.
fn retain_scanned_children(field: &mut Field, scanned: &ArrowField) {
    if field.is_blob_v2() {
        return;
    }
    match scanned.data_type() {
        DataType::Struct(scanned) => field.children.retain_mut(|child| {
            let scanned = scanned.iter().find(|field| field.name() == &child.name);
            if let Some(scanned) = scanned {
                retain_scanned_children(child, scanned);
            }
            scanned.is_some()
        }),
        DataType::List(item) | DataType::LargeList(item) => {
            for child in &mut field.children {
                retain_scanned_children(child, item);
            }
        }
        _ => {}
    }
}

impl Scanner {
    /// The Arrow schema of the output, including projections and vector / _distance
    pub async fn schema(&self) -> Result<SchemaRef> {
        let plan = self.create_plan().await?;
        Ok(plan.schema())
    }

    /// Fetches the currently set expr filter
    ///
    /// Note that this forces the filter to be evaluated and the result will depend on
    /// the current state of the scanner (e.g. if with_row_id has been called then _rowid
    /// will be available for filtering but not otherwise) and so you may want to call this
    /// after setting all other options.
    pub fn get_expr_filter(&self) -> Result<Option<Expr>> {
        if let Some(filter) = &self.filter.expr_filter {
            let filter_schema = self.filterable_schema()?;
            let derived_columns = inlinable_derived_columns(&self.projection_plan, &filter_schema)?;
            Ok(Some(filter.to_datafusion_with_arrow(
                self.dataset.schema(),
                || Ok(filter_schema),
                &derived_columns,
            )?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn get_raw_expr_filter(&self) -> Result<Option<Expr>> {
        if let Some(filter) = &self.filter.expr_filter {
            let filter_schema = self.filterable_schema()?;
            let derived_columns = lance_datafusion::projection::raw_derived_columns(
                &self.projection_plan,
                &filter_schema,
            );
            Ok(Some(filter.to_datafusion_with_arrow_unoptimized(
                self.dataset.schema(),
                || Ok(filter_schema),
                &derived_columns,
            )?))
        } else {
            Ok(None)
        }
    }

    fn extra_columns(
        &self,
        fts_document_granularity: Option<DocumentGranularity>,
    ) -> Vec<ArrowField> {
        let mut extra_columns = vec![ArrowField::new(ROW_OFFSET, DataType::UInt64, true)];

        if self.nearest.is_some() || self.minhash_query.is_some() {
            extra_columns.push(ArrowField::new(DIST_COL, DataType::Float32, true));
        }
        if self.is_batch_nearest {
            extra_columns.push(query_index_field());
        }

        if self.full_text_query.is_some() {
            extra_columns.push(ArrowField::new(SCORE_COL, DataType::Float32, true));
            if fts_document_granularity
                .map(DocumentGranularity::is_list_element)
                // `get_expr_filter` is synchronous, so an omitted granularity
                // cannot be resolved from index metadata here. Include the
                // column conservatively; `create_plan` uses the resolved value.
                .unwrap_or(true)
            {
                extra_columns.push(DOC_INDEX_FIELD.clone());
            }
        }

        extra_columns
    }

    /// The full schema available to filters
    ///
    /// This is the schema of the dataset, any metadata columns like _rowid or _rowaddr
    /// and any extra columns like _distance or _score
    pub(in crate::dataset) fn filterable_schema(&self) -> Result<SchemaRef> {
        let fts_document_granularity = self
            .full_text_query
            .as_ref()
            .and_then(|query| self.fts_document_granularity(&query.query).ok());
        self.filterable_schema_with_fts_granularity(fts_document_granularity)
    }

    fn filterable_schema_with_fts_granularity(
        &self,
        fts_document_granularity: Option<DocumentGranularity>,
    ) -> Result<SchemaRef> {
        self.dataset
            .filterable_schema(&self.extra_columns(fts_document_granularity))
    }

    /// This takes the current output, and the user's requested projection, and calculates the
    /// final projection expression.
    ///
    /// This final expression may reorder columns, drop columns, or calculate new columns
    pub(crate) fn calculate_final_projection(
        &self,
        current_schema: &ArrowSchema,
    ) -> Result<Vec<(Arc<dyn PhysicalExpr>, String)>> {
        // Select the columns from the output schema based on the user's projection (or the list
        // of all available columns if the user did not specify a projection)
        let mut output_expr = self.projection_plan.to_physical_exprs(current_schema)?;

        if self.full_text_query.is_some()
            && current_schema.field_with_name(DOC_INDEX_COL).is_ok()
            && output_expr.iter().all(|(_, name)| name != DOC_INDEX_COL)
        {
            output_expr.push((
                expressions::col(DOC_INDEX_COL, current_schema)?,
                DOC_INDEX_COL.to_string(),
            ));
        }

        // Make sure _distance and _score are _always_ in the output unless user has opted out of the legacy
        // projection behavior
        if self.autoproject_scoring_columns {
            if (self.nearest.is_some() || self.minhash_query.is_some())
                && output_expr.iter().all(|(_, name)| name != DIST_COL)
            {
                if self.explicit_projection
                    && claim_autoprojection_warning(&DISTANCE_AUTOPROJECTION_WARNED)
                {
                    log::warn!(
                        "Deprecation warning, this behavior will change in the future. This search specified output columns but did not include `_distance`.  Currently the `_distance` column will be included.  In the future it will not.  Call `disable_scoring_autoprojection` to adopt the future behavior and avoid this warning"
                    );
                }
                let vector_expr = expressions::col(DIST_COL, current_schema)?;
                output_expr.push((vector_expr, DIST_COL.to_string()));
            }
            if self.full_text_query.is_some()
                && output_expr.iter().all(|(_, name)| name != SCORE_COL)
            {
                if self.explicit_projection
                    && claim_autoprojection_warning(&SCORE_AUTOPROJECTION_WARNED)
                {
                    log::warn!(
                        "Deprecation warning, this behavior will change in the future. This search specified output columns but did not include `_score`.  Currently the `_score` column will be included.  In the future it will not.  Call `disable_scoring_autoprojection` to adopt the future behavior and avoid this warning"
                    );
                }
                let score_expr = expressions::col(SCORE_COL, current_schema)?;
                output_expr.push((score_expr, SCORE_COL.to_string()));
            }
        }

        // Batch nearest queries expose the synthetic `query_index` discriminator as
        // the first output column for compatibility with LanceDB batch vector search.
        if self.is_batch_nearest {
            let query_index_expr = if let Some(pos) = output_expr
                .iter()
                .position(|(_, name)| name == QUERY_INDEX_COL)
            {
                output_expr.remove(pos)
            } else {
                (
                    expressions::col(QUERY_INDEX_COL, current_schema)?,
                    QUERY_INDEX_COL.to_string(),
                )
            };
            output_expr.insert(0, query_index_expr);
        }

        if self.legacy_with_row_id {
            let row_id_pos = output_expr
                .iter()
                .position(|(_, name)| name == ROW_ID)
                .ok_or_else(|| {
                    Error::internal(
                        "user specified with_row_id but the _rowid column was not in the output"
                            .to_string(),
                    )
                })?;
            if row_id_pos != output_expr.len() - 1 {
                // Row id is not last column.  Need to rotate it to the last spot.
                let row_id_expr = output_expr.remove(row_id_pos);
                output_expr.push(row_id_expr);
            }
        }

        if self.legacy_with_row_addr {
            let row_addr_pos = output_expr.iter().position(|(_, name)| name == ROW_ADDR).ok_or_else(|| {
                Error::internal("user specified with_row_address but the _rowaddr column was not in the output".to_string())
            })?;
            if row_addr_pos != output_expr.len() - 1 {
                // Row addr is not last column.  Need to rotate it to the last spot.
                let row_addr_expr = output_expr.remove(row_addr_pos);
                output_expr.push(row_addr_expr);
            }
        }

        if let Some(name) = &self.fragment_id_column {
            let fragment_id = if current_schema.field_with_name(name).is_ok() {
                expressions::col(name, current_schema)?
            } else {
                Arc::new(BinaryExpr::new(
                    expressions::col(ROW_ADDR, current_schema)?,
                    Operator::Divide,
                    Arc::new(Literal::new(ScalarValue::UInt64(Some(
                        RowAddress::FRAGMENT_SIZE,
                    )))),
                ))
            };
            output_expr.push((fragment_id, name.clone()));
        }

        Ok(output_expr)
    }

    /// The `order_by` keys as columns of the final projection's output, or `None`
    /// when a key does not pass through the projection unchanged.
    fn ordering_in_output(
        ordering: &[ColumnOrdering],
        projection: &[(Arc<dyn PhysicalExpr>, String)],
    ) -> Option<LexOrdering> {
        let sort_exprs = ordering
            .iter()
            .map(|col| {
                let index = projection.iter().position(|(expr, _)| {
                    expr.downcast_ref::<Column>()
                        .is_some_and(|column| column.name() == col.column_name)
                })?;
                Some(PhysicalSortExpr {
                    expr: Arc::new(Column::new(&projection[index].1, index)),
                    options: SortOptions {
                        descending: !col.ascending,
                        nulls_first: col.nulls_first,
                    },
                })
            })
            .collect::<Option<Vec<_>>>()?;
        LexOrdering::new(sort_exprs)
    }

    /// Create a stream from the Scanner.
    pub fn try_into_stream(&self) -> BoxFuture<'_, Result<DatasetRecordBatchStream>> {
        self.try_into_stream_with_output_limit(None)
    }

    /// Stream at most `output_limit` rows of the configured scan result.
    ///
    /// The cap applies after search, aggregation and the scan's own offset and limit.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let first_ten = dataset.scan().try_into_stream_with_output_limit(Some(10)).await?;
    /// # Ok(())
    /// # }
    /// ```
    #[instrument(name = "try_into_stream", skip_all)]
    pub fn try_into_stream_with_output_limit(
        &self,
        output_limit: Option<usize>,
    ) -> BoxFuture<'_, Result<DatasetRecordBatchStream>> {
        // Future intentionally boxed here to avoid large futures on the stack
        async move {
            self.reject_pagination()?;
            let plan = self.create_native_plan().await?;
            // The scanner's optimized plan already owns its offsets and search limits.
            // Cap the merged output so a limit pushed into a source cannot replace them.
            let plan: Arc<dyn ExecutionPlan> = match output_limit {
                None => plan,
                Some(0) => Arc::new(EmptyExec::new(plan.schema())),
                Some(cap) => Arc::new(GlobalLimitExec::new(
                    into_single_partition(plan),
                    0,
                    Some(cap),
                )),
            };
            Ok(DatasetRecordBatchStream::new(execute_plan(
                plan,
                self.execution_options(),
            )?))
        }
        .boxed()
    }

    /// Stream the scan with its blobs as values another dataset can be written from: the
    /// payload bytes of every blob this dataset stores, at any depth.
    ///
    /// The rows and their order are those of the scan itself: the payloads are read for
    /// the rows that it returns. Blobs that [`Self::blob_handling`] already reads as
    /// bytes stay as they are. Only whole columns are converted. The result of an
    /// expression, such as the Blob v2 field `meta.image` of a struct, and of an aggregate
    /// keeps its descriptors, which another dataset refuses.
    ///
    /// The stream fails at an External blob. Storage options such as the endpoint or the
    /// account also decide which object a URI finds, so the other dataset could link to
    /// another object. [`Dataset::scan_blobs_as_logical`] returns such links.
    ///
    /// The scan starts when the stream is first polled. The payloads that are read for a
    /// batch are at most 64 MiB, unless one row holds more.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut scan = dataset.scan();
    /// scan.project(&["id", "image"])?.filter("id < 100")?;
    /// let images = scan.try_into_logical_blob_stream().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_into_logical_blob_stream(&self) -> BoxFuture<'_, Result<DatasetRecordBatchStream>> {
        self.logical_blob_stream(true)
    }

    /// [`Self::try_into_logical_blob_stream`]. Without `refuse_links`, the caller answers
    /// for the store that each External blob's URI finds.
    pub(crate) fn logical_blob_stream(
        &self,
        refuse_links: bool,
    ) -> BoxFuture<'_, Result<DatasetRecordBatchStream>> {
        const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;

        async move {
            self.reject_pagination()?;
            let mut scan = self.clone();
            let mut schema = self.dataset.schema().clone();

            // The blob columns, under the names that the scan gives them.
            let mut output = self.projection_plan.requested_output_expr.as_slice();
            if self.aggregate.is_some() {
                output = &[];
            }
            schema.fields = output
                .iter()
                .filter_map(|column| {
                    let Expr::Column(source) = &column.expr else {
                        return None;
                    };
                    let mut field = schema
                        .fields
                        .iter()
                        .find(|field| field.name == source.name && field_contains_blob(field))?
                        .clone();
                    field.name.clone_from(&column.name);
                    Some(field)
                })
                .collect();
            let row_addr = output.iter().find(|column| column.name == ROW_ADDR);
            if !schema.fields.is_empty() {
                if let Some(column) = row_addr {
                    if !matches!(&column.expr, Expr::Column(source) if source.name == ROW_ADDR) {
                        return Err(Error::invalid_input(format!(
                            "cannot read blob values when another column is named '{ROW_ADDR}'"
                        )));
                    }
                } else {
                    scan.with_row_address();
                }
            }

            let plan = scan.create_native_plan().await?;
            let scanned = plan.schema();
            let options = scan.execution_options();
            let batches = futures::stream::once(async move {
                execute_plan(plan, options).map_err(|err| DataFusionError::External(Box::new(err)))
            })
            .try_flatten();
            let batches = DatasetRecordBatchStream::new(Box::pin(RecordBatchStreamAdapter::new(
                scanned, batches,
            )));
            if schema.fields.is_empty() {
                return Ok(batches);
            }

            let scanned = batches.schema();
            for field in &mut schema.fields {
                retain_scanned_children(field, scanned.field_with_name(&field.name)?);
            }
            let plan = Arc::new(BlobV2BatchRewritePlan::try_new_for_copy(
                &schema,
                scanned.as_ref(),
                row_addr.is_some(),
                refuse_links,
            )?);
            let output_schema = plan.output_schema().clone();
            let split = plan.clone();
            let dataset = self.dataset.clone();
            let batches = batches
                .and_then(move |batch| {
                    std::future::ready(split.split_by_payload(batch, MAX_PAYLOAD_BYTES))
                })
                .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, Error>)))
                .try_flatten()
                .and_then(move |batch| {
                    let (plan, dataset) = (plan.clone(), dataset.clone());
                    async move { plan.transform_batch(&dataset, batch).await }
                })
                .map_err(|err| DataFusionError::External(Box::new(err)));
            Ok(DatasetRecordBatchStream::new(Box::pin(
                RecordBatchStreamAdapter::new(output_schema, batches),
            )))
        }
        .boxed()
    }

    fn reject_pagination(&self) -> Result<()> {
        if self.pagination.is_some() {
            return Err(Error::invalid_input(
                "paginated scans require try_into_stream_with_metadata to receive next_page_token",
            ));
        }
        Ok(())
    }

    pub(crate) async fn try_into_dfstream(
        &self,
        mut options: LanceExecutionOptions,
    ) -> Result<SendableRecordBatchStream> {
        let plan = self.create_native_plan().await?;

        // Use the scan stats callback if the user didn't set an execution stats callback
        if options.execution_stats_callback.is_none() {
            options.execution_stats_callback = self.scan_stats_callback.clone();
        }

        execute_plan(plan, options)
    }

    pub(crate) fn execution_options(&self) -> LanceExecutionOptions {
        LanceExecutionOptions {
            batch_size: self.batch_size,
            execution_stats_callback: self.scan_stats_callback.clone(),
            ..Default::default()
        }
    }

    pub async fn try_into_batch(&self) -> Result<RecordBatch> {
        let stream = self.try_into_stream().await?;
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await?;
        Ok(concat_batches(&schema, &batches)?)
    }

    /// Scan and return the number of matching rows
    ///
    /// Note: calling [`Dataset::count_rows`](crate::dataset::Dataset::count_rows) can be more efficient than calling this method
    /// especially if there is no filter.
    #[instrument(skip_all)]
    pub fn count_rows(&self) -> BoxFuture<'_, Result<u64>> {
        // Future intentionally boxed here to avoid large futures on the stack
        async move {
            let mut scanner = self.clone();
            scanner.aggregate(AggregateExpr::builder().count_star().build())?;

            let plan = scanner.create_plan().await?;
            let mut stream = execute_plan(plan, LanceExecutionOptions::default())?;

            // A count plan will always return a single batch with a single row.
            if let Some(first_batch) = stream.next().await {
                let batch = first_batch?;
                let array = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or(Error::invalid_input(
                        "Count plan did not return an Int64Array".to_string(),
                    ))?;
                Ok(array.value(0) as u64)
            } else {
                Ok(0)
            }
        }
        .boxed()
    }

    // A "narrow" field is a field that is so small that we are better off reading the
    // entire column and filtering in memory rather than "take"ing the column.
    //
    // The exact threshold depends on a two factors:
    // 1. The number of rows returned by the filter
    // 2. The number of rows in the dataset
    // 3. The IOPS/bandwidth ratio of the storage system
    // 4. The size of each value in the column
    //
    // We don't (today) have a good way of knowing #1 or #4.  #2 is easy to know.  We can
    // combine 1 & 2 into "percentage of rows returned" but since we don't know #1 it
    // doesn't really help.  #3 is complex but as a rule of thumb we can use:
    //
    //   Local storage: 1 IOP for ever ten thousand bytes
    //   Cloud storage: 1 IOP for every million bytes
    //
    // Our current heuristic today is to assume a filter will return 0.1% of the rows in the dataset.
    //
    // This means, for cloud storage, a field is "narrow" if there are 1KB of data per row and
    // for local disk a field is "narrow" if there are 10 bytes of data per row.
    fn is_early_field(&self, field: &Field) -> bool {
        match self.materialization_style {
            MaterializationStyle::AllEarly => true,
            MaterializationStyle::AllLate => false,
            MaterializationStyle::AllEarlyExcept(ref cols) => !cols.contains(&(field.id as u32)),
            MaterializationStyle::Heuristic => {
                if field.is_blob() && self.blob_handling.returns_description(field) {
                    // A blob returned as a description (offset + size) is tiny, so it is
                    // cheaper to read eagerly. When blob_handling materializes the full
                    // binary value instead (e.g. `all_binary`), fall through to the
                    // width-based heuristic so a selective filter can late-materialize it
                    // rather than reading the whole column.
                    return true;
                }

                let byte_width = field.data_type().byte_width_opt();
                let is_cloud = self.dataset.table_state.storage.as_ref().is_cloud();
                if is_cloud {
                    byte_width.is_some_and(|bw| bw < 1000)
                } else {
                    byte_width.is_some_and(|bw| bw < 10)
                }
            }
        }
    }

    // If we are going to filter on `filter_plan`, then which columns are so small it is
    // cheaper to read the entire column and filter in memory.
    //
    // Note: only add columns that we actually need to read
    pub(super) fn calc_eager_projection(
        &self,
        filter_plan: &ExprFilterPlan,
        desired_projection: &Projection,
    ) -> Result<Projection> {
        // A recheck may already read a requested column. Keep it in the output
        // so a later Take does not fetch it a second time. Unrequested columns
        // covered by an index are read only on fragments that need a recheck.
        let filter_projection = |expr: Option<&datafusion_expr::Expr>| {
            let columns = expr
                .map(|expr| filter_read_columns(expr, desired_projection))
                .unwrap_or_default();
            self.dataset
                .empty_projection()
                .union_columns(columns, OnMissing::Error)
        };
        let requested_filter =
            filter_projection(filter_plan.full_expr.as_ref())?.intersect(desired_projection);
        let refine = filter_projection(filter_plan.refine_expr.as_ref())?;

        let mut late_ids = HashSet::new();
        // The heuristic keeps deleted rows' payloads early because their null identities
        // cannot drive a take. Explicit materialization styles still reach take validation.
        let use_eager_deleted_rows = self.include_deleted_rows
            && matches!(self.materialization_style, MaterializationStyle::Heuristic);
        if !use_eager_deleted_rows {
            for field in self.dataset.schema().fields.iter() {
                self.collect_late_field_ids(field, false, &mut late_ids);
            }
        }

        let filter_projection = requested_filter.union_projection(&refine);
        let projection = desired_projection
            .clone()
            .subtract_predicate(|f| late_ids.contains(&f.id))
            .union_projection(&filter_projection);
        Ok(self.with_filter_blob_descriptors(projection, &filter_projection))
    }

    pub(super) fn with_filter_blob_descriptors(
        &self,
        projection: Projection,
        filter_projection: &Projection,
    ) -> Projection {
        let descriptor_ids = filter_projection
            .to_bare_schema()
            .fields_pre_order()
            .filter(|field| field.is_blob_v2())
            .map(|field| field.id)
            .collect();
        // Filters use descriptors. Keep the requested representation of other fields.
        let handling =
            self.blob_handling_with_descriptors(&projection.blob_handling, &descriptor_ids);
        projection.with_blob_handling(handling)
    }

    fn blob_handling_with_descriptors(
        &self,
        handling: &BlobHandling,
        descriptor_ids: &HashSet<i32>,
    ) -> BlobHandling {
        if descriptor_ids.is_empty() {
            return handling.clone();
        }
        let binary_ids = self
            .dataset
            .schema()
            .fields_pre_order()
            .filter(|field| {
                !handling.returns_description(field) && !descriptor_ids.contains(&field.id)
            })
            .map(|field| field.id as u32)
            .collect();
        BlobHandling::SomeBinary(binary_ids)
    }

    pub(super) fn ordering_descriptor_schema(&self) -> Schema {
        // Descriptor children such as `size` may be absent from the stored schema.
        self.dataset
            .full_projection()
            .with_blob_handling(BlobHandling::AllDescriptions)
            .into_schema()
    }

    pub(super) fn sort_key_blob_id(schema: &Schema, column: &str) -> Option<i32> {
        schema
            .resolve(column)?
            .into_iter()
            .rev()
            .skip(1)
            .find(|field| field.is_blob_v2())
            .map(|field| field.id)
    }

    pub(super) fn ordering_projections(
        &self,
        ordering: &[ColumnOrdering],
    ) -> Result<(Projection, Projection)> {
        let descriptor_schema = self.ordering_descriptor_schema();
        let mut descriptor_ids = HashSet::new();
        let mut content = self
            .dataset
            .empty_projection()
            .with_blob_handling(self.blob_handling.clone());
        for column in ordering {
            if let Some(blob_id) = Self::sort_key_blob_id(&descriptor_schema, &column.column_name) {
                descriptor_ids.insert(blob_id);
            } else {
                content = content.union_column(&column.column_name, OnMissing::Error)?;
            }
        }
        let handling = self.blob_handling_with_descriptors(&self.blob_handling, &descriptor_ids);
        let projection = self
            .dataset
            .empty_projection()
            .with_blob_handling(handling)
            .union_columns(
                ordering.iter().map(|col| &col.column_name),
                OnMissing::Error,
            )?;
        Ok((projection, content))
    }

    fn sort_plan(
        &self,
        input: Arc<dyn ExecutionPlan>,
        ordering: &[ColumnOrdering],
        prefix_fetch: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (ordering_projection, content_projection) = self.ordering_projections(ordering)?;
        let ordering_schema = ordering_projection.to_bare_schema();
        let needs_both_representations = self.dataset.schema().fields_pre_order().any(|field| {
            field.is_blob_v2()
                && content_projection.contains_field_id(field.id)
                && !content_projection.blob_handling.returns_description(field)
                && ordering_projection.blob_handling.returns_description(field)
        });
        let mut plan = self.take(input, ordering_projection)?;
        let mut metadata_aliases = vec![None; ordering.len()];
        if needs_both_representations {
            // Keep the descriptor keys as separate columns before fetching the same blob as bytes.
            let input_schema = plan.schema();
            let mut projection_exprs = input_schema
                .fields()
                .iter()
                .map(|field| {
                    Ok((
                        expressions::col(field.name(), input_schema.as_ref())?,
                        field.name().clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            for (index, (column, metadata_alias)) in
                ordering.iter().zip(&mut metadata_aliases).enumerate()
            {
                if Self::sort_key_blob_id(&ordering_schema, &column.column_name).is_none() {
                    continue;
                }
                let mut alias = format!("__lance_blob_sort_{index}");
                while projection_exprs.iter().any(|(_, name)| name == &alias) {
                    alias.push('_');
                }
                projection_exprs.push((
                    Self::create_column_expr(
                        &column.column_name,
                        &ordering_schema,
                        input_schema.as_ref(),
                    )?,
                    alias.clone(),
                ));
                *metadata_alias = Some(alias);
            }
            plan = Arc::new(DFProjectionExec::try_new(projection_exprs, plan)?);
            plan = self.take(plan, content_projection)?;
        }

        let input_schema = plan.schema();
        let col_exprs = ordering
            .iter()
            .zip(metadata_aliases)
            .map(|(column, metadata_alias)| {
                Ok(PhysicalSortExpr {
                    expr: match metadata_alias {
                        Some(alias) => expressions::col(&alias, input_schema.as_ref())?,
                        None => Self::create_column_expr(
                            &column.column_name,
                            &ordering_schema,
                            input_schema.as_ref(),
                        )?,
                    },
                    options: SortOptions {
                        descending: !column.ascending,
                        nulls_first: column.nulls_first,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let sort_exprs = LexOrdering::new(col_exprs)
            .ok_or(exec_datafusion_err!("Unexpected empty sort expressions"))?;
        if let Some(fetch) = prefix_fetch {
            if !plan
                .properties()
                .equivalence_properties()
                .ordering_satisfy(sort_exprs.iter().take(1).cloned())?
            {
                return Err(Error::invalid_input_source(
                    OrderedIndexDecline::UnsupportedScan {
                        column: ordering[0].column_name.clone(),
                        reason: "the sort input could not preserve the index order".into(),
                    }
                    .into(),
                ));
            }
            // Keep the index's original sort key so Top-K can recognize its
            // ordering and stop after processing the boundary ties.
            return Ok(Arc::new(
                SortExec::new(sort_exprs, plan).with_fetch(Some(fetch)),
            ));
        }
        if self.use_sort_key_views
            && !needs_both_representations
            && self.nearest.is_none()
            && self.full_text_query.is_none()
            && self.minhash_query.is_none()
        {
            return sort_with_byte_views(
                plan,
                sort_exprs,
                &self.projection_plan.physical_projection,
            )
            .map_err(Into::into);
        }
        let plan = if let Some(max_bytes) = self.sort_input_batch_bytes {
            bound_sort_input(plan, max_bytes)
        } else {
            plan
        };
        Ok(Arc::new(SortExec::new(sort_exprs, plan)))
    }

    // Collects the ids of the fields that should be materialized late (see calc_eager_projection).
    //
    // `forced` is true when a non-struct ancestor is late, in which case this field and all of
    // its descendants are late regardless of their own width.
    fn collect_late_field_ids(&self, field: &Field, forced: bool, late_ids: &mut HashSet<i32>) {
        let is_late = forced || !self.is_early_field(field);
        if is_late {
            late_ids.insert(field.id);
        }
        let force_children = forced || (is_late && !field.logical_type.is_struct());
        for child in field.children.iter() {
            self.collect_late_field_ids(child, force_children, late_ids);
        }
    }

    fn validate_full_scalar_index_options(&self) -> Result<()> {
        let incompatible = [
            ("use_scalar_index=false", !self.use_scalar_index),
            ("fast_search", self.fast_search),
            ("nearest", self.nearest.is_some()),
            ("full_text_search", self.full_text_query.is_some()),
            ("minhash_search", self.minhash_query.is_some()),
            ("query filter", self.filter.query_filter.is_some()),
            ("order_by", self.ordering.is_some()),
            ("pagination", self.pagination.is_some()),
            ("include_deleted_rows", self.include_deleted_rows),
            ("row mask", self.external_row_mask.is_some()),
            (
                "physical row selection",
                self.physical_row_addr_prefilter.is_some(),
            ),
            ("index segments", self.scalar_index_selection.is_some()),
            (
                "legacy storage",
                !self.dataset.supports_physical_row_selection(),
            ),
        ];
        if let Some((option, _)) = incompatible.into_iter().find(|(_, set)| *set) {
            return Err(Error::invalid_input(format!(
                "scalar_index_policy=require_full is incompatible with {option}"
            )));
        }
        if let Some(fragments) = &self.fragments
            && (has_repeated_fragment_ids(fragments)
                || fragments
                    .iter()
                    .any(|f| self.dataset.find_fragment(f.id) != Some(f)))
        {
            return Err(Error::invalid_input(
                "scalar_index_policy=require_full requires unique fragments from the scan snapshot",
            ));
        }
        Ok(())
    }

    fn validate_full_search_index_options(&self) -> Result<()> {
        if self.nearest.is_none() && self.full_text_query.is_none() {
            return Err(Error::invalid_input(
                "search_index_policy=require_full requires nearest or full_text_search",
            ));
        }
        let incompatible = [
            ("fast_search", self.fast_search),
            (
                "use_index=false",
                self.nearest.as_ref().is_some_and(|query| !query.use_index),
            ),
            ("minhash_search", self.minhash_query.is_some()),
            ("query filter", self.filter.query_filter.is_some()),
            ("pagination", self.pagination.is_some()),
            ("include_deleted_rows", self.include_deleted_rows),
        ];
        if let Some((option, _)) = incompatible.into_iter().find(|(_, set)| *set) {
            return Err(Error::invalid_input(format!(
                "search_index_policy=require_full is incompatible with {option}"
            )));
        }
        if let Some(fragments) = &self.fragments
            && (has_repeated_fragment_ids(fragments)
                || fragments
                    .iter()
                    .any(|f| self.dataset.find_fragment(f.id) != Some(f)))
        {
            return Err(Error::invalid_input(
                "search_index_policy=require_full requires unique fragments from the scan snapshot",
            ));
        }
        Ok(())
    }

    pub(super) fn check_full_search_coverage(
        &self,
        kind: &str,
        column: &str,
        selected: usize,
        uncovered: usize,
        has_stale_rows: bool,
        unknown_coverage: bool,
    ) -> Result<()> {
        if self.search_index_policy != SearchIndexPolicy::RequireFull {
            return Ok(());
        }
        if unknown_coverage {
            return Err(Error::invalid_input(format!(
                "search_index_policy=require_full: {kind} index on column '{column}' has unknown fragment or overlay coverage"
            )));
        }
        if has_stale_rows {
            return Err(Error::invalid_input(format!(
                "search_index_policy=require_full cannot replay stale {kind} index rows on column '{column}' after an overlay"
            )));
        }
        if selected > 0 && uncovered > 0 {
            return Err(Error::invalid_input(format!(
                "search_index_policy=require_full: {kind} index on column '{column}' covers {} of {selected} fragments in the scan",
                selected.saturating_sub(uncovered)
            )));
        }
        Ok(())
    }

    pub(super) fn validate_options(&self) -> Result<()> {
        if let Some(minimum) = self.minimum_should_match {
            let Some(lance_index::scalar::inverted::query::FtsQuery::Boolean(query)) =
                self.full_text_query.as_ref().map(|q| &q.query)
            else {
                return Err(Error::invalid_input(
                    "minimum_should_match requires a root Boolean full-text query",
                ));
            };
            if minimum > query.should.len() {
                return Err(Error::invalid_input(format!(
                    "minimum_should_match {minimum} exceeds the {} SHOULD clauses",
                    query.should.len()
                )));
            }
            if self.pagination.is_some()
                || self.nearest.is_some()
                || self.minhash_query.is_some()
                || self.filter.query_filter.is_some()
            {
                return Err(Error::not_supported(
                    "minimum_should_match does not support cursor pagination or combined search queries",
                ));
            }
        }
        if self.scalar_index_policy == ScalarIndexPolicy::RequireFull {
            self.validate_full_scalar_index_options()?;
        }
        if self.search_index_policy == SearchIndexPolicy::RequireFull {
            self.validate_full_search_index_options()?;
        }
        if let Some(index_name) = self.fts_index_name()
            && self.full_text_query.is_none()
            && !matches!(self.filter.query_filter, Some(QueryFilter::Fts(_)))
        {
            return Err(Error::invalid_input(format!(
                "FTS index_name '{index_name}' requires a full-text query"
            )));
        }
        if let Some(query) = &self.nearest {
            query.validate_search_effort()?;
        }
        if self.nearest_refine.is_some() {
            let query = self.nearest.as_ref().ok_or_else(|| {
                Error::invalid_input("refine_column requires nearest".to_string())
            })?;
            let factor = query
                .refine_factor
                .filter(|factor| *factor > 0)
                .ok_or_else(|| {
                    Error::invalid_input(
                        "refine_column requires an explicit positive refine_factor".to_string(),
                    )
                })?;
            query.k.checked_mul(factor as usize).ok_or_else(|| {
                Error::invalid_input("k * refine_factor overflows the candidate budget".to_string())
            })?;
            if self.filter.query_filter.is_some() || self.full_text_query.is_some() {
                return Err(Error::not_supported(
                    "cross-column refinement does not support a vector or full-text query filter"
                        .to_string(),
                ));
            }
        }
        if let Some(QueryFilter::Vector(query)) = &self.filter.query_filter {
            query.validate_search_effort()?;
        }
        if self.batch_readahead == 0 {
            return Err(Error::invalid_input_source(
                "batch_readahead must be greater than 0, got 0".into(),
            ));
        }

        if self.materialization_readahead_bytes == Some(0) {
            return Err(Error::invalid_input_source(
                "materialization_readahead_bytes must be greater than 0, got 0".into(),
            ));
        }

        if let Some(batch_size) = self.batch_size {
            validate_batch_size(batch_size)?;
        }

        if self.strict_batch_size
            && let Some(batch_size_bytes) = self
                .resolved_file_reader_options()
                .and_then(|options| options.batch_size_bytes)
        {
            return Err(Error::invalid_input_source(
                format!(
                    "strict_batch_size=true cannot be combined with batch_size_bytes={batch_size_bytes}; strict row batching can merge batches beyond the byte limit"
                )
                .into(),
            ));
        }

        if self.include_deleted_rows && !self.projection_plan.physical_projection.with_row_id {
            return Err(Error::invalid_input_source(
                "include_deleted_rows is set but with_row_id is false".into(),
            ));
        }

        if self.aggregate.is_some() {
            if self.limit.is_some() || self.offset.is_some() {
                return Err(Error::invalid_input_source(
                    "Cannot use limit/offset with aggregate. Apply limit to the result instead."
                        .into(),
                ));
            }
            if self.ordering.is_some() {
                return Err(Error::invalid_input_source(
                    "Cannot use order_by with aggregate. Apply ordering to the result instead."
                        .into(),
                ));
            }
        }

        if self.index_segments.is_some() && self.nearest.is_none() {
            return Err(Error::not_supported(
                "with_index_segments is only supported for vector search".to_string(),
            ));
        }

        if self.physical_row_addr_prefilter.is_some() {
            if self.nearest.is_some()
                || self.full_text_query.is_some()
                || self.minhash_query.is_some()
            {
                return Err(Error::not_supported(
                    "with_physical_row_addr_prefilter is not supported for vector, full-text or MinHash search",
                ));
            }
            if !self.dataset.supports_physical_row_selection() {
                return Err(Error::not_supported(
                    "with_physical_row_addr_prefilter is not supported on legacy-storage datasets",
                ));
            }
        }

        Ok(())
    }

    pub(super) fn split_row_offset_predicate(&self, expr: Expr) -> (Expr, Option<Expr>) {
        let references_row_offset = |expr: &Expr| {
            Planner::column_names_in_expr(expr)
                .iter()
                .any(|name| name == ROW_OFFSET)
        };
        if !references_row_offset(&expr) {
            return (expr, None);
        }

        let (early, mut late): (Vec<_>, Vec<_>) = split_conjunction_owned(expr)
            .into_iter()
            .partition(|conjunct| {
                !references_row_offset(conjunct)
                    || matches!(TakeOperation::try_from_expr(conjunct), Some((_, None)))
            });

        let mut early_expr = conjunction(early.iter().cloned()).unwrap_or_else(|| lit(true));
        // The take must consume the offset predicates together. A second take
        // predicate can prevent lowering or leave an offset in the remainder.
        if references_row_offset(&early_expr)
            && !matches!(
                TakeOperation::try_from_expr(&early_expr),
                Some((TakeOperation::RowOffsets(_), remainder))
                    if !remainder.as_ref().is_some_and(references_row_offset)
            )
        {
            let (non_offsets, offsets): (Vec<_>, Vec<_>) = early
                .into_iter()
                .partition(|expr| !references_row_offset(expr));
            late.extend(offsets);
            early_expr = conjunction(non_offsets).unwrap_or_else(|| lit(true));
        }

        (early_expr, conjunction(late))
    }

    pub(super) fn has_missing_row_counts(&self) -> bool {
        self.fragments
            .as_ref()
            .unwrap_or_else(|| self.dataset.fragments())
            .iter()
            .any(|fragment| fragment.physical_rows.is_none())
    }

    pub(super) async fn create_filter_plan(
        &self,
        use_scalar_index: bool,
        query_filter: Option<QueryFilter>,
        fts_document_granularity: Option<DocumentGranularity>,
    ) -> Result<FilterPlan> {
        // Check expr filter
        let filter_plan = if let Some(filter) = self.filter.expr_filter.as_ref() {
            let filter_schema =
                self.filterable_schema_with_fts_granularity(fts_document_granularity)?;
            let planner = Planner::new(filter_schema.clone());
            let derived_columns = inlinable_derived_columns(&self.projection_plan, &filter_schema)?;
            let expr = planner.optimize_expr(filter.to_datafusion_with_arrow(
                self.dataset.schema(),
                || Ok(filter_schema.clone()),
                &derived_columns,
            )?)?;
            let (early_expr, late_expr) = self.split_row_offset_predicate(expr);
            let fragment_scope = (self.scalar_index_policy == ScalarIndexPolicy::RequireFull
                && self.fragments.is_some())
            .then(|| self.get_fragments_as_bitmap());
            let index_info = self
                .dataset
                .scalar_index_info_for_filter(
                    &early_expr,
                    self.scalar_index_selection
                        .as_ref()
                        .map(|selection| selection.segments.as_slice()),
                    fragment_scope.as_ref(),
                    &self.ignored_scalar_index_names,
                    use_scalar_index,
                )
                .await?;
            let filter_plan =
                create_filter_plan(early_expr.clone(), &index_info, use_scalar_index)?;

            // Scalar index execution requires physical row counts for the scan scope.
            let filter_plan = if filter_plan.index_query.is_some() && self.has_missing_row_counts()
            {
                create_filter_plan(early_expr, &index_info, false)?
            } else {
                filter_plan
            };
            FilterPlan::new(query_filter.clone(), filter_plan).with_post_materialization(late_expr)
        } else {
            FilterPlan::new(query_filter, ExprFilterPlan::default())
        };

        if let Some(selection) = self.scalar_index_selection.as_ref()
            && filter_plan.expr_filter_plan.index_query.is_none()
        {
            return Err(Error::invalid_input(format!(
                "Filter cannot be planned using scalar index '{}'",
                selection.index_name
            )));
        }

        // Check query filter
        if filter_plan.query_filter.is_some()
            && self.nearest.is_none()
            && self.full_text_query.is_none()
        {
            return Err(Error::invalid_input_source(
                "Query filter can only be used with full text search or vector search".into(),
            ));
        }
        if self.nearest.is_some() && filter_plan.vector_filter().is_some() {
            return Err(Error::invalid_input_source(
                "Query filter can't be used with vector search".into(),
            ));
        }
        if self.full_text_query.is_some() && filter_plan.fts_filter().is_some() {
            return Err(Error::invalid_input_source(
                "Fts filter can't be used with fts search".into(),
            ));
        }

        Ok(filter_plan)
    }

    fn requested_scan_range(&self, total_rows: u64) -> Option<Range<u64>> {
        let offset = u64::try_from(self.offset.unwrap_or(0)).ok()?;
        let start = offset.min(total_rows);
        let end = match self.limit {
            Some(limit) => offset
                .checked_add(u64::try_from(limit).ok()?)?
                .min(total_rows),
            None => total_rows,
        };
        Some(start..end)
    }

    fn plan_metadata_scan_range(&self) -> Option<ScanRangePlan> {
        self.dataset.manifest().writer_version.as_ref()?;

        let fragments = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        let mut visible_prefix = Vec::with_capacity(fragments.len() + 1);
        visible_prefix.push(0_u64);

        for fragment in fragments {
            // Metadata-only pruning is an optimization. Any missing or inconsistent count must
            // preserve the unpruned path instead of guessing where a visible ordinal lands.
            let physical_rows = u64::try_from(fragment.physical_rows?).ok()?;
            let deleted_rows = match fragment.deletion_file.as_ref() {
                Some(deletion_file) => u64::try_from(deletion_file.num_deleted_rows?).ok()?,
                None => 0,
            };
            let visible_rows = physical_rows.checked_sub(deleted_rows)?;
            visible_prefix.push(visible_prefix.last()?.checked_add(visible_rows)?);
        }

        let requested_range = self.requested_scan_range(*visible_prefix.last()?)?;
        let start = requested_range.start;
        let end = requested_range.end;

        if start == end {
            return Some(ScanRangePlan {
                fragments: Some(Arc::new(Vec::new())),
                range: 0..0,
            });
        }

        let first_fragment = visible_prefix
            .windows(2)
            .position(|window| window[1] > start)?;
        let final_visible_ordinal = end.checked_sub(1)?;
        let last_fragment = visible_prefix
            .windows(2)
            .position(|window| window[1] > final_visible_ordinal)?;
        let visible_before_first = visible_prefix[first_fragment];
        let selected_fragments = fragments[first_fragment..=last_fragment].to_vec();
        Some(ScanRangePlan {
            fragments: Some(Arc::new(selected_fragments)),
            range: start.checked_sub(visible_before_first)?
                ..end.checked_sub(visible_before_first)?,
        })
    }

    pub(super) async fn plan_scan_range(
        &self,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Option<ScanRangePlan>> {
        if filter_plan.has_any_filter() {
            // If there is a filter we can't pushdown limit / offset
            Ok(None)
        } else if self.ordering.is_some() {
            // If there is ordering, we can't pushdown limit / offset
            // because we need to sort all data first before applying the limit
            Ok(None)
        } else if self.include_deleted_rows || (self.limit.is_none() && self.offset.is_none()) {
            // FilteredReadOptions does not support scan ranges when deleted rows are included.
            Ok(None)
        } else {
            let fragments = self
                .fragments
                .as_deref()
                .unwrap_or_else(|| self.dataset.fragments());
            let has_deletions = fragments
                .iter()
                .any(|fragment| fragment.deletion_file.is_some());
            let is_v1 = self
                .dataset
                .manifest()
                .data_storage_format
                .lance_file_format()
                == lance_file::version::ConcreteFileVersion::V1;

            // The V2 reader stores one range set per fragment ID. A page that
            // covers several occurrences can need a different range for each.
            if !is_v1 && self.fragments.is_some() && has_repeated_fragment_ids(fragments) {
                return Ok(None);
            }

            // V2 range planning is independent of row-ID encoding. Manifest live-row counts
            // remove whole fragments first; filtered read loads deletion vectors only for the
            // retained fragments and trims the residual logical range inside them.
            if !is_v1 && let Some(plan) = self.plan_metadata_scan_range() {
                return Ok(Some(plan));
            }

            // Keep V1 behavior unchanged. For V2 fragments with deletions, incomplete metadata
            // cannot safely locate the requested visible ordinals, so retain the non-pushdown
            // fallback instead of guessing.
            if has_deletions && (!is_v1 || self.dataset.manifest().uses_stable_row_ids()) {
                return Ok(None);
            }

            let total_rows = u64::try_from(self.dataset.count_all_rows().await?).map_err(|_| {
                Error::internal("Dataset row count does not fit in u64".to_string())
            })?;
            Ok(self
                .requested_scan_range(total_rows)
                .map(|range| ScanRangePlan {
                    fragments: self.fragments.clone().map(Arc::new),
                    range,
                }))
        }
    }

    /// Create [`ExecutionPlan`] for Scan.
    ///
    /// An ExecutionPlan is a graph of operators that can be executed.
    ///
    /// The following plans are supported:
    ///
    ///  - **Plain scan without filter or limits.**
    ///
    ///  ```ignore
    ///  Scan(projections)
    ///  ```
    ///
    ///  - **Scan with filter and/or limits.**
    ///
    ///  ```ignore
    ///  Scan(filtered_cols) -> Filter(expr)
    ///     -> (*LimitExec(limit, offset))
    ///     -> Take(remaining_cols) -> Projection()
    ///  ```
    ///
    ///  - **Use KNN Index (with filter and/or limits)**
    ///
    /// ```ignore
    /// KNNIndex() -> Take(vector) -> FlatRefine()
    ///     -> Take(filtered_cols) -> Filter(expr)
    ///     -> (*LimitExec(limit, offset))
    ///     -> Take(remaining_cols) -> Projection()
    /// ```
    ///
    /// - **Use KNN flat (brute force) with filter and/or limits**
    ///
    /// ```ignore
    /// Scan(vector) -> FlatKNN()
    ///     -> Take(filtered_cols) -> Filter(expr)
    ///     -> (*LimitExec(limit, offset))
    ///     -> Take(remaining_cols) -> Projection()
    /// ```
    ///
    /// In general, a plan has 5 stages:
    ///
    /// 1. Source (from dataset Scan or from index, may include prefilter)
    /// 2. Filter
    /// 3. Sort
    /// 4. Limit / Offset
    /// 5. Take remaining columns / Projection
    pub fn create_plan(&self) -> BoxFuture<'_, Result<Arc<dyn ExecutionPlan>>> {
        Box::pin(
            self.create_plan_impl(None, PlanTarget::External)
                .map_ok(|(plan, _)| plan),
        )
    }

    fn create_native_plan(&self) -> BoxFuture<'_, Result<Arc<dyn ExecutionPlan>>> {
        Box::pin(
            self.create_plan_impl(None, PlanTarget::Native)
                .map_ok(|(plan, _)| plan),
        )
    }

    pub(crate) fn create_plan_with_session<'a>(
        &'a self,
        session: &'a dyn Session,
    ) -> BoxFuture<'a, Result<Arc<dyn ExecutionPlan>>> {
        Box::pin(
            self.create_plan_impl(Some(session), PlanTarget::External)
                .map_ok(|(plan, _)| plan),
        )
    }

    // A boxed `dyn Future`: awaiting the `create_plan_impl` future inline in
    // `explain_plan` exceeds rustc's depth limit, and its `Send` check overflows
    // the trait solver in downstream crates (E0275).
    fn create_plan_with_decline(&self) -> BoxFuture<'_, Result<PlanWithDecline>> {
        Box::pin(self.create_plan_impl(None, PlanTarget::Native))
    }

    #[instrument(level = "debug", skip_all)]
    pub(super) async fn create_plan_impl(
        &self,
        session: Option<&dyn Session>,
        target: PlanTarget,
    ) -> Result<PlanWithDecline> {
        let native_execution = !matches!(target, PlanTarget::External);
        if self.pagination.is_some() {
            return Err(Error::invalid_input(
                "paginated scans require try_into_stream_with_metadata to receive next_page_token",
            ));
        }
        log::trace!("creating scanner plan");
        self.validate_options()?;
        if let Some(rows) = &self.physical_row_addr_prefilter {
            crate::dataset::fragment_slice::validate_physical_rows(&self.dataset, rows).await?;
        }

        let full_text_query = match &self.full_text_query {
            Some(query) => Some(self.resolve_full_text_search_query(query).await?),
            None => None,
        };
        let query_filter = match &self.filter.query_filter {
            Some(QueryFilter::Fts(query)) => Some(QueryFilter::Fts(
                self.resolve_full_text_search_query(query).await?,
            )),
            Some(QueryFilter::Vector(query)) => Some(QueryFilter::Vector(query.clone())),
            None => None,
        };
        let fts_document_granularity = full_text_query
            .as_ref()
            .map(|query| self.fts_document_granularity(&query.query))
            .transpose()?;

        // V2 can scan deleted rows that may be missing from a scalar index. Keep the
        // legacy indexed-scan error because its filter pushdown skips deleted rows.
        let scan_deleted_storage_rows = self.include_deleted_rows
            && self
                .dataset
                .manifest()
                .data_storage_format
                .lance_file_format()
                != ConcreteFileVersion::V1;
        // An empty selection has no rows to recheck. Still plan the expression
        // to validate it and preserve the normal projection and aggregate semantics.
        let require_full = self.scalar_index_policy == ScalarIndexPolicy::RequireFull;
        let empty_scope = require_full
            && self.filter.expr_filter.is_some()
            && self
                .fragments
                .as_ref()
                .unwrap_or_else(|| self.dataset.fragments())
                .is_empty();
        let use_scalar_index = self.use_scalar_index
            && !empty_scope
            && !scan_deleted_storage_rows
            && (self.prefilter || self.nearest.is_none());
        let mut filter_plan = self
            .create_filter_plan(use_scalar_index, query_filter, fts_document_granularity)
            .await?;

        let deferred_filter_columns = filter_plan
            .post_materialization_expr()
            .map(Planner::column_names_in_expr);
        let has_deferred_filter = deferred_filter_columns.is_some();
        if require_full
            && !empty_scope
            && (has_deferred_filter || !filter_plan.expr_filter_plan.is_exact_index_search())
        {
            return Err(Error::invalid_input(
                "scalar_index_policy=require_full requires an exact scalar index query for the entire filter",
            ));
        }
        if has_deferred_filter
            && (self.nearest.is_some() || full_text_query.is_some() || self.minhash_query.is_some())
        {
            return Err(Error::invalid_input_source(
                "Post-materialization _rowoffset predicates cannot be combined with vector, full text, or MinHash search".into(),
            ));
        }

        let (ordered_read, ordered_index_decline) = match self.ordering.as_deref() {
            Some(ordering) => {
                match self
                    .try_ordered_read(ordering, &mut filter_plan, session)
                    .await
                {
                    Ok(ordered_read) => (Some(ordered_read), None),
                    Err(decline) if self.ordered_index == OrderedIndexMode::Required => {
                        return Err(Error::invalid_input_source(decline.into()));
                    }
                    Err(decline) => (None, Some(decline)),
                }
            }
            None => (None, None),
        };
        let mut use_limit_node = true;
        let mut is_index_ordered = false;
        let mut prefix_fetch = None;
        // Exported search plans expose their overlay block as row IDs to codecs.
        // A local scan can keep the physical addresses from overlay coverage.
        let overlay_domain = match target {
            PlanTarget::Native => MaskDomain::RowAddress,
            PlanTarget::External | PlanTarget::AggregateSplit => MaskDomain::RowId,
        };
        // Source: either a (K|A)NN search, full text search, or a (full|indexed) scan
        let mut plan: Arc<dyn ExecutionPlan> = match (
            &self.nearest,
            &full_text_query,
            &self.minhash_query,
        ) {
            (Some(_), None, None) => {
                self.vector_search_source(&mut filter_plan, overlay_domain)
                    .await?
            }
            (None, Some(query), None) => {
                self.fts_search_source(&mut filter_plan, query, overlay_domain)
                    .await?
            }
            (None, None, Some(query)) => {
                self.minhash_search_source(&mut filter_plan, query).await?
            }
            (None, None, None) => {
                if self.projection_plan.has_output_cols()
                    && self.projection_plan.physical_projection.is_empty()
                {
                    // This means the user is doing something like `SELECT 1 AS foo`.  We don't support this and
                    // I'm not sure we should.  Users should use a full SQL API to do something like this.
                    //
                    // It's also possible we get here from `SELECT does_not_exist`

                    // Note: even though we are just going to return an error we still want to calculate the
                    // final projection here.  This lets us distinguish between a user doing something like:
                    //
                    // SELECT 1 FROM t (not supported error)
                    // SELECT non_existent_column FROM t (column not found error)
                    let output_expr = self.calculate_final_projection(&ArrowSchema::empty())?;
                    return Err(Error::not_supported_source(format!("Scans must request at least one column.  Received only dynamic expressions: {:?}", output_expr).into()));
                }

                let take_op = filter_plan
                    .expr_filter_plan
                    .full_expr
                    .as_ref()
                    .and_then(TakeOperation::try_from_expr);
                if let Some((take_op, remainder)) = take_op {
                    // If there is any remainder use it as the filter (we don't even try and combine an indexed
                    // search on the filter with a take as that seems excessive)
                    filter_plan.expr_filter_plan = remainder
                        .map(ExprFilterPlan::new_refine_only)
                        .unwrap_or(ExprFilterPlan::default());
                    self.take_source(take_op, &filter_plan.expr_filter_plan)
                        .await?
                } else if let Some(ordered_read) = ordered_read {
                    prefix_fetch = ordered_read.prefix_fetch;
                    is_index_ordered = prefix_fetch.is_none();
                    ordered_read.plan
                } else {
                    let mut projection = self.source_projection()?;
                    if scan_deleted_storage_rows && let Some(columns) = &deferred_filter_columns {
                        // Deleted rows have no row id for a later take to fetch predicate inputs.
                        projection = projection.union_columns(columns, OnMissing::Ignore)?;
                    }
                    let planned_read = self
                        .filtered_read_source(
                            &mut filter_plan.expr_filter_plan,
                            projection,
                            has_deferred_filter,
                            session,
                        )
                        .await?;
                    if planned_read.limit_pushed_down && !has_deferred_filter {
                        use_limit_node = false;
                    }
                    if planned_read.filter_pushed_down {
                        filter_plan.disable_refine();
                    }
                    // Exported plans can gain visibility filters after leaving Lance
                    // (for example, WAL deletes). Only page the final native scan here.
                    let start = self.offset.unwrap_or(0) as u64;
                    if native_execution
                        && planned_read.filter_pushed_down
                        && use_limit_node
                        && !has_deferred_filter
                        && self.ordering.is_none()
                        && self.aggregate.is_none()
                        && let Some(end) = self
                            .limit
                            .filter(|limit| *limit > 0)
                            .and_then(|limit| start.checked_add(limit as u64))
                        && let Some(read) = planned_read.plan.downcast_ref::<FilteredReadExec>()
                        && let Some(read) = read.with_native_scalar_index_range(start..end)?
                    {
                        use_limit_node = false;
                        Arc::new(read)
                    } else {
                        planned_read.plan
                    }
                }
            }
            (Some(_), Some(_), None) => {
                return Err(Error::invalid_input_source(
                    "Cannot have both nearest and full text search".into(),
                ));
            }
            _ => {
                return Err(Error::invalid_input_source(
                    "Cannot combine a MinHash search with nearest or full text search".into(),
                ));
            }
        };

        let allow_unordered = !self.ordered_results
            && self.offset.unwrap_or(0) == 0
            && self.ordering.is_none()
            && !self.is_batch_nearest
            && self.aggregate.is_none()
            && (self.nearest.is_some() || full_text_query.is_some());

        let mut unordered_ranked_page = false;
        // Only elide a leaf's final ranking when no downstream operator uses
        // its order to select a smaller page.
        if allow_unordered
            && self.filter.query_filter.is_none()
            && !filter_plan.expr_filter_plan.has_refine()
        {
            if let Some(leaf) = plan.downcast_ref::<crate::io::exec::fts::MatchQueryExec>()
                && self
                    .limit
                    .is_none_or(|limit| leaf.params().limit.is_some_and(|k| k <= limit as usize))
            {
                plan = Arc::new(leaf.with_unordered_results());
                unordered_ranked_page = true;
            } else if self.nearest.is_some()
                && let Some(selection) = replace_ann_sort(&plan, |sort| {
                    let k = sort
                        .fetch()
                        .filter(|&k| self.limit.is_none_or(|limit| k <= limit as usize))?;
                    AnnTopK::from_sort(sort, k)
                })?
            {
                plan = selection;
                unordered_ranked_page = true;
            }
        }

        // Limit block selection to a terminal row-ID/distance page. Raw
        // reranking and merging an unindexed tail each introduce another
        // operator above the ANN sort and keep their existing plans.
        // External planners can use the ordered ANN sort as a rewrite boundary.
        let physical_projection = &self.projection_plan.physical_projection;
        if native_execution
            && self.ordered_results
            && self.prefilter
            && !self.is_batch_nearest
            && self.nearest_refine.is_none()
            && self.quantized_refine_factor.is_none()
            && self.ordering.is_none()
            && self.aggregate.is_none()
            && self.offset.unwrap_or(0) == 0
            && self.filter.query_filter.is_none()
            && !filter_plan.has_refine()
            && physical_projection.field_ids.is_empty()
            && !physical_projection.with_row_addr
            && !physical_projection.with_row_last_updated_at_version
            && !physical_projection.with_row_created_at_version
            && self.nearest.as_ref().is_some_and(|query| {
                ORDERED_ANN_BLOCK_K.contains(&query.k)
                    && query.refine_factor.is_none()
                    && self.limit.is_none_or(|limit| query.k <= limit as usize)
            })
            && let Some(selection) = replace_ann_sort(&plan, |sort| {
                sort.input()
                    .downcast_ref::<ANNIvfSubIndexExec>()
                    .filter(|ann| ann.is_filtered_ivf_rq())?;
                AnnTopK::ordered_from_sort(sort)
            })?
        {
            plan = selection;
        }

        // Refine against the descriptor view before fetching content sort keys.
        if filter_plan.has_refine() || has_deferred_filter {
            let mut pre_filter_projection = self.dataset.empty_projection();
            if filter_plan.has_refine() {
                pre_filter_projection = pre_filter_projection.union_columns(
                    filter_plan.refine_columns(&self.dataset).await?,
                    OnMissing::Ignore,
                )?;
            }
            if let Some(columns) = deferred_filter_columns {
                // The deferred predicate can reference columns the early read
                // never loaded, such as `x` in `x > 3 OR _rowoffset < 2`.
                pre_filter_projection = pre_filter_projection
                    .union_columns(columns, OnMissing::Ignore)?
                    .with_row_addr();
            }
            plan = self.take(plan, pre_filter_projection)?;
        }

        if has_deferred_filter {
            plan = Arc::new(AddRowOffsetExec::try_new(plan, self.dataset.clone()).await?);
        }

        // Filter
        plan = filter_plan.refine_filter(plan, self, session).await?;

        // Aggregate (if set, applies aggregate and returns early)
        if let Some(agg) = &self.aggregate {
            let mode = match target {
                PlanTarget::AggregateSplit => AggregateMode::Partial,
                PlanTarget::Native | PlanTarget::External => AggregateMode::Single,
            };
            let projection = self.source_projection()?;
            let split_schema = (mode == AggregateMode::Partial && !projection.is_empty())
                .then(|| projection.to_arrow_schema());
            plan = self.take(plan, projection)?;
            // A worker can still carry filter columns after the take. DataFusion
            // includes column positions in the names of FIRST/LAST state fields,
            // so bind the keys against the coordinator's input column order.
            if let Some(schema) = split_schema
                && plan.schema().fields() != schema.fields()
            {
                plan = Arc::new(project(plan, &schema)?);
            }
            plan = Arc::new(self.aggregate_exec(plan, agg, mode)?);
            if self.decoded_column_widths.is_some() {
                plan = self.apply_read_widths(plan).await;
            }

            let options = optimizer_config(self.target_parallelism, true, false);
            for rule in &physical_optimizer().rules {
                plan = rule.optimize(plan, options.as_ref())?;
            }

            return Ok((plan, ordered_index_decline));
        }

        if let Some(ordering) = &self.ordering
            && !is_index_ordered
        {
            plan = self.sort_plan(plan, ordering, prefix_fetch)?;
        }

        // Limit / offset
        if use_limit_node && (self.limit.is_some() || self.offset.is_some()) {
            plan = self.limit_node(plan);
        }

        let projection = &self.projection_plan.physical_projection;
        if let Some(query) = &full_text_query
            && fts_document_granularity == Some(DocumentGranularity::Row)
            && projection.has_data_fields()
            && !projection.with_row_addr
            && !projection.with_row_last_updated_at_version
            && !projection.with_row_created_at_version
            && !self.projection_plan.must_add_row_offset
            && !self.include_deleted_rows
            && self.ordering.is_none()
            && self.filter.query_filter.is_none()
            && !filter_plan.expr_filter_plan.has_refine()
        {
            plan = FtsCoveringExec::plan(
                self.dataset.clone(),
                plan,
                projection,
                query,
                self.fts_index_name(),
                |input, field| self.take(input, field),
            )
            .await?;
        }
        // Take remaining columns required for projection
        let page = plan;
        plan = self.take(
            page.clone(),
            self.projection_plan.physical_projection.clone(),
        )?;
        if allow_unordered
            && !Arc::ptr_eq(&page, &plan)
            && let Some(read) = plan.downcast_ref::<FilteredReadExec>()
            && read.row_stream_input().is_some()
        {
            let mut options = read.options().clone();
            options.unordered_row_stream = true;
            if unordered_ranked_page {
                options.selected_page_rows = self
                    .limit
                    .map(|k| k as usize)
                    .or_else(|| self.nearest.as_ref().map(|query| query.k));
            }
            plan = Arc::new(FilteredReadExec::try_new(
                self.dataset.clone(),
                options,
                Some(page),
            )?);
        }

        // Add system columns, if requested
        if self.projection_plan.must_add_row_offset && !has_deferred_filter {
            plan = Arc::new(AddRowOffsetExec::try_new(plan, self.dataset.clone()).await?);
        }

        // Final projection
        let final_projection = self.calculate_final_projection(plan.schema().as_ref())?;
        let output_sort = self
            .ordering
            .as_ref()
            .and_then(|ordering| Self::ordering_in_output(ordering, &final_projection));

        plan = Arc::new(DFProjectionExec::try_new(final_projection, plan)?);

        // If requested, apply a strict batch size to the final output
        if self.strict_batch_size {
            plan = Arc::new(StrictBatchSizeExec::new(plan, self.get_batch_size()));
        }

        // Fold in measured widths before any rule reads statistics off the plan.
        // Done here because resolving them is async and building a node is not.
        plan = self.apply_read_widths(plan).await;

        // Rows must come back in plan order unless the caller opted out and
        // nothing ranks them.
        let order_matters = self.ordered
            || self.ordering.is_some()
            || self.nearest.is_some()
            || self.full_text_query.is_some()
            || self.minhash_query.is_some();
        // The order the output declares. With `order_by` it must cover every sort
        // key, which it cannot if the projection drops or changes one.
        let properties = plan.properties();
        let visible_order = match (&self.ordering, output_sort) {
            (None, _) => properties.output_ordering().cloned(),
            (Some(_), Some(output_sort)) => properties
                .equivalence_properties()
                .ordering_satisfy(output_sort.clone())?
                .then_some(output_sort),
            (Some(_), None) => None,
        };
        // Round-robin partitions are merged back in order only by an ordering the
        // output declares; otherwise they arrive in whichever order they finish.
        let enable_round_robin_repartition = !order_matters || visible_order.is_some();
        let prefer_existing_sort = visible_order.is_some();
        if let Some(order) = visible_order {
            // `EnforceDistribution` then merges any partitions back in this order
            plan = Arc::new(OutputRequirementExec::new(
                plan,
                Some(order.into()),
                Distribution::SinglePartition,
                None,
            ));
        }
        let options = optimizer_config(
            self.target_parallelism,
            enable_round_robin_repartition,
            prefer_existing_sort,
        );
        for rule in &physical_optimizer().rules {
            plan = rule.optimize(plan, options.as_ref())?;
        }

        Ok((plan, ordered_index_decline))
    }

    /// Pass planner statistics and caller-supplied budget estimates to reads
    /// of the scanner's dataset.
    async fn apply_read_widths(&self, plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};

        use crate::io::exec::column_width;

        // Resolve against the fields the Lance nodes actually output: a width
        // describes one Arrow layout, and a projection can give the same column a
        // different one.
        let mut fields: Vec<Arc<ArrowField>> = Vec::new();
        plan.apply(|node| {
            if node.downcast_ref::<LanceScanExec>().is_some()
                || node.downcast_ref::<FilteredReadExec>().is_some()
            {
                fields.extend(node.schema().fields().iter().cloned());
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .ok();
        let measured = column_width::resolve(
            &self.dataset.table_state.metadata_cache,
            self.dataset.manifest().version,
            self.dataset.table_state.manifest_location.e_tag.as_deref(),
            fields.iter().map(|field| field.as_ref()),
        )
        .await;
        if measured.is_empty() && self.decoded_column_widths.is_none() {
            return plan;
        }

        let original = plan.clone();
        let widths_for = |dataset: &Dataset| {
            self.decoded_column_widths
                .as_ref()
                .filter(|_| {
                    dataset.uri() == self.dataset.uri()
                        && dataset.manifest().version == self.dataset.manifest().version
                })
                .cloned()
        };
        plan.transform_up(|node| {
            if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
                let widths = widths_for(scan.dataset());
                if measured.is_empty() && widths.is_none() {
                    return Ok(Transformed::no(node));
                }
                let rebuilt = scan.with_measured_widths(&measured);
                let rebuilt = match widths {
                    Some(widths) => rebuilt.with_decoded_column_widths(widths),
                    None => rebuilt,
                };
                return Ok(Transformed::yes(Arc::new(rebuilt)));
            }
            if let Some(read) = node.downcast_ref::<FilteredReadExec>() {
                let widths = widths_for(read.dataset());
                if measured.is_empty() && widths.is_none() {
                    return Ok(Transformed::no(node));
                }
                let rebuilt = read.with_measured_widths(&measured);
                let rebuilt = match widths {
                    Some(widths) => rebuilt.with_decoded_column_widths(widths),
                    None => rebuilt,
                };
                return Ok(Transformed::yes(Arc::new(rebuilt)));
            }
            // `TakeExec` is excluded on purpose: it carries payload columns it
            // does not declare, so a width over its output schema under-reports.
            // `test_take_statistics_suppress_a_carried_blob_payload` fails if it
            // is ever added here.
            Ok(Transformed::no(node))
        })
        .map(|transformed| transformed.data)
        // The plan without the widths is still correct.
        .unwrap_or(original)
    }

    // Check if a filter plan references version columns
    pub(super) fn filter_references_version_columns(&self, filter_plan: &ExprFilterPlan) -> bool {
        use lance_core::{ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION};

        if let Some(refine_expr) = &filter_plan.refine_expr {
            let column_names = Planner::column_names_in_expr(refine_expr);
            for col_name in column_names {
                if col_name == ROW_CREATED_AT_VERSION || col_name == ROW_LAST_UPDATED_AT_VERSION {
                    return true;
                }
            }
        }
        false
    }

    #[instrument(level = "info", skip(self))]
    pub async fn analyze_plan(&self) -> Result<String> {
        let plan = self.create_native_plan().await?;
        analyze_plan(
            plan,
            LanceExecutionOptions {
                batch_size: self.batch_size,
                ..Default::default()
            },
        )
        .await
    }

    #[instrument(level = "info", skip(self))]
    pub async fn explain_plan(&self, verbose: bool) -> Result<String> {
        let (plan, ordered_index_decline) = self.create_plan_with_decline().await?;
        let explained = DisplayableExecutionPlan::new(plan.as_ref())
            .indent(verbose)
            .to_string();
        Ok(match ordered_index_decline {
            Some(decline) if verbose => format!("{explained}{decline}\n"),
            _ => explained,
        })
    }

    /// Run [`Self::count_rows`]'s underlying plan and return it formatted with
    /// runtime metrics. Equivalent to [`Self::analyze_plan`] but with a
    /// `COUNT(*)` aggregate auto-applied first — the only way for callers
    /// without a hand-built `AggregateExpr` (e.g. the Python bindings) to
    /// inspect the plan that `count_rows` actually executed.
    #[instrument(level = "info", skip(self))]
    pub async fn analyze_count_plan(&self) -> Result<String> {
        let mut scanner = self.clone();
        scanner.aggregate(AggregateExpr::builder().count_star().build())?;
        let plan = scanner.create_plan().await?;
        analyze_plan(
            plan,
            LanceExecutionOptions {
                batch_size: self.batch_size,
                ..Default::default()
            },
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeSet;

    use arrow::datatypes::Int32Type;
    use arrow_array::{RecordBatchIterator, cast::AsArray, types::UInt64Type};
    use arrow_schema::Fields;
    use datafusion::config::ConfigOptions;
    use datafusion::execution::{TaskContext, context::SessionContext};
    use datafusion::physical_optimizer::{PhysicalOptimizerRule, limit_pushdown::LimitPushdown};
    use datafusion::physical_plan::{StatisticsArgs, StatisticsContext};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::inverted::query::{BooleanQuery, MatchQuery, Occur, PhraseQuery};
    use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
    use lance_io::storage::StorageParams;
    use lance_io::utils::tracking_store::IOTracker;
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};
    use lance_table::format::overlay::OverlayCoverage;
    use rstest::rstest;

    use crate::dataset::Dataset;
    use crate::dataset::NewColumnTransform;
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::scanner::test_dataset::{
        TestVectorDataset, assert_scan_slice_matches, batch_knn_two_queries, find_filtered_read,
    };
    use crate::dataset::tests::commit_overlay;

    use crate::index::DatasetIndexExt;
    use crate::io::exec::filtered_read::FilteredReadPlan;
    use crate::io::exec::{ANNIvfSubIndexExec, PreFilterSource};
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    #[rstest]
    #[tokio::test]
    async fn test_vector_overlay_mask_domain(
        #[values(MaskDomain::RowId, MaskDomain::RowAddress)] index_domain: MaskDomain,
    ) -> Result<()> {
        fn find_ann(plan: &dyn ExecutionPlan) -> Option<&ANNIvfSubIndexExec> {
            plan.downcast_ref::<ANNIvfSubIndexExec>().or_else(|| {
                plan.children()
                    .into_iter()
                    .find_map(|child| find_ann(child.as_ref()))
            })
        }

        let dataset =
            crate::dataset::tests::create_vector_overlay_dataset(true, index_domain).await;
        let mut scan = dataset.scan();
        scan.nearest("vec", &arrow_array::Float32Array::from(vec![1.0; 8]), 3)?
            .fast_search();
        let native = scan.create_native_plan().await?;
        let exported = scan.create_plan().await?;
        for (plan, is_native) in [(&native, true), (&exported, false)] {
            let ann = find_ann(plan.as_ref()).expect("indexed vector search");
            assert_eq!(
                ann.indices()[0].results_are_row_addrs(),
                index_domain == MaskDomain::RowAddress
            );
            assert!(ann.has_masks());
            assert!(ann.external_mask().is_none());
            if is_native && index_domain == MaskDomain::RowAddress {
                // The reconstruction API only exposes row IDs.
                assert!(ann.overlay_block().is_none());
                #[cfg(feature = "substrait")]
                {
                    let err = crate::io::exec::ann_proto::ann_ivf_sub_index_exec_to_proto(ann)
                        .await
                        .unwrap_err();
                    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
                    assert!(err.to_string().contains("overlay_block"), "{err}");
                }
            } else {
                let block = ann.overlay_block().unwrap();
                assert!(!block.selected(35));
                assert!(!block.selected(40));
                assert!(block.selected(RowAddress::new_from_parts(1, 3).into()));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_index_training_sort_uses_original_key_layout() -> Result<()> {
        let batch = arrow_array::record_batch!((
            "value",
            Utf8,
            [Some("z"), None, Some("a long sort key"), Some("b")]
        ))?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);

        let key = ColumnOrdering::asc_nulls_first("value".into());
        let mut training = dataset.scan();
        training.with_row_address().target_parallelism(8);
        training.order_by_for_index_training(key.clone())?;
        training.project_with_transform(&[("value", "value")])?;
        let plan = training.explain_plan(false).await?;
        assert!(plan.contains("SortExec:"), "{plan}");
        assert!(!plan.contains("Utf8View"), "{plan}");
        assert!(!plan.contains("RepartitionExec"), "{plan}");

        let mut scan = dataset.scan();
        scan.with_row_address().target_parallelism(8);
        scan.order_by(Some(vec![key]))?;
        let plan = scan.explain_plan(false).await?;
        assert!(plan.contains("AS Utf8View"), "{plan}");
        assert_eq!(
            scan.try_into_batch().await?,
            training.try_into_batch().await?
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_output_limit_with_offset() -> Result<()> {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        let mut scan = test_ds.dataset.scan();
        scan.filter("i >= 0")?;
        for inner in [None, Some(1)] {
            scan.limit(inner, Some(1))?;
            let expected = scan.try_into_batch().await?;
            let batches: Vec<_> = scan
                .try_into_stream_with_output_limit(Some(usize::MAX))
                .await?
                .try_collect()
                .await?;
            assert_eq!(concat_batches(&expected.schema(), &batches)?, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_stable_row_id_limit_pushdown_with_deletions() -> Result<()> {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true).await?;
        let mut dataset = test_ds.dataset;

        assert_scan_slice_matches(&dataset, None, 19, 2).await?;
        let mut scan = dataset.scan();
        scan.limit(Some(2), Some(19))?;
        let scan_range_plan = scan
            .plan_scan_range(&ExprFilterPlan::default())
            .await?
            .expect("scan range");
        assert_eq!(scan_range_plan.range, 19..21);

        dataset
            .delete("i IN (0, 20, 25, 198, 200, 205, 399)")
            .await?;

        // Deletions before OFFSET, within the boundary fragment, at the LIMIT endpoint,
        // and a LIMIT spanning fragments all match full-scan slice semantics.
        for (offset, limit) in [
            (0, 10),
            (19, 2),
            (20, 10),
            (190, 20),
            (196, 10),
            (200, 10),
            (390, 10),
            (500, 10),
            (196, 0),
        ] {
            assert_scan_slice_matches(&dataset, None, offset, limit).await?;
        }

        // Fragment 0 has 196 visible rows, so an offset on that exact boundary can
        // discard it and express the remaining range relative to fragment 1.
        let mut scan = dataset.scan();
        scan.limit(Some(10), Some(196))?;
        let scan_range_plan = scan
            .plan_scan_range(&ExprFilterPlan::default())
            .await?
            .expect("scan range");
        assert_eq!(scan_range_plan.range, 0..10);
        let plan = scan.create_plan().await?;
        let filtered = find_filtered_read(plan.as_ref()).expect("filtered read");
        let selected = filtered
            .options()
            .fragments
            .as_ref()
            .expect("pruned fragments");
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].id, 1);

        // Explicit fragment subsets and order define scan order; stable row IDs need not be
        // contiguous or increasing.
        let fragments = dataset.fragments().as_ref().clone();
        assert_scan_slice_matches(&dataset, Some(&fragments[1..]), 10, 10).await?;
        let reversed = vec![fragments[1].clone(), fragments[0].clone()];
        assert_scan_slice_matches(&dataset, Some(&reversed), 197, 10).await?;
        let mut reversed_scan = dataset.scan();
        reversed_scan.with_fragments(reversed);
        reversed_scan.limit(Some(10), Some(197))?;
        let reversed_plan = reversed_scan.create_plan().await?;
        let filtered = find_filtered_read(reversed_plan.as_ref()).expect("filtered read");
        let selected = filtered
            .options()
            .fragments
            .as_ref()
            .expect("pruned fragments");
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].id, 0);

        // A zero-live-row fragment does not consume visible ordinals and can be pruned.
        let mut fully_deleted = fragments[0].clone();
        let physical_rows = fully_deleted.physical_rows;
        fully_deleted
            .deletion_file
            .as_mut()
            .expect("deletion file")
            .num_deleted_rows = physical_rows;
        let mut fully_deleted_scan = dataset.scan();
        fully_deleted_scan.with_fragments(vec![fully_deleted, fragments[1].clone()]);
        fully_deleted_scan.limit(Some(10), Some(0))?;
        let fully_deleted_plan = fully_deleted_scan
            .plan_scan_range(&ExprFilterPlan::default())
            .await?
            .expect("scan range");
        assert_eq!(fully_deleted_plan.range, 0..10);
        assert_eq!(
            fully_deleted_plan.fragments.expect("pruned fragments")[0].id,
            1
        );

        // Unknown or inconsistent metadata conservatively preserves the fallback.
        let mut unknown_count = dataset.fragments()[0].clone();
        unknown_count
            .deletion_file
            .as_mut()
            .expect("deletion file")
            .num_deleted_rows = None;
        let mut unknown_scan = dataset.scan();
        unknown_scan.with_fragments(vec![unknown_count]);
        unknown_scan.limit(Some(10), Some(1))?;
        assert!(
            unknown_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );

        let mut missing_physical_rows = dataset.fragments()[0].clone();
        missing_physical_rows.physical_rows = None;
        let mut missing_rows_scan = dataset.scan();
        missing_rows_scan.with_fragments(vec![missing_physical_rows]);
        missing_rows_scan.limit(Some(10), Some(1))?;
        assert!(
            missing_rows_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );

        let mut invalid_deleted_rows = dataset.fragments()[0].clone();
        let physical_rows = invalid_deleted_rows.physical_rows.expect("physical rows");
        invalid_deleted_rows
            .deletion_file
            .as_mut()
            .expect("deletion file")
            .num_deleted_rows = physical_rows.checked_add(1);
        let mut invalid_rows_scan = dataset.scan();
        invalid_rows_scan.with_fragments(vec![invalid_deleted_rows]);
        invalid_rows_scan.limit(Some(10), Some(1))?;
        assert!(
            invalid_rows_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );

        let mut include_deleted_scan = dataset.scan();
        include_deleted_scan.with_row_id().include_deleted_rows();
        include_deleted_scan.limit(Some(10), Some(1))?;
        assert!(
            include_deleted_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );

        let mut untrusted_dataset = dataset.clone();
        Arc::make_mut(&mut untrusted_dataset.manifest).writer_version = None;
        let mut untrusted_scan = untrusted_dataset.scan();
        untrusted_scan.limit(Some(10), Some(1))?;
        assert!(
            untrusted_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );

        let legacy_test_ds = TestVectorDataset::new(LanceFileVersion::Legacy, true).await?;
        let mut legacy_dataset = legacy_test_ds.dataset;
        legacy_dataset.delete("i = 0").await?;
        let mut legacy_scan = legacy_dataset.scan();
        legacy_scan.limit(Some(10), Some(1))?;
        assert!(
            legacy_scan
                .plan_scan_range(&ExprFilterPlan::default())
                .await?
                .is_none()
        );
        assert_scan_slice_matches(&legacy_dataset, None, 1, 10).await?;

        Ok(())
    }

    async fn write_scalar_page_fixture(uri: &str) -> Result<Dataset> {
        Dataset::write(
            gen_batch()
                .col("idx", array::step::<Int32Type>())
                .col("payload", array::cycle_utf8_literals(&["a", "b", "c"]))
                .into_reader_rows(RowCount::from(10), BatchCount::from(4)),
            uri,
            Some(WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids: true,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
    }

    #[rstest]
    #[case::deleted(false, false)]
    #[case::reversed_scope(true, false)]
    #[case::compacted_and_reopened(false, true)]
    #[tokio::test]
    async fn test_native_stable_scalar_index_page(
        #[case] reverse_fragments: bool,
        #[case] compact: bool,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = write_scalar_page_fixture(dir.as_str()).await?;
        if !compact {
            dataset
                .create_index(
                    &["idx"],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await?;
        }
        dataset.delete("idx IN (0, 8, 10, 18, 20, 30, 35)").await?;
        if compact {
            let metrics = compact_files(
                &mut dataset,
                CompactionOptions {
                    // Two groups of source fragments each have at least 16 live rows.
                    target_rows_per_fragment: 16,
                    ..Default::default()
                },
                None,
            )
            .await?;
            assert!(metrics.fragments_removed > 0);
            dataset
                .create_index(
                    &["idx"],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await?;
            dataset = Dataset::open(dir.as_str()).await?;
        }
        assert!(dataset.fragments().len() > 1);
        let mut scan = dataset.scan();
        scan.filter("idx < 38")?.with_row_id().with_row_address();
        if reverse_fragments {
            let reversed = dataset.fragments().iter().rev().cloned().collect();
            scan.with_fragments(reversed);
        }
        let full = scan
            .clone()
            .use_scalar_index(false)
            .try_into_batch()
            .await?;
        let expected = full.slice(13, 7);
        scan.limit(Some(7), Some(13))?;

        let plan = scan.create_native_plan().await?;
        let read = find_filtered_read(plan.as_ref()).expect("native scalar read");
        assert_eq!(read.options().scan_range_after_filter, Some(13..20));
        let selected = read
            .get_or_create_plan(Arc::new(TaskContext::default()))
            .await?;
        assert_eq!(selected.scan_range_after_filter, None);
        let expected_rows = RowAddrTreeMap::from_iter(
            expected[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        );
        assert_eq!(expected_rows.iter().count(), 2);
        assert_eq!(selected.rows, expected_rows);
        assert_eq!(scan.try_into_batch().await?, expected);
        Ok(())
    }

    #[tokio::test]
    async fn test_native_stable_scalar_index_page_boundaries() -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = write_scalar_page_fixture(dir.as_str()).await?;
        dataset
            .create_index(
                &["idx"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await?;
        let mut scan = dataset.scan();
        scan.filter("idx < 38")?.with_row_id().with_row_address();
        let full = scan
            .clone()
            .use_scalar_index(false)
            .try_into_batch()
            .await?;
        scan.limit(Some(5), Some(2))?;

        let session = SessionContext::new().state();
        for plan in [
            scan.create_plan().await?,
            scan.create_plan_with_session(&session).await?,
        ] {
            let read = find_filtered_read(plan.as_ref()).expect("exported scalar read");
            assert!(read.index_input().is_some());
            assert_eq!(read.options().scan_range_after_filter, None);
        }

        for (skip, limit, expected_len) in [(0, 2, 2), (4, 2, 1)] {
            let native = scan.create_native_plan().await?;
            let nested = Arc::new(GlobalLimitExec::new(native, skip, Some(limit)));
            let plan = LimitPushdown::new().optimize(nested, &ConfigOptions::default())?;
            let schema = plan.schema();
            let batches =
                datafusion::physical_plan::collect(plan, Arc::new(TaskContext::default())).await?;
            assert_eq!(
                concat_batches(&schema, &batches)?,
                full.slice(2 + skip, expected_len)
            );
        }

        let plan = scan.create_plan().await?;
        let read = find_filtered_read(plan.as_ref()).expect("exported scalar read");
        let one_row = full[ROW_ADDR].as_primitive::<UInt64Type>().value(20);
        let precomputed = FilteredReadExec::try_new(
            read.dataset().clone(),
            read.options().clone(),
            read.index_input().cloned(),
        )?
        .with_plan(FilteredReadPlan {
            rows: RowAddrTreeMap::from_iter([one_row]),
            filters: Default::default(),
            scan_range_after_filter: None,
        })
        .await?;
        assert!(precomputed.with_native_scalar_index_range(0..1)?.is_none());

        let mut duplicate = scan.clone();
        let first = &dataset.fragments()[0];
        duplicate.with_fragments(vec![first.clone(), first.clone()]);
        duplicate.limit(Some(3), Some(8))?;
        let expected = duplicate
            .clone()
            .limit(None, None)?
            .use_scalar_index(false)
            .try_into_batch()
            .await?;
        let plan = duplicate.create_native_plan().await?;
        assert_eq!(
            find_filtered_read(plan.as_ref())
                .unwrap()
                .options()
                .scan_range_after_filter,
            None
        );
        assert_eq!(duplicate.try_into_batch().await?, expected.slice(8, 3));

        let mut logical_mask = scan.clone();
        logical_mask
            .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(17..26)));
        let mut physical_mask = scan.clone();
        physical_mask.with_physical_row_addr_prefilter(RowAddrTreeMap::from_iter([one_row]));
        let mut refine = scan.clone();
        refine.filter("idx < 38 AND payload = 'b'")?;
        for fallback in [logical_mask, physical_mask, refine] {
            let plan = fallback.create_native_plan().await?;
            assert_eq!(
                find_filtered_read(plan.as_ref())
                    .unwrap()
                    .options()
                    .scan_range_after_filter,
                None
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_native_stable_scalar_index_page_with_uncovered_prefix() -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = write_scalar_page_fixture(dir.as_str()).await?;
        dataset
            .create_index(
                &["idx"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await?;
        let appended = arrow_array::record_batch!(
            ("idx", Int32, [-4, -3, -2, -1]),
            ("payload", Utf8, ["a", "b", "a", "b"])
        )?;
        dataset
            .append(
                RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
                None,
            )
            .await?;

        let mut scan = dataset.scan();
        scan.with_fragments(dataset.fragments().iter().rev().cloned().collect());
        scan.filter("idx < 38")?.with_row_id();
        let full = scan
            .clone()
            .use_scalar_index(false)
            .try_into_batch()
            .await?;
        scan.limit(Some(4), Some(2))?;
        let plan = scan.create_native_plan().await?;
        // The uncovered fragment defers `payload` to a take above the paged index read.
        let take = find_filtered_read(plan.as_ref()).expect("payload take");
        let read = find_filtered_read(take.children()[0].as_ref()).expect("native scalar read");
        let selected = read
            .get_or_create_plan(Arc::new(TaskContext::default()))
            .await?;
        assert_eq!(selected.scan_range_after_filter, Some(2..6));
        assert_eq!(scan.try_into_batch().await?, full.slice(2, 4));
        Ok(())
    }

    #[tokio::test]
    async fn require_full_scalar_index_checks_selected_fragments_before_reading() -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = write_scalar_page_fixture(dir.as_str()).await?;
        dataset
            .create_index(
                &["idx"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await?;
        let stale = dataset.fragments()[0].clone();
        dataset.delete("idx = 1").await?;
        let appended = arrow_array::record_batch!(("idx", Int32, [40]), ("payload", Utf8, ["d"]))?;
        dataset
            .append(
                RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
                None,
            )
            .await?;
        let tracker = Arc::new(IOTracker::default());
        let dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await?;
        let mut scan = dataset.scan();
        scan.filter("idx >= 0")?
            .scalar_index_policy(ScalarIndexPolicy::RequireFull);
        scan.limit(Some(1), None)?;
        let error = scan.try_into_stream().await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("4 of 5 fragments"), "{error}");
        let stats = tracker.incremental_stats();
        for file in dataset.fragments().iter().flat_map(|f| &f.files) {
            assert!(
                !stats
                    .requests
                    .iter()
                    .any(|r| r.path.as_ref().ends_with(&file.path))
            );
        }

        scan.with_fragments(vec![]);
        assert_eq!(scan.try_into_batch().await?.num_rows(), 0);

        scan.with_fragments(vec![stale]);
        let error = scan.create_plan().await.unwrap_err();
        assert!(error.to_string().contains("scan snapshot"), "{error}");
        scan.with_fragments(dataset.fragments()[..2].to_vec());
        scan.limit(None, None)?;
        assert!(scan.explain_plan(false).await?.contains("ScalarIndexQuery"));
        let result = scan.try_into_batch().await?;
        assert_eq!(result.num_rows(), 19);
        scan.scalar_index_policy(ScalarIndexPolicy::Auto)
            .use_scalar_index(false);
        assert_eq!(result, scan.try_into_batch().await?);
        Ok(())
    }

    #[rstest]
    #[case::missing("payload = 'a'", "exact scalar index query", |_: &mut Scanner| {})]
    #[case::residual("idx > 1 AND payload = 'a'", "exact scalar index query", |_: &mut Scanner| {})]
    #[case::disabled("idx > 1", "use_scalar_index=false", |s: &mut Scanner| { s.use_scalar_index(false); })]
    #[case::fast("idx > 1", "fast_search", |s: &mut Scanner| { s.fast_search(); })]
    #[case::ignored("idx > 1", "exact scalar index query", |s: &mut Scanner| { s.with_ignored_scalar_indices(["idx_btree"]); })]
    #[tokio::test]
    async fn require_full_scalar_index_refuses_fallback(
        #[case] predicate: &str,
        #[case] reason: &str,
        #[case] configure: fn(&mut Scanner),
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let mut dataset = write_scalar_page_fixture(dir.as_str()).await?;
        dataset
            .create_index(
                &["idx"],
                IndexType::BTree,
                Some("idx_btree".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await?;
        let mut scan = dataset.scan();
        scan.filter(predicate)?
            .scalar_index_policy(ScalarIndexPolicy::RequireFull);
        configure(&mut scan);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(reason), "{error}");
        Ok(())
    }

    #[tokio::test]
    async fn require_full_vector_index_checks_selected_fragments() -> Result<()> {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        let query_vector = arrow_array::Float32Array::from(vec![0.0; 32]);
        let mut scan = test_ds.dataset.scan();
        scan.nearest("vec", &query_vector, 10)?
            .search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("0 of 2 fragments"), "{error}");

        test_ds.make_vector_index().await?;
        test_ds.append_new_data().await?;
        let mut scan = test_ds.dataset.scan();
        scan.nearest("vec", &query_vector, 10)?
            .search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("2 of 3 fragments"), "{error}");

        scan.search_index_policy(SearchIndexPolicy::Auto);
        assert_eq!(scan.try_into_batch().await?.num_rows(), 10);

        scan.with_fragments(test_ds.dataset.fragments()[..2].to_vec())
            .search_index_policy(SearchIndexPolicy::RequireFull)
            .refine(2);
        let required = scan.try_into_batch().await?;
        assert_eq!(required.num_rows(), 10);
        scan.search_index_policy(SearchIndexPolicy::Auto);
        assert_eq!(required, scan.try_into_batch().await?);

        scan.with_fragments(vec![])
            .search_index_policy(SearchIndexPolicy::RequireFull);
        assert_eq!(scan.try_into_batch().await?.num_rows(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn require_full_vector_rejects_stale_overlay_rows() -> Result<()> {
        let dataset =
            crate::dataset::tests::create_vector_overlay_dataset(true, MaskDomain::RowAddress)
                .await;
        let query_vector = arrow_array::Float32Array::from(vec![1.0; 8]);
        let mut scan = dataset.scan();
        scan.nearest("vec", &query_vector, 3)?;
        assert_eq!(scan.try_into_batch().await?.num_rows(), 3);

        scan.search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("cannot replay stale vector index rows"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn require_full_vector_preserves_segment_only_search() -> Result<()> {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        test_ds.make_vector_index().await?;
        let segment = test_ds.dataset.load_indices().await?[0].uuid;
        test_ds.append_new_data().await?;

        let mut scan = test_ds.dataset.scan();
        scan.nearest("vec", &arrow_array::Float32Array::from(vec![0.0; 32]), 10)?
            .with_index_segments(vec![segment])?
            .search_index_policy(SearchIndexPolicy::RequireFull);
        assert_eq!(scan.try_into_batch().await?.num_rows(), 10);
        Ok(())
    }

    #[tokio::test]
    async fn require_full_coverage_rejects_unknown() -> Result<()> {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        let mut scan = test_ds.dataset.scan();
        scan.search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan
            .check_full_search_coverage("vector", "vec", 2, 0, false, true)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("unknown fragment or overlay coverage")
        );
        Ok(())
    }

    #[tokio::test]
    async fn require_full_fts_index_checks_selected_fragments() -> Result<()> {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        let mut scan = test_ds.dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new_query(
            MatchQuery::new("s".into())
                .with_column(Some("s".into()))
                .into(),
        ))?
        .search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("0 of 2 fragments"), "{error}");

        test_ds.make_fts_index().await?;
        test_ds.append_new_data().await?;
        let unindexed_files = test_ds.dataset.fragments()[2]
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        let tracker = Arc::new(IOTracker::default());
        let dataset = DatasetBuilder::from_uri(test_ds.tmp_dir.as_str())
            .with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await?;
        let match_query = FullTextSearchQuery::new_query(
            MatchQuery::new("s".into())
                .with_column(Some("s".into()))
                .into(),
        );
        let phrase_query = FullTextSearchQuery::new_query(
            PhraseQuery::new("s 0".into())
                .with_column(Some("s".into()))
                .into(),
        );
        let boolean_query = FullTextSearchQuery::new_query(
            BooleanQuery::new([(
                Occur::Must,
                MatchQuery::new("s".into())
                    .with_column(Some("s".into()))
                    .into(),
            )])
            .into(),
        );
        for query in [match_query, phrase_query, boolean_query] {
            let mut scan = dataset.scan();
            scan.full_text_search(query.clone())?
                .search_index_policy(SearchIndexPolicy::RequireFull);
            let error = scan.create_plan().await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("2 of 3 fragments"), "{error}");

            scan.with_fragments(dataset.fragments()[..2].to_vec());
            let required = scan.try_into_batch().await?;
            assert!(required.num_rows() > 0);
            let stats = tracker.incremental_stats();
            for path in &unindexed_files {
                assert!(
                    !stats
                        .requests
                        .iter()
                        .any(|request| request.path.as_ref().ends_with(path)),
                    "selected-scope FTS read unindexed fragment file {path}"
                );
            }
            scan.search_index_policy(SearchIndexPolicy::Auto);
            assert_eq!(required.num_rows(), scan.try_into_batch().await?.num_rows());
            tracker.incremental_stats();
        }

        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("s".into()))?
            .with_fragments(vec![])
            .search_index_policy(SearchIndexPolicy::RequireFull);
        assert_eq!(scan.try_into_batch().await?.num_rows(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn require_full_fts_rejects_stale_overlay_rows() -> Result<()> {
        let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        test_ds.make_fts_index().await?;
        let text_field = test_ds.dataset.schema().field_id("s")?;
        let dataset = commit_overlay(
            test_ds.dataset.clone(),
            "require_full_fts_stale",
            0,
            &[text_field],
            OverlayCoverage::dense([0].into_iter().collect()),
            vec![Arc::new(arrow_array::StringArray::from(vec!["s-overlay"]))],
        )
        .await;

        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("s".into()))?;
        assert!(scan.try_into_batch().await?.num_rows() > 0);

        scan.search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.create_plan().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("cannot replay stale full-text index rows"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn require_full_search_rejects_incompatible_options() -> Result<()> {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false).await?;
        let mut scan = test_ds.dataset.scan();
        scan.search_index_policy(SearchIndexPolicy::RequireFull);
        let error = scan.validate_options().unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("requires nearest"), "{error}");

        type ConfigureScan = fn(&mut Scanner);
        let cases: [(&str, ConfigureScan); 5] = [
            ("fast_search", |scan| {
                scan.fast_search();
            }),
            ("use_index=false", |scan| {
                scan.use_index(false);
            }),
            ("pagination", |scan| {
                scan.paginate(crate::dataset::scanner::PageRequest::new(
                    std::num::NonZeroUsize::MIN,
                ));
            }),
            ("include_deleted_rows", |scan| {
                scan.include_deleted_rows();
            }),
            ("query filter", |scan| {
                scan.filter_query(QueryFilter::Fts(FullTextSearchQuery::new("s".into())))
                    .unwrap();
            }),
        ];
        for (option, configure) in cases {
            let mut scan = test_ds.dataset.scan();
            scan.nearest("vec", &arrow_array::Float32Array::from(vec![0.0; 32]), 10)?
                .search_index_policy(SearchIndexPolicy::RequireFull);
            configure(&mut scan);
            let error = scan.validate_options().unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(option), "{error}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_search_effort_validation_after_probe_setters() {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
            .await
            .unwrap();
        let mut scan = test_ds.dataset.scan();
        let error = scan.search_effort(0.75).err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("requires nearest"));
        let (queries, _) = batch_knn_two_queries();
        scan.nearest("vec", &queries, 2).unwrap();
        scan.search_effort(0.75).unwrap();
        let error = scan.search_effort(f64::NAN).err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("must be finite"));
        assert_eq!(scan.nearest.as_ref().unwrap().search_effort, 0.75);
        scan.nprobes(2);
        scan.validate_options().unwrap();
        assert_eq!(scan.nearest.as_ref().unwrap().minimum_nprobes, 1);
        assert_eq!(scan.nearest.as_ref().unwrap().maximum_nprobes, None);
        scan.search_effort(0.5).unwrap();
        scan.validate_options().unwrap();
        scan.search_effort(1.0).unwrap();
        assert_eq!(scan.nearest.as_ref().unwrap().search_effort, 1.0);
    }

    #[tokio::test]
    async fn test_late_materialize_list_as_unit() {
        // A list's `item` child is narrow, so deciding per field kept it eager and pulled the
        // whole list back in.  A list must be deferred together with its children.
        let struct_fields = Fields::from(vec![
            ArrowField::new("count", DataType::Int32, true),
            ArrowField::new(
                "tokens",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
                true,
            ),
        ]);
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .col("toks", array::rand_list(&DataType::Int32, false))
            .col("st", array::rand_struct(struct_fields))
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        let dataset = Arc::new(Dataset::write(data, "memory://test", None).await.unwrap());
        let scanner = dataset.scan();
        let planner = Planner::new(Arc::new(dataset.schema().into()));
        let eager = |filter: &str, project: [&str; 1]| {
            let filter_plan =
                ExprFilterPlan::new_refine_only(planner.parse_filter(filter).unwrap());
            let desired = dataset
                .empty_projection()
                .union_columns(project, OnMissing::Error)
                .unwrap();
            scanner
                .calc_eager_projection(&filter_plan, &desired)
                .unwrap()
                .to_bare_schema()
        };

        // Top-level list: only the narrow filter column is read eagerly
        let schema = eager("i > 5", ["toks"]);
        assert!(schema.field("i").is_some(), "{schema:?}");
        assert!(schema.field("toks").is_none(), "{schema:?}");

        // List nested in a struct: the narrow sibling is still read eagerly
        let schema = eager("st.count IS NOT NULL", ["st.tokens"]);
        let eager_children = schema.field("st").map(|st| {
            st.children
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>()
        });
        assert_eq!(eager_children, Some(vec!["count"]), "{schema:?}");
    }

    /// A rebuilt read keeps the width an earlier scan measured. `with_fetch` and
    /// `with_new_children` both re-derive the node through `try_new`, which seeds
    /// the width from the schema alone, so a limit pushed down would otherwise
    /// hand back `Absent` despite a warm cache.
    #[tokio::test]
    async fn a_rebuilt_read_keeps_its_measured_width() {
        use datafusion::common::stats::Precision;
        use datafusion::physical_plan::ExecutionPlan;
        use futures::TryStreamExt;
        use lance_core::utils::tempfile::TempStrDir;

        use crate::io::exec::filtered_read::FilteredReadExec;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let written = lance_datagen::gen_batch()
            .col("name", array::cycle_utf8_literals(&["alpha", "bb", "c"]))
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(256),
            )
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(written.uri())
            .with_session(written.session())
            .load()
            .await
            .unwrap();

        // Warm the cache.
        dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let plan = dataset.scan().create_plan().await.unwrap();
        let read = find_read(plan.as_ref()).expect("a filtered read");
        let before = StatisticsContext::new()
            .compute(read, &StatisticsArgs::new())
            .unwrap()
            .total_byte_size;
        assert!(
            matches!(before, Precision::Inexact(n) if n > 0),
            "the warm cache must give the read a width, got {before:?}"
        );

        let rebuilt = read
            .with_fetch(Some(10))
            .expect("the read accepts a pushed-down limit");
        let after = StatisticsContext::new()
            .compute(rebuilt.as_ref(), &StatisticsArgs::new())
            .unwrap()
            .total_byte_size;
        assert!(
            matches!(after, Precision::Inexact(n) if n > 0),
            "a rebuilt read must keep the measured width, got {after:?}"
        );

        fn find_read(plan: &dyn ExecutionPlan) -> Option<&FilteredReadExec> {
            if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
                return Some(read);
            }
            plan.children()
                .into_iter()
                .find_map(|child| find_read(child.as_ref()))
        }
    }

    /// A filtered or row-selected read sees a subset of the rows, not the column.
    /// If it publishes a width, the next full scan inherits it: here ten narrow
    /// rows would speak for ninety 4 KB ones, under-reporting by two orders of
    /// magnitude and inviting DataFusion to collect the larger side.
    #[rstest::rstest]
    #[case::sql_filter(|scan: &mut Scanner, _: &Dataset| {
        scan.filter("id < 10").unwrap();
    })]
    #[case::physical_rows(|scan: &mut Scanner, dataset: &Dataset| {
        let fragment_id = dataset.get_fragments()[0].id() as u32;
        let start = u64::from(lance_core::utils::address::RowAddress::new_from_parts(
            fragment_id,
            0,
        ));
        let end = u64::from(lance_core::utils::address::RowAddress::new_from_parts(
            fragment_id,
            10,
        ));
        scan.with_physical_row_addr_prefilter(lance_select::RowAddrTreeMap::from_iter(start..end));
    })]
    #[tokio::test]
    async fn a_restricted_read_does_not_publish_a_width_for_the_column(
        #[case] restrict: fn(&mut Scanner, &Dataset),
    ) {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::utils::tempfile::TempStrDir;

        let tmp = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let wide = "x".repeat(4_096);
        let names: Vec<&str> = (0..100)
            .map(|i| if i < 10 { "a" } else { wide.as_str() })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(StringArray::from(names)),
            ],
        )
        .unwrap();
        let actual = batch.get_array_memory_size();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let written = Dataset::write(
            reader,
            tmp.as_str(),
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 10,
                max_rows_per_group: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dataset = DatasetBuilder::from_uri(written.uri())
            .with_session(written.session())
            .load()
            .await
            .unwrap();

        let full_plan_size = async || {
            let plan = dataset.scan().create_plan().await.unwrap();
            StatisticsContext::new()
                .compute(plan.as_ref(), &StatisticsArgs::new())
                .unwrap()
                .total_byte_size
        };
        let before = full_plan_size().await;

        // Read only the ten narrow rows.
        let mut restricted = dataset.scan();
        restrict(&mut restricted, &dataset);
        assert_eq!(restricted.try_into_batch().await.unwrap().num_rows(), 10);

        assert_eq!(
            full_plan_size().await,
            before,
            "a restricted read measured 10 narrow rows of a column whose 100 rows \
             occupy {actual} bytes; publishing that as the column's width would \
             under-report a later full scan by two orders of magnitude"
        );
    }

    /// Asserts `Absent` before the measuring scan as well as a size after it: the
    /// second half alone would pass against a post-pass that never ran.
    #[tokio::test]
    async fn a_plan_reports_a_byte_size_once_an_earlier_scan_measured_it() {
        use datafusion::common::stats::Precision;
        use futures::TryStreamExt;
        use lance_core::utils::tempfile::TempStrDir;

        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let written = lance_datagen::gen_batch()
            .col("name", array::cycle_utf8_literals(&["alpha", "bb", "c"]))
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(256),
            )
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(written.uri())
            .with_session(written.session())
            .load()
            .await
            .unwrap();

        let byte_size = async || {
            let plan = dataset.scan().create_plan().await.unwrap();
            StatisticsContext::new()
                .compute(plan.as_ref(), &StatisticsArgs::new())
                .unwrap()
                .total_byte_size
        };

        // Nothing has measured the string column yet, so it reports the decoder's
        // seed: 64 bytes a value against the 1-5 these actually hold.
        let Precision::Inexact(seeded) = byte_size().await else {
            panic!("an unmeasured string column still reports the seed");
        };

        let scanned: usize = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(|batch| batch.num_rows())
            .sum();
        assert_eq!(scanned, 256, "fixture no longer emits what it claims");

        let after = byte_size().await;
        let Precision::Inexact(measured) = after else {
            panic!("expected a measured byte size, got {after:?}");
        };
        assert!(measured > 0, "256 rows of text cannot cost nothing");
        assert!(
            measured < seeded,
            "the measurement must replace the seed, not sit beside it: \
             seeded={seeded}, measured={measured}"
        );
    }

    /// A dataset dropped and recreated at the same URI restarts its version
    /// history at 1. A long-lived session must not answer the new dataset's
    /// version-1 lookups with the previous generation's measured width.
    #[tokio::test]
    async fn a_recreated_dataset_does_not_inherit_measured_widths() {
        use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
        use futures::TryStreamExt;
        use lance_core::utils::tempfile::TempStrDir;

        use crate::dataset::WriteParams;
        use crate::dataset::builder::DatasetBuilder;
        use crate::io::exec::column_width;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let uri = tmp.as_str().to_string();
        let first = lance_datagen::gen_batch()
            .col("name", array::cycle_utf8_literals(&["a"]))
            .into_dataset(&uri, FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();
        let session = first.session();
        let narrow = DatasetBuilder::from_uri(&uri)
            .with_session(session.clone())
            .load()
            .await
            .unwrap();
        let narrow_schema: ArrowSchema = narrow.schema().into();
        let name = narrow_schema.field_with_name("name").unwrap().clone();

        narrow
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let narrow_width = column_width::resolve(
            &narrow.table_state.metadata_cache,
            narrow.version().version,
            narrow.table_state.manifest_location.e_tag.as_deref(),
            [&name].into_iter(),
        )
        .await
        .get(&name)
        .expect("the first scan must measure a width");
        assert!(
            narrow_width < 100.0,
            "fixture stopped being narrow: {narrow_width} bytes per row"
        );

        std::fs::remove_dir_all(&uri).unwrap();
        let wide_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "name",
            DataType::Utf8,
            false,
        )]));
        let wide_value = "x".repeat(4_096);
        let batch = RecordBatch::try_new(
            wide_schema.clone(),
            vec![Arc::new(StringArray::from(vec![wide_value.as_str(); 100]))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], wide_schema),
            &uri,
            Some(WriteParams {
                enable_v2_manifest_paths: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let wide = DatasetBuilder::from_uri(&uri)
            .with_session(session)
            .load()
            .await
            .unwrap();
        assert_eq!(wide.version().version, narrow.version().version);
        assert_ne!(
            wide.table_state.manifest_location.e_tag,
            narrow.table_state.manifest_location.e_tag
        );
        assert_eq!(
            column_width::resolve(
                &wide.table_state.metadata_cache,
                wide.version().version,
                wide.table_state.manifest_location.e_tag.as_deref(),
                [&name].into_iter(),
            )
            .await
            .get(&name),
            None,
            "the recreated generation must not inherit the old measured width"
        );

        wide.scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let wide_width = column_width::resolve(
            &wide.table_state.metadata_cache,
            wide.version().version,
            wide.table_state.manifest_location.e_tag.as_deref(),
            [&name].into_iter(),
        )
        .await
        .get(&name)
        .expect("the recreated dataset must measure its own width");
        assert!(
            wide_width > 1_000.0,
            "the recreated dataset's 4 KB values must measure as wide, got {wide_width}"
        );
    }
    #[rstest]
    #[case::covered(vec![1], false, "i >= 5", false, true)]
    #[case::hybrid(vec![1, 2], false, "i >= 5", false, true)]
    #[case::missing(vec![2], false, "i >= 5", false, true)]
    #[case::fast_hybrid(vec![1, 2], true, "i >= 5", false, true)]
    #[case::fast_missing(vec![2], true, "i >= 5", false, true)]
    #[case::empty(vec![], false, "i >= 5", false, true)]
    #[case::duplicates(vec![1, 1], false, "i >= 5", false, true)]
    #[case::reordered(vec![2, 1], false, "i >= 5", false, true)]
    #[case::all_covered(vec![0, 1], false, "i >= 5", false, true)]
    #[case::all_fragments(vec![0, 1, 2], false, "i >= 5", false, true)]
    #[case::negation(vec![1, 2], false, "NOT (i < 5)", false, true)]
    #[case::conjunction(vec![1, 2], false, "i >= 5 AND i < 10", false, true)]
    #[case::disjunction(vec![1, 2], false, "i = 6 OR i = 10", true, true)]
    #[case::nulls(vec![1, 2], false, "i IS NULL", false, true)]
    #[case::fast_nulls(vec![1, 2], true, "i IS NULL", false, true)]
    #[case::fast_negation_implicit(vec![0, 1, 2], true, "NOT (i < 5)", false, false)]
    #[case::no_matches(vec![1, 2], false, "i < 0", false, true)]
    #[tokio::test]
    async fn test_hybrid_prefilter_scope_and_io(
        #[values(false, true)] stable_row_ids: bool,
        #[case] selected: Vec<usize>,
        #[case] fast_search: bool,
        #[case] predicate: &str,
        #[case] expect_missing_reads: bool,
        #[case] explicit_fragments: bool,
    ) {
        let data_dir = TempStrDir::default();
        let indexed = arrow_array::record_batch!((
            "i",
            Int32,
            [
                Some(0),
                None,
                Some(2),
                Some(3),
                Some(4),
                None,
                Some(6),
                Some(7)
            ]
        ))
        .unwrap();
        let mut fixture = Dataset::write(
            RecordBatchIterator::new(vec![Ok(indexed.clone())], indexed.schema()),
            data_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // One scalar segment spans both fragments: pruning alone cannot enforce scope.
        fixture
            .create_index(
                &["i"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let missing =
            arrow_array::record_batch!(("i", Int32, [Some(8), None, Some(10), Some(11)])).unwrap();
        fixture
            .append(
                RecordBatchIterator::new(vec![Ok(missing.clone())], missing.schema()),
                None,
            )
            .await
            .unwrap();
        let tracker = Arc::new(IOTracker::default());
        let dataset = crate::dataset::builder::DatasetBuilder::from_uri(data_dir.as_str())
            .with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let fragments = dataset.fragments();
        let mut scanner = dataset.scan();
        if explicit_fragments {
            scanner.with_fragments(selected.iter().map(|id| fragments[*id].clone()).collect());
        }
        if fast_search {
            scanner.fast_search();
        }
        scanner.filter(predicate).unwrap();
        let filter = scanner.create_filter_plan(true, None, None).await.unwrap();
        let source = scanner
            .prefilter_source(
                &filter.expr_filter_plan,
                fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
                MaskDomain::RowAddress,
            )
            .await
            .unwrap();
        let plan = match source {
            PreFilterSource::ScalarIndexQuery(plan) | PreFilterSource::FilteredRowIds(plan) => plan,
            PreFilterSource::None => panic!("an exact filter must retain an empty scope"),
        };
        tracker.incremental_stats();
        let batches = plan
            .execute(0, Arc::new(datafusion::execution::TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let stats = tracker.incremental_stats();
        if expect_missing_reads {
            assert!(
                fragments[2].files.iter().any(|file| {
                    stats
                        .requests
                        .iter()
                        .any(|request| request.path.as_ref().ends_with(&file.path))
                }),
                "prefilter must read selected missing fragment 2 during execution: {:?}",
                stats.requests
            );
        }
        for (id, fragment) in fragments.iter().enumerate() {
            if id < 2 || fast_search || !selected.contains(&id) {
                for file in &fragment.files {
                    assert!(
                        !stats
                            .requests
                            .iter()
                            .any(|request| request.path.as_ref().ends_with(&file.path)),
                        "prefilter read covered or excluded data file {}: {:?}",
                        file.path,
                        stats.requests
                    );
                }
            }
        }
        let mut oracle = dataset.scan();
        oracle.with_fragments(
            selected
                .iter()
                .filter(|id| !fast_search || **id < 2)
                .map(|id| fragments[*id].clone())
                .collect(),
        );
        oracle.filter(predicate).unwrap();
        oracle
            .use_scalar_index(false)
            .with_row_id()
            .with_row_address();
        oracle.project::<&str>(&[]).unwrap();
        let oracle = oracle.try_into_batch().await.unwrap();
        let expected_in = |identity: &str| -> BTreeSet<_> {
            oracle[identity]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .collect()
        };
        let expected = expected_in(ROW_ID);
        if plan.schema() == *IndexExprResultWireFormat::ThreeVariant.schema() {
            assert_eq!(batches.len(), 1);
            let (result, coverage) =
                lance_select::IndexExprResult::deserialize(&batches[0]).unwrap();
            assert!(result.is_exact());
            // The source reports its mask in whichever domain it produced it
            // in; the oracle below is in row ids.
            let result = crate::io::exec::scalar_index::finalize_to_row_ids(&dataset, result)
                .await
                .unwrap();
            assert_eq!(
                coverage,
                selected
                    .iter()
                    .filter(|id| !fast_search || **id < 2)
                    .map(|id| *id as u32)
                    .collect()
            );
            assert_eq!(
                result.upper,
                lance_select::RowAddrMask::from_allowed(lance_select::RowAddrTreeMap::from_iter(
                    expected
                ))
            );
        } else {
            // A scanned source identifies rows the way its consumer asked,
            // except without stable row ids, where it keeps `_rowid`.
            let identity = if stable_row_ids { ROW_ADDR } else { ROW_ID };
            assert!(plan.schema().column_with_name(identity).is_some());
            let actual: BTreeSet<_> = batches
                .iter()
                .flat_map(|batch| {
                    batch[identity]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(actual, expected_in(identity));
        }
    }

    fn uncached_filterable_schema(scan: &Scanner) -> ArrowSchema {
        let schema = Projection::full(scan.dataset.clone())
            .with_row_id()
            .with_row_addr()
            .with_row_last_updated_at_version()
            .with_row_created_at_version()
            .to_schema()
            .merge(&ArrowSchema::new(scan.extra_columns(None)))
            .unwrap();
        ArrowSchema::from(&schema)
    }

    #[tokio::test]
    async fn test_filterable_schema_shares_the_table_fields() {
        let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
            .await
            .unwrap();
        let dataset = Arc::new(test_ds.dataset);

        let plain = dataset.scan();
        let schema = plain.filterable_schema_with_fts_granularity(None).unwrap();
        assert_eq!(*schema, uncached_filterable_schema(&plain));

        let mut knn = dataset.scan();
        knn.nearest("vec", &batch_knn_two_queries().0.value(0), 2)
            .unwrap();
        let knn_schema = knn.filterable_schema_with_fts_granularity(None).unwrap();
        assert_eq!(*knn_schema, uncached_filterable_schema(&knn));
        assert!(knn_schema.field_with_name(DIST_COL).is_ok());
        assert!(schema.field_with_name(DIST_COL).is_err());

        // Every scan of the version shares the table's fields.
        let again = dataset
            .scan()
            .filterable_schema_with_fts_granularity(None)
            .unwrap();
        for other in [&again, &knn_schema] {
            assert!(Arc::ptr_eq(&schema.fields()[0], &other.fields()[0]));
        }
    }

    #[tokio::test]
    async fn test_filterable_schema_follows_new_versions() {
        let mut dataset = gen_batch()
            .col("a", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
            .await
            .unwrap();
        let before = Arc::new(dataset.clone())
            .scan()
            .filterable_schema_with_fts_granularity(None)
            .unwrap();

        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("b".into(), "a * 2".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        let mut scan = Arc::new(dataset).scan();
        assert!(before.field_with_name("b").is_err());
        let after = scan.filterable_schema_with_fts_granularity(None).unwrap();
        assert!(after.field_with_name("b").is_ok());
        scan.filter("b = 4").unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
    }

    /// A table recreated at the same URI and version in one session gets its
    /// own filter schema.
    #[tokio::test]
    async fn test_filterable_schema_is_not_shared_with_a_recreated_table() {
        let tmp = TempStrDir::default();
        let uri = tmp.as_str().to_string();
        let first = gen_batch()
            .col("a", array::step::<Int32Type>())
            .into_dataset(&uri, FragmentCount::from(1), FragmentRowCount::from(4))
            .await
            .unwrap();
        let session = first.session();
        let mut warm = Arc::new(first).scan();
        warm.filter("a > 0").unwrap();
        assert_eq!(warm.try_into_batch().await.unwrap().num_rows(), 3);

        std::fs::remove_dir_all(tmp.as_str()).unwrap();
        let batch = gen_batch()
            .col("a", array::step::<Int32Type>())
            .col("b", array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(4))
            .unwrap();
        let schema = batch.schema();
        let params = WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        };
        let recreated = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            Some(params),
        )
        .await
        .unwrap();
        assert_eq!(recreated.version_id(), 1);
        let reopened = DatasetBuilder::from_uri(&uri)
            .with_session(session)
            .load()
            .await
            .unwrap();
        assert!(reopened.schema().field("b").is_some());

        let mut scan = Arc::new(reopened).scan();
        scan.filter("b > 0").unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 3);
    }

    /// A manifest assigned directly, without `set_manifest`, gets its own schema.
    #[tokio::test]
    async fn test_filterable_schema_follows_an_assigned_manifest() {
        let old = Arc::new(
            gen_batch()
                .col("a", array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
                .await
                .unwrap(),
        );
        let new = gen_batch()
            .col("a", array::step::<Int32Type>())
            .col("b", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
            .await
            .unwrap();
        let warm = old
            .scan()
            .filterable_schema_with_fts_granularity(None)
            .unwrap();
        assert!(warm.field_with_name("b").is_err());

        // The clone shares the slot `old` filled.
        let mut assigned = (*old).clone();
        assigned.manifest = new.manifest.clone();
        let schema = Arc::new(assigned)
            .scan()
            .filterable_schema_with_fts_granularity(None)
            .unwrap();
        assert!(schema.field_with_name("b").is_ok());
    }

    #[tokio::test]
    async fn test_filterable_schema_merges_a_colliding_extra_column() {
        let dataset = Arc::new(
            gen_batch()
                .col("a", array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
                .await
                .unwrap(),
        );
        let extra = [ArrowField::new("a", DataType::Int32, true)];
        let expected = Projection::full(dataset.clone())
            .with_row_id()
            .with_row_addr()
            .with_row_last_updated_at_version()
            .with_row_created_at_version()
            .to_schema()
            .merge(&ArrowSchema::new(extra.to_vec()))
            .unwrap();
        assert_eq!(
            *dataset.filterable_schema(&extra).unwrap(),
            ArrowSchema::from(&expected)
        );

        // An incompatible type fails to merge, as before.
        let incompatible = [ArrowField::new("a", DataType::Utf8, true)];
        assert!(dataset.filterable_schema(&incompatible).is_err());
    }

    #[tokio::test]
    async fn test_unfiltered_scan_does_not_build_filterable_schema() {
        let dataset = Arc::new(
            gen_batch()
                .col("a", array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
                .await
                .unwrap(),
        );
        let scan = dataset.scan();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 4);
        assert!(!dataset.filter_schema.is_built());

        let mut filtered = dataset.scan();
        filtered.filter("a > 0").unwrap();
        filtered.try_into_batch().await.unwrap();
        assert!(dataset.filter_schema.is_built());
    }
}

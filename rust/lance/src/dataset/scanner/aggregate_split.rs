// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Distributed aggregation over the same physical slices as ordinary scans.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::functions_aggregate::{
    array_agg::ArrayAgg,
    average::Avg,
    correlation::Correlation,
    count::Count,
    covariance::{CovariancePopulation, CovarianceSample},
    first_last::{FirstValue, LastValue},
    min_max::{Max, Min},
    stddev::{Stddev, StddevPop},
    string_agg::StringAgg,
    sum::Sum,
    variance::{VariancePopulation, VarianceSample},
};
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{Stream, StreamExt};
use lance_datafusion::aggregate::Aggregate;
use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};

use super::plan::PlanTarget;
use super::{DatasetRecordBatchStream, FragmentSlice, IndexSplitPolicy, Scanner, SplitOptions};
use crate::{Error, Result};

/// Coordinator state for a distributed aggregate. See [`Scanner::plan_aggregate_splits`]
/// for an example of dispatching the splits and merging their results.
#[derive(Debug)]
pub struct AggregateSplitPlan {
    splits: Vec<Vec<FragmentSlice>>,
    // Built on an empty input so the coordinator need not plan a data read.
    partial: AggregateExec,
    options: LanceExecutionOptions,
    #[cfg(feature = "substrait")]
    pub(super) partial_state: Option<Box<super::partial_state::PartialAggregateContext>>,
}

impl AggregateSplitPlan {
    /// Each entry is one call to [`Scanner::execute_aggregate_split`].
    /// An empty list still needs [`Self::merge`] for a global aggregate.
    pub fn splits(&self) -> &[Vec<FragmentSlice>] {
        &self.splits
    }

    /// Arrow schema of worker batches. These are opaque DataFusion accumulator
    /// states, only intended for exchange between processes running the same build.
    pub fn partial_schema(&self) -> SchemaRef {
        self.partial.schema()
    }

    /// Combine partial batches in any order, grouping again by the worker keys.
    ///
    /// Supply every batch from every split exactly once, propagating worker errors.
    /// The engine owns scheduling and retries. The schema check detects incompatible
    /// states but cannot identify duplicate batches or different queries with the
    /// same state types. With no splits, pass an empty stream. A global count
    /// is zero, other global aggregates are NULL, and grouping produces no rows.
    ///
    /// See [`Scanner::plan_aggregate_splits`] for a streaming example.
    pub fn merge(
        &self,
        partials: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
    ) -> Result<DatasetRecordBatchStream> {
        let schema = self.partial_schema();
        let input = RecordBatchStreamAdapter::new(
            schema.clone(),
            partials.map(move |batch| {
                let batch = batch?;
                if batch.schema().fields() != schema.fields() {
                    return Err(Error::invalid_input(format!(
                        "aggregate split state schema mismatch: expected {schema}, got {}",
                        batch.schema()
                    ))
                    .into());
                }
                Ok(batch)
            }),
        );
        // Final consumes states (e.g. sum and count for AVG). FILTER expressions
        // have already run against the original rows on each worker.
        let plan = AggregateExec::try_new(
            AggregateMode::Final,
            self.partial.group_expr().as_final(),
            self.partial.aggr_expr().to_vec(),
            vec![None; self.partial.aggr_expr().len()],
            Arc::new(OneShotExec::new(Box::pin(input))),
            self.partial.input_schema(),
        )?;
        Ok(DatasetRecordBatchStream::new(execute_plan(
            Arc::new(plan),
            self.options.clone(),
        )?))
    }
}

impl Scanner {
    /// Plan a distributed [`Self::aggregate`] using the caps and pruning of
    /// [`Self::plan_splits`]. Supports COUNT, SUM, MIN, MAX and AVG with optional
    /// grouping and `DISTINCT`. `COUNT(DISTINCT a, b, ...)` counts unique tuples
    /// in which every argument is non-null. Tuple keys cannot contain Arrow
    /// unions or zero-width fixed-size binary or list types.
    ///
    /// As in a single scan, these functions validate an internal `ORDER BY`
    /// but do not sort their inputs. A null sort key does not exclude a row.
    /// Floating-point sums and means can round differently across splits.
    ///
    /// `VAR_SAMP`, `VAR_POP`, `STDDEV_SAMP` and `STDDEV_POP` exchange fixed-size
    /// states per group, without `DISTINCT` or aggregate `ORDER BY`. Null inputs
    /// are skipped. Like other floating-point aggregates, results may vary slightly
    /// with split boundaries.
    /// `CORR`, `COVAR_SAMP` and `COVAR_POP` follow the same split restrictions
    /// and use only rows where both numeric arguments are non-null.
    /// Correlation is supported only for global aggregates, while covariance
    /// also supports grouping.
    ///
    /// `FIRST_VALUE` and `LAST_VALUE` require an explicit `ORDER BY` and do
    /// not support `DISTINCT`. Workers send the selected value and its sort
    /// keys. Tied rows can win in any order, so include a unique final key
    /// for reproducible results. `IGNORE NULLS` skips null values, not null
    /// sort keys. Sort keys cannot contain Arrow unions. Ordering the whole
    /// scan remains unsupported.
    ///
    /// `ARRAY_AGG` and `STRING_AGG` also require `ORDER BY`. Workers send
    /// values and sort keys so the coordinator can interleave rows from
    /// different splits. Arrays keep nulls unless you specify `IGNORE NULLS`.
    /// Strings skip nulls and use a literal delimiter (null means empty).
    /// With `DISTINCT`, the only sort key must be the value expression.
    /// Memory use can grow with every row in a group.
    ///
    /// Exact `DISTINCT` counts, sums and means exchange sets of values per group
    /// and measure. Split caps do not bound state size or merge memory. Values
    /// are deduplicated after type coercion, as in a single scan. In particular,
    /// `AVG` converts integers to `Float64` first.
    ///
    /// Give each worker the same dataset snapshot, scan options and aggregate.
    /// If you use [a row ID mask](Self::with_row_id_prefilter), supply it to
    /// every worker. Each worker aggregates only masked rows within its slices.
    /// Send its [`Self::execute_aggregate_split`] batches to [`AggregateSplitPlan::merge`].
    /// Only the coordinator needs the plan. This example runs the workers locally.
    ///
    /// ```
    /// # use futures::{stream, StreamExt, TryStreamExt};
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::{AggregateExpr, RowAddrMask, SplitOptions};
    /// use lance::deps::datafusion::functions_aggregate::{
    ///     array_agg::array_agg, average::avg, first_last::last_value,
    /// };
    /// use lance::deps::datafusion::logical_expr::{ExprFunctionExt, col};
    /// # async fn example(dataset: &Dataset, mask: RowAddrMask) -> Result<()> {
    /// let mut scan = dataset.scan();
    /// scan.with_row_id_prefilter(mask);
    /// let order = vec![col("ts").sort(true, false), col("id").sort(true, false)];
    /// scan.filter("price > 0")?.aggregate(AggregateExpr::datafusion(
    ///     vec![col("category")],
    ///     vec![
    ///         last_value(col("price"), order.clone()).alias("last_price"),
    ///         array_agg(col("price")).order_by(order.clone()).build()?.alias("prices"),
    ///         avg(col("price")).order_by(order).build()?.alias("mean"),
    ///     ],
    /// ))?;
    /// let plan = scan.plan_aggregate_splits(&SplitOptions::default()).await?;
    /// let partials = stream::iter(plan.splits().to_vec())
    ///     .then(move |split| {
    ///         let worker = scan.clone();
    ///         async move { worker.execute_aggregate_split(&split).await }
    ///     })
    ///     .try_flatten();
    /// let mut results = plan.merge(partials)?;
    /// while let Some(batch) = results.try_next().await? {
    ///     // Each category appears once across the result batches.
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_aggregate_splits(
        &self,
        options: &SplitOptions,
    ) -> Result<AggregateSplitPlan> {
        self.plan_aggregate_splits_by_index(options, &IndexSplitPolicy::default())
            .await
    }

    /// Plan partial aggregates with separate split sizes for indexed and unindexed input.
    ///
    /// A [row ID mask](Self::with_row_id_prefilter) uses the unindexed caps.
    /// Otherwise, coverage depends on the scan filter. Filters on individual
    /// aggregates can contribute columns to the byte estimate without affecting
    /// coverage. Execute and merge the splits as for [`Self::plan_aggregate_splits`].
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::{AggregateExpr, IndexSplitPolicy, SplitOptions};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut scan = dataset.scan();
    /// scan.filter("id LIKE 'abc%'")?
    ///     .aggregate(AggregateExpr::builder().count_star().alias("n").build())?;
    /// let policy = IndexSplitPolicy::default().with_unindexed_max_rows(50_000);
    /// let plan = scan.plan_aggregate_splits_by_index(&SplitOptions::default(), &policy).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_aggregate_splits_by_index(
        &self,
        options: &SplitOptions,
        policy: &IndexSplitPolicy,
    ) -> Result<AggregateSplitPlan> {
        policy.validate(options)?;
        let aggregate = self.split_aggregate()?;
        self.validate_options().await?;
        let projection = self.source_projection()?;
        let partial = self.aggregate_exec(
            Arc::new(EmptyExec::new(Arc::new(projection.to_arrow_schema()))),
            aggregate,
            AggregateMode::Partial,
        )?;
        let splits = self
            .plan_fragment_slices(options, policy, &projection)
            .await?;
        Ok(AggregateSplitPlan {
            splits,
            partial,
            options: self.execution_options(),
            #[cfg(feature = "substrait")]
            partial_state: None,
        })
    }

    /// Compute partial aggregate states for one split, after filters and deletions.
    ///
    /// A group may occur in multiple batches even within one split. Only
    /// [`AggregateSplitPlan::merge`] returns final values. See
    /// [`Self::plan_aggregate_splits`] for the worker and coordinator example.
    pub async fn execute_aggregate_split(
        &self,
        split: &[FragmentSlice],
    ) -> Result<DatasetRecordBatchStream> {
        self.split_aggregate()?;
        let mut worker = self.clone();
        worker.with_fragment_slices(split).await?;
        let (plan, _) = Box::pin(worker.create_plan_impl(None, PlanTarget::AggregateSplit)).await?;
        // Preserve physical state fields until the final aggregate, including
        // grouping keys whose logical Arrow representation differs on output.
        Ok(DatasetRecordBatchStream::new_physical(execute_plan(
            plan,
            worker.execution_options(),
        )?))
    }

    fn split_aggregate(&self) -> Result<&Aggregate> {
        self.validate_split_scan()?;
        let aggregate = self.aggregate.as_ref().ok_or_else(|| {
            Error::invalid_input(
                "aggregate split planning and execution require Scanner::aggregate",
            )
        })?;
        if aggregate.aggregates.is_empty() {
            return Err(Error::invalid_input(
                "aggregate splits require at least one aggregate function",
            ));
        }
        for expr in &aggregate.aggregates {
            let mut inner = expr;
            while let Expr::Alias(alias) = inner {
                inner = &alias.expr;
            }
            let Expr::AggregateFunction(function) = inner else {
                return Err(Error::invalid_input(format!(
                    "expected an aggregate function, got {expr}"
                )));
            };
            // A user-defined function can share a built-in's name without sharing
            // its merge semantics.
            let implementation = function.func.inner();
            let arity = function.params.args.len();
            if implementation.is::<FirstValue>() || implementation.is::<LastValue>() {
                if arity != 1 {
                    return Err(Error::invalid_input(format!(
                        "cannot split aggregate {expr}: expected one argument, got {arity}"
                    )));
                }
                if function.params.order_by.is_empty() {
                    return Err(Error::not_supported(format!(
                        "cannot split aggregate {expr}: FIRST_VALUE and LAST_VALUE require ORDER BY"
                    )));
                }
                if function.params.distinct {
                    return Err(Error::not_supported(format!(
                        "cannot split aggregate {expr}: FIRST_VALUE and LAST_VALUE do not support DISTINCT"
                    )));
                }
                continue;
            }
            if implementation.is::<ArrayAgg>() || implementation.is::<StringAgg>() {
                if function.params.order_by.is_empty() {
                    return Err(Error::not_supported(format!(
                        "cannot split aggregate {expr}: ARRAY_AGG and STRING_AGG require ORDER BY"
                    )));
                }
                continue;
            }
            // The grouped correlation accumulator is not suitable for split
            // aggregation until the upstream DataFusion fix is available.
            if implementation.is::<Correlation>() && !aggregate.group_by.is_empty() {
                return Err(Error::not_supported(format!(
                    "cannot split aggregate {expr}: CORR is only supported without GROUP BY"
                )));
            }
            if implementation.is::<VarianceSample>()
                || implementation.is::<VariancePopulation>()
                || implementation.is::<Stddev>()
                || implementation.is::<StddevPop>()
                || implementation.is::<Correlation>()
                || implementation.is::<CovarianceSample>()
                || implementation.is::<CovariancePopulation>()
            {
                if function.params.distinct || !function.params.order_by.is_empty() {
                    return Err(Error::not_supported(format!(
                        "cannot split aggregate {expr}: variance, standard deviation, correlation and covariance do not support DISTINCT or ORDER BY in split scans"
                    )));
                }
                continue;
            }
            if !(implementation.is::<Count>()
                || implementation.is::<Sum>()
                || implementation.is::<Min>()
                || implementation.is::<Max>()
                || implementation.is::<Avg>())
            {
                return Err(Error::not_supported(format!(
                    "cannot split aggregate {expr}: expected COUNT, SUM, MIN, MAX, AVG, variance, standard deviation, correlation, covariance, or ordered FIRST_VALUE, LAST_VALUE, ARRAY_AGG or STRING_AGG"
                )));
            }
            if function.params.distinct && arity > 1 && !implementation.is::<Count>() {
                return Err(Error::invalid_input(format!(
                    "cannot split aggregate {expr}: DISTINCT requires one argument, got {arity}"
                )));
            }
        }
        Ok(aggregate)
    }
}

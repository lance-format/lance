// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read admission for pinned fresh-tier counts. Ordinary scans retain their
//! existing read-ahead policy.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use arrow_array::RecordBatch;
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, ScalarValue};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{ExprSchemable, Operator};
use datafusion::physical_plan::{ExecutionPlan, execute_stream};
use datafusion::prelude::{Expr, SessionContext};
use futures::TryStreamExt;
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;
use lance_io::object_store::ObjectStoreParams;
use tokio::sync::watch;

use super::block_list::{in_memory_membership, on_disk_pk_key};
use super::data_source::LsmDataSource;
use super::exec::resolve_pk_indices;
use super::generation_read::{GenerationRead, filter_above};
use super::planner::{LsmScanPlanner, fold_not_tombstone};
use crate::dataset::mem_wal::TOMBSTONE;
use crate::session::Session;

mod generation;
mod index;
mod metadata;
mod page;

pub(super) struct CountRead<'a> {
    session: &'a Session,
    params: Option<&'a ObjectStoreParams>,
    budget: Arc<CountBudget>,
    indexes: Arc<index::CountIndexCache>,
    sources: Vec<LsmDataSource>,
    keys: &'a [String],
}

impl<'a> CountRead<'a> {
    pub(super) fn new(
        session: &'a Session,
        caller: watch::Receiver<()>,
        params: Option<&'a ObjectStoreParams>,
        mut sources: Vec<LsmDataSource>,
        keys: &'a [String],
    ) -> Option<Self> {
        let indexes = Arc::new(index::CountIndexCache::default());
        let budget = CountBudget::with_indexes(session, Some(caller), Arc::downgrade(&indexes))?;
        sources.sort_by_key(|source| (source.shard_id(), std::cmp::Reverse(source.generation())));
        Some(Self {
            session,
            params,
            budget,
            indexes,
            sources,
            keys,
        })
    }

    pub(super) async fn contains_pks(&self, batch: &RecordBatch) -> Result<Vec<bool>> {
        self.probe(&self.sources, batch).await
    }

    async fn probe(&self, sources: &[LsmDataSource], batch: &RecordBatch) -> Result<Vec<bool>> {
        let row_count = batch.num_rows();
        let pk_indices = resolve_pk_indices(batch, self.keys)?;
        let workspace = (batch.get_array_memory_size() as u64)
            .saturating_mul(4)
            .saturating_add((row_count as u64).saturating_mul(128 + 64 * pk_indices.len() as u64));
        let _keys = self
            .budget
            .reserve(workspace, "count primary-key values and masks")?;
        let keys: Vec<ScalarValue> = (0..row_count)
            .map(|row| {
                let values = pk_indices
                    .iter()
                    .map(|&column| ScalarValue::try_from_array(batch.column(column), row))
                    .collect::<datafusion::error::Result<Vec<_>>>()?;
                on_disk_pk_key(&values)
            })
            .collect::<Result<_>>()?;
        let mut mask = vec![false; row_count];
        for source in sources {
            self.budget.check_caller()?;
            let present = match source {
                LsmDataSource::ActiveMemTable {
                    batch_store,
                    index_store,
                    visible_batch_count,
                    ..
                } => {
                    in_memory_membership(batch_store, index_store, *visible_batch_count)
                        .contains_keys(&keys)
                        .await?
                }
                LsmDataSource::SsTable { path, .. } => {
                    let index = match self.indexes.get(path) {
                        Some(index) => index,
                        None => {
                            let (store, base) =
                                generation::scoped_store(path, self.session, self.params).await?;
                            let index = index::CountIndex::open(store, &base, &self.budget).await?;
                            self.indexes.insert(path, index.clone());
                            index
                        }
                    };
                    index.contains(&keys).await?
                }
                LsmDataSource::BaseTable { .. } => {
                    return Err(Error::internal("base table in fresh count"));
                }
            };
            for (kept, matched) in mask.iter_mut().zip(present) {
                *kept |= matched;
            }
        }
        Ok(mask)
    }

    pub(super) async fn count_rows(
        &self,
        planner: &LsmScanPlanner,
        identity_schema: &SchemaRef,
        filter: Option<&Expr>,
    ) -> Result<u64> {
        let predicate = filter
            .map(|expr| AdmittedCountPredicate::new(expr, identity_schema, &self.budget))
            .transpose()?;
        let filter = predicate.as_ref().map(|predicate| &predicate.expr);
        let context = self
            .session
            .datafusion_session()
            .cloned()
            .unwrap_or_default();
        let mut count = 0u64;
        let mut shard_start = 0;
        for (index, source) in self.sources.iter().enumerate() {
            self.budget.check_caller()?;
            if index != 0 && source.shard_id() != self.sources[index - 1].shard_id() {
                shard_start = index;
            }
            let newer = &self.sources[shard_start..index];
            match source {
                LsmDataSource::ActiveMemTable {
                    batch_store,
                    index_store,
                    schema,
                    visible_batch_count,
                    ..
                } => {
                    if *visible_batch_count != 0 && !index_store.has_pk_index() {
                        return Err(Error::execution(
                            "count memtable is missing its primary-key index",
                        ));
                    }
                    // The writer accounts for the retained source itself.
                    // Charge only the largest possible per-batch workspace.
                    let mut generation = planner.memtable_generation(schema, self.keys.to_vec());
                    let read_filter = match &generation {
                        Some(generation) => bind_missing_count_null_tests(generation, filter)?,
                        None => filter.cloned(),
                    };
                    let (stored, above, projection) = match &mut generation {
                        Some(generation) => {
                            let (stored, above) = generation.split_filter(read_filter.as_ref());
                            (stored, above, generation.stored_projection())
                        }
                        None => (
                            read_filter.clone(),
                            None,
                            self.keys.iter().map(String::as_str).collect(),
                        ),
                    };
                    check_count_reconciliation(identity_schema, above.as_ref())?;
                    let columns = count_projection(
                        projection,
                        stored.as_ref(),
                        schema.column_with_name(TOMBSTONE).is_some(),
                    );
                    let nodes = expression_nodes(read_filter.as_ref())?;
                    let maximum = (0..*visible_batch_count)
                        .filter_map(|pos| batch_store.get(pos))
                        .map(|stored| {
                            let batch = &stored.data;
                            let input = columns
                                .iter()
                                .try_fold(0usize, |total, name| {
                                    batch.column_by_name(name).map(|array| {
                                        total.saturating_add(array.get_array_memory_size())
                                    })
                                })
                                .unwrap_or_else(|| batch.get_array_memory_size());
                            expression_workspace(input, batch.num_rows(), nodes)
                        })
                        .max()
                        .unwrap_or(0);
                    let _scratch = self
                        .budget
                        .reserve(maximum, "count memtable predicate workspace")?;
                    let scan = planner
                        .build_source_scan(source, Some(self.keys), read_filter.as_ref(), None)
                        .await?;
                    let mut batches = execute_stream(scan, context.task_ctx())?;
                    while let Some(batch) = batches.try_next().await? {
                        self.budget.check_caller()?;
                        count += self.count_batch(newer, &batch).await?;
                    }
                    self.budget.check_caller()?;
                }
                LsmDataSource::SsTable { path, .. } => {
                    count += self
                        .count_generation(path, newer, identity_schema, filter, &context)
                        .await?;
                }
                LsmDataSource::BaseTable { .. } => {
                    return Err(Error::internal("base table in fresh count"));
                }
            }
        }
        Ok(count)
    }

    async fn count_generation(
        &self,
        path: &str,
        newer: &[LsmDataSource],
        identity_schema: &SchemaRef,
        filter: Option<&Expr>,
        context: &SessionContext,
    ) -> Result<u64> {
        let generation =
            generation::Generation::open(path, self.session, self.params, &self.budget).await?;
        let mut reader = GenerationRead::new(
            &generation.manifest.schema,
            identity_schema,
            self.keys,
            self.keys.to_vec(),
        );
        let filter = bind_missing_count_null_tests(&reader, filter)?;
        let (stored, above) = reader.split_filter(filter.as_ref());
        check_count_reconciliation(identity_schema, above.as_ref())?;
        let tombstone = generation.manifest.schema.field(TOMBSTONE).is_some();
        let stored = if tombstone {
            Some(fold_not_tombstone(stored.as_ref()))
        } else {
            stored
        };
        let columns = count_projection(reader.stored_projection(), stored.as_ref(), tombstone);
        let Some(mut batches) = generation.open_rows(&columns, &self.budget).await? else {
            return Ok(0);
        };
        let nodes = expression_nodes(filter.as_ref())?;
        let mut count = 0u64;
        while let Some((batch, _deletion_memory)) = batches.next().await? {
            let _scratch = self.budget.reserve(
                expression_workspace(
                    batch.batch.get_array_memory_size(),
                    batch.batch.num_rows(),
                    nodes,
                ),
                "count SSTable predicate workspace",
            )?;
            let mut plan: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(
                &[vec![batch.batch.clone()]],
                batch.batch.schema(),
                None,
            )?;
            if let Some(predicate) = &stored {
                plan = filter_above(plan, predicate)?;
            }
            // The count predicate has already been normalized before the
            // split. Compile the deferred part against the reconciled columns.
            let plan = reader.reconcile(plan)?;
            let plan = match &above {
                Some(predicate) => filter_above(plan, predicate)?,
                None => plan,
            };
            let mut filtered = execute_stream(plan, context.task_ctx())?;
            while let Some(batch) = filtered.try_next().await? {
                count += self.count_batch(newer, &batch).await?;
            }
        }
        Ok(count)
    }

    async fn count_batch(&self, newer: &[LsmDataSource], batch: &RecordBatch) -> Result<u64> {
        if newer.is_empty() || batch.num_rows() == 0 {
            return Ok(batch.num_rows() as u64);
        }
        Ok(self
            .probe(newer, batch)
            .await?
            .into_iter()
            .filter(|shadowed| !shadowed)
            .count() as u64)
    }
}

fn bind_missing_count_null_tests(
    generation: &GenerationRead,
    filter: Option<&Expr>,
) -> Result<Option<Expr>> {
    Ok(filter
        .map(|filter| {
            filter
                .clone()
                .transform_up(|expr| {
                    let (operand, result) = match &expr {
                        Expr::IsNull(operand) => (operand, true),
                        Expr::IsNotNull(operand) => (operand, false),
                        _ => return Ok(Transformed::no(expr)),
                    };
                    if let Expr::Column(column) = operand.as_ref()
                        && generation.is_missing_nullable_count_field(&column.name)
                    {
                        // Every row in this generation has NULL here. Resolve the
                        // test without materializing a batch of the missing type.
                        return Ok(Transformed::yes(datafusion::prelude::lit(result)));
                    }
                    Ok(Transformed::no(expr))
                })
                .map(|transformed| transformed.data)
        })
        .transpose()?)
}

fn check_count_reconciliation(schema: &SchemaRef, deferred: Option<&Expr>) -> Result<()> {
    if let Some(expr) = deferred {
        for column in expr.column_refs() {
            let field = schema.field_with_name(&column.name)?;
            let data_type = field.data_type();
            // Reconciliation can allocate Arrow child arrays for missing
            // fields. Only defer fields whose null padding fits the per-node
            // workspace, including offsets for empty strings and binary data.
            let bounded = match data_type {
                DataType::FixedSizeBinary(width) => (0..=8).contains(width),
                _ => {
                    bounded_count_literal(data_type)
                        && data_type.primitive_width().is_none_or(|width| width <= 8)
                }
            };
            if !bounded {
                return Err(exhausted(format!(
                    "count cannot bound reconciliation for field `{}` of type {data_type}",
                    field.name(),
                )));
            }
        }
    }
    Ok(())
}

fn count_projection<'a>(
    mut columns: Vec<&'a str>,
    stored: Option<&'a Expr>,
    tombstone: bool,
) -> Vec<&'a str> {
    if tombstone && !columns.contains(&TOMBSTONE) {
        columns.push(TOMBSTONE);
    }
    if let Some(predicate) = stored {
        for column in predicate.column_refs() {
            if !columns.contains(&column.name.as_str()) {
                columns.push(column.name.as_str());
            }
        }
    }
    columns
}

struct AdmittedCountPredicate {
    expr: Expr,
    _planning: Reservation,
}

impl AdmittedCountPredicate {
    fn new(expr: &Expr, schema: &SchemaRef, budget: &Arc<CountBudget>) -> Result<Self> {
        use datafusion::functions::datetime::{
            current_date::CurrentDateFunc, current_time::CurrentTimeFunc, now::NowFunc,
        };
        use std::any::TypeId;

        let clocks = [
            TypeId::of::<NowFunc>(),
            TypeId::of::<CurrentDateFunc>(),
            TypeId::of::<CurrentTimeFunc>(),
        ];
        let mut bytes = 0u64;
        expr.apply(|node| {
            let literal = match node {
                Expr::Literal(value, _) if bounded_count_literal(&value.data_type()) => {
                    value.size() as u64
                }
                Expr::Column(_)
                | Expr::Not(_)
                | Expr::Negative(_)
                | Expr::IsNull(_)
                | Expr::IsNotNull(_)
                | Expr::IsTrue(_)
                | Expr::IsFalse(_)
                | Expr::IsNotTrue(_)
                | Expr::IsNotFalse(_)
                | Expr::IsUnknown(_)
                | Expr::IsNotUnknown(_)
                | Expr::Between(_)
                | Expr::InList(_) => 0,
                Expr::BinaryExpr(binary)
                    if matches!(
                        binary.op,
                        Operator::Plus
                            | Operator::Minus
                            | Operator::Multiply
                            | Operator::Divide
                            | Operator::Modulo
                            | Operator::Eq
                            | Operator::NotEq
                            | Operator::Lt
                            | Operator::LtEq
                            | Operator::Gt
                            | Operator::GtEq
                            | Operator::And
                            | Operator::Or
                            | Operator::IsDistinctFrom
                            | Operator::IsNotDistinctFrom
                    ) =>
                {
                    0
                }
                Expr::Cast(cast) if bounded_count_cast(cast.field.data_type()) => 0,
                Expr::TryCast(cast) if bounded_count_cast(cast.field.data_type()) => 0,
                Expr::ScalarFunction(call)
                    if call.args.is_empty()
                        && clocks.contains(&call.func.inner().as_ref().type_id()) =>
                {
                    0
                }
                _ => {
                    return Err(DataFusionError::ResourcesExhausted(
                        "count predicate contains an expression without a bounded workspace".into(),
                    ));
                }
            };
            bytes = bytes.saturating_add(literal + std::mem::size_of::<Expr>() as u64);
            Ok(TreeNodeRecursion::Continue)
        })?;
        let planning = budget.reserve(bytes.saturating_mul(4), "count predicate planning")?;
        // Admission precedes constant folding. Use the ordinary scan rewrites
        // before choosing where to evaluate the predicate.
        let expr = Planner::new(schema.clone()).optimize_expr(expr.clone())?;
        let schema = DFSchema::try_from(schema.as_ref().clone())?;
        expr.apply(|node| {
            if let Expr::InList(list) = node
                && !matches!(list.expr.as_ref(), Expr::Column(_))
                && !bounded_count_cast(&list.expr.get_type(&schema)?)
                && list.list.iter().any(|value| !value.column_refs().is_empty())
            {
                // A dynamic IN materializes its probe as an array. A wide
                // scalar would be copied once per row before comparisons.
                return Err(DataFusionError::ResourcesExhausted(
                    "count predicate cannot broadcast a variable-width probe into a dynamic IN list".into(),
                ));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Self {
            expr,
            _planning: planning,
        })
    }
}

fn bounded_count_cast(data_type: &DataType) -> bool {
    data_type.is_primitive() || matches!(data_type, DataType::Boolean | DataType::Null)
}

fn bounded_count_literal(data_type: &DataType) -> bool {
    bounded_count_cast(data_type)
        || matches!(
            data_type,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_)
        )
}

fn expression_nodes(filter: Option<&Expr>) -> Result<u64> {
    // Tombstone and deletion-vector masks also require temporary arrays.
    let mut nodes = 4;
    if let Some(filter) = filter {
        filter.apply(|_| {
            nodes += 1;
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(nodes)
}

fn expression_workspace(bytes: usize, rows: usize, nodes: u64) -> u64 {
    // Predicate admission rules out unbounded intermediates before planning.
    // Include the Arrow copies for filtering and reconciling the keys.
    (bytes as u64)
        .saturating_mul(4)
        .saturating_add((rows as u64).saturating_mul(nodes.saturating_mul(16)))
}

#[derive(Debug)]
struct CountBudget {
    limit: u64,
    used: AtomicU64,
    caller: Option<watch::Receiver<()>>,
    indexes: Weak<index::CountIndexCache>,
}

#[derive(Debug)]
struct Reservation {
    budget: Arc<CountBudget>,
    bytes: u64,
}

impl CountBudget {
    #[cfg(test)]
    fn from_session(session: &Session) -> Option<Arc<Self>> {
        Self::with_indexes(session, None, Weak::new())
    }

    fn with_indexes(
        session: &Session,
        caller: Option<watch::Receiver<()>>,
        indexes: Weak<index::CountIndexCache>,
    ) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            limit: session.read_budget()?.limit(),
            used: AtomicU64::new(0),
            caller,
            indexes,
        }))
    }

    fn check_caller(&self) -> Result<()> {
        if self
            .caller
            .as_ref()
            .is_some_and(|caller| caller.has_changed().is_err())
        {
            return Err(Error::execution("WAL count stream closed"));
        }
        Ok(())
    }

    fn available(&self) -> u64 {
        self.limit.saturating_sub(self.used.load(Ordering::Relaxed))
    }

    /// Reserve before starting or allocating a unit of work. This pool has no
    /// overdraft, unlike the general session read budget.
    fn reserve(self: &Arc<Self>, bytes: u64, work: &str) -> Result<Reservation> {
        self.check_caller()?;
        while let Err(used) = self
            .used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&total| total <= self.limit)
            })
        {
            if bytes > self.limit || !self.evict_index() {
                return Err(exhausted(format!(
                    "{work} needs {bytes} bytes, with {used} of {} bytes reserved",
                    self.limit,
                )));
            }
        }
        Ok(Reservation {
            budget: self.clone(),
            bytes,
        })
    }

    fn evict_index(&self) -> bool {
        self.indexes
            .upgrade()
            .is_some_and(|cache| cache.evict_idle())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

fn exhausted(message: impl Into<String>) -> Error {
    Error::from(DataFusionError::ResourcesExhausted(message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{BooleanArray, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;
    use uuid::Uuid;

    use super::super::block_list::write_pk_sidecar;
    use crate::dataset::mem_wal::scanner::{FreshTierWatermark, LsmScanner, ShardSnapshot};
    use crate::dataset::mem_wal::util::sstable_uri;
    use crate::dataset::{Dataset, WriteParams};

    #[test]
    fn count_reservation_fails_before_overdraft_and_returns_capacity() {
        let budget =
            CountBudget::from_session(&Session::default().with_read_memory_limit(10)).unwrap();
        let first = budget.reserve(7, "first batch").unwrap();
        assert!(budget.reserve(4, "second batch").is_err());
        let second = budget.reserve(3, "second batch").unwrap();
        assert!(budget.reserve(1, "third batch").is_err());
        drop(first);
        let final_batch = budget.reserve(7, "third batch").unwrap();
        drop((second, final_batch));
        assert!(budget.reserve(10, "next batch").is_ok());
    }

    #[test]
    fn count_rejects_expanding_functions_before_optimization() {
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Utf8, true)]));
        let budget =
            CountBudget::from_session(&Session::default().with_read_memory_limit(1 << 20)).unwrap();
        for filter in ["repeat('a', 4) = value", "repeat(value, 4) = 'aaaa'"] {
            let expr = super::super::parse_filter_expr(schema.as_ref(), filter).unwrap();
            let Err(error) = AdmittedCountPredicate::new(&expr, &schema, &budget) else {
                panic!("unexpectedly admitted {filter}");
            };
            assert!(error.to_string().contains("without a bounded workspace"));
            assert_eq!(budget.available(), budget.limit);
        }
    }

    #[test]
    fn count_rejects_wide_scalar_probes_for_dynamic_in() {
        let schema = Arc::new(Schema::new(
            ["a", "b", "c", "d"]
                .map(|name| Field::new(name, DataType::Utf8, true))
                .to_vec(),
        ));
        let budget =
            CountBudget::from_session(&Session::default().with_read_memory_limit(1 << 20)).unwrap();
        let parse = |filter| super::super::parse_filter_expr(schema.as_ref(), filter).unwrap();
        let probe = parse("'region-west' IN (a, b, c, d)");
        let Err(error) = AdmittedCountPredicate::new(&probe, &schema, &budget) else {
            panic!("unexpectedly admitted a variable-width scalar probe");
        };
        assert!(error.to_string().contains("variable-width probe"));
        assert_eq!(budget.available(), budget.limit);
        for filter in [
            "a IN (a, b, c, d)",
            "a IN ('east', 'west', 'north', 'south')",
        ] {
            assert!(AdmittedCountPredicate::new(&parse(filter), &schema, &budget).is_ok());
        }
    }

    #[tokio::test]
    async fn bounded_count_reads_nullable_memtable_columns_without_field_ids() {
        use arrow_array::Int32Array;
        use lance_core::datatypes::LANCE_FIELD_ID_KEY;

        use super::super::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let identity_schema = Arc::new(Schema::new(
            schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    field
                        .as_ref()
                        .clone()
                        .with_metadata(std::collections::HashMap::from([(
                            LANCE_FIELD_ID_KEY.into(),
                            idx.to_string(),
                        )]))
                })
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["x"])),
            ],
        )
        .unwrap();
        let store = BatchStore::with_capacity(8);
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".into(), 0)]);
        let (position, offset, _) = store.append(batch.clone()).unwrap();
        index
            .insert_with_batch_position(&batch, offset, Some(position))
            .unwrap();
        let memtables = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: Arc::new(store),
                index_store: Arc::new(index),
                schema: schema.clone(),
                generation: 1,
            },
            frozen: vec![],
        };
        let shard = Uuid::new_v4();
        let (_caller, cancellation) = watch::channel(());
        for (filter, expected) in [("name IS NULL", 0), ("name IS NOT NULL", 1)] {
            let scanner = LsmScanner::without_base_table(
                schema.clone(),
                "memory://memtable-count",
                vec![],
                vec!["id".into()],
            )
            .with_identity_schema(identity_schema.clone())
            .with_in_memory_memtables(shard, memtables.clone())
            .with_fresh_tier_watermark(
                shard,
                FreshTierWatermark {
                    active_generation: 1,
                    active_batch_count: 1,
                },
            )
            .with_session(Arc::new(Session::default().with_read_memory_limit(1 << 20)))
            .filter(filter)
            .unwrap();
            assert_eq!(
                scanner.count_rows().await.unwrap(),
                expected,
                "ordinary: {filter}"
            );
            assert_eq!(
                scanner
                    .with_bounded_wal_count(cancellation.clone())
                    .unwrap()
                    .count_rows()
                    .await
                    .unwrap(),
                expected,
                "bounded: {filter}"
            );
        }
    }

    #[tokio::test]
    async fn bounded_count_tests_missing_vector_without_padding() {
        use arrow_array::Int32Array;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let path = sstable_uri(uri, "count-test", &shard, "before-embedding");
        let key = Field::new("id", DataType::Int32, false);
        let stored = Arc::new(Schema::new(vec![key.clone()]));
        let batch = RecordBatch::try_new(
            stored.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1025))],
        )
        .unwrap();
        let generation = Dataset::write(RecordBatchIterator::new([Ok(batch)], stored), &path, None)
            .await
            .unwrap();
        let embedding =
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1536);
        let schema = Arc::new(Schema::new(vec![
            key,
            Field::new("embedding", embedding, true),
        ]));
        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, "before-embedding".into());
        let session = Arc::new(Session::default().with_read_memory_limit(1 << 20));
        let (_caller, cancellation) = watch::channel(());
        for (predicate, expected) in [("embedding IS NULL", 1025), ("embedding IS NOT NULL", 0)] {
            let keys = vec!["id".to_string()];
            let mut read = GenerationRead::new(generation.schema(), &schema, &keys, keys.clone());
            let expr = super::super::parse_filter_expr(schema.as_ref(), predicate).unwrap();
            let bound = bind_missing_count_null_tests(&read, Some(&expr)).unwrap();
            assert_eq!(bound, Some(datafusion::prelude::lit(expected > 0)));
            let (_, deferred) = read.split_filter(bound.as_ref());
            assert!(deferred.is_none());
            assert_eq!(read.stored_projection(), ["id"]);
            let scanner = LsmScanner::without_base_table(
                schema.clone(),
                uri,
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id("count-test")
            .with_fresh_tier_watermark(
                shard,
                FreshTierWatermark {
                    active_generation: 2,
                    active_batch_count: 0,
                },
            )
            .with_session(session.clone())
            .with_bounded_wal_count(cancellation.clone())
            .unwrap()
            .filter(predicate)
            .unwrap();
            assert_eq!(scanner.count_rows().await.unwrap(), expected, "{predicate}");
        }
    }

    #[tokio::test]
    async fn bounded_sstable_count_preserves_float_predicate_semantics() {
        use arrow_array::{Float64Array, Int32Array};

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let name = "float-predicates";
        let path = sstable_uri(uri, "count-test", &shard, name);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
                Arc::new(Float64Array::from(vec![
                    -0.0,
                    0.0,
                    -f64::NAN,
                    f64::NAN,
                    -1.0,
                    1.0,
                ])),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
            &path,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        write_pk_sidecar(&path, &[batch], &["id"]).await.unwrap();

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, name.into());
        let (_caller, cancellation) = watch::channel(());
        let evolved = Arc::new(Schema::new(vec![
            schema.field(0).clone(),
            schema.field(1).clone(),
            Field::new("tag", DataType::Utf8, true),
        ]));
        for (table_schema, filter, expected) in [
            (&schema, "value = 0.0", 2),
            (&schema, "value IN (0.0, 2.0, 3.0, 4.0)", 2),
            (&schema, "value >= 0.0", 5),
            (&schema, "value = CAST('NaN' AS DOUBLE)", 2),
            (&evolved, "tag IS NULL AND value IN (0.0, 2.0, 3.0, 4.0)", 2),
        ] {
            let scanner = LsmScanner::without_base_table(
                table_schema.clone(),
                uri,
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id("count-test")
            .with_fresh_tier_watermark(
                shard,
                FreshTierWatermark {
                    active_generation: 2,
                    active_batch_count: 0,
                },
            )
            .with_session(Arc::new(
                Session::default().with_read_memory_limit(32 << 20),
            ))
            .filter(filter)
            .unwrap();
            assert_eq!(
                scanner.count_rows().await.unwrap(),
                expected,
                "ordinary: {filter}"
            );
            assert_eq!(
                scanner
                    .with_bounded_wal_count(cancellation.clone())
                    .unwrap()
                    .count_rows()
                    .await
                    .unwrap(),
                expected,
                "bounded: {filter}"
            );
        }
    }

    #[rstest]
    #[case::legacy(LanceFileVersion::Legacy)]
    #[case::current(LanceFileVersion::V2_2)]
    #[tokio::test]
    async fn bounded_sstable_count_matches_its_membership(#[case] version: LanceFileVersion) {
        let shard = Uuid::new_v4();
        // Local table scopes may open files directly, bypassing a wrapped
        // object store. The shared in-memory backend observes every read.
        let uri = format!("shared-memory://sstable-count-{}/", shard.simple());
        let identity = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let stored = Arc::new(Schema::new(vec![
            identity.field(0).clone(),
            identity.field(1).clone(),
            Field::new(TOMBSTONE, DataType::Boolean, false),
        ]));
        let (params, controls) = crate::dataset::mem_wal::test_util::observable_store_params();
        let groups = 1025;
        for (name, ids, values, tombstones) in [
            ("first", ["gone", "move", "keep"], ["match"; 3], [false; 3]),
            (
                "second",
                ["gone", "move", "add"],
                ["match", "other", "match"],
                [true, false, false],
            ),
            (
                "third",
                ["keep", "new", "extra"],
                ["match", "match", "other"],
                [false; 3],
            ),
        ] {
            let path = sstable_uri(&uri, "count-test", &shard, name);
            let keys = (0..groups).flat_map(|suffix| ids.map(|id| format!("{id}-{suffix}")));
            let batch = RecordBatch::try_new(
                stored.clone(),
                vec![
                    Arc::new(StringArray::from_iter_values(keys)),
                    Arc::new(StringArray::from_iter_values(
                        values.into_iter().cycle().take(3 * groups),
                    )),
                    Arc::new(BooleanArray::from_iter(
                        tombstones.into_iter().cycle().take(3 * groups).map(Some),
                    )),
                ],
            )
            .unwrap();
            let data = RecordBatchIterator::new([Ok(batch.clone())], stored.clone());
            Dataset::write(
                data,
                &path,
                Some(WriteParams {
                    data_storage_version: Some(version),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            write_pk_sidecar(&path, &[batch], &["id"]).await.unwrap();
        }

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(4)
            .with_sstable(1, "first".into())
            .with_sstable(2, "second".into())
            .with_sstable(3, "third".into());
        let (caller, cancellation) = watch::channel(());
        let scan = |limit| {
            let session = Session::default().with_read_memory_limit(limit);
            LsmScanner::without_base_table(
                identity.clone(),
                &uri,
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id("count-test")
            .with_fresh_tier_watermark(
                shard,
                FreshTierWatermark {
                    active_generation: 4,
                    active_batch_count: 0,
                },
            )
            .with_session(Arc::new(session))
            .with_store_params(params.clone())
            .filter("value = 'match'")
            .unwrap()
        };
        let keys = RecordBatch::try_new(
            Arc::new(Schema::new(vec![identity.field(0).clone()])),
            vec![Arc::new(StringArray::from(vec![
                "gone-0",
                "move-1024",
                "keep-50",
                "untouched",
            ]))],
        )
        .unwrap();
        let scanner = scan(128 << 20)
            .with_bounded_wal_count(cancellation.clone())
            .unwrap();
        let lookup = format!(
            "/third/{}/{}",
            crate::dataset::mem_wal::util::PK_INDEX_DIR,
            lance_index::scalar::btree::BTREE_LOOKUP_NAME,
        );
        assert_eq!(scanner.count_rows().await.unwrap(), 3 * groups as u64);
        let reads = controls.read_count_under(&lookup);
        assert!(reads > 0, "count must consult the newest PK directory");
        assert_eq!(
            scanner.contains_pks(&keys).await.unwrap(),
            [true, true, true, false]
        );
        assert_eq!(
            controls.read_count_under(&lookup),
            2 * reads,
            "scalar count should open the lookup directory once, just like the mask"
        );
        let session = Session::default().with_read_memory_limit(16 << 20);
        let cache = Arc::new(index::CountIndexCache::default());
        let budget = CountBudget::with_indexes(&session, None, Arc::downgrade(&cache)).unwrap();
        let newest = sstable_uri(&uri, "count-test", &shard, "third");
        let (store, base) = generation::scoped_store(&newest, &session, Some(&params))
            .await
            .unwrap();
        let sidecar = index::CountIndex::open(store.clone(), &base, &budget)
            .await
            .unwrap();
        let keep = [ScalarValue::Utf8(Some("keep-50".into()))];
        assert_eq!(sidecar.contains(&keep).await.unwrap(), [true]);
        cache.insert(&newest, sidecar);
        assert!(budget.available() < budget.limit);
        let pressure = budget
            .reserve(budget.limit, "next generation workspace")
            .unwrap();
        assert!(cache.get(&newest).is_none());
        drop(pressure);
        let reopened = index::CountIndex::open(store, &base, &budget)
            .await
            .unwrap();
        assert_eq!(reopened.contains(&keep).await.unwrap(), [true]);
        drop(reopened);
        assert_eq!(budget.available(), budget.limit);
        assert!(
            scan(32)
                .with_bounded_wal_count(cancellation.clone())
                .unwrap()
                .count_rows()
                .await
                .is_err()
        );
        assert!(
            scan(128 << 20)
                .with_session(Arc::new(Session::default()))
                .with_bounded_wal_count(cancellation.clone())
                .is_err()
        );
        assert!(
            scan(128 << 20)
                .with_bounded_wal_count(cancellation.clone())
                .unwrap()
                .limit(Some(1), None)
                .unwrap()
                .count_rows()
                .await
                .is_err()
        );
        drop(caller);
        assert!(
            scanner
                .count_rows()
                .await
                .unwrap_err()
                .to_string()
                .contains("stream closed")
        );

        // A DataFusion extension of the same type has no bearing on a
        // regular pinned read, and explicit cuts still use normal membership.
        let ordinary_config =
            datafusion::prelude::SessionConfig::new().with_extension(Arc::new(cancellation));
        let ordinary_session = Session::default()
            .with_read_memory_limit(128 << 20)
            .with_datafusion_session(SessionContext::new_with_config(ordinary_config));
        let cut = std::collections::HashMap::from([(
            shard,
            FreshTierWatermark {
                active_generation: 4,
                active_batch_count: 0,
            },
        )]);
        assert_eq!(
            scan(128 << 20)
                .with_session(Arc::new(ordinary_session))
                .count_rows()
                .await
                .unwrap(),
            3 * groups as u64
        );
        assert_eq!(
            scanner.contains_pks_at(&keys, Some(&cut)).await.unwrap(),
            [true, true, true, false]
        );
    }

    #[rstest]
    #[case::lz4_miniblock("miniblock", "lz4", DataType::Utf8, LanceFileVersion::V2_2)]
    #[case::zstd_miniblock("miniblock", "zstd", DataType::Binary, LanceFileVersion::V2_2)]
    #[case::zstd_fullzip("fullzip", "zstd", DataType::Utf8, LanceFileVersion::V2_2)]
    #[case::lz4_fullzip("fullzip", "lz4", DataType::Binary, LanceFileVersion::V2_3)]
    #[tokio::test]
    async fn bounded_count_reads_compressed_variable_pages(
        #[case] layout_name: &str,
        #[case] codec: &str,
        #[case] value_type: DataType,
        #[case] version: LanceFileVersion,
    ) {
        use arrow_array::{ArrayRef, BinaryArray, Int64Array};
        use lance_encoding::constants::{
            COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, DICT_SIZE_RATIO_META_KEY,
            STRUCTURAL_ENCODING_META_KEY,
        };
        use lance_encoding::decoder::PageEncoding;
        use lance_encoding::format::metadata::{
            CompressionScheme, compressive_encoding::Compression, page_layout::Layout,
        };
        use object_store::path::Path;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let path = sstable_uri(uri, "count-test", &shard, "compressed");
        let metadata = std::collections::HashMap::from([
            (COMPRESSION_META_KEY.into(), codec.into()),
            (STRUCTURAL_ENCODING_META_KEY.into(), layout_name.into()),
            (DICT_DIVISOR_META_KEY.into(), "100000".into()),
            (DICT_SIZE_RATIO_META_KEY.into(), "0.0001".into()),
        ]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("value", value_type.clone(), true).with_metadata(metadata),
        ]));
        let num_rows = 2305;
        let values: Vec<_> = (0..num_rows)
            .map(|row| (row % 3 != 0).then(|| format!("{}-{row}", "count".repeat(75))))
            .collect();
        let expected = values.iter().filter(|value| value.is_some()).count() as u64;
        let column: ArrayRef = match value_type {
            DataType::Utf8 => Arc::new(StringArray::from_iter(values.iter().map(|v| v.as_deref()))),
            DataType::Binary => Arc::new(BinaryArray::from_iter(
                values.iter().map(|v| v.as_deref().map(str::as_bytes)),
            )),
            _ => unreachable!(),
        };
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(0..num_rows)), column],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            &path,
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let session = Arc::new(Session::default().with_read_memory_limit(32 << 20));
        let budget = CountBudget::from_session(&session).unwrap();
        let generation = generation::Generation::open(&path, &session, None, &budget)
            .await
            .unwrap();
        let file = &generation.manifest.fragments[0].files[0];
        let file_path = Path::parse(format!("{}/data/{}", generation.base, file.path)).unwrap();
        let metadata = metadata::read_current(generation.store.clone(), &file_path, &budget)
            .await
            .unwrap();
        let expected_codec = if codec == "lz4" {
            CompressionScheme::CompressionAlgorithmLz4
        } else {
            CompressionScheme::CompressionAlgorithmZstd
        };
        assert!(metadata.data.column_infos[1].page_infos.iter().any(|page| {
            let dense;
            let layout = match &page.encoding {
                PageEncoding::Structural(layout) => layout.as_ref(),
                PageEncoding::Planar(planar) => {
                    dense = planar.dense_execution_layout().unwrap();
                    &dense
                }
                PageEncoding::Legacy(_) => return false,
            };
            let value_compression = match &layout.layout {
                Some(Layout::MiniBlockLayout(layout)) if layout_name == "miniblock" && layout.dictionary.is_none() => &layout.value_compression,
                Some(Layout::FullZipLayout(layout)) if layout_name == "fullzip" => &layout.value_compression,
                _ => return false,
            };
            matches!(
                value_compression.as_ref().and_then(|encoding| encoding.compression.as_ref()),
                Some(Compression::General(general))
                    if general.compression.is_some_and(|settings| settings.scheme() == expected_codec)
            )
        }), "fixture must contain a compressed {layout_name} page using {codec}");
        drop((metadata, generation));

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, "compressed".into());
        let (_caller, cancellation) = watch::channel(());
        let scanner =
            LsmScanner::without_base_table(schema, uri, vec![snapshot], vec!["id".into()])
                .with_mem_wal_dir_id("count-test")
                .with_fresh_tier_watermark(
                    shard,
                    FreshTierWatermark {
                        active_generation: 2,
                        active_batch_count: 0,
                    },
                )
                .with_session(session)
                .with_bounded_wal_count(cancellation)
                .unwrap()
                .filter("value IS NOT NULL")
                .unwrap();
        assert_eq!(scanner.count_rows().await.unwrap(), expected);
    }

    #[tokio::test]
    async fn bounded_count_reads_zstd_byte_stream_split_float16() {
        use arrow_array::{Float16Array, Int32Array};
        use half::f16;
        use lance_encoding::constants::{
            BSS_META_KEY, COMPRESSION_META_KEY, STRUCTURAL_ENCODING_META_KEY,
        };
        use lance_encoding::decoder::PageEncoding;
        use lance_encoding::format::metadata::{
            CompressionScheme, compressive_encoding::Compression, page_layout::Layout,
        };
        use object_store::path::Path;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let path = sstable_uri(uri, "count-test", &shard, "half-float");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Float16, true).with_metadata(
                std::collections::HashMap::from([
                    (COMPRESSION_META_KEY.into(), "zstd".into()),
                    (BSS_META_KEY.into(), "auto".into()),
                    (STRUCTURAL_ENCODING_META_KEY.into(), "miniblock".into()),
                ]),
            ),
        ]));
        let num_rows = 4099;
        let values: Vec<_> = (0..num_rows)
            .map(|i| (i % 11 != 3).then(|| f16::from_bits(0x3c00 | ((i * 37) % 1021) as u16)))
            .collect();
        let expected = values
            .iter()
            .flatten()
            .filter(|v| v.to_f32() >= 1.5)
            .count();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows)),
                Arc::new(Float16Array::from(values)),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            &path,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let session = Arc::new(Session::default().with_read_memory_limit(32 << 20));
        let budget = CountBudget::from_session(&session).unwrap();
        let generation = generation::Generation::open(&path, &session, None, &budget)
            .await
            .unwrap();
        let file = &generation.manifest.fragments[0].files[0];
        let file_path = Path::parse(format!("{}/data/{}", generation.base, file.path)).unwrap();
        let metadata = metadata::read_current(generation.store.clone(), &file_path, &budget)
            .await
            .unwrap();
        let encoding = &metadata.data.column_infos[1].page_infos[0].encoding;
        let dense;
        let layout = match encoding {
            PageEncoding::Structural(layout) => layout.as_ref(),
            PageEncoding::Planar(planar) => {
                dense = planar.dense_execution_layout().unwrap();
                &dense
            }
            PageEncoding::Legacy(_) => panic!("fixture must use a structural page"),
        };
        let Some(Layout::MiniBlockLayout(layout)) = &layout.layout else {
            panic!("fixture must use a miniblock page")
        };
        let Some(Compression::General(general)) = layout
            .value_compression
            .as_ref()
            .and_then(|codec| codec.compression.as_ref())
        else {
            panic!("fixture must have outer compression")
        };
        assert!(general.compression.is_some_and(|codec| {
            codec.scheme() == CompressionScheme::CompressionAlgorithmZstd
        }));
        assert!(matches!(
            general.values.as_ref().and_then(|codec| codec.compression.as_ref()),
            Some(Compression::ByteStreamSplit(split)) if split.bits_per_value == 16
        ));
        drop((metadata, generation));

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, "half-float".into());
        let (_caller, cancellation) = watch::channel(());
        let scan = |session| {
            LsmScanner::without_base_table(
                schema.clone(),
                uri,
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id("count-test")
            .with_fresh_tier_watermark(
                shard,
                FreshTierWatermark {
                    active_generation: 2,
                    active_batch_count: 0,
                },
            )
            .with_session(session)
            .with_bounded_wal_count(cancellation.clone())
            .unwrap()
            .filter("CAST(value AS FLOAT) >= 1.5")
            .unwrap()
        };
        assert_eq!(scan(session).count_rows().await.unwrap(), expected as u64);
        let small = Arc::new(Session::default().with_read_memory_limit(1 << 20));
        let error = scan(small).count_rows().await.unwrap_err();
        let mut causes = std::iter::successors(Some(&error as &dyn std::error::Error), |cause| {
            cause.source()
        });
        assert!(causes.any(|cause| matches!(
            cause.downcast_ref::<DataFusionError>(),
            Some(DataFusionError::ResourcesExhausted(message)) if message.contains("compressed frame")
        )), "unexpected small-budget error: {error}");
    }

    #[tokio::test]
    async fn bounded_count_reads_nullable_constant_page() {
        use arrow_array::Int32Array;
        use lance_encoding::decoder::PageEncoding;
        use lance_encoding::format::metadata::page_layout::Layout;
        use object_store::path::Path;

        let shard = Uuid::new_v4();
        // This backend rejects empty range requests, just as remote stores do.
        let uri = format!(
            "shared-memory://nullable-constant-count-{}/",
            shard.simple()
        );
        let path = sstable_uri(&uri, "count-test", &shard, "constant");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Int32Array::from(vec![
                    Some(7),
                    None,
                    Some(7),
                    None,
                    Some(7),
                ])),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            &path,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let session = Arc::new(Session::default().with_read_memory_limit(8 << 20));
        let budget = CountBudget::from_session(&session).unwrap();
        let generation = generation::Generation::open(&path, &session, None, &budget)
            .await
            .unwrap();
        let file = &generation.manifest.fragments[0].files[0];
        let file_path = Path::parse(format!("{}/data/{}", generation.base, file.path)).unwrap();
        let metadata = metadata::read_current(generation.store.clone(), &file_path, &budget)
            .await
            .unwrap();
        let page = &metadata.data.column_infos[1].page_infos[0];
        assert!(matches!(
            &page.encoding,
            PageEncoding::Structural(layout) if matches!(layout.layout, Some(Layout::ConstantLayout(_)))
        ));
        assert!(
            page.buffer_offsets_and_sizes
                .iter()
                .any(|(_, bytes)| *bytes == 0)
        );
        drop((metadata, generation));

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, "constant".into());
        let (_caller, cancellation) = watch::channel(());
        let scanner =
            LsmScanner::without_base_table(schema, &uri, vec![snapshot], vec!["id".into()])
                .with_mem_wal_dir_id("count-test")
                .with_fresh_tier_watermark(
                    shard,
                    FreshTierWatermark {
                        active_generation: 2,
                        active_batch_count: 0,
                    },
                )
                .with_session(session)
                .with_bounded_wal_count(cancellation)
                .unwrap()
                .filter("value = 7")
                .unwrap();
        assert_eq!(scanner.count_rows().await.unwrap(), 3);
    }

    #[tokio::test]
    async fn bounded_sstable_count_decodes_a_large_compressed_dictionary() {
        use arrow_array::Int64Array;
        use lance_encoding::decoder::PageEncoding;
        use lance_encoding::encodings::logical::primitive::MiniBlockBuffers;
        use lance_encoding::format::metadata::{
            compressive_encoding::Compression, page_layout::Layout,
        };
        use object_store::path::Path;

        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let path = sstable_uri(uri, "count-test", &shard, "dictionary");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        // Repeat a low-cardinality set with enough distinct bytes for the
        // dictionary decode to use its blocking CPU path.
        let values: Vec<String> = (1..=256u64)
            .map(|mut state| {
                (0..384)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        char::from(b'a' + (state % 26) as u8)
                    })
                    .collect()
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..8192)),
                Arc::new(StringArray::from_iter_values(
                    values.iter().cycle().take(8192).map(String::as_str),
                )),
            ],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            &path,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let (_caller, cancelled) = watch::channel(());
        let session = Arc::new(Session::default().with_read_memory_limit(32 << 20));
        let budget = CountBudget::from_session(&session).unwrap();
        let generation = generation::Generation::open(&path, &session, None, &budget)
            .await
            .unwrap();
        let file = &generation.manifest.fragments[0].files[0];
        let file_path = Path::parse(format!("{}/data/{}", generation.base, file.path)).unwrap();
        let metadata = metadata::read_current(generation.store.clone(), &file_path, &budget)
            .await
            .unwrap();
        assert!(metadata.data.column_infos[1].page_infos.iter().any(|page| {
            let PageEncoding::Structural(layout) = &page.encoding else {
                return false;
            };
            let Some(Layout::MiniBlockLayout(layout)) = &layout.layout else {
                return false;
            };
            let compressed = layout
                .dictionary
                .as_ref()
                .is_some_and(|dict| matches!(dict.compression, Some(Compression::General(_))));
            let buffers =
                MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout).unwrap();
            compressed
                && buffers
                    .dictionary
                    .is_some_and(|(_, size)| size >= 16 * 1024)
        }));
        drop((metadata, generation));

        let snapshot = ShardSnapshot::new(shard)
            .with_current_generation(2)
            .with_sstable(1, "dictionary".into());
        let scanner =
            LsmScanner::without_base_table(schema, uri, vec![snapshot], vec!["id".into()])
                .with_mem_wal_dir_id("count-test")
                .with_fresh_tier_watermark(
                    shard,
                    FreshTierWatermark {
                        active_generation: 2,
                        active_batch_count: 0,
                    },
                )
                .with_session(session)
                .with_bounded_wal_count(cancelled)
                .unwrap()
                .filter(&format!("value = '{}'", values[0]))
                .unwrap();
        assert_eq!(scanner.count_rows().await.unwrap(), 32);
    }
}

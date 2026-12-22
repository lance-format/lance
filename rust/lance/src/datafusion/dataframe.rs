// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use arrow_schema::{Schema, SchemaRef};
use datafusion::{
    catalog::{Session, streaming::StreamingTable},
    common::tree_node::TreeNode,
    dataframe::DataFrame,
    datasource::TableProvider,
    execution::{TaskContext, context::SessionContext},
    logical_expr::{Expr, TableProviderFilterPushDown, TableType},
    physical_plan::{ExecutionPlan, SendableRecordBatchStream, streaming::PartitionStream},
};
use lance_arrow::SchemaExt;
use lance_core::datatypes::{Field, Projection};
use lance_core::{ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION_FIELD, ROW_ID_FIELD};
use lance_derive::async_trait;

use crate::Dataset;
use crate::dataset::scanner::Scanner;
use crate::io::exec::{arrow_descriptor_fields, with_field_metadata};

/// A [TableProvider] for Lance datasets.
///
/// Note: Datafusion has no concept of "system columns".  As a result, you must specify
/// which schema columns should be included in the table's schema when you create the
/// provider.
///
/// This table provider should support:
///  - Filter pushdown
///  - Limit pushdown
///  - Projection pushdown
///
/// Note that LanceDB also has a TableProvider implementation that should be preferred
/// if you are working in LanceDB.
#[derive(Debug)]
pub struct LanceTableProvider {
    dataset: Arc<Dataset>,
    full_schema: Arc<Schema>,
    row_id_idx: Option<usize>,
    row_addr_idx: Option<usize>,
    row_created_at_idx: Option<usize>,
    ordered: bool,
    has_blob_v2: bool,
    blob_handling: Option<lance_core::datatypes::BlobHandling>,
    batch_size: Option<usize>,
    batch_size_bytes: Option<u64>,
    io_buffer_size: Option<u64>,
}

impl LanceTableProvider {
    pub fn new(dataset: Arc<Dataset>, with_row_id: bool, with_row_addr: bool) -> Self {
        Self::new_with_ordering(dataset, with_row_id, with_row_addr, true)
    }

    pub fn new_with_ordering(
        dataset: Arc<Dataset>,
        with_row_id: bool,
        with_row_addr: bool,
        ordered: bool,
    ) -> Self {
        // A default scan returns Blob v2 descriptors. DataFusion plans aggregates
        // against this schema before it asks the scanner for its physical plan.
        fn prepare_sql_field(field: &mut Field) -> bool {
            if field.is_blob_v2() {
                let annotations = field.metadata.clone();
                field.unload();
                field.metadata.extend(annotations);
                return true;
            }
            let mut has_blob = false;
            for child in &mut field.children {
                has_blob |= prepare_sql_field(child);
            }
            has_blob
        }
        let mut scan_schema = dataset.schema().clone();
        let mut has_blob_v2 = false;
        for field in &mut scan_schema.fields {
            has_blob_v2 |= prepare_sql_field(field);
        }
        let mut full_schema = Schema::from(&scan_schema);
        let mut row_id_idx = None;
        let mut row_addr_idx = None;
        if with_row_id {
            full_schema = full_schema.try_with_column(ROW_ID_FIELD.clone()).unwrap();
            row_id_idx = Some(full_schema.fields.len() - 1);
        }
        if with_row_addr {
            full_schema = full_schema.try_with_column(ROW_ADDR_FIELD.clone()).unwrap();
            row_addr_idx = Some(full_schema.fields.len() - 1);
        }
        Self {
            dataset,
            full_schema: Arc::new(full_schema),
            row_id_idx,
            row_addr_idx,
            row_created_at_idx: None,
            ordered,
            has_blob_v2,
            blob_handling: None,
            batch_size: None,
            batch_size_bytes: None,
            io_buffer_size: None,
        }
    }

    /// Use Arrow-compatible descriptor annotations when exposing this provider to
    /// an external engine. The descriptor cannot be imported as a logical Blob
    /// extension array because it has a different storage type.
    ///
    /// ```
    /// # use lance::{Dataset, datafusion::LanceTableProvider};
    /// # use std::sync::Arc;
    /// # fn provider(dataset: Arc<Dataset>) -> LanceTableProvider {
    /// LanceTableProvider::new(dataset, false, false).with_arrow_output()
    /// # }
    /// ```
    pub fn with_arrow_output(mut self) -> Self {
        if let Some(fields) = arrow_descriptor_fields(self.full_schema.fields()) {
            self.full_schema = Arc::new(Schema::new_with_metadata(
                fields,
                self.full_schema.metadata().clone(),
            ));
        }
        self
    }

    /// Overrides how blob columns are read during [`TableProvider::scan`].
    /// When unset, the underlying dataset scan uses its default
    /// [`BlobHandling`](lance_core::datatypes::BlobHandling) policy.
    pub fn with_blob_handling(mut self, handling: lance_core::datatypes::BlobHandling) -> Self {
        self.blob_handling = Some(handling);
        self.full_schema = Arc::new(Schema::from(&self.dataset_projection().to_schema()));
        self
    }

    /// Exposes the target rows' creation versions for rewrite operations that
    /// carry their lineage into new fragments.
    pub(crate) fn with_row_created_at_version(mut self) -> crate::Result<Self> {
        if self.row_created_at_idx.is_none() {
            let schema = self
                .full_schema
                .try_with_column(ROW_CREATED_AT_VERSION_FIELD.clone())?;
            self.row_created_at_idx = Some(schema.fields.len() - 1);
            self.full_schema = Arc::new(schema);
        }
        Ok(self)
    }

    /// Overrides the maximum number of rows produced by each dataset scan batch.
    ///
    /// The batch size must be between 1 and [`u32::MAX`], inclusive. Invalid
    /// values are rejected when DataFusion creates the scan plan.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Overrides the approximate maximum bytes produced by each dataset scan batch.
    pub fn with_batch_size_bytes(mut self, batch_size_bytes: u64) -> Self {
        self.batch_size_bytes = Some(batch_size_bytes);
        self
    }

    /// Overrides the dataset scan's I/O buffer size (see `Scanner::io_buffer_size`).
    pub fn with_io_buffer_size(mut self, io_buffer_size: u64) -> Self {
        self.io_buffer_size = Some(io_buffer_size);
        self
    }

    pub fn dataset(&self) -> Arc<Dataset> {
        self.dataset.clone()
    }

    pub(crate) fn dataset_projection(&self) -> Projection {
        let mut projection = self
            .dataset
            .full_projection()
            .with_blob_handling(self.blob_handling.clone().unwrap_or_default());
        projection.with_row_id = self.row_id_idx.is_some();
        projection.with_row_addr = self.row_addr_idx.is_some();
        projection.with_row_created_at_version = self.row_created_at_idx.is_some();
        projection
    }

    pub(crate) fn dataset_scanner(&self) -> Scanner {
        let mut scan = self.dataset.scan();
        if let Some(batch_size) = self.batch_size {
            scan.batch_size(batch_size);
        }
        if let Some(batch_size_bytes) = self.batch_size_bytes {
            scan.batch_size_bytes(batch_size_bytes);
        }
        if let Some(io_buffer_size) = self.io_buffer_size {
            scan.io_buffer_size(io_buffer_size);
        }
        scan
    }
}

#[async_trait]
impl TableProvider for LanceTableProvider {
    fn schema(&self) -> SchemaRef {
        self.full_schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let mut scan = self.dataset_scanner();
        if let Some(handling) = self.blob_handling.clone() {
            scan.blob_handling(handling);
        }
        if self.row_created_at_idx.is_some() {
            // Project all system columns by name to preserve DataFusion's
            // requested order. The legacy row-id/address setters move those
            // columns to the end, past the creation versions appended here.
            let columns = match projection {
                Some(indices) => indices
                    .iter()
                    .map(|i| self.full_schema.field(*i).name())
                    .collect::<Vec<_>>(),
                None => self
                    .full_schema
                    .fields
                    .iter()
                    .map(|field| field.name())
                    .collect(),
            };
            scan.project(&columns)?;
        } else if let Some(projection) = projection {
            let mut columns = Vec::with_capacity(projection.len());
            for field_idx in projection {
                if Some(*field_idx) == self.row_id_idx {
                    scan.with_row_id();
                } else if Some(*field_idx) == self.row_addr_idx {
                    scan.with_row_address();
                } else {
                    columns.push(self.full_schema.field(*field_idx).name());
                }
            }
            scan.project(&columns)?;
        }

        let combined_filter = match filters.len() {
            0 => None,
            1 => Some(filters[0].clone()),
            _ => {
                let mut expr = filters[0].clone();
                for filter in &filters[1..] {
                    expr = Expr::and(expr, filter.clone());
                }
                Some(expr)
            }
        };
        if let Some(combined_filter) = combined_filter {
            scan.filter_expr(combined_filter);
        }
        scan.limit(limit.map(|l| l as i64), None)?;
        scan.scan_in_order(self.ordered);

        let plan = scan.create_plan_with_session(state).await?;
        if self.blob_handling.is_none() && self.has_blob_v2 {
            with_field_metadata(plan, &self.full_schema)
        } else {
            Ok(plan)
        }
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> datafusion::common::Result<Vec<TableProviderFilterPushDown>> {
        filters
            .iter()
            .map(|filter| {
                // A pushed predicate sees the scanner's field metadata before the
                // provider restores the annotations exposed to SQL.
                let uses_field_metadata = filter.exists(|expr| {
                    Ok(matches!(expr, Expr::ScalarFunction(func) if func.name() == "arrow_metadata"))
                })?;
                Ok(if uses_field_metadata {
                    TableProviderFilterPushDown::Unsupported
                } else {
                    TableProviderFilterPushDown::Exact
                })
            })
            .collect()
    }
}

pub trait SessionContextExt {
    /// Creates a DataFrame for reading a Lance dataset
    fn read_lance(
        &self,
        dataset: Arc<Dataset>,
        with_row_id: bool,
        with_row_addr: bool,
    ) -> datafusion::common::Result<DataFrame>;

    /// Creates a DataFrame for reading a stream of data
    ///
    /// This dataframe may only be queried once, future queries will fail
    fn read_one_shot(
        &self,
        data: SendableRecordBatchStream,
    ) -> datafusion::common::Result<DataFrame>;
}

pub struct OneShotPartitionStream {
    data: Arc<Mutex<Option<SendableRecordBatchStream>>>,
    schema: Arc<Schema>,
}

impl OneShotPartitionStream {
    pub fn new(data: SendableRecordBatchStream) -> Self {
        let schema = data.schema();
        Self {
            data: Arc::new(Mutex::new(Some(data))),
            schema,
        }
    }
}

impl std::fmt::Debug for OneShotPartitionStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneShotPartitionStream")
            .field("schema", &self.schema)
            .finish()
    }
}

impl PartitionStream for OneShotPartitionStream {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut stream = self.data.lock().unwrap();
        stream
            .take()
            .expect("Attempt to consume a one shot dataframe multiple times")
    }
}

impl SessionContextExt for SessionContext {
    fn read_lance(
        &self,
        dataset: Arc<Dataset>,
        with_row_id: bool,
        with_row_addr: bool,
    ) -> datafusion::common::Result<DataFrame> {
        self.read_table(Arc::new(LanceTableProvider::new(
            dataset,
            with_row_id,
            with_row_addr,
        )))
    }

    fn read_one_shot(
        &self,
        data: SendableRecordBatchStream,
    ) -> datafusion::common::Result<DataFrame> {
        let schema = data.schema();
        let part_stream = Arc::new(OneShotPartitionStream::new(data));
        let provider = StreamingTable::try_new(schema, vec![part_stream])?;
        self.read_table(Arc::new(provider))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::AsArray,
        datatypes::{Int32Type, Int64Type, UInt64Type},
    };
    use arrow_array::record_batch;
    use datafusion::datasource::TableProvider;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use lance_core::datatypes::BlobHandling;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID};
    use lance_datagen::array;
    use rstest::rstest;

    use crate::{
        datafusion::LanceTableProvider,
        dataset::write::{InsertBuilder, WriteParams},
        utils::test::{DatagenExt, FragmentCount, FragmentRowCount},
    };

    #[rstest]
    #[case::all(None)]
    #[case::schema_order(Some(vec![0, 1, 2, 3]))]
    #[case::permuted(Some(vec![3, 1, 0, 2]))]
    #[case::lineage_only(Some(vec![1, 3]))]
    #[tokio::test]
    async fn table_provider_created_at_projection_preserves_order(
        #[case] projection: Option<Vec<usize>>,
    ) {
        let batch = record_batch!(("key", UInt32, [10, 11])).unwrap();
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        let provider = LanceTableProvider::new(Arc::new(dataset), true, true)
            .with_row_created_at_version()
            .unwrap()
            .with_blob_handling(BlobHandling::default());
        let context = SessionContext::new();
        let plan = provider
            .scan(&context.state(), projection.as_ref(), &[], None)
            .await
            .unwrap();
        let expected_schema = match &projection {
            Some(projection) => provider.schema().project(projection).unwrap(),
            None => provider.schema().as_ref().clone(),
        };
        assert_eq!(plan.schema().fields(), expected_schema.fields());
        let batches = collect(plan, context.task_ctx()).await.unwrap();
        let batch =
            arrow_select::concat::concat_batches(&Arc::new(expected_schema), &batches).unwrap();
        assert_eq!(batch.num_rows(), 2);
        for (name, expected) in [
            (ROW_ID, vec![0, 1]),
            (ROW_ADDR, vec![0, 1_u64 << 32]),
            (ROW_CREATED_AT_VERSION, vec![1, 1]),
        ] {
            if let Some(column) = batch.column_by_name(name) {
                assert_eq!(
                    column.as_primitive::<UInt64Type>().values().as_ref(),
                    expected
                );
            }
        }
    }

    #[tokio::test]
    pub async fn test_table_provider() {
        let test_uri = TempStrDir::default();
        let data = lance_datagen::gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("y", array::step_custom::<Int32Type>(0, 2))
            .into_dataset(
                &test_uri,
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        let ctx = SessionContext::new();

        ctx.register_table(
            "foo",
            Arc::new(LanceTableProvider::new(Arc::new(data), true, true)),
        )
        .unwrap();

        let df = ctx
            .sql("SELECT SUM(x) FROM foo WHERE y > 100")
            .await
            .unwrap();

        let results = df.collect().await.unwrap();
        assert_eq!(results.len(), 1);
        let results = results.into_iter().next().unwrap();
        assert_eq!(results.num_columns(), 1);
        assert_eq!(results.num_rows(), 1);
        // SUM(0..100) - SUM(0..50) = 3675
        assert_eq!(results.column(0).as_primitive::<Int64Type>().value(0), 3675);
    }

    #[tokio::test]
    async fn test_table_provider_rejects_invalid_batch_size() {
        let data = Arc::new(
            lance_datagen::gen_batch()
                .col("x", array::step::<Int32Type>())
                .into_dataset(
                    "memory://test_table_provider_rejects_invalid_batch_size",
                    FragmentCount::from(1),
                    FragmentRowCount::from(3),
                )
                .await
                .unwrap(),
        );

        for batch_size in [0, u32::MAX as usize + 1] {
            let provider =
                LanceTableProvider::new(data.clone(), false, false).with_batch_size(batch_size);
            let ctx = SessionContext::new();
            ctx.register_table("dataset", Arc::new(provider)).unwrap();

            let error = ctx
                .sql("SELECT x FROM dataset")
                .await
                .unwrap()
                .collect()
                .await
                .expect_err("invalid batch size should be rejected");
            assert!(
                error
                    .to_string()
                    .contains(&format!("batch_size must be between 1 and {}", u32::MAX))
            );
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::physical_plan::ChildrenPropertiesMode;
use datafusion::physical_plan::ReplaceChildrenOptions;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::StatisticsContext;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::index::DatasetIndexExt;
use arrow::datatypes::{Int32Type, Int64Type};
use arrow::{
    compute::concat_batches,
    datatypes::{Float32Type, UInt32Type, UInt64Type},
};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, Int64Array, LargeBinaryArray,
    ListArray, RecordBatch, RecordBatchIterator, StructArray, UInt32Array, cast::AsArray,
};
use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields};
use itertools::Itertools;
use lance_arrow::BLOB_META_KEY;
use lance_core::datatypes::OnMissing;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_datafusion::exec::OneShotExec;
use lance_datafusion::planner::Planner;
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{
        ScalarIndexParams,
        expression::{FilterPlan, create_filter_plan},
    },
};
use lance_select::result::IndexExprResultWireFormat;
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};
use rstest::rstest;
use tracing_subscriber::{
    Layer,
    layer::{Context, SubscriberExt},
};

use crate::{
    dataset::{
        ColumnAlteration, InsertBuilder, NewColumnTransform, WriteDestination, WriteMode,
        WriteParams,
    },
    index::loading::DatasetIndexInternalExt,
    io::exec::scalar_index::ScalarIndexExec,
    utils::test::{DatagenExt, FragmentCount, FragmentRowCount},
};

use super::*;

use super::options::*;
use super::stream::*;

#[derive(Clone, Default)]
struct MaskToOffsetRangesCounter {
    count: Arc<AtomicUsize>,
}

impl<S> Layer<S> for MaskToOffsetRangesCounter
where
    S: tracing::Subscriber,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _id: &tracing::span::Id,
        _ctx: Context<'_, S>,
    ) {
        if attrs.metadata().name() == "mask_to_offset_ranges" {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct TestFixture {
    _tmp_path: TempStrDir,
    dataset: Arc<Dataset>,
}

/// The test dataset first creates 200 rows and then 200 more, each
/// with 100 rows per fragment, for a total of 4 fragments.  The column
/// fully_indexed is indexed on all 4 fragments.  The column partly_indexed
/// is only indexed on the first 2 fragments.
///
/// The second fragment is then deleted, leaving a gap in the fragment sequence
/// The third fragment has a deletion file with 50 rows deleted.
///
/// The fragment ids are 0 (values 0..100), 2 (values 250..300), 3 (values 300..400)
impl TestFixture {
    async fn new() -> Self {
        let tmp_path = TempStrDir::default();

        let mut dataset = gen_batch()
            .col("fully_indexed", array::step::<UInt32Type>())
            .col("partly_indexed", array::step::<UInt64Type>())
            .col("not_indexed", array::step::<UInt32Type>())
            .col(
                "recheck_idx",
                array::cycle_utf8_literals(&["cat", "caterpillar", "dog"]),
            )
            .col("vector", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_dataset(
                tmp_path.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["fully_indexed"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["partly_indexed"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["recheck_idx"],
                IndexType::NGram,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let new_data = gen_batch()
            .col("fully_indexed", array::step_custom::<UInt32Type>(200, 1))
            .col("partly_indexed", array::step_custom::<UInt64Type>(200, 1))
            .col("not_indexed", array::step_custom::<UInt32Type>(200, 1))
            .into_reader_rows(RowCount::from(100), BatchCount::from(2))
            .try_collect()
            .unwrap();

        let mut dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset.clone())))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 100,
                ..Default::default()
            })
            .execute(new_data)
            .await
            .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::new().index_names(vec![
                "fully_indexed_idx".to_string(),
                "recheck_idx_idx".to_string(),
            ]))
            .await
            .unwrap();

        dataset
            .delete("fully_indexed >= 100 AND fully_indexed < 250")
            .await
            .unwrap();

        dataset.load_indices().await.unwrap();

        Self {
            _tmp_path: tmp_path,
            dataset: Arc::new(dataset),
        }
    }

    async fn index_input(&self, options: &FilteredReadOptions) -> Option<Arc<dyn ExecutionPlan>> {
        if let Some(filter) = &options.full_filter {
            let planner = Planner::new(Arc::new(self.dataset.schema().into()));
            let index_info = self.dataset.scalar_index_info().await.unwrap();
            let filter_plan = create_filter_plan(
                planner.optimize_expr(filter.clone()).unwrap(),
                &index_info,
                true,
            )
            .unwrap();
            if let Some(index_query) = filter_plan.index_query {
                Some(Arc::new(ScalarIndexExec::new(
                    self.dataset.clone(),
                    index_query,
                    IndexExprResultWireFormat::default(),
                )))
            } else {
                None
            }
        } else {
            None
        }
    }

    async fn make_plan(&self, options: FilteredReadOptions) -> FilteredReadExec {
        let index_input = self.index_input(&options).await;
        FilteredReadExec::try_new(self.dataset.clone(), options, index_input).unwrap()
    }

    async fn test_plan(&self, options: FilteredReadOptions, expected: &dyn Array) {
        let index_input = self.index_input(&options).await;
        let plan = FilteredReadExec::try_new(self.dataset.clone(), options, index_input).unwrap();

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();

        let batch = concat_batches(&schema, &batches).unwrap();

        assert_eq!(batch.num_rows(), expected.len());

        let col = batch.column(0);
        assert_eq!(col.as_ref(), expected);
    }

    fn frags(&self, ids: &[u32]) -> Arc<Vec<Fragment>> {
        Arc::new(
            ids.iter()
                .map(|id| {
                    self.dataset
                        .fragments()
                        .iter()
                        .find(|f| f.id == *id as u64)
                        .unwrap()
                        .clone()
                })
                .collect(),
        )
    }

    async fn filter_plan(&self, filter: &str, use_scalar_index: bool) -> FilterPlan {
        let arrow_schema = Arc::new(arrow_schema::Schema::from(self.dataset.schema()));
        let planner = Planner::new(arrow_schema);
        let expr = planner.parse_filter(filter).unwrap();
        let index_info = self.dataset.scalar_index_info().await.unwrap();
        create_filter_plan(
            planner.optimize_expr(expr).unwrap(),
            &index_info,
            use_scalar_index,
        )
        .unwrap()
    }
}

async fn dataset_with_bloom_filter_nulls() -> (TempStrDir, Arc<Dataset>) {
    let tmp_path = TempStrDir::default();
    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "value",
        arrow_schema::DataType::Int32,
        true,
    )]));
    let values: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(1),
        None,
        Some(2),
        None,
        Some(3),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());
    let mut dataset = Dataset::write(reader, tmp_path.as_str(), None)
        .await
        .unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::BloomFilter,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    (tmp_path, Arc::new(dataset))
}

fn u32s(ranges: Vec<Range<u32>>) -> Arc<dyn Array> {
    Arc::new(UInt32Array::from_iter_values(
        ranges.into_iter().flat_map(|r| r.into_iter()),
    ))
}

async fn metadata_pruning_dataset(uses_stable_row_ids: bool) -> (TempStrDir, Arc<Dataset>) {
    let tmp_path = TempStrDir::default();
    let dataset = Arc::new(
        gen_batch()
            .col("value", array::step::<UInt32Type>())
            .into_dataset_with_params(
                tmp_path.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: uses_stable_row_ids,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
    );
    assert_eq!(
        dataset.manifest().uses_stable_row_ids(),
        uses_stable_row_ids
    );
    (tmp_path, dataset)
}

fn index_result_input(result: IndexExprResult, fragments: &[Fragment]) -> Arc<dyn ExecutionPlan> {
    let covered: RoaringBitmap = fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    index_result_input_with_coverage(result, &covered)
}

fn index_result_input_with_coverage(
    result: IndexExprResult,
    covered: &RoaringBitmap,
) -> Arc<dyn ExecutionPlan> {
    let batch = result
        .serialize(covered, IndexExprResultWireFormat::default())
        .unwrap();
    let schema = batch.schema();
    let index_stream = futures::stream::once(async move { Ok(batch) });
    Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        index_stream,
    ))))
}

mod adaptive_readahead;
mod deletion_scan;
mod dynamic_filter_pushdown;
mod filter_eval;
mod index_and_pruning;
mod limit_and_range;
mod open_cache;
mod row_stream;

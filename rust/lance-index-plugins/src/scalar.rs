// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What the BTREE and RTREE plugins share: both wrap a `ScalarIndexPlugin`.

use std::sync::Arc;

use arrow_schema::SortOptions;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_common::DataFusionError;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ADDR;
use lance_core::cache::LanceCache;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::progress::noop_progress;
use lance_index::scalar::registry::{ScalarIndexPlugin, VALUE_COLUMN_NAME};
use lance_index::scalar::{AnyQuery, ScalarIndex, SearchResult};
use lance_index_api::{
    BatchStream, BuildJob, Error, FilterResult, Finished, FormatSupport, IndexDescriptor,
    IndexSegment, InputSpec, OpenContext, Order, OrderedRequest, ROW, Result, Rows, SegmentMeta,
    SegmentWriter, Split, Stage, Task, TaskInput, VALUE, Writes,
};

use crate::lent::{Scratch, open_store, rename_columns, with_names};
use crate::plugin_error;
use crate::rows::to_row_set;

/// Decodes the bytes a plugin's `plan_filter` produced.
type DecodeQuery = fn(&[u8]) -> Result<Box<dyn AnyQuery>>;

pub fn descriptor(plugin: &dyn ScalarIndexPlugin, details: &prost_types::Any) -> IndexDescriptor {
    IndexDescriptor {
        name: plugin.name().to_string(),
        plugin_version: env!("CARGO_PKG_VERSION").to_string(),
        formats: vec![FormatSupport {
            type_url: details.type_url.clone(),
            read_versions: 0..=plugin.version(),
            write_version: plugin.version(),
        }],
    }
}

pub async fn open(
    plugin: &dyn ScalarIndexPlugin,
    segment: &SegmentMeta,
    context: OpenContext,
    decode: DecodeQuery,
) -> Result<Arc<dyn IndexSegment>> {
    let (store, cache) = open_store(context);
    let details = prost_types::Any {
        type_url: segment.type_url.clone(),
        value: segment.details.to_vec(),
    };
    let index = plugin
        .load_index(store, &details, segment.version, None, &cache)
        .await
        .map_err(plugin_error)?;
    Ok(Arc::new(ScalarSegment {
        index,
        _cache: cache,
        decode,
    }))
}

/// The one stage these indices build in: each task turns some rows into a segment.
pub fn single_stage(
    plugin: &dyn ScalarIndexPlugin,
    job: &BuildJob,
    done: &[Finished],
    order: Order,
) -> Result<Option<Stage>> {
    // Reject bad parameters before any work starts.
    if let Some(trainer) = plugin.basic_trainer() {
        trainer
            .new_training_request(&job.params, &job.field)
            .map_err(|error| Error::Invalid(error.to_string()))?;
    }
    Ok(done.is_empty().then(|| Stage {
        name: "build".to_string(),
        split: Split::ByRows,
        rows: Some(InputSpec {
            order,
            rows: Rows::All,
        }),
        writes: Writes::Segment,
    }))
}

/// Train on the rows of `input`, then hand the files to the host.
pub async fn build(
    plugin: &dyn ScalarIndexPlugin,
    task: &Task,
    input: TaskInput,
    output: &dyn SegmentWriter,
) -> Result<SegmentMeta> {
    let trainer = plugin
        .basic_trainer()
        .ok_or_else(|| Error::NotSupported(format!("{} has no trainer", plugin.name())))?;
    let rows = input
        .rows
        .ok_or_else(|| Error::Invalid("this stage needs rows".to_string()))?;
    let request = trainer
        .new_training_request(&task.job.params, &task.job.field)
        .map_err(plugin_error)?;
    let scratch = Scratch::new();
    let created = trainer
        .train_index(
            to_training_stream(rows).await?,
            &scratch.store(),
            request,
            None,
            noop_progress(),
        )
        .await
        .map_err(plugin_error)?;
    scratch
        .publish(created.files.into_iter().map(|file| file.path), output)
        .await?;
    Ok(SegmentMeta {
        type_url: created.index_details.type_url,
        details: created.index_details.value.into(),
        version: created.index_version,
    })
}

/// Name the columns as Lance's trainers expect.
///
/// The trainers call row numbers addresses. Nothing they do depends on it.
pub async fn to_training_stream(rows: BatchStream) -> Result<SendableRecordBatchStream> {
    let rows = with_names(rows, [VALUE_COLUMN_NAME, ROW_ADDR]).await?;
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        rows.schema,
        rows.batches
            .map_err(|error| DataFusionError::External(Box::new(error))),
    )))
}

struct ScalarSegment {
    index: Arc<dyn ScalarIndex>,
    /// The index only holds a weak handle.
    _cache: LanceCache,
    decode: DecodeQuery,
}

#[async_trait]
impl IndexSegment for ScalarSegment {
    async fn filter(&self, query: Bytes) -> Result<FilterResult> {
        let query = (self.decode)(&query)?;
        let result = self
            .index
            .search(query.as_ref(), &NoOpMetricsCollector)
            .await
            .map_err(plugin_error)?;
        let (SearchResult::Exact(rows) | SearchResult::AtMost(rows)) = result else {
            return Err(Error::NotSupported(
                "this index can miss matching rows, which the contract does not allow".to_string(),
            ));
        };
        Ok(FilterResult {
            rows: to_row_set(&rows.true_rows()),
            nulls: to_row_set(rows.null_rows()),
        })
    }

    async fn ordered(&self, request: OrderedRequest) -> Result<BatchStream> {
        let index = self
            .index
            .as_ordered()
            .ok_or_else(|| Error::NotSupported("this index has no order".to_string()))?;
        let query = request
            .filter
            .map(|query| (self.decode)(&query))
            .transpose()?;
        let options = SortOptions {
            descending: request.descending,
            nulls_first: request.nulls_first,
        };
        let batches = index
            .search_ordered(query.as_deref(), options, Arc::new(NoOpMetricsCollector))
            .map_err(plugin_error)?;
        Ok(batches
            .map_err(plugin_error)
            .and_then(|batch| std::future::ready(rename_columns(&batch, [VALUE, ROW])))
            .boxed())
    }
}

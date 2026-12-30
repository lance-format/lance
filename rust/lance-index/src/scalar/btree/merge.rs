// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Ordered merging of BTree segment streams.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SortOptions;
use datafusion_common::DataFusionError;
use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::{
    ExecutionPlan, SendableRecordBatchStream,
    sorts::sort_preserving_merge::SortPreservingMergeExec, stream::RecordBatchStreamAdapter,
    union::UnionExec,
};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_datafusion_exec::{
    chunker::chunk_concat_stream,
    exec::{LanceExecutionOptions, OneShotExec, execute_plan},
};
use lance_index_utils::filter_keeps_nothing;
use lance_io::scheduler::SchedulerConfig;
use tokio::sync::Semaphore;

use super::{
    BTREE_PAGES_NAME, BTREE_ROW_ADDR_DOMAIN_VERSION, BTREE_ROW_ID_DOMAIN_VERSION, BTreeIndex,
    LazyIndexReader, filter_row_ids, merge_io_buffer_size, remap_row_ids, remap_row_ids_batch,
    train_btree_index,
};
use crate::{
    pbold,
    scalar::{CreatedIndex, IndexStore, OldIndexDataFilter, registry::VALUE_COLUMN_NAME},
};

impl BTreeIndex {
    /// Create a stream of all the data in the index, in the same format used to train the index
    pub(super) async fn data_stream(
        &self,
        readers: Option<Arc<Semaphore>>,
    ) -> Result<SendableRecordBatchStream> {
        let new_schema = Arc::new(self.train_schema());
        let new_schema_clone = new_schema.clone();
        let pages = if let Some(readers) = readers {
            // The ordered merge needs a head from every input. Holding a permit
            // across a yield would deadlock before it could consume those heads.
            let store = self.store.clone();
            let ranges = self.ranges_to_files.clone();
            let batch_size = self.batch_size;
            stream::iter(0..self.page_lookup.batch.num_rows() as u64)
                .then(move |page| {
                    let store = store.clone();
                    let readers = readers.clone();
                    let ranges = ranges.clone();
                    async move {
                        let _permit = readers.acquire().await.expect("merge owns the semaphore");
                        let (file, local_page) = if let Some(ranges) = &ranges {
                            let (file, base) = ranges
                                .get(&(page as u32))
                                .ok_or_else(|| Error::internal("missing BTree page range"))?;
                            (file.as_str(), page - u64::from(*base))
                        } else {
                            (BTREE_PAGES_NAME, page)
                        };
                        let reader = store.open_index_file(file).await?;
                        reader.read_record_batch(local_page, batch_size).await
                    }
                })
                .boxed()
        } else {
            let reader = LazyIndexReader::new(self.store.clone(), self.ranges_to_files.clone())
                .get()
                .await?;
            Self::page_stream(reader, self.batch_size, self.store.io_parallelism())
                .await?
                .map_ok(|(_, batch)| batch)
                .boxed()
        };
        let batches = pages
            .map_err(DataFusionError::from)
            .map_ok(move |batch| {
                RecordBatch::try_new(
                    new_schema.clone(),
                    vec![batch.column(0).clone(), batch.column(1).clone()],
                )
                .unwrap()
            })
            .boxed();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            new_schema_clone,
            batches,
        )))
    }

    /// Merge N source BTree segments plus an additional `new_data` stream into
    /// a single BTree under `dest_store`, without re-reading the dataset.
    pub async fn merge_segments(
        segments: &[Arc<Self>],
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("B-tree segment merge")?;
        let Some(first) = segments.first() else {
            return Err(Error::invalid_input(
                "cannot merge BTree index without at least one source segment".to_string(),
            ));
        };

        if old_data_filters.len() != segments.len() {
            return Err(Error::invalid_input(format!(
                "BTree merge: expected one old-data filter per source segment \
                 (segments={}, filters={})",
                segments.len(),
                old_data_filters.len()
            )));
        }

        for segment in segments.iter().skip(1) {
            if segment.data_type != first.data_type {
                return Err(Error::index(format!(
                    "cannot merge BTree segments with different value types ({:?} vs {:?})",
                    first.data_type, segment.data_type
                )));
            }
            if segment.results_are_row_addresses != first.results_are_row_addresses {
                return Err(Error::index(
                    "cannot merge BTree segments that disagree on whether they store row \
                     ids or row addresses -- rebuild them into one segment first"
                        .to_string(),
                ));
            }
        }

        let new_schema = new_data.schema();
        let value_column_index = new_schema.index_of(VALUE_COLUMN_NAME)?;
        let new_value_type = new_schema.field(value_column_index).data_type();
        if new_value_type != &first.data_type {
            return Err(Error::invalid_input(format!(
                "BTree merge: new_data value column type {:?} does not match \
                 segment value type {:?}",
                new_value_type, first.data_type
            )));
        }

        // Every source stream below is built before any is consumed, and `data_stream`
        // schedules a whole-file read eagerly. Each segment carries its own store, so without
        // rescoping the merge holds one full byte budget per source, none of it visible to
        // the memory pool. Divide one scheduler's budget among live sources.
        let num_sources = old_data_filters
            .iter()
            .filter(|filter| !filter_keeps_nothing(filter))
            .count() as u64;
        let source_io_buffer_size =
            merge_io_buffer_size(SchedulerConfig::default_io_buffer_bytes(), num_sources);

        // Small local and remote merges keep their sequential page streams.
        // In wide local merges a stream per page file would pin one FD each.
        const LOCAL_MERGE_FILES: usize = 32;
        let local_files: usize = segments
            .iter()
            .zip(old_data_filters)
            .filter(|(s, f)| s.store.readers_may_pin_local_files() && !filter_keeps_nothing(f))
            .map(|(s, _)| {
                s.ranges_to_files
                    .as_ref()
                    .map_or(1, |ranges| ranges.iter().count())
            })
            .sum();
        let readers =
            (local_files > LOCAL_MERGE_FILES).then(|| Arc::new(Semaphore::new(LOCAL_MERGE_FILES)));
        let mut inputs: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(segments.len() + 1);
        for (segment, old_data_filter) in segments.iter().zip(old_data_filters) {
            if filter_keeps_nothing(old_data_filter) {
                continue;
            }
            let segment = segment.with_io_buffer_size(source_io_buffer_size);
            let local_readers = readers
                .as_ref()
                .filter(|_| segment.store.readers_may_pin_local_files())
                .cloned();
            let stream = segment.data_stream(local_readers).await?;
            let stream = if let Some(frag_reuse_index) = segment.frag_reuse_index.clone() {
                // Legacy synchronous remapping path.
                remap_row_ids(stream, frag_reuse_index)
            } else if let Some(remapper) = segment.batch_remapper.clone() {
                // Tagged asynchronous path.
                remap_row_ids_batch(stream, remapper)
            } else {
                stream
            };
            let stream = match old_data_filter.clone() {
                Some(filter) => filter_row_ids(stream, filter),
                None => stream,
            };
            inputs.push(Arc::new(OneShotExec::new(stream)));
        }
        inputs.push(Arc::new(OneShotExec::new(new_data)));

        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_column_index)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        // UnionExec yields multiple partitions; SortPreservingMergeExec merges
        // them back into a single partition while preserving value-ordering.
        let unioned = UnionExec::try_new(inputs)?;
        let ordered = Arc::new(SortPreservingMergeExec::new([sort_expr].into(), unioned));
        let unchunked = execute_plan(
            ordered,
            LanceExecutionOptions {
                use_spilling: true,
                ..Default::default()
            },
        )?;
        let merged_stream = chunk_concat_stream(unchunked, first.batch_size as usize);

        let files =
            train_btree_index(merged_stream, dest_store, first.batch_size, None, None).await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default())
                .unwrap(),
            // Preserve the source segments' own domain (checked above to
            // agree) rather than the latest version this build can write:
            // merging row-id-domain segments (valid on a dataset without
            // stable row ids) must not silently flip the result to
            // address-domain.
            index_version: if first.results_are_row_addresses {
                BTREE_ROW_ADDR_DOMAIN_VERSION
            } else {
                BTREE_ROW_ID_DOMAIN_VERSION
            },
            files,
        })
    }
}

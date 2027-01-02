// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Ordered merging of BTree segment streams.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SortOptions;
use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::MemoryPool;
use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_datafusion_exec::byte_bounded_sort::byte_bounded_kway_merge_with_pressure_yield;
use lance_index_utils::filter_keeps_nothing;
use lance_io::scheduler::SchedulerConfig;
use tokio::sync::Semaphore;

use super::{
    BTREE_PAGES_NAME, BTREE_ROW_ADDR_DOMAIN_VERSION, BTREE_ROW_ID_DOMAIN_VERSION, BTreeIndex,
    BTreeWriteOptions, LazyIndexReader, btree_merge_batch_budget, filter_row_ids,
    merge_io_buffer_size, remap_row_ids, remap_row_ids_batch, write_btree_index_with_memory_pool,
};
use crate::{
    pbold,
    scalar::{
        CreatedIndex, IndexStore, OldIndexDataFilter,
        memory_pool::{
            ScalarMemoryStats, accounted_prefetch_stream, accounted_rechunk_stream,
            default_scalar_memory_pool, pool_limit_bytes, runtime_env_with_memory_pool,
        },
        registry::VALUE_COLUMN_NAME,
    },
};

impl BTreeIndex {
    /// Create a stream of all the data in the index, in the same format used to
    /// train the index.
    #[cfg(test)]
    pub(super) async fn data_stream(
        &self,
        readers: Option<Arc<Semaphore>>,
    ) -> Result<SendableRecordBatchStream> {
        self.data_stream_with_batch_bytes(readers, None, false, None)
            .await
    }

    /// Create a stream of all the data in the index, in the same format used to
    /// train the index, optionally bounding decoded batch sizes before
    /// materialization.
    pub(super) async fn data_stream_with_batch_bytes(
        &self,
        readers: Option<Arc<Semaphore>>,
        per_input_batch_bytes: Option<usize>,
        constrained: bool,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<SendableRecordBatchStream> {
        let new_schema = Arc::new(self.train_schema());
        let new_schema_clone = new_schema.clone();
        let pages = if let Some(readers) = readers {
            // Wide local merges: avoid pinning one FD per page file by opening
            // each physical partition file on demand under the semaphore,
            // reading compact byte-bounded sub-ranges, and dropping the reader
            // and permit immediately between yields. Never calls `num_rows()`
            // on `LazyRangedIndexReader` and preserves short partition tails.
            let files: VecDeque<String> = if let Some(ranges) = &self.ranges_to_files {
                ranges.iter().map(|(_, (file, _))| file.clone()).collect()
            } else {
                VecDeque::from([BTREE_PAGES_NAME.to_string()])
            };
            let store = self.store.clone();
            let batch_size = self.batch_size;
            let state = (files, None::<(String, usize, usize)>);
            stream::try_unfold(state, move |(mut files, mut current)| {
                let store = store.clone();
                let readers = readers.clone();
                async move {
                    loop {
                        let (file_name, mut next_row, file_num_rows) = match current.take() {
                            Some(cur) => cur,
                            None => {
                                let Some(file_name) = files.pop_front() else {
                                    return Ok(None);
                                };
                                let file_num_rows = {
                                    let _permit =
                                        readers.acquire().await.expect("merge owns the semaphore");
                                    let reader = store.open_index_file(&file_name).await?;
                                    reader.num_rows()
                                };
                                if file_num_rows == 0 {
                                    continue;
                                }
                                (file_name, 0usize, file_num_rows)
                            }
                        };

                        let page_end = next_row
                            .saturating_add(batch_size as usize)
                            .min(file_num_rows);
                        if next_row >= page_end {
                            continue;
                        }

                        let maybe_batch = {
                            let _permit =
                                readers.acquire().await.expect("merge owns the semaphore");
                            let reader = store.open_index_file(&file_name).await?;
                            let reader = match per_input_batch_bytes {
                                Some(bytes) => {
                                    reader.with_batch_size_bytes(bytes as u64).unwrap_or(reader)
                                }
                                None => reader,
                            };
                            let mut sub_stream = reader
                                .read_range_stream(next_row..page_end, None, batch_size, 1)
                                .await?;
                            sub_stream.try_next().await?
                        };

                        match maybe_batch {
                            Some(batch) if batch.num_rows() > 0 => {
                                next_row = next_row.saturating_add(batch.num_rows());
                                if next_row < file_num_rows {
                                    current = Some((file_name, next_row, file_num_rows));
                                }
                                return Ok(Some((batch, (files, current))));
                            }
                            _ => {
                                // Current physical file produced no more rows; advance to next.
                                continue;
                            }
                        }
                    }
                }
            })
            .boxed()
        } else {
            let reader = LazyIndexReader::new(self.store.clone(), self.ranges_to_files.clone())
                .get()
                .await?;
            let reader = match per_input_batch_bytes {
                Some(bytes) => reader.with_batch_size_bytes(bytes as u64).unwrap_or(reader),
                None => reader,
            };
            let readahead = if constrained {
                1u32
            } else {
                u32::try_from(self.store.io_parallelism().max(1)).unwrap_or(u32::MAX)
            };
            reader
                .read_record_batch_stream(self.batch_size, readahead)
                .await?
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
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(new_schema_clone, batches));
        Ok(match (per_input_batch_bytes, memory_pool) {
            (Some(bytes), Some(pool)) => {
                accounted_rechunk_stream(stream, bytes, pool, "BTreeMergeInputRechunk", Some(0))
            }
            _ => stream,
        })
    }

    /// Merge N source BTree segments plus an additional `new_data` stream into
    /// a single BTree under `dest_store`, without re-reading the dataset.
    pub async fn merge_segments(
        segments: &[Arc<Self>],
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
    ) -> Result<CreatedIndex> {
        Self::merge_segments_with_memory_pool(
            segments,
            new_data,
            dest_store,
            old_data_filters,
            default_scalar_memory_pool(),
        )
        .await
    }

    /// Workspace-internal hook threading an explicit per-build DataFusion
    /// `MemoryPool` through BTree segment merge, k-way merge, and index writing.
    #[doc(hidden)]
    pub async fn merge_segments_with_memory_pool(
        segments: &[Arc<Self>],
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        memory_pool: Arc<dyn MemoryPool>,
    ) -> Result<CreatedIndex> {
        let (created, _stats) = Self::merge_segments_with_memory_pool_and_stats(
            segments,
            new_data,
            dest_store,
            old_data_filters,
            memory_pool,
        )
        .await?;
        Ok(created)
    }

    pub(super) async fn merge_segments_with_memory_pool_and_stats(
        segments: &[Arc<Self>],
        mut new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        memory_pool: Arc<dyn MemoryPool>,
    ) -> Result<(CreatedIndex, Arc<ScalarMemoryStats>)> {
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

        // Pull `new_data`'s first non-empty batch FIRST so any upstream sort
        // sharing `memory_pool` completes Phase 1 with 100% of the pool before
        // we size merge bounds or open source segment streams.
        let first_new_batch = loop {
            match new_data.try_next().await? {
                Some(b) if b.num_rows() == 0 => continue,
                Some(b) => break Some(b),
                None => break None,
            }
        };

        let live_segments = old_data_filters
            .iter()
            .filter(|filter| !filter_keeps_nothing(filter))
            .count();
        let num_inputs = live_segments + usize::from(first_new_batch.is_some());
        let (per_input_batch_bytes, constrained) =
            btree_merge_batch_budget(memory_pool.as_ref(), num_inputs);
        let source_io_buffer_size = if constrained {
            let constrained_total = pool_limit_bytes(memory_pool.as_ref())
                .map(|l| (l / 4).clamp(1024 * 1024, 16 * 1024 * 1024) as u64)
                .unwrap_or_else(SchedulerConfig::default_io_buffer_bytes);
            (constrained_total / (live_segments.max(1) as u64)).max(1024 * 1024)
        } else {
            merge_io_buffer_size(
                SchedulerConfig::default_io_buffer_bytes(),
                live_segments as u64,
            )
        };
        let target_output_bytes = per_input_batch_bytes;
        let write_opts = BTreeWriteOptions::for_pool(memory_pool.as_ref());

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

        let parallel_prefetch = !constrained && num_inputs <= 16;
        let prefetch_max_bytes = per_input_batch_bytes.min(2 * 1024 * 1024);
        let input_batch_bytes = if parallel_prefetch {
            prefetch_max_bytes
        } else {
            per_input_batch_bytes
        };
        let mut inputs: Vec<SendableRecordBatchStream> = Vec::with_capacity(num_inputs);
        for (segment, old_data_filter) in segments.iter().zip(old_data_filters) {
            if filter_keeps_nothing(old_data_filter) {
                continue;
            }
            let segment = segment.with_io_buffer_size(source_io_buffer_size);
            let local_readers = readers
                .as_ref()
                .filter(|_| segment.store.readers_may_pin_local_files())
                .cloned();
            let stream = segment
                .data_stream_with_batch_bytes(
                    local_readers,
                    Some(input_batch_bytes),
                    constrained,
                    Some(memory_pool.clone()),
                )
                .await?;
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
            let stream = if parallel_prefetch {
                accounted_prefetch_stream(
                    stream,
                    memory_pool.clone(),
                    "BTreeMergeInputPrefetch",
                    prefetch_max_bytes,
                )
            } else {
                stream
            };
            inputs.push(stream);
        }

        if let Some(first_batch) = first_new_batch {
            let chained = stream::iter(std::iter::once(Ok(first_batch))).chain(new_data);
            let new_stream: SendableRecordBatchStream =
                Box::pin(RecordBatchStreamAdapter::new(new_schema.clone(), chained));
            let new_stream = accounted_rechunk_stream(
                new_stream,
                input_batch_bytes,
                memory_pool.clone(),
                "BTreeMergeNewDataRechunk",
                Some(value_column_index),
            );
            let new_stream = if parallel_prefetch {
                accounted_prefetch_stream(
                    new_stream,
                    memory_pool.clone(),
                    "BTreeMergeNewDataPrefetch",
                    prefetch_max_bytes,
                )
            } else {
                new_stream
            };
            inputs.push(new_stream);
        }

        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_column_index)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let runtime_env = runtime_env_with_memory_pool(memory_pool.clone(), None)?;
        let merged_stream = byte_bounded_kway_merge_with_pressure_yield(
            inputs,
            new_schema,
            [sort_expr].into(),
            target_output_bytes,
            first.batch_size as usize,
            memory_pool.clone(),
            runtime_env,
            "BTreeMerge",
        )
        .await?;

        let stats = Arc::new(ScalarMemoryStats::default());

        let files = write_btree_index_with_memory_pool(
            merged_stream,
            dest_store,
            first.batch_size,
            None,
            None,
            memory_pool,
            write_opts,
            stats.clone(),
        )
        .await?;

        Ok((
            CreatedIndex {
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
            },
            stats,
        ))
    }
}

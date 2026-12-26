// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Overwriting existing columns from a stream aligned with a fragment's live
//! rows. See [`FileFragment::update_columns_from_stream`].

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema, SchemaRef};
use datafusion::execution::SendableRecordBatchStream;
use futures::StreamExt;
use lance_arrow::{FieldExt, RecordBatchExt};
use lance_core::datatypes::{
    BLOB_V2_LOGICAL_FIELDS, BLOB_V2_LOGICAL_MINIMAL_FIELDS, OnMissing, OnTypeMismatch, Schema,
};
use lance_core::memory::cgroup_memory_limit_bytes;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result, is_system_column};
use lance_datafusion::utils::StreamingWriteSource;
use lance_file::version::ConcreteFileVersion;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table_runtime::write::representation::TableRepresentation;
use roaring::RoaringBitmap;

use super::{FileFragment, FragmentUpdateColumnsResult, duplicate_field_path, relax_nullability};
use crate::dataset::merge_join::accounting::full_batch_row_bytes;
use crate::dataset::merge_join::cgroup_default_pool_size;
use crate::dataset::merge_join::spill::{
    maybe_trim_allocator_after_wide_chunk, release_new_fragment_data_files_page_cache,
    should_sync_dirty_page_cache,
};
use crate::dataset::utils::SchemaAdapter;

/// How the source's columns map onto the fragment, worked out before any
/// batch is pulled.
struct AlignedColumns {
    /// The source schema every batch must match.
    source_schema: SchemaRef,
    row_addr_index: usize,
    /// Positions of the value columns in the source, in source order.
    value_indices: Vec<usize>,
    /// The fields written, resolved against the dataset schema.
    write_schema: Schema,
    /// `write_schema` as Arrow, with nullability relaxed.
    write_arrow_schema: SchemaRef,
    /// Converts strings and binaries to the types of the dataset schema.
    representation: Option<TableRepresentation>,
    /// Converts the value columns to the form the file stores them in.
    adapter: SchemaAdapter,
    /// Fed back to the updater for a read batch with no live rows.
    empty_values: RecordBatch,
}

impl FileFragment {
    /// Overwrite existing columns of this fragment from a stream aligned with
    /// its live rows.
    ///
    /// `source` carries `_rowaddr` plus the columns to overwrite, and yields
    /// every live row of the fragment exactly once, in ascending `_rowaddr`
    /// order (what an in-order scan of the fragment, the default, returns).
    /// Each row's `_rowaddr` is checked against the row it lands on, so a
    /// stream that skips, reorders, or adds a row is rejected instead of
    /// writing values onto other rows. Columns are replaced whole: a struct
    /// must be supplied with all of its children. Blob v2 columns take the
    /// logical layout (`data`, `uri`, and optionally `position` and `size`).
    ///
    /// Unlike [`Self::update_columns`], there is no join and the old values
    /// are never read, so column payload memory is bounded by the stream's
    /// batch size and `batch_size` rather than by the fragment. Alignment
    /// bookkeeping retains a bitmap of the live row offsets, so total memory
    /// is not independent of fragment size. Unlike
    /// [`Self::write_columns`], deleted rows are not supplied. The legacy file
    /// format is not supported.
    ///
    /// `batch_size` sets how many rows are processed at a time.
    ///
    /// Commit the result as [`Self::update_columns_with_offsets`] does: an
    /// `Operation::Update` with `UpdateMode::RewriteColumns`, passing
    /// `matched_offsets` as `updated_fragment_offsets`, against the version the
    /// fragment was read from. Without `RewriteColumns`, a data overlay on a
    /// rewritten field keeps overriding the new values; without it or the
    /// offsets, a dataset with stable row ids does not advance
    /// `_row_last_updated_at_version`.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use std::sync::Arc;
    /// # use arrow_array::RecordBatchReader;
    /// # use lance::Result;
    /// # use lance::dataset::fragment::FileFragment;
    /// # use lance::dataset::transaction::{Operation, UpdateMode, UpdatedFragmentOffsets};
    /// # use lance::dataset::{Dataset, WriteDestination};
    /// # async fn rewrite(
    /// #     dataset: Arc<Dataset>,
    /// #     values: Box<dyn RecordBatchReader + Send>,
    /// # ) -> Result<Dataset> {
    /// let fragment = dataset.get_fragment(0).unwrap();
    /// let update = fragment.update_columns_from_stream(values, None).await?;
    /// let offsets = HashMap::from([(update.fragment.id, update.matched_offsets)]);
    /// let operation = Operation::Update {
    ///     removed_fragment_ids: vec![],
    ///     updated_fragments: vec![update.fragment],
    ///     new_fragments: vec![],
    ///     fields_modified: update.fields_modified,
    ///     compacted_sstables: vec![],
    ///     fields_for_preserving_frag_bitmap: vec![],
    ///     mem_wal_dir_id: None,
    ///     update_mode: Some(UpdateMode::RewriteColumns),
    ///     inserted_rows_filter: None,
    ///     updated_fragment_offsets: Some(UpdatedFragmentOffsets(offsets)),
    /// };
    /// let read_version = dataset.version().version;
    /// Dataset::commit(
    ///     WriteDestination::Dataset(dataset),
    ///     operation,
    ///     Some(read_version),
    ///     None,
    ///     None,
    ///     Default::default(),
    ///     false,
    /// )
    /// .await
    /// # }
    /// ```
    pub async fn update_columns_from_stream(
        &self,
        source: impl StreamingWriteSource,
        batch_size: Option<u32>,
    ) -> Result<FragmentUpdateColumnsResult> {
        let columns = self.aligned_columns(source.arrow_schema())?;
        let mut stream = source.into_stream();
        let mut updater = self
            .updater::<String>(
                Some(&[]),
                Some((columns.write_schema.clone(), self.schema().clone())),
                batch_size,
                None,
            )
            .await?;

        let pool_size = usize::try_from(cgroup_default_pool_size(cgroup_memory_limit_bytes()))
            .unwrap_or(usize::MAX);
        let output_batch_budget = (pool_size / 8).max(1);
        let sync_dirty = should_sync_dirty_page_cache(Some(pool_size));
        let mut matched_offsets = RoaringBitmap::new();
        let mut fragment_bytes_written = 0usize;
        let written = async {
            let mut leftover = None;
            let mut rows_consumed = 0usize;
            // An empty projection reads only the live rows' `_rowaddr`.
            while let Some(batch) = updater.next().await? {
                let expected = batch[ROW_ADDR].as_primitive::<UInt64Type>().clone();
                if expected.is_empty() {
                    updater
                        .write_batch_chunk_bounded(
                            columns.empty_values.clone(),
                            output_batch_budget,
                        )
                        .await?;
                    updater.finish_batch_chunks(output_batch_budget).await?;
                    continue;
                }

                // Stream aligned rows one bounded chunk at a time directly into the updater
                // instead of accumulating a Vec<RecordBatch> for the entire `expected.len()`.
                let mut part_start = 0usize;
                while part_start < expected.len() {
                    let remaining = expected.len() - part_start;
                    let part = next_aligned_chunk(
                        self.id(),
                        &columns.source_schema,
                        &mut stream,
                        &mut leftover,
                        remaining,
                        output_batch_budget,
                    )
                    .await?;
                    let part_rows = part.num_rows();
                    self.check_alignment(
                        &expected.slice(part_start, part_rows),
                        &part,
                        &columns,
                        rows_consumed + part_start,
                    )?;
                    let values = self.value_columns(&part, &columns)?;
                    let chunk_bytes = values.get_array_memory_size();
                    fragment_bytes_written = fragment_bytes_written.saturating_add(chunk_bytes);
                    updater
                        .write_batch_chunk_bounded(values, output_batch_budget)
                        .await?;
                    maybe_trim_allocator_after_wide_chunk(chunk_bytes, output_batch_budget);
                    part_start += part_rows;
                }
                debug_assert_eq!(part_start, expected.len());
                rows_consumed += part_start;
                matched_offsets.extend(
                    expected
                        .values()
                        .iter()
                        .map(|addr| RowAddress::from(*addr).row_offset()),
                );
                updater.finish_batch_chunks(output_batch_budget).await?;
            }
            self.check_exhausted(&mut stream, leftover).await?;
            updater.finish().await
        }
        .await;
        let mut fragment = match written {
            Ok(fragment) => {
                release_new_fragment_data_files_page_cache(
                    &self.dataset,
                    self,
                    &fragment,
                    fragment_bytes_written,
                    sync_dirty,
                )
                .await;
                fragment
            }
            Err(err) => {
                updater.cleanup_unfinished_writer().await;
                return Err(err);
            }
        };

        // The updater writes one file holding every replaced field, appended
        // after the fragment's existing files.
        if fragment.files.len() != self.metadata().files.len() + 1 {
            return Err(Error::internal(format!(
                "update_columns_from_stream wrote no data file for fragment {}",
                self.id()
            )));
        }
        let (written_file, existing_files) = fragment.files.split_last_mut().unwrap();
        let written_fields = written_file.fields.clone();
        for file in existing_files {
            if file
                .fields
                .iter()
                .any(|field| written_fields.contains(field))
            {
                file.fields = file
                    .fields
                    .iter()
                    .map(|field| {
                        if written_fields.contains(field) {
                            TOMBSTONE_FIELD_ID
                        } else {
                            *field
                        }
                    })
                    .collect::<Vec<_>>()
                    .into();
            }
        }
        fragment
            .files
            .retain(|file| file.fields.iter().any(|&field| field != TOMBSTONE_FIELD_ID));

        // An index can target a logical parent (such as a geometry) that has no
        // field ID in the written file, so report every field of the write
        // schema, as `update_columns` does, for commit to invalidate it.
        Ok(FragmentUpdateColumnsResult {
            fragment,
            fields_modified: columns
                .write_schema
                .fields_pre_order()
                .filter_map(|field| u32::try_from(field.id).ok())
                .collect(),
            matched_offsets,
        })
    }

    fn aligned_columns(&self, source_schema: SchemaRef) -> Result<AlignedColumns> {
        let id = self.id();
        // Legacy files keep no validity for lists, fixed-size lists, fixed-size
        // binary or strings, and read an empty string back as null, so values
        // written there do not all read back as supplied.
        let write_version = self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format();
        if write_version == ConcreteFileVersion::V1 {
            return Err(Error::not_supported(format!(
                "update_columns_from_stream is not supported for fragment {id} in the legacy \
                 file format"
            )));
        }
        if let Some(duplicate) = duplicate_field_path(source_schema.fields(), "") {
            return Err(Error::invalid_input(format!(
                "column '{duplicate}' appears twice in the stream for fragment {id}"
            )));
        }
        let row_addr_index = source_schema.index_of(ROW_ADDR).map_err(|_| {
            Error::invalid_input(format!(
                "the stream for fragment {id} has no '{ROW_ADDR}' column naming the row each \
                 value belongs to"
            ))
        })?;
        let row_addr_type = source_schema.field(row_addr_index).data_type();
        if row_addr_type != &DataType::UInt64 {
            return Err(Error::invalid_input(format!(
                "'{ROW_ADDR}' in the stream for fragment {id} must be UInt64, got {row_addr_type}"
            )));
        }

        let value_indices = (0..source_schema.fields().len())
            .filter(|&index| index != row_addr_index)
            .collect::<Vec<_>>();
        if value_indices.is_empty() {
            return Err(Error::invalid_input(format!(
                "the stream for fragment {id} has no columns to update besides '{ROW_ADDR}'"
            )));
        }
        for &index in &value_indices {
            let name = source_schema.field(index).name();
            if is_system_column(name) {
                return Err(Error::invalid_input(format!(
                    "column '{name}' is a reserved metadata column and cannot be updated"
                )));
            }
            if !self.schema().fields.iter().any(|field| &field.name == name) {
                return Err(Error::invalid_input(format!(
                    "column '{name}' does not exist in fragment {id}"
                )));
            }
        }

        let value_schema = Arc::new(source_schema.project(&value_indices)?);
        let representation =
            TableRepresentation::try_new(&value_schema, self.schema(), write_version);
        let value_schema = match &representation {
            Some(representation) => representation.schema().clone(),
            None => value_schema,
        };
        let supplied = self.schema().project_by_schema(
            value_schema.as_ref(),
            OnMissing::Error,
            OnTypeMismatch::Error,
        )?;
        // Supplying part of a struct would leave the rest of it in the old
        // file, under a parent whose validity now comes from the new one.
        for field in &supplied.fields {
            let mut supplied_ids = Schema {
                fields: vec![field.clone()],
                metadata: Default::default(),
            }
            .field_ids();
            let mut declared_ids = self.schema().project_by_ids(&[field.id], true).field_ids();
            supplied_ids.sort_unstable();
            declared_ids.sort_unstable();
            if supplied_ids != declared_ids {
                return Err(Error::invalid_input(format!(
                    "column '{}' must be supplied whole, but the stream for fragment {id} omits \
                     some of its nested fields",
                    field.name
                )));
            }
        }

        // The fields as the manifest defines them, in its order. Batches are
        // projected onto this by name, so struct children may arrive in any
        // order; nullability is the writer's to enforce against the data.
        let top_level_ids = supplied
            .fields
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>();
        let write_schema = self.schema().project_by_ids(&top_level_ids, true);
        let write_fields = ArrowSchema::from(&write_schema)
            .fields()
            .iter()
            .map(|target| {
                let source = value_schema.field_with_name(target.name())?;
                with_source_blob_layout(&relax_nullability(target), source)
            })
            .collect::<Result<Vec<_>>>()?;
        let write_arrow_schema = Arc::new(ArrowSchema::new(write_fields));

        Ok(AlignedColumns {
            source_schema,
            row_addr_index,
            value_indices,
            write_schema,
            representation,
            adapter: SchemaAdapter::new(value_schema),
            empty_values: RecordBatch::new_empty(write_arrow_schema.clone()),
            write_arrow_schema,
        })
    }

    /// `supplied` must name, row for row, the live rows in `expected`.
    /// `rows_consumed` is the stream position of its first row.
    fn check_alignment(
        &self,
        expected: &UInt64Array,
        supplied: &RecordBatch,
        columns: &AlignedColumns,
        rows_consumed: usize,
    ) -> Result<()> {
        let supplied_addrs = supplied
            .column(columns.row_addr_index)
            .as_primitive::<UInt64Type>();
        if let Some(row) = (0..supplied_addrs.len()).find(|&row| supplied_addrs.is_null(row)) {
            return Err(Error::invalid_input(format!(
                "stream row {} for fragment {} has a null '{ROW_ADDR}'",
                rows_consumed + row,
                self.id()
            )));
        }
        let mismatch = expected
            .values()
            .iter()
            .zip(supplied_addrs.values().iter())
            .position(|(expected, supplied)| expected != supplied);
        if let Some(row) = mismatch {
            return Err(Error::invalid_input(format!(
                "stream row {} for fragment {} has '{ROW_ADDR}' {}, but the live row at that \
                 position is {}; the stream must supply every live row once, in ascending \
                 '{ROW_ADDR}' order",
                rows_consumed + row,
                self.id(),
                RowAddress::from(supplied_addrs.value(row)),
                RowAddress::from(expected.value(row)),
            )));
        }
        Ok(())
    }

    /// The columns to write, in the form and field order the file stores them.
    fn value_columns(
        &self,
        supplied: &RecordBatch,
        columns: &AlignedColumns,
    ) -> Result<RecordBatch> {
        let values = supplied.project(&columns.value_indices)?;
        let values = match &columns.representation {
            Some(representation) => representation.convert_batch(&values)?,
            None => values,
        };
        let values = columns
            .adapter
            .to_physical_batch(values)?
            .project_by_schema(&columns.write_arrow_schema)?;
        Ok(values)
    }

    /// Every live row has been written, so the stream must have nothing left.
    async fn check_exhausted(
        &self,
        stream: &mut SendableRecordBatchStream,
        leftover: Option<RecordBatch>,
    ) -> Result<()> {
        let surplus = || {
            Error::invalid_input(format!(
                "the stream for fragment {} has more rows than the fragment has live rows",
                self.id()
            ))
        };
        if leftover.is_some_and(|batch| batch.num_rows() > 0) {
            return Err(surplus());
        }
        while let Some(batch) = stream.next().await {
            if batch?.num_rows() > 0 {
                return Err(surplus());
            }
        }
        Ok(())
    }
}

/// Pull one non-empty aligned chunk (at most `max_rows` rows and bounded by
/// `max_chunk_bytes`, always advancing by at least 1 row) from `stream`, carrying
/// any remainder in `leftover`.
async fn next_aligned_chunk(
    fragment_id: usize,
    source_schema: &SchemaRef,
    stream: &mut SendableRecordBatchStream,
    leftover: &mut Option<RecordBatch>,
    max_rows: usize,
    max_chunk_bytes: usize,
) -> Result<RecordBatch> {
    let budget = max_chunk_bytes.max(1);
    loop {
        let batch = match leftover.take() {
            Some(batch) => batch,
            None => {
                let batch = stream.next().await.ok_or_else(|| {
                    Error::invalid_input(format!(
                        "the stream for fragment {fragment_id} ended before supplying a row for \
                         every live row"
                    ))
                })??;
                check_batch_schema(fragment_id, source_schema, &batch)?;
                batch
            }
        };
        // Rebuilt against the declared schema for every sub-batch, not just a
        // concatenated one: field metadata such as the JSON extension decides
        // the physical conversion, and a batch may arrive without it.
        let batch = RecordBatch::try_new(source_schema.clone(), batch.columns().to_vec())?;
        let batch_rows = batch.num_rows();
        if batch_rows == 0 {
            continue;
        }
        let capped_rows = batch_rows.min(max_rows);
        let take_rows = if capped_rows > 1 && batch.get_array_memory_size() > budget {
            let mut take = 0usize;
            let mut acc_bytes = 0usize;
            while take < capped_rows {
                let row_bytes = full_batch_row_bytes(&batch, take);
                if take > 0 && acc_bytes.saturating_add(row_bytes) > budget {
                    break;
                }
                acc_bytes = acc_bytes.saturating_add(row_bytes);
                take += 1;
            }
            take.max(1)
        } else {
            capped_rows
        };

        if take_rows < batch_rows {
            *leftover = Some(batch.slice(take_rows, batch_rows - take_rows));
            return Ok(batch.slice(0, take_rows));
        }
        return Ok(batch);
    }
}

/// Columns are taken by position, so a batch whose columns differ from the
/// declared schema would write each column's values under another's field.
fn check_batch_schema(
    fragment_id: usize,
    source_schema: &SchemaRef,
    batch: &RecordBatch,
) -> Result<()> {
    let declared = source_schema.fields();
    let actual = batch.schema_ref().fields();
    let matches = declared.len() == actual.len()
        && declared
            .iter()
            .zip(actual.iter())
            .all(|(declared, actual)| {
                declared.name() == actual.name() && declared.data_type() == actual.data_type()
            });
    if matches {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "a batch in the stream for fragment {fragment_id} does not match the stream schema: \
         expected {}, got {}",
        ArrowSchema::new(declared.clone()),
        ArrowSchema::new(actual.clone()),
    )))
}

/// `target` with each blob v2 node, at any depth, given the logical layout
/// the source supplies, so projecting onto it keeps `position` and `size`
/// instead of cutting the struct down to the manifest's `data, uri`.
fn with_source_blob_layout(target: &ArrowField, source: &ArrowField) -> Result<ArrowField> {
    let nested = |target: &ArrowField, source: &ArrowField| {
        with_source_blob_layout(target, source).map(Arc::new)
    };
    let data_type = match (target.data_type(), source.data_type()) {
        _ if target.is_blob_v2() => DataType::Struct(logical_blob_children(target, source)?),
        (DataType::Struct(targets), DataType::Struct(sources)) => DataType::Struct(
            targets
                .iter()
                .map(
                    |target| match sources.iter().find(|s| s.name() == target.name()) {
                        Some(source) => nested(target, source),
                        None => Ok(target.clone()),
                    },
                )
                .collect::<Result<Vec<_>>>()?
                .into(),
        ),
        (DataType::List(target), DataType::List(source)) => DataType::List(nested(target, source)?),
        (DataType::LargeList(target), DataType::LargeList(source)) => {
            DataType::LargeList(nested(target, source)?)
        }
        (DataType::FixedSizeList(target, size), DataType::FixedSizeList(source, _)) => {
            DataType::FixedSizeList(nested(target, source)?, *size)
        }
        (DataType::Map(target, sorted), DataType::Map(source, _)) => {
            DataType::Map(nested(target, source)?, *sorted)
        }
        _ => return Ok(target.clone()),
    };
    Ok(target.clone().with_data_type(data_type))
}

/// The logical blob layout whose children the source names, in canonical
/// order. Prepared and descriptor input are refused: their packed and
/// dedicated rows point at sidecars relative to a data file the caller cannot
/// know the name of.
fn logical_blob_children(target: &ArrowField, source: &ArrowField) -> Result<Fields> {
    let supplied = match source.data_type() {
        DataType::Struct(children) => children
            .iter()
            .map(|child| (child.name().as_str(), child.data_type()))
            .collect::<HashSet<_>>(),
        _ => HashSet::new(),
    };
    for layout in [&*BLOB_V2_LOGICAL_MINIMAL_FIELDS, &*BLOB_V2_LOGICAL_FIELDS] {
        if supplied.len() == layout.len()
            && layout
                .iter()
                .all(|f| supplied.contains(&(f.name().as_str(), f.data_type())))
        {
            return Ok(layout
                .iter()
                .map(|field| Arc::new(relax_nullability(field)))
                .collect());
        }
    }
    Err(Error::invalid_input(format!(
        "blob column '{}' must be supplied as logical blobs (data, uri, and optionally \
         position and size), got {}",
        target.name(),
        source.data_type()
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::{Int32Array, UInt64Array};
    use datafusion::error::DataFusionError;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;

    use super::*;

    /// One updater batch may be fed from several source batches. They must stay
    /// separate on the way to the writer, and each must carry the declared
    /// schema so per-batch conversion sees its field metadata.
    #[tokio::test]
    async fn test_next_aligned_rows_preserves_sub_batches_and_metadata() {
        let metadata = HashMap::from([("test.metadata".to_string(), "declared".to_string())]);
        let declared = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(ROW_ADDR, DataType::UInt64, true),
            ArrowField::new("v", DataType::Int32, true).with_metadata(metadata),
        ]));
        let bare = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(ROW_ADDR, DataType::UInt64, true),
            ArrowField::new("v", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            bare,
            vec![
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
                Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
            ],
        )
        .unwrap();
        let batches = vec![
            Ok::<_, DataFusionError>(batch.slice(0, 2)),
            Ok(batch.slice(2, 2)),
        ];
        let mut stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            declared.clone(),
            stream::iter(batches),
        ));
        let mut leftover = None;

        let mut parts = Vec::new();
        let mut remaining = 3usize;
        while remaining > 0 {
            let part = next_aligned_chunk(
                0,
                &declared,
                &mut stream,
                &mut leftover,
                remaining,
                1024 * 1024,
            )
            .await
            .unwrap();
            remaining -= part.num_rows();
            parts.push(part);
        }

        assert_eq!(
            parts.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            vec![2, 1]
        );
        assert!(parts.iter().all(|part| part.schema_ref() == &declared));
        let leftover = leftover.expect("the fourth row must be carried over");
        assert_eq!(leftover.num_rows(), 1);
        assert_eq!(leftover.schema_ref(), &declared);
    }
}

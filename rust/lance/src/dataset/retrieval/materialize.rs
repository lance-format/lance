// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::{Array, Float32Array, Int32Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field};
use lance_arrow::RecordBatchExt;
use lance_core::{
    ROW_ID,
    datatypes::{FieldId, Projection},
};
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::DIST_COL;

use crate::io::exec::knn::QUERY_INDEX_COL;
use crate::{Dataset, Error, Result};

use super::{IoStatsRecorder, TakeOptions, TakeSelection, VectorCandidates};

/// Check whether `dataset` and `projection` can use the direct physical take
/// path ([`take_physical`]).
///
/// Returns `false` when:
/// - Any selected field is a blob column or returns blob descriptions.
/// - Any fragment data or overlay file uses legacy Lance V1 format.
/// - Any selected struct column spans multiple files within a fragment
///   (cross-file nested projection).
///
/// Callers should route unsupported projections to the general `Dataset::take*`
/// materialization path.
pub fn can_take_physical(dataset: &Dataset, projection: &Projection) -> bool {
    let is_selected = |field_id: FieldId| projection.field_ids.contains(&field_id);
    for field in dataset.schema().fields_pre_order() {
        if is_selected(field.id)
            && (field.is_blob() || projection.blob_handling.returns_description(field))
        {
            return false;
        }
    }
    let schema = projection.to_schema();
    let nested_leaf_groups: Vec<Vec<FieldId>> = schema
        .fields
        .iter()
        .filter(|field| matches!(field.data_type(), DataType::Struct(_)))
        .map(|field| {
            let mut leaves = Vec::new();
            let mut pending = vec![field];
            while let Some(node) = pending.pop() {
                if node.children.is_empty() {
                    leaves.push(node.id);
                } else {
                    pending.extend(&node.children);
                }
            }
            leaves
        })
        .collect();
    dataset.fragments().iter().all(|fragment| {
        let files = || {
            fragment
                .files
                .iter()
                .chain(fragment.overlays.iter().map(|overlay| &overlay.data_file))
        };
        files().all(
            |file| matches!(file.file_version(), Ok(version) if version != ConcreteFileVersion::V1),
        ) && nested_leaf_groups.iter().all(|leaves| {
            files()
                .filter(|file| file.fields.iter().any(|id| leaves.contains(id)))
                .take(2)
                .count()
                <= 1
        })
    })
}

/// Read physical columns and requested system columns directly through the
/// table runtime, optionally attributing data-file I/O to `io_stats`.
///
/// Returns `Ok(None)` when `selection` resolves to no live rows (for example,
/// when all requested row IDs were deleted under [`super::MissingRowPolicy::Ignore`]).
/// Project `_rowid` to align surviving rows whenever `selection` may contain
/// deleted or missing row IDs.
///
/// Gate general user projections with [`can_take_physical`] first and fall back
/// to `Dataset::take_builder` when it returns `false`.
pub async fn take_physical(
    dataset: &Dataset,
    selection: TakeSelection<'_>,
    projection: &Projection,
    with_row_offset: bool,
    options: TakeOptions,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<Option<RecordBatch>> {
    let batch = dataset
        .table_view()
        .to_table()
        .take_physical_with_io_stats(selection, projection, with_row_offset, options, io_stats)
        .await?;
    Ok(batch.filter(|batch| batch.num_rows() > 0))
}

pub(super) fn row_id_array(batch: &RecordBatch) -> Result<&UInt64Array> {
    batch
        .column_by_name(ROW_ID)
        .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| Error::invalid_input("candidate rows require a UInt64 _rowid column"))
}

/// Align deduplicated materialized rows back into candidate order, attaching
/// `_distance` (and `_query_index` for batch queries).
///
/// A logical row ID may appear multiple times in `candidates` (for instance,
/// across queries in a batch search) with distinct distances and query indices.
/// Candidates whose row IDs are absent from `unique_rows_batch` (such as rows
/// deleted concurrently or omitted by missing-row policy) are skipped.
pub fn backfill_batch_candidates(
    candidates: &VectorCandidates,
    unique_rows_batch: &RecordBatch,
) -> Result<RecordBatch> {
    candidates.validate()?;
    let taken_ids = row_id_array(unique_rows_batch)?;
    let mut row_offsets = HashMap::with_capacity(taken_ids.len());
    for (offset, row_id) in taken_ids.iter().enumerate() {
        if let Some(row_id) = row_id {
            let offset = u32::try_from(offset)
                .map_err(|_| Error::invalid_input("payload batch has more than u32::MAX rows"))?;
            if row_offsets.insert(row_id, offset).is_some() {
                return Err(Error::invalid_input(format!(
                    "payload batch contains duplicate row ID {row_id}"
                )));
            }
        }
    }
    let mut offsets = Vec::with_capacity(candidates.row_ids.len());
    let mut distances = Vec::with_capacity(candidates.row_ids.len());
    let mut queries = candidates
        .query_indices
        .as_ref()
        .map(|_| Vec::with_capacity(candidates.row_ids.len()));
    for (candidate, &row_id) in candidates.row_ids.iter().enumerate() {
        if let Some(&offset) = row_offsets.get(&row_id) {
            offsets.push(offset);
            distances.push(candidates.distances[candidate]);
            if let Some((queries, indices)) =
                queries.as_mut().zip(candidates.query_indices.as_ref())
            {
                queries.push(indices[candidate]);
            }
        }
    }
    let offsets = UInt32Array::from(offsets);
    let output = arrow_select::take::take_record_batch(unique_rows_batch, &offsets)?;
    let output = output.try_with_column(
        Field::new(DIST_COL, DataType::Float32, false),
        Arc::new(Float32Array::from(distances)),
    )?;
    if let Some(indices) = queries {
        Ok(output.try_with_column(
            Field::new(QUERY_INDEX_COL, DataType::Int32, false),
            Arc::new(Int32Array::from(indices)),
        )?)
    } else {
        Ok(output)
    }
}

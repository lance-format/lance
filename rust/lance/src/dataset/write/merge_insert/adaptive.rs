// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{MergeInsertJob, MergeInsertParams};
use crate::Dataset;
use crate::dataset::ProjectionRequest;
use crate::dataset::blob::BlobV2BatchRewritePlan;
use crate::dataset::fragment::{FileFragment, FragReadConfig};
use crate::dataset::utils::make_rowid_capture_stream;
use crate::dataset::write::{
    TargetBaseInfo, WriteParams, cleanup_data_fragments, write_fragments_internal_impl,
};
use crate::index::{frag_reuse::resolve_query_segment_coverages, loading::load_all_indices};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::{DataTypeExt, RecordBatchExt};
use lance_core::datatypes::{OnMissing, OnTypeMismatch};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, Result};
use lance_datafusion::projection::ProjectionPlan;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::stream::RecordBatchStreamAdapter;
use lance_table::format::{Fragment, index_details_use_ranked_text_postings, is_detached_version};
use lance_table_runtime::write::StagedWriteInventory;
use roaring::{RoaringBitmap, RoaringTreemap};
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Default)]
struct PostingFragments {
    translated: RoaringBitmap,
    allocated_through: Option<u64>,
}

impl PostingFragments {
    async fn for_update(dataset: &Dataset, fields: &HashSet<u32>) -> Result<Self> {
        if dataset.manifest.uses_stable_row_ids() || dataset.manifest.index_section.is_none() {
            return Ok(Self::default());
        }
        let depends_on_update = |index: &lance_table::format::IndexMetadata| {
            index
                .index_details
                .as_deref()
                .is_some_and(index_details_use_ranked_text_postings)
                && index
                    .dependency_fields()
                    .iter()
                    .any(|id| fields.contains(&(*id as u32)))
        };
        let stored = load_all_indices(dataset).await?;
        if !stored.iter().any(depends_on_update) {
            return Ok(Self::default());
        }
        let listing = dataset.derived_index_listing().await?;
        let affected: Vec<_> = listing
            .indices
            .iter()
            .filter(|index| depends_on_update(index))
            .collect();
        let unknown_marker = stored
            .iter()
            .any(|index| depends_on_update(index) && listing.unverifiable.contains(&index.name));
        let unproven_build = affected.iter().any(|index| {
            index.base_id.is_some()
                || index.fragment_bitmap.is_none()
                || index.dataset_version == 0
                || index.dataset_version > dataset.version_id()
                || is_detached_version(index.dataset_version)
        });
        let all = Self {
            translated: RoaringBitmap::new(),
            allocated_through: Some(u64::from(u32::MAX)),
        };
        if unknown_marker || unproven_build {
            return Ok(all);
        }
        let Some(built_at) = affected.iter().map(|index| index.dataset_version).max() else {
            return Ok(Self::default());
        };
        if dataset.manifest.branch.is_some() || is_detached_version(dataset.version_id()) {
            return Ok(all);
        }
        // Withdrawing coverage does not erase a posting. Later append reindexing
        // may expose its address again. The build snapshot's fragment high-water
        // mark bounds all earlier ordinary builds, including across restores.
        let build = match dataset.checkout_version(built_at).await {
            Ok(snapshot) => snapshot,
            // Vacuum can legitimately remove the training snapshot.
            Err(Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }) => return Ok(all),
            Err(error) if error.is_not_found() => return Ok(all),
            Err(error) => return Err(error),
        };
        let mut translated = RoaringBitmap::new();
        for coverage in resolve_query_segment_coverages(dataset, &affected).await? {
            translated |= coverage;
        }
        Ok(Self {
            translated,
            allocated_through: build.manifest().max_fragment_id(),
        })
    }

    fn contains(&self, fragment: u32) -> bool {
        self.allocated_through
            .is_some_and(|max| u64::from(fragment) <= max)
            || self.translated.contains(fragment)
    }
}

pub(super) struct FragmentWriteCost {
    scheduler: Arc<ScanScheduler>,
    live_fields: HashSet<u32>,
    patch_fields: HashSet<u32>,
    carries_blob: bool,
    carried_row_bytes: Option<usize>,
    postings: PostingFragments,
    pub(super) whole_columns: bool,
}

impl FragmentWriteCost {
    pub(super) async fn new(dataset: &Dataset, source: &Schema, on: &[String]) -> Result<Self> {
        let schema = dataset.schema();
        let updates_column =
            |name: &String| source.column_with_name(name).is_some() && !on.contains(name);
        let names: Vec<_> = schema
            .fields
            .iter()
            .filter(|field| updates_column(&field.name))
            .map(|field| field.name.as_str())
            .collect();
        let indices = names
            .iter()
            .map(|name| source.index_of(name))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let supplied = schema
            .project_by_schema(
                &source.project(&indices)?,
                OnMissing::Error,
                OnTypeMismatch::Error,
            )?
            .field_ids();
        // Moving a row needs all its unmodified values. An omitted child of a
        // supplied struct still lives in its original file, alongside the parent.
        let whole_columns = supplied.len() == schema.project(&names)?.field_ids().len();
        // Row IDs and creation versions are at most two nullable UInt64 values.
        let carried_row_bytes = schema
            .fields
            .iter()
            .filter(|field| !updates_column(&field.name))
            .try_fold(18usize, |sum, field| {
                sum.checked_add(fixed_row_bytes(&field.data_type())?)
            });
        let patch_fields: HashSet<_> = supplied.into_iter().map(|id| id as u32).collect();
        let postings = PostingFragments::for_update(dataset, &patch_fields).await?;
        Ok(Self {
            whole_columns,
            carried_row_bytes,
            postings,
            scheduler: ScanScheduler::new(
                dataset.table_state.object_store.clone(),
                SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
            ),
            patch_fields,
            live_fields: schema.field_ids().into_iter().map(|id| id as u32).collect(),
            // A descriptor's page size cannot bound the cost of copying its managed payload.
            carries_blob: schema.fields_pre_order().any(|field| field.is_blob()),
        })
    }

    /// Price one fragment under both strategies. The MERGE picks one strategy
    /// for every fragment, see [`move_plan`].
    pub(super) async fn fragment_cost(
        &self,
        fragment: &FileFragment,
        matched: usize,
        batch_bytes: usize,
    ) -> Result<FragmentCost> {
        // Disk bytes do not bound the decoded values of the particular rows gathered by a take.
        let rows_per_take = self.carried_row_bytes.map_or(1, |bytes| {
            (batch_bytes / bytes).clamp(1, super::INDEXED_JOIN_BATCH_ROWS)
        });
        let unpriced = |take, needs_move| FragmentCost {
            take,
            needs_move,
            move_bytes: 0,
            patch_bytes: 0,
        };
        // A posting may outlive its segment's coverage after an incremental reindex.
        // Move these rows in the existing byte-capped input batches. The bounded
        // take and blob transformer independently size the omitted values.
        if self.postings.contains(fragment.id() as u32) {
            return Ok(unpriced(matched, true));
        }
        let Some(rows) = fragment.metadata().physical_rows else {
            return Ok(unpriced(rows_per_take, false));
        };
        if self.carries_blob || !self.whole_columns || matched == 0 {
            return Ok(unpriced(rows_per_take, false));
        }
        let stats = fragment
            .storage_stats_with(fragment.dataset().schema(), self.scheduler.clone())
            .await?;
        let mut total = 0u128;
        let mut patch = 0u128;
        for (id, bytes) in stats {
            if self.live_fields.contains(&id) {
                total += u128::from(bytes);
                if self.patch_fields.contains(&id) {
                    patch += u128::from(bytes);
                }
            }
        }
        // Each separate take misses the opportunity to coalesce its reads with
        // the previous take. The I/O scheduler trades one additional request
        // for gaps up to the store's configured block size. Only a row move
        // takes the matched rows, so those requests belong to its side.
        let extra_takes = matched.div_ceil(rows_per_take) - 1;
        let request_cost =
            extra_takes as u128 * fragment.dataset().table_state.object_store.block_size() as u128;
        Ok(FragmentCost {
            take: rows_per_take,
            needs_move: false,
            move_bytes: (matched as u128 * total).div_ceil(rows.max(1) as u128) + request_cost,
            patch_bytes: patch,
        })
    }

}

/// Whether this MERGE moves its matched rows instead of patching columns.
///
/// One strategy covers every fragment, so the commit stays a named
/// `Update`. Ties patch: it keeps row addresses stable.
pub(super) fn move_plan<'a>(costs: impl IntoIterator<Item = &'a FragmentCost>) -> MovePlan {
    let (mut moved, mut patched) = (0u128, 0u128);
    for cost in costs {
        // Withdrawing coverage cannot erase a stale posting; only a new address hides it.
        if cost.needs_move {
            return MovePlan::Forced;
        }
        moved += cost.move_bytes;
        patched += cost.patch_bytes;
    }
    if moved < patched {
        MovePlan::Move
    } else {
        MovePlan::Patch
    }
}

/// The strategy one MERGE applies to every matched fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MovePlan {
    /// Patch the columns of every matched fragment.
    Patch,
    /// Move every matched fragment, in the window its own cost priced.
    Move,
    /// A stale posting forces every matched fragment to move.
    Forced,
}

/// What one fragment costs under each write strategy.
pub(super) struct FragmentCost {
    /// Matched rows to take at once when rows are moved.
    pub(super) take: usize,
    /// A stale posting forces a move, whatever the bytes say.
    pub(super) needs_move: bool,
    /// Bytes to copy, plus the extra read requests the takes pay for.
    pub(super) move_bytes: u128,
    /// Bytes the patched columns occupy in this fragment.
    pub(super) patch_bytes: u128,
}

/// Upper bound per decoded value, including a validity byte at each level.
pub(super) fn fixed_row_bytes(ty: &DataType) -> Option<usize> {
    let bytes = match ty {
        DataType::Null | DataType::Boolean => 1,
        DataType::Struct(fields) => fields.iter().try_fold(0usize, |sum, field| {
            sum.checked_add(fixed_row_bytes(field.data_type())?)
        })?,
        DataType::FixedSizeList(child, size) => {
            fixed_row_bytes(child.data_type())?.checked_mul(usize::try_from(*size).ok()?)?
        }
        other => other.byte_width_opt()?,
    };
    bytes.checked_add(1)
}

#[derive(Debug, Default)]
pub(super) struct MovedRows {
    pub addresses: RoaringTreemap,
    pub fields_modified: Vec<u32>,
    pub updated: Vec<Fragment>,
    pub removed: Vec<u64>,
    pub new_fragments: Vec<Fragment>,
}

/// Gather omitted values from one source batch. All addresses are live, sorted,
/// and belong to one fragment; the producer validates that before sending them.
struct MovedRowReader {
    dataset: Arc<Dataset>,
    projection: ProjectionPlan,
    output: SchemaRef,
    blob_rewrite: Option<BlobV2BatchRewritePlan>,
    batch_bytes: usize,
    addresses: Arc<std::sync::Mutex<RoaringTreemap>>,
}

impl MovedRowReader {
    async fn gather(
        self: Arc<Self>,
        patch: RecordBatch,
    ) -> Result<stream::BoxStream<'static, Result<RecordBatch>>> {
        let addrs = super::adaptive_groups::row_addresses(&patch)?;
        self.addresses
            .lock()
            .unwrap()
            .extend(addrs.values().iter().copied());
        let fragment_id = RowAddress::from(addrs.value(0)).fragment_id() as usize;
        let fragment = self.dataset.get_fragment(fragment_id).ok_or_else(|| {
            Error::internal(format!("adaptive MERGE cannot find fragment {fragment_id}"))
        })?;
        let offsets: Vec<_> = addrs
            .values()
            .iter()
            .map(|&addr| RowAddress::from(addr).row_offset())
            .collect();
        let projection = &self.projection.physical_projection;
        let config = FragReadConfig::default()
            .with_row_id(projection.with_row_id)
            .with_row_address(projection.with_row_addr)
            .with_row_created_at_version(projection.with_row_created_at_version);
        let reader = fragment.open(&projection.to_bare_schema(), config).await?;
        let chunks = reader
            .take_bounded(&offsets, self.batch_bytes as u64)
            .await?
            .buffered(1);
        let owner = self.clone();
        let chunks = stream::try_unfold((chunks, 0), move |(mut chunks, start)| {
            let patch = patch.clone();
            let owner = owner.clone();
            async move {
                let Some(carried) = chunks.try_next().await? else {
                    if start != patch.num_rows() {
                        return Err(Error::internal(
                            "adaptive MERGE could not read every matched row at its pinned address",
                        ));
                    }
                    return Ok(None);
                };
                let len = carried.num_rows();
                if start + len > patch.num_rows() {
                    return Err(Error::internal(
                        "adaptive MERGE read more rows than requested",
                    ));
                }
                let patch = patch.slice(start, len);
                let carried = lance_arrow::json::convert_lance_json_to_arrow(
                    &owner.projection.project_batch(carried).await?,
                )?;
                Ok(Some(((patch, carried), (chunks, start + len))))
            }
        });
        Ok(chunks
            .map_ok(move |(patch, carried)| {
                let owner = self.clone();
                // File pages bound descriptor bytes; use payload lengths to group the
                // separate blob reads without materializing an oversized neighbour.
                let ranges = owner.blob_rewrite.as_ref().map_or_else(
                    || std::iter::once(0..carried.num_rows()).collect(),
                    |plan| plan.payload_ranges(&carried, owner.batch_bytes as u64),
                );
                stream::iter(ranges).then(move |range| {
                    let patch = patch.slice(range.start, range.len());
                    let carried = carried.slice(range.start, range.len());
                    let owner = owner.clone();
                    async move {
                        let carried = if let Some(rewrite) = &owner.blob_rewrite {
                            rewrite.transform_batch(&owner.dataset, carried).await?
                        } else {
                            carried
                        };
                        Ok(patch.merge(&carried)?.project_by_schema(&owner.output)?)
                    }
                })
            })
            .try_flatten()
            .boxed())
    }
}

/// Write all sparse source fragments through one data stream, so a single
/// matched row in each of many fragments still produces full-sized files.
pub(super) async fn write_sparse_rows(
    dataset: Arc<Dataset>,
    params: &MergeInsertParams,
    write_params: &WriteParams,
    target_bases: Option<Vec<TargetBaseInfo>>,
    inventory: &StagedWriteInventory,
    batch_bytes: usize,
    mut receiver: mpsc::Receiver<RecordBatch>,
) -> Result<MovedRows> {
    let Some(first) = receiver.recv().await else {
        return Ok(MovedRows::default());
    };
    let source = first.schema();
    let table_schema = dataset.schema();
    let source_columns: Vec<_> = table_schema
        .fields
        .iter()
        .filter_map(|f| source.index_of(&f.name).ok())
        .collect();
    let supplied = table_schema.project_by_schema(
        &source.project(&source_columns)?,
        OnMissing::Error,
        OnTypeMismatch::Error,
    )?;
    let fields_modified = supplied
        .field_ids()
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let stable = dataset.manifest().uses_stable_row_ids();
    let spill_budget = params.carried_lineage_spill_budget(&dataset)?;
    let mut omitted = table_schema.exclude(&supplied)?;
    let has_blob_v2 = omitted.fields_pre_order().any(|field| field.is_blob_v2());
    let mut system_columns = vec![ROW_ID];
    if spill_budget.is_some() {
        system_columns.push(ROW_CREATED_AT_VERSION);
    }
    if has_blob_v2 {
        system_columns.push(ROW_ADDR);
    }
    omitted.fields.extend(
        table_schema
            .project_preserve_system_columns(&system_columns)?
            .fields,
    );
    let mut projection =
        ProjectionRequest::from_schema(omitted).into_projection_plan(dataset.clone())?;
    projection.physical_projection = projection
        .physical_projection
        .with_blob_handling(super::target_blob_handling(&dataset));
    let take_schema = projection.output_schema()?;
    let blob_rewrite = has_blob_v2
        .then(|| BlobV2BatchRewritePlan::try_new(table_schema, &take_schema, false, false))
        .transpose()?;
    let take_schema = blob_rewrite
        .as_ref()
        .map_or(&take_schema, |plan| plan.output_schema());
    let mut output_fields = Vec::new();
    for field in &table_schema.fields {
        let provided = source.column_with_name(&field.name);
        let carried = take_schema.column_with_name(&field.name);
        let output = match (provided, carried) {
            // The source supplies some of this struct's children. Restore
            // their target order when combining them with the omitted siblings.
            (Some(_), Some(_)) => Arc::new(arrow_schema::Field::from(field)),
            (Some((i, _)), None) => source.fields()[i].clone(),
            (None, Some((i, _))) => take_schema.fields()[i].clone(),
            (None, None) => {
                return Err(Error::internal(format!(
                    "adaptive MERGE missing field {}",
                    field.name
                )));
            }
        };
        output_fields.push(output);
    }
    for name in system_columns.into_iter().filter(|name| *name != ROW_ADDR) {
        output_fields.push(take_schema.fields()[take_schema.index_of(name)?].clone());
    }
    let out_schema: SchemaRef = Arc::new(Schema::new(output_fields));
    let batches = stream::once(async { first })
        .chain(stream::unfold(receiver, |mut rx| async move {
            rx.recv().await.map(|batch| (batch, rx))
        }));
    let addresses = Arc::new(std::sync::Mutex::new(RoaringTreemap::new()));
    let gather = Arc::new(MovedRowReader {
        dataset: dataset.clone(),
        projection,
        output: out_schema.clone(),
        blob_rewrite,
        batch_bytes,
        addresses: addresses.clone(),
    });
    let wide = batches
        .then(move |batch| gather.clone().gather(batch))
        .try_flatten();
    let wide = Box::pin(RecordBatchStreamAdapter::new(out_schema, wide));
    let (stream, lineage) = make_rowid_capture_stream(wide, stable)?;
    let (mut new_fragments, _) = write_fragments_internal_impl(
        params.write_version(&dataset),
        Some(&dataset),
        dataset.table_state.object_store.clone(),
        &dataset.table_state.base,
        dataset.schema().clone(),
        stream,
        WriteParams {
            allow_external_blob_outside_bases: write_params.allow_external_blob_outside_bases
                || has_blob_v2,
            ..write_params.clone()
        },
        target_bases.clone(),
        None,
        None,
        false,
        false,
        Some(inventory.including_new_data_files()),
        None,
    )
    .await?;
    let captured = lineage.try_recv();
    let result = async {
        let captured = captured.map_err(|err| {
            Error::internal(format!("adaptive MERGE row lineage is incomplete: {err}"))
        })?;
        if let Some(ids) = captured.row_id_sequence() {
            super::exec::FullSchemaMergeInsertExec::place_updated_lineage(
                &dataset,
                &mut new_fragments,
                ids,
                captured.created_at_sequence(),
                spill_budget,
            )
            .await?;
        }
        let addresses = Arc::try_unwrap(addresses).unwrap().into_inner().unwrap();
        let (updated, removed) = MergeInsertJob::apply_deletions(&dataset, &addresses).await?;
        Ok((addresses, updated, removed))
    }
    .await;
    match result {
        Ok((addresses, updated, removed)) => Ok(MovedRows {
            addresses,
            fields_modified,
            updated,
            removed,
            new_fragments,
        }),
        Err(err) => {
            cleanup_data_fragments(
                &dataset.table_state.object_store,
                &dataset.table_state.base,
                target_bases.as_deref(),
                &new_fragments,
            )
            .await;
            Err(err)
        }
    }
}

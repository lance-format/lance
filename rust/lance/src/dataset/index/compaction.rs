// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Eligibility and rewrite dependencies for vector segment compaction.

use crate::Dataset;
use crate::index::DatasetIndexExt;
use crate::index::vector::ivf::compaction_model::{
    COMPACTION_MODEL_BUDGET_KIB, COMPACTION_MODEL_MAX_CONCURRENCY, CompactionMergeGrouper,
    RepCentroidsLocation, inspect_compaction_vector_segment, read_compaction_centroids_only,
};
use futures::{StreamExt, stream};
use lance_core::cache::CacheKey;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_index::pb::{VectorIndexDetails, vector_index_details::Compression};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_table::format::IndexMetadata;
use lance_table::transaction::RewriteGroup;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Semaphore;
use uuid::Uuid;

/// Compact cached equivalence classes of immutable vector segment UUIDs stored
/// in `dataset.table_state.metadata_cache` (never `Session.index_cache`).
#[derive(Debug, Clone)]
struct CachedCompactionMergeGroups {
    groups: Vec<Vec<[u8; 16]>>,
}

impl DeepSizeOf for CachedCompactionMergeGroups {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.groups.capacity() * std::mem::size_of::<Vec<[u8; 16]>>()
            + self
                .groups
                .iter()
                .map(|g| g.capacity() * std::mem::size_of::<[u8; 16]>())
                .sum::<usize>()
    }
}

#[derive(Debug)]
struct CompactionMergeGroupsCacheKey {
    digest_hex: String,
}

impl CacheKey for CompactionMergeGroupsCacheKey {
    type ValueType = CachedCompactionMergeGroups;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.digest_hex)
    }

    fn type_name() -> &'static str {
        "CompactionMergeGroups"
    }
}

fn build_merge_groups_cache_key(
    dataset: &Dataset,
    column: &str,
    fields: &[i32],
    segments: &[&IndexMetadata],
    visible_indices: &[IndexMetadata],
    visible_eligible: &[(usize, usize)],
) -> Option<CompactionMergeGroupsCacheKey> {
    let mut sorted: Vec<(Uuid, usize, usize)> = visible_eligible
        .iter()
        .map(|&(orig_idx, vis_idx)| (segments[orig_idx].uuid, orig_idx, vis_idx))
        .collect();
    sorted.sort_unstable_by_key(|(uuid, _, _)| *uuid);
    // Do not cache if the caller passed duplicate segment UUIDs.
    if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"compaction_merge_groups_v1\0");
    let store_prefix = dataset.table_state.object_store.store_prefix.as_bytes();
    hasher.update(&(store_prefix.len() as u64).to_le_bytes());
    hasher.update(store_prefix);
    hasher.update(&(column.len() as u64).to_le_bytes());
    hasher.update(column.as_bytes());
    hasher.update(&(fields.len() as u64).to_le_bytes());
    for field_id in fields {
        hasher.update(&field_id.to_le_bytes());
    }
    hasher.update(&(sorted.len() as u64).to_le_bytes());
    for (uuid, orig_idx, vis_idx) in sorted {
        let seg = segments[orig_idx];
        let vis = &visible_indices[vis_idx];
        hasher.update(uuid.as_bytes());
        hasher.update(&seg.index_version.to_le_bytes());
        hasher.update(&[u8::from(seg.results_are_row_addrs())]);
        hasher.update(&vis.index_version.to_le_bytes());
        hasher.update(&[u8::from(vis.local_fragment_aliases.is_empty())]);
        match vis.base_id {
            Some(base_id) => {
                hasher.update(&[1u8]);
                hasher.update(&base_id.to_le_bytes());
            }
            None => {
                hasher.update(&[0u8]);
            }
        }
        match dataset.indice_files_dir(vis) {
            Ok(dir) => {
                let dir_bytes = dir.as_ref().as_bytes();
                hasher.update(&[1u8]);
                hasher.update(&(dir_bytes.len() as u64).to_le_bytes());
                hasher.update(dir_bytes);
            }
            Err(_) => {
                hasher.update(&[0u8]);
            }
        }
    }

    Some(CompactionMergeGroupsCacheKey {
        digest_hex: hasher.finalize().to_hex().to_string(),
    })
}

fn materialize_cached_merge_groups<'a>(
    segments: &[&'a IndexMetadata],
    cached: &CachedCompactionMergeGroups,
) -> Vec<Vec<&'a IndexMetadata>> {
    let mut pos_by_id = segments
        .iter()
        .enumerate()
        .map(|(orig_idx, seg)| (seg.uuid, (orig_idx, *seg)))
        .collect::<HashMap<_, _>>();

    let mut ordered_groups: Vec<(usize, Vec<&'a IndexMetadata>)> =
        Vec::with_capacity(cached.groups.len());
    for raw_group in &cached.groups {
        let mut members: Vec<(usize, &'a IndexMetadata)> = raw_group
            .iter()
            .filter_map(|raw_uuid| pos_by_id.remove(&Uuid::from_bytes(*raw_uuid)))
            .collect();
        if members.is_empty() {
            continue;
        }
        members.sort_unstable_by_key(|(orig_idx, _)| *orig_idx);
        let first_pos = members[0].0;
        let group = members.into_iter().map(|(_, seg)| seg).collect();
        ordered_groups.push((first_pos, group));
    }
    ordered_groups.sort_unstable_by_key(|(first_pos, _)| *first_pos);

    let mut groups: Vec<Vec<&'a IndexMetadata>> =
        ordered_groups.into_iter().map(|(_, group)| group).collect();
    // Rejected / non-visible metadata still contributes its physical coverage boundary.
    for segment in segments {
        if let Some((_, remaining)) = pos_by_id.remove(&segment.uuid) {
            groups.push(vec![remaining]);
        }
    }
    groups
}

pub async fn vector_segment_merge_groups_for_compaction<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
) -> Vec<Vec<&'a IndexMetadata>> {
    vector_segment_merge_groups_for_compaction_with_budget(
        dataset,
        segments,
        COMPACTION_MODEL_BUDGET_KIB,
    )
    .await
}

async fn vector_segment_merge_groups_for_compaction_with_budget<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    budget_kib: usize,
) -> Vec<Vec<&'a IndexMetadata>> {
    let singleton_groups = || segments.iter().map(|segment| vec![*segment]).collect();
    if segments.len() < 2 {
        return singleton_groups();
    }
    let Some(reference) = segments.iter().find(|segment| is_merge_candidate(segment)) else {
        return singleton_groups();
    };

    let Ok(column) = dataset.schema().field_path(reference.fields[0]) else {
        return singleton_groups();
    };
    // Manifest details reject unsupported layouts before opening any index files.
    // Missing ownership is also insufficient for a many-to-one replacement.
    let eligible = segments
        .iter()
        .enumerate()
        .filter(|(_, segment)| is_merge_candidate(segment) && segment.fields == reference.fields)
        .map(|(orig_idx, segment)| (orig_idx, *segment))
        .collect::<Vec<_>>();
    if eligible.len() < 2 {
        return singleton_groups();
    }

    let Ok(visible_indices) = dataset.load_indices().await else {
        return singleton_groups();
    };
    let visible_by_id = visible_indices
        .iter()
        .enumerate()
        .map(|(vis_idx, index)| (index.uuid, vis_idx))
        .collect::<HashMap<_, _>>();
    let visible_eligible = eligible
        .into_iter()
        .filter_map(|(orig_idx, segment)| {
            visible_by_id
                .get(&segment.uuid)
                .copied()
                .map(|vis_idx| (orig_idx, vis_idx))
        })
        .collect::<Vec<_>>();
    if visible_eligible.len() < 2 {
        return singleton_groups();
    }

    let cache_key = build_merge_groups_cache_key(
        dataset,
        &column,
        &reference.fields,
        segments,
        &visible_indices,
        &visible_eligible,
    );
    if let Some(key) = cache_key.as_ref()
        && let Some(cached) = dataset
            .table_state
            .metadata_cache
            .get_resident_with_key(key)
            .await
    {
        return materialize_cached_merge_groups(segments, &cached);
    }

    let concurrency = dataset
        .table_state
        .object_store
        .io_parallelism()
        .clamp(1, COMPACTION_MODEL_MAX_CONCURRENCY);
    let budget_kib = budget_kib.max(1);
    let payload_budget = Arc::new(Semaphore::new(budget_kib));
    let default_scheduler = ScanScheduler::new(
        Arc::clone(&dataset.table_state.object_store),
        SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
    );

    let mut inspected_stream = stream::iter(visible_eligible)
        .map(|(orig_idx, vis_idx)| {
            let payload_budget = Arc::clone(&payload_budget);
            let default_scheduler = Arc::clone(&default_scheduler);
            let column = column.as_str();
            let visible_meta = &visible_indices[vis_idx];
            async move {
                let inspected = inspect_compaction_vector_segment(
                    dataset,
                    column,
                    visible_meta,
                    &default_scheduler,
                    &payload_budget,
                    budget_kib,
                )
                .await;
                (orig_idx, vis_idx, inspected)
            }
        })
        .buffer_unordered(concurrency);

    let mut opened_count = 0usize;
    let mut failed_count = 0usize;
    let mut first_is_row_addrs: Option<bool> = None;
    let mut grouper =
        CompactionMergeGrouper::<(&IndexMetadata, Option<RepCentroidsLocation>)>::new();

    while let Some((orig_idx, vis_idx, inspected)) = inspected_stream.next().await {
        let Ok(item) = inspected else {
            failed_count += 1;
            continue;
        };
        let segment = segments[orig_idx];
        let visible_meta = &visible_indices[vis_idx];
        opened_count += 1;
        let is_row_addrs = segment.results_are_row_addrs();
        if let Some(expected) = first_is_row_addrs {
            if is_row_addrs != expected {
                return singleton_groups();
            }
        } else {
            first_is_row_addrs = Some(is_row_addrs);
        }

        let (inspected_segment, ivf_location, permit) = item.into_parts();
        grouper
            .push(
                orig_idx,
                segment.uuid,
                inspected_segment,
                (visible_meta, ivf_location),
                |(rep_meta, rep_loc)| {
                    let default_scheduler = Arc::clone(&default_scheduler);
                    async move {
                        read_compaction_centroids_only(
                            dataset,
                            rep_meta,
                            rep_loc.as_ref(),
                            &default_scheduler,
                        )
                        .await
                    }
                },
            )
            .await;
        drop(permit);
    }

    if opened_count < 2 {
        return singleton_groups();
    }

    let had_reload_failure = grouper.had_reload_failure();
    let finished_groups = grouper.finish();
    if failed_count == 0
        && !had_reload_failure
        && let Some(key) = cache_key.as_ref()
    {
        let cached_groups = finished_groups
            .iter()
            .map(|group| group.iter().map(|uuid| *uuid.as_bytes()).collect())
            .collect();
        dataset
            .table_state
            .metadata_cache
            .insert_with_key(
                key,
                Arc::new(CachedCompactionMergeGroups {
                    groups: cached_groups,
                }),
            )
            .await;
    }

    let mut remaining_by_id = segments
        .iter()
        .map(|segment| (segment.uuid, *segment))
        .collect::<HashMap<_, _>>();
    let mut groups = finished_groups
        .into_iter()
        .filter_map(|group| {
            let group = group
                .into_iter()
                .filter_map(|segment_id| remaining_by_id.remove(&segment_id))
                .collect::<Vec<_>>();
            (!group.is_empty()).then_some(group)
        })
        .collect::<Vec<_>>();

    // Rejected metadata still contributes its physical coverage boundary.
    for segment in segments {
        if let Some(remaining) = remaining_by_id.remove(&segment.uuid) {
            groups.push(vec![remaining]);
        }
    }
    groups
}

/// Connect source segments only when a completed rewrite consumes fragments
/// from both. Bitmap intersections keep this independent of dataset row count.
pub(super) fn rewrite_connected_segments<'a>(
    segments: &[&'a IndexMetadata],
    rewrite_groups: &[RewriteGroup],
) -> Vec<Vec<&'a IndexMetadata>> {
    let mut components = segments
        .iter()
        .map(|segment| vec![*segment])
        .collect::<Vec<_>>();
    for group in rewrite_groups {
        let fragments = group
            .old_fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect::<RoaringBitmap>();
        let mut connected = Vec::new();
        let mut separate = Vec::with_capacity(components.len());
        for component in components {
            if component.iter().any(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|coverage| !coverage.is_disjoint(&fragments))
            }) {
                connected.extend(component);
            } else {
                separate.push(component);
            }
        }
        if !connected.is_empty() {
            separate.push(connected);
        }
        components = separate;
    }
    components
}

/// Manifest settings can reject a merge, but stored models must still agree.
pub fn is_merge_candidate(segment: &IndexMetadata) -> bool {
    segment.fields.len() == 1
        && segment.fragment_bitmap.is_some()
        && segment
            .index_details
            .as_ref()
            .filter(|details| details.type_url.ends_with("VectorIndexDetails"))
            .and_then(|details| details.to_msg::<VectorIndexDetails>().ok())
            .is_some_and(|details| {
                details.hnsw_index_config.is_none()
                    && matches!(
                        details.compression,
                        Some(Compression::Flat(_) | Compression::Sq(_))
                    )
            })
}

/// Split possible windows at coverage boundaries known without model inspection.
pub fn constrain_candidate_windows(
    windows: &[RoaringBitmap],
    boundaries: &[RoaringBitmap],
) -> Vec<RoaringBitmap> {
    let mut constrained = Vec::new();
    for window in windows {
        let mut current = RoaringBitmap::new();
        let mut previous = Vec::new();
        for fragment in window {
            let signature = boundaries
                .iter()
                .map(|coverage| coverage.contains(fragment))
                .collect::<Vec<_>>();
            if !current.is_empty() && previous != signature {
                if current.len() > 1 {
                    constrained.push(current);
                }
                current = RoaringBitmap::new();
            }
            current.insert(fragment);
            previous = signature;
        }
        if current.len() > 1 {
            constrained.push(current);
        }
    }
    constrained
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::FeatureChange;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::index::DatasetIndexRemapperOptions;
    use crate::dataset::optimize::{
        CompactionOptions, CompactionPlanner, DefaultCompactionPlanner, compact_files,
    };
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{Dataset, WriteParams};
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::ivf::compaction_vector_segment_merge_groups;
    use crate::index::{CreateIndexBuilder, DatasetIndexExt, LogicalVectorIndex};
    use crate::session::Session;
    use crate::utils::test::serializing_cache::SerializingCacheBackend;
    use arrow_array::types::{Float32Type, Float64Type, Int32Type, UInt8Type};
    use arrow_array::{
        FixedSizeListArray, Float16Array, Float32Array, RecordBatch, RecordBatchIterator,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::Future;
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::cache::{CacheBackend, CacheCodec, CacheEntry, InternalCacheKey};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{BatchCount, Dimension, RowCount};
    use lance_derive::async_trait;
    use lance_file::format::MAGIC;
    use lance_file::writer::FileWriterOptions;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::ivf::storage::IVF_METADATA_KEY;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, IndexType};
    use lance_linalg::distance::DistanceType;
    use lance_table::feature_flags::Feature;
    use lance_table::format::IndexFile;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use uuid::Uuid;

    fn file_object_store_uri(path: &str) -> String {
        let prefix = if path.starts_with('/') { "" } else { "/" };
        format!("file-object-store://{prefix}{path}")
    }

    async fn oracle_merge_groups(dataset: &Dataset, segments: &[&IndexMetadata]) -> Vec<Vec<Uuid>> {
        let reference = segments.iter().find(|s| is_merge_candidate(s)).unwrap();
        let column = dataset.schema().field_path(reference.fields[0]).unwrap();
        let mut opened = Vec::new();
        for segment in segments {
            if is_merge_candidate(segment)
                && segment.fields == reference.fields
                && let Ok(index) = dataset
                    .open_vector_index(&column, &segment.uuid, &NoOpMetricsCollector)
                    .await
            {
                opened.push(((*segment).clone(), index));
            }
        }
        let logical = LogicalVectorIndex::try_new(reference.name.clone(), column, opened).unwrap();
        let ivf = logical.as_ivf().unwrap();
        compaction_vector_segment_merge_groups(&ivf)
    }

    fn order_by_uuids<'a>(
        committed: &'a [IndexMetadata],
        order: &[Uuid],
    ) -> Vec<&'a IndexMetadata> {
        order
            .iter()
            .map(|uuid| {
                committed
                    .iter()
                    .find(|seg| seg.uuid == *uuid)
                    .expect("committed segment missing")
            })
            .collect()
    }

    async fn clone_segment_files(
        dataset: &Dataset,
        template: &IndexMetadata,
        new_uuid: Uuid,
        fragment_ids: impl IntoIterator<Item = u32>,
    ) -> IndexMetadata {
        let mut segment = template.clone();
        segment.uuid = new_uuid;
        segment.fragment_bitmap = Some(RoaringBitmap::from_iter(fragment_ids));
        for file in template.files.as_ref().unwrap() {
            dataset
                .table_state
                .object_store
                .copy(
                    &dataset
                        .indices_dir()
                        .join(template.uuid.to_string())
                        .join(file.path.as_str()),
                    &dataset
                        .indices_dir()
                        .join(segment.uuid.to_string())
                        .join(file.path.as_str()),
                )
                .await
                .unwrap();
        }
        segment
    }

    fn group_uuids(groups: &[Vec<&IndexMetadata>]) -> Vec<Vec<Uuid>> {
        groups
            .iter()
            .map(|group| group.iter().map(|s| s.uuid).collect())
            .collect()
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_parity_ivf_flat_and_sq() {
        const DIM: u32 = 8;
        let test_dir = TempStrDir::default();
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec_f32",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .col(
                "vec_f64",
                lance_datagen::array::rand_vec::<Float64Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(4));
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Float32 IVF_FLAT: 2 shared-model segments + 1 distinct-centroid segment + 1 shared with first.
        let centroids_a = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();
        let centroids_b = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();

        let params_a = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids_a.clone())).unwrap(),
        );
        let params_b = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids_b.clone())).unwrap(),
        );
        let tmpl_a =
            CreateIndexBuilder::new(&mut dataset, &["vec_f32"], IndexType::Vector, &params_a)
                .name("vec_f32_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();
        let tmpl_b =
            CreateIndexBuilder::new(&mut dataset, &["vec_f32"], IndexType::Vector, &params_b)
                .name("vec_f32_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();

        let seg0 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [0]).await;
        let seg1 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [1]).await;
        let seg2 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [2]).await;
        let seg3 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [3]).await;
        let f32_order = [seg0.uuid, seg1.uuid, seg2.uuid, seg3.uuid];
        let expected_ids = vec![vec![seg0.uuid, seg2.uuid], vec![seg1.uuid, seg3.uuid]];
        dataset
            .commit_existing_index_segments("vec_f32_idx", "vec_f32", vec![seg0, seg1, seg2, seg3])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("vec_f32_idx").await.unwrap();
        let refs = order_by_uuids(&committed, &f32_order);
        let actual = vector_segment_merge_groups_for_compaction(&dataset, &refs).await;
        let oracle = oracle_merge_groups(&dataset, &refs).await;
        assert_eq!(group_uuids(&actual), expected_ids);
        assert_eq!(group_uuids(&actual), oracle);

        // Float64 IVF_FLAT parity.
        {
            let params =
                VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(2));
            let tmpl =
                CreateIndexBuilder::new(&mut dataset, &["vec_f64"], IndexType::Vector, &params)
                    .name("vec_f64_idx".to_string())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            let s0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0, 1]).await;
            let s1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2, 3]).await;
            dataset
                .commit_existing_index_segments("vec_f64_idx", "vec_f64", vec![s0, s1])
                .await
                .unwrap();
            let committed = dataset.load_indices_by_name("vec_f64_idx").await.unwrap();
            let refs: Vec<&IndexMetadata> = committed.iter().collect();
            let actual = vector_segment_merge_groups_for_compaction(&dataset, &refs).await;
            let oracle = oracle_merge_groups(&dataset, &refs).await;
            assert_eq!(group_uuids(&actual), oracle);
            assert_eq!(actual.len(), 1);
            assert_eq!(actual[0].len(), 2);
        }

        // Float16 IVF_FLAT parity on a dedicated Float16 dataset.
        {
            let f16_dir = TempStrDir::default();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "vec_f16",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float16, true)),
                    DIM as i32,
                ),
                false,
            )]));
            let make_batch = |offset: usize| {
                let vals: Vec<f16> = (0..(32 * DIM as usize))
                    .map(|i| f16::from_f32(((i + offset) % 23) as f32 * 0.1))
                    .collect();
                let fsl =
                    FixedSizeListArray::try_new_from_values(Float16Array::from(vals), DIM as i32)
                        .unwrap();
                RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
            };
            let batches = vec![Ok(make_batch(0)), Ok(make_batch(100))];
            let reader = RecordBatchIterator::new(batches, schema);
            let mut f16_ds = Dataset::write(
                reader,
                f16_dir.as_str(),
                Some(WriteParams {
                    max_rows_per_file: 32,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let params =
                VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(2));
            let tmpl =
                CreateIndexBuilder::new(&mut f16_ds, &["vec_f16"], IndexType::Vector, &params)
                    .name("vec_f16_idx".to_string())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            let s0 = clone_segment_files(&f16_ds, &tmpl, Uuid::new_v4(), [0]).await;
            let s1 = clone_segment_files(&f16_ds, &tmpl, Uuid::new_v4(), [1]).await;
            f16_ds
                .commit_existing_index_segments("vec_f16_idx", "vec_f16", vec![s0, s1])
                .await
                .unwrap();
            let committed = f16_ds.load_indices_by_name("vec_f16_idx").await.unwrap();
            let refs: Vec<&IndexMetadata> = committed.iter().collect();
            let actual = vector_segment_merge_groups_for_compaction(&f16_ds, &refs).await;
            let oracle = oracle_merge_groups(&f16_ds, &refs).await;
            assert_eq!(group_uuids(&actual), oracle);
            assert_eq!(actual.len(), 1);
            assert_eq!(actual[0].len(), 2);
        }

        // IVF_SQ parity: compatible pair + differing centroids + differing bounds.
        let sq_params_a = VectorIndexParams::with_ivf_sq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids_a)).unwrap(),
            SQBuildParams::default(),
        );
        let sq_params_b = VectorIndexParams::with_ivf_sq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids_b)).unwrap(),
            SQBuildParams::default(),
        );
        let sq_a =
            CreateIndexBuilder::new(&mut dataset, &["vec_f32"], IndexType::Vector, &sq_params_a)
                .name("vec_sq_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();
        let sq_b =
            CreateIndexBuilder::new(&mut dataset, &["vec_f32"], IndexType::Vector, &sq_params_b)
                .name("vec_sq_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();
        let s0 = clone_segment_files(&dataset, &sq_a, Uuid::new_v4(), [0]).await;
        let s1 = clone_segment_files(&dataset, &sq_b, Uuid::new_v4(), [1]).await;
        let s2 = clone_segment_files(&dataset, &sq_a, Uuid::new_v4(), [2, 3]).await;
        let sq_order = [s0.uuid, s1.uuid, s2.uuid];
        let expected_sq = vec![vec![s0.uuid, s2.uuid], vec![s1.uuid]];
        dataset
            .commit_existing_index_segments("vec_sq_idx", "vec_f32", vec![s0, s1, s2])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("vec_sq_idx").await.unwrap();
        let refs = order_by_uuids(&committed, &sq_order);
        let actual = vector_segment_merge_groups_for_compaction(&dataset, &refs).await;
        let oracle = oracle_merge_groups(&dataset, &refs).await;
        assert_eq!(group_uuids(&actual), expected_sq);
        assert_eq!(group_uuids(&actual), oracle);
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_uint8_flatbin_returns_singletons() {
        const DIM: u32 = 8;
        let test_dir = TempStrDir::default();
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec_u8",
                lance_datagen::array::rand_vec::<UInt8Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(2));
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params =
            VectorIndexParams::with_ivf_flat_params(DistanceType::Hamming, IvfBuildParams::new(2));
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec_u8"], IndexType::Vector, &params)
            .name("vec_u8_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        let s0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0]).await;
        let s1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [1]).await;
        dataset
            .commit_existing_index_segments("vec_u8_idx", "vec_u8", vec![s0, s1])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("vec_u8_idx").await.unwrap();
        let refs: Vec<&IndexMetadata> = committed.iter().collect();
        let actual = vector_segment_merge_groups_for_compaction(&dataset, &refs).await;
        let oracle = oracle_merge_groups(&dataset, &refs).await;
        assert_eq!(group_uuids(&actual), oracle);
        assert_eq!(actual.len(), 2);
        assert!(actual.iter().all(|g| g.len() == 1));
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_legacy_v0_1_v0_2_zero_full_open_and_corrupt_short() {
        const DIM: u32 = 8;
        let test_dir = TempStrDir::default();
        let uri = file_object_store_uri(test_dir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(5));
        let mut dataset = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.25_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
        );
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();

        let mut valid0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0]).await;
        valid0.files = Some(vec![]);
        let mut valid1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [1]).await;
        valid1.files = Some(vec![]);

        // Commit valid cloned segments first with empty `files` (serialized as
        // `files: None`, skipping CreateIndex backfill and matching homogeneous
        // unknown-file-size manifests), then replace on-disk index files with
        // legacy/corrupt payloads to exercise compaction grouping.
        let mut legacy_short = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2]).await;
        let legacy_short_uuid = legacy_short.uuid;
        legacy_short.files = Some(vec![]);

        let mut legacy_v02 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [3]).await;
        let legacy_v02_uuid = legacy_v02.uuid;
        legacy_v02.files = Some(vec![]);

        let mut corrupt_seg = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [4]).await;
        let corrupt_uuid = corrupt_seg.uuid;
        corrupt_seg.files = Some(vec![]);

        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![
                            valid0.clone(),
                            legacy_short.clone(),
                            legacy_v02.clone(),
                            corrupt_seg.clone(),
                            valid1.clone(),
                        ],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        // Short (< 40 B) legacy v0.1 file with no auxiliary.idx.
        let mut legacy_short_bytes = vec![0u8; 16];
        legacy_short_bytes[8..10].copy_from_slice(&0u16.to_le_bytes());
        legacy_short_bytes[10..12].copy_from_slice(&1u16.to_le_bytes());
        legacy_short_bytes[12..16].copy_from_slice(MAGIC);
        let legacy_short_dir = dataset.indices_dir().join(legacy_short_uuid.to_string());
        dataset
            .table_state
            .object_store
            .put(
                &legacy_short_dir.clone().join(INDEX_FILE_NAME),
                &legacy_short_bytes,
            )
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&legacy_short_dir.join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap();

        // >= 40 B legacy v0.2 file (exercises both unknown-size two-step and
        // known-size 1-GET `try_open_for_dispatch` V1 branches without opening auxiliary.idx).
        let legacy_v02_len = 64usize;
        let mut legacy_v02_bytes = vec![0u8; legacy_v02_len];
        legacy_v02_bytes[legacy_v02_len - 8..legacy_v02_len - 6]
            .copy_from_slice(&0u16.to_le_bytes());
        legacy_v02_bytes[legacy_v02_len - 6..legacy_v02_len - 4]
            .copy_from_slice(&2u16.to_le_bytes());
        legacy_v02_bytes[legacy_v02_len - 4..].copy_from_slice(MAGIC);
        let legacy_v02_dir = dataset.indices_dir().join(legacy_v02_uuid.to_string());
        dataset
            .table_state
            .object_store
            .put(
                &legacy_v02_dir.clone().join(INDEX_FILE_NAME),
                &legacy_v02_bytes,
            )
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&legacy_v02_dir.join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap();

        // Corrupt < 40 B non-legacy file (must return Err and be skipped).
        let corrupt_bytes = vec![0xFFu8; 12];
        let corrupt_dir = dataset.indices_dir().join(corrupt_uuid.to_string());
        dataset
            .table_state
            .object_store
            .put(&corrupt_dir.clone().join(INDEX_FILE_NAME), &corrupt_bytes)
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&corrupt_dir.join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap();

        // Also directly exercise known-size < 40 B metadata on both short files.
        let fresh_ds = Dataset::open(test_dir.as_str()).await.unwrap();
        let scheduler = ScanScheduler::new(
            Arc::clone(&fresh_ds.table_state.object_store),
            SchedulerConfig::max_bandwidth(&fresh_ds.table_state.object_store),
        );
        let budget = Arc::new(Semaphore::new(COMPACTION_MODEL_BUDGET_KIB));
        let mut legacy_short_known = legacy_short.clone();
        legacy_short_known.files = Some(vec![IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: legacy_short_bytes.len() as u64,
            file_metadata_size_bytes: None,
        }]);
        assert!(
            inspect_compaction_vector_segment(
                &fresh_ds,
                "vec",
                &legacy_short_known,
                &scheduler,
                &budget,
                COMPACTION_MODEL_BUDGET_KIB,
            )
            .await
            .is_ok()
        );
        let mut legacy_v02_known = legacy_v02.clone();
        legacy_v02_known.files = Some(vec![IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: legacy_v02_bytes.len() as u64,
            file_metadata_size_bytes: None,
        }]);
        assert!(
            inspect_compaction_vector_segment(
                &fresh_ds,
                "vec",
                &legacy_v02_known,
                &scheduler,
                &budget,
                COMPACTION_MODEL_BUDGET_KIB,
            )
            .await
            .is_ok()
        );
        let mut corrupt_known = corrupt_seg.clone();
        corrupt_known.files = Some(vec![IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: corrupt_bytes.len() as u64,
            file_metadata_size_bytes: None,
        }]);
        assert!(
            inspect_compaction_vector_segment(
                &fresh_ds,
                "vec",
                &corrupt_known,
                &scheduler,
                &budget,
                COMPACTION_MODEL_BUDGET_KIB,
            )
            .await
            .is_err()
        );

        let committed = fresh_ds.load_indices_by_name("vec_idx").await.unwrap();
        let refs = order_by_uuids(
            &committed,
            &[
                valid0.uuid,
                legacy_short_uuid,
                legacy_v02_uuid,
                corrupt_uuid,
                valid1.uuid,
            ],
        );

        // Reset IO stats right before grouping.
        let _ = fresh_ds.table_state.object_store.io_stats_incremental();
        let groups = vector_segment_merge_groups_for_compaction(&fresh_ds, &refs).await;
        let io = fresh_ds.table_state.object_store.io_stats_incremental();

        assert_eq!(
            group_uuids(&groups),
            vec![
                vec![valid0.uuid, valid1.uuid],
                vec![legacy_short_uuid],
                vec![legacy_v02_uuid],
                vec![corrupt_uuid],
            ]
        );
        // Zero auxiliary.idx reads for the legacy or corrupt segments (no full legacy open).
        for uuid in [legacy_short_uuid, legacy_v02_uuid, corrupt_uuid] {
            let uuid_str = uuid.to_string();
            assert!(
                !io.requests.iter().any(|req| {
                    let p = req.path.as_ref();
                    p.contains(&uuid_str) && p.ends_with(INDEX_AUXILIARY_FILE_NAME)
                }),
                "unexpected auxiliary.idx read for legacy/corrupt segment {uuid_str}: {:?}",
                io.requests
            );
        }
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_interleaved_oversized_and_unknown_size_no_deadlock() {
        // 2050 partitions * 2048 dim * 4 bytes = ~16.79 MiB (> 16 MiB COMPACTION_MODEL_BUDGET_KIB).
        const DIM: u32 = 2048;
        const PARTITIONS: usize = 2050;
        let test_dir = TempStrDir::default();
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(4), BatchCount::from(4));
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let make_centroids = |base: f32| {
            let values = (0..PARTITIONS * DIM as usize)
                .map(|i| base + (i % 17) as f32 * 0.01)
                .collect::<Vec<f32>>();
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
        };
        let params_a = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(PARTITIONS, Arc::new(make_centroids(0.0))).unwrap(),
        );
        let params_b = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(PARTITIONS, Arc::new(make_centroids(10.0))).unwrap(),
        );
        let tmpl_a = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params_a)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        let tmpl_b = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params_b)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        assert!(
            tmpl_a
                .file_size_map()
                .get(INDEX_FILE_NAME)
                .copied()
                .unwrap_or(0)
                > 16 * 1024 * 1024,
            "test fixture must exceed 16 MiB payload budget"
        );

        let a0 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [0]).await;
        let b0 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [1]).await;
        let a1 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [2]).await;
        let b1 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [3]).await;
        let order = [a0.uuid, b0.uuid, a1.uuid, b1.uuid];
        let expected = vec![vec![a0.uuid, a1.uuid], vec![b0.uuid, b1.uuid]];
        dataset
            .commit_existing_index_segments(
                "vec_idx",
                "vec",
                vec![a0.clone(), b0.clone(), a1.clone(), b1.clone()],
            )
            .await
            .unwrap();

        // 1. Oversized with known file sizes (> 16 MiB) in interleaved [A, B, A, B] order
        //    under a 16 MiB semaphore budget so each segment owns 100% of the budget.
        let committed = dataset.load_indices_by_name("vec_idx").await.unwrap();
        let refs = order_by_uuids(&committed, &order);
        let groups = tokio::time::timeout(
            Duration::from_secs(30),
            vector_segment_merge_groups_for_compaction_with_budget(&dataset, &refs, 16 * 1024),
        )
        .await
        .expect("oversized interleaved [A, B, A, B] grouping must not deadlock");
        assert_eq!(group_uuids(&groups), expected);

        // 2. Oversized with manifest-unknown file sizes (`files: None`) in interleaved [A, B, A, B] order.
        let mut ua0 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [0]).await;
        let mut ub0 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [1]).await;
        let mut ua1 = clone_segment_files(&dataset, &tmpl_a, Uuid::new_v4(), [2]).await;
        let mut ub1 = clone_segment_files(&dataset, &tmpl_b, Uuid::new_v4(), [3]).await;
        for seg in [&mut ua0, &mut ub0, &mut ua1, &mut ub1] {
            seg.name = "vec_idx_unknown".to_string();
            seg.files = Some(vec![]);
        }
        let u_order = [ua0.uuid, ub0.uuid, ua1.uuid, ub1.uuid];
        let u_expected = vec![vec![ua0.uuid, ua1.uuid], vec![ub0.uuid, ub1.uuid]];
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![ua0, ub0, ua1, ub1],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let committed_unknown = dataset
            .load_indices_by_name("vec_idx_unknown")
            .await
            .unwrap();
        let unknown_refs = order_by_uuids(&committed_unknown, &u_order);
        let groups_unknown = tokio::time::timeout(
            Duration::from_secs(30),
            vector_segment_merge_groups_for_compaction_with_budget(
                &dataset,
                &unknown_refs,
                16 * 1024,
            ),
        )
        .await
        .expect("unknown-size interleaved [A, B, A, B] grouping must not deadlock");
        assert_eq!(group_uuids(&groups_unknown), u_expected);
    }

    /// Disk-tier tracking backend wrapping `SerializingCacheBackend` to prove
    /// compaction grouping never promotes or reads non-resident disk entries.
    #[derive(Debug)]
    struct DiskTierTrackingBackend {
        inner: SerializingCacheBackend,
        disk_get_calls: AtomicUsize,
        insert_calls: AtomicUsize,
        non_index_metadata_inserts: AtomicUsize,
    }

    impl DiskTierTrackingBackend {
        fn new() -> Self {
            Self {
                inner: SerializingCacheBackend::new(),
                disk_get_calls: AtomicUsize::new(0),
                insert_calls: AtomicUsize::new(0),
                non_index_metadata_inserts: AtomicUsize::new(0),
            }
        }

        fn restart(&self) -> Self {
            Self {
                inner: self.inner.restart(),
                disk_get_calls: AtomicUsize::new(0),
                insert_calls: AtomicUsize::new(0),
                non_index_metadata_inserts: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl CacheBackend for DiskTierTrackingBackend {
        async fn get(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            if codec.is_some() {
                self.disk_get_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.get(key, codec).await
        }

        async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
            self.inner.get_resident(key).await
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            codec: Option<CacheCodec>,
        ) {
            self.insert_calls.fetch_add(1, Ordering::Relaxed);
            if !entry.is::<Vec<IndexMetadata>>() {
                self.non_index_metadata_inserts
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.inner.insert(key, entry, size_bytes, codec).await;
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: Pin<
                Box<dyn Future<Output = lance_core::Result<(CacheEntry, usize)>> + Send + 'a>,
            >,
            codec: Option<CacheCodec>,
        ) -> lance_core::Result<(CacheEntry, bool)> {
            self.inner.get_or_insert(key, loader, codec).await
        }

        async fn clear(&self) {
            self.inner.clear().await;
        }

        async fn num_entries(&self) -> usize {
            self.inner.num_entries().await
        }

        async fn size_bytes(&self) -> usize {
            self.inner.size_bytes().await
        }

        fn capacity_bytes(&self) -> Option<usize> {
            self.inner.capacity_bytes()
        }
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_io_cache_and_disk_tier_invariants() {
        const DIM: u32 = 128;
        let test_dir = TempStrDir::default();
        let uri = file_object_store_uri(test_dir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(128), BatchCount::from(4));
        let mut dataset = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 128,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.5_f32; (DIM * 4) as usize]),
            DIM as i32,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(4, Arc::new(centroids)).unwrap(),
        );
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        let segs = vec![
            clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0]).await,
            clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [1]).await,
            clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2]).await,
            clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [3]).await,
        ];
        let aux_size = tmpl
            .file_size_map()
            .get(INDEX_AUXILIARY_FILE_NAME)
            .copied()
            .unwrap();
        assert!(aux_size > 16 * 1024, "aux file should exceed 16 KiB");
        dataset
            .commit_existing_index_segments("vec_idx", "vec", segs)
            .await
            .unwrap();

        // 1. Cold run with disk-tier tracking backend: 0 cache admissions, header-only aux reads.
        let backend = Arc::new(DiskTierTrackingBackend::new());
        let session = Arc::new(Session::with_index_cache_backend(
            backend.clone() as Arc<dyn CacheBackend>,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let cold_ds = DatasetBuilder::from_uri(&uri)
            .with_session(session)
            .load()
            .await
            .unwrap();
        let committed = cold_ds.load_indices_by_name("vec_idx").await.unwrap();
        let refs: Vec<&IndexMetadata> = committed.iter().collect();
        // Reset counters after manifest index-list loading so assertions measure
        // strictly `vector_segment_merge_groups_for_compaction`.
        backend.insert_calls.store(0, Ordering::Relaxed);
        backend.disk_get_calls.store(0, Ordering::Relaxed);
        let _ = cold_ds.table_state.object_store.io_stats_incremental();

        let groups = vector_segment_merge_groups_for_compaction(&cold_ds, &refs).await;
        let io = cold_ds.table_state.object_store.io_stats_incremental();

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 4);
        assert_eq!(
            backend.insert_calls.load(Ordering::Relaxed),
            0,
            "cold grouping must not admit into index_cache"
        );
        assert_eq!(
            backend
                .inner
                .serialized_insert_count("lance.vector.ivf.IvfState")
                .await,
            0,
            "cold grouping must not admit IvfIndexState into index_cache"
        );
        assert_eq!(
            backend.disk_get_calls.load(Ordering::Relaxed),
            0,
            "cold grouping must not read from disk cache tier"
        );
        let aux_reads: Vec<_> = io
            .requests
            .iter()
            .filter(|req| req.path.as_ref().ends_with(INDEX_AUXILIARY_FILE_NAME))
            .collect();
        assert_eq!(
            aux_reads.len(),
            4,
            "expected 1 header range read per aux file"
        );
        for req in aux_reads {
            let len = req
                .range
                .as_ref()
                .map(|r| r.end - r.start)
                .expect("aux read must be a bounded range GET, not full GET");
            assert!(
                len <= 8 * 1024,
                "aux read exceeded 8 KiB header read: {len} bytes ({req:?})"
            );
        }

        // 1b. Repeated-session + permuted-order calls hit metadata_cache with
        // ZERO object-store reads, ZERO index_cache admissions, ZERO disk-tier reads,
        // and preserve exact caller input ordering.
        let mut reversed_refs = refs.clone();
        reversed_refs.reverse();
        let expected_reversed: Vec<Uuid> = reversed_refs.iter().map(|s| s.uuid).collect();
        let _ = cold_ds.table_state.object_store.io_stats_incremental();
        let groups_repeat =
            vector_segment_merge_groups_for_compaction(&cold_ds, &reversed_refs).await;
        let repeat_io = cold_ds.table_state.object_store.io_stats_incremental();
        assert_eq!(group_uuids(&groups_repeat), vec![expected_reversed]);
        assert_eq!(
            repeat_io.read_iops, 0,
            "repeated-session grouping must hit metadata_cache with 0 storage reads, got {:?}",
            repeat_io.requests
        );
        assert_eq!(
            backend.insert_calls.load(Ordering::Relaxed),
            0,
            "repeated-session grouping must not admit into index_cache"
        );
        assert_eq!(
            backend.disk_get_calls.load(Ordering::Relaxed),
            0,
            "repeated-session grouping must not read from disk cache tier"
        );

        // 2. Disk-only (non-resident) cache entry: populate disk tier via real open, restart
        // backend so L1 is empty while disk tier holds serialized IvfIndexState, and assert
        // grouping performs ZERO disk reads / promotions.
        cold_ds
            .open_vector_index("vec", &committed[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(backend.inner.serialized_entry_count().await > 0);
        let restarted = Arc::new(backend.restart());
        let restarted_session = Arc::new(Session::with_index_cache_backend(
            restarted.clone() as Arc<dyn CacheBackend>,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let disk_only_ds = DatasetBuilder::from_uri(&uri)
            .with_session(restarted_session)
            .load()
            .await
            .unwrap();
        let committed_disk = disk_only_ds.load_indices_by_name("vec_idx").await.unwrap();
        let refs_disk: Vec<&IndexMetadata> = committed_disk.iter().collect();
        restarted.insert_calls.store(0, Ordering::Relaxed);
        restarted.disk_get_calls.store(0, Ordering::Relaxed);
        let groups_disk =
            vector_segment_merge_groups_for_compaction(&disk_only_ds, &refs_disk).await;
        assert_eq!(groups_disk.len(), 1);
        assert_eq!(groups_disk[0].len(), 4);
        assert_eq!(
            restarted.disk_get_calls.load(Ordering::Relaxed),
            0,
            "non-resident disk-tier entry must never be read or promoted"
        );
        assert_eq!(
            restarted.insert_calls.load(Ordering::Relaxed),
            0,
            "disk-only grouping must not admit into index_cache"
        );

        // 3. Warm RAM-resident cache hit: populate RAM-resident IvfIndexState via normal Session,
        // then assert ZERO object-store reads during grouping.
        let warm_session = Arc::new(Session::default());
        let warm_ds = DatasetBuilder::from_uri(&uri)
            .with_session(warm_session)
            .load()
            .await
            .unwrap();
        let committed_warm = warm_ds.load_indices_by_name("vec_idx").await.unwrap();
        for seg in committed_warm.iter() {
            warm_ds
                .open_vector_index("vec", &seg.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
        }
        let refs_warm: Vec<&IndexMetadata> = committed_warm.iter().collect();
        let _ = warm_ds.table_state.object_store.io_stats_incremental();
        let groups_warm = vector_segment_merge_groups_for_compaction(&warm_ds, &refs_warm).await;
        let warm_io = warm_ds.table_state.object_store.io_stats_incremental();
        assert_eq!(groups_warm.len(), 1);
        assert_eq!(groups_warm[0].len(), 4);
        assert_eq!(
            warm_io.read_iops, 0,
            "RAM-resident IvfIndexState hit must perform 0 object-store reads, got {:?}",
            warm_io.requests
        );
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_error_and_boundary_cases() {
        const DIM: u32 = 8;
        let test_dir = TempStrDir::default();
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(6));
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 32,
                features: FeatureChange::enabling([Feature::LocalFragmentAliases]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.1_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
        );
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();

        let mut valid0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0]).await;
        valid0.files = Some(vec![]);
        let mut valid1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [1]).await;
        valid1.files = Some(vec![]);

        // Commit valid cloned segments first with empty `files` (serialized as
        // `files: None`) so CreateIndex compatibility checks pass without
        // recording stale file sizes, then remove/corrupt files on disk.
        let mut missing_seg = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2]).await;
        missing_seg.files = Some(vec![]);

        let mut bad_aux_seg = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [3]).await;
        bad_aux_seg.files = Some(vec![]);

        // Non-empty local_fragment_aliases.
        let mut aliased_seg = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [4]).await;
        aliased_seg.files = Some(vec![]);
        aliased_seg.local_fragment_aliases.insert(4, 99);

        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![
                            valid0.clone(),
                            missing_seg.clone(),
                            bad_aux_seg.clone(),
                            aliased_seg.clone(),
                            valid1.clone(),
                        ],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        // Remove missing_seg's index files from storage.
        let missing_dir = dataset.indices_dir().join(missing_seg.uuid.to_string());
        dataset
            .table_state
            .object_store
            .delete(&missing_dir.clone().join(INDEX_FILE_NAME))
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&missing_dir.join(INDEX_AUXILIARY_FILE_NAME))
            .await
            .unwrap();

        // Corrupt bad_aux_seg's auxiliary.idx with an out-of-range aux_ivf_pos.
        let bad_aux_path = dataset
            .indices_dir()
            .join(bad_aux_seg.uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        {
            let orig_aux_schema = {
                let scheduler = ScanScheduler::new(
                    dataset.table_state.object_store.clone(),
                    SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
                );
                let reader = dataset
                    .table_state
                    .object_store
                    .open_range_reader(&bad_aux_path, None)
                    .await
                    .unwrap();
                let fs = scheduler.open_reader(reader.into());
                lance_file::reader::FileReader::read_schema(&fs)
                    .await
                    .unwrap()
            };
            let mut bad_schema = orig_aux_schema.clone();
            bad_schema
                .metadata
                .insert(IVF_METADATA_KEY.to_string(), "999".to_string());
            let writer = dataset
                .table_state
                .object_store
                .create(&bad_aux_path)
                .await
                .unwrap();
            let mut fw = lance_file::versions::v2_0::Writer::try_new(
                writer,
                bad_schema,
                FileWriterOptions::default(),
            )
            .unwrap();
            fw.finish().await.unwrap();
        }

        let fresh_ds = Dataset::open(test_dir.as_str()).await.unwrap();
        let committed = fresh_ds.load_indices_by_name("vec_idx").await.unwrap();
        let refs = order_by_uuids(
            &committed,
            &[
                valid0.uuid,
                missing_seg.uuid,
                bad_aux_seg.uuid,
                aliased_seg.uuid,
                valid1.uuid,
            ],
        );
        let groups = vector_segment_merge_groups_for_compaction(&fresh_ds, &refs).await;
        assert_eq!(
            group_uuids(&groups),
            vec![
                vec![valid0.uuid, valid1.uuid],
                vec![missing_seg.uuid],
                vec![bad_aux_seg.uuid],
                vec![aliased_seg.uuid],
            ]
        );
        // Transient/missing segment failures must NOT be cached in metadata_cache:
        // calling again must still re-attempt inspection against storage.
        let _ = fresh_ds.table_state.object_store.io_stats_incremental();
        let groups_retry = vector_segment_merge_groups_for_compaction(&fresh_ds, &refs).await;
        let retry_io = fresh_ds.table_state.object_store.io_stats_incremental();
        assert_eq!(group_uuids(&groups_retry), group_uuids(&groups));
        assert!(
            retry_io.read_iops > 0,
            "degraded fallback with failed segments must not be cached in metadata_cache"
        );

        // Wrong index_version vs auxiliary identity column (_rowid vs _rowaddr)
        // must be rejected by `check_vector_identity_domain` and fall back to singletons.
        let mut wrong_domain0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0]).await;
        wrong_domain0.name = "vec_wrong_domain_idx".to_string();
        wrong_domain0.index_version = IndexType::IvfFlat.version();
        let mut wrong_domain1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [5]).await;
        wrong_domain1.name = "vec_wrong_domain_idx".to_string();
        wrong_domain1.index_version = IndexType::IvfFlat.version();
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![wrong_domain0.clone(), wrong_domain1.clone()],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let wrong_committed = dataset
            .load_indices_by_name("vec_wrong_domain_idx")
            .await
            .unwrap();
        let wrong_refs =
            order_by_uuids(&wrong_committed, &[wrong_domain0.uuid, wrong_domain1.uuid]);
        let wrong_groups = vector_segment_merge_groups_for_compaction(&dataset, &wrong_refs).await;
        assert_eq!(
            group_uuids(&wrong_groups),
            vec![vec![wrong_domain0.uuid], vec![wrong_domain1.uuid]]
        );

        // Mixed address-domain and row-id-domain opened segments -> full singleton fallback.
        let mut mixed0 = valid0.clone();
        mixed0.index_version = IndexType::IvfFlat.row_id_domain_version();
        let mut mixed1 = valid1.clone();
        mixed1.index_version = IndexType::IvfFlat.version();
        let mixed_refs = vec![&mixed0, &mixed1];
        let mixed_groups = vector_segment_merge_groups_for_compaction(&dataset, &mixed_refs).await;
        assert_eq!(
            group_uuids(&mixed_groups),
            vec![vec![valid0.uuid], vec![valid1.uuid]]
        );
    }

    #[tokio::test]
    async fn test_compaction_merge_groups_real_planner_and_compact_files_e2e() {
        const DIM: u32 = 8;
        let test_dir = TempStrDir::default();
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(4));
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.5_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
        );
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        let s0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0, 1]).await;
        let s1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2, 3]).await;
        dataset
            .commit_existing_index_segments("vec_idx", "vec", vec![s0, s1])
            .await
            .unwrap();

        let options = CompactionOptions {
            target_rows_per_fragment: 1_000,
            ..Default::default()
        };
        let plan = DefaultCompactionPlanner::new(options.clone())
            .unwrap()
            .with_index_remapper(&DatasetIndexRemapperOptions::default())
            .plan(&dataset)
            .await
            .unwrap();
        assert_eq!(plan.num_tasks(), 1);
        assert_eq!(
            plan.tasks[0].fragments.len(),
            4,
            "remapper-enabled planner must cross physical segment boundaries for compatible segments"
        );

        compact_files(&mut dataset, options, None).await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);
        let indices = dataset.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(indices.len(), 1);
        dataset.validate().await.unwrap();
    }

    #[tokio::test]
    async fn test_compact_files_vector_remap_zero_cache_admission_and_disk_tier_invariants() {
        const DIM: u32 = 16;
        let test_dir = TempStrDir::default();
        let uri = file_object_store_uri(test_dir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
            )
            .into_reader_rows(RowCount::from(32), BatchCount::from(4));
        let mut dataset = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.25_f32; (DIM * 2) as usize]),
            DIM as i32,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
        );
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        let s0 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [0, 1]).await;
        let s1 = clone_segment_files(&dataset, &tmpl, Uuid::new_v4(), [2, 3]).await;
        dataset
            .commit_existing_index_segments("vec_idx", "vec", vec![s0.clone(), s1.clone()])
            .await
            .unwrap();

        // 1. Populate a disk-backed cache via foreground opens, then restart
        //    so both segments exist ONLY in the non-resident disk tier.
        let initial_backend = Arc::new(DiskTierTrackingBackend::new());
        let warm_session = Arc::new(Session::with_index_cache_backend(
            initial_backend.clone() as Arc<dyn CacheBackend>,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let warm_ds = DatasetBuilder::from_uri(&uri)
            .with_session(warm_session)
            .load()
            .await
            .unwrap();
        warm_ds
            .open_vector_index("vec", &s0.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        warm_ds
            .open_vector_index("vec", &s1.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            initial_backend.insert_calls.load(Ordering::Relaxed) > 0,
            "foreground query opens must populate the disk-backed cache tier"
        );

        let restarted_backend = Arc::new(initial_backend.restart());
        let compact_session = Arc::new(Session::with_index_cache_backend(
            restarted_backend.clone() as Arc<dyn CacheBackend>,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let mut compact_ds = DatasetBuilder::from_uri(&uri)
            .with_session(compact_session)
            .load()
            .await
            .unwrap();
        let ivf_state_inserts_before = restarted_backend
            .inner
            .serialized_insert_count("lance.vector.ivf.IvfState")
            .await;
        assert_eq!(
            ivf_state_inserts_before, 2,
            "disk tier must contain both warmed segments before restart"
        );
        assert_eq!(
            restarted_backend.inner.l1_entry_count().await,
            0,
            "restarted cache must begin with empty RAM tier"
        );
        restarted_backend.insert_calls.store(0, Ordering::Relaxed);
        restarted_backend
            .non_index_metadata_inserts
            .store(0, Ordering::Relaxed);
        restarted_backend.disk_get_calls.store(0, Ordering::Relaxed);

        // 2. Full end-to-end compact_files (planning + remap + merge) must not
        //    promote disk-only entries or admit any vector index state/partitions
        //    into Session.index_cache (only manifest `Vec<IndexMetadata>` listings
        //    may be loaded).
        let options = CompactionOptions {
            target_rows_per_fragment: 1_000,
            ..Default::default()
        };
        compact_files(&mut compact_ds, options, None).await.unwrap();
        assert_eq!(compact_ds.get_fragments().len(), 1);
        let indices = compact_ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(
            restarted_backend.disk_get_calls.load(Ordering::Relaxed),
            0,
            "end-to-end compact_files must not promote non-resident disk-tier entries"
        );
        assert_eq!(
            restarted_backend
                .non_index_metadata_inserts
                .load(Ordering::Relaxed),
            0,
            "end-to-end compact_files must not admit vector index state/partitions into Session.index_cache"
        );
        assert_eq!(
            restarted_backend
                .inner
                .serialized_insert_count("lance.vector.ivf.IvfState")
                .await,
            ivf_state_inserts_before,
            "end-to-end compact_files must not admit new IvfIndexState entries into Session.index_cache"
        );
        compact_ds.validate().await.unwrap();
    }
}

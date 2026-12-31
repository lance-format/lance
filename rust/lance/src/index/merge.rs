// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Distributed vector index segment merge: planning, execution, and commit.
//!
//! ```text
//! coordinator                worker(s)                    coordinator
//! plan                       execute_index_merge_task     commit
//!    |                             |                          |
//! IndexMergePlan  --------->  IndexMergeResult  ---------> manifest
//! ```
//!
//! The plan pins the snapshot and the exact source set. Workers reopen at that
//! snapshot and revalidate. The commit compare-and-swaps the exact sources and
//! treats every worker report as untrusted: output files are checked against
//! the store, the segment is opened through the production vector index reader,
//! and its durable model and row identity are fenced to the task.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::storage::Path;
use lance_core::{Error, Result};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::vector::distributed::index_merger::{
    SegmentContentDigest, ensure_ivf_centroids_compatible, ensure_segment_quantizer_models_match,
    read_segment_content_digest_with_filter_and_spill_store, read_segment_ivf_centroids,
};
use lance_index::vector::ivf::storage::{
    IVF_METADATA_KEY, IVF_VECTOR_NORM_STATS_KEY, VectorNormStats, reconcile_vector_norm_stats,
};
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_io::utils::CachedFileSize;
use lance_table::format::overlay::staleness::overlay_affects_index;
use lance_table::format::{IndexFile, IndexMetadata, list_index_files_with_sizes};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::index::api::DatasetIndexExt;
use crate::index::frag_reuse::{OpenPurpose, SegmentRemappingPlan};
use crate::index::segment::{
    segment_has_vector_details, validate_segment_index_details, validate_segment_metadata,
};
use crate::index::segment_merge::{
    EXACT_SOURCE_CAS_PROPERTY, INDEX_MERGE_CONTRACT_VERSION, IndexMergeFile, IndexMergeFingerprint,
    IndexMergeOutput, IndexMergePlan, IndexMergeResult, IndexMergeSource, IndexMergeTask,
    check_disjoint_outputs, check_output_identity, fragment_ids, reconcile_attempts,
};

/// A worker output that passed admission, pinned by content hash.
struct ValidatedOutput {
    source_dir: Path,
    files: Vec<IndexFile>,
    hashes: Vec<[u8; 32]>,
}

/// A coordinator-owned copy that is safe to publish.
struct PublishedOutput {
    uuid: Uuid,
    files: Vec<IndexFile>,
}

/// Bytes read per hash pass. Large enough to keep syscall overhead low and
/// small enough that admission memory does not grow with the index.
const HASH_READ_CHUNK: u64 = 8 * 1024 * 1024;

/// Hash one object in bounded chunks.
async fn hash_object(storage: &Storage, path: &Path, size: u64) -> Result<[u8; 32]> {
    let mut hasher = blake3::Hasher::new();
    let mut offset = 0;
    while offset < size {
        let end = (offset + HASH_READ_CHUNK).min(size);
        let bytes = storage
            .read_range(path, offset..end)
            .await
            .map_err(|err| Error::io(format!("cannot hash {path}: {err}")))?;
        hasher.update(&bytes);
        offset = end;
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Copy a validated output into a coordinator-owned directory.
///
/// The destination UUID is minted here and never disclosed to a worker, so the
/// published path cannot be targeted. Each copy is re-hashed against the bytes
/// admission checked, which closes the validate-to-publish overwrite window.
async fn publish_validated_output(
    dataset: &Dataset,
    validated: &ValidatedOutput,
) -> Result<PublishedOutput> {
    let storage = dataset.storage(None).await?;
    let uuid = Uuid::new_v4();
    let dest_dir = dataset.indices_dir().join(uuid.to_string());

    for (file, expected_hash) in validated.files.iter().zip(&validated.hashes) {
        let source = validated.source_dir.clone().join(file.path.as_str());
        let destination = dest_dir.clone().join(file.path.as_str());
        storage.copy(&source, &destination).await.map_err(|err| {
            Error::invalid_input(format!(
                "cannot publish validated index file {} into {dest_dir}: {err}",
                file.path
            ))
        })?;
        let copied_hash = hash_object(&storage, &destination, file.size_bytes).await?;
        if &copied_hash != expected_hash {
            return Err(Error::invalid_input(format!(
                "index merge output changed between validation and publication: \
                 {source} no longer matches the validated bytes; re-run the task"
            )));
        }
    }

    let mut published = list_index_files_with_sizes(storage.as_ref(), &dest_dir)
        .await
        .map_err(|err| {
            Error::invalid_input(format!(
                "cannot list published index directory {dest_dir}: {err}"
            ))
        })?;
    published.sort_by(|left, right| left.path.cmp(&right.path));
    let mut expected = validated.files.clone();
    expected.sort_by(|left, right| left.path.cmp(&right.path));
    let published_identity = published
        .iter()
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect::<Vec<_>>();
    let expected_identity = expected
        .iter()
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect::<Vec<_>>();
    if published_identity != expected_identity {
        return Err(Error::invalid_input(format!(
            "published index directory {dest_dir} holds {published_identity:?} but \
             admission validated {expected_identity:?}; re-run the task"
        )));
    }

    Ok(PublishedOutput {
        uuid,
        files: published,
    })
}

/// Directory holding one segment's files, resolved through its base path.
///
/// Segments a shallow clone imported carry `base_id` and live under the base
/// dataset's index directory, so resolving them under the current dataset
/// would make them unreadable.
async fn segment_files_dir(dataset: &Dataset, segment: &IndexMetadata) -> Result<(String, Path)> {
    let store = dataset.storage_for_index(segment).await?;
    let dir = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    Ok((store.store_prefix.clone(), dir))
}

/// Record where a segment lives and what it claimed, for a merge plan.
async fn describe_merge_source(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<IndexMergeSource> {
    let (store_prefix, dir) = segment_files_dir(dataset, segment).await?;
    Ok(IndexMergeSource {
        uuid: segment.uuid,
        dataset_version: segment.dataset_version,
        base_id: segment.base_id,
        store_prefix,
        path: dir.to_string(),
        fragment_ids: fragment_ids(segment.fragment_bitmap.as_ref()),
    })
}

/// Resolve one task's sources against a snapshot, rejecting anything that drifted.
///
/// The returned segments are in the task's order, which the merge relies on: the
/// first shard supplies the IVF model the rest are checked against.
pub(super) async fn resolve_merge_sources(
    dataset: &Dataset,
    plan: &IndexMergePlan,
    task: &IndexMergeTask,
) -> Result<Vec<IndexMetadata>> {
    if task.sources.len() < 2 {
        return Err(Error::invalid_input(format!(
            "index merge task {} has {} sources; a merge task must have at least two",
            task.task_id,
            task.sources.len()
        )));
    }
    let available = dataset.load_indices_by_name(&plan.index_name).await?;
    let by_uuid = available
        .iter()
        .map(|segment| (segment.uuid, segment))
        .collect::<HashMap<_, _>>();

    let mut segments = Vec::with_capacity(task.sources.len());
    let mut coverage = RoaringBitmap::new();
    for source in &task.sources {
        let context = format!("index merge task {}", task.task_id);
        let Some(segment) = by_uuid.get(&source.uuid) else {
            return Err(Error::invalid_input(format!(
                "{context}: source segment {} is not part of index '{}' at dataset version {}",
                source.uuid, plan.index_name, plan.read_version
            )));
        };
        source.check(segment, &context)?;
        plan.fingerprint.check(segment, &context)?;

        let (store_prefix, dir) = segment_files_dir(dataset, segment).await?;
        if store_prefix != source.store_prefix || dir.to_string() != source.path {
            return Err(Error::invalid_input(format!(
                "{context}: source segment {} was planned at {}/{} but resolves to {}/{} \
                 on this worker; re-plan the merge",
                source.uuid, source.store_prefix, source.path, store_prefix, dir
            )));
        }

        let segment_coverage = segment.fragment_bitmap.clone().unwrap_or_default();
        if !segment_coverage.is_disjoint(&coverage) {
            return Err(Error::invalid_input(format!(
                "{context}: source segment {} overlaps an earlier source on fragments {:?}; \
                 a merge task's sources must be disjoint",
                source.uuid,
                (&segment_coverage & &coverage).iter().collect::<Vec<_>>()
            )));
        }
        coverage |= segment_coverage;
        segments.push((*segment).clone());
    }
    Ok(segments)
}

/// Base-aware source directories for a vector segment merge.
///
/// The merge reads every shard through one object store, so cross-store
/// sources are rejected up front rather than failing later as a missing file.
/// A different base in the same store, the shallow-clone case, resolves fine.
pub(super) async fn resolve_vector_source_dirs(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<Vec<Path>> {
    let dataset_store_prefix = dataset.storage(None).await?.store_prefix.clone();
    let mut dirs = Vec::with_capacity(segments.len());
    for segment in segments {
        let (store_prefix, dir) = segment_files_dir(dataset, segment).await?;
        if store_prefix != dataset_store_prefix {
            return Err(Error::not_supported(format!(
                "merge_existing_index_segments: segment {} lives in object store '{}' but \
                 this dataset writes to '{}'; merging segments across object stores is not \
                 supported",
                segment.uuid, store_prefix, dataset_store_prefix
            )));
        }
        dirs.push(dir);
    }
    Ok(dirs)
}

/// Per-shard row filters that execution applies before merging a task's sources.
///
/// The expected content digest at commit time uses the same shard ownership
/// and deletion filters as the worker, in each shard's stored identity domain.
pub(super) async fn vector_merge_row_filters(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<Option<Vec<lance_index::scalar::OldIndexDataFilter>>> {
    let segment_refs = segments.iter().collect::<Vec<_>>();
    // A tagged fragment-reuse history stores a source's row addresses in
    // rewritten (retired) fragments and translates them to live destinations at
    // read time. The merge kernel copies raw stored addresses, so filtering them
    // against the derived live coverage drops every translated row. Remapping
    // must happen before filtering, and the merged output must keep the
    // pre-remap domain for the reader to translate; until execution and
    // admission share that remapped filter, reject such sources rather than
    // publish an index that silently loses rows.
    if crate::index::append::tagged_segment_coverage(dataset, &segment_refs, None)
        .await?
        .is_some()
    {
        return Err(Error::not_supported(
            "distributed vector segment merge does not support sources on a tagged \
             fragment-reuse history yet: their stored addresses must be remapped to live \
             fragments before filtering, and the merged output must keep the pre-remap \
             domain; rebuild the index without rewriting its fragments"
                .to_string(),
        ));
    }
    let has_frag_reuse = crate::index::loading::load_all_indices(dataset)
        .await?
        .iter()
        .any(|index| index.name == lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
    let address_domain = super::vector::vector_segments_are_address_domain(segments.iter())?;
    if has_frag_reuse && address_domain {
        // The listing names live fragments, but the files can contain older
        // addresses. Copying without a per-source filter can resurrect rows
        // whose ownership was withdrawn after a vector update.
        return Err(Error::not_supported(
            "distributed merge of row-address vector segments with a v0 fragment-reuse index \
             requires per-source ownership in the stored address domain"
                .to_string(),
        ));
    }
    // A deferred remap leaves a source's bytes addressed by its pre-remap
    // fragments while the manifest bitmap already names the destinations. The
    // merged segment keeps those pre-remap addresses and relies on the fragment
    // reuse index to translate them at read time, so filtering by the manifest
    // bitmap would drop every row. Skip the per-shard filter in that case; a
    // stable-row-id index stores unchanged ids, so its filter still applies.
    if has_frag_reuse && !dataset.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    let live = dataset.load_fragment_bitmap().await?;
    let mut filters = Vec::with_capacity(segments.len());
    for segment in segments {
        let effective = segment.effective_fragment_bitmap(&live).ok_or_else(|| {
            Error::invalid_input(format!(
                "Vector merge: segment {} is missing fragment coverage",
                segment.uuid
            ))
        })?;
        let deleted = if dataset.manifest.uses_stable_row_ids() {
            RoaringBitmap::new()
        } else {
            segment.deleted_fragment_bitmap(&live).unwrap_or_default()
        };
        filters.push(
            crate::index::append::build_old_data_filter(
                dataset,
                &effective,
                &deleted,
                address_domain,
            )
            .await?,
        );
    }
    require_filters(filters)
}

fn require_filters(
    filters: Vec<Option<lance_index::scalar::OldIndexDataFilter>>,
) -> Result<Option<Vec<lance_index::scalar::OldIndexDataFilter>>> {
    let filters = filters
        .into_iter()
        .map(|filter| {
            filter.ok_or_else(|| {
                Error::internal("Vector segment ownership filter is missing".to_string())
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(filters))
}

/// Reject merges that would collapse an overlay-refreshed source to its build version.
///
/// The local merge path refreshes covered vectors when a relevant data overlay is
/// newer than the oldest source, then stamps the merge snapshot's version. This
/// path copies source bytes under a byte fence and stamps the oldest source
/// version, so publishing here would let `fast_search` mask a row that a newer
/// source already indexed at its overlay-updated vector. Fail closed until the
/// distributed path can perform that refresh under its content fence.
async fn ensure_no_stale_overlay_merge(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<()> {
    let Some(reference) = segments.first() else {
        return Ok(());
    };
    let source_version = segments
        .iter()
        .map(|segment| segment.dataset_version)
        .min()
        .unwrap_or(dataset.manifest.version);
    let fields = reference.dependency_fields();
    let stale_overlay = dataset.load_all_fragments().await?.iter().any(|fragment| {
        fragment.overlays.iter().any(|overlay| {
            overlay_affects_index(overlay, &fields, source_version, dataset.schema())
        })
    });
    if stale_overlay {
        return Err(Error::not_supported(format!(
            "distributed vector segment merge does not support sources with a data overlay newer \
             than the oldest source (version {source_version}): the local merge path refreshes \
             the covered vectors before stamping a newer version, but the distributed content \
             fence cannot express that refresh; merge these segments through optimize on one \
             node instead"
        )));
    }
    Ok(())
}

/// Derive a vector segment's query model from its durable files.
///
/// Reads the metric, compression, and graph config the files actually declare,
/// so the commit can fence a worker output against its sources rather than
/// trusting the worker's own report.
async fn durable_vector_model(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<lance_index::pb::VectorIndexDetails> {
    let details =
        crate::index::vector::details::infer_vector_index_details(dataset, segment).await?;
    details
        .to_msg::<lance_index::pb::VectorIndexDetails>()
        .map_err(|err| Error::index(err.to_string()))
}

/// Verify a winning attempt's reported files against the object store.
///
/// The report is untrusted worker input whose file list becomes durable
/// manifest metadata, so the store is the truth: the listing must match the
/// report on path and size, every file must decode as a Lance file, and the
/// returned listing is what the commit persists.
async fn validate_merge_output_files(
    dataset: &Dataset,
    index_name: &str,
    result: &IndexMergeResult,
    source_segments: &[IndexMetadata],
) -> Result<ValidatedOutput> {
    let storage = dataset.storage(None).await?;
    let dir = dataset.indices_dir().join(result.output.uuid.to_string());
    let mut listed = match list_index_files_with_sizes(storage.as_ref(), &dir).await {
        Ok(files) => files,
        Err(Error::NotFound { .. }) => Vec::new(),
        Err(err) => return Err(err),
    };
    // Staged coverage receipts are provenance, not segment data: the worker
    // never reports them, and the coordinator records its own after publish.
    listed.retain(|file| file.path != crate::index::provenance::STAGED_COVERAGE_FILE);
    listed.sort_by(|a, b| a.path.cmp(&b.path));
    let mut reported = result
        .output
        .files
        .iter()
        .map(IndexFile::from)
        .collect::<Vec<_>>();
    reported.sort_by(|a, b| a.path.cmp(&b.path));
    let reported_identity = reported
        .iter()
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect::<Vec<_>>();
    let listed_identity = listed
        .iter()
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect::<Vec<_>>();
    if listed_identity != reported_identity {
        return Err(Error::invalid_input(format!(
            "index merge result for task {} reports files {:?} for output {} but the \
             store holds {:?}; the report does not describe the written segment, so \
             re-run the task",
            result.task_id,
            reported
                .iter()
                .map(|file| (file.path.as_str(), file.size_bytes))
                .collect::<Vec<_>>(),
            result.output.uuid,
            listed
                .iter()
                .map(|file| (file.path.as_str(), file.size_bytes))
                .collect::<Vec<_>>(),
        )));
    }
    let scan_scheduler = ScanScheduler::new(
        storage.clone(),
        SchedulerConfig::max_bandwidth(storage.as_ref()),
    );
    let vector_plan = result
        .fingerprint
        .index_type_url
        .ends_with("VectorIndexDetails");
    // Planning is vector only, so a non vector fingerprint can only reach the
    // commit through a forged or version skewed contract. Fail closed instead
    // of skipping the vector admission checks below.
    if !vector_plan {
        return Err(Error::invalid_input(format!(
            "index merge result for task {} targets a non vector index ({}), \
             distributed merge currently supports vector indexes",
            result.task_id, result.fingerprint.index_type_url
        )));
    }
    // The production open starts at the index file, so a segment without one
    // is never readable and its family fallback cannot fail closed.
    if !listed.iter().any(|file| file.path == INDEX_FILE_NAME) {
        return Err(Error::invalid_input(format!(
            "index merge result for task {} reports no {} for output {}; the segment \
             would never be readable, re-run the task",
            result.task_id, INDEX_FILE_NAME, result.output.uuid
        )));
    }
    let mut hashes = Vec::with_capacity(listed.len());
    let mut output_index_meta = None;
    let mut output_aux_meta = None;
    for file in &listed {
        let path = dir.clone().join(file.path.as_str());
        // Pin the exact bytes admission is about to trust. The copy into the
        // coordinator-owned directory re-hashes them, so a swap between this
        // read and publication is detected instead of published.
        hashes.push(hash_object(storage.as_ref(), &path, file.size_bytes).await?);
        // A fabricated report can list real sizes for garbage bytes, so decode
        // the file metadata rather than probing the trailing magic.
        let decoded = match scan_scheduler
            .open_file_with_priority(&path, 0, &CachedFileSize::new(file.size_bytes))
            .await
        {
            Ok(file_scheduler) => {
                lance_file::reader::FileReader::read_all_metadata(&file_scheduler).await
            }
            Err(err) => Err(err),
        };
        match decoded {
            Ok(meta) => {
                if file.path == INDEX_FILE_NAME {
                    output_index_meta = Some(meta);
                } else if file.path == INDEX_AUXILIARY_FILE_NAME {
                    output_aux_meta = Some(meta);
                }
            }
            Err(err) => {
                return Err(Error::invalid_input(format!(
                    "index merge output file {} of task {} is not a readable Lance index \
                     file ({}); re-run the task",
                    path, result.task_id, err
                )));
            }
        }
    }
    // Metadata strings are forgeable, so the segment must open through the
    // production vector index reader before it may replace readable sources.
    // A staged segment is not in the manifest, so it opens on an identity plan.
    let keyed_field = result.fingerprint.keyed_field().ok_or_else(|| {
        Error::invalid_input(format!(
            "index merge result for task {} has no keyed field in its fingerprint",
            result.task_id
        ))
    })?;
    let column = dataset.schema().field_path(keyed_field)?;
    let output_meta = result.output_metadata(index_name, result.output.uuid, listed.clone());
    dataset
        .open_vector_index_from_metadata_with_plan(
            &column,
            &output_meta,
            Some(&SegmentRemappingPlan::Identity),
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
        )
        .await
        .map_err(|err| {
            Error::invalid_input(format!(
                "index merge output {} of task {} does not open as its declared \
                 vector index ({}); re-run the task",
                result.output.uuid, result.task_id, err
            ))
        })?;

    // The scanner routes ANN queries on the committed metric without
    // re-opening the index, so the output's durable model must match the
    // sources, not merely its own reported details. Build hints are not part
    // of the query model and stay unchecked. Sources are committed, so the
    // first one's durable model is the trusted reference.
    let output_model = durable_vector_model(dataset, &output_meta)
        .await
        .map_err(|err| {
            Error::invalid_input(format!(
                "index merge output {} of task {} has unreadable durable index model \
                 ({}); re-run the task",
                result.output.uuid, result.task_id, err
            ))
        })?;
    if let Some(reference) = source_segments.first() {
        let source_model = durable_vector_model(dataset, reference)
            .await
            .map_err(|err| {
                Error::invalid_input(format!(
                    "source segment {} of task {} has unreadable durable index \
                     model ({}); re-plan the merge",
                    reference.uuid, result.task_id, err
                ))
            })?;
        if output_model.metric_type != source_model.metric_type
            || output_model.compression != source_model.compression
            || output_model.hnsw_index_config != source_model.hnsw_index_config
        {
            return Err(Error::invalid_input(format!(
                "index merge output {} of task {} carries an index model its sources do \
                 not (output metric {} compression {:?} hnsw {:?}, source metric {} \
                 compression {:?} hnsw {:?}); the output does not come from this task. \
                 Re-plan the merge.",
                result.output.uuid,
                result.task_id,
                output_model.metric_type,
                output_model.compression,
                output_model.hnsw_index_config,
                source_model.metric_type,
                source_model.compression,
                source_model.hnsw_index_config,
            )));
        }
    }

    // The report's own details are persisted verbatim into the manifest, so
    // when populated they must equal the durable model the scanner would
    // otherwise re-derive. Empty details are re-derived from the files,
    // already fenced to the sources above.
    if !result.output.index_details.is_empty() {
        use prost::Message;
        let reported =
            lance_index::pb::VectorIndexDetails::decode(result.output.index_details.as_slice())
                .map_err(|err| {
                    Error::invalid_input(format!(
                        "index merge result for task {} carries undecodable vector index \
                         details ({}); re-run the task",
                        result.task_id, err
                    ))
                })?;
        if reported.metric_type != output_model.metric_type
            || reported.compression != output_model.compression
            || reported.hnsw_index_config != output_model.hnsw_index_config
        {
            return Err(Error::invalid_input(format!(
                "index merge result for task {} declares an index model its durable \
                 files do not carry (reported metric {} compression {:?} hnsw {:?}, \
                 durable metric {} compression {:?} hnsw {:?}); re-run the task",
                result.task_id,
                reported.metric_type,
                reported.compression,
                reported.hnsw_index_config,
                output_model.metric_type,
                output_model.compression,
                output_model.hnsw_index_config,
            )));
        }
    }

    // Matching metric and partition counts are not enough: with different IVF
    // centroids a query routes to partitions the merged rows were never placed
    // in, so results silently disappear. Fence the output to the sources'
    // durable centroid model.
    let output_centroids = read_segment_ivf_centroids(storage.as_ref(), &dir)
        .await
        .map_err(|err| {
            Error::invalid_input(format!(
                "index merge output {} of task {} has unreadable IVF centroids ({});                  re-run the task",
                result.output.uuid, result.task_id, err
            ))
        })?;

    // Openability and row identity are not content provenance: the task binding
    // is untrusted, so the output must hold exactly the `(row id, payload)` pairs
    // its claimed sources hold. Payloads are digested as opaque bytes, so
    // physical addresses, stable row ids, pre-remap addresses, and code layouts
    // all validate without decoding semantics. The IVF partition is part of the
    // identity, so a row moved between partitions cannot pass.
    let spill_store = Some(dataset.session().shared_spill_store());
    let output_content = read_segment_content_digest_with_filter_and_spill_store(
        storage.as_ref(),
        &dir,
        None,
        spill_store.clone(),
    )
    .await
    .map_err(|err| match err {
        err @ Error::DiskCapExceeded { .. } => err,
        err => Error::invalid_input(format!(
            "index merge output {} of task {} has unreadable payload provenance \
             ({}); re-run the task",
            result.output.uuid, result.task_id, err
        )),
    })?;
    let source_dirs = resolve_vector_source_dirs(dataset, source_segments).await?;
    let source_filters = vector_merge_row_filters(dataset, source_segments).await?;
    let mut expected_content = SegmentContentDigest::default();
    for (index, (segment, source_dir)) in source_segments.iter().zip(&source_dirs).enumerate() {
        let source_centroids = read_segment_ivf_centroids(storage.as_ref(), source_dir)
            .await
            .map_err(|err| {
                Error::invalid_input(format!(
                    "source segment {} of task {} has unreadable IVF centroids ({});                      re-plan the merge",
                    segment.uuid, result.task_id, err
                ))
            })?;
        match (&output_centroids, &source_centroids) {
            (Some(output), Some(source)) => {
                ensure_ivf_centroids_compatible(output, source).map_err(|err| {
                    Error::invalid_input(format!(
                        "index merge output {} of task {} does not carry the IVF centroids                          of source segment {} ({}); re-run the task",
                        result.output.uuid, result.task_id, segment.uuid, err
                    ))
                })?;
            }
            (None, None) => {}
            _ => {
                return Err(Error::invalid_input(format!(
                    "index merge output {} of task {} and source segment {} disagree on                      whether they carry IVF centroids; re-run the task",
                    result.output.uuid, result.task_id, segment.uuid
                )));
            }
        }
        let source_content = read_segment_content_digest_with_filter_and_spill_store(
            storage.as_ref(),
            source_dir,
            source_filters.as_ref().map(|filters| &filters[index]),
            spill_store.clone(),
        )
        .await
        .map_err(|err| match err {
            err @ Error::DiskCapExceeded { .. } => err,
            err => Error::invalid_input(format!(
                "source segment {} of task {} has unreadable payload provenance \
                     ({}); re-plan the merge",
                segment.uuid, result.task_id, err
            )),
        })?;
        ensure_segment_quantizer_models_match(storage.as_ref(), &dir, source_dir)
            .await
            .map_err(|err| {
                Error::invalid_input(format!(
                    "index merge output {} of task {} carries a quantizer model its source \
                     segment {} does not ({}); re-run the task",
                    result.output.uuid, result.task_id, segment.uuid, err
                ))
            })?;
        expected_content.merge(&source_content);
    }
    if output_content.num_rows != expected_content.num_rows {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} does not hold the rows of its claimed \
             sources ({} stored, {} expected); the output does not come from this \
             task. Re-plan the merge.",
            result.output.uuid, result.task_id, output_content.num_rows, expected_content.num_rows
        )));
    }
    if output_content != expected_content {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} does not hold the payload of its claimed \
             sources (stored digest {:?}, expected {:?}); the output does not come \
             from this task. Re-plan the merge.",
            result.output.uuid, result.task_id, output_content, expected_content
        )));
    }
    validate_output_vector_norm_stats(
        storage.as_ref(),
        &scan_scheduler,
        result,
        output_model.metric_type,
        output_content.num_rows,
        output_index_meta.as_ref(),
        output_aux_meta.as_ref(),
        &source_dirs,
    )
    .await?;
    Ok(ValidatedOutput {
        source_dir: dir,
        files: listed,
        hashes,
    })
}

/// Read the logical vector count stored in a segment's IVF partition table.
async fn read_segment_ivf_num_rows(
    storage: &Storage,
    scan_scheduler: &Arc<ScanScheduler>,
    segment_dir: &Path,
) -> Result<Option<u64>> {
    use prost::Message;

    let aux_path = segment_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
    if !storage.exists(&aux_path).await? {
        return Ok(None);
    }
    let fh = scan_scheduler
        .open_file(&aux_path, &CachedFileSize::unknown())
        .await?;
    let reader = lance_file::reader::FileReader::try_open(
        fh,
        None,
        Arc::default(),
        &lance_core::cache::LanceCache::no_cache(),
        lance_file::reader::FileReaderOptions::default(),
    )
    .await?;
    let Some(ivf_idx) = reader.metadata().file_schema.metadata.get(IVF_METADATA_KEY) else {
        return Ok(None);
    };
    let ivf_idx: u32 = ivf_idx
        .parse()
        .map_err(|_| Error::index("IVF index parse error".to_string()))?;
    let bytes = reader.read_global_buffer(ivf_idx).await?;
    let ivf = lance_index::pb::Ivf::decode(bytes)?;
    Ok(Some(ivf.lengths.iter().map(|&l| u64::from(l)).sum()))
}

/// Fence query-affecting `lance:ivf:vector_norm_stats` metadata on a worker
/// output against reconciled source evidence. Omitting the key is always
/// fail-closed; presenting it requires valid, matching `index.idx` and
/// `auxiliary.idx` certificates reconciled from verified source segments.
#[allow(clippy::too_many_arguments)]
async fn validate_output_vector_norm_stats(
    storage: &Storage,
    scan_scheduler: &Arc<ScanScheduler>,
    result: &IndexMergeResult,
    metric_type: i32,
    output_num_rows: u64,
    output_index_meta: Option<&lance_file::reader::CachedFileMetadata>,
    output_aux_meta: Option<&lance_file::reader::CachedFileMetadata>,
    source_dirs: &[Path],
) -> Result<()> {
    let out_idx_has_key = output_index_meta.is_some_and(|m| {
        m.file_schema
            .metadata
            .contains_key(IVF_VECTOR_NORM_STATS_KEY)
    });
    let out_aux_has_key = output_aux_meta.is_some_and(|m| {
        m.file_schema
            .metadata
            .contains_key(IVF_VECTOR_NORM_STATS_KEY)
    });
    if !out_idx_has_key && !out_aux_has_key {
        return Ok(());
    }

    if metric_type != lance_index::pb::VectorMetricType::Dot as i32 {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} carries {} metadata on non-Dot metric ({}); \
             re-run the task",
            result.output.uuid, result.task_id, IVF_VECTOR_NORM_STATS_KEY, metric_type
        )));
    }

    let out_idx_stats = output_index_meta
        .and_then(|m| VectorNormStats::try_parse_metadata(&m.file_schema.metadata));
    let out_aux_stats =
        output_aux_meta.and_then(|m| VectorNormStats::try_parse_metadata(&m.file_schema.metadata));
    let (Some(out_idx), Some(out_aux)) = (out_idx_stats, out_aux_stats) else {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} has invalid or incomplete {} metadata across \
             index and auxiliary files; re-run the task",
            result.output.uuid, result.task_id, IVF_VECTOR_NORM_STATS_KEY
        )));
    };
    if !out_idx.approx_eq(&out_aux) || !out_idx.count.is_none_or(|c| c == output_num_rows) {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} carries inconsistent {} metadata or row count \
             (expected {} rows); re-run the task",
            result.output.uuid, result.task_id, IVF_VECTOR_NORM_STATS_KEY, output_num_rows
        )));
    }

    let mut source_stats: Vec<Option<VectorNormStats>> = Vec::with_capacity(source_dirs.len());
    for source_dir in source_dirs {
        let source_rows = read_segment_ivf_num_rows(storage, scan_scheduler, source_dir).await?;
        if source_rows == Some(0) {
            continue;
        }
        let idx_path = source_dir.clone().join(INDEX_FILE_NAME);
        let aux_path = source_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let verified = if storage.exists(&idx_path).await? && storage.exists(&aux_path).await? {
            let idx_fh = scan_scheduler
                .open_file(&idx_path, &CachedFileSize::unknown())
                .await?;
            let aux_fh = scan_scheduler
                .open_file(&aux_path, &CachedFileSize::unknown())
                .await?;
            let idx_meta = lance_file::reader::FileReader::read_all_metadata(&idx_fh).await?;
            let aux_meta = lance_file::reader::FileReader::read_all_metadata(&aux_fh).await?;
            match (
                VectorNormStats::try_parse_metadata(&idx_meta.file_schema.metadata),
                VectorNormStats::try_parse_metadata(&aux_meta.file_schema.metadata),
            ) {
                (Some(s_idx), Some(s_aux))
                    if s_idx.approx_eq(&s_aux)
                        && source_rows
                            .is_some_and(|rows| s_idx.count.is_none_or(|c| c == rows)) =>
                {
                    Some(s_idx)
                }
                _ => None,
            }
        } else {
            None
        };
        source_stats.push(verified);
    }

    let expected = reconcile_vector_norm_stats(&source_stats, output_num_rows, true);
    let matches = expected.as_ref().is_some_and(|exp| {
        exp.approx_eq(&out_idx) || exp.without_exact_moments().approx_eq(&out_idx)
    });
    if !matches {
        return Err(Error::invalid_input(format!(
            "index merge output {} of task {} carries {} metadata not supported by its source \
             segments; re-run the task",
            result.output.uuid, result.task_id, IVF_VECTOR_NORM_STATS_KEY
        )));
    }
    Ok(())
}

/// Plan a distributed merge of `index_name`'s segments.
pub(super) async fn plan_index_segment_merge(
    dataset: &Dataset,
    index_name: &str,
    segments_per_task: usize,
    max_segments_to_merge: Option<usize>,
) -> Result<IndexMergePlan> {
    if segments_per_task < 2 {
        return Err(Error::invalid_input(format!(
            "plan_index_segment_merge requires segments_per_task >= 2, got {}",
            segments_per_task
        )));
    }

    let all_segments = dataset.load_indices_by_name(index_name).await?;
    if all_segments.is_empty() {
        return Err(Error::index_not_found(format!("name={}", index_name)));
    }

    // The distributed contract admits results through vector specific checks
    // (production open, model fence, row identity), so planning any other
    // index family would commit outputs those checks never see.
    if let Some(non_vector) = all_segments
        .iter()
        .find(|segment| !segment_has_vector_details(segment))
    {
        return Err(Error::not_supported(format!(
            "plan_index_segment_merge currently supports vector indexes, segment {} \
             of index {} has type {}",
            non_vector.uuid,
            index_name,
            non_vector
                .index_details
                .as_ref()
                .map(|details| details.type_url.as_str())
                .unwrap_or("unknown (no index details)")
        )));
    }

    // Reject missing coverage across the whole segment set before bounding to a
    // suffix: the commit cannot compare-and-swap a segment whose coverage it
    // cannot read, so its failure would be guaranteed.
    if let Some(legacy) = all_segments
        .iter()
        .find(|segment| segment.fragment_bitmap.is_none())
    {
        return Err(Error::invalid_input(format!(
            "plan_index_segment_merge: segment {} of index {} has no fragment coverage \
             (legacy index format); merging requires fragment coverage, rebuild the index first",
            legacy.uuid, index_name
        )));
    }

    let source_frontier = all_segments
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();

    // Judge coverage against fragments that still exist. A segment whose fragments
    // were all compacted away is dormant and merging it would resurrect stale
    // vectors, but its raw bitmap still names the removed fragments.
    let live = dataset.load_fragment_bitmap().await?;
    let mut segments: Vec<IndexMetadata> = all_segments
        .into_iter()
        .filter(|segment| {
            let keep = segment
                .effective_fragment_bitmap(&live)
                .is_none_or(|bitmap| !bitmap.is_empty());
            if !keep {
                log::debug!(
                    "plan_index_segment_merge: skipping dormant segment {} whose fragment coverage no longer exists",
                    segment.uuid
                );
            }
            keep
        })
        .collect();
    if let Some(max_segments) = max_segments_to_merge {
        segments = segments.split_off(segments.len().saturating_sub(max_segments));
    }

    let plan_id = Uuid::new_v4();
    if segments.len() < 2 {
        return Ok(IndexMergePlan {
            contract_version: INDEX_MERGE_CONTRACT_VERSION,
            plan_id,
            index_name: index_name.to_owned(),
            read_version: dataset.manifest.version,
            // Nothing qualifies, so there is no model to pin. Report the
            // leftover segment's fingerprint, if any, purely for legibility.
            fingerprint: segments
                .first()
                .and_then(|segment| IndexMergeFingerprint::try_from_metadata(segment).ok())
                .unwrap_or_default(),
            source_frontier,
            expected_coverage: Vec::new(),
            tasks: Vec::new(),
        });
    }

    // Match `merge_existing_index_segments` exactly: it compares the keyed field
    // and requires identical carried columns, not whole-`fields` equality. The
    // fingerprint lets a worker prove its snapshot still matches the planned model.
    let fingerprint = IndexMergeFingerprint::try_from_metadata(&segments[0])?;
    for segment in &segments[1..] {
        fingerprint.check(segment, "plan_index_segment_merge")?;
    }

    let mut chunks: Vec<Vec<IndexMetadata>> = segments
        .chunks(segments_per_task)
        .map(|chunk| chunk.to_vec())
        .collect();
    // A trailing group of one cannot merge alone. Folding it into the previous
    // task can erase all parallelism (k=32, N=33 collapses to one 33-input task),
    // so borrow one segment back instead, keeping both tasks within the bound.
    // Only k=2 leaves no room to borrow and needs a task of three.
    if chunks.len() > 1
        && let Some(mut leftover) = chunks.pop_if(|task| task.len() == 1)
    {
        if segments_per_task >= 3 {
            // A chunk produced by chunks() is never empty, so the previous
            // task always has a segment to give back.
            if let Some(borrowed) = chunks.last_mut().and_then(Vec::pop) {
                leftover.insert(0, borrowed);
            }
            chunks.push(leftover);
        } else if let Some(previous_task) = chunks.last_mut() {
            previous_task.extend(leftover);
        } else {
            // Unreachable: chunks.len() > 1 held before the pop above. Keep
            // the leftover rather than dropping planned segments.
            chunks.push(leftover);
        }
    }

    let mut tasks = Vec::with_capacity(chunks.len());
    let mut expected_coverage = RoaringBitmap::new();
    for (task_id, chunk) in chunks.into_iter().enumerate() {
        let mut sources = Vec::with_capacity(chunk.len());
        for segment in &chunk {
            let source = describe_merge_source(dataset, segment).await?;
            expected_coverage.extend(source.fragment_ids.iter().copied());
            sources.push(source);
        }
        tasks.push(IndexMergeTask {
            contract_version: INDEX_MERGE_CONTRACT_VERSION,
            plan_id,
            task_id: task_id as u32,
            sources,
        });
    }

    Ok(IndexMergePlan {
        contract_version: INDEX_MERGE_CONTRACT_VERSION,
        plan_id,
        index_name: index_name.to_owned(),
        read_version: dataset.manifest.version,
        fingerprint,
        source_frontier,
        expected_coverage: expected_coverage.into_iter().collect(),
        tasks,
    })
}

/// Run one task of a merge plan against its pinned snapshot.
pub(super) async fn execute_index_merge_task(
    dataset: &Dataset,
    plan: &IndexMergePlan,
    task_id: u32,
) -> Result<IndexMergeResult> {
    IndexMergePlan::check_contract_version(plan.contract_version, "index merge plan")?;
    let task = plan.task(task_id)?;
    IndexMergePlan::check_contract_version(task.contract_version, "index merge task")?;

    // A worker is handed a plan, not a snapshot. Validating at whatever version
    // this handle sits at could accept a source whose coverage was pruned after
    // planning and then merge the pre-pruning contents anyway.
    let pinned;
    let snapshot = if dataset.manifest.version == plan.read_version {
        dataset
    } else {
        pinned = dataset.checkout_version(plan.read_version).await?;
        &pinned
    };

    let segments = resolve_merge_sources(snapshot, plan, task).await?;
    ensure_no_stale_overlay_merge(snapshot, &segments).await?;
    // A shallow clone's segment files live under the base directory, so the
    // merge needs one resolved source directory per shard, not just one index
    // root for the whole task.
    let source_dirs = resolve_vector_source_dirs(snapshot, &segments).await?;
    let merged =
        crate::index::vector::ivf::merge_segments_with_dirs(snapshot, segments, Some(&source_dirs))
            .await?;
    let details = merged.index_details.as_ref().ok_or_else(|| {
        Error::internal(format!(
            "index merge task {task_id} produced segment {} without index details",
            merged.uuid
        ))
    })?;

    Ok(IndexMergeResult {
        contract_version: INDEX_MERGE_CONTRACT_VERSION,
        plan_id: plan.plan_id,
        task_id,
        attempt_id: Uuid::new_v4(),
        read_version: plan.read_version,
        fingerprint: plan.fingerprint.clone(),
        sources: task.sources.clone(),
        output: IndexMergeOutput {
            uuid: merged.uuid,
            dataset_version: merged.dataset_version,
            index_version: merged.index_version,
            index_type_url: details.type_url.clone(),
            index_details: details.value.clone(),
            fragment_ids: fragment_ids(merged.fragment_bitmap.as_ref()),
            files: merged
                .files
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(IndexMergeFile::from)
                .collect(),
        },
    })
}

/// Publish the merged segments of one fan-out round.
pub(super) async fn commit_index_merge_results(
    dataset: &mut Dataset,
    plan: &IndexMergePlan,
    results: Vec<IndexMergeResult>,
) -> Result<()> {
    IndexMergePlan::check_contract_version(plan.contract_version, "index merge plan")?;
    for task in &plan.tasks {
        IndexMergePlan::check_contract_version(task.contract_version, "index merge task")?;
    }
    plan.check_expected_coverage()?;
    if results.is_empty() {
        return Err(Error::invalid_input(
            "commit_index_merge_results requires at least one merge result".to_owned(),
        ));
    }
    for result in &results {
        result.check_against(plan)?;
    }

    let (results, orphaned) = reconcile_attempts(results)?;
    check_disjoint_outputs(&results)?;

    // Expected content is derived from the snapshot the workers read. A delete
    // that lands after execution but before this commit must not change what a
    // correct task output is allowed to contain.
    let validation_dataset = dataset.checkout_version(plan.read_version).await?;

    // Refresh before validating. The natural flow plans and commits through one
    // handle still sitting at the plan's read version, and a compare-and-swap
    // against that snapshot would compare the plan with itself.
    dataset.checkout_latest().await?;

    // Every output id, losers included, must be globally fresh. Manifest
    // construction drops any existing segment with a reused id, so a collision
    // silently removes coverage from whichever index held it.
    let live_segment_ids = dataset
        .load_indices()
        .await?
        .iter()
        .map(|segment| segment.uuid)
        .collect::<HashSet<_>>();
    check_output_identity(&results, &orphaned, &live_segment_ids)?;

    // Compare-and-swap the exact source set. Re-deriving replacements from
    // current coverage would let a merge planned at V republish entries an
    // indexed-field Update invalidated at V+1, suppressing the flat fallback
    // that should answer for that fragment.
    let current = dataset.load_indices_by_name(&plan.index_name).await?;
    let current_by_uuid = current
        .iter()
        .map(|segment| (segment.uuid, segment))
        .collect::<HashMap<_, _>>();
    // The conflict resolver compares removed UUIDs in the stored provenance
    // domain. Query metadata is remapped through the fragment reuse index, so
    // its bitmap names live destinations while the stored segment still names
    // the retired source fragments; the CAS must remove the stored entries.
    let stored_by_uuid = crate::index::loading::load_all_indices(dataset)
        .await?
        .iter()
        .map(|segment| (segment.uuid, segment.clone()))
        .collect::<HashMap<_, _>>();
    let mut replaced = Vec::new();
    let mut replaced_uuids = HashSet::new();
    for result in &results {
        let context = format!("commit_index_merge_results (task {})", result.task_id);
        for source in &result.sources {
            let Some(segment) = current_by_uuid.get(&source.uuid) else {
                return Err(Error::invalid_input(format!(
                    "commit_index_merge_results: source segment {} of task {} of index \
                     '{}' is no longer part of the index; a concurrent commit replaced \
                     or pruned it, so this merge would republish stale entries. Re-plan \
                     the merge.",
                    source.uuid, result.task_id, plan.index_name
                )));
            };
            source.check(segment, &context)?;
            plan.fingerprint.check(segment, &context)?;
            if replaced_uuids.insert(source.uuid) {
                let stored = stored_by_uuid.get(&source.uuid).ok_or_else(|| {
                    Error::internal(format!(
                        "commit_index_merge_results: stored metadata for source segment {} \
                         disappeared during validation",
                        source.uuid
                    ))
                })?;
                replaced.push(stored.clone());
            }
        }
    }

    let mut validated_outputs = Vec::with_capacity(results.len());
    for result in &results {
        let sources = result
            .sources
            .iter()
            .map(|source| {
                current_by_uuid
                    .get(&source.uuid)
                    .map(|segment| (*segment).clone())
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "commit_index_merge_results: source segment {} vanished \
                             during validation; re-plan the merge",
                            source.uuid
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure_no_stale_overlay_merge(&validation_dataset, &sources).await?;
        validated_outputs.push(
            validate_merge_output_files(&validation_dataset, &plan.index_name, result, &sources)
                .await?,
        );
    }

    // Publish only from a coordinator-owned copy whose identity the worker never
    // learned, so a swap of the validated bytes before publication cannot reach
    // the manifest. This copies the merged index files once per winning round.
    let mut published = Vec::with_capacity(validated_outputs.len());
    for validated in &validated_outputs {
        published.push(publish_validated_output(dataset, validated).await?);
    }
    let mut published_ids = HashSet::with_capacity(published.len());
    for output in &published {
        if !published_ids.insert(output.uuid) {
            return Err(Error::invalid_input(format!(
                "commit_index_merge_results minted duplicate publication identity {}; \
                 re-plan the merge",
                output.uuid
            )));
        }
        if live_segment_ids.contains(&output.uuid) {
            return Err(Error::invalid_input(format!(
                "commit_index_merge_results publication identity {} already belongs to a \
                 committed segment; a concurrent commit reused it. Re-plan the merge.",
                output.uuid
            )));
        }
    }

    let new_indices = results
        .iter()
        .zip(published)
        .map(|(result, output)| result.output_metadata(&plan.index_name, output.uuid, output.files))
        .collect::<Vec<_>>();
    validate_segment_metadata(&plan.index_name, &new_indices)?;
    validate_segment_index_details(&plan.index_name, &new_indices)?;
    for segment in &new_indices {
        segment.validate_covering_fields()?;
    }
    // The publication copy is the segment that lands in the manifest, so bind
    // its staged coverage to this snapshot before the CreateIndex admission
    // check reads it. Without this receipt the commit refuses to publish an
    // unverified coverage.
    for segment in &new_indices {
        crate::index::provenance::record_built_coverage(dataset, segment).await?;
    }

    // Segments outside this round keep answering for their own fragments. An output
    // reaching into one of them would double-count rows, so refuse rather than let
    // the merge silently widen.
    let merged_coverage = new_indices
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.as_ref())
        .fold(RoaringBitmap::new(), |coverage, bitmap| coverage | bitmap);
    for segment in &current {
        if replaced_uuids.contains(&segment.uuid) {
            continue;
        }
        if let Some(bitmap) = &segment.fragment_bitmap
            && !bitmap.is_disjoint(&merged_coverage)
        {
            return Err(Error::invalid_input(format!(
                "commit_index_merge_results: merged segments would overlap untouched \
                 segment {} of index '{}' on fragments {:?}; re-plan the merge",
                segment.uuid,
                plan.index_name,
                (bitmap & &merged_coverage).iter().collect::<Vec<_>>()
            )));
        }
    }

    // The plan's version is the content snapshot the merged data was read
    // at, and MemWAL catch-up derives from the declared read version, so
    // the refreshed coordinator version must not stand in for it. Same-name
    // commits in the replayed window are not conflicts for this commit: the
    // exact-source property waives that rule and re-proves safety instead.
    let transaction = TransactionBuilder::new(
        plan.read_version,
        Operation::CreateIndex {
            new_indices,
            removed_indices: replaced,
        },
    )
    .transaction_properties(Some(Arc::new(HashMap::from([(
        EXACT_SOURCE_CAS_PROPERTY.to_owned(),
        "true".to_owned(),
    )]))))
    .build();
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    // Losing attempts' files stay in place. Their ids are worker input, so
    // deleting by id could destroy a directory this commit never owned.
    // Unreachable from any manifest, they are reclaimed by
    // `cleanup_old_versions` like any other uncommitted index directory.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::SegmentContentDigest;

    #[test]
    fn content_digest_ignores_order_and_batch_boundaries() {
        let mut whole = SegmentContentDigest::default();
        whole.insert(0, 7, b"payload-a");
        whole.insert(0, 9, b"payload-b");

        let mut first_batch = SegmentContentDigest::default();
        first_batch.insert(0, 9, b"payload-b");
        let mut second_batch = SegmentContentDigest::default();
        second_batch.insert(0, 7, b"payload-a");
        first_batch.merge(&second_batch);

        assert_eq!(whole, first_batch);
        assert_eq!(whole.num_rows, 2);
    }

    #[test]
    fn content_digest_detects_foreign_payload_for_same_row() {
        let mut expected = SegmentContentDigest::default();
        expected.insert(0, 7, b"payload-a");

        let mut foreign = SegmentContentDigest::default();
        foreign.insert(0, 7, b"payload-b");

        assert_eq!(expected.num_rows, foreign.num_rows);
        assert_ne!(expected, foreign);
    }

    #[test]
    fn content_digest_binds_ivf_partition() {
        let mut first = SegmentContentDigest::default();
        first.insert(0, 7, b"payload-a");

        let mut moved = SegmentContentDigest::default();
        moved.insert(1, 7, b"payload-a");

        assert_eq!(first.num_rows, moved.num_rows);
        assert_ne!(first, moved);
    }
}

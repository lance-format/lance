// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance_index::{metrics::NoOpMetricsCollector, resources::IndexBuildResources};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use super::{Snapshot, StagedCoverageMode, indexed_data_differs, same_physical_segment, staged_v0};
use crate::index::frag_reuse_with_stable_row_ids::has_frag_reuse_with_stable_row_ids;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::segment_has_inverted_details;
use crate::{Dataset, Error, Result};

pub(crate) const STAGED_COVERAGE_FILE: &str = "_staged_coverage_v1.json";

tokio::task_local! {
    static LOCAL_OPTIMIZE_COVERAGE: RefCell<HashMap<Uuid, LocalCoverageRecord>>;
}

pub(in crate::index) fn in_local_optimize_scope() -> bool {
    LOCAL_OPTIMIZE_COVERAGE.try_with(|_| ()).is_ok()
}

pub(super) fn local_built_coverage<'a>(
    local_built_indices: &'a [IndexMetadata],
    segment: &IndexMetadata,
) -> Option<&'a RoaringBitmap> {
    local_built_indices
        .iter()
        .find(|built| same_physical_segment(built, segment))
        .and_then(|built| built.fragment_bitmap.as_ref())
}

/// Keep writer evidence through validation and retries in a single optimize call.
pub(in crate::index) fn with_local_optimize_coverage<T>(
    operation: impl Future<Output = T>,
) -> impl Future<Output = T> {
    LOCAL_OPTIMIZE_COVERAGE.scope(RefCell::new(HashMap::new()), operation)
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StagedIndexFile {
    path: String,
    size: u64,
    etag: Option<String>,
    version: Option<String>,
}

impl StagedIndexFile {
    fn etag(&self) -> Option<&str> {
        self.etag.as_deref().filter(|etag| !etag.is_empty())
    }

    fn version(&self) -> Option<&str> {
        self.version
            .as_deref()
            .filter(|version| !version.is_empty() && *version != "null")
    }

    fn conflicts_with(&self, actual: &Self) -> bool {
        self.path != actual.path
            || self.size != actual.size
            || self
                .etag()
                .zip(actual.etag())
                .is_some_and(|(left, right)| left != right)
            || self
                .version()
                .zip(actual.version())
                .is_some_and(|(left, right)| left != right)
    }
}

#[derive(Clone)]
struct LocalCoverageRecord {
    record: StagedCoverageRecord,
    snapshot: Arc<Dataset>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct StagedCoverageRecord {
    uuid: Uuid,
    fields: Vec<i32>,
    covering_fields: Vec<i32>,
    index_version: i32,
    index_details: Option<String>,
    pub(super) snapshot_version: u64,
    snapshot_path: String,
    snapshot_etag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot_digest: Option<String>,
    files: Vec<StagedIndexFile>,
    pub(super) fragments: Vec<u32>,
}

impl StagedCoverageRecord {
    fn matches_segment(&self, segment: &IndexMetadata) -> bool {
        self.uuid == segment.uuid
            && self.fields == segment.fields
            && self.covering_fields == segment.covering_fields
            && self.index_version == segment.index_version
            && segment.local_fragment_aliases.is_empty()
            && (self.index_details == index_file_details(segment)
                || self.index_details == segment.index_details.as_deref().map(hash_index_details))
            && !self.files.is_empty()
    }
}

/// Bind the evidence to the snapshot the worker actually read. Explicit V1
/// checkouts may lack an ETag even when the underlying object has one.
async fn staged_snapshot_digest(dataset: &Dataset, ids: &[u32]) -> Result<Option<String>> {
    let manifest = &dataset.manifest;
    let id_u64s: Vec<u64> = ids.iter().map(|&id| u64::from(id)).collect();
    let loaded = dataset.table_view().load_fragments(&id_u64s).await?;
    let fragments = loaded
        .into_iter()
        .map(|fragment| {
            let mut fragment = fragment?.into_owned();
            // Sizing a file mutates this cache on one handle. It is not
            // part of the snapshot identity shared with another process.
            for file in fragment.files.iter_mut().chain(
                fragment
                    .overlays
                    .iter_mut()
                    .map(|overlay| &mut overlay.data_file),
            ) {
                file.file_size_bytes = Default::default();
            }
            Some(fragment)
        })
        .collect::<Option<Vec<_>>>();
    let Some(fragments) = fragments else {
        return Ok(None);
    };
    let fields = manifest
        .schema
        .fields_pre_order()
        .map(|field| {
            (
                field.id,
                field.parent_id,
                &field.name,
                field.logical_type.as_str(),
                field.nullable,
                &field.metadata,
            )
        })
        .collect::<Vec<_>>();
    let bases = manifest
        .base_paths
        .iter()
        .map(|(&id, base)| (id, (&base.path, base.is_dataset_root)))
        .collect::<BTreeMap<_, _>>();
    let identity = (
        manifest.version,
        manifest.timestamp_nanos.to_le_bytes(),
        &manifest.branch,
        manifest.reader_feature_flags,
        &manifest.schema.metadata,
        fields,
        bases,
        fragments,
    );
    let bytes = serde_json::to_value(identity)
        .and_then(|mut identity| {
            identity.sort_all_objects();
            serde_json::to_vec(&identity)
        })
        .map_err(|error| Error::internal(format!("Could not encode staged snapshot: {error}")))?;
    Ok(Some(blake3::hash(&bytes).to_hex().to_string()))
}

/// The most file identities one record write or check requests at once. A
/// segment can have hundreds of files, and every commit attempt checks them.
pub(super) const FILE_IDENTITY_CONCURRENCY: usize = 8;

async fn staged_index_file_identities(
    store: &lance_io::storage::Storage,
    directory: &lance_io::storage::Path,
    index_files: &[lance_table::format::IndexFile],
) -> Result<Vec<StagedIndexFile>> {
    let concurrency = FILE_IDENTITY_CONCURRENCY.min(store.io_parallelism()).max(1);
    let requests = index_files
        .iter()
        .filter(|file| file.path != STAGED_COVERAGE_FILE)
        .map(|file| {
            let path = lance_io::storage::Path::parse(format!("{directory}/{}", file.path))?;
            Ok((file.path.clone(), path))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut files: Vec<StagedIndexFile> = futures::stream::iter(requests)
        .map(|(name, path)| async move {
            let meta = store.stat(&path).await?;
            Ok::<_, Error>(StagedIndexFile {
                path: name,
                size: meta.size,
                etag: meta.e_tag,
                version: meta.version,
            })
        })
        .buffered(concurrency)
        .try_collect()
        .await?;
    files.sort_unstable_by(|left, right| left.path.cmp(&right.path));
    Ok(files)
}

fn hash_index_details(details: &prost_types::Any) -> String {
    use prost::Message;
    blake3::hash(&details.encode_to_vec()).to_hex().to_string()
}

fn index_file_details(segment: &IndexMetadata) -> Option<String> {
    index_details_hash(segment.index_details.as_deref())
}

fn index_details_hash(details: Option<&prost_types::Any>) -> Option<String> {
    let details = details?;
    let Some(name) = crate::index::scalar::SCALAR_INDEX_PLUGIN_REGISTRY
        .canonical_details_type_name(&details.type_url)
    else {
        return Some(hash_index_details(details));
    };
    let type_url = format!("/{name}");
    // Registered aliases describe the same type. Keep the parameter bytes exact.
    let hash = if type_url == details.type_url {
        hash_index_details(details)
    } else {
        hash_index_details(&prost_types::Any {
            type_url,
            value: details.value.clone(),
        })
    };
    Some(hash)
}

/// A merge can retain an older version for address translation. Even at the
/// current version, stable-row-ID fragment reuse may require proof of physical
/// coverage: copied zones can have different boundaries from a fresh build.
pub(crate) async fn record_written_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<()> {
    if segment.dataset_version >= dataset.manifest.version {
        if !dataset.manifest.uses_stable_row_ids() || !staged_v0::uses_build_receipt(segment) {
            return Ok(());
        }
        let indices = dataset
            .table_view()
            .to_table()
            .load_index_metadata()
            .await?;
        if !has_frag_reuse_with_stable_row_ids(&dataset.manifest, &indices) {
            return Ok(());
        }
    }
    record_built_coverage(dataset, segment).await
}

/// Also record directly built staged segments, whose publication may be
/// delayed until cleanup has made their history incomplete.
pub(in crate::index) async fn record_built_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<()> {
    record_built_coverage_with_resources(dataset, segment, None).await
}

pub(in crate::index) async fn record_built_coverage_with_resources(
    dataset: &Dataset,
    segment: &IndexMetadata,
    resources: Option<&IndexBuildResources>,
) -> Result<()> {
    if segment.base_id.is_some() {
        return Ok(());
    }
    let Some(bitmap) = &segment.fragment_bitmap else {
        return Ok(());
    };
    let store = dataset.storage_for_index(segment).await?;
    let directory = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    record_built_coverage_parts(
        dataset,
        &store,
        &directory,
        segment.uuid,
        &segment.fields,
        &segment.covering_fields,
        segment.index_version,
        segment.index_details.as_deref(),
        segment.dataset_version,
        bitmap,
        segment.files.as_deref().unwrap_or_default(),
        resources,
    )
    .await
}

/// Record staged build provenance directly from an uncommitted [`crate::index::IndexSegment`].
pub(in crate::index) async fn record_built_segment_coverage(
    dataset: &Dataset,
    segment: &crate::index::IndexSegment,
    resources: Option<&IndexBuildResources>,
) -> Result<()> {
    let store = dataset.table_state.storage.clone();
    let directory = dataset.indices_dir().join(segment.uuid().to_string());
    record_built_coverage_parts(
        dataset,
        &store,
        &directory,
        segment.uuid(),
        segment.fields(),
        segment.covering_fields(),
        segment.index_version(),
        Some(segment.index_details().as_ref()),
        segment.dataset_version(),
        segment.fragment_bitmap(),
        segment.files(),
        resources,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn record_built_coverage_parts(
    dataset: &Dataset,
    store: &lance_io::storage::Storage,
    directory: &lance_io::storage::Path,
    uuid: Uuid,
    fields: &[i32],
    covering_fields: &[i32],
    index_version: i32,
    index_details: Option<&prost_types::Any>,
    dataset_version: u64,
    bitmap: &RoaringBitmap,
    segment_files: &[lance_table::format::IndexFile],
    resources: Option<&IndexBuildResources>,
) -> Result<()> {
    let snapshot_etag = dataset.manifest_location().e_tag.clone();
    let covered = bitmap & dataset.load_fragment_bitmap().await?.as_ref();
    if covered.is_empty() {
        return Ok(());
    }
    // A later merge needs to distinguish these physical zones from a
    // projection through v0 after optimize's task-local evidence is gone.
    let scoped = LOCAL_OPTIMIZE_COVERAGE.try_with(|_| ()).is_ok();
    let needs_persisted_proof = scoped
        && dataset.manifest.uses_stable_row_ids()
        && staged_v0::is_zoned_details(index_details)
        && dataset_version < dataset.version_id()
        && dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await?
            .is_some();
    let local_only = scoped && !needs_persisted_proof;
    let files = staged_index_file_identities(store, directory, segment_files).await?;
    if files.is_empty() {
        return Ok(());
    }
    let fragments = covered.into_iter().collect::<Vec<_>>();
    let snapshot_digest = if local_only {
        None
    } else {
        staged_snapshot_digest(dataset, &fragments).await?
    };
    let record = StagedCoverageRecord {
        uuid,
        fields: fields.to_vec(),
        covering_fields: covering_fields.to_vec(),
        index_version,
        index_details: index_details_hash(index_details),
        snapshot_version: dataset.manifest.version,
        snapshot_path: dataset.manifest_location().path.to_string(),
        snapshot_etag,
        snapshot_digest,
        files,
        fragments,
    };
    if !local_only {
        let payload = serde_json::to_vec(&record).map_err(|error| {
            Error::internal(format!("Could not encode staged index coverage: {error}"))
        })?;
        let path = directory.clone().join(STAGED_COVERAGE_FILE);
        if let Some(resources) = resources {
            let lifecycle =
                resources.output_lifecycle(&lance_io::local::path_to_filesystem(&path)?)?;
            let (mut writer, output) = store
                .create_staged_with_resources(&path, resources.writer_resources())
                .await?;
            writer.write_all(&payload).await?;
            writer.shutdown().await?;
            drop(writer);
            output.publish()?;
            if let Some(lifecycle) = lifecycle {
                lifecycle.published();
            }
        } else {
            store.put(&path, &payload).await?;
        }
    }
    if scoped {
        LOCAL_OPTIMIZE_COVERAGE.with(|records| {
            records.borrow_mut().insert(
                record.uuid,
                LocalCoverageRecord {
                    record,
                    snapshot: Arc::new(dataset.clone()),
                },
            );
        });
    }
    Ok(())
}

pub(super) async fn read_staged_coverage_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<(StagedCoverageRecord, Option<Arc<Dataset>>)>> {
    if segment.base_id.is_some()
        || (!segment_has_inverted_details(segment)
            && segment.files.as_deref().is_some_and(<[_]>::is_empty))
    {
        return Ok(None);
    }
    if let Some(local) = LOCAL_OPTIMIZE_COVERAGE
        .try_with(|records| records.borrow().get(&segment.uuid).cloned())
        .ok()
        .flatten()
    {
        return Ok(Some((local.record, Some(local.snapshot))));
    }
    let store = dataset.storage_for_index(segment).await?;
    let location = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    let result = match store.read_object(&location).await {
        Ok(result) => result,
        Err(lance_io::storage::Error::NotFound { .. }) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let record = serde_json::from_slice(&result.bytes().await?).map_err(|error| {
        Error::corrupt_file(location, format!("Invalid staged coverage: {error}"))
    })?;
    Ok(Some((record, None)))
}

pub(super) enum CoverageComparison {
    Rebased,
    Endpoints(StagedCoverageMode),
}

pub(super) struct StagedCoverageCheck {
    pub(super) verified: RoaringBitmap,
    pub(super) unversioned_files: bool,
}

enum RecordValidation {
    Verified(Box<Dataset>),
    UnversionedFiles,
    Invalid,
}

pub(super) async fn check_staged_coverage_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
    ambiguous: &RoaringBitmap,
    indexed: &HashSet<i32>,
    (record, snapshot): (StagedCoverageRecord, Option<Arc<Dataset>>),
    read_dataset: Option<&Dataset>,
    comparison: CoverageComparison,
) -> Result<StagedCoverageCheck> {
    let built = match validate_staged_coverage_record_status(
        dataset,
        segment,
        &record,
        snapshot,
        read_dataset,
    )
    .await?
    {
        RecordValidation::Verified(built) => *built,
        RecordValidation::UnversionedFiles => {
            return Ok(StagedCoverageCheck {
                verified: RoaringBitmap::new(),
                unversioned_files: true,
            });
        }
        RecordValidation::Invalid => {
            return Ok(StagedCoverageCheck {
                verified: RoaringBitmap::new(),
                unversioned_files: false,
            });
        }
    };
    let CoverageComparison::Endpoints(mode) = comparison else {
        // The recorded snapshot really supplied these files. Rebase already
        // dealt with changes after it and cannot enlarge that proven bitmap.
        return Ok(StagedCoverageCheck {
            verified: record
                .fragments
                .into_iter()
                .filter(|id| ambiguous.contains(*id))
                .collect(),
            unversioned_files: false,
        });
    };
    // A restamped segment cannot use its declared version as a build watermark.
    let overlay_watermark = if record.snapshot_version == segment.dataset_version {
        mode.overlay_watermark(segment)
    } else {
        None
    };
    let built = Snapshot::new(built).await?;
    let current = Snapshot::new(dataset.clone()).await?;
    let fields = indexed.iter().copied().collect::<Vec<_>>();
    let mut verified = RoaringBitmap::new();
    for id in record.fragments {
        if ambiguous.contains(id)
            && !indexed_data_differs(&built, &current, id, &fields, overlay_watermark).await?
        {
            verified.insert(id);
        }
    }
    Ok(StagedCoverageCheck {
        verified,
        unversioned_files: false,
    })
}

/// Check on-disk FTS files against `record.files`, rejecting any missing file
/// or identity conflict with an actionable `InvalidInput` error. Returns
/// `Ok(true)` only when `record.files == actual_files`.
pub(super) async fn verify_fts_receipt_files(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: &StagedCoverageRecord,
) -> Result<bool> {
    let store = dataset.storage_for_index(segment).await?;
    let directory = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    let actual_files = match staged_index_file_identities(
        &store,
        &directory,
        segment.files.as_deref().unwrap_or_default(),
    )
    .await
    {
        Ok(files) => files,
        Err(error) if matches!(error.find_root(), Error::NotFound { .. }) => {
            return Err(Error::invalid_input(format!(
                "FTS files in {directory} changed since the recorded build. Rebuild the staged index"
            )));
        }
        Err(error) => return Err(error),
    };
    if record.files != actual_files {
        if record.files.len() != actual_files.len()
            || record
                .files
                .iter()
                .zip(&actual_files)
                .any(|(expected, actual)| expected.conflicts_with(actual))
        {
            return Err(Error::invalid_input(format!(
                "FTS files in {directory} changed since the recorded build. Rebuild the staged index"
            )));
        }
        return Ok(false);
    }
    Ok(true)
}

/// Validate a staged FTS receipt when the segment declares the current
/// dataset snapshot. File tampering is always a hard error; metadata,
/// snapshot, or fragment-bitmap mismatches return the unverified coverage
/// while allowing unversioned local stores whose digest and files match.
pub(super) async fn validate_same_snapshot_fts_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    record: &StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
) -> Result<RoaringBitmap> {
    let files_exact = verify_fts_receipt_files(dataset, segment, record).await?;
    if !files_exact || !record.matches_segment(segment) {
        return Ok(coverage.clone());
    }
    let built = match snapshot {
        Some(snapshot) if snapshot.uri() == dataset.uri() => snapshot,
        Some(_) => return Ok(coverage.clone()),
        None => {
            let same_snapshot = match (&dataset.manifest_location().e_tag, &record.snapshot_etag) {
                (Some(actual), Some(expected)) => actual == expected,
                _ => {
                    record.snapshot_digest.is_some()
                        && staged_snapshot_digest(dataset, &record.fragments).await?
                            == record.snapshot_digest
                }
            };
            if !same_snapshot {
                return Ok(coverage.clone());
            }
            Arc::new(dataset.clone())
        }
    };
    if built.manifest_location().path.as_ref() != record.snapshot_path {
        return Ok(coverage.clone());
    }
    let recorded: RoaringBitmap = record.fragments.iter().copied().collect();
    Ok(coverage - &recorded)
}

/// Verify that this receipt's data snapshot and file identities belong to the
/// exact segment that will be published.
pub(super) async fn validate_staged_coverage_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: &StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
    read_dataset: Option<&Dataset>,
) -> Result<Option<Dataset>> {
    match validate_staged_coverage_record_status(dataset, segment, record, snapshot, read_dataset)
        .await?
    {
        RecordValidation::Verified(built) => Ok(Some(*built)),
        RecordValidation::UnversionedFiles | RecordValidation::Invalid => Ok(None),
    }
}

async fn validate_staged_coverage_record_status(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: &StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
    read_dataset: Option<&Dataset>,
) -> Result<RecordValidation> {
    let is_fts = segment_has_inverted_details(segment);
    if is_fts && !verify_fts_receipt_files(dataset, segment, record).await? {
        return Ok(RecordValidation::Invalid);
    }
    if !record.matches_segment(segment) || record.snapshot_version > dataset.manifest.version {
        return Ok(RecordValidation::Invalid);
    }
    let store = dataset.storage_for_index(segment).await?;
    let directory = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    let built = match snapshot {
        Some(snapshot) if snapshot.uri() == dataset.uri() => Arc::unwrap_or_clone(snapshot),
        Some(_) => return Ok(RecordValidation::Invalid),
        None => {
            let built = match read_dataset.filter(|read| {
                read.version_id() == record.snapshot_version && read.uri() == dataset.uri()
            }) {
                Some(read) => read.clone(),
                None => match dataset.checkout_version(record.snapshot_version).await {
                    Ok(built) => built,
                    Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => {
                        return Ok(RecordValidation::Invalid);
                    }
                    Err(error) => return Err(error),
                },
            };
            let same_snapshot = match (&built.manifest_location().e_tag, &record.snapshot_etag) {
                (Some(actual), Some(expected)) => actual == expected,
                _ => {
                    record.snapshot_digest.is_some()
                        && staged_snapshot_digest(&built, &record.fragments).await?
                            == record.snapshot_digest
                }
            };
            if !same_snapshot {
                return Ok(RecordValidation::Invalid);
            }
            built
        }
    };
    if built.manifest_location().path.as_ref() != record.snapshot_path {
        return Ok(RecordValidation::Invalid);
    }
    if !is_fts {
        let actual_files = staged_index_file_identities(
            &store,
            &directory,
            segment.files.as_deref().unwrap_or_default(),
        )
        .await?;
        if record.files != actual_files {
            return Ok(RecordValidation::Invalid);
        }
    }
    if record
        .files
        .iter()
        .any(|file| file.etag().is_none() && file.version().is_none())
    {
        return Ok(RecordValidation::UnversionedFiles);
    }
    Ok(RecordValidation::Verified(Box::new(built)))
}

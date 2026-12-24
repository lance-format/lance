// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance_index::metrics::NoOpMetricsCollector;
use lance_table::format::{Fragment, IndexMetadata, is_detached_version};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{
    Snapshot, StagedCoverageMode, field_affects_index, fragment_field_files, indexed_data_differs,
    indexed_overlays, retained_snapshot, row_id_column_identity, same_physical_segment, staged_v0,
};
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inputs: Option<FragmentInputs>,
}

/// Evidence bound to the segment's original watermark, even when a merge
/// wrote its files at a later snapshot. A missing build manifest must not
/// allow a caller to raise that watermark past an unapplied overlay.
#[derive(Clone, Serialize, Deserialize)]
struct FragmentInputs {
    dataset_version: u64,
    context: String,
    // In the order of StagedCoverageRecord::fragments. Each digest includes
    // the fragment ID, physical files, overlays, row IDs and deletions.
    digests: Vec<String>,
}

impl StagedCoverageRecord {
    pub(super) fn proves_watermark(&self, segment: &IndexMetadata) -> bool {
        self.inputs
            .as_ref()
            .is_some_and(|inputs| inputs.dataset_version == segment.dataset_version)
    }

    // A restamped direct build can be checked against its actual snapshot.
    // A merge that copied older postings must keep their overlay watermark.
    pub(super) fn allows_watermark(&self, segment: &IndexMetadata) -> bool {
        self.inputs.as_ref().is_none_or(|inputs| {
            inputs.dataset_version == segment.dataset_version
                || (inputs.dataset_version == self.snapshot_version
                    && self.snapshot_version < segment.dataset_version)
        })
    }

    async fn matches_snapshot(&self, dataset: &Dataset) -> Result<bool> {
        if let (Some(actual), Some(expected)) =
            (&dataset.manifest_location().e_tag, &self.snapshot_etag)
        {
            return Ok(actual == expected);
        }
        let Some(expected) = &self.snapshot_digest else {
            return Ok(false);
        };
        let Some(fragments) = normalized_fragments(dataset, &self.fragments)
            .await?
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        Ok(staged_snapshot_digest(dataset, &fragments)? == *expected)
    }

    fn matches_segment(&self, segment: &IndexMetadata) -> bool {
        self.uuid == segment.uuid
            && self.allows_watermark(segment)
            && self.fields == segment.fields
            && self.covering_fields == segment.covering_fields
            && self.index_version == segment.index_version
            && segment.local_fragment_aliases.is_empty()
            && (self.index_details == index_file_details(segment)
                || self.index_details == segment.index_details.as_deref().map(hash_index_details))
            && !self.files.is_empty()
    }
}

async fn normalized_fragments(
    dataset: &Dataset,
    ids: &[u32],
) -> Result<impl Iterator<Item = Option<Fragment>>> {
    let ids = ids.iter().map(|&id| u64::from(id)).collect::<Vec<_>>();
    let loaded = dataset.table_view().load_fragments(&ids).await?;
    Ok(loaded.into_iter().map(|fragment| {
        let mut fragment = fragment?.into_owned();
        // Sizing a file mutates this cache on one handle. It is not part of
        // the snapshot identity shared with another process.
        for file in fragment.files.iter_mut().chain(
            fragment
                .overlays
                .iter_mut()
                .map(|overlay| &mut overlay.data_file),
        ) {
            file.file_size_bytes = Default::default();
        }
        Some(fragment)
    }))
}

fn schema_fields<'a>(dataset: &'a Dataset, indexed: Option<&[i32]>) -> impl Serialize + 'a {
    dataset
        .manifest
        .schema
        .fields_pre_order()
        .filter(|field| {
            indexed.is_none_or(|ids| field_affects_index(field.id, ids, dataset.schema()))
        })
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
        .collect::<Vec<_>>()
}

fn base_bindings(dataset: &Dataset) -> impl Serialize + '_ {
    dataset
        .manifest
        .base_paths
        .iter()
        .map(|(&id, base)| (id, (&base.path, base.is_dataset_root)))
        .collect::<BTreeMap<_, _>>()
}

fn digest(identity: impl Serialize) -> Result<String> {
    let bytes = serde_json::to_value(identity)
        .and_then(|mut identity| {
            identity.sort_all_objects();
            serde_json::to_vec(&identity)
        })
        .map_err(|error| Error::internal(format!("Could not encode staged snapshot: {error}")))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

/// Bind the evidence to the snapshot the worker actually read. Explicit V1
/// checkouts may lack an ETag even when the underlying object has one.
fn staged_snapshot_digest(dataset: &Dataset, fragments: &[Fragment]) -> Result<String> {
    let manifest = &dataset.manifest;
    digest((
        manifest.version,
        manifest.timestamp_nanos.to_le_bytes(),
        &manifest.branch,
        manifest.reader_feature_flags,
        &manifest.schema.metadata,
        schema_fields(dataset, None),
        base_bindings(dataset),
        fragments,
    ))
}

impl FragmentInputs {
    fn context(dataset: &Dataset, indexed: &[i32]) -> Result<String> {
        digest((
            dataset.uuid(),
            &dataset.manifest.branch,
            dataset.manifest.uses_stable_row_ids(),
            &dataset.manifest.schema.metadata,
            schema_fields(dataset, Some(indexed)),
            base_bindings(dataset),
        ))
    }

    // Match the columns used by same_field_inputs. Another column can be
    // rewritten in place even when it used to share a file with an indexed one.
    fn fingerprint(dataset: &Dataset, fragment: &Fragment, indexed: &[i32]) -> Result<String> {
        let manifest = &dataset.manifest;
        digest((
            fragment.id,
            fragment.physical_rows,
            &fragment.row_id_meta,
            row_id_column_identity(manifest, fragment)?,
            fragment_field_files(manifest, fragment, indexed),
            indexed_overlays(manifest, fragment, indexed).collect::<Vec<_>>(),
            &fragment.deletion_file,
        ))
    }

    fn capture(
        dataset: &Dataset,
        dataset_version: u64,
        fragments: &[Fragment],
        indexed: &[i32],
    ) -> Result<Self> {
        let digests = fragments
            .iter()
            .map(|fragment| Self::fingerprint(dataset, fragment, indexed))
            .collect::<Result<_>>()?;
        Ok(Self {
            dataset_version,
            context: Self::context(dataset, indexed)?,
            digests,
        })
    }

    async fn matching(
        &self,
        dataset: &Dataset,
        ids: &[u32],
        indexed: &[i32],
        refreshable: Option<&RoaringBitmap>,
    ) -> Result<RoaringBitmap> {
        let mut verified = RoaringBitmap::new();
        if ids.len() != self.digests.len() || self.context != Self::context(dataset, indexed)? {
            return Ok(verified);
        }
        // Bound temporary fragment metadata when recovering a whole index.
        // Missing slots must stay paired with their own digests.
        const BATCH_SIZE: usize = 1024;
        for (ids, digests) in ids.chunks(BATCH_SIZE).zip(self.digests.chunks(BATCH_SIZE)) {
            let fragments = normalized_fragments(dataset, ids).await?;
            for ((&id, expected), fragment) in ids.iter().zip(digests).zip(fragments) {
                let Some(mut fragment) = fragment else {
                    continue;
                };
                // Reconstruct the overlay set at the build. A restore that removed
                // an indexed overlay must still fail the fingerprint comparison.
                if refreshable.is_some_and(|live| live.contains(id)) {
                    fragment
                        .overlays
                        .retain(|overlay| overlay.committed_version <= self.dataset_version);
                }
                // A build with no deletions contains every row a later deletion
                // can leave live. Different deletion files can also mean a restore.
                if Self::fingerprint(dataset, &fragment, indexed)? == *expected
                    || (fragment.deletion_file.take().is_some()
                        && Self::fingerprint(dataset, &fragment, indexed)? == *expected)
                {
                    verified.insert(id);
                }
            }
        }
        Ok(verified)
    }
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
    )
    .await
}

/// Record staged build provenance directly from an uncommitted [`crate::index::IndexSegment`].
pub(in crate::index) async fn record_built_segment_coverage(
    dataset: &Dataset,
    segment: &crate::index::IndexSegment,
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
    let (snapshot_digest, inputs) = if local_only {
        (None, None)
    } else {
        let loaded = normalized_fragments(dataset, &fragments).await?;
        let normalized = fragments
            .iter()
            .zip(loaded)
            .map(|(id, fragment)| {
                fragment.ok_or_else(|| {
                    Error::internal(format!(
                        "Missing staged fragment {id} at version {}",
                        dataset.version_id()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let snapshot_digest = staged_snapshot_digest(dataset, &normalized)?;
        let inputs = FragmentInputs::capture(
            dataset,
            dataset_version,
            &normalized,
            &[fields, covering_fields].concat(),
        )?;
        (Some(snapshot_digest), Some(inputs))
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
        inputs,
        files,
        fragments,
    };
    if !local_only {
        let payload = serde_json::to_vec(&record).map_err(|error| {
            Error::internal(format!("Could not encode staged index coverage: {error}"))
        })?;
        store
            .put(&directory.clone().join(STAGED_COVERAGE_FILE), &payload)
            .await?;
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
    if segment.base_id.is_some() {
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
    Verified(Box<(Dataset, RoaringBitmap)>),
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
    let overlay_watermark = match comparison {
        CoverageComparison::Endpoints(mode)
            if record.snapshot_version == segment.dataset_version =>
        {
            mode.overlay_watermark(segment)
        }
        // A restamped segment cannot use its declared version as a build watermark.
        _ => None,
    };
    let (built, fragments) = match validate_staged_coverage_record_status(
        dataset,
        segment,
        &record,
        snapshot,
        read_dataset,
        overlay_watermark,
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
    // Rebase covers changes after the actual build, not a substitute snapshot.
    if matches!(comparison, CoverageComparison::Rebased)
        && built.version_id() == record.snapshot_version
    {
        return Ok(StagedCoverageCheck {
            verified: fragments & ambiguous,
            unversioned_files: false,
        });
    }
    let built = Snapshot::new(built).await?;
    let current = Snapshot::new(dataset.clone()).await?;
    let fields = indexed.iter().copied().collect::<Vec<_>>();
    let mut verified = RoaringBitmap::new();
    for id in fragments {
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

// Workers may send segment metadata without the file list. Check the
// directory in that case, including when the build snapshot was removed.
async fn segment_file_identities(
    store: &lance_io::storage::Storage,
    directory: &lance_io::storage::Path,
    segment: &IndexMetadata,
) -> Result<Vec<StagedIndexFile>> {
    let listed;
    let files = match segment.files.as_deref() {
        Some(files) if !files.is_empty() => files,
        _ => {
            listed = lance_table::format::list_index_files_with_sizes(store, directory).await?;
            &listed
        }
    };
    staged_index_file_identities(store, directory, files).await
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
    let actual_files = match segment_file_identities(&store, &directory, segment).await {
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
            if !record.matches_snapshot(dataset).await? {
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

/// When cleanup has removed the build manifest, compare the receipt to the
/// live fragments, or to the inputs of the first relevant deferred rewrite.
/// The ordinary freshness walk must still prove every hop after that point.
async fn recover_inputs(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: &StagedCoverageRecord,
    overlay_watermark: Option<u64>,
) -> Result<Option<(Dataset, RoaringBitmap)>> {
    let Some(inputs) = &record.inputs else {
        return Ok(None);
    };
    if inputs.dataset_version != segment.dataset_version
        || is_detached_version(record.snapshot_version)
        || !segment.local_fragment_aliases.is_empty()
        || dataset
            .manifest_location()
            .naming_scheme
            .manifest_path(&dataset.table_state.base, record.snapshot_version)
            .as_ref()
            != record.snapshot_path
    {
        return Ok(None);
    }
    let mut reference = dataset.clone();
    let live = dataset.load_fragment_bitmap().await?;
    let retired = record
        .fragments
        .iter()
        .copied()
        .filter(|id| !live.contains(*id))
        .collect::<RoaringBitmap>();
    if !retired.is_empty()
        && let Some(reuse) = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?
        && let Some(version) = reuse
            .details
            .versions
            .iter()
            .filter(|v| v.dataset_version > record.snapshot_version)
            .find(|v| {
                v.groups.iter().any(|group| {
                    group
                        .old_frags
                        .iter()
                        .any(|f| retired.contains(f.id as u32))
                })
            })
        && let Some(prior) = retained_snapshot(dataset, version.dataset_version).await?
    {
        reference = prior;
    }
    let indexed = [record.fields.as_slice(), record.covering_fields.as_slice()].concat();
    // A later compaction may have materialized an overlay. It cannot be
    // refreshed from the merge snapshot once the source has been retired.
    let refreshable = overlay_watermark.map(|_| live.as_ref());
    let verified = inputs
        .matching(&reference, &record.fragments, &indexed, refreshable)
        .await?;
    Ok((!verified.is_empty()).then_some((reference, verified)))
}

/// Return a snapshot and only the fragments proven against it. Even after
/// cleanup the physical index files must still match the writer's receipt.
pub(super) async fn validate_staged_coverage_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: &StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
    read_dataset: Option<&Dataset>,
    overlay_watermark: Option<u64>,
) -> Result<Option<(Dataset, RoaringBitmap)>> {
    match validate_staged_coverage_record_status(
        dataset,
        segment,
        record,
        snapshot,
        read_dataset,
        overlay_watermark,
    )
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
    overlay_watermark: Option<u64>,
) -> Result<RecordValidation> {
    let is_fts = segment_has_inverted_details(segment);
    if is_fts && !verify_fts_receipt_files(dataset, segment, record).await? {
        return Ok(RecordValidation::Invalid);
    }
    if !record.matches_segment(segment) || record.snapshot_version > dataset.manifest.version {
        return Ok(RecordValidation::Invalid);
    }
    let built = match snapshot {
        Some(snapshot) if snapshot.uri() == dataset.uri() => Some(Arc::unwrap_or_clone(snapshot)),
        Some(_) => return Ok(RecordValidation::Invalid),
        None => {
            let built = match read_dataset.filter(|read| {
                read.version_id() == record.snapshot_version && read.uri() == dataset.uri()
            }) {
                Some(read) => Some(read.clone()),
                None => retained_snapshot(dataset, record.snapshot_version).await?,
            };
            if let Some(built) = &built
                && !record.matches_snapshot(built).await?
            {
                return Ok(RecordValidation::Invalid);
            }
            built
        }
    };
    let verified = if let Some(built) = built {
        if built.manifest_location().path.as_ref() != record.snapshot_path {
            return Ok(RecordValidation::Invalid);
        }
        (built, record.fragments.iter().copied().collect())
    } else if let Some(recovered) =
        recover_inputs(dataset, segment, record, overlay_watermark).await?
    {
        recovered
    } else {
        return Ok(RecordValidation::Invalid);
    };
    if !is_fts {
        let store = dataset.storage_for_index(segment).await?;
        let directory = dataset
            .indice_files_dir(segment)?
            .join(segment.uuid.to_string());
        if record.files != segment_file_identities(&store, &directory, segment).await? {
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
    Ok(RecordValidation::Verified(Box::new(verified)))
}

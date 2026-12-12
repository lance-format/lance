// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use datafusion::execution::SendableRecordBatchStream;
use lance_core::datatypes::FieldId;
use lance_derive::async_trait;
use lance_index::progress::{IndexBuildProgress, noop_progress};
use lance_index::{
    FtsPrewarmResult, IndexParams, IndexType, PrewarmOptions, optimize::OptimizeOptions,
};
use lance_table::format::{IndexFile, IndexMetadata};
use lance_table::transaction::action::{AddIndexSegment, AddIndexSegmentParts, FieldRef, Ref};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::index::segment_merge::{IndexMergePlan, IndexMergeResult};
use crate::{Error, Result};

/// Per-call options for [`DatasetIndexExt::merge_existing_index_segments_with_options`].
/// By default the merge uses a no-op progress callback.
///
/// ```
/// # use lance::index::{IndexBuildProgress, MergeIndexSegmentsOptions};
/// # use std::sync::Arc;
/// # fn options(progress: Arc<dyn IndexBuildProgress>) {
/// let options = MergeIndexSegmentsOptions::default().with_progress(progress);
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct MergeIndexSegmentsOptions {
    pub(super) progress: Arc<dyn IndexBuildProgress>,
}

impl Default for MergeIndexSegmentsOptions {
    fn default() -> Self {
        Self {
            progress: noop_progress(),
        }
    }
}

impl MergeIndexSegmentsOptions {
    /// Observe stages and optional file copies for this merge.
    pub fn with_progress(mut self, progress: Arc<dyn IndexBuildProgress>) -> Self {
        self.progress = progress;
        self
    }
}

/// Statistics for one physical index segment, collected at a dataset read version.
///
/// The payload is opaque to the aggregation API: callers may serialize it, move it
/// to another process, and aggregate it with
/// [`DatasetIndexExt::index_statistics_from_segments`] without the payload being
/// recomputed. Values produced by different index types are not portable between
/// those types.
///
/// ```
/// # use lance::index::IndexSegmentStatistics;
/// # fn round_trip(statistics: &IndexSegmentStatistics) -> serde_json::Result<IndexSegmentStatistics> {
/// let json = serde_json::to_string(statistics)?;
/// serde_json::from_str(&json)
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexSegmentStatistics {
    /// Manifest read version, not the segment's build version.
    pub read_version: u64,
    pub index_uuid: Uuid,
    /// Empty for natively maintained segments with no fragment coverage.
    pub index_type_uri: String,
    /// Index-specific payload; `{}` for natively maintained segments with no fragment coverage.
    pub statistics: serde_json::Value,
}

/// A single physical segment of a logical index.
///
/// Each segment is stored independently and will become one manifest entry when committed.
/// The logical index name is provided separately by the commit API, while physical field and
/// dataset-version provenance travel with the segment.
#[derive(Debug, Clone)]
pub struct IndexSegment {
    /// Unique ID of the physical segment.
    uuid: Uuid,
    /// The fragments covered by this segment.
    fragment_bitmap: RoaringBitmap,
    /// Field IDs whose physical values are encoded in this segment, besides any
    /// that only `covering_fields` lists.
    fields: Vec<FieldId>,
    /// Field IDs whose values this segment carries.
    covering_fields: Vec<FieldId>,
    /// Metadata specific to the index type.
    index_details: Arc<prost_types::Any>,
    /// The on-disk index version for this segment.
    index_version: i32,
    /// Dataset version at which this segment's physical contents were built.
    dataset_version: u64,
    /// The clustering definition this segment was built under, if any.
    clustering_id: Option<u32>,
    /// Generic metadata published with the segment; see `IndexMetadata::metadata`.
    metadata: HashMap<String, String>,
    /// The minor version of the layout its writer produced; see
    /// `IndexMetadata::minor_version`.
    minor_version: u32,
    /// Optional footer-size hints carried from uncommitted index builds:
    /// `path -> (size_bytes, file_metadata_size_bytes)`. Preserved on commit
    /// only when the listed file on storage has the matching `size_bytes`.
    file_metadata_sizes: HashMap<String, (u64, NonZeroU64)>,
    /// Files and sizes written for this segment, when known.
    files: Option<Vec<IndexFile>>,
    /// Timestamp when the segment was built, when recorded.
    created_at: Option<chrono::DateTime<chrono::Utc>>,
}

impl PartialEq for IndexSegment {
    fn eq(&self, other: &Self) -> bool {
        self.uuid == other.uuid
            && self.fragment_bitmap == other.fragment_bitmap
            && self.fields == other.fields
            && self.covering_fields == other.covering_fields
            && self.index_details == other.index_details
            && self.index_version == other.index_version
            && self.dataset_version == other.dataset_version
            && self.clustering_id == other.clustering_id
            && self.metadata == other.metadata
            && self.minor_version == other.minor_version
    }
}

impl IndexSegment {
    /// Create a fully described segment with its physical build provenance.
    pub fn new<I, F, C>(
        uuid: Uuid,
        fragment_bitmap: I,
        fields: F,
        index_details: Arc<prost_types::Any>,
        index_version: i32,
        dataset_version: u64,
        covering_fields: C,
    ) -> Self
    where
        I: IntoIterator<Item = u32>,
        F: IntoIterator<Item = FieldId>,
        C: IntoIterator<Item = FieldId>,
    {
        Self {
            uuid,
            fragment_bitmap: fragment_bitmap.into_iter().collect(),
            fields: fields.into_iter().collect(),
            covering_fields: covering_fields.into_iter().collect(),
            index_details,
            index_version,
            dataset_version,
            clustering_id: None,
            metadata: HashMap::new(),
            minor_version: 0,
            file_metadata_sizes: HashMap::new(),
            files: None,
            created_at: None,
        }
    }

    /// Attach the physical files and sizes produced for this segment.
    pub fn with_files(mut self, files: Vec<IndexFile>) -> Self {
        self.file_metadata_sizes = files
            .iter()
            .filter_map(|file| {
                file.file_metadata_size_bytes
                    .map(|meta_size| (file.path.clone(), (file.size_bytes, meta_size)))
            })
            .collect();
        self.files = Some(files);
        self
    }

    /// Return the physical files recorded for this segment, if any.
    pub fn files(&self) -> &[IndexFile] {
        self.files.as_deref().unwrap_or(&[])
    }

    /// Attach the build timestamp for this segment.
    pub fn with_created_at(mut self, created_at: Option<chrono::DateTime<chrono::Utc>>) -> Self {
        self.created_at = created_at;
        self
    }

    /// Return the build timestamp recorded for this segment, if any.
    pub fn created_at(&self) -> Option<chrono::DateTime<chrono::Utc>> {
        self.created_at
    }

    /// Convert this physical segment into an [`AddIndexSegment`] transaction action
    /// under `index_name` without constructing an intermediate [`IndexMetadata`].
    ///
    /// The caller must uphold the file and coverage preconditions documented on
    /// [`AddIndexSegment::try_new_unchecked`].
    pub fn to_add_index_segment_unchecked(
        &self,
        index_name: impl Into<String>,
    ) -> Result<AddIndexSegment> {
        self.clone().into_add_index_segment_unchecked(index_name)
    }

    /// Consume this physical segment into an [`AddIndexSegment`] transaction action
    /// under `index_name` without constructing an intermediate [`IndexMetadata`].
    ///
    /// The caller must uphold the file and coverage preconditions documented on
    /// [`AddIndexSegment::try_new_unchecked`].
    pub fn into_add_index_segment_unchecked(
        self,
        index_name: impl Into<String>,
    ) -> Result<AddIndexSegment> {
        let keyed_len = IndexMetadata::keyed_fields_of(&self.fields, &self.covering_fields).len();
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: self.uuid,
            name: index_name.into(),
            fields: self.fields[..keyed_len]
                .iter()
                .copied()
                .map(FieldRef::Committed)
                .collect(),
            covering_fields: self
                .covering_fields
                .iter()
                .copied()
                .map(FieldRef::Committed)
                .collect(),
            index_details: Some(self.index_details),
            index_version: self.index_version,
            covered_fragments: Some(
                self.fragment_bitmap
                    .iter()
                    .map(|id| Ref::Committed(u64::from(id)))
                    .collect(),
            ),
            files: self.files.unwrap_or_default(),
            base: None,
            created_at: self.created_at,
            dataset_version: Some(self.dataset_version),
            clustering_id: self.clustering_id.map(|id| Ref::Committed(u64::from(id))),
            metadata: Arc::new(self.metadata),
            data_change: false,
            minor_version: self.minor_version,
        })
    }

    /// Publish the segment with the minor version of the layout its writer
    /// produced. Without it, the segment records minor version 0.
    pub fn with_minor_version(mut self, minor_version: u32) -> Self {
        self.minor_version = minor_version;
        self
    }

    /// Return the minor version of the segment's layout.
    pub fn minor_version(&self) -> u32 {
        self.minor_version
    }

    /// Publish the segment with a clustering reference and generic metadata.
    ///
    /// `clustering_id` must name a definition in the dataset's manifest. The
    /// entries are stored verbatim and preserved by later changes to the
    /// segment; a segment built from this one does not inherit them.
    pub fn with_object_metadata(
        mut self,
        clustering_id: Option<u32>,
        metadata: HashMap<String, String>,
    ) -> Self {
        self.clustering_id = clustering_id;
        self.metadata = metadata;
        self
    }

    /// Return the clustering definition this segment was built under.
    pub fn clustering_id(&self) -> Option<u32> {
        self.clustering_id
    }

    /// Return the generic metadata published with this segment.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub(crate) fn metadata_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.metadata
    }

    pub(crate) fn files_mut(&mut self) -> &mut Vec<IndexFile> {
        self.files.get_or_insert_with(Vec::new)
    }

    /// Return the UUID of this segment.
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    /// Return the fragment coverage of this segment.
    pub fn fragment_bitmap(&self) -> &RoaringBitmap {
        &self.fragment_bitmap
    }

    pub(crate) fn fragment_bitmap_mut(&mut self) -> &mut RoaringBitmap {
        &mut self.fragment_bitmap
    }

    /// Return the field IDs whose values are encoded in this segment, besides any
    /// that only [`Self::covering_fields`] lists.
    pub fn fields(&self) -> &[FieldId] {
        &self.fields
    }

    /// Return the fields whose values this segment carries.
    ///
    /// Read against [`Self::fields`] as [`IndexMetadata::covering_fields`]
    /// describes.
    pub fn covering_fields(&self) -> &[FieldId] {
        &self.covering_fields
    }

    /// Return the single column this segment is keyed on, or `None` when it is
    /// keyed on several fields or on none at all. This reads the metadata
    /// declaration; additional plugin dependencies can require further input
    /// resolution before deciding whether its query inputs are composite.
    ///
    /// Reads the keys as [`IndexMetadata::keyed_field`] does, so a segment
    /// commits under the column its manifest entry is read back keyed on.
    pub fn keyed_field(&self) -> Option<FieldId> {
        match IndexMetadata::keyed_fields_of(&self.fields, &self.covering_fields) {
            [only] => Some(*only),
            _ => None,
        }
    }

    pub(crate) fn declares_same_fields(&self, other: &Self) -> bool {
        IndexMetadata::keyed_fields_of(&self.fields, &self.covering_fields)
            == IndexMetadata::keyed_fields_of(&other.fields, &other.covering_fields)
            && self.covering_fields == other.covering_fields
    }

    /// Return the serialized index details for this segment.
    pub fn index_details(&self) -> &Arc<prost_types::Any> {
        &self.index_details
    }

    /// Return the on-disk index version for this segment.
    pub fn index_version(&self) -> i32 {
        self.index_version
    }

    /// Return the source dataset version for this segment.
    pub fn dataset_version(&self) -> u64 {
        self.dataset_version
    }

    pub(crate) fn file_metadata_sizes(&self) -> &HashMap<String, (u64, NonZeroU64)> {
        &self.file_metadata_sizes
    }

    /// Consume the segment and return its component parts.
    pub fn into_parts(
        self,
    ) -> (
        Uuid,
        RoaringBitmap,
        Vec<FieldId>,
        Vec<FieldId>,
        Arc<prost_types::Any>,
        i32,
        u64,
    ) {
        (
            self.uuid,
            self.fragment_bitmap,
            self.fields,
            self.covering_fields,
            self.index_details,
            self.index_version,
            self.dataset_version,
        )
    }
}

/// Convert an existing index segment representation into [`IndexSegment`].
pub trait IntoIndexSegment {
    /// Convert into an index segment.
    fn into_index_segment(self) -> Result<IndexSegment>;
}

impl IndexSegment {
    /// The segment as index metadata under `name`, for machinery that works
    /// on manifest entries (the commit-time replay). Any known file-metadata
    /// size hints are carried through so commit-time listing can preserve them
    /// when on-storage file sizes still match.
    pub(crate) fn into_metadata(self, name: &str) -> IndexMetadata {
        let files = self.files.or_else(|| {
            (!self.file_metadata_sizes.is_empty()).then(|| {
                self.file_metadata_sizes
                    .into_iter()
                    .map(|(path, (size_bytes, meta_size))| IndexFile {
                        path,
                        size_bytes,
                        file_metadata_size_bytes: Some(meta_size),
                    })
                    .collect()
            })
        });
        IndexMetadata {
            uuid: self.uuid,
            fields: self.fields,
            covering_fields: self.covering_fields,
            name: name.to_string(),
            dataset_version: self.dataset_version,
            fragment_bitmap: Some(self.fragment_bitmap),
            index_details: Some(self.index_details),
            index_version: self.index_version,
            created_at: self.created_at,
            base_id: None,
            files,
            clustering_id: self.clustering_id,
            metadata: self.metadata,
            local_fragment_aliases: Default::default(),
            minor_version: self.minor_version,
        }
    }
}

impl IntoIndexSegment for IndexSegment {
    fn into_index_segment(self) -> Result<IndexSegment> {
        Ok(self)
    }
}

impl IntoIndexSegment for IndexMetadata {
    fn into_index_segment(self) -> Result<IndexSegment> {
        if !self.local_fragment_aliases.is_empty() {
            return Err(Error::not_supported(format!(
                "Index segment {} stores provisional fragment ids. Rewrite the index files before committing the segment",
                self.uuid
            )));
        }
        let fragment_bitmap = self.fragment_bitmap.ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing fragment coverage",
                self.uuid
            ))
        })?;
        let index_details = self.index_details.ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing index details",
                self.uuid
            ))
        })?;

        let files = self.files.unwrap_or_default();

        let segment = IndexSegment::new(
            self.uuid,
            fragment_bitmap.iter(),
            self.fields,
            index_details,
            self.index_version,
            self.dataset_version,
            self.covering_fields,
        )
        .with_object_metadata(self.clustering_id, self.metadata)
        .with_minor_version(self.minor_version)
        .with_files(files)
        .with_created_at(self.created_at);
        Ok(segment)
    }
}

/// Extends [`crate::Dataset`] with secondary index APIs.
#[async_trait]
pub trait DatasetIndexExt {
    type IndexBuilder<'a>
    where
        Self: 'a;

    type SegmentBuilder<'a>
    where
        Self: 'a;

    /// Create a builder for creating an index on columns.
    ///
    /// This returns a builder that can be configured with additional options
    /// like `name()`, `replace()`, and `train()` before awaiting to execute.
    fn create_index_builder<'a>(
        &'a mut self,
        columns: &'a [&'a str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> Self::IndexBuilder<'a>;

    /// Create a read-only builder for constructing an uncommitted [`IndexSegment`]
    /// from an immutable [`crate::Dataset`] without mutating manifest index metadata
    /// (scalar builds also avoid reading manifest index metadata).
    fn index_segment_builder<'a>(
        &'a self,
        columns: &'a [&'a str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> Self::SegmentBuilder<'a>;

    /// Create indices on columns.
    ///
    /// Upon finish, a new dataset version is generated.
    async fn create_index(
        &mut self,
        columns: &[&str],
        index_type: IndexType,
        name: Option<String>,
        params: &dyn IndexParams,
        replace: bool,
    ) -> Result<IndexMetadata>;

    /// Drop indices by name.
    ///
    /// Upon finish, a new dataset version is generated.
    async fn drop_index(&mut self, name: &str) -> Result<()>;

    /// Drop indices by name with optional transaction properties.
    async fn drop_index_with_transaction_properties(
        &mut self,
        name: &str,
        transaction_properties: Option<HashMap<String, String>>,
    ) -> Result<()> {
        if transaction_properties.is_some() {
            return Err(Error::not_supported(
                "drop_index_with_transaction_properties is not supported by this dataset implementation"
                    .to_owned(),
            ));
        }
        self.drop_index(name).await
    }

    /// Prewarm an index by name.
    ///
    /// This will load the index into memory and cache it.
    async fn prewarm_index(&self, name: &str) -> Result<()>;

    /// Prewarm an index by name with additional options.
    async fn prewarm_index_with_options(
        &self,
        _name: &str,
        _options: &PrewarmOptions,
    ) -> Result<()> {
        Err(Error::not_supported(
            "prewarm options are not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Prewarm an index by name with additional options and return the structured outcome.
    async fn prewarm_index_with_options_result(
        &self,
        _name: &str,
        _options: &PrewarmOptions,
    ) -> Result<FtsPrewarmResult> {
        Err(Error::not_supported(
            "prewarm result reports are not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Prewarm selected physical segments of an index by name.
    async fn prewarm_index_segments(&self, _name: &str, _segment_ids: &[Uuid]) -> Result<()> {
        Err(Error::not_supported(
            "segment-level prewarm is not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Prewarm selected physical segments of an index by name with additional options.
    async fn prewarm_index_segments_with_options(
        &self,
        _name: &str,
        _segment_ids: &[Uuid],
        _options: &PrewarmOptions,
    ) -> Result<()> {
        Err(Error::not_supported(
            "prewarm options are not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Prewarm selected physical segments with options and return the structured outcome.
    async fn prewarm_index_segments_with_options_result(
        &self,
        _name: &str,
        _segment_ids: &[Uuid],
        _options: &PrewarmOptions,
    ) -> Result<FtsPrewarmResult> {
        Err(Error::not_supported(
            "prewarm result reports are not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Read the indices of this Dataset version that this build can use.
    ///
    /// An index whose declared type has no reader in this build, whose format
    /// version is newer than this build supports, or whose fields are reserved
    /// and unsupported is omitted: it is still in the manifest and still belongs
    /// to the dataset, but this build cannot use it. Code deciding what the *next*
    /// manifest should say must not use this
    /// list - it would drop what it omits.
    ///
    /// Discovery does not verify historical plain FTS coverage. Use
    /// [`Self::load_indices_by_name`] for the selected index's query coverage.
    ///
    /// The indices are lazy loaded and cached in memory within the `Dataset` instance.
    /// The cache is invalidated when the dataset version (Manifest) is changed.
    async fn load_indices(&self) -> Result<Arc<Vec<IndexMetadata>>>;

    /// Loads all the indices of a given UUID.
    ///
    /// Note that it is possible to have multiple indices with the same UUID,
    /// as they are the deltas of the same index.
    async fn load_index(&self, uuid: &Uuid) -> Result<Option<IndexMetadata>> {
        self.load_indices()
            .await
            .map(|indices| indices.iter().find(|idx| idx.uuid == *uuid).cloned())
    }

    /// Loads a specific index with the given index name.
    ///
    /// Returns `Ok(vec![])` if the index does not exist.
    async fn load_indices_by_name(&self, name: &str) -> Result<Vec<IndexMetadata>> {
        self.load_indices().await.map(|indices| {
            indices
                .iter()
                .filter(|idx| idx.name == name)
                .cloned()
                .collect()
        })
    }

    /// Loads a specific index with the given index name.
    /// This function only works for indices that are unique.
    /// If there are multiple indices sharing the same name, please use [`Self::load_indices_by_name`].
    async fn load_index_by_name(&self, name: &str) -> Result<Option<IndexMetadata>> {
        let indices = self.load_indices_by_name(name).await?;
        if indices.is_empty() {
            Ok(None)
        } else if indices.len() == 1 {
            Ok(Some(indices[0].clone()))
        } else {
            Err(Error::index(format!(
                "Found multiple indices of the same name: {:?}, please use load_indices_by_name",
                indices.iter().map(|idx| &idx.name).collect::<Vec<_>>()
            )))
        }
    }

    /// Describes indexes in a dataset.
    ///
    /// This method should only access the index metadata and should not load the index into memory.
    async fn describe_indices<'a, 'b>(
        &'a self,
        criteria: Option<lance_index::IndexCriteria<'b>>,
    ) -> Result<Vec<Arc<dyn lance_index::IndexDescription>>>;

    /// Loads a specific scalar index using the provided criteria.
    async fn load_scalar_index<'a, 'b>(
        &'a self,
        criteria: lance_index::IndexCriteria<'b>,
    ) -> Result<Option<IndexMetadata>>;

    /// Optimize indices.
    ///
    /// [`OptimizeOptions::num_threads`] limits compute-stage parallelism during
    /// this call, including planning and training. Other operations keep their
    /// configured parallelism. It is not a process-wide thread or CPU limit,
    /// and legacy v1 vector writers retain their existing parallelism.
    ///
    /// ```
    /// # use lance::{Dataset, Result, index::DatasetIndexExt};
    /// # use lance_index::optimize::OptimizeOptions;
    /// # async fn optimize(dataset: &mut Dataset) -> Result<()> {
    /// dataset.optimize_indices(&OptimizeOptions::append().with_num_threads(2)).await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn optimize_indices(&mut self, options: &OptimizeOptions) -> Result<()>;

    /// Find an index with the given name and return its serialized statistics.
    async fn index_statistics(&self, index_name: &str) -> Result<String>;

    /// Collect statistics for physical segments of an index.
    ///
    /// Returns results in UUID request order at the current manifest version.
    /// UUIDs must be nonempty, unique, and belong to `index_name`; system indices
    /// are unsupported. The returned payloads can be aggregated by
    /// [`Self::index_statistics_from_segments`] on another dataset instance that
    /// reads the same version and index segments.
    ///
    /// ```
    /// # use lance::{Dataset, Result, index::DatasetIndexExt};
    /// # async fn collect(dataset: &Dataset) -> Result<()> {
    /// let segments = dataset.load_indices_by_name("vector_idx").await?;
    /// let uuids: Vec<_> = segments.iter().map(|segment| segment.uuid).collect();
    /// let statistics = dataset.index_segment_statistics("vector_idx", &uuids).await?;
    /// let json = dataset
    ///     .index_statistics_from_segments("vector_idx", statistics)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn index_segment_statistics(
        &self,
        _index_name: &str,
        _index_uuids: &[Uuid],
    ) -> Result<Vec<IndexSegmentStatistics>> {
        Err(Error::not_supported(
            "segment statistics are not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Aggregate statistics collected from every physical segment of an index.
    ///
    /// Requires exactly one result per segment from this dataset and read version.
    /// Input order is ignored; output follows manifest order. Coverage comes from dataset metadata.
    /// Statistics are not recomputed. Outdated fragment metadata is rejected instead of migrated.
    ///
    /// ```
    /// # use lance::{Dataset, Result, index::{DatasetIndexExt, IndexSegmentStatistics}};
    /// # async fn aggregate(dataset: &Dataset, stats: Vec<IndexSegmentStatistics>) -> Result<()> {
    /// let json = dataset
    ///     .index_statistics_from_segments("vector_idx", stats)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn index_statistics_from_segments(
        &self,
        _index_name: &str,
        _segment_statistics: Vec<IndexSegmentStatistics>,
    ) -> Result<String> {
        Err(Error::not_supported(
            "segment statistics aggregation is not supported by this dataset implementation"
                .to_owned(),
        ))
    }

    /// Plan a distributed merge of an index's segments.
    ///
    /// Groups the segments of `index_name` into tasks of `segments_per_task`
    /// (at least 2). Workers run tasks with [`Self::execute_index_merge_task`]
    /// and the coordinator publishes the results with
    /// [`Self::commit_index_merge_results`]. Tasks cover disjoint fragments,
    /// so workers never contend.
    ///
    /// The returned [`IndexMergePlan`] pins the read version, the exact source
    /// segment UUIDs, each source's base-aware location and claimed coverage,
    /// and a fingerprint of the index model. Workers revalidate against that
    /// snapshot, and the commit compare-and-swaps the exact source set, which
    /// is what makes a plan built at version V safe to publish at V+n.
    ///
    /// Only vector indexes can be planned. Planning any other index family
    /// fails with a not supported error.
    ///
    /// `max_segments_to_merge` bounds the plan to the newest qualifying
    /// segments, and `None` plans every segment.
    async fn plan_index_segment_merge(
        &self,
        _index_name: &str,
        _segments_per_task: usize,
        _max_segments_to_merge: Option<usize>,
    ) -> Result<IndexMergePlan> {
        Err(Error::not_supported(
            "index segment merge planning is not supported by this dataset implementation"
                .to_owned(),
        ))
    }

    /// Run one task of an [`IndexMergePlan`] and report what it produced.
    ///
    /// Reopens the dataset at the plan's pinned read version, then validates
    /// the task against that snapshot before writing. Safe to retry: each
    /// attempt writes its own output and reports a distinct attempt id.
    async fn execute_index_merge_task(
        &self,
        _plan: &IndexMergePlan,
        _task_id: u32,
    ) -> Result<IndexMergeResult> {
        Err(Error::not_supported(
            "index segment merge execution is not supported by this dataset implementation"
                .to_owned(),
        ))
    }

    /// Publish the merged segments of one fan-out round.
    ///
    /// Compare-and-swaps the exact source segments named by `results` and
    /// treats worker reports as untrusted: output files are checked against
    /// the store, the segment is opened through the production vector index
    /// reader, and its durable model and row identity are fenced to the task.
    async fn commit_index_merge_results(
        &mut self,
        _plan: &IndexMergePlan,
        _results: Vec<IndexMergeResult>,
    ) -> Result<()> {
        Err(Error::not_supported(
            "index segment merge commit is not supported by this dataset implementation".to_owned(),
        ))
    }

    /// Merge one or more existing uncommitted index segments into a single uncommitted segment.
    async fn merge_existing_index_segments(
        &self,
        source_segments: Vec<IndexMetadata>,
    ) -> Result<IndexMetadata>;

    /// Like [`Self::merge_existing_index_segments`], with per-merge options.
    ///
    /// Progress is best effort and varies by index type and execution path.
    /// Promoting a single segment may emit no callbacks. FTS partition rewrites
    /// can report stages without calling [`IndexBuildProgress::copy_observer`].
    /// Native copies report only the start and validation boundaries for byte
    /// progress. A lack of callbacks does not imply a stalled merge.
    ///
    /// ```
    /// # use lance::{Dataset, Result, index::{DatasetIndexExt, MergeIndexSegmentsOptions}};
    /// # use lance_table::format::IndexMetadata;
    /// # async fn merge(dataset: &Dataset, segments: Vec<IndexMetadata>) -> Result<()> {
    /// let options = MergeIndexSegmentsOptions::default();
    /// let merged = dataset.merge_existing_index_segments_with_options(segments, &options).await?;
    /// # Ok(()) }
    /// ```
    async fn merge_existing_index_segments_with_options(
        &self,
        _source_segments: Vec<IndexMetadata>,
        _options: &MergeIndexSegmentsOptions,
    ) -> Result<IndexMetadata> {
        Err(Error::not_supported(
            "index segment merge options are not supported by this dataset implementation"
                .to_owned(),
        ))
    }

    /// Commit one or more existing physical index segments as a logical index.
    ///
    /// `column` names the first field in each segment. Built-in indices require
    /// exactly one keyed field. A registered scalar plugin that returns `false`
    /// from [`ScalarIndexPlugin::supports_optimization`](lance_index::scalar::registry::ScalarIndexPlugin::supports_optimization) may declare multiple
    /// distinct field IDs if its fragment bitmap and covering fields are empty.
    /// The plugin builds and refreshes its own payload; this does not enable
    /// multi-column training through [`Self::create_index_builder`].
    ///
    /// For such plugins, declare every input, grouping, and predicate dependency
    /// in `fields`, in a stable order with `column` first. This order is persisted unchanged
    /// and must match across all segments and replacements of the same name.
    /// Deleting any declared field removes the index; changing its type requires
    /// dropping the index first. Renaming a field preserves its ID and the index.
    /// Scope semantics and payload coverage remain the plugin's responsibility.
    /// Discover these indices by name or with unfiltered [`Self::describe_indices`];
    /// single-column query lookup does not select them.
    ///
    /// ```
    /// # use lance::{Dataset, Result, index::{DatasetIndexExt, IndexSegment}};
    /// # async fn commit(dataset: &mut Dataset, segment: IndexSegment) -> Result<()> {
    /// // An externally built segment can declare [user_id, country] field IDs
    /// // for a profile of user_id grouped by country, with an empty bitmap.
    /// dataset.commit_existing_index_segments("users_by_country", "user_id", vec![segment]).await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn commit_existing_index_segments(
        &mut self,
        index_name: &str,
        column: &str,
        segments: Vec<impl IntoIndexSegment + Send>,
    ) -> Result<()>;

    /// Commit existing index segments with optional transaction properties.
    async fn commit_existing_index_segments_with_transaction_properties(
        &mut self,
        index_name: &str,
        column: &str,
        segments: Vec<impl IntoIndexSegment + Send>,
        transaction_properties: Option<HashMap<String, String>>,
    ) -> Result<()> {
        if transaction_properties.is_some() {
            return Err(Error::not_supported(
                "commit_existing_index_segments_with_transaction_properties is not supported by this dataset implementation"
                    .to_owned(),
            ));
        }
        self.commit_existing_index_segments(index_name, column, segments)
            .await
    }

    async fn read_index_partition(
        &self,
        index_name: &str,
        partition_id: usize,
        with_vector: bool,
    ) -> Result<SendableRecordBatchStream>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[test]
    fn test_index_metadata_conversion_preserves_provenance() {
        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "test".to_string(),
            fields: vec![FieldId::from(3), FieldId::from(7)],
            covering_fields: vec![],
            dataset_version: 42,
            fragment_bitmap: Some(RoaringBitmap::from_iter([1, 2])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "example.IndexDetails".to_string(),
                value: vec![1, 2, 3],
            })),
            index_version: 5,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        let segment = metadata.into_index_segment().unwrap();
        assert_eq!(segment.fields(), [FieldId::from(3), FieldId::from(7)]);
        assert_eq!(segment.dataset_version(), 42);
    }

    #[rstest]
    #[case::not_covered(vec![FieldId::from(7)], vec![], Some(FieldId::from(7)))]
    #[case::covered(
        vec![FieldId::from(7), FieldId::from(11)],
        vec![FieldId::from(11)],
        Some(FieldId::from(7))
    )]
    #[case::composite(vec![FieldId::from(7), FieldId::from(11)], vec![], None)]
    #[case::keys_only(
        vec![FieldId::from(7)],
        vec![FieldId::from(11), FieldId::from(13)],
        Some(FieldId::from(7))
    )]
    #[case::carries_its_key(
        vec![FieldId::from(7)],
        vec![FieldId::from(7), FieldId::from(11)],
        Some(FieldId::from(7))
    )]
    #[case::carries_its_leading_key(
        vec![FieldId::from(7), FieldId::from(11)],
        vec![FieldId::from(7)],
        None
    )]
    #[case::no_fields(vec![], vec![FieldId::from(11)], None)]
    fn test_index_segment_keyed_field(
        #[case] fields: Vec<FieldId>,
        #[case] covering_fields: Vec<FieldId>,
        #[case] expected: Option<FieldId>,
    ) {
        let segment = IndexSegment::new(
            Uuid::new_v4(),
            [0u32],
            fields,
            Arc::new(prost_types::Any {
                type_url: "test".to_string(),
                value: vec![],
            }),
            0,
            1,
            covering_fields,
        );

        assert_eq!(segment.keyed_field(), expected);
        assert_eq!(segment.into_metadata("idx").keyed_field(), expected);
    }

    /// A covering declaration must survive the metadata -> segment -> metadata
    /// round trip. `IndexSegment` is the hop where it was previously dropped.
    #[test]
    fn test_index_segment_preserves_covering_fields() {
        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "covered".to_string(),
            fields: vec![FieldId::from(7), FieldId::from(11)],
            covering_fields: vec![FieldId::from(11)],
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0u32])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "test".to_string(),
                value: vec![],
            })),
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        let segment = metadata.into_index_segment().unwrap();
        assert_eq!(segment.fields(), &[FieldId::from(7), FieldId::from(11)]);
        assert_eq!(segment.covering_fields(), &[FieldId::from(11)]);
    }

    #[test]
    fn object_metadata_round_trips_through_index_metadata() {
        let metadata = HashMap::from([
            ("org.example.cluster.bucket".to_string(), "3".to_string()),
            ("org.example.unknown".to_string(), "opaque".to_string()),
        ]);
        let segment = IndexSegment::new(
            Uuid::new_v4(),
            [1u32, 2],
            [FieldId::from(7)],
            Arc::new(prost_types::Any::default()),
            1,
            5,
            [],
        )
        .with_object_metadata(Some(4), metadata.clone());
        let committed = segment.clone().into_metadata("idx");
        assert_eq!(committed.clustering_id, Some(4));
        assert_eq!(committed.metadata, metadata);
        let action = segment.to_add_index_segment_unchecked("idx").unwrap();
        assert_eq!(action.parts().clustering_id, Some(Ref::Committed(4)));
        assert_eq!(action.parts().metadata.as_ref(), &metadata);
        assert_eq!(
            action,
            AddIndexSegment::from_metadata_unchecked(&committed).unwrap()
        );
        let restored = committed.into_index_segment().unwrap();
        assert_eq!(restored.clustering_id(), Some(4));
        assert_eq!(restored.metadata(), &metadata);
        assert_eq!(restored.fragment_bitmap(), segment.fragment_bitmap());
    }
}

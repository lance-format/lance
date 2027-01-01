// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Scaffolding shared by scalar index segment merges.
//!
//! A merge reads existing segments, drops rows its caller no longer keeps, and
//! writes one new segment with the same declaration. Those steps are the same
//! for every scalar index type; only the algorithm that combines the source
//! payloads differs. [`MergeSources`] binds the shared inputs and output shape so
//! each index module only describes its own merge.

use std::sync::Arc;

use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use lance_core::ROW_ADDR;
#[cfg(feature = "geo")]
use lance_geo::rtree::RTreeIndex;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::CreatedIndex;
use lance_index::scalar::bitmap::BitmapIndex;
use lance_index::scalar::btree::BTreeIndex;
use lance_index::scalar::json::JsonIndex;
use lance_index::scalar::label_list::{
    LABEL_LIST_NULLS_MIN_VERSION, LABEL_LIST_ROW_ID_DOMAIN_VERSION, LabelListIndex,
    LabelListIndexPlugin,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::list_element::ListElementIndex;
use lance_index::scalar::registry::{BasicTrainer, VALUE_COLUMN_NAME};
use lance_index::scalar::{ScalarIndex, TrainingCriteria, TrainingOrdering};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::merge::RowMergePlan;
use crate::index::frag_reuse::{OpenPurpose, SegmentRemappingPlan, StagedRemappingPlans};
use crate::index::segment::{
    segment_has_bitmap_details, segment_has_btree_details, segment_has_fmindex_details,
    segment_has_inverted_details, segment_has_label_list_details, segment_has_minhashlsh_details,
    segment_has_ngram_details, segment_has_rtree_details,
};
use crate::{Dataset, Error, Result};

/// One caller-defined group of source segments being merged into a single
/// segment, with the inputs every scalar merge shares.
pub(in crate::index) struct MergeSources<'a> {
    segments: &'a [&'a IndexMetadata],
    field_id: i32,
    field_path: String,
    dataset_version: u64,
}

impl<'a> MergeSources<'a> {
    /// Collect the shared inputs of a merge, rejecting a group that cannot
    /// produce one coherent segment.
    pub(in crate::index) fn new(
        dataset: &Dataset,
        segments: &'a [&'a IndexMetadata],
    ) -> Result<Self> {
        let Some(first) = segments.first() else {
            return Err(Error::index("No segment metadata was provided".to_string()));
        };
        let field_id = *first.fields.first().ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing field ids",
                first.uuid
            ))
        })?;
        let field_path = dataset.schema().field_path(field_id)?;
        for segment in segments.iter().skip(1) {
            if !segment.declares_same_fields(first) {
                return Err(Error::invalid_input(format!(
                    "Scalar merge_segments: segment {} has fields {:?}, expected {:?}",
                    segment.uuid, segment.fields, first.fields,
                )));
            }
        }
        Ok(Self {
            segments,
            field_id,
            field_path,
            dataset_version: dataset.manifest.version,
        })
    }

    pub(in crate::index) fn segments(&self) -> &[&'a IndexMetadata] {
        self.segments
    }

    pub(in crate::index) fn field_id(&self) -> i32 {
        self.field_id
    }

    pub(in crate::index) fn field_path(&self) -> &str {
        &self.field_path
    }

    /// Refuse a pre-migration segment on a stable-row-id table. Without stable
    /// row ids the two identifiers are the same numbering, so such a segment
    /// remains valid input there.
    pub(in crate::index) fn reject_legacy_segments_on_stable(
        &self,
        dataset: &Dataset,
        index_type: &str,
    ) -> Result<()> {
        if !dataset.manifest.uses_stable_row_ids() {
            return Ok(());
        }
        if let Some(segment) = self
            .segments
            .iter()
            .find(|segment| !segment.results_are_row_addrs())
        {
            return Err(Error::invalid_input(format!(
                "{index_type} merge_segments: segment {} predates row-address-domain support \
                 and cannot be merged on a dataset with stable row IDs; rebuild it first (e.g. \
                 with create_index(..., replace: true))",
                segment.uuid,
            )));
        }
        Ok(())
    }

    /// Union of the sources' stored coverage, requiring each source to record it.
    pub(in crate::index) fn stored_coverage_union(&self) -> Result<RoaringBitmap> {
        let mut coverage = RoaringBitmap::new();
        for segment in self.segments {
            coverage |= segment.fragment_bitmap.as_ref().cloned().ok_or_else(|| {
                Error::invalid_input(format!(
                    "CreateIndex: segment {} is missing fragment coverage",
                    segment.uuid
                ))
            })?;
        }
        Ok(coverage)
    }

    /// The committed metadata of the new segment, named and declared like its
    /// sources.
    pub(in crate::index) fn build_metadata(
        &self,
        uuid: Uuid,
        fragment_bitmap: RoaringBitmap,
        created_index: super::BuiltScalarIndex,
        copied_minor_version: Option<u32>,
    ) -> IndexMetadata {
        let template = self.segments[0];
        let mut segment = IndexMetadata {
            uuid,
            name: template.name.clone(),
            fields: template.fields.clone(),
            covering_fields: template.covering_fields.clone(),
            dataset_version: self.dataset_version,
            fragment_bitmap: Some(fragment_bitmap),
            index_details: Some(Arc::new(created_index.index_details)),
            index_version: created_index.index_version as i32,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            files: Some(created_index.files),
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        segment.minor_version = copied_minor_version
            .unwrap_or_else(|| crate::index::segment::written_minor_version(&segment));
        segment
    }
}

/// The live fragments of each segment's coverage, the zones a merge keeps.
pub(in crate::index) async fn effective_coverage(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> Result<Vec<RoaringBitmap>> {
    let dataset_fragments = dataset.load_fragment_bitmap().await?;
    let dataset_fragments = dataset_fragments.as_ref();
    segments
        .iter()
        .map(|segment| {
            segment
                .effective_fragment_bitmap(dataset_fragments)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "CreateIndex: segment {} is missing fragment coverage",
                        segment.uuid
                    ))
                })
        })
        .collect()
}

pub(in crate::index) fn segment_open_error(
    segment: &IndexMetadata,
    field_path: &str,
    err: Error,
) -> Error {
    Error::index(format!(
        "Cannot open index '{}' (segment {}) on column '{}': {}",
        segment.name, segment.uuid, field_path, err
    ))
}

/// Open one source segment of a merge, without assuming a concrete type.
pub(in crate::index) async fn open_dyn_source(
    dataset: &Dataset,
    field_path: &str,
    segment: &IndexMetadata,
    plan: Option<&SegmentRemappingPlan>,
) -> Result<Arc<dyn ScalarIndex>> {
    let opened = super::open_scalar_index_with_plan(
        dataset,
        field_path,
        segment,
        plan,
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await?;
    if dataset.manifest.uses_stable_row_ids()
        && segment.results_are_row_addrs()
        && !opened.results_are_row_addresses()
    {
        return Err(Error::corrupt_file_named(
            &format!("_indices/{}", segment.uuid),
            format!(
                "merge_existing_index_segments: opened segment {} does not store row addresses on \
                 a dataset with stable row IDs",
                segment.uuid
            ),
        ));
    }
    Ok(opened)
}

/// Open every source segment of a merge, without assuming a concrete type.
pub(in crate::index) async fn open_dyn_sources(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    staged: Option<&StagedRemappingPlans>,
) -> Result<Vec<Arc<dyn ScalarIndex>>> {
    let mut sources = Vec::with_capacity(segments.len());
    for &segment in segments {
        sources.push(
            open_dyn_source(
                dataset,
                field_path,
                segment,
                staged.and_then(|plans| plans.get(&segment.uuid)),
            )
            .await?,
        );
    }
    Ok(sources)
}

/// An opened source, or its JSON target, as the concrete index type.
pub(in crate::index) fn downcast_source<'a, T>(
    source: &'a Arc<dyn ScalarIndex>,
    segment: &IndexMetadata,
    index_type: &str,
) -> Result<&'a T>
where
    T: ScalarIndex + 'static,
{
    source
        .as_any()
        .downcast_ref::<T>()
        .or_else(|| {
            source
                .as_any()
                .downcast_ref::<JsonIndex>()
                .and_then(|json| json.target_index().as_any().downcast_ref::<T>())
        })
        .ok_or_else(|| {
            Error::index(format!(
                "merge_existing_index_segments: expected {} segment {}, got {:?}",
                index_type,
                segment.uuid,
                source.index_type()
            ))
        })
}

/// The opened sources as their concrete type.
pub(in crate::index) fn downcast_sources<'a, T>(
    sources: &'a [Arc<dyn ScalarIndex>],
    segments: &[&IndexMetadata],
    index_type: &str,
) -> Result<Vec<&'a T>>
where
    T: ScalarIndex + 'static,
{
    sources
        .iter()
        .zip(segments)
        .map(|(source, segment)| downcast_source::<T>(source, segment, index_type))
        .collect()
}

/// Open every source segment of a merge, cloning the concrete index.
pub(in crate::index) async fn open_sources<T>(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    staged: Option<&StagedRemappingPlans>,
    index_type: &str,
) -> Result<Vec<Arc<T>>>
where
    T: ScalarIndex + Clone + 'static,
{
    let mut sources = Vec::with_capacity(segments.len());
    for &segment in segments {
        sources.push(
            open_source(
                dataset,
                field_path,
                segment,
                staged.and_then(|plans| plans.get(&segment.uuid)),
                index_type,
            )
            .await?,
        );
    }
    Ok(sources)
}

/// Open one source segment of a merge, cloning the concrete index.
pub(in crate::index) async fn open_source<T>(
    dataset: &Dataset,
    field_path: &str,
    segment: &IndexMetadata,
    plan: Option<&SegmentRemappingPlan>,
    index_type: &str,
) -> Result<Arc<T>>
where
    T: ScalarIndex + Clone + 'static,
{
    let opened = open_dyn_source(dataset, field_path, segment, plan).await?;
    let source = downcast_source::<T>(&opened, segment, index_type)?;
    Ok(Arc::new(source.clone()))
}

/// Both ordered-key mergers require a typed stream even for a pure merge.
async fn open_key_sources<T: ScalarIndex + Clone + 'static>(
    dataset: &Dataset,
    merge: &MergeSources<'_>,
    staged: Option<&StagedRemappingPlans>,
    name: &str,
    plan: &mut RowMergePlan,
    memory_pool: Option<Arc<dyn MemoryPool>>,
) -> Result<(Vec<Arc<T>>, SendableRecordBatchStream)> {
    let column = merge.field_path();
    let sources = open_sources::<T>(dataset, column, merge.segments(), staged, name).await?;
    let data = match plan
        .take_training_stream_with_pool(
            dataset,
            column,
            &sources[0].update_criteria().data_criteria,
            memory_pool,
        )
        .await?
    {
        Some(data) => data,
        None => empty_value_row_addr_stream_for_field(dataset, merge.field_id())?,
    };
    Ok((sources, data))
}

/// A row-empty value-and-address stream for merges that have no new data.
fn empty_value_row_addr_stream_for_field(
    dataset: &Dataset,
    field_id: i32,
) -> Result<SendableRecordBatchStream> {
    let field = dataset.schema().field_by_id(field_id).ok_or_else(|| {
        Error::invalid_input(format!(
            "merge_existing_index_segments: field id {} does not exist",
            field_id
        ))
    })?;
    Ok(empty_value_row_addr_stream(field.data_type()))
}

/// The empty input for a merge whose sources already establish the value type.
pub(in crate::index) fn empty_value_row_addr_stream(
    value_type: DataType,
) -> SendableRecordBatchStream {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(VALUE_COLUMN_NAME, value_type, true),
        ArrowField::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::empty(),
    ))
}

/// Row-level merges consume one filter per source and an optional training selection.
/// The plugin declares merge support. This adapter binds its typed Rust API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::index) enum RowMergeKind {
    BTree,
    Bitmap,
    LabelList,
    ListElement,
    MinHashLsh,
    Json,
    NGram,
    Fm,
    Inverted,
    RTree,
}

impl RowMergeKind {
    pub(in crate::index) fn for_segment(segment: &IndexMetadata) -> Option<Self> {
        if segment_has_btree_details(segment) {
            Some(Self::BTree)
        } else if segment_has_bitmap_details(segment) {
            Some(Self::Bitmap)
        } else if segment_has_label_list_details(segment) {
            Some(Self::LabelList)
        } else if segment
            .index_details
            .as_deref()
            .is_some_and(super::list_element::is_list_element)
        {
            Some(Self::ListElement)
        } else if segment_has_minhashlsh_details(segment) {
            Some(Self::MinHashLsh)
        } else if segment_has_ngram_details(segment) {
            Some(Self::NGram)
        } else if segment_has_fmindex_details(segment) {
            Some(Self::Fm)
        } else if segment_has_inverted_details(segment) {
            Some(Self::Inverted)
        } else if segment
            .index_details
            .as_deref()
            .and_then(super::json::merge_target_type)
            .is_some()
        {
            Some(Self::Json)
        } else if segment_has_rtree_details(segment) {
            Some(Self::RTree)
        } else {
            None
        }
    }
}

impl RowMergePlan {
    pub(in crate::index) async fn execute(
        &mut self,
        dataset: &Dataset,
        merge: &MergeSources<'_>,
        store: &LanceIndexStore,
        staged: Option<&StagedRemappingPlans>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let segments = merge.segments();
        let column = merge.field_path();
        let name = match self.kind {
            RowMergeKind::BTree => "BTree",
            RowMergeKind::Bitmap => "Bitmap",
            RowMergeKind::LabelList => "LabelList",
            RowMergeKind::ListElement => "ListElement",
            RowMergeKind::MinHashLsh => "MinHash LSH",
            RowMergeKind::Json => "JSON",
            RowMergeKind::NGram => "NGram",
            RowMergeKind::Fm => "FMIndex",
            RowMergeKind::Inverted => "Inverted",
            RowMergeKind::RTree => "RTree",
        };
        if self.kind == RowMergeKind::RTree {
            super::shared_segment_domain(dataset, name, segments)?;
        } else if !matches!(
            self.kind,
            RowMergeKind::ListElement
                | RowMergeKind::Fm
                | RowMergeKind::NGram
                | RowMergeKind::Inverted
        ) {
            merge.reject_legacy_segments_on_stable(dataset, name)?;
        }
        // The scalar loader checks the null buffer on a cold open. Here only
        // the source versions and row domains determine merge compatibility.
        if self.kind == RowMergeKind::LabelList
            && !super::label_list::segments_support_merge(dataset, segments)?
        {
            return Err(Error::invalid_input(
                "LabelList segments need a common row domain and list-null metadata for nullable lists; rebuild the index first",
            ));
        }
        let build_pool = super::new_scalar_build_memory_pool();
        let dyn_build_pool: Arc<dyn MemoryPool> = Arc::clone(&build_pool) as Arc<dyn MemoryPool>;
        let created = match self.kind {
            RowMergeKind::BTree => {
                let (sources, data) = open_key_sources::<BTreeIndex>(
                    dataset,
                    merge,
                    staged,
                    name,
                    self,
                    Some(Arc::clone(&dyn_build_pool)),
                )
                .await?;
                BTreeIndex::merge_segments_with_memory_pool(
                    &sources,
                    data,
                    store,
                    &self.source_filters,
                    Arc::clone(&dyn_build_pool),
                )
                .await?
            }
            RowMergeKind::Bitmap => {
                let (sources, data) = open_key_sources::<BitmapIndex>(
                    dataset,
                    merge,
                    staged,
                    name,
                    self,
                    Some(Arc::clone(&dyn_build_pool)),
                )
                .await?;
                BitmapIndex::merge_segments_with_memory_pool(
                    &sources,
                    data,
                    store,
                    &self.source_filters,
                    Arc::clone(&dyn_build_pool),
                )
                .await?
            }
            RowMergeKind::ListElement | RowMergeKind::LabelList => {
                let rebuilt_non_nullable_v0 = if self.kind == RowMergeKind::LabelList {
                    let field = segments[0]
                        .keyed_field()
                        .and_then(|id| dataset.schema().field_by_id(id))
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "LabelList segment {} is missing its indexed field",
                                segments[0].uuid
                            ))
                        })?;
                    if !field.nullable
                        && segments
                            .iter()
                            .any(|segment| segment.index_version < LABEL_LIST_NULLS_MIN_VERSION)
                    {
                        // Legacy v0 segments on non-nullable columns stay at v0 in
                        // `LabelListIndex::merge_segments` because the lower-level API
                        // lacks dataset schema nullability proof. Rebuild the covered
                        // live fragments here so both `optimize_indices` and direct
                        // `merge_existing_index_segments` safely upgrade them to v1
                        // with exact list-null metadata while preserving row-id domain.
                        let fragments =
                            super::fragments_by_id(dataset, self.output_coverage.iter().collect())
                                .await?;
                        let criteria =
                            TrainingCriteria::new(TrainingOrdering::None).with_row_addr();
                        let stream = super::scan_training_data(
                            dataset,
                            column,
                            &criteria,
                            Some(super::TrainingRows::Fragments(fragments)),
                            super::TrainingScanOptions {
                                memory_pool: Some(Arc::clone(&dyn_build_pool)),
                                ..Default::default()
                            },
                        )
                        .await?;
                        let plugin = LabelListIndexPlugin;
                        let arrow_field = ArrowField::from(field);
                        let mut request = plugin.new_training_request("", &arrow_field)?;
                        request.set_memory_pool(Arc::clone(&dyn_build_pool));
                        let mut created = plugin
                            .train_index(stream, store, request, None, Arc::clone(&progress))
                            .await?;
                        if !segments[0].results_are_row_addrs() {
                            created.index_version = LABEL_LIST_ROW_ID_DOMAIN_VERSION;
                        }
                        Some(created)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(created) = rebuilt_non_nullable_v0 {
                    created
                } else {
                    let opened = open_dyn_sources(dataset, column, segments, staged).await?;
                    let data = self
                        .take_training_stream_with_pool(
                            dataset,
                            column,
                            &opened[0].update_criteria().data_criteria,
                            Some(Arc::clone(&dyn_build_pool)),
                        )
                        .await?;
                    if self.kind == RowMergeKind::ListElement {
                        let sources =
                            downcast_sources::<ListElementIndex>(&opened, segments, name)?;
                        ListElementIndex::merge_segments_with_new_data_and_memory_pool(
                            &sources,
                            data,
                            store,
                            &self.source_filters,
                            progress.as_ref(),
                            Arc::clone(&dyn_build_pool),
                        )
                        .await?
                    } else {
                        let sources = downcast_sources::<LabelListIndex>(&opened, segments, name)?;
                        LabelListIndex::merge_segments_with_memory_pool(
                            &sources,
                            data,
                            store,
                            &self.source_filters,
                            progress.as_ref(),
                            Arc::clone(&dyn_build_pool),
                        )
                        .await?
                    }
                }
            }
            RowMergeKind::Json => {
                let mut created = super::json::open_and_merge_segments(
                    dataset,
                    column,
                    segments,
                    self,
                    store,
                    staged,
                    Arc::clone(&dyn_build_pool),
                )
                .await?;
                if !dataset.manifest.uses_stable_row_ids() {
                    lance_index::scalar::json::relabel_as_row_id_domain(&mut created)?;
                }
                created
            }
            RowMergeKind::NGram => {
                // NGram merges its spill files directly, without opening an index.
                let data = self
                    .take_training_stream(
                        dataset,
                        column,
                        &TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
                    )
                    .await?;
                super::ngram::open_and_merge_segments(
                    dataset,
                    segments,
                    data,
                    store,
                    &self.source_filters,
                    staged,
                )
                .await?
            }
            RowMergeKind::Inverted => {
                super::inverted::merge_postings(dataset, merge, self, staged, store, progress)
                    .await?
            }
            RowMergeKind::Fm => {
                super::fmindex::open_and_merge_segments(
                    dataset,
                    column,
                    segments,
                    self,
                    store,
                    staged,
                    progress.as_ref(),
                )
                .await?
            }
            RowMergeKind::MinHashLsh => {
                super::minhash_lsh::merge_segments(dataset, merge, staged, self, store, progress)
                    .await?
            }
            #[cfg(feature = "geo")]
            RowMergeKind::RTree => {
                let sources =
                    open_sources::<RTreeIndex>(dataset, column, segments, staged, name).await?;
                let data = self
                    .take_training_stream(
                        dataset,
                        column,
                        &sources[0].update_criteria().data_criteria,
                    )
                    .await?;
                RTreeIndex::merge_segments(&sources, data, store, &self.source_filters, progress)
                    .await?
            }
            #[cfg(not(feature = "geo"))]
            RowMergeKind::RTree => {
                return Err(Error::not_supported(
                    "RTree segment merge requires the `geo` feature".to_string(),
                ));
            }
        };
        super::record_scalar_build_pool_completion("merge", column, name, build_pool.as_ref());
        Ok(created)
    }
}

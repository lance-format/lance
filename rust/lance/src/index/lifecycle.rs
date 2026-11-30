// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dataset-level index lifecycle and publication.
//!
//! This module owns index creation/drop entry points, segment merge and commit,
//! loading the usable listing, description dispatch, statistics dispatch, and
//! optimize entry. Low-level source freshness lives in `provenance`; opening
//! and cache behavior lives in `loading`.

use super::field_dependencies::{described_field_ids, input_field_ids, input_field_ids_for};

use std::collections::{BTreeSet, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::execution::SendableRecordBatchStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use itertools::Itertools;
use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::utils::tokio::with_compute_concurrency;
use lance_index::pb::JsonIndexDetails;
use lance_index::scalar::bloomfilter::read_bloomfilter_zone_fragments;
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::{
    FtsPrewarmResult, IndexCriteria, IndexDescription, IndexParams, IndexType, PrewarmOptions,
    frag_reuse::FRAG_REUSE_INDEX_NAME, is_system_index, mem_wal::MEM_WAL_INDEX_NAME,
    metrics::NoOpMetricsCollector, optimize::OptimizeOptions,
};
use lance_table::format::{IndexDetailsType, IndexMetadata, list_index_files_with_sizes};
use prost::Message;
use roaring::RoaringBitmap;
use tracing::instrument;
use uuid::Uuid;

use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::transaction::{Operation, ReadVersionState, Transaction};
use crate::index::api::{DatasetIndexExt, IndexSegment, IndexSegmentStatistics, IntoIndexSegment};
use crate::index::append;
use crate::index::create::CreateIndexBuilder;
use crate::index::frag_reuse;
use crate::index::frag_reuse_reader;
use crate::index::frag_reuse_with_stable_row_ids::{
    has_frag_reuse_with_stable_row_ids, is_hidden_by_frag_reuse,
};
use crate::index::loading::{DatasetIndexInternalExt, load_all_indices, load_all_indices_by_name};
use crate::index::optimize;
use crate::index::prewarm::{filter_index_segments_by_ids, prewarm_index_segments_by_metadata};
use crate::index::provenance::{
    prune_stale_segment_coverage, remap_merged_segment_coverage, replay_staged_segments,
};
use crate::index::scalar::{
    self, IndexDetails, SCALAR_INDEX_PLUGIN_REGISTRY, index_details_type_matches,
    index_matches_criteria,
};
use crate::index::segment::{
    index_is_usable, retain_committed_inverted_files, segment_has_bitmap_details,
    segment_has_bloomfilter_details, segment_has_btree_details, segment_has_fmindex_details,
    segment_has_inverted_details, segment_has_label_list_details, segment_has_minhashlsh_details,
    segment_has_ngram_details, segment_has_rtree_details, segment_has_vector_details,
    segment_has_zonemap_details, validate_segment_index_details, validate_segment_metadata,
    validate_segment_params_compatible,
};
use crate::index::statistics::{
    IndexDescriptionImpl, collect_index_segment_statistics, index_statistics_frag_reuse,
    index_statistics_mem_wal, index_statistics_scalar, serialize_regular_index_statistics,
};
use crate::index::vector;
use crate::index::vector::details::needs_vector_details_inference;
use crate::session::index_caches::{
    DerivedIndexListingKey, QueryIndexListing, QueryIndexListingKey,
};
use crate::{Dataset, Error, Result};

pub(super) async fn build_index_metadata_from_segments(
    dataset: &Dataset,
    index_name: &str,
    field_id: i32,
    mut segments: Vec<IndexSegment>,
) -> Result<Vec<IndexMetadata>> {
    if segments.is_empty() {
        return Err(Error::invalid_input(
            "CreateIndex: at least one index segment is required".to_string(),
        ));
    }

    let mut seen_segment_ids = HashSet::with_capacity(segments.len());
    let mut covered_fragments = RoaringBitmap::new();
    // Per-segment validation does not establish one ordered declaration for
    // the logical index: both carried columns and plugin dependencies can
    // differ. Keep the same invariant as `IndexDescriptionImpl::try_new` and
    // `merge_existing_index_segments`.
    let expected = &segments[0];
    for segment in &segments {
        if segment.dataset_version() > dataset.manifest.version {
            return Err(Error::invalid_input(format!(
                "CreateIndex: segment {} was built at future dataset version {} (current version {})",
                segment.uuid(),
                segment.dataset_version(),
                dataset.manifest.version
            )));
        }
        // Multi-field statistics are built and maintained by the plugin. Empty
        // coverage keeps them out of the single-column query and remap paths.
        let is_multi_field_plugin = segment.fields().len() > 1
            && segment.covering_fields().is_empty()
            && segment.fragment_bitmap().is_empty()
            && scalar::SCALAR_INDEX_PLUGIN_REGISTRY
                .get_plugin_by_details(segment.index_details())
                .is_ok_and(|plugin| !plugin.supports_optimization());
        let input_fields = input_field_ids_for(
            segment.fields(),
            segment.covering_fields(),
            Some(segment.index_details()),
        )?;
        if input_fields.as_ref() != [field_id]
            && !(is_multi_field_plugin && segment.fields().first() == Some(&field_id))
        {
            return Err(Error::invalid_input(format!(
                "CreateIndex: segment {} was built for fields {:?} (carried {:?}), \
                 expected keyed field [{}]",
                segment.uuid(),
                segment.fields(),
                segment.covering_fields(),
                field_id
            )));
        }
        if is_multi_field_plugin
            || input_fields.len()
                != IndexMetadata::keyed_fields_of(segment.fields(), segment.covering_fields()).len()
        {
            let mut seen_fields = HashSet::with_capacity(segment.fields().len());
            for id in segment.fields() {
                if dataset.schema().field_by_id(*id).is_none() {
                    return Err(Error::invalid_input(format!(
                        "CreateIndex: segment {} references field id {} absent from dataset version {}",
                        segment.uuid(),
                        id,
                        dataset.manifest.version
                    )));
                }
                if !seen_fields.insert(*id) {
                    return Err(Error::invalid_input(format!(
                        "CreateIndex: segment {} repeats field id {} in {:?}",
                        segment.uuid(),
                        id,
                        segment.fields()
                    )));
                }
            }
        }
        // Hold the covering declaration to the same rule a committed
        // `IndexMetadata` is held to, rather than re-deriving it.
        IndexMetadata {
            uuid: segment.uuid(),
            fields: segment.fields().to_vec(),
            covering_fields: segment.covering_fields().to_vec(),
            name: index_name.to_string(),
            dataset_version: segment.dataset_version(),
            fragment_bitmap: None,
            index_details: None,
            index_version: segment.index_version(),
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
        }
        .validate_covering_fields()?;
        if !segment.declares_same_fields(expected) {
            return Err(Error::invalid_input(format!(
                "CreateIndex: segment {} declares fields {:?} (carried {:?}) but index \
                 '{}' declares fields {:?} (carried {:?}); every segment of one index \
                 must declare the same columns",
                segment.uuid(),
                segment.fields(),
                segment.covering_fields(),
                index_name,
                expected.fields(),
                expected.covering_fields(),
            )));
        }
        if !seen_segment_ids.insert(segment.uuid()) {
            return Err(Error::invalid_input(format!(
                "CreateIndex: duplicate segment uuid {} for index '{}'",
                segment.uuid(),
                index_name
            )));
        }
        if !covered_fragments.is_disjoint(segment.fragment_bitmap()) {
            return Err(Error::invalid_input(format!(
                "CreateIndex: overlapping fragment coverage in segment set for index '{}'",
                index_name
            )));
        }
        covered_fragments |= segment.fragment_bitmap().clone();
    }

    prune_stale_segment_coverage(dataset, &mut segments, false, &RoaringBitmap::new(), false)
        .await?;

    let new_indices = futures::stream::iter(segments.into_iter().map(|segment| async move {
        let clustering_id = segment.clustering_id();
        let metadata = segment.metadata().clone();
        let (
            uuid,
            fragment_bitmap,
            fields,
            covering_fields,
            index_details,
            index_version,
            dataset_version,
        ) = segment.into_parts();
        let is_inverted_index = is_inverted_details_type(&index_details.type_url);
        if is_inverted_index {
            let metadata = IndexMetadata {
                uuid,
                name: index_name.to_string(),
                fields: fields.clone(),
                covering_fields: covering_fields.clone(),
                dataset_version,
                fragment_bitmap: Some(fragment_bitmap.clone()),
                index_details: Some(index_details.clone()),
                index_version,
                created_at: Some(chrono::Utc::now()),
                base_id: None,
                files: None,
                clustering_id,
                metadata: metadata.clone(),
            };
            crate::index::scalar::inverted::finalize_segment_files_if_needed(dataset, &metadata)
                .await?;
        }
        let index_dir = dataset.indices_dir().join(uuid.to_string());
        let mut files =
            list_index_files_with_sizes(&dataset.table_state.object_store, &index_dir).await?;
        if is_inverted_index {
            retain_committed_inverted_files(&mut files);
            if !covering_fields.is_empty() {
                files.sort_unstable_by(|a, b| a.path.cmp(&b.path));
            }
        }
        Ok::<_, Error>(IndexMetadata {
            uuid,
            name: index_name.to_string(),
            fields,
            covering_fields,
            dataset_version,
            fragment_bitmap: Some(fragment_bitmap),
            index_details: Some(index_details),
            index_version,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            files: Some(files),
            clustering_id,
            metadata,
        })
    }))
    .buffered(dataset.table_state.object_store.io_parallelism())
    .try_collect::<Vec<_>>()
    .await?;

    Ok(new_indices)
}

impl Dataset {
    pub(super) async fn merge_existing_index_segments_with_fts_progress(
        &self,
        source_segments: Vec<IndexMetadata>,
        progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
    ) -> Result<IndexMetadata> {
        validate_segment_metadata("uncommitted", &source_segments)?;
        if let Some(segment) = source_segments
            .iter()
            .find(|segment| segment.dataset_version > self.manifest.version)
        {
            return Err(Error::invalid_input(format!(
                "merge_existing_index_segments: segment {} was built at future dataset version {} (current version {})",
                segment.uuid, segment.dataset_version, self.manifest.version
            )));
        }
        // On a tagged table the staged segments are validated against this
        // snapshot before anything reads their addresses or projects their
        // coverage: a rewrite since their build may have moved their rows
        // (fine, they translate) or rewritten an indexed column in place (the
        // affected coverage is withdrawn). See `replay_staged_segments`.
        let source_segments = replay_staged_segments(self, source_segments).await?;
        let mut source_segments = source_segments;
        let source_dataset_version = source_segments
            .iter()
            .map(|segment| segment.dataset_version)
            .min()
            .unwrap_or(self.manifest.version);
        let field_id = *source_segments[0].fields.first().ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing field ids",
                source_segments[0].uuid
            ))
        })?;
        let expected_covering_fields = source_segments[0].covering_fields.clone();
        for segment in &source_segments {
            // Use the same query-input declaration as staged publication.
            if input_field_ids(segment)?.as_ref() != [field_id] {
                return Err(Error::invalid_input(format!(
                    "merge_existing_index_segments: segment {} was built for fields {:?} \
                     (carried {:?}), expected keyed field [{}]",
                    segment.uuid, segment.fields, segment.covering_fields, field_id
                )));
            }
            segment.validate_covering_fields()?;
            // Merging requires one coherent output declaration, so every
            // input must carry the same columns (not merely the same count).
            if segment.covering_fields != expected_covering_fields {
                return Err(Error::invalid_input(
                    "merge_existing_index_segments requires segments with identical fields"
                        .to_string(),
                ));
            }
        }
        let all_vector = source_segments.iter().all(segment_has_vector_details);
        let all_inverted = source_segments.iter().all(segment_has_inverted_details);
        let all_bitmap = source_segments.iter().all(segment_has_bitmap_details);
        let all_bloomfilter = source_segments.iter().all(segment_has_bloomfilter_details);
        let all_btree = source_segments.iter().all(segment_has_btree_details);
        let all_fmindex = source_segments.iter().all(segment_has_fmindex_details);
        let all_zonemap = source_segments.iter().all(segment_has_zonemap_details);
        let all_label_list = source_segments.iter().all(segment_has_label_list_details);
        let all_list_element = source_segments.iter().all(|segment| {
            segment
                .index_details
                .as_deref()
                .is_some_and(scalar::list_element::is_list_element)
        });
        let all_rtree = source_segments.iter().all(segment_has_rtree_details);
        let all_ngram = source_segments.iter().all(segment_has_ngram_details);
        let all_minhashlsh = source_segments.iter().all(segment_has_minhashlsh_details);
        if !all_vector
            && !all_inverted
            && !all_bitmap
            && !all_bloomfilter
            && !all_btree
            && !all_fmindex
            && !all_zonemap
            && !all_label_list
            && !all_list_element
            && !all_rtree
            && !all_ngram
            && !all_minhashlsh
        {
            return Err(Error::invalid_input(
                "merge_existing_index_segments requires all segments to have the same supported index type"
                    .to_string(),
            ));
        }

        validate_segment_params_compatible(&[], &source_segments)?;

        // Before the coverage work below, which would be wasted without `geo`.
        #[cfg(not(feature = "geo"))]
        if all_rtree {
            return Err(Error::not_supported(
                "RTree segment merge requires the `geo` feature".to_string(),
            ));
        }

        // Coverage may only move with the row addresses. A scalar merge loads its
        // sources through the reuse index as a row-address remapper, so those
        // addresses land in the current fragment space and the coverage has to
        // follow them.
        //
        // Vector is exempt because its merge cannot remap: it hands the segments
        // to the distributed file merger with an object store and a directory,
        // reaching no dataset and so no reuse index.
        //
        // Staged segments are unknown to the snapshot plan: on a tagged table
        // they are planned here as one group and every open below uses that
        // plan (see `frag_reuse::plan_staged_segments`).
        let staged = if all_vector {
            None
        } else {
            frag_reuse::plan_staged_segments(self, &source_segments).await?
        };
        // Before the staleness pass, which drops the retired fragments this remaps.
        let staged_coverage: Vec<Option<RoaringBitmap>> = source_segments
            .iter()
            .map(|segment| segment.fragment_bitmap.clone())
            .collect();
        let remapped_fragments = if !all_vector {
            let index_name = source_segments[0].name.clone();
            remap_merged_segment_coverage(self, &index_name, &mut source_segments, staged.as_ref())
                .await?
        } else {
            None
        };
        let has_remapped_source_coverage = remapped_fragments.is_some();
        // A tagged history reports its remap even when every plan is the
        // identity, so whether row addresses moved is read off the coverage.
        let source_coverage_moved = source_segments
            .iter()
            .zip(&staged_coverage)
            .any(|(segment, staged)| &segment.fragment_bitmap != staged);

        let covered_fts = all_inverted && !expected_covering_fields.is_empty();
        if all_rtree || covered_fts {
            let mut source_coverage = source_segments
                .iter()
                .cloned()
                .map(IntoIndexSegment::into_index_segment)
                .collect::<Result<Vec<_>>>()?;
            // Only fragments the remap added are exempt.
            let exempt = remapped_fragments.unwrap_or_default();
            prune_stale_segment_coverage(self, &mut source_coverage, true, &exempt, true).await?;
            for (source, coverage) in source_segments.iter_mut().zip(source_coverage) {
                source.fragment_bitmap = Some(coverage.fragment_bitmap().clone());
            }
        }

        let merged_dataset_version = if all_rtree || covered_fts || has_remapped_source_coverage {
            self.manifest.version
        } else {
            source_dataset_version
        };

        // Promoting a lone input may keep its UUID, including an already committed
        // immutable sidecar. Only a fresh UUID is a writable destination.
        let source_uuid = (source_segments.len() == 1).then(|| source_segments[0].uuid);
        let covered_rebuild = covered_fts
            && source_segments
                .iter()
                .any(|s| super::fts_covering::needs_rescan(self, s));
        // For withdrawn source populations, copying or merging stored postings can
        // admit the withdrawn rows. Reconstruct only the selected live fragments.
        if covered_rebuild {
            let reference = &source_segments[0];
            let fragments = source_segments
                .iter()
                .filter_map(|s| s.fragment_bitmap.as_ref())
                .fold(RoaringBitmap::new(), |acc, b| acc | b)
                & self.fragment_bitmap().as_ref();
            let ids = fragments.iter().collect::<Vec<_>>();
            let (uuid, mut created) =
                super::fts_covering::rebuild_postings(self, reference, &fragments, progress)
                    .await?;
            created.files.extend(
                super::fts_covering::write_fields(
                    self,
                    uuid,
                    &expected_covering_fields,
                    Some(&ids),
                )
                .await?,
            );
            let mut result = IndexMetadata {
                uuid,
                base_id: None,
                dataset_version: self.manifest.version,
                fragment_bitmap: Some(fragments),
                files: Some(lance_index::scalar::index_files_to_table(created.files)),
                index_details: Some(Arc::new(created.index_details)),
                index_version: created.index_version as i32,
                ..reference.clone()
            };
            super::fts_covering::record_population(&mut result, self);
            return Ok(result);
        }

        let staged = staged.as_ref();
        let mut merged_segment = if all_vector {
            crate::index::vector::ivf::merge_segments(self, source_segments).await?
        } else if all_inverted {
            crate::index::scalar::inverted::merge_segments(
                self,
                source_segments,
                staged,
                source_coverage_moved,
                progress,
            )
            .await?
        } else if all_fmindex {
            crate::index::scalar::fmindex::merge_segments(
                self,
                source_segments,
                has_remapped_source_coverage,
                staged,
            )
            .await?
        } else if all_bitmap {
            crate::index::scalar::bitmap::merge_segments(self, source_segments, staged).await?
        } else if all_bloomfilter {
            crate::index::scalar::bloomfilter::merge_segments(self, source_segments, staged).await?
        } else if all_label_list {
            crate::index::scalar::label_list::merge_segments(self, source_segments, staged).await?
        } else if all_zonemap {
            crate::index::scalar::zonemap::merge_segments(self, source_segments, staged).await?
        } else if all_list_element {
            scalar::list_element::merge_segments(self, &source_segments, staged).await?
        } else if all_ngram {
            crate::index::scalar::ngram::merge_segments(self, source_segments, staged).await?
        } else if all_minhashlsh {
            crate::index::scalar::minhash_lsh::merge_segments(self, source_segments, staged).await?
        } else if all_rtree {
            #[cfg(feature = "geo")]
            {
                crate::index::scalar::rtree::merge_segments(self, source_segments, staged).await?
            }
            // Refused above, before the coverage work.
            #[cfg(not(feature = "geo"))]
            unreachable!("an RTree merge without `geo` returns before this point")
        } else {
            crate::index::scalar::btree::merge_segments(self, source_segments, staged).await?
        };
        if !all_ngram && !all_fmindex {
            merged_segment.dataset_version = merged_dataset_version;
        }
        if covered_fts && Some(merged_segment.uuid) != source_uuid {
            let fragments = merged_segment
                .fragment_bitmap
                .as_ref()
                .ok_or_else(|| Error::internal("merged FTS missing coverage"))?;
            // A tagged merge's bitmap can retain retired provenance.
            let ids = (fragments & self.fragment_bitmap().as_ref())
                .iter()
                .collect::<Vec<_>>();
            let files = super::fts_covering::write_fields(
                self,
                merged_segment.uuid,
                &expected_covering_fields,
                Some(&ids),
            )
            .await?;
            merged_segment
                .files
                .get_or_insert_with(Vec::new)
                .extend(lance_index::scalar::index_files_to_table(files));
            super::fts_covering::record_population(&mut merged_segment, self);
        }
        Ok(merged_segment)
    }

    /// Whether an otherwise empty commit would record a new MemWAL catch-up
    /// position.
    ///
    /// Dry-runs the derivation rather than restating its conditions: a second
    /// copy of "is this index behind" would be one more place to keep in step
    /// with the real rule. A no-work optimize publishes no new segment, so the
    /// index list it would commit is the one already loaded, and the version it
    /// would read is the current one -- which makes the speculative answer the
    /// same one the commit reaches.
    pub(super) fn mem_wal_catch_up_would_advance(&self, indices: &[IndexMetadata]) -> Result<bool> {
        if !indices.iter().any(|index| index.name == MEM_WAL_INDEX_NAME) {
            return Ok(false);
        }
        let catchup_of = |indices: &[IndexMetadata]| -> Result<Option<Vec<_>>> {
            indices
                .iter()
                .find(|index| index.name == MEM_WAL_INDEX_NAME)
                .cloned()
                .map(|index| {
                    crate::index::mem_wal::load_mem_wal_index_details(index)
                        .map(|details| details.index_catchup)
                })
                .transpose()
        };

        let mut speculative = indices.to_vec();
        Transaction::apply_mem_wal_index_coverage(
            &mut speculative,
            &Transaction::logical_index_segments(indices),
            Some(ReadVersionState {
                manifest: &self.manifest,
                indices,
            }),
            self.manifest.version + 1,
        )?;
        Ok(catchup_of(&speculative)? != catchup_of(indices)?)
    }

    /// The tagged reader's derived index listing for this snapshot, with the
    /// flag telling whether a segment is absent from it only because its
    /// format marker could not be read.
    ///
    /// [`DatasetIndexExt::load_indices`] drops the flag once it has decided
    /// whether to cache; a caller that caches a SECOND derivation of its own
    /// (the FRI query plan) needs the same flag for the same reason, so the
    /// decision is made from one source here instead of re-derived from the
    /// plan's contents.
    pub(crate) async fn derived_index_listing(&self) -> Result<DerivedIndexListing> {
        let indices = load_all_indices(self).await?;
        self.derive_index_listing(indices).await
    }

    /// [`Self::derived_index_listing`] for a raw listing the caller already
    /// loaded, so a caller that must inspect the raw listing first does not
    /// load it twice.
    async fn derive_index_listing(
        &self,
        indices: Arc<Vec<IndexMetadata>>,
    ) -> Result<DerivedIndexListing> {
        // Readers apply the fragment reuse index to every index they open.
        let indices = if has_frag_reuse_with_stable_row_ids(&self.manifest, &indices)
            && indices.iter().any(is_hidden_by_frag_reuse)
        {
            Arc::new(
                indices
                    .iter()
                    .filter(|idx| !is_hidden_by_frag_reuse(idx))
                    .cloned()
                    .collect(),
            )
        } else {
            indices
        };
        let tagged = indices
            .iter()
            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .map(|fri| fri.index_version);
        match tagged {
            // Legacy FRI index version 0 already had its fragment coverage
            // remapped in load_all_indices().
            None | Some(0) => Ok(DerivedIndexListing {
                indices: filter_unusable(indices),
                unverifiable: BTreeSet::new(),
                empty_segments: HashSet::new(),
            }),
            Some(1) => {
                let fri = indices
                    .iter()
                    .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                    .expect("the v1 FRI entry was just located");
                frag_reuse_reader::load_indices(self, fri, &indices).await
            }
            Some(version) => Err(Error::not_supported(format!(
                "FRI index_version {version} is unsupported. Please upgrade to a newer version",
            ))),
        }
    }

    /// A stable-ID wrapper that may have inherited stale coverage from an
    /// old writer and whose metadata permits building or recovering a parser.
    pub(super) fn legacy_json_requires_query_verification(&self, index: &IndexMetadata) -> bool {
        self.legacy_json_verification_uses_projected_bloom(index)
            .is_some()
    }

    fn legacy_json_verification_uses_projected_bloom(&self, index: &IndexMetadata) -> Option<bool> {
        if !self.manifest.uses_stable_row_ids()
            || !index.legacy_json_coverage_requires_verification()
        {
            return None;
        }
        let wrapper =
            JsonIndexDetails::decode(index.index_details.as_ref()?.value.as_slice()).ok()?;
        let (target, plugin) = wrapper
            .resolve_target(&SCALAR_INDEX_PLUGIN_REGISTRY)
            .ok()??;
        wrapper
            .target_allows_query(&index.name, target, plugin)
            .then_some(
                IndexDetailsType::from_url(&target.type_url) == Some(IndexDetailsType::BloomFilter),
            )
    }

    /// Resolve coverage for a named consumer without opening unrelated scalar indices.
    pub(crate) async fn load_indices_with_verified_legacy_json_coverage(
        &self,
        name: &str,
    ) -> Result<Vec<IndexMetadata>> {
        let mut indices = self.load_indices_by_name(name).await?;
        for index in &mut indices {
            if let Some(is_bloom_filter) = self.legacy_json_verification_uses_projected_bloom(index)
            {
                index.fragment_bitmap = Some(
                    self.verify_legacy_json_coverage(index, is_bloom_filter)
                        .await
                        .unwrap_or_default(),
                );
            }
        }
        Ok(indices)
    }

    pub(super) async fn verified_legacy_json_query_fragments(
        &self,
        index: &IndexMetadata,
    ) -> Option<RoaringBitmap> {
        let is_bloom_filter = self.legacy_json_verification_uses_projected_bloom(index)?;
        self.verify_legacy_json_coverage(index, is_bloom_filter)
            .await
    }

    /// Resolve the registered coverage of a legacy JSON segment on a stable-ID
    /// snapshot without fragment reuse. The target's physical fragment IDs
    /// are authoritative for the subset the segment can still serve.
    async fn verify_legacy_json_coverage(
        &self,
        index: &IndexMetadata,
        is_bloom_filter: bool,
    ) -> Option<RoaringBitmap> {
        let mut coverage = index.effective_fragment_bitmap(self.fragment_bitmap())?;
        if coverage.is_empty() {
            return Some(coverage);
        }
        let open = async {
            if is_bloom_filter {
                let store = LanceIndexStore::from_dataset_for_existing(self, index).await?;
                return read_bloomfilter_zone_fragments(&store).await.map(Some);
            }
            let field_id = index.keyed_field().ok_or_else(|| {
                Error::index(format!("JSON segment {} must index one field", index.uuid))
            })?;
            let column = self.schema().field_path(field_id)?;
            let target = scalar::open_scalar_index_with_remapping(
                self,
                &column,
                index,
                None,
                &NoOpMetricsCollector,
            )
            .await?;
            if target.results_are_row_addresses() {
                target.calculate_included_frags().await.map(Some)
            } else {
                Ok(None)
            }
        };
        match open.await {
            Ok(Some(included)) => {
                coverage &= included;
                Some(coverage)
            }
            Ok(None) => None,
            Err(error) => {
                log::warn!(
                    "Could not verify coverage of JSON index '{}' ({}): {error}",
                    index.name,
                    index.uuid,
                );
                None
            }
        }
    }
}

/// The index listing a snapshot's readers see, with what the caller needs to
/// decide whether to cache it.
pub struct DerivedIndexListing {
    pub indices: Arc<Vec<IndexMetadata>>,
    /// Usable segments omitted from the query listing after deriving empty coverage.
    pub empty_segments: HashSet<Uuid>,
    /// Logical indices with at least one segment whose format marker could not
    /// be read; empty when every segment was verified. Those indices' listings
    /// hold for this call alone.
    pub unverifiable: BTreeSet<String>,
}

/// Drop the segments no reader can open, keeping the input allocation when
/// every segment is usable.
fn filter_unusable(indices: Arc<Vec<IndexMetadata>>) -> Arc<Vec<IndexMetadata>> {
    if indices.iter().all(index_is_usable) {
        return indices;
    }
    Arc::new(
        indices
            .iter()
            .filter(|idx| index_is_usable(idx))
            .cloned()
            .collect(),
    )
}

#[async_trait]
impl DatasetIndexExt for Dataset {
    type IndexBuilder<'a> = CreateIndexBuilder<'a>;
    /// Create a builder for creating an index on columns.
    ///
    /// This returns a builder that can be configured with additional options
    /// before awaiting to execute.
    ///
    /// # Examples
    ///
    /// Create a scalar BTREE index:
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::index::DatasetIndexExt;
    /// # use lance_index::{IndexType, scalar::ScalarIndexParams};
    /// # async fn example(dataset: &mut Dataset) -> Result<()> {
    /// let params = ScalarIndexParams::default();
    /// dataset
    ///     .create_index_builder(&["id"], IndexType::BTree, &params)
    ///     .name("id_index".to_string())
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Create an empty index that will be populated later:
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::index::DatasetIndexExt;
    /// # use lance_index::{IndexType, scalar::ScalarIndexParams};
    /// # async fn example(dataset: &mut Dataset) -> Result<()> {
    /// let params = ScalarIndexParams::default();
    /// dataset
    ///     .create_index_builder(&["category"], IndexType::Bitmap, &params)
    ///     .train(false)  // Create empty index
    ///     .replace(true)  // Replace if exists
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    fn create_index_builder<'a>(
        &'a mut self,
        columns: &[&str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> CreateIndexBuilder<'a> {
        CreateIndexBuilder::new(self, columns, index_type, params)
    }

    #[instrument(skip_all)]
    async fn create_index(
        &mut self,
        columns: &[&str],
        index_type: IndexType,
        name: Option<String>,
        params: &dyn IndexParams,
        replace: bool,
    ) -> Result<IndexMetadata> {
        // Use the builder pattern with default train=true for backward compatibility
        let mut builder = self.create_index_builder(columns, index_type, params);

        if let Some(name) = name {
            builder = builder.name(name);
        }

        builder.replace(replace).await
    }

    async fn drop_index(&mut self, name: &str) -> Result<()> {
        // Removal never opens the index, so an index this build cannot read is
        // still droppable - and has to be, since it is otherwise unremovable.
        let indices = load_all_indices_by_name(self, name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", name)));
        }

        let transaction = Transaction::new(
            self.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: indices.clone(),
            },
            None,
        );

        self.apply_commit(transaction, &Default::default(), &Default::default())
            .await?;

        Ok(())
    }

    async fn prewarm_index(&self, name: &str) -> Result<()> {
        let indices = self.load_indices_by_name(name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", name)));
        }

        let available_segment_count = indices.len();
        prewarm_index_segments_by_metadata(self, name, indices, None, available_segment_count, None)
            .await
            .map(|_| ())
    }

    async fn prewarm_index_with_options(&self, name: &str, options: &PrewarmOptions) -> Result<()> {
        self.prewarm_index_with_options_result(name, options)
            .await
            .map(|_| ())
    }

    async fn prewarm_index_with_options_result(
        &self,
        name: &str,
        options: &PrewarmOptions,
    ) -> Result<FtsPrewarmResult> {
        let indices = self.load_indices_by_name(name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", name)));
        }

        let available_segment_count = indices.len();
        prewarm_index_segments_by_metadata(
            self,
            name,
            indices,
            Some(options),
            available_segment_count,
            None,
        )
        .await
    }

    async fn prewarm_index_segments(&self, name: &str, segment_ids: &[Uuid]) -> Result<()> {
        let indices = self.load_indices_by_name(name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", name)));
        }
        let available_segment_count = indices.len();
        let indices = filter_index_segments_by_ids(name, indices, segment_ids)?;

        prewarm_index_segments_by_metadata(
            self,
            name,
            indices,
            None,
            available_segment_count,
            Some(segment_ids.len()),
        )
        .await
        .map(|_| ())
    }

    async fn prewarm_index_segments_with_options(
        &self,
        name: &str,
        segment_ids: &[Uuid],
        options: &PrewarmOptions,
    ) -> Result<()> {
        self.prewarm_index_segments_with_options_result(name, segment_ids, options)
            .await
            .map(|_| ())
    }

    async fn prewarm_index_segments_with_options_result(
        &self,
        name: &str,
        segment_ids: &[Uuid],
        options: &PrewarmOptions,
    ) -> Result<FtsPrewarmResult> {
        let indices = self.load_indices_by_name(name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", name)));
        }
        let available_segment_count = indices.len();
        let indices = filter_index_segments_by_ids(name, indices, segment_ids)?;

        prewarm_index_segments_by_metadata(
            self,
            name,
            indices,
            Some(options),
            available_segment_count,
            Some(segment_ids.len()),
        )
        .await
    }

    async fn describe_indices<'a, 'b>(
        &'a self,
        criteria: Option<IndexCriteria<'b>>,
    ) -> Result<Vec<Arc<dyn IndexDescription>>> {
        let indices = self.load_indices().await?;
        let mut indices = if let Some(criteria) = criteria {
            indices.iter().filter(|idx| {
                if idx.index_details.is_none() {
                    log::warn!("The method describe_indices does not support indexes without index details.  Please retrain the index {}", idx.name);
                    return false;
                }
                // Only query inputs. `index_matches_criteria` compares this
                // slice against the single column named by `for_column`, so
                // passing the carried columns too would push its length past one
                // and silently drop every covered index from a filtered
                // describe.
                let fields = described_field_ids(idx)
                    .iter()
                    .filter_map(|id| self.schema().field_by_id(*id))
                    .collect::<Vec<_>>();
                match index_matches_criteria(idx, &criteria, &fields, false, self.schema()) {
                    Ok(matched) => matched,
                    Err(err) => {
                        log::warn!("Could not describe index {}: {}", idx.name, err);
                        false
                    }
                }
            }).collect::<Vec<_>>()
        } else {
            indices.iter().collect::<Vec<_>>()
        };
        indices.sort_by_key(|idx| &idx.name);

        let grouped: Vec<Vec<IndexMetadata>> = indices
            .into_iter()
            .chunk_by(|idx| idx.name.clone())
            .into_iter()
            .map(|(_, segments)| segments.cloned().collect::<Vec<_>>())
            .collect();

        let mut results = Vec::with_capacity(grouped.len());
        for segments in grouped {
            let desc = IndexDescriptionImpl::try_new(segments, self).await?;
            results.push(Arc::new(desc) as Arc<dyn IndexDescription>);
        }
        Ok(results)
    }

    /// From the derived listing only: a segment the tagged reader excludes
    /// (it derives no coverage for it) is absent here, so a query opening it
    /// by uuid fails instead of answering with nothing. Maintenance reaches
    /// such a segment through `Dataset::load_index_with_purpose`.
    async fn load_index(&self, uuid: &Uuid) -> Result<Option<IndexMetadata>> {
        self.load_index_with_purpose(uuid, frag_reuse::OpenPurpose::Query)
            .await
    }

    async fn load_indices(&self) -> Result<Arc<Vec<IndexMetadata>>> {
        let derive = || async {
            let indices = load_all_indices(self).await?;
            // Best-effort inference and unreadable format markers must be
            // retried on later calls instead of freezing an incomplete listing.
            let retry_inference = indices
                .iter()
                .any(|idx| needs_vector_details_inference(idx, self.schema()));
            let listing = self.derive_index_listing(indices).await?;
            Ok(QueryIndexListing {
                indices: listing.indices,
                retry_derivation: retry_inference || !listing.unverifiable.is_empty(),
            })
        };
        // The key's e-tag is its generation token. Without one, a dataset
        // dropped and recreated at this URI restarts its version history, so a
        // version-only key could serve the previous incarnation's listing from
        // this cache, which is shared by every dataset opened at the URI.
        // `None` is not proof that two observations share an incarnation (see
        // `ManifestLocation::e_tag`), so derive privately and never publish.
        let Some(e_tag) = self.table_state.manifest_location.e_tag.as_deref() else {
            return Ok(derive().await?.indices);
        };
        let derived_key = QueryIndexListingKey(DerivedIndexListingKey {
            version: self.manifest.version,
            store_identity: &self.table_state.object_store.store_prefix,
            e_tag: Some(e_tag),
        });
        let (listing, was_cached) = self
            .index_cache
            .get_or_insert_with_key_hit(derived_key, derive)
            .await?;
        if was_cached && listing.retry_derivation {
            let refreshed = Arc::new(derive().await?);
            self.index_cache
                .insert_with_key(&derived_key, refreshed.clone())
                .await;
            return Ok(refreshed.indices.clone());
        }
        Ok(listing.indices.clone())
    }

    async fn merge_existing_index_segments(
        &self,
        source_segments: Vec<IndexMetadata>,
    ) -> Result<IndexMetadata> {
        self.merge_existing_index_segments_with_fts_progress(
            source_segments,
            lance_index::progress::noop_progress(),
        )
        .await
    }

    async fn commit_existing_index_segments(
        &mut self,
        index_name: &str,
        column: &str,
        segments: Vec<impl IntoIndexSegment + Send>,
    ) -> Result<()> {
        let Some(field) = self.schema().field(column) else {
            return Err(Error::index(format!(
                "CreateIndex: column '{column}' does not exist"
            )));
        };

        let segments = segments
            .into_iter()
            .map(IntoIndexSegment::into_index_segment)
            .collect::<Result<Vec<_>>>()?;
        let dataset_fragments = self.table_state.fragment_bitmap.as_ref().clone();
        if segments.first().is_some_and(|segment| {
            segment
                .index_details()
                .type_url
                .ends_with("NGramIndexDetails")
        }) {
            let has_retired_coverage = segments
                .iter()
                .any(|segment| !(segment.fragment_bitmap() - &dataset_fragments).is_empty());
            let frag_reuse_index = self.open_frag_reuse_index(&NoOpMetricsCollector).await?;
            let requires_rebuild = frag_reuse_index.as_ref().is_some_and(|frag_reuse_index| {
                segments.iter().any(|segment| {
                    append::fragment_reuse_affects_segment(
                        frag_reuse_index,
                        segment.fragment_bitmap(),
                        segment.dataset_version(),
                    )
                })
            });
            if has_retired_coverage || requires_rebuild {
                return Err(Error::invalid_input(
                    "CreateIndex: NGram segments built before compaction must be rebuilt or merged \
                     with merge_existing_index_segments before commit"
                        .to_string(),
                ));
            }
        }
        // On a tagged table the segments are first validated against this
        // snapshot (`replay_staged_segments`): a rewrite since their build
        // keeps their provenance translating, an in-place column rewrite
        // withdraws the affected coverage, a rewrite they cannot be carried
        // across says to rebuild. The commit then reads from this snapshot,
        // and the commit loop carries the segments across anything newer
        // through the same rules.
        let segments = replay_staged_segments(
            self,
            segments
                .into_iter()
                .map(|segment| segment.into_metadata(index_name))
                .collect(),
        )
        .await?
        .into_iter()
        .map(IntoIndexSegment::into_index_segment)
        .collect::<Result<Vec<_>>>()?;
        let new_indices =
            build_index_metadata_from_segments(self, index_name, field.id, segments).await?;
        validate_segment_metadata(index_name, &new_indices)?;
        validate_segment_index_details(index_name, &new_indices)?;

        let incoming_type_url = new_indices[0]
            .index_details
            .as_ref()
            .map(|details| details.type_url.clone());
        let mut incoming_fragments = RoaringBitmap::new();
        for segment in &new_indices {
            if let Some(fragment_bitmap) = &segment.fragment_bitmap {
                incoming_fragments |= fragment_bitmap.clone();
            }
        }

        let existing_named_indices = load_all_indices_by_name(self, index_name).await?;
        let incoming_inputs = input_field_ids(&new_indices[0])?;
        let existing_inputs = existing_named_indices
            .iter()
            .map(input_field_ids)
            .collect::<Result<Vec<_>>>()?;
        if existing_inputs
            .iter()
            .any(|fields| fields != &incoming_inputs)
        {
            return Err(Error::index(format!(
                "Index name '{index_name}' already exists with different fields, \
                please specify a different name"
            )));
        }
        let existing_different_type_url = existing_named_indices.iter().find_map(|idx| {
            // Legacy metadata may omit index details. Its type cannot be proven
            // compatible, so only a full replacement is safe.
            let Some(existing_details) = idx.index_details.as_ref() else {
                return Some("<unknown>".to_owned());
            };
            let existing_type_url = existing_details.type_url.as_str();
            incoming_type_url
                .as_deref()
                .is_none_or(|incoming| !index_details_type_matches(existing_type_url, incoming))
                .then(|| existing_type_url.to_owned())
        });
        let missing_fragments = &dataset_fragments - &incoming_fragments;
        if let Some(existing_type_url) = &existing_different_type_url
            && !missing_fragments.is_empty()
        {
            return Err(Error::invalid_input(format!(
                "CreateIndex: cannot change index '{}' from type '{}' to type '{}' with partial fragment coverage; incoming segments are missing current fragments {:?}",
                index_name,
                existing_type_url,
                incoming_type_url.as_deref().unwrap_or("<missing>"),
                missing_fragments.iter().collect::<Vec<_>>()
            )));
        }

        let is_index_type_change = existing_different_type_url.is_some();
        let existing_snapshot = existing_named_indices.clone();
        // What a retained sibling has to agree with. Every incoming segment
        // already declares the same fields: `build_index_metadata_from_segments`
        // compares them against each other before this point.
        let expected = &new_indices[0];
        let removed_indices = existing_named_indices
            .into_iter()
            .map(|idx| -> Result<Option<IndexMetadata>> {
                // A logical index cannot combine segment types. Full current-fragment
                // coverage was verified above, so a type change replaces every segment.
                if is_index_type_change {
                    return Ok(Some(idx));
                }

                let Some(existing_fragments) = idx.effective_fragment_bitmap(&dataset_fragments)
                else {
                    if incoming_fragments != dataset_fragments {
                        return Err(Error::invalid_input(format!(
                            "CreateIndex: cannot replace legacy index segment {} for '{}' with partial fragment coverage; rebuild all fragments in one commit",
                            idx.uuid, index_name
                        )));
                    }
                    return Ok(Some(idx));
                };

                // A zero-fragment segment can be used to create an index while
                // deferring the actual build. Such a segment is disjoint from every
                // other segment but should still be removed.
                if existing_fragments.is_empty() {
                    return Ok(Some(idx));
                }

                if existing_fragments.is_disjoint(&incoming_fragments) {
                    // Retained, so its declaration outlives this commit and has
                    // to match what is being written: `IndexDescriptionImpl::try_new`
                    // requires the same keyed and carried fields across the segments
                    // of one logical index. Nothing above catches a disagreement, because
                    // `keyed_fields` is the prefix left after the carried ones -- a
                    // segment carrying columns keys on exactly what a plain one
                    // keys on, and both pass the keyed-field guard.
                    if !idx.declares_same_fields(expected) {
                        return Err(Error::invalid_input(format!(
                            "CreateIndex: incoming segments for '{}' declare fields {:?} and covering_fields {:?}, \
                             but retained segment {} declares fields {:?} and covering_fields {:?}; \
                             a logical index cannot mix declarations - rebuild every segment in one commit",
                            index_name,
                            expected.fields,
                            expected.covering_fields,
                            idx.uuid,
                            idx.fields,
                            idx.covering_fields
                        )));
                    }
                    return Ok(None);
                }

                let uncovered = existing_fragments - &incoming_fragments;
                if !uncovered.is_empty() {
                    return Err(Error::invalid_input(format!(
                        "CreateIndex: incoming segments for '{}' would orphan fragments {:?} from existing segment {}",
                        index_name,
                        uncovered.iter().collect::<Vec<_>>(),
                        idx.uuid
                    )));
                }

                Ok(Some(idx))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        // Segments that stay together must be compatible under the plugin's
        // rules (for example identical hash parameters). Segments this commit
        // removes are not consulted, so a full rebuild may change parameters.
        let retained_indices: Vec<IndexMetadata> = existing_snapshot
            .into_iter()
            .filter(|idx| {
                !removed_indices
                    .iter()
                    .any(|removed| removed.uuid == idx.uuid)
            })
            .collect();
        validate_segment_params_compatible(&retained_indices, &new_indices)?;

        let coexisting_indices = new_indices.iter().chain(retained_indices.iter());
        if segment_has_inverted_details(&new_indices[0]) {
            // Apply the merge/query semantic contract only to segments that will
            // coexist, so a full rebuild can change the analyzer settings.
            let segments = coexisting_indices.clone().cloned().collect::<Vec<_>>();
            scalar::inverted::load_segment_details(self, column, &segments).await?;
        }

        // The query planner ranks coexisting vector segments under one contract.
        // Validate after replacement selection so a full rebuild may change it.
        let vector_segment_count = coexisting_indices
            .clone()
            .filter(|segment| segment_has_vector_details(segment))
            .count();
        if vector_segment_count > 1 {
            // Only the query contract is compared, never a row: a staged
            // segment is not in the manifest, so it opens on an identity plan,
            // and a retained one opens for maintenance so that a segment the
            // tagged reader excludes from the listing still takes part.
            let mut vector_indices = Vec::with_capacity(vector_segment_count);
            for segment in coexisting_indices {
                let staged_plan = new_indices
                    .iter()
                    .any(|staged| staged.uuid == segment.uuid)
                    .then_some(&frag_reuse::SegmentRemappingPlan::Identity);
                let index = self
                    .open_vector_index_from_metadata_with_plan(
                        column,
                        segment,
                        staged_plan,
                        frag_reuse::OpenPurpose::Maintenance,
                        &NoOpMetricsCollector,
                    )
                    .await?;
                vector_indices.push(index);
            }
            vector::ivf::validate_vector_query_compatibility(
                &vector_indices,
                &format!("CreateIndex: index '{index_name}'"),
            )
            .map_err(|error| Error::invalid_input(error.to_string()))?;
        }

        let transaction = Transaction::new(
            self.manifest.version,
            Operation::CreateIndex {
                new_indices,
                removed_indices,
            },
            None,
        );

        self.apply_commit(transaction, &Default::default(), &Default::default())
            .await?;

        Ok(())
    }

    async fn load_scalar_index<'a, 'b>(
        &'a self,
        criteria: IndexCriteria<'b>,
    ) -> Result<Option<IndexMetadata>> {
        let indices = self.load_indices().await?;

        let mut indices = indices
            .iter()
            .filter(|idx| {
                // System indices are fieldless by design. Report malformed user indices,
                // but don't fail the operation (we might not be using that index).
                if idx.fields.is_empty() {
                    if !is_system_index(idx) {
                        log::error!("Index {} has no fields", idx.name);
                    }
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();
        // This sorting & chunking is only needed to calculate if there are multiple indexes on the same
        // field.  This fact is only needed for backwards compatibility behavior for indexes that don't have
        // index details.  At some point we should deprecate indexes without index details.
        //
        // TODO: At some point we should just fail if the index details are missing and ask the user to
        // retrain the index.
        indices.sort_by_key(|idx| idx.fields[0]);
        let indice_by_field = indices.into_iter().chunk_by(|idx| idx.fields[0]);
        for (field_id, indices) in &indice_by_field {
            let indices = indices.collect::<Vec<_>>();
            let has_multiple = indices.len() > 1;
            for idx in indices {
                let field = self.schema().field_by_id(field_id);
                if let Some(field) = field
                    && index_matches_criteria(
                        idx,
                        &criteria,
                        &[field],
                        has_multiple,
                        self.schema(),
                    )?
                {
                    let non_empty = idx.fragment_bitmap.as_ref().is_some_and(|bitmap| {
                        bitmap.intersection_len(self.table_state.fragment_bitmap.as_ref()) > 0
                    });
                    let is_fts_index = if let Some(details) = &idx.index_details {
                        IndexDetails(details.clone()).supports_fts()
                    } else {
                        false
                    };
                    // FTS indices must always be returned even if empty, because FTS queries
                    // require an index to exist. The query execution will handle the empty
                    // bitmap appropriately and fall back to scanning unindexed data.
                    // Other index types can be skipped if empty since they're optional optimizations.
                    if non_empty || is_fts_index {
                        return Ok(Some(idx.clone()));
                    }
                }
            }
        }
        return Ok(None);
    }

    async fn index_statistics(&self, index_name: &str) -> Result<String> {
        let metadatas = self.load_indices_by_name(index_name).await?;
        if metadatas.is_empty() {
            return Err(Error::index_not_found(format!("name={}", index_name)));
        }

        if index_name == FRAG_REUSE_INDEX_NAME {
            return index_statistics_frag_reuse(self).boxed().await;
        }

        if index_name == MEM_WAL_INDEX_NAME {
            return index_statistics_mem_wal(self).boxed().await;
        }

        index_statistics_scalar(self, index_name, metadatas)
            .boxed()
            .await
    }

    async fn index_segment_statistics(
        &self,
        index_name: &str,
        index_uuids: &[Uuid],
    ) -> Result<Vec<IndexSegmentStatistics>> {
        if index_uuids.is_empty() {
            return Err(Error::invalid_input(
                "At least one index segment UUID is required".to_string(),
            ));
        }
        let metadatas = self.load_indices_by_name(index_name).await?;
        if metadatas.iter().any(is_system_index) {
            return Err(Error::invalid_input(
                "Segment statistics are not supported for system indexes".to_string(),
            ));
        }
        let metadata_by_uuid: HashMap<_, _> = metadatas
            .iter()
            .map(|metadata| (metadata.uuid, metadata))
            .collect();
        let mut seen_uuids = HashSet::with_capacity(index_uuids.len());
        let mut statistics = Vec::with_capacity(index_uuids.len());
        for index_uuid in index_uuids {
            if !seen_uuids.insert(*index_uuid) {
                return Err(Error::invalid_input(format!(
                    "Duplicate index segment UUID: {index_uuid}"
                )));
            }
            let metadata = metadata_by_uuid.get(index_uuid).ok_or_else(|| {
                Error::index_not_found(format!("name={index_name}, uuid={index_uuid}"))
            })?;
            let field_id = metadata.fields.first().ok_or_else(|| {
                Error::index(format!("Index segment {index_uuid} has no indexed field"))
            })?;
            let field_path = self.schema().field_path(*field_id)?;
            statistics.push(collect_index_segment_statistics(self, metadata, &field_path).await?);
        }
        Ok(statistics)
    }

    async fn index_statistics_from_segments(
        &self,
        index_name: &str,
        segment_statistics: Vec<IndexSegmentStatistics>,
    ) -> Result<String> {
        let metadatas = self.load_indices_by_name(index_name).await?;
        if metadatas.iter().any(is_system_index) {
            return Err(Error::invalid_input(
                "Segment statistics are not supported for system indexes".to_string(),
            ));
        }
        if metadatas.is_empty() {
            return Err(Error::index_not_found(format!("name={index_name}")));
        }
        serialize_regular_index_statistics(self, index_name, &metadatas, segment_statistics)
            .await?
            .ok_or_else(|| {
                Error::index(format!(
                    "Outdated fragment metadata for index {index_name}: collect index statistics \
                     in non-distributed mode to migrate before retrying"
                ))
            })
    }

    async fn read_index_partition(
        &self,
        index_name: &str,
        partition_id: usize,
        with_vector: bool,
    ) -> Result<SendableRecordBatchStream> {
        let indices = self.load_indices_by_name(index_name).await?;
        if indices.is_empty() {
            return Err(Error::index_not_found(format!("name={}", index_name)));
        }
        let field_id = indices[0].fields[0];
        let field_path = self.schema().field_path(field_id)?;
        let logical_index = self
            .open_logical_vector_index(&field_path, index_name)
            .await?;
        logical_index
            .as_ivf()?
            .read_partition(partition_id, with_vector)
            .await
    }

    #[instrument(skip_all)]

    async fn optimize_indices(&mut self, options: &OptimizeOptions) -> Result<()> {
        let num_threads = options
            .num_threads
            .map(|num_threads| {
                NonZeroUsize::new(num_threads).ok_or_else(|| {
                    Error::invalid_input(
                        "OptimizeOptions::num_threads must be greater than 0 (use None for the default)",
                    )
                })
            })
            .transpose()?;
        // Planning may train an index too, so keep every stage in the scope.
        let optimize = async {
            let scope = OperationScope::start(ObservedOperation::OptimizeIndices, || None)?;
            let stages = scope.stages();
            // The builders the optimization runs, the planner's included, report
            // their stages into it.
            let options = optimize::observing_options(&stages, options);

            let plan_stage = stages.start("plan");
            // Grouped from the complete list so a name's segments are all accounted
            // for. A segment this build cannot read is still coverage, and merging
            // against a group whose coverage is only partly visible would commit a
            // new segment claiming fragments an existing one already holds.
            let indices = load_all_indices(self).await?;

            // The stages a distributed optimize runs across workers, run here in
            // turn: without row bounds every index is one task that does the
            // whole single-process optimize, and every merge passes it through.
            let Some(plan) = optimize::plan_optimize_indices_or_skip(
                self,
                &indices,
                &options,
                optimize::OptimizeExecution::Local,
            )
            .await?
            else {
                plan_stage.complete();
                scope.finish();
                return Ok(());
            };
            plan_stage.complete();

            let build_stage = stages.start("build_segments");
            let mut built = Vec::with_capacity(plan.tasks.len());
            for task in &plan.tasks {
                built.extend(
                    task.execute_with_progress(self, options.progress.clone())
                        .await?,
                );
            }
            build_stage.complete();

            let merge_stage = stages.start("merge_segments");
            let mut merged = Vec::with_capacity(plan.merges.len());
            for merge in &plan.merges {
                merged.extend(
                    merge
                        .execute_with_progress(self, &built, options.progress.clone())
                        .await?,
                );
            }
            merge_stage.complete();

            // Without results this still commits when MemWAL catch-up needs it.
            let commit_stage = stages.start("commit");
            optimize::commit_optimize_indices(self, merged, &options).await?;
            commit_stage.complete();
            scope.finish();
            Ok(())
        };
        match num_threads {
            Some(num_threads) => Box::pin(with_compute_concurrency(num_threads, optimize)).await,
            None => optimize.await,
        }
    }
}

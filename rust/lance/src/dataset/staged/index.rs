// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index creation and extension for [`StagedTransaction`].

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow_array::RecordBatchReader;
use lance_core::utils::tokio::with_compute_concurrency;
use lance_index::optimize::OptimizeOptions;
use lance_index::progress::IndexBuildProgress;
use lance_index::{IndexParams, IndexType};
use lance_table::format::{Fragment, IndexMetadata, Manifest};
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::transaction::action::{Action, AddIndexSegment, Ref};
use roaring::RoaringBitmap;

use super::StagedTransaction;
use crate::dataset::Dataset;
use crate::dataset::write::CommitArtifacts;
use crate::index::create::{IndexBuildRequest, resolve_staged_index_name};
use crate::index::frag_reuse_with_stable_row_ids::ensure_index_allowed_with_frag_reuse;
use crate::index::loading::load_all_indices;
use crate::index::scalar::{
    IndexDetails, SCALAR_INDEX_PLUGIN_REGISTRY, ensure_index_can_rebase_local_fragments,
    ensure_segment_can_rebase_local_fragments, load_scalar_segment_params,
};
use crate::{Error, Result};

#[derive(Default)]
struct SegmentPlan {
    fragments: Vec<Fragment>,
    covered_fragments: Vec<Ref>,
}

impl SegmentPlan {
    fn has_local_fragments(&self) -> bool {
        self.covered_fragments
            .iter()
            .any(|reference| matches!(reference, Ref::Local(_)))
    }
}

/// Builder for creating a new index segment inside a [`StagedTransaction`].
pub struct StagedCreateIndexBuilder<'a> {
    tx: &'a mut StagedTransaction,
    options: IndexBuildRequest<'a>,
    name: Option<String>,
}

impl<'a> StagedCreateIndexBuilder<'a> {
    /// Set the logical index name. Defaults to `{column}_idx` (suffixed on collision).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Report build progress through `progress`.
    pub fn progress(mut self, progress: Arc<dyn IndexBuildProgress>) -> Self {
        self.options.progress = progress;
        self
    }

    /// Train a scalar index from rows already sorted by value with row addresses.
    ///
    /// The reader must cover every committed fragment visible in the
    /// transaction, using each row's committed `_rowaddr`.
    ///
    /// This is only supported when the transaction has no staged fragments:
    /// staged writes do not expose local fragment IDs without scanning (which
    /// pins the transaction to its base version). Calling [`Self::execute`]
    /// with `preprocessed_data` while staged fragments are present returns
    /// [`Error::NotSupported`].
    pub fn preprocessed_data(
        mut self,
        reader: Box<dyn RecordBatchReader + Send + 'static>,
    ) -> Self {
        self.options = self.options.with_preprocessed_data(reader);
        self
    }

    /// Build the index over all fragments visible in the transaction and stage it.
    pub async fn execute(self) -> Result<()> {
        let Self { tx, options, name } = self;
        let view = tx.staged_dataset()?;
        let indices = load_all_indices(&view).await?;
        let index_name =
            resolve_staged_index_name(view.schema(), &indices, &options, name.as_deref())?;
        let Some(plan) = tx
            .unindexed_segment_plan(&index_name, &indices, &[], &view)
            .await?
        else {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' has no fragments to cover in this transaction"
            )));
        };

        let mut artifacts = CommitArtifacts::new();
        let built = tx
            .build_staged_index_action(&view, &indices, options, &index_name, plan, &mut artifacts)
            .await;
        let staged = match built {
            Ok(action) => (|| {
                let mut step = tx.state.changes.step("create_index");
                step.push_action(action)?;
                step.commit()?;
                Ok(())
            })(),
            Err(err) => Err(err),
        };
        tx.finalize_step(artifacts, staged).await?;
        tx.state.created_index_names.push(index_name);
        Ok(())
    }
}

impl StagedTransaction {
    /// Build a new index over all fragments visible in this transaction.
    ///
    /// Fails if an index with the same name already exists. Use
    /// [`Self::optimize_indices`] to extend an existing index.
    ///
    /// Staged fragments use local fragment ids starting above the base
    /// manifest's max fragment id so uncontended commits need no aliases. If a
    /// concurrent commit shifts those ids on retry,
    /// [`IndexMetadata::local_fragment_aliases`] remaps them without rewriting
    /// index files. Index types that cannot rebase through aliases are rejected
    /// when staged fragments are present.
    pub async fn create_index(
        &mut self,
        columns: &[&str],
        index_type: IndexType,
        name: Option<String>,
        params: &dyn IndexParams,
    ) -> Result<()> {
        let mut builder = self.create_index_builder(columns, index_type, params);
        if let Some(name) = name {
            builder = builder.name(name);
        }
        builder.execute().await
    }

    /// Return a builder to configure and build a new index over all fragments
    /// visible in this transaction.
    ///
    /// Fails if an index with the same name already exists. Use
    /// [`Self::optimize_indices`] to extend an existing index.
    pub fn create_index_builder<'a>(
        &'a mut self,
        columns: &[&str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> StagedCreateIndexBuilder<'a> {
        StagedCreateIndexBuilder {
            tx: self,
            options: IndexBuildRequest::new(columns, index_type, params),
            name: None,
        }
    }

    /// Extend existing indices over uncovered fragments visible in this
    /// transaction without rebuilding existing segments.
    ///
    /// Currently only [`OptimizeOptions::append`] is supported. If
    /// `options.index_names` is `None`, all non-system indices with uncovered
    /// fragments that can be extended in a staged transaction are extended.
    /// Returns `Ok(())` without staging a step when every eligible index is
    /// already covered.
    pub async fn optimize_indices(&mut self, options: &OptimizeOptions) -> Result<()> {
        let num_threads = validate_staged_optimize_options(options)?;
        let optimize = async {
            let view = self.staged_dataset()?;
            let indices = load_all_indices(&view).await?;
            let (target_names, explicit) = match &options.index_names {
                Some(names) => {
                    let mut seen = HashSet::new();
                    let unique = names
                        .iter()
                        .filter(|name| seen.insert((*name).clone()))
                        .cloned()
                        .collect::<Vec<_>>();
                    (unique, true)
                }
                None => {
                    let mut seen = HashSet::new();
                    let names = indices
                        .iter()
                        .filter(|idx| !lance_table::system_index::is_system_index(idx))
                        .filter(|idx| seen.insert(idx.name.clone()))
                        .map(|idx| idx.name.clone())
                        .collect::<Vec<_>>();
                    (names, false)
                }
            };

            let base_indices = load_all_indices(&self.base).await?;
            let mut artifacts = CommitArtifacts::new();
            let mut actions = Vec::new();
            let build_result = async {
                for name in target_names {
                    let existing = indices
                        .iter()
                        .find(|idx| idx.name == name)
                        .ok_or_else(|| Error::index(format!("Index '{name}' does not exist")))?;
                    let existing_plugin = if explicit {
                        if lance_table::system_index::is_system_index(existing) {
                            return Err(Error::not_supported(format!(
                                "Staged optimize_indices cannot extend system index '{name}'"
                            )));
                        }
                        validate_staged_extendable_index(existing)?;
                        None
                    } else {
                        if validate_staged_extendable_index(existing).is_err()
                            || existing.keyed_field().is_none()
                            || indices
                                .iter()
                                .any(|idx| idx.name == name && idx.fragment_bitmap.is_none())
                        {
                            continue;
                        }
                        match existing.index_details.as_deref() {
                            Some(details) => {
                                match SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(details) {
                                    Ok(plugin) => Some(plugin),
                                    Err(_) => continue,
                                }
                            }
                            None => None,
                        }
                    };
                    let Some(plan) = self
                        .unindexed_segment_plan(&name, &indices, &base_indices, &view)
                        .await?
                    else {
                        continue;
                    };
                    let field_id = existing.keyed_field().ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Index '{name}' must have one keyed field, got {:?}",
                            existing.keyed_fields()
                        ))
                    })?;
                    // Skip index types whose metadata already rules out rebasing local fragments
                    // before opening index files (such as FTS metadata.lance).
                    if !explicit
                        && plan.has_local_fragments()
                        && existing.index_details.is_some()
                        && (!existing.supports_local_fragment_aliases()
                            || existing_plugin
                                .is_some_and(|plugin| !plugin.supports_batch_row_id_remapping()))
                    {
                        continue;
                    }
                    let column = view.schema().field_path(field_id)?;
                    let params = load_scalar_segment_params(&view, existing).await?;
                    if !explicit
                        && plan.has_local_fragments()
                        && ensure_index_can_rebase_local_fragments(IndexType::Scalar, &params)
                            .is_err()
                    {
                        continue;
                    }
                    let mut build_options =
                        IndexBuildRequest::new(&[column.as_str()], IndexType::Scalar, &params);
                    build_options.is_copy_of_existing = true;
                    build_options.progress = options.progress.clone();
                    let action = self
                        .build_staged_index_action(
                            &view,
                            &indices,
                            build_options,
                            &name,
                            plan,
                            &mut artifacts,
                        )
                        .await?;
                    actions.push(action);
                }
                Ok(())
            }
            .await;

            let staged = match build_result {
                Ok(()) if actions.is_empty() => return Ok(()),
                Ok(()) => (|| {
                    let mut step = self.state.changes.step("optimize_indices");
                    for action in actions {
                        step.push_action(action)?;
                    }
                    step.commit()?;
                    Ok(())
                })(),
                Err(err) => Err(err),
            };
            self.finalize_step(artifacts, staged).await
        };
        match num_threads {
            Some(num_threads) => Box::pin(with_compute_concurrency(num_threads, optimize)).await,
            None => optimize.await,
        }
    }

    async fn build_staged_index_action(
        &self,
        view: &Dataset,
        indices: &[IndexMetadata],
        mut options: IndexBuildRequest<'_>,
        index_name: &str,
        mut plan: SegmentPlan,
        artifacts: &mut CommitArtifacts,
    ) -> Result<Action> {
        match options.index_type {
            IndexType::FragmentReuse => {
                return Err(Error::invalid_input(
                    "Fragment reuse index can only be created through compaction",
                ));
            }
            IndexType::MemWal => {
                return Err(Error::not_supported(
                    "Staged create_index cannot build the MemWAL system index",
                ));
            }
            _ => {}
        }
        let has_local_fragments = plan.has_local_fragments();
        if has_local_fragments && options.has_preprocessed_data() {
            return Err(Error::not_supported(format!(
                "Staged create_index '{index_name}' with preprocessed_data is only supported \
                 when all visible fragments are committed; staged fragments do not expose local \
                 fragment IDs"
            )));
        }
        if has_local_fragments {
            ensure_index_can_rebase_local_fragments(options.index_type, options.params)?;
        }
        plan.fragments.sort_unstable_by_key(|fragment| fragment.id);
        let expected_coverage: RoaringBitmap = plan
            .fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        let mut manifest = Manifest::new_from_previous(
            &self.base.manifest,
            view.manifest.schema.clone(),
            Arc::new(plan.fragments),
        );
        manifest.version = self.base.manifest.version;
        manifest.reader_feature_flags = view.manifest.reader_feature_flags;
        manifest.writer_feature_flags = view.manifest.writer_feature_flags;
        manifest.next_row_id = view.manifest.next_row_id;
        manifest.base_paths = view.manifest.base_paths.clone();
        // Keep the committed base version and fragment-reuse index visible on this
        // private handle without colliding with `index_name`.
        let frag_reuse_indices: Vec<IndexMetadata> = indices
            .iter()
            .filter(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .cloned()
            .collect();
        let index_dataset = self
            .base
            .with_private_manifest(manifest, frag_reuse_indices);
        let mut step_artifacts = CommitArtifacts::new();
        let segment = options
            .execute_segment_with_artifacts(&index_dataset, Some(index_name), &mut step_artifacts)
            .await?;
        if !step_artifacts.minted_index_dirs.is_empty() {
            step_artifacts.reclaim_minted_index_dirs = true;
        }
        artifacts.extend(step_artifacts);

        let metadata = segment.clone().into_metadata(index_name);
        ensure_index_allowed_with_frag_reuse(&self.base.manifest, indices, &metadata)?;
        if has_local_fragments {
            ensure_segment_can_rebase_local_fragments(&self.base.manifest, &metadata)?;
        }
        if segment.fragment_bitmap() != &expected_coverage {
            return Err(Error::not_supported(format!(
                "Staged index '{index_name}' covered {:?} instead of expected fragments {:?}",
                segment.fragment_bitmap(),
                expected_coverage
            )));
        }
        let mut parts = segment
            .into_add_index_segment_unchecked(index_name)?
            .into_parts();
        parts.covered_fragments = Some(plan.covered_fragments);
        parts.dataset_version = None;
        Ok(Action::AddIndexSegment(AddIndexSegment::try_new_unchecked(
            parts,
        )?))
    }

    async fn unindexed_segment_plan(
        &self,
        index_name: &str,
        indices: &[IndexMetadata],
        base_indices: &[IndexMetadata],
        view: &Dataset,
    ) -> Result<Option<SegmentPlan>> {
        let matching: Vec<&IndexMetadata> = indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .collect();
        for segment in &matching {
            if segment.fragment_bitmap.is_none() {
                return Err(Error::not_supported(format!(
                    "Staged optimize_indices cannot extend index '{index_name}' because segment {} has unknown fragment coverage",
                    segment.uuid
                )));
            }
        }
        let mut covered_ids = RoaringBitmap::new();
        if !matching.is_empty() {
            let base_segments: Vec<&IndexMetadata> = matching
                .iter()
                .copied()
                .filter(|segment| base_indices.iter().any(|base| base.uuid == segment.uuid))
                .collect();
            let tagged_coverage = if base_segments.is_empty() {
                None
            } else {
                // Evaluate against `view` so staged withdrawals in WorkingManifest
                // and live fragments are honored; `base_segments` excludes newly
                // staged segments.
                crate::index::append::tagged_segment_coverage(view, &base_segments, None).await?
            };
            for segment in &matching {
                if let Some(bitmap) = tagged_coverage
                    .as_ref()
                    .and_then(|derived| derived.get(&segment.uuid))
                {
                    covered_ids |= bitmap;
                } else if let Some(bitmap) = &segment.fragment_bitmap {
                    covered_ids |= bitmap;
                }
            }
        }
        let local_tokens = self.state.changes.local_fragment_tokens();
        let mut plan = SegmentPlan::default();
        for fragment in view.manifest.fragments.iter() {
            let already_covered = u32::try_from(fragment.id)
                .ok()
                .is_some_and(|id| covered_ids.contains(id));
            if already_covered {
                continue;
            }
            if let Some(&local_id) = local_tokens.get(&fragment.id) {
                let mut local_fragment = fragment.clone();
                local_fragment.id = u64::from(local_id);
                plan.fragments.push(local_fragment);
                plan.covered_fragments.push(Ref::Local(local_id));
            } else {
                u32::try_from(fragment.id).map_err(|_| {
                    Error::invalid_input(format!(
                        "Committed fragment {} does not fit in an index fragment id",
                        fragment.id
                    ))
                })?;
                plan.fragments.push(fragment.clone());
                plan.covered_fragments.push(Ref::Committed(fragment.id));
            }
        }
        if plan.fragments.is_empty() {
            Ok(None)
        } else {
            Ok(Some(plan))
        }
    }
}

fn validate_staged_optimize_options(options: &OptimizeOptions) -> Result<Option<NonZeroUsize>> {
    if options.retrain {
        return Err(Error::not_supported(
            "Staged optimize_indices does not support retraining indices",
        ));
    }
    if options.num_indices_to_merge != Some(0) {
        return Err(Error::not_supported(
            "Staged optimize_indices only supports OptimizeOptions::append()",
        ));
    }
    if options.enable_partition_rebalancing {
        return Err(Error::not_supported(
            "Staged optimize_indices does not support partition rebalancing",
        ));
    }
    if options.max_rows_per_task.is_some() || options.max_rows_per_segment.is_some() {
        return Err(Error::not_supported(
            "Staged optimize_indices does not support row bounds",
        ));
    }
    if options.max_rows_to_consolidate.is_some()
        || options.segments_to_consolidate.is_some()
        || options.max_rows_to_upgrade.is_some()
    {
        return Err(Error::not_supported(
            "Staged optimize_indices does not support consolidating or upgrading segments",
        ));
    }
    if options.transaction_properties.is_some() {
        return Err(Error::invalid_input(
            "Set transaction properties on StagedCommitBuilder::with_transaction_properties instead of OptimizeOptions",
        ));
    }
    options
        .num_threads
        .map(|num_threads| {
            NonZeroUsize::new(num_threads).ok_or_else(|| {
                Error::invalid_input("OptimizeOptions::num_threads must be greater than 0")
            })
        })
        .transpose()
}

fn validate_staged_extendable_index(existing: &IndexMetadata) -> Result<()> {
    if !existing.covering_fields.is_empty() {
        return Err(Error::not_supported(format!(
            "Staged optimize_indices cannot extend covering index '{}'",
            existing.name
        )));
    }
    if existing
        .index_details
        .as_ref()
        .is_some_and(|details| IndexDetails(details.clone()).is_vector())
    {
        return Err(Error::not_supported(format!(
            "Staged optimize_indices does not support vector index '{}'",
            existing.name
        )));
    }
    Ok(())
}

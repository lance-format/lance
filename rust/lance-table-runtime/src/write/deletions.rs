// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use lance_table::format::{DeletionFile, Fragment};
use lance_table::io::deletion::{relative_deletion_file_path, write_deletion_file};
use roaring::RoaringTreemap;

use crate::fragment::trusted_manifest_physical_rows;
use crate::io::deletion::inline_deletions_max_bytes;
use crate::{FileFragment, Table, TableView};

/// Controls how external deletion file paths are recorded in [`DeletionFile`] metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum DeletionPathMode {
    /// Leave `path: None` so readers derive `_deletions/{fragment_id}-{read_version}-{id}.{ext}`.
    #[default]
    Derived,
    /// Record an explicit relative `path` on every external deletion file.
    Explicit,
    /// Record an explicit relative `path` only for the listed fragment IDs
    /// (for example, local/uncommitted fragments whose IDs may change on rebase).
    ExplicitForFragments(HashSet<u64>),
}

impl DeletionPathMode {
    fn uses_explicit_path(&self, fragment_id: u64) -> bool {
        match self {
            Self::Derived => false,
            Self::Explicit => true,
            Self::ExplicitForFragments(fragment_ids) => fragment_ids.contains(&fragment_id),
        }
    }
}

/// Options controlling how deletion artifacts are written.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeletionWriteOptions {
    /// Override the `read_version` stamped into deletion file names and metadata.
    ///
    /// When `None`, defaults to `view.version_id()`. Staged operations pass the
    /// committed base version here so deletion artifacts never carry
    /// [`lance_table::format::STAGED_VERSION`].
    pub read_version: Option<u64>,
    /// Controls whether external deletion files record an explicit relative `path`.
    path_mode: DeletionPathMode,
}

impl DeletionWriteOptions {
    /// Stamp deletion files with an explicit `read_version` instead of `view.version_id()`.
    pub fn with_read_version(mut self, read_version: u64) -> Self {
        self.read_version = Some(read_version);
        self
    }

    /// Record explicit relative paths on all external deletion files.
    pub fn with_explicit_paths(mut self) -> Self {
        self.path_mode = DeletionPathMode::Explicit;
        self
    }

    /// Record explicit relative paths only on external deletion files for `fragment_ids`.
    pub fn with_explicit_paths_for(mut self, fragment_ids: impl IntoIterator<Item = u64>) -> Self {
        self.path_mode = DeletionPathMode::ExplicitForFragments(fragment_ids.into_iter().collect());
        self
    }
}

/// Fragment changes staged by [`apply_deletions`] in deterministic fragment order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct AppliedDeletions {
    /// Fragments with updated deletion vectors.
    pub updated_fragments: Vec<Fragment>,
    /// IDs of fragments with no live rows left.
    pub removed_fragment_ids: Vec<u64>,
}

/// Deletion outcome for a single fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FragmentDeletion {
    Updated(Option<DeletionFile>),
    Removed,
}

/// Per-fragment deletion file update returned by [`write_deletions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdatedDeletionFile {
    pub fragment_id: u64,
    pub deletion_file: Option<DeletionFile>,
}

/// Deletion artifacts staged by [`write_deletions`] without cloning [`Fragment`]s.
#[derive(Debug, Default, Clone)]
pub struct DeletionArtifacts {
    /// Fragments with updated deletion files, sorted by `fragment_id`.
    pub updated: Vec<UpdatedDeletionFile>,
    /// IDs of fragments with no live rows left, sorted ascending.
    pub removed_fragment_ids: Vec<u64>,
    /// Source slice positions in the originating `TableView::fragments()`,
    /// parallel to [`Self::updated`] when produced by [`write_deletions`].
    updated_fragment_indices: Vec<usize>,
}

impl PartialEq for DeletionArtifacts {
    fn eq(&self, other: &Self) -> bool {
        self.updated == other.updated && self.removed_fragment_ids == other.removed_fragment_ids
    }
}

impl Eq for DeletionArtifacts {}

impl DeletionArtifacts {
    /// Construct [`DeletionArtifacts`] from updated deletion files and removed fragment IDs.
    pub fn new(updated: Vec<UpdatedDeletionFile>, removed_fragment_ids: Vec<u64>) -> Self {
        Self {
            updated,
            removed_fragment_ids,
            updated_fragment_indices: Vec::new(),
        }
    }

    /// Returns `true` when no fragments were updated or removed.
    pub fn is_empty(&self) -> bool {
        self.updated.is_empty() && self.removed_fragment_ids.is_empty()
    }

    /// Relative object-store paths for every external deletion file in this batch.
    pub fn external_relative_paths(&self) -> Vec<String> {
        self.updated
            .iter()
            .filter_map(|entry| {
                let df = entry.deletion_file.as_ref().filter(|df| !df.is_inline())?;
                Some(relative_deletion_file_path(entry.fragment_id, df))
            })
            .collect()
    }

    /// Materialize legacy [`AppliedDeletions`] by cloning only the fragments in
    /// `view` whose deletion files changed.
    pub fn into_applied_deletions(self, view: TableView<'_>) -> Result<AppliedDeletions> {
        if self.updated.is_empty() {
            return Ok(AppliedDeletions {
                updated_fragments: Vec::new(),
                removed_fragment_ids: self.removed_fragment_ids,
            });
        }

        let fragments = view.fragments();
        if self.updated_fragment_indices.len() == self.updated.len()
            && self
                .updated
                .iter()
                .zip(self.updated_fragment_indices.iter())
                .all(|(entry, &index)| {
                    fragments
                        .get(index)
                        .is_some_and(|f| f.id == entry.fragment_id)
                })
        {
            let updated_fragments = self
                .updated
                .into_iter()
                .zip(self.updated_fragment_indices)
                .map(|(entry, index)| {
                    let mut updated = fragments[index].clone();
                    updated.deletion_file = entry.deletion_file;
                    updated
                })
                .collect();
            return Ok(AppliedDeletions {
                updated_fragments,
                removed_fragment_ids: self.removed_fragment_ids,
            });
        }

        let mut by_id: HashMap<u64, VecDeque<&Fragment>> =
            HashMap::with_capacity(self.updated.len());
        for entry in &self.updated {
            by_id.entry(entry.fragment_id).or_default();
        }
        for fragment in fragments.iter() {
            if let Some(entries) = by_id.get_mut(&fragment.id) {
                entries.push_back(fragment);
            }
        }
        let mut updated_fragments = Vec::with_capacity(self.updated.len());
        for entry in self.updated {
            let fragment = by_id
                .get_mut(&entry.fragment_id)
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Deletion artifacts reference fragment {}, which is absent from table version {}",
                        entry.fragment_id,
                        view.version_id()
                    ))
                })?;
            let mut updated = fragment.clone();
            updated.deletion_file = entry.deletion_file;
            updated_fragments.push(updated);
        }
        Ok(AppliedDeletions {
            updated_fragments,
            removed_fragment_ids: self.removed_fragment_ids,
        })
    }
}

pub async fn merge_fragment_deletions(
    view: TableView<'_>,
    fragment: &Fragment,
    new_deletions: impl IntoIterator<Item = u32>,
) -> Result<DeletionVector> {
    let mut deletion_vector = match fragment.deletion_file.as_ref() {
        Some(deletion_file) => view
            .read_deletion_file(fragment.id, deletion_file)
            .await?
            .as_ref()
            .clone(),
        None => DeletionVector::default(),
    };
    deletion_vector.extend(new_deletions);
    Ok(deletion_vector)
}

pub async fn write_fragment_deletions(
    view: TableView<'_>,
    fragment_id: u64,
    physical_rows: usize,
    deletion_vector: &DeletionVector,
) -> Result<FragmentDeletion> {
    write_fragment_deletions_with_options(
        view,
        fragment_id,
        physical_rows,
        deletion_vector,
        &DeletionWriteOptions::default(),
    )
    .await
}

pub async fn write_fragment_deletions_with_options(
    view: TableView<'_>,
    fragment_id: u64,
    physical_rows: usize,
    deletion_vector: &DeletionVector,
    options: &DeletionWriteOptions,
) -> Result<FragmentDeletion> {
    let examples: Vec<u32> = deletion_vector
        .iter()
        .filter(|x| *x as usize >= physical_rows)
        .take(5)
        .collect();
    if !examples.is_empty() {
        return Err(Error::invalid_input(format!(
            "Deletion vector includes rows that aren't in the fragment. \
            Offsets are out of range for fragment {} with {} physical rows; \
            Deletion vector length: {}; Examples: {:?}",
            fragment_id,
            physical_rows,
            deletion_vector.len(),
            examples
        )));
    }
    if deletion_vector.len() == physical_rows {
        return Ok(FragmentDeletion::Removed);
    }

    let read_version = options.read_version.unwrap_or_else(|| view.version_id());

    let max_bytes = inline_deletions_max_bytes(view.manifest)?;
    let mut deletion_file = write_deletion_file(
        &view.state.base,
        fragment_id,
        read_version,
        deletion_vector,
        view.state.object_store.as_ref(),
        max_bytes,
    )
    .await?;
    if options.path_mode.uses_explicit_path(fragment_id)
        && let Some(file) = deletion_file.as_mut()
        && !file.is_inline()
    {
        file.path = Some(relative_deletion_file_path(fragment_id, file));
    }
    Ok(FragmentDeletion::Updated(deletion_file))
}

async fn fragment_physical_rows(
    view: TableView<'_>,
    fragment: &Fragment,
    fallback_table: &OnceLock<Arc<Table>>,
) -> Result<usize> {
    if let Some(physical_rows) = trusted_manifest_physical_rows(view.manifest, fragment) {
        return Ok(physical_rows);
    }
    let table = fallback_table.get_or_init(|| Arc::new(view.to_table()));
    FileFragment::new(table.clone(), fragment.clone())
        .physical_rows()
        .await
}

async fn write_deletions_raw(
    view: TableView<'_>,
    row_addrs: &RoaringTreemap,
    options: &DeletionWriteOptions,
) -> Result<Vec<(usize, u64, FragmentDeletion)>> {
    let by_fragment: HashMap<u64, _> = row_addrs
        .bitmaps()
        .filter(|(_, offsets)| !offsets.is_empty())
        .map(|(id, offsets)| (u64::from(id), offsets))
        .collect();
    if by_fragment.is_empty() {
        return Ok(Vec::new());
    }

    let legacy_table = OnceLock::new();
    let fragments = view.fragments();
    // Index the slice so the async stream stays Send across DataFusion plans.
    let writes = (0..fragments.len()).filter_map(|index| {
        let fragment = &fragments[index];
        let offsets = *by_fragment.get(&fragment.id)?;
        let legacy_table = &legacy_table;
        Some(async move {
            let deletion_vector = merge_fragment_deletions(view, fragment, offsets).await?;
            let physical_rows = fragment_physical_rows(view, fragment, legacy_table).await?;
            let outcome = write_fragment_deletions_with_options(
                view,
                fragment.id,
                physical_rows,
                &deletion_vector,
                options,
            )
            .await?;
            Ok::<_, Error>((index, fragment.id, outcome))
        })
    });
    let mut outcomes: Vec<(usize, u64, FragmentDeletion)> = stream::iter(writes)
        .buffer_unordered(view.state.object_store.io_parallelism())
        .try_collect()
        .await?;
    outcomes.sort_by_key(|(index, fragment_id, _)| (*fragment_id, *index));
    Ok(outcomes)
}

/// Write deletion artifacts for physical row addresses against `view` using `options`,
/// returning per-fragment deletion metadata without cloning [`Fragment`]s.
pub async fn write_deletions(
    view: TableView<'_>,
    row_addrs: &RoaringTreemap,
    options: &DeletionWriteOptions,
) -> Result<DeletionArtifacts> {
    let outcomes = write_deletions_raw(view, row_addrs, options).await?;
    let mut artifacts = DeletionArtifacts::default();
    for (index, fragment_id, outcome) in outcomes {
        match outcome {
            FragmentDeletion::Updated(deletion_file) => {
                artifacts.updated.push(UpdatedDeletionFile {
                    fragment_id,
                    deletion_file,
                });
                artifacts.updated_fragment_indices.push(index);
            }
            FragmentDeletion::Removed => artifacts.removed_fragment_ids.push(fragment_id),
        }
    }
    Ok(artifacts)
}

/// Stage deletions by physical row address against `view` with explicit `options`.
pub async fn apply_deletions_with_options(
    view: TableView<'_>,
    row_addrs: &RoaringTreemap,
    options: &DeletionWriteOptions,
) -> Result<AppliedDeletions> {
    let outcomes = write_deletions_raw(view, row_addrs, options).await?;
    let fragments = view.fragments();
    let mut applied = AppliedDeletions::default();
    for (index, fragment_id, outcome) in outcomes {
        match outcome {
            FragmentDeletion::Updated(deletion_file) => {
                let mut updated = fragments[index].clone();
                updated.deletion_file = deletion_file;
                applied.updated_fragments.push(updated);
            }
            FragmentDeletion::Removed => applied.removed_fragment_ids.push(fragment_id),
        }
    }
    Ok(applied)
}

/// Stage deletions by physical row address against `view`.
///
/// Addresses for absent fragments are ignored. An out-of-range offset in a
/// present fragment returns an invalid input error. The caller publishes
/// the resulting changes as part of its transaction.
///
/// ```
/// # use lance_core::{Result, utils::address::RowAddress};
/// # use lance_table_runtime::{TableView, write::{AppliedDeletions, apply_deletions}};
/// # async fn stage(view: TableView<'_>) -> Result<AppliedDeletions> {
/// let addresses = [u64::from(RowAddress::new_from_parts(0, 2))].into_iter().collect();
/// apply_deletions(view, &addresses).await
/// # }
/// ```
pub async fn apply_deletions(
    view: TableView<'_>,
    row_addrs: &RoaringTreemap,
) -> Result<AppliedDeletions> {
    apply_deletions_with_options(view, row_addrs, &DeletionWriteOptions::default()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CommitBuilder;
    use crate::io::deletion::INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY;
    use crate::test_util::test_commit_table;
    use lance_core::utils::address::RowAddress;
    use lance_table::feature_flags::Feature;
    use lance_table::transaction::{Operation, Transaction};
    use rstest::rstest;

    fn addresses(rows: &[(u32, u32)]) -> RoaringTreemap {
        rows.iter()
            .map(|&(id, offset)| u64::from(RowAddress::new_from_parts(id, offset)))
            .collect()
    }

    #[rstest]
    #[case::external(0)]
    #[case::inline(1024)]
    #[tokio::test]
    async fn stages_partial_and_full_deletions(#[case] inline_limit: usize) {
        let table = test_commit_table(15, 5).await;
        let prior = apply_deletions(table.view(), &addresses(&[(1, 0), (2, 0)]))
            .await
            .unwrap();
        let operation = Operation::Delete {
            updated_fragments: prior.updated_fragments,
            deleted_fragment_ids: prior.removed_fragment_ids,
            predicate: "a IN (3, 6)".into(),
        };
        let mut table = CommitBuilder::new(&table)
            .execute(Transaction::new(table.version_id(), operation, None))
            .await
            .unwrap();
        Arc::make_mut(&mut table.manifest).enable_features(&[Feature::InlineDeletions]);
        Arc::make_mut(&mut table.manifest).config.insert(
            INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY.into(),
            inline_limit.to_string(),
        );

        let rows = addresses(&[
            (0, 1),
            (1, 2),
            (2, 1),
            (2, 2),
            (3, 0),
            (3, 1),
            (3, 2),
            (99, 0),
        ]);
        let store = table.object_store(None).await.unwrap();
        let _ = store.io_stats_incremental();
        let mut applied = apply_deletions(table.view(), &rows).await.unwrap();
        let io_stats = store.io_stats_incremental();
        let data_reads = io_stats
            .requests
            .iter()
            .filter(|req| req.method == "head" || !req.path.as_ref().contains("_deletions/"))
            .count();
        assert_eq!(
            data_reads, 0,
            "unexpected non-deletion I/O: {:?}",
            io_stats.requests
        );

        applied.updated_fragments.sort_by_key(|f| f.id);
        applied.removed_fragment_ids.sort_unstable();
        assert_eq!(applied.removed_fragment_ids, [2, 3]);
        assert_eq!(applied.updated_fragments.len(), 2);
        for (fragment, (id, offsets)) in applied
            .updated_fragments
            .iter()
            .zip([(0, vec![1]), (1, vec![0, 2])])
        {
            assert_eq!(fragment.id, id);
            let file = fragment.deletion_file.as_ref().unwrap();
            assert_eq!(file.is_inline(), inline_limit > 0);
            assert_eq!(file.num_deleted_rows, Some(offsets.len()));
            let vector = table.view().read_deletion_file(id, file).await.unwrap();
            assert_eq!(*vector, DeletionVector::from_iter(offsets));
        }

        let files = table
            .state
            .object_store
            .inner
            .list(Some(&table.deletions_dir()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(files.len(), if inline_limit == 0 { 4 } else { 2 });
        assert_eq!(table.view().count_rows().await.unwrap(), 13);
    }

    #[rstest]
    #[case::empty(RoaringTreemap::new())]
    #[case::unknown_fragment(addresses(&[(99, 0)]))]
    #[case::empty_partition(RoaringTreemap::from_bitmaps([(0, Default::default()), (99, [0].into())]))]
    #[tokio::test]
    async fn skips_unmatched_rows(#[case] rows: RoaringTreemap) {
        let table = test_commit_table(3, 1).await;
        let applied = apply_deletions(table.view(), &rows).await.unwrap();
        assert_eq!(applied, AppliedDeletions::default());
        let mut files = table
            .state
            .object_store
            .inner
            .list(Some(&table.deletions_dir()));
        assert!(files.try_next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn matches_duplicate_fragment_ids_without_truncation() {
        let mut table = test_commit_table(3, 3).await;
        let fragments = Arc::make_mut(&mut Arc::make_mut(&mut table.manifest).fragments);
        fragments[1].id = 0;
        fragments[2].id = u64::from(u32::MAX) + 1;
        let mut applied = apply_deletions(table.view(), &addresses(&[(0, 0)]))
            .await
            .unwrap();
        applied.removed_fragment_ids.sort_unstable();
        assert_eq!(applied.removed_fragment_ids, [0, 0]);
        assert!(applied.updated_fragments.is_empty());
    }

    #[tokio::test]
    async fn rejects_invalid_offsets_before_removing_a_fragment() {
        let table = test_commit_table(3, 1).await;
        let rows = addresses(&[(0, 0), (0, 1), (0, 3)]);
        let err = apply_deletions(table.view(), &rows).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("Offsets are out of range for fragment 0")
        );
    }

    #[tokio::test]
    async fn falls_back_to_data_files_for_legacy_manifests() {
        let mut table = test_commit_table(6, 2).await;
        let manifest = Arc::make_mut(&mut table.manifest);
        manifest.writer_version = None;
        let fragments = Arc::make_mut(&mut manifest.fragments);
        fragments[0].physical_rows = Some(999);
        fragments[1].physical_rows = None;

        let applied = apply_deletions(table.view(), &addresses(&[(0, 0), (0, 1), (0, 2), (1, 1)]))
            .await
            .unwrap();
        assert_eq!(applied.removed_fragment_ids, [0]);
        assert_eq!(applied.updated_fragments.len(), 1);
        assert_eq!(applied.updated_fragments[0].id, 1);

        let err = apply_deletions(table.view(), &addresses(&[(0, 3)]))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("with 3 physical rows"));
    }

    #[tokio::test]
    async fn parses_inline_limit_only_when_writing_a_deletion_vector() {
        let mut table = test_commit_table(6, 2).await;
        Arc::make_mut(&mut table.manifest).enable_features(&[Feature::InlineDeletions]);
        Arc::make_mut(&mut table.manifest).config.insert(
            INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY.into(),
            "invalid".into(),
        );

        let empty = apply_deletions(table.view(), &addresses(&[(99, 0)]))
            .await
            .unwrap();
        assert_eq!(empty, AppliedDeletions::default());

        let removed = apply_deletions(table.view(), &addresses(&[(0, 0), (0, 1), (0, 2)]))
            .await
            .unwrap();
        assert_eq!(removed.removed_fragment_ids, [0]);
        assert!(removed.updated_fragments.is_empty());

        let err = apply_deletions(table.view(), &addresses(&[(1, 0)]))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains(INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY)
        );
    }

    #[tokio::test]
    async fn file_fragment_deletions_preserve_detached_fragments() {
        let table = test_commit_table(6, 2).await;
        let detached_metadata = table.fragments()[0].clone();
        let mut view_manifest = table.manifest().clone();
        Arc::make_mut(&mut view_manifest.fragments).remove(0);
        let view_table = table.with_manifest_view(Arc::new(view_manifest));

        let detached = FileFragment::new(Arc::new(view_table), detached_metadata)
            .extend_deletions([0])
            .await
            .unwrap()
            .unwrap();
        let chained = detached.extend_deletions([1]).await.unwrap().unwrap();
        let file = chained.metadata().deletion_file.as_ref().unwrap();
        assert_eq!(file.num_deleted_rows, Some(2));
        let vector = table
            .view()
            .read_deletion_file(chained.metadata().id, file)
            .await
            .unwrap();
        assert_eq!(*vector, DeletionVector::from_iter([0u32, 1]));

        let removed = chained.extend_deletions([2]).await.unwrap();
        assert!(removed.is_none());
    }

    #[tokio::test]
    async fn options_override_read_version_on_staged_view() {
        use lance_table::format::STAGED_VERSION;

        let base_table = test_commit_table(6, 2).await;
        let base_version = base_table.version_id();
        let mut staged_manifest = base_table.manifest().clone();
        staged_manifest.version = STAGED_VERSION;
        let staged_table = base_table.with_manifest_view(Arc::new(staged_manifest));

        let rows = addresses(&[(0, 1)]);
        let options = DeletionWriteOptions::default().with_read_version(base_version);
        let artifacts = write_deletions(staged_table.view(), &rows, &options)
            .await
            .unwrap();
        assert!(artifacts.removed_fragment_ids.is_empty());
        assert_eq!(artifacts.updated.len(), 1);
        assert_eq!(artifacts.updated[0].fragment_id, 0);
        let file = artifacts.updated[0].deletion_file.as_ref().unwrap();
        assert_eq!(file.read_version, base_version);
        assert!(file.path.is_none());

        let files = base_table
            .state
            .object_store
            .inner
            .list(Some(&base_table.deletions_dir()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(files.len(), 1);
        let filename = files[0].location.filename().unwrap();
        assert!(
            filename.starts_with(&format!("0-{base_version}-")),
            "expected base_version prefix in {filename}"
        );
        assert!(
            !filename.contains(&STAGED_VERSION.to_string()),
            "{filename}"
        );
    }

    #[rstest]
    #[case::external(0)]
    #[case::inline(1024)]
    #[tokio::test]
    async fn options_explicit_paths_support_local_fragments_and_selective_mode(
        #[case] inline_limit: usize,
    ) {
        use lance_table::transaction::action::{Ref, SetDeletionFile};

        let mut table = test_commit_table(9, 3).await;
        Arc::make_mut(&mut table.manifest).enable_features(&[Feature::InlineDeletions]);
        Arc::make_mut(&mut table.manifest).config.insert(
            INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY.into(),
            inline_limit.to_string(),
        );

        let rows = addresses(&[(0, 0), (1, 1), (2, 0), (2, 1), (2, 2)]);
        let options = DeletionWriteOptions::default().with_explicit_paths_for([1]);
        let artifacts = write_deletions(table.view(), &rows, &options)
            .await
            .unwrap();

        // Deterministic sorted order by fragment_id.
        assert_eq!(artifacts.removed_fragment_ids, [2]);
        assert_eq!(
            artifacts
                .updated
                .iter()
                .map(|entry| entry.fragment_id)
                .collect::<Vec<_>>(),
            [0, 1]
        );

        let frag0 = artifacts.updated[0].deletion_file.as_ref().unwrap();
        let frag1 = artifacts.updated[1].deletion_file.as_ref().unwrap();
        assert!(
            frag0.path.is_none(),
            "committed fragment 0 should keep derived path: {frag0:?}"
        );
        if inline_limit == 0 {
            let expected_path = format!("_deletions/1-{}-{}.arrow", frag1.read_version, frag1.id);
            assert_eq!(frag1.path.as_deref(), Some(expected_path.as_str()));
        } else {
            assert!(frag1.is_inline());
            assert!(frag1.path.is_none());
        }

        // Local Ref::Local action construction succeeds directly without post-hoc path patching.
        SetDeletionFile::try_new_unchecked(Ref::Local(0), frag1.clone(), None, true).unwrap();

        // into_applied_deletions materializes full Fragment structs matching the artifacts.
        let expected_updated = artifacts.updated.clone();
        let expected_removed = artifacts.removed_fragment_ids.clone();
        let materialized = artifacts.into_applied_deletions(table.view()).unwrap();
        assert_eq!(materialized.removed_fragment_ids, expected_removed);
        assert_eq!(materialized.updated_fragments.len(), expected_updated.len());
        for (fragment, entry) in materialized
            .updated_fragments
            .iter()
            .zip(expected_updated.iter())
        {
            assert_eq!(fragment.id, entry.fragment_id);
            assert_eq!(fragment.deletion_file, entry.deletion_file);
        }
    }

    #[tokio::test]
    async fn into_applied_deletions_handles_remove_only_without_updated_fragments() {
        let table = test_commit_table(6, 2).await;
        let rows = addresses(&[(0, 0), (0, 1), (0, 2)]);
        let artifacts = write_deletions(table.view(), &rows, &DeletionWriteOptions::default())
            .await
            .unwrap();
        assert!(artifacts.updated.is_empty());
        assert_eq!(artifacts.removed_fragment_ids, [0]);

        let materialized = artifacts.into_applied_deletions(table.view()).unwrap();
        assert!(materialized.updated_fragments.is_empty());
        assert_eq!(materialized.removed_fragment_ids, [0]);
    }

    #[tokio::test]
    async fn into_applied_deletions_uses_source_positions_for_duplicate_fragment_ids() {
        let table = test_commit_table(6, 2).await;
        let mut manifest = table.manifest().clone();
        let fragments = Arc::make_mut(&mut manifest.fragments);
        // Assign the same fragment ID to both entries: the first has 1 physical
        // row (removed when offset 0 is deleted), while the second has 3 rows
        // (updated with a deletion file).
        fragments[0].id = 7;
        fragments[0].physical_rows = Some(1);
        fragments[1].id = 7;
        fragments[1].physical_rows = Some(3);
        let expected_updated_path = fragments[1].files[0].path.clone();

        let dup_table = table.with_manifest_view(Arc::new(manifest));
        let rows = addresses(&[(7, 0)]);
        let artifacts = write_deletions(dup_table.view(), &rows, &DeletionWriteOptions::default())
            .await
            .unwrap();
        assert_eq!(artifacts.removed_fragment_ids, [7]);
        assert_eq!(artifacts.updated.len(), 1);
        assert_eq!(artifacts.updated[0].fragment_id, 7);

        let materialized = artifacts.into_applied_deletions(dup_table.view()).unwrap();
        assert_eq!(materialized.removed_fragment_ids, [7]);
        assert_eq!(materialized.updated_fragments.len(), 1);
        assert_eq!(materialized.updated_fragments[0].id, 7);
        assert_eq!(
            materialized.updated_fragments[0].files[0].path, expected_updated_path,
            "source position must bind the update to the second duplicate-ID fragment rather than the removed first one"
        );
    }

    #[tokio::test]
    async fn into_applied_deletions_fallback_for_manual_artifacts() {
        let table = test_commit_table(6, 2).await;
        let manual = DeletionArtifacts::new(
            vec![UpdatedDeletionFile {
                fragment_id: 1,
                deletion_file: None,
            }],
            vec![0],
        );
        let materialized = manual.into_applied_deletions(table.view()).unwrap();
        assert_eq!(materialized.removed_fragment_ids, [0]);
        assert_eq!(materialized.updated_fragments.len(), 1);
        assert_eq!(materialized.updated_fragments[0].id, 1);
        assert!(materialized.updated_fragments[0].deletion_file.is_none());

        let missing = DeletionArtifacts::new(
            vec![UpdatedDeletionFile {
                fragment_id: 999,
                deletion_file: None,
            }],
            Vec::new(),
        );
        let err = missing.into_applied_deletions(table.view()).unwrap_err();
        assert!(
            err.to_string().contains("absent from table version"),
            "unexpected error: {err}"
        );
    }
}

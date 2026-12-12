// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use lance_table::format::{DeletionFile, Fragment};
use lance_table::io::deletion::write_deletion_file;
use roaring::RoaringTreemap;

use crate::fragment::trusted_manifest_physical_rows;
use crate::io::deletion::inline_deletions_max_bytes;
use crate::{FileFragment, Table, TableView};

/// Fragment changes staged by [`apply_deletions`] in completion order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct AppliedDeletions {
    /// Fragments with updated deletion vectors.
    pub updated_fragments: Vec<Fragment>,
    /// IDs of fragments with no live rows left.
    pub removed_fragment_ids: Vec<u64>,
}

pub enum FragmentDeletion {
    Updated(Option<DeletionFile>),
    Removed,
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

    let max_bytes = inline_deletions_max_bytes(view.manifest)?;
    let deletion_file = write_deletion_file(
        &view.state.base,
        fragment_id,
        view.version_id(),
        deletion_vector,
        view.state.object_store.as_ref(),
        max_bytes,
    )
    .await?;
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
    let by_fragment: HashMap<u64, _> = row_addrs
        .bitmaps()
        .filter(|(_, offsets)| !offsets.is_empty())
        .map(|(id, offsets)| (u64::from(id), offsets))
        .collect();
    let mut applied = AppliedDeletions::default();
    if by_fragment.is_empty() {
        return Ok(applied);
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
            let outcome =
                write_fragment_deletions(view, fragment.id, physical_rows, &deletion_vector)
                    .await?;
            Ok::<_, Error>((fragment, outcome))
        })
    });
    let mut writes =
        stream::iter(writes).buffer_unordered(view.state.object_store.io_parallelism());
    while let Some((fragment, outcome)) = writes.try_next().await? {
        match outcome {
            FragmentDeletion::Updated(deletion_file) => {
                let mut updated = fragment.clone();
                updated.deletion_file = deletion_file;
                applied.updated_fragments.push(updated);
            }
            FragmentDeletion::Removed => applied.removed_fragment_ids.push(fragment.id),
        }
    }
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CommitBuilder;
    use crate::io::deletion::INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY;
    use crate::test_util::test_commit_table;
    use lance_core::utils::address::RowAddress;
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
}

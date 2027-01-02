// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Deletions of the fragments that hold a search's candidates.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::address::RowAddress;
use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps};
use lance_table::format::IndexMetadata;
use lance_table_runtime::caches::DeletionFileKey;
use roaring::RoaringBitmap;

use super::live_rows;
use crate::dataset::fragment::FileFragment;
use crate::{Dataset, Result};

/// The rows that index segments may return, as far as the deletion files read
/// so far tell.
///
/// Reading the deletion file of every fragment before a search ranks its rows
/// costs a request per fragment, but only a deletion among the nearest rows
/// changes the answer. A search can rank with [`Self::mask`] first, and ask
/// [`Self::are_live`] about the rows it found. If they are all live, the
/// complete mask would have selected them too. If not, the mask has learned
/// about at least one more deleted row, and the search repeats.
///
/// Rows are named by address.
pub struct CandidateDeletions {
    dataset: Arc<Dataset>,
    /// A fragment is `Full` until its rows have been checked, then it holds
    /// exactly its live rows.
    allowed: RowAddrTreeMap,
    unchecked: RoaringBitmap,
}

impl CandidateDeletions {
    /// `None` unless reading the deletion files of `num_candidates` rows saves
    /// a round trip over reading all that `segments` need: more files must be
    /// missing from the cache than there are candidates, and than are read at
    /// the same time.
    pub async fn try_new(
        dataset: Arc<Dataset>,
        segments: &[IndexMetadata],
        num_candidates: usize,
    ) -> Result<Option<Self>> {
        let mut covered = RoaringBitmap::new();
        for segment in segments {
            // Without a bitmap the mask cannot be restricted to the segment.
            let Some(fragments) = &segment.fragment_bitmap else {
                return Ok(None);
            };
            covered |= fragments;
        }
        let view = dataset.table_view();
        let live_ids = view.current_fragment_bitmap();
        if live_ids.len() != view.fragments().len() as u64 {
            // Old manifests can repeat ids, and only the complete mask knows which
            // descriptor counts.
            return Ok(None);
        }
        covered &= live_ids.as_ref();

        let covered_ids = covered.iter().collect::<Vec<_>>();
        let deletion_files = view
            .find_fragments(&covered_ids)
            .flatten()
            .filter_map(|fragment| Some((fragment.id, fragment.deletion_file.as_ref()?)))
            .filter(|(_, deletion_file)| !deletion_file.is_inline())
            .collect::<Vec<_>>();
        let enough_unread = num_candidates.max(dataset.table_state.storage.io_parallelism());
        let mut num_unread = 0;
        for (fragment_id, deletion_file) in deletion_files {
            let key =
                DeletionFileKey::try_new(fragment_id, deletion_file, &dataset.manifest.base_paths)?;
            if !dataset
                .table_state
                .metadata_cache
                .peek_resident_with_key(&key)
                .await
            {
                num_unread += 1;
                if num_unread > enough_unread {
                    let mut allowed = RowAddrTreeMap::new();
                    for fragment_id in &covered {
                        allowed.insert_fragment(fragment_id);
                    }
                    return Ok(Some(Self {
                        dataset: dataset.clone(),
                        allowed,
                        unchecked: covered,
                    }));
                }
            }
        }
        Ok(None)
    }

    /// The rows of `fragments` that are not known to be deleted.
    pub fn mask(&self, fragments: &RoaringBitmap) -> RowAddrMask {
        let mut allowed = self.allowed.clone();
        allowed.retain_fragments(fragments);
        RowAddrMask::from_allowed(allowed)
    }

    /// Whether all of `rows` are live. Reads the deletion files of their
    /// fragments, and removes the deleted rows of these from [`Self::mask`].
    pub async fn are_live(&mut self, rows: &[u64]) -> Result<bool> {
        let fragments = rows
            .iter()
            .map(|&row| RowAddress::from(row).fragment_id())
            .collect::<RoaringBitmap>()
            & &self.unchecked;
        let ids = fragments.iter().collect::<Vec<_>>();
        let metadata = self
            .dataset
            .table_view()
            .find_fragments(&ids)
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        let live_rows = stream::iter(metadata)
            .map(|metadata| {
                let fragment = FileFragment::new(self.dataset.clone(), metadata);
                async move {
                    let live_rows = live_rows(&fragment).await?;
                    Ok::<_, crate::Error>((fragment.id() as u32, live_rows))
                }
            })
            .buffer_unordered(self.dataset.table_state.storage.io_parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        for (id, live_rows) in live_rows {
            self.allowed.insert_bitmap(id, live_rows);
        }
        self.unchecked -= fragments;
        Ok(rows.iter().all(|&row| self.allowed.contains(row)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::RecordBatchIterator;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::deletions::INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY;
    use crate::index::DatasetIndexExt;

    const NUM_FRAGMENTS: usize = 12;

    /// A cold table with an index. The fourth of the ten rows of each fragment
    /// is deleted.
    async fn table_with_deletions(uri: &str) -> (Arc<Dataset>, Vec<IndexMetadata>) {
        let ids = (0..10 * NUM_FRAGMENTS as i32).collect::<Vec<_>>();
        let batch = arrow_array::record_batch!(("id", Int32, ids)).unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset.delete("id % 10 = 3").await.unwrap();

        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        let segments = dataset.load_indices().await.unwrap().to_vec();
        (Arc::new(dataset), segments)
    }

    fn row(fragment: u32, offset: u32) -> u64 {
        RowAddress::new_from_parts(fragment, offset).into()
    }

    #[tokio::test]
    async fn reads_only_the_deletions_of_the_rows_asked_about() {
        let dir = TempStrDir::default();
        let (dataset, segments) = table_with_deletions(dir.as_str()).await;
        let mut deletions = CandidateDeletions::try_new(dataset.clone(), &segments, 3)
            .await
            .unwrap()
            .unwrap();
        let storage = &dataset.table_state.storage;
        storage.io_stats_incremental();

        assert!(deletions.are_live(&[row(5, 2), row(7, 9)]).await.unwrap());
        assert_eq!(storage.io_stats_incremental().read_iops, 2);
        assert!(!deletions.are_live(&[row(5, 2), row(5, 3)]).await.unwrap());
        assert_eq!(storage.io_stats_incremental().read_iops, 0);
        assert!(!deletions.are_live(&[row(5, 4), row(8, 3)]).await.unwrap());
        assert_eq!(storage.io_stats_incremental().read_iops, 1);

        let mask = deletions.mask(&[1, 5, 7].into_iter().collect());
        assert!(mask.selected(row(5, 2)));
        assert!(!mask.selected(row(5, 3)), "known to be deleted");
        assert!(!mask.selected(row(5, 10)), "past the end of the fragment");
        assert!(mask.selected(row(1, 3)), "not checked yet");
        assert!(!mask.selected(row(2, 0)), "fragment of another segment");
    }

    #[tokio::test]
    async fn declines_when_it_saves_no_round_trip() {
        let dir = TempStrDir::default();
        let (dataset, mut segments) = table_with_deletions(dir.as_str()).await;
        let saves_reads = |segments: Vec<IndexMetadata>, num_candidates| {
            let dataset = dataset.clone();
            async move {
                CandidateDeletions::try_new(dataset, &segments, num_candidates)
                    .await
                    .unwrap()
                    .is_some()
            }
        };
        assert!(saves_reads(segments.clone(), NUM_FRAGMENTS - 1).await);
        assert!(!saves_reads(segments.clone(), NUM_FRAGMENTS).await);

        // Fragments that no segment covers do not count.
        let covered = segments[0].fragment_bitmap.replace((0..10).collect());
        assert!(saves_reads(segments.clone(), 9).await);
        assert!(!saves_reads(segments.clone(), 10).await);
        segments[0].fragment_bitmap = covered;

        let unknown_coverage = IndexMetadata {
            fragment_bitmap: None,
            ..segments[0].clone()
        };
        assert!(!saves_reads(vec![segments[0].clone(), unknown_coverage], 1).await);

        // Local storage reads 8 files at a time.
        for (num_cached, expected) in [(3, true), (4, false)] {
            for fragment in &dataset.get_fragments()[..num_cached] {
                fragment.get_deletion_vector().await.unwrap();
            }
            assert_eq!(saves_reads(segments.clone(), 1).await, expected);
        }
    }

    /// The manifest of a dataset can be replaced on its own, so the fragment ids
    /// kept with the dataset may be those of another version.
    #[tokio::test]
    async fn covers_the_fragments_of_the_current_manifest() {
        let dir = TempStrDir::default();
        let (dataset, mut segments) = table_with_deletions(dir.as_str()).await;
        let mut stale = Arc::unwrap_or_clone(dataset);
        let mut appended = stale.clone();
        let batch = arrow_array::record_batch!(("id", Int32, [120, 121])).unwrap();
        let schema = batch.schema();
        appended
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        stale.manifest = appended.manifest.clone();
        let last = NUM_FRAGMENTS as u32;
        segments[0].fragment_bitmap = Some((0..=last).collect());

        let mut deletions = CandidateDeletions::try_new(Arc::new(stale), &segments, 1)
            .await
            .unwrap()
            .unwrap();
        let mask = deletions.mask(&(0..=last).collect());
        assert!(mask.selected(row(last, 0)));
        assert!(deletions.are_live(&[row(last, 0)]).await.unwrap());
        assert!(!deletions.are_live(&[row(last, 2)]).await.unwrap());
    }

    #[tokio::test]
    async fn declines_when_fragment_ids_repeat() {
        let dir = TempStrDir::default();
        let (dataset, segments) = table_with_deletions(dir.as_str()).await;
        let mut dataset = Arc::unwrap_or_clone(dataset);
        let fragments = Arc::make_mut(&mut Arc::make_mut(&mut dataset.manifest).fragments);
        fragments.push(fragments[0].clone());
        let deletions = CandidateDeletions::try_new(Arc::new(dataset), &segments, 1)
            .await
            .unwrap();
        assert!(deletions.is_none());
    }

    #[tokio::test]
    async fn inline_deletions_need_no_read() {
        let dir = TempStrDir::default();
        let (dataset, segments) = table_with_deletions(dir.as_str()).await;
        let mut dataset = Arc::unwrap_or_clone(dataset);
        dataset
            .update_config([(INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY, "4096")])
            .await
            .unwrap();
        assert_eq!(dataset.inline_deletions().await.unwrap(), NUM_FRAGMENTS);

        let cold = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
        let deletions = CandidateDeletions::try_new(Arc::new(cold), &segments, 1)
            .await
            .unwrap();
        assert!(deletions.is_none());
    }
}

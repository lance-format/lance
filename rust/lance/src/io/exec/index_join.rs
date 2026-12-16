// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Validate row addresses returned by scalar index lookups.

use std::collections::HashMap;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance_core::{
    Result,
    utils::{address::RowAddress, deletion::DeletionVector},
};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use crate::Dataset;
use crate::datafusion::lookup_index::LookupIndex;
use crate::dataset::fragment::FileFragment;

/// Filters the row addresses an index reports, loading a fragment's deletion
/// vector and row count only once a lookup hits it, so a sparse merge reads
/// the state of the fragments it touches rather than of the whole table.
#[derive(Debug)]
struct AddressFilter {
    /// The live fragments the index covers. A hit anywhere else is dropped:
    /// live fragments outside coverage are matched through the uncovered map,
    /// and a segment can still hold entries for fragments retired since,
    /// which neither the table nor the coverage lists.
    trusted: RoaringBitmap,
    key: Arc<LookupIndex>,
}

impl AddressFilter {
    fn new(fragments: &FragmentStates, key: Arc<LookupIndex>) -> Self {
        let trusted = fragments
            .ids()
            .filter(|&id| key.coverage.contains(id))
            .collect();
        Self { trusted, key }
    }

    /// Keep the hits that name a live, covered, undeleted and not stale row.
    /// A hit past its fragment's end means the index and the table disagree:
    /// dropping it would turn its source row into an insert of a duplicate
    /// key, so `unknown_row` builds the error returned instead.
    async fn retain(
        &self,
        fragments: &FragmentStates,
        input_rows: Vec<u32>,
        rows: Vec<u64>,
        unknown_row: impl Fn(RowAddress, &str) -> lance_core::Error,
    ) -> Result<(Vec<u32>, Vec<u64>)> {
        let hit = rows
            .iter()
            .map(|&row| RowAddress::from(row).fragment_id())
            .filter(|&id| self.trusted.contains(id))
            .collect::<RoaringBitmap>();
        let loaded = fragments.rows(&hit).await?;
        let mut kept = (
            Vec::with_capacity(rows.len()),
            Vec::with_capacity(rows.len()),
        );
        for (input_row, row) in input_rows.into_iter().zip(rows) {
            let addr = RowAddress::from(row);
            let Some(fragment) = loaded.get(&addr.fragment_id()) else {
                continue;
            };
            let offset = addr.row_offset();
            if u64::from(offset) >= fragment.physical_rows {
                return Err(unknown_row(
                    addr,
                    &format!("fragment has {} rows", fragment.physical_rows),
                ));
            }
            let deleted = fragment
                .deletion_vector
                .as_ref()
                .is_some_and(|deletions| deletions.contains(offset));
            let stale = self
                .key
                .stale_rows
                .get(&addr.fragment_id())
                .is_some_and(|offsets| offsets.contains(offset));
            if !deleted && !stale {
                kept.0.push(input_row);
                kept.1.push(row);
            }
        }
        Ok(kept)
    }
}

/// What the join reads about a live fragment, loaded the first time a match
/// lands in it.
#[derive(Debug)]
struct FragmentStates {
    dataset: Arc<Dataset>,
    /// Fragment id to its position in `dataset.fragments()` and `slots`.
    positions: HashMap<u32, usize>,
    slots: Vec<FragmentSlot>,
}

#[derive(Debug, Default)]
struct FragmentSlot {
    rows: OnceCell<Arc<LoadedFragment>>,
}

#[derive(Debug)]
struct LoadedFragment {
    physical_rows: u64,
    deletion_vector: Option<Arc<DeletionVector>>,
}

impl FragmentStates {
    fn new(dataset: Arc<Dataset>) -> Self {
        let positions = dataset
            .fragments()
            .iter()
            .enumerate()
            .map(|(position, fragment)| (fragment.id as u32, position))
            .collect();
        let slots = std::iter::repeat_with(FragmentSlot::default)
            .take(dataset.fragments().len())
            .collect();
        Self {
            dataset,
            positions,
            slots,
        }
    }

    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.positions.keys().copied()
    }

    /// The fragment's metadata and cells.
    fn get(&self, position: usize) -> (&Fragment, &FragmentSlot) {
        (&self.dataset.fragments()[position], &self.slots[position])
    }

    /// The row count and deletions of each live fragment in `ids`.
    async fn rows(&self, ids: &RoaringBitmap) -> Result<HashMap<u32, Arc<LoadedFragment>>> {
        let has_writer_version = self.dataset.manifest.writer_version.is_some();
        let positions = ids
            .iter()
            .filter_map(|id| Some((id, *self.positions.get(&id)?)))
            .collect::<Vec<_>>();
        futures::stream::iter(positions)
            .map(|(id, position)| async move {
                let (fragment, slot) = self.get(position);
                let loaded = slot
                    .rows
                    .get_or_try_init(|| async {
                        let fragment = FileFragment::new(self.dataset.clone(), fragment.clone());
                        // Older writers could record a wrong physical row count.
                        let physical_rows =
                            match (has_writer_version, fragment.metadata().physical_rows) {
                                (true, Some(rows)) => rows as u64,
                                _ => fragment.physical_rows().await? as u64,
                            };
                        let deletion_vector = if fragment.metadata().deletion_file.is_some() {
                            fragment.get_deletion_vector().await?
                        } else {
                            None
                        };
                        Ok::<_, lance_core::Error>(Arc::new(LoadedFragment {
                            physical_rows,
                            deletion_vector,
                        }))
                    })
                    .await?;
                Ok::<_, lance_core::Error>((id, loaded.clone()))
            })
            .buffer_unordered(self.dataset.table_state.object_store.io_parallelism())
            .try_collect()
            .await
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Int64Type;
    use lance_datagen::array;

    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    use super::*;

    fn addr(fragment_id: u32, offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(fragment_id, offset))
    }

    /// A lookup index on `id` with the given coverage and stale rows.
    async fn lookup_index(
        dataset: &mut Dataset,
        coverage: RoaringBitmap,
        stale_rows: HashMap<u32, RoaringBitmap>,
    ) -> Arc<LookupIndex> {
        dataset
            .create_index(
                &["id"],
                lance_index::IndexType::BTree,
                None,
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let mut key =
            crate::datafusion::lookup_index::load_lookup_index(&Arc::new(dataset.clone()), "id")
                .await
                .unwrap()
                .unwrap();
        assert_eq!(key.column, "id");
        assert_eq!(key.index_name, "id_idx");
        assert_eq!(key.segments, 1);
        assert_eq!(
            key.coverage,
            dataset
                .fragments()
                .iter()
                .map(|f| f.id as u32)
                .collect::<RoaringBitmap>()
        );
        assert!(key.stale_rows.is_empty());
        assert!(
            key.index
                .lookup(
                    arrow_array::new_empty_array(&arrow_schema::DataType::Int64),
                    &lance_index::metrics::NoOpMetricsCollector
                )
                .is_ok()
        );
        assert!(key.measured_key_bytes.is_none_or(|width| width > 0.0));
        key.coverage = coverage;
        key.stale_rows = stale_rows;
        Arc::new(key)
    }

    #[tokio::test]
    async fn test_address_filter_keeps_only_live_covered_rows() {
        // Three fragments of 10 rows; fragment 1 is then deleted whole, and
        // row 3 of fragment 2 is deleted.
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(10))
            .await
            .unwrap();
        dataset
            .delete("id >= 10 AND id < 20 OR id = 23")
            .await
            .unwrap();
        assert_eq!(
            dataset.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        // Coverage pruned of the retired fragment 1, as publication leaves
        // it, though the index still holds that fragment's entries.
        let key = lookup_index(
            &mut dataset,
            RoaringBitmap::from_iter([0, 2]),
            HashMap::from([(0, RoaringBitmap::from_iter([4]))]),
        )
        .await;
        let fragments = FragmentStates::new(Arc::new(dataset));
        let filter = AddressFilter::new(&fragments, key);

        let rows = vec![
            addr(0, 1),
            addr(0, 4), // overlay-stale
            addr(1, 2), // retired fragment
            addr(2, 3), // deleted
            addr(2, 9),
            addr(5, 0), // never existed
        ];
        let input_rows = (0..rows.len() as u32).collect();
        let (input_rows, rows) = filter
            .retain(&fragments, input_rows, rows, |addr, reason| {
                panic!("unexpected unknown row {addr:?}: {reason}")
            })
            .await
            .unwrap();
        assert_eq!(input_rows, vec![0, 4]);
        assert_eq!(rows, vec![addr(0, 1), addr(2, 9)]);
        // Only the fragments hit, and trusted, were loaded.
        let mut loaded = fragments
            .positions
            .iter()
            .filter(|&(_, &position)| fragments.slots[position].rows.initialized())
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        loaded.sort_unstable();
        assert_eq!(loaded, vec![0, 2]);

        let err = filter
            .retain(&fragments, vec![0], vec![addr(0, 10)], |addr, reason| {
                lance_core::Error::internal(format!("{addr:?} {reason}"))
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("fragment has 10 rows"), "{err}");
    }
}

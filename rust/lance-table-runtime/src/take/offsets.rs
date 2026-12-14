// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};

use futures::{StreamExt, TryStreamExt};
use lance_core::utils::{
    address::RowAddress,
    deletion::{DeletionVector, OffsetMapper},
};
use lance_core::{Error, Result};
use lance_table::format::Fragment;
use lance_table::rowids::FragmentRowOffset;

use crate::fragment::trusted_manifest_physical_rows;
use crate::{FileFragment, Table, TableView};

async fn map_row_offsets_to_row_addresses<T, CountFut, DelFut>(
    fragments: impl IntoIterator<Item = T>,
    row_indices: &[u64],
    fragment_id: impl Fn(T) -> u32,
    mut count_rows: impl FnMut(T) -> CountFut,
    mut deletion_vector: impl FnMut(T) -> DelFut,
) -> Result<Vec<u64>>
where
    T: Copy,
    CountFut: Future<Output = Result<u64>>,
    DelFut: Future<Output = Result<Option<Arc<DeletionVector>>>>,
{
    if row_indices.is_empty() {
        return Ok(Vec::new());
    }

    let mut sorted_indices = (0..row_indices.len()).collect::<Vec<_>>();
    sorted_indices.sort_unstable_by_key(|&index| row_indices[index]);

    let mut fragments = fragments.into_iter();
    let mut fragment = fragments.next();
    let mut live_rows = match fragment {
        Some(fragment) => count_rows(fragment).await?,
        None => 0,
    };
    let mut offset_mapper = None;
    let mut is_mapper_loaded = false;
    let mut fragment_start = 0;

    let mut addresses = vec![RowAddress::TOMBSTONE_ROW; row_indices.len()];
    for index in sorted_indices {
        let offset = row_indices[index];
        while fragment.is_some() && offset >= fragment_start + live_rows {
            fragment_start += live_rows;
            fragment = fragments.next();
            live_rows = match fragment {
                Some(fragment) => count_rows(fragment).await?,
                None => 0,
            };
            offset_mapper = None;
            is_mapper_loaded = false;
        }
        let Some(fragment) = fragment else {
            break;
        };

        // Counts usually come from metadata. Only selected fragments need
        // deletion contents to translate logical offsets to physical addresses.
        if !is_mapper_loaded {
            offset_mapper = deletion_vector(fragment).await?.map(OffsetMapper::new);
            is_mapper_loaded = true;
        }

        let mut local_offset = (offset - fragment_start) as u32;
        if let Some(mapper) = &mut offset_mapper {
            local_offset = mapper.map_offset(local_offset);
        }
        addresses[index] = RowAddress::new_from_parts(fragment_id(fragment), local_offset).into();
    }

    Ok(addresses)
}

async fn view_fragment_live_rows(
    view: TableView<'_>,
    table_cache: &OnceLock<Arc<Table>>,
    fragment: &Fragment,
) -> Result<usize> {
    if let Some(live_rows) =
        trusted_manifest_physical_rows(view.manifest, fragment).and_then(|_| fragment.num_rows())
    {
        return Ok(live_rows);
    }
    let table = table_cache
        .get_or_init(|| Arc::new(view.to_table()))
        .clone();
    FileFragment::new(table, fragment.clone()).live_rows().await
}

impl TableView<'_> {
    pub(super) async fn row_offsets_to_row_addresses(
        &self,
        row_indices: &[u64],
    ) -> Result<Vec<u64>> {
        let view = *self;
        let table_cache = OnceLock::new();
        map_row_offsets_to_row_addresses(
            self.manifest.fragments.iter(),
            row_indices,
            |fragment| fragment.id as u32,
            |fragment| {
                let table_cache = &table_cache;
                async move { Ok(view_fragment_live_rows(view, table_cache, fragment).await? as u64) }
            },
            |fragment| async move {
                match fragment.deletion_file.as_ref() {
                    Some(deletion_file) => {
                        Ok(Some(view.read_deletion_file(fragment.id, deletion_file).await?))
                    }
                    None => Ok(None),
                }
            },
        )
        .await
    }

    pub(super) async fn fragment_row_offsets(&self) -> Result<HashMap<u32, FragmentRowOffset>> {
        let mut io_indices = Vec::new();
        for (idx, fragment) in self.manifest.fragments.iter().enumerate() {
            let can_skip_io = fragment.deletion_file.is_none()
                && trusted_manifest_physical_rows(self.manifest, fragment)
                    .and_then(|_| fragment.num_rows())
                    .is_some();
            if !can_skip_io {
                io_indices.push(idx);
            }
        }

        let view = *self;
        let table_cache = OnceLock::new();
        let mut loaded = HashMap::with_capacity(io_indices.len());
        if !io_indices.is_empty() {
            // Deletion reads can run concurrently, while cumulative offsets are
            // computed in manifest order below.
            let mut infos = futures::stream::iter(io_indices)
                .map(|idx| {
                    let fragment = &self.manifest.fragments[idx];
                    let table_cache = &table_cache;
                    async move {
                        let deletion_vector = match fragment.deletion_file.as_ref() {
                            Some(deletion_file) => {
                                Some(view.read_deletion_file(fragment.id, deletion_file).await?)
                            }
                            None => None,
                        };
                        let num_rows = view_fragment_live_rows(view, table_cache, fragment).await?;
                        Ok::<_, Error>((idx, deletion_vector, num_rows))
                    }
                })
                .buffer_unordered(self.state.object_store.io_parallelism());
            while let Some((idx, deletion_vector, num_rows)) = infos.try_next().await? {
                loaded.insert(idx, (deletion_vector, num_rows));
            }
        }

        let mut offsets = HashMap::with_capacity(self.manifest.fragments.len());
        let mut row_offset = 0;
        for (idx, fragment) in self.manifest.fragments.iter().enumerate() {
            let (deletion_vector, num_rows) = match loaded.remove(&idx) {
                Some(entry) => entry,
                None => (None, fragment.num_rows().unwrap_or_default()),
            };
            offsets.insert(
                fragment.id as u32,
                FragmentRowOffset {
                    row_offset,
                    deletion_vector,
                },
            );
            row_offset += num_rows as u64;
        }
        Ok(offsets)
    }
}

/// Convert logical row offsets into physical row addresses, in input order.
///
/// Offsets are zero-based across the supplied fragments in their given order.
/// Deletions do not count toward an offset. An offset at or beyond the end of
/// the live rows is mapped to [`RowAddress::TOMBSTONE_ROW`].
pub async fn row_offsets_to_row_addresses<'a>(
    fragments: impl IntoIterator<Item = &'a FileFragment>,
    row_indices: &[u64],
) -> Result<Vec<u64>> {
    map_row_offsets_to_row_addresses(
        fragments,
        row_indices,
        |fragment| fragment.id() as u32,
        |fragment| async move { Ok(fragment.count_rows().await? as u64) },
        |fragment| fragment.get_deletion_vector(),
    )
    .await
}

impl Table {
    /// Load the starting logical offsets and deletion vectors for this snapshot.
    #[doc(hidden)]
    pub async fn fragment_row_offsets(&self) -> Result<HashMap<u32, FragmentRowOffset>> {
        self.view().fragment_row_offsets().await
    }
}

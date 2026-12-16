// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use lance_core::Result;
use lance_core::utils::{
    address::RowAddress,
    deletion::{DeletionVector, OffsetMapper},
};
use lance_table::format::Fragment;
use lance_table::rowids::FragmentRowOffset;

use crate::fragment::{FragmentReadContext, trusted_manifest_physical_rows};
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
    ctx: &FragmentReadContext,
    manifest: &lance_table::format::Manifest,
    fragment: &Fragment,
) -> Result<usize> {
    if let Some(live_rows) =
        trusted_manifest_physical_rows(manifest, fragment).and_then(|_| fragment.num_rows())
    {
        return Ok(live_rows);
    }
    ctx.live_rows(fragment).await
}

impl TableView<'_> {
    pub(super) async fn row_offsets_to_row_addresses(
        &self,
        row_indices: &[u64],
    ) -> Result<Vec<u64>> {
        let view = *self;
        let ctx = self.read_context();
        map_row_offsets_to_row_addresses(
            self.manifest.fragments.iter(),
            row_indices,
            |fragment| fragment.id as u32,
            |fragment| {
                let ctx = &ctx;
                async move { Ok(view_fragment_live_rows(ctx, view.manifest, fragment).await? as u64) }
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
        self.read_context()
            .fragment_row_offsets(&self.manifest.fragments)
            .await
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

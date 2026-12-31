// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::UInt64Array;
use futures::future::Either;
use futures::{Stream, StreamExt, TryStreamExt, pin_mut, stream};
use lance_core::utils::{
    address::RowAddress,
    deletion::{DeletionVector, OffsetMapper},
};
use lance_core::{Error, Result};
use lance_table::format::{Fragment, Manifest};
use lance_table::rowids::{FragmentRowOffset, compute_row_offset_array};
use roaring::RoaringBitmap;

use crate::fragment::FragmentReadContext;
use crate::{FileFragment, Table, TableView};

struct FragmentOffsets<'a> {
    fragment: &'a Fragment,
    ctx: &'a FragmentReadContext,
    start: u64,
    positions: Range<usize>,
    loaded_deletions: Option<Arc<DeletionVector>>,
}

fn load_offset_groups<'a, 'b>(
    fragments: impl Iterator<Item = (&'a Fragment, &'a FragmentReadContext)> + 'b,
    row_indices: &'b [u64],
    sorted_positions: &'b [usize],
    io_parallelism: usize,
) -> impl Stream<Item = Result<FragmentOffsets<'a>>> + 'b
where
    'a: 'b,
{
    // Discover groups when the buffer has room so a deletion read for an
    // unknown count shares the concurrency limit with selected groups.
    let groups = stream::try_unfold(
        (fragments, 0, 0u64),
        move |(mut fragments, first_position, mut start)| async move {
            let remaining = &sorted_positions[first_position..];
            while !remaining.is_empty() {
                let Some((fragment, ctx)) = fragments.next() else {
                    break;
                };
                let (live_rows, loaded_deletions) = match ctx
                    .trusted_physical_rows(fragment)
                    .and_then(|_| fragment.num_rows())
                {
                    Some(live_rows) => (live_rows, None),
                    None => ctx.live_rows_with_deletions(fragment).await?,
                };
                let end = start + live_rows as u64;
                let group_len = remaining
                    .iter()
                    .take_while(|&&position| row_indices[position] < end)
                    .count();
                if group_len > 0 {
                    let next_position = first_position + group_len;
                    let group = FragmentOffsets {
                        fragment,
                        ctx,
                        start,
                        positions: first_position..next_position,
                        loaded_deletions,
                    };
                    return Ok(Some((group, (fragments, next_position, end))));
                }
                start = end;
            }
            Result::Ok(None)
        },
    );
    let load_deletions = |group: Result<FragmentOffsets<'a>>| async move {
        let mut group = group?;
        if group.loaded_deletions.is_none() {
            group.loaded_deletions = group.ctx.get_deletion_vector(group.fragment).await?;
        }
        Ok(group)
    };
    if io_parallelism == 1 {
        Either::Left(groups.then(load_deletions))
    } else {
        Either::Right(groups.map(load_deletions).buffered(io_parallelism))
    }
}

async fn map_row_offsets_to_row_addresses<'a>(
    fragments: impl IntoIterator<Item = (&'a Fragment, &'a FragmentReadContext)>,
    row_indices: &[u64],
    io_parallelism: usize,
) -> Result<Vec<u64>> {
    if row_indices.is_empty() {
        return Ok(Vec::new());
    }

    let mut sorted_positions = (0..row_indices.len()).collect::<Vec<_>>();
    sorted_positions.sort_unstable_by_key(|&position| row_indices[position]);
    let results = load_offset_groups(
        fragments.into_iter(),
        row_indices,
        &sorted_positions,
        io_parallelism,
    );
    pin_mut!(results);

    let mut addresses = vec![RowAddress::TOMBSTONE_ROW; row_indices.len()];
    while let Some(result) = results.next().await {
        let group = result?;
        let fragment_id = group.fragment.id as u32;
        let mut mapper = group.loaded_deletions.map(OffsetMapper::new);
        for &position in &sorted_positions[group.positions] {
            let mut offset = (row_indices[position] - group.start) as u32;
            if let Some(mapper) = &mut mapper {
                offset = mapper.map_offset(offset);
            }
            addresses[position] = RowAddress::new_from_parts(fragment_id, offset).into();
        }
    }

    Ok(addresses)
}

/// Translate successive batches of live addresses from one snapshot.
#[doc(hidden)]
pub struct RowOffsetLookup {
    ctx: FragmentReadContext,
    manifest: Arc<Manifest>,
    offsets: HashMap<u32, FragmentRowOffset>,
    // Fragments whose starting offsets are known but whose deletions are not.
    pending: RoaringBitmap,
}

impl RowOffsetLookup {
    /// Compute dataset offsets, loading deletion vectors as fragments first appear.
    pub async fn compute(&mut self, addresses: &UInt64Array) -> Result<UInt64Array> {
        if addresses.values().is_empty() || (!self.offsets.is_empty() && self.pending.is_empty()) {
            return compute_row_offset_array(addresses, &self.offsets);
        }
        let mut ids = addresses
            .iter()
            .flatten()
            .map(|addr| RowAddress::from(addr).fragment_id())
            .collect::<RoaringBitmap>();
        if self.offsets.is_empty() {
            let fragments = &self.manifest.fragments;
            self.offsets = self
                .ctx
                .fragment_row_offsets_for(fragments, Some(&ids))
                .await?;
            self.pending = fragments
                .iter()
                .filter(|f| f.deletion_file.is_some())
                .map(|f| f.id as u32)
                .filter(|id| self.offsets[id].deletion_vector.is_none())
                .collect();
        } else {
            // Reuse the prefix sums when later batches introduce new fragments.
            ids &= &self.pending;
            if ids.is_empty() {
                return compute_row_offset_array(addresses, &self.offsets);
            }
            let ctx = &self.ctx;
            let manifest = &self.manifest;
            let mut reads = stream::iter(ids)
                .map(|id| async move {
                    let fragment =
                        manifest
                            .find_present_fragment(u64::from(id))
                            .ok_or_else(|| {
                                Error::internal(format!("Missing fragment {id} for row offset"))
                            })?;
                    let vector = ctx.get_deletion_vector(fragment).await?.ok_or_else(|| {
                        Error::internal(format!("Missing deletion vector for fragment {id}"))
                    })?;
                    Ok::<_, Error>((id, vector))
                })
                .buffer_unordered(ctx.storage().storage.io_parallelism());
            while let Some((id, vector)) = reads.try_next().await? {
                let offset = self.offsets.get_mut(&id).ok_or_else(|| {
                    Error::internal(format!("Missing starting offset for fragment {id}"))
                })?;
                offset.deletion_vector = Some(vector);
                self.pending.remove(id);
            }
        }
        compute_row_offset_array(addresses, &self.offsets)
    }
}

impl TableView<'_> {
    /// Start a lazy offset lookup for one stream of row addresses.
    #[doc(hidden)]
    pub fn row_offset_lookup(&self) -> RowOffsetLookup {
        RowOffsetLookup {
            ctx: self.read_context(),
            manifest: self.manifest.clone(),
            offsets: HashMap::new(),
            pending: RoaringBitmap::new(),
        }
    }

    pub(super) async fn row_offsets_to_row_addresses(
        &self,
        row_indices: &[u64],
        io_parallelism: usize,
    ) -> Result<Vec<u64>> {
        let ctx = self.read_context();
        let fragments = self.load_all_fragments().await?;
        map_row_offsets_to_row_addresses(
            fragments.iter().zip(std::iter::repeat(&ctx)),
            row_indices,
            io_parallelism,
        )
        .await
    }

    /// Load offsets for every fragment; when given, only `fragment_ids` need deletion vectors.
    pub(super) async fn fragment_row_offsets(
        &self,
        fragment_ids: Option<&RoaringBitmap>,
    ) -> Result<HashMap<u32, FragmentRowOffset>> {
        let fragments = self.load_all_fragments().await?;
        self.read_context()
            .fragment_row_offsets_for(&fragments, fragment_ids)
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
    if row_indices.is_empty() {
        return Ok(Vec::new());
    }
    let mut fragments = fragments.into_iter().peekable();
    let Some(first) = fragments.peek() else {
        return Ok(vec![RowAddress::TOMBSTONE_ROW; row_indices.len()]);
    };
    let io_parallelism = first.table().state.storage.io_parallelism();

    map_row_offsets_to_row_addresses(
        fragments.map(fragment_with_context),
        row_indices,
        io_parallelism,
    )
    .await
}

fn fragment_with_context(fragment: &FileFragment) -> (&Fragment, &FragmentReadContext) {
    (fragment.metadata(), fragment.read_context())
}

impl Table {
    /// Load the starting logical offsets and deletion vectors for this snapshot.
    #[doc(hidden)]
    pub async fn fragment_row_offsets(&self) -> Result<HashMap<u32, FragmentRowOffset>> {
        self.view().fragment_row_offsets(None).await
    }
}

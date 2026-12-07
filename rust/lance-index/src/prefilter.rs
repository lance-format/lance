// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use async_trait::async_trait;
use lance_core::{Error, Result};
use lance_select::{PreparedRowAddrMask, RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use roaring::RoaringBitmap;

/// The number of addressable physical rows in a fragment of this snapshot.
#[async_trait]
pub trait FragmentRowCounts: Send + Sync {
    /// Resolve a count from fragment metadata, consulting the data file if needed.
    async fn physical_row_count(&self, fragment: u32) -> Result<usize>;
}

/// Rows owned by an index segment, in the domain of the segment's postings.
#[derive(Clone)]
pub struct SegmentSearchMask {
    allowed: Arc<RowAddrMask>,
    fragment_rows: Option<Arc<dyn FragmentRowCounts>>,
}

impl SegmentSearchMask {
    /// Restrict postings to an explicit set of row identifiers.
    pub fn from_rows(allowed: Arc<RowAddrMask>) -> Self {
        Self {
            allowed,
            fragment_rows: None,
        }
    }

    /// Restrict physical addresses by fragment without enumerating their rows.
    pub fn from_fragments(fragments: &RoaringBitmap, counts: Arc<dyn FragmentRowCounts>) -> Self {
        let mut allowed = RowAddrTreeMap::new();
        for fragment in fragments {
            allowed.insert_fragment(fragment);
        }
        Self {
            allowed: Arc::new(RowAddrMask::from_allowed(allowed)),
            fragment_rows: Some(counts),
        }
    }

    /// The ownership mask used to prune segments before searching.
    pub fn allowed_rows(&self) -> &Arc<RowAddrMask> {
        &self.allowed
    }

    /// Apply a query filter to this segment. A partial block inside an owned
    /// fragment only needs a complement up to its physical row count.
    pub async fn restrict(&self, mask: Arc<RowAddrMask>) -> Result<Arc<RowAddrMask>> {
        if mask.is_select_all() {
            return Ok(self.allowed.clone());
        }
        let (Some(counts), Some(blocked)) = (&self.fragment_rows, mask.block_list()) else {
            return Ok(Arc::new(self.allowed.intersect_ref(&mask)));
        };
        let owned = self
            .allowed
            .allow_list()
            .expect("fragment ownership is an allow list");
        if owned.is_disjoint(blocked) {
            return Ok(self.allowed.clone());
        }
        let mut selected = RowAddrTreeMap::new();
        for (&fragment, _) in owned.iter() {
            match blocked.get(&fragment) {
                None => selected.insert_fragment(fragment),
                Some(RowAddrSelection::Full) => {}
                Some(RowAddrSelection::Partial(offsets)) if offsets.is_empty() => {
                    selected.insert_fragment(fragment);
                }
                Some(RowAddrSelection::Partial(offsets)) => {
                    let count = counts.physical_row_count(fragment).await?;
                    let Some(last) = count.checked_sub(1) else {
                        continue;
                    };
                    let last = u32::try_from(last).map_err(|_| Error::invalid_input(format!(
                        "fragment {fragment} has {count} rows, exceeding the physical address range"
                    )))?;
                    let mut remaining = RoaringBitmap::new();
                    remaining.insert_range(0..=last);
                    remaining -= offsets;
                    if !remaining.is_empty() {
                        selected.insert_bitmap(fragment, remaining);
                    }
                }
            }
        }
        Ok(Arc::new(RowAddrMask::from_allowed(selected)))
    }
}

/// A trait to be implemented by anything supplying a prefilter row addr mask
///
/// This trait is for internal use only and has no stability guarantees.
#[async_trait]
pub trait FilterLoader: Send + 'static {
    /// The mask is shared so that a loader which already holds one behind an
    /// `Arc` (a cached mask, say) hands it out without a copy.
    async fn load(self: Box<Self>) -> Result<Arc<RowAddrMask>>;
}

/// Filter out row ids that we know are not relevant to the query.
///
/// This could be both rows that are deleted or a prefilter
/// that should be applied to the search
///
/// <section class="warning">
/// Internal use only. No API stability guarantees.
/// </section>
#[async_trait]
pub trait PreFilter: Send + Sync {
    /// Waits for the prefilter to be fully loaded
    ///
    /// The prefilter loads in the background while the rest of the index
    /// search is running.  When you are ready to use the prefilter you
    /// must first call this method to ensure it is fully loaded.  This
    /// allows `filter_row_ids` to be a synchronous method.
    async fn wait_for_ready(&self) -> Result<()>;

    /// If the filter is empty.
    fn is_empty(&self) -> bool;

    /// Whether partition-local row coverage is needed to determine if this filter
    /// can be replaced by [`NoFilter`].
    ///
    /// Most filters cannot make this proof and must not make an IVF search
    /// enumerate a partition's row addresses just to call [`Self::is_empty_for`].
    fn needs_partition_row_ids(&self) -> bool {
        false
    }

    /// Whether this filter selects every row in a known partition.
    ///
    /// Callers must first call [`Self::wait_for_ready`]. Implementations that
    /// cannot prove partition-local emptiness fall back to the global answer.
    fn is_empty_for(&self, _rows: &RowAddrTreeMap) -> bool {
        self.is_empty()
    }

    /// Get the row addr mask for this prefilter
    ///
    /// This method must be called after `wait_for_ready`
    fn mask(&self) -> Arc<RowAddrMask>;

    /// Whether the loaded filter proves that no row at all can pass it.
    ///
    /// This is the opposite end of the scale from [`Self::is_empty`], which
    /// says the filter restricts nothing. It is true only once the mask is
    /// known to be an empty allow list, so it must be read after
    /// `wait_for_ready`; before that, and for a block list of any size, it
    /// is false. Index searches use it to skip candidate scoring for a
    /// segment whose own mask selects nothing, so implementations answer
    /// from their stored mask without scanning it.
    fn selects_nothing(&self) -> bool {
        false
    }

    /// Optional exact membership view of this query's immutable final mask.
    /// Call after [`Self::wait_for_ready`]. Custom filters retain the original path.
    ///
    /// ```
    /// # use lance_index::prefilter::PreFilter;
    /// # async fn example(filter: &dyn PreFilter) -> lance_core::Result<()> {
    /// filter.wait_for_ready().await?;
    /// if let Some(view) = filter.prepared_mask() { let _ = view.selected(1); }
    /// # Ok(())
    /// # }
    /// ```
    fn prepared_mask(&self) -> Option<Arc<PreparedRowAddrMask>> {
        None
    }

    /// Whether [`Self::filter_row_ids`] and [`Self::filter_row_offsets_into`]
    /// both select exactly the members of [`Self::mask`].
    ///
    /// Call after [`Self::wait_for_ready`]. Both methods must preserve the input
    /// order and duplicate rows without applying additional restrictions.
    /// The default keeps the existing selection methods for custom filters and
    /// ownership wrappers that have not established this equivalence.
    ///
    /// ```
    /// # use lance_index::prefilter::PreFilter;
    /// # async fn example(filter: &dyn PreFilter) -> lance_core::Result<()> {
    /// filter.wait_for_ready().await?;
    /// if filter.is_mask_equivalent() {
    ///     let rows = [1_u64, 1, 5];
    ///     assert_eq!(filter.mask().selected_indices(rows.iter()),
    ///         filter.filter_row_ids(Box::new(rows.iter())));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    fn is_mask_equivalent(&self) -> bool {
        false
    }

    /// Whether the mask carries no query filter, only deleted rows and index
    /// coverage. Such a mask passes nearly every row, so a search can check it
    /// on its candidates instead of on every row of a partition.
    fn deletions_only(&self) -> bool {
        false
    }

    /// Check whether a slice of row ids should be included in a query.
    ///
    /// Returns a vector of indices into the input slice that should be included,
    /// also known as a selection vector.
    ///
    /// This method must be called after `wait_for_ready`
    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64>;

    /// Fill `out` with selected offsets, clearing its previous contents.
    ///
    /// Call after [`Self::wait_for_ready`] with fewer than `u32::MAX` rows.
    /// Implementations can reuse query-local lookup state across partitions.
    fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
        self.mask().selected_offsets_into(row_ids.iter(), out);
    }
}

/// Estimates the share of a partition's `len` rows that `mask` blocks from
/// `samples` of them. The offsets are hashed so that deletions in a regular
/// pattern do not line up with the sample.
pub fn sample_blocked_share(
    mask: &RowAddrMask,
    len: usize,
    samples: usize,
    row_id: impl Fn(u32) -> u64,
) -> f64 {
    let samples = samples.min(len);
    if samples == 0 {
        return 0.0;
    }
    let blocked = (0..samples as u64)
        .filter(|sample| {
            let offset = (sample.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % len as u64;
            !mask.selected(row_id(offset as u32))
        })
        .count();
    blocked as f64 / samples as f64
}

/// A prefilter that does nothing
pub struct NoFilter;

#[async_trait]
impl PreFilter for NoFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        true
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(RowAddrMask::all_rows())
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        row_ids.enumerate().map(|(i, _)| i as u64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::utils::address::RowAddress;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn segment_mask_bounds_only_sparse_exclusions_in_owned_fragments() {
        struct Counts(AtomicUsize);

        #[async_trait]
        impl FragmentRowCounts for Counts {
            async fn physical_row_count(&self, fragment: u32) -> Result<usize> {
                assert_eq!(fragment, 7);
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(2)
            }
        }

        let counts = Arc::new(Counts(AtomicUsize::new(0)));
        let ownership =
            SegmentSearchMask::from_fragments(&RoaringBitmap::from_iter([3, 7, 9]), counts.clone());
        let address = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
        let unrestricted = ownership
            .restrict(Arc::new(RowAddrMask::all_rows()))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&unrestricted, ownership.allowed_rows()));
        let positive =
            RowAddrMask::from_allowed([address(7, 1), address(8, 0)].into_iter().collect());
        let positive = ownership.restrict(Arc::new(positive)).await.unwrap();
        assert!(positive.selected(address(7, 1)));
        assert!(!positive.selected(address(8, 0)));
        let outside = RowAddrMask::from_block([address(8, 0)].into_iter().collect());
        let outside = ownership.restrict(Arc::new(outside)).await.unwrap();
        assert!(Arc::ptr_eq(&outside, ownership.allowed_rows()));
        assert_eq!(counts.0.load(Ordering::Relaxed), 0);

        let mut blocked = RowAddrTreeMap::from_iter([address(7, 1), address(8, 0)]);
        blocked.insert_bitmap(3, RoaringBitmap::new());
        blocked.insert_fragment(9);
        let filtered = ownership
            .restrict(Arc::new(RowAddrMask::from_block(blocked)))
            .await
            .unwrap();
        let selected = filtered.allow_list().unwrap();
        assert!(matches!(selected.get(&3), Some(RowAddrSelection::Full)));
        assert_eq!(
            selected.get_fragment_bitmap(7),
            Some(&RoaringBitmap::from_iter([0]))
        );
        assert!(selected.get(&8).is_none());
        assert!(selected.get(&9).is_none());
        assert_eq!(counts.0.load(Ordering::Relaxed), 1);
    }
}

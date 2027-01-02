// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory, low-allocation builder for canonical [`RowAddrTreeMap`] postings.
//!
//! Building a [`RowAddrTreeMap`] via repeated [`RowAddrTreeMap::insert`] calls pays
//! per-element `BTreeMap` lookups, container binary searches, array shifts on
//! out-of-order inputs, and repeated `Vec<u16>` geometric resizes (`0 → 4 → 8 → … → 4096`)
//! inside every Roaring container — even when inputs arrive sorted, because
//! `roaring::RoaringBitmap::from_sorted_iter` still grows each array container from
//! capacity zero.
//!
//! [`RowAddrTreeMapBuilder`] stages incoming row addresses in a bounded, reusable
//! buffer (`DEFAULT_CHUNK_CAPACITY` = 65,536 addresses = 512 KiB):
//!
//! * **Fast path (runs `<= chunk_capacity`)**: sorts/deduplicates in place only when
//!   out-of-order or duplicate addresses are observed, indexes fragment/container runs
//!   into reusable metadata buffers, and writes canonical `RowAddrTreeMap` + Roaring
//!   bytes directly to any [`std::io::Write`] sink with zero per-key heap allocations.
//! * **Spill path (runs `> chunk_capacity`)**: flushes each sorted chunk into a
//!   compact per-fragment container map that pre-sizes new array containers exactly
//!   (`Vec::with_capacity`) and constructs `> 4096`-element bitmap containers directly
//!   without going through `Array` resizes, bounding transient staging memory even for
//!   multi-million-row runs.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::io::{Read, Write};

use byteorder::{LittleEndian, WriteBytesExt};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use crate::mask::RowAddrTreeMap;

/// Default bounded staging capacity per builder (65,536 × 8 B = 512 KiB).
pub const DEFAULT_CHUNK_CAPACITY: usize = 65_536;

/// Canonical Roaring array-container cardinality ceiling (`<= 4096` stays `Array`,
/// `> 4096` is stored as a `Bitmap` container).
const ROARING_ARRAY_LIMIT: usize = 4096;
/// Number of `u64` words in a 65,536-bit Roaring bitmap container.
const ROARING_BITMAP_WORDS: usize = 1024;
/// Byte size of a serialized Roaring bitmap container (`1024 * 8`).
const ROARING_BITMAP_BYTES: usize = ROARING_BITMAP_WORDS * 8;
/// Standard Roaring format cookie when no run containers are present.
const ROARING_SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
/// Fixed header bytes for a non-run Roaring bitmap (`u32 cookie + u32 size`).
const ROARING_HEADER_FIXED_BYTES: usize = 8;
/// Per-container metadata bytes (`u16 key + u16 card_minus_1 + u32 offset`).
const ROARING_CONTAINER_META_BYTES: usize = 8;

#[inline]
const fn container_payload_bytes(cardinality: usize) -> usize {
    if cardinality <= ROARING_ARRAY_LIMIT {
        cardinality * 2
    } else {
        ROARING_BITMAP_BYTES
    }
}

#[inline]
const fn roaring_header_bytes(num_containers: usize) -> usize {
    ROARING_HEADER_FIXED_BYTES + num_containers * ROARING_CONTAINER_META_BYTES
}

enum PostingContainer {
    /// Strictly ascending, deduplicated 16-bit offsets (`1 <= len <= 4096`).
    Array(Vec<u16>),
    /// 65,536-bit bitset (`4097 <= len <= 65536`, `len == popcount(bits)`).
    Bitmap {
        len: u32,
        bits: Box<[u64; ROARING_BITMAP_WORDS]>,
    },
}

impl PostingContainer {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Array(values) => values.len(),
            Self::Bitmap { len, .. } => *len as usize,
        }
    }

    #[inline]
    fn payload_bytes(&self) -> usize {
        match self {
            Self::Array(values) => values.len() * 2,
            Self::Bitmap { .. } => ROARING_BITMAP_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ContainerRun {
    key: u16,
    start: u32,
    end: u32,
}

#[derive(Clone, Copy, Debug)]
struct FragmentRun {
    frag_id: u32,
    containers_start: u32,
    containers_end: u32,
    roaring_bytes: u32,
}

/// Reusable, bounded-memory builder for a single [`RowAddrTreeMap`] posting.
pub struct RowAddrTreeMapBuilder {
    staging: Vec<u64>,
    chunk_capacity: usize,
    /// `true` iff `staging` is currently strictly ascending (no duplicates).
    staging_strictly_sorted: bool,
    /// Spilled `(frag_id << 16) | container_key` -> container, populated only
    /// when a posting exceeds `chunk_capacity` rows. Storing a single flat
    /// `BTreeMap<u64, PostingContainer>` avoids allocating one inner `BTreeMap`
    /// leaf node per fragment on sparse multi-fragment postings while preserving
    /// canonical `(frag_id, container_key)` ascending order.
    spilled: BTreeMap<u64, PostingContainer>,
    /// Exact O(1)-tracked heap bytes owned by `PostingContainer` payloads inside `spilled`.
    spilled_payload_bytes: usize,
    /// Reusable scratch for in-place sorted set union of two `Array` containers.
    merge_scratch: Vec<u16>,
    /// Reusable run metadata for the unspilled fast path.
    fragment_runs: Vec<FragmentRun>,
    container_runs: Vec<ContainerRun>,
}

impl Default for RowAddrTreeMapBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl RowAddrTreeMapBuilder {
    /// Create a builder with [`DEFAULT_CHUNK_CAPACITY`] (65,536 rows / 512 KiB).
    pub fn new() -> Self {
        Self::with_chunk_capacity(DEFAULT_CHUNK_CAPACITY)
    }

    /// Create a builder with an explicit staging chunk limit (clamped to `1..=u32::MAX`).
    pub fn with_chunk_capacity(chunk_capacity: usize) -> Self {
        let chunk_capacity = chunk_capacity.clamp(1, u32::MAX as usize);
        Self {
            staging: Vec::new(),
            chunk_capacity,
            staging_strictly_sorted: true,
            spilled: BTreeMap::new(),
            spilled_payload_bytes: 0,
            merge_scratch: Vec::new(),
            fragment_runs: Vec::new(),
            container_runs: Vec::new(),
        }
    }

    /// Whether no row addresses have been added since construction or the last [`Self::clear`].
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.staging.is_empty() && self.spilled.is_empty()
    }

    /// Reset the builder for the next key while retaining bounded scratch allocations.
    pub fn clear(&mut self) {
        self.staging.clear();
        self.staging_strictly_sorted = true;
        self.spilled.clear();
        self.spilled_payload_bytes = 0;
        self.merge_scratch.clear();
        self.fragment_runs.clear();
        self.container_runs.clear();
    }

    /// Add a single row address.
    #[inline]
    pub fn push(&mut self, row_addr: u64) {
        if let Some(&last) = self.staging.last() {
            if row_addr == last {
                return;
            }
            if self.staging.len() == self.chunk_capacity {
                self.spill_staging();
            } else if row_addr < last {
                self.staging_strictly_sorted = false;
            }
        }
        self.reserve_staging(1);
        self.staging.push(row_addr);
    }

    /// Add a contiguous slice of row addresses.
    pub fn extend_from_slice(&mut self, mut row_addrs: &[u64]) {
        while !row_addrs.is_empty() {
            if self.staging.len() == self.chunk_capacity {
                self.spill_staging();
            }
            let space = self.chunk_capacity - self.staging.len();
            let take = row_addrs.len().min(space);
            let chunk = &row_addrs[..take];
            if self.staging_strictly_sorted {
                let mut prev = self.staging.last().copied();
                for &addr in chunk {
                    if let Some(p) = prev
                        && addr <= p
                    {
                        self.staging_strictly_sorted = false;
                        break;
                    }
                    prev = Some(addr);
                }
            }
            self.reserve_staging(take);
            self.staging.extend_from_slice(chunk);
            row_addrs = &row_addrs[take..];
        }
    }

    /// Grow `self.staging` geometrically on demand while clamping growth to
    /// `self.chunk_capacity`, preventing a trailing append from doubling the
    /// retained buffer beyond the bounded chunk limit.
    #[inline]
    fn reserve_staging(&mut self, additional: usize) {
        let needed = self.staging.len() + additional;
        if needed > self.staging.capacity() {
            let doubled = self.staging.capacity().saturating_mul(2).max(4);
            let target = doubled.max(needed).min(self.chunk_capacity);
            self.staging.reserve_exact(target - self.staging.len());
        }
    }

    /// Finalize staged addresses and return a read-only view ready for canonical
    /// serialization or [`RowAddrTreeMap`] materialization.
    ///
    /// While the returned [`PreparedRowAddrTreeMap`] is alive, no further pushes can
    /// occur. Call [`Self::clear`] (or [`PreparedRowAddrTreeMap::into_tree_map`])
    /// before reusing the builder for another key.
    pub fn prepare(&mut self) -> PreparedRowAddrTreeMap<'_> {
        self.fragment_runs.clear();
        self.container_runs.clear();

        let (serialized_size, spilled_fragments) = if self.spilled.is_empty() {
            self.prepare_staging();
            (self.index_unspilled_runs(), 0)
        } else {
            if !self.staging.is_empty() {
                self.spill_staging();
            }
            spilled_serialized_size_and_fragments(&self.spilled)
        };

        PreparedRowAddrTreeMap {
            builder: self,
            serialized_size,
            spilled_fragments,
        }
    }

    fn prepare_staging(&mut self) {
        if !self.staging_strictly_sorted {
            self.staging.sort_unstable();
            self.staging.dedup();
            self.staging_strictly_sorted = true;
        }
    }

    fn spill_staging(&mut self) {
        if self.staging.is_empty() {
            return;
        }
        self.prepare_staging();
        let len = self.staging.len();
        let mut idx = 0;
        while idx < len {
            let first = self.staging[idx];
            let prefix = first >> 16;
            let mut end = idx + 1;
            while end < len && (self.staging[end] >> 16) == prefix {
                end += 1;
            }
            merge_sorted_container_run(
                &mut self.spilled,
                prefix,
                &self.staging[idx..end],
                &mut self.merge_scratch,
                &mut self.spilled_payload_bytes,
            );
            idx = end;
        }
        self.staging.clear();
        self.staging_strictly_sorted = true;
    }

    /// Single-pass indexing of strictly ascending `self.staging` into reusable
    /// `fragment_runs` and `container_runs`, returning the exact canonical
    /// serialized byte length.
    fn index_unspilled_runs(&mut self) -> usize {
        let len = self.staging.len();
        let mut total_bytes = 4usize; // u32 num_entries
        let mut idx = 0;
        while idx < len {
            let frag_id = (self.staging[idx] >> 32) as u32;
            let containers_start = self.container_runs.len() as u32;
            let mut payload_bytes = 0usize;

            while idx < len && (self.staging[idx] >> 32) as u32 == frag_id {
                let prefix = self.staging[idx] >> 16;
                let key = prefix as u16;
                let c_start = idx;
                idx += 1;
                while idx < len && (self.staging[idx] >> 16) == prefix {
                    idx += 1;
                }
                let card = idx - c_start;
                payload_bytes += container_payload_bytes(card);
                self.container_runs.push(ContainerRun {
                    key,
                    start: c_start as u32,
                    end: idx as u32,
                });
            }

            let containers_end = self.container_runs.len() as u32;
            let num_containers = (containers_end - containers_start) as usize;
            let roaring_bytes = roaring_header_bytes(num_containers) + payload_bytes;
            // A single u32 RoaringBitmap is at most 65,536 containers × 8 KiB + header (~512.5 MiB).
            debug_assert!(u32::try_from(roaring_bytes).is_ok());
            self.fragment_runs.push(FragmentRun {
                frag_id,
                containers_start,
                containers_end,
                roaring_bytes: roaring_bytes as u32,
            });
            total_bytes += 8 + roaring_bytes; // u32 frag_id + u32 bitmap_size + roaring bytes
        }
        total_bytes
    }
}

impl DeepSizeOf for RowAddrTreeMapBuilder {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.staging.capacity() * std::mem::size_of::<u64>()
            + self.merge_scratch.capacity() * std::mem::size_of::<u16>()
            + self.fragment_runs.capacity() * std::mem::size_of::<FragmentRun>()
            + self.container_runs.capacity() * std::mem::size_of::<ContainerRun>()
            + btree_map_node_bytes(self.spilled.len())
            + self.spilled_payload_bytes
    }
}

/// Finalized view over a [`RowAddrTreeMapBuilder`] ready for direct canonical
/// serialization or materialization into a [`RowAddrTreeMap`].
pub struct PreparedRowAddrTreeMap<'a> {
    builder: &'a mut RowAddrTreeMapBuilder,
    serialized_size: usize,
    spilled_fragments: usize,
}

impl PreparedRowAddrTreeMap<'_> {
    /// Exact [`DeepSizeOf::deep_size_of`] of the underlying builder after
    /// [`RowAddrTreeMapBuilder::prepare`] finishes spilling/indexing.
    #[doc(hidden)]
    #[inline]
    pub fn builder_deep_size_of(&self) -> usize {
        self.builder.deep_size_of()
    }

    /// Whether the prepared posting contains no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.builder.is_empty()
    }

    /// Exact byte length of [`Self::serialize_into`], matching
    /// [`RowAddrTreeMap::serialized_size`].
    #[inline]
    pub fn serialized_size(&self) -> usize {
        self.serialized_size
    }

    /// Serialize directly in canonical [`RowAddrTreeMap::serialize_into`] format
    /// without allocating intermediate `RoaringBitmap` containers.
    pub fn serialize_into<W: Write>(&self, mut writer: W) -> Result<()> {
        if self.builder.spilled.is_empty() {
            let num_entries = u32::try_from(self.builder.fragment_runs.len()).map_err(|_| {
                Error::internal("RowAddrTreeMapBuilder fragment count exceeds u32::MAX")
            })?;
            writer.write_u32::<LittleEndian>(num_entries)?;
            for frag in &self.builder.fragment_runs {
                writer.write_u32::<LittleEndian>(frag.frag_id)?;
                writer.write_u32::<LittleEndian>(frag.roaring_bytes)?;
                let containers = &self.builder.container_runs
                    [frag.containers_start as usize..frag.containers_end as usize];
                serialize_roaring_unspilled(&self.builder.staging, containers, &mut writer)?;
            }
        } else {
            let num_entries = u32::try_from(self.spilled_fragments).map_err(|_| {
                Error::internal("RowAddrTreeMapBuilder fragment count exceeds u32::MAX")
            })?;
            writer.write_u32::<LittleEndian>(num_entries)?;
            let mut next_frag_start = 0u64;
            while let Some((&first_prefix, _)) =
                self.builder.spilled.range(next_frag_start..).next()
            {
                let frag_id = (first_prefix >> 16) as u32;
                let start = u64::from(frag_id) << 16;
                let end = start | 0xFFFF;
                let mut num_containers = 0usize;
                let mut payload_bytes = 0usize;
                for (_, container) in self.builder.spilled.range(start..=end) {
                    num_containers += 1;
                    payload_bytes += container.payload_bytes();
                }
                let roaring_bytes = roaring_header_bytes(num_containers) + payload_bytes;
                debug_assert!(u32::try_from(roaring_bytes).is_ok());
                writer.write_u32::<LittleEndian>(frag_id)?;
                writer.write_u32::<LittleEndian>(roaring_bytes as u32)?;
                serialize_roaring_spilled_range(
                    self.builder.spilled.range(start..=end),
                    num_containers,
                    &mut writer,
                )?;
                next_frag_start = (u64::from(frag_id) + 1) << 16;
            }
        }
        Ok(())
    }

    /// Materialize into an owned [`RowAddrTreeMap`] (using exact container sizes)
    /// and clear the underlying builder for reuse.
    ///
    /// On the spilled path, each fragment's containers are streamed container-by-container
    /// into [`RoaringBitmap::deserialize_unchecked_from`] and dropped immediately as
    /// each container's payload is transferred, avoiding a full-fragment serialized copy
    /// alongside both the spilled containers and the decoded bitmap.
    pub fn into_tree_map(self) -> Result<RowAddrTreeMap> {
        let mut map = RowAddrTreeMap::new();
        if !self.is_empty() {
            if self.builder.spilled.is_empty() {
                let mut scratch = Vec::new();
                for frag in &self.builder.fragment_runs {
                    scratch.clear();
                    scratch.reserve(frag.roaring_bytes as usize);
                    let containers = &self.builder.container_runs
                        [frag.containers_start as usize..frag.containers_end as usize];
                    serialize_roaring_unspilled(&self.builder.staging, containers, &mut scratch)?;
                    let bitmap = RoaringBitmap::deserialize_unchecked_from(&scratch[..])?;
                    map.insert_bitmap(frag.frag_id, bitmap);
                }
            } else {
                let mut spilled = std::mem::take(&mut self.builder.spilled);
                self.builder.spilled_payload_bytes = 0;
                while let Some((&first_prefix, _)) = spilled.first_key_value() {
                    let frag_id = (first_prefix >> 16) as u32;
                    let mut frag_containers = Vec::new();
                    while let Some(entry) = spilled.first_entry() {
                        if (*entry.key() >> 16) as u32 != frag_id {
                            break;
                        }
                        let (prefix, container) = entry.remove_entry();
                        frag_containers.push((prefix as u16, container));
                    }
                    let reader = SpilledRoaringReader::new(frag_containers)?;
                    let bitmap = RoaringBitmap::deserialize_unchecked_from(reader)?;
                    map.insert_bitmap(frag_id, bitmap);
                }
            }
        }
        self.builder.clear();
        Ok(map)
    }
}

fn spilled_serialized_size_and_fragments(
    spilled: &BTreeMap<u64, PostingContainer>,
) -> (usize, usize) {
    let mut size = 4usize; // u32 num_entries
    let mut num_fragments = 0usize;
    let mut current_frag: Option<(u32, usize, usize)> = None;
    for (&prefix, container) in spilled {
        let frag_id = (prefix >> 16) as u32;
        let payload = container.payload_bytes();
        match &mut current_frag {
            Some((cur_id, num_containers, frag_payload)) if *cur_id == frag_id => {
                *num_containers += 1;
                *frag_payload += payload;
            }
            other => {
                if let Some((_, num_containers, frag_payload)) = other.take() {
                    size += 8 + roaring_header_bytes(num_containers) + frag_payload;
                }
                num_fragments += 1;
                *other = Some((frag_id, 1, payload));
            }
        }
    }
    if let Some((_, num_containers, frag_payload)) = current_frag {
        size += 8 + roaring_header_bytes(num_containers) + frag_payload;
    }
    (size, num_fragments)
}

/// Conservative O(1) upper bound on `std::collections::BTreeMap<u64, PostingContainer>`
/// heap node memory, including unused slots in partially filled leaf/internal nodes.
///
/// Rust's `BTreeMap` uses `B = 6` (`2 * B - 1 = 11` slots per node, with at least
/// `B - 1 = 5` occupied entries in every non-root node).
#[inline]
fn btree_map_node_bytes(entry_count: usize) -> usize {
    if entry_count == 0 {
        return 0;
    }
    const B: usize = 6;
    const NODE_CAPACITY: usize = 2 * B - 1;
    const MIN_ENTRIES: usize = B - 1;
    // LeafNode header (parent ptr + parent_idx + len + alignment padding) + 11 * (K + V).
    const LEAF_NODE_BYTES: usize = 2 * std::mem::size_of::<usize>()
        + NODE_CAPACITY * (std::mem::size_of::<u64>() + std::mem::size_of::<PostingContainer>());
    // InternalNode adds 2 * B child pointers on top of LeafNode.
    const INTERNAL_NODE_BYTES: usize = LEAF_NODE_BYTES + (2 * B) * std::mem::size_of::<usize>();

    if entry_count <= NODE_CAPACITY {
        return LEAF_NODE_BYTES;
    }
    let max_nodes = 1 + (entry_count - 1) / MIN_ENTRIES;
    let max_internals = 1 + (max_nodes - 1) / B;
    let leaves = max_nodes - max_internals;
    leaves
        .saturating_mul(LEAF_NODE_BYTES)
        .saturating_add(max_internals.saturating_mul(INTERNAL_NODE_BYTES))
}

#[inline]
fn container_heap_bytes(container: &PostingContainer) -> usize {
    match container {
        PostingContainer::Array(values) => {
            let raw = values.capacity() * std::mem::size_of::<u16>();
            if raw == 0 {
                0
            } else {
                // Account for allocator minimum chunk + header rounding on tiny Vecs.
                raw.max(32)
            }
        }
        PostingContainer::Bitmap { .. } => ROARING_BITMAP_BYTES,
    }
}

fn merge_sorted_container_run(
    spilled: &mut BTreeMap<u64, PostingContainer>,
    prefix: u64,
    run: &[u64],
    merge_scratch: &mut Vec<u16>,
    spilled_payload_bytes: &mut usize,
) {
    debug_assert!(!run.is_empty());
    let count = run.len();
    match spilled.entry(prefix) {
        Entry::Vacant(vacant) => {
            let container = if count <= ROARING_ARRAY_LIMIT {
                let mut vec = Vec::with_capacity(count);
                vec.extend(run.iter().map(|&addr| addr as u16));
                PostingContainer::Array(vec)
            } else {
                let mut bits = Box::new([0u64; ROARING_BITMAP_WORDS]);
                for &addr in run {
                    let lo = addr as u16;
                    bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
                }
                PostingContainer::Bitmap {
                    len: count as u32,
                    bits,
                }
            };
            *spilled_payload_bytes =
                spilled_payload_bytes.saturating_add(container_heap_bytes(&container));
            vacant.insert(container);
        }
        Entry::Occupied(mut occupied) => {
            let old_bytes = container_heap_bytes(occupied.get());
            let promoted = match occupied.get_mut() {
                PostingContainer::Bitmap { len, bits } => {
                    for &addr in run {
                        let lo = addr as u16;
                        let word = &mut bits[(lo >> 6) as usize];
                        let mask = 1u64 << (lo & 63);
                        let added = u32::from((*word & mask) == 0);
                        *word |= mask;
                        *len += added;
                    }
                    None
                }
                PostingContainer::Array(existing) => {
                    let first_new = run[0] as u16;
                    if existing.last().is_some_and(|&last| last < first_new) {
                        // Strictly greater disjoint suffix: no deduplication required.
                        let total = existing.len() + count;
                        if total <= ROARING_ARRAY_LIMIT {
                            existing.reserve(count);
                            existing.extend(run.iter().map(|&addr| addr as u16));
                            None
                        } else {
                            let mut bits = Box::new([0u64; ROARING_BITMAP_WORDS]);
                            for &lo in existing.iter() {
                                bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
                            }
                            for &addr in run {
                                let lo = addr as u16;
                                bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
                            }
                            Some(PostingContainer::Bitmap {
                                len: total as u32,
                                bits,
                            })
                        }
                    } else if count > ROARING_ARRAY_LIMIT {
                        // Incoming run alone guarantees union cardinality > ROARING_ARRAY_LIMIT.
                        let mut bits = Box::new([0u64; ROARING_BITMAP_WORDS]);
                        for &addr in run {
                            let lo = addr as u16;
                            bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
                        }
                        let mut card = count as u32;
                        for &lo in existing.iter() {
                            let word = &mut bits[(lo >> 6) as usize];
                            let mask = 1u64 << (lo & 63);
                            card += u32::from((*word & mask) == 0);
                            *word |= mask;
                        }
                        Some(PostingContainer::Bitmap { len: card, bits })
                    } else {
                        // Two-pointer sorted set union; promotes to Bitmap iff distinct count > 4096.
                        merge_scratch.clear();
                        let mut i = 0;
                        let mut j = 0;
                        let mut overflow_bitmap = None;
                        while i < existing.len() || j < run.len() {
                            let next =
                                match (existing.get(i).copied(), run.get(j).map(|&a| a as u16)) {
                                    (Some(a), Some(b)) => match a.cmp(&b) {
                                        Ordering::Less => {
                                            i += 1;
                                            a
                                        }
                                        Ordering::Greater => {
                                            j += 1;
                                            b
                                        }
                                        Ordering::Equal => {
                                            i += 1;
                                            j += 1;
                                            a
                                        }
                                    },
                                    (Some(a), None) => {
                                        i += 1;
                                        a
                                    }
                                    (None, Some(b)) => {
                                        j += 1;
                                        b
                                    }
                                    (None, None) => break,
                                };
                            if merge_scratch.len() == ROARING_ARRAY_LIMIT {
                                let mut bits = Box::new([0u64; ROARING_BITMAP_WORDS]);
                                for &lo in merge_scratch.iter() {
                                    bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
                                }
                                bits[(next >> 6) as usize] |= 1u64 << (next & 63);
                                let mut card = (ROARING_ARRAY_LIMIT + 1) as u32;
                                for &lo in &existing[i..] {
                                    let word = &mut bits[(lo >> 6) as usize];
                                    let mask = 1u64 << (lo & 63);
                                    card += u32::from((*word & mask) == 0);
                                    *word |= mask;
                                }
                                for &addr in &run[j..] {
                                    let lo = addr as u16;
                                    let word = &mut bits[(lo >> 6) as usize];
                                    let mask = 1u64 << (lo & 63);
                                    card += u32::from((*word & mask) == 0);
                                    *word |= mask;
                                }
                                overflow_bitmap =
                                    Some(PostingContainer::Bitmap { len: card, bits });
                                break;
                            }
                            merge_scratch.push(next);
                        }
                        if overflow_bitmap.is_none() {
                            existing.clear();
                            existing.extend_from_slice(merge_scratch);
                        }
                        overflow_bitmap
                    }
                }
            };
            if let Some(bitmap) = promoted {
                *occupied.get_mut() = bitmap;
            }
            let new_bytes = container_heap_bytes(occupied.get());
            *spilled_payload_bytes = spilled_payload_bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_bytes);
        }
    }
}

fn serialize_roaring_unspilled<W: Write>(
    staging: &[u64],
    containers: &[ContainerRun],
    writer: &mut W,
) -> std::io::Result<()> {
    writer.write_u32::<LittleEndian>(ROARING_SERIAL_COOKIE_NO_RUNCONTAINER)?;
    writer.write_u32::<LittleEndian>(containers.len() as u32)?;

    for c in containers {
        let card = (c.end - c.start) as usize;
        writer.write_u16::<LittleEndian>(c.key)?;
        writer.write_u16::<LittleEndian>((card - 1) as u16)?;
    }

    let mut offset = roaring_header_bytes(containers.len()) as u32;
    for c in containers {
        writer.write_u32::<LittleEndian>(offset)?;
        let card = (c.end - c.start) as usize;
        offset += container_payload_bytes(card) as u32;
    }

    for c in containers {
        let slice = &staging[c.start as usize..c.end as usize];
        if slice.len() <= ROARING_ARRAY_LIMIT {
            write_u64_low16_le(writer, slice)?;
        } else {
            let mut bits = [0u64; ROARING_BITMAP_WORDS];
            for &addr in slice {
                let lo = addr as u16;
                bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
            }
            write_bitmap_words_le(writer, &bits)?;
        }
    }
    Ok(())
}

/// Streaming [`Read`] adapter that serializes a fragment's spilled containers in
/// standard Roaring format while dropping each container as soon as its payload is
/// staged (keeping peak transient memory at `O(num_containers * 8 + 8 KiB)` rather
/// than duplicating the entire fragment's bitmap bytes).
struct SpilledRoaringReader {
    header: Vec<u8>,
    header_pos: usize,
    containers: std::vec::IntoIter<(u16, PostingContainer)>,
    chunk: Vec<u8>,
    chunk_pos: usize,
}

impl SpilledRoaringReader {
    fn new(containers: Vec<(u16, PostingContainer)>) -> std::io::Result<Self> {
        let header_len = roaring_header_bytes(containers.len());
        let mut header = Vec::with_capacity(header_len);
        header.write_u32::<LittleEndian>(ROARING_SERIAL_COOKIE_NO_RUNCONTAINER)?;
        header.write_u32::<LittleEndian>(containers.len() as u32)?;
        for (key, container) in &containers {
            header.write_u16::<LittleEndian>(*key)?;
            header.write_u16::<LittleEndian>((container.len() - 1) as u16)?;
        }
        let mut offset = header_len as u32;
        for (_, container) in &containers {
            header.write_u32::<LittleEndian>(offset)?;
            offset += container.payload_bytes() as u32;
        }
        Ok(Self {
            header,
            header_pos: 0,
            containers: containers.into_iter(),
            chunk: Vec::new(),
            chunk_pos: 0,
        })
    }
}

impl Read for SpilledRoaringReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.header_pos < self.header.len() {
            let n = out.len().min(self.header.len() - self.header_pos);
            out[..n].copy_from_slice(&self.header[self.header_pos..self.header_pos + n]);
            self.header_pos += n;
            return Ok(n);
        }
        if self.chunk_pos == self.chunk.len() {
            let Some((_, container)) = self.containers.next() else {
                return Ok(0);
            };
            self.chunk.clear();
            self.chunk_pos = 0;
            match container {
                PostingContainer::Array(values) => write_u16_slice_le(&mut self.chunk, &values)?,
                PostingContainer::Bitmap { bits, .. } => {
                    write_bitmap_words_le(&mut self.chunk, &bits)?
                }
            }
            // `container` is dropped here before returning bytes to the decoder.
        }
        let n = out.len().min(self.chunk.len() - self.chunk_pos);
        out[..n].copy_from_slice(&self.chunk[self.chunk_pos..self.chunk_pos + n]);
        self.chunk_pos += n;
        Ok(n)
    }
}

fn serialize_roaring_spilled_range<W: Write>(
    range: std::collections::btree_map::Range<'_, u64, PostingContainer>,
    num_containers: usize,
    writer: &mut W,
) -> std::io::Result<()> {
    writer.write_u32::<LittleEndian>(ROARING_SERIAL_COOKIE_NO_RUNCONTAINER)?;
    writer.write_u32::<LittleEndian>(num_containers as u32)?;

    for (&prefix, container) in range.clone() {
        writer.write_u16::<LittleEndian>(prefix as u16)?;
        writer.write_u16::<LittleEndian>((container.len() - 1) as u16)?;
    }

    let mut offset = roaring_header_bytes(num_containers) as u32;
    for (_, container) in range.clone() {
        writer.write_u32::<LittleEndian>(offset)?;
        offset += container.payload_bytes() as u32;
    }

    for (_, container) in range {
        match container {
            PostingContainer::Array(values) => write_u16_slice_le(writer, values)?,
            PostingContainer::Bitmap { bits, .. } => write_bitmap_words_le(writer, bits)?,
        }
    }
    Ok(())
}

fn write_u16_slice_le<W: Write>(writer: &mut W, values: &[u16]) -> std::io::Result<()> {
    let mut buf = [[0u8; 2]; 256];
    for chunk in values.chunks(256) {
        for (dst, &val) in buf.iter_mut().zip(chunk.iter()) {
            *dst = val.to_le_bytes();
        }
        writer.write_all(buf[..chunk.len()].as_flattened())?;
    }
    Ok(())
}

fn write_u64_low16_le<W: Write>(writer: &mut W, addrs: &[u64]) -> std::io::Result<()> {
    let mut buf = [[0u8; 2]; 256];
    for chunk in addrs.chunks(256) {
        for (dst, &addr) in buf.iter_mut().zip(chunk.iter()) {
            *dst = (addr as u16).to_le_bytes();
        }
        writer.write_all(buf[..chunk.len()].as_flattened())?;
    }
    Ok(())
}

fn write_bitmap_words_le<W: Write>(
    writer: &mut W,
    words: &[u64; ROARING_BITMAP_WORDS],
) -> std::io::Result<()> {
    let mut buf = [[0u8; 8]; 128];
    for chunk in words.chunks(128) {
        for (dst, &word) in buf.iter_mut().zip(chunk.iter()) {
            *dst = word.to_le_bytes();
        }
        writer.write_all(buf[..chunk.len()].as_flattened())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn assert_matches_reference(addrs: &[u64], chunk_capacity: usize) {
        let expected: RowAddrTreeMap = addrs.iter().copied().collect();
        let mut expected_bytes = Vec::new();
        expected.serialize_into(&mut expected_bytes).unwrap();

        // Test push path
        let mut builder = RowAddrTreeMapBuilder::with_chunk_capacity(chunk_capacity);
        for &a in addrs {
            builder.push(a);
        }
        assert_eq!(builder.is_empty(), addrs.is_empty());
        let prepared = builder.prepare();
        assert_eq!(prepared.serialized_size(), expected.serialized_size());
        assert_eq!(prepared.serialized_size(), expected_bytes.len());
        let mut actual_bytes = Vec::new();
        prepared.serialize_into(&mut actual_bytes).unwrap();
        assert_eq!(
            actual_bytes, expected_bytes,
            "byte-for-byte canonical serialization mismatch (push, cap={chunk_capacity})"
        );
        let decoded = RowAddrTreeMap::deserialize_from(&actual_bytes[..]).unwrap();
        assert_eq!(decoded, expected);
        let materialized = prepared.into_tree_map().unwrap();
        assert_eq!(materialized, expected);
        assert!(builder.is_empty());

        // Test extend_from_slice path + reuse of the same builder
        builder.extend_from_slice(addrs);
        let prepared2 = builder.prepare();
        assert_eq!(prepared2.serialized_size(), expected_bytes.len());
        let mut actual_bytes2 = Vec::new();
        prepared2.serialize_into(&mut actual_bytes2).unwrap();
        assert_eq!(
            actual_bytes2, expected_bytes,
            "byte-for-byte canonical serialization mismatch (extend_from_slice, cap={chunk_capacity})"
        );
        let materialized2 = prepared2.into_tree_map().unwrap();
        assert_eq!(materialized2, expected);
    }

    #[test]
    fn test_empty_single_and_extremes() {
        for cap in [1, 4, 64, DEFAULT_CHUNK_CAPACITY] {
            assert_matches_reference(&[], cap);
            assert_matches_reference(&[0], cap);
            assert_matches_reference(&[u64::MAX], cap);
            assert_matches_reference(
                &[
                    0,
                    1,
                    u16::MAX as u64,
                    (u16::MAX as u64) + 1,
                    u32::MAX as u64,
                    (1u64 << 32),
                    (1u64 << 32) | (u32::MAX as u64),
                    u64::MAX,
                ],
                cap,
            );
            // Reversed + duplicates across extreme fragment IDs
            assert_matches_reference(
                &[
                    u64::MAX,
                    u32::MAX as u64,
                    u64::MAX,
                    0,
                    (1u64 << 32) | 5,
                    0,
                    u32::MAX as u64,
                ],
                cap,
            );
        }
    }

    #[test]
    fn test_array_bitmap_boundary_exact_parity() {
        // Test 4095, 4096 (Array ceiling), 4097 (first Bitmap), and 65536 (full container),
        // both unspilled and forced-spilled (sorted, reversed, interleaved, and with duplicates).
        for count in [4095usize, 4096, 4097, 65536] {
            let sorted: Vec<u64> = (0..count as u64).collect();
            assert_matches_reference(&sorted, DEFAULT_CHUNK_CAPACITY);
            assert_matches_reference(&sorted, 1024);

            let reversed: Vec<u64> = (0..count as u64).rev().collect();
            assert_matches_reference(&reversed, DEFAULT_CHUNK_CAPACITY);
            assert_matches_reference(&reversed, 1024);

            // Duplicate every element across chunk boundaries
            let mut with_dups = Vec::with_capacity(count * 2);
            with_dups.extend(0..count as u64);
            with_dups.extend((0..count as u64).rev());
            assert_matches_reference(&with_dups, 2048);
        }
    }

    #[test]
    fn test_interleaved_overlap_stays_array_at_4096_and_promotes_at_4097() {
        // Chunk 1: 0..4096 (4096 elements -> Array).
        // Chunk 2: identical 0..4096 (must stay Array, 4096 elements, NOT promote to Bitmap).
        let mut stay_4096: Vec<u64> = (0..4096).collect();
        stay_4096.extend(0..4096);
        assert_matches_reference(&stay_4096, 4096);

        // Interleaved: evens in chunk 1 (0, 2, ..., 8190 -> 4096), odds in chunk 2 (1 -> total 4097).
        let mut promote_4097: Vec<u64> = (0..4096).map(|i| i * 2).collect();
        promote_4097.push(1);
        promote_4097.push(2); // duplicate in tail
        promote_4097.push(3);
        assert_matches_reference(&promote_4097, 4096);

        // Existing Occupied(Array) of 50 elements in frag 0 + incoming chunk with
        // count = 5,000 (> ROARING_ARRAY_LIMIT) in frag 0 overlapping [25..50).
        // Chunk 1 fills exactly 5,000 rows (50 in frag 0 + 4,950 in frag 1) and spills,
        // establishing Occupied(Array(50)) in frag 0; chunk 2 then spills 5,000 rows in
        // frag 0 (25..5,025) directly hitting the `count > ROARING_ARRAY_LIMIT` branch.
        let mut builder = RowAddrTreeMapBuilder::with_chunk_capacity(5_000);
        let chunk1_frag0: Vec<u64> = (0..50u64).collect();
        let chunk1_frag1: Vec<u64> = (0..4_950u64).map(|i| (1u64 << 32) | i).collect();
        let chunk2_frag0: Vec<u64> = (25..5_025u64).collect();
        builder.extend_from_slice(&chunk1_frag0);
        builder.extend_from_slice(&chunk1_frag1);
        builder.extend_from_slice(&chunk2_frag0);

        let mut expected_addrs = Vec::with_capacity(10_000);
        expected_addrs.extend_from_slice(&chunk1_frag0);
        expected_addrs.extend_from_slice(&chunk1_frag1);
        expected_addrs.extend_from_slice(&chunk2_frag0);
        let expected: RowAddrTreeMap = expected_addrs.into_iter().collect();
        let mut expected_bytes = Vec::new();
        expected.serialize_into(&mut expected_bytes).unwrap();
        let prepared = builder.prepare();
        assert_eq!(prepared.serialized_size(), expected_bytes.len());
        let mut actual_bytes = Vec::new();
        prepared.serialize_into(&mut actual_bytes).unwrap();
        assert_eq!(actual_bytes, expected_bytes);
        assert_eq!(prepared.into_tree_map().unwrap(), expected);
        assert!(builder.spilled.is_empty());
    }

    #[test]
    fn test_staging_capacity_clamped_to_chunk_capacity() {
        let mut builder = RowAddrTreeMapBuilder::with_chunk_capacity(DEFAULT_CHUNK_CAPACITY);
        let first: Vec<u64> = (0..(DEFAULT_CHUNK_CAPACITY - 1) as u64).collect();
        builder.extend_from_slice(&first);
        builder.extend_from_slice(&[(DEFAULT_CHUNK_CAPACITY - 1) as u64]);
        assert_eq!(builder.staging.len(), DEFAULT_CHUNK_CAPACITY);
        assert!(
            builder.staging.capacity() <= DEFAULT_CHUNK_CAPACITY,
            "staging capacity {} exceeded chunk_capacity {}",
            builder.staging.capacity(),
            DEFAULT_CHUNK_CAPACITY
        );
        // Trigger spill and push one more element; capacity stays clamped.
        builder.push(DEFAULT_CHUNK_CAPACITY as u64);
        assert!(builder.staging.capacity() <= DEFAULT_CHUNK_CAPACITY);
    }

    #[test]
    fn test_spill_on_descending_boundary_preserves_sorted_flag() {
        // Chunk 1 fills strictly ascending [0, 1, 2, 3]; next push is 0 (< last).
        // Must spill [0, 1, 2, 3] cleanly and accept 0 into fresh staging.
        assert_matches_reference(&[0, 1, 2, 3, 0, 10, 5], 4);
    }

    #[test]
    fn test_builder_reuse_across_spilled_and_unspilled_keys() {
        let mut builder = RowAddrTreeMapBuilder::with_chunk_capacity(64);
        let cases: Vec<Vec<u64>> = vec![
            (0..300).rev().collect(),                            // spilled
            vec![42],                                            // tiny unspilled
            (0..5000).map(|i| (2u64 << 32) | (i * 3)).collect(), // spilled + bitmap
            vec![(5u64 << 32) | 10, (5u64 << 32) | 10, 7],       // unspilled + dup + unsorted
            vec![],                                              // empty
            (0..4096).collect(),                                 // spilled exact 4096
        ];
        for case in &cases {
            builder.extend_from_slice(case);
            let expected: RowAddrTreeMap = case.iter().copied().collect();
            let mut expected_bytes = Vec::new();
            expected.serialize_into(&mut expected_bytes).unwrap();

            let prepared = builder.prepare();
            assert_eq!(prepared.serialized_size(), expected_bytes.len());
            let mut actual_bytes = Vec::new();
            prepared.serialize_into(&mut actual_bytes).unwrap();
            assert_eq!(actual_bytes, expected_bytes);
            builder.clear();
        }
    }

    #[test]
    fn test_builder_reuse_retains_scratch_without_reallocating() {
        let mut builder = RowAddrTreeMapBuilder::new();
        // Prime staging & metadata capacities on key 0 (1,000 rows spanning 20 containers).
        let prime: Vec<u64> = (0..1_000u64).map(|i| i * 1_000).collect();
        builder.extend_from_slice(&prime);
        let mut out = Vec::new();
        builder.prepare().serialize_into(&mut out).unwrap();
        builder.clear();

        let staging_ptr = builder.staging.as_ptr();
        let staging_cap = builder.staging.capacity();
        let frag_ptr = builder.fragment_runs.as_ptr();
        let frag_cap = builder.fragment_runs.capacity();
        let cont_ptr = builder.container_runs.as_ptr();
        let cont_cap = builder.container_runs.capacity();

        // Reusing for smaller or equal unspilled keys must never reallocate staging or metadata.
        for key in 1..64u64 {
            let addrs: Vec<u64> = (0..500u64).map(|i| i * 1_000 + key).collect();
            builder.extend_from_slice(&addrs);
            out.clear();
            let prepared = builder.prepare();
            prepared.serialize_into(&mut out).unwrap();
            builder.clear();

            assert_eq!(builder.staging.as_ptr(), staging_ptr);
            assert_eq!(builder.staging.capacity(), staging_cap);
            assert_eq!(builder.fragment_runs.as_ptr(), frag_ptr);
            assert_eq!(builder.fragment_runs.capacity(), frag_cap);
            assert_eq!(builder.container_runs.as_ptr(), cont_ptr);
            assert_eq!(builder.container_runs.capacity(), cont_cap);
            assert!(builder.spilled.is_empty());
        }
    }

    #[test]
    fn test_builder_deep_size_of_lifecycle() {
        use crate::mask::RowSetOps;
        let base_size = std::mem::size_of::<RowAddrTreeMapBuilder>();
        let mut builder = RowAddrTreeMapBuilder::with_chunk_capacity(64);
        assert_eq!(builder.deep_size_of(), base_size);

        // 1. Unspilled staging
        let small: Vec<u64> = (0..32).collect();
        builder.extend_from_slice(&small);
        let unspilled_size = builder.deep_size_of();
        assert!(unspilled_size >= base_size + 32 * std::mem::size_of::<u64>());

        // 2. Spilled Array container (> chunk_capacity, <= 4096)
        let spilled_arr: Vec<u64> = (32..256).collect();
        builder.extend_from_slice(&spilled_arr);
        let after_spill_arr = builder.deep_size_of();
        assert!(builder.spilled_payload_bytes > 0);
        assert!(after_spill_arr > unspilled_size);

        // 3. Promoted Bitmap container (> 4096 rows in same container -> 8 KiB Box)
        let promote: Vec<u64> = (256..4200).collect();
        builder.extend_from_slice(&promote);
        let _ = builder.prepare();
        assert!(builder.spilled_payload_bytes >= ROARING_BITMAP_BYTES);
        let promoted_size = builder.deep_size_of();
        assert!(promoted_size >= base_size + ROARING_BITMAP_BYTES);

        // 4. clear() drops spilled containers while still accounting for retained scratch!
        builder.clear();
        assert_eq!(builder.spilled_payload_bytes, 0);
        let after_clear = builder.deep_size_of();
        assert!(after_clear > base_size);
        assert!(after_clear < promoted_size);

        // 5. into_tree_map() drops spilled containers and leaves retained scratch accounted.
        let again: Vec<u64> = (0..5000).collect();
        builder.extend_from_slice(&again);
        let map = builder.prepare().into_tree_map().unwrap();
        assert_eq!(map.len(), Some(5000));
        assert_eq!(builder.spilled_payload_bytes, 0);
        assert!(builder.deep_size_of() > base_size);
    }

    #[test]
    fn test_builder_sparse_131072_fragments_flat_accounting_and_parity() {
        use crate::mask::RowSetOps;
        let num_frags = 131_072u64;
        let mut builder = RowAddrTreeMapBuilder::new();
        for frag in 0..num_frags {
            builder.push(frag << 32);
        }
        // Before `prepare()`, only the first 65,536 addresses have spilled;
        // the remaining 65,536 sit in `staging`.
        let before_prepare = builder.deep_size_of();
        let prepared = builder.prepare();
        let after_prepare = prepared.builder_deep_size_of();
        assert!(
            after_prepare > before_prepare + 5 * 1024 * 1024,
            "prepare() spilling the second 65,536 sparse fragments must visibly increase accounted bytes ({before_prepare} -> {after_prepare})"
        );
        // Must include conservative BTreeMap node-slot overhead (including spare
        // slots) + per-container heap allocations, while staying compact under
        // the flat `BTreeMap<u64, PostingContainer>` layout.
        let expected_floor = btree_map_node_bytes(num_frags as usize) + (num_frags as usize) * 32;
        assert!(after_prepare >= expected_floor);
        assert!(
            after_prepare < 20 * 1024 * 1024,
            "flat spilled layout must avoid per-fragment inner BTreeMap blowup (got {after_prepare} bytes)"
        );

        let mut bytes = Vec::with_capacity(prepared.serialized_size());
        prepared.serialize_into(&mut bytes).unwrap();
        assert_eq!(bytes.len(), prepared.serialized_size());
        let decoded = RowAddrTreeMap::deserialize_from(&bytes[..]).unwrap();
        assert_eq!(decoded.len(), Some(num_frags));
        assert!(decoded.contains(0));
        assert!(decoded.contains((num_frags - 1) << 32));
        let materialized = prepared.into_tree_map().unwrap();
        assert_eq!(materialized, decoded);
    }

    proptest! {
        #[test]
        fn prop_matches_row_addr_tree_map_bytes(
            addrs in prop::collection::vec(
                (0u32..4, 0u32..200_000).prop_map(|(f, o)| (u64::from(f) << 32) | u64::from(o)),
                0..600,
            ),
            cap in 1usize..128,
        ) {
            assert_matches_reference(&addrs, cap);
        }
    }
}

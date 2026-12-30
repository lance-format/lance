// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Typed document-side state for partitioned FTS indices.
//!
//! Posting lists use dense, partition-local document identifiers.  This module
//! keeps that identity separate from dataset-version row addresses so scoring
//! never has to infer which value a numeric slot represents.

use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_ids_async};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, Weak};

use super::search_memory::{FtsSearchMemory, PostingAllocations, reserve_bytes};
use arc_swap::ArcSwapWeak;
use arrow::buffer::ScalarBuffer;
use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array};
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::cache::{CacheKey, CacheLoadOrigin, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_io::storage::Path;
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use crate::FtsPrewarmDocumentStatus;
use crate::scalar::lance_format::index_payload_budget;
use crate::scalar::{IndexReader, IndexStore, OldIndexDataFilter, RowIdRemapper};

use super::index::{
    DocSet, NUM_TOKEN_COL, count_row_id_runs, dequantize_doc_length, doc_index_storage_column,
    fetch_active_warm_ram_entry, quantize_doc_length,
};
use uuid::Uuid;

/// The column holding each document's identity in a `docs.lance` file.
///
/// From [`INVERTED_ROW_ADDR_DOMAIN_VERSION`](super::INVERTED_ROW_ADDR_DOMAIN_VERSION)
/// a segment stores physical row addresses and names the column [`ROW_ADDR`];
/// a segment persisted before it stores row ids in [`ROW_ID`].
///
/// Resolved from the file's own schema rather than from the index version, so
/// one reader serves both without threading the version to every read site.
/// The names are what makes the two distinguishable at all: the values are
/// `u64` either way, so a file whose column disagrees with its declared
/// version fails here on a missing column instead of silently reinterpreting
/// addresses as ids.
pub(super) fn docs_identity_column_of(reader: &dyn IndexReader) -> Result<&'static str> {
    if reader.schema().field(ROW_ADDR).is_some() {
        Ok(ROW_ADDR)
    } else if reader.schema().field(ROW_ID).is_some() {
        Ok(ROW_ID)
    } else {
        Err(Error::invalid_input(format!(
            "docs file has neither a {ROW_ADDR} nor a {ROW_ID} column; it cannot identify its \
             documents"
        )))
    }
}

/// Schema metadata key persisted in every modern `docs.lance` partition.
pub(super) const TOTAL_TOKENS_KEY: &str = "total_tokens";

/// Candidate-side document reads stay sparse below this share of a partition.
/// Larger selections amortize one dense column read and populate the reusable
/// document cache for subsequent queries.
const SPARSE_DOCUMENT_READ_PERCENT: usize = 10;

/// Minimum partition size for compacting resident document columns.
/// Smaller partitions keep zero-copy Arrow buffers (`Raw` / `U32`).
const COMPACT_MIN_DOCS: usize = 4_096;

/// Row window size for unbudgeted, unpooled document column reads when
/// `num_docs > DOC_READ_WINDOW_ROWS`, bounding transient Arrow `concat_batches`
/// heap while issuing only `ceil(N / 1M)` range reads.
const DOC_READ_WINDOW_ROWS: usize = 1_048_576;

/// Maximum run or fragment-span count for compact address and lookup tables.
const MAX_COMPACT_RUNS: usize = 4_096;

/// Maximum overlapping non-decreasing runs kept in [`AddressDocIdLookup::OverlappingRuns`]
/// before falling back to [`AddressDocIdLookup::Sorted`].
const MAX_OVERLAPPING_LOOKUP_RUNS: usize = 16;

/// Dense, immutable document identity inside one FTS partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct DocId(u32);

impl DocId {
    pub(crate) fn new(value: u32) -> Self {
        Self(value)
    }

    pub(crate) fn get(self) -> u32 {
        self.0
    }

    fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Immutable corpus statistics for one partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionStats {
    pub(crate) num_docs: usize,
    pub(crate) total_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContiguousRun {
    doc_start: u32,
    doc_len: u32,
    addr_start: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FragmentSpan {
    doc_start: u32,
    doc_len: u32,
    fragment_id: u32,
}

/// Compact RAM-only representation of one partition's `DocId -> row address`
/// column. Small, strict-budgeted, cold-pooled, or fragmented partitions keep
/// zero-copy Arrow [`UInt64Array`] backing.
#[derive(Debug)]
pub(super) enum CompactRowAddresses {
    Empty,
    /// Single unit-stride run: `addr[i] = base + i`. Heap: 0 B.
    SingleRun {
        len: usize,
        base: u64,
    },
    /// `2..=cap` unit-stride runs (`cap = (len / 16).min(MAX_COMPACT_RUNS)`).
    ContiguousRuns {
        len: usize,
        runs: Box<[ContiguousRun]>,
    },
    /// Contiguous high-32-bit fragment spans (`<= cap`) + plain `u32` row offsets.
    FragmentOffsets {
        spans: Box<[FragmentSpan]>,
        offsets: Box<[u32]>,
    },
    /// Zero-copy fallback (`N < COMPACT_MIN_DOCS`, strict budgeted / cold pooled
    /// loads, or `> MAX_COMPACT_RUNS` fragment spans).
    Raw(Arc<UInt64Array>),
}

impl CompactRowAddresses {
    pub(super) fn from_raw_array(array: Arc<UInt64Array>) -> Self {
        if array.is_empty() {
            Self::Empty
        } else {
            Self::Raw(array)
        }
    }

    pub(super) fn from_array_compact(array: Arc<UInt64Array>) -> Self {
        let len = array.len();
        if len == 0 {
            return Self::Empty;
        }
        if len < COMPACT_MIN_DOCS {
            return Self::Raw(array);
        }
        let mut builder = CompactRowAddressesBuilder::new(len);
        for &addr in array.values() {
            if !builder.push_or_abort_on_raw(addr) {
                return Self::Raw(array);
            }
        }
        builder.finish()
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::SingleRun { len, .. } | Self::ContiguousRuns { len, .. } => *len,
            Self::FragmentOffsets { offsets, .. } => offsets.len(),
            Self::Raw(array) => array.len(),
        }
    }

    #[inline]
    pub(super) fn value(&self, index: usize) -> u64 {
        match self {
            Self::Empty => panic!("index {index} out of bounds for empty CompactRowAddresses"),
            Self::SingleRun { len, base } => {
                debug_assert!(index < *len);
                *base + index as u64
            }
            Self::ContiguousRuns { len, runs } => {
                debug_assert!(index < *len);
                let doc_id = index as u32;
                let pos = runs.partition_point(|run| run.doc_start <= doc_id) - 1;
                let run = runs[pos];
                run.addr_start + u64::from(doc_id - run.doc_start)
            }
            Self::FragmentOffsets { spans, offsets } => {
                debug_assert!(index < offsets.len());
                let frag_id = if spans.len() == 1 {
                    spans[0].fragment_id
                } else {
                    let doc_id = index as u32;
                    let pos = spans.partition_point(|span| span.doc_start <= doc_id) - 1;
                    spans[pos].fragment_id
                };
                (u64::from(frag_id) << 32) | u64::from(offsets[index])
            }
            Self::Raw(array) => array.value(index),
        }
    }

    pub(super) fn backing_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::SingleRun { .. } => 0,
            Self::ContiguousRuns { runs, .. } => std::mem::size_of_val(runs.as_ref()),
            Self::FragmentOffsets { spans, offsets } => {
                std::mem::size_of_val(spans.as_ref()) + std::mem::size_of_val(offsets.as_ref())
            }
            Self::Raw(array) => array.len() * std::mem::size_of::<u64>(),
        }
    }

    pub(super) fn slice_u64_window(&self, start: usize, len: usize) -> UInt64Array {
        match self {
            Self::Raw(array) => array.slice(start, len),
            _ => UInt64Array::from_iter_values((start..start + len).map(|i| self.value(i))),
        }
    }
}

impl DeepSizeOf for CompactRowAddresses {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.backing_bytes()
    }
}

enum CompactRowAddressesBuilderState {
    Empty,
    Runs {
        len: usize,
        runs: Vec<ContiguousRun>,
    },
    FragmentOffsets {
        spans: Vec<FragmentSpan>,
        offsets: Vec<u32>,
    },
    Raw(Vec<u64>),
}

struct CompactRowAddressesBuilder {
    expected_len: usize,
    max_runs: usize,
    state: CompactRowAddressesBuilderState,
}

impl CompactRowAddressesBuilder {
    fn new(expected_len: usize) -> Self {
        Self {
            expected_len,
            max_runs: (expected_len / 16).min(MAX_COMPACT_RUNS),
            state: CompactRowAddressesBuilderState::Empty,
        }
    }

    fn expand_runs_to_fragment_offsets(
        expected_len: usize,
        max_runs: usize,
        runs: Vec<ContiguousRun>,
        next_addr: u64,
    ) -> std::result::Result<(Vec<FragmentSpan>, Vec<u32>), Vec<u64>> {
        let mut spans: Vec<FragmentSpan> = Vec::new();
        let mut offsets = Vec::with_capacity(expected_len);
        let push_to_spans =
            |spans: &mut Vec<FragmentSpan>, offsets: &mut Vec<u32>, addr: u64| -> bool {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    return true;
                }
                if spans.len() >= max_runs {
                    return false;
                }
                spans.push(FragmentSpan {
                    doc_start: doc_id,
                    doc_len: 1,
                    fragment_id: frag_id,
                });
                offsets.push(lo);
                true
            };

        let mut overflowed_at: Option<(usize, u32)> = None;
        'outer: for (run_idx, run) in runs.iter().enumerate() {
            for offset in 0..run.doc_len {
                let addr = run.addr_start + u64::from(offset);
                if !push_to_spans(&mut spans, &mut offsets, addr) {
                    overflowed_at = Some((run_idx, offset));
                    break 'outer;
                }
            }
        }
        if overflowed_at.is_none() && push_to_spans(&mut spans, &mut offsets, next_addr) {
            return Ok((spans, offsets));
        }

        drop(spans);
        drop(offsets);
        let mut raw = Vec::with_capacity(expected_len);
        for run in runs {
            for offset in 0..run.doc_len {
                raw.push(run.addr_start + u64::from(offset));
            }
        }
        raw.push(next_addr);
        Err(raw)
    }

    /// Push one address. Returns `false` if this address would force fallback to `Raw`
    /// (used by [`CompactRowAddresses::from_array_compact`] to reuse the existing Arrow buffer).
    fn push_or_abort_on_raw(&mut self, addr: u64) -> bool {
        let state = std::mem::replace(&mut self.state, CompactRowAddressesBuilderState::Empty);
        match state {
            CompactRowAddressesBuilderState::Empty => {
                self.state = CompactRowAddressesBuilderState::Runs {
                    len: 1,
                    runs: vec![ContiguousRun {
                        doc_start: 0,
                        doc_len: 1,
                        addr_start: addr,
                    }],
                };
                true
            }
            CompactRowAddressesBuilderState::Runs { mut len, mut runs } => {
                let last = runs.last_mut().expect("Runs state is non-empty");
                if last.doc_len < u32::MAX
                    && last.addr_start.checked_add(u64::from(last.doc_len)) == Some(addr)
                {
                    last.doc_len += 1;
                    len += 1;
                    self.state = CompactRowAddressesBuilderState::Runs { len, runs };
                    true
                } else if runs.len() < self.max_runs {
                    runs.push(ContiguousRun {
                        doc_start: len as u32,
                        doc_len: 1,
                        addr_start: addr,
                    });
                    len += 1;
                    self.state = CompactRowAddressesBuilderState::Runs { len, runs };
                    true
                } else {
                    match Self::expand_runs_to_fragment_offsets(
                        self.expected_len,
                        self.max_runs,
                        runs,
                        addr,
                    ) {
                        Ok((spans, offsets)) => {
                            self.state =
                                CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                            true
                        }
                        Err(_) => false,
                    }
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets {
                mut spans,
                mut offsets,
            } => {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    self.state =
                        CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                    true
                } else if spans.len() < self.max_runs {
                    spans.push(FragmentSpan {
                        doc_start: doc_id,
                        doc_len: 1,
                        fragment_id: frag_id,
                    });
                    offsets.push(lo);
                    self.state =
                        CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets };
                    true
                } else {
                    false
                }
            }
            CompactRowAddressesBuilderState::Raw(_) => false,
        }
    }

    fn push(&mut self, addr: u64) {
        let state = std::mem::replace(&mut self.state, CompactRowAddressesBuilderState::Empty);
        self.state = match state {
            CompactRowAddressesBuilderState::Empty => CompactRowAddressesBuilderState::Runs {
                len: 1,
                runs: vec![ContiguousRun {
                    doc_start: 0,
                    doc_len: 1,
                    addr_start: addr,
                }],
            },
            CompactRowAddressesBuilderState::Runs { mut len, mut runs } => {
                let last = runs.last_mut().expect("Runs state is non-empty");
                if last.doc_len < u32::MAX
                    && last.addr_start.checked_add(u64::from(last.doc_len)) == Some(addr)
                {
                    last.doc_len += 1;
                    len += 1;
                    CompactRowAddressesBuilderState::Runs { len, runs }
                } else if runs.len() < self.max_runs {
                    runs.push(ContiguousRun {
                        doc_start: len as u32,
                        doc_len: 1,
                        addr_start: addr,
                    });
                    len += 1;
                    CompactRowAddressesBuilderState::Runs { len, runs }
                } else {
                    match Self::expand_runs_to_fragment_offsets(
                        self.expected_len,
                        self.max_runs,
                        runs,
                        addr,
                    ) {
                        Ok((spans, offsets)) => {
                            CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets }
                        }
                        Err(raw) => CompactRowAddressesBuilderState::Raw(raw),
                    }
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets {
                mut spans,
                mut offsets,
            } => {
                let frag_id = (addr >> 32) as u32;
                let lo = addr as u32;
                let doc_id = offsets.len() as u32;
                if let Some(last) = spans.last_mut()
                    && last.fragment_id == frag_id
                    && last.doc_len < u32::MAX
                {
                    last.doc_len += 1;
                    offsets.push(lo);
                    CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets }
                } else if spans.len() < self.max_runs {
                    spans.push(FragmentSpan {
                        doc_start: doc_id,
                        doc_len: 1,
                        fragment_id: frag_id,
                    });
                    offsets.push(lo);
                    CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets }
                } else {
                    // Expand accumulated `(spans, offsets)` in memory with zero S3 reread.
                    let mut raw = Vec::with_capacity(self.expected_len);
                    for span in &spans {
                        let high = u64::from(span.fragment_id) << 32;
                        let start = span.doc_start as usize;
                        let end = start + span.doc_len as usize;
                        raw.extend(offsets[start..end].iter().map(|&v| high | u64::from(v)));
                    }
                    drop(spans);
                    drop(offsets);
                    raw.push(addr);
                    CompactRowAddressesBuilderState::Raw(raw)
                }
            }
            CompactRowAddressesBuilderState::Raw(mut raw) => {
                raw.push(addr);
                CompactRowAddressesBuilderState::Raw(raw)
            }
        };
    }

    fn push_slice(&mut self, values: &[u64]) {
        for &addr in values {
            self.push(addr);
        }
    }

    fn finish(self) -> CompactRowAddresses {
        match self.state {
            CompactRowAddressesBuilderState::Empty => CompactRowAddresses::Empty,
            CompactRowAddressesBuilderState::Runs { len, runs } => {
                if runs.len() == 1 {
                    CompactRowAddresses::SingleRun {
                        len,
                        base: runs[0].addr_start,
                    }
                } else {
                    CompactRowAddresses::ContiguousRuns {
                        len,
                        runs: runs.into_boxed_slice(),
                    }
                }
            }
            CompactRowAddressesBuilderState::FragmentOffsets { spans, offsets } => {
                CompactRowAddresses::FragmentOffsets {
                    spans: spans.into_boxed_slice(),
                    offsets: offsets.into_boxed_slice(),
                }
            }
            CompactRowAddressesBuilderState::Raw(raw) => {
                CompactRowAddresses::Raw(Arc::new(UInt64Array::from(raw)))
            }
        }
    }
}

/// One partition's immutable `DocId -> row address` column.
///
/// The independently weighed cache entry is the only long-lived owner. The
/// address projection keeps a weak handle and query-local guards upgrade it,
/// so cache eviction releases the column once in-flight queries finish.
#[derive(Debug)]
pub(super) struct CachedDocRowIds {
    pub(crate) row_ids: Arc<CompactRowAddresses>,
}

impl DeepSizeOf for CachedDocRowIds {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `Arc<T>::deep_size_of_children` already accounts for `size_of::<T>()`.
        self.row_ids.deep_size_of_children(context)
    }
}

/// Cache key for one partition's [`CachedDocRowIds`].
#[derive(Debug, Clone)]
pub(super) struct DocRowIdsKey {
    pub(crate) partition_id: u64,
}

impl CacheKey for DocRowIdsKey {
    type ValueType = CachedDocRowIds;

    fn key(&self) -> Cow<'_, str> {
        format!("doc-row-ids-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "DocRowIds"
    }
}

/// RAM-only cache key for one partition's immutable [`DocLengths`].
///
/// Owned and weighed by Moka when cache-backed so idle snapshots retain zero
/// strong references and cross-mapping opens share document lengths.
#[derive(Debug, Clone)]
pub(super) struct DocLengthsKey {
    pub(crate) partition_id: u64,
}

impl CacheKey for DocLengthsKey {
    type ValueType = DocLengths;

    fn key(&self) -> Cow<'_, str> {
        format!("doc-lengths-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "DocLengths"
    }
}

/// RAM-only mapping-scoped cache key for one partition's [`VersionAddressProjection`].
#[derive(Debug, Clone)]
pub(super) struct PartitionAddressProjectionKey {
    pub(crate) mapping_id: Uuid,
    pub(crate) partition_id: u64,
}

impl CacheKey for PartitionAddressProjectionKey {
    type ValueType = VersionAddressProjection;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "doc-address-projection-{}-{}",
            self.mapping_id, self.partition_id
        )
        .into()
    }

    fn type_name() -> &'static str {
        "PartitionAddressProjection"
    }
}

/// RAM-only mapping-scoped cache key for one partition's compact [`AddressDocIdLookup`].
#[derive(Debug, Clone)]
pub(super) struct PartitionReverseLookupKey {
    pub(crate) mapping_id: Uuid,
    pub(crate) partition_id: u64,
}

impl CacheKey for PartitionReverseLookupKey {
    type ValueType = AddressDocIdLookup;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "doc-reverse-lookup-{}-{}",
            self.mapping_id, self.partition_id
        )
        .into()
    }

    fn type_name() -> &'static str {
        "PartitionReverseLookup"
    }
}

#[derive(Debug)]
enum ExactDocLengths {
    /// V3 only: every doc has `dequantize_doc_length(norms[i]) == exact_len`. Heap: 0 B.
    ExactFromNorms,
    /// V3 only: `exact(i) = dequantize_doc_length(norms[i]) + residuals[i]` when
    /// `residuals[i] < u8::MAX`, else binary-search sorted `exceptions` by `doc_id`.
    NormResidualU8 {
        residuals: Box<[u8]>,
        exceptions: Box<[(u32, u32)]>,
    },
    /// V3 only: `exact(i) = dequantize_doc_length(norms[i]) + residuals[i]`.
    NormResidualU16(Box<[u16]>),
    /// V2 only (`quantized_scoring == false`): `max_len <= u8::MAX`.
    U8(Box<[u8]>),
    /// V2 only (`quantized_scoring == false`): `max_len <= u16::MAX`.
    U16(Box<[u16]>),
    /// Zero-copy fallback (`N < COMPACT_MIN_DOCS`, strict budgeted stores,
    /// `try_new_for_test` unnormalized V3, or dense `>1M`-token corpora).
    U32(ScalarBuffer<u32>),
}

impl DeepSizeOf for ExactDocLengths {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::ExactFromNorms => 0,
            Self::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                std::mem::size_of_val(residuals.as_ref())
                    + std::mem::size_of_val(exceptions.as_ref())
            }
            Self::NormResidualU16(residuals) => std::mem::size_of_val(residuals.as_ref()),
            Self::U8(values) => std::mem::size_of_val(values.as_ref()),
            Self::U16(values) => std::mem::size_of_val(values.as_ref()),
            Self::U32(values) => values.deep_size_of_children(context),
        }
    }
}

enum DocLengthsBuilderV3 {
    AllZero,
    ResidualU8 {
        residuals: Vec<u8>,
        exceptions: Vec<(u32, u32)>,
        max_residual: u32,
    },
    ResidualU16(Vec<u16>),
    RawU32(Vec<u32>),
}

enum DocLengthsBuilderV2 {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

enum DocLengthsBuilderMode {
    V3 {
        norms: Vec<u8>,
        exact: DocLengthsBuilderV3,
    },
    V2(DocLengthsBuilderV2),
}

struct DocLengthsBuilder {
    expected_num_docs: usize,
    doc_count: usize,
    total_tokens: u64,
    mode: DocLengthsBuilderMode,
}

impl DocLengthsBuilder {
    fn new(expected_num_docs: usize, quantized_scoring: bool) -> Self {
        let mode = if quantized_scoring {
            DocLengthsBuilderMode::V3 {
                norms: Vec::with_capacity(expected_num_docs),
                exact: DocLengthsBuilderV3::AllZero,
            }
        } else {
            DocLengthsBuilderMode::V2(DocLengthsBuilderV2::U8(Vec::with_capacity(
                expected_num_docs,
            )))
        };
        Self {
            expected_num_docs,
            doc_count: 0,
            total_tokens: 0,
            mode,
        }
    }

    fn push_slice(&mut self, values: &[u32], path: &str) -> Result<()> {
        for &length in values {
            self.total_tokens = self
                .total_tokens
                .checked_add(u64::from(length))
                .ok_or_else(|| corrupt_docs(path, format!("{NUM_TOKEN_COL} sum overflows u64")))?;
            let doc_id = self.doc_count as u32;
            self.doc_count += 1;
            match &mut self.mode {
                DocLengthsBuilderMode::V3 { norms, exact } => {
                    let norm = quantize_doc_length(length);
                    let base = dequantize_doc_length(norm);
                    let residual = length - base;
                    norms.push(norm);
                    let current = std::mem::replace(exact, DocLengthsBuilderV3::AllZero);
                    *exact = match current {
                        DocLengthsBuilderV3::AllZero => {
                            if residual == 0 {
                                DocLengthsBuilderV3::AllZero
                            } else {
                                let mut residuals = Vec::with_capacity(self.expected_num_docs);
                                residuals.resize(doc_id as usize, 0u8);
                                let mut exceptions = Vec::new();
                                if residual < u32::from(u8::MAX) {
                                    residuals.push(residual as u8);
                                } else {
                                    residuals.push(u8::MAX);
                                    exceptions.push((doc_id, length));
                                }
                                DocLengthsBuilderV3::ResidualU8 {
                                    residuals,
                                    exceptions,
                                    max_residual: residual,
                                }
                            }
                        }
                        DocLengthsBuilderV3::ResidualU8 {
                            mut residuals,
                            mut exceptions,
                            mut max_residual,
                        } => {
                            max_residual = max_residual.max(residual);
                            if residual < u32::from(u8::MAX) {
                                residuals.push(residual as u8);
                            } else {
                                residuals.push(u8::MAX);
                                exceptions.push((doc_id, length));
                            }
                            if exceptions.len().saturating_mul(8) >= self.expected_num_docs {
                                if max_residual <= u32::from(u16::MAX) {
                                    let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                    let mut exc_idx = 0usize;
                                    for (i, &r) in residuals.iter().enumerate() {
                                        if r < u8::MAX {
                                            promoted.push(u16::from(r));
                                        } else {
                                            let (_, exact_len) = exceptions[exc_idx];
                                            exc_idx += 1;
                                            let res = exact_len - dequantize_doc_length(norms[i]);
                                            promoted.push(res as u16);
                                        }
                                    }
                                    drop(residuals);
                                    drop(exceptions);
                                    DocLengthsBuilderV3::ResidualU16(promoted)
                                } else {
                                    let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                    let mut exc_idx = 0usize;
                                    for (i, &r) in residuals.iter().enumerate() {
                                        if r < u8::MAX {
                                            promoted.push(
                                                dequantize_doc_length(norms[i]) + u32::from(r),
                                            );
                                        } else {
                                            let (_, exact_len) = exceptions[exc_idx];
                                            exc_idx += 1;
                                            promoted.push(exact_len);
                                        }
                                    }
                                    drop(residuals);
                                    drop(exceptions);
                                    DocLengthsBuilderV3::RawU32(promoted)
                                }
                            } else {
                                DocLengthsBuilderV3::ResidualU8 {
                                    residuals,
                                    exceptions,
                                    max_residual,
                                }
                            }
                        }
                        DocLengthsBuilderV3::ResidualU16(mut residuals) => {
                            if residual <= u32::from(u16::MAX) {
                                residuals.push(residual as u16);
                                DocLengthsBuilderV3::ResidualU16(residuals)
                            } else {
                                let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                for (i, &r) in residuals.iter().enumerate() {
                                    promoted.push(dequantize_doc_length(norms[i]) + u32::from(r));
                                }
                                drop(residuals);
                                promoted.push(length);
                                DocLengthsBuilderV3::RawU32(promoted)
                            }
                        }
                        DocLengthsBuilderV3::RawU32(mut raw) => {
                            raw.push(length);
                            DocLengthsBuilderV3::RawU32(raw)
                        }
                    };
                }
                DocLengthsBuilderMode::V2(state) => {
                    let current = std::mem::replace(state, DocLengthsBuilderV2::U8(Vec::new()));
                    *state = match current {
                        DocLengthsBuilderV2::U8(mut vec) => {
                            if length <= u32::from(u8::MAX) {
                                vec.push(length as u8);
                                DocLengthsBuilderV2::U8(vec)
                            } else if length <= u32::from(u16::MAX) {
                                let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                promoted.extend(vec.into_iter().map(u16::from));
                                promoted.push(length as u16);
                                DocLengthsBuilderV2::U16(promoted)
                            } else {
                                let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                promoted.extend(vec.into_iter().map(u32::from));
                                promoted.push(length);
                                DocLengthsBuilderV2::U32(promoted)
                            }
                        }
                        DocLengthsBuilderV2::U16(mut vec) => {
                            if length <= u32::from(u16::MAX) {
                                vec.push(length as u16);
                                DocLengthsBuilderV2::U16(vec)
                            } else {
                                let mut promoted = Vec::with_capacity(self.expected_num_docs);
                                promoted.extend(vec.into_iter().map(u32::from));
                                promoted.push(length);
                                DocLengthsBuilderV2::U32(promoted)
                            }
                        }
                        DocLengthsBuilderV2::U32(mut vec) => {
                            vec.push(length);
                            DocLengthsBuilderV2::U32(vec)
                        }
                    };
                }
            }
        }
        Ok(())
    }

    fn finish(self, persisted_total_tokens: Option<u64>, path: &str) -> Result<DocLengths> {
        if self.doc_count != self.expected_num_docs {
            return Err(corrupt_docs(
                path,
                format!(
                    "{NUM_TOKEN_COL} has {} rows but the file footer reports {}",
                    self.doc_count, self.expected_num_docs
                ),
            ));
        }
        if let Some(expected) = persisted_total_tokens
            && expected != self.total_tokens
        {
            return Err(corrupt_docs(
                path,
                format!(
                    "{TOTAL_TOKENS_KEY} metadata is {expected}, but {NUM_TOKEN_COL} sums to {}",
                    self.total_tokens
                ),
            ));
        }
        match self.mode {
            DocLengthsBuilderMode::V3 { norms, exact } => {
                let values = match exact {
                    DocLengthsBuilderV3::AllZero => ExactDocLengths::ExactFromNorms,
                    DocLengthsBuilderV3::ResidualU8 {
                        residuals,
                        exceptions,
                        ..
                    } => ExactDocLengths::NormResidualU8 {
                        residuals: residuals.into_boxed_slice(),
                        exceptions: exceptions.into_boxed_slice(),
                    },
                    DocLengthsBuilderV3::ResidualU16(residuals) => {
                        ExactDocLengths::NormResidualU16(residuals.into_boxed_slice())
                    }
                    DocLengthsBuilderV3::RawU32(raw) => {
                        ExactDocLengths::U32(ScalarBuffer::from(raw))
                    }
                };
                Ok(DocLengths {
                    num_docs: self.doc_count,
                    values,
                    total_tokens: self.total_tokens,
                    quantized_scoring: true,
                    norms: OnceLock::from(norms.into_boxed_slice()),
                    admitted_norms: None,
                })
            }
            DocLengthsBuilderMode::V2(state) => {
                let values = match state {
                    DocLengthsBuilderV2::U8(vec) => ExactDocLengths::U8(vec.into_boxed_slice()),
                    DocLengthsBuilderV2::U16(vec) => ExactDocLengths::U16(vec.into_boxed_slice()),
                    DocLengthsBuilderV2::U32(vec) => ExactDocLengths::U32(ScalarBuffer::from(vec)),
                };
                Ok(DocLengths {
                    num_docs: self.doc_count,
                    values,
                    total_tokens: self.total_tokens,
                    quantized_scoring: false,
                    norms: OnceLock::new(),
                    admitted_norms: None,
                })
            }
        }
    }
}

/// Exact document lengths plus the optional quantized scoring representation.
pub(super) struct DocLengths {
    num_docs: usize,
    values: ExactDocLengths,
    total_tokens: u64,
    quantized_scoring: bool,
    norms: OnceLock<Box<[u8]>>,
    admitted_norms: Option<Box<dyn Send + Sync>>,
}

impl std::fmt::Debug for DocLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocLengths")
            .field("num_docs", &self.num_docs)
            .field("total_tokens", &self.total_tokens)
            .field("quantized_scoring", &self.quantized_scoring)
            .finish()
    }
}

impl DeepSizeOf for DocLengths {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Conservatively charge quantized `norms` at insert time so lazy
        // `OnceLock` initialization never exceeds Moka's recorded weight.
        self.values.deep_size_of_children(context)
            + if self.quantized_scoring {
                self.num_docs
            } else {
                0
            }
    }
}

impl DocLengths {
    fn try_new(
        values: ScalarBuffer<u32>,
        expected_num_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        if values.len() != expected_num_docs {
            return Err(corrupt_docs(
                path,
                format!(
                    "{NUM_TOKEN_COL} has {} rows but the file footer reports {expected_num_docs}",
                    values.len()
                ),
            ));
        }
        let total_tokens = values.iter().try_fold(0_u64, |total, &value| {
            total
                .checked_add(u64::from(value))
                .ok_or_else(|| corrupt_docs(path, format!("{NUM_TOKEN_COL} sum overflows u64")))
        })?;
        if let Some(expected) = persisted_total_tokens
            && expected != total_tokens
        {
            return Err(corrupt_docs(
                path,
                format!(
                    "{TOTAL_TOKENS_KEY} metadata is {expected}, but {NUM_TOKEN_COL} sums to {total_tokens}"
                ),
            ));
        }
        let num_docs = values.len();
        Ok(Self {
            num_docs,
            values: ExactDocLengths::U32(values),
            total_tokens,
            quantized_scoring,
            norms: OnceLock::new(),
            admitted_norms: None,
        })
    }

    fn try_new_compact(
        values: &[u32],
        expected_num_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        let mut builder = DocLengthsBuilder::new(expected_num_docs, quantized_scoring);
        builder.push_slice(values, path)?;
        builder.finish(persisted_total_tokens, path)
    }

    pub(crate) fn len(&self) -> usize {
        self.num_docs
    }

    pub(crate) fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub(super) fn pin_for_search(
        self: &Arc<Self>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Vec<Arc<MemoryReservation>>> {
        let Some(memory) = memory else {
            return Ok(Vec::new());
        };
        let mut allocations = PostingAllocations::default();
        match &self.values {
            ExactDocLengths::ExactFromNorms => {}
            ExactDocLengths::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                allocations.add(
                    residuals.as_ptr() as usize,
                    std::mem::size_of_val(residuals.as_ref()),
                );
                allocations.add(
                    exceptions.as_ptr() as usize,
                    std::mem::size_of_val(exceptions.as_ref()),
                );
            }
            ExactDocLengths::NormResidualU16(residuals) => {
                allocations.add(
                    residuals.as_ptr() as usize,
                    std::mem::size_of_val(residuals.as_ref()),
                );
            }
            ExactDocLengths::U8(values) => {
                allocations.add(
                    values.as_ptr() as usize,
                    std::mem::size_of_val(values.as_ref()),
                );
            }
            ExactDocLengths::U16(values) => {
                allocations.add(
                    values.as_ptr() as usize,
                    std::mem::size_of_val(values.as_ref()),
                );
            }
            ExactDocLengths::U32(values) => {
                let buffer = values.inner();
                allocations.add(buffer.data_ptr().as_ptr() as usize, buffer.capacity());
            }
        }
        if self.quantized_scoring && self.admitted_norms.is_none() {
            if let Some(norms) = self.norms.get() {
                allocations.add(
                    norms.as_ptr() as usize,
                    std::mem::size_of_val(norms.as_ref()),
                );
                allocations.add(
                    Arc::as_ptr(self) as usize,
                    2 * size_of::<usize>() + size_of::<Self>(),
                );
            } else {
                allocations.add(
                    Arc::as_ptr(self) as usize,
                    2 * size_of::<usize>() + size_of::<Self>() + self.num_docs,
                );
            }
        } else {
            allocations.add(
                Arc::as_ptr(self) as usize,
                2 * size_of::<usize>() + size_of::<Self>(),
            );
        }
        memory.pin_lengths(allocations)
    }

    #[inline]
    pub(crate) fn exact(&self, doc_id: DocId) -> u32 {
        let index = doc_id.as_usize();
        match &self.values {
            ExactDocLengths::ExactFromNorms => {
                let norms = self
                    .norms
                    .get()
                    .expect("ExactFromNorms requires initialized norms");
                dequantize_doc_length(norms[index])
            }
            ExactDocLengths::NormResidualU8 {
                residuals,
                exceptions,
            } => {
                let residual = residuals[index];
                if residual < u8::MAX {
                    let norms = self
                        .norms
                        .get()
                        .expect("NormResidualU8 requires initialized norms");
                    dequantize_doc_length(norms[index]) + u32::from(residual)
                } else {
                    let pos = exceptions
                        .binary_search_by_key(&doc_id.get(), |&(id, _)| id)
                        .expect("NormResidualU8 exception table missing sentinel doc_id");
                    exceptions[pos].1
                }
            }
            ExactDocLengths::NormResidualU16(residuals) => {
                let norms = self
                    .norms
                    .get()
                    .expect("NormResidualU16 requires initialized norms");
                dequantize_doc_length(norms[index]) + u32::from(residuals[index])
            }
            ExactDocLengths::U8(values) => u32::from(values[index]),
            ExactDocLengths::U16(values) => u32::from(values[index]),
            ExactDocLengths::U32(values) => values[index],
        }
    }

    pub(crate) fn scoring_norms(&self) -> Option<&[u8]> {
        if !self.quantized_scoring {
            return None;
        }
        Some(
            self.norms
                .get_or_init(|| {
                    (0..self.num_docs)
                        .map(|index| quantize_doc_length(self.exact(DocId::new(index as u32))))
                        .collect()
                })
                .as_ref(),
        )
    }

    #[cfg(test)]
    pub(super) fn try_new_for_test(
        lengths: ScalarBuffer<u32>,
        expected_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        Self::try_new(
            lengths,
            expected_docs,
            persisted_total_tokens,
            quantized_scoring,
            path,
        )
    }

    pub(super) fn scoring_ready(&self) -> bool {
        !self.quantized_scoring || self.norms.get().is_some()
    }

    #[inline]
    pub(crate) fn scoring(&self, doc_id: DocId) -> u32 {
        match self.scoring_norms() {
            Some(norms) => dequantize_doc_length(norms[doc_id.as_usize()]),
            None => self.exact(doc_id),
        }
    }
}

#[derive(Debug)]
enum AddressValues {
    Shared { len: usize },
    Owned(Arc<CompactRowAddresses>),
}

impl AddressValues {
    fn len(&self) -> usize {
        match self {
            Self::Shared { len } => *len,
            Self::Owned(values) => values.len(),
        }
    }
}

impl DeepSizeOf for AddressValues {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Shared { .. } => 0,
            // `Arc<T>::deep_size_of_children` already accounts for `size_of::<T>()`.
            Self::Owned(values) => values.deep_size_of_children(context),
        }
    }
}

#[inline]
fn next_live_doc(live: &RoaringBitmap, from: u32, end_excl: u32) -> Option<u32> {
    if from >= end_excl {
        return None;
    }
    if live.contains(from) {
        return Some(from);
    }
    let mut iter = live.iter();
    iter.advance_to(from);
    iter.next().filter(|&doc_id| doc_id < end_excl)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AddressLookupRun {
    start_doc_id: u32,
    end_doc_id: u32,
    min_addr: u64,
    max_addr: u64,
    all_live: bool,
    all_slots_monotonic: bool,
}

impl AddressLookupRun {
    fn check_slots_monotonic(
        projection: &ResidentAddressProjection,
        start_doc_id: u32,
        end_doc_id: u32,
        all_live: bool,
    ) -> bool {
        if all_live || end_doc_id <= start_doc_id.saturating_add(1) {
            return true;
        }
        if matches!(
            &projection.addresses,
            ResidentAddressValues::Shared { values, .. } | ResidentAddressValues::Owned(values)
                if matches!(values.as_ref(), CompactRowAddresses::SingleRun { .. })
        ) {
            return true;
        }
        let mut prev = projection.stored_address(start_doc_id as usize);
        for doc_id in (start_doc_id + 1)..end_doc_id {
            let cur = projection.stored_address(doc_id as usize);
            if cur < prev {
                return false;
            }
            prev = cur;
        }
        true
    }

    fn doc_id_range_for_addresses(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
    ) -> Range<u32> {
        if end < self.min_addr || start > self.max_addr || self.start_doc_id >= self.end_doc_id {
            return 0..0;
        }
        if self.all_live || self.all_slots_monotonic {
            let first = if start <= self.min_addr {
                self.start_doc_id
            } else {
                let mut l = self.start_doc_id;
                let mut r = self.end_doc_id;
                while l < r {
                    let m = l + (r - l) / 2;
                    if projection.stored_address(m as usize) < start {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                l
            };
            if first >= self.end_doc_id {
                return 0..0;
            }
            if start == end {
                if projection.stored_address(first as usize) != start {
                    return 0..0;
                }
                let mut last = first + 1;
                while last < self.end_doc_id && projection.stored_address(last as usize) == start {
                    last += 1;
                }
                return first..last;
            }
            let after_last = if end >= self.max_addr {
                self.end_doc_id
            } else {
                let mut l = first;
                let mut r = self.end_doc_id;
                while l < r {
                    let m = l + (r - l) / 2;
                    if projection.stored_address(m as usize) <= end {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                l
            };
            return first..after_last;
        }

        // Sparse run with non-monotonic dead-slot fills: binary-search over
        // `doc_id` using `contains`/`advance_to` (O(log N * log containers),
        // zero `RoaringBitmap::select()` or `len()` scans).
        let live = projection
            .projection
            .live_docs
            .as_deref()
            .expect("sparse AddressLookupRun requires live_docs");
        let first = if start <= self.min_addr {
            self.start_doc_id
        } else {
            let mut l = self.start_doc_id;
            let mut r = self.end_doc_id;
            let mut ans = self.end_doc_id;
            while l < r {
                let m = l + (r - l) / 2;
                match next_live_doc(live, m, r) {
                    Some(d) => {
                        if projection.stored_address(d as usize) < start {
                            l = d + 1;
                        } else {
                            ans = d;
                            r = m;
                        }
                    }
                    None => {
                        r = m;
                    }
                }
            }
            ans
        };
        if first >= self.end_doc_id {
            return 0..0;
        }
        if start == end {
            if projection.stored_address(first as usize) != start {
                return 0..0;
            }
            let mut last = first + 1;
            if last < self.end_doc_id {
                let mut iter = live.iter();
                iter.advance_to(last);
                for doc_id in iter {
                    if doc_id >= self.end_doc_id
                        || projection.stored_address(doc_id as usize) != start
                    {
                        break;
                    }
                    last = doc_id + 1;
                }
            }
            return first..last;
        }
        let after_last = if end >= self.max_addr {
            self.end_doc_id
        } else {
            let mut l = first;
            let mut r = self.end_doc_id;
            let mut ans = self.end_doc_id;
            while l < r {
                let m = l + (r - l) / 2;
                match next_live_doc(live, m, r) {
                    Some(d) => {
                        if projection.stored_address(d as usize) <= end {
                            l = d + 1;
                        } else {
                            ans = d;
                            r = m;
                        }
                    }
                    None => {
                        r = m;
                    }
                }
            }
            ans
        };
        first..after_last
    }

    fn for_each_live_in_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        mut visit: impl FnMut(u32),
    ) {
        let range = self.doc_id_range_for_addresses(projection, start, end);
        if range.is_empty() {
            return;
        }
        if self.all_live {
            for doc_id in range {
                visit(doc_id);
            }
        } else {
            let live = projection
                .projection
                .live_docs
                .as_deref()
                .expect("sparse AddressLookupRun requires live_docs");
            if range.end - range.start == 1 {
                if live.contains(range.start) {
                    visit(range.start);
                }
            } else {
                for doc_id in live.range(range) {
                    visit(doc_id);
                }
            }
        }
    }

    fn insert_live_in_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        selected: &mut RoaringBitmap,
    ) {
        let range = self.doc_id_range_for_addresses(projection, start, end);
        if range.is_empty() {
            return;
        }
        if self.all_live {
            selected.insert_range(range);
        } else {
            let live = projection
                .projection
                .live_docs
                .as_deref()
                .expect("sparse AddressLookupRun requires live_docs");
            if range.end - range.start == 1 {
                if live.contains(range.start) {
                    selected.insert(range.start);
                }
            } else {
                for doc_id in live.range(range) {
                    selected.insert(doc_id);
                }
            }
        }
    }

    fn iter_live_at<'a>(
        &self,
        projection: &'a ResidentAddressProjection,
        address: u64,
    ) -> AddressDocIdsIter<'a> {
        let range = self.doc_id_range_for_addresses(projection, address, address);
        if range.is_empty() {
            return AddressDocIdsIter::Empty;
        }
        if self.all_live {
            AddressDocIdsIter::DenseRange(range)
        } else {
            let live = projection
                .projection
                .live_docs
                .as_deref()
                .expect("sparse AddressLookupRun requires live_docs");
            if range.end - range.start == 1 {
                if live.contains(range.start) {
                    AddressDocIdsIter::DenseRange(range)
                } else {
                    AddressDocIdsIter::Empty
                }
            } else {
                AddressDocIdsIter::SparseRange(live.range(range))
            }
        }
    }
}

/// Iterator over live `DocId`s matching a single row address.
pub(super) enum AddressDocIdsIter<'a> {
    Empty,
    DenseRange(Range<u32>),
    SparseRange(roaring::bitmap::Iter<'a>),
    Slice { slice: &'a [u32], index: usize },
    Collected(std::vec::IntoIter<u32>),
}

impl Iterator for AddressDocIdsIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::DenseRange(range) => range.next(),
            Self::SparseRange(iter) => iter.next(),
            Self::Slice { slice, index } => {
                if *index < slice.len() {
                    let doc_id = slice[*index];
                    *index += 1;
                    Some(doc_id)
                } else {
                    None
                }
            }
            Self::Collected(iter) => iter.next(),
        }
    }
}

/// A compact address-sorted view of the live DocIds in a projection.
///
/// Ordered, remapped-monotonic, disjoint-run, and low-fanout parallel-built
/// (`<= 16` overlapping runs) partitions avoid allocating a `4N` permutation.
/// Arbitrary permutations fall back to `Sorted(Box<[u32]>)`.
#[derive(Debug)]
pub(super) enum AddressDocIdLookup {
    Identity,
    MonotonicLive(Option<AddressLookupRun>),
    DisjointRuns(Box<[AddressLookupRun]>),
    OverlappingRuns(Box<[AddressLookupRun]>),
    Sorted(Box<[u32]>),
}

impl DeepSizeOf for AddressDocIdLookup {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Identity | Self::MonotonicLive(_) => 0,
            Self::DisjointRuns(runs) | Self::OverlappingRuns(runs) => {
                std::mem::size_of_val(runs.as_ref())
            }
            Self::Sorted(doc_ids) => std::mem::size_of_val(doc_ids.as_ref()),
        }
    }
}

impl AddressDocIdLookup {
    fn build(projection: &ResidentAddressProjection) -> Self {
        let live_len = projection.live_len();
        let sparse_live = projection
            .projection
            .live_docs
            .as_ref()
            .filter(|live| live.len() as usize != projection.len());
        if live_len == 0 {
            return if sparse_live.is_some() {
                Self::MonotonicLive(None)
            } else {
                Self::Identity
            };
        }

        // Cap run metadata at `<= 2 * live_len` bytes (`<= 4,096` runs) and drop
        // `runs` before allocating `Sorted`, keeping peak strictly `<= 4 * live_len`.
        let max_runs = (live_len / 16).min(MAX_COMPACT_RUNS);
        let mut runs: Vec<AddressLookupRun> = Vec::new();
        let mut run_start_doc_id = 0u32;
        let mut run_live_count = 0u32;
        let mut run_min_addr = 0u64;
        let mut prev: Option<(u32, u64)> = None;
        let mut exceeded = false;

        let mut visit = |doc_id: u32| -> bool {
            let addr = projection.stored_address(doc_id as usize);
            match prev {
                None => {
                    run_start_doc_id = doc_id;
                    run_live_count = 1;
                    run_min_addr = addr;
                    prev = Some((doc_id, addr));
                    true
                }
                Some((prev_doc_id, prev_addr)) => {
                    if addr >= prev_addr {
                        run_live_count = run_live_count.saturating_add(1);
                        prev = Some((doc_id, addr));
                        true
                    } else {
                        if runs.len() + 1 >= max_runs {
                            exceeded = true;
                            return false;
                        }
                        let Some(end_doc_id) = prev_doc_id.checked_add(1) else {
                            exceeded = true;
                            return false;
                        };
                        let all_live = sparse_live.is_none()
                            || run_live_count == end_doc_id - run_start_doc_id;
                        let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                            projection,
                            run_start_doc_id,
                            end_doc_id,
                            all_live,
                        );
                        runs.push(AddressLookupRun {
                            start_doc_id: run_start_doc_id,
                            end_doc_id,
                            min_addr: run_min_addr,
                            max_addr: prev_addr,
                            all_live,
                            all_slots_monotonic,
                        });
                        run_start_doc_id = doc_id;
                        run_live_count = 1;
                        run_min_addr = addr;
                        prev = Some((doc_id, addr));
                        true
                    }
                }
            }
        };

        match sparse_live {
            Some(live) => {
                for doc_id in live.iter() {
                    if !visit(doc_id) {
                        break;
                    }
                }
            }
            None => {
                for doc_id in 0..projection.len() {
                    if !visit(doc_id as u32) {
                        break;
                    }
                }
            }
        }

        if !exceeded && runs.is_empty() {
            if sparse_live.is_none() {
                return Self::Identity;
            }
            if let Some((last_doc_id, last_addr)) = prev
                && let Some(end_doc_id) = last_doc_id.checked_add(1)
            {
                let all_live = run_live_count == end_doc_id - run_start_doc_id;
                let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                    projection,
                    run_start_doc_id,
                    end_doc_id,
                    all_live,
                );
                return Self::MonotonicLive(Some(AddressLookupRun {
                    start_doc_id: run_start_doc_id,
                    end_doc_id,
                    min_addr: run_min_addr,
                    max_addr: last_addr,
                    all_live,
                    all_slots_monotonic,
                }));
            }
        }

        if !exceeded
            && let Some((last_doc_id, last_addr)) = prev
            && let Some(end_doc_id) = last_doc_id.checked_add(1)
        {
            let all_live = sparse_live.is_none() || run_live_count == end_doc_id - run_start_doc_id;
            let all_slots_monotonic = AddressLookupRun::check_slots_monotonic(
                projection,
                run_start_doc_id,
                end_doc_id,
                all_live,
            );
            runs.push(AddressLookupRun {
                start_doc_id: run_start_doc_id,
                end_doc_id,
                min_addr: run_min_addr,
                max_addr: last_addr,
                all_live,
                all_slots_monotonic,
            });
            runs.sort_unstable_by_key(|run| (run.min_addr, run.max_addr, run.start_doc_id));
            let disjoint = runs
                .windows(2)
                .all(|pair| pair[0].max_addr < pair[1].min_addr);
            if disjoint {
                return Self::DisjointRuns(runs.into_boxed_slice());
            }
            if runs.len() <= MAX_OVERLAPPING_LOOKUP_RUNS {
                return Self::OverlappingRuns(runs.into_boxed_slice());
            }
        }

        // Explicitly drop run metadata before allocating the `4N` fallback.
        drop(runs);
        let mut doc_ids = match projection.projection.live_docs.as_ref() {
            Some(live_docs) => live_docs.iter().collect::<Vec<_>>(),
            None => (0..projection.len() as u32).collect::<Vec<_>>(),
        };
        doc_ids
            .sort_unstable_by_key(|&doc_id| (projection.stored_address(doc_id as usize), doc_id));
        Self::Sorted(doc_ids.into_boxed_slice())
    }

    fn partition_point_linear(
        projection: &ResidentAddressProjection,
        len: usize,
        mut doc_at: impl FnMut(usize) -> u32,
        mut predicate: impl FnMut(u64) -> bool,
    ) -> usize {
        let mut left = 0;
        let mut right = len;
        while left < right {
            let middle = left + (right - left) / 2;
            if predicate(projection.stored_address(doc_at(middle) as usize)) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        left
    }

    fn range_linear(
        projection: &ResidentAddressProjection,
        len: usize,
        mut doc_at: impl FnMut(usize) -> u32,
        start: u64,
        end: u64,
    ) -> Range<usize> {
        let first = Self::partition_point_linear(projection, len, &mut doc_at, |addr| addr < start);
        if start == end {
            if first >= len || projection.stored_address(doc_at(first) as usize) != start {
                return first..first;
            }
            let mut last = first + 1;
            while last < len && projection.stored_address(doc_at(last) as usize) == start {
                last += 1;
            }
            return first..last;
        }
        let after_last =
            Self::partition_point_linear(projection, len, &mut doc_at, |addr| addr <= end);
        first..after_last
    }

    /// The positions of every live DocId whose address falls in `start..=end`.
    /// Only valid for dense linear views (`Identity`, `Sorted`).
    fn positions_in_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
    ) -> Range<usize> {
        match self {
            Self::Identity => {
                Self::range_linear(projection, projection.len(), |pos| pos as u32, start, end)
            }
            Self::Sorted(doc_ids) => {
                Self::range_linear(projection, doc_ids.len(), |pos| doc_ids[pos], start, end)
            }
            Self::MonotonicLive(_) | Self::DisjointRuns(_) | Self::OverlappingRuns(_) => {
                unreachable!("positions_in_address_range is only valid on dense linear views")
            }
        }
    }

    fn address_bounds(&self, projection: &ResidentAddressProjection) -> (u64, u64) {
        match self {
            Self::Identity => {
                if projection.len() == 0 {
                    (1, 0)
                } else {
                    (
                        projection.stored_address(0),
                        projection.stored_address(projection.len() - 1),
                    )
                }
            }
            Self::MonotonicLive(None) => (1, 0),
            Self::MonotonicLive(Some(run)) => (run.min_addr, run.max_addr),
            Self::DisjointRuns(runs) => (runs[0].min_addr, runs[runs.len() - 1].max_addr),
            Self::OverlappingRuns(runs) => (
                runs[0].min_addr,
                runs.iter().map(|run| run.max_addr).max().unwrap_or(0),
            ),
            Self::Sorted(doc_ids) => {
                if doc_ids.is_empty() {
                    (1, 0)
                } else {
                    (
                        projection.stored_address(doc_ids[0] as usize),
                        projection.stored_address(doc_ids[doc_ids.len() - 1] as usize),
                    )
                }
            }
        }
    }

    fn for_each_doc_id_at(
        &self,
        projection: &ResidentAddressProjection,
        address: u64,
        mut visit: impl FnMut(u32),
    ) {
        match self {
            Self::Identity => {
                for pos in self.positions_in_address_range(projection, address, address) {
                    visit(pos as u32);
                }
            }
            Self::MonotonicLive(None) => {}
            Self::MonotonicLive(Some(run)) => {
                run.for_each_live_in_range(projection, address, address, visit);
            }
            Self::DisjointRuns(runs) => {
                let idx = runs.partition_point(|run| run.max_addr < address);
                if idx < runs.len() && runs[idx].min_addr <= address {
                    runs[idx].for_each_live_in_range(projection, address, address, visit);
                }
            }
            Self::OverlappingRuns(runs) => {
                for run in runs.iter() {
                    if run.min_addr > address {
                        break;
                    }
                    if run.max_addr < address {
                        continue;
                    }
                    run.for_each_live_in_range(projection, address, address, &mut visit);
                }
            }
            Self::Sorted(doc_ids) => {
                for pos in self.positions_in_address_range(projection, address, address) {
                    visit(doc_ids[pos]);
                }
            }
        }
    }

    fn doc_ids_at<'a>(
        &'a self,
        projection: &'a ResidentAddressProjection,
        address: u64,
    ) -> AddressDocIdsIter<'a> {
        match self {
            Self::Identity => {
                let range = self.positions_in_address_range(projection, address, address);
                AddressDocIdsIter::DenseRange(range.start as u32..range.end as u32)
            }
            Self::MonotonicLive(None) => AddressDocIdsIter::Empty,
            Self::MonotonicLive(Some(run)) => run.iter_live_at(projection, address),
            Self::DisjointRuns(runs) => {
                let idx = runs.partition_point(|run| run.max_addr < address);
                if idx < runs.len() && runs[idx].min_addr <= address {
                    runs[idx].iter_live_at(projection, address)
                } else {
                    AddressDocIdsIter::Empty
                }
            }
            Self::OverlappingRuns(runs) => {
                let mut matched = Vec::new();
                for run in runs.iter() {
                    if run.min_addr > address {
                        break;
                    }
                    if run.max_addr < address {
                        continue;
                    }
                    run.for_each_live_in_range(projection, address, address, |doc_id| {
                        matched.push(doc_id);
                    });
                }
                if matched.len() > 1 {
                    matched.sort_unstable();
                }
                AddressDocIdsIter::Collected(matched.into_iter())
            }
            Self::Sorted(doc_ids) => {
                let range = self.positions_in_address_range(projection, address, address);
                AddressDocIdsIter::Slice {
                    slice: &doc_ids[range],
                    index: 0,
                }
            }
        }
    }

    fn num_distinct_rows(&self, projection: &ResidentAddressProjection) -> usize {
        match self {
            Self::Identity => {
                count_row_id_runs((0..projection.len()).map(|i| projection.stored_address(i)))
            }
            Self::MonotonicLive(None) => 0,
            Self::MonotonicLive(Some(run)) => {
                if run.all_live {
                    count_row_id_runs(
                        (run.start_doc_id..run.end_doc_id)
                            .map(|d| projection.stored_address(d as usize)),
                    )
                } else {
                    let live = projection
                        .projection
                        .live_docs
                        .as_deref()
                        .expect("sparse MonotonicLive requires live_docs");
                    count_row_id_runs(
                        live.range(run.start_doc_id..run.end_doc_id)
                            .map(|d| projection.stored_address(d as usize)),
                    )
                }
            }
            Self::DisjointRuns(runs) => runs
                .iter()
                .map(|run| {
                    if run.all_live {
                        count_row_id_runs(
                            (run.start_doc_id..run.end_doc_id)
                                .map(|d| projection.stored_address(d as usize)),
                        )
                    } else {
                        let live = projection
                            .projection
                            .live_docs
                            .as_deref()
                            .expect("sparse DisjointRuns requires live_docs");
                        count_row_id_runs(
                            live.range(run.start_doc_id..run.end_doc_id)
                                .map(|d| projection.stored_address(d as usize)),
                        )
                    }
                })
                .sum(),
            Self::OverlappingRuns(runs) => {
                enum RunIter<'a> {
                    Dense(Range<u32>),
                    Sparse(roaring::bitmap::Iter<'a>),
                }
                impl Iterator for RunIter<'_> {
                    type Item = u32;
                    fn next(&mut self) -> Option<u32> {
                        match self {
                            Self::Dense(range) => range.next(),
                            Self::Sparse(iter) => iter.next(),
                        }
                    }
                }
                let mut iters: Vec<RunIter<'_>> = runs
                    .iter()
                    .map(|run| {
                        if run.all_live {
                            RunIter::Dense(run.start_doc_id..run.end_doc_id)
                        } else {
                            let live = projection
                                .projection
                                .live_docs
                                .as_deref()
                                .expect("sparse OverlappingRuns requires live_docs");
                            RunIter::Sparse(live.range(run.start_doc_id..run.end_doc_id))
                        }
                    })
                    .collect();
                let mut heap: BinaryHeap<Reverse<(u64, usize)>> =
                    BinaryHeap::with_capacity(runs.len());
                for (run_idx, iter) in iters.iter_mut().enumerate() {
                    if let Some(doc_id) = iter.next() {
                        heap.push(Reverse((
                            projection.stored_address(doc_id as usize),
                            run_idx,
                        )));
                    }
                }
                let mut distinct = 0usize;
                let mut prev_addr: Option<u64> = None;
                while let Some(Reverse((addr, run_idx))) = heap.pop() {
                    if prev_addr != Some(addr) {
                        distinct += 1;
                        prev_addr = Some(addr);
                    }
                    if let Some(next_doc) = iters[run_idx].next() {
                        heap.push(Reverse((
                            projection.stored_address(next_doc as usize),
                            run_idx,
                        )));
                    }
                }
                distinct
            }
            Self::Sorted(doc_ids) => count_row_id_runs(
                doc_ids
                    .iter()
                    .map(|&doc_id| projection.stored_address(doc_id as usize)),
            ),
        }
    }

    fn insert_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        selected: &mut RoaringBitmap,
    ) {
        match self {
            Self::Identity => {
                let range = self.positions_in_address_range(projection, start, end);
                if !range.is_empty() {
                    selected.insert_range(range.start as u32..range.end as u32);
                }
            }
            Self::MonotonicLive(None) => {}
            Self::MonotonicLive(Some(run)) => {
                run.insert_live_in_range(projection, start, end, selected);
            }
            Self::DisjointRuns(runs) => {
                let mut idx = runs.partition_point(|run| run.max_addr < start);
                while idx < runs.len() && runs[idx].min_addr <= end {
                    runs[idx].insert_live_in_range(projection, start, end, selected);
                    idx += 1;
                }
            }
            Self::OverlappingRuns(runs) => {
                for run in runs.iter() {
                    if run.min_addr > end {
                        break;
                    }
                    if run.max_addr < start {
                        continue;
                    }
                    run.insert_live_in_range(projection, start, end, selected);
                }
            }
            Self::Sorted(doc_ids) => {
                for position in self.positions_in_address_range(projection, start, end) {
                    selected.insert(doc_ids[position]);
                }
            }
        }
    }

    fn matching_doc_ids(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &RowAddrTreeMap,
    ) -> RoaringBitmap {
        let mut selected = RoaringBitmap::new();
        for (&fragment_id, selection) in addresses.iter() {
            match selection {
                RowAddrSelection::Full => {
                    let start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
                    let end = u64::from(RowAddress::new_from_parts(fragment_id, u32::MAX));
                    self.insert_address_range(projection, start, end, &mut selected);
                }
                RowAddrSelection::Partial(offsets) => {
                    let mut offsets = offsets.iter();
                    while let Some(range) = offsets.next_range() {
                        let start =
                            u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                        let end = u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                        self.insert_address_range(projection, start, end, &mut selected);
                    }
                }
            }
        }
        selected
    }

    fn matching_sorted_addresses(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &[u64],
    ) -> std::result::Result<RoaringBitmap, RowAddressProjectionOrderError> {
        let mut selected = RoaringBitmap::new();
        for &address in addresses {
            let mut first: Option<u32> = None;
            let mut second: Option<u32> = None;
            self.for_each_doc_id_at(projection, address, |doc_id| match (first, second) {
                (None, _) => first = Some(doc_id),
                (Some(a), None) => {
                    if doc_id < a {
                        second = Some(a);
                        first = Some(doc_id);
                    } else {
                        second = Some(doc_id);
                    }
                }
                (Some(a), Some(b)) => {
                    if doc_id < a {
                        second = Some(a);
                        first = Some(doc_id);
                    } else if doc_id < b {
                        second = Some(doc_id);
                    }
                }
            });
            if let (Some(first_doc_id), Some(duplicate_doc_id)) = (first, second) {
                return Err(RowAddressProjectionOrderError::Duplicate {
                    first_doc_id: DocId::new(first_doc_id),
                    duplicate_doc_id: DocId::new(duplicate_doc_id),
                    address: RowAddress::new_from_u64(address),
                });
            }
            if let Some(doc_id) = first {
                selected.insert(doc_id);
            }
        }
        Ok(selected)
    }

    fn visibility(
        &self,
        projection: &ResidentAddressProjection,
        mask: &RowAddrMask,
    ) -> DocVisibility {
        match mask {
            RowAddrMask::AllowList(allowed) => {
                DocVisibility::Selected(Arc::new(self.matching_doc_ids(projection, allowed)))
            }
            RowAddrMask::BlockList(blocked) => {
                let blocked = self.matching_doc_ids(projection, blocked);
                let mut selected = (*projection.live_doc_ids()).clone();
                selected -= &blocked;
                DocVisibility::Selected(Arc::new(selected))
            }
        }
    }
}

/// Addresses projected into the dataset version that opened the index.
#[derive(Debug)]
pub(super) struct VersionAddressProjection {
    addresses: AddressValues,
    /// `None` means every slot is live.  Deleted documents retain their DocId
    /// slot but are absent from this bitmap.
    live_docs: Option<Arc<RoaringBitmap>>,
    doc_ids_by_address: OnceCell<Arc<AddressDocIdLookup>>,
    /// Inclusive live bounds in this version's row-ID domain, computed lazily.
    live_address_hull: OnceCell<Option<(u64, u64)>>,
    /// Lazily cached piecewise-monotonic decomposition of live row addresses
    /// into strictly increasing runs (`K <= MAX_MONOTONIC_ADDRESS_RUNS`), used
    /// by cursor-guided search-after pruning on parallel-built inverted indices.
    monotonic_runs: std::sync::OnceLock<Option<Arc<MonotonicRowAddressRuns>>>,
    ordered_validation: Arc<AtomicU8>,
    /// Upper-bound candidate work materialized while order is still unknown.
    /// Once this exceeds the normal one-query flat-search budget, the next
    /// mapper pays for one reusable ordered validation instead.
    materialized_candidate_cost: AtomicUsize,
    #[cfg(test)]
    ordered_validation_visited_docs: AtomicUsize,
}

#[derive(Debug, Clone)]
struct ReverseLookupCacheBinding {
    index_cache: WeakLanceCache,
    mapping_id: Uuid,
    partition_id: u64,
    shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
}

/// A query-scoped projection guard. Shared addresses remain alive only while
/// this guard or their independently weighed cache entry owns the Arrow column.
#[derive(Debug, Clone)]
pub(super) struct ResidentAddressProjection {
    projection: Arc<VersionAddressProjection>,
    addresses: ResidentAddressValues,
    reverse_lookup_cache: Option<ReverseLookupCacheBinding>,
}

#[derive(Debug, Clone)]
enum ResidentAddressValues {
    Shared {
        values: Arc<CompactRowAddresses>,
        /// Shared query memory reservation for an evictable `Shared` address
        /// column. Concurrent readers upgrading `shared_addresses` clone this
        /// handle so the reservation stays charged until the last reader drops.
        _reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    },
    Owned(Arc<CompactRowAddresses>),
}

#[derive(Debug)]
struct SharedAddressReservationEntry {
    array: Weak<CompactRowAddresses>,
    pool_ptr: usize,
    reservation: Weak<datafusion_execution::memory_pool::MemoryReservation>,
}

/// Pool-keyed active query memory reservations for live shared
/// [`CompactRowAddresses`] buffers.
///
/// Serialized by a short-lived mutex so concurrent readers on the SAME
/// `(CompactRowAddresses, MemoryPool)` atomically reuse one reservation without
/// double-charging, while readers on DIFFERENT `MemoryPool`s validate and
/// charge their own pool independently and concurrent buffer rotations remain
/// isolated from stale readers.
#[derive(Debug, Default)]
struct SharedAddressReservations {
    entries: Vec<SharedAddressReservationEntry>,
}

impl SharedAddressReservations {
    fn pool_key(pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>) -> usize {
        Arc::as_ptr(pool) as *const () as usize
    }

    fn prune_dead(&mut self) {
        self.entries
            .retain(|entry| entry.array.strong_count() > 0 && entry.reservation.strong_count() > 0);
    }

    /// Attach an already-acquired `reservation` for `(values, pool)` if no live
    /// reservation for `(values, pool)` exists yet; otherwise reuse the live
    /// one (letting the caller drop its redundant `reservation`).
    fn reuse_or_register(
        &mut self,
        values: &Arc<CompactRowAddresses>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        reservation: Arc<datafusion_execution::memory_pool::MemoryReservation>,
    ) -> Arc<datafusion_execution::memory_pool::MemoryReservation> {
        let array_ptr = Arc::as_ptr(values);
        let pool_ptr = Self::pool_key(pool);
        self.prune_dead();
        if let Some(existing) = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr && entry.pool_ptr == pool_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        }) {
            return existing;
        }
        self.entries.push(SharedAddressReservationEntry {
            array: Arc::downgrade(values),
            pool_ptr,
            reservation: Arc::downgrade(&reservation),
        });
        reservation
    }

    fn get_or_reserve(
        &mut self,
        values: &Arc<CompactRowAddresses>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        bytes: usize,
    ) -> Result<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let array_ptr = Arc::as_ptr(values);
        let pool_ptr = Self::pool_key(pool);
        self.prune_dead();
        if let Some(existing) = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr && entry.pool_ptr == pool_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        }) {
            return Ok(existing);
        }
        let reservation = datafusion_execution::memory_pool::MemoryConsumer::new(
            "FtsSearchAfterAddressProjection",
        )
        .register(pool);
        if bytes > 0 {
            reserve_bytes(Some(&reservation), bytes)?;
        }
        let reservation = Arc::new(reservation);
        self.entries.push(SharedAddressReservationEntry {
            array: Arc::downgrade(values),
            pool_ptr,
            reservation: Arc::downgrade(&reservation),
        });
        Ok(reservation)
    }

    fn any_live(
        &mut self,
        values: &Arc<CompactRowAddresses>,
    ) -> Option<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let array_ptr = Arc::as_ptr(values);
        self.prune_dead();
        let live = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        });
        if live.is_none() {
            // Every matching entry for `values` irreversibly failed `upgrade()`;
            // leave live entries belonging to other arrays untouched.
            self.entries
                .retain(|entry| entry.array.as_ptr() != array_ptr);
        }
        live
    }
}

/// Concurrent wrapper around [`SharedAddressReservations`] with a lock-free
/// empty fast path for unpooled readers (`memory_pool == None`).
#[derive(Debug, Default)]
pub(super) struct SharedAddressReservationTable {
    has_entries: AtomicBool,
    inner: std::sync::Mutex<SharedAddressReservations>,
}

impl SharedAddressReservationTable {
    fn reuse_or_register(
        &self,
        values: &Arc<CompactRowAddresses>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        reservation: Arc<datafusion_execution::memory_pool::MemoryReservation>,
    ) -> Arc<datafusion_execution::memory_pool::MemoryReservation> {
        let mut guard = self.inner.lock().unwrap();
        let chosen = guard.reuse_or_register(values, pool, reservation);
        self.has_entries.store(true, AtomicOrdering::Release);
        chosen
    }

    fn get_or_reserve(
        &self,
        values: &Arc<CompactRowAddresses>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        bytes: usize,
    ) -> Result<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let mut guard = self.inner.lock().unwrap();
        match guard.get_or_reserve(values, pool, bytes) {
            Ok(reservation) => {
                self.has_entries.store(true, AtomicOrdering::Release);
                Ok(reservation)
            }
            Err(err) => {
                self.has_entries
                    .store(!guard.entries.is_empty(), AtomicOrdering::Release);
                Err(err)
            }
        }
    }

    fn any_live(
        &self,
        values: &Arc<CompactRowAddresses>,
    ) -> Option<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        if !self.has_entries.load(AtomicOrdering::Acquire) {
            return None;
        }
        let mut guard = self.inner.lock().unwrap();
        let live = guard.any_live(values);
        self.has_entries
            .store(!guard.entries.is_empty(), AtomicOrdering::Release);
        live
    }

    #[cfg(test)]
    fn has_entries_flag(&self) -> bool {
        self.has_entries.load(AtomicOrdering::Acquire)
    }
}

/// A row-granularity projection whose live row addresses are strictly ordered
/// by partition-local document id.
///
/// Cross-column scorers can use this view to translate their local document
/// domain into the shared row-address domain without materializing all hits.
/// Construction deliberately rejects duplicate or descending live addresses;
/// callers can distinguish those cases and select a materialized fallback.
#[derive(Debug, Clone)]
pub(super) struct OrderedRowAddressProjection {
    projection: ResidentAddressProjection,
}

/// Why a resident address projection cannot be streamed in local DocId order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RowAddressProjectionOrderError {
    Duplicate {
        first_doc_id: DocId,
        duplicate_doc_id: DocId,
        address: RowAddress,
    },
    OutOfOrder {
        previous_doc_id: DocId,
        previous_address: RowAddress,
        doc_id: DocId,
        address: RowAddress,
    },
}

/// Maximum number of strictly increasing row-address runs cached per partition
/// for piecewise-monotonic cursor pruning (`64 * 32 = 2,048` bytes = 2 KiB).
pub(super) const MAX_MONOTONIC_ADDRESS_RUNS: usize = 64;

/// A single half-open `[start_doc_id, end_doc_id)` span of partition-local
/// `DocId`s whose live row addresses are strictly increasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MonotonicAddressRun {
    /// Inclusive first live `doc_id` in this run.
    pub(super) start_doc_id: u32,
    /// Exclusive upper `doc_id` bound (`last_live_doc_id + 1`) for this run.
    pub(super) end_doc_id: u32,
    /// Inclusive live-ordinal start in `live_docs` (equals `start_doc_id` when dense).
    live_start: u32,
    /// Exclusive live-ordinal end in `live_docs` (equals `end_doc_id` when dense).
    live_end: u32,
    /// Minimum live row address in this run (address of `start_doc_id`).
    pub(super) min_addr: u64,
    /// Maximum live row address in this run (address of `last_live_doc_id`).
    pub(super) max_addr: u64,
}

impl MonotonicAddressRun {
    /// Return the first live local `doc_id` in this run whose row address is at
    /// least `global_row_address`, or `None` if all live documents in this run
    /// have smaller row addresses.
    pub(super) fn lower_bound(
        &self,
        projection: &ResidentAddressProjection,
        global_row_address: u64,
    ) -> Option<u64> {
        if global_row_address <= self.min_addr {
            return Some(u64::from(self.start_doc_id));
        }
        if global_row_address > self.max_addr {
            return None;
        }
        let sparse_live = projection
            .projection
            .live_docs
            .as_ref()
            .filter(|live| live.len() as usize != projection.len());
        let mut left = self.live_start as usize;
        let mut right = self.live_end as usize;
        while left < right {
            let middle = left + (right - left) / 2;
            let doc_id = match sparse_live {
                Some(live) => live.select(u32::try_from(middle).ok()?)?,
                None => u32::try_from(middle).ok()?,
            };
            if projection.stored_address(doc_id as usize) < global_row_address {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        if left >= self.live_end as usize {
            return None;
        }
        let doc_id = match sparse_live {
            Some(live) => live.select(u32::try_from(left).ok()?)?,
            None => u32::try_from(left).ok()?,
        };
        Some(u64::from(doc_id))
    }
}

/// Compact piecewise-monotonic decomposition of a partition's live row
/// addresses into strictly increasing runs (`K = 1` for globally ordered
/// partitions; `K = num_builder_workers` for parallel-built inverted indices).
#[derive(Debug, Clone)]
pub(super) struct MonotonicRowAddressRuns {
    runs: Box<[MonotonicAddressRun]>,
}

impl MonotonicRowAddressRuns {
    pub(super) fn runs(&self) -> &[MonotonicAddressRun] {
        &self.runs
    }

    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let first = self.runs.first()?;
        let mut min_addr = first.min_addr;
        let mut max_addr = first.max_addr;
        for run in &self.runs[1..] {
            min_addr = min_addr.min(run.min_addr);
            max_addr = max_addr.max(run.max_addr);
        }
        Some((min_addr, max_addr))
    }

    fn build(projection: &ResidentAddressProjection) -> Option<Self> {
        let live_len = projection.live_len();
        if live_len == 0 {
            return Some(Self {
                runs: Box::default(),
            });
        }
        let sparse_live = projection
            .projection
            .live_docs
            .as_ref()
            .filter(|live| live.len() as usize != projection.len());
        if projection.cached_row_address_order() == CachedRowAddressOrder::Ordered {
            let (first_doc_id, last_doc_id) = match sparse_live {
                Some(live) => (
                    live.select(0)?,
                    live.select(u32::try_from(live_len - 1).ok()?)?,
                ),
                None => (0u32, u32::try_from(live_len - 1).ok()?),
            };
            let end_doc_id = last_doc_id.checked_add(1)?;
            let live_end = u32::try_from(live_len).ok()?;
            return Some(Self {
                runs: vec![MonotonicAddressRun {
                    start_doc_id: first_doc_id,
                    end_doc_id,
                    live_start: 0,
                    live_end,
                    min_addr: projection.stored_address(first_doc_id as usize),
                    max_addr: projection.stored_address(last_doc_id as usize),
                }]
                .into_boxed_slice(),
            });
        }
        if projection.cached_row_address_order() == CachedRowAddressOrder::Duplicate {
            return None;
        }

        let mut runs = Vec::new();
        let mut run_start_doc_id = 0u32;
        let mut run_live_start = 0u32;
        let mut run_min_addr = 0u64;
        let mut prev: Option<(u32, u64)> = None;
        let mut duplicate: Option<(DocId, DocId, u64)> = None;
        let mut first_out_of_order: Option<(DocId, u64, DocId, u64)> = None;
        let mut exceeded_max_runs = false;

        let mut visit = |live_pos: usize, doc_id: u32| -> bool {
            let Ok(live_pos_u32) = u32::try_from(live_pos) else {
                exceeded_max_runs = true;
                return false;
            };
            let addr = projection.stored_address(doc_id as usize);
            match prev {
                None => {
                    run_start_doc_id = doc_id;
                    run_live_start = live_pos_u32;
                    run_min_addr = addr;
                    prev = Some((doc_id, addr));
                    true
                }
                Some((prev_doc_id, prev_addr)) => {
                    if addr > prev_addr {
                        prev = Some((doc_id, addr));
                        true
                    } else if addr == prev_addr {
                        duplicate = Some((DocId::new(prev_doc_id), DocId::new(doc_id), addr));
                        false
                    } else {
                        if first_out_of_order.is_none() {
                            first_out_of_order = Some((
                                DocId::new(prev_doc_id),
                                prev_addr,
                                DocId::new(doc_id),
                                addr,
                            ));
                        }
                        let Some(end_doc_id) = prev_doc_id.checked_add(1) else {
                            exceeded_max_runs = true;
                            return false;
                        };
                        runs.push(MonotonicAddressRun {
                            start_doc_id: run_start_doc_id,
                            end_doc_id,
                            live_start: run_live_start,
                            live_end: live_pos_u32,
                            min_addr: run_min_addr,
                            max_addr: prev_addr,
                        });
                        if runs.len() >= MAX_MONOTONIC_ADDRESS_RUNS {
                            exceeded_max_runs = true;
                            return false;
                        }
                        run_start_doc_id = doc_id;
                        run_live_start = live_pos_u32;
                        run_min_addr = addr;
                        prev = Some((doc_id, addr));
                        true
                    }
                }
            }
        };

        match sparse_live {
            Some(live) => {
                for (live_pos, doc_id) in live.iter().enumerate() {
                    if !visit(live_pos, doc_id) {
                        break;
                    }
                }
            }
            None => {
                for doc_id in 0..projection.len() {
                    if !visit(doc_id, doc_id as u32) {
                        break;
                    }
                }
            }
        }

        if let Some((first_doc_id, duplicate_doc_id, addr)) = duplicate {
            // Only publish `Duplicate` when no earlier out-of-order transition
            // preceded it, matching `OrderedRowAddressProjection::validate`'s
            // exact first-error category.
            if first_out_of_order.is_none() {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::Duplicate {
                        first_doc_id,
                        duplicate_doc_id,
                        address: RowAddress::new_from_u64(addr),
                    },
                ));
            } else if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id: prev_doc_id,
                        previous_address: RowAddress::new_from_u64(prev_addr),
                        doc_id,
                        address: RowAddress::new_from_u64(ooo_addr),
                    },
                ));
            }
            return None;
        }
        if exceeded_max_runs {
            if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id: prev_doc_id,
                        previous_address: RowAddress::new_from_u64(prev_addr),
                        doc_id,
                        address: RowAddress::new_from_u64(ooo_addr),
                    },
                ));
            }
            return None;
        }
        if let Some((last_doc_id, last_addr)) = prev {
            let end_doc_id = last_doc_id.checked_add(1)?;
            let live_end = u32::try_from(live_len).ok()?;
            runs.push(MonotonicAddressRun {
                start_doc_id: run_start_doc_id,
                end_doc_id,
                live_start: run_live_start,
                live_end,
                min_addr: run_min_addr,
                max_addr: last_addr,
            });
        }
        if runs.len() <= 1 {
            projection.publish_ordered_validation(&Ok(()));
        } else if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
            projection.publish_ordered_validation(&Err(
                RowAddressProjectionOrderError::OutOfOrder {
                    previous_doc_id: prev_doc_id,
                    previous_address: RowAddress::new_from_u64(prev_addr),
                    doc_id,
                    address: RowAddress::new_from_u64(ooo_addr),
                },
            ));
        }
        Some(Self {
            runs: runs.into_boxed_slice(),
        })
    }
}

impl DeepSizeOf for MonotonicRowAddressRuns {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.runs.len() * std::mem::size_of::<MonotonicAddressRun>()
    }
}

/// Non-triggering view of the immutable ordered-validation cache.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CachedRowAddressOrder {
    Unknown = 0,
    Ordered = 1,
    Duplicate = 2,
    OutOfOrder = 3,
}

impl CachedRowAddressOrder {
    fn from_raw(value: u8) -> Self {
        match value {
            value if value == Self::Ordered as u8 => Self::Ordered,
            value if value == Self::Duplicate as u8 => Self::Duplicate,
            value if value == Self::OutOfOrder as u8 => Self::OutOfOrder,
            value => {
                debug_assert_eq!(
                    value,
                    Self::Unknown as u8,
                    "ordered row-address validation cache contains invalid state {value}"
                );
                // Treat impossible/corrupt state as cold in release builds so
                // callers safely recompute the immutable projection order.
                Self::Unknown
            }
        }
    }

    fn from_validation(
        validation: &std::result::Result<(), RowAddressProjectionOrderError>,
    ) -> Self {
        match validation {
            Ok(()) => Self::Ordered,
            Err(RowAddressProjectionOrderError::Duplicate { .. }) => Self::Duplicate,
            Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => Self::OutOfOrder,
        }
    }
}

impl std::fmt::Display for RowAddressProjectionOrderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duplicate {
                first_doc_id,
                duplicate_doc_id,
                address,
            } => write!(
                formatter,
                "row address {} is shared by local documents {} and {}",
                u64::from(*address),
                first_doc_id.get(),
                duplicate_doc_id.get()
            ),
            Self::OutOfOrder {
                previous_doc_id,
                previous_address,
                doc_id,
                address,
            } => write!(
                formatter,
                "row address {} for local document {} follows larger address {} for local document {}",
                u64::from(*address),
                doc_id.get(),
                u64::from(*previous_address),
                previous_doc_id.get()
            ),
        }
    }
}

impl std::error::Error for RowAddressProjectionOrderError {}

impl OrderedRowAddressProjection {
    fn validate_doc_ids(
        projection: &ResidentAddressProjection,
        doc_ids: impl Iterator<Item = u32>,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        let mut previous = None;
        for doc_id in doc_ids {
            #[cfg(test)]
            projection
                .projection
                .ordered_validation_visited_docs
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

            let doc_id = DocId::new(doc_id);
            let address = projection.stored_address(doc_id.as_usize());
            if let Some((previous_doc_id, previous_address)) = previous {
                if address == previous_address {
                    return Err(RowAddressProjectionOrderError::Duplicate {
                        first_doc_id: previous_doc_id,
                        duplicate_doc_id: doc_id,
                        address: RowAddress::new_from_u64(address),
                    });
                }
                if address < previous_address {
                    return Err(RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id,
                        previous_address: RowAddress::new_from_u64(previous_address),
                        doc_id,
                        address: RowAddress::new_from_u64(address),
                    });
                }
            }
            previous = Some((doc_id, address));
        }
        Ok(())
    }

    fn validate(
        projection: &ResidentAddressProjection,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        match projection.projection.live_docs.as_ref() {
            Some(live_docs) => Self::validate_doc_ids(projection, live_docs.iter()),
            None => Self::validate_doc_ids(projection, 0..projection.len() as u32),
        }
    }

    fn try_new(
        projection: &ResidentAddressProjection,
    ) -> std::result::Result<Self, RowAddressProjectionOrderError> {
        match projection.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => {}
            CachedRowAddressOrder::Unknown => {
                // Validation intentionally runs before the atomic publish. A
                // racing query may repeat this work, but never waits for a
                // query holding a lock while occupying a CPU worker.
                let validation = projection.compute_ordered_validation();
                projection.publish_ordered_validation(&validation);
                validation?;
            }
            cached @ (CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder) => {
                // The compact cache intentionally stores only the category.
                // Reconstruct the exact diagnostics only for callers that ask
                // for an ordered view after learning the projection is invalid.
                let validation = projection.compute_ordered_validation();
                debug_assert_eq!(CachedRowAddressOrder::from_validation(&validation), cached);
                validation?;
            }
        }

        Ok(Self {
            projection: projection.clone(),
        })
    }

    fn has_sparse_live_docs(&self) -> bool {
        self.projection
            .projection
            .live_docs
            .as_ref()
            .is_some_and(|live_docs| live_docs.len() as usize != self.len())
    }

    fn doc_id_at(&self, position: usize) -> Option<u32> {
        if self.has_sparse_live_docs() {
            self.projection
                .projection
                .live_docs
                .as_ref()?
                .select(u32::try_from(position).ok()?)
        } else {
            let doc_id = u32::try_from(position).ok()?;
            (position < self.len()).then_some(doc_id)
        }
    }

    fn first_after(&self, local_doc: u64) -> Option<u32> {
        let next_doc = u32::try_from(local_doc.checked_add(1)?).ok()?;
        if self.has_sparse_live_docs() {
            self.projection
                .projection
                .live_docs
                .as_ref()?
                .range(next_doc..)
                .next()
        } else {
            ((next_doc as usize) < self.len()).then_some(next_doc)
        }
    }

    /// Number of slots in the partition-local DocId domain, including deleted
    /// slots. This is the terminal boundary used by shallow-advance mapping.
    pub(super) fn len(&self) -> usize {
        self.projection.len()
    }

    pub(super) fn live_len(&self) -> usize {
        self.projection.live_len()
    }

    /// Inclusive minimum and maximum row addresses among live documents.
    ///
    /// Strict ordering makes this an O(1) lookup apart from sparse-bitmap
    /// selection. Deleted DocId slots never contribute to the hull.
    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let first_doc_id = self.doc_id_at(0)?;
        let last_position = self.live_len().checked_sub(1)?;
        let last_doc_id = self.doc_id_at(last_position)?;
        Some((
            self.projection.stored_address(first_doc_id as usize),
            self.projection.stored_address(last_doc_id as usize),
        ))
    }

    /// Map sorted, deduplicated row-address candidates into live local DocIds.
    ///
    /// Each candidate uses binary search over live documents. Independent
    /// lookups also keep the result exact if an internal caller accidentally
    /// supplies duplicate or out-of-order candidates.
    pub(super) fn select_sorted_addresses(&self, addresses: &[u64]) -> RoaringBitmap {
        addresses
            .iter()
            .filter_map(|&address| {
                let local_doc = self.lower_bound(address)?;
                (self.address(local_doc) == Some(address)).then_some(local_doc as u32)
            })
            .collect()
    }

    /// Translate a live partition-local document into its row address.
    pub(super) fn address(&self, local_doc: u64) -> Option<u64> {
        let local_doc = u32::try_from(local_doc).ok()?;
        if local_doc as usize >= self.len() {
            return None;
        }
        self.projection.address(DocId::new(local_doc))
    }

    /// Return the first live local document whose row address is at least the
    /// requested global row address.
    pub(super) fn lower_bound(&self, global_row_address: u64) -> Option<u64> {
        let mut left = 0;
        let mut right = self.live_len();
        while left < right {
            let middle = left + (right - left) / 2;
            let doc_id = self.doc_id_at(middle)?;
            if self.projection.stored_address(doc_id as usize) < global_row_address {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        self.doc_id_at(left).map(u64::from)
    }

    /// Return the address of the first live document after `local_doc`.
    ///
    /// Deleted slots are skipped, so this can turn an inclusive local shallow
    /// endpoint into an exclusive boundary in the shared row-address domain.
    pub(super) fn next_address(&self, local_doc: u64) -> Option<u64> {
        let next_doc = self.first_after(local_doc)?;
        Some(self.projection.stored_address(next_doc as usize))
    }
}

#[cfg(test)]
pub(super) fn resident_row_address_projection_for_test(
    addresses: Vec<u64>,
) -> ResidentAddressProjection {
    let projection = Arc::new(VersionAddressProjection {
        addresses: AddressValues::Owned(Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(addresses),
        )))),
        live_docs: None,
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
        monotonic_runs: std::sync::OnceLock::new(),
        ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
        materialized_candidate_cost: AtomicUsize::new(0),
        ordered_validation_visited_docs: AtomicUsize::new(0),
    });
    projection
        .resident(None)
        .expect("owned test row addresses must be resident")
}

#[cfg(test)]
pub(super) fn ordered_row_address_projection_for_test(
    addresses: Vec<u64>,
) -> OrderedRowAddressProjection {
    resident_row_address_projection_for_test(addresses)
        .try_ordered_row_addresses()
        .expect("test row addresses must be strictly increasing and unique")
}

impl DeepSizeOf for VersionAddressProjection {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.addresses.deep_size_of_children(context)
            + self
                .live_docs
                .as_ref()
                .map(|live| live.serialized_size())
                .unwrap_or(0)
            + self
                .doc_ids_by_address
                .get()
                .map(|lookup| lookup.deep_size_of_children(context))
                .unwrap_or(0)
            + self
                .monotonic_runs
                .get()
                .and_then(|runs| runs.as_ref())
                .map(|runs| {
                    std::mem::size_of::<MonotonicRowAddressRuns>()
                        + runs.deep_size_of_children(context)
                })
                .unwrap_or(0)
    }
}

const BATCH_REMAP_CHUNK_SIZE: usize = 64 * 1024;

fn validate_document_identities(
    raw: &UInt64Array,
    expected_num_docs: usize,
    path: &str,
) -> Result<()> {
    if raw.len() != expected_num_docs {
        return Err(corrupt_docs(
            path,
            format!(
                "{ROW_ID} has {} rows but the file footer reports {expected_num_docs}",
                raw.len()
            ),
        ));
    }
    if raw.null_count() != 0 {
        return Err(corrupt_docs(path, format!("{ROW_ID} contains null values")));
    }
    Ok(())
}

enum RemappedAddressSink {
    Compact(CompactRowAddressesBuilder),
    Raw(Vec<u64>),
}

/// Incremental builder for remapped [`VersionAddressProjection`]s.
///
/// Feeds `prev_addr.saturating_add(1)` (or `0` at slot `0`) into dead slots so
/// uncompacted tombstoned partitions stay [`CompactRowAddresses::SingleRun`]
/// (`0 B`) and compacted offset-shifted partitions stay
/// [`CompactRowAddresses::FragmentOffsets`] (`4 B/doc`). Callers always consult
/// `live_docs` before reading a slot.
struct RemappedProjectionBuilder {
    addresses: RemappedAddressSink,
    live_docs: RoaringBitmap,
    all_live: bool,
    doc_count: usize,
    last_addr: Option<u64>,
}

impl RemappedProjectionBuilder {
    fn new(expected_len: usize, compact: bool) -> Self {
        let addresses = if compact {
            RemappedAddressSink::Compact(CompactRowAddressesBuilder::new(expected_len))
        } else {
            RemappedAddressSink::Raw(Vec::with_capacity(expected_len))
        };
        Self {
            addresses,
            live_docs: RoaringBitmap::new(),
            all_live: true,
            doc_count: 0,
            last_addr: None,
        }
    }

    fn push_mapped(&mut self, mapped: Option<u64>) {
        let doc_id = self.doc_count;
        self.doc_count += 1;
        let stored = match mapped {
            Some(current) => {
                if !self.all_live {
                    let pushed = self.live_docs.try_push(doc_id as u32);
                    debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                }
                self.last_addr = Some(current);
                current
            }
            None => {
                if self.all_live {
                    self.all_live = false;
                    // Completed 65,536-doc prefix chunks will never receive
                    // later `try_push` calls, so a 1-interval run container
                    // stays 4 bytes. Populate the current partial chunk via
                    // `try_push` so `roaring` builds a bounded array/bitmap
                    // container (<= 8 KiB) instead of a run container that
                    // never auto-converts on subsequent pushes.
                    let full_chunks_end = doc_id & !0xFFFF;
                    if full_chunks_end > 0 {
                        self.live_docs.insert_range(0..(full_chunks_end as u32));
                    }
                    for prev in full_chunks_end..doc_id {
                        let pushed = self.live_docs.try_push(prev as u32);
                        debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                    }
                }
                // Dead slots are never read because callers check `live_docs` first.
                // Continuing `prev + 1` keeps uncompacted tombstoned partitions in
                // `SingleRun` (0 B) and compacted partitions in `FragmentOffsets` (4 B/doc).
                let fill = self.last_addr.map_or(0, |prev| prev.saturating_add(1));
                self.last_addr = Some(fill);
                fill
            }
        };
        match &mut self.addresses {
            RemappedAddressSink::Compact(builder) => builder.push(stored),
            RemappedAddressSink::Raw(vec) => vec.push(stored),
        }
    }

    fn push_sync_slice(&mut self, raw: &[u64], remapper: &dyn RowIdRemapper) {
        for &address in raw {
            self.push_mapped(remapper.remap_row_id(address));
        }
    }

    fn push_sync_compact(&mut self, raw: &CompactRowAddresses, remapper: &dyn RowIdRemapper) {
        for index in 0..raw.len() {
            self.push_mapped(remapper.remap_row_id(raw.value(index)));
        }
    }

    async fn push_batch_slice(
        &mut self,
        raw: &[u64],
        remapping: &dyn BatchRowIdRemapper,
    ) -> Result<()> {
        for ids in raw.chunks(BATCH_REMAP_CHUNK_SIZE) {
            for address in remap_row_ids_async(remapping, ids).await? {
                self.push_mapped(address);
            }
        }
        Ok(())
    }

    async fn push_batch_compact(
        &mut self,
        raw: &CompactRowAddresses,
        remapping: &dyn BatchRowIdRemapper,
    ) -> Result<()> {
        if let CompactRowAddresses::Raw(arr) = raw {
            return self.push_batch_slice(arr.values(), remapping).await;
        }
        let len = raw.len();
        if len == 0 {
            return Ok(());
        }
        // Any non-Raw compact representation uses at most `5N` backing bytes
        // (`FragmentOffsets`: `4N + 16 * (N/16)`), leaving `>= 3N` bytes unused
        // within the `8N` raw-input allowance of `address_projection_decode_bytes`.
        // Capping the chunk buffer to `<= 3N / 8` u64s keeps
        // `raw.backing_bytes() + chunk_bytes <= 8N` for all `N` without adding
        // unaccounted scratch under cold pooled reservations.
        let chunk_cap = BATCH_REMAP_CHUNK_SIZE.min((len.saturating_mul(3) / 8).max(1));
        let mut chunk = Vec::with_capacity(chunk_cap);
        for start in (0..len).step_by(chunk_cap) {
            let end = (start + chunk_cap).min(len);
            chunk.clear();
            chunk.extend((start..end).map(|i| raw.value(i)));
            for address in remap_row_ids_async(remapping, &chunk).await? {
                self.push_mapped(address);
            }
        }
        Ok(())
    }

    fn finish(mut self, ordered_validation: Arc<AtomicU8>) -> VersionAddressProjection {
        if self.all_live && self.doc_count > 0 {
            self.live_docs.insert_range(0..=(self.doc_count - 1) as u32);
        }
        let addresses = match self.addresses {
            RemappedAddressSink::Compact(builder) => builder.finish(),
            RemappedAddressSink::Raw(vec) => {
                CompactRowAddresses::from_raw_array(Arc::new(UInt64Array::from(vec)))
            }
        };
        VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(addresses)),
            live_docs: Some(Arc::new(self.live_docs)),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation,
            materialized_candidate_cost: AtomicUsize::new(0),
            #[cfg(test)]
            ordered_validation_visited_docs: AtomicUsize::new(0),
        }
    }
}

impl VersionAddressProjection {
    fn new_shared(len: usize, ordered_validation: Arc<AtomicU8>) -> Self {
        Self {
            addresses: AddressValues::Shared { len },
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation,
            materialized_candidate_cost: AtomicUsize::new(0),
            #[cfg(test)]
            ordered_validation_visited_docs: AtomicUsize::new(0),
        }
    }

    /// Additive sibling of [`Self::try_new`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn try_new_with_remapping(
        raw: &UInt64Array,
        num_docs: usize,
        remapping: &dyn BatchRowIdRemapper,
        compact: bool,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        validate_document_identities(raw, num_docs, path)?;
        let mut builder = RemappedProjectionBuilder::new(raw.len(), compact);
        builder.push_batch_slice(raw.values(), remapping).await?;
        Ok(builder.finish(ordered_validation))
    }

    fn try_new_with_options(
        raw: &UInt64Array,
        expected_num_docs: usize,
        remapper: Option<&dyn RowIdRemapper>,
        compact: bool,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        validate_document_identities(raw, expected_num_docs, path)?;

        let Some(remapper) = remapper else {
            return Ok(Self::new_shared(raw.len(), ordered_validation));
        };

        let mut builder = RemappedProjectionBuilder::new(raw.len(), compact);
        builder.push_sync_slice(raw.values(), remapper);
        Ok(builder.finish(ordered_validation))
    }

    #[cfg(test)]
    fn try_new(
        raw: &UInt64Array,
        expected_num_docs: usize,
        remapper: Option<&dyn RowIdRemapper>,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        Self::try_new_with_options(
            raw,
            expected_num_docs,
            remapper,
            expected_num_docs >= COMPACT_MIN_DOCS,
            path,
            ordered_validation,
        )
    }

    async fn try_new_async(
        raw: Arc<UInt64Array>,
        expected_num_docs: usize,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        compact: bool,
        path: String,
        ordered_validation: Arc<AtomicU8>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    ) -> Result<Self> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        if remapper.is_some() && raw.len() >= CPU_OFFLOAD_MIN_DOCS {
            let (projection, _guard) = spawn_cpu(move || {
                let res = Self::try_new_with_options(
                    raw.as_ref(),
                    expected_num_docs,
                    remapper.as_deref(),
                    compact,
                    &path,
                    ordered_validation,
                );
                drop(raw);
                res.map(|projection| (projection, guard))
            })
            .await?;
            Ok(projection)
        } else {
            Self::try_new_with_options(
                raw.as_ref(),
                expected_num_docs,
                remapper.as_deref(),
                compact,
                &path,
                ordered_validation,
            )
        }
    }

    #[cfg(test)]
    fn resident(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<CompactRowAddresses>>,
    ) -> Option<ResidentAddressProjection> {
        self.resident_with_reservation(shared_addresses, None, None)
    }

    fn resident_with_reservation(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<CompactRowAddresses>>,
        reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        reverse_lookup_cache: Option<ReverseLookupCacheBinding>,
    ) -> Option<ResidentAddressProjection> {
        match &self.addresses {
            AddressValues::Shared { len } => {
                let shared_addresses = shared_addresses?;
                debug_assert_eq!(shared_addresses.len(), *len);
                Some(ResidentAddressProjection {
                    projection: self.clone(),
                    addresses: ResidentAddressValues::Shared {
                        values: shared_addresses,
                        _reservation: reservation,
                    },
                    reverse_lookup_cache,
                })
            }
            AddressValues::Owned(values) => Some(ResidentAddressProjection {
                projection: self.clone(),
                addresses: ResidentAddressValues::Owned(values.clone()),
                reverse_lookup_cache,
            }),
        }
    }
}

impl ResidentAddressProjection {
    /// True when this projection already has query-level memory accounting
    /// (either permanently `Owned` in `OnceCell` or carrying an active
    /// `MemoryReservation`). Cache-backed `Shared` projections without a live
    /// reservation still need a query-scoped `8N` reservation while scoring so
    /// mid-flight cache eviction cannot leave an active reader uncharged.
    #[cfg(test)]
    pub(crate) fn has_query_reservation(&self) -> bool {
        match &self.addresses {
            ResidentAddressValues::Owned(_) => true,
            ResidentAddressValues::Shared { _reservation, .. } => _reservation.is_some(),
        }
    }

    fn len(&self) -> usize {
        self.projection.addresses.len()
    }

    pub(super) fn live_len(&self) -> usize {
        self.projection
            .live_docs
            .as_ref()
            .map_or(self.len(), |live_docs| live_docs.len() as usize)
    }

    #[cfg(test)]
    pub(super) fn live_docs_serialized_size(&self) -> Option<usize> {
        self.projection
            .live_docs
            .as_ref()
            .map(|live_docs| live_docs.serialized_size())
    }

    /// Inclusive minimum and maximum row addresses among live documents.
    ///
    /// This scans the live projection because remapping may reorder addresses. Deleted
    /// DocId slots never contribute to the hull.
    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let mut hull: Option<(u64, u64)> = None;
        let mut include_doc = |doc_id: u32| {
            let address = self.stored_address(doc_id as usize);
            hull = Some(match hull {
                Some((minimum, maximum)) => (minimum.min(address), maximum.max(address)),
                None => (address, address),
            });
        };
        match self.projection.live_docs.as_ref() {
            Some(live_docs) => live_docs.iter().for_each(&mut include_doc),
            None => (0..self.len() as u32).for_each(include_doc),
        }
        hull
    }

    /// Decide whether another unknown-order source should be materialized.
    ///
    /// A single sparse query avoids an O(all documents) validation. Repeated
    /// queries share this lock-free budget through the immutable version
    /// projection, so materialization cannot remain the permanent execution
    /// mode once its cumulative upper-bound cost exceeds one validation
    /// threshold.
    pub(super) fn should_materialize_unknown_projection(
        &self,
        source_cost: usize,
        flat_search_percent_threshold: u64,
    ) -> bool {
        let mut current = self
            .projection
            .materialized_candidate_cost
            .load(AtomicOrdering::Relaxed);
        let cumulative_cost = loop {
            let next = current.saturating_add(source_cost);
            match self
                .projection
                .materialized_candidate_cost
                .compare_exchange_weak(
                    current,
                    next,
                    AtomicOrdering::Relaxed,
                    AtomicOrdering::Relaxed,
                ) {
                Ok(_) => break next,
                Err(observed) => current = observed,
            }
        };

        (cumulative_cost as u128).saturating_mul(100)
            <= u128::from(flat_search_percent_threshold).saturating_mul(self.live_len() as u128)
    }

    #[cfg(test)]
    pub(super) fn ordered_validation_visited_docs(&self) -> usize {
        self.projection
            .ordered_validation_visited_docs
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Inspect ordered-validation state without starting validation or waiting
    /// for another query's validation.
    pub(super) fn cached_row_address_order(&self) -> CachedRowAddressOrder {
        CachedRowAddressOrder::from_raw(
            self.projection
                .ordered_validation
                .load(AtomicOrdering::Acquire),
        )
    }

    fn compute_ordered_validation(
        &self,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        OrderedRowAddressProjection::validate(self)
    }

    fn publish_ordered_validation(
        &self,
        validation: &std::result::Result<(), RowAddressProjectionOrderError>,
    ) {
        let status = CachedRowAddressOrder::from_validation(validation);
        // All validation work happened before this non-blocking publication.
        // Immutable projections make racing results deterministic, so losing
        // the compare-exchange requires no reconciliation or wait.
        if let Err(observed) = self.projection.ordered_validation.compare_exchange(
            CachedRowAddressOrder::Unknown as u8,
            status as u8,
            AtomicOrdering::Release,
            AtomicOrdering::Relaxed,
        ) {
            debug_assert_eq!(
                observed, status as u8,
                "immutable row-address projection published conflicting validation states"
            );
        }
    }

    /// Validate that this row-granularity projection can be streamed in the
    /// shared row-address domain.
    pub(super) fn try_ordered_row_addresses(
        &self,
    ) -> std::result::Result<OrderedRowAddressProjection, RowAddressProjectionOrderError> {
        OrderedRowAddressProjection::try_new(self)
    }

    /// Return whether live documents in this projection have strictly increasing
    /// resolved row addresses with ascending `doc_id`.
    ///
    /// Both positive (`Ordered`) and negative (`Duplicate` / `OutOfOrder`) cache
    /// verdicts return in O(1) without rescanning.
    #[cfg(test)]
    pub(super) fn is_strictly_ordered_row_addresses(&self) -> bool {
        match self.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => true,
            CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder => false,
            CachedRowAddressOrder::Unknown => {
                let validation = self.compute_ordered_validation();
                self.publish_ordered_validation(&validation);
                validation.is_ok()
            }
        }
    }

    /// Return the lazily cached piecewise-monotonic decomposition of live row
    /// addresses into strictly increasing runs (`K <= MAX_MONOTONIC_ADDRESS_RUNS`).
    ///
    /// Callers must only invoke this on eligible cursor queries (`after.is_some()`
    /// with no external row-ID resolver) so cold non-cursor and SRID queries
    /// never pay an O(N) scan.
    pub(super) fn monotonic_row_address_runs(&self) -> Option<Arc<MonotonicRowAddressRuns>> {
        self.projection
            .monotonic_runs
            .get_or_init(|| MonotonicRowAddressRuns::build(self).map(Arc::new))
            .clone()
    }

    /// Non-triggering peek of a previously cached piecewise-monotonic hull.
    pub(super) fn peek_cached_monotonic_hull(&self) -> Option<(u64, u64)> {
        if let Some(runs) = self
            .projection
            .monotonic_runs
            .get()
            .and_then(Option::as_ref)
        {
            return runs.live_address_hull();
        }
        if self.cached_row_address_order() == CachedRowAddressOrder::Ordered {
            return self
                .try_ordered_row_addresses()
                .ok()
                .and_then(|ordered| ordered.live_address_hull());
        }
        None
    }

    fn stored_address(&self, index: usize) -> u64 {
        match &self.addresses {
            ResidentAddressValues::Shared { values, .. } => values.value(index),
            ResidentAddressValues::Owned(values) => values.value(index),
        }
    }

    pub(super) fn address(&self, doc_id: DocId) -> Option<u64> {
        if self
            .projection
            .live_docs
            .as_ref()
            .is_some_and(|live| !live.contains(doc_id.get()))
        {
            None
        } else {
            Some(self.stored_address(doc_id.as_usize()))
        }
    }

    /// Fold a native window without building or caching an uncharged reverse
    /// permutation. The common dense ordered projection uses two binary searches.
    pub(super) fn visit_address_window(
        &self,
        window: Range<u64>,
        mut visit: impl FnMut(u64, DocId),
    ) -> Result<()> {
        if window.is_empty() {
            return Ok(());
        }
        let dense_ordered = match self.try_ordered_row_addresses() {
            Ok(ordered) => !ordered.has_sparse_live_docs(),
            Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => false,
            Err(error @ RowAddressProjectionOrderError::Duplicate { .. }) => {
                return Err(Error::index(format!(
                    "invalid FTS row-address projection: {error}"
                )));
            }
        };
        if dense_ordered {
            let positions = AddressDocIdLookup::Identity.positions_in_address_range(
                self,
                window.start,
                window.end - 1,
            );
            for index in positions {
                visit(self.stored_address(index), DocId::new(index as u32));
            }
        } else {
            for index in 0..self.len() {
                let doc_id = DocId::new(index as u32);
                if let Some(address) = self.address(doc_id)
                    && window.contains(&address)
                {
                    visit(address, doc_id);
                }
            }
        }
        Ok(())
    }

    /// Add only fragments containing a visible document in this projection.
    pub(super) fn extend_candidate_fragments(
        &self,
        visibility: &DocVisibility,
        fragments: &mut RoaringBitmap,
    ) {
        match visibility {
            DocVisibility::All => self.extend_fragments_where(fragments, |_| true),
            DocVisibility::Selected(selected) => {
                fragments.extend(
                    selected
                        .iter()
                        .filter_map(|doc| self.address(DocId::new(doc)))
                        .map(|addr| RowAddress::from(addr).fragment_id()),
                );
            }
            DocVisibility::Filtered { mask, .. } => {
                self.extend_fragments_where(fragments, |addr| mask.selected(addr));
            }
        }
    }

    pub(super) async fn candidate_fragment_scope(
        &self,
        visibility: &DocVisibility,
    ) -> Result<RoaringBitmap> {
        let find_fragments = |projection: &Self, visibility: &DocVisibility| {
            let mut scope = RoaringBitmap::new();
            projection.extend_candidate_fragments(visibility, &mut scope);
            scope
        };
        if visibility.len(self.len()) < 4096 {
            return Ok(find_fragments(self, visibility));
        }
        let projection = self.clone();
        let visibility = visibility.clone();
        spawn_cpu(move || Ok(find_fragments(&projection, &visibility))).await
    }

    fn extend_fragments_where(&self, fragments: &mut RoaringBitmap, visible: impl Fn(u64) -> bool) {
        let mut include = |doc| {
            let address = self.stored_address(doc as usize);
            let fragment = RowAddress::from(address).fragment_id();
            if !fragments.contains(fragment) && visible(address) {
                fragments.insert(fragment);
            }
        };
        if let Some(live) = &self.projection.live_docs {
            live.iter().for_each(&mut include);
        } else {
            (0..self.len() as u32).for_each(include);
        }
    }

    fn live_doc_ids(&self) -> Arc<RoaringBitmap> {
        self.projection
            .live_docs
            .clone()
            .unwrap_or_else(|| Arc::new((0..self.len() as u32).collect()))
    }

    /// True iff every slot is live and addresses ascend strictly with DocId.
    ///
    /// DocId order then equals address order and no two documents share a row,
    /// so a contiguous DocId range spans a contiguous address interval. Row
    /// granularity relies on the second half: cross-field statistics count
    /// distinct rows, so an ascending partition can answer
    /// [`AddressKeyedDocuments::num_distinct_rows`] without walking it.
    ///
    /// The ordering half is [`OrderedRowAddressProjection`], whose verdict this
    /// projection already caches for the cross-column scorer. Density is the
    /// extra condition: an ordered projection may still hold dead slots, and
    /// those report [`RowAddress::TOMBSTONE_ROW`], which the block-skip cursor
    /// cannot tell from an exhausted cursor. A remapper is attached whenever the
    /// dataset carries a fragment reuse index, even when it retains every
    /// document, so liveness has to be decided on cardinality.
    pub(super) fn dense_and_strictly_ascending(&self) -> bool {
        // A cached invalid verdict already decides the answer. Asking for the
        // ordered view would rebuild its diagnostics by rescanning the documents
        // up to the first violation, only to discard them.
        if matches!(
            self.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder
        ) {
            return false;
        }
        match self.try_ordered_row_addresses() {
            Ok(ordered) => !ordered.has_sparse_live_docs(),
            Err(_) => false,
        }
    }

    async fn doc_ids_by_address(&self) -> Result<Arc<AddressDocIdLookup>> {
        self.doc_ids_by_address_with_cache(
            None,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    async fn doc_ids_by_address_with_guard(
        &self,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Arc<AddressDocIdLookup>> {
        self.doc_ids_by_address_with_cache(
            None,
            guard,
            #[cfg(test)]
            pause_hook,
        )
        .await
    }

    async fn doc_ids_by_address_with_cache(
        &self,
        cache_override: Option<&WeakLanceCache>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Arc<AddressDocIdLookup>> {
        if let Some(binding) = &self.reverse_lookup_cache {
            let cache = cache_override.unwrap_or(&binding.index_cache);
            if cache.is_enabled() {
                if let Some(lookup) = binding.shared_reverse_lookup.load().upgrade() {
                    if cache_override.is_none() {
                        return Ok(lookup);
                    }
                    let key = PartitionReverseLookupKey {
                        mapping_id: binding.mapping_id,
                        partition_id: binding.partition_id,
                    };
                    if let Some(actual) = fetch_active_warm_ram_entry(cache, &key).await {
                        binding.shared_reverse_lookup.store(Arc::downgrade(&actual));
                        return Ok(actual);
                    }
                    cache.insert_with_key(&key, lookup.clone()).await;
                    return Ok(lookup);
                }
                let projection = self.clone();
                let key = PartitionReverseLookupKey {
                    mapping_id: binding.mapping_id,
                    partition_id: binding.partition_id,
                };
                let lookup = cache
                    .get_or_insert_with_key(key, || async move {
                        spawn_cpu(move || {
                            let _guard = guard;
                            #[cfg(test)]
                            if let Some(hook) = pause_hook {
                                hook();
                            }
                            Result::Ok(AddressDocIdLookup::build(&projection))
                        })
                        .await
                    })
                    .await?;
                binding.shared_reverse_lookup.store(Arc::downgrade(&lookup));
                return Ok(lookup);
            }
        }
        self.projection
            .doc_ids_by_address
            .get_or_try_init(|| {
                let projection = self.clone();
                async move {
                    spawn_cpu(move || {
                        let _guard = guard;
                        #[cfg(test)]
                        if let Some(hook) = pause_hook {
                            hook();
                        }
                        Result::Ok(Arc::new(AddressDocIdLookup::build(&projection)))
                    })
                    .await
                }
            })
            .await
            .cloned()
    }

    /// Map sorted, deduplicated row-address candidates into live local DocIds.
    ///
    /// The reusable reverse lookup handles unordered remapped projections. A
    /// candidate that resolves to multiple live DocIds is rejected as an
    /// invalid FTS row-address projection instead of silently merging them.
    /// The lookup is exact for any candidate order; sorting only avoids
    /// redundant caller work.
    pub(super) async fn select_sorted_addresses(&self, addresses: &[u64]) -> Result<RoaringBitmap> {
        if addresses.is_empty() || self.live_len() == 0 {
            return Ok(RoaringBitmap::new());
        }

        let ordered = match self.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => {
                Some(self.try_ordered_row_addresses().map_err(|error| {
                    Error::index(format!("invalid FTS row-address projection: {error}"))
                })?)
            }
            CachedRowAddressOrder::OutOfOrder => None,
            CachedRowAddressOrder::Unknown | CachedRowAddressOrder::Duplicate => {
                let projection = self.clone();
                match spawn_cpu(move || Result::Ok(projection.try_ordered_row_addresses())).await? {
                    Ok(ordered) => Some(ordered),
                    Err(error @ RowAddressProjectionOrderError::Duplicate { .. }) => {
                        return Err(Error::index(format!(
                            "invalid FTS row-address projection: {error}"
                        )));
                    }
                    Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => None,
                }
            }
        };
        if let Some(ordered) = ordered {
            return Ok(ordered.select_sorted_addresses(addresses));
        }

        let lookup = self.doc_ids_by_address().await?;
        lookup
            .matching_sorted_addresses(self, addresses)
            .map_err(|error| Error::index(format!("invalid FTS row-address projection: {error}")))
    }

    async fn materialize_visibility(self, mask: Arc<RowAddrMask>) -> Result<DocVisibility> {
        self.materialize_visibility_with_guard(
            mask,
            None,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    async fn materialize_visibility_with_guard(
        self,
        mask: Arc<RowAddrMask>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        pinned_lookup: Option<Arc<AddressDocIdLookup>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<DocVisibility> {
        let lookup = match pinned_lookup {
            Some(lookup) => lookup,
            None => {
                self.doc_ids_by_address_with_guard(
                    guard.clone(),
                    #[cfg(test)]
                    pause_hook,
                )
                .await?
            }
        };
        let projection = self;
        spawn_cpu(move || {
            let _guard = guard;
            Result::Ok(lookup.visibility(&projection, &mask))
        })
        .await
    }
}

/// Query-local selection in the partition-local DocId domain.
#[derive(Debug, Clone)]
pub(super) enum DocVisibility {
    All,
    Selected(Arc<RoaringBitmap>),
    Filtered {
        projection: ResidentAddressProjection,
        mask: Arc<RowAddrMask>,
    },
}

impl DocVisibility {
    pub(crate) fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    #[inline]
    pub(crate) fn selected(&self, doc_id: DocId) -> bool {
        match self {
            Self::All => true,
            Self::Selected(selected) => selected.contains(doc_id.get()),
            Self::Filtered { projection, mask } => projection
                .address(doc_id)
                .is_some_and(|address| mask.selected(address)),
        }
    }

    pub(crate) fn len(&self, total_docs: usize) -> usize {
        match self {
            Self::All => total_docs,
            Self::Selected(selected) => selected.len() as usize,
            Self::Filtered { .. } => total_docs,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Selected(selected) if selected.is_empty())
    }

    /// Conservatively prove a partition empty before loading its posting lists.
    /// Bounds use live, remapped row IDs; overlapping bounds still require exact
    /// filtering during scoring. Block lists cannot use this allow-list proof.
    pub(super) async fn may_match(&self) -> Result<bool> {
        self.may_match_with_guard(
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    pub(super) async fn may_match_with_guard(
        &self,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<bool> {
        let Self::Filtered { projection, mask } = self else {
            return Ok(!self.is_empty());
        };
        let Some(allowed) = mask.allow_list() else {
            return Ok(true);
        };
        let hull = projection
            .projection
            .live_address_hull
            .get_or_try_init(|| {
                let projection = projection.clone();
                async move {
                    spawn_cpu(move || {
                        let _guard = guard;
                        #[cfg(test)]
                        if let Some(hook) = pause_hook {
                            hook();
                        }
                        Result::Ok(projection.live_address_hull())
                    })
                    .await
                }
            })
            .await?;
        let Some((minimum, maximum)) = *hull else {
            return Ok(false);
        };
        Ok(allowed.iter().any(|(&key, selection)| {
            // These are numeric buckets for both stable IDs and physical
            // addresses; no physical-fragment ownership is assumed here.
            let bucket_start = u64::from(RowAddress::new_from_parts(key, 0));
            let bucket_end = u64::from(RowAddress::new_from_parts(key, u32::MAX));
            if bucket_end < minimum || bucket_start > maximum {
                return false;
            }
            match selection {
                RowAddrSelection::Full => true,
                RowAddrSelection::Partial(rows) => rows
                    .range(
                        (minimum.max(bucket_start) - bucket_start) as u32
                            ..=(maximum.min(bucket_end) - bucket_start) as u32,
                    )
                    .next()
                    .is_some(),
            }
        }))
    }

    pub(crate) fn iter(&self) -> Option<impl Iterator<Item = DocId> + '_> {
        match self {
            Self::Selected(selected) => Some(selected.iter().map(DocId::new)),
            Self::All | Self::Filtered { .. } => None,
        }
    }

    /// Iterate selected `DocId`s in `[start, end_exclusive)` directly via
    /// `RoaringBitmap::range` in ascending `DocId` order with O(log containers)
    /// seek and zero full-bitmap scan or allocation.
    pub(crate) fn iter_range(
        &self,
        start: u64,
        end_exclusive: Option<u64>,
    ) -> Option<Box<dyn Iterator<Item = DocId> + '_>> {
        match self {
            Self::Selected(selected) => {
                let Ok(lo) = u32::try_from(start) else {
                    return Some(Box::new(std::iter::empty()));
                };
                match end_exclusive {
                    Some(end) => {
                        if end <= start {
                            return Some(Box::new(std::iter::empty()));
                        }
                        match u32::try_from(end) {
                            Ok(hi) => Some(Box::new(selected.range(lo..hi).map(DocId::new))),
                            Err(_) => Some(Box::new(selected.range(lo..).map(DocId::new))),
                        }
                    }
                    None => Some(Box::new(selected.range(lo..).map(DocId::new))),
                }
            }
            Self::All | Self::Filtered { .. } => None,
        }
    }

    /// Return `false` if this visibility provably contains no selected `DocId`
    /// in `[start, end_exclusive)` (O(log containers) for `Selected`;
    /// conservative `true` for `All` and `Filtered`).
    pub(crate) fn has_selected_in_range(&self, start: u64, end_exclusive: u64) -> bool {
        if start >= end_exclusive {
            return false;
        }
        match self {
            Self::Selected(selected) => {
                let Ok(lo) = u32::try_from(start) else {
                    return false;
                };
                match u32::try_from(end_exclusive) {
                    Ok(hi) => selected.range(lo..hi).next().is_some(),
                    Err(_) => selected.range(lo..).next().is_some(),
                }
            }
            Self::All | Self::Filtered { .. } => true,
        }
    }
}

/// A request's row-ID translation, excluded from reader-free cache snapshots.
#[derive(Clone)]
pub(super) enum DocumentRemapping {
    Sync(Arc<dyn RowIdRemapper>),
    Batch(Arc<dyn BatchRowIdRemapper>),
}

/// Reader-free, zero-strong-payload shared state preserved across verified
/// `FtsMappingSnapshot` idle caching and `with_store_and_cache` rebinds.
#[derive(Debug, Clone)]
pub(super) struct PartitionDocumentsSharedState {
    pub(super) shared_lengths: Arc<ArcSwapWeak<DocLengths>>,
    pub(super) shared_projection: Arc<ArcSwapWeak<VersionAddressProjection>>,
    pub(super) shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
    pub(super) shared_addresses: Arc<ArcSwapWeak<CompactRowAddresses>>,
    pub(super) shared_address_reservations: Arc<SharedAddressReservationTable>,
    pub(super) ordered_validation: Arc<AtomicU8>,
    pub(super) prewarm_complete: Arc<OnceCell<()>>,
}

impl DeepSizeOf for PartitionDocumentsSharedState {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        std::mem::size_of::<ArcSwapWeak<DocLengths>>()
            + std::mem::size_of::<ArcSwapWeak<VersionAddressProjection>>()
            + std::mem::size_of::<ArcSwapWeak<AddressDocIdLookup>>()
            + std::mem::size_of::<ArcSwapWeak<CompactRowAddresses>>()
            + std::mem::size_of::<SharedAddressReservationTable>()
            + std::mem::size_of::<AtomicU8>()
            + std::mem::size_of::<OnceCell<()>>()
    }
}

/// Modern query-side document state for one partition.
pub(super) struct PartitionDocuments {
    store: Arc<dyn IndexStore>,
    path: String,
    partition_id: u64,
    index_cache: WeakLanceCache,
    mapping_id: Uuid,
    use_physical_cache: bool,
    num_docs: usize,
    coordinate_rank: usize,
    persisted_total_tokens: Option<u64>,
    quantized_scoring: bool,
    /// The column this file names its document identities with, resolved once
    /// at load ([`docs_identity_column_of`]) so every read of the file agrees
    /// and `InvertedIndex::load` can check it against the domain the manifest
    /// declares.
    identity_column: &'static str,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    remapper: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    lengths: Arc<OnceCell<Arc<DocLengths>>>,
    shared_lengths: Arc<ArcSwapWeak<DocLengths>>,
    projection: Arc<OnceCell<Arc<VersionAddressProjection>>>,
    shared_projection: Arc<ArcSwapWeak<VersionAddressProjection>>,
    shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
    shared_addresses: Arc<ArcSwapWeak<CompactRowAddresses>>,
    shared_address_reservations: Arc<SharedAddressReservationTable>,
    ordered_validation: Arc<AtomicU8>,
    prewarm_complete: Arc<OnceCell<()>>,
    #[cfg(test)]
    reverse_lookup_pause_hook: Arc<ReverseLookupPauseHook>,
    #[cfg(test)]
    live_hull_pause_hook: Arc<ReverseLookupPauseHook>,
}

#[cfg(test)]
#[derive(Default)]
struct ReverseLookupPauseHook(std::sync::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>);

#[cfg(test)]
impl std::fmt::Debug for ReverseLookupPauseHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ReverseLookupPauseHook")
    }
}

/// Load-boundary discriminator between the read-only legacy representation and
/// the typed partitioned representation.  Query code dispatches on this enum
/// once; modern scoring never receives a partial legacy [`DocSet`].
#[derive(Debug, Clone)]
pub(super) enum PartitionDocumentStore {
    Legacy(Arc<DocSet>),
    Modern(Arc<PartitionDocuments>),
}

impl DeepSizeOf for PartitionDocumentStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Legacy(docs) => docs.deep_size_of_children(context),
            Self::Modern(docs) => docs.deep_size_of_children(context),
        }
    }
}

impl PartitionDocumentStore {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Legacy(docs) => docs.len(),
            Self::Modern(docs) => docs.len(),
        }
    }

    pub(crate) fn coordinate_rank(&self) -> usize {
        match self {
            Self::Legacy(docs) => docs.coordinate_rank(),
            Self::Modern(docs) => docs.coordinate_rank(),
        }
    }

    /// The column the partition's file names its document identities with,
    /// which `InvertedIndex::load` checks against the domain the manifest
    /// declared for the segment.
    pub(crate) fn identity_column(&self) -> &'static str {
        match self {
            Self::Legacy(docs) => docs.identity_column(),
            Self::Modern(docs) => docs.identity_column(),
        }
    }

    pub(crate) fn legacy(&self) -> Option<&Arc<DocSet>> {
        match self {
            Self::Legacy(docs) => Some(docs),
            Self::Modern(_) => None,
        }
    }

    pub(crate) fn modern(&self) -> Option<&Arc<PartitionDocuments>> {
        match self {
            Self::Legacy(_) => None,
            Self::Modern(docs) => Some(docs),
        }
    }

    pub(crate) async fn stats_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<PartitionStats> {
        match self {
            Self::Legacy(docs) => Ok(PartitionStats {
                num_docs: docs.len(),
                total_tokens: docs.total_tokens_num(),
            }),
            Self::Modern(docs) => docs.stats_with_io_stats(io_stats).await,
        }
    }

    pub(crate) fn cached_stats(&self) -> Option<PartitionStats> {
        match self {
            Self::Legacy(docs) => Some(PartitionStats {
                num_docs: docs.len(),
                total_tokens: docs.total_tokens_num(),
            }),
            Self::Modern(docs) => docs.cached_stats(),
        }
    }

    pub(crate) async fn prewarm(&self) -> Result<()> {
        match self {
            Self::Legacy(_) => Ok(()),
            Self::Modern(docs) => docs.prewarm().await,
        }
    }

    #[cfg(test)]
    pub(crate) fn query_ready(&self) -> bool {
        match self {
            Self::Legacy(_) => true,
            Self::Modern(docs) => docs.query_ready(),
        }
    }

    #[cfg(test)]
    pub(crate) fn prewarm_status(&self) -> FtsPrewarmDocumentStatus {
        match self {
            Self::Legacy(_) => FtsPrewarmDocumentStatus {
                prewarm_complete: true,
                scoring_ready: true,
                reverse_lookup_ready: true,
                ascending_addresses_ready: true,
                projection_resident: true,
            },
            Self::Modern(docs) => docs.prewarm_status(),
        }
    }

    pub(crate) async fn prewarm_status_async(
        &self,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        match self {
            Self::Legacy(_) => FtsPrewarmDocumentStatus {
                prewarm_complete: true,
                scoring_ready: true,
                reverse_lookup_ready: true,
                ascending_addresses_ready: true,
                projection_resident: true,
            },
            Self::Modern(docs) => docs.prewarm_status_async(passive_only).await,
        }
    }

    pub(crate) async fn load_build_docset(&self) -> Result<DocSet> {
        match self {
            Self::Legacy(docs) => Ok((**docs).clone()),
            Self::Modern(docs) => docs.load_build_docset().await,
        }
    }

    /// Estimated `(num_docs, bytes_per_doc_row)` for pre-load budget admission
    /// without reading `docs.lance`.
    pub(crate) fn estimated_docset_load_bytes(&self) -> (usize, usize) {
        match self {
            Self::Legacy(docs) => (docs.len(), 8 + 4 + 4 * docs.coordinate_rank()),
            Self::Modern(docs) => (docs.num_docs, 8 + 4 + 4 * docs.coordinate_rank),
        }
    }

    /// Stream `docs.lance` in bounded 65,536-row chunks with zero `inv`
    /// allocation, applying any active FRI remapping in place (tombstoning
    /// deleted rows) so filtered rewrites never spike peak memory.
    pub(crate) async fn load_build_docset_for_filter(&self) -> Result<DocSet> {
        match self {
            Self::Legacy(docs) => {
                let mut cloned = (**docs).clone();
                cloned.clear_reverse_lookup();
                Ok(cloned)
            }
            Self::Modern(docs) => docs.load_build_docset_for_filter().await,
        }
    }

    /// This partition's documents keyed by row address; see
    /// [`AddressKeyedDocuments`].
    #[cfg(test)]
    pub(crate) async fn address_keyed(&self) -> Result<AddressKeyedDocuments> {
        self.address_keyed_with_io_stats(None).await
    }

    pub(crate) async fn address_keyed_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<AddressKeyedDocuments> {
        match self {
            Self::Legacy(docs) => Ok(AddressKeyedDocuments::from_docset(docs.clone())),
            Self::Modern(docs) => docs.address_keyed_with_io_stats(io_stats).await,
        }
    }
}

/// One partition's documents keyed by row address instead of [`DocId`].
///
/// A scan that spans several columns can only join them on the row address:
/// each column has its own index, its own partitioning and its own DocId space.
/// Such a scan needs both directions: `DocId -> address` to place a posting,
/// and `address -> length` to read a candidate row's contribution from a column
/// it may hold no posting for at all, which rules out carrying a DocId through
/// the merge instead.
///
/// The modern variant materializes nothing per query: it clones the partition's
/// cached lengths, its resident address projection and the address-sorted DocId
/// lookup, all of which are per-partition state that [`PartitionDocuments::prewarm`]
/// fills and that outlives the query. It does keep the whole address column
/// resident, unlike the single-column path which resolves addresses only for the
/// final top-k, because every candidate row needs a length from every column.
#[derive(Debug, Clone)]
pub(super) struct AddressKeyedDocuments(AddressKeyedSource);

#[derive(Debug, Clone)]
enum AddressKeyedSource {
    /// Legacy partitions already own a complete row-address-keyed [`DocSet`].
    Legacy(Arc<DocSet>),
    Modern {
        projection: ResidentAddressProjection,
        doc_ids_by_address: Arc<AddressDocIdLookup>,
        lengths: Arc<DocLengths>,
        /// Memoized per partition; see
        /// [`ResidentAddressProjection::dense_and_strictly_ascending`].
        strictly_ascending: bool,
    },
}

impl AddressKeyedDocuments {
    /// View a legacy partition's complete [`DocSet`], which is already keyed by
    /// row address.
    pub(crate) fn from_docset(docs: Arc<DocSet>) -> Self {
        Self(AddressKeyedSource::Legacy(docs))
    }

    /// Number of documents, counting the dead slots a remapped partition keeps
    /// so its DocIds stay aligned with the posting lists.
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.len(),
            AddressKeyedSource::Modern { lengths, .. } => lengths.len(),
        }
    }

    /// Row address of `doc_id`, or [`RowAddress::TOMBSTONE_ROW`] when the slot is
    /// not live.
    #[inline]
    pub(crate) fn row_address(&self, doc_id: u32) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.row_id(doc_id),
            AddressKeyedSource::Modern { projection, .. } => projection
                .address(DocId::new(doc_id))
                .unwrap_or(RowAddress::TOMBSTONE_ROW),
        }
    }

    /// Add the fragments that can contribute a hit under this source's mask.
    pub(super) fn extend_candidate_fragments(
        &self,
        mask: &RowAddrMask,
        fragments: &mut RoaringBitmap,
    ) {
        match &self.0 {
            AddressKeyedSource::Modern { projection, .. } => {
                projection.extend_fragments_where(fragments, |addr| mask.selected(addr));
            }
            AddressKeyedSource::Legacy(docs) => {
                for (&addr, _) in docs.iter() {
                    let fragment = RowAddress::from(addr).fragment_id();
                    if addr != RowAddress::TOMBSTONE_ROW
                        && !fragments.contains(fragment)
                        && mask.selected(addr)
                    {
                        fragments.insert(fragment);
                    }
                }
            }
        }
    }

    /// Closed `(min_address, max_address)` bounds of live documents in this
    /// partition when known in O(1), or `None` for legacy DocSets.
    /// Returns `Some((1, 0))` (an empty range) for an empty modern partition.
    #[inline]
    pub(crate) fn address_bounds(&self) -> Option<(u64, u64)> {
        match &self.0 {
            AddressKeyedSource::Legacy(_) => None,
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                ..
            } => Some(doc_ids_by_address.address_bounds(projection)),
        }
    }

    /// Total length of the row at `address`: the sum over every document the row
    /// owns in this partition, or 0 when the partition holds none (an empty or
    /// null field, a row outside the partition, or a dead slot).
    ///
    /// Released V1/V2 list indexes indexed each `List<String>` element as its own
    /// document, so one row can own a whole run of documents and every one of
    /// them contributes.
    #[inline]
    pub(crate) fn doc_length_at(&self, address: u64) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.doc_length_by_row_id(address),
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                lengths,
                ..
            } => {
                let mut sum = 0u64;
                doc_ids_by_address.for_each_doc_id_at(projection, address, |doc_id| {
                    sum += u64::from(lengths.exact(DocId::new(doc_id)));
                });
                sum
            }
        }
    }

    /// Every live DocId the row at `address` owns in this partition.
    ///
    /// `None` for a legacy partition: its [`DocSet`] does not key documents by the
    /// DocIds a compressed posting list holds, so callers keep walking postings
    /// through [`Self::row_address`] there.
    pub(crate) fn doc_ids_at(&self, address: u64) -> Option<impl Iterator<Item = u32> + '_> {
        match &self.0 {
            AddressKeyedSource::Legacy(_) => None,
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                ..
            } => Some(doc_ids_by_address.doc_ids_at(projection, address)),
        }
    }

    /// Number of distinct row addresses the live documents cover.
    ///
    /// Equal to [`Self::len`] whenever each row owns a single live document.
    /// Row-granularity corpus statistics need this count; see
    /// [`Self::doc_length_at`] for why the two can differ.
    pub(crate) fn num_distinct_rows(&self) -> usize {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.num_distinct_rows(),
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                strictly_ascending,
                ..
            } => {
                if *strictly_ascending {
                    return self.len();
                }
                doc_ids_by_address.num_distinct_rows(projection)
            }
        }
    }
}

impl std::fmt::Debug for PartitionDocuments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionDocuments")
            .field("path", &self.path)
            .field("num_docs", &self.num_docs)
            .field("coordinate_rank", &self.coordinate_rank)
            .field("persisted_total_tokens", &self.persisted_total_tokens)
            .field("lengths_loaded", &self.has_cached_lengths())
            .field("projection_loaded", &self.current_projection().is_some())
            .finish()
    }
}

impl DeepSizeOf for PartitionDocuments {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.lengths
            .get()
            .map(|lengths| lengths.deep_size_of_children(context))
            .unwrap_or(0)
            + self
                .projection
                .get()
                .map(|projection| projection.deep_size_of_children(context))
                .unwrap_or(0)
    }
}

pub(super) struct DocsFileMetadata {
    pub(super) num_docs: usize,
    pub(super) coordinate_rank: usize,
    pub(super) persisted_total_tokens: Option<u64>,
    pub(super) identity_column: &'static str,
}

impl PartitionDocuments {
    pub(super) fn parse_file_metadata(
        reader: &dyn IndexReader,
        path: &str,
    ) -> Result<DocsFileMetadata> {
        let num_docs = reader.num_rows();
        if num_docs > u32::MAX as usize {
            return Err(corrupt_docs(
                path,
                format!("document count {num_docs} exceeds dense DocId capacity"),
            ));
        }
        let persisted_total_tokens = reader
            .schema()
            .metadata
            .get(TOTAL_TOKENS_KEY)
            .map(|value| {
                value.parse::<u64>().map_err(|error| {
                    corrupt_docs(
                        path,
                        format!("invalid {TOTAL_TOKENS_KEY} metadata value {value:?}: {error}"),
                    )
                })
            })
            .transpose()?;
        let coordinate_rank = super::stored_document_coordinates(reader.schema()).len();
        let identity_column = docs_identity_column_of(reader)?;
        Ok(DocsFileMetadata {
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            identity_column,
        })
    }

    pub(crate) fn try_new(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        reader: &dyn IndexReader,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        quantized_scoring: bool,
    ) -> Result<Self> {
        let num_docs = reader.num_rows();
        if num_docs > u32::MAX as usize {
            return Err(corrupt_docs(
                &path,
                format!("document count {num_docs} exceeds dense DocId capacity"),
            ));
        }
        let persisted_total_tokens = reader
            .schema()
            .metadata
            .get(TOTAL_TOKENS_KEY)
            .map(|value| {
                value.parse::<u64>().map_err(|error| {
                    corrupt_docs(
                        &path,
                        format!("invalid {TOTAL_TOKENS_KEY} metadata value {value:?}: {error}"),
                    )
                })
            })
            .transpose()?;
        let coordinate_rank = super::stored_document_coordinates(reader.schema()).len();
        let identity_column = docs_identity_column_of(reader)?;
        Ok(Self {
            store,
            path,
            partition_id,
            index_cache,
            mapping_id: Uuid::new_v4(),
            use_physical_cache: false,
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            quantized_scoring,
            identity_column,
            remapper,
            batch_remapper: None,
            lengths: Arc::new(OnceCell::new()),
            shared_lengths: Arc::new(ArcSwapWeak::from(Weak::new())),
            projection: Arc::new(OnceCell::new()),
            shared_projection: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_reverse_lookup: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_addresses: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_address_reservations: Arc::new(SharedAddressReservationTable::default()),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            prewarm_complete: Arc::new(OnceCell::new()),
            #[cfg(test)]
            reverse_lookup_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
            #[cfg(test)]
            live_hull_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_physical(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        mapping_id: Uuid,
        num_docs: usize,
        coordinate_rank: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        identity_column: &'static str,
        remapping: Option<DocumentRemapping>,
        shared_state: Option<PartitionDocumentsSharedState>,
    ) -> Self {
        let (remapper, batch_remapper) = match remapping {
            Some(DocumentRemapping::Sync(remapper)) => (Some(remapper), None),
            Some(DocumentRemapping::Batch(remapper)) => (None, Some(remapper)),
            None => (None, None),
        };
        let state = shared_state.unwrap_or_else(|| PartitionDocumentsSharedState {
            shared_lengths: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_projection: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_reverse_lookup: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_addresses: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_address_reservations: Arc::new(SharedAddressReservationTable::default()),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            prewarm_complete: Arc::new(OnceCell::new()),
        });
        let docs = Self {
            store,
            path,
            partition_id,
            index_cache,
            mapping_id,
            use_physical_cache: true,
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            quantized_scoring,
            identity_column,
            remapper,
            batch_remapper,
            lengths: Arc::new(OnceCell::new()),
            shared_lengths: state.shared_lengths,
            projection: Arc::new(OnceCell::new()),
            shared_projection: state.shared_projection,
            shared_reverse_lookup: state.shared_reverse_lookup,
            shared_addresses: state.shared_addresses,
            shared_address_reservations: state.shared_address_reservations,
            ordered_validation: state.ordered_validation,
            prewarm_complete: state.prewarm_complete,
            #[cfg(test)]
            reverse_lookup_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
            #[cfg(test)]
            live_hull_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
        };
        docs.prebind_from_cache();
        docs
    }

    pub(super) fn shared_state(&self) -> PartitionDocumentsSharedState {
        PartitionDocumentsSharedState {
            shared_lengths: self.shared_lengths.clone(),
            shared_projection: self.shared_projection.clone(),
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
            shared_addresses: self.shared_addresses.clone(),
            shared_address_reservations: self.shared_address_reservations.clone(),
            ordered_validation: self.ordered_validation.clone(),
            prewarm_complete: self.prewarm_complete.clone(),
        }
    }

    pub(crate) fn prebind_from_cache(&self) {
        if !self.use_physical_cache || !self.index_cache.is_enabled() {
            return;
        }
        if self.shared_lengths.load().strong_count() == 0
            && let Some(lengths) = self.index_cache.try_get_immediate_with_key(&DocLengthsKey {
                partition_id: self.partition_id,
            })
        {
            self.shared_lengths.store(Arc::downgrade(&lengths));
        }
        if self.shared_projection.load().strong_count() == 0
            && let Some(projection) =
                self.index_cache
                    .try_get_immediate_with_key(&PartitionAddressProjectionKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    })
        {
            self.shared_projection.store(Arc::downgrade(&projection));
        }
        if self.shared_reverse_lookup.load().strong_count() == 0
            && let Some(lookup) =
                self.index_cache
                    .try_get_immediate_with_key(&PartitionReverseLookupKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    })
        {
            self.shared_reverse_lookup.store(Arc::downgrade(&lookup));
        }
        if !self.is_remapped()
            && self.shared_addresses.load().strong_count() == 0
            && let Some(row_ids) = self.index_cache.try_get_immediate_with_key(&DocRowIdsKey {
                partition_id: self.partition_id,
            })
        {
            self.shared_addresses
                .store(Arc::downgrade(&row_ids.row_ids));
        }
    }

    /// Async RAM-only probe sibling of [`Self::prebind_from_cache`] so
    /// async-only cache backends (such as Moka) also prebind resident document
    /// metadata across address mappings without promoting from disk.
    pub(crate) async fn prebind_from_cache_async(&self) {
        if !self.use_physical_cache || !self.index_cache.is_enabled() {
            return;
        }
        if self.shared_lengths.load().strong_count() == 0 {
            let key = DocLengthsKey {
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(lengths) = hit {
                self.shared_lengths.store(Arc::downgrade(&lengths));
            }
        }
        if self.shared_projection.load().strong_count() == 0 {
            let key = PartitionAddressProjectionKey {
                mapping_id: self.mapping_id,
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(projection) = hit {
                self.shared_projection.store(Arc::downgrade(&projection));
            }
        }
        if self.shared_reverse_lookup.load().strong_count() == 0 {
            let key = PartitionReverseLookupKey {
                mapping_id: self.mapping_id,
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(lookup) = hit {
                self.shared_reverse_lookup.store(Arc::downgrade(&lookup));
            }
        }
        if !self.is_remapped() && self.shared_addresses.load().strong_count() == 0 {
            let key = DocRowIdsKey {
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(row_ids) = hit {
                self.shared_addresses
                    .store(Arc::downgrade(&row_ids.row_ids));
            }
        }
    }

    /// Additive sibling of [`Self::try_new`] for mappings that require
    /// asynchronous batch row-ID translation.
    pub(crate) fn try_new_with_remapping(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        reader: &dyn IndexReader,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        quantized_scoring: bool,
    ) -> Result<Self> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let mut docs = Self::try_new(
            store,
            path,
            partition_id,
            index_cache,
            reader,
            None,
            quantized_scoring,
        )?;
        docs.batch_remapper = remapping;
        debug_assert!(docs.remapper.is_none() || docs.batch_remapper.is_none());
        Ok(docs)
    }

    /// Share reader-free state within the same index and fragment-reuse namespace.
    /// Cache misses use the current store and remapper; no previous request's
    /// readers or storage credentials are retained by the shared cells.
    pub(crate) fn with_store(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
    ) -> Self {
        self.with_store_and_cache(store, remapping, None)
    }

    /// Like [`Self::with_store`], optionally rebinding the weak partition cache
    /// handle to a live `LanceCache` across session turnover while preserving
    /// decoded document lengths and projections.
    pub(crate) fn with_store_and_cache(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        index_cache: Option<&lance_core::cache::LanceCache>,
    ) -> Self {
        let (remapper, batch_remapper) = match remapping {
            Some(DocumentRemapping::Sync(remapper)) => (Some(remapper), None),
            Some(DocumentRemapping::Batch(remapper)) => (None, Some(remapper)),
            None => (None, None),
        };
        Self {
            store,
            path: self.path.clone(),
            partition_id: self.partition_id,
            index_cache: index_cache
                .map(WeakLanceCache::from)
                .unwrap_or_else(|| self.index_cache.clone()),
            mapping_id: self.mapping_id,
            use_physical_cache: self.use_physical_cache,
            num_docs: self.num_docs,
            coordinate_rank: self.coordinate_rank,
            persisted_total_tokens: self.persisted_total_tokens,
            quantized_scoring: self.quantized_scoring,
            identity_column: self.identity_column,
            remapper,
            batch_remapper,
            lengths: self.lengths.clone(),
            shared_lengths: self.shared_lengths.clone(),
            projection: self.projection.clone(),
            shared_projection: self.shared_projection.clone(),
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
            shared_addresses: self.shared_addresses.clone(),
            shared_address_reservations: self.shared_address_reservations.clone(),
            ordered_validation: self.ordered_validation.clone(),
            prewarm_complete: self.prewarm_complete.clone(),
            #[cfg(test)]
            reverse_lookup_pause_hook: self.reverse_lookup_pause_hook.clone(),
            #[cfg(test)]
            live_hull_pause_hook: self.live_hull_pause_hook.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_reverse_lookup_pause_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.reverse_lookup_pause_hook.0.lock().unwrap() = hook;
    }

    #[cfg(test)]
    pub(crate) fn set_live_hull_pause_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.live_hull_pause_hook.0.lock().unwrap() = hook;
    }

    #[cfg(test)]
    pub(crate) fn live_hull_pause_hook(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.live_hull_pause_hook.0.lock().unwrap().clone()
    }

    pub(crate) fn len(&self) -> usize {
        self.num_docs
    }

    #[inline]
    fn is_remapped(&self) -> bool {
        self.remapper.is_some() || self.batch_remapper.is_some()
    }

    #[inline]
    fn should_compact(&self, has_pool_reservation: bool) -> bool {
        self.num_docs >= COMPACT_MIN_DOCS
            && !has_pool_reservation
            && index_payload_budget(self.store.as_ref()).is_none()
    }

    #[inline]
    fn should_window_read(&self, has_pool_reservation: bool) -> bool {
        self.num_docs > DOC_READ_WINDOW_ROWS
            && !has_pool_reservation
            && index_payload_budget(self.store.as_ref()).is_none()
    }

    /// Upper-bound peak bytes allocated when materializing a cold address
    /// projection, including raw `ROW_ID`, remapped `Vec<u64>`, `live_docs`
    /// `RoaringBitmap`, and `remap_row_ids_async` chunk scratch buffers.
    pub(crate) fn address_projection_decode_bytes(&self) -> usize {
        let raw = self.num_docs.saturating_mul(std::mem::size_of::<u64>());
        if self.batch_remapper.is_some() || self.remapper.is_some() {
            // Peak live allocations for remapping:
            // 1. Raw `UInt64Array` (`8N`) + remapped `Vec<u64>` (`8N`).
            // 2. `RoaringBitmap` over `0..N`: at most 8 KiB + 64 B header per
            //    65,536-doc container (and <= 2 B/doc for tiny partitions).
            let containers = self.num_docs.div_ceil(65_536);
            let live_docs_upper = self
                .num_docs
                .saturating_mul(std::mem::size_of::<u16>())
                .min(containers.saturating_mul(8 * 1024))
                .saturating_add(containers.saturating_mul(64));
            // 3. Batch remapping chunk scratch (`C = min(N, BATCH_REMAP_CHUNK_SIZE)`):
            //    - `remap_row_ids_async`: outer `result: Vec<Option<u64>>` (`16C`).
            //    - `QueryRowIdRemapper::remap_row_ids_excluding`: inner
            //      `result: Vec<Option<u64>>` (`16C`), `output: Vec<Option<u64>>` (`16C`),
            //      `owned: Vec<bool>` (`1C`), `pending`/`positions: Vec<usize>` with
            //      growth headroom (`2 * size_of::<usize>() * C`), per-hop input
            //      `rows: Vec<u64>` (`8C`), and per-hop output `Vec<Option<u64>>` (`16C`).
            //    - `StablePartitionMapping::remap_row_ids`: `requests: Vec<(u64, usize)>`
            //      (`16C`) plus a full held `RowMapChunk` (`ROW_MAP_CACHE_CHUNK_BLOCKS *
            //      DEFAULT_BLOCK_ROWS` `u16` labels + Arrow validity bitmap), because even
            //      a sparse fragment with few non-null indexed docs decodes full row-map
            //      blocks / chunks.
            let batch_scratch = if self.batch_remapper.is_some() && self.num_docs > 0 {
                let chunk = self.num_docs.min(BATCH_REMAP_CHUNK_SIZE);
                let per_row_scratch = std::mem::size_of::<Option<u64>>()
                    .saturating_mul(4)
                    .saturating_add(std::mem::size_of::<bool>())
                    .saturating_add(std::mem::size_of::<usize>().saturating_mul(2))
                    .saturating_add(std::mem::size_of::<u64>())
                    .saturating_add(std::mem::size_of::<(u64, usize)>());
                let max_label_chunk_rows = crate::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BLOCKS
                    .saturating_mul(
                        lance_core::utils::stable_partition::DEFAULT_BLOCK_ROWS as usize,
                    );
                let label_chunk_bytes = crate::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BYTES
                    .saturating_add(max_label_chunk_rows.div_ceil(8));
                chunk
                    .saturating_mul(per_row_scratch)
                    .saturating_add(label_chunk_bytes)
            } else {
                0
            };
            raw.saturating_mul(2)
                .saturating_add(live_docs_upper)
                .saturating_add(batch_scratch)
        } else {
            raw
        }
    }

    fn has_cached_lengths(&self) -> bool {
        self.lengths.get().is_some() || self.shared_lengths.load().strong_count() > 0
    }

    fn current_projection(&self) -> Option<Arc<VersionAddressProjection>> {
        self.projection
            .get()
            .cloned()
            .or_else(|| self.shared_projection.load().upgrade())
    }

    /// Pin an already-resident reverse lookup or report the upper-bound `4N`
    /// build bytes required when none is currently alive. Callers pass the
    /// pinned lookup into [`Self::visibility_with_projection`] so cache
    /// eviction while awaiting projection loading cannot trigger an unreserved
    /// rebuild of the `Box<[u32]>` permutation.
    pub(crate) fn pin_or_size_reverse_lookup(&self) -> (Option<Arc<AddressDocIdLookup>>, usize) {
        let existing = self.shared_reverse_lookup.load().upgrade().or_else(|| {
            self.current_projection()
                .and_then(|projection| projection.doc_ids_by_address.get().cloned())
        });
        match existing {
            Some(lookup) => (Some(lookup), 0),
            None => (
                None,
                self.num_docs.saturating_mul(std::mem::size_of::<u32>()),
            ),
        }
    }

    fn reverse_lookup_cache_binding(&self) -> Option<ReverseLookupCacheBinding> {
        self.use_physical_cache.then(|| ReverseLookupCacheBinding {
            index_cache: self.index_cache.clone(),
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
        })
    }

    pub(crate) fn identity_column(&self) -> &'static str {
        self.identity_column
    }

    /// Raw partition files are reusable only if maintenance needs neither
    /// address translation nor removal of any persisted document.
    ///
    /// Scans identities in explicit bounded 65,536-row `read_range` windows
    /// (and slices resident addresses into the same windows) so fallback
    /// readers inheriting `IndexReader::read_range_stream` never materialize
    /// the entire identity column before strict-memory admission, stopping on
    /// the first excluded row.
    pub(crate) async fn can_copy_unchanged(
        &self,
        filter: Option<&OldIndexDataFilter>,
    ) -> Result<bool> {
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            return Ok(false);
        }
        let Some(filter) = filter else {
            return Ok(true);
        };
        if self.num_docs == 0 {
            return Ok(true);
        }
        const CAN_COPY_WINDOW_ROWS: usize = 65_536;
        if let Some(row_ids) = self.shared_addresses.load().upgrade() {
            for start in (0..row_ids.len()).step_by(CAN_COPY_WINDOW_ROWS) {
                let len = (row_ids.len() - start).min(CAN_COPY_WINDOW_ROWS);
                let window = row_ids.slice_u64_window(start, len);
                if filter.filter_row_ids(&window).true_count() != len {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let reader = self.reader().await?;
        for start in (0..self.num_docs).step_by(CAN_COPY_WINDOW_ROWS) {
            let end = (start + CAN_COPY_WINDOW_ROWS).min(self.num_docs);
            let batch = reader
                .read_range(start..end, Some(&[self.identity_column]))
                .await?;
            let row_ids = required_u64_column(&batch, self.identity_column, &self.path)?;
            if row_ids.null_count() != 0 {
                return Err(corrupt_docs(
                    &self.path,
                    format!("{} contains null values", self.identity_column),
                ));
            }
            let expected = end - start;
            if row_ids.len() != expected {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "{} returned {} rows for range {start}..{end}",
                        self.identity_column,
                        row_ids.len()
                    ),
                ));
            }
            if filter.filter_row_ids(row_ids).true_count() != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn coordinate_rank(&self) -> usize {
        self.coordinate_rank
    }

    #[cfg(test)]
    pub(crate) fn lengths_loaded(&self) -> bool {
        self.has_cached_lengths()
    }

    #[cfg(test)]
    pub(crate) fn projection_loaded(&self) -> bool {
        self.current_projection().is_some()
    }

    #[cfg(test)]
    pub(crate) fn address_buffer_handle(&self) -> Weak<CompactRowAddresses> {
        self.shared_addresses.load_full()
    }

    pub(crate) fn projection_resident(&self) -> bool {
        let Some(projection) = self.current_projection() else {
            return false;
        };
        match &projection.addresses {
            AddressValues::Owned(_) => true,
            AddressValues::Shared { .. } => self.shared_addresses.load().strong_count() > 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn query_ready(&self) -> bool {
        self.prewarm_status().query_ready()
    }

    #[cfg(test)]
    pub(crate) fn prewarm_status(&self) -> FtsPrewarmDocumentStatus {
        FtsPrewarmDocumentStatus {
            prewarm_complete: self.prewarm_complete.initialized(),
            scoring_ready: self
                .cached_lengths()
                .is_some_and(|lengths| lengths.scoring_ready()),
            reverse_lookup_ready: self.pin_or_size_reverse_lookup().0.is_some(),
            ascending_addresses_ready: CachedRowAddressOrder::from_raw(
                self.ordered_validation.load(AtomicOrdering::Acquire),
            ) != CachedRowAddressOrder::Unknown,
            projection_resident: self.projection_resident(),
        }
    }

    pub(crate) async fn prewarm_status_async(
        &self,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        if self.use_physical_cache && self.index_cache.is_enabled() {
            return Self::prewarm_status_from_shared(
                &self.shared_state(),
                &self.index_cache,
                self.mapping_id,
                self.partition_id,
                self.quantized_scoring,
                passive_only,
            )
            .await;
        }

        let ascending_addresses_ready =
            CachedRowAddressOrder::from_raw(self.ordered_validation.load(AtomicOrdering::Acquire))
                != CachedRowAddressOrder::Unknown;
        let projection_resident = match self.projection.get() {
            Some(projection) => match &projection.addresses {
                AddressValues::Owned(_) => true,
                AddressValues::Shared { .. } => {
                    let row_ids_key = DocRowIdsKey {
                        partition_id: self.partition_id,
                    };
                    if passive_only {
                        if self.index_cache.is_enabled() {
                            self.index_cache.peek_resident_with_key(&row_ids_key).await
                        } else {
                            self.shared_addresses.load().strong_count() > 0
                        }
                    } else if self.index_cache.is_enabled() {
                        if self.index_cache.peek_resident_with_key(&row_ids_key).await {
                            match self
                                .index_cache
                                .with_load_origin(CacheLoadOrigin::Warm)
                                .get_resident_with_key(&row_ids_key)
                                .await
                            {
                                Some(actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                None => false,
                            }
                        } else if self.shared_addresses.load().strong_count() > 0 {
                            match fetch_active_warm_ram_entry(&self.index_cache, &row_ids_key).await
                            {
                                Some(actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                None => false,
                            }
                        } else {
                            false
                        }
                    } else {
                        self.shared_addresses.load().strong_count() > 0
                    }
                }
            },
            None => false,
        };

        FtsPrewarmDocumentStatus {
            prewarm_complete: self.prewarm_complete.initialized(),
            scoring_ready: self
                .lengths
                .get()
                .is_some_and(|lengths| lengths.scoring_ready()),
            reverse_lookup_ready: self
                .projection
                .get()
                .is_some_and(|projection| projection.doc_ids_by_address.initialized()),
            ascending_addresses_ready,
            projection_resident,
        }
    }

    pub(super) async fn prewarm_status_from_shared(
        shared: &PartitionDocumentsSharedState,
        index_cache: &WeakLanceCache,
        mapping_id: Uuid,
        partition_id: u64,
        quantized_scoring: bool,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        let ascending_addresses_ready = CachedRowAddressOrder::from_raw(
            shared.ordered_validation.load(AtomicOrdering::Acquire),
        ) != CachedRowAddressOrder::Unknown;
        let lengths_key = DocLengthsKey { partition_id };
        let proj_key = PartitionAddressProjectionKey {
            mapping_id,
            partition_id,
        };
        let reverse_key = PartitionReverseLookupKey {
            mapping_id,
            partition_id,
        };
        let row_ids_key = DocRowIdsKey { partition_id };

        if passive_only {
            let lengths_resident = index_cache.peek_resident_with_key(&lengths_key).await;
            let scoring_ready = lengths_resident
                && if quantized_scoring {
                    shared
                        .shared_lengths
                        .load()
                        .upgrade()
                        .is_some_and(|lengths| lengths.scoring_ready())
                } else {
                    true
                };
            let proj_resident_key = index_cache.peek_resident_with_key(&proj_key).await;
            let projection_resident = if proj_resident_key {
                match shared.shared_projection.load().upgrade() {
                    Some(proj) => match &proj.addresses {
                        AddressValues::Owned(_) => true,
                        AddressValues::Shared { .. } => {
                            index_cache.peek_resident_with_key(&row_ids_key).await
                        }
                    },
                    None => false,
                }
            } else {
                false
            };
            let reverse_lookup_ready = index_cache.peek_resident_with_key(&reverse_key).await;
            return FtsPrewarmDocumentStatus {
                prewarm_complete: shared.prewarm_complete.initialized(),
                scoring_ready,
                reverse_lookup_ready,
                ascending_addresses_ready,
                projection_resident,
            };
        }

        let scoring_ready = match fetch_active_warm_ram_entry(index_cache, &lengths_key).await {
            Some(actual) => {
                shared.shared_lengths.store(Arc::downgrade(&actual));
                actual.scoring_ready()
            }
            None => false,
        };
        let projection_resident = match fetch_active_warm_ram_entry(index_cache, &proj_key).await {
            Some(actual_proj) => {
                shared.shared_projection.store(Arc::downgrade(&actual_proj));
                match &actual_proj.addresses {
                    AddressValues::Owned(_) => true,
                    AddressValues::Shared { .. } => {
                        match fetch_active_warm_ram_entry(index_cache, &row_ids_key).await {
                            Some(actual_row_ids) => {
                                shared
                                    .shared_addresses
                                    .store(Arc::downgrade(&actual_row_ids.row_ids));
                                true
                            }
                            None => false,
                        }
                    }
                }
            }
            None => false,
        };
        let reverse_lookup_ready =
            match fetch_active_warm_ram_entry(index_cache, &reverse_key).await {
                Some(actual) => {
                    shared.shared_reverse_lookup.store(Arc::downgrade(&actual));
                    true
                }
                None => false,
            };

        FtsPrewarmDocumentStatus {
            prewarm_complete: shared.prewarm_complete.initialized(),
            scoring_ready,
            reverse_lookup_ready,
            ascending_addresses_ready,
            projection_resident,
        }
    }

    async fn reader(&self) -> Result<Arc<dyn IndexReader>> {
        self.reader_with_io_stats(None).await
    }

    async fn reader_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<dyn IndexReader>> {
        match io_stats {
            Some(stats) => {
                self.store
                    .open_index_file_with_io_stats(&self.path, stats)
                    .await
            }
            None => self.store.open_index_file(&self.path).await,
        }
    }

    async fn row_ids_column_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<CompactRowAddresses>> {
        self.row_ids_column_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await
            .map(|(row_ids, _)| row_ids)
    }

    async fn row_ids_column_with_cache_and_reservation(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        Arc<CompactRowAddresses>,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let store = self.store.clone();
        let path = self.path.clone();
        let num_docs = self.num_docs;
        let identity = self.identity_column;
        let has_pool_reservation = pool_reservation.is_some();
        let compact = self.should_compact(has_pool_reservation);
        let windowed = self.should_window_read(has_pool_reservation);
        let cached = index_cache
            .get_or_insert_with_key(
                DocRowIdsKey {
                    partition_id: self.partition_id,
                },
                || async move {
                    let reader = match io_stats {
                        Some(stats) => store.open_index_file_with_io_stats(&path, stats).await?,
                        None => store.open_index_file(&path).await?,
                    };
                    if windowed {
                        let mut builder = CompactRowAddressesBuilder::new(num_docs);
                        for start in (0..num_docs).step_by(DOC_READ_WINDOW_ROWS) {
                            let end = (start + DOC_READ_WINDOW_ROWS).min(num_docs);
                            let batch = reader.read_range(start..end, Some(&[identity])).await?;
                            let row_ids = required_u64_column(&batch, identity, &path)?;
                            validate_document_identities(row_ids, end - start, &path)?;
                            builder.push_slice(row_ids.values());
                        }
                        Ok(CachedDocRowIds {
                            row_ids: Arc::new(builder.finish()),
                        })
                    } else {
                        let batch = reader.read_range(0..num_docs, Some(&[identity])).await?;
                        let row_ids = required_u64_column(&batch, identity, &path)?;
                        validate_document_identities(row_ids, num_docs, &path)?;
                        let row_ids = Arc::new(row_ids.clone());
                        let compact_ids = if compact {
                            CompactRowAddresses::from_array_compact(row_ids)
                        } else {
                            CompactRowAddresses::from_raw_array(row_ids)
                        };
                        Ok(CachedDocRowIds {
                            row_ids: Arc::new(compact_ids),
                        })
                    }
                },
            )
            .await?;
        let row_ids = cached.row_ids.clone();
        // Bind or deduplicate the pool-keyed reservation BEFORE publishing
        // `shared_addresses` so any concurrent reader upgrading the weak
        // pointer observes it immediately.
        let chosen_reservation = match pool_reservation {
            Some((pool, reservation))
                if self.remapper.is_none() && self.batch_remapper.is_none() =>
            {
                Some(self.shared_address_reservations.reuse_or_register(
                    &row_ids,
                    pool,
                    reservation,
                ))
            }
            Some((_, reservation)) => Some(reservation),
            None => None,
        };
        self.shared_addresses.store(Arc::downgrade(&row_ids));
        Ok((row_ids, chosen_reservation))
    }

    fn lengths_from_batch(&self, batch: &RecordBatch) -> Result<DocLengths> {
        let column = required_u32_column(batch, NUM_TOKEN_COL, &self.path)?;
        if column.null_count() != 0 {
            return Err(corrupt_docs(
                &self.path,
                format!("{NUM_TOKEN_COL} contains null values"),
            ));
        }
        if self.should_compact(false) {
            return DocLengths::try_new_compact(
                column.values(),
                self.num_docs,
                self.persisted_total_tokens,
                self.quantized_scoring,
                &self.path,
            );
        }
        let mut lengths = DocLengths::try_new(
            column.values().clone(),
            self.num_docs,
            self.persisted_total_tokens,
            self.quantized_scoring,
            &self.path,
        )?;
        if self.quantized_scoring
            && let Some(budget) = index_payload_budget(self.store.as_ref())
        {
            // The lengths cell survives the scoring caller. The quantized
            // backing stays admitted until the last owner drops the cell.
            let bytes = (self.num_docs as u64)
                .checked_mul(2)
                .ok_or_else(|| Error::backpressure("FTS document norms exceed their size bound"))?;
            lengths.admitted_norms = Some(budget.reserve(bytes)?);
        }
        Ok(lengths)
    }

    async fn read_lengths_from_reader(&self, reader: &dyn IndexReader) -> Result<DocLengths> {
        if self.should_window_read(false) {
            let mut builder = DocLengthsBuilder::new(self.num_docs, self.quantized_scoring);
            for start in (0..self.num_docs).step_by(DOC_READ_WINDOW_ROWS) {
                let end = (start + DOC_READ_WINDOW_ROWS).min(self.num_docs);
                let batch = reader
                    .read_range(start..end, Some(&[NUM_TOKEN_COL]))
                    .await?;
                let column = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                if column.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("{NUM_TOKEN_COL} contains null values"),
                    ));
                }
                if column.len() != end - start {
                    return Err(corrupt_docs(
                        &self.path,
                        format!(
                            "{NUM_TOKEN_COL} returned {} rows for range {start}..{end}",
                            column.len()
                        ),
                    ));
                }
                builder.push_slice(column.values(), &self.path)?;
            }
            return builder.finish(self.persisted_total_tokens, &self.path);
        }
        let batch = reader
            .read_range(0..self.num_docs, Some(&[NUM_TOKEN_COL]))
            .await?;
        self.lengths_from_batch(&batch)
    }

    #[cfg(test)]
    pub(crate) async fn stats(&self) -> Result<PartitionStats> {
        self.stats_with_io_stats(None).await
    }

    pub(crate) async fn stats_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<PartitionStats> {
        let total_tokens = match self.persisted_total_tokens {
            Some(total_tokens) => total_tokens,
            None => self.lengths_with_io_stats(io_stats).await?.total_tokens(),
        };
        Ok(PartitionStats {
            num_docs: self.num_docs,
            total_tokens,
        })
    }

    pub(crate) fn cached_stats(&self) -> Option<PartitionStats> {
        self.persisted_total_tokens
            .or_else(|| self.cached_lengths().map(|lengths| lengths.total_tokens()))
            .map(|total_tokens| PartitionStats {
                num_docs: self.num_docs,
                total_tokens,
            })
    }

    #[cfg(test)]
    pub(crate) async fn lengths(&self) -> Result<Arc<DocLengths>> {
        self.lengths_with_io_stats(None).await
    }

    pub(crate) async fn lengths_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<DocLengths>> {
        self.lengths_with_cache(&self.index_cache, io_stats).await
    }

    async fn lengths_with_cache(
        &self,
        index_cache: &WeakLanceCache,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<DocLengths>> {
        if self.use_physical_cache && index_cache.is_enabled() {
            if let Some(lengths) = self.shared_lengths.load().upgrade() {
                return Ok(lengths);
            }
            let key = DocLengthsKey {
                partition_id: self.partition_id,
            };
            if let Some(local_lengths) = self.lengths.get() {
                // Promote a local OnceCell loaded while cache capacity was 0
                // into the now-enabled cache with zero duplicate I/O.
                let cached = match index_cache.get_resident_with_key(&key).await {
                    Some(existing) => existing,
                    None => {
                        index_cache
                            .insert_with_key(&key, local_lengths.clone())
                            .await;
                        local_lengths.clone()
                    }
                };
                self.shared_lengths.store(Arc::downgrade(&cached));
                return Ok(cached);
            }
            let cached = index_cache
                .get_or_insert_with_key(key, || async {
                    let reader = self.reader_with_io_stats(io_stats).await?;
                    self.read_lengths_from_reader(reader.as_ref()).await
                })
                .await?;
            self.shared_lengths.store(Arc::downgrade(&cached));
            return Ok(cached);
        }
        if let Some(lengths) = self.lengths.get() {
            return Ok(lengths.clone());
        }
        self.lengths
            .get_or_try_init(|| async {
                let reader = self.reader_with_io_stats(io_stats).await?;
                self.read_lengths_from_reader(reader.as_ref())
                    .await
                    .map(Arc::new)
            })
            .await
            .cloned()
    }

    /// Return resident lengths without entering the asynchronous singleflight path.
    pub(crate) fn cached_lengths(&self) -> Option<Arc<DocLengths>> {
        self.lengths
            .get()
            .cloned()
            .or_else(|| self.shared_lengths.load().upgrade())
    }

    pub(super) fn resident_address_projection(&self) -> Option<ResidentAddressProjection> {
        let projection = self.current_projection()?;
        let (shared_addresses, shared_reservation) = match &projection.addresses {
            AddressValues::Shared { .. } => {
                let values = self.shared_addresses.load().upgrade()?;
                let reservation = self.shared_address_reservations.any_live(&values);
                (Some(values), reservation)
            }
            AddressValues::Owned(_) => (None, None),
        };
        projection.resident_with_reservation(
            shared_addresses,
            shared_reservation,
            self.reverse_lookup_cache_binding(),
        )
    }

    /// Return whether this partition has an already-resident, unremapped, dense
    /// row-address projection whose cached validation proved strictly ascending
    /// addresses in local DocId order.
    ///
    /// This check is read-only and non-triggering: it never reads `docs.lance`,
    /// starts validation, or traverses documents, and it rejects any remapper,
    /// owned/remapped projection, deleted-slot bitmap (`live_docs`), evicted
    /// shared buffer, or non-`Ordered` validation state.
    pub(crate) fn has_resident_ordered_unremapped_addresses(&self) -> bool {
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            return false;
        }
        let Some(projection) = self.current_projection() else {
            return false;
        };
        matches!(projection.addresses, AddressValues::Shared { .. })
            && projection.live_docs.is_none()
            && self.shared_addresses.load().strong_count() > 0
            && CachedRowAddressOrder::from_raw(
                self.ordered_validation.load(AtomicOrdering::Acquire),
            ) == CachedRowAddressOrder::Ordered
    }

    /// Return the inclusive `(min_row_addr, max_row_addr)` hull of live
    /// documents if the address projection is already resident in memory and
    /// its cached validation is `Ordered` (or its `live_address_hull` cell is
    /// already populated). Never performs I/O, never starts validation, never
    /// traverses all documents, and never acquires a pool reservation.
    pub(super) fn peek_cached_live_address_hull(&self) -> Option<(u64, u64)> {
        let projection = self.current_projection()?;
        if let Some(cached) = projection.live_address_hull.get() {
            return *cached;
        }
        if CachedRowAddressOrder::from_raw(self.ordered_validation.load(AtomicOrdering::Acquire))
            != CachedRowAddressOrder::Ordered
        {
            return None;
        }
        let resident = match &projection.addresses {
            AddressValues::Owned(_) => projection.resident_with_reservation(None, None, None)?,
            AddressValues::Shared { .. } => {
                let values = self.shared_addresses.load().upgrade()?;
                projection.resident_with_reservation(Some(values), None, None)?
            }
        };
        let ordered = resident.try_ordered_row_addresses().ok()?;
        ordered.live_address_hull()
    }

    /// Atomically pin a resident address projection and acquire (or reuse) a
    /// pool-scoped `8N` reservation for evictable `Shared` buffers.
    ///
    /// Concurrent readers sharing the same `(UInt64Array, MemoryPool)` reuse
    /// one reservation without double-charging; readers on different pools
    /// validate and charge their own pool independently.
    pub(super) fn acquire_resident_address_projection(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
    ) -> Result<
        Option<(
            ResidentAddressProjection,
            Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        )>,
    > {
        let Some(projection) = self.current_projection() else {
            return Ok(None);
        };
        match &projection.addresses {
            AddressValues::Owned(_) => Ok(projection
                .resident_with_reservation(None, None, self.reverse_lookup_cache_binding())
                .map(|proj| (proj, None))),
            AddressValues::Shared { .. } => {
                let Some(values) = self.shared_addresses.load().upgrade() else {
                    return Ok(None);
                };
                let reservation = match memory_pool {
                    Some(pool) => Some(self.shared_address_reservations.get_or_reserve(
                        &values,
                        pool,
                        values.backing_bytes(),
                    )?),
                    None => self.shared_address_reservations.any_live(&values),
                };
                Ok(projection
                    .resident_with_reservation(
                        Some(values),
                        reservation.clone(),
                        self.reverse_lookup_cache_binding(),
                    )
                    .map(|proj| (proj, reservation)))
            }
        }
    }

    pub(crate) async fn address_projection(&self) -> Result<ResidentAddressProjection> {
        self.address_projection_with_io_stats(None).await
    }

    pub(crate) async fn address_projection_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<ResidentAddressProjection> {
        self.address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await
            .map(|(proj, _)| proj)
    }

    /// Pin the existing projection, charging its shared buffer to the query
    /// pool, or reserve the cold decode before acquiring it.
    pub(super) async fn address_projection_for_search(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(ResidentAddressProjection, Option<Arc<MemoryReservation>>)> {
        if let Some(resident) = self.acquire_resident_address_projection(memory_pool)? {
            return Ok(resident);
        }
        let bytes = self.address_projection_decode_bytes();
        let reservation = if bytes > 0
            && let Some(pool) = memory_pool
        {
            let reservation = datafusion_execution::memory_pool::MemoryConsumer::new(
                "FtsSearchAfterAddressProjection",
            )
            .register(pool);
            reserve_bytes(Some(&reservation), bytes)?;
            Some(Arc::new(reservation))
        } else {
            None
        };
        self.address_projection_with_pool_reservation(memory_pool.zip(reservation), io_stats)
            .await
    }

    pub(super) async fn address_projection_with_pool_reservation(
        &self,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        ResidentAddressProjection,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        self.address_projection_with_cache_and_reservation(
            &self.index_cache,
            pool_reservation,
            io_stats,
        )
        .await
    }

    async fn address_projection_with_cache(
        &self,
        index_cache: &WeakLanceCache,
    ) -> Result<ResidentAddressProjection> {
        self.address_projection_with_cache_and_reservation(index_cache, None, None)
            .await
            .map(|(proj, _)| proj)
    }

    /// Build a remapped [`VersionAddressProjection`] directly without inserting
    /// `DocRowIdsKey` into `index_cache` or storing `self.shared_addresses`.
    ///
    /// Passively probes `DocRowIdsKey` first so an already-resident raw column
    /// belonging to an unremapped mapping is reused with 0 I/O and preserved.
    async fn build_remapped_projection(
        &self,
        index_cache: &WeakLanceCache,
        has_pool_reservation: bool,
        remap_guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<VersionAddressProjection> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        let compact = self.should_compact(has_pool_reservation);
        let windowed = self.should_window_read(has_pool_reservation);
        let ordered_validation = Arc::clone(&self.ordered_validation);

        let existing_raw = if index_cache.is_enabled() {
            index_cache
                .get_resident_with_key(&DocRowIdsKey {
                    partition_id: self.partition_id,
                })
                .await
                .filter(|cached| cached.row_ids.len() == self.num_docs)
                .map(|cached| cached.row_ids.clone())
        } else {
            None
        };

        if let Some(existing_raw) = existing_raw {
            if let Some(remapping) = &self.batch_remapper {
                let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
                builder
                    .push_batch_compact(existing_raw.as_ref(), remapping.as_ref())
                    .await?;
                return Ok(builder.finish(ordered_validation));
            }
            if let Some(remapper) = self.remapper.clone() {
                if existing_raw.len() >= CPU_OFFLOAD_MIN_DOCS {
                    let num_docs = self.num_docs;
                    let (projection, _guard) = spawn_cpu(move || {
                        let mut builder = RemappedProjectionBuilder::new(num_docs, compact);
                        builder.push_sync_compact(existing_raw.as_ref(), remapper.as_ref());
                        drop(existing_raw);
                        Result::Ok((builder.finish(ordered_validation), remap_guard))
                    })
                    .await?;
                    return Ok(projection);
                }
                let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
                builder.push_sync_compact(existing_raw.as_ref(), remapper.as_ref());
                return Ok(builder.finish(ordered_validation));
            }
        }

        let reader = self.reader_with_io_stats(io_stats).await?;
        let identity = self.identity_column;
        if windowed {
            let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
            for start in (0..self.num_docs).step_by(DOC_READ_WINDOW_ROWS) {
                let end = (start + DOC_READ_WINDOW_ROWS).min(self.num_docs);
                let batch = reader.read_range(start..end, Some(&[identity])).await?;
                let row_ids = required_u64_column(&batch, identity, &self.path)?;
                validate_document_identities(row_ids, end - start, &self.path)?;
                if let Some(remapping) = &self.batch_remapper {
                    builder
                        .push_batch_slice(row_ids.values(), remapping.as_ref())
                        .await?;
                } else if let Some(remapper) = self.remapper.clone() {
                    let raw_window = Arc::new(row_ids.clone());
                    let guard = remap_guard.clone();
                    builder = spawn_cpu(move || {
                        let _guard = guard;
                        builder.push_sync_slice(raw_window.values(), remapper.as_ref());
                        drop(raw_window);
                        Result::Ok(builder)
                    })
                    .await?;
                }
            }
            return Ok(builder.finish(ordered_validation));
        }

        let batch = reader
            .read_range(0..self.num_docs, Some(&[identity]))
            .await?;
        let row_ids = required_u64_column(&batch, identity, &self.path)?;
        validate_document_identities(row_ids, self.num_docs, &self.path)?;
        if let Some(remapping) = &self.batch_remapper {
            VersionAddressProjection::try_new_with_remapping(
                row_ids,
                self.num_docs,
                remapping.as_ref(),
                compact,
                &self.path,
                ordered_validation,
            )
            .await
        } else {
            VersionAddressProjection::try_new_async(
                Arc::new(row_ids.clone()),
                self.num_docs,
                self.remapper.clone(),
                compact,
                self.path.clone(),
                ordered_validation,
                remap_guard,
            )
            .await
        }
    }

    async fn address_projection_with_cache_and_reservation(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        ResidentAddressProjection,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let cache_backed = self.use_physical_cache && index_cache.is_enabled();
        // Re-check residency using the ALREADY-ACQUIRED `pool_reservation` so a
        // cold-to-warm race never calls `try_grow` a second time on the same pool:
        // if another pool warmed the array, bind our existing reservation; if the
        // same pool warmed it, reuse its live reservation and drop our redundant one.
        // When `cache_backed` is true, require `shared_projection` so a local
        // `OnceCell` loaded while capacity was 0 is promoted into `index_cache`.
        let fast_projection = if cache_backed {
            self.shared_projection.load().upgrade()
        } else {
            self.current_projection()
        };
        if let Some(projection) = fast_projection {
            match &projection.addresses {
                AddressValues::Owned(_) => {
                    if let Some(proj) = projection.resident_with_reservation(
                        None,
                        None,
                        self.reverse_lookup_cache_binding(),
                    ) {
                        return Ok((proj, None));
                    }
                }
                AddressValues::Shared { .. } => {
                    if let Some(values) = self.shared_addresses.load().upgrade() {
                        let chosen = match pool_reservation {
                            Some((pool, res)) => Some(
                                self.shared_address_reservations
                                    .reuse_or_register(&values, pool, res),
                            ),
                            None => self.shared_address_reservations.any_live(&values),
                        };
                        if let Some(proj) = projection.resident_with_reservation(
                            Some(values),
                            chosen.clone(),
                            self.reverse_lookup_cache_binding(),
                        ) {
                            return Ok((proj, chosen));
                        }
                        return Err(Error::internal(format!(
                            "address projection for {} could not bind its resident ROW_ID column",
                            self.path
                        )));
                    }
                }
            }
        }

        if self.is_remapped() {
            let has_pool_reservation = pool_reservation.is_some();
            let remap_guard = pool_reservation.map(|(_, res)| res);
            let projection = if cache_backed {
                if let Some(existing) = self.shared_projection.load().upgrade() {
                    existing
                } else {
                    let key = PartitionAddressProjectionKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    };
                    if let Some(local_proj) = self.projection.get() {
                        let cached = match index_cache.get_resident_with_key(&key).await {
                            Some(existing) => existing,
                            None => {
                                index_cache.insert_with_key(&key, local_proj.clone()).await;
                                local_proj.clone()
                            }
                        };
                        self.shared_projection.store(Arc::downgrade(&cached));
                        cached
                    } else {
                        let cached = index_cache
                            .get_or_insert_with_key(key, || {
                                self.build_remapped_projection(
                                    index_cache,
                                    has_pool_reservation,
                                    remap_guard.clone(),
                                    io_stats,
                                )
                            })
                            .await?;
                        self.shared_projection.store(Arc::downgrade(&cached));
                        cached
                    }
                }
            } else if let Some(existing) = self.projection.get() {
                existing.clone()
            } else {
                self.projection
                    .get_or_try_init(|| async {
                        self.build_remapped_projection(
                            index_cache,
                            has_pool_reservation,
                            remap_guard.clone(),
                            io_stats,
                        )
                        .await
                        .map(Arc::new)
                    })
                    .await
                    .cloned()?
            };
            let resident = projection
                .resident_with_reservation(None, None, self.reverse_lookup_cache_binding())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "remapped address projection for {} could not bind its owned column",
                        self.path
                    ))
                })?;
            return Ok((resident, None));
        }

        let (row_ids, chosen_reservation) = self
            .row_ids_column_with_cache_and_reservation(index_cache, pool_reservation, io_stats)
            .await?;
        let projection = if cache_backed {
            if let Some(existing) = self.shared_projection.load().upgrade() {
                existing
            } else {
                let key = PartitionAddressProjectionKey {
                    mapping_id: self.mapping_id,
                    partition_id: self.partition_id,
                };
                if let Some(local_proj) = self.projection.get() {
                    // Promote a local OnceCell loaded while cache capacity was 0
                    // into the now-enabled cache with zero duplicate work.
                    let cached = match index_cache.get_resident_with_key(&key).await {
                        Some(existing) => existing,
                        None => {
                            index_cache.insert_with_key(&key, local_proj.clone()).await;
                            local_proj.clone()
                        }
                    };
                    self.shared_projection.store(Arc::downgrade(&cached));
                    cached
                } else {
                    let ordered_validation = Arc::clone(&self.ordered_validation);
                    let num_docs = self.num_docs;
                    let cached = index_cache
                        .get_or_insert_with_key(key, || async move {
                            Ok(VersionAddressProjection::new_shared(
                                num_docs,
                                ordered_validation,
                            ))
                        })
                        .await?;
                    self.shared_projection.store(Arc::downgrade(&cached));
                    cached
                }
            }
        } else if let Some(existing) = self.projection.get() {
            existing.clone()
        } else {
            let ordered_validation = Arc::clone(&self.ordered_validation);
            let num_docs = self.num_docs;
            self.projection
                .get_or_try_init(|| async move {
                    Ok::<_, Error>(Arc::new(VersionAddressProjection::new_shared(
                        num_docs,
                        ordered_validation,
                    )))
                })
                .await
                .cloned()?
        };
        // A shared raw/compact column stays pinned by readers.
        let shared_reservation = match &projection.addresses {
            AddressValues::Shared { .. } => chosen_reservation,
            AddressValues::Owned(_) => None,
        };
        let resident = projection
            .resident_with_reservation(
                Some(row_ids),
                shared_reservation.clone(),
                self.reverse_lookup_cache_binding(),
            )
            .ok_or_else(|| {
                Error::internal(format!(
                    "address projection for {} could not bind its cache-managed ROW_ID column",
                    self.path
                ))
            })?;
        Ok((resident, shared_reservation))
    }

    #[cfg(test)]
    pub(crate) async fn visibility(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
    ) -> Result<DocVisibility> {
        self.visibility_with_io_stats(mask, materialize_selected, None)
            .await
    }

    pub(crate) async fn visibility_with_io_stats(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<DocVisibility> {
        if let Some(visibility) = self.immediate_visibility(mask.clone(), materialize_selected) {
            return Ok(visibility);
        }

        let (projection, _) = self
            .address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await?;
        if mask.is_select_all() {
            return Ok(DocVisibility::Selected(projection.live_doc_ids()));
        }
        if materialize_selected {
            projection.materialize_visibility(mask).await
        } else {
            Ok(DocVisibility::Filtered { projection, mask })
        }
    }

    /// Resolve visibility using an already-pinned [`ResidentAddressProjection`]
    /// so cache eviction cannot trigger a second unreserved decode between
    /// admission check and scoring. Shares `reservation` with any spawned
    /// blocking worker so cancelling the query cannot release memory while
    /// `AddressDocIdLookup::build` still holds its buffers.
    pub(super) async fn visibility_with_projection(
        &self,
        projection: ResidentAddressProjection,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        pinned_lookup: Option<Arc<AddressDocIdLookup>>,
    ) -> Result<DocVisibility> {
        if mask.max_len() == Some(0) {
            return Ok(DocVisibility::Selected(Arc::new(RoaringBitmap::new())));
        }
        if mask.is_select_all() {
            return if self.remapper.is_none() && self.batch_remapper.is_none() {
                Ok(DocVisibility::All)
            } else {
                Ok(DocVisibility::Selected(projection.live_doc_ids()))
            };
        }
        if materialize_selected {
            #[cfg(test)]
            let pause_hook = self.reverse_lookup_pause_hook.0.lock().unwrap().clone();
            projection
                .materialize_visibility_with_guard(
                    mask,
                    reservation,
                    pinned_lookup,
                    #[cfg(test)]
                    pause_hook,
                )
                .await
        } else {
            Ok(DocVisibility::Filtered { projection, mask })
        }
    }

    /// Resolve visibility without I/O or CPU-pool work when all required state is resident.
    pub(crate) fn immediate_visibility(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
    ) -> Option<DocVisibility> {
        if mask.max_len() == Some(0) {
            return Some(DocVisibility::Selected(Arc::new(RoaringBitmap::new())));
        }
        if mask.is_select_all() && self.remapper.is_none() && self.batch_remapper.is_none() {
            return Some(DocVisibility::All);
        }

        if !mask.is_select_all() && materialize_selected {
            return None;
        }
        let projection = self.resident_address_projection()?;
        if mask.is_select_all() {
            Some(DocVisibility::Selected(projection.live_doc_ids()))
        } else {
            Some(DocVisibility::Filtered { projection, mask })
        }
    }

    /// Resolve final global top-k DocIds to current row addresses.
    #[cfg(test)]
    pub(crate) async fn resolve_addresses(&self, doc_ids: &[DocId]) -> Result<Vec<u64>> {
        self.resolve_addresses_with_io_stats(doc_ids, None).await
    }

    /// Resolve final global top-k DocIds to current row addresses, attributing
    /// any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_addresses_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u64>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;
        if let Some(projection) = self.resident_address_projection() {
            return self.resolve_projected_addresses(&projection, doc_ids);
        }
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            let (projection, _) = self
                .address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
                .await?;
            return self.resolve_projected_addresses(&projection, doc_ids);
        }
        // Only use sparse uncached `read_ranges` for genuinely large cold
        // partitions (>2 MiB `_rowaddr` column) that are not already in cache.
        // Smaller partitions load in a single read and populate `DocRowIdsKey`
        // so subsequent warm queries resolve addresses in O(1) memory with 0 I/O.
        const SPARSE_ADDRESS_MIN_PARTITION_DOCS: usize = 262_144;
        if self.len() > SPARSE_ADDRESS_MIN_PARTITION_DOCS
            && self.shared_addresses.load().strong_count() == 0
            && self.prefer_sparse_document_read(doc_ids.len())
            && self
                .index_cache
                .get_with_key(&DocRowIdsKey {
                    partition_id: self.partition_id,
                })
                .await
                .is_none()
        {
            let ranges = doc_ids
                .iter()
                .map(|doc_id| {
                    let index = doc_id.as_usize();
                    index..index + 1
                })
                .collect::<Vec<_>>();
            let identity = self.identity_column;
            let batch = self
                .reader_with_io_stats(io_stats)
                .await?
                .read_ranges(&ranges, Some(&[identity]))
                .await?;
            let row_ids = required_u64_column(&batch, identity, &self.path)?;
            if row_ids.null_count() != 0 || row_ids.len() != doc_ids.len() {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "sparse {identity} projection returned {} rows with {} nulls for {} candidates",
                        row_ids.len(),
                        row_ids.null_count(),
                        doc_ids.len()
                    ),
                ));
            }
            return Ok(row_ids.values().to_vec());
        }

        let row_ids = self.row_ids_column_with_io_stats(io_stats).await?;
        Ok(doc_ids
            .iter()
            .map(|doc_id| row_ids.value(doc_id.as_usize()))
            .collect())
    }

    /// Load scoring document lengths for a bounded candidate set.
    ///
    /// The current format stores lengths in an independent dense column. Cold
    /// selective staged queries read only candidate rows; resident or dense
    /// queries reuse/populate the normal full-column cache. Returned values
    /// exactly match [`DocLengths::scoring`], including the quantized V3 path.
    #[cfg(test)]
    pub(crate) async fn resolve_scoring_lengths(&self, doc_ids: &[DocId]) -> Result<Vec<u32>> {
        self.resolve_scoring_lengths_with_io_stats(doc_ids, None)
            .await
    }

    pub(crate) async fn resolve_scoring_lengths_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u32>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;
        if let Some(lengths) = self.cached_lengths() {
            return Ok(doc_ids
                .iter()
                .map(|&doc_id| lengths.scoring(doc_id))
                .collect());
        }
        if !self.prefer_sparse_document_read(doc_ids.len()) {
            let lengths = self.lengths_with_io_stats(io_stats).await?;
            return Ok(doc_ids
                .iter()
                .map(|&doc_id| lengths.scoring(doc_id))
                .collect());
        }

        let ranges = doc_ids
            .iter()
            .map(|doc_id| {
                let index = doc_id.as_usize();
                index..index + 1
            })
            .collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&ranges, Some(&[NUM_TOKEN_COL]))
            .await?;
        let lengths = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
        if lengths.null_count() != 0 || lengths.len() != doc_ids.len() {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "sparse {NUM_TOKEN_COL} projection returned {} rows with {} nulls for {} candidates",
                    lengths.len(),
                    lengths.null_count(),
                    doc_ids.len()
                ),
            ));
        }
        Ok(lengths
            .values()
            .iter()
            .map(|&length| {
                if self.quantized_scoring {
                    dequantize_doc_length(quantize_doc_length(length))
                } else {
                    length
                }
            })
            .collect())
    }

    /// Resolve the row address and scoring length for a bounded candidate set.
    ///
    /// When neither document column is resident and the selection is sparse,
    /// both columns are projected by one `read_ranges` call. This avoids
    /// opening and scheduling the same document file twice during staged
    /// cross-column execution. Asymmetric cache states continue to reuse the
    /// resident side through the existing typed resolvers.
    #[cfg(test)]
    pub(crate) async fn resolve_scoring_documents(
        &self,
        doc_ids: &[DocId],
    ) -> Result<Vec<(u32, u64, u32)>> {
        self.resolve_scoring_documents_with_io_stats(doc_ids, None)
            .await
    }

    pub(crate) async fn resolve_scoring_documents_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<(u32, u64, u32)>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;

        let addresses_need_sparse_read = !self.projection_resident()
            && self.remapper.is_none()
            && self.batch_remapper.is_none()
            && self.shared_addresses.load().strong_count() == 0
            && self.prefer_sparse_document_read(doc_ids.len());
        let lengths_need_sparse_read =
            !self.has_cached_lengths() && self.prefer_sparse_document_read(doc_ids.len());
        if addresses_need_sparse_read && lengths_need_sparse_read {
            let ranges = doc_ids
                .iter()
                .map(|doc_id| {
                    let index = doc_id.as_usize();
                    index..index + 1
                })
                .collect::<Vec<_>>();
            let reader = self.reader_with_io_stats(io_stats).await?;
            let identity = self.identity_column;
            let batch = reader
                .read_ranges(&ranges, Some(&[identity, NUM_TOKEN_COL]))
                .await?;
            let row_ids = required_u64_column(&batch, identity, &self.path)?;
            let lengths = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
            if row_ids.null_count() != 0
                || lengths.null_count() != 0
                || row_ids.len() != doc_ids.len()
                || lengths.len() != doc_ids.len()
            {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "sparse document projection returned {} row addresses ({} nulls) and {} lengths ({} nulls) for {} candidates",
                        row_ids.len(),
                        row_ids.null_count(),
                        lengths.len(),
                        lengths.null_count(),
                        doc_ids.len()
                    ),
                ));
            }
            return Ok(doc_ids
                .iter()
                .zip(row_ids.values())
                .zip(lengths.values())
                .map(|((&doc_id, &row_address), &length)| {
                    let scoring_length = if self.quantized_scoring {
                        dequantize_doc_length(quantize_doc_length(length))
                    } else {
                        length
                    };
                    (doc_id.get(), row_address, scoring_length)
                })
                .collect());
        }

        let (row_addresses, scoring_lengths) = futures::try_join!(
            self.resolve_addresses_with_io_stats(doc_ids, io_stats.clone()),
            self.resolve_scoring_lengths_with_io_stats(doc_ids, io_stats)
        )?;
        if row_addresses.len() != doc_ids.len() || scoring_lengths.len() != doc_ids.len() {
            return Err(Error::internal(format!(
                "resolved {} row addresses and {} lengths for {} FTS candidates",
                row_addresses.len(),
                scoring_lengths.len(),
                doc_ids.len()
            )));
        }
        Ok(doc_ids
            .iter()
            .zip(row_addresses)
            .zip(scoring_lengths)
            .map(|((&doc_id, row_address), scoring_length)| {
                (doc_id.get(), row_address, scoring_length)
            })
            .collect())
    }

    pub(crate) fn prefer_sparse_document_read(&self, selected: usize) -> bool {
        (selected as u128).saturating_mul(100)
            <= (SPARSE_DOCUMENT_READ_PERCENT as u128).saturating_mul(self.num_docs as u128)
    }

    /// Load the coordinate key for a partition that ranks list elements during scoring.
    pub(super) async fn tiebreak_coordinates(
        &self,
        memory: Option<&FtsSearchMemory>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(Vec<UInt32Array>, Option<MemoryReservation>)> {
        if self.coordinate_rank == 0 {
            return Ok((Vec::new(), None));
        }
        let reservation = memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            reservation.as_ref(),
            self.num_docs
                .saturating_mul(self.coordinate_rank)
                .saturating_mul(size_of::<u32>()),
        )?;
        let names = (0..self.coordinate_rank)
            .map(doc_index_storage_column)
            .collect::<Vec<_>>();
        let projection = names.iter().map(String::as_str).collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&[0..self.num_docs], Some(&projection))
            .await?;
        if batch.num_rows() != self.num_docs {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "expected {} FTS coordinates, found {}",
                    self.num_docs,
                    batch.num_rows()
                ),
            ));
        }
        let coordinates = names
            .iter()
            .map(|name| {
                let values = required_u32_column(&batch, name, &self.path)?;
                if values.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("document coordinate column {name} contains null values"),
                    ));
                }
                Ok(values.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((coordinates, reservation))
    }

    /// Resolve final global top-k DocIds to their logical FTS document keys,
    /// attributing any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_document_keys(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<(u64, Vec<u32>)>> {
        let row_ids = self
            .resolve_addresses_with_io_stats(doc_ids, io_stats.clone())
            .await?;
        if self.coordinate_rank == 0 {
            return Ok(row_ids
                .into_iter()
                .map(|row_id| (row_id, Vec::new()))
                .collect());
        }

        let ranges = doc_ids
            .iter()
            .map(|doc_id| {
                let index = doc_id.as_usize();
                index..index + 1
            })
            .collect::<Vec<_>>();
        let coordinate_names = (0..self.coordinate_rank)
            .map(doc_index_storage_column)
            .collect::<Vec<_>>();
        let projection = coordinate_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&ranges, Some(&projection))
            .await?;
        if batch.num_rows() != row_ids.len() {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "document coordinate projection returned {} rows for {} candidates",
                    batch.num_rows(),
                    row_ids.len()
                ),
            ));
        }
        let coordinate_columns = coordinate_names
            .iter()
            .map(|name| {
                let column = required_u32_column(&batch, name, &self.path)?;
                if column.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("document coordinate column {name} contains null values"),
                    ));
                }
                Ok(column)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(row_ids
            .into_iter()
            .enumerate()
            .map(|(index, row_id)| {
                (
                    row_id,
                    coordinate_columns
                        .iter()
                        .map(|column| column.value(index))
                        .collect(),
                )
            })
            .collect())
    }

    fn validate_doc_ids(&self, doc_ids: &[DocId]) -> Result<()> {
        for doc_id in doc_ids {
            if doc_id.as_usize() >= self.num_docs {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "candidate DocId {} is outside [0, {})",
                        doc_id.get(),
                        self.num_docs
                    ),
                ));
            }
        }
        Ok(())
    }

    fn resolve_projected_addresses(
        &self,
        projection: &ResidentAddressProjection,
        doc_ids: &[DocId],
    ) -> Result<Vec<u64>> {
        doc_ids
            .iter()
            .map(|&doc_id| {
                projection.address(doc_id).ok_or_else(|| {
                    corrupt_docs(
                        &self.path,
                        format!("candidate DocId {} is not live", doc_id.get()),
                    )
                })
            })
            .collect()
    }

    /// Resolve addresses synchronously when the cache-managed projection buffer
    /// is resident. The returned `None` asks the caller to use the async reload path.
    pub(crate) fn cached_row_addresses(&self, doc_ids: &[DocId]) -> Result<Option<Vec<u64>>> {
        self.validate_doc_ids(doc_ids)?;
        let Some(projection) = self.resident_address_projection() else {
            return Ok(None);
        };
        self.resolve_projected_addresses(&projection, doc_ids)
            .map(Some)
    }

    /// Estimated Arrow payload retained while loading this partition's cached
    /// row-address column.
    /// The estimate is used to cap cross-partition read concurrency; a single
    /// oversized partition is still allowed to make progress.
    pub(crate) fn estimated_address_read_bytes(&self, doc_ids: &[DocId]) -> usize {
        if doc_ids.is_empty() || self.projection_resident() {
            return 0;
        }
        self.num_docs.saturating_mul(std::mem::size_of::<u64>())
    }

    /// This partition's documents keyed by row address; see
    /// [`AddressKeyedDocuments`].
    ///
    /// Every part is a per-partition cache, so a warm partition answers with
    /// four `Arc` clones and no IO, CPU-pool work or per-query allocation. A cold
    /// partition reads the two columns concurrently, since it needs both whatever
    /// the outcome.
    #[cfg(test)]
    pub(crate) async fn address_keyed(&self) -> Result<AddressKeyedDocuments> {
        self.address_keyed_with_io_stats(None).await
    }

    pub(crate) async fn address_keyed_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<AddressKeyedDocuments> {
        let (lengths, projection) = futures::try_join!(
            self.lengths_with_io_stats(io_stats.clone()),
            self.address_projection_with_io_stats(io_stats)
        )?;
        let doc_ids_by_address = projection.doc_ids_by_address().await?;
        let strictly_ascending = self.strictly_ascending_addresses(&projection).await?;
        Ok(AddressKeyedDocuments(AddressKeyedSource::Modern {
            projection,
            doc_ids_by_address,
            lengths,
            strictly_ascending,
        }))
    }

    /// Answer to [`ResidentAddressProjection::dense_and_strictly_ascending`],
    /// memoized by the projection's own ordering cache. The validation scan is
    /// O(num_docs), so it belongs to prewarmed partition state.
    async fn strictly_ascending_addresses(
        &self,
        projection: &ResidentAddressProjection,
    ) -> Result<bool> {
        if projection.cached_row_address_order() != CachedRowAddressOrder::Unknown {
            return Ok(projection.dense_and_strictly_ascending());
        }
        let projection = projection.clone();
        spawn_cpu(move || Result::Ok(projection.dense_and_strictly_ascending())).await
    }

    /// Materialize the build-side table for rewrite/update operations.
    pub(crate) async fn load_build_docset(&self) -> Result<DocSet> {
        if let Some(remapping) = &self.batch_remapper {
            // Tagged asynchronous path.
            DocSet::load_with_remapping(self.reader().await?, false, Some(remapping.clone())).await
        } else {
            // Legacy synchronous remapping path.
            DocSet::load(self.reader().await?, false, self.remapper.clone()).await
        }
    }

    /// Stream `docs.lance` in bounded 65,536-row chunks without building `inv`,
    /// then apply any active FRI remapping in place with tombstoning.
    pub(crate) async fn load_build_docset_for_filter(&self) -> Result<DocSet> {
        let mut docs = DocSet::load_for_remap(self.reader().await?).await?;
        if let Some(remapping) = &self.batch_remapper {
            docs.remap_row_ids_batch_in_place_tombstoning(remapping.as_ref())
                .await?;
        } else if let Some(remapper) = &self.remapper {
            docs.remap_row_ids_in_place_tombstoning(remapper.as_ref());
        }
        Ok(docs)
    }

    pub(crate) async fn prewarm(&self) -> Result<()> {
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let cache_backed = self.use_physical_cache && warm_cache.is_enabled();
        let lengths_key = DocLengthsKey {
            partition_id: self.partition_id,
        };
        let row_ids_key = DocRowIdsKey {
            partition_id: self.partition_id,
        };
        let proj_key = PartitionAddressProjectionKey {
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
        };
        let reverse_key = PartitionReverseLookupKey {
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
        };

        self.prewarm_complete
            .get_or_try_init(|| async {
                let mut need_combined_read =
                    !self.has_cached_lengths() && self.current_projection().is_none();
                // Keep any pre-existing resident `DocRowIdsKey` pinned across the
                // single-column lengths load so direct-loader (`use_physical_cache=false`)
                // and physical-cache FRI prewarms reuse resident addresses with 0 I/O.
                let mut _pinned_existing_row_ids = None;
                if need_combined_read && warm_cache.is_enabled() {
                    // In physically-prefixed caches (`cache_backed`), probe all
                    // document cache keys. In unprefixed direct-loader caches
                    // (`use_physical_cache=false`, as in `InvertedIndex::load`),
                    // only remapped FRI prewarm probes resident `DocRowIdsKey`
                    // (matching `num_docs`) so distinct unremapped files sharing
                    // an unprefixed test cache do not collide on `partition_id`.
                    if (cache_backed || self.is_remapped())
                        && let Some(row_ids) =
                            fetch_active_warm_ram_entry(&warm_cache, &row_ids_key)
                                .await
                                .filter(|cached| cached.row_ids.len() == self.num_docs)
                    {
                        if !self.is_remapped() {
                            self.shared_addresses
                                .store(Arc::downgrade(&row_ids.row_ids));
                        }
                        _pinned_existing_row_ids = Some(row_ids);
                        need_combined_read = false;
                    }
                    if cache_backed {
                        if let Some(lengths) =
                            fetch_active_warm_ram_entry(&warm_cache, &lengths_key).await
                        {
                            self.shared_lengths.store(Arc::downgrade(&lengths));
                            need_combined_read = false;
                        }
                        if self.is_remapped()
                            && let Some(existing_proj) =
                                fetch_active_warm_ram_entry(&warm_cache, &proj_key).await
                        {
                            self.shared_projection.store(Arc::downgrade(&existing_proj));
                            need_combined_read = false;
                        }
                    }
                }
                if need_combined_read {
                    let reader = self.reader().await?;
                    let identity = self.identity_column;
                    let compact = self.should_compact(false);
                    let windowed = self.should_window_read(false);
                    let (lengths, row_ids_opt, projection) = if windowed {
                        let mut lengths_builder =
                            DocLengthsBuilder::new(self.num_docs, self.quantized_scoring);
                        if self.is_remapped() {
                            let mut remap_builder =
                                RemappedProjectionBuilder::new(self.num_docs, compact);
                            for start in (0..self.num_docs).step_by(DOC_READ_WINDOW_ROWS) {
                                let end = (start + DOC_READ_WINDOW_ROWS).min(self.num_docs);
                                let batch = reader
                                    .read_range(start..end, Some(&[identity, NUM_TOKEN_COL]))
                                    .await?;
                                let len_col =
                                    required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                                if len_col.null_count() != 0 {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("{NUM_TOKEN_COL} contains null values"),
                                    ));
                                }
                                if len_col.len() != end - start {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!(
                                            "{NUM_TOKEN_COL} returned {} rows for range {start}..{end}",
                                            len_col.len()
                                        ),
                                    ));
                                }
                                let raw = required_u64_column(&batch, identity, &self.path)?;
                                validate_document_identities(raw, end - start, &self.path)?;
                                lengths_builder.push_slice(len_col.values(), &self.path)?;
                                if let Some(remapping) = &self.batch_remapper {
                                    remap_builder
                                        .push_batch_slice(raw.values(), remapping.as_ref())
                                        .await?;
                                } else if let Some(remapper) = self.remapper.clone() {
                                    let raw_window = Arc::new(raw.clone());
                                    remap_builder = spawn_cpu(move || {
                                        remap_builder
                                            .push_sync_slice(raw_window.values(), remapper.as_ref());
                                        drop(raw_window);
                                        Result::Ok(remap_builder)
                                    })
                                    .await?;
                                }
                            }
                            let lengths =
                                lengths_builder.finish(self.persisted_total_tokens, &self.path)?;
                            let projection =
                                remap_builder.finish(Arc::clone(&self.ordered_validation));
                            (lengths, None, projection)
                        } else {
                            let mut addr_builder = CompactRowAddressesBuilder::new(self.num_docs);
                            for start in (0..self.num_docs).step_by(DOC_READ_WINDOW_ROWS) {
                                let end = (start + DOC_READ_WINDOW_ROWS).min(self.num_docs);
                                let batch = reader
                                    .read_range(start..end, Some(&[identity, NUM_TOKEN_COL]))
                                    .await?;
                                let len_col =
                                    required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                                if len_col.null_count() != 0 {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("{NUM_TOKEN_COL} contains null values"),
                                    ));
                                }
                                if len_col.len() != end - start {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!(
                                            "{NUM_TOKEN_COL} returned {} rows for range {start}..{end}",
                                            len_col.len()
                                        ),
                                    ));
                                }
                                let raw = required_u64_column(&batch, identity, &self.path)?;
                                validate_document_identities(raw, end - start, &self.path)?;
                                lengths_builder.push_slice(len_col.values(), &self.path)?;
                                addr_builder.push_slice(raw.values());
                            }
                            let lengths =
                                lengths_builder.finish(self.persisted_total_tokens, &self.path)?;
                            let row_ids = Arc::new(addr_builder.finish());
                            let projection = VersionAddressProjection::new_shared(
                                self.num_docs,
                                Arc::clone(&self.ordered_validation),
                            );
                            (lengths, Some(row_ids), projection)
                        }
                    } else {
                        let batch = reader
                            .read_range(0..self.num_docs, Some(&[identity, NUM_TOKEN_COL]))
                            .await?;
                        let lengths = self.lengths_from_batch(&batch)?;
                        let raw = required_u64_column(&batch, identity, &self.path)?;
                        validate_document_identities(raw, self.num_docs, &self.path)?;
                        if self.is_remapped() {
                            let projection = if let Some(remapping) = &self.batch_remapper {
                                VersionAddressProjection::try_new_with_remapping(
                                    raw,
                                    self.num_docs,
                                    remapping.as_ref(),
                                    compact,
                                    &self.path,
                                    Arc::clone(&self.ordered_validation),
                                )
                                .await?
                            } else {
                                VersionAddressProjection::try_new_async(
                                    Arc::new(raw.clone()),
                                    self.num_docs,
                                    self.remapper.clone(),
                                    compact,
                                    self.path.clone(),
                                    Arc::clone(&self.ordered_validation),
                                    None,
                                )
                                .await?
                            };
                            (lengths, None, projection)
                        } else {
                            let raw_arc = Arc::new(raw.clone());
                            let row_ids_owned = Arc::new(if compact {
                                CompactRowAddresses::from_array_compact(raw_arc)
                            } else {
                                CompactRowAddresses::from_raw_array(raw_arc)
                            });
                            let projection = VersionAddressProjection::new_shared(
                                self.num_docs,
                                Arc::clone(&self.ordered_validation),
                            );
                            (lengths, Some(row_ids_owned), projection)
                        }
                    };

                    if cache_backed {
                        if let Some(row_ids_owned) = row_ids_opt {
                            // In physically-prefixed caches, never replace the array behind
                            // another reader's weak projection when a demand read or another
                            // prewarm won the race.
                            let cached_row_ids = warm_cache
                                .get_or_insert_with_key(row_ids_key.clone(), || async move {
                                    Ok(CachedDocRowIds {
                                        row_ids: row_ids_owned,
                                    })
                                })
                                .await?;
                            self.shared_addresses
                                .store(Arc::downgrade(&cached_row_ids.row_ids));
                        }
                        let cached_lengths = warm_cache
                            .get_or_insert_with_key(
                                lengths_key.clone(),
                                || async move { Ok(lengths) },
                            )
                            .await?;
                        self.shared_lengths.store(Arc::downgrade(&cached_lengths));
                        let cached_proj = warm_cache
                            .get_or_insert_with_key(
                                proj_key.clone(),
                                || async move { Ok(projection) },
                            )
                            .await?;
                        self.shared_projection.store(Arc::downgrade(&cached_proj));
                    } else {
                        if let Some(row_ids) = row_ids_opt {
                            warm_cache
                                .insert_with_key(
                                    &row_ids_key,
                                    Arc::new(CachedDocRowIds {
                                        row_ids: row_ids.clone(),
                                    }),
                                )
                                .await;
                            self.shared_addresses.store(Arc::downgrade(&row_ids));
                        }
                        // A concurrent single-column request may win either OnceCell.
                        // Awaiting the accessors below joins that initialization without
                        // replacing the already-published value.
                        let _ = self.lengths.set(Arc::new(lengths));
                        let _ = self.projection.set(Arc::new(projection));
                    }
                }

                let lengths = self.lengths_with_cache(&warm_cache, None).await?;
                if !lengths.scoring_ready() {
                    spawn_cpu(move || {
                        let _ = lengths.scoring_norms();
                        Result::Ok(())
                    })
                    .await?;
                }
                let projection = self.address_projection_with_cache(&warm_cache).await?;
                projection
                    .doc_ids_by_address_with_cache(
                        Some(&warm_cache),
                        None,
                        #[cfg(test)]
                        None,
                    )
                    .await?;
                self.strictly_ascending_addresses(&projection).await?;
                Result::Ok(())
            })
            .await?;

        // Post-prewarm_complete pin-proof recovery: verify actual RAM entries
        // and re-admit query-pinned Arcs (0 I/O) or reload evicted entries.
        if cache_backed {
            match fetch_active_warm_ram_entry(&warm_cache, &lengths_key).await {
                Some(actual) => {
                    self.shared_lengths.store(Arc::downgrade(&actual));
                    if !actual.scoring_ready() {
                        spawn_cpu(move || {
                            let _ = actual.scoring_norms();
                            Result::Ok(())
                        })
                        .await?;
                    }
                }
                None => {
                    if let Some(pinned) = self
                        .shared_lengths
                        .load()
                        .upgrade()
                        .or_else(|| self.lengths.get().cloned())
                    {
                        if !pinned.scoring_ready() {
                            let to_norm = pinned.clone();
                            spawn_cpu(move || {
                                let _ = to_norm.scoring_norms();
                                Result::Ok(())
                            })
                            .await?;
                        }
                        warm_cache
                            .insert_with_key(&lengths_key, pinned.clone())
                            .await;
                        self.shared_lengths.store(Arc::downgrade(&pinned));
                    } else {
                        let reloaded = self.lengths_with_cache(&warm_cache, None).await?;
                        if !reloaded.scoring_ready() {
                            spawn_cpu(move || {
                                let _ = reloaded.scoring_norms();
                                Result::Ok(())
                            })
                            .await?;
                        }
                    }
                }
            }
        }

        let status = self.prewarm_status_async(false).await;
        if !status.projection_resident {
            if cache_backed
                && let Some(pinned) = self
                    .shared_projection
                    .load()
                    .upgrade()
                    .or_else(|| self.projection.get().cloned())
                && fetch_active_warm_ram_entry(&warm_cache, &proj_key)
                    .await
                    .is_none()
            {
                warm_cache.insert_with_key(&proj_key, pinned.clone()).await;
                self.shared_projection.store(Arc::downgrade(&pinned));
            }
            if !self.is_remapped()
                && warm_cache.is_enabled()
                && let Some(pinned_arr) = self.shared_addresses.load().upgrade()
                && fetch_active_warm_ram_entry(&warm_cache, &row_ids_key)
                    .await
                    .is_none()
            {
                warm_cache
                    .insert_with_key(
                        &row_ids_key,
                        Arc::new(CachedDocRowIds {
                            row_ids: pinned_arr,
                        }),
                    )
                    .await;
            }
            let projection = self.address_projection_with_cache(&warm_cache).await?;
            self.strictly_ascending_addresses(&projection).await?;
        }

        if cache_backed {
            match fetch_active_warm_ram_entry(&warm_cache, &reverse_key).await {
                Some(actual) => {
                    self.shared_reverse_lookup.store(Arc::downgrade(&actual));
                }
                None => {
                    if let Some(pinned) = self.shared_reverse_lookup.load().upgrade() {
                        warm_cache.insert_with_key(&reverse_key, pinned).await;
                    } else {
                        let projection = self.address_projection_with_cache(&warm_cache).await?;
                        projection
                            .doc_ids_by_address_with_cache(
                                Some(&warm_cache),
                                None,
                                #[cfg(test)]
                                None,
                            )
                            .await?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn required_u32_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
    path: &str,
) -> Result<&'a UInt32Array> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| corrupt_docs(path, format!("required column {name} is missing")))?;
    column
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| {
            corrupt_docs(
                path,
                format!(
                    "column {name} has type {}, expected UInt32",
                    column.data_type()
                ),
            )
        })
}

fn required_u64_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
    path: &str,
) -> Result<&'a UInt64Array> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| corrupt_docs(path, format!("required column {name} is missing")))?;
    column
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            corrupt_docs(
                path,
                format!(
                    "column {name} has type {}, expected UInt64",
                    column.data_type()
                ),
            )
        })
}

fn corrupt_docs(path: &str, message: impl Into<String>) -> Error {
    Error::corrupt_file(Path::from(path), message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{ArrayRef, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use lance_core::cache::{LanceCache, QuickCacheBackend};
    use lance_core::utils::tempfile::TempObjDir;
    use lance_derive::async_trait;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;
    use roaring::RoaringTreemap;
    use tokio::sync::Notify;

    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::{IndexFile, IndexWriter};

    use super::*;

    #[derive(Debug, Default)]
    struct DocumentReadCounts {
        open_calls: AtomicUsize,
        range_calls: AtomicUsize,
        ranges_calls: AtomicUsize,
        rows: AtomicUsize,
        length_rows: AtomicUsize,
        address_rows: AtomicUsize,
    }

    impl DocumentReadCounts {
        fn record(&self, rows: usize, projection: Option<&[&str]>) {
            self.rows.fetch_add(rows, Ordering::Relaxed);
            if projection.is_none_or(|columns| columns.contains(&NUM_TOKEN_COL)) {
                self.length_rows.fetch_add(rows, Ordering::Relaxed);
            }
            if projection.is_none_or(|columns| columns.contains(&ROW_ID)) {
                self.address_rows.fetch_add(rows, Ordering::Relaxed);
            }
        }
    }

    const PAUSE_ONCE: usize = 1;
    const FAIL_ONCE: usize = 2;

    #[derive(Debug, Default)]
    struct ReadFault {
        action: AtomicUsize,
        started: Notify,
    }

    impl ReadFault {
        async fn apply(&self) -> Result<()> {
            match self.action.swap(0, Ordering::AcqRel) {
                PAUSE_ONCE => {
                    self.started.notify_one();
                    std::future::pending::<Result<()>>().await
                }
                FAIL_ONCE => Err(Error::io("injected document read failure")),
                _ => Ok(()),
            }
        }
    }

    struct CountingReader {
        inner: Arc<dyn IndexReader>,
        counts: Arc<DocumentReadCounts>,
        fault: Option<Arc<ReadFault>>,
    }

    #[async_trait]
    impl IndexReader for CountingReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
            self.inner.read_global_buffer(index).await
        }

        async fn read_range(
            &self,
            range: Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            self.counts.range_calls.fetch_add(1, Ordering::Relaxed);
            self.counts.record(range.len(), projection);
            if let Some(fault) = &self.fault {
                fault.apply().await?;
            }
            self.inner.read_range(range, projection).await
        }

        async fn read_ranges(
            &self,
            ranges: &[Range<usize>],
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            self.counts.ranges_calls.fetch_add(1, Ordering::Relaxed);
            self.counts
                .record(ranges.iter().map(Range::len).sum(), projection);
            if let Some(fault) = &self.fault {
                fault.apply().await?;
            }
            self.inner.read_ranges(ranges, projection).await
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }

        fn file_size_bytes(&self) -> Option<u64> {
            self.inner.file_size_bytes()
        }
    }

    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<dyn IndexStore>,
        target: String,
        counts: Arc<DocumentReadCounts>,
        fault: Option<Arc<ReadFault>>,
    }

    impl DeepSizeOf for CountingStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for CountingStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            let reader = self.inner.open_index_file(name).await?;
            if name == self.target {
                self.counts.open_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Arc::new(CountingReader {
                    inner: reader,
                    counts: self.counts.clone(),
                    fault: self.fault.clone(),
                }))
            } else {
                Ok(reader)
            }
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(name, new_name, dest_store)
                .await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    fn test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let directory = TempObjDir::default();
        let cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        test_store_with_cache(directory, cache)
    }

    fn eviction_test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let directory = TempObjDir::default();
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(1024 * 1024),
        )));
        test_store_with_cache(directory, cache)
    }

    fn test_store_with_cache(
        directory: TempObjDir,
        cache: Arc<LanceCache>,
    ) -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            directory.clone(),
            cache.clone(),
        ));
        (directory, store, cache)
    }

    async fn write_documents(
        store: &dyn IndexStore,
        path: &str,
        addresses: UInt64Array,
        lengths: UInt32Array,
        total_tokens: Option<&str>,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, addresses.null_count() != 0),
            Field::new(NUM_TOKEN_COL, DataType::UInt32, lengths.null_count() != 0),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(addresses) as ArrayRef,
                Arc::new(lengths) as ArrayRef,
            ],
        )
        .unwrap();
        let mut writer = store.new_index_file(path, schema).await.unwrap();
        writer.write_record_batch(batch).await.unwrap();
        if let Some(total_tokens) = total_tokens {
            writer
                .finish_with_metadata(HashMap::from([(
                    TOTAL_TOKENS_KEY.to_owned(),
                    total_tokens.to_owned(),
                )]))
                .await
                .unwrap();
        } else {
            writer.finish().await.unwrap();
        }
    }

    async fn open_documents(
        store: Arc<dyn IndexStore>,
        path: &str,
        index_cache: &LanceCache,
        remapper: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<PartitionDocuments> {
        let reader = store.open_index_file(path).await?;
        PartitionDocuments::try_new(
            store,
            path.to_owned(),
            0,
            WeakLanceCache::from(index_cache),
            reader.as_ref(),
            remapper,
            false,
        )
    }

    fn counted_store(
        inner: Arc<dyn IndexStore>,
        target: &str,
    ) -> (Arc<dyn IndexStore>, Arc<DocumentReadCounts>) {
        let counts = Arc::new(DocumentReadCounts::default());
        (
            Arc::new(CountingStore {
                inner,
                target: target.to_owned(),
                counts: counts.clone(),
                fault: None,
            }),
            counts,
        )
    }

    fn faulting_store(
        inner: Arc<dyn IndexStore>,
        target: &str,
        action: usize,
    ) -> (Arc<dyn IndexStore>, Arc<ReadFault>) {
        let fault = Arc::new(ReadFault {
            action: AtomicUsize::new(action),
            started: Notify::new(),
        });
        (
            Arc::new(CountingStore {
                inner,
                target: target.to_owned(),
                counts: Arc::new(DocumentReadCounts::default()),
                fault: Some(fault.clone()),
            }),
            fault,
        )
    }

    #[derive(Debug)]
    struct TestRemapper {
        mapping: HashMap<u64, Option<u64>>,
    }

    impl RowIdRemapper for TestRemapper {
        fn remap_row_id(&self, row_id: u64) -> Option<u64> {
            self.mapping.get(&row_id).copied().unwrap_or(Some(row_id))
        }

        fn remap_row_addrs_tree_map(&self, _: &RowAddrTreeMap) -> RowAddrTreeMap {
            unreachable!("not used by document projection tests")
        }

        fn remap_row_ids_roaring_tree_map(&self, _: &RoaringTreemap) -> RoaringTreemap {
            unreachable!("not used by document projection tests")
        }

        fn remap_row_ids_record_batch(&self, _: RecordBatch, _: usize) -> Result<RecordBatch> {
            unreachable!("not used by document projection tests")
        }
    }

    #[async_trait]
    impl BatchRowIdRemapper for TestRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids.iter().map(|&id| self.remap_row_id(id)).collect())
        }
    }

    #[test]
    fn required_document_columns_validate_name_and_type() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            NUM_TOKEN_COL,
            DataType::UInt64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(UInt64Array::from(vec![1])) as ArrayRef],
        )
        .unwrap();

        let missing = required_u64_column(&batch, ROW_ID, "docs.lance").unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("required column _rowid is missing")
        );
        let wrong_type = required_u32_column(&batch, NUM_TOKEN_COL, "docs.lance").unwrap_err();
        assert!(wrong_type.to_string().contains("expected UInt32"));
    }

    fn test_owned_addresses(values: Vec<u64>) -> AddressValues {
        AddressValues::Owned(Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(values),
        ))))
    }

    #[tokio::test]
    async fn live_documents_use_doc_ids() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();
        let selected = projection.live_doc_ids();
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(projection.live_address_hull(), Some((10, 30)));
        let visibility = DocVisibility::Filtered {
            projection: projection.clone(),
            mask: Arc::new(RowAddrMask::from_allowed([9, 31].into_iter().collect())),
        };
        assert!(!visibility.may_match().await.unwrap());
        assert_eq!(
            projection.projection.live_address_hull.get(),
            Some(&Some((10, 30)))
        );

        let empty = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::new())),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let empty = empty.resident(None).unwrap();
        assert_eq!(empty.live_address_hull(), None);
        assert!(
            !DocVisibility::Filtered {
                projection: empty,
                mask: Arc::new(RowAddrMask::from_allowed([0, 10, 30].into_iter().collect())),
            }
            .may_match()
            .await
            .unwrap()
        );
    }

    #[rstest::rstest]
    #[case::below(vec![30, 10, 20], vec![0, 9], None, false)]
    #[case::above(vec![30, 10, 20], vec![31, 100], None, false)]
    #[case::minimum(vec![30, 10, 20], vec![10], None, true)]
    #[case::maximum(vec![30, 10, 20], vec![30], None, true)]
    #[case::overlapping_hole(vec![30, 10], vec![20], None, true)]
    #[case::duplicates(vec![30, 10, 10], vec![10], None, true)]
    #[case::empty(vec![], vec![10], None, false)]
    #[case::full_bucket(vec![30, 10], vec![], Some(0), true)]
    #[case::other_bucket(vec![30, 10], vec![], Some(1), false)]
    #[case::cross_bucket(vec![(1 << 32) + 10, (1 << 32) - 10], vec![1 << 32], None, true)]
    #[case::cross_bucket_miss(vec![(1 << 32) + 10, (1 << 32) - 10], vec![(1 << 32) + 11], None, false)]
    #[case::last_bucket(vec![u64::MAX - 1], vec![], Some(u32::MAX), true)]
    #[tokio::test]
    async fn visibility_bounds_are_conservative(
        #[case] addresses: Vec<u64>,
        #[case] allowed: Vec<u64>,
        #[case] full_bucket: Option<u32>,
        #[case] expected: bool,
    ) {
        let mut allowed = allowed.into_iter().collect::<RowAddrTreeMap>();
        if let Some(key) = full_bucket {
            allowed.insert_fragment(key);
        }
        let visibility = DocVisibility::Filtered {
            projection: resident_row_address_projection_for_test(addresses),
            mask: Arc::new(RowAddrMask::from_allowed(allowed)),
        };
        assert_eq!(visibility.may_match().await.unwrap(), expected);
        // Reusing cached bounds must give the same conservative answer.
        assert_eq!(visibility.may_match().await.unwrap(), expected);
    }

    #[tokio::test]
    async fn block_list_does_not_use_allow_list_bounds() {
        let projection = resident_row_address_projection_for_test(vec![10, 20]);
        let visibility = DocVisibility::Filtered {
            projection: projection.clone(),
            mask: Arc::new(!RowAddrMask::from_allowed([10, 20].into_iter().collect())),
        };
        assert!(visibility.may_match().await.unwrap());
        assert!(projection.projection.live_address_hull.get().is_none());
        assert!(DocVisibility::All.may_match().await.unwrap());
        assert!(
            !DocVisibility::Selected(Arc::new(RoaringBitmap::new()))
                .may_match()
                .await
                .unwrap()
        );
    }

    #[test]
    fn ordered_row_address_projection_maps_identity_domain() {
        let addresses = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(vec![10, 20, 30]),
        )));
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Shared {
                len: addresses.len(),
            },
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(Some(addresses)).unwrap();
        let ordered = projection.try_ordered_row_addresses().unwrap();

        assert_eq!(ordered.len(), 3);
        assert_eq!(ordered.live_len(), 3);
        assert_eq!(ordered.live_address_hull(), Some((10, 30)));
        assert_eq!(
            ordered
                .select_sorted_addresses(&[5, 10, 25, 30, 50])
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert!(ordered.select_sorted_addresses(&[]).is_empty());
        assert_eq!(ordered.address(0), Some(10));
        assert_eq!(ordered.address(2), Some(30));
        assert_eq!(ordered.address(3), None);
        assert_eq!(ordered.lower_bound(0), Some(0));
        assert_eq!(ordered.lower_bound(10), Some(0));
        assert_eq!(ordered.lower_bound(11), Some(1));
        assert_eq!(ordered.lower_bound(30), Some(2));
        assert_eq!(ordered.lower_bound(31), None);
        assert_eq!(ordered.next_address(0), Some(20));
        assert_eq!(ordered.next_address(1), Some(30));
        assert_eq!(ordered.next_address(2), None);
        assert_eq!(ordered.next_address(u64::MAX), None);
    }

    #[test]
    fn ordered_row_address_projection_caches_successful_validation() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 0);

        let first = projection.try_ordered_row_addresses().unwrap();
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
        assert_eq!(first.lower_bound(25), Some(2));

        let second_query = projection.projection.resident(None).unwrap();
        let second = second_query.try_ordered_row_addresses().unwrap();
        assert_eq!(second_query.ordered_validation_visited_docs(), 4);
        assert_eq!(second.lower_bound(25), Some(2));
    }

    #[test]
    fn ordered_validation_computes_before_short_cache_publication() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);

        let validation = projection.compute_ordered_validation();
        assert_eq!(validation, Ok(()));
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );

        projection.publish_ordered_validation(&validation);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
    }

    #[test]
    fn ordered_validation_concurrent_race_publishes_one_stable_state() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let handles = (0..2)
            .map(|_| {
                let projection = projection.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    projection.try_ordered_row_addresses().map(drop)
                })
            })
            .collect::<Vec<_>>();

        barrier.wait();
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert!(matches!(
            projection.ordered_validation_visited_docs(),
            4 | 8
        ));
    }

    #[test]
    fn ordered_row_address_projection_skips_deleted_slots() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 0, 30, 0, 50]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2, 4]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 0);
        let ordered = projection.try_ordered_row_addresses().unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        projection.try_ordered_row_addresses().unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 3);

        assert_eq!(ordered.len(), 5);
        assert_eq!(ordered.live_len(), 3);
        assert_eq!(ordered.live_address_hull(), Some((10, 50)));
        assert_eq!(
            ordered
                .select_sorted_addresses(&[0, 10, 30, 40, 50, 60])
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 2, 4]
        );
        assert_eq!(ordered.address(0), Some(10));
        assert_eq!(ordered.address(1), None);
        assert_eq!(ordered.address(2), Some(30));
        assert_eq!(ordered.lower_bound(11), Some(2));
        assert_eq!(ordered.lower_bound(30), Some(2));
        assert_eq!(ordered.lower_bound(31), Some(4));
        assert_eq!(ordered.lower_bound(51), None);
        assert_eq!(ordered.next_address(0), Some(30));
        assert_eq!(ordered.next_address(1), Some(30));
        assert_eq!(ordered.next_address(2), Some(50));
        assert_eq!(ordered.next_address(4), None);
        assert_eq!(
            ordered.address(1).or_else(|| ordered.next_address(1)),
            Some(30)
        );
    }

    #[tokio::test]
    async fn ordered_row_address_projection_rejects_nonmonotonic_remap() {
        let raw = UInt64Array::from(vec![10, 20, 30, 40]);
        let remapper = TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, None), (30, Some(300))]),
        };
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                &raw,
                4,
                Some(&remapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection.resident(None).unwrap();

        let expected = RowAddressProjectionOrderError::OutOfOrder {
            previous_doc_id: DocId::new(2),
            previous_address: RowAddress::new_from_u64(300),
            doc_id: DocId::new(3),
            address: RowAddress::new_from_u64(40),
        };
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 6);
        for (allowed, may_match) in [
            (20, false),
            (40, true),
            (100, true),
            (300, true),
            (301, false),
        ] {
            let visibility = DocVisibility::Filtered {
                projection: projection.clone(),
                mask: Arc::new(RowAddrMask::from_allowed([allowed].into_iter().collect())),
            };
            assert_eq!(visibility.may_match().await.unwrap(), may_match);
        }
    }

    #[test]
    fn ordered_row_address_projection_rejects_duplicate_address() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 20, 20, 30]),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        let expected = RowAddressProjectionOrderError::Duplicate {
            first_doc_id: DocId::new(1),
            duplicate_doc_id: DocId::new(2),
            address: RowAddress::new_from_u64(20),
        };
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 6);
    }

    #[test]
    fn is_strictly_ordered_row_addresses_caches_positive_and_negative_verdicts() {
        // Strictly ordered: scans once, cached O(1) true thereafter.
        let ordered = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        assert_eq!(ordered.ordered_validation_visited_docs(), 0);
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert_eq!(ordered.ordered_validation_visited_docs(), 4);
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert_eq!(ordered.ordered_validation_visited_docs(), 4);

        // Out-of-order: scans once up to failure, cached O(1) false thereafter.
        let out_of_order = resident_row_address_projection_for_test(vec![10, 30, 20, 40]);
        assert_eq!(out_of_order.ordered_validation_visited_docs(), 0);
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert_eq!(
            out_of_order.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        let visited_ooo = out_of_order.ordered_validation_visited_docs();
        assert_eq!(visited_ooo, 3);
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert_eq!(out_of_order.ordered_validation_visited_docs(), visited_ooo);

        // Duplicate: scans once up to failure, cached O(1) false thereafter.
        let duplicate = resident_row_address_projection_for_test(vec![10, 20, 20, 30]);
        assert_eq!(duplicate.ordered_validation_visited_docs(), 0);
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert_eq!(
            duplicate.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate
        );
        let visited_dup = duplicate.ordered_validation_visited_docs();
        assert_eq!(visited_dup, 3);
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert_eq!(duplicate.ordered_validation_visited_docs(), visited_dup);
    }

    #[tokio::test]
    async fn remap_preserves_doc_id_slots_and_filters_in_current_address_domain() {
        let raw = UInt64Array::from(vec![10, 20, 30, 40]);
        let remapper = TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, None), (30, Some(300))]),
        };
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                &raw,
                4,
                Some(&remapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection.resident(None).unwrap();

        assert_eq!(projection.address(DocId::new(0)), Some(100));
        assert_eq!(projection.address(DocId::new(1)), None);
        assert_eq!(projection.address(DocId::new(2)), Some(300));
        assert_eq!(projection.address(DocId::new(3)), Some(40));

        let all_live = projection.live_doc_ids();
        assert_eq!(all_live.iter().collect::<Vec<_>>(), vec![0, 2, 3]);
        assert_eq!(projection.live_address_hull(), Some((40, 300)));

        let allowed = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            100, 40,
        ])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(allowed)
            .await
            .expect("valid allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 3]);
        let candidate_selected = projection
            .select_sorted_addresses(&[10, 40, 100])
            .await
            .expect("valid candidate projection");
        assert_eq!(candidate_selected, *selected);

        let first_lookup = projection
            .doc_ids_by_address()
            .await
            .expect("cached address lookup");
        let blocked = Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([300])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(blocked)
            .await
            .expect("valid block-list")
        else {
            panic!("block-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 3]);
        let second_lookup = projection
            .doc_ids_by_address()
            .await
            .expect("cached address lookup");
        assert!(Arc::ptr_eq(&first_lookup, &second_lookup));
    }

    #[tokio::test]
    async fn materialized_visibility_handles_unsorted_duplicate_addresses_and_full_fragments() {
        let row_address = |fragment_id, row_offset| {
            u64::from(RowAddress::new_from_parts(fragment_id, row_offset))
        };
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![
                row_address(2, 5),
                row_address(1, 2),
                row_address(1, 2),
                row_address(1, 4),
            ]),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        let duplicate = projection
            .select_sorted_addresses(&[row_address(1, 2)])
            .await
            .unwrap_err();
        assert!(matches!(duplicate, Error::Index { .. }));
        assert!(
            duplicate
                .to_string()
                .contains("row address 4294967298 is shared by local documents 1 and 2")
        );

        let allowed = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            row_address(1, 2),
            row_address(1, 3),
            row_address(1, 4),
        ])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(allowed)
            .await
            .expect("valid allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![1, 2, 3]);

        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(2);
        let DocVisibility::Selected(selected) = projection
            .materialize_visibility(Arc::new(RowAddrMask::from_allowed(full_fragment)))
            .await
            .expect("valid full-fragment allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0]);
    }

    #[tokio::test]
    async fn candidate_projection_ignores_deleted_duplicate_addresses() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![30, 10, 10, 20]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 1, 3]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        assert_eq!(projection.live_address_hull(), Some((10, 30)));
        let selected = projection
            .select_sorted_addresses(&[10, 20, 25, 30])
            .await
            .expect("deleted duplicate does not collide");
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 1, 3]);
    }

    #[test]
    fn lazy_visibility_projects_only_candidate_doc_ids() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let resident = projection.resident(None).unwrap();
        let visibility = DocVisibility::Filtered {
            projection: resident,
            mask: Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                20, 30,
            ]))),
        };

        assert!(!visibility.selected(DocId::new(0)));
        assert!(!visibility.selected(DocId::new(1)));
        assert!(visibility.selected(DocId::new(2)));
        assert!(!projection.doc_ids_by_address.initialized());
    }

    /// A remapped partition that kept every document must still pass the gate.
    /// That is the common case: a fragment reuse index attaches a remapper on
    /// every index load, whether or not it removes anything.
    ///
    /// A dead slot stores address 0, so `dead_first_slot` keeps the stored
    /// addresses ascending and is rejected by the liveness half alone.
    #[rstest::rstest]
    #[case::no_remapper_ascending(vec![10, 20, 30], None, true)]
    #[case::no_remapper_ties(vec![10, 20, 20], None, false)]
    #[case::remapper_retains_every_document(vec![10, 20, 30], Some(vec![]), true)]
    #[case::remapper_rewrites_in_order(vec![10, 20, 30], Some(vec![(20, Some(25))]), true)]
    #[case::remapper_ties_addresses(vec![10, 20, 30], Some(vec![(20, Some(10))]), false)]
    #[case::remapper_reverses_addresses(vec![10, 20, 30], Some(vec![(30, Some(5))]), false)]
    #[case::dead_first_slot(vec![10, 20, 30], Some(vec![(10, None)]), false)]
    #[case::dead_middle_slot(vec![10, 20, 30], Some(vec![(20, None)]), false)]
    fn ascending_address_gate_requires_live_slots_and_strict_order(
        #[case] raw: Vec<u64>,
        #[case] remapping: Option<Vec<(u64, Option<u64>)>>,
        #[case] expected: bool,
    ) {
        let raw = Arc::new(UInt64Array::from(raw));
        let remapper = remapping.map(|entries| TestRemapper {
            mapping: entries.into_iter().collect(),
        });
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                raw.as_ref(),
                raw.len(),
                remapper
                    .as_ref()
                    .map(|remapper| remapper as &dyn RowIdRemapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection
            .resident(Some(Arc::new(CompactRowAddresses::from_raw_array(raw))))
            .unwrap();

        assert_eq!(projection.dense_and_strictly_ascending(), expected);
        // Later checks answer from the cached verdict without rescanning.
        let visited = projection.ordered_validation_visited_docs();
        assert_eq!(projection.dense_and_strictly_ascending(), expected);
        assert_eq!(projection.ordered_validation_visited_docs(), visited);
    }

    #[test]
    fn doc_lengths_validate_shape_total_and_memory() {
        let mismatch = DocLengths::try_new(ScalarBuffer::from(vec![2, 3]), 3, None, false, "docs")
            .unwrap_err();
        assert!(mismatch.to_string().contains("2 rows"));

        let mismatch = DocLengths::try_new(
            ScalarBuffer::from(vec![2, 3, 5]),
            3,
            Some(11),
            false,
            "docs",
        )
        .unwrap_err();
        assert!(mismatch.to_string().contains("sums to 10"));

        let unquantized = DocLengths::try_new(
            ScalarBuffer::from(vec![2, 3, 5]),
            3,
            Some(10),
            false,
            "docs",
        )
        .unwrap();
        let lengths =
            DocLengths::try_new(ScalarBuffer::from(vec![2, 3, 5]), 3, Some(10), true, "docs")
                .unwrap();
        let before_norms = lengths.deep_size_of();
        assert_eq!(before_norms - unquantized.deep_size_of(), 3);
        assert_eq!(lengths.total_tokens(), 10);
        assert_eq!(lengths.scoring_norms().unwrap().len(), 3);
        assert_eq!(lengths.deep_size_of(), before_norms);
    }

    #[rstest::rstest]
    #[case::row_id(ROW_ID)]
    #[case::row_address(ROW_ADDR)]
    #[tokio::test]
    async fn covering_document_roles_keep_payload_out_of_scoring_and_list_coordinates(
        #[case] identity: &'static str,
    ) {
        let (_directory, store, cache) = test_store();
        let numbers = Arc::new(UInt32Array::from(vec![3, 5])) as ArrayRef;
        let strings =
            Arc::new(arrow_array::StringArray::from(vec![Some("three"), None])) as ArrayRef;
        for (path, name, values, nullable, declaration, rank, covers) in [
            (
                "payload.lance",
                "id",
                numbers.clone(),
                true,
                Some("7"),
                0,
                true,
            ),
            (
                "reserved.lance",
                "_doc_index_0",
                numbers.clone(),
                false,
                Some("7"),
                0,
                false,
            ),
            (
                "bad-id.lance",
                "_doc_index_0",
                strings.clone(),
                true,
                Some("invalid"),
                0,
                false,
            ),
            (
                "missing.lance",
                "_doc_index_0",
                strings,
                true,
                None,
                0,
                false,
            ),
            (
                "nullable.lance",
                "_doc_index_0",
                numbers.clone(),
                true,
                None,
                0,
                false,
            ),
            (
                "gap.lance",
                "_doc_index_1",
                numbers.clone(),
                false,
                None,
                0,
                false,
            ),
            ("list.lance", "_doc_index_0", numbers, false, None, 1, false),
        ] {
            let metadata = declaration
                .map(|ids| ("covering_field_ids".to_string(), ids.to_string()))
                .into_iter()
                .collect();
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new(identity, DataType::UInt64, false),
                    Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
                    Field::new(name, values.data_type().clone(), nullable),
                ],
                metadata,
            ));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt64Array::from(vec![11, 12])),
                    Arc::new(UInt32Array::from(vec![1, 2])),
                    values,
                ],
            )
            .unwrap();
            let mut writer = store.new_index_file(path, schema).await.unwrap();
            writer.write_record_batch(batch).await.unwrap();
            writer.finish().await.unwrap();
            let reader = store.open_index_file(path).await.unwrap();
            assert_eq!(
                super::super::covering_document_fields(reader.schema(), &[7, 8]).is_some(),
                covers,
                "{path}"
            );
            let docs = DocSet::load(reader, false, None).await.unwrap();
            assert_eq!((docs.row_id(1), docs.total_tokens_num()), (12, 3));
            assert_eq!(docs.identity_column(), identity);
            assert_eq!(docs.coordinate_rank(), rank, "{path}");
            if rank != 0 {
                assert_eq!(docs.doc_index(1), vec![5]);
            }
            let lazy = open_documents(store.clone(), path, cache.as_ref(), None)
                .await
                .unwrap();
            assert_eq!(lazy.identity_column(), identity);
            assert_eq!(lazy.coordinate_rank, rank, "{path}");
        }
    }

    #[tokio::test]
    async fn persisted_stats_are_footer_only_and_compatible_with_full_docset_reader() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;

        let reader = store.open_index_file(path).await.unwrap();
        assert_eq!(
            reader.schema().metadata.get(TOTAL_TOKENS_KEY),
            Some(&"10".to_owned())
        );
        let complete = DocSet::load(reader, false, None).await.unwrap();
        assert_eq!(complete.len(), 3);
        assert_eq!(complete.row_id(1), 20);
        assert_eq!(complete.total_tokens_num(), 10);

        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(
            documents.stats().await.unwrap(),
            PartitionStats {
                num_docs: 3,
                total_tokens: 10,
            }
        );
        assert_eq!(counts.rows.load(Ordering::Relaxed), 0);
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn missing_stats_fall_back_once_to_lengths() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            None,
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        assert_eq!(documents.stats().await.unwrap().total_tokens, 10);
        assert_eq!(documents.stats().await.unwrap().total_tokens, 10);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 0);
        assert!(documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn prewarm_loads_document_columns_and_address_lookup_once() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        futures::future::join_all((0..8).map(|_| documents.prewarm()))
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let projection = documents.address_projection().await.unwrap();
        let first_lookup = projection.doc_ids_by_address().await.unwrap();
        documents.prewarm().await.unwrap();
        let second_lookup = documents
            .address_projection()
            .await
            .unwrap()
            .doc_ids_by_address()
            .await
            .unwrap();

        assert!(documents.lengths_loaded());
        assert!(documents.projection_loaded());
        assert!(documents.query_ready());
        assert_eq!(documents.cached_lengths().unwrap().total_tokens(), 10);
        assert!(matches!(
            documents.immediate_visibility(Arc::new(RowAddrMask::all_rows()), false),
            Some(DocVisibility::All)
        ));
        assert!(matches!(
            first_lookup.as_ref(),
            AddressDocIdLookup::Identity
        ));
        assert!(Arc::ptr_eq(&first_lookup, &second_lookup));
        assert_eq!(
            documents.cached_row_addresses(&[DocId::new(1)]).unwrap(),
            Some(vec![20])
        );
        assert_eq!(counts.open_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 3);
        assert!(
            cache
                .get_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );
        assert_eq!(
            CachedRowAddressOrder::from_raw(
                documents
                    .projection
                    .get()
                    .unwrap()
                    .ordered_validation
                    .load(AtomicOrdering::Acquire)
            ),
            CachedRowAddressOrder::Ordered
        );
    }

    /// Prewarm owns the O(num_docs) address scan, so the first cross-field query
    /// against a prewarmed partition spends no CPU deciding the fast path.
    #[rstest::rstest]
    #[case::retains_every_document(vec![], true)]
    #[case::deletes_a_document(vec![(20, None)], false)]
    #[tokio::test]
    async fn prewarm_answers_the_ascending_gate_for_a_remapped_partition(
        #[case] remapping: Vec<(u64, Option<u64>)>,
        #[case] strictly_ascending: bool,
    ) {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let remapper: Arc<dyn RowIdRemapper> = Arc::new(TestRemapper {
            mapping: remapping.into_iter().collect(),
        });
        let documents = open_documents(store, path, cache.as_ref(), Some(remapper))
            .await
            .unwrap();

        documents.prewarm().await.unwrap();

        assert!(documents.query_ready());
        assert_ne!(
            CachedRowAddressOrder::from_raw(
                documents
                    .projection
                    .get()
                    .unwrap()
                    .ordered_validation
                    .load(AtomicOrdering::Acquire)
            ),
            CachedRowAddressOrder::Unknown,
            "prewarm must leave the projection's ordering verdict cached"
        );
        let keyed = documents.address_keyed().await.unwrap();
        assert_eq!(keyed.row_address(0), 10);
        assert_eq!(keyed.doc_length_at(30), 5);
        if strictly_ascending {
            assert_eq!(keyed.num_distinct_rows(), 3);
            assert_eq!(keyed.row_address(1), 20);
            assert_eq!(keyed.doc_length_at(20), 3);
        } else {
            assert_eq!(keyed.num_distinct_rows(), 2);
            assert_eq!(keyed.row_address(1), RowAddress::TOMBSTONE_ROW);
            assert_eq!(keyed.doc_length_at(20), 0);
        }
    }

    /// A partition holding no documents satisfies the cross-field fast-path gate
    /// vacuously, and both document representations must say so: the gate is a
    /// per-partition decision, so disagreeing here would make an empty legacy
    /// partition alone force a whole query onto the full-read fallback.
    #[tokio::test]
    async fn the_ascending_gate_agrees_on_an_empty_partition() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(Vec::<u64>::new()),
            UInt32Array::from(Vec::<u32>::new()),
            Some("0"),
        )
        .await;
        let modern = open_documents(store, path, cache.as_ref(), None)
            .await
            .unwrap()
            .address_keyed()
            .await
            .unwrap();

        let legacy = AddressKeyedDocuments::from_docset(Arc::new(DocSet::default()));

        for (label, keyed) in [("modern", &modern), ("legacy", &legacy)] {
            assert_eq!(keyed.len(), 0, "{label}");
            assert_eq!(keyed.num_distinct_rows(), 0, "{label}");
        }
    }

    #[tokio::test]
    async fn filtered_visibility_releases_addresses_after_cache_eviction() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([20])));

        let visibility = documents.visibility(mask.clone(), false).await.unwrap();
        assert!(!visibility.selected(DocId::new(0)));
        assert!(visibility.selected(DocId::new(1)));
        assert!(!visibility.selected(DocId::new(2)));

        let weak_addresses = documents.address_buffer_handle();

        cache.clear().await;
        assert!(weak_addresses.upgrade().is_some());
        assert!(documents.projection_resident());

        drop(visibility);
        assert!(weak_addresses.upgrade().is_none());
        assert!(!documents.projection_resident());

        let reloaded = documents.visibility(mask, false).await.unwrap();
        assert!(reloaded.selected(DocId::new(1)));
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
    }

    #[tokio::test]
    async fn prewarm_reloads_addresses_after_cache_eviction() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());
        let weak_addresses = documents.address_buffer_handle();

        cache.clear().await;
        assert!(weak_addresses.upgrade().is_none());
        assert!(documents.projection_loaded());
        assert!(!documents.projection_resident());
        assert!(!documents.query_ready());

        let before = cache.diagnostics().activity;
        let before_by_type = cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Refreshed)
            .await
            .by_type
            .unwrap();
        documents.prewarm().await.unwrap();
        let after = cache.diagnostics().activity;
        let after_by_type = cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Refreshed)
            .await
            .by_type
            .unwrap();
        assert!(after.warm.attempts > before.warm.attempts);
        assert!(after.warm.loads_succeeded > before.warm.loads_succeeded);
        let before_doc_row_ids = before_by_type
            .activity
            .iter()
            .find(|row| row.type_name == "DocRowIds")
            .unwrap()
            .activity
            .clone();
        let after_doc_row_ids = after_by_type
            .activity
            .iter()
            .find(|row| row.type_name == "DocRowIds")
            .unwrap()
            .activity
            .clone();
        assert!(after_doc_row_ids.warm.attempts > before_doc_row_ids.warm.attempts);
        assert!(after_doc_row_ids.warm.loads_succeeded > before_doc_row_ids.warm.loads_succeeded);
        assert_eq!(
            after_doc_row_ids
                .hits
                .saturating_sub(after_doc_row_ids.warm.hits),
            before_doc_row_ids
                .hits
                .saturating_sub(before_doc_row_ids.warm.hits),
            "prewarm address reloads must not add demand hits"
        );
        assert_eq!(
            after_doc_row_ids
                .misses
                .saturating_sub(after_doc_row_ids.warm.loads_succeeded),
            before_doc_row_ids
                .misses
                .saturating_sub(before_doc_row_ids.warm.loads_succeeded),
            "prewarm address reloads must not add demand misses"
        );
        assert!(documents.query_ready());
        assert_eq!(
            documents
                .cached_row_addresses(&[DocId::new(2), DocId::new(0)])
                .unwrap(),
            Some(vec![30, 10])
        );
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
    }

    #[tokio::test]
    async fn prewarm_materializes_quantized_norms_before_becoming_query_ready() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 300, 5]),
            Some("307"),
        )
        .await;
        let reader = store.open_index_file(path).await.unwrap();
        let documents = PartitionDocuments::try_new(
            store,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            reader.as_ref(),
            None,
            true,
        )
        .unwrap();

        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        let lengths = documents.lengths().await.unwrap();
        assert!(lengths.scoring_ready());
        assert_eq!(lengths.scoring_norms().unwrap().len(), 3);
        assert!(documents.query_ready());
    }

    #[tokio::test]
    async fn cancelled_or_failed_prewarm_can_retry_without_partial_publication() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;

        let (pausing, pause) = faulting_store(store.clone(), path, PAUSE_ONCE);
        let documents = Arc::new(
            open_documents(pausing, path, cache.as_ref(), None)
                .await
                .unwrap(),
        );
        let task = tokio::spawn({
            let documents = documents.clone();
            async move { documents.prewarm().await }
        });
        tokio::time::timeout(Duration::from_secs(5), pause.started.notified())
            .await
            .expect("prewarm should reach the injected pending read");
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());

        let (failing, _fault) = faulting_store(store, path, FAIL_ONCE);
        let documents = open_documents(failing, path, cache.as_ref(), None)
            .await
            .unwrap();
        let error = documents.prewarm().await.unwrap_err();
        assert!(error.to_string().contains("injected document read failure"));
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());
    }

    #[tokio::test]
    async fn prewarm_reuses_an_already_loaded_document_column() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        documents.lengths().await.unwrap();
        documents.prewarm().await.unwrap();
        documents.prewarm().await.unwrap();

        assert_eq!(counts.open_calls.load(Ordering::Relaxed), 3);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn invalid_or_mismatched_stats_are_corruption_not_fallback() {
        let (_directory, store, cache) = test_store();
        write_documents(
            store.as_ref(),
            "invalid.lance",
            UInt64Array::from(vec![10]),
            UInt32Array::from(vec![2]),
            Some("not-a-u64"),
        )
        .await;
        let error = open_documents(store.clone(), "invalid.lance", cache.as_ref(), None)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("invalid total_tokens"));

        write_documents(
            store.as_ref(),
            "mismatch.lance",
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("11"),
        )
        .await;
        let (counting, counts) = counted_store(store, "mismatch.lance");
        let documents = open_documents(counting, "mismatch.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(documents.stats().await.unwrap().total_tokens, 11);
        let error = documents.lengths().await.unwrap_err();
        assert!(error.to_string().contains("sums to 10"));
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn final_address_resolution_reuses_the_cached_row_id_column() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u64;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|id| id + 1_000)),
            UInt32Array::from_iter_values((0..num_docs).map(|_| 1)),
            Some("600"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        assert!(documents.resolve_addresses(&[]).await.unwrap().is_empty());
        assert_eq!(counts.rows.load(Ordering::Relaxed), 0);

        let point_ids = [DocId::new(5), DocId::new(6), DocId::new(10), DocId::new(5)];
        assert_eq!(
            documents.estimated_address_read_bytes(&point_ids),
            num_docs as usize * std::mem::size_of::<u64>()
        );
        assert_eq!(
            documents.resolve_addresses(&point_ids).await.unwrap(),
            vec![1005, 1006, 1010, 1005]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 600);
        assert!(
            cache
                .get_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );

        let bulk_ids = (0..=512).step_by(2).map(DocId::new).collect::<Vec<_>>();
        assert_eq!(
            documents.estimated_address_read_bytes(&bulk_ids),
            num_docs as usize * std::mem::size_of::<u64>()
        );
        let resolved = documents.resolve_addresses(&bulk_ids).await.unwrap();
        assert_eq!(resolved.first(), Some(&1000));
        assert_eq!(resolved.last(), Some(&1512));
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 600);
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_lengths_read_only_candidate_rows() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(u64::from)),
            UInt32Array::from_iter_values(1..=num_docs),
            Some(
                &u64::from(num_docs)
                    .saturating_mul(u64::from(num_docs + 1))
                    .div_ceil(2)
                    .to_string(),
            ),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let doc_ids = [DocId::new(2), DocId::new(10), DocId::new(2)];

        assert_eq!(
            documents.resolve_scoring_lengths(&doc_ids).await.unwrap(),
            vec![3, 11, 3]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_documents_share_one_candidate_read() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|doc_id| 10_000 + u64::from(doc_id))),
            UInt32Array::from_iter_values((0..num_docs).map(|doc_id| doc_id + 1)),
            Some("180300"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let doc_ids = [DocId::new(2), DocId::new(10), DocId::new(2)];

        assert_eq!(
            documents.resolve_scoring_documents(&doc_ids).await.unwrap(),
            vec![(2, 10_002, 3), (10, 10_010, 11), (2, 10_002, 3)]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), doc_ids.len());
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_documents_preserve_quantized_lengths() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        let lengths = (0..num_docs)
            .map(|doc_id| if doc_id == 10 { 300 } else { doc_id + 1 })
            .collect::<Vec<_>>();
        let total_tokens = lengths
            .iter()
            .map(|&length| u64::from(length))
            .sum::<u64>()
            .to_string();
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|doc_id| 20_000 + u64::from(doc_id))),
            UInt32Array::from(lengths.clone()),
            Some(&total_tokens),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let reader = counting.open_index_file(path).await.unwrap();
        let documents = PartitionDocuments::try_new(
            counting,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            reader.as_ref(),
            None,
            true,
        )
        .unwrap();
        let doc_ids = [DocId::new(10), DocId::new(500)];

        assert_eq!(
            documents.resolve_scoring_documents(&doc_ids).await.unwrap(),
            vec![
                (
                    10,
                    20_010,
                    dequantize_doc_length(quantize_doc_length(lengths[10])),
                ),
                (
                    500,
                    20_500,
                    dequantize_doc_length(quantize_doc_length(lengths[500])),
                ),
            ]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), doc_ids.len());
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn final_address_resolution_reloads_after_cache_eviction() {
        let (_directory, store, _cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let no_retention_cache = LanceCache::no_cache();
        let documents = open_documents(counting, path, &no_retention_cache, None)
            .await
            .unwrap();

        for _ in 0..2 {
            assert_eq!(
                documents
                    .resolve_addresses(&[DocId::new(2), DocId::new(0)])
                    .await
                    .unwrap(),
                vec![30, 10]
            );
        }
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn document_column_nulls_are_reported_as_corruption() {
        let (_directory, store, cache) = test_store();
        write_documents(
            store.as_ref(),
            "null-length.lance",
            UInt64Array::from(vec![Some(10), Some(20)]),
            UInt32Array::from(vec![Some(2), None]),
            Some("2"),
        )
        .await;
        let documents = open_documents(store.clone(), "null-length.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(
            documents
                .lengths()
                .await
                .unwrap_err()
                .to_string()
                .contains("_num_tokens contains null")
        );

        write_documents(
            store.as_ref(),
            "null-address.lance",
            UInt64Array::from(vec![Some(10), None]),
            UInt32Array::from(vec![2, 3]),
            Some("5"),
        )
        .await;
        let documents = open_documents(store, "null-address.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(
            documents
                .resolve_addresses(&[DocId::new(1)])
                .await
                .unwrap_err()
                .to_string()
                .contains("_rowid contains null")
        );
        assert!(
            documents
                .prewarm()
                .await
                .unwrap_err()
                .to_string()
                .contains("_rowid contains null")
        );
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn resident_ordered_unremapped_address_gate_enforces_all_guards() {
        let (_directory, store, cache) = test_store();
        for (path, addrs) in [
            ("ordered.lance", [10, 20, 30]),
            ("unordered.lance", [30, 20, 10]),
            ("duplicate.lance", [10, 10, 20]),
        ] {
            write_documents(
                store.as_ref(),
                path,
                UInt64Array::from_iter_values(addrs),
                UInt32Array::from_iter_values([2, 3, 5]),
                Some("10"),
            )
            .await;
        }

        // Cold and loaded-but-unvalidated projections fail closed without I/O or scanning.
        let ordered = open_documents(store.clone(), "ordered.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(!ordered.has_resident_ordered_unremapped_addresses());
        assert!(!ordered.projection_loaded());
        let loaded = ordered.address_projection().await.unwrap();
        assert!(!ordered.has_resident_ordered_unremapped_addresses());
        assert_eq!(loaded.ordered_validation_visited_docs(), 0);
        ordered.prewarm().await.unwrap();
        assert!(ordered.has_resident_ordered_unremapped_addresses());

        // Evicted shared buffer fails closed even while `Ordered` stays cached.
        let no_cache = LanceCache::no_cache();
        let evicted = open_documents(store.clone(), "ordered.lance", &no_cache, None)
            .await
            .unwrap();
        {
            let resident = evicted.address_projection().await.unwrap();
            resident.try_ordered_row_addresses().unwrap();
            assert!(evicted.has_resident_ordered_unremapped_addresses());
        }
        assert!(evicted.prewarm_status().ascending_addresses_ready);
        assert!(!evicted.projection_resident());
        assert!(!evicted.has_resident_ordered_unremapped_addresses());

        // OutOfOrder and Duplicate projections are rejected.
        for path in ["unordered.lance", "duplicate.lance"] {
            let docs = open_documents(store.clone(), path, cache.as_ref(), None)
                .await
                .unwrap();
            docs.prewarm().await.unwrap();
            assert!(!docs.has_resident_ordered_unremapped_addresses(), "{path}");
        }

        // Sync/batch remappers and Owned/live_docs projections (even rebound without remapper) are rejected.
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::new(),
        });
        let sync: Arc<dyn RowIdRemapper> = remapper.clone();
        let batch: Arc<dyn BatchRowIdRemapper> = remapper;
        for remapping in [
            DocumentRemapping::Sync(sync.clone()),
            DocumentRemapping::Batch(batch),
        ] {
            assert!(
                !ordered
                    .with_store(store.clone(), Some(remapping))
                    .has_resident_ordered_unremapped_addresses()
            );
        }
        let remapped = open_documents(store.clone(), "ordered.lance", cache.as_ref(), Some(sync))
            .await
            .unwrap();
        remapped.prewarm().await.unwrap();
        assert!(
            !remapped
                .with_store(store, None)
                .has_resident_ordered_unremapped_addresses()
        );
    }

    #[test]
    fn shared_address_reservation_table_transitions_and_stale_array_isolation() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

        let table = SharedAddressReservationTable::default();
        let v1 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([1, 2, 3, 4]),
        )));
        let v2 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([5, 6, 7, 8]),
        )));
        let pool1: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let pool2: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16));

        // Fresh table stays lock-free empty.
        assert!(!table.has_entries_flag());
        assert!(table.any_live(&v1).is_none());
        assert!(!table.has_entries_flag());

        // Register reservation for v1 on pool1, then verify reuse_or_register
        // deduplicates a redundant reservation on the same (array, pool).
        let r1_raw = MemoryConsumer::new("test_r1").register(&pool1);
        reserve_bytes(Some(&r1_raw), 256).unwrap();
        let res1 = table.reuse_or_register(&v1, &pool1, Arc::new(r1_raw));
        assert!(table.has_entries_flag());
        assert_eq!(pool1.reserved(), 256);
        assert!(table.any_live(&v1).is_some());

        let r1_dup_raw = MemoryConsumer::new("test_r1_dup").register(&pool1);
        reserve_bytes(Some(&r1_dup_raw), 256).unwrap();
        let res1_reused = table.reuse_or_register(&v1, &pool1, Arc::new(r1_dup_raw));
        assert!(Arc::ptr_eq(&res1, &res1_reused));
        assert_eq!(pool1.reserved(), 256);
        drop(res1_reused);

        // Register reservation for v2 on pool2 concurrently with v1.
        let res2 = table.get_or_reserve(&v2, &pool2, 512).unwrap();
        assert!(table.has_entries_flag());
        assert_eq!(pool2.reserved(), 512);

        // Drop v1's reservation (v1 still held by a preempted reader).
        drop(res1);
        assert_eq!(pool1.reserved(), 0);

        // Stale any_live(&v1) and failing get_or_reserve(&v1, tiny_pool) must NOT
        // clobber v2's live reservation or clear has_entries.
        assert!(table.any_live(&v1).is_none());
        assert!(table.has_entries_flag());
        assert!(table.get_or_reserve(&v1, &tiny_pool, 512).is_err());
        assert!(table.has_entries_flag());
        assert!(table.any_live(&v2).is_some());

        // Second pooled caller on (v2, pool2) reuses res2 without double-charging.
        let res2_again = table.get_or_reserve(&v2, &pool2, 512).unwrap();
        assert!(Arc::ptr_eq(&res2, &res2_again));
        assert_eq!(pool2.reserved(), 512);
        drop(res2_again);

        // Once v2's last reservation drops, any_live prunes dead entries and resets has_entries.
        drop(res2);
        assert_eq!(pool2.reserved(), 0);
        assert!(table.any_live(&v2).is_none());
        assert!(!table.has_entries_flag());

        // Failed get_or_reserve on empty table leaves has_entries == false.
        assert!(table.get_or_reserve(&v2, &tiny_pool, 512).is_err());
        assert!(!table.has_entries_flag());

        // Dropping the array itself while a reservation survives lets prune_dead
        // reclaim the dead entry and clear has_entries on both any_live and a
        // failing get_or_reserve (true -> false error transition).
        let v3 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([9, 10]),
        )));
        let res3 = table.get_or_reserve(&v3, &pool1, 128).unwrap();
        assert!(table.has_entries_flag());
        drop(v3);
        assert!(table.get_or_reserve(&v2, &tiny_pool, 512).is_err());
        assert!(!table.has_entries_flag());
        drop(res3);
        assert_eq!(pool1.reserved(), 0);

        let v4 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([11, 12]),
        )));
        let res4 = table.get_or_reserve(&v4, &pool1, 128).unwrap();
        assert!(table.has_entries_flag());
        drop(v4);
        assert!(table.any_live(&v2).is_none());
        assert!(!table.has_entries_flag());
        drop(res4);
        assert_eq!(pool1.reserved(), 0);
    }

    #[test]
    fn shared_address_reservation_table_concurrent_pooled_and_unpooled_stress() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        use std::sync::Barrier;

        let table = Arc::new(SharedAddressReservationTable::default());
        let shared_addresses = Arc::new(ArcSwapWeak::from(Weak::new()));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));

        // Phase 1: Barrier-synchronized concurrent get_or_reserve charges the pool once.
        let v1 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([1, 2, 3, 4]),
        )));
        shared_addresses.store(Arc::downgrade(&v1));
        let workers = 8usize;
        let start = Barrier::new(workers);
        let check = Barrier::new(workers);
        let reservations: Vec<Arc<MemoryReservation>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let table = table.clone();
                    let pool = pool.clone();
                    let v1 = v1.clone();
                    let start = &start;
                    let check = &check;
                    s.spawn(move || {
                        start.wait();
                        let res = table.get_or_reserve(&v1, &pool, 4096).unwrap();
                        check.wait();
                        assert_eq!(pool.reserved(), 4096);
                        res
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in &reservations[1..] {
            assert!(Arc::ptr_eq(&reservations[0], res));
        }
        drop(reservations);
        assert_eq!(pool.reserved(), 0);
        // Reset table to the lock-free empty state before Phase 2.
        assert!(table.any_live(&v1).is_none());
        assert!(!table.has_entries_flag());

        // Phase 2: Un-barriered concurrent array rotation + raw Release-Acquire
        // visibility + stale-reader isolation. The start barrier fires BEFORE
        // the writer registers and publishes `v_next`, so fresh readers spin on
        // `shared_addresses` and immediately probe `any_live` without any
        // post-publish barrier.
        for _ in 0..64 {
            shared_addresses.store(Arc::downgrade(&v1));
            let v_next = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
                UInt64Array::from_iter_values([10, 20, 30, 40]),
            )));
            let r_raw = MemoryConsumer::new("test_rotate").register(&pool);
            reserve_bytes(Some(&r_raw), 2048).unwrap();
            let start_phase2 = Barrier::new(9);
            let hold_done = Barrier::new(9);
            std::thread::scope(|s| {
                let table_w = table.clone();
                let shared_w = shared_addresses.clone();
                let pool_w = pool.clone();
                let v_next_w = v_next.clone();
                let start_ref = &start_phase2;
                let hold_done_ref = &hold_done;
                s.spawn(move || {
                    start_ref.wait();
                    let chosen = table_w.reuse_or_register(&v_next_w, &pool_w, Arc::new(r_raw));
                    shared_w.store(Arc::downgrade(&v_next_w));
                    hold_done_ref.wait();
                    drop(chosen);
                });

                // 4 stale readers concurrently hammer any_live(&v1) during rotation.
                for _ in 0..4 {
                    let table_r = table.clone();
                    let v1_r = v1.clone();
                    let start_ref = &start_phase2;
                    let hold_done_ref = &hold_done;
                    s.spawn(move || {
                        start_ref.wait();
                        for _ in 0..64 {
                            assert!(table_r.any_live(&v1_r).is_none());
                        }
                        hold_done_ref.wait();
                    });
                }

                // 4 fresh readers race against publication: once `shared_addresses`
                // yields `v_next`, Release-Acquire ordering guarantees `any_live` sees
                // `v_next`'s live reservation despite concurrent stale `any_live(&v1)`.
                for _ in 0..4 {
                    let table_r = table.clone();
                    let shared_r = shared_addresses.clone();
                    let v_next_r = v_next.clone();
                    let start_ref = &start_phase2;
                    let hold_done_ref = &hold_done;
                    s.spawn(move || {
                        start_ref.wait();
                        let observed = loop {
                            if let Some(upgraded) = shared_r.load().upgrade()
                                && Arc::ptr_eq(&upgraded, &v_next_r)
                            {
                                break upgraded;
                            }
                            std::hint::spin_loop();
                        };
                        assert!(table_r.any_live(&observed).is_some());
                        for _ in 0..32 {
                            assert!(table_r.any_live(&observed).is_some());
                        }
                        hold_done_ref.wait();
                    });
                }
            });
            assert_eq!(pool.reserved(), 0);
            assert!(table.any_live(&v_next).is_none());
            assert!(!table.has_entries_flag());
        }
    }

    #[tokio::test]
    async fn projection_resident_and_shared_reservation_table_lifecycle() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let (_directory, store, cache) = eviction_test_store();
        let store: Arc<dyn IndexStore> = store;
        write_documents(
            store.as_ref(),
            "lifecycle.lance",
            UInt64Array::from_iter_values([10, 20, 30]),
            UInt32Array::from_iter_values([2, 3, 5]),
            Some("10"),
        )
        .await;

        let docs = open_documents(store.clone(), "lifecycle.lance", cache.as_ref(), None)
            .await
            .unwrap();
        let rebound = docs.with_store_and_cache(store.clone(), None, Some(cache.as_ref()));

        // 1. Uninitialized state.
        assert!(!docs.projection_resident());
        assert!(!rebound.projection_resident());
        assert!(!docs.shared_address_reservations.has_entries_flag());

        // 2. Unpooled warm load leaves reservation table on the lock-free empty path.
        docs.prewarm().await.unwrap();
        assert!(docs.projection_resident());
        assert!(rebound.projection_resident());
        assert!(docs.has_resident_ordered_unremapped_addresses());
        assert!(!docs.shared_address_reservations.has_entries_flag());
        let unpooled = docs.resident_address_projection().unwrap();
        assert!(!unpooled.has_query_reservation());
        drop(unpooled);

        // 3. Pooled reservation registered on `docs` is visible to `with_store_and_cache` clone.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let (pooled_proj, pooled_res) = docs
            .acquire_resident_address_projection(Some(&pool))
            .unwrap()
            .unwrap();
        assert!(pooled_res.is_some());
        assert!(docs.shared_address_reservations.has_entries_flag());
        assert!(rebound.shared_address_reservations.has_entries_flag());
        let via_rebound = rebound.resident_address_projection().unwrap();
        assert!(via_rebound.has_query_reservation());

        // 4. Held ResidentAddressProjection keeps projection_resident() true after cache.clear()
        //    until all handles drop.
        cache.clear().await;
        assert!(docs.projection_resident());
        assert!(docs.has_resident_ordered_unremapped_addresses());
        drop(via_rebound);
        drop(pooled_proj);
        drop(pooled_res);
        assert_eq!(pool.reserved(), 0);
        assert!(!docs.projection_resident());
        assert!(!docs.has_resident_ordered_unremapped_addresses());

        // 5. Reloading unpooled leaves dead entries flagged until probed.
        //    Verify immediate_visibility early-returns on (!select_all && materialize_selected)
        //    without probing resident_address_projection()/any_live(), then verify probing resets
        //    has_entries_flag to false on both handles.
        let reloaded = docs.address_projection().await.unwrap();
        assert!(docs.projection_resident());
        assert!(!reloaded.has_query_reservation());
        assert!(docs.shared_address_reservations.has_entries_flag());

        let selective_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            10_u64, 30_u64,
        ])));
        let empty_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::new()));
        assert!(
            docs.immediate_visibility(selective_mask.clone(), true)
                .is_none()
        );
        // Still true: early return bypassed resident_address_projection() / any_live().
        assert!(docs.shared_address_reservations.has_entries_flag());
        assert!(matches!(
            docs.immediate_visibility(empty_mask, true),
            Some(DocVisibility::Selected(_))
        ));
        assert!(matches!(
            docs.immediate_visibility(selective_mask, false),
            Some(DocVisibility::Filtered { .. })
        ));
        assert!(!docs.shared_address_reservations.has_entries_flag());
        assert!(!rebound.shared_address_reservations.has_entries_flag());
        drop(reloaded);

        // 6. Owned (remapped) projection stays projection_resident() == true even without cache,
        //    and immediate_visibility(all_rows, true) still returns Selected(live_doc_ids).
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, Some(200)), (30, Some(300))]),
        });
        let owned = open_documents(
            store,
            "lifecycle.lance",
            &LanceCache::no_cache(),
            Some(remapper),
        )
        .await
        .unwrap();
        assert!(!owned.projection_resident());
        let _ = owned.address_projection().await.unwrap();
        assert!(owned.projection_resident());
        assert!(!owned.has_resident_ordered_unremapped_addresses());
        assert!(matches!(
            owned.immediate_visibility(Arc::new(RowAddrMask::all_rows()), true),
            Some(DocVisibility::Selected(_))
        ));
    }

    #[tokio::test]
    async fn compact_row_addresses_variants_overflow_and_zero_reread_fallback() {
        // 1. Empty
        let empty =
            CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(Vec::<u64>::new())));
        assert!(matches!(empty, CompactRowAddresses::Empty));
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.backing_bytes(), 0);

        // 2. SingleRun (0 B heap)
        let n = 8_192usize;
        let single_vals: Vec<u64> = (0..n as u64).map(|i| (3u64 << 32) | i).collect();
        let single = CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(
            single_vals.clone(),
        )));
        assert!(matches!(single, CompactRowAddresses::SingleRun { .. }));
        assert_eq!(single.backing_bytes(), 0);
        for (i, &expected) in single_vals.iter().enumerate() {
            assert_eq!(single.value(i), expected);
        }
        assert_eq!(
            single.slice_u64_window(100, 32).values(),
            &single_vals[100..132]
        );

        // 3. ContiguousRuns (K = 6 parallel-built runs, <= 96 B heap)
        let mut run_vals = Vec::with_capacity(n);
        for run in 0..6u64 {
            let chunk = if run < 5 { n / 6 } else { n - 5 * (n / 6) };
            for i in 0..chunk as u64 {
                run_vals.push(((10 - run) << 32) | (i + 50));
            }
        }
        let runs =
            CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(run_vals.clone())));
        assert!(matches!(runs, CompactRowAddresses::ContiguousRuns { .. }));
        assert_eq!(
            runs.backing_bytes(),
            6 * std::mem::size_of::<ContiguousRun>()
        );
        for (i, &expected) in run_vals.iter().enumerate() {
            assert_eq!(runs.value(i), expected);
        }
        assert_eq!(
            runs.slice_u64_window(1300, 200).values(),
            &run_vals[1300..1500]
        );

        // 4. FragmentOffsets (non-unit stride within 2 fragments -> ~4 B/doc)
        let frag_vals: Vec<u64> = (0..n as u64)
            .map(|i| {
                let frag = if i < (n / 2) as u64 { 1u64 } else { 7u64 };
                (frag << 32) | (i * 3)
            })
            .collect();
        let frags =
            CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(frag_vals.clone())));
        assert!(matches!(frags, CompactRowAddresses::FragmentOffsets { .. }));
        assert_eq!(
            frags.backing_bytes(),
            2 * std::mem::size_of::<FragmentSpan>() + n * std::mem::size_of::<u32>()
        );
        for (i, &expected) in frag_vals.iter().enumerate() {
            assert_eq!(frags.value(i), expected);
        }

        // 5. >MAX_COMPACT_RUNS fragment spans: both builder in-memory fallback and
        //    from_array_compact zero-copy fallback produce exact Raw values.
        let many_n = 10_000usize;
        let many_vals: Vec<u64> = (0..many_n as u64)
            .map(|i| ((i % 5_000) << 32) | (i * 2))
            .collect();
        let arr = Arc::new(UInt64Array::from(many_vals.clone()));
        let from_arr = CompactRowAddresses::from_array_compact(arr.clone());
        match &from_arr {
            CompactRowAddresses::Raw(inner) => assert!(Arc::ptr_eq(inner, &arr)),
            other => panic!("expected zero-copy Raw fallback, got {other:?}"),
        }
        let mut builder = CompactRowAddressesBuilder::new(many_n);
        builder.push_slice(&many_vals);
        let from_builder = builder.finish();
        assert!(matches!(from_builder, CompactRowAddresses::Raw(_)));
        assert_eq!(
            from_builder.backing_bytes(),
            many_n * std::mem::size_of::<u64>()
        );
        for (i, &expected) in many_vals.iter().enumerate() {
            assert_eq!(from_builder.value(i), expected);
        }

        // 6. u32::MAX row-offset boundary & u64::MAX overflow guard
        let mut boundary_vals = vec![
            (1u64 << 32) | u64::from(u32::MAX - 1),
            (1u64 << 32) | u64::from(u32::MAX),
            2u64 << 32,
            u64::MAX - 1,
            u64::MAX,
            0,
        ];
        boundary_vals.extend(1..COMPACT_MIN_DOCS as u64);
        let mut b = CompactRowAddressesBuilder::new(boundary_vals.len());
        b.push_slice(&boundary_vals);
        let boundary = b.finish();
        for (i, &expected) in boundary_vals.iter().enumerate() {
            assert_eq!(boundary.value(i), expected, "mismatch at {i}");
        }

        // 7. can_copy_unchanged works through compact shared_addresses windows
        let (_dir, store, cache) = test_store();
        let path = "compact_copy.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(single_vals.clone()),
            UInt32Array::from(vec![5u32; n]),
            Some(&(5 * n as u64).to_string()),
        )
        .await;
        let docs = open_documents(store, path, cache.as_ref(), None)
            .await
            .unwrap();
        docs.prewarm().await.unwrap();
        let upgraded = docs.address_buffer_handle().upgrade().unwrap();
        assert!(matches!(
            upgraded.as_ref(),
            CompactRowAddresses::SingleRun { .. }
        ));
        assert!(
            docs.can_copy_unchanged(Some(&OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::from_iter([3]),
                to_remove: RoaringBitmap::from_iter([99]),
            }))
            .await
            .unwrap()
        );
        assert!(
            !docs
                .can_copy_unchanged(Some(&OldIndexDataFilter::Fragments {
                    to_keep: RoaringBitmap::from_iter([99]),
                    to_remove: RoaringBitmap::from_iter([3]),
                }))
                .await
                .unwrap()
        );
    }

    #[test]
    fn doc_lengths_exact_parity_and_compact_ceilings_v3_and_v2() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let n = 4_096usize;
        // Gate 1 R2 boundary lengths: 2303 has first residual == 255, 4096 has residual == 0.
        let boundary_lengths = [
            0u32,
            1,
            7,
            8,
            2_302,
            2_303,
            3_839,
            3_840,
            4_095,
            4_096,
            65_535,
            65_536,
            1_048_575,
            1_048_576,
            u32::MAX,
        ];
        assert_eq!(
            2_303 - dequantize_doc_length(quantize_doc_length(2_303)),
            255
        );
        assert_eq!(4_096 - dequantize_doc_length(quantize_doc_length(4_096)), 0);

        // 1. V3 ExactFromNorms (all <= 7 or exact bucket floor 4096 -> 1.0 B/doc)
        let exact_vals: Vec<u32> = (0..n)
            .map(|i| if i % 10 == 0 { 4_096 } else { (i % 8) as u32 })
            .collect();
        let exact_sum: u64 = exact_vals.iter().map(|&v| u64::from(v)).sum();
        let v3_exact =
            DocLengths::try_new_compact(&exact_vals, n, Some(exact_sum), true, "v3_exact").unwrap();
        assert!(matches!(v3_exact.values, ExactDocLengths::ExactFromNorms));
        assert!(v3_exact.scoring_ready());
        assert_eq!(
            v3_exact.deep_size_of() - std::mem::size_of::<DocLengths>(),
            n
        );
        for (i, &expected) in exact_vals.iter().enumerate() {
            assert_eq!(v3_exact.exact(DocId::new(i as u32)), expected);
            assert_eq!(
                v3_exact.scoring(DocId::new(i as u32)),
                dequantize_doc_length(quantize_doc_length(expected))
            );
        }

        // 2. V3 NormResidualU8 with boundary exceptions (2303, 4095, u32::MAX)
        let mut res8_vals: Vec<u32> = (0..n).map(|i| (i % 500) as u32).collect();
        for (i, &b) in boundary_lengths.iter().enumerate() {
            res8_vals[i] = b;
        }
        let res8_sum: u64 = res8_vals.iter().map(|&v| u64::from(v)).sum();
        let v3_res8 = Arc::new(
            DocLengths::try_new_compact(&res8_vals, n, Some(res8_sum), true, "v3_res8").unwrap(),
        );
        assert!(matches!(
            v3_res8.values,
            ExactDocLengths::NormResidualU8 { .. }
        ));
        assert!(v3_res8.scoring_ready());
        assert!(v3_res8.deep_size_of() < 3 * n);
        for (i, &expected) in res8_vals.iter().enumerate() {
            assert_eq!(
                v3_res8.exact(DocId::new(i as u32)),
                expected,
                "v3_res8 mismatch at doc {i}"
            );
            assert_eq!(
                v3_res8.scoring_norms().unwrap()[i],
                quantize_doc_length(expected)
            );
        }
        // pin_for_search registers compact backing bytes (< 5N)
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let pinned = v3_res8.pin_for_search(Some(&mem)).unwrap();
        assert!(pool.reserved() > 0 && pool.reserved() < 3 * n);
        drop(pinned);
        assert_eq!(pool.reserved(), 0);

        // 3. V3 NormResidualU16 (many residual >= 255 docs, all <= 1_048_575)
        let res16_vals: Vec<u32> = (0..n).map(|i| 10_000 + (i as u32 * 37) % 500_000).collect();
        let res16_sum: u64 = res16_vals.iter().map(|&v| u64::from(v)).sum();
        let v3_res16 =
            DocLengths::try_new_compact(&res16_vals, n, Some(res16_sum), true, "v3_res16").unwrap();
        assert!(matches!(
            v3_res16.values,
            ExactDocLengths::NormResidualU16(_)
        ));
        assert_eq!(
            v3_res16.deep_size_of() - std::mem::size_of::<DocLengths>(),
            3 * n
        );
        for (i, &expected) in res16_vals.iter().enumerate() {
            assert_eq!(v3_res16.exact(DocId::new(i as u32)), expected);
        }

        // 4. V3 U32 fallback (many docs with residual > u16::MAX)
        let res32_vals: Vec<u32> = (0..n).map(|i| 2_000_000 + (i as u32 * 13)).collect();
        let res32_sum: u64 = res32_vals.iter().map(|&v| u64::from(v)).sum();
        let v3_res32 =
            DocLengths::try_new_compact(&res32_vals, n, Some(res32_sum), true, "v3_res32").unwrap();
        assert!(matches!(v3_res32.values, ExactDocLengths::U32(_)));
        for (i, &expected) in res32_vals.iter().enumerate() {
            assert_eq!(v3_res32.exact(DocId::new(i as u32)), expected);
        }

        // 5. V2 U8, U16, U32
        let v2_u8_vals: Vec<u32> = (0..n).map(|i| (i % 256) as u32).collect();
        let v2_u8 = DocLengths::try_new_compact(&v2_u8_vals, n, None, false, "v2_u8").unwrap();
        assert!(matches!(v2_u8.values, ExactDocLengths::U8(_)));
        assert_eq!(v2_u8.deep_size_of() - std::mem::size_of::<DocLengths>(), n);
        assert_eq!(v2_u8.exact(DocId::new(255)), 255);

        let v2_u16_vals: Vec<u32> = (0..n).map(|i| (i * 15) as u32).collect();
        let v2_u16 = DocLengths::try_new_compact(&v2_u16_vals, n, None, false, "v2_u16").unwrap();
        assert!(matches!(v2_u16.values, ExactDocLengths::U16(_)));
        assert_eq!(
            v2_u16.deep_size_of() - std::mem::size_of::<DocLengths>(),
            2 * n
        );
        assert_eq!(v2_u16.exact(DocId::new(4000)), 60_000);

        let mut v2_u32_vals = v2_u16_vals;
        v2_u32_vals[10] = 100_000;
        let v2_u32 = DocLengths::try_new_compact(&v2_u32_vals, n, None, false, "v2_u32").unwrap();
        assert!(matches!(v2_u32.values, ExactDocLengths::U32(_)));
        assert_eq!(v2_u32.exact(DocId::new(10)), 100_000);
    }

    #[test]
    fn address_doc_id_lookup_all_five_variants_parity() {
        let make_proj = |addrs: Vec<u64>, live: Option<RoaringBitmap>| {
            let proj = Arc::new(VersionAddressProjection {
                addresses: test_owned_addresses(addrs),
                live_docs: live.map(Arc::new),
                doc_ids_by_address: OnceCell::new(),
                live_address_hull: OnceCell::new(),
                monotonic_runs: std::sync::OnceLock::new(),
                ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
                materialized_candidate_cost: AtomicUsize::new(0),
                ordered_validation_visited_docs: AtomicUsize::new(0),
            });
            proj.resident(None).unwrap()
        };

        let verify_against_oracle = |proj: &ResidentAddressProjection,
                                     lookup: &AddressDocIdLookup,
                                     lens: &Arc<DocLengths>| {
            let mut oracle: HashMap<u64, Vec<u32>> = HashMap::new();
            for doc_id in 0..proj.len() as u32 {
                if let Some(addr) = proj.address(DocId::new(doc_id)) {
                    oracle.entry(addr).or_default().push(doc_id);
                }
            }
            let keyed = AddressKeyedDocuments(AddressKeyedSource::Modern {
                projection: proj.clone(),
                doc_ids_by_address: Arc::new(AddressDocIdLookup::build(proj)),
                lengths: lens.clone(),
                strictly_ascending: false,
            });
            let expected_bounds = if oracle.is_empty() {
                (1, 0)
            } else {
                (*oracle.keys().min().unwrap(), *oracle.keys().max().unwrap())
            };
            assert_eq!(lookup.address_bounds(proj), expected_bounds);
            assert_eq!(keyed.address_bounds(), Some(expected_bounds));
            assert_eq!(lookup.num_distinct_rows(proj), oracle.len());
            assert_eq!(keyed.num_distinct_rows(), oracle.len());

            for (&addr, expected_docs) in &oracle {
                let got_docs: Vec<u32> = lookup.doc_ids_at(proj, addr).collect();
                assert_eq!(&got_docs, expected_docs);
                let expected_len: u64 = expected_docs
                    .iter()
                    .map(|&d| u64::from(lens.exact(DocId::new(d))))
                    .sum();
                assert_eq!(keyed.doc_length_at(addr), expected_len);
            }
            // Non-existent address
            assert_eq!(keyed.doc_length_at(999_999_999), 0);
            assert_eq!(lookup.doc_ids_at(proj, 999_999_999).count(), 0);

            // Range query via matching_doc_ids
            let sample_addrs: Vec<u64> = oracle.keys().copied().step_by(7).collect();
            let tree: RowAddrTreeMap = sample_addrs.iter().copied().collect();
            let expected_bitmap: RoaringBitmap = sample_addrs
                .iter()
                .flat_map(|a| oracle[a].iter().copied())
                .collect();
            assert_eq!(lookup.matching_doc_ids(proj, &tree), expected_bitmap);

            // Duplicate detection via matching_sorted_addresses
            for (&addr, expected_docs) in &oracle {
                if expected_docs.len() > 1 {
                    let err = lookup.matching_sorted_addresses(proj, &[addr]).unwrap_err();
                    assert_eq!(
                        err,
                        RowAddressProjectionOrderError::Duplicate {
                            first_doc_id: DocId::new(expected_docs[0]),
                            duplicate_doc_id: DocId::new(expected_docs[1]),
                            address: RowAddress::new_from_u64(addr),
                        }
                    );
                } else {
                    let got = lookup.matching_sorted_addresses(proj, &[addr]).unwrap();
                    assert_eq!(got, RoaringBitmap::from_iter(expected_docs.iter().copied()));
                }
            }
        };

        let n = 512usize;
        let lens = Arc::new(
            DocLengths::try_new(
                ScalarBuffer::from((0..n as u32).map(|i| (i % 50) + 1).collect::<Vec<_>>()),
                n,
                None,
                false,
                "lookup_test",
            )
            .unwrap(),
        );

        // 1. Identity (dense non-decreasing with duplicate list elements)
        let mut id_addrs: Vec<u64> = (0..n as u64).map(|i| (1u64 << 32) | (i * 2)).collect();
        id_addrs[10] = id_addrs[9];
        let proj = make_proj(id_addrs, None);
        let lookup = AddressDocIdLookup::build(&proj);
        assert!(matches!(lookup, AddressDocIdLookup::Identity));
        assert_eq!(
            lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>(),
            0
        );
        verify_against_oracle(&proj, &lookup, &lens);

        // 2. MonotonicLive (sparse live_docs, both monotonic and non-monotonic dead-slot fills) & all-dead
        let live: RoaringBitmap = (0..n as u32).filter(|i| i % 5 != 0).collect();
        let proj = make_proj(
            (0..n as u64).map(|i| (2u64 << 32) | (i * 3)).collect(),
            Some(live),
        );
        let lookup = AddressDocIdLookup::build(&proj);
        assert!(matches!(
            lookup,
            AddressDocIdLookup::MonotonicLive(Some(run)) if run.all_slots_monotonic && !run.all_live
        ));
        assert_eq!(
            lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>(),
            0
        );
        verify_against_oracle(&proj, &lookup, &lens);

        // Non-monotonic dead slots (simulating dense FRI compaction with 2+ consecutive dead slots):
        // live slots stay ascending while dead slots have higher fill addresses.
        let mut non_mono_dead: Vec<u64> = (0..n as u64).map(|i| (2u64 << 32) | (i * 3)).collect();
        let live_dense_gap: RoaringBitmap = (0..n as u32)
            .filter(|i| !(i % 20 == 5 || i % 20 == 6))
            .collect();
        for (i, slot) in non_mono_dead.iter_mut().enumerate() {
            if !live_dense_gap.contains(i as u32) {
                *slot = (2u64 << 32) | ((i as u64) * 3 + 10_000);
            }
        }
        // Include a live duplicate across a dead gap to exercise duplicate scanning in Branch B.
        non_mono_dead[14] = non_mono_dead[12];
        let mut live_with_dup = live_dense_gap;
        live_with_dup.remove(13);
        let proj_non_mono = make_proj(non_mono_dead, Some(live_with_dup));
        let lookup_non_mono = AddressDocIdLookup::build(&proj_non_mono);
        assert!(matches!(
            lookup_non_mono,
            AddressDocIdLookup::MonotonicLive(Some(run)) if !run.all_slots_monotonic && !run.all_live
        ));
        verify_against_oracle(&proj_non_mono, &lookup_non_mono, &lens);

        let all_dead = make_proj(vec![10; n], Some(RoaringBitmap::new()));
        let dead_lookup = AddressDocIdLookup::build(&all_dead);
        assert!(matches!(
            dead_lookup,
            AddressDocIdLookup::MonotonicLive(None)
        ));
        verify_against_oracle(&all_dead, &dead_lookup, &lens);

        // 3. DisjointRuns (4 out-of-order disjoint runs)
        let mut disj = Vec::with_capacity(n);
        for &frag in &[4u64, 3, 2, 1] {
            for i in 0..(n / 4) as u64 {
                disj.push((frag << 32) | i);
            }
        }
        let proj = make_proj(disj, None);
        let lookup = AddressDocIdLookup::build(&proj);
        assert!(matches!(lookup, AddressDocIdLookup::DisjointRuns(ref r) if r.len() == 4));
        verify_against_oracle(&proj, &lookup, &lens);

        // 4. OverlappingRuns (K = 6 parallel-built interleaved runs with cross-run duplicate!)
        let mut ov = Vec::with_capacity(n);
        for run in 0..6u64 {
            let chunk = if run < 5 { n / 6 } else { n - 5 * (n / 6) };
            for i in 0..chunk as u64 {
                let offset = if i == 5 && (run == 1 || run == 4) {
                    50 // monotonic cross-run duplicate (40+run < 50 < 60+run)
                } else {
                    i * 10 + run
                };
                ov.push((1u64 << 32) | offset);
            }
        }
        let live_ov: RoaringBitmap = (0..n as u32).filter(|i| i % 11 != 0).collect();
        let proj = make_proj(ov, Some(live_ov));
        let lookup = AddressDocIdLookup::build(&proj);
        assert!(matches!(lookup, AddressDocIdLookup::OverlappingRuns(ref r) if r.len() == 6));
        assert!(
            lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>()
                <= MAX_OVERLAPPING_LOOKUP_RUNS * std::mem::size_of::<AddressLookupRun>()
        );
        verify_against_oracle(&proj, &lookup, &lens);

        // 5. Sorted fallback (descending -> >16 runs)
        let desc: Vec<u64> = (0..n as u64).rev().collect();
        let proj = make_proj(desc, None);
        let lookup = AddressDocIdLookup::build(&proj);
        assert!(matches!(lookup, AddressDocIdLookup::Sorted(_)));
        verify_against_oracle(&proj, &lookup, &lens);
    }

    #[tokio::test]
    async fn fri_prewarm_recovery_and_demand_never_insert_doc_row_ids_and_preserve_unremapped() {
        let (_dir, store, cache) = eviction_test_store();
        let store: Arc<dyn IndexStore> = store;
        let path = "fri_docs.lance";
        let n = 4_096usize;
        let raw_addrs: Vec<u64> = (0..n as u64).map(|i| (1u64 << 32) | i).collect();
        let raw_lens: Vec<u32> = (0..n as u32).map(|i| (i % 300) + 1).collect();
        let total_tokens: u64 = raw_lens.iter().map(|&v| u64::from(v)).sum();
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(raw_addrs.clone()),
            UInt32Array::from(raw_lens),
            Some(&total_tokens.to_string()),
        )
        .await;

        // 5% deleted uncompacted FRI (slot 0 live -> SingleRun 0 B; slot 0 dead -> 2-run ContiguousRuns 32 B)
        let deleted_mapping: HashMap<u64, Option<u64>> = (0..n as u64)
            .filter(|i| i % 20 == 1)
            .map(|i| ((1u64 << 32) | i, None))
            .collect();
        let remapper = Arc::new(TestRemapper {
            mapping: deleted_mapping,
        });
        let make_phys = |remapping: Option<DocumentRemapping>, store_arg: Arc<dyn IndexStore>| {
            PartitionDocuments::from_physical(
                store_arg,
                path.to_owned(),
                0,
                WeakLanceCache::from(cache.as_ref()),
                Uuid::new_v4(),
                n,
                0,
                Some(total_tokens),
                true,
                ROW_ID,
                remapping,
                None,
            )
        };

        // (a) Sync remapped prewarm: Owned SingleRun (0 B), MonotonicLive (0 B), DocRowIdsKey absent!
        let docs_sync = make_phys(
            Some(DocumentRemapping::Sync(remapper.clone())),
            store.clone(),
        );
        docs_sync.prewarm().await.unwrap();
        assert!(docs_sync.query_ready());
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_none(),
            "remapped prewarm must never insert DocRowIdsKey"
        );
        let proj = docs_sync.current_projection().unwrap();
        match &proj.addresses {
            AddressValues::Owned(addrs) => {
                assert!(matches!(
                    addrs.as_ref(),
                    CompactRowAddresses::SingleRun { .. }
                ));
                assert_eq!(addrs.backing_bytes(), 0);
                // Verify exact DeepSizeOf without double-counting CompactRowAddresses header.
                assert_eq!(
                    proj.addresses.deep_size_of(),
                    std::mem::size_of::<AddressValues>()
                        + std::mem::size_of::<CompactRowAddresses>()
                );
            }
            other => panic!("expected Owned SingleRun, got {other:?}"),
        }
        // Drop strong handle BEFORE clearing cache so partial-residency recovery
        // below genuinely evicts and reconstructs the projection.
        drop(proj);

        // Also check slot-0-dead FRI stays tiny (ContiguousRuns <= 32 B) and omits DocRowIdsKey.
        let dead_zero_remapper = Arc::new(TestRemapper {
            mapping: HashMap::from([(1u64 << 32, None), ((1u64 << 32) | 20, None)]),
        });
        let docs_dead0 = make_phys(
            Some(DocumentRemapping::Sync(dead_zero_remapper)),
            store.clone(),
        );
        docs_dead0.prewarm().await.unwrap();
        match &docs_dead0.current_projection().unwrap().addresses {
            AddressValues::Owned(addrs) => {
                assert!(addrs.backing_bytes() <= 2 * std::mem::size_of::<ContiguousRun>());
            }
            other => panic!("expected Owned compact projection, got {other:?}"),
        }
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_none()
        );

        // (b) Partial-residency recovery: lengths resident, projection genuinely evicted
        //     -> prewarm reconstructs projection without inserting DocRowIdsKey!
        let saved_lengths = cache
            .get_resident_with_key(&DocLengthsKey { partition_id: 0 })
            .await
            .unwrap();
        cache.clear().await;
        assert!(
            docs_sync.current_projection().is_none(),
            "projection must be genuinely evicted before testing recovery"
        );
        cache
            .insert_with_key(&DocLengthsKey { partition_id: 0 }, saved_lengths)
            .await;
        docs_sync.prewarm().await.unwrap();
        assert!(docs_sync.query_ready());
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_none(),
            "partial-residency recovery must never insert DocRowIdsKey"
        );

        // (c) Batch remapped demand load: never inserts DocRowIdsKey!
        cache.clear().await;
        let docs_batch = make_phys(
            Some(DocumentRemapping::Batch(remapper.clone())),
            store.clone(),
        );
        let resident = docs_batch.address_projection().await.unwrap();
        assert_eq!(resident.address(DocId::new(0)), Some(1u64 << 32));
        assert_eq!(resident.address(DocId::new(1)), None);
        assert_eq!(resident.address(DocId::new(2)), Some((1u64 << 32) | 2));
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_none(),
            "demand remapping must never insert DocRowIdsKey"
        );

        // (d) Pre-existing DocRowIdsKey belonging to an unremapped mapping is reused with 0 I/O
        //     and preserved in cache (both physical-cache and direct-loader `use_physical_cache=false`).
        cache.clear().await;
        let unremapped = make_phys(None, store.clone());
        unremapped.prewarm().await.unwrap();
        let cached_raw = cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .unwrap();
        // Verify CachedDocRowIds exact Moka DeepSizeOf without double-counting CompactRowAddresses header.
        assert_eq!(
            cached_raw.as_ref().deep_size_of(),
            std::mem::size_of::<CachedDocRowIds>()
                + std::mem::size_of::<CompactRowAddresses>()
                + cached_raw.row_ids.backing_bytes()
        );
        assert_eq!(
            AddressValues::Shared { len: n }.deep_size_of(),
            std::mem::size_of::<AddressValues>()
        );
        let (counting, counts) = counted_store(store.clone(), path);
        let remapped_reuse = make_phys(Some(DocumentRemapping::Sync(remapper.clone())), counting);
        remapped_reuse.prewarm().await.unwrap();
        assert_eq!(
            counts.address_rows.load(Ordering::Relaxed),
            0,
            "physical-cache remapped prewarm should reuse already-resident DocRowIdsKey with 0 address reads"
        );
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some(),
            "unremapped mapping's DocRowIdsKey must be preserved"
        );

        // (e) Direct-loader (`use_physical_cache=false`, as in `InvertedIndex::load`) FRI prewarm
        //     also reuses resident `DocRowIdsKey` with 0 address reads while reading lengths only.
        let (direct_counting, direct_counts) = counted_store(store.clone(), path);
        let direct_remapped = open_documents(
            direct_counting,
            path,
            cache.as_ref(),
            Some(remapper.clone()),
        )
        .await
        .unwrap();
        direct_remapped.prewarm().await.unwrap();
        assert!(direct_remapped.query_ready());
        assert_eq!(
            direct_counts.address_rows.load(Ordering::Relaxed),
            0,
            "direct-loader remapped prewarm must reuse resident DocRowIdsKey with 0 address reads"
        );
        assert_eq!(
            direct_counts.length_rows.load(Ordering::Relaxed),
            n,
            "direct-loader remapped prewarm should read only NUM_TOKEN_COL"
        );
        let direct_proj = direct_remapped.address_projection().await.unwrap();
        assert_eq!(direct_proj.address(DocId::new(0)), Some(1u64 << 32));
        assert_eq!(direct_proj.address(DocId::new(1)), None);
        assert_eq!(direct_proj.address(DocId::new(2)), Some((1u64 << 32) | 2));
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some(),
            "direct-loader remapped prewarm must preserve resident DocRowIdsKey"
        );
    }

    #[tokio::test]
    async fn multi_window_prewarm_falls_back_in_memory_without_rereading() {
        let (_dir, store, _small_cache) = eviction_test_store();
        let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
        let store: Arc<dyn IndexStore> = store;
        let path = "multi_window_fallback.lance";
        let n = DOC_READ_WINDOW_ROWS + 256;
        // First window fits in FragmentOffsets (single fragment, non-contiguous offsets);
        // second window triggers >MAX_COMPACT_RUNS fragment switches forcing FragmentOffsets -> Raw
        // in-memory fallback with zero second read!
        let mut addrs = Vec::with_capacity(n);
        for i in 0..DOC_READ_WINDOW_ROWS {
            addrs.push((1u64 << 32) | ((i as u64) * 2));
        }
        // Alternate fragments in the tail so total fragment spans exceed MAX_COMPACT_RUNS?
        // Put 5,000 alternating fragment switches right across the window boundary so
        // Window 1 already holds FragmentOffsets and Window 2 overflows MAX_COMPACT_RUNS.
        let switch_start = DOC_READ_WINDOW_ROWS - 4_000;
        for (k, slot) in addrs.iter_mut().enumerate().skip(switch_start) {
            let frag = if k % 2 == 0 { 2u64 } else { 3u64 };
            *slot = (frag << 32) | (k as u64);
        }
        for i in DOC_READ_WINDOW_ROWS..n {
            let frag = if i % 2 == 0 { 2u64 } else { 3u64 };
            addrs.push((frag << 32) | (i as u64));
        }
        let lens = vec![12u32; n];
        let total_tokens = 12 * n as u64;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(addrs.clone()),
            UInt32Array::from(lens),
            Some(&total_tokens.to_string()),
        )
        .await;

        let (counting, counts) = counted_store(store, path);
        let docs = PartitionDocuments::from_physical(
            counting,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            Uuid::new_v4(),
            n,
            0,
            Some(total_tokens),
            true,
            ROW_ID,
            None,
            None,
        );
        docs.prewarm().await.unwrap();
        assert_eq!(
            counts.range_calls.load(Ordering::Relaxed),
            2,
            "multi-window prewarm should read exactly two windows"
        );
        assert_eq!(
            counts.address_rows.load(Ordering::Relaxed),
            n,
            "multi-window FragmentOffsets -> Raw fallback must read each row exactly once"
        );
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), n);
        let resident = docs.address_projection().await.unwrap();
        assert!(matches!(
            docs.address_buffer_handle().upgrade().unwrap().as_ref(),
            CompactRowAddresses::Raw(_)
        ));
        for &idx in &[
            0usize,
            1,
            switch_start,
            DOC_READ_WINDOW_ROWS - 1,
            DOC_READ_WINDOW_ROWS,
            n - 1,
        ] {
            assert_eq!(resident.address(DocId::new(idx as u32)), Some(addrs[idx]));
        }
    }

    #[tokio::test]
    async fn warm_compact_shared_vs_owned_and_cold_pooled_reservations() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let (_dir, store, cache) = eviction_test_store();
        let store: Arc<dyn IndexStore> = store;
        let n = 8_192usize;

        // 1. Contiguous unremapped partition -> prewarmed SingleRun (0 B warm pin),
        //    cold pooled exact 8N budget succeeds without overrun.
        let single_addrs: Vec<u64> = (0..n as u64).map(|i| (4u64 << 32) | i).collect();
        let lens = UInt32Array::from(vec![10u32; n]);
        write_documents(
            store.as_ref(),
            "single.lance",
            UInt64Array::from(single_addrs),
            lens.clone(),
            Some(&(10 * n as u64).to_string()),
        )
        .await;
        let docs = open_documents(store.clone(), "single.lance", cache.as_ref(), None)
            .await
            .unwrap();
        let exact_8n_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
        {
            let (cold_proj, cold_res) = docs
                .address_projection_for_search(Some(&exact_8n_pool), None)
                .await
                .unwrap();
            assert!(cold_res.is_some());
            assert_eq!(exact_8n_pool.reserved(), n * 8);
            assert!(cold_proj.has_query_reservation());
            let upgraded = docs.address_buffer_handle().upgrade().unwrap();
            assert!(matches!(upgraded.as_ref(), CompactRowAddresses::Raw(_)));
        }
        assert_eq!(exact_8n_pool.reserved(), 0);

        // Clear cache and prewarm unpooled -> compacts to SingleRun (0 B backing_bytes).
        cache.clear().await;
        docs.prewarm().await.unwrap();
        let warm_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        {
            let (warm_proj, warm_res) = docs
                .acquire_resident_address_projection(Some(&warm_pool))
                .unwrap()
                .unwrap();
            assert!(warm_res.is_some());
            assert!(warm_proj.has_query_reservation());
            assert_eq!(warm_pool.reserved(), 0);
        }

        // 2. FragmentOffsets unremapped partition -> warm pin charges exact backing_bytes (< 8N)
        //    and distinct pools charge independently.
        let frag_addrs: Vec<u64> = (0..n as u64).map(|i| (5u64 << 32) | (i * 3)).collect();
        write_documents(
            store.as_ref(),
            "frags.lance",
            UInt64Array::from(frag_addrs),
            lens,
            Some(&(10 * n as u64).to_string()),
        )
        .await;
        let frag_docs = open_documents(store.clone(), "frags.lance", cache.as_ref(), None)
            .await
            .unwrap();
        frag_docs.prewarm().await.unwrap();
        let expected_backing = frag_docs
            .address_buffer_handle()
            .upgrade()
            .unwrap()
            .backing_bytes();
        assert!(expected_backing > 0 && expected_backing < n * 5);
        let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
        let pool_b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
        {
            let (_pa, _ra) = frag_docs
                .acquire_resident_address_projection(Some(&pool_a))
                .unwrap()
                .unwrap();
            let (_pb, _rb) = frag_docs
                .acquire_resident_address_projection(Some(&pool_b))
                .unwrap()
                .unwrap();
            assert_eq!(pool_a.reserved(), expected_backing);
            assert_eq!(pool_b.reserved(), expected_backing);
        }
        assert_eq!(pool_a.reserved(), 0);
        assert_eq!(pool_b.reserved(), 0);

        // 3. Warm Owned remapped projection preserves 0-byte None reservation contract.
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::new(),
        });
        let owned_docs = open_documents(
            store.clone(),
            "single.lance",
            cache.as_ref(),
            Some(remapper.clone()),
        )
        .await
        .unwrap();
        owned_docs.prewarm().await.unwrap();
        let (owned_proj, owned_res) = owned_docs
            .acquire_resident_address_projection(Some(&pool_a))
            .unwrap()
            .unwrap();
        assert!(owned_res.is_none());
        assert!(owned_proj.has_query_reservation());
        assert_eq!(pool_a.reserved(), 0);

        // 4. Cold pooled batch remapping reusing cached `Raw` and cached `FragmentOffsets`
        //    `DocRowIdsKey` fits within `address_projection_decode_bytes()` with 0 address I/O.
        let raw_arr = Arc::new(UInt64Array::from(
            (0..n as u64)
                .map(|i| (5u64 << 32) | (i * 3))
                .collect::<Vec<_>>(),
        ));
        let compact_frag = CompactRowAddresses::from_array_compact(raw_arr.clone());
        assert!(matches!(
            compact_frag,
            CompactRowAddresses::FragmentOffsets { .. }
        ));
        let compact_chunk_cap = BATCH_REMAP_CHUNK_SIZE.min((n * 3 / 8).max(1));
        assert!(
            compact_frag.backing_bytes() + compact_chunk_cap * std::mem::size_of::<u64>()
                <= n * std::mem::size_of::<u64>(),
            "compact input + batch chunk scratch must fit inside the 8N raw allowance"
        );
        for (label, cached_addrs) in [
            ("raw", CompactRowAddresses::from_raw_array(raw_arr)),
            ("fragment_offsets", compact_frag),
        ] {
            cache.clear().await;
            cache
                .insert_with_key(
                    &DocRowIdsKey { partition_id: 0 },
                    Arc::new(CachedDocRowIds {
                        row_ids: Arc::new(cached_addrs),
                    }),
                )
                .await;
            let (counting, counts) = counted_store(store.clone(), "frags.lance");
            let batch_docs = PartitionDocuments::from_physical(
                counting,
                "frags.lance".to_owned(),
                0,
                WeakLanceCache::from(cache.as_ref()),
                Uuid::new_v4(),
                n,
                0,
                Some(10 * n as u64),
                true,
                ROW_ID,
                Some(DocumentRemapping::Batch(remapper.clone())),
                None,
            );
            let exact_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
                batch_docs.address_projection_decode_bytes(),
            ));
            let (proj, res) = batch_docs
                .address_projection_for_search(Some(&exact_pool), None)
                .await
                .unwrap();
            assert!(
                res.is_none(),
                "{label}: Owned projection releases reservation"
            );
            assert_eq!(exact_pool.reserved(), 0);
            assert_eq!(
                counts.address_rows.load(Ordering::Relaxed),
                0,
                "{label}: cold pooled batch remap should reuse resident DocRowIdsKey with 0 I/O"
            );
            assert_eq!(proj.address(DocId::new(0)), Some(5u64 << 32));
            assert_eq!(proj.address(DocId::new(1)), Some((5u64 << 32) | 3));
        }
    }
}

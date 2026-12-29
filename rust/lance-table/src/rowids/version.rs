// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Row version tracking for cross-version diff functionality
//!
//! This module provides data structures and functionality to track the latest
//! update version for each row in a Lance dataset, enabling efficient
//! cross-version diff operations.

use std::collections::HashMap;
use std::{ops::Range, sync::Arc};

use lance_core::Error;
use lance_core::Result;
use lance_core::deepsize::DeepSizeOf;
use prost::Message;
use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};

use crate::format::{Fragment, pb};
use crate::rowids::segment::U64Segment;
use crate::rowids::{RowIdSequence, read_row_ids};

/// Default row version when a fragment has no recorded `created_at` or
/// `last_updated_at` metadata.
pub const DEFAULT_ROW_VERSION: u64 = 1;

/// One fragment's row lineage sequences that live outside the manifest, read
/// ahead of a commit by the caller.
///
/// Building a manifest is synchronous and has no object store, so it cannot
/// read a sequence spilled to a data file column (`RowIdMeta::Column`,
/// `RowDatasetVersionMeta::Column`). A caller that can do IO loads them first
/// and hands them over in [`ManifestBuildConfig`](crate::format::ManifestBuildConfig).
/// Only the spilled sequences need to be present; inline ones are decoded on
/// the spot.
#[derive(Debug, Clone, Default)]
pub struct LoadedRowLineage {
    pub row_ids: Option<Arc<RowIdSequence>>,
    pub created_at: Option<Arc<RowDatasetVersionSequence>>,
    pub last_updated_at: Option<Arc<RowDatasetVersionSequence>>,
}

/// [`LoadedRowLineage`] per fragment id.
pub type SpilledRowLineage = HashMap<u64, LoadedRowLineage>;

/// A run of identical versions over a contiguous span of row positions.
///
/// Span is expressed as a U64Segment over row offsets (0..N within a fragment),
/// not over row IDs. This keeps the encoding aligned with RowIdSequence order
/// and enables zipped iteration without building a map.
#[derive(Debug, Clone, PartialEq, Eq, DeepSizeOf)]
pub struct RowDatasetVersionRun {
    pub span: U64Segment,
    pub version: u64,
}

impl RowDatasetVersionRun {
    /// Number of rows covered by this run.
    pub fn len(&self) -> usize {
        self.span.len()
    }

    /// Whether this run covers no rows.
    pub fn is_empty(&self) -> bool {
        self.span.is_empty()
    }

    /// The version value of this run.
    pub fn version(&self) -> u64 {
        self.version
    }
}

/// Sequence of dataset versions
///
/// Stores version runs aligned to the positional order of RowIdSequence.
/// Provides sequential iterators and optional lightweight indexing for
/// efficient random access.
#[derive(Debug, Clone, PartialEq, Eq, DeepSizeOf, Default)]
pub struct RowDatasetVersionSequence {
    pub runs: Vec<RowDatasetVersionRun>,
}

/// A reusable cursor for reading ranges from a version sequence in one pass.
///
/// The cursor caches the current run length. Readers normally request adjacent
/// batches, so this avoids rebuilding all run offsets and rescanning the run
/// prefix for every batch. A backwards selection lazily builds a run-offset
/// index. Once built, non-adjacent selections use it in either direction.
#[derive(Debug, Default)]
pub(crate) struct RowDatasetVersionCursor {
    run_index: usize,
    offset_in_run: usize,
    position: usize,
    run_len: Option<usize>,
    run_offsets: Option<Vec<usize>>,
    indexed_total_len: usize,
    #[cfg(test)]
    indexed_seek_count: usize,
}

impl RowDatasetVersionCursor {
    fn seek_indexed(
        &mut self,
        sequence: &RowDatasetVersionSequence,
        position: usize,
    ) -> Result<()> {
        if self.run_offsets.is_none() {
            let mut total_len = 0;
            let run_offsets = sequence
                .runs
                .iter()
                .map(|run| {
                    let offset = total_len;
                    total_len += run.len();
                    offset
                })
                .collect();
            self.run_offsets = Some(run_offsets);
            self.indexed_total_len = total_len;
        }

        if position >= self.indexed_total_len {
            return Err(Error::internal(format!(
                "version column position {} out of range (total_len={})",
                position, self.indexed_total_len
            )));
        }

        let run_offsets = self.run_offsets.as_ref().unwrap();
        let mut run_index = match run_offsets.binary_search(&position) {
            Ok(run_index) => run_index,
            Err(run_index) => run_index - 1,
        };
        while run_index + 1 < run_offsets.len() && run_offsets[run_index + 1] <= position {
            run_index += 1;
        }
        self.run_index = run_index;
        self.offset_in_run = position - run_offsets[run_index];
        self.position = position;
        self.run_len = None;
        #[cfg(test)]
        {
            self.indexed_seek_count += 1;
        }
        Ok(())
    }

    #[inline]
    fn run_len(run: &RowDatasetVersionRun) -> usize {
        match &run.span {
            // Version runs are normally positional ranges. Keep this hot
            // path local instead of using the general segment length path.
            U64Segment::Range(range) => (range.end - range.start) as usize,
            span => span.len(),
        }
    }

    fn current_run<'a>(
        &mut self,
        sequence: &'a RowDatasetVersionSequence,
    ) -> Option<(&'a RowDatasetVersionRun, usize)> {
        loop {
            let run = sequence.runs.get(self.run_index)?;
            let run_len = *self.run_len.get_or_insert_with(|| Self::run_len(run));
            if self.offset_in_run < run_len {
                return Some((run, run_len));
            }
            self.run_index += 1;
            self.offset_in_run = 0;
            self.run_len = None;
        }
    }

    fn skip_to(&mut self, sequence: &RowDatasetVersionSequence, target: usize) -> Result<()> {
        let mut remaining = target - self.position;
        let mut run_index = self.run_index;
        let mut offset_in_run = self.offset_in_run;
        let mut cached_run_len = self.run_len;

        if (offset_in_run > 0 || cached_run_len.is_some())
            && let Some(run) = sequence.runs.get(run_index)
        {
            let run_len = cached_run_len.unwrap_or_else(|| Self::run_len(run));
            let available = run_len - offset_in_run;
            if remaining < available {
                self.offset_in_run = offset_in_run + remaining;
                self.position = target;
                self.run_len = Some(run_len);
                return Ok(());
            }
            remaining -= available;
            run_index += 1;
            offset_in_run = 0;
            cached_run_len = None;
        }

        if remaining > 0
            && let Some(runs) = sequence.runs.get(run_index..)
        {
            for run in runs {
                let run_len = Self::run_len(run);
                if remaining < run_len {
                    offset_in_run = remaining;
                    cached_run_len = Some(run_len);
                    remaining = 0;
                    break;
                }
                remaining -= run_len;
                run_index += 1;
                if remaining == 0 {
                    break;
                }
            }
        }

        self.run_index = run_index;
        self.offset_in_run = offset_in_run;
        self.position = target - remaining;
        self.run_len = cached_run_len;
        if remaining > 0 {
            return Err(Error::internal(format!(
                "version column position {} out of range (total_len={})",
                target, self.position
            )));
        }
        Ok(())
    }

    /// Append the versions in `selection` to `versions`.
    pub(crate) fn extend_range(
        &mut self,
        sequence: &RowDatasetVersionSequence,
        selection: Range<usize>,
        versions: &mut Vec<u64>,
    ) -> Result<()> {
        if selection.is_empty() {
            return Ok(());
        }
        if selection.start < self.position
            || (self.run_offsets.is_some() && selection.start != self.position)
        {
            self.seek_indexed(sequence, selection.start)?;
        }

        if self.position < selection.start {
            self.skip_to(sequence, selection.start)?;
        }

        while self.position < selection.end {
            let Some((run, run_len)) = self.current_run(sequence) else {
                return Err(Error::internal(format!(
                    "version column position {} out of range (total_len={})",
                    self.position, self.position
                )));
            };
            let count = (selection.end - self.position).min(run_len - self.offset_in_run);
            versions.extend(std::iter::repeat_n(run.version(), count));
            self.offset_in_run += count;
            self.position += count;
        }
        Ok(())
    }
}

impl RowDatasetVersionSequence {
    /// Create a new empty version sequence
    pub fn new() -> Self {
        Self { runs: Vec::new() }
    }

    /// Create a version sequence with a single uniform run of `row_count` rows.
    pub fn from_uniform_row_count(row_count: u64, version: u64) -> Self {
        if row_count == 0 {
            return Self::new();
        }
        let run = RowDatasetVersionRun {
            span: U64Segment::Range(0..row_count),
            version,
        };
        Self { runs: vec![run] }
    }

    /// Run-length encode one version per row, in row offset order.
    pub fn from_versions(versions: &[u64]) -> Self {
        let mut runs = Vec::new();
        let mut run_start = 0u64;
        for (i, window) in versions.windows(2).enumerate() {
            if window[0] != window[1] {
                runs.push(RowDatasetVersionRun {
                    span: U64Segment::Range(run_start..i as u64 + 1),
                    version: window[0],
                });
                run_start = i as u64 + 1;
            }
        }
        if let Some(last) = versions.last() {
            runs.push(RowDatasetVersionRun {
                span: U64Segment::Range(run_start..versions.len() as u64),
                version: *last,
            });
        }
        Self { runs }
    }

    /// Number of rows tracked by this sequence (sum of run lengths).
    pub fn len(&self) -> u64 {
        self.runs.iter().map(|s| s.len() as u64).sum()
    }

    /// Empty if there are no runs or all runs are empty.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty() || self.runs.iter().all(|s| s.is_empty())
    }

    /// Returns a forward iterator over versions, expanding runs lazily.
    pub fn versions(&self) -> VersionsIter<'_> {
        VersionsIter::new(&self.runs)
    }

    /// Create a reusable cursor for sequential range reads.
    pub(crate) fn cursor(&self) -> RowDatasetVersionCursor {
        RowDatasetVersionCursor::default()
    }

    /// Random access: get the version at global row position `index`.
    pub fn version_at(&self, index: usize) -> Option<u64> {
        let mut offset = 0usize;
        for run in &self.runs {
            let len = run.len();
            if index < offset + len {
                return Some(run.version());
            }
            offset += len;
        }
        None
    }

    /// Get the version associated with a specific row id.
    /// This reconstructs the positional offset from RowIdSequence and then
    /// performs `version_at` lookup.
    pub fn get_version_for_row_id(&self, row_ids: &RowIdSequence, row_id: u64) -> Option<u64> {
        let mut offset = 0usize;
        for seg in &row_ids.0 {
            if seg.range().is_some_and(|r| r.contains(&row_id))
                && let Some(local) = seg.position(row_id)
            {
                return self.version_at(offset + local);
            }
            offset += seg.len();
        }
        None
    }

    /// Convenience: collect row IDs with version strictly greater than `threshold`.
    pub fn rows_with_version_greater_than(
        &self,
        row_ids: &RowIdSequence,
        threshold: u64,
    ) -> Vec<u64> {
        row_ids
            .iter()
            .zip(self.versions())
            .filter_map(|(rid, v)| if v > threshold { Some(rid) } else { None })
            .collect()
    }

    /// Delete rows by positional offsets (e.g., from a deletion vector).
    ///
    /// Version runs only record how many consecutive rows share a version, so
    /// masking compacts each surviving run back to a plain `Range` and merges
    /// adjacent runs with identical versions instead of materializing bitmaps.
    pub fn mask(&mut self, positions: impl IntoIterator<Item = u32>) -> Result<()> {
        let mut positions_iter = positions.into_iter();
        let mut curr_position = positions_iter.next();
        let mut prev_position: Option<u32> = None;
        let mut offset: usize = 0;
        let mut out_offset: u64 = 0;
        let mut new_runs: Vec<RowDatasetVersionRun> = Vec::with_capacity(self.runs.len());

        for run in &self.runs {
            let run_len = run.span.len();
            let cutoff = offset.saturating_add(run_len);
            let mut deleted_in_run: usize = 0;
            while let Some(position) = curr_position {
                if (position as usize) >= cutoff {
                    break;
                }
                if prev_position != Some(position) {
                    if (position as usize) >= offset {
                        deleted_in_run += 1;
                    }
                    prev_position = Some(position);
                }
                curr_position = positions_iter.next();
            }

            let remaining = run_len.saturating_sub(deleted_in_run) as u64;
            if remaining > 0 {
                push_coalesced_version_run(&mut new_runs, &mut out_offset, remaining, run.version);
            }
            offset = cutoff;
        }

        self.runs = new_runs;
        Ok(())
    }
}

#[inline]
fn push_coalesced_version_run(
    runs: &mut Vec<RowDatasetVersionRun>,
    out_offset: &mut u64,
    len: u64,
    version: u64,
) {
    if len == 0 {
        return;
    }
    let start = *out_offset;
    let end = start.saturating_add(len);
    *out_offset = end;
    if let Some(last) = runs.last_mut()
        && last.version == version
        && let U64Segment::Range(range) = &mut last.span
        && range.end == start
    {
        range.end = end;
        return;
    }
    runs.push(RowDatasetVersionRun {
        span: U64Segment::Range(start..end),
        version,
    });
}

/// Iterator over versions expanding runs lazily.
pub struct VersionsIter<'a> {
    runs: &'a [RowDatasetVersionRun],
    run_idx: usize,
    remaining_in_run: usize,
    current_version: u64,
}

impl<'a> VersionsIter<'a> {
    fn new(runs: &'a [RowDatasetVersionRun]) -> Self {
        let mut it = Self {
            runs,
            run_idx: 0,
            remaining_in_run: 0,
            current_version: 0,
        };
        it.advance_run();
        it
    }

    fn advance_run(&mut self) {
        if self.run_idx < self.runs.len() {
            let run = &self.runs[self.run_idx];
            self.remaining_in_run = run.len();
            self.current_version = run.version();
        } else {
            self.remaining_in_run = 0;
        }
    }
}

impl<'a> Iterator for VersionsIter<'a> {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_in_run == 0 {
            // Move to next run
            self.run_idx += 1;
            if self.run_idx >= self.runs.len() {
                return None;
            }
            self.advance_run();
        }
        self.remaining_in_run = self.remaining_in_run.saturating_sub(1);
        Some(self.current_version)
    }
}

/// Metadata about the location of dataset version sequence data
/// Following the same pattern as RowIdMeta
///
/// When stored inline, identical byte sequences are shared across fragments
/// via `Arc<[u8]>` to reduce manifest memory for large tables.
#[derive(Debug, Clone, PartialEq, Eq, DeepSizeOf)]
pub enum RowDatasetVersionMeta {
    /// Small sequences stored inline in the fragment metadata
    Inline(Arc<[u8]>),
    /// The sequence is spilled to a hidden column of one of the fragment's
    /// data files, one version per physical row in offset order, at
    /// [`ROW_CREATED_AT_VERSION_FIELD_ID`](crate::format::ROW_CREATED_AT_VERSION_FIELD_ID)
    /// or
    /// [`ROW_LAST_UPDATED_AT_VERSION_FIELD_ID`](crate::format::ROW_LAST_UPDATED_AT_VERSION_FIELD_ID)
    /// depending on which sequence this is; see
    /// [`Fragment::row_lineage_file`](crate::format::Fragment::row_lineage_file).
    /// Reading it needs IO, so it goes through the dataset's loader rather
    /// than [`Self::load_sequence`].
    Column,
}

/// The JSON form of [`RowDatasetVersionMeta::Column`]: `{"column": {}}`, an
/// empty object under the arm's name, mirroring the empty `RowLineageColumn`
/// protobuf message. The name alone tells the arms apart; there is nothing to
/// carry.
#[derive(Serialize, Deserialize)]
struct ColumnMarker {}

// Custom Serialize: convert Arc<[u8]> to slice for transparent JSON output
impl Serialize for RowDatasetVersionMeta {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(untagged)]
        enum Helper<'a> {
            Inline { inline: &'a [u8] },
            Column { column: ColumnMarker },
        }

        match self {
            Self::Inline(data) => Helper::Inline {
                inline: data.as_ref(),
            }
            .serialize(serializer),
            Self::Column => Helper::Column {
                column: ColumnMarker {},
            }
            .serialize(serializer),
        }
    }
}

// Custom Deserialize: read Vec<u8> and convert to Arc<[u8]>
impl<'de> Deserialize<'de> for RowDatasetVersionMeta {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Helper {
            Inline { inline: Vec<u8> },
            Column { column: ColumnMarker },
        }

        match Helper::deserialize(deserializer)? {
            Helper::Inline { inline } => Ok(Self::Inline(Arc::from(inline))),
            Helper::Column { column } => {
                let ColumnMarker {} = column;
                Ok(Self::Column)
            }
        }
    }
}

impl RowDatasetVersionMeta {
    /// Create inline metadata from a version sequence
    pub fn from_sequence(sequence: &RowDatasetVersionSequence) -> lance_core::Result<Self> {
        let bytes = write_dataset_versions(sequence);
        Ok(Self::Inline(Arc::from(bytes)))
    }

    /// Decode the version sequence stored inline in this metadata.
    ///
    /// A sequence stored outside the manifest needs IO to read, which this
    /// synchronous accessor cannot do; it is an error here and is loaded
    /// through the dataset instead.
    pub fn load_sequence(&self) -> lance_core::Result<RowDatasetVersionSequence> {
        match self {
            Self::Inline(data) => read_dataset_versions(data),
            Self::Column => Err(Error::not_supported(
                "row version sequence spilled to a data file column cannot be decoded from \
                 fragment metadata alone",
            )),
        }
    }
}

/// Helper function to convert RowDatasetVersionMeta to protobuf format for last_updated_at
pub fn last_updated_at_version_meta_to_pb(
    meta: &Option<RowDatasetVersionMeta>,
) -> Option<pb::data_fragment::LastUpdatedAtVersionSequence> {
    meta.as_ref().map(|m| match m {
        RowDatasetVersionMeta::Inline(data) => {
            pb::data_fragment::LastUpdatedAtVersionSequence::InlineLastUpdatedAtVersions(
                data.to_vec(),
            )
        }
        RowDatasetVersionMeta::Column => {
            pb::data_fragment::LastUpdatedAtVersionSequence::ColumnLastUpdatedAtVersions(
                pb::RowLineageColumn {},
            )
        }
    })
}

/// Helper function to convert RowDatasetVersionMeta to protobuf format for created_at
pub fn created_at_version_meta_to_pb(
    meta: &Option<RowDatasetVersionMeta>,
) -> Option<pb::data_fragment::CreatedAtVersionSequence> {
    meta.as_ref().map(|m| match m {
        RowDatasetVersionMeta::Inline(data) => {
            pb::data_fragment::CreatedAtVersionSequence::InlineCreatedAtVersions(data.to_vec())
        }
        RowDatasetVersionMeta::Column => {
            pb::data_fragment::CreatedAtVersionSequence::ColumnCreatedAtVersions(
                pb::RowLineageColumn {},
            )
        }
    })
}

/// Serialize a dataset version sequence to a buffer (following RowIdSequence pattern)
pub fn write_dataset_versions(sequence: &RowDatasetVersionSequence) -> Vec<u8> {
    // Convert to protobuf sequence
    let pb_sequence = pb::RowDatasetVersionSequence {
        runs: sequence
            .runs
            .iter()
            .map(|run| pb::RowDatasetVersionRun {
                span: Some(pb::U64Segment::from(run.span.clone())),
                version: run.version,
            })
            .collect(),
    };

    pb_sequence.encode_to_vec()
}

/// Deserialize a dataset version sequence from bytes (following RowIdSequence pattern)
pub fn read_dataset_versions(data: &[u8]) -> lance_core::Result<RowDatasetVersionSequence> {
    let pb_sequence = pb::RowDatasetVersionSequence::decode(data).map_err(|e| {
        Error::internal(format!("Failed to decode RowDatasetVersionSequence: {}", e))
    })?;

    let segments = pb_sequence
        .runs
        .into_iter()
        .map(|pb_run| {
            let positions_pb = pb_run.span.ok_or_else(|| {
                Error::internal("Missing positions in RowDatasetVersionRun".to_string())
            })?;
            let segment = U64Segment::try_from(positions_pb)?;
            Ok(RowDatasetVersionRun {
                span: segment,
                version: pb_run.version,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(RowDatasetVersionSequence { runs: segments })
}

/// Re-chunk a sequence of dataset version runs into new chunk sizes (aligned with RowIdSequence rechunking)
pub fn rechunk_version_sequences(
    sequences: impl IntoIterator<Item = RowDatasetVersionSequence>,
    chunk_sizes: impl IntoIterator<Item = u64>,
    allow_incomplete: bool,
) -> Result<Vec<RowDatasetVersionSequence>> {
    let chunk_sizes_vec: Vec<u64> = chunk_sizes.into_iter().collect();
    let total_chunks = chunk_sizes_vec.len();
    let mut chunked_sequences: Vec<RowDatasetVersionSequence> = Vec::with_capacity(total_chunks);

    let mut run_iter = sequences
        .into_iter()
        .flat_map(|sequence| sequence.runs.into_iter())
        .map(|run| (run.span.len() as u64, run.version))
        .peekable();

    let too_few_segments_error = |chunk_index: usize, expected_chunk_size: u64, remaining: u64| {
        Error::invalid_input(format!(
            "Got too few version runs for chunk {}. Expected chunk size: {}, remaining needed: {}",
            chunk_index, expected_chunk_size, remaining
        ))
    };

    let too_many_segments_error = |processed_chunks: usize, total_chunk_sizes: usize| {
        Error::invalid_input(format!(
            "Got too many version runs for the provided chunk lengths. Processed {} chunks out of {} expected",
            processed_chunks, total_chunk_sizes
        ))
    };

    let mut segment_offset = 0_u64;

    for (chunk_index, chunk_size) in chunk_sizes_vec.iter().enumerate() {
        let chunk_size = *chunk_size;
        let mut out_seq = RowDatasetVersionSequence::new();
        let mut out_offset = 0_u64;
        let mut remaining = chunk_size;

        while remaining > 0 {
            let remaining_in_segment = run_iter
                .peek()
                .map_or(0, |&(run_len, _)| run_len - segment_offset);

            if remaining_in_segment == 0 {
                if run_iter.next().is_some() {
                    segment_offset = 0;
                    continue;
                } else if allow_incomplete {
                    break;
                } else {
                    return Err(too_few_segments_error(chunk_index, chunk_size, remaining));
                }
            }

            match remaining_in_segment.cmp(&remaining) {
                std::cmp::Ordering::Greater => {
                    let &(_, version) = run_iter.peek().unwrap();
                    push_coalesced_version_run(
                        &mut out_seq.runs,
                        &mut out_offset,
                        remaining,
                        version,
                    );
                    segment_offset += remaining;
                    remaining = 0;
                }
                std::cmp::Ordering::Equal | std::cmp::Ordering::Less => {
                    let (_, version) = run_iter.next().ok_or_else(|| {
                        too_few_segments_error(chunk_index, chunk_size, remaining)
                    })?;
                    push_coalesced_version_run(
                        &mut out_seq.runs,
                        &mut out_offset,
                        remaining_in_segment,
                        version,
                    );
                    segment_offset = 0;
                    remaining -= remaining_in_segment;
                }
            }
        }

        chunked_sequences.push(out_seq);
    }

    if run_iter.peek().is_some() {
        return Err(too_many_segments_error(
            chunked_sequences.len(),
            total_chunks,
        ));
    }

    Ok(chunked_sequences)
}

/// Build version metadata for a fragment if it has physical rows and no existing metadata.
pub fn build_version_meta(
    fragment: &Fragment,
    current_version: u64,
) -> Option<RowDatasetVersionMeta> {
    if let Some(physical_rows) = fragment.physical_rows
        && physical_rows > 0
    {
        // Verify row_id_meta exists (sanity check for stable row IDs)
        if fragment.row_id_meta.is_none() {
            panic!("Can not find row id meta, please make sure you have enabled stable row id.")
        }

        // Use physical_rows directly as the authoritative row count
        // This is correct even for compacted fragments where row_id_meta might
        // have been partially copied
        let version_sequence = RowDatasetVersionSequence::from_uniform_row_count(
            physical_rows as u64,
            current_version,
        );

        return Some(RowDatasetVersionMeta::from_sequence(&version_sequence).unwrap());
    }
    None
}

/// Refresh row-level latest update version metadata for a full fragment rewrite-column update.
///
/// This sets a uniform version sequence for all rows in the fragment to `current_version`.
pub fn refresh_row_latest_update_meta_for_full_frag_rewrite_cols(
    fragment: &mut Fragment,
    current_version: u64,
) -> Result<()> {
    let row_count = if let Some(pr) = fragment.physical_rows {
        pr as u64
    } else if let Some(row_id_meta) = fragment.row_id_meta.as_ref() {
        match row_id_meta {
            crate::format::RowIdMeta::Inline(data) => {
                let sequence = read_row_ids(data)?;
                sequence.len()
            }
            // Follow existing behavior: a sequence that is not inline needs IO
            // to read, which this synchronous path cannot do.
            crate::format::RowIdMeta::Column => 0,
        }
    } else {
        0
    };

    if row_count > 0 {
        let version_seq =
            RowDatasetVersionSequence::from_uniform_row_count(row_count, current_version);
        let version_meta = RowDatasetVersionMeta::from_sequence(&version_seq)?;
        fragment.last_updated_at_version_meta = Some(version_meta);
    }

    Ok(())
}

/// Refresh row-level latest update version metadata for a partial fragment rewrite-column update.
///
/// `updated_offsets` are local row offsets (within the fragment) that have been updated.
/// Existing version metadata is preserved and only the updated positions are set to `current_version`.
/// If no existing metadata is present, positions default to `prev_version`.
///
/// A fragment whose existing versions are spilled has them read from
/// `spilled`; the refreshed sequence is placed inline.
pub fn refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
    fragment: &mut Fragment,
    updated_offsets: &[usize],
    current_version: u64,
    prev_version: u64,
    spilled: &SpilledRowLineage,
) -> Result<()> {
    // Determine row count for fragment
    let row_count_u64: u64 = if let Some(pr) = fragment.physical_rows {
        pr as u64
    } else if let Some(row_id_meta) = fragment.row_id_meta.as_ref() {
        match row_id_meta {
            crate::format::RowIdMeta::Inline(data) => {
                let sequence = read_row_ids(data)?;
                sequence.len()
            }
            // Reading these needs IO, which this synchronous path cannot do.
            // Reachable only for a fragment that also has no `physical_rows`.
            crate::format::RowIdMeta::Column => {
                return Err(Error::not_supported(
                    "refreshing row update versions for a fragment whose row id \
                     sequence is stored outside the manifest",
                ));
            }
        }
    } else {
        0
    };

    if row_count_u64 > 0 {
        let mut base_versions: Vec<u64> = Vec::with_capacity(row_count_u64 as usize);
        if let Some(meta) = fragment.last_updated_at_version_meta.as_ref() {
            let base_seq = if matches!(meta, RowDatasetVersionMeta::Column) {
                // The existing versions of the rows this update leaves alone
                // live in a data file, which this path cannot read. Defaulting
                // them would silently rewrite their lineage, so the caller has
                // to have read them ahead of time.
                let loaded = spilled
                    .get(&fragment.id)
                    .and_then(|lineage| lineage.last_updated_at.clone())
                    .ok_or_else(|| {
                        Error::not_supported(format!(
                            "fragment {} stores its last-updated-at versions outside the \
                             manifest and they were not loaded ahead of the commit",
                            fragment.id
                        ))
                    })?;
                Some(loaded.as_ref().clone())
            } else {
                meta.load_sequence().ok()
            };
            if let Some(base_seq) = base_seq {
                base_versions.extend(base_seq.versions().take(row_count_u64 as usize));
                base_versions.resize(row_count_u64 as usize, prev_version);
            } else {
                base_versions.resize(row_count_u64 as usize, prev_version);
            }
        } else {
            base_versions.resize(row_count_u64 as usize, prev_version);
        }

        // Apply updates to updated positions
        for &pos in updated_offsets {
            if pos < base_versions.len() {
                base_versions[pos] = current_version;
            }
        }

        let new_seq = RowDatasetVersionSequence::from_versions(&base_versions);
        let new_meta = RowDatasetVersionMeta::from_sequence(&new_seq)?;
        fragment.last_updated_at_version_meta = Some(new_meta);
    }

    Ok(())
}

// Protobuf conversion implementations
impl TryFrom<pb::data_fragment::LastUpdatedAtVersionSequence> for RowDatasetVersionMeta {
    type Error = Error;

    fn try_from(value: pb::data_fragment::LastUpdatedAtVersionSequence) -> Result<Self> {
        match value {
            pb::data_fragment::LastUpdatedAtVersionSequence::InlineLastUpdatedAtVersions(data) => {
                Ok(Self::Inline(Arc::from(data)))
            }
            pb::data_fragment::LastUpdatedAtVersionSequence::ColumnLastUpdatedAtVersions(_) => {
                Ok(Self::Column)
            }
        }
    }
}

impl TryFrom<pb::data_fragment::CreatedAtVersionSequence> for RowDatasetVersionMeta {
    type Error = Error;

    fn try_from(value: pb::data_fragment::CreatedAtVersionSequence) -> Result<Self> {
        match value {
            pb::data_fragment::CreatedAtVersionSequence::InlineCreatedAtVersions(data) => {
                Ok(Self::Inline(Arc::from(data)))
            }
            pb::data_fragment::CreatedAtVersionSequence::ColumnCreatedAtVersions(_) => {
                Ok(Self::Column)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_meta_json_is_an_empty_object_under_the_arm_name() {
        let json = serde_json::to_string(&RowDatasetVersionMeta::Column).unwrap();
        assert_eq!(json, r#"{"column":{}}"#);
        let parsed: RowDatasetVersionMeta = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, RowDatasetVersionMeta::Column);
        let inline = RowDatasetVersionMeta::Inline(Arc::from(vec![1u8, 2, 3]));
        let parsed: RowDatasetVersionMeta =
            serde_json::from_str(&serde_json::to_string(&inline).unwrap()).unwrap();
        assert_eq!(parsed, inline);
    }

    #[test]
    fn from_versions_run_length_encodes() {
        assert!(
            RowDatasetVersionSequence::from_versions(&[])
                .runs
                .is_empty()
        );

        let single = RowDatasetVersionSequence::from_versions(&[3, 3, 3]);
        assert_eq!(single.runs.len(), 1);
        assert_eq!(single.runs[0].version, 3);
        assert_eq!(single.len(), 3);

        let alternating = RowDatasetVersionSequence::from_versions(&[1, 2, 1, 2]);
        assert_eq!(
            alternating
                .runs
                .iter()
                .map(|run| run.version)
                .collect::<Vec<_>>(),
            [1, 2, 1, 2]
        );
        assert_eq!(alternating.versions().collect::<Vec<_>>(), [1, 2, 1, 2]);
    }

    #[test]
    fn test_version_random_access() {
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..3),
                    version: 1,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..2),
                    version: 2,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..1),
                    version: 3,
                },
            ],
        };
        assert_eq!(seq.version_at(0), Some(1));
        assert_eq!(seq.version_at(2), Some(1));
        assert_eq!(seq.version_at(3), Some(2));
        assert_eq!(seq.version_at(4), Some(2));
        assert_eq!(seq.version_at(5), Some(3));
        assert_eq!(seq.version_at(6), None);
    }

    #[test]
    fn test_partial_refresh_streams_many_lineage_runs() {
        const ROWS: usize = 10_000;
        let prior_sequence = RowDatasetVersionSequence {
            runs: (0..ROWS)
                .map(|position| RowDatasetVersionRun {
                    span: U64Segment::Range(position as u64..position as u64 + 1),
                    version: (position % 2 + 1) as u64,
                })
                .collect(),
        };
        let mut fragment = Fragment::new(1);
        fragment.physical_rows = Some(ROWS);
        fragment.last_updated_at_version_meta =
            Some(RowDatasetVersionMeta::from_sequence(&prior_sequence).unwrap());

        refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
            &mut fragment,
            &[ROWS - 1],
            3,
            DEFAULT_ROW_VERSION,
            &Default::default(),
        )
        .unwrap();

        let refreshed = fragment
            .last_updated_at_version_meta
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(refreshed.len(), ROWS as u64);
        assert_eq!(refreshed.version_at(0), Some(1));
        assert_eq!(refreshed.version_at(1), Some(2));
        assert_eq!(refreshed.version_at(ROWS - 2), Some(1));
        assert_eq!(refreshed.version_at(ROWS - 1), Some(3));
    }

    #[test]
    fn test_serialization_round_trip() {
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..4),
                    version: 42,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..3),
                    version: 99,
                },
            ],
        };
        let bytes = write_dataset_versions(&seq);
        let seq2 = read_dataset_versions(&bytes).unwrap();
        assert_eq!(seq2.runs.len(), 2);
        assert_eq!(seq2.len(), 7);
        assert_eq!(seq2.version_at(0), Some(42));
        assert_eq!(seq2.version_at(5), Some(99));
    }

    #[test]
    fn test_get_version_for_row_id() {
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..2),
                    version: 8,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..2),
                    version: 9,
                },
            ],
        };
        let rows = RowIdSequence::from(10..14); // row ids: 10,11,12,13
        assert_eq!(seq.get_version_for_row_id(&rows, 10), Some(8));
        assert_eq!(seq.get_version_for_row_id(&rows, 11), Some(8));
        assert_eq!(seq.get_version_for_row_id(&rows, 12), Some(9));
        assert_eq!(seq.get_version_for_row_id(&rows, 13), Some(9));
        assert_eq!(seq.get_version_for_row_id(&rows, 99), None);
    }

    #[test]
    fn test_version_cursor_ranges_gaps_and_rewind() {
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..3),
                    version: 10,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(3..3),
                    version: 99,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(3..5),
                    version: 20,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(5..9),
                    version: 30,
                },
            ],
        };
        let expected = [10, 10, 10, 20, 20, 30, 30, 30, 30];
        let mut cursor = seq.cursor();
        let mut actual = Vec::new();

        cursor.extend_range(&seq, 0..2, &mut actual).unwrap();
        cursor.extend_range(&seq, 2..5, &mut actual).unwrap();
        cursor.extend_range(&seq, 7..9, &mut actual).unwrap();
        assert_eq!(actual, [10, 10, 10, 20, 20, 30, 30]);

        actual.clear();
        cursor.extend_range(&seq, 1..6, &mut actual).unwrap();
        assert_eq!(actual, expected[1..6]);

        cursor.extend_range(&seq, 6..6, &mut actual).unwrap();
        assert_eq!(actual, expected[1..6]);
    }

    #[test]
    fn test_version_cursor_descending_ranges_use_indexed_seek() {
        const RUNS: usize = 10_000;
        let seq = RowDatasetVersionSequence {
            runs: (0..RUNS)
                .map(|position| RowDatasetVersionRun {
                    span: U64Segment::Range(position as u64..position as u64 + 1),
                    version: position as u64,
                })
                .collect(),
        };
        let mut cursor = seq.cursor();
        let mut actual = Vec::with_capacity(RUNS);

        for position in (0..RUNS).rev() {
            cursor
                .extend_range(&seq, position..position + 1, &mut actual)
                .unwrap();
        }

        assert_eq!(actual, (0..RUNS as u64).rev().collect::<Vec<_>>());
        assert_eq!(cursor.run_offsets.as_ref().unwrap().len(), RUNS);
    }

    #[test]
    fn test_version_cursor_alternating_ranges_use_indexed_seek_both_directions() {
        const RUNS: usize = 10_000;
        let seq = RowDatasetVersionSequence {
            runs: (0..RUNS)
                .map(|position| RowDatasetVersionRun {
                    span: U64Segment::Range(position as u64..position as u64 + 1),
                    version: position as u64,
                })
                .collect(),
        };
        let mut cursor = seq.cursor();
        let mut actual = Vec::with_capacity(RUNS);

        for selection_index in 0..RUNS {
            let position = if selection_index % 2 == 0 {
                RUNS - 1
            } else {
                0
            };
            cursor
                .extend_range(&seq, position..position + 1, &mut actual)
                .unwrap();
        }

        let expected = (0..RUNS)
            .map(|selection_index| {
                if selection_index % 2 == 0 {
                    (RUNS - 1) as u64
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert_eq!(cursor.run_offsets.as_ref().unwrap().len(), RUNS);
        assert_eq!(cursor.indexed_seek_count, RUNS - 1);
    }

    #[test]
    fn test_version_cursor_reports_out_of_bounds() {
        let seq = RowDatasetVersionSequence::from_uniform_row_count(4, 7);
        let mut cursor = seq.cursor();
        let mut actual = Vec::new();
        let error = cursor.extend_range(&seq, 4..5, &mut actual).unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(
            error
                .to_string()
                .contains("position 4 out of range (total_len=4)")
        );
        assert!(actual.is_empty());
    }

    #[test]
    fn test_version_cursor_non_range_span() {
        let non_range_span = U64Segment::from_slice(&[0, 2, 4, 6, 8]);
        assert!(!matches!(non_range_span, U64Segment::Range(_)));
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: non_range_span,
                    version: 4,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..3),
                    version: 8,
                },
            ],
        };
        let mut actual = Vec::new();
        seq.cursor().extend_range(&seq, 0..8, &mut actual).unwrap();
        assert_eq!(actual, [4, 4, 4, 4, 4, 8, 8, 8]);
    }

    #[test]
    fn test_version_cursor_skip_boundaries_partial_and_non_range() {
        let non_range_span = U64Segment::from_slice(&[10, 20, 30]);
        assert!(!matches!(non_range_span, U64Segment::Range(_)));
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..5),
                    version: 1,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(5..5),
                    version: 99,
                },
                RowDatasetVersionRun {
                    span: non_range_span,
                    version: 2,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..4),
                    version: 3,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(4..7),
                    version: 4,
                },
            ],
        };
        let mut cursor = seq.cursor();
        let mut actual = Vec::new();

        // Stop mid-run so the next call starts with offset_in_run > 0.
        cursor.extend_range(&seq, 0..2, &mut actual).unwrap();
        assert_eq!(actual, [1, 1]);
        assert_eq!(cursor.offset_in_run, 2);

        // Skip within the same partial run.
        actual.clear();
        cursor.extend_range(&seq, 3..4, &mut actual).unwrap();
        assert_eq!(actual, [1]);
        assert_eq!(cursor.offset_in_run, 4);

        // Skip remainder of partial run and empty run, landing on exact start of non-range run.
        actual.clear();
        cursor.extend_range(&seq, 5..7, &mut actual).unwrap();
        assert_eq!(actual, [2, 2]);
        assert_eq!(cursor.offset_in_run, 2);

        // Skip remainder of non-range run and full run 3, landing mid-run in run 4.
        actual.clear();
        cursor.extend_range(&seq, 13..14, &mut actual).unwrap();
        assert_eq!(actual, [4]);

        // Skip to exact end of sequence should report out of range at total_len.
        actual.clear();
        let err = cursor.extend_range(&seq, 15..16, &mut actual).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }));
        assert!(
            err.to_string()
                .contains("position 15 out of range (total_len=15)")
        );
        assert!(actual.is_empty());

        // Skipping strictly past total_len from a fresh cursor reports total_len.
        let mut fresh = seq.cursor();
        let err = fresh.extend_range(&seq, 20..21, &mut actual).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }));
        assert!(
            err.to_string()
                .contains("position 20 out of range (total_len=15)")
        );
        assert!(actual.is_empty());
    }

    #[test]
    fn test_version_cursor_skip_multi_run_exact_and_mid() {
        let seq = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..2),
                    version: 10,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(2..5),
                    version: 20,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(5..5),
                    version: 99,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(5..9),
                    version: 30,
                },
            ],
        };

        // Exact boundary skip from 0 past multiple runs (including empty run).
        let mut actual = Vec::new();
        seq.cursor().extend_range(&seq, 5..7, &mut actual).unwrap();
        assert_eq!(actual, [30, 30]);

        // Multi-run skip from 0 landing mid-run.
        actual.clear();
        seq.cursor().extend_range(&seq, 7..9, &mut actual).unwrap();
        assert_eq!(actual, [30, 30]);
    }

    #[test]
    fn mask_keeps_version_runs_compact_and_coalesces_same_versions() {
        // 100K uniform rows with 10% scattered deletions must collapse to one
        // plain Range(0..90_000) instead of materializing a 12.5 KB bitmap.
        let mut seq = RowDatasetVersionSequence::from_uniform_row_count(100_000, 1);
        let deletions = (0..100_000u32).filter(|i| i % 100 < 10);
        seq.mask(deletions).unwrap();
        assert_eq!(seq.runs.len(), 1);
        assert_eq!(seq.runs[0].span, U64Segment::Range(0..90_000));
        assert_eq!(seq.runs[0].version, 1);
        assert!(
            write_dataset_versions(&seq).len() <= 32,
            "masked uniform version sequence should stay a few bytes"
        );

        // Removing an entire middle run merges the surrounding same-version runs,
        // and duplicate / out-of-bounds positions are ignored safely.
        let mut multi = RowDatasetVersionSequence::from_versions(&[1, 1, 2, 2, 1, 1, 1]);
        multi.mask([2, 2, 3, 5, 99]).unwrap();
        assert_eq!(multi.runs.len(), 1);
        assert_eq!(multi.runs[0].span, U64Segment::Range(0..4));
        assert_eq!(multi.versions().collect::<Vec<_>>(), vec![1, 1, 1, 1]);
    }

    #[test]
    fn rechunk_version_sequences_normalizes_and_coalesces_across_fragments() {
        let mut bitmap_span = U64Segment::Range(0..100);
        bitmap_span.mask(&(0..100u32).filter(|i| i % 5 == 0).collect::<Vec<_>>());
        assert!(matches!(bitmap_span, U64Segment::RangeWithBitmap { .. }));

        let frag0 = RowDatasetVersionSequence {
            runs: vec![RowDatasetVersionRun {
                span: bitmap_span.clone(),
                version: 1,
            }],
        };
        let frag1 = RowDatasetVersionSequence {
            runs: vec![
                RowDatasetVersionRun {
                    span: bitmap_span,
                    version: 1,
                },
                RowDatasetVersionRun {
                    span: U64Segment::Range(0..40),
                    version: 5,
                },
            ],
        };
        let rechunked = rechunk_version_sequences([frag0, frag1], [100, 100], false).unwrap();
        assert_eq!(rechunked[0].runs.len(), 1);
        assert_eq!(rechunked[0].runs[0].span, U64Segment::Range(0..100));
        assert_eq!(rechunked[0].runs[0].version, 1);

        assert_eq!(rechunked[1].runs.len(), 2);
        assert_eq!(rechunked[1].runs[0].span, U64Segment::Range(0..60));
        assert_eq!(rechunked[1].runs[0].version, 1);
        assert_eq!(rechunked[1].runs[1].span, U64Segment::Range(60..100));
        assert_eq!(rechunked[1].runs[1].version, 5);
    }
}

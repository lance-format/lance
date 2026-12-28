// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Target on-disk size of one posting-list read chunk for merge/finalization.
/// Keep this large enough that cloud stores do not spend bulk reads on thousands
/// of tiny ranges, but still bounded so one large partition is not materialized
/// all at once.
pub(in super::super) const POSTING_READ_CHUNK_TARGET_BYTES: u64 = 128 << 20;

/// Estimated on-disk byte target for one prewarm read chunk. Smaller than the
/// merge target so prewarm streams compact batches into cache without staging
/// entire multi-tens-of-MiB partitions at once. Because chunk sizing uses
/// per-token document frequency (`lengths`) rather than exact compressed
/// position bytes, this is an estimated target rather than a hard decoded cap.
pub(super) const PREWARM_READ_CHUNK_TARGET_BYTES: u64 = 8 << 20;

/// Cap on concurrent chunk tasks during FTS prewarm so high object-store
/// `io_parallelism` (e.g. 64 on S3) does not multiply in-flight chunk staging.
pub(super) const PREWARM_MAX_CONCURRENCY: usize = 4;

/// Estimated per-token byte threshold above which a single-token shared-stream
/// position prewarm attempts bounded direct binary reads (`whole_positions`).
pub(super) const PREWARM_DIRECT_POSITION_THRESHOLD_BYTES: u64 = 4 << 20;

/// Per-token estimated byte floor used by weighted prewarm chunk planning so
/// long runs of empty/tiny tokens stay bounded.
const PREWARM_MIN_ESTIMATED_TOKEN_BYTES: u64 = 64;

/// Cap on token rows per chunk, bounding the built `Vec` when posting lists are tiny.
pub(in super::super) const POSTING_READ_MAX_CHUNK_TOKENS: usize = 256 * 1024;

/// Floor on token rows per chunk, so a partition always makes progress.
pub(super) const POSTING_READ_MIN_CHUNK_TOKENS: usize = 1;

/// Maximum number of child values materialized in any 32-bit-offset posting
/// column. The planner accounts for the widest selected column (impacts when
/// present), keeping Arrow's `List<i32>` offsets representable.
pub(super) const POSTING_READ_MAX_LIST_CHILDREN: u64 = i32::MAX as u64;

/// Token rows per chunk for a given byte target: target / average bytes-per-token,
/// clamped to `[MIN, MAX]`.
pub(super) fn posting_read_chunk_tokens_for_target(
    token_count: usize,
    file_size_bytes: u64,
    target_bytes: u64,
) -> usize {
    if token_count == 0 {
        return POSTING_READ_MIN_CHUNK_TOKENS;
    }
    let bytes_per_token = (file_size_bytes / token_count as u64).max(1); // >= 1: no div-by-zero
    let by_bytes = (target_bytes / bytes_per_token) as usize;
    by_bytes.clamp(POSTING_READ_MIN_CHUNK_TOKENS, POSTING_READ_MAX_CHUNK_TOKENS)
}

/// Token rows per chunk: byte target / average bytes-per-token, clamped to `[MIN, MAX]`.
pub(super) fn posting_read_chunk_tokens(token_count: usize, file_size_bytes: u64) -> usize {
    posting_read_chunk_tokens_for_target(
        token_count,
        file_size_bytes,
        POSTING_READ_CHUNK_TARGET_BYTES,
    )
}

/// Estimate one token's on-disk byte share from its document frequency (`length`)
/// and the partition's `invert.lance` file size.
pub(super) fn estimated_token_bytes(length: u32, file_size_bytes: u64, total_postings: u64) -> u64 {
    if total_postings == 0 {
        return PREWARM_MIN_ESTIMATED_TOKEN_BYTES;
    }
    let share = (u128::from(file_size_bytes) * u128::from(length)) / u128::from(total_postings);
    u64::try_from(share)
        .unwrap_or(u64::MAX)
        .max(PREWARM_MIN_ESTIMATED_TOKEN_BYTES)
}

/// Plan prewarm chunk ranges weighted by per-token posting lengths (`df`) toward
/// `target_bytes`, snapping to `grouping` boundaries when required.
pub(super) fn prewarm_weighted_chunk_ranges(
    grouping: &PostingGrouping,
    lengths: &[u32],
    file_size_bytes: u64,
    target_bytes: u64,
) -> Vec<(usize, usize)> {
    let token_count = lengths.len();
    if token_count == 0 {
        return Vec::new();
    }
    let total_postings: u64 = lengths.iter().map(|&len| u64::from(len)).sum();
    if total_postings == 0 {
        let chunk_tokens =
            posting_read_chunk_tokens_for_target(token_count, file_size_bytes, target_bytes);
        return prewarm_chunk_ranges(grouping, token_count, chunk_tokens);
    }

    let mut ranges = Vec::new();
    let mut tok_start = 0usize;
    while tok_start < token_count {
        let max_end = tok_start
            .saturating_add(POSTING_READ_MAX_CHUNK_TOKENS)
            .min(token_count);
        let mut tok_end = tok_start;
        let mut chunk_bytes = 0u64;
        while tok_end < max_end {
            let next_bytes =
                estimated_token_bytes(lengths[tok_end], file_size_bytes, total_postings);
            if tok_end > tok_start && chunk_bytes.saturating_add(next_bytes) > target_bytes {
                break;
            }
            chunk_bytes = chunk_bytes.saturating_add(next_bytes);
            tok_end += 1;
        }
        if grouping.is_grouped() {
            tok_end = grouping.aligned_chunk_end(token_count, tok_start, tok_end);
        }
        ranges.push((tok_start, tok_end));
        tok_start = tok_end;
    }
    ranges
}

pub(super) fn synthetic_group_aligned_chunk_end(
    group_size: usize,
    token_count: usize,
    tok_start: usize,
    desired_end: usize,
) -> usize {
    if desired_end >= token_count {
        return token_count;
    }

    let boundary = desired_end - (desired_end % group_size);
    if boundary > tok_start {
        boundary
    } else {
        tok_start.saturating_add(group_size).min(token_count)
    }
}

pub(super) fn synthetic_group_ranges_for_chunk(
    group_size: usize,
    tok_start: usize,
    tok_end: usize,
    token_count: usize,
) -> Vec<(u32, u32)> {
    let mut ranges = Vec::new();
    let mut start = tok_start - (tok_start % group_size);
    if start < tok_start {
        start = start.saturating_add(group_size).min(token_count);
    }
    while start < tok_end {
        let end = start.saturating_add(group_size).min(token_count);
        ranges.push((
            u32::try_from(start).unwrap_or(u32::MAX),
            u32::try_from(end).unwrap_or(u32::MAX),
        ));
        start = end;
    }
    ranges
}

pub(super) fn prewarm_chunk_ranges(
    grouping: &PostingGrouping,
    token_count: usize,
    chunk_tokens: usize,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut tok_start = 0usize;
    while tok_start < token_count {
        let mut tok_end = (tok_start + chunk_tokens).min(token_count);
        // `tok_start` is always a group boundary; snap `tok_end` back to one too.
        if grouping.is_grouped() {
            tok_end = grouping.aligned_chunk_end(token_count, tok_start, tok_end);
        }
        ranges.push((tok_start, tok_end));
        tok_start = tok_end;
    }
    ranges
}

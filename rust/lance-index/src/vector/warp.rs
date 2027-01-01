// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Building blocks of WARP multivector search.
//!
//! WARP (<https://arxiv.org/abs/2501.17788>) serves the XTR objective from an IVF
//! index. For query tokens `q_1..q_n` and centroids `c_1..c_K` it computes
//! `Γ[k][i] = <c_k, q_i>` once, then reads off both the partitions each token
//! probes and the similarity `m_i` imputed for documents that token never
//! observes ("WARPselect"). After the probed partitions are scored into
//! [`Stride`]s, [`merge_strides`] reduces each query token's strides and
//! [`top_k_documents`] sums the tokens into document scores.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::ops::{Bound, Range, RangeBounds};
use std::sync::Arc;

use arrow::compute::cast;
use arrow_array::{Array, FixedSizeListArray, cast::AsArray, types::Float32Type};
use arrow_schema::DataType;
use hashbrown::HashMap;
use lance_core::{Error, Result};
use lance_linalg::distance::dot_f32;

/// Default number of partitions WARP probes per query token.
///
/// The paper reports recall saturating between 16 and 32.
pub const DEFAULT_WARP_NPROBE: usize = 32;

/// Up to this many partitions, the default `t'` grows with the corpus.
const MAX_CORPUS_SCALED_PARTITIONS: usize = 1 << 16;

/// The default `t'` for an index of `num_tokens` token embeddings in
/// `num_partitions` partitions, searched for the top `k` documents.
///
/// This follows the [reference implementation]: up to 65,536 partitions, `t'`
/// is `floor(sqrt(8 * num_tokens) / 1000) * 1000`, as the paper recommends
/// scaling it with the square root of the corpus size. Beyond that it is
/// 100,000 when `k` exceeds 100 and 50,000 otherwise. Below 125,000 tokens it
/// is 0, so [`missing_similarity`] imputes a similarity of 0.
///
/// [reference implementation]: https://github.com/jlscheerer/xtr-warp/blob/cca97613e6f969ac89f259946b976f8c5a6f1399/warp/engine/search/index_storage.py#L103-L109
///
/// ```
/// # use lance_index::vector::warp::default_imputation_rank;
/// assert_eq!(default_imputation_rank(2_000_000, 4096, 10), 4000);
/// assert_eq!(default_imputation_rank(100_000, 256, 10), 0);
/// assert_eq!(default_imputation_rank(2_000_000, 1 << 17, 1000), 100_000);
/// ```
pub fn default_imputation_rank(num_tokens: u64, num_partitions: usize, k: usize) -> usize {
    if num_partitions <= MAX_CORPUS_SCALED_PARTITIONS {
        ((8.0 * num_tokens as f64).sqrt() / 1000.0) as usize * 1000
    } else if k > 100 {
        100_000
    } else {
        50_000
    }
}

/// The walk sorts centroids lazily in chunks that double from this size, since
/// it usually stops after a small prefix of the K centroids.
const INITIAL_WALK_CHUNK: usize = 64;

/// Highest similarity first; ties go to the lower partition id so selection is
/// deterministic.
fn by_similarity_desc(similarities: &[f32]) -> impl Fn(&u32, &u32) -> Ordering + '_ {
    |&a, &b| {
        similarities[b as usize]
            .total_cmp(&similarities[a as usize])
            .then(a.cmp(&b))
    }
}

/// Compute `Γ[k] = <c_k, q>` for one query token against every centroid.
///
/// Centroids of any float type are compared in f32.
///
/// ```
/// # use arrow_array::{FixedSizeListArray, Float32Array};
/// # use lance_arrow::FixedSizeListArrayExt;
/// # use lance_index::vector::warp::centroid_similarities;
/// let centroids =
///     FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 0.0, 0.0, 1.0]), 2)
///         .unwrap();
/// let similarities = centroid_similarities(&[0.6, 0.8], &centroids).unwrap();
/// assert_eq!(similarities, vec![0.6, 0.8]);
/// ```
pub fn centroid_similarities(
    query_token: &[f32],
    centroids: &FixedSizeListArray,
) -> Result<Vec<f32>> {
    let dim = centroids.value_length() as usize;
    if query_token.len() != dim {
        return Err(Error::invalid_input(format!(
            "WARP query token has dimension {}, but the IVF centroids have dimension {dim}",
            query_token.len()
        )));
    }
    let values = cast(centroids.values().as_ref(), &DataType::Float32)?;
    let values = values.as_primitive::<Float32Type>().values();
    let start = centroids.offset() * dim;
    Ok(values[start..start + centroids.len() * dim]
        .chunks_exact(dim)
        .map(|centroid| dot_f32(query_token, centroid))
        .collect())
}

/// Select the `nprobe` partitions most similar to a query token (`P_i`), best first.
///
/// Selects every partition when `nprobe` exceeds the partition count, matching
/// how IVF search treats an oversized probe count.
///
/// ```
/// # use lance_index::vector::warp::probe_partitions;
/// assert_eq!(probe_partitions(&[0.1, 0.9, 0.5], 2), vec![1, 2]);
/// ```
pub fn probe_partitions(similarities: &[f32], nprobe: usize) -> Vec<u32> {
    let mut order = (0..similarities.len() as u32).collect::<Vec<_>>();
    let nprobe = nprobe.min(order.len());
    let cmp = by_similarity_desc(similarities);
    if nprobe < order.len() && nprobe > 0 {
        order.select_nth_unstable_by(nprobe - 1, &cmp);
    }
    order.truncate(nprobe);
    order.sort_unstable_by(&cmp);
    order
}

/// Estimate the similarity a query token assigns to tokens it does not observe
/// (`m_i`), by WARPselect.
///
/// Pretending every token sits at its partition's centroid, walk partitions
/// from most to least similar, adding whole partition sizes rather than
/// individual tokens. `m_i` is the similarity of the partition at which the
/// accumulated population first reaches `imputation_rank` (`t'`), i.e. an
/// estimate of the similarity of the `t'`-th most similar token. If the whole
/// index holds fewer than `t'` tokens, it is the least similar partition's
/// similarity. A `t'` of 0 imputes 0, as the reference implementation does.
///
/// `similarities[k]` and `partition_sizes[k]` describe the same partition. To
/// estimate over several index segments, concatenate their partitions.
///
/// ```
/// # use lance_index::vector::warp::missing_similarity;
/// // Walk order: 0.9 (5 tokens), 0.7 (5 tokens) reaches 8 tokens.
/// let m = missing_similarity(&[0.7, 0.9, 0.2], &[5, 5, 100], 8).unwrap();
/// assert_eq!(m, 0.7);
/// ```
pub fn missing_similarity(
    similarities: &[f32],
    partition_sizes: &[u32],
    imputation_rank: usize,
) -> Result<f32> {
    if similarities.len() != partition_sizes.len() {
        return Err(Error::invalid_input(format!(
            "WARPselect got {} centroid similarities but {} partition sizes",
            similarities.len(),
            partition_sizes.len()
        )));
    }
    if similarities.is_empty() {
        return Err(Error::invalid_input(
            "WARPselect needs at least one partition",
        ));
    }
    if imputation_rank == 0 {
        return Ok(0.0);
    }

    let cmp = by_similarity_desc(similarities);
    let mut order = (0..similarities.len() as u32).collect::<Vec<_>>();
    let mut population = 0_u64;
    let mut walked = 0;
    while walked < order.len() {
        // Everything in `order[walked..]` is no more similar than what was
        // already walked, so the next chunk only needs a partial selection.
        let end = (walked * 2).max(INITIAL_WALK_CHUNK).min(order.len());
        let rest = &mut order[walked..];
        let chunk_len = end - walked;
        if chunk_len < rest.len() {
            rest.select_nth_unstable_by(chunk_len - 1, &cmp);
        }
        rest[..chunk_len].sort_unstable_by(&cmp);
        for &partition in &rest[..chunk_len] {
            population += partition_sizes[partition as usize] as u64;
            if population >= imputation_rank as u64 {
                return Ok(similarities[partition as usize]);
            }
        }
        walked = end;
    }
    Ok(similarities[*order.last().expect("non-empty") as usize])
}

/// Scored rows of one query token `q_i`: either one probed partition's tokens
/// (a stride), or all of a token's strides merged by [`merge_strides`] (`f_i`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stride {
    /// Rows with at least one scored token, strictly ascending. Shared by the
    /// strides of query tokens that probe the same partition.
    pub row_ids: Arc<[u64]>,
    /// Per row, the highest `<t̂, q_i>` over its scored tokens.
    pub similarities: Vec<f32>,
}

impl Stride {
    fn check(&self) -> Result<()> {
        if self.row_ids.len() != self.similarities.len() {
            return Err(Error::invalid_input(format!(
                "WARP stride has {} row ids but {} similarities",
                self.row_ids.len(),
                self.similarities.len()
            )));
        }
        Ok(())
    }

    /// The positions of the rows within `rows`.
    fn positions(&self, rows: &impl RangeBounds<u64>) -> std::ops::Range<usize> {
        let start = match rows.start_bound() {
            Bound::Included(&start) => self.row_ids.partition_point(|&row| row < start),
            Bound::Excluded(&start) => self.row_ids.partition_point(|&row| row <= start),
            Bound::Unbounded => 0,
        };
        let end = match rows.end_bound() {
            Bound::Included(&end) => self.row_ids.partition_point(|&row| row <= end),
            Bound::Excluded(&end) => self.row_ids.partition_point(|&row| row < end),
            Bound::Unbounded => self.row_ids.len(),
        };
        start..end.max(start)
    }
}

/// Merge one query token's strides into `f_i`: each row's highest similarity
/// over all the strides that contain it.
///
/// ```
/// # use lance_index::vector::warp::{Stride, merge_strides};
/// let stride = |row_ids: Vec<u64>, similarities: Vec<f32>| Stride {
///     row_ids: row_ids.into(),
///     similarities,
/// };
/// let merged = merge_strides(&[stride(vec![1, 2], vec![0.5, 0.25]), stride(vec![2], vec![0.75])]);
/// assert_eq!(merged.unwrap(), stride(vec![1, 2], vec![0.5, 0.75]));
/// ```
pub fn merge_strides(strides: &[Stride]) -> Result<Stride> {
    for stride in strides {
        stride.check()?;
    }
    let strides = strides
        .iter()
        .filter(|stride| !stride.row_ids.is_empty())
        .collect::<Vec<_>>();
    match strides.as_slice() {
        [] => return Ok(Stride::default()),
        [stride] => return Ok((*stride).clone()),
        _ => {}
    }

    // A balanced tree of linear two-way merges (Section 5.3) is cheaper than
    // a heap over every stride: each level is one sequential pass.
    let mut level = strides
        .chunks(2)
        .map(|pair| match pair {
            [a, b] => merge_two(a, b),
            [a] => (*a).clone(),
            _ => unreachable!("chunks of two"),
        })
        .collect::<Vec<_>>();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| match pair {
                [a, b] => merge_two(a, b),
                [a] => a.clone(),
                _ => unreachable!("chunks of two"),
            })
            .collect();
    }
    Ok(level.pop().unwrap_or_default())
}

/// Merge two strides, keeping the higher similarity of a row in both.
fn merge_two(a: &Stride, b: &Stride) -> Stride {
    let capacity = a.row_ids.len() + b.row_ids.len();
    let mut row_ids = Vec::with_capacity(capacity);
    let mut similarities = Vec::with_capacity(capacity);
    let (mut i, mut j) = (0, 0);
    while i < a.row_ids.len() && j < b.row_ids.len() {
        match a.row_ids[i].cmp(&b.row_ids[j]) {
            Ordering::Less => {
                row_ids.push(a.row_ids[i]);
                similarities.push(a.similarities[i]);
                i += 1;
            }
            Ordering::Greater => {
                row_ids.push(b.row_ids[j]);
                similarities.push(b.similarities[j]);
                j += 1;
            }
            Ordering::Equal => {
                row_ids.push(a.row_ids[i]);
                similarities.push(a.similarities[i].max(b.similarities[j]));
                i += 1;
                j += 1;
            }
        }
    }
    row_ids.extend_from_slice(&a.row_ids[i..]);
    similarities.extend_from_slice(&a.similarities[i..]);
    row_ids.extend_from_slice(&b.row_ids[j..]);
    similarities.extend_from_slice(&b.similarities[j..]);
    Stride {
        row_ids: row_ids.into(),
        similarities,
    }
}

/// Split the row id space into at most `max_ranges` disjoint ranges holding
/// similar numbers of the `token_scores` rows, so [`top_k_documents`] can run
/// on each range in parallel. The ranges cover every row id, in order.
pub fn split_row_ids(token_scores: &[Stride], max_ranges: usize) -> Vec<(Bound<u64>, Bound<u64>)> {
    // Quantiles of a sample are as good as exact ones for balancing work.
    const SAMPLES_PER_RANGE: usize = 32;
    let num_rows = token_scores
        .iter()
        .map(|scores| scores.row_ids.len())
        .sum::<usize>();
    let num_ranges = max_ranges.clamp(1, num_rows.max(1));
    let step = (num_rows / (num_ranges * SAMPLES_PER_RANGE)).max(1);
    let mut sample = token_scores
        .iter()
        .flat_map(|scores| scores.row_ids.iter().step_by(step).copied())
        .collect::<Vec<_>>();
    sample.sort_unstable();
    let mut boundaries = (1..num_ranges)
        .map(|range| sample[range * sample.len() / num_ranges])
        .collect::<Vec<_>>();
    boundaries.dedup();

    let mut start = Bound::Unbounded;
    let mut ranges = Vec::with_capacity(boundaries.len() + 1);
    for boundary in boundaries {
        ranges.push((start, Bound::Excluded(boundary)));
        start = Bound::Included(boundary);
    }
    ranges.push((start, Bound::Unbounded));
    ranges
}

/// A scored document; greater means ranked higher.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f32,
    row_id: u64,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Ties go to the lower row id so the top k is deterministic.
        self.score
            .total_cmp(&other.score)
            .then(other.row_id.cmp(&self.row_id))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

/// The `k` best documents with row ids in `rows`, best first, as
/// `(row_id, score)`.
///
/// `token_scores[i]` is query token `i`'s merged scores `f_i` (see
/// [`merge_strides`]) and `missing_similarities[i]` its `m_i`. A document `D`
/// some token observes scores `Σ_i f_i(D)`, with `f_i(D) = m_i` when token `i`
/// does not observe it. The token lists are merged by row id, so no
/// candidate × token score matrix is built, and each score adds its terms in
/// ascending token order. Section 5.3's `Σ_i m_i + Σ_{i observes D} (f_i(D) - m_i)`
/// would cancel in floating point: a document every token observes would not
/// score exactly the sum of its similarities, and a zero lower distance bound
/// could reject an exact match. Documents no token observes are never candidates, and
/// neither are documents whose score fails `is_eligible`: a distance range
/// must be applied here, before selection, or the top k can crowd out every
/// document in range.
///
/// ```
/// # use lance_index::vector::warp::{Stride, top_k_documents};
/// let stride = |row_ids: Vec<u64>, similarities: Vec<f32>| Stride {
///     row_ids: row_ids.into(),
///     similarities,
/// };
/// // Token 0 observes rows 1 and 2, token 1 only row 2.
/// let token_scores = [stride(vec![1, 2], vec![0.5, 0.75]), stride(vec![2], vec![0.5])];
/// // Row 1 misses token 1, which imputes m_1 = 0.125.
/// let top = top_k_documents(&token_scores, &[0.0, 0.125], .., |_| true, 2).unwrap();
/// assert_eq!(top, vec![(2, 1.25), (1, 0.625)]);
/// ```
pub fn top_k_documents(
    token_scores: &[Stride],
    missing_similarities: &[f32],
    rows: impl RangeBounds<u64>,
    is_eligible: impl Fn(f32) -> bool,
    k: usize,
) -> Result<Vec<(u64, f32)>> {
    if token_scores.len() != missing_similarities.len() {
        return Err(Error::invalid_input(format!(
            "WARP got scores for {} query tokens but {} missing similarities",
            token_scores.len(),
            missing_similarities.len()
        )));
    }
    for scores in token_scores {
        scores.check()?;
    }
    if k == 0 {
        return Ok(Vec::new());
    }

    let positions = token_scores
        .iter()
        .map(|scores| scores.positions(&rows))
        .collect::<Vec<_>>();
    let mut cursors = positions
        .iter()
        .map(|range| range.start)
        .collect::<Vec<_>>();
    // Min-heap of each token's next row id; equal rows pop in token order.
    let mut frontier = positions
        .iter()
        .enumerate()
        .filter(|(_, range)| !range.is_empty())
        .map(|(token, range)| Reverse((token_scores[token].row_ids[range.start], token)))
        .collect::<BinaryHeap<_>>();
    // Min-heap holding the best k candidates seen so far. It grows on demand:
    // k can be far larger than the number of rows.
    let mut top = BinaryHeap::new();

    while let Some(&Reverse((row_id, _))) = frontier.peek() {
        // Tokens pop in ascending order, so the tokens skipped since the last
        // observed one are those that do not observe this row.
        let mut score = 0.0_f32;
        let mut next_token = 0;
        while let Some(&Reverse((next_row_id, token))) = frontier.peek() {
            if next_row_id != row_id {
                break;
            }
            frontier.pop();
            score = missing_similarities[next_token..token]
                .iter()
                .fold(score, |score, missing| score + missing);
            score += token_scores[token].similarities[cursors[token]];
            next_token = token + 1;
            cursors[token] += 1;
            if cursors[token] < positions[token].end {
                frontier.push(Reverse((
                    token_scores[token].row_ids[cursors[token]],
                    token,
                )));
            }
        }
        score = missing_similarities[next_token..]
            .iter()
            .fold(score, |score, missing| score + missing);
        if !is_eligible(score) {
            continue;
        }
        top.push(Reverse(Candidate { score, row_id }));
        if top.len() > k {
            top.pop();
        }
    }

    Ok(top
        .into_sorted_vec()
        .into_iter()
        .map(|Reverse(candidate)| (candidate.row_id, candidate.score))
        .collect())
}

/// Combine the [`top_k_documents`] of disjoint row ranges into the overall
/// `k` best, best first, with the same tie-breaking.
pub fn merge_top_k(tops: impl IntoIterator<Item = Vec<(u64, f32)>>, k: usize) -> Vec<(u64, f32)> {
    let mut merged = tops.into_iter().flatten().collect::<Vec<_>>();
    merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    merged.truncate(k);
    merged
}

/// Bit width of each cache-resident document-ID bucket (`W = 16,384` rows).
///
/// With a 12-byte [`ReductionSlot`], one bucket's state array is `192 KiB`,
/// fitting inside a core's private L2 cache on both x86-64 and ARM64 CPUs.
const BUCKET_BITS: u32 = 14;
const BUCKET_WIDTH: usize = 1 << BUCKET_BITS;
const BUCKET_MASK: u64 = (BUCKET_WIDTH as u64) - 1;
/// Sentinel `last_token` marking an untouched slot in the current bucket.
const UNTOUCHED_TOKEN: u32 = u32::MAX;
/// Require at least this many scored entries per 16-byte slice descriptor on
/// average before using partitioned reduction; sparser strides fall back to
/// sorted-list merging.
const MIN_ENTRIES_PER_DESCRIPTOR: usize = 4;
/// Base cap on distinct buckets tracked during streaming discovery before
/// scaling with `total_entries / 8`.
const MAX_BASE_BUCKETS: usize = 65_536;

/// One contiguous slice of a query token's stride belonging to a single
/// `row_id >> BUCKET_BITS` bucket.
#[derive(Debug, Clone, Copy)]
struct BucketSlice {
    token: u32,
    stride_idx: u32,
    start: u32,
    end: u32,
}

/// Per-document state inside one cache-resident bucket (`12` bytes).
#[derive(Clone, Copy)]
struct ReductionSlot {
    /// Most recent query token that observed this row, or [`UNTOUCHED_TOKEN`].
    last_token: u32,
    /// Highest similarity observed for `last_token`.
    max_sim: f32,
    /// Exact left-to-right `f32` sum of query tokens `0..last_token`.
    sum: f32,
}

/// Validate per-token stride lists and `missing_similarities` before reduction.
pub fn validate_warp_strides(strides: &[Vec<Stride>], missing_similarities: &[f32]) -> Result<()> {
    if strides.len() != missing_similarities.len() {
        return Err(Error::invalid_input(format!(
            "WARP got scores for {} query tokens but {} missing similarities",
            strides.len(),
            missing_similarities.len()
        )));
    }
    for token_strides in strides {
        for stride in token_strides {
            stride.check()?;
        }
    }
    Ok(())
}

/// Outcome of planning cache-resident partitioned reduction over raw WARP strides.
#[derive(Debug)]
pub enum PartitionPlan {
    /// Strides passed density and descriptor budgets and are ready for
    /// per-bucket reduction via [`PartitionedStrides::reduce_buckets`].
    Partitioned(PartitionedStrides),
    /// Strides were too sparse for bucketed reduction or exceeded budgets;
    /// validated inputs are returned untouched for the sorted-merge fallback.
    Fallback {
        strides: Vec<Vec<Stride>>,
        missing_similarities: Vec<f32>,
    },
}

/// Self-contained partitioned WARP reduction plan retaining its validated
/// `strides`, `missing_similarities`, and bucketed slice layout.
///
/// Reduces raw per-partition [`Stride`]s directly into per-bucket,
/// L2-cache-resident flat arrays (MARS partitioned document-score reduction),
/// avoiding [`merge_strides`]'s intermediate allocations and [`top_k_documents`]'s
/// k-way frontier heap while reproducing the exact bit-for-bit `f32` ascending
/// token-order score of [`merge_strides`] + [`top_k_documents`].
#[derive(Debug)]
pub struct PartitionedStrides {
    strides: Vec<Vec<Stride>>,
    missing_similarities: Vec<f32>,
    /// `missing_prefix[t]` is the exact left-to-right `f32` fold of
    /// `missing_similarities[0..t]`.
    missing_prefix: Vec<f32>,
    /// `row_id >> BUCKET_BITS` key for each dense bucket index.
    bucket_keys: Vec<u64>,
    /// CSR offsets into `slices` (`bucket_keys.len() + 1` elements).
    bucket_offsets: Vec<usize>,
    /// Exact entry count per bucket (for balanced parallel work splitting).
    bucket_entries: Vec<usize>,
    /// Flat CSR array of slices; within each bucket, slices are in ascending
    /// `token` order.
    slices: Vec<BucketSlice>,
    total_entries: usize,
}

impl PartitionedStrides {
    /// Validate inputs and build a partitioned reduction plan, or return
    /// [`PartitionPlan::Fallback`] as soon as streaming split discovery would
    /// exceed descriptor or bucket budgets.
    pub fn plan(
        strides: Vec<Vec<Stride>>,
        missing_similarities: Vec<f32>,
    ) -> Result<PartitionPlan> {
        let (plan, _) = Self::plan_inner(strides, missing_similarities)?;
        Ok(plan)
    }

    fn plan_inner(
        strides: Vec<Vec<Stride>>,
        missing_similarities: Vec<f32>,
    ) -> Result<(PartitionPlan, usize)> {
        validate_warp_strides(&strides, &missing_similarities)?;

        let num_tokens = strides.len();
        if num_tokens == 0 {
            return Ok((
                PartitionPlan::Partitioned(Self::empty(strides, missing_similarities)),
                0,
            ));
        }

        // Pass 1 (O(num_strides), zero split allocations): deduplicate shared
        // `Arc<[u64]>` row-id buffers by `(ptr, len)` and compute exact budgets.
        struct UniqueBuffer {
            sample_token: usize,
            sample_stride: usize,
            ref_count: usize,
            splits: Vec<(u32, u32, u32)>,
        }

        let mut total_entries = 0usize;
        let mut unique_index: HashMap<(usize, usize), usize> = HashMap::new();
        let mut unique_buffers: Vec<UniqueBuffer> = Vec::new();
        let mut exceeds_u32_limits = num_tokens >= UNTOUCHED_TOKEN as usize;

        for (token, token_strides) in strides.iter().enumerate() {
            if token_strides.len() > u32::MAX as usize {
                exceeds_u32_limits = true;
                break;
            }
            for (s_idx, stride) in token_strides.iter().enumerate() {
                let len = stride.row_ids.len();
                if len == 0 {
                    continue;
                }
                if len > u32::MAX as usize {
                    exceeds_u32_limits = true;
                    break;
                }
                total_entries = total_entries.saturating_add(len);
                let key = (stride.row_ids.as_ptr() as usize, len);
                match unique_index.get(&key) {
                    Some(&u_idx) => unique_buffers[u_idx].ref_count += 1,
                    None => {
                        let u_idx = unique_buffers.len();
                        unique_index.insert(key, u_idx);
                        unique_buffers.push(UniqueBuffer {
                            sample_token: token,
                            sample_stride: s_idx,
                            ref_count: 1,
                            splits: Vec::new(),
                        });
                    }
                }
            }
            if exceeds_u32_limits {
                break;
            }
        }

        if total_entries == 0 {
            return Ok((
                PartitionPlan::Partitioned(Self::empty(strides, missing_similarities)),
                0,
            ));
        }

        let max_descriptors = total_entries / MIN_ENTRIES_PER_DESCRIPTOR;
        let max_buckets = MAX_BASE_BUCKETS.max(total_entries / 8);
        if exceeds_u32_limits || max_descriptors == 0 {
            return Ok((
                PartitionPlan::Fallback {
                    strides,
                    missing_similarities,
                },
                0,
            ));
        }

        // Pass 2 (streaming discovery with early abort before storing any
        // over-budget split): split each unique sorted `row_ids` buffer into
        // contiguous `row_id >> BUCKET_BITS` ranges via galloping search.
        let mut running_descriptors = 0usize;
        let mut stored_splits = 0usize;
        let mut bucket_map: HashMap<u64, u32> = HashMap::new();
        let mut bucket_keys: Vec<u64> = Vec::new();
        let mut bucket_slice_counts: Vec<usize> = Vec::new();
        let mut bucket_entries: Vec<usize> = Vec::new();

        for u in &mut unique_buffers {
            let ids = &strides[u.sample_token][u.sample_stride].row_ids;
            let mut i = 0usize;
            while i < ids.len() {
                let bkey = ids[i] >> BUCKET_BITS;
                let mut step = 1usize;
                let mut hi = i + 1;
                while hi < ids.len() && (ids[hi] >> BUCKET_BITS) == bkey {
                    step <<= 1;
                    hi = (i + step).min(ids.len());
                }
                let lo = i + (step >> 1);
                let end = lo + ids[lo..hi].partition_point(|&id| (id >> BUCKET_BITS) == bkey);

                running_descriptors = running_descriptors.saturating_add(u.ref_count);
                if running_descriptors > max_descriptors {
                    return Ok((
                        PartitionPlan::Fallback {
                            strides,
                            missing_similarities,
                        },
                        stored_splits,
                    ));
                }

                let bidx = match bucket_map.get(&bkey) {
                    Some(&bidx) => bidx,
                    None => {
                        if bucket_keys.len() >= max_buckets
                            || bucket_keys.len() >= u32::MAX as usize
                        {
                            return Ok((
                                PartitionPlan::Fallback {
                                    strides,
                                    missing_similarities,
                                },
                                stored_splits,
                            ));
                        }
                        let bidx = bucket_keys.len() as u32;
                        bucket_map.insert(bkey, bidx);
                        bucket_keys.push(bkey);
                        bucket_slice_counts.push(0);
                        bucket_entries.push(0);
                        bidx
                    }
                };
                bucket_slice_counts[bidx as usize] += u.ref_count;
                bucket_entries[bidx as usize] += (end - i) * u.ref_count;
                u.splits.push((bidx, i as u32, end as u32));
                stored_splits += 1;
                i = end;
            }
        }

        // Pass 3: build exact-sized CSR bucket layout in ascending token order.
        let num_buckets = bucket_keys.len();
        let mut bucket_offsets = Vec::with_capacity(num_buckets + 1);
        let mut offset = 0usize;
        bucket_offsets.push(0);
        for &count in &bucket_slice_counts {
            offset += count;
            bucket_offsets.push(offset);
        }
        debug_assert_eq!(offset, running_descriptors);

        let mut write_pos = bucket_offsets[..num_buckets].to_vec();
        let mut slices = vec![
            BucketSlice {
                token: 0,
                stride_idx: 0,
                start: 0,
                end: 0,
            };
            running_descriptors
        ];

        for (token, token_strides) in strides.iter().enumerate() {
            for (s_idx, stride) in token_strides.iter().enumerate() {
                let len = stride.row_ids.len();
                if len == 0 {
                    continue;
                }
                let u_idx = unique_index[&(stride.row_ids.as_ptr() as usize, len)];
                for &(bidx, start, end) in &unique_buffers[u_idx].splits {
                    let pos = write_pos[bidx as usize];
                    write_pos[bidx as usize] = pos + 1;
                    slices[pos] = BucketSlice {
                        token: token as u32,
                        stride_idx: s_idx as u32,
                        start,
                        end,
                    };
                }
            }
        }

        // Precompute exact left-to-right f32 fold of `missing_similarities[0..t]`.
        let mut missing_prefix = Vec::with_capacity(num_tokens + 1);
        let mut acc = 0.0_f32;
        missing_prefix.push(acc);
        for &m in &missing_similarities {
            acc += m;
            missing_prefix.push(acc);
        }

        Ok((
            PartitionPlan::Partitioned(Self {
                strides,
                missing_similarities,
                missing_prefix,
                bucket_keys,
                bucket_offsets,
                bucket_entries,
                slices,
                total_entries,
            }),
            stored_splits,
        ))
    }

    fn empty(strides: Vec<Vec<Stride>>, missing_similarities: Vec<f32>) -> Self {
        Self {
            strides,
            missing_similarities,
            missing_prefix: Vec::new(),
            bucket_keys: Vec::new(),
            bucket_offsets: vec![0],
            bucket_entries: Vec::new(),
            slices: Vec::new(),
            total_entries: 0,
        }
    }

    /// Number of distinct document-ID buckets in this plan.
    pub fn num_buckets(&self) -> usize {
        self.bucket_keys.len()
    }

    /// Total number of `(row_id, similarity)` observations across all strides.
    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    /// Total number of expanded `BucketSlice` descriptors stored in this plan.
    pub fn num_descriptors(&self) -> usize {
        self.slices.len()
    }

    /// Number of query tokens in this plan.
    pub fn num_query_tokens(&self) -> usize {
        self.missing_similarities.len()
    }

    /// Partition `0..self.num_buckets()` into at most `max_ranges` contiguous
    /// ranges with balanced observation counts for parallel reduction.
    pub fn split_bucket_ranges(&self, max_ranges: usize) -> Vec<Range<usize>> {
        let num_buckets = self.bucket_keys.len();
        if num_buckets == 0 {
            return Vec::new();
        }
        let target_ranges = max_ranges.clamp(1, num_buckets);
        if target_ranges == 1 {
            return vec![0..num_buckets];
        }
        let target_per_range = self.total_entries.div_ceil(target_ranges).max(1);
        let mut ranges = Vec::with_capacity(target_ranges);
        let mut start = 0usize;
        let mut acc = 0usize;
        for bidx in 0..num_buckets {
            acc += self.bucket_entries[bidx];
            let remaining_buckets = num_buckets - (bidx + 1);
            let remaining_ranges = target_ranges - ranges.len();
            if remaining_ranges > 1
                && (acc >= target_per_range || remaining_buckets < remaining_ranges)
            {
                ranges.push(start..bidx + 1);
                start = bidx + 1;
                acc = 0;
            }
        }
        if start < num_buckets {
            ranges.push(start..num_buckets);
        }
        ranges
    }

    /// Reduce the buckets in `bucket_range` to their top `k` eligible documents,
    /// best first, with the exact `f32` ascending token-order sum and
    /// tie-breaking of [`merge_strides`] + [`top_k_documents`].
    pub fn reduce_buckets(
        &self,
        bucket_range: Range<usize>,
        is_eligible: impl Fn(f32) -> bool,
        k: usize,
    ) -> Vec<(u64, f32)> {
        let start_b = bucket_range.start.min(self.bucket_keys.len());
        let end_b = bucket_range.end.min(self.bucket_keys.len());
        if k == 0 || start_b >= end_b {
            return Vec::new();
        }

        let mut slots = vec![
            ReductionSlot {
                last_token: UNTOUCHED_TOKEN,
                max_sim: 0.0,
                sum: 0.0,
            };
            BUCKET_WIDTH
        ];
        let mut touched: Vec<u16> = Vec::with_capacity(1024);
        // Grows on demand: k can be far larger than the number of rows.
        let mut top: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();

        for bidx in start_b..end_b {
            let base_id = self.bucket_keys[bidx] << BUCKET_BITS;
            let slice_start = self.bucket_offsets[bidx];
            let slice_end = self.bucket_offsets[bidx + 1];

            for slice in &self.slices[slice_start..slice_end] {
                let token = slice.token;
                let stride = &self.strides[token as usize][slice.stride_idx as usize];
                let row_ids = &stride.row_ids[slice.start as usize..slice.end as usize];
                let sims = &stride.similarities[slice.start as usize..slice.end as usize];

                for (&row_id, &sim) in row_ids.iter().zip(sims.iter()) {
                    let idx = (row_id & BUCKET_MASK) as usize;
                    // SAFETY: `BUCKET_MASK == BUCKET_WIDTH - 1` and `slots.len() == BUCKET_WIDTH`.
                    let slot = unsafe { slots.get_unchecked_mut(idx) };
                    if slot.last_token == token {
                        slot.max_sim = slot.max_sim.max(sim);
                    } else {
                        if slot.last_token == UNTOUCHED_TOKEN {
                            touched.push(idx as u16);
                            slot.sum = self.missing_prefix[token as usize];
                        } else {
                            let mut s = slot.sum + slot.max_sim;
                            for &m in &self.missing_similarities
                                [(slot.last_token as usize + 1)..(token as usize)]
                            {
                                s += m;
                            }
                            slot.sum = s;
                        }
                        slot.max_sim = sim;
                        slot.last_token = token;
                    }
                }
            }

            for &idx in &touched {
                // SAFETY: `idx` was pushed from `row_id & BUCKET_MASK < BUCKET_WIDTH`.
                let slot = unsafe { slots.get_unchecked_mut(idx as usize) };
                let mut score = slot.sum + slot.max_sim;
                for &m in &self.missing_similarities[(slot.last_token as usize + 1)..] {
                    score += m;
                }
                slot.last_token = UNTOUCHED_TOKEN;

                if !is_eligible(score) {
                    continue;
                }
                let candidate = Candidate {
                    score,
                    row_id: base_id | (idx as u64),
                };
                if top.len() < k {
                    top.push(Reverse(candidate));
                } else if let Some(&Reverse(worst)) = top.peek()
                    && candidate > worst
                {
                    top.pop();
                    top.push(Reverse(candidate));
                }
            }
            touched.clear();
        }

        top.into_sorted_vec()
            .into_iter()
            .map(|Reverse(candidate)| (candidate.row_id, candidate.score))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use lance_arrow::FixedSizeListArrayExt;
    use rstest::rstest;

    #[rstest]
    #[case::fewer_than_all(vec![0.1, 0.9, 0.5, 0.7], 2, vec![1, 3])]
    #[case::all(vec![0.1, 0.9, 0.5], 3, vec![1, 2, 0])]
    #[case::oversized(vec![0.1, 0.9], 5, vec![1, 0])]
    #[case::zero(vec![0.1, 0.9], 0, vec![])]
    #[case::ties_prefer_lower_id(vec![0.5, 0.5, 0.5], 2, vec![0, 1])]
    fn test_probe_partitions(
        #[case] similarities: Vec<f32>,
        #[case] nprobe: usize,
        #[case] expected: Vec<u32>,
    ) {
        assert_eq!(probe_partitions(&similarities, nprobe), expected);
    }

    #[rstest]
    // Walk: 0.9 (4) -> 0.7 (3) -> 0.5 (10) -> 0.1 (2).
    #[case::inside_first(1, 0.9)]
    #[case::exactly_first(4, 0.9)]
    #[case::skips_into_second(5, 0.7)]
    #[case::exactly_second(7, 0.7)]
    #[case::inside_third(8, 0.5)]
    #[case::last(18, 0.1)]
    #[case::exceeds_total(1000, 0.1)]
    #[case::zero(0, 0.0)]
    fn test_missing_similarity_walks_partition_chunks(
        #[case] imputation_rank: usize,
        #[case] expected: f32,
    ) {
        let similarities = [0.5, 0.1, 0.9, 0.7];
        let sizes = [10, 2, 4, 3];
        assert_eq!(
            missing_similarity(&similarities, &sizes, imputation_rank).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::below_first_step(124_999, 256, 10, 0)]
    #[case::first_step(125_000, 256, 10, 1000)]
    #[case::truncates(2_000_000, 4096, 10, 4000)]
    #[case::last_scaled_partition_count(2_000_000, 1 << 16, 10, 4000)]
    #[case::fixed_small_k(2_000_000, (1 << 16) + 1, 100, 50_000)]
    #[case::fixed_large_k(2_000_000, (1 << 16) + 1, 101, 100_000)]
    fn test_default_imputation_rank(
        #[case] num_tokens: u64,
        #[case] num_partitions: usize,
        #[case] k: usize,
        #[case] expected: usize,
    ) {
        assert_eq!(
            default_imputation_rank(num_tokens, num_partitions, k),
            expected
        );
    }

    #[test]
    fn test_missing_similarity_skips_empty_partitions() {
        let similarities = [0.9, 0.8, 0.3];
        let sizes = [0, 0, 1];
        assert_eq!(missing_similarity(&similarities, &sizes, 1).unwrap(), 0.3);
    }

    /// Spans several lazily sorted chunks and compares against a full sort.
    #[test]
    fn test_missing_similarity_matches_full_walk() {
        let num_partitions = 1000;
        let similarities = (0..num_partitions)
            .map(|k| ((k * 7919) % num_partitions) as f32 / num_partitions as f32)
            .collect::<Vec<_>>();
        let sizes = (0..num_partitions)
            .map(|k| (k % 5) as u32)
            .collect::<Vec<_>>();

        let mut order = (0..num_partitions as u32).collect::<Vec<_>>();
        order.sort_by(by_similarity_desc(&similarities));
        for imputation_rank in [1, 63, 64, 65, 500, 1500, 1999, 2000, 5000] {
            let mut population = 0;
            let expected = order
                .iter()
                .find(|&&k| {
                    population += sizes[k as usize] as usize;
                    population >= imputation_rank
                })
                .map(|&k| similarities[k as usize])
                .unwrap_or(similarities[*order.last().unwrap() as usize]);
            assert_eq!(
                missing_similarity(&similarities, &sizes, imputation_rank).unwrap(),
                expected,
                "imputation_rank={imputation_rank}"
            );
        }
    }

    #[rstest]
    #[case::length_mismatch(vec![0.1, 0.2], vec![1], 1)]
    #[case::empty(vec![], vec![], 1)]
    fn test_missing_similarity_rejects_invalid_input(
        #[case] similarities: Vec<f32>,
        #[case] sizes: Vec<u32>,
        #[case] imputation_rank: usize,
    ) {
        let err = missing_similarity(&similarities, &sizes, imputation_rank).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[test]
    fn test_centroid_similarities_sliced_and_float64() {
        let centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float64Array::from(vec![9.0, 9.0, 1.0, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap()
        .slice(1, 2);
        assert_eq!(
            centroid_similarities(&[1.0, 1.0], &centroids).unwrap(),
            vec![3.0, 7.0]
        );

        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 2.0]), 2).unwrap();
        let err = centroid_similarities(&[1.0], &centroids).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    fn stride(row_ids: Vec<u64>, similarities: Vec<f32>) -> Stride {
        Stride {
            row_ids: row_ids.into(),
            similarities,
        }
    }

    /// Scores every observed document by the definition and sorts them all.
    fn brute_force_top_k(
        strides: &[Vec<Stride>],
        missing_similarities: &[f32],
        k: usize,
    ) -> Vec<(u64, f32)> {
        let mut rows = strides
            .iter()
            .flatten()
            .flat_map(|s| s.row_ids.iter().copied())
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows.dedup();
        let mut scored = rows
            .into_iter()
            .map(|row_id| {
                let score = strides
                    .iter()
                    .zip(missing_similarities)
                    .map(|(token_strides, &missing)| {
                        token_strides
                            .iter()
                            .filter_map(|s| {
                                s.row_ids
                                    .binary_search(&row_id)
                                    .ok()
                                    .map(|position| s.similarities[position])
                            })
                            .reduce(f32::max)
                            .unwrap_or(missing)
                    })
                    .sum::<f32>();
                (row_id, score)
            })
            .collect::<Vec<_>>();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    /// Four query tokens with three strides each over 40 rows; integer-valued
    /// similarities keep every summation order exact.
    fn sample_strides() -> Vec<Vec<Stride>> {
        (0..4_u64)
            .map(|token| {
                (0..3)
                    .map(|partition| {
                        let row_ids = (0..40_u64)
                            .filter(|row| (row * 7 + token * 3 + partition) % 5 == 0)
                            .collect::<Vec<_>>();
                        let similarities = row_ids
                            .iter()
                            .map(|row| ((row * 13 + token * 5 + partition) % 11) as f32)
                            .collect();
                        stride(row_ids, similarities)
                    })
                    .collect()
            })
            .collect()
    }

    #[rstest]
    #[case::fewer_than_k(10)]
    #[case::exactly_k(30)]
    #[case::truncated(5)]
    #[case::one(1)]
    #[case::unbounded(usize::MAX)]
    fn test_top_k_documents_matches_brute_force(#[case] k: usize) {
        let strides = sample_strides();
        let missing = [1.0, 2.0, 0.0, 3.0];
        let token_scores = strides
            .iter()
            .map(|token_strides| merge_strides(token_strides).unwrap())
            .collect::<Vec<_>>();
        let expected = brute_force_top_k(&strides, &missing, k);
        assert_eq!(
            top_k_documents(&token_scores, &missing, .., |_| true, k).unwrap(),
            expected
        );
        // Splitting by row range and merging the parts gives the same top k.
        for max_ranges in [1, 2, 3, 7, 100] {
            let tops = split_row_ids(&token_scores, max_ranges)
                .into_iter()
                .map(|rows| top_k_documents(&token_scores, &missing, rows, |_| true, k).unwrap());
            assert_eq!(merge_top_k(tops, k), expected, "max_ranges={max_ranges}");
        }
    }

    #[rstest]
    #[case::one_range(1)]
    #[case::several(4)]
    #[case::more_than_rows(1000)]
    fn test_split_row_ids_partitions_rows(#[case] max_ranges: usize) {
        let token_scores = sample_strides()
            .iter()
            .map(|token_strides| merge_strides(token_strides).unwrap())
            .collect::<Vec<_>>();
        let ranges = split_row_ids(&token_scores, max_ranges);
        assert!(!ranges.is_empty() && ranges.len() <= max_ranges);
        for row in token_scores.iter().flat_map(|s| s.row_ids.iter()) {
            assert_eq!(
                ranges.iter().filter(|range| range.contains(row)).count(),
                1,
                "row {row}"
            );
        }
        assert_eq!(
            split_row_ids(&[], max_ranges),
            vec![(Bound::Unbounded, Bound::Unbounded)]
        );
    }

    #[rstest]
    #[case::no_strides(vec![], stride(vec![], vec![]))]
    #[case::single(vec![stride(vec![3], vec![0.5])], stride(vec![3], vec![0.5]))]
    #[case::keeps_max(
        vec![stride(vec![1, 4], vec![0.5, 0.25]), stride(vec![], vec![]), stride(vec![4, 6], vec![0.75, 0.0])],
        stride(vec![1, 4, 6], vec![0.5, 0.75, 0.0])
    )]
    fn test_merge_strides(#[case] strides: Vec<Stride>, #[case] expected: Stride) {
        assert_eq!(merge_strides(&strides).unwrap(), expected);
    }

    #[rstest]
    #[case::zero_k(vec![stride(vec![1], vec![0.5])], vec![0.0], 0)]
    #[case::no_rows(vec![stride(vec![], vec![]), stride(vec![], vec![])], vec![0.1, 0.2], 3)]
    fn test_top_k_documents_empty(
        #[case] token_scores: Vec<Stride>,
        #[case] missing: Vec<f32>,
        #[case] k: usize,
    ) {
        assert!(
            top_k_documents(&token_scores, &missing, .., |_| true, k)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn test_top_k_documents_skips_ineligible_scores() {
        let token_scores = [stride(vec![1, 2, 3, 4], vec![0.9, 0.8, 0.3, 0.2])];
        // Only scores at most 0.5 compete, so the two best rows do not crowd
        // them out of a top 2.
        let top = top_k_documents(&token_scores, &[0.0], .., |score| score <= 0.5, 2).unwrap();
        assert_eq!(top, vec![(3, 0.3), (4, 0.2)]);
    }

    #[test]
    fn test_top_k_documents_scores_without_cancellation() {
        // Row 7 is observed by every token, row 8 by every token but the last.
        let num_tokens = 32;
        let token_scores = (0..num_tokens)
            .map(|token| {
                if token + 1 < num_tokens {
                    stride(vec![7, 8], vec![1.0, 0.9])
                } else {
                    stride(vec![7], vec![1.0])
                }
            })
            .collect::<Vec<_>>();
        let missing = vec![0.3; num_tokens];
        let top = top_k_documents(&token_scores, &missing, .., |_| true, 2).unwrap();
        // An exact match scores exactly one per token, i.e. distance zero.
        assert_eq!(top[0], (7, num_tokens as f32));
        let expected = (0..num_tokens - 1).fold(0.0_f32, |score, _| score + 0.9) + 0.3;
        assert_eq!(top[1], (8, expected));
    }

    #[test]
    fn test_top_k_documents_ties_prefer_lower_row_id() {
        let token_scores = [stride(vec![3, 5, 9], vec![1.0, 1.0, 1.0])];
        let top = top_k_documents(&token_scores, &[0.0], .., |_| true, 2).unwrap();
        assert_eq!(top, vec![(3, 1.0), (5, 1.0)]);
        assert_eq!(
            merge_top_k([vec![(9, 1.0)], vec![(3, 1.0), (5, 0.5)]], 2),
            vec![(3, 1.0), (9, 1.0)]
        );
    }

    #[rstest]
    #[case::token_count_mismatch(vec![stride(vec![], vec![])], vec![0.1, 0.2])]
    #[case::ragged_stride(vec![stride(vec![1, 2], vec![0.5])], vec![0.1])]
    fn test_top_k_documents_rejects_invalid_input(
        #[case] token_scores: Vec<Stride>,
        #[case] missing: Vec<f32>,
    ) {
        let err = top_k_documents(&token_scores, &missing, .., |_| true, 3).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[test]
    fn test_merge_strides_rejects_ragged_stride() {
        let err = merge_strides(&[stride(vec![1, 2], vec![0.5])]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    fn sorted_merge_oracle(
        strides: &[Vec<Stride>],
        missing: &[f32],
        is_eligible: impl Fn(f32) -> bool,
        k: usize,
    ) -> Vec<(u64, f32)> {
        let token_scores = strides
            .iter()
            .map(|token_strides| merge_strides(token_strides).unwrap())
            .collect::<Vec<_>>();
        top_k_documents(&token_scores, missing, .., is_eligible, k).unwrap()
    }

    fn assert_bit_exact(actual: &[(u64, f32)], expected: &[(u64, f32)], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (idx, (&(ar, ascore), &(er, escore))) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                (ar, ascore.to_bits()),
                (er, escore.to_bits()),
                "{ctx}: mismatch at rank {idx}: got ({ar}, {ascore:?}) expected ({er}, {escore:?})"
            );
        }
    }

    /// Order-sensitive f32 accumulation: `(0.1 + 0.4) + 0.4 != (0.4 + 0.4) + 0.1`
    /// in IEEE-754 f32; partitioned reduction must match left-to-right token order
    /// bit-for-bit, including exact-match zero distance and exclusive range bounds.
    #[test]
    fn test_partitioned_f32_order_and_non_cancellation_bit_exact() {
        // Dense pad rows ensure the plan passes the >=4 entries/descriptor density gate.
        let mut rids: Vec<u64> = (1..=8).collect();
        let make_token = |s1: f32, s2: f32| {
            let mut sims = vec![0.0_f32; rids.len()];
            sims[0] = s1;
            sims[1] = s2;
            vec![stride(rids.clone(), sims)]
        };
        let strides = vec![
            make_token(0.1, 0.4),
            make_token(0.4, 0.4),
            make_token(0.4, 0.1),
        ];
        let missing = vec![0.0_f32; 3];
        let expected = sorted_merge_oracle(&strides, &missing, |_| true, 2);
        assert_eq!(expected[0].0, 2); // row 2 wins under left-to-right f32 fold
        let every_row = sorted_merge_oracle(&strides, &missing, |_| true, usize::MAX);
        assert_eq!(every_row.len(), 8);

        let PartitionPlan::Partitioned(plan) = PartitionedStrides::plan(strides, missing).unwrap()
        else {
            panic!("expected partitioned plan");
        };
        let actual = plan.reduce_buckets(0..plan.num_buckets(), |_| true, 2);
        assert_bit_exact(&actual, &expected, "order_sensitive_f32");
        let actual = plan.reduce_buckets(0..plan.num_buckets(), |_| true, usize::MAX);
        assert_bit_exact(&actual, &every_row, "k_beyond_rows");

        // 32-token non-cancellation + exclusive DistanceRange upper bound on row 8.
        let num_tokens = 32usize;
        rids = (0..16).collect();
        let strides = (0..num_tokens)
            .map(|token| {
                if token + 1 < num_tokens {
                    let mut sims = vec![0.1_f32; 16];
                    sims[7] = 1.0;
                    sims[8] = 0.9;
                    vec![stride(rids.clone(), sims)]
                } else {
                    let row_ids: Vec<u64> = (0..16).filter(|&r| r != 8).collect();
                    let mut sims = vec![0.1_f32; row_ids.len()];
                    sims[7] = 1.0;
                    vec![stride(row_ids, sims)]
                }
            })
            .collect::<Vec<_>>();
        let missing = vec![0.3_f32; num_tokens];
        let expected = sorted_merge_oracle(&strides, &missing, |_| true, 4);
        assert_eq!(expected[0], (7, num_tokens as f32));
        // Exclusive upper bound between f32-fold distance (3.80000877) and f64 distance (3.80000114)
        let eligible = |score: f32| (num_tokens as f32 - score) < 3.800005;
        let expected_filtered = sorted_merge_oracle(&strides, &missing, eligible, 4);

        let PartitionPlan::Partitioned(plan) = PartitionedStrides::plan(strides, missing).unwrap()
        else {
            panic!("expected partitioned plan");
        };
        assert_bit_exact(
            &plan.reduce_buckets(0..plan.num_buckets(), |_| true, 4),
            &expected,
            "32tok_unfiltered",
        );
        assert_bit_exact(
            &plan.reduce_buckets(0..plan.num_buckets(), eligible, 4),
            &expected_filtered,
            "32tok_range_filtered",
        );
    }

    /// Observed tokens must not be polluted by NaN/Inf missing similarities,
    /// and same-token NaN strides must recover finite similarities via `f32::max`.
    #[test]
    fn test_partitioned_nan_inf_and_u64_max_boundary() {
        let near_max = vec![
            u64::MAX - 7,
            u64::MAX - 6,
            u64::MAX - 5,
            u64::MAX - 4,
            u64::MAX - 3,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        // Token 0 has a NaN stride followed by a finite stride; missing[0] is NaN, missing[1] is +Inf.
        let strides = vec![
            vec![
                stride(near_max.clone(), vec![f32::NAN; 8]),
                stride(
                    near_max.clone(),
                    vec![0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5, 0.9],
                ),
            ],
            vec![stride(
                near_max,
                vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            )],
        ];
        let missing = vec![f32::NAN, f32::INFINITY];
        let expected = sorted_merge_oracle(&strides, &missing, |_| true, 8);
        assert!(expected.iter().all(|(_, s)| s.is_finite()));

        let PartitionPlan::Partitioned(plan) = PartitionedStrides::plan(strides, missing).unwrap()
        else {
            panic!("expected partitioned plan");
        };
        let actual = plan.reduce_buckets(0..plan.num_buckets(), |_| true, 8);
        assert_bit_exact(&actual, &expected, "nan_inf_u64_max");
    }

    /// Multi-bucket reduction across multiple fragments with missing tokens and
    /// `split_bucket_ranges` merged via `merge_top_k` matches baseline bit-for-bit.
    #[test]
    fn test_partitioned_multi_bucket_ranges_bit_exact() {
        let mut strides = Vec::new();
        let num_tokens = 12usize;
        let frags = [0_u64, 1, 5, 17];
        let mut observed_tokens: std::collections::HashMap<u64, std::collections::HashSet<usize>> =
            std::collections::HashMap::new();
        for token in 0..num_tokens {
            let mut token_strides = Vec::new();
            for part in 0..4usize {
                let mut row_ids = Vec::new();
                let mut sims = Vec::new();
                for &frag in &frags {
                    // Span two 16K buckets per fragment
                    for bucket_off in [0_u64, 20_000] {
                        for local in 0..64_u64 {
                            // Omit 3 tokens per row across all partitions so every row exercises
                            // leading, interior, or trailing missing-similarity folds.
                            if token % 4 == ((local + frag) % 4) as usize {
                                continue;
                            }
                            if (local + token as u64 * 3 + part as u64 * 5 + frag).is_multiple_of(3)
                            {
                                let rid = (frag << 32) | (bucket_off + local);
                                observed_tokens.entry(rid).or_default().insert(token);
                                row_ids.push(rid);
                                sims.push(
                                    ((rid.wrapping_mul(17) ^ (token as u64 * 131 + part as u64))
                                        % 1000) as f32
                                        * 0.001,
                                );
                            }
                        }
                    }
                }
                token_strides.push(stride(row_ids, sims));
            }
            strides.push(token_strides);
        }
        assert!(!observed_tokens.is_empty());
        assert!(
            observed_tokens
                .values()
                .all(|toks| !toks.is_empty() && toks.len() < num_tokens),
            "every row in the multi-bucket fixture must have at least one missing token"
        );
        let missing: Vec<f32> = (0..num_tokens).map(|t| 0.13 + t as f32 * 0.023).collect();
        let eligible = |score: f32| score <= (num_tokens as f32) * 0.75;
        let expected = sorted_merge_oracle(&strides, &missing, eligible, 25);

        let PartitionPlan::Partitioned(plan) = PartitionedStrides::plan(strides, missing).unwrap()
        else {
            panic!("expected partitioned plan");
        };
        assert!(plan.num_buckets() >= 8);
        assert!(plan.num_descriptors() * MIN_ENTRIES_PER_DESCRIPTOR <= plan.total_entries());

        for max_ranges in [1, 2, 3, 4, 8, 32] {
            let ranges = plan.split_bucket_ranges(max_ranges);
            let expected_max = max_ranges.min(plan.num_buckets());
            assert!(!ranges.is_empty() && ranges.len() <= expected_max);
            if max_ranges >= 2 {
                assert!(
                    ranges.len() >= 2,
                    "expected multiple ranges for max_ranges={max_ranges}, got {}",
                    ranges.len()
                );
            }
            let tops = ranges
                .into_iter()
                .map(|r| plan.reduce_buckets(r, eligible, 25))
                .collect::<Vec<_>>();
            let actual = merge_top_k(tops, 25);
            assert_bit_exact(&actual, &expected, &format!("max_ranges={max_ranges}"));
        }
    }

    /// Both shared-buffer sparse strides (1,024 buckets × 1 row × 32 shared tokens)
    /// and unshared sparse strides must abort during streaming discovery and return
    /// original validated inputs via `PartitionPlan::Fallback`.
    #[test]
    fn test_partitioned_sparse_fallback_shared_and_unshared() {
        // 1. Shared-buffer sparse: 1,024 distant buckets, 1 row each, shared across 32 tokens.
        let shared_ids: Arc<[u64]> = (0..1024_u64)
            .map(|b| b << BUCKET_BITS)
            .collect::<Vec<_>>()
            .into();
        let shared_strides: Vec<Vec<Stride>> = (0..32)
            .map(|t| {
                vec![Stride {
                    row_ids: shared_ids.clone(),
                    similarities: vec![0.5 + t as f32 * 0.001; 1024],
                }]
            })
            .collect();
        let missing = vec![0.1_f32; 32];
        let (plan, stored_splits) =
            PartitionedStrides::plan_inner(shared_strides, missing).unwrap();
        let max_desc = (32 * 1024) / MIN_ENTRIES_PER_DESCRIPTOR;
        assert!(
            stored_splits * 32 <= max_desc,
            "streaming abort must stop before storing over-budget shared splits: stored={stored_splits}, max_desc={max_desc}"
        );
        match plan {
            PartitionPlan::Fallback {
                strides,
                missing_similarities,
            } => {
                assert_eq!(strides.len(), 32);
                assert_eq!(missing_similarities.len(), 32);
                assert!(Arc::ptr_eq(&strides[0][0].row_ids, &shared_ids));
            }
            PartitionPlan::Partitioned(_) => panic!("shared sparse strides must trigger fallback"),
        }

        // 2. Unshared sparse: 16 tokens × 8 distinct strides, each with 32 rows in 32 distant buckets.
        let unshared_strides: Vec<Vec<Stride>> = (0..16)
            .map(|t| {
                (0..8)
                    .map(|s| {
                        let base = ((t * 8 + s) * 32) as u64;
                        let ids: Vec<u64> =
                            (0..32_u64).map(|i| (base + i) << BUCKET_BITS).collect();
                        stride(ids, vec![0.4; 32])
                    })
                    .collect()
            })
            .collect();
        let missing = vec![0.2_f32; 16];
        let (plan, stored_splits) =
            PartitionedStrides::plan_inner(unshared_strides, missing).unwrap();
        let max_desc = (16 * 8 * 32) / MIN_ENTRIES_PER_DESCRIPTOR;
        assert_eq!(
            stored_splits, max_desc,
            "streaming abort must stop immediately before storing split #{}+1",
            max_desc
        );
        match plan {
            PartitionPlan::Fallback {
                strides,
                missing_similarities,
            } => {
                assert_eq!(strides.len(), 16);
                assert_eq!(missing_similarities.len(), 16);
            }
            PartitionPlan::Partitioned(_) => {
                panic!("unshared sparse strides must trigger fallback")
            }
        }
    }

    #[test]
    fn test_partitioned_validation_rejects_invalid_inputs() {
        let err = PartitionedStrides::plan(vec![vec![]], vec![0.1, 0.2]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        let err = PartitionedStrides::plan(vec![vec![stride(vec![1, 2], vec![0.5])]], vec![0.1])
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        let PartitionPlan::Partitioned(empty) = PartitionedStrides::plan(vec![], vec![]).unwrap()
        else {
            panic!("empty should not fallback");
        };
        assert_eq!(empty.num_buckets(), 0);
        assert!(empty.reduce_buckets(0..1, |_| true, 10).is_empty());
    }
}

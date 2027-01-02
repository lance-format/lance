// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::InvertedPartition;
use std::collections::HashMap;
use std::sync::Arc;

// the Scorer trait is used to calculate the score of a token in a document
// in general, the score is calculated as:
// sum over all query_weight(query_token) * doc_weight(freq, doc_tokens)
pub trait Scorer: Send + Sync {
    fn query_weight(&self, token: &str) -> f32;
    fn doc_weight(&self, freq: u32, doc_tokens: u32) -> f32;

    /// Finite upper bound for every non-negative value returned by
    /// [`Self::doc_weight`]. Used for postings without impact data and as
    /// the default for [`Self::impact_doc_weight_upper_bound`]. Return `None`
    /// if the scorer cannot provide a finite bound.
    fn doc_weight_upper_bound(&self) -> Option<f32> {
        None
    }

    /// Bound all evaluated weights for frequencies up to `max_freq` and
    /// document lengths of at least `min_doc_tokens`. The default uses
    /// [`Self::doc_weight_upper_bound`] or disables impact pruning.
    /// Override this method for tighter bounds. Evaluating `doc_weight` at
    /// the corner is safe only if the actual floating-point weights never
    /// decrease with frequency or increase with document length.
    fn impact_doc_weight_upper_bound(&self, _max_freq: u32, _min_doc_tokens: u32) -> f32 {
        finite_doc_weight_upper_bound(self).unwrap_or(f32::INFINITY)
    }

    /// Stable identity for the corpus-level inputs used by [`Self::doc_weight`].
    ///
    /// Implementations should return `Some` only when equal keys guarantee the
    /// same document weight and impact bound for every `(freq, doc_tokens)`
    /// pair. Scorers without such an identity keep impact bounds in the
    /// query-local cache only.
    fn doc_weight_cache_key(&self) -> Option<u64> {
        None
    }

    /// The doc-length-dependent BM25 denominator addend, when `doc_weight`
    /// factors as `(K1 + 1) * freq / (freq + addend)`; `None` for scorers
    /// without that shape. Scoring hot loops use this to bake a per-norm-code
    /// addend cache (Lucene's norm cache), which is bit-identical to calling
    /// `doc_weight` because both paths evaluate the same expressions.
    fn doc_norm(&self, doc_tokens: u32) -> Option<f32> {
        let _ = doc_tokens;
        None
    }
}

#[inline]
pub(super) fn finite_doc_weight_upper_bound<S: Scorer + ?Sized>(scorer: &S) -> Option<f32> {
    scorer
        .doc_weight_upper_bound()
        .filter(|&bound| bound.is_finite() && bound >= 0.0)
}

impl<T: Scorer + ?Sized> Scorer for Arc<T> {
    fn query_weight(&self, token: &str) -> f32 {
        self.as_ref().query_weight(token)
    }

    fn doc_weight(&self, freq: u32, doc_tokens: u32) -> f32 {
        self.as_ref().doc_weight(freq, doc_tokens)
    }

    fn doc_weight_upper_bound(&self) -> Option<f32> {
        self.as_ref().doc_weight_upper_bound()
    }

    fn impact_doc_weight_upper_bound(&self, max_freq: u32, min_doc_tokens: u32) -> f32 {
        self.as_ref()
            .impact_doc_weight_upper_bound(max_freq, min_doc_tokens)
    }

    fn doc_weight_cache_key(&self) -> Option<u64> {
        self.as_ref().doc_weight_cache_key()
    }

    fn doc_norm(&self, doc_tokens: u32) -> Option<f32> {
        self.as_ref().doc_norm(doc_tokens)
    }
}

/// The frequency-dependent half of the BM25 doc weight; `doc_norm` is the
/// doc-length addend (from [`Scorer::doc_norm`] or a per-norm-code cache).
#[inline]
pub(super) fn bm25_doc_weight_with_norm(freq: u32, doc_norm: f32) -> f32 {
    bm25_tf_factor(freq as f32, doc_norm)
}

/// Flat search uses u64 counts and combined fields can have fractional counts.
/// Keep both on the same f32 evaluation path as indexed BM25.
#[inline]
pub(super) fn bm25_tf_factor(freq: f32, doc_norm: f32) -> f32 {
    (K1 + 1.0) * freq / (freq + doc_norm)
}

// BM25 parameters
pub const K1: f32 = 1.2;
pub const B: f32 = 0.75;

// The f32 multiply/add/divide sequence in `bm25_doc_weight_with_norm` can
// round one ULP above the mathematical K1 + 1 limit.  Keep two ULPs of room so
// every scorer-independent pruning bound remains conservative after its final
// multiplication by the query weight.
pub(super) const BM25_DOC_WEIGHT_UPPER_BOUND: f32 = f32::from_bits((K1 + 1.0).to_bits() + 2);

#[inline]
pub(super) fn bm25_length_norm(doc_tokens: f32, avg_doc_length: f32) -> f32 {
    K1 * (1.0 - B + B * doc_tokens / avg_doc_length)
}

/// Bound the existing f32 evaluation for all lower frequencies and greater
/// norms. For a positive average length each operation in bm25_length_norm is
/// monotone in length, so its rounded output at the shortest length suffices.
pub(super) fn bm25_impact_doc_weight_upper_bound(max_freq: u32, min_doc_norm: f32) -> f32 {
    if !min_doc_norm.is_finite() || min_doc_norm <= 0.0 {
        return f32::INFINITY;
    }

    let at_max_freq = bm25_doc_weight_with_norm(max_freq, min_doc_norm);
    // With r(x) = (K1 + 1) * x / (x + a), the relative gap from x-1 to x
    // is a / ((x-1) * (x+a)). For 1 < x <= 1024 and a >= 0.3 the gap
    // exceeds 2.86e-7, above the worst two-sided multiply/add error
    // ((1+u)/(1-u))^2 - 1 < 2.39e-7, where u = 2^-24. The exact
    // quotient ordering thus survives the intermediate f32 rounding.
    if max_freq <= 1 || (max_freq <= 1024 && min_doc_norm >= K1 * (1.0 - B)) {
        return at_max_freq;
    }

    let freq = max_freq as f32;
    // The cast can alias adjacent integers. Those casting to freq are
    // already bounded by at_max_freq, including when max_freq is u32::MAX.
    let lower_freq = f64::from(((max_freq - 1) as f32).min(freq.next_down()));
    let norm = f64::from(min_doc_norm);
    let numerator = f64::from(K1 + 1.0) * lower_freq;
    // The f32 numerator and denominator can round in opposite directions,
    // so multiply the ideal quotient by at least (1+u)/(1-u). The numerator
    // is exact in f64. The remaining three f64 operations spend less than
    // four units of f64 roundoff, covered by the excess in 1+2u+4u².
    const EPSILON: f64 = f32::EPSILON as f64;
    const ROUNDING_FACTOR: f64 = 1.0 + EPSILON + EPSILON * EPSILON;
    let lower_freq_bound = (numerator / (lower_freq + norm)) * ROUNDING_FACTOR;
    // The bound is for the input to the actual f32 division's final rounding.
    // Round to nearest just as scoring does. Positive query weights are
    // multiplied identically by the callers, preserving this order.
    at_max_freq.max(lower_freq_bound as f32)
}

#[derive(Debug, Clone)]
pub struct MemBM25Scorer {
    pub total_tokens: u64,
    pub num_docs: usize,
    pub token_docs: HashMap<String, usize>,
}

impl MemBM25Scorer {
    pub fn new(total_tokens: u64, num_docs: usize, token_docs: HashMap<String, usize>) -> Self {
        Self {
            total_tokens,
            num_docs,
            token_docs,
        }
    }

    /// Incremental update bm25 scorer with one new document.
    ///
    /// # Arguments
    /// * `tokens` - The tokens of the new document that are also in the query
    /// * `num_tokens` - The total number of tokens in the document
    pub fn update(&mut self, doc_token_count: &HashMap<String, usize>, num_tokens: u64) {
        self.total_tokens += num_tokens;
        self.num_docs += 1;
        for (token, count) in doc_token_count {
            if let Some(old_count) = self.token_docs.get_mut(token) {
                *old_count += *count;
            } else {
                // This shouldn't happen because `tokens` should only contain tokens that are in the query
                // and we should have already initialized this with query tokens.  Still, log a warning just in case.
                log::warn!("Token {} not found in token_docs", token);
            }
        }
    }

    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    pub fn avg_doc_length(&self) -> f32 {
        self.total_tokens as f32 / self.num_docs as f32
    }

    pub fn num_docs_containing_token(&self, token: &str) -> usize {
        match self.token_docs.get(token) {
            Some(nq) => *nq,
            None => 0,
        }
    }
}

impl Scorer for MemBM25Scorer {
    fn query_weight(&self, token: &str) -> f32 {
        let token_docs = self.num_docs_containing_token(token);
        if token_docs == 0 {
            return 0.0;
        }
        idf(token_docs, self.num_docs)
    }

    fn doc_weight(&self, freq: u32, doc_tokens: u32) -> f32 {
        let doc_norm = bm25_length_norm(doc_tokens as f32, self.avg_doc_length());
        bm25_doc_weight_with_norm(freq, doc_norm)
    }

    fn doc_norm(&self, doc_tokens: u32) -> Option<f32> {
        Some(bm25_length_norm(doc_tokens as f32, self.avg_doc_length()))
    }

    fn doc_weight_upper_bound(&self) -> Option<f32> {
        Some(BM25_DOC_WEIGHT_UPPER_BOUND)
    }

    fn impact_doc_weight_upper_bound(&self, max_freq: u32, min_doc_tokens: u32) -> f32 {
        bm25_impact_doc_weight_upper_bound(
            max_freq,
            bm25_length_norm(min_doc_tokens as f32, self.avg_doc_length()),
        )
    }

    fn doc_weight_cache_key(&self) -> Option<u64> {
        Some(u64::from(self.avg_doc_length().to_bits()))
    }
}

pub struct IndexBM25Scorer<'a> {
    partitions: Vec<&'a InvertedPartition>,
    v2_metadata: Vec<Option<std::sync::Arc<super::index::LoadedPostingMetadata>>>,
    num_docs: usize,
    avg_doc_length: f32,
}

impl<'a> IndexBM25Scorer<'a> {
    /// Sync constructor.  Query setup populates immutable partition stats
    /// before entering the CPU-only WAND executor.
    pub fn new(partitions: impl Iterator<Item = &'a InvertedPartition>) -> Self {
        let partitions = partitions.collect::<Vec<_>>();
        let v2_metadata = partitions
            .iter()
            .map(|partition| partition.inverted_list.loaded_v2_metadata())
            .collect::<Vec<_>>();
        let stats = partitions
            .iter()
            .map(|partition| {
                partition.docs.cached_stats().expect(
                    "IndexBM25Scorer::new requires partition stats to be loaded before WAND",
                )
            })
            .collect::<Vec<_>>();
        let num_docs = stats.iter().map(|stats| stats.num_docs).sum();
        let total_tokens: u64 = stats.iter().map(|stats| stats.total_tokens).sum();
        let avgdl = total_tokens as f32 / num_docs as f32;
        Self {
            partitions,
            v2_metadata,
            num_docs,
            avg_doc_length: avgdl,
        }
    }

    pub fn num_docs_containing_token(&self, token: &str) -> usize {
        self.partitions
            .iter()
            .zip(self.v2_metadata.iter())
            .map(|(part, pinned_v2)| {
                if let Some(token_id) = part.tokens.get(token) {
                    if let Some(len) = part
                        .inverted_list
                        .posting_len_with_v2_metadata(token_id, pinned_v2.as_deref())
                    {
                        len
                    } else {
                        part.inverted_list.posting_len(token_id)
                    }
                } else {
                    0
                }
            })
            .sum()
    }
}

impl Scorer for IndexBM25Scorer<'_> {
    fn query_weight(&self, token: &str) -> f32 {
        let token_docs = self.num_docs_containing_token(token);
        if token_docs == 0 {
            return 0.0;
        }
        idf(token_docs, self.num_docs)
    }

    fn doc_weight(&self, freq: u32, doc_tokens: u32) -> f32 {
        let doc_norm = bm25_length_norm(doc_tokens as f32, self.avg_doc_length);
        bm25_doc_weight_with_norm(freq, doc_norm)
    }

    fn doc_norm(&self, doc_tokens: u32) -> Option<f32> {
        Some(bm25_length_norm(doc_tokens as f32, self.avg_doc_length))
    }

    fn doc_weight_upper_bound(&self) -> Option<f32> {
        Some(BM25_DOC_WEIGHT_UPPER_BOUND)
    }

    fn impact_doc_weight_upper_bound(&self, max_freq: u32, min_doc_tokens: u32) -> f32 {
        bm25_impact_doc_weight_upper_bound(
            max_freq,
            bm25_length_norm(min_doc_tokens as f32, self.avg_doc_length),
        )
    }

    fn doc_weight_cache_key(&self) -> Option<u64> {
        Some(u64::from(self.avg_doc_length.to_bits()))
    }
}

#[inline]
pub fn idf(token_docs: usize, num_docs: usize) -> f32 {
    // Adjacent counts can round to the same float. Subtract first and
    // preserve the sign if inconsistent statistics give df > N.
    let missing = if token_docs <= num_docs {
        (num_docs - token_docs) as f64
    } else {
        -((token_docs - num_docs) as f64)
    };
    ((missing + 0.5) / (token_docs as f64 + 0.5)).ln_1p() as f32
}

/// BM25F scorer over a virtual field formed by combining several columns
/// (Lucene `CombinedFieldQuery` / Elasticsearch `combined_fields`).
///
/// Where [`MemBM25Scorer`] / `IndexBM25Scorer` score one column against that
/// column's own statistics, this scorer holds statistics blended across the
/// target columns per the BM25F rules:
/// - `doc_count` = `max_f docCount_f`
/// - `avg_doc_length` = `sumTotalTermFreq' / doc_count`, where
///   `sumTotalTermFreq' = Σ_f w_f · sumTotalTermFreq_f`
/// - `doc_freq(t)` = `max_f docFreq_f(t)`
///
/// The caller supplies the blended term frequency `tf' = Σ_f w_f · tf_f(t, d)`
/// and blended document length `dl' = Σ_f w_f · dl_f(d)` per candidate document;
/// this type turns those into an IDF weight and a BM25 document weight. Lance's
/// `(k1 + 1)` numerator is kept (a constant factor vs. Lucene that preserves
/// ranking).
#[derive(Debug, Clone)]
pub struct CombinedFieldsBM25Scorer {
    doc_count: usize,
    avg_doc_length: f32,
    doc_freq: HashMap<String, usize>,
}

impl CombinedFieldsBM25Scorer {
    pub fn new(doc_count: usize, avg_doc_length: f32, doc_freq: HashMap<String, usize>) -> Self {
        Self {
            doc_count,
            avg_doc_length,
            doc_freq,
        }
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count
    }

    pub fn avg_doc_length(&self) -> f32 {
        self.avg_doc_length
    }

    /// Blended document frequencies keyed by tokenized query terms.
    /// Together with [`Self::doc_count`] and [`Self::avg_doc_length`], these
    /// reconstruct the scorer without serializing computed IDF values:
    ///
    /// ```
    /// # use lance_index::scalar::inverted::CombinedFieldsBM25Scorer;
    /// # fn rebuild(scorer: &CombinedFieldsBM25Scorer) -> CombinedFieldsBM25Scorer {
    /// CombinedFieldsBM25Scorer::new(
    ///     scorer.doc_count(), scorer.avg_doc_length(), scorer.doc_freq().clone(),
    /// )
    /// # }
    /// ```
    pub fn doc_freq(&self) -> &HashMap<String, usize> {
        &self.doc_freq
    }

    /// Blended IDF for `term` over the virtual field. Returns `0.0` for a term
    /// absent from every target column (`docFreq' == 0`), and for the inconsistent
    /// statistics (`docFreq' > docCount'`) that drive `idf` negative or, once
    /// `docFreq'` is large enough for the ratio to round to `-1`, to `-inf`. A
    /// `-inf` weight times a zero document weight is `NaN`; see [`Self::doc_weight`]
    /// for why no score may be non-finite.
    pub fn query_weight(&self, term: &str) -> f32 {
        match self.doc_freq.get(term).copied() {
            Some(token_docs) if token_docs > 0 => {
                let idf = idf(token_docs, self.doc_count);
                if idf.is_finite() && idf > 0.0 {
                    idf
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    /// BM25 term contribution for a document, given the blended term frequency
    /// `tf'` and blended document length `dl'`.
    ///
    /// The result is always finite and within `[0, BM25_DOC_WEIGHT_UPPER_BOUND]`,
    /// whatever reaches it. BM25 saturates the `tf'` factor at `K1 + 1` in exact
    /// arithmetic, but the f32 evaluation can land above it: once `doc_norm` is
    /// small relative to `ulp(tf')` the rounded `tf' + doc_norm` collapses back to
    /// `tf'`, and `fl(fl((K1 + 1) · tf') / tf')` then rounds up. Large per-column
    /// boosts can also push `tf'`, `dl'`, or `avgdl'` to infinity, and `Inf / Inf`
    /// is `NaN`; one `NaN` contribution would poison a whole query's scores. The
    /// clamp makes the ceiling hold by construction rather than by trusting the
    /// query-level validation of the boosts.
    pub fn doc_weight(&self, tf_prime: f32, dl_prime: f32) -> f32 {
        Self::doc_weight_at_average(self.avg_doc_length, tf_prime, dl_prime)
    }

    #[inline]
    pub(super) fn doc_weight_at_average(average: f32, tf_prime: f32, dl_prime: f32) -> f32 {
        if average <= 0.0 {
            return 0.0;
        }
        let doc_norm = bm25_length_norm(dl_prime, average);
        let weight = bm25_tf_factor(tf_prime, doc_norm);
        if weight.is_nan() {
            // `Inf / Inf`, or a `NaN` that came in through `tf'` / `dl'` /
            // `avgdl'`. There is no meaningful weight to report, and `clamp`
            // would propagate the `NaN`.
            return 0.0;
        }
        weight.clamp(0.0, BM25_DOC_WEIGHT_UPPER_BOUND)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    #[test]
    fn idf_for_frequent_terms() {
        // At 2^23 the increment rounds away in 1.0_f32 + x. At larger
        // counts even the documents missing the term can round away.
        for (docs, missing) in [
            ((1 << 23) - 1, 0),
            (1 << 23, 0),
            ((1 << 23) + 1, 0),
            ((1 << 25) + 3, 2),
            (usize::MAX, 1),
        ] {
            let df = docs - missing;
            let weight = f64::from(idf(df, docs));
            // Here ln(1 + x) differs from x by less than half an f32 epsilon
            // relative to x.
            let x = (missing as f64 + 0.5) / (df as f64 + 0.5);
            assert!(
                (weight - x).abs() <= x * f64::from(f32::EPSILON),
                "df={df}, N={docs}, IDF={weight}"
            );
        }
    }

    #[test]
    fn bm25_doc_weight_upper_bound_covers_f32_rounding() {
        let scorer = MemBM25Scorer::new(6_242_289_027, 2, HashMap::new());
        let doc_weight = scorer.doc_weight(3_926_982_873, 4_078_552_115);

        assert_eq!(doc_weight.to_bits(), 0x400c_ccce);
        assert!(doc_weight > K1 + 1.0);
        assert!(scorer.doc_weight_upper_bound().unwrap() >= doc_weight);
    }

    #[test]
    fn bm25_impact_bound_covers_dominated_frequencies_and_norms() {
        let min_norm = K1 * (1.0 - B);
        let mut rng = SmallRng::seed_from_u64(0x5e20);
        let frequencies = [
            1,
            2,
            1023,
            1024,
            1025,
            3734,
            1 << 24,
            (1 << 24) + 1,
            u32::MAX,
        ];
        let norms = [min_norm, 1.2, 1.0e10, 1.0e29, f32::MAX];
        for max_freq in frequencies {
            for norm in norms {
                let bound = bm25_impact_doc_weight_upper_bound(max_freq, norm);
                let exact = bm25_doc_weight_with_norm(max_freq, norm);
                if max_freq <= 1024 {
                    assert_eq!(bound, exact);
                }
                for freq in [1, max_freq / 2 + 1, (max_freq - 1).max(1), max_freq] {
                    assert!(bound >= bm25_doc_weight_with_norm(freq, norm));
                }
            }
        }
        // Large frequencies hit f32 conversion collisions, while adjacent
        // frequencies with equal norms are the hardest to distinguish.
        for _ in 0..40_000 {
            let max_freq = if rng.random_bool(0.5) {
                rng.random_range(1..=16_384)
            } else {
                rng.random_range(1..=u32::MAX)
            };
            let norm = if rng.random_bool(0.5) {
                rng.random_range(min_norm..=4.0)
            } else {
                f32::from_bits(rng.random_range(min_norm.to_bits()..=f32::MAX.to_bits()))
            };
            let bound = bm25_impact_doc_weight_upper_bound(max_freq, norm);
            let longer_norm = f32::from_bits(rng.random_range(norm.to_bits()..=f32::MAX.to_bits()));
            let lower_freq = rng.random_range(1..=max_freq);
            for (freq, doc_norm) in [
                (max_freq, norm),
                ((max_freq - 1).max(1), norm),
                (lower_freq, norm),
                (lower_freq, longer_norm),
            ] {
                let score = bm25_doc_weight_with_norm(freq, doc_norm);
                assert!(
                    bound >= score,
                    "max_freq={max_freq}, min_norm={norm}, freq={freq}, norm={doc_norm}, bound={bound}, score={score}"
                );
            }
        }
    }

    #[test]
    fn bm25_impact_bound_disables_pruning_for_invalid_norms() {
        for norm in [0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(
                bm25_impact_doc_weight_upper_bound(3734, norm),
                f32::INFINITY
            );
        }
    }

    #[test]
    fn test_combined_scorer_query_weight_matches_blended_idf() {
        let doc_freq = HashMap::from([("rare".to_string(), 2), ("common".to_string(), 800)]);
        let scorer = CombinedFieldsBM25Scorer::new(1000, 12.0, doc_freq);

        // IDF uses the blended docFreq' over the blended docCount'.
        assert_eq!(scorer.query_weight("rare"), idf(2, 1000));
        assert_eq!(scorer.query_weight("common"), idf(800, 1000));
        // A rarer term outweighs a common one.
        assert!(scorer.query_weight("rare") > scorer.query_weight("common"));
        // A term absent from every field contributes nothing.
        assert_eq!(scorer.query_weight("missing"), 0.0);
    }

    /// No corpus statistics and no blended `(tf', dl')` may produce a non-finite
    /// term score. A `NaN` would order arbitrarily in the top-k heap, and a weight
    /// above [`BM25_DOC_WEIGHT_UPPER_BOUND`] would break any pruning bound derived
    /// from that ceiling.
    #[test]
    fn test_combined_scorer_stays_finite_for_extreme_statistics() {
        // `docFreq' > docCount'` drives `idf` negative and then to `-inf`.
        let doc_freq = HashMap::from([
            ("ok".to_string(), 1),
            ("over".to_string(), 2_000),
            ("way_over".to_string(), usize::MAX),
        ]);
        let blends = [
            (1.0f32, 8.0f32),
            (0.0, 0.0),
            (f32::MAX, f32::MAX),
            (f32::INFINITY, f32::INFINITY),
            (f32::INFINITY, 8.0),
            (8.0, f32::INFINITY),
            (f32::NAN, f32::NAN),
            (-1.0, -1.0),
        ];
        for avg_doc_length in [10.0f32, 0.0, f32::MAX, f32::INFINITY, f32::NAN, -1.0] {
            let scorer = CombinedFieldsBM25Scorer::new(1000, avg_doc_length, doc_freq.clone());
            for term in ["ok", "over", "way_over", "missing"] {
                let query_weight = scorer.query_weight(term);
                assert!(
                    query_weight.is_finite() && query_weight >= 0.0,
                    "query_weight({term}) = {query_weight:e}"
                );
                for (tf_prime, dl_prime) in blends {
                    let score = query_weight * scorer.doc_weight(tf_prime, dl_prime);
                    assert!(
                        score.is_finite() && score >= 0.0,
                        "score for {term} at tf'={tf_prime:e} dl'={dl_prime:e} \
                         avgdl'={avg_doc_length:e} was {score:e}"
                    );
                }
            }
        }
        // The unclamped reference: `idf` really does leave the usable range for
        // these statistics, so the clamp in `query_weight` is important. In the
        // `-inf` case multiplied by a zero `doc_weight` it would yield `NaN`.
        assert!(idf(2_000, 1000) < 0.0);
        assert_eq!(idf(usize::MAX, 1000), f32::NEG_INFINITY);
    }

    #[test]
    fn test_combined_scorer_doc_weight_saturates_and_penalizes_length() {
        let scorer = CombinedFieldsBM25Scorer::new(1000, 10.0, HashMap::new());

        // Matches the BM25 formula (with Lance's (k1 + 1) numerator).
        let expected = {
            let doc_norm = K1 * (1.0 - B + B * 20.0 / 10.0);
            (K1 + 1.0) * 3.0 / (3.0 + doc_norm)
        };
        assert!((scorer.doc_weight(3.0, 20.0) - expected).abs() < 1e-6);
        // More term frequency scores higher, saturating below (k1 + 1).
        assert!(scorer.doc_weight(5.0, 20.0) > scorer.doc_weight(1.0, 20.0));
        assert!(scorer.doc_weight(1000.0, 20.0) < K1 + 1.0);
        // A longer document is penalized for the same term frequency.
        assert!(scorer.doc_weight(3.0, 40.0) < scorer.doc_weight(3.0, 5.0));
        // A degenerate (empty) corpus scores zero rather than dividing by zero.
        let empty = CombinedFieldsBM25Scorer::new(0, 0.0, HashMap::new());
        assert_eq!(empty.doc_weight(3.0, 20.0), 0.0);
    }
}

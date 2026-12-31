// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checked import of exported V1 global BM25 statistics into prepared indexed
//! FTS execution.
//!
//! [`Scanner::fts_global_statistics`](crate::dataset::scanner::Scanner::fts_global_statistics)
//! exports query-bound corpus statistics (document count, total token count and
//! per-term document frequencies) aggregated across the complete committed
//! segment set of one logical FTS index. A distributed planner can hand those
//! opaque bytes to an executor together with the trusted request context;
//! [`CheckedIndexedBm25::try_from_bytes`] is the receiving half of that flow.
//!
//! # Supported scope
//!
//! The checked import admits this initial indexed execution profile:
//! one logical FTS index, one UTF-8 text column, [`DocumentGranularity::Row`]
//! documents, DOCUMENT corpus counts, and one root `Match` query leaf with
//! explicit `fuzziness = Some(0)` (exact matching), AND or OR combination and
//! boost 1, WAND factor 1, prefix length 0 and no `last_as_prefix`. Fuzzy
//! expansion (`None` selects AUTO), Phrase, JSON-path, compound, cross-column
//! and hybrid queries, list-element documents and count units other than
//! DOCUMENT are rejected before execution.
//!
//! # What the consumer checks
//!
//! The consumer validates the schema version, every V1 enum, required field
//! presence, reference ranges, canonical array ordering, duplicate entries and
//! segment UUID encoding. It then resolves the expected logical index from the
//! pinned dataset and requires the payload's index name, canonical column,
//! document granularity and complete committed segment set to match that
//! independent resolution, along with the numeric dataset version. The
//! assigned segments searched later must be a subset of that validated corpus.
//!
//! # Trust boundary
//!
//! V1 does not carry the source query, its preparation settings, an analyzer
//! fingerprint or an immutable snapshot identity. The checks above cannot
//! prove that a structurally valid payload was produced for the supplied
//! request, nor do they recompute N/T/df by recounting the corpus. The trusted
//! planner must retain the association between the payload, the exact source
//! request and effective search settings, and the pinned dataset/index through
//! its own plan and transport, and must resolve the intended dataset revision
//! before supplying the handle. [`CheckedIndexedBm25`] keeps the pinned
//! dataset handle, validated metadata and prepared state together so the
//! imported statistics cannot accidentally be searched against an unrelated
//! target; the per-call limit and emission filter do not change the frozen
//! scoring corpus or preparation parameters.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::DataType;
use futures::future::BoxFuture;
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{
    FtsQuery, FtsSearchParams, MatchQuery, Operator, Tokens,
};
use lance_index::scalar::inverted::tokenizer::DocumentGranularity;
use lance_index::scalar::inverted::{MemBM25Scorer, PreparedBm25Query};
use lance_select::{MaskDomain, RowAddrMask};
use prost::Message;
use uuid::Uuid;

use crate::dataset::SnapshotIdentity;
use crate::index::scalar::inverted::{resolve_fts_field, resolve_named_fts_index};
use crate::{Dataset, Error, Result};

use super::ScoreDomain;
use super::fts::{FtsCandidates, resolve_fts_target, search_prepared_fts_segments};

/// Checked, snapshot-bound context for searching indexed FTS segments with
/// imported V1 global BM25 statistics.
///
/// Construct with [`CheckedIndexedBm25::try_from_bytes`], which decodes and
/// validates an exported [`crate::pb::FtsGlobalStatisticsProto`] payload
/// against the pinned dataset, the expected logical index and the trusted
/// source request, then search an assigned segment subset with
/// [`CheckedIndexedBm25::search_indexed_segments`].
///
/// The context is indexed-only: it never claims complete snapshot search.
/// Rows in fragments not covered by the committed index corpus are excluded
/// from every search this context executes.
/// Values requiring flat replay, including updated overlay values, are also
/// outside this indexed execution.
pub struct CheckedIndexedBm25 {
    dataset: Arc<Dataset>,
    index_name: String,
    column: String,
    /// Complete committed segment set the imported corpus statistics describe,
    /// sorted by UUID bytes.
    corpus_segment_uuids: Vec<Uuid>,
    prepared: Arc<PreparedBm25Query>,
    params: FtsSearchParams,
    operator: Operator,
}

impl std::fmt::Debug for CheckedIndexedBm25 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        // Prepared state contains query vocabulary and per-term statistics.
        formatter
            .debug_struct("CheckedIndexedBm25")
            .field("dataset_version", &self.dataset.version_id())
            .field("corpus_segments", &self.corpus_segment_uuids.len())
            .field("token_count", &self.prepared.tokens().len())
            .field(
                "has_all_query_positions",
                &self.prepared.has_all_query_positions(),
            )
            .field("operator", &self.operator)
            .finish()
    }
}

impl CheckedIndexedBm25 {
    /// Decode and validate an exported V1 global BM25 statistics payload and
    /// reconstruct the prepared indexed search state.
    ///
    /// `dataset` must be the pinned snapshot the trusted planner resolved for
    /// this payload; the numeric payload version is checked against it. The
    /// expected logical FTS index and the exact source request paired with the
    /// payload are supplied by the trusted caller: the request selects the
    /// supported query profile (one root exact `Match` leaf on one UTF-8 text
    /// column) and the execution settings frozen into the context.
    ///
    /// The payload's index name, canonical column, document granularity and
    /// complete committed segment set must match the named index resolved from
    /// `dataset`; mismatches are rejected rather than repaired.
    ///
    /// `max_import_bytes` is a caller-selected resource budget: both the encoded
    /// input and the sum of term-text lengths referenced by corpus entries and
    /// query leaves must fit it.
    /// This is not a bound on total heap use: protobuf/container overhead and
    /// a constant number of runtime copies also consume memory. Protobuf decoding
    /// retains its normal recursion limit, length checks and unknown-field behavior.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::retrieval::CheckedIndexedBm25;
    /// # use lance_index::scalar::FullTextSearchQuery;
    /// # async fn example(dataset: Arc<Dataset>, query: FullTextSearchQuery,
    /// #                  bytes: &[u8]) -> Result<()> {
    /// // The planner pairs these bytes with this exact request and snapshot.
    /// let checked = CheckedIndexedBm25::try_from_bytes(
    ///     dataset, "text_idx", &query, bytes, 1024 * 1024,
    /// ).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn try_from_bytes(
        dataset: Arc<Dataset>,
        expected_index_name: &str,
        expected_query: &FullTextSearchQuery,
        payload: &[u8],
        max_import_bytes: usize,
    ) -> Result<Self> {
        let match_query = supported_match_query(expected_query)?;
        expected_query
            .query
            .validate_json_path_targets(dataset.schema())?;
        let column = match_query.column.as_ref().ok_or_else(|| {
            Error::invalid_input(
                "checked BM25 statistics import requires the Match query to name its column",
            )
        })?;
        let field = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
        let text_field = dataset
            .schema()
            .fields
            .iter()
            .find(|field_in_schema| field_in_schema.id == field.final_field_id);
        if !text_field.is_some_and(|text_field| {
            matches!(
                text_field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) && text_field.logical_type != lance_core::datatypes::LogicalType::from("json")
        }) {
            return Err(Error::not_supported(
                "checked BM25 statistics import requires a top-level UTF-8 text column",
            ));
        }

        if payload.len() > max_import_bytes {
            return Err(Error::invalid_input(format!(
                "FTS global statistics payload has {} bytes, exceeding max_import_bytes {max_import_bytes}",
                payload.len()
            )));
        }
        let statistics = crate::pb::FtsGlobalStatisticsProto::decode(payload).map_err(|_| {
            Error::invalid_input("failed to decode FTS global statistics: malformed protobuf")
        })?;
        if statistics.dataset_version != dataset.version_id() {
            return Err(Error::invalid_input(format!(
                "FTS global statistics dataset version {} does not match the pinned dataset \
                 version {}",
                statistics.dataset_version,
                dataset.version_id()
            )));
        }
        validate_reconstruction_budget(&statistics, max_import_bytes)?;
        let validated = validate_statistics(&statistics)?;

        // Resolve the expected metadata independently of the payload and bind
        // the complete committed corpus set before any execution.
        let resolved = resolve_named_fts_index(&dataset, expected_index_name).await?;
        resolved.validate_target(&dataset, &field.canonical_path, DocumentGranularity::Row)?;
        if dataset
            .fts_segments_have_legacy_withdrawals(&resolved.segments)
            .await?
        {
            return Err(Error::not_supported(format!(
                "checked BM25 statistics import does not support legacy row-ID-domain FTS \
                 index '{expected_index_name}' with withdrawn fragment coverage; rebuild the \
                 index before importing distributed BM25 statistics"
            )));
        }
        if validated.index_name != expected_index_name {
            return Err(Error::invalid_input(
                "FTS global statistics index does not match the expected index",
            ));
        }
        if validated.column != field.canonical_path {
            return Err(Error::invalid_input(
                "FTS global statistics column does not match the expected column",
            ));
        }
        let mut expected_segments = resolved
            .segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        expected_segments.sort_unstable();
        if validated.segment_uuids != expected_segments {
            return Err(Error::invalid_input(format!(
                "FTS global statistics segment set does not match the complete committed segment \
                 set of the expected index: payload has {} segments, the dataset has \
                 {}",
                validated.segment_uuids.len(),
                expected_segments.len()
            )));
        }

        let prepared = reconstruct_prepared(&validated)?;
        Ok(Self {
            dataset,
            index_name: expected_index_name.to_owned(),
            column: field.canonical_path,
            corpus_segment_uuids: validated.segment_uuids,
            prepared: Arc::new(prepared),
            params: expected_query.params().with_limit(None),
            operator: match_query.operator,
        })
    }

    /// Pinned snapshot this context is bound to.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Logical FTS index the imported corpus statistics describe.
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Canonical indexed text column.
    pub fn column(&self) -> &str {
        &self.column
    }

    /// Complete committed segment set whose statistics were imported, sorted
    /// by UUID bytes. Assigned search segments must be a subset of this set.
    pub fn corpus_segment_uuids(&self) -> &[Uuid] {
        &self.corpus_segment_uuids
    }

    /// Immutable revision identity of the pinned snapshot, when available.
    pub fn snapshot_identity(&self) -> Option<SnapshotIdentity> {
        self.dataset.snapshot_identity()
    }

    /// Logical operator of the trusted source query frozen into this context.
    pub fn operator(&self) -> Operator {
        self.operator
    }

    /// Search the assigned indexed segments using the imported shared corpus
    /// statistics.
    ///
    /// `assigned_segments` must be a subset of
    /// [`Self::corpus_segment_uuids`]; every segment is validated against that
    /// set and duplicates are rejected. An explicitly empty assignment is
    /// admitted and returns an empty result. Rows in unindexed fragments are
    /// never searched: this is indexed-only execution and does not attempt
    /// full-snapshot completion.
    ///
    /// `limit` only bounds the local candidate budget. `filter` and
    /// `filter_domain` restrict which rows may be emitted; they do not alter
    /// the frozen scoring corpus or preparation parameters.
    /// The source request's limit is not retained; each call supplies its own
    /// local limit. This method does not perform distributed top-k completion.
    /// Ordering and cutoff ties follow [`search_prepared_fts_segments`] for the
    /// pinned dataset's row-ID mode.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::{Result, dataset::retrieval::CheckedIndexedBm25};
    /// # use lance_index::metrics::NoOpMetricsCollector;
    /// # use lance_select::MaskDomain;
    /// # async fn example(checked: &CheckedIndexedBm25) -> Result<()> {
    /// let hits = checked.search_indexed_segments(
    ///     checked.corpus_segment_uuids(), None, None,
    ///     MaskDomain::RowId, Arc::new(NoOpMetricsCollector),
    /// ).await?;
    /// assert_eq!(hits.coordinate_domain, MaskDomain::RowId);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn search_indexed_segments(
        &self,
        assigned_segments: &[Uuid],
        limit: Option<usize>,
        filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
        filter_domain: MaskDomain,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<FtsCandidates> {
        let mut seen = HashSet::with_capacity(assigned_segments.len());
        for (position, segment) in assigned_segments.iter().enumerate() {
            if !seen.insert(*segment) {
                return Err(Error::invalid_input(format!(
                    "assigned FTS segment at position {position} is listed more than once"
                )));
            }
            if self.corpus_segment_uuids.binary_search(segment).is_err() {
                return Err(Error::invalid_input(format!(
                    "assigned FTS segment at position {position} is not part of the validated corpus"
                )));
            }
        }
        if assigned_segments.is_empty()
            || limit == Some(0)
            || self.prepared.tokens().is_empty()
            || self.prepared.scorer().num_docs == 0
            || self.prepared.scorer().total_tokens == 0
        {
            return Ok(FtsCandidates {
                granularity: DocumentGranularity::Row,
                row_ids: Vec::new(),
                doc_paths: None,
                scores: Vec::new(),
                coordinate_domain: MaskDomain::RowId,
                score_domain: ScoreDomain::Score,
            });
        }

        let target = resolve_fts_target(
            &self.dataset,
            &self.column,
            DocumentGranularity::Row,
            Some(&self.index_name),
            Some(assigned_segments),
            None,
            metrics.as_ref(),
        )
        .await?;
        if target.force_full_flat {
            return Err(Error::not_supported(
                "checked BM25 statistics import cannot execute a full-flat fallback",
            ));
        }
        search_prepared_fts_segments(
            &target,
            self.prepared.clone(),
            self.params.clone().with_limit(limit),
            self.operator,
            filter,
            filter_domain,
            metrics,
        )
        .await
    }
}

/// Check the trusted request against the admitted query profile and return its
/// root Match leaf.
fn supported_match_query(query: &FullTextSearchQuery) -> Result<&MatchQuery> {
    let FtsQuery::Match(match_query) = &query.query else {
        return Err(Error::not_supported(
            "checked BM25 statistics import supports a query with one root Match leaf; Phrase, \
             compound, cross-column and hybrid queries are not supported",
        ));
    };
    if match_query.fuzziness != Some(0) {
        return Err(Error::not_supported(format!(
            "checked BM25 statistics import requires exact matching with fuzziness Some(0), got \
             {:?}; None selects AUTO fuzzy matching and cannot be imported",
            match_query.fuzziness
        )));
    }
    if !match_query.boost.is_finite() || match_query.boost < 0.0 {
        return Err(Error::invalid_input(format!(
            "MatchQuery boost must be finite and non-negative, got {}",
            match_query.boost
        )));
    }
    if match_query.last_as_prefix {
        return Err(Error::not_supported(
            "checked BM25 statistics import requires exact matching; last_as_prefix expands the \
             last term and cannot be imported",
        ));
    }
    if match_query.boost != 1.0 || match_query.prefix_length != 0 {
        return Err(Error::not_supported(format!(
            "checked BM25 statistics import requires boost 1 and prefix length 0, got boost {} and prefix length {}",
            match_query.boost, match_query.prefix_length
        )));
    }
    if match_query
        .document_granularity
        .is_some_and(|value| value != DocumentGranularity::Row)
    {
        return Err(Error::not_supported(
            "checked BM25 statistics import supports row-level documents only",
        ));
    }
    if query.limit.is_some_and(|value| value < 0) {
        return Err(Error::invalid_input("FTS query limit must be non-negative"));
    }
    if query.wand_factor.is_some_and(|factor| factor != 1.0) {
        return Err(Error::not_supported(format!(
            "checked BM25 statistics import supports only the default wand factor 1.0, got {:?}",
            query.wand_factor
        )));
    }
    Ok(match_query)
}

// Repeated references to a long shared term can be much smaller on the wire
// than the owned strings required by Tokens. Check that expansion before any
// term text is cloned. Missing/out-of-range references are rejected below.
fn validate_reconstruction_budget(
    statistics: &crate::pb::FtsGlobalStatisticsProto,
    max_import_bytes: usize,
) -> Result<()> {
    let references = statistics
        .corpora
        .iter()
        .flat_map(|corpus| corpus.terms.iter().map(|term| term.term_index))
        .chain(
            statistics
                .query_leaves
                .iter()
                .flat_map(|leaf| leaf.tokens.iter().map(|token| token.term_index)),
        );
    let mut expanded_bytes = 0usize;
    for reference in references {
        if let Some(term) = reference.and_then(|index| statistics.terms.get(index as usize)) {
            expanded_bytes = expanded_bytes.checked_add(term.len()).ok_or_else(|| {
                Error::invalid_input("FTS reconstructed term text byte count overflows usize")
            })?;
            if expanded_bytes > max_import_bytes {
                return Err(Error::invalid_input(format!(
                    "FTS reconstructed term text exceeds max_import_bytes {max_import_bytes}"
                )));
            }
        }
    }
    Ok(())
}

/// Statistics validated off the wire, with required fields extracted out of
/// their protobuf `Option` presence tracking.
struct ValidatedStatistics {
    index_name: String,
    column: String,
    /// Complete committed corpus segment set, sorted by UUID bytes.
    segment_uuids: Vec<Uuid>,
    num_docs: usize,
    total_tokens: u64,
    /// (term, document frequency) in corpus order.
    token_docs: Vec<(String, usize)>,
    /// (term, Match group) in exported leaf token order.
    leaf_tokens: Vec<(String, u32)>,
    has_all_query_positions: bool,
}

fn validate_statistics(
    statistics: &crate::pb::FtsGlobalStatisticsProto,
) -> Result<ValidatedStatistics> {
    if statistics.schema_version != crate::pb::FtsGlobalStatisticsSchemaVersion::V1 as i32 {
        return Err(Error::not_supported(format!(
            "FTS global statistics schema version {} is not supported; expected V1",
            statistics.schema_version
        )));
    }
    if statistics.dataset_version == 0 {
        return Err(Error::invalid_input(
            "FTS global statistics dataset version must be non-zero",
        ));
    }
    if let Some(position) = statistics
        .terms
        .windows(2)
        .position(|terms| terms[0] >= terms[1])
    {
        return Err(Error::invalid_input(format!(
            "FTS global statistics shared terms must be strictly sorted by UTF-8 bytes with no \
             duplicates, but entry {position} and its successor violate this ordering"
        )));
    }

    let [corpus] = statistics.corpora.as_slice() else {
        return Err(Error::invalid_input(format!(
            "FTS global statistics V1 payload must contain exactly one corpus, got {}",
            statistics.corpora.len()
        )));
    };
    match crate::pb::FtsDocumentGranularity::try_from(corpus.document_granularity) {
        Ok(crate::pb::FtsDocumentGranularity::Row) => {}
        Ok(other) => {
            return Err(Error::not_supported(format!(
                "FTS global statistics document granularity {:?} is not supported; V1 import \
                 requires Row",
                other
            )));
        }
        Err(_) => {
            return Err(Error::not_supported(format!(
                "FTS global statistics document granularity {} is unknown",
                corpus.document_granularity
            )));
        }
    }
    match crate::pb::FtsCorpusCountUnit::try_from(corpus.count_unit) {
        Ok(crate::pb::FtsCorpusCountUnit::Document) => {}
        Ok(other) => {
            return Err(Error::not_supported(format!(
                "FTS global statistics corpus count unit {:?} is not supported; V1 requires \
                 DOCUMENT",
                other
            )));
        }
        Err(_) => {
            return Err(Error::not_supported(format!(
                "FTS global statistics corpus count unit {} is unknown",
                corpus.count_unit
            )));
        }
    }

    let num_docs = corpus.num_docs.ok_or_else(|| {
        Error::invalid_input("FTS global statistics corpus is missing the required num_docs field")
    })?;
    let total_tokens = corpus.total_tokens.ok_or_else(|| {
        Error::invalid_input(
            "FTS global statistics corpus is missing the required total_tokens field",
        )
    })?;
    if num_docs == 0 && total_tokens != 0 {
        return Err(Error::invalid_input(format!(
            "FTS global statistics corpus has zero documents but total_tokens {total_tokens}"
        )));
    }
    let term_count = statistics.terms.len();
    let mut token_docs = Vec::with_capacity(corpus.terms.len());
    let mut previous_term_index: Option<u32> = None;
    for (position, term) in corpus.terms.iter().enumerate() {
        let term_index = term.term_index.ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS global statistics corpus term {position} is missing the required term_index \
                 field"
            ))
        })?;
        let document_frequency = term.document_frequency.ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS global statistics corpus term {position} is missing the required \
                 document_frequency field"
            ))
        })?;
        if term_index as usize >= term_count {
            return Err(Error::invalid_input(format!(
                "FTS global statistics corpus term {position} references term_index \
                 {term_index}, but the shared vocabulary has {term_count} terms"
            )));
        }
        if document_frequency > num_docs {
            return Err(Error::invalid_input(format!(
                "FTS global statistics document frequency for corpus term {position} \
                 (term_index {term_index}) exceeds the corpus document count {num_docs}"
            )));
        }
        if let Some(previous) = previous_term_index
            && term_index <= previous
        {
            return Err(Error::invalid_input(format!(
                "FTS global statistics corpus terms must be strictly sorted by term_index with \
                 no duplicates, but entry {position} has term_index {term_index}"
            )));
        }
        previous_term_index = Some(term_index);
        token_docs.push((
            statistics.terms[term_index as usize].clone(),
            usize::try_from(document_frequency).map_err(|_| {
                Error::invalid_input(format!(
                    "FTS global statistics document frequency for corpus term {position} \
                     (term_index {term_index}) exceeds the platform usize range"
                ))
            })?,
        ));
    }
    if total_tokens == 0
        && token_docs
            .iter()
            .any(|(_, document_frequency)| *document_frequency != 0)
    {
        return Err(Error::invalid_input(
            "FTS global statistics corpus has zero tokens but a non-zero document frequency",
        ));
    }

    let leaf = validate_leaf(statistics, corpus)?;
    let segment_uuids = corpus_segment_uuids(corpus)?;
    Ok(ValidatedStatistics {
        index_name: corpus.index_name.clone(),
        column: corpus.column.clone(),
        segment_uuids,
        num_docs: usize::try_from(num_docs).map_err(|_| {
            Error::invalid_input(format!(
                "FTS global statistics corpus document count {num_docs} exceeds the platform \
                 usize range"
            ))
        })?,
        total_tokens,
        token_docs,
        leaf_tokens: leaf.0,
        has_all_query_positions: leaf.1,
    })
}

fn validate_leaf(
    statistics: &crate::pb::FtsGlobalStatisticsProto,
    corpus: &crate::pb::FtsCorpusStatisticsProto,
) -> Result<(Vec<(String, u32)>, bool)> {
    let [leaf] = statistics.query_leaves.as_slice() else {
        return Err(if statistics.query_leaves.is_empty() {
            Error::invalid_input("FTS global statistics payload has no prepared query leaves")
        } else {
            Error::not_supported(format!(
                "checked BM25 statistics import supports exactly one prepared query leaf, got {}",
                statistics.query_leaves.len()
            ))
        });
    };
    let leaf_ordinal = leaf.leaf_ordinal.ok_or_else(|| {
        Error::invalid_input(
            "FTS global statistics query leaf is missing the required leaf_ordinal field",
        )
    })?;
    if leaf_ordinal != 0 {
        return Err(Error::invalid_input(format!(
            "FTS global statistics query leaf ordinal must be 0 for the single supported leaf, \
             got {leaf_ordinal}"
        )));
    }
    match crate::pb::FtsQueryLeafKind::try_from(leaf.kind) {
        Ok(crate::pb::FtsQueryLeafKind::Match) => {}
        Ok(other) => {
            return Err(Error::not_supported(format!(
                "checked BM25 statistics import supports Match query leaves only, got {:?}",
                other
            )));
        }
        Err(_) => {
            return Err(Error::not_supported(format!(
                "FTS global statistics query leaf kind {} is unknown",
                leaf.kind
            )));
        }
    }
    if leaf.corpus_indices != [0] {
        return Err(Error::invalid_input(format!(
            "FTS global statistics query leaf must reference exactly the single corpus [0], got \
             {} corpus references",
            leaf.corpus_indices.len()
        )));
    }
    let has_all_query_positions = leaf.has_all_query_positions.ok_or_else(|| {
        Error::invalid_input(
            "FTS global statistics query leaf is missing the required has_all_query_positions \
             field",
        )
    })?;

    let term_count = statistics.terms.len();
    let documented_terms = corpus
        .terms
        .iter()
        .map(|term| term.term_index)
        .collect::<HashSet<_>>();
    let mut leaf_tokens = Vec::with_capacity(leaf.tokens.len());
    let mut previous_key: Option<(u32, u32)> = None;
    for (position, token) in leaf.tokens.iter().enumerate() {
        let term_index = token.term_index.ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS global statistics leaf token {position} is missing the required term_index \
                 field"
            ))
        })?;
        let query_position = token.query_position.ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS global statistics leaf token {position} is missing the required \
                 query_position field"
            ))
        })?;
        if term_index as usize >= term_count {
            return Err(Error::invalid_input(format!(
                "FTS global statistics leaf token {position} references term_index {term_index}, \
                 but the shared vocabulary has {term_count} terms"
            )));
        }
        if !documented_terms.contains(&Some(term_index)) {
            return Err(Error::invalid_input(format!(
                "FTS global statistics leaf token {position} references term_index {term_index} \
                 without corpus document frequencies"
            )));
        }
        if let Some(previous) = previous_key
            && previous >= (query_position, term_index)
        {
            return Err(Error::invalid_input(format!(
                "FTS global statistics leaf tokens must be strictly sorted by (query_position, \
                 term_index) with no duplicates, but entry {position} is ({query_position}, \
                 {term_index})"
            )));
        }
        previous_key = Some((query_position, term_index));
        leaf_tokens.push((
            statistics.terms[term_index as usize].clone(),
            query_position,
        ));
    }
    Ok((leaf_tokens, has_all_query_positions))
}

fn corpus_segment_uuids(corpus: &crate::pb::FtsCorpusStatisticsProto) -> Result<Vec<Uuid>> {
    let mut uuids = Vec::with_capacity(corpus.segment_uuids.len());
    for (position, bytes) in corpus.segment_uuids.iter().enumerate() {
        let uuid = Uuid::from_slice(bytes).map_err(|_| {
            Error::invalid_input(format!(
                "FTS global statistics segment entry {position} is not a 16-byte UUID: got {} bytes",
                bytes.len()
            ))
        })?;
        uuids.push(uuid);
    }
    if let Some(position) = uuids.windows(2).position(|pair| pair[0] >= pair[1]) {
        return Err(Error::invalid_input(format!(
            "FTS global statistics segment UUIDs must be strictly sorted with no duplicates, but \
             entry {position} and its successor violate this ordering"
        )));
    }
    Ok(uuids)
}

/// Reconstruct the prepared vocabulary and BM25 scorer through the existing
/// Lance constructors, preserving exported terms, Match groups, zero-frequency
/// terms and the completeness flag exactly as exported.
fn reconstruct_prepared(validated: &ValidatedStatistics) -> Result<PreparedBm25Query> {
    let mut values = Vec::with_capacity(validated.leaf_tokens.len());
    let mut match_groups = Vec::with_capacity(validated.leaf_tokens.len());
    for (term, group) in &validated.leaf_tokens {
        values.push(term.clone());
        match_groups.push(*group);
    }
    // For Match leaves the wire query_position is the logical Match group. The
    // phrase-position vector is unused by this profile and filled with the
    // group values, mirroring `PreparedBm25Query::from_parts` reconstruction.
    let tokens = Tokens::try_from_parts(values, match_groups.clone(), match_groups, DocType::Text)?;

    let token_docs = validated
        .token_docs
        .iter()
        .cloned()
        .collect::<std::collections::HashMap<_, _>>();
    let scorer = MemBM25Scorer::new(validated.total_tokens, validated.num_docs, token_docs);
    Ok(PreparedBm25Query::from_parts(
        Arc::new(tokens),
        Arc::new(scorer),
        validated.has_all_query_positions,
    ))
}

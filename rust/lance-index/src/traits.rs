// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::Display;

use lance_core::Result;
use lance_core::datatypes::FieldId;

use lance_table::format::IndexMetadata;

use crate::scalar::inverted::DocumentGranularity;

/// A set of criteria used to filter potential indices to use for a query
#[derive(Debug, Default)]
pub struct IndexCriteria<'a> {
    /// Only consider indices for this column (this also means the index
    /// maps to a single column)
    pub for_column: Option<&'a str>,
    /// Only consider indices with this name
    pub has_name: Option<&'a str>,
    /// If true, only consider indices that support FTS
    pub must_support_fts: bool,
    /// Logical FTS document boundary. FTS lookups default to row documents.
    pub fts_document_granularity: Option<DocumentGranularity>,
    /// If true, only consider indices that support exact equality
    pub must_support_exact_equality: bool,
    /// If true, only consider indices that support MinHash similarity search
    pub must_support_minhash: bool,
}

impl<'a> IndexCriteria<'a> {
    /// Only consider indices for this column (this also means the index
    /// maps to a single column)
    pub fn for_column(mut self, column: &'a str) -> Self {
        self.for_column = Some(column);
        self
    }

    /// Only consider indices with this name
    pub fn with_name(mut self, name: &'a str) -> Self {
        self.has_name = Some(name);
        self
    }

    /// Only consider indices that support FTS
    pub fn supports_fts(mut self) -> Self {
        self.must_support_fts = true;
        self
    }

    /// Select an FTS index with the requested logical document boundary.
    pub fn with_fts_document_granularity(
        mut self,
        document_granularity: DocumentGranularity,
    ) -> Self {
        self.fts_document_granularity = Some(document_granularity);
        self
    }

    /// Only consider indices that support exact equality
    ///
    /// This will disqualify, for example, the ngram and inverted indices
    /// or an index like a bloom filter
    pub fn supports_exact_equality(mut self) -> Self {
        self.must_support_exact_equality = true;
        self
    }

    /// Only consider MinHash LSH indices
    pub fn supports_minhash(mut self) -> Self {
        self.must_support_minhash = true;
        self
    }
}

#[deprecated(since = "0.39.0", note = "Use IndexCriteria instead")]
pub type ScalarIndexCriteria<'a> = IndexCriteria<'a>;

/// Options for prewarming an inverted index.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FtsPrewarmOptions {
    /// If true, prewarm positions along with posting lists.
    pub with_position: bool,
    /// Controls whether prewarm requires the full requested FTS working set to
    /// remain resident when the operation completes.
    pub mode: FtsPrewarmMode,
}

impl FtsPrewarmOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_position(mut self, with_position: bool) -> Self {
        self.with_position = with_position;
        self
    }

    pub fn with_mode(mut self, mode: FtsPrewarmMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn best_effort(mut self) -> Self {
        self.mode = FtsPrewarmMode::BestEffort;
        self
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FtsPrewarmMode {
    #[default]
    Strict,
    BestEffort,
}

impl FtsPrewarmMode {
    pub fn is_best_effort(self) -> bool {
        matches!(self, Self::BestEffort)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsPrewarmResult {
    pub fully_resident: bool,
    pub diagnostics: Option<FtsPrewarmDiagnostics>,
}

impl FtsPrewarmResult {
    pub fn fully_resident() -> Self {
        Self {
            fully_resident: true,
            diagnostics: None,
        }
    }

    pub fn partial(diagnostics: FtsPrewarmDiagnostics) -> Self {
        Self {
            fully_resident: false,
            diagnostics: Some(diagnostics),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsPrewarmDiagnostics {
    pub partition_count: usize,
    pub failing_segments: Vec<FtsPrewarmSegmentStatus>,
    pub failing_partitions: Vec<FtsPrewarmPartitionStatus>,
}

impl FtsPrewarmDiagnostics {
    pub fn fully_resident(&self) -> bool {
        self.failing_segments.is_empty() && self.failing_partitions.is_empty()
    }
}

impl Display for FtsPrewarmDiagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "FTS prewarm completed without publishing query-ready scalar container, document, and posting state; \
             {} segment(s) and {} of {} partition(s) are not fully resident",
            self.failing_segments.len(),
            self.failing_partitions.len(),
            self.partition_count
        )?;
        if !self.failing_segments.is_empty() || !self.failing_partitions.is_empty() {
            write!(f, ": ")?;
            let mut first = true;
            for segment in &self.failing_segments {
                if !first {
                    write!(f, "; ")?;
                }
                first = false;
                write!(f, "{segment}")?;
            }
            for partition in &self.failing_partitions {
                if !first {
                    write!(f, "; ")?;
                }
                first = false;
                write!(f, "{partition}")?;
            }
        }
        write!(
            f,
            ". Likely cause: index cache pressure or insufficient capacity. \
             Suggested remediation: increase index-cache capacity, reduce the number of FTS \
             segments assigned to each executor, or adjust placement/segment sizing."
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsPrewarmSegmentStatus {
    pub segment_id: String,
    pub scalar_index_container_resident: bool,
    /// Whether the cached container shares the opened segment's prewarm state,
    /// including when its storage readers have been rebound to another request.
    pub scalar_index_container_matches_prewarmed: bool,
}

impl FtsPrewarmSegmentStatus {
    pub fn query_ready(&self) -> bool {
        self.scalar_index_container_resident && self.scalar_index_container_matches_prewarmed
    }
}

impl Display for FtsPrewarmSegmentStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut missing = Vec::new();
        if !self.scalar_index_container_resident {
            missing.push("resident scalar index container");
        }
        if !self.scalar_index_container_matches_prewarmed {
            missing.push("shared scalar index prewarm state");
        }
        write!(
            f,
            "segment {} missing {}",
            self.segment_id,
            missing.join(", ")
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsPrewarmPartitionStatus {
    pub segment_id: Option<String>,
    pub partition_id: u64,
    pub documents: FtsPrewarmDocumentStatus,
    pub posting_validation_ready: bool,
    pub posting_resident: bool,
    pub position_resident: Option<bool>,
}

impl FtsPrewarmPartitionStatus {
    pub fn query_ready(&self) -> bool {
        self.documents.query_ready()
            && self.posting_validation_ready
            && self.posting_resident
            && self.position_resident.unwrap_or(true)
    }
}

impl Display for FtsPrewarmPartitionStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut missing = Vec::new();
        if !self.documents.prewarm_complete {
            missing.push("document prewarm completion");
        }
        if !self.documents.scoring_ready {
            missing.push("scoring lengths/norms");
        }
        if !self.documents.reverse_lookup_ready {
            missing.push("reverse document lookup");
        }
        if !self.documents.ascending_addresses_ready {
            missing.push("memoized ascending-address gate");
        }
        if !self.documents.projection_resident {
            missing.push("resident row-address projection");
        }
        if !self.posting_validation_ready {
            missing.push("posting validation");
        }
        if !self.posting_resident {
            missing.push("resident posting lists");
        }
        if self.position_resident == Some(false) {
            missing.push("resident positions");
        }
        let segment = self
            .segment_id
            .as_deref()
            .map(|segment_id| format!("segment {segment_id} "))
            .unwrap_or_default();
        write!(
            f,
            "{}partition {} missing {}",
            segment,
            self.partition_id,
            missing.join(", ")
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FtsPrewarmDocumentStatus {
    pub prewarm_complete: bool,
    pub scoring_ready: bool,
    pub reverse_lookup_ready: bool,
    /// Whether the memoized "are the stored addresses strictly ascending?"
    /// answer is populated. Cross-field search reads it on every query, so a
    /// prewarmed partition that left it empty would still pay an O(num_docs)
    /// address scan on its first query.
    pub ascending_addresses_ready: bool,
    pub projection_resident: bool,
}

impl FtsPrewarmDocumentStatus {
    pub fn query_ready(&self) -> bool {
        self.prewarm_complete
            && self.scoring_ready
            && self.reverse_lookup_ready
            && self.ascending_addresses_ready
            && self.projection_resident
    }
}

/// Options for prewarming an index.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrewarmOptions {
    Fts(FtsPrewarmOptions),
}

/// Fragment coverage summary for a logical index.
///
/// A logical index can contain multiple physical segments. This summary unions
/// their fragment bitmaps before comparing them with the dataset's current
/// fragments, so fragment counts are not inflated by duplicate segment entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexFragmentCoverage {
    /// Number of current dataset fragments covered by the index.
    pub covered_fragment_count: u64,
    /// Number of fragments in the current dataset.
    pub current_fragment_count: u64,
    /// Number of current dataset fragments not covered by the index.
    pub missing_fragment_count: u64,
    /// Number of indexed fragments that are no longer in the current dataset.
    pub stale_fragment_count: u64,
    /// Sum of the serialized sizes of the segment fragment bitmaps used to
    /// derive this coverage, in bytes.
    ///
    /// The bitmaps may be derived for the current query view (for example, by
    /// fragment reuse), so this estimate need not match the bytes persisted in
    /// the manifest or the original physical provenance of every segment.
    pub fragment_bitmap_size_bytes: u64,
}

/// Additional information about an index
///
/// Note that a single index might consist of multiple segments.  Each segment has its own
/// UUID and collection of files and covers some subset of the data fragments.
///
/// All segments in an index should have the same index type and index details.
pub trait IndexDescription: Send + Sync {
    /// Returns the index name
    ///
    /// This is the user-defined name of the index.  It is shared by all segments of the index
    /// and is what is used to refer to the index in the API.  It is guaranteed to be unique
    /// within the dataset.
    fn name(&self) -> &str;

    /// Returns the index metadata used by this description.
    ///
    /// There is one `IndexMetadata` for each segment of the index. In a query
    /// view, fields such as fragment coverage may be derived and therefore need
    /// not equal the raw values stored in the manifest.
    fn metadata(&self) -> &[IndexMetadata];

    /// Returns the physical index segments that make up this logical index.
    ///
    /// This is an alias for [`Self::metadata`] with a less ambiguous name.
    fn segments(&self) -> &[IndexMetadata] {
        self.metadata()
    }

    /// Returns the index type URL
    ///
    /// This is extracted from the type url of the index details
    fn type_url(&self) -> &str;

    /// Returns the index type
    ///
    /// This is a short string identifier that is friendlier than the type URL but not
    /// guaranteed to be unique.
    ///
    /// This is calculated by the plugin and will be "Unknown" if no plugin could be found
    /// for the type URL.
    fn index_type(&self) -> &str;

    /// Returns the number of rows indexed by the index, across all segments.
    ///
    /// This is an approximate count and may include rows that have been
    /// deleted.
    fn rows_indexed(&self) -> u64;

    /// Returns the ids of the fields that the index is built on.
    fn field_ids(&self) -> &[FieldId];

    /// Returns a JSON string representation of the index details
    ///
    /// The format of these details will vary depending on the index type and
    /// since indexes can be provided by plugins we cannot fully define it here.
    ///
    /// However, plugins should do their best to maintain backwards compatibility
    /// and consider this method part of the public API.
    ///
    /// See individual index plugins for more description of the expected format.
    ///
    /// System indices return `{}` because their internal metadata is not
    /// serialized through scalar index plugins.
    ///
    /// The conversion from Any to JSON is controlled by the index
    /// plugin.  As a result, this method may fail if there is no plugin
    /// available for the index.
    fn details(&self) -> Result<String>;

    /// Returns the total size in bytes of all files across all segments.
    ///
    /// Returns `None` if file size information is not available for any segment
    /// (for backward compatibility with indices created before file tracking was added).
    fn total_size_bytes(&self) -> Option<u64>;

    /// Returns aggregate fragment coverage for this logical index.
    ///
    /// Counts and the bitmap-size estimate describe the fragment bitmaps
    /// exposed by [`Self::metadata`] for the current query view. Those bitmaps
    /// may be derived and need not match the original manifest entries.
    ///
    /// Returns `None` for system indices, whose bitmaps have index-specific
    /// semantics, or when any segment's coverage cannot be represented by its
    /// fragment bitmap.
    fn fragment_coverage(&self) -> Option<&IndexFragmentCoverage> {
        None
    }
}

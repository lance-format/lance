// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_ids_preserving_layout_async};
use std::fmt::{Debug, Display};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::{
    cmp::{Reverse, min},
    collections::BinaryHeap,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ops::Range,
    time::Instant,
};

use crate::metrics::NoOpMetricsCollector;
use crate::prefilter::NoFilter;
use crate::scalar::registry::{TrainingCriteria, TrainingOrdering};
use crate::vector::graph::OrderedFloat;
use arrow::array::{BooleanBuilder, FixedSizeListBuilder, Float32Builder, Int32Builder};
use arrow::datatypes::{self, Float32Type, Int32Type, UInt64Type};
use arrow::{
    array::{
        AsArray, LargeBinaryBuilder, ListBuilder, StringBuilder, UInt32Builder, UInt64Builder,
    },
    buffer::{Buffer, OffsetBuffer},
};
use arrow::{buffer::ScalarBuffer, datatypes::UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, LargeBinaryArray, ListArray, OffsetSizeTrait,
    RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::metrics::Time;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use fst::{Automaton, IntoStreamer, Streamer};
use futures::{FutureExt, Stream, StreamExt, TryStreamExt, stream};
use itertools::{Either, Itertools};
use lance_arrow::{RecordBatchExt, iter_str_array};
use lance_core::cache::{
    CacheCodec, CacheKey, CacheKeySchema, KeyBuilder, LanceCache, WeakLanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::{DataFusionResult, LanceOptionExt};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::utils::tracing::{IO_TYPE_LOAD_SCALAR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, ROW_ID, ROW_ID_FIELD, Result};
use lance_derive::async_trait;
use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps};
use roaring::{RoaringBitmap, RoaringTreemap};
use std::sync::LazyLock;
use tokio::{
    sync::{Mutex, OnceCell},
    task::spawn_blocking,
};
use tracing::{debug, info, instrument, warn};

use super::documents::{
    AddressKeyedDocuments, DocId, DocLengths, DocVisibility, PartitionDocumentStore,
    PartitionDocuments,
};
use super::encoding::{MAX_POSTING_BLOCK_SIZE, PositionBlockBuilder};
use super::impact::{
    IMPACT_LEVEL1_BLOCKS, ImpactSkipData, ImpactSkipDataBuilder, SingleBlockImpactCache,
};
use super::iter::PostingListIterator;
use super::tokenizer::{LEGACY_BLOCK_SIZE, validate_block_size};
use super::{
    DocumentGranularity, FlatFieldStats, InvertedIndexBuilder, InvertedIndexParams,
    PreparedBm25Query, wand::*,
};
use super::{
    builder::{InnerBuilder, PositionRecorder},
    iter::CompressedPostingListIterator,
};
use super::{
    builder::{
        ScoredDoc, doc_file_path, inverted_list_schema_for_version_with_block_size_and_impacts,
        posting_file_path, token_file_path,
    },
    iter::PlainPostingListIterator,
    query::*,
    scorer::{IndexBM25Scorer, K1, Scorer, bm25_length_norm, bm25_tf_factor},
};
use crate::progress::IndexBuildProgress;
use crate::scalar::inverted::scorer::MemBM25Scorer;
use crate::scalar::inverted::tokenizer::document_tokenizer::LanceTokenizer;
use crate::scalar::{
    AnyQuery, BuiltinIndexType, CreatedIndex, IndexReader, IndexStore, MetricsCollector,
    OldIndexDataFilter, RowIdRemapper, ScalarIndex, ScalarIndexParams, SearchResult, TokenQuery,
    UpdateCriteria,
};
use crate::{
    FtsPrewarmDiagnostics, FtsPrewarmOptions, FtsPrewarmPartitionStatus, FtsPrewarmResult, Index,
};
use crate::{prefilter::PreFilter, scalar::inverted::iter::take_fst_keys};
use std::str::FromStr;

mod cache;
mod doc_set;
mod flat_search;
mod format;
mod grouping;
mod inverted_index;
mod partition;
mod position_blocks;
mod posting_batch_builder;
mod posting_builder;
mod posting_list;
mod posting_prewarm;
mod posting_reader;
pub(super) mod posting_remap;
mod prewarm;
mod residual_text;
#[doc(hidden)]
pub use residual_text::{
    AdmittedFtsDocument, AdmittedFtsVocabulary, AdmittedResidualDocView, AdmittedResidualScanner,
};
mod scan_statistics;
pub(super) mod scheduling;
mod search;
pub use search::FtsRankedDocumentHeap;
mod search_candidates;
mod token_set;
mod whole_positions;

pub use cache::*;
pub use doc_set::*;
pub use flat_search::*;
pub use format::*;
use grouping::*;
pub use inverted_index::*;
pub use partition::*;
use position_blocks::EncodedPositionBlocks;
pub(super) use posting_batch_builder::*;
pub use posting_builder::*;
pub use posting_list::*;
pub use posting_reader::*;
use prewarm::*;
pub(super) use prewarm::{POSTING_READ_CHUNK_TARGET_BYTES, POSTING_READ_MAX_CHUNK_TOKENS};
pub use scan_statistics::*;
pub(super) use search::expand_fuzzy_vocabulary;
pub(super) use search_candidates::*;
#[cfg(test)]
use token_set::TokenBacking;
pub use token_set::*;
pub(in crate::scalar::inverted) use token_set::{
    DictionaryOpenBudget, fst_builder_workspace_bytes,
};

// The posting format stores list and block maxima scaled by this f32
// expression. Keep both writers and the inverse used by pruning on that
// scale. Dividing an old maximum by the query IDF can underestimate it.
#[inline]
fn posting_idf(token_docs: usize, num_docs: usize) -> f32 {
    let num_docs = num_docs as f32;
    ((num_docs - token_docs as f32 + 0.5) / (token_docs as f32 + 0.5) + 1.0).ln()
}

/// Walk `posting` as `(row_id, frequency)` over the rows that still exist,
/// translating each posting's key into a row id.
///
/// Compressed postings key on a partition-local doc id, so they go through
/// `docs`; legacy plain postings key on the row id directly.
///
/// A remapped partition keeps a deleted document's slot so the posting lists stay
/// aligned with its DocIds, and `row_address` answers `TOMBSTONE_ROW` for it.
/// Those postings are dropped here: a default prefilter mask is an empty block
/// list, which selects them, and `doc_length_at` reports 0 for them, which would
/// hand them the largest `doc_weight` there is. The single-column `wand` cursor
/// guards the same way.
pub(in crate::scalar::inverted) fn live_posting_rows<'a>(
    posting: &'a PostingList,
    docs: &'a AddressKeyedDocuments,
    is_legacy: bool,
) -> impl Iterator<Item = (u64, u32)> + 'a {
    let mut run_hint = 0usize;
    posting.iter().filter_map(move |(posting_doc_id, freq, _)| {
        let row_id = if is_legacy {
            posting_doc_id
        } else {
            docs.row_address_with_hint(posting_doc_id as u32, &mut run_hint)
        };
        (row_id != RowAddress::TOMBSTONE_ROW).then_some((row_id, freq))
    })
}

#[cfg(test)]
mod tests;

mod total_hits;

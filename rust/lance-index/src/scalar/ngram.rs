// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::RowAddrTranslatorRef;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::RowAddrTranslator;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_ids_roaring_tree_map_async};
use std::any::Any;
use std::collections::BTreeMap;
use std::iter::once;
use std::pin::Pin;
use std::time::Instant;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};

use super::btree::OrderableScalarValue;
use super::lance_format::LanceIndexStore;
use super::scan_postings::{StoredPostingStatistics, dictionary, read_posting_statistics};
use super::{
    AnyQuery, BuiltinIndexType, IndexFile, IndexReader, IndexStore, IndexWriter, MetricsCollector,
    ScalarIndex, ScalarIndexParams, SearchResult, TextQuery,
};
use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::metrics::NoOpMetricsCollector;
use crate::pbold;
use crate::scalar::expression::{ScalarQueryParser, TextQueryParser};
use crate::scalar::registry::{
    BasicTrainer, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria, TrainingOrdering,
    TrainingRequest, VALUE_COLUMN_NAME,
};
use crate::scalar::{CreatedIndex, RowIdRemapper, UpdateCriteria};
use crate::{Index, IndexType};
use arrow::array::{AsArray, UInt32Builder};
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{UInt32Type, UInt64Type};
use arrow_array::{BinaryArray, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_common::ScalarValue;
use datafusion_execution::SendableRecordBatchStream;
use futures::{Future, FutureExt, Stream, StreamExt, TryStreamExt, stream};
use lance_arrow::iter_str_array;
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
    KeyBuilder, LanceCache, WeakLanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::LanceOptionExt;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempDir;
use lance_core::utils::tokio::{get_global_num_compute_intensive_cpus, limit_compute_concurrency};
use lance_core::utils::tracing::{IO_TYPE_LOAD_SCALAR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_io::object_store::ObjectStore;
use lance_io::stream::RecordBatchStream;
use lance_select::{RowAddrTreeMap, RowSetOps};
use lance_tokenizer::{
    AlphaNumOnlyFilter, AsciiFoldingFilter, AsciiFoldingPolicy, LowerCaser, NgramTokenizer,
    RawTokenizer, TextAnalyzer,
};
use log::info;
use roaring::{RoaringBitmap, RoaringTreemap};
use serde::{Deserialize, Serialize};
use tracing::instrument;

mod ngram_regex;
pub(crate) use ngram_regex::regex_can_use_index;

const TOKENS_COL: &str = "tokens";
const POSTING_LIST_COL: &str = "posting_list";
pub const POSTINGS_FILENAME: &str = "ngram_postings.lance";
/// NGram index format version 0: the posting lists hold row ids (`_rowid`).
///
/// A row id and a row address are the same value on a dataset that does not
/// use stable row ids, so a freshly built index is still labeled this version
/// there even though training always scans addresses -- see
/// `build_scalar_index`'s override of the trained version. That keeps a user
/// who never turns on stable row ids from seeing any forward-compatibility
/// impact from the address-domain migration: old builds already understand
/// this version.
pub const NGRAM_ROW_ID_DOMAIN_VERSION: u32 = 0;
/// NGram index format version 1: the posting lists hold physical row
/// addresses (`_rowaddr`).
pub const NGRAM_ROW_ADDR_DOMAIN_VERSION: u32 = 1;
/// NGram index format version 2: the posting lists hold physical row
/// addresses, as in version 1, and the details record an ASCII folding policy
/// other than [`AsciiFoldingPolicy::Historical`]. A reader that predates the
/// policy ignores the field, so the policy is gated by this version: such a
/// reader skips the segment instead of folding query text the historical way.
pub const NGRAM_ASCII_FOLDING_POLICY_VERSION: u32 = 2;
/// The latest index format version
const NGRAM_INDEX_VERSION: u32 = NGRAM_ASCII_FOLDING_POLICY_VERSION;

/// The format version that records `results_are_row_addresses` and the
/// segment's ASCII folding policy.
///
/// A non-historical policy is only ever written in the row-address domain:
/// every segment that has one was trained after both changes.
fn ngram_index_version(
    results_are_row_addresses: bool,
    ascii_folding_policy: AsciiFoldingPolicy,
) -> u32 {
    if ascii_folding_policy != AsciiFoldingPolicy::Historical {
        NGRAM_ASCII_FOLDING_POLICY_VERSION
    } else if results_are_row_addresses {
        NGRAM_ROW_ADDR_DOMAIN_VERSION
    } else {
        NGRAM_ROW_ID_DOMAIN_VERSION
    }
}

/// An i32-offset Binary array can hold at most i32::MAX bytes of values in total,
/// so a spill state whose serialized posting lists exceed that must be written as
/// multiple record batches (same approach as the bitmap index).  Leave headroom.
const MAX_POSTING_LIST_BATCH_BYTES: usize = i32::MAX as usize - 1024 * 1024;
const POSTING_LIST_STREAM_BATCH_ROWS: usize = 64;

/// Rows requested per input batch when streaming the postings file, for readers
/// whose decoder guarantees byte splitting (V1 row groups, the V2.0 decoder).
///
/// This is only a request: the file decoder may return smaller batches. For
/// readers without that guarantee (V2.1+ structural decoding, which splits by
/// row count only) the spill reader requests one row per batch instead, so a
/// large posting is never batched with another row into one overflow. Both
/// cases are a single sequential pass, unlike #7607's one `read_range` call
/// per trigram, which turned update/remap into one object-store GET per
/// trigram (#9881).
const POSTING_LIST_READ_BATCH_ROWS: usize = 1024;

/// Input batches decoded ahead of the consumer.
const POSTING_LIST_READ_BATCH_READAHEAD: u32 = 2;

use std::sync::LazyLock;

pub static TOKENS_FIELD: LazyLock<Field> =
    LazyLock::new(|| Field::new(TOKENS_COL, DataType::UInt32, true));
pub static POSTINGS_FIELD: LazyLock<Field> = LazyLock::new(|| {
    Field::new(POSTING_LIST_COL, DataType::Binary, false).with_metadata(HashMap::from([(
        lance_encoding::constants::COMPRESSION_META_KEY.to_string(),
        "none".to_string(),
    )]))
});
pub static POSTINGS_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        TOKENS_FIELD.clone(),
        POSTINGS_FIELD.clone(),
    ]))
});
/// Lower-cases and ASCII-folds text the way every segment written before the
/// folding policy existed did ([`AsciiFoldingPolicy::Historical`]).
pub static TEXT_PREPPER: LazyLock<TextAnalyzer> = LazyLock::new(|| {
    TextAnalyzer::builder(RawTokenizer::default())
        .filter(LowerCaser)
        .filter(AsciiFoldingFilter::new(AsciiFoldingPolicy::Historical))
        .build()
});
/// Lower-cases and ASCII-folds text with
/// [`AsciiFoldingPolicy::PreserveNonAscii`].
static PRESERVE_NON_ASCII_TEXT_PREPPER: LazyLock<TextAnalyzer> = LazyLock::new(|| {
    TextAnalyzer::builder(RawTokenizer::default())
        .filter(LowerCaser)
        .filter(AsciiFoldingFilter::new(
            AsciiFoldingPolicy::PreserveNonAscii,
        ))
        .build()
});

/// The text normalization a segment with `policy` was built with.
fn text_prepper(policy: AsciiFoldingPolicy) -> &'static TextAnalyzer {
    match policy {
        AsciiFoldingPolicy::Historical => &TEXT_PREPPER,
        AsciiFoldingPolicy::PreserveNonAscii => &PRESERVE_NON_ASCII_TEXT_PREPPER,
    }
}
/// Currently we ALWAYS use trigrams with ascii folding and lower casing.  We may want to make this configurable in the future.
pub static NGRAM_TOKENIZER: LazyLock<TextAnalyzer> = LazyLock::new(|| {
    TextAnalyzer::builder(NgramTokenizer::all_ngrams(3, 3).unwrap())
        .filter(AlphaNumOnlyFilter)
        .build()
});

// Helper function to apply a function to each token in a text
fn tokenize_visitor(
    tokenizer: &TextAnalyzer,
    ascii_folding_policy: AsciiFoldingPolicy,
    text: &str,
    mut visitor: impl FnMut(&String),
) {
    // The token_stream method is mutable.  As far as I can tell this is to enforce exclusivity and not
    // true mutability.  For example, the object returned by `token_stream` has thread-local state but
    // it is reset each time `token_stream` is called.
    //
    // However, I don't see this documented anywhere and I'm not sure about relying on it.  For now, we
    // make a clone as that seems to be the safer option.  All the tokenizers we use here should be trivially
    // cloneable (although it requires a heap allocation so may be worth investigating in the future)
    let mut prepper = text_prepper(ascii_folding_policy).clone();
    let mut tokenizer = tokenizer.clone();
    let mut raw_stream = prepper.token_stream(text);
    while raw_stream.advance() {
        let mut token_stream = tokenizer.token_stream(&raw_stream.token().text);
        while token_stream.advance() {
            visitor(&token_stream.token().text);
        }
    }
}

const ALPHA_SPAN: usize = 37;
const MAX_TOKEN: usize = ALPHA_SPAN.pow(2) + ALPHA_SPAN;
const MIN_TOKEN: usize = 0;
/// The width, in characters, of the tokens stored in an ngram index.
///
/// Trigrams are the standard choice for substring search: they are selective
/// enough to prune well while keeping the token space small enough
/// (`ALPHA_SPAN^3`) to address with a `u32`.  This must match the tokenizer
/// configured in [`NGRAM_TOKENIZER`].
const NGRAM_N: usize = 3;

// Convert an ngram (string) to a token (u32).  This helps avoid heap allocations
// and it makes it easier to partition the tokens for shuffling
//
// There are 36 alphanumeric values and we add 1 for the NULL token giving us 37^3
// potential tokens.
//
// "" => 0
// "?" => 37^2 * ?
// "?$" => 37^2 * ? + 37 * $
// "?$#" => 37^2 * ? + 37 * $ + #
// ...
//
// The ?,$,# represent the position in the alphabet (+1 to distinguish from NULL)
//
// Small strings get the larger multipliers because those ngrams are
// less likely to be unique and will have larger bitmaps.  We want to
// spread those out.
//
// NOTE: Today we hard-code trigrams and we do not include 1-grams or 2-grams so this
// function is more general than it needs to be...just in case.
fn ngram_to_token(ngram: &str, ngram_length: usize) -> u32 {
    let mut token = 0;
    // Empty string will get 0
    for (idx, byte) in ngram.bytes().enumerate() {
        let pos = if byte <= b'9' {
            byte - b'0'
        } else if byte <= b'z' {
            byte - b'a' + 10
        } else {
            unreachable!()
        } + 1;
        debug_assert!(pos < ALPHA_SPAN as u8);
        let mult = ALPHA_SPAN.pow(ngram_length as u32 - idx as u32 - 1) as u32;
        token += pos as u32 * mult;
    }
    token
}

/// Encode a canonical, exact trigram dictionary key.
pub fn scan_ngram_token(ngram: &str) -> Result<u32> {
    if ngram.len() != NGRAM_N
        || !ngram
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    {
        return Err(Error::invalid_input(format!(
            "expected three ASCII lowercase letters or digits, got {ngram:?}"
        )));
    }
    Ok(ngram_to_token(ngram, NGRAM_N))
}

async fn scan_ngram_dictionary(
    reader: &dyn IndexReader,
) -> Result<Arc<super::scan_postings::PostingDictionary>> {
    dictionary(
        reader,
        POSTINGS_FILENAME,
        TOKENS_COL,
        &DataType::UInt32,
        POSTING_LIST_COL,
        |key| {
            let &ScalarValue::UInt32(Some(token)) = key else {
                return false;
            };
            let radix = ALPHA_SPAN as u32;
            token == 0
                || (token < radix.pow(NGRAM_N as u32)
                    && (0..NGRAM_N as u32).all(|i| token / radix.pow(i) % radix != 0))
        },
    )
    .await
}

/// Count the native NGram dictionary keys, excluding the reserved null token.
pub async fn read_ngram_scan_summary(store: &dyn IndexStore) -> Result<u64> {
    let reader = store.open_index_file(POSTINGS_FILENAME).await?;
    let keys = scan_ngram_dictionary(reader.as_ref()).await?;
    let has_null_token = keys
        .keys
        .contains_key(&OrderableScalarValue(ScalarValue::UInt32(Some(0))));
    Ok(keys.keys.len() as u64 - u64::from(has_null_token))
}

/// Measure raw postings for distinct encoded native NGram keys.
pub async fn read_ngram_postings(
    store: &dyn IndexStore,
    tokens: &[u32],
) -> Result<Vec<StoredPostingStatistics>> {
    let reader = store.open_index_file(POSTINGS_FILENAME).await?;
    let keys = scan_ngram_dictionary(reader.as_ref()).await?;
    read_posting_statistics(
        reader.as_ref(),
        POSTINGS_FILENAME,
        POSTING_LIST_COL,
        tokens
            .iter()
            .map(|&token| {
                keys.keys
                    .get(&OrderableScalarValue(ScalarValue::UInt32(Some(token))))
                    .copied()
            })
            .collect(),
        store.io_parallelism(),
        |value| {
            RoaringTreemap::deserialize_from(value)
                .map(|bitmap| bitmap.len())
                .map_err(|error| {
                    Error::corrupt_file_named(
                        POSTINGS_FILENAME,
                        format!("invalid posting bitmap: {error}"),
                    )
                })
        },
    )
    .await
}

/// The inverse of [`ngram_to_token`].
fn token_to_ngram(token: u32, ngram_length: usize) -> String {
    (0..ngram_length as u32)
        .rev()
        .map(|idx| {
            let pos = (token / (ALPHA_SPAN as u32).pow(idx) % ALPHA_SPAN as u32) as u8 - 1;
            (if pos < 10 {
                b'0' + pos
            } else {
                b'a' + pos - 10
            }) as char
        })
        .collect()
}

/// The trigram condition a regex is answered with, as a plan shows it.
///
/// A plan is formatted without the segments it runs on, so this shows the
/// condition of a segment with [`AsciiFoldingPolicy::PreserveNonAscii`], the
/// policy of every newly built index. A segment with the historical policy
/// derives its own condition from the same pattern.
pub(crate) fn regex_trigrams(pattern: &str) -> String {
    const MAX_LEN: usize = 256;
    let mut trigrams =
        ngram_regex::regex_to_trigram_query(pattern, AsciiFoldingPolicy::PreserveNonAscii)
            .to_string();
    if trigrams.len() > MAX_LEN {
        trigrams.truncate(MAX_LEN);
        trigrams.push_str("...");
    }
    trigrams
}

/// Basic stats about an ngram index
#[derive(Serialize)]
struct NGramStatistics {
    num_ngrams: usize,
}

/// The row ids that contain a given ngram
#[derive(Debug)]
pub struct NGramPostingList {
    bitmap: RoaringTreemap,
}

impl DeepSizeOf for NGramPostingList {
    fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
        self.bitmap.serialized_size()
    }
}

impl CacheCodecImpl for NGramPostingList {
    const TYPE_ID: &'static str = "lance.scalar.NGramPostingList";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        // Roaring's portable serialization frames the entire cache body.
        self.bitmap.serialize_into(writer.raw_writer())?;
        Ok(())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        Ok(Self {
            bitmap: RoaringTreemap::deserialize_from(reader.body().as_ref())?,
        })
    }
}

// Cache key implementation for type-safe cache access
#[derive(Debug, Clone)]
pub struct NGramPostingListKey {
    pub row_offset: u32,
}

impl CacheKey for NGramPostingListKey {
    type ValueType = NGramPostingList;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("posting-list-{}", self.row_offset).into()
    }

    fn type_name() -> &'static str {
        "NGramPostingList"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<NGramPostingList>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.ngram-posting-list-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.row_offset);
    }
}

impl NGramPostingList {
    fn bitmap_from_batch(batch: &RecordBatch) -> Result<RoaringTreemap> {
        let bitmap_bytes = batch.column(0).as_binary::<i32>().value(0);
        RoaringTreemap::deserialize_from(bitmap_bytes)
            .map_err(|e| Error::internal(format!("Error deserializing ngram list: {}", e)))
    }

    fn intersect<'a>(lists: impl IntoIterator<Item = &'a Self>) -> RoaringTreemap {
        let mut iter = lists.into_iter();
        let mut result = iter
            .next()
            .map(|list| list.bitmap.clone())
            .unwrap_or_default();
        for list in iter {
            result &= &list.bitmap;
        }
        result
    }
}

/// Reads on-demand ngram posting lists from storage (and stores them in a cache)
struct NGramPostingListReader {
    reader: Arc<dyn IndexReader>,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    index_cache: WeakLanceCache,
}

impl DeepSizeOf for NGramPostingListReader {
    fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
        0
    }
}

impl std::fmt::Debug for NGramPostingListReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NGramListReader").finish()
    }
}

impl NGramPostingListReader {
    /// The posting list holding `bitmap`, with its row ids translated by this
    /// reader's remapper, if any.
    async fn posting_list(&self, bitmap: RoaringTreemap) -> Result<NGramPostingList> {
        let bitmap = if let Some(remapper) = self.batch_remapper.as_ref() {
            // Tagged asynchronous path.
            remap_row_ids_roaring_tree_map_async(remapper.as_ref(), &bitmap).await?
        } else if let Some(frag_reuse_index) = self.frag_reuse_index.as_ref() {
            // Legacy synchronous remapping path.
            frag_reuse_index.remap_row_ids_roaring_tree_map(&bitmap)
        } else {
            bitmap
        };
        Ok(NGramPostingList { bitmap })
    }

    #[instrument(level = "debug", skip(self, metrics))]
    pub async fn ngram_list(
        &self,
        row_offset: u32,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<NGramPostingList>> {
        let result = self.index_cache.get_or_insert_with_key_hit(NGramPostingListKey { row_offset }, || async move {
            metrics.record_part_load();
                tracing::info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="ngram", part_id=row_offset);
                let batch = self
                    .reader
                    .read_range(
                        row_offset as usize..row_offset as usize + 1,
                        Some(&[POSTING_LIST_COL]),
                    )
                    .await?;
                self.posting_list(NGramPostingList::bitmap_from_batch(&batch)?).await
        }).await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        result.map(|(v, _)| v)
    }
}

/// An ngram index
///
/// At a high level this is an inverted index that maps ngrams (small fixed size substrings) to the
/// row ids that contain them.
///
/// As a simple example consider a 1-gram index.  It would basically be a mapping from
/// each letter to the row ids that contain that letter.  Then, if the user searches for
/// "cat", the index would look up the row ids for "c", "a", and "t", and return the intersection
/// of those row ids because only rows have at least one c, a, and t could possible contain "cat".
///
/// This is an in-exact index, similar to a bloom filter.  It can return false positives and a
/// recheck step is needed to confirm the results.
///
/// Note that it cannot return false negatives.
pub struct NGramIndex {
    /// The mapping from tokens to row offsets
    tokens: Arc<HashMap<u32, u32>>,
    /// The reader for the posting lists
    list_reader: Arc<NGramPostingListReader>,
    /// The tokenizer used to tokenize text.  Note: not all tokenizers can be used with this index.  For
    /// example, a stemming tokenizer would not work well because "dozing" would stem to "doze" and if the
    /// search term is "zing" it would not match.  As a result, this tokenizer is not as configurable as the
    /// tokenizers used in an inverted index.
    tokenizer: TextAnalyzer,
    io_parallelism: usize,
    /// The store that owns the index
    store: Arc<dyn IndexStore>,
    /// Whether the posting lists hold physical row addresses (`true`) or row
    /// ids directly (`false`, a segment persisted before
    /// [`NGRAM_ROW_ADDR_DOMAIN_VERSION`]). See
    /// [`ScalarIndex::results_are_row_addresses`].
    results_are_row_addresses: bool,
    /// The ASCII folding policy the segment was built with. Query text is
    /// folded the same way, and every segment derived from this one keeps it.
    ascii_folding_policy: AsciiFoldingPolicy,
}

impl std::fmt::Debug for NGramIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NGramIndex")
            .field("tokens", &self.tokens)
            .field("list_reader", &self.list_reader)
            .finish()
    }
}

impl DeepSizeOf for NGramIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.tokens.deep_size_of_children(context)
    }
}

impl NGramIndex {
    async fn from_store(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        ascii_folding_policy: AsciiFoldingPolicy,
    ) -> Result<Self> {
        let tokens = store.open_index_file(POSTINGS_FILENAME).await?;
        let tokens = tokens
            .read_range(0..tokens.num_rows(), Some(&[TOKENS_COL]))
            .await?;

        let tokens_map = HashMap::from_iter(
            tokens
                .column(0)
                .as_primitive::<UInt32Type>()
                .values()
                .iter()
                .copied()
                .enumerate()
                .map(|(idx, token)| (token, idx as u32)),
        );

        let posting_reader = Arc::new(NGramPostingListReader {
            reader: store.open_index_file(POSTINGS_FILENAME).await?,
            frag_reuse_index,
            batch_remapper: None,
            index_cache: WeakLanceCache::from(index_cache),
        });

        Ok(Self {
            io_parallelism: store.io_parallelism(),
            tokens: Arc::new(tokens_map),
            list_reader: posting_reader,
            tokenizer: NGRAM_TOKENIZER.clone(),
            store,
            results_are_row_addresses,
            ascii_folding_policy,
        })
    }

    async fn remap_state(
        &self,
        state: NGramIndexSpillState,
        mapping: RowAddrTranslatorRef<'_>,
    ) -> Result<Vec<RecordBatch>> {
        // A spill batch is bounded in serialized bytes, not in cardinality: a
        // common n-gram in a large full-coverage index decodes into millions
        // of addresses. Each posting is translated in slices of at most
        // `TRANSLATION_SLICE` addresses into a fresh bitmap, so the temporary
        // storage is bounded by the slice, never by the posting.
        const TRANSLATION_SLICE: usize = 64 * 1024;
        async fn translate_slice(
            mapping: RowAddrTranslatorRef<'_>,
            slice: &mut Vec<u64>,
            translated: &mut RoaringTreemap,
        ) -> Result<()> {
            // An address the translator does not touch stays as it is; a
            // deleted row is dropped.
            for new_row_id in mapping.remap_row_addrs(slice).await?.into_iter().flatten() {
                translated.insert(new_row_id);
            }
            slice.clear();
            Ok(())
        }
        let mut bitmaps = Vec::with_capacity(state.bitmaps.len());
        for posting_list in state.bitmaps {
            let mut translated = RoaringTreemap::new();
            let mut slice = Vec::with_capacity(TRANSLATION_SLICE.min(posting_list.len() as usize));
            for row_id in posting_list.iter() {
                slice.push(row_id);
                if slice.len() == TRANSLATION_SLICE {
                    translate_slice(mapping, &mut slice, &mut translated).await?;
                }
            }
            if !slice.is_empty() {
                translate_slice(mapping, &mut slice, &mut translated).await?;
            }
            bitmaps.push(translated);
        }

        NGramIndexSpillState {
            tokens: state.tokens,
            bitmaps,
        }
        .try_into_batches()
    }

    async fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        ascii_folding_policy: AsciiFoldingPolicy,
    ) -> Result<Arc<Self>>
    where
        Self: Sized,
    {
        Ok(Arc::new(
            Self::from_store(
                store,
                frag_reuse_index,
                index_cache,
                results_are_row_addresses,
                ascii_folding_policy,
            )
            .await?,
        ))
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        ascii_folding_policy: AsciiFoldingPolicy,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let mut index = Self::from_store(
            store,
            None,
            index_cache,
            results_are_row_addresses,
            ascii_folding_policy,
        )
        .await?;
        index.list_reader = Arc::new(NGramPostingListReader {
            reader: index.list_reader.reader.clone(),
            frag_reuse_index: None,
            batch_remapper: remapping,
            index_cache: WeakLanceCache::from(index_cache),
        });
        debug_assert!(
            index.list_reader.frag_reuse_index.is_none()
                || index.list_reader.batch_remapper.is_none()
        );
        Ok(Arc::new(index))
    }

    /// Merge several built NGram segments (and optional new data) into a single
    /// canonical segment in `dest_store`, unioning their posting lists by token
    /// without rescanning the dataset.
    ///
    /// `results_are_row_addresses` is the domain every source segment (and
    /// `new_data`) shares; the caller must not mix domains, since the posting
    /// lists are unioned as-is. The merged segment is written in that domain.
    ///
    /// `ascii_folding_policy` is likewise the policy every source segment
    /// shares: segments with different policies hold different trigrams for
    /// the same text and must never be merged. `new_data` is tokenized with it
    /// and the merged segment records it.
    pub async fn merge_segments(
        segment_stores: &[Arc<dyn IndexStore>],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<super::OldIndexDataFilter>],
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
        results_are_row_addresses: bool,
        ascii_folding_policy: AsciiFoldingPolicy,
    ) -> Result<CreatedIndex> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::merge_segments_with_remapper(
            segment_stores,
            new_data,
            dest_store,
            old_data_filters,
            frag_reuse_index,
            results_are_row_addresses,
            ascii_folding_policy,
        )
        .await
    }

    #[doc(hidden)]
    pub async fn merge_segments_with_remapper(
        segment_stores: &[Arc<dyn IndexStore>],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<super::OldIndexDataFilter>],
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        results_are_row_addresses: bool,
        ascii_folding_policy: AsciiFoldingPolicy,
    ) -> Result<CreatedIndex> {
        let mut builder = NGramIndexBuilder::try_new(
            NGramIndexBuilderOptions::default().with_ascii_folding_policy(ascii_folding_policy),
        )?;
        // Pure consolidation has no new rows, so skip `train` (and its
        // worker-per-partition tokenization pipeline) entirely.
        let new_data_spills = match new_data {
            Some(new_data) => builder.train(new_data).await?,
            None => Vec::new(),
        };
        let file = builder
            .merge_indices(
                new_data_spills,
                segment_stores,
                old_data_filters,
                frag_reuse_index,
                dest_store,
            )
            .await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&ngram_index_details(ascii_folding_policy))?,
            index_version: ngram_index_version(results_are_row_addresses, ascii_folding_policy),
            files: vec![file],
        })
    }
}

#[async_trait]
impl Index for NGramIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let ngram_stats = NGramStatistics {
            num_ngrams: self.tokens.len(),
        };
        serde_json::to_value(ngram_stats)
            .map_err(|e| Error::internal(format!("Error serializing statistics: {}", e)))
    }

    async fn prewarm(&self) -> Result<()> {
        // One sequential pass over the posting file, rather than one read per
        // token as a query would make.
        let mut lists = NGramIndexBuilder::stream_spill_reader(
            self.list_reader.reader.clone(),
            MAX_POSTING_LIST_BATCH_BYTES,
        )?;
        while let Some(state) = lists.try_next().await? {
            for (token, bitmap) in state.tokens.values().iter().zip(state.bitmaps) {
                let row_offset = *self.tokens.get(token).ok_or_else(|| {
                    Error::corrupt_file_named(
                        POSTINGS_FILENAME,
                        format!("ngram token {token} has a posting list but no token entry"),
                    )
                })?;
                let list = self.list_reader.posting_list(bitmap).await?;
                let inserted = self
                    .list_reader
                    .index_cache
                    .insert_with_key(&NGramPostingListKey { row_offset }, Arc::new(list))
                    .await;
                if !inserted {
                    return Err(Error::internal(
                        "Failed to prewarm index: cache is no longer available".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn index_type(&self) -> IndexType {
        IndexType::NGram
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut frag_ids = RoaringBitmap::new();
        for row_offset in self.tokens.values() {
            let list = self
                .list_reader
                .ngram_list(*row_offset, &NoOpMetricsCollector)
                .await?;
            frag_ids.extend(
                list.bitmap
                    .iter()
                    .map(|row_addr| RowAddress::from(row_addr).fragment_id()),
            );
        }
        Ok(frag_ids)
    }
}

impl NGramIndex {
    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        let reader = self.store.open_index_file(POSTINGS_FILENAME).await?;
        let mut writer = dest_store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await?;

        let mut spill_stream =
            NGramIndexBuilder::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)?;
        while let Some(state) = spill_stream.try_next().await? {
            for batch in self.remap_state(state, mapping).await? {
                writer.write_record_batch(batch).await?;
            }
        }

        let file = writer.finish().await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&ngram_index_details(
                self.ascii_folding_policy,
            ))?,
            // Preserve this segment's own domain: remapping a row-id-domain
            // segment (valid without stable row ids, where a row id already
            // is a row address) must not silently flip it to address domain.
            // Its folding policy is kept the same way.
            index_version: ngram_index_version(
                self.results_are_row_addresses,
                self.ascii_folding_policy,
            ),
            files: vec![file],
        })
    }
}

#[async_trait]
impl ScalarIndex for NGramIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query
            .as_any()
            .downcast_ref::<TextQuery>()
            .ok_or_else(|| Error::invalid_input_source("Query is not a TextQuery".into()))?;
        match query {
            TextQuery::StringContains(substr) => {
                // Count characters, not bytes: the tokenizer splits on
                // characters, so a two character multi-byte needle is just as
                // untokenizable as a two byte one.
                if substr.chars().count() < NGRAM_N {
                    // We know nothing on short searches, need to recheck all
                    return Ok(SearchResult::at_least(RowAddrTreeMap::new()));
                }

                let mut row_offsets = Vec::with_capacity(substr.len() * 3);
                let mut missing = false;
                tokenize_visitor(
                    &self.tokenizer,
                    self.ascii_folding_policy,
                    substr,
                    |ngram| {
                        let token = ngram_to_token(ngram, NGRAM_N);
                        if let Some(row_offset) = self.tokens.get(&token) {
                            row_offsets.push(*row_offset);
                        } else {
                            missing = true;
                        }
                    },
                );
                // At least one token was missing, so we know there are zero results
                if missing {
                    return Ok(SearchResult::exact(RowAddrTreeMap::new()));
                }
                // The needle was long enough but still yielded no tokens (e.g. the
                // tokenizer's filters dropped every character).  As with a short
                // needle, the index knows nothing and every row must be rechecked.
                if row_offsets.is_empty() {
                    return Ok(SearchResult::at_least(RowAddrTreeMap::new()));
                }
                let posting_lists = futures::stream::iter(
                    row_offsets
                        .into_iter()
                        .map(|row_offset| self.list_reader.ngram_list(row_offset, metrics)),
                )
                .buffer_unordered(self.io_parallelism)
                .try_collect::<Vec<_>>()
                .await?;
                metrics.record_comparisons(posting_lists.len());
                let list_refs = posting_lists.iter().map(|list| list.as_ref());
                let row_ids = NGramPostingList::intersect(list_refs);
                Ok(SearchResult::at_most(RowAddrTreeMap::from(row_ids)))
            }
            TextQuery::Regex(pattern) => {
                let trigram_query =
                    ngram_regex::regex_to_trigram_query(pattern, self.ascii_folding_policy);
                match &trigram_query {
                    // No usable trigram structure (e.g. `a.b`, `.*`): the index
                    // cannot prune, so every row must be rechecked.
                    ngram_regex::TrigramQuery::All => {
                        Ok(SearchResult::at_least(RowAddrTreeMap::new()))
                    }
                    // The pattern is provably unsatisfiable.
                    ngram_regex::TrigramQuery::None => {
                        Ok(SearchResult::exact(RowAddrTreeMap::new()))
                    }
                    _ => {
                        let mut tokens = HashSet::new();
                        ngram_regex::collect_tokens(&trigram_query, &mut tokens);
                        // Fetch the posting list for every trigram the condition
                        // references; a token absent from the index contributes
                        // an empty list, which `eval_trigram_query` handles.
                        let present = tokens.into_iter().filter_map(|token| {
                            self.tokens.get(&token).map(|offset| (token, *offset))
                        });
                        let lists = futures::stream::iter(present.map(|(token, offset)| {
                            self.list_reader
                                .ngram_list(offset, metrics)
                                .map(move |result| result.map(|list| (token, list)))
                        }))
                        .buffer_unordered(self.io_parallelism)
                        .try_collect::<Vec<(u32, Arc<NGramPostingList>)>>()
                        .await?;
                        metrics.record_comparisons(lists.len());
                        let bitmaps: HashMap<u32, RoaringTreemap> = lists
                            .into_iter()
                            .map(|(token, list)| (token, list.bitmap.clone()))
                            .collect();
                        let row_ids = ngram_regex::eval_trigram_query(&trigram_query, &bitmaps);
                        Ok(SearchResult::at_most(RowAddrTreeMap::from(row_ids)))
                    }
                }
            }
        }
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest_store).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<super::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        // New rows are tokenized with this segment's own policy: the result
        // holds old and new rows side by side.
        let mut builder = NGramIndexBuilder::try_new(
            NGramIndexBuilderOptions::default()
                .with_ascii_folding_policy(self.ascii_folding_policy),
        )?;
        let spill_files = builder.train(new_data).await?;

        let reader = self.list_reader.as_ref();
        let old_data_filter = old_data_filter.as_ref();
        let old_postings = NGramIndexBuilder::stream_spill_reader(
            reader.reader.clone(),
            MAX_POSTING_LIST_BATCH_BYTES,
        )?
        .and_then(|mut state| async move {
            if let Some(remapper) = reader.batch_remapper.as_deref() {
                for bitmap in &mut state.bitmaps {
                    *bitmap = remap_row_ids_roaring_tree_map_async(remapper, bitmap).await?;
                }
            }
            Ok(state.remap_and_filter_rows(reader.frag_reuse_index.as_deref(), old_data_filter))
        });
        let mut writer = dest_store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await?;
        let file = builder
            .merge_new_data_with_postings(spill_files, Box::pin(old_postings), writer.as_mut())
            .await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&ngram_index_details(
                self.ascii_folding_policy,
            ))?,
            // New data is always scanned as row addresses, which only matches a
            // row-id-domain segment where the two coincide (no stable row
            // ids); the caller rebuilds such a segment otherwise. Either way
            // the result keeps this segment's own domain and policy.
            index_version: ngram_index_version(
                self.results_are_row_addresses,
                self.ascii_folding_policy,
            ),
            files: vec![file],
        })
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(TrainingCriteria::new(TrainingOrdering::None).with_row_addr())
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        // Name the policy explicitly: parameters without one select the
        // policy of a new index, and a segment derived from this one must
        // keep this segment's policy.
        Ok(
            ScalarIndexParams::for_builtin(BuiltinIndexType::NGram).with_params(
                &NGramIndexParams {
                    ascii_folding_policy: Some(self.ascii_folding_policy),
                },
            ),
        )
    }
}

/// The training parameters of an NGram index.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct NGramIndexParams {
    /// The ASCII folding policy to build with. Absent selects
    /// [`AsciiFoldingPolicy::PreserveNonAscii`], the policy of a new index;
    /// parameters derived from an existing segment always name its policy.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_ascii_folding_policy",
        deserialize_with = "super::inverted::tokenizer::deserialize_ascii_folding_policy"
    )]
    pub ascii_folding_policy: Option<AsciiFoldingPolicy>,
}

impl NGramIndexParams {
    /// Parse `params`, the JSON parameters of an NGram index. Empty parameters
    /// are the defaults.
    pub fn from_json(params: &str) -> Result<Self> {
        if params.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(params)
            .map_err(|err| Error::invalid_input(format!("invalid NGram index parameters: {err}")))
    }

    /// The policy a segment built with these parameters records.
    pub fn effective_ascii_folding_policy(&self) -> AsciiFoldingPolicy {
        self.ascii_folding_policy
            .unwrap_or(AsciiFoldingPolicy::PreserveNonAscii)
    }
}

fn serialize_ascii_folding_policy<S: serde::Serializer>(
    policy: &Option<AsciiFoldingPolicy>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match policy {
        Some(policy) => serializer.serialize_str(
            super::inverted::tokenizer::ascii_folding_policy_name(*policy),
        ),
        None => serializer.serialize_none(),
    }
}

/// The details of an NGram segment built with `policy`. The historical policy
/// is recorded by leaving the field absent, as every older writer did.
fn ngram_index_details(policy: AsciiFoldingPolicy) -> pbold::NGramIndexDetails {
    pbold::NGramIndexDetails {
        ascii_folding_policy: (policy != AsciiFoldingPolicy::Historical)
            .then(|| pbold::AsciiFoldingPolicy::from(policy) as i32),
    }
}

/// The ASCII folding policy of an NGram segment persisted with `details` at
/// `index_version`.
///
/// Refuses a policy this build does not know, and a non-historical policy
/// below [`NGRAM_ASCII_FOLDING_POLICY_VERSION`]: only a writer that gated it
/// may record one, so such a segment is corrupt.
pub fn ngram_ascii_folding_policy(
    details: &prost_types::Any,
    index_version: u32,
) -> Result<AsciiFoldingPolicy> {
    let details = if details.value.is_empty() {
        pbold::NGramIndexDetails::default()
    } else {
        details.to_msg::<pbold::NGramIndexDetails>()?
    };
    let policy =
        super::inverted::tokenizer::ascii_folding_policy_from_proto(details.ascii_folding_policy)?;
    if policy != AsciiFoldingPolicy::Historical
        && index_version < NGRAM_ASCII_FOLDING_POLICY_VERSION
    {
        return Err(Error::invalid_input(format!(
            "NGram segment at index_version {index_version} records ASCII folding policy \
             '{}', which requires index_version {NGRAM_ASCII_FOLDING_POLICY_VERSION} or later",
            super::inverted::tokenizer::ascii_folding_policy_name(policy)
        )));
    }
    Ok(policy)
}

#[derive(Debug, Clone)]
pub struct NGramIndexBuilderOptions {
    tokens_per_spill: usize,
    /// How many partitions the token space is sharded across. Spilling is tracked
    /// per worker, so tests pin this to keep the spill/merge schedule deterministic.
    num_workers: usize,
    /// The ASCII folding policy text is tokenized with.
    ascii_folding_policy: AsciiFoldingPolicy,
}

impl NGramIndexBuilderOptions {
    /// Tokenize with `policy`. The default is
    /// [`AsciiFoldingPolicy::Historical`], so a caller that sets nothing
    /// builds what every older writer built.
    pub fn with_ascii_folding_policy(mut self, policy: AsciiFoldingPolicy) -> Self {
        self.ascii_folding_policy = policy;
        self
    }
}

// A higher value will use more RAM.  A lower value will have to do more spilling
static DEFAULT_TOKENS_PER_SPILL: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("LANCE_NGRAM_TOKENS_PER_SPILL")
        .unwrap_or_else(|_| "1000000000".to_string())
        .parse()
        .expect("failed to parse LANCE_NGRAM_TOKENS_PER_SPILL")
});
// How many partitions to use for shuffling out the work.  We slightly
// over-allocate this since the amount of work per-partition is not uniform.
//
// Increasing this may increase the performance but it could increase RAM (since we will spill less often)
// and could hurt performance (since there will be more files at the end for the final spill)
static DEFAULT_NUM_PARTITIONS: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("LANCE_NGRAM_NUM_PARTITIONS")
        .map(|s| s.parse().expect("failed to parse LANCE_NGRAM_PARALLELISM"))
        .unwrap_or((get_global_num_compute_intensive_cpus() * 4).max(128))
});
// Just enough so that tokenizing is faster than I/O
static DEFAULT_TOKENIZE_PARALLELISM: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("LANCE_NGRAM_TOKENIZE_PARALLELISM")
        .map(|s| {
            s.parse()
                .expect("failed to parse LANCE_NGRAM_TOKENIZE_PARALLELISM")
        })
        .unwrap_or(8)
});

impl Default for NGramIndexBuilderOptions {
    fn default() -> Self {
        Self {
            tokens_per_spill: *DEFAULT_TOKENS_PER_SPILL,
            num_workers: *DEFAULT_NUM_PARTITIONS,
            ascii_folding_policy: AsciiFoldingPolicy::Historical,
        }
    }
}

// An ordered list of tokens and bitmaps
//
// The `tokens` list is ordered by token value.  This makes it easier to merge spill files.
struct NGramIndexSpillState {
    tokens: UInt32Array,
    bitmaps: Vec<RoaringTreemap>,
}

struct NGramIndexSpillStateBuilder {
    tokens: UInt32Builder,
    bitmaps: Vec<RoaringTreemap>,
    serialized_bytes: usize,
}

impl NGramIndexSpillStateBuilder {
    fn new() -> Self {
        Self {
            tokens: UInt32Builder::with_capacity(0),
            bitmaps: Vec::new(),
            serialized_bytes: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.bitmaps.is_empty()
    }

    fn len(&self) -> usize {
        self.bitmaps.len()
    }

    fn push(
        &mut self,
        token: u32,
        bitmap: RoaringTreemap,
        max_batch_bytes: usize,
    ) -> Result<Option<NGramIndexSpillState>> {
        let posting_size = bitmap.serialized_size();
        if posting_size > max_batch_bytes {
            return Err(Error::invalid_input(format!(
                "posting list for ngram token {} serializes to {} bytes, which exceeds the {} bytes that fit in a single binary array",
                token, posting_size, max_batch_bytes,
            )));
        }

        let new_size = self
            .serialized_bytes
            .checked_add(posting_size)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "posting list byte size overflowed while adding ngram token {}",
                    token
                ))
            })?;
        let full_state = if !self.is_empty() && new_size > max_batch_bytes {
            Some(self.finish())
        } else {
            None
        };

        self.tokens.append_value(token);
        self.bitmaps.push(bitmap);
        self.serialized_bytes = posting_size
            .checked_add(if full_state.is_some() {
                0
            } else {
                self.serialized_bytes
            })
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "posting list byte size overflowed while adding ngram token {}",
                    token
                ))
            })?;

        Ok(full_state)
    }

    fn finish(&mut self) -> NGramIndexSpillState {
        self.serialized_bytes = 0;
        NGramIndexSpillState {
            tokens: std::mem::replace(&mut self.tokens, UInt32Builder::with_capacity(0)).finish(),
            bitmaps: std::mem::take(&mut self.bitmaps),
        }
    }
}

impl NGramIndexSpillState {
    fn try_from_batch(batch: RecordBatch) -> Result<Self> {
        let tokens = batch
            .column_by_name(TOKENS_COL)
            .expect_ok()?
            .as_primitive::<UInt32Type>()
            .clone();
        let postings = batch
            .column_by_name(POSTING_LIST_COL)
            .expect_ok()?
            .as_binary::<i32>();

        let bitmaps = postings
            .into_iter()
            .map(|bytes| {
                RoaringTreemap::deserialize_from(bytes.expect_ok()?)
                    .map_err(|e| Error::internal(format!("Error deserializing ngram list: {}", e)))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self { tokens, bitmaps })
    }

    fn try_into_batches(self) -> Result<Vec<RecordBatch>> {
        self.try_into_batches_impl(MAX_POSTING_LIST_BATCH_BYTES)
    }

    // Split into multiple batches so that the cumulative serialized posting bytes
    // of each batch stay under `max_batch_bytes`, avoiding i32 offset overflow in
    // the Binary posting array.  Postings are serialized straight into each batch's
    // values buffer to avoid a second contiguous copy of multi-GiB payloads.
    fn try_into_batches_impl(self, max_batch_bytes: usize) -> Result<Vec<RecordBatch>> {
        debug_assert_eq!(self.tokens.len(), self.bitmaps.len());
        debug_assert!(max_batch_bytes <= i32::MAX as usize);
        let make_batch =
            |tokens: UInt32Array, values: Vec<u8>, offsets: Vec<i32>| -> Result<RecordBatch> {
                let posting_array = BinaryArray::new(
                    OffsetBuffer::new(ScalarBuffer::from(offsets)),
                    Buffer::from_vec(values),
                    None,
                );
                Ok(RecordBatch::try_new(
                    POSTINGS_SCHEMA.clone(),
                    vec![Arc::new(tokens), Arc::new(posting_array)],
                )?)
            };

        let mut batches = Vec::new();
        let mut values: Vec<u8> = Vec::new();
        let mut offsets: Vec<i32> = vec![0];
        let mut batch_start = 0;
        for (idx, bitmap) in self.bitmaps.into_iter().enumerate() {
            let posting_size = bitmap.serialized_size();
            if posting_size > max_batch_bytes {
                return Err(Error::invalid_input(format!(
                    "posting list for ngram token {} serializes to {} bytes, which exceeds the {} bytes that fit in a single binary array",
                    self.tokens.value(idx),
                    posting_size,
                    max_batch_bytes,
                )));
            }
            if values.len() + posting_size > max_batch_bytes {
                batches.push(make_batch(
                    self.tokens.slice(batch_start, idx - batch_start),
                    std::mem::take(&mut values),
                    std::mem::replace(&mut offsets, vec![0]),
                )?);
                batch_start = idx;
            }
            bitmap.serialize_into(&mut values)?;
            offsets.push(values.len() as i32);
        }
        if offsets.len() > 1 || batches.is_empty() {
            batches.push(make_batch(
                self.tokens.slice(batch_start, offsets.len() - 1),
                values,
                offsets,
            )?);
        }
        Ok(batches)
    }

    fn remap_and_filter_rows(
        self,
        frag_reuse_index: Option<&dyn RowIdRemapper>,
        filter: Option<&super::OldIndexDataFilter>,
    ) -> Self {
        if let Some(fri) = frag_reuse_index {
            return self.remap_then_keep(fri, filter);
        }
        match filter {
            None => self,
            Some(filter) => self.retain_rows(filter),
        }
    }

    /// Remap stale addresses per row, keeping only rows still selected by
    /// `filter`. Used only under a pending deferred-remap compaction.
    fn remap_then_keep(
        self,
        fri: &dyn RowIdRemapper,
        filter: Option<&super::OldIndexDataFilter>,
    ) -> Self {
        let mut tokens = UInt32Builder::with_capacity(self.tokens.len());
        let mut bitmaps = Vec::with_capacity(self.bitmaps.len());
        for (token, bitmap) in self.tokens.values().iter().zip(self.bitmaps) {
            let remapped = fri.remap_row_ids_roaring_tree_map(&bitmap);
            let kept = match filter {
                Some(filter) => RoaringTreemap::from_iter(
                    remapped
                        .into_iter()
                        .filter(|row_id| old_filter_keeps(filter, *row_id)),
                ),
                None => remapped,
            };
            if !kept.is_empty() {
                tokens.append_value(*token);
                bitmaps.push(kept);
            }
        }
        Self {
            tokens: tokens.finish(),
            bitmaps,
        }
    }

    fn retain_rows(self, filter: &super::OldIndexDataFilter) -> Self {
        if let super::OldIndexDataFilter::Fragments { to_keep, .. } = filter
            && self.bitmaps.iter().all(|bitmap| {
                bitmap
                    .bitmaps()
                    .all(|(fragment, _)| to_keep.contains(fragment))
            })
        {
            return self;
        }
        let mut tokens = UInt32Builder::with_capacity(self.tokens.len());
        let mut bitmaps = Vec::with_capacity(self.bitmaps.len());
        for (token, bitmap) in self.tokens.values().iter().zip(self.bitmaps) {
            let kept = RoaringTreemap::from_iter(
                bitmap
                    .into_iter()
                    .filter(|row_id| old_filter_keeps(filter, *row_id)),
            );
            if !kept.is_empty() {
                tokens.append_value(*token);
                bitmaps.push(kept);
            }
        }
        Self {
            tokens: tokens.finish(),
            bitmaps,
        }
    }
}

fn old_filter_keeps(filter: &super::OldIndexDataFilter, row_id: u64) -> bool {
    match filter {
        super::OldIndexDataFilter::Fragments { to_keep, .. } => {
            to_keep.contains((row_id >> 32) as u32)
        }
        super::OldIndexDataFilter::RowIds(valid) => valid.contains(row_id),
        super::OldIndexDataFilter::RowAddresses {
            to_keep,
            deleted_rows,
            ..
        } => {
            to_keep.contains(RowAddress::from(row_id).fragment_id())
                && !deleted_rows.contains(row_id)
        }
    }
}

// As we're building we create a map from ngram to row ids.  When this map gets too large
// we spill it to disk.
struct NGramIndexBuildState {
    tokens_map: BTreeMap<u32, RoaringTreemap>,
}

impl NGramIndexBuildState {
    fn starting() -> Self {
        Self {
            tokens_map: BTreeMap::new(),
        }
    }

    fn take(&mut self) -> Self {
        let mut taken = Self::starting();
        std::mem::swap(&mut self.tokens_map, &mut taken.tokens_map);
        taken
    }

    fn into_spill(self) -> NGramIndexSpillState {
        // We can rely on these being in token order because of BTreeMap
        let tokens = UInt32Array::from_iter_values(self.tokens_map.keys().copied());
        let bitmaps = Vec::from_iter(self.tokens_map.into_values());

        NGramIndexSpillState { bitmaps, tokens }
    }
}

/// A builder for an ngram index
///
/// The builder is a small pipeline.  First, we read in the data and tokenize it.  This
/// stage uses fan-out parallelism to tokenize the data because tokenization may be a little
/// slower than I/O.
///
/// The second stage fans out much wider.  It partitions the tokens into a number of partitions.
/// Each partition has a BTreemap that maps tokens to row ids.  The partitions then build up
/// roaring treemaps.  When a partition gets too full it will spill to disk.
///
/// Once all the data is processed we spill all the parititons to disk and then we merge the
/// spill files into a single index file.
pub struct NGramIndexBuilder {
    tokenizer: TextAnalyzer,
    options: NGramIndexBuilderOptions,
    tmpdir: Arc<TempDir>,
    spill_store: Arc<dyn IndexStore>,

    tokens_seen: usize,
    worker_number: usize,
    has_flushed: bool,
    /// Flushes that merged into an existing spill file rather than writing the first
    /// one, aggregated across workers by `train`.
    merging_flushes: usize,

    state: NGramIndexBuildState,
}

impl NGramIndexBuilder {
    pub fn try_new(options: NGramIndexBuilderOptions) -> Result<Self> {
        Self::from_state(NGramIndexBuildState::starting(), options)
    }

    fn clone_worker(&self, worker_number: usize) -> Self {
        let mut bitmaps = Vec::with_capacity(36 * 36 * 36 + 1);
        // Token 0 is always the NULL bitmap
        bitmaps.push(RoaringTreemap::new());
        Self {
            tokenizer: self.tokenizer.clone(),
            state: NGramIndexBuildState::starting(),
            tmpdir: self.tmpdir.clone(),
            spill_store: self.spill_store.clone(),
            options: self.options.clone(),
            tokens_seen: 0,
            worker_number,
            has_flushed: false,
            merging_flushes: 0,
        }
    }

    fn from_state(state: NGramIndexBuildState, options: NGramIndexBuilderOptions) -> Result<Self> {
        let tokenizer = NGRAM_TOKENIZER.clone();

        let tmpdir = Arc::new(TempDir::default());
        let spill_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        Ok(Self {
            tokenizer,
            state,
            tmpdir,
            spill_store,
            options,
            tokens_seen: 0,
            worker_number: 0,
            has_flushed: false,
            merging_flushes: 0,
        })
    }

    fn validate_schema(schema: &Schema) -> Result<()> {
        if schema.fields().len() != 2 {
            return Err(Error::invalid_input_source(
                "Ngram index schema must have exactly two fields".into(),
            ));
        }
        let values_field = schema.field_with_name(VALUE_COLUMN_NAME)?;
        if *values_field.data_type() != DataType::Utf8
            && *values_field.data_type() != DataType::LargeUtf8
        {
            return Err(Error::invalid_input_source(
                "First field in ngram index schema must be of type Utf8/LargeUtf8".into(),
            ));
        }
        let row_addr_field = schema.field_with_name(ROW_ADDR)?;
        if *row_addr_field.data_type() != DataType::UInt64 {
            return Err(Error::invalid_input_source(
                "Second field in ngram index schema must be of type UInt64".into(),
            ));
        }
        Ok(())
    }

    async fn process_batch(&mut self, tokens_and_ids: Vec<(u32, u64)>) -> Result<()> {
        let mut tokens_seen = 0;
        for (token, row_id) in tokens_and_ids {
            tokens_seen += 1;
            // This would be a bit simpler with entry API but, at scale, the vast majority
            // of cases will be a hit and we want to avoid cloning the string if we can.  So
            // for now we do the double-hash.  We can simplify in the future with raw_entry
            // when it stabilizes.
            self.state
                .tokens_map
                .entry(token)
                .or_default()
                .insert(row_id);
        }
        self.tokens_seen += tokens_seen;
        if self.tokens_seen >= self.options.tokens_per_spill {
            let state = self.state.take();
            self.flush(state).await?;
        }
        Ok(())
    }

    fn spill_filename(id: usize) -> String {
        format!("spill-{}.lance", id)
    }

    fn tmp_spill_filename(id: usize) -> String {
        format!("spill-{}.lance.tmp", id)
    }

    async fn flush(&mut self, state: NGramIndexBuildState) -> Result<bool> {
        if self.tokens_seen == 0 {
            assert!(state.tokens_map.is_empty());
            return Ok(self.has_flushed);
        }
        self.tokens_seen = 0;
        let spill_state = state.into_spill();
        let flush_start = Instant::now();
        // The primary builder should never flush
        debug_assert_ne!(self.worker_number, 0);
        if self.has_flushed {
            self.merging_flushes += 1;
            info!("Merging flush for worker {}", self.worker_number);
            // If we have flushed before then we need to merge with the spill file
            let mut writer = self
                .spill_store
                .new_index_file(
                    &Self::tmp_spill_filename(self.worker_number),
                    POSTINGS_SCHEMA.clone(),
                )
                .await?;

            let left_stream = stream::once(std::future::ready(Ok(spill_state)));
            let right_stream =
                Self::stream_spill(self.spill_store.clone(), self.worker_number).await?;
            Self::merge_spill_streams(left_stream, right_stream, writer.as_mut()).await?;
            drop(writer);
            self.spill_store
                .rename_index_file(
                    &Self::tmp_spill_filename(self.worker_number),
                    &Self::spill_filename(self.worker_number),
                )
                .await?;
        } else {
            // If we haven't flushed before we can just write to the spill file
            info!("Initial flush for worker {}", self.worker_number);
            self.has_flushed = true;
            let writer = self
                .spill_store
                .new_index_file(
                    &Self::spill_filename(self.worker_number),
                    POSTINGS_SCHEMA.clone(),
                )
                .await?;
            self.write(writer, spill_state).await?;
        }
        let flush_time = flush_start.elapsed();
        info!(
            "Flushed worker {} in {}ms",
            self.worker_number,
            flush_time.as_millis()
        );
        Ok(true)
    }

    fn tokenize_and_partition(
        tokenizer: &TextAnalyzer,
        ascii_folding_policy: AsciiFoldingPolicy,
        batch: RecordBatch,
        num_workers: usize,
    ) -> Result<Vec<Vec<(u32, u64)>>> {
        let text_iter = iter_str_array(batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?);
        let row_id_col = batch
            .column_by_name(ROW_ADDR)
            .expect_ok()?
            .as_primitive::<UInt64Type>();
        // Guessing 1000 tokens per row to at least avoid some of the earlier allocations
        let mut partitions = vec![Vec::with_capacity(batch.num_rows() * 1000); num_workers];
        let divisor = (MAX_TOKEN - MIN_TOKEN) / num_workers;
        for (text, row_id) in text_iter.zip(row_id_col.values()) {
            if let Some(text) = text {
                tokenize_visitor(tokenizer, ascii_folding_policy, text, |token| {
                    let token = ngram_to_token(token, NGRAM_N);
                    let partition_id = (token as usize).saturating_sub(MIN_TOKEN) / divisor;
                    partitions[partition_id % num_workers].push((token, *row_id));
                });
            } else {
                partitions[0].push((0, *row_id));
            }
        }
        Ok(partitions)
    }

    pub async fn train(&mut self, data: SendableRecordBatchStream) -> Result<Vec<usize>> {
        let schema = data.schema();
        Self::validate_schema(schema.as_ref())?;

        let num_workers = limit_compute_concurrency(self.options.num_workers);
        let mut senders = Vec::with_capacity(num_workers);
        let mut builders = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let (send, mut recv) = tokio::sync::mpsc::channel(2);
            senders.push(send);

            let mut builder = self.clone_worker(worker_idx + 1);
            let future = lance_core::utils::tokio::spawn(async move {
                while let Some(partition) = recv.recv().await {
                    builder.process_batch(partition).await?;
                }
                Result::Ok(builder)
            });
            builders.push(future);
        }

        let mut partitions_stream = data
            .and_then(|batch| {
                let tokenizer = self.tokenizer.clone();
                let ascii_folding_policy = self.options.ascii_folding_policy;
                std::future::ready(Ok(lance_core::utils::tokio::spawn(async move {
                    Ok(Self::tokenize_and_partition(
                        &tokenizer,
                        ascii_folding_policy,
                        batch,
                        num_workers,
                    )?)
                })
                .map(|res| res.unwrap())))
            })
            .try_buffer_unordered(limit_compute_concurrency(*DEFAULT_TOKENIZE_PARALLELISM));

        while let Some(partitions) = partitions_stream.try_next().await? {
            for (part_idx, partition) in partitions.into_iter().enumerate() {
                senders[part_idx].send(partition).await.unwrap();
            }
        }

        std::mem::drop(senders);
        let builders = futures::future::try_join_all(builders).await?;

        // Final flush is serialized.  If we kick this off in parallel it can
        // use a lot of memory.

        let mut to_spill = Vec::with_capacity(builders.len());

        for builder in builders {
            let mut builder = builder?;
            let state = builder.state.take();
            if builder.flush(state).await? {
                to_spill.push(builder.worker_number);
            }
            self.merging_flushes += builder.merging_flushes;
        }

        Ok(to_spill)
    }

    async fn write(
        &mut self,
        mut writer: Box<dyn IndexWriter>,
        state: NGramIndexSpillState,
    ) -> Result<()> {
        Self::write_state(writer.as_mut(), state).await?;
        writer.finish().await?;

        Ok(())
    }

    async fn write_state(writer: &mut dyn IndexWriter, state: NGramIndexSpillState) -> Result<()> {
        for batch in state.try_into_batches()? {
            writer.write_record_batch(batch).await?;
        }
        Ok(())
    }

    fn stream_spill_reader(
        reader: Arc<dyn IndexReader>,
        max_batch_bytes: usize,
    ) -> Result<impl Stream<Item = Result<NGramIndexSpillState>>> {
        struct State {
            reader: Option<Arc<dyn IndexReader>>,
            batches: Option<Pin<Box<dyn RecordBatchStream>>>,
            pending: VecDeque<(u32, RoaringTreemap)>,
            builder: NGramIndexSpillStateBuilder,
        }

        Ok(stream::try_unfold(
            State {
                reader: Some(reader),
                batches: None,
                pending: VecDeque::new(),
                builder: NGramIndexSpillStateBuilder::new(),
            },
            move |mut state| {
                async move {
                    loop {
                        // Drain rows already decoded before touching storage again,
                        // so a builder that fills mid-batch never drops or re-reads
                        // the rest of the batch.
                        while let Some((token, bitmap)) = state.pending.pop_front() {
                            if let Some(full) =
                                state.builder.push(token, bitmap, max_batch_bytes)?
                            {
                                return Ok(Some((full, state)));
                            }
                            if state.builder.len() >= POSTING_LIST_STREAM_BATCH_ROWS {
                                return Ok(Some((state.builder.finish(), state)));
                            }
                        }

                        // Stream the whole file in one sequential pass, so large
                        // postings are consumed incrementally instead of being
                        // forced into one `BinaryArray` by `read_range`. A
                        // decoder that only splits by row count (V2.1+) can
                        // still overflow its i32 offsets when one batch holds
                        // several huge postings, so those readers get one row
                        // per batch; the pass stays sequential either way.
                        if state.batches.is_none() {
                            let reader = state.reader.take().expect_ok()?;
                            let batch_rows = if reader.guarantees_byte_splitting() {
                                POSTING_LIST_READ_BATCH_ROWS as u64
                            } else {
                                1
                            };
                            state.batches = Some(
                                reader
                                    .read_record_batch_stream(
                                        batch_rows,
                                        POSTING_LIST_READ_BATCH_READAHEAD,
                                    )
                                    .await?,
                            );
                            continue;
                        }

                        match state.batches.as_mut().expect_ok()?.try_next().await? {
                            Some(batch) => {
                                let state_batch = NGramIndexSpillState::try_from_batch(batch)?;
                                state.pending = state_batch
                                    .tokens
                                    .values()
                                    .iter()
                                    .copied()
                                    .zip(state_batch.bitmaps)
                                    .collect();
                            }
                            None => {
                                return if state.builder.is_empty() {
                                    Ok(None)
                                } else {
                                    Ok(Some((state.builder.finish(), state)))
                                };
                            }
                        }
                    }
                }
                .boxed()
            },
        ))
    }

    async fn stream_spill(
        spill_store: Arc<dyn IndexStore>,
        id: usize,
    ) -> Result<impl Stream<Item = Result<NGramIndexSpillState>>> {
        let reader = spill_store
            .open_index_file(&Self::spill_filename(id))
            .await?;
        Self::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)
    }

    fn merge_spill_states(
        left_opt: &mut Option<NGramIndexSpillState>,
        right_opt: &mut Option<NGramIndexSpillState>,
    ) -> NGramIndexSpillState {
        let left = left_opt.take().unwrap();
        let right = right_opt.take().unwrap();

        let item_capacity = left.tokens.len() + right.tokens.len();
        let mut merged_tokens = UInt32Builder::with_capacity(item_capacity);
        let mut merged_bitmaps = Vec::with_capacity(left.bitmaps.len() + right.bitmaps.len());

        let mut left_tokens = left.tokens.values().iter().copied();
        let mut left_bitmaps = left.bitmaps.into_iter();
        let mut right_tokens = right.tokens.values().iter().copied();
        let mut right_bitmaps = right.bitmaps.into_iter();

        let mut left_token = left_tokens.next();
        let mut left_bitmap = left_bitmaps.next();
        let mut right_token = right_tokens.next();
        let mut right_bitmap = right_bitmaps.next();

        while left_token.is_some() && right_token.is_some() {
            let left_token_val = left_token.unwrap();
            let right_token_val = right_token.unwrap();
            match left_token_val.cmp(&right_token_val) {
                std::cmp::Ordering::Less => {
                    merged_tokens.append_value(left_token_val);
                    merged_bitmaps.push(left_bitmap.unwrap());
                    left_token = left_tokens.next();
                    left_bitmap = left_bitmaps.next();
                }
                std::cmp::Ordering::Greater => {
                    merged_tokens.append_value(right_token_val);
                    merged_bitmaps.push(right_bitmap.unwrap());
                    right_token = right_tokens.next();
                    right_bitmap = right_bitmaps.next();
                }
                std::cmp::Ordering::Equal => {
                    merged_tokens.append_value(left_token_val);
                    merged_bitmaps.push(left_bitmap.unwrap() | &right_bitmap.unwrap());
                    left_token = left_tokens.next();
                    left_bitmap = left_bitmaps.next();
                    right_token = right_tokens.next();
                    right_bitmap = right_bitmaps.next();
                }
            }
        }

        let collect_remaining = |cur_token, tokens, cur_bitmap, bitmaps| {
            let tokens = UInt32Array::from_iter_values(once(cur_token).chain(tokens));
            let bitmaps = once(cur_bitmap).chain(bitmaps).collect::<Vec<_>>();
            NGramIndexSpillState { tokens, bitmaps }
        };

        if let Some(left_token) = left_token {
            *left_opt = Some(collect_remaining(
                left_token,
                left_tokens,
                left_bitmap.unwrap(),
                left_bitmaps,
            ));
        } else {
            *left_opt = None;
        }
        if let Some(right_token) = right_token {
            *right_opt = Some(collect_remaining(
                right_token,
                right_tokens,
                right_bitmap.unwrap(),
                right_bitmaps,
            ));
        } else {
            *right_opt = None;
        }

        NGramIndexSpillState {
            tokens: merged_tokens.finish(),
            bitmaps: merged_bitmaps,
        }
    }

    async fn merge_spill_streams(
        mut left_stream: impl Stream<Item = Result<NGramIndexSpillState>> + Unpin,
        mut right_stream: impl Stream<Item = Result<NGramIndexSpillState>> + Unpin,
        writer: &mut dyn IndexWriter,
    ) -> Result<IndexFile> {
        let mut left_state = left_stream.try_next().await?;
        let mut right_state = right_stream.try_next().await?;

        while left_state.is_some() || right_state.is_some() {
            if left_state.is_none() {
                // Left is done, full drain right
                let state = right_state.take().expect_ok()?;
                Self::write_state(writer, state).await?;
                while let Some(state) = right_stream.try_next().await? {
                    Self::write_state(writer, state).await?;
                }
            } else if right_state.is_none() {
                // Right is done, full drain left
                let state = left_state.take().expect_ok()?;
                Self::write_state(writer, state).await?;
                while let Some(state) = left_stream.try_next().await? {
                    Self::write_state(writer, state).await?;
                }
            } else {
                // There is a batch from both left and right.  Need to merge them
                let merged = Self::merge_spill_states(&mut left_state, &mut right_state);
                Self::write_state(writer, merged).await?;
                if left_state.is_none() {
                    left_state = left_stream.try_next().await?;
                }
                if right_state.is_none() {
                    right_state = right_stream.try_next().await?;
                }
            }
        }

        writer.finish().await
    }

    async fn merge_spill_files(
        spill_store: Arc<dyn IndexStore>,
        index_of_left: usize,
        index_of_right: usize,
        output_index: usize,
    ) -> Result<()> {
        // We fully load the small file into memory and then stream the large file
        info!(
            "Merge spill files {} and {} into {}",
            index_of_left, index_of_right, output_index
        );

        let mut writer = spill_store
            .new_index_file(&Self::spill_filename(output_index), POSTINGS_SCHEMA.clone())
            .await?;

        let (left_stream, right_stream) = futures::try_join!(
            Self::stream_spill(spill_store.clone(), index_of_left),
            Self::stream_spill(spill_store.clone(), index_of_right)
        )?;

        Self::merge_spill_streams(left_stream, right_stream, writer.as_mut()).await?;

        spill_store
            .delete_index_file(&Self::spill_filename(index_of_left))
            .await?;
        spill_store
            .delete_index_file(&Self::spill_filename(index_of_right))
            .await?;

        Ok(())
    }

    #[expect(
        clippy::manual_async_fn,
        reason = "the explicit Send return bound is required by downstream async-trait callers"
    )]
    fn run_merge_tasks<F>(
        tasks: impl ExactSizeIterator<Item = F> + Send,
    ) -> impl Future<Output = Result<()>> + Send
    where
        F: Future<Output = Result<()>> + Send + 'static,
    {
        async move {
            let concurrency = limit_compute_concurrency(tasks.len().max(1));
            let results = stream::iter(tasks)
                // Spawn only after admission: buffering already-spawned handles would
                // leave the inline bitmap unions in every task running concurrently.
                .map(|task| async move { lance_core::utils::tokio::spawn(task).await })
                .buffer_unordered(concurrency)
                .try_collect::<Vec<Result<()>>>()
                .await?;
            // Finish every admitted write before surfacing an operational error,
            // otherwise dropping the builder can remove files still being written.
            results.into_iter().collect()
        }
    }

    // Can potentially parallelize in the future if this step becomes a bottleneck
    //
    // We can also merge in a more balanced fashion (e.g. binary tree) to reduce the size of
    // intermediate files
    //
    // Note: worker indices start at 1 and not 0 (hence all the +1's)
    async fn merge_spills(&mut self, mut spill_files: Vec<usize>) -> Result<usize> {
        info!(
            "Merging {} index files into one combined index",
            spill_files.len()
        );

        let mut spill_counter = spill_files.iter().max().expect_ok()? + 1;
        while spill_files.len() > 1 {
            let mut new_spills = Vec::with_capacity(spill_files.len() / 2);
            while spill_files.len() >= 2 {
                let left = spill_files.pop().expect_ok()?;
                let right = spill_files.pop().expect_ok()?;
                new_spills.push(Self::merge_spill_files(
                    self.spill_store.clone(),
                    left,
                    right,
                    spill_counter + new_spills.len(),
                ));
            }
            for i in 0..new_spills.len() {
                spill_files.push(spill_counter + i);
            }
            spill_counter += new_spills.len();
            Self::run_merge_tasks(new_spills.into_iter()).await?;
        }

        spill_files.pop().expect_ok()
    }

    async fn merge_old_index(
        &mut self,
        new_data_num: usize,
        old_index: Arc<dyn IndexStore>,
    ) -> Result<usize> {
        info!("Merging old index into new index");
        let final_num = new_data_num + 1;

        let mut writer = self
            .spill_store
            .new_index_file(&Self::spill_filename(final_num), POSTINGS_SCHEMA.clone())
            .await?;

        let left_stream = Self::stream_spill(self.spill_store.clone(), new_data_num).await?;
        let old_reader = old_index.open_index_file(POSTINGS_FILENAME).await?;
        let right_stream = Self::stream_spill_reader(old_reader, MAX_POSTING_LIST_BATCH_BYTES)?;

        Self::merge_spill_streams(left_stream, right_stream, writer.as_mut()).await?;

        self.spill_store
            .delete_index_file(&Self::spill_filename(new_data_num))
            .await?;

        Ok(final_num)
    }

    pub async fn write_index(
        mut self,
        store: &dyn IndexStore,
        spill_files: Vec<usize>,
        old_index: Option<Arc<dyn IndexStore>>,
    ) -> Result<IndexFile> {
        let mut writer = store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await?;

        if spill_files.is_empty() {
            if let Some(old_index) = old_index {
                // An update with no new data, just copy the old index to the new store
                return old_index.copy_index_file(POSTINGS_FILENAME, store).await;
            } else {
                // Training an index with no data, make an empty index
                let mut writer = store
                    .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
                    .await?;
                return writer.finish().await;
            }
        }

        let mut index_to_copy = self.merge_spills(spill_files).await?;

        if let Some(old_index) = old_index {
            index_to_copy = self.merge_old_index(index_to_copy, old_index).await?;
        }

        let reader = self
            .spill_store
            .open_index_file(&Self::spill_filename(index_to_copy))
            .await?;

        let mut spill_stream = Self::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)?;
        while let Some(state) = spill_stream.try_next().await? {
            Self::write_state(writer.as_mut(), state).await?;
        }

        writer.finish().await
    }

    async fn open_segment_stream(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        filter: Option<super::OldIndexDataFilter>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<NGramIndexSpillState>> + Send>>> {
        let reader = store.open_index_file(POSTINGS_FILENAME).await?;
        let stream =
            Self::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)?.map(move |res| {
                res.map(|state| {
                    state.remap_and_filter_rows(frag_reuse_index.as_deref(), filter.as_ref())
                })
            });
        Ok(Box::pin(stream))
    }

    async fn merge_new_data_with_postings(
        &mut self,
        new_data_spills: Vec<usize>,
        old_postings: impl Stream<Item = Result<NGramIndexSpillState>> + Unpin,
        writer: &mut dyn IndexWriter,
    ) -> Result<IndexFile> {
        let new_postings: Pin<Box<dyn Stream<Item = Result<NGramIndexSpillState>> + Send>> =
            if new_data_spills.is_empty() {
                Box::pin(stream::empty())
            } else {
                let new_data = self.merge_spills(new_data_spills).await?;
                Box::pin(Self::stream_spill(self.spill_store.clone(), new_data).await?)
            };
        Self::merge_spill_streams(old_postings, new_postings, writer).await
    }

    /// Merge the source segments' posting files with any new-data spills into a
    /// single canonical posting file in `dest_store`.
    async fn merge_indices(
        mut self,
        new_data_spills: Vec<usize>,
        segment_stores: &[Arc<dyn IndexStore>],
        old_data_filters: &[Option<super::OldIndexDataFilter>],
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        if old_data_filters.len() != segment_stores.len() {
            return Err(Error::invalid_input(format!(
                "NGram merge: expected one old-data filter per source segment \
                 ({} segments) but got {}",
                segment_stores.len(),
                old_data_filters.len()
            )));
        }

        let mut writer = dest_store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await?;

        // No segments and no new data: write an empty index.
        if segment_stores.is_empty() && new_data_spills.is_empty() {
            return writer.finish().await;
        }

        // Fast path
        if segment_stores.len() == 1 {
            let seg_stream = Self::open_segment_stream(
                segment_stores[0].clone(),
                frag_reuse_index,
                old_data_filters[0].clone(),
            )
            .await?;
            return self
                .merge_new_data_with_postings(new_data_spills, seg_stream, writer.as_mut())
                .await;
        }

        let mut spills = new_data_spills;
        let next_spill = spills.iter().copied().max().map_or(0, |id| id + 1);
        let mut tasks = Vec::new();
        for (offset, (stores, filters)) in segment_stores
            .chunks(2)
            .zip(old_data_filters.chunks(2))
            .enumerate()
        {
            let out = next_spill + offset;
            spills.push(out);
            let spill_store = self.spill_store.clone();
            let fri = frag_reuse_index.clone();
            let s0 = stores[0].clone();
            let f0 = filters[0].clone();
            let second = (stores.len() == 2).then(|| (stores[1].clone(), filters[1].clone()));
            tasks.push(async move {
                let mut writer = spill_store
                    .new_index_file(&Self::spill_filename(out), POSTINGS_SCHEMA.clone())
                    .await?;
                let mut left = Self::open_segment_stream(s0, fri.clone(), f0).await?;
                match second {
                    Some((s1, f1)) => {
                        let right = Self::open_segment_stream(s1, fri, f1).await?;
                        // `merge_spill_streams` finishes the writer itself.
                        Self::merge_spill_streams(left, right, writer.as_mut()).await?;
                    }
                    None => {
                        // Odd segment out: materialize it alone (cost of one segment).
                        while let Some(state) = left.try_next().await? {
                            Self::write_state(writer.as_mut(), state).await?;
                        }
                        writer.finish().await?;
                    }
                }
                Result::Ok(())
            });
        }
        Self::run_merge_tasks(tasks.into_iter()).await?;

        // Balanced parallel union of every spill (new data + paired segments).
        let final_spill = self.merge_spills(spills).await?;
        let reader = self
            .spill_store
            .open_index_file(&Self::spill_filename(final_spill))
            .await?;
        let mut spill_stream = Self::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)?;
        while let Some(state) = spill_stream.try_next().await? {
            Self::write_state(writer.as_mut(), state).await?;
        }
        writer.finish().await
    }
}

/// Token positions are immutable; readers and remappers belong to a request.
#[derive(Debug, DeepSizeOf)]
struct NGramIndexState {
    tokens: Arc<HashMap<u32, u32>>,
    results_are_row_addresses: bool,
    preserve_non_ascii: bool,
}

impl NGramIndexState {
    fn from_index(index: &dyn ScalarIndex) -> Result<Self> {
        let index = index
            .as_any()
            .downcast_ref::<NGramIndex>()
            .ok_or_else(|| Error::internal("NGram cache received a non-NGram index"))?;
        Ok(Self {
            tokens: index.tokens.clone(),
            results_are_row_addresses: index.results_are_row_addresses,
            preserve_non_ascii: index.ascii_folding_policy == AsciiFoldingPolicy::PreserveNonAscii,
        })
    }

    async fn reconstruct(
        &self,
        store: Arc<dyn IndexStore>,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let reader = store.open_index_file(POSTINGS_FILENAME).await?;
        Ok(Arc::new(NGramIndex {
            tokens: self.tokens.clone(),
            list_reader: Arc::new(NGramPostingListReader {
                reader,
                frag_reuse_index: remapper,
                batch_remapper: None,
                index_cache: WeakLanceCache::from(cache),
            }),
            tokenizer: NGRAM_TOKENIZER.clone(),
            io_parallelism: store.io_parallelism(),
            store,
            results_are_row_addresses: self.results_are_row_addresses,
            ascii_folding_policy: if self.preserve_non_ascii {
                AsciiFoldingPolicy::PreserveNonAscii
            } else {
                AsciiFoldingPolicy::Historical
            },
        }))
    }
}

struct NGramIndexStateKey;

impl CacheKey for NGramIndexStateKey {
    type ValueType = NGramIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }
    fn type_name() -> &'static str {
        "NGramIndexState"
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.ngram-index-state-key", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }
}

#[derive(Debug, Default)]
pub struct NGramIndexPlugin;

impl NGramIndexPlugin {
    /// Train a segment with the historical folding policy, as every older
    /// writer did. Plugin training picks the policy from the parameters.
    pub async fn train_ngram_index(
        batches_source: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        Self::train_ngram_index_with_progress(
            batches_source,
            index_store,
            AsciiFoldingPolicy::Historical,
            &crate::progress::NoopIndexBuildProgress,
        )
        .await
    }

    async fn train_ngram_index_with_progress(
        batches_source: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        ascii_folding_policy: AsciiFoldingPolicy,
        progress: &dyn crate::progress::IndexBuildProgress,
    ) -> Result<IndexFile> {
        let mut builder = NGramIndexBuilder::try_new(
            NGramIndexBuilderOptions::default().with_ascii_folding_policy(ascii_folding_policy),
        )?;

        progress.stage_start("tokenize_docs", None, "rows").await?;
        let spill_files = builder.train(batches_source).await?;
        progress.stage_complete("tokenize_docs").await?;

        progress
            .stage_start("write_ngram_index", None, "files")
            .await?;
        let file = builder.write_index(index_store, spill_files, None).await?;
        progress.stage_complete("write_ngram_index").await?;
        Ok(file)
    }
}

#[async_trait]
impl BasicTrainer for NGramIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        if !matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
            return Err(Error::invalid_input_source(format!(
                "A ngram index can only be created on a Utf8 or LargeUtf8 field.  Column has type {:?}",
                field.data_type()
            )
            .into()));
        }
        let params = NGramIndexParams::from_json(params)?;
        // NGram indexes store physical row addresses rather than row ids, so
        // an FRI can repair them after a rewrite.
        Ok(Box::new(NGramTrainingRequest {
            criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
            ascii_folding_policy: params.effective_ascii_folding_policy(),
        }))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let ascii_folding_policy = request
            .as_any()
            .downcast_ref::<NGramTrainingRequest>()
            .map(|request| request.ascii_folding_policy)
            .ok_or_else(|| Error::internal("NGram training received a foreign request"))?;
        // `fragment_ids` only scopes the rows scanned into `data`; the builder
        // always writes one canonical file, so a per-fragment build is a segment.
        let file = Self::train_ngram_index_with_progress(
            data,
            index_store,
            ascii_folding_policy,
            progress.as_ref(),
        )
        .await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&ngram_index_details(ascii_folding_policy))?,
            index_version: ngram_index_version(true, ascii_folding_policy),
            files: vec![file],
        })
    }
}

/// The training request of an NGram index: the scan criteria and the policy
/// to tokenize with.
struct NGramTrainingRequest {
    criteria: TrainingCriteria,
    ascii_folding_policy: AsciiFoldingPolicy,
}

impl TrainingRequest for NGramTrainingRequest {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

#[async_trait]
impl ScalarIndexPlugin for NGramIndexPlugin {
    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&NGramIndexStateKey).await else {
            return Ok(None);
        };
        Ok(Some(
            state
                .reconstruct(index_store, frag_reuse_index, cache)
                .await?,
        ))
    }

    async fn put_in_cache(
        &self,
        _index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        cache
            .insert_with_key(
                &NGramIndexStateKey,
                Arc::new(NGramIndexState::from_index(index.as_ref())?),
            )
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let state = cache
            .get_or_insert_with_key(NGramIndexStateKey, || async {
                NGramIndexState::from_index(load.await?.as_ref())
            })
            .await?;
        state
            .reconstruct(index_store, frag_reuse_index, cache)
            .await
    }

    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "NGram"
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    fn version(&self) -> u32 {
        NGRAM_INDEX_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(TextQueryParser::new(
            index_name,
            self.name().to_string(),
            // needs_recheck: ngram results are an inexact candidate superset.
            true,
            // supports_regex: the ngram index can answer regex queries.
            true,
            // min_contains_chars: a needle shorter than one trigram yields no
            // tokens, so the index cannot narrow the search at all.
            NGRAM_N,
        )))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= NGRAM_ROW_ADDR_DOMAIN_VERSION;
        let ascii_folding_policy = ngram_ascii_folding_policy(index_details, index_version)?;
        Ok(NGramIndex::load(
            index_store,
            frag_reuse_index,
            cache,
            results_are_row_addresses,
            ascii_folding_policy,
        )
        .await? as Arc<dyn ScalarIndex>)
    }
    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= NGRAM_ROW_ADDR_DOMAIN_VERSION;
        let ascii_folding_policy = ngram_ascii_folding_policy(index_details, index_version)?;
        Ok(NGramIndex::load_with_remapping(
            index_store,
            remapping,
            cache,
            results_are_row_addresses,
            ascii_folding_policy,
        )
        .await?)
    }
}

#[cfg(test)]
mod tests {
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_core::utils::tokio::{limit_compute_concurrency, with_compute_concurrency};
    use lance_index_core::remapping::RowAddrTranslator;
    use lance_tokenizer::AsciiFoldingPolicy;
    use rstest::rstest;
    use std::{
        collections::{HashMap, HashSet},
        num::NonZeroUsize,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use arrow::array::AsArray;
    use arrow::datatypes::{UInt32Type, UInt64Type};
    use arrow_array::{Array, RecordBatch, StringArray, UInt32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::DataFusionError;
    use datafusion_execution::SendableRecordBatchStream;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::{StreamExt, TryStreamExt, stream};
    use itertools::Itertools;
    use lance_core::cache::{CacheDecode, CacheEntry, CacheKey};
    use lance_core::{Error, ROW_ADDR, Result, cache::LanceCache, utils::tempfile::TempDir};
    use lance_datagen::{BatchCount, ByteCount, RowCount};
    use lance_derive::async_trait;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::object_store::ObjectStore;
    use lance_io::stream::{
        RecordBatchStream, RecordBatchStreamAdapter as LanceRecordBatchStreamAdapter,
    };
    use lance_select::RowAddrTreeMap;
    use lance_tokenizer::TextAnalyzer;
    use roaring::RoaringTreemap;
    use std::pin::Pin;
    use tokio::sync::{Notify, Semaphore};

    use crate::scalar::{
        IndexReader, IndexStore, ScalarIndex, SearchResult, TextQuery,
        lance_format::LanceIndexStore,
        ngram::{NGramIndex, NGramIndexBuilder, NGramIndexBuilderOptions},
    };
    use crate::{
        Index,
        metrics::{MetricsCollector, NoOpMetricsCollector},
        scalar::registry::VALUE_COLUMN_NAME,
    };

    use super::{
        MAX_POSTING_LIST_BATCH_BYTES, NGRAM_TOKENIZER, NGramIndexSpillState, NGramPostingList,
        NGramPostingListKey, POSTING_LIST_READ_BATCH_ROWS, POSTINGS_FILENAME, POSTINGS_SCHEMA,
        ngram_to_token, tokenize_visitor,
    };

    #[rstest]
    #[case::empty(vec![])]
    #[case::sparse(vec![0, 7, u32::MAX as u64, 1_u64 << 32, u64::MAX])]
    #[case::dense((0..8192).collect())]
    fn test_posting_list_cache_codec(#[case] row_ids: Vec<u64>) {
        let codec = NGramPostingListKey::codec().expect("posting lists must support disk caching");
        let expected = RoaringTreemap::from_iter(row_ids);
        let entry: CacheEntry = Arc::new(NGramPostingList {
            bitmap: expected.clone(),
        });
        let dir = TempDir::default();
        let path = dir.std_path().join("posting.cache");
        let mut file = std::fs::File::create(&path).unwrap();
        codec.serialize(&entry, &mut file).unwrap();
        drop(file);
        drop(entry);

        let bytes = bytes::Bytes::from(std::fs::read(path).unwrap());
        let restored = codec.deserialize(&bytes).hit().unwrap();
        let restored = restored.downcast_ref::<NGramPostingList>().unwrap();
        assert_eq!(restored.bitmap, expected);
        assert_eq!(
            NGramPostingList::intersect([
                restored,
                &NGramPostingList {
                    bitmap: RoaringTreemap::from_iter([7, u64::MAX]),
                }
            ]),
            &expected & RoaringTreemap::from_iter([7, u64::MAX])
        );
        for len in 0..bytes.len() {
            assert!(matches!(
                codec.deserialize(&bytes.slice(..len)),
                CacheDecode::Miss(_)
            ));
        }
    }

    struct StreamCountingReader {
        inner: Arc<dyn IndexReader>,
        stream_calls: Arc<AtomicUsize>,
        max_rows_seen: Arc<AtomicUsize>,
    }

    impl StreamCountingReader {
        fn new(inner: Arc<dyn IndexReader>) -> Self {
            Self {
                inner,
                stream_calls: Arc::new(AtomicUsize::new(0)),
                max_rows_seen: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    #[async_trait]
    impl IndexReader for StreamCountingReader {
        fn guarantees_byte_splitting(&self) -> bool {
            self.inner.guarantees_byte_splitting()
        }

        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_record_batch_stream(
            self: Arc<Self>,
            batch_size: u64,
            batch_readahead: u32,
        ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
            self.stream_calls.fetch_add(1, Ordering::Relaxed);
            let max_rows_seen = self.max_rows_seen.clone();
            let schema: arrow_schema::SchemaRef = Arc::new(self.inner.schema().into());
            let batches = self
                .inner
                .clone()
                .read_record_batch_stream(batch_size, batch_readahead)
                .await?;
            let batches = batches.inspect(move |batch| {
                if let Ok(batch) = batch {
                    max_rows_seen.fetch_max(batch.num_rows(), Ordering::Relaxed);
                }
            });
            Ok(Box::pin(LanceRecordBatchStreamAdapter::new(
                schema, batches,
            )))
        }

        async fn read_range(
            &self,
            _range: std::ops::Range<usize>,
            _projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            // `read_range` forces a range into one `BinaryArray`; the spill
            // reader must consume the byte-safe stream instead.
            Err(Error::internal(
                "stream_spill_reader must not use read_range",
            ))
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

    fn collect_tokens(analyzer: &TextAnalyzer, text: &str) -> Vec<String> {
        let mut tokens = Vec::with_capacity(text.len() * 3);
        tokenize_visitor(analyzer, AsciiFoldingPolicy::Historical, text, |token| {
            tokens.push(token.to_owned())
        });
        tokens
    }

    #[test]
    fn test_tokenizer() {
        let tokenizer = NGRAM_TOKENIZER.clone();

        // ASCII folding
        let tokens = collect_tokens(&tokenizer, "café");
        assert_eq!(
            tokens,
            vec!["caf", "afe"] // spellchecker:disable-line
        );

        // Allow numbers
        let tokens = collect_tokens(&tokenizer, "a1b2");
        assert_eq!(tokens, vec!["a1b", "1b2"]);

        // Remove symbols and UTF-8 that doesn't map to characters
        let tokens = collect_tokens(&tokenizer, "abc👍b!c24");

        assert_eq!(tokens, vec!["abc", "c24"]);

        let tokens = collect_tokens(&tokenizer, "anstoß");

        assert_eq!(tokens, vec!["ans", "nst", "sto", "tos", "oss"]);

        // Lower casing
        let tokens = collect_tokens(&tokenizer, "ABC");
        assert_eq!(tokens, vec!["abc"]);

        // Duplicate tokens
        let tokens = collect_tokens(&tokenizer, "ababab");
        // Confirming that the tokenizer doesn't deduplicate tokens (this can be taken into consideration
        // when training the index)
        assert_eq!(
            tokens,
            vec!["aba", "bab", "aba", "bab"] // spellchecker:disable-line
        );
    }

    async fn do_train(
        mut builder: NGramIndexBuilder,
        data: SendableRecordBatchStream,
    ) -> (NGramIndex, usize, Arc<TempDir>) {
        let spill_files = builder.train(data).await.unwrap();
        let merging_flushes = builder.merging_flushes;

        let tmpdir = Arc::new(TempDir::default());
        let test_store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        );

        builder
            .write_index(&test_store, spill_files, None)
            .await
            .unwrap();

        (
            NGramIndex::from_store(
                Arc::new(test_store),
                None,
                &LanceCache::no_cache(),
                true,
                AsciiFoldingPolicy::Historical,
            )
            .await
            .unwrap(),
            merging_flushes,
            tmpdir,
        )
    }

    async fn get_posting_list_for_trigram(index: &NGramIndex, trigram: &str) -> Vec<u64> {
        let token = ngram_to_token(trigram, 3);
        let row_offset = index.tokens[&token];
        let list = index
            .list_reader
            .ngram_list(row_offset, &NoOpMetricsCollector)
            .await
            .unwrap();
        list.bitmap.iter().sorted().collect()
    }

    async fn get_null_posting_list(index: &NGramIndex) -> Vec<u64> {
        let row_offset = index.tokens[&0];
        let list = index
            .list_reader
            .ngram_list(row_offset, &NoOpMetricsCollector)
            .await
            .unwrap();
        list.bitmap.iter().sorted().collect()
    }

    #[test_log::test(tokio::test)]
    async fn test_basic_ngram_index() {
        let data = StringArray::from_iter_values([
            "cat",
            "dog",
            "cat dog",
            "dog cat",
            "elephant",
            "mouse",
            "rhino",
            "giraffe",
            "rhinos nose",
        ]);
        let row_ids = UInt64Array::from_iter_values((0..data.len()).map(|i| i as u64));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(data), Arc::new(row_ids)]).unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));

        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();

        let (index, _merges, _tmpdir) = do_train(builder, data).await;
        assert_eq!(index.tokens.len(), 21);

        // Basic search
        let res = index
            .search(
                &TextQuery::StringContains("cat".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        let expected = SearchResult::at_most(RowAddrTreeMap::from_iter([0, 2, 3]));

        assert_eq!(expected, res);

        // Whitespace in query
        let res = index
            .search(
                &TextQuery::StringContains("nos nos".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_most(RowAddrTreeMap::from_iter([8]));
        assert_eq!(expected, res);

        // No matches
        let res = index
            .search(
                &TextQuery::StringContains("tdo".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::exact(RowAddrTreeMap::new());
        assert_eq!(expected, res);

        // False positive
        let res = index
            .search(
                &TextQuery::StringContains("inose".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_most(RowAddrTreeMap::from_iter([8]));
        assert_eq!(expected, res);

        // Too short, don't know anything
        let res = index
            .search(
                &TextQuery::StringContains("ab".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_least(RowAddrTreeMap::new());
        assert_eq!(expected, res);

        // Two characters but four bytes: still too short to tokenize, so the
        // length check must count characters and not bytes.
        let res = index
            .search(
                &TextQuery::StringContains("éé".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_least(RowAddrTreeMap::new());
        assert_eq!(expected, res);

        // Long enough to tokenize, but the tokenizer's alphanumeric filter drops
        // every trigram, so again we know nothing.
        let res = index
            .search(
                &TextQuery::StringContains("---".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_least(RowAddrTreeMap::new());
        assert_eq!(expected, res);

        // One short string but we still get at least one trigram, this is ok
        let res = index
            .search(
                &TextQuery::StringContains("no nos".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_most(RowAddrTreeMap::from_iter([8]));
        assert_eq!(expected, res);
    }

    /// The plugin derives a segment's result domain from the manifest's
    /// `index_version`; pin that mapping for both versions so a query never
    /// misreads a row-id-domain segment as row addresses (or vice versa).
    #[rstest]
    #[case::row_id_domain(crate::scalar::ngram::NGRAM_ROW_ID_DOMAIN_VERSION, false)]
    #[case::row_addr_domain(crate::scalar::ngram::NGRAM_ROW_ADDR_DOMAIN_VERSION, true)]
    #[tokio::test]
    async fn test_plugin_load_index_domain(
        #[case] index_version: u32,
        #[case] expect_row_addresses: bool,
    ) {
        use crate::scalar::registry::ScalarIndexPlugin;

        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(["cat", "dog"])),
                Arc::new(UInt64Array::from_iter_values([0, 1])),
            ],
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (_index, _merges, tmpdir) = do_train(builder, data).await;
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let details =
            prost_types::Any::from_msg(&crate::pbold::NGramIndexDetails::default()).unwrap();
        let index = crate::scalar::ngram::NGramIndexPlugin
            .load_index(
                store,
                &details,
                index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        assert_eq!(index.results_are_row_addresses(), expect_row_addresses);
    }

    fn text_stream(values: &[&str]) -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(values.iter().copied())),
                Arc::new(UInt64Array::from_iter_values(0..values.len() as u64)),
            ],
        )
        .unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ))
    }

    /// Train through the plugin, as `create_index` does, with `params`.
    async fn plugin_train(
        params: &str,
        values: &[&str],
    ) -> (crate::scalar::CreatedIndex, Arc<LanceIndexStore>, TempDir) {
        use crate::scalar::registry::BasicTrainer;
        let tmpdir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let plugin = crate::scalar::ngram::NGramIndexPlugin;
        let request = plugin
            .new_training_request(params, &Field::new("text", DataType::Utf8, true))
            .unwrap();
        let created = plugin
            .train_index(
                text_stream(values),
                store.as_ref(),
                request,
                None,
                Arc::new(crate::progress::NoopIndexBuildProgress),
            )
            .await
            .unwrap();
        (created, store, tmpdir)
    }

    async fn plugin_load(
        store: Arc<LanceIndexStore>,
        created: &crate::scalar::CreatedIndex,
    ) -> Result<Arc<dyn ScalarIndex>> {
        use crate::scalar::registry::ScalarIndexPlugin;
        crate::scalar::ngram::NGramIndexPlugin
            .load_index(
                store,
                &created.index_details,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
    }

    fn recorded_policy(created: &crate::scalar::CreatedIndex) -> Option<i32> {
        created
            .index_details
            .to_msg::<crate::pbold::NGramIndexDetails>()
            .unwrap()
            .ascii_folding_policy
    }

    async fn contains(index: &dyn ScalarIndex, needle: &str) -> SearchResult {
        index
            .search(
                &TextQuery::StringContains(needle.to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
    }

    async fn regex(index: &dyn ScalarIndex, pattern: &str) -> SearchResult {
        index
            .search(
                &TextQuery::Regex(pattern.to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
    }

    #[test]
    fn test_tokenizer_folding_policies() {
        let tokenize = |policy| {
            let mut tokens = Vec::new();
            tokenize_visitor(&NGRAM_TOKENIZER, policy, "xa\u{bd}by", |token| {
                tokens.push(token.clone())
            });
            tokens
        };
        // The historical folding drops the fraction slash of U+00BD.
        assert_eq!(
            tokenize(AsciiFoldingPolicy::Historical),
            ["xa1", "a12", "12b", "2by"]
        );
        // The preserving folding keeps it as "/", which splits the runs.
        assert_eq!(
            tokenize(AsciiFoldingPolicy::PreserveNonAscii),
            ["xa1", "2by"]
        );
    }

    /// A new index records the preserving policy at the version that gates it,
    /// and folds query text the way it folded the indexed text.
    #[tokio::test]
    async fn test_new_index_preserves_non_ascii() {
        let (created, store, _tmpdir) =
            plugin_train("{}", &["xa\u{bd}by", "xa1/2by", "xa12by"]).await;
        assert_eq!(
            created.index_version,
            crate::scalar::ngram::NGRAM_ASCII_FOLDING_POLICY_VERSION
        );
        assert_eq!(
            recorded_policy(&created),
            Some(crate::pbold::AsciiFoldingPolicy::PreserveNonAscii as i32)
        );
        let index = plugin_load(store, &created).await.unwrap();
        assert_eq!(
            index.derive_index_params().unwrap().params.as_deref(),
            Some(r#"{"ascii_folding_policy":"preserve_non_ascii"}"#)
        );
        // "½" folds to "1/2", so a row with "½" no longer holds the trigrams
        // of "12": only the row that spells "12" is a candidate for it.
        assert_eq!(
            contains(index.as_ref(), "xa12by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([2]))
        );
        assert_eq!(
            regex(index.as_ref(), "xa12by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([2]))
        );
        // "½" and "1/2" hold the same trigrams; the recheck tells them apart
        // from "12", whose trigrams include those two.
        assert_eq!(
            contains(index.as_ref(), "xa\u{bd}by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 1, 2]))
        );
    }

    /// Parameters naming the historical policy (what an existing segment
    /// derives) build what every older writer built: no recorded policy, at a
    /// version an older reader understands.
    #[tokio::test]
    async fn test_historical_params_build_old_format() {
        let (created, store, _tmpdir) = plugin_train(
            r#"{"ascii_folding_policy":"historical"}"#,
            &["xa\u{bd}by", "xa1/2by", "xa12by"],
        )
        .await;
        assert_eq!(
            created.index_version,
            crate::scalar::ngram::NGRAM_ROW_ADDR_DOMAIN_VERSION
        );
        assert_eq!(recorded_policy(&created), None);
        let index = plugin_load(store, &created).await.unwrap();
        // The historical folding: "½" reads as "12".
        assert_eq!(
            contains(index.as_ref(), "xa\u{bd}by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 2]))
        );
        assert_eq!(
            regex(index.as_ref(), "xa\u{bd}by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 2]))
        );
    }

    /// Updating and remapping a segment keep its policy and version, whichever
    /// policy it has.
    #[rstest]
    #[case::historical("{\"ascii_folding_policy\":\"historical\"}")]
    #[case::preserve_non_ascii("{}")]
    #[tokio::test]
    async fn test_update_and_remap_keep_policy(#[case] params: &str) {
        let (created, store, _tmpdir) = plugin_train(params, &["xa\u{bd}by", "other"]).await;
        let index = plugin_load(store, &created).await.unwrap();

        let update_dir = TempDir::default();
        let update_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            update_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let new_rows = text_stream(&["", "", "xa1/2by"]);
        let updated = index
            .update(new_rows, update_store.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(updated.index_version, created.index_version);
        assert_eq!(recorded_policy(&updated), recorded_policy(&created));
        let updated_index = plugin_load(update_store, &updated).await.unwrap();
        // New rows were tokenized with the segment's own policy.
        let expected = if recorded_policy(&created).is_some() {
            [0, 2].as_slice()
        } else {
            [0].as_slice()
        };
        assert_eq!(
            contains(updated_index.as_ref(), "xa\u{bd}by").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter(expected.iter().copied()))
        );

        let remap_dir = TempDir::default();
        let remap_store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            remap_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        );
        let remapped = index
            .remap(
                &RowAddrRemap::direct(HashMap::from([(1, Some(5))])),
                &remap_store,
            )
            .await
            .unwrap();
        assert_eq!(remapped.index_version, created.index_version);
        assert_eq!(recorded_policy(&remapped), recorded_policy(&created));
    }

    /// A reader refuses a policy it does not know, and a non-historical policy
    /// below the version that gates it.
    #[rstest]
    #[case::ungated_policy(Some(1), crate::scalar::ngram::NGRAM_ROW_ADDR_DOMAIN_VERSION)]
    #[case::unknown_policy(Some(7), crate::scalar::ngram::NGRAM_ASCII_FOLDING_POLICY_VERSION)]
    #[tokio::test]
    async fn test_load_refuses_bad_policy(#[case] policy: Option<i32>, #[case] version: u32) {
        let (mut created, store, _tmpdir) =
            plugin_train(r#"{"ascii_folding_policy":"historical"}"#, &["cat"]).await;
        created.index_details = prost_types::Any::from_msg(&crate::pbold::NGramIndexDetails {
            ascii_folding_policy: policy,
        })
        .unwrap();
        created.index_version = version;
        assert!(plugin_load(store, &created).await.is_err());
    }

    /// Counts the posting lists a search loads from storage.
    #[derive(Default)]
    struct PartLoads(AtomicUsize);

    impl MetricsCollector for PartLoads {
        fn record_parts_loaded(&self, num_parts: usize) {
            self.0.fetch_add(num_parts, Ordering::Relaxed);
        }
        fn record_index_loads(&self, _num_indexes: usize) {}
        fn record_comparisons(&self, _num_comparisons: usize) {}
    }

    /// Prewarm caches every posting list in one sequential pass over the
    /// posting file, so a search afterwards reads none from storage.
    #[tokio::test]
    async fn test_prewarm_caches_every_posting_list() {
        // Three hex digits each: one trigram, and so one posting list, per row
        let values = (0..4096).map(|i| format!("{i:03x}")).collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(&values)),
                Arc::new(UInt64Array::from_iter_values(0..values.len() as u64)),
            ],
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let mut builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let spill_files = builder.train(data).await.unwrap();
        let tmpdir = TempDir::default();
        let object_store = Arc::new(ObjectStore::local());
        let store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        builder
            .write_index(store.as_ref(), spill_files, None)
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = NGramIndex::load(store, None, &cache, true, AsciiFoldingPolicy::Historical)
            .await
            .unwrap();
        let num_lists = index.tokens.len();
        assert_eq!(num_lists, values.len());

        object_store.io_stats_incremental();
        index.prewarm().await.unwrap();
        let prewarm_iops = object_store.io_stats_incremental().read_iops;
        assert!(
            prewarm_iops < num_lists as u64 / 4,
            "prewarm issued {prewarm_iops} requests for {num_lists} posting lists"
        );
        for row_offset in index.tokens.values() {
            let key = NGramPostingListKey {
                row_offset: *row_offset,
            };
            assert!(
                cache.get_with_key(&key).await.is_some(),
                "posting list {row_offset} was not prewarmed"
            );
        }

        let loads = PartLoads::default();
        let result = index
            .search(&TextQuery::StringContains("0ab".to_string()), &loads)
            .await
            .unwrap();
        assert_eq!(
            result,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0xab]))
        );
        assert_eq!(loads.0.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_prewarm_applies_runtime_remapping() {
        use crate::scalar::lookup_test_util::CompactedToFragmentOne;

        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (stored_index, _merges, _tmpdir) = do_train(builder, simple_data_with_nulls()).await;
        let remapper = CompactedToFragmentOne {
            deleted: HashSet::from([4]),
        };
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = NGramIndex::load(
            stored_index.store.clone(),
            Some(Arc::new(remapper)),
            &cache,
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();

        index.prewarm().await.unwrap();

        let loads = PartLoads::default();
        let result = index
            .search(&TextQuery::StringContains("cat".to_string()), &loads)
            .await
            .unwrap();
        let moved = CompactedToFragmentOne::moved;
        assert_eq!(
            result,
            SearchResult::at_most(RowAddrTreeMap::from_iter([moved(0)]))
        );
        assert_eq!(loads.0.load(Ordering::Relaxed), 0);
    }

    #[test_log::test(tokio::test)]
    async fn test_ngram_regex_search() {
        // Same corpus as test_basic_ngram_index.
        let data = StringArray::from_iter_values([
            "cat",         // 0
            "dog",         // 1
            "cat dog",     // 2
            "dog cat",     // 3
            "elephant",    // 4
            "mouse",       // 5
            "rhino",       // 6
            "giraffe",     // 7
            "rhinos nose", // 8
        ]);
        let row_ids = UInt64Array::from_iter_values((0..data.len()).map(|i| i as u64));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(data), Arc::new(row_ids)]).unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));

        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;

        async fn search(index: &NGramIndex, pattern: &str) -> SearchResult {
            index
                .search(
                    &TextQuery::Regex(pattern.to_string()),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
        }

        // A plain literal yields the same candidates as contains("cat").
        assert_eq!(
            search(&index, "cat").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 2, 3]))
        );

        // Alternation -> union of each branch's rows.
        assert_eq!(
            search(&index, "(cat|dog)").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 1, 2, 3]))
        );

        // AND across `.*`: must contain both the `rhino` and `nose` trigrams, so
        // row 6 ("rhino") is correctly excluded and only row 8 survives.
        assert_eq!(
            search(&index, "rhino.*nose").await,
            SearchResult::at_most(RowAddrTreeMap::from_iter([8]))
        );

        // No derivable trigram -> recheck everything.
        assert_eq!(
            search(&index, "a.b").await,
            SearchResult::at_least(RowAddrTreeMap::new())
        );

        // A trigram that is absent from the index -> empty candidate set.
        assert_eq!(
            search(&index, "zzz").await,
            SearchResult::at_most(RowAddrTreeMap::new())
        );
    }

    #[test_log::test(tokio::test)]
    async fn test_ngram_regex_search_nulls() {
        // Rows: cat(0), dog(1), NULL(2), NULL(3), cat dog(4).
        let data = simple_data_with_nulls();
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;

        // The NULL rows (2, 3) must never appear in the candidate set.
        let res = index
            .search(&TextQuery::Regex("cat".to_string()), &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            res,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 4]))
        );

        let res = index
            .search(
                &TextQuery::Regex("(cat|dog)".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(
            res,
            SearchResult::at_most(RowAddrTreeMap::from_iter([0, 1, 4]))
        );
    }

    fn test_data_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]))
    }

    fn simple_data_with_nulls() -> SendableRecordBatchStream {
        let data = StringArray::from_iter(&[Some("cat"), Some("dog"), None, None, Some("cat dog")]);
        let row_ids = UInt64Array::from_iter_values((0..data.len()).map(|i| i as u64));
        let schema = test_data_schema();
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(data), Arc::new(row_ids)]).unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ))
    }

    #[tokio::test]
    async fn test_ngram_compute_concurrency_limits_workers() {
        let mut builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions {
            num_workers: 8,
            ..Default::default()
        })
        .unwrap();
        let spill_files = with_compute_concurrency(
            NonZeroUsize::new(1).unwrap(),
            builder.train(simple_data_with_nulls()),
        )
        .await
        .unwrap();
        assert_eq!(spill_files, vec![1]);

        let tmpdir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        builder
            .write_index(store.as_ref(), spill_files, None)
            .await
            .unwrap();
        let index = NGramIndex::from_store(
            store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        assert_eq!(
            get_posting_list_for_trigram(&index, "cat").await,
            vec![0, 4]
        );
        assert_eq!(get_null_posting_list(&index).await, vec![2, 3]);
    }

    #[test_log::test(tokio::test)]
    async fn test_ngram_nulls() {
        let data = simple_data_with_nulls();

        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();

        let (index, _merges, _tmpdir) = do_train(builder, data).await;
        assert_eq!(index.tokens.len(), 3);

        let res = index
            .search(
                &TextQuery::StringContains("cat".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let expected = SearchResult::at_most(RowAddrTreeMap::from_iter([0, 4]));
        assert_eq!(expected, res);

        let null_posting_list = get_null_posting_list(&index).await;
        assert_eq!(null_posting_list, vec![2, 3]);

        // TODO: Support IS NULL queries
    }

    fn empty_data() -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            test_data_schema(),
            stream::empty::<lance_core::error::DataFusionResult<RecordBatch>>(),
        ))
    }

    #[test_log::test(tokio::test)]
    async fn test_train_empty() {
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();

        let (index, _merges, _tmpdir) = do_train(builder, empty_data()).await;
        assert_eq!(index.tokens.len(), 0);
    }

    #[test_log::test(tokio::test)]
    async fn test_update_empty() {
        let data = simple_data_with_nulls();

        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, empty_data()).await;

        let new_tmpdir = Arc::new(TempDir::default());
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        index.update(data, test_store.as_ref(), None).await.unwrap();

        let index = NGramIndex::from_store(
            test_store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        assert_eq!(index.tokens.len(), 3);
    }

    async fn row_ids_in_index(index: &NGramIndex) -> Vec<u64> {
        let mut row_ids = HashSet::new();
        for row_offset in index.tokens.values() {
            let list = index
                .list_reader
                .ngram_list(*row_offset, &NoOpMetricsCollector)
                .await
                .unwrap();
            row_ids.extend(list.bitmap.iter());
        }
        row_ids.into_iter().sorted().collect()
    }

    #[test_log::test(tokio::test)]
    async fn test_ngram_index_remap() {
        let data = simple_data_with_nulls();
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;

        let row_ids = row_ids_in_index(&index).await;
        assert_eq!(row_ids, vec![0, 1, 2, 3, 4]);

        let new_tmpdir = Arc::new(TempDir::default());
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let remapping = HashMap::from([(2, Some(100)), (3, None), (4, Some(101))]);
        index
            .remap(&RowAddrRemap::direct(remapping), test_store.as_ref())
            .await
            .unwrap();

        let index = NGramIndex::from_store(
            test_store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        let row_ids = row_ids_in_index(&index).await;
        assert_eq!(row_ids, vec![0, 1, 100, 101]);

        let null_posting_list = get_null_posting_list(&index).await;
        assert_eq!(null_posting_list, vec![100]);
    }

    /// Postings are translated per posting in slices of at most 64K
    /// addresses: two trigrams with 40K rows each reach a batch translator as
    /// calls of at most 40K addresses, never as one 64K call over the spill
    /// batch's concatenated postings (which is what materializing every
    /// address of the batch first would produce), and every row comes out
    /// translated.
    #[test_log::test(tokio::test)]
    async fn test_ngram_index_remap_translates_postings_in_bounded_slices() {
        use lance_index_core::remapping::BatchRowIdRemapper;
        use std::sync::Mutex;

        #[derive(Debug)]
        struct Recording {
            calls: Mutex<Vec<usize>>,
        }
        #[lance_derive::async_trait]
        impl BatchRowIdRemapper for Recording {
            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.calls.lock().unwrap().push(row_ids.len());
                Ok(row_ids.iter().map(|id| Some(id + 1_000_000)).collect())
            }
        }

        const ROWS: u64 = 40_000;
        let text = StringArray::from_iter_values(
            (0..ROWS).map(|i| if i % 2 == 0 { "cat" } else { "dog" }),
        );
        let row_ids = UInt64Array::from_iter_values(0..ROWS);
        let schema = test_data_schema();
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(text), Arc::new(row_ids)]).unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;
        assert_eq!(row_ids_in_index(&index).await.len(), ROWS as usize);

        let new_tmpdir = Arc::new(TempDir::default());
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let recording = Arc::new(Recording {
            calls: Mutex::new(Vec::new()),
        });
        index
            .remap_streaming(
                &RowAddrTranslator::Batch(recording.clone()),
                test_store.as_ref(),
            )
            .await
            .unwrap();
        let calls = recording.calls.lock().unwrap().clone();
        assert!(!calls.is_empty());
        assert!(
            calls.iter().all(|len| *len <= ROWS as usize / 2),
            "a call never spans more than one posting: {calls:?}"
        );

        let index = NGramIndex::from_store(
            test_store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        assert_eq!(
            row_ids_in_index(&index).await,
            (1_000_000..1_000_000 + ROWS).collect::<Vec<_>>()
        );
    }

    // Like `test_ngram_index_remap` but covering both RowAddrRemap modes: rows
    // 0..4 of frag 0 are rewritten into frag 10; row 4 is deleted.
    fn ngram_remap_compact() -> RowAddrRemap {
        use lance_core::utils::row_addr_remap::GroupInput;
        use roaring::RoaringTreemap;
        RowAddrRemap::compact([GroupInput {
            rewritten_old_row_addrs: RoaringTreemap::from_iter(0u64..4),
            old_frag_ids: vec![0],
            new_frags: vec![(10, 4)],
        }])
        .unwrap()
    }

    fn ngram_remap_explicit() -> RowAddrRemap {
        RowAddrRemap::direct(
            (0u64..4)
                .map(|i| (i, Some((10u64 << 32) | i)))
                .chain(std::iter::once((4u64, None)))
                .collect(),
        )
    }

    #[rstest]
    #[case(ngram_remap_compact())]
    #[case(ngram_remap_explicit())]
    #[tokio::test]
    async fn test_ngram_index_remap_compact(#[case] remap: RowAddrRemap) {
        let data = simple_data_with_nulls();
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;

        let row_ids = row_ids_in_index(&index).await;
        assert_eq!(row_ids, vec![0, 1, 2, 3, 4]);

        let new_tmpdir = Arc::new(TempDir::default());
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        index.remap(&remap, test_store.as_ref()).await.unwrap();

        let index = NGramIndex::from_store(
            test_store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        let addr = |offset: u64| (10u64 << 32) | offset;
        let row_ids = row_ids_in_index(&index).await;
        assert_eq!(row_ids, vec![addr(0), addr(1), addr(2), addr(3)]);

        // rows 2 and 3 are the null docs; both are rewritten into frag 10.
        let null_posting_list = get_null_posting_list(&index).await;
        assert_eq!(null_posting_list, vec![addr(2), addr(3)]);
    }

    #[rstest]
    #[case::default(None, 3)]
    #[case::single_worker(Some(NonZeroUsize::new(1).unwrap()), 1)]
    #[tokio::test]
    async fn test_ngram_merge_compute_concurrency_admission(
        #[case] concurrency: Option<NonZeroUsize>,
        #[case] expected_admitted: usize,
    ) {
        let check = async {
            let admitted = Arc::new(AtomicUsize::new(0));
            let finished = Arc::new(AtomicUsize::new(0));
            let gate = Arc::new(Semaphore::new(0));
            let tasks = (0..3)
                .map(|_| {
                    let finished = finished.clone();
                    let gate = gate.clone();
                    async move {
                        let _permit = gate.acquire().await.unwrap();
                        assert_eq!(
                            limit_compute_concurrency(usize::MAX),
                            concurrency.map_or(usize::MAX, NonZeroUsize::get)
                        );
                        finished.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    }
                })
                .collect::<Vec<_>>();
            let tasks = tasks.into_iter().inspect(|_| {
                admitted.fetch_add(1, Ordering::Relaxed);
            });
            let mut merge = Box::pin(NGramIndexBuilder::run_merge_tasks(tasks));
            assert!(futures::poll!(merge.as_mut()).is_pending());
            assert_eq!(admitted.load(Ordering::Relaxed), expected_admitted);
            assert_eq!(finished.load(Ordering::Relaxed), 0);
            gate.add_permits(3);
            merge.await.unwrap();
            assert_eq!(admitted.load(Ordering::Relaxed), 3);
            assert_eq!(finished.load(Ordering::Relaxed), 3);
        };
        match concurrency {
            Some(concurrency) => with_compute_concurrency(concurrency, check).await,
            None => check.await,
        }
    }

    #[tokio::test]
    async fn test_ngram_merge_compute_concurrency_waits_after_error() {
        let gate = Arc::new(Semaphore::new(0));
        let started = Arc::new(Notify::new());
        let finished = Arc::new(AtomicUsize::new(0));
        let tasks = (0..2).map(|id| {
            let gate = gate.clone();
            let started = started.clone();
            let finished = finished.clone();
            async move {
                if id == 0 {
                    return Err(Error::io("injected merge failure"));
                }
                started.notify_one();
                let _permit = gate.acquire().await.unwrap();
                finished.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        });
        with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
            let mut merge = Box::pin(NGramIndexBuilder::run_merge_tasks(tasks));
            tokio::select! {
                result = &mut merge => panic!("merge returned before pending writes finished: {result:?}"),
                () = started.notified() => {},
            }
            assert!(futures::poll!(merge.as_mut()).is_pending());
            gate.add_permits(1);
            let error = merge.await.unwrap_err();
            assert!(matches!(error, Error::IO { .. }));
            assert!(error.to_string().contains("injected merge failure"));
            assert_eq!(finished.load(Ordering::Relaxed), 1);
        })
        .await;
    }

    #[rstest]
    #[case::single_segment(None, 1)]
    #[case::four_segments(None, 4)]
    #[case::four_segments_single_worker(Some(NonZeroUsize::new(1).unwrap()), 4)]
    #[test_log::test(tokio::test)]
    async fn test_ngram_index_merge_compute_concurrency(
        #[case] concurrency: Option<NonZeroUsize>,
        #[case] num_segments: u64,
    ) {
        let data = simple_data_with_nulls();
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
        let (index, _merges, _tmpdir) = do_train(builder, data).await;

        let mut segment_stores = vec![index.store.clone()];
        let mut segment_dirs = Vec::new();
        for segment in 1..num_segments {
            let batch = simple_data_with_nulls().try_next().await.unwrap().unwrap();
            let batch = RecordBatch::try_new(
                batch.schema(),
                vec![
                    batch.column(0).clone(),
                    Arc::new(UInt64Array::from_iter_values(
                        (0..5).map(|id| segment * 10 + id),
                    )),
                ],
            )
            .unwrap();
            let data = Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch)]),
            ));
            let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions::default()).unwrap();
            let (segment, _, dir) = do_train(builder, data).await;
            segment_stores.push(segment.store.clone());
            segment_dirs.push(dir);
        }

        let data = StringArray::from_iter(&[Some("giraffe"), Some("cat"), None]);
        let row_ids = UInt64Array::from_iter_values((0..data.len()).map(|i| i as u64 + 100));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(data), Arc::new(row_ids)]).unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));

        let posting_list = get_posting_list_for_trigram(&index, "cat").await;
        assert_eq!(posting_list, vec![0, 4]);

        let new_tmpdir = Arc::new(TempDir::default());
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let merge = async {
            if num_segments == 1 {
                index.update(data, test_store.as_ref(), None).await?;
            } else {
                NGramIndex::merge_segments(
                    &segment_stores,
                    Some(data),
                    test_store.as_ref(),
                    &vec![None; num_segments as usize],
                    None,
                    true,
                    AsciiFoldingPolicy::Historical,
                )
                .await?;
            }
            Result::Ok(())
        };
        match concurrency {
            Some(concurrency) => with_compute_concurrency(concurrency, merge).await,
            None => merge.await,
        }
        .unwrap();

        let index = NGramIndex::from_store(
            test_store,
            None,
            &LanceCache::no_cache(),
            true,
            AsciiFoldingPolicy::Historical,
        )
        .await
        .unwrap();
        let row_ids = row_ids_in_index(&index).await;
        let expected_rows = (0..num_segments)
            .flat_map(|segment| (0..5).map(move |id| segment * 10 + id))
            .chain([100, 101, 102])
            .collect::<Vec<_>>();
        assert_eq!(row_ids, expected_rows);

        let posting_list = get_posting_list_for_trigram(&index, "cat").await;
        let expected_cats = (0..num_segments)
            .flat_map(|segment| [segment * 10, segment * 10 + 4])
            .chain([101])
            .collect::<Vec<_>>();
        assert_eq!(posting_list, expected_cats);

        let posting_list = get_posting_list_for_trigram(&index, "ffe").await;
        assert_eq!(posting_list, vec![100]);

        let posting_list = get_null_posting_list(&index).await;
        let expected_nulls = (0..num_segments)
            .flat_map(|segment| [segment * 10 + 2, segment * 10 + 3])
            .chain([102])
            .collect::<Vec<_>>();
        assert_eq!(posting_list, expected_nulls);
    }

    #[test]
    fn test_retain_row_ids_filters_by_allow_list() {
        use arrow_array::UInt32Array;
        use roaring::RoaringTreemap;

        use super::NGramIndexSpillState;
        use crate::scalar::OldIndexDataFilter;

        let addr = |frag: u32, local: u32| ((frag as u64) << 32) | local as u64;

        // Three tokens whose postings span fragments 0, 1 and 2.
        let state = NGramIndexSpillState {
            tokens: UInt32Array::from(vec![10u32, 20, 30]),
            bitmaps: vec![
                RoaringTreemap::from_iter([addr(0, 0), addr(0, 1), addr(1, 0), addr(2, 0)]),
                RoaringTreemap::from_iter([addr(2, 5)]),
                RoaringTreemap::from_iter([addr(1, 0), addr(1, 1), addr(1, 2)]),
            ],
        };

        // Allow-list: fragment 0 fully live, fragment 1 keeps only local row 0,
        // fragment 2 absent (fully retired).
        let mut valid = RowAddrTreeMap::new();
        valid.insert_fragment(0);
        valid.insert(addr(1, 0));

        let filtered = state.remap_and_filter_rows(None, Some(&OldIndexDataFilter::RowIds(valid)));

        // Token 20 lived only in retired fragment 2, so it is dropped entirely.
        assert_eq!(filtered.tokens.values().to_vec(), vec![10u32, 30]);
        // Token 10: fragment 0 kept whole, fragment 1 trimmed to local 0,
        // fragment 2 dropped.
        assert_eq!(
            filtered.bitmaps[0].iter().collect::<Vec<_>>(),
            vec![addr(0, 0), addr(0, 1), addr(1, 0)],
        );
        // Token 30: only the allow-listed local row 0 survives.
        assert_eq!(
            filtered.bitmaps[1].iter().collect::<Vec<_>>(),
            vec![addr(1, 0)]
        );
    }

    #[test]
    fn test_remap_then_keep_relocates_and_filters() {
        use arrow_array::UInt32Array;
        use roaring::{RoaringBitmap, RoaringTreemap};
        use uuid::Uuid;

        use super::NGramIndexSpillState;
        use crate::frag_reuse::{FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle};
        use crate::scalar::OldIndexDataFilter;

        let addr = |frag: u32, local: u32| ((frag as u64) << 32) | local as u64;

        // One token spanning fragments 0 and 1.
        let state = NGramIndexSpillState {
            tokens: UInt32Array::from(vec![10u32]),
            bitmaps: vec![RoaringTreemap::from_iter([
                addr(0, 0),
                addr(0, 1),
                addr(1, 0),
            ])],
        };

        // Compaction fused fragment 0 into fragment 2: row (0,0) survives at
        // (2,0), row (0,1) was deleted (maps to None). Row (1,0) isn't in the
        // map, so remap passes it through unchanged.
        let fri = FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
            Uuid::new_v4(),
            vec![HashMap::from([
                (addr(0, 0), Some(addr(2, 0))),
                (addr(0, 1), None),
            ])],
            FragReuseIndexDetails { versions: vec![] },
        )));

        // After remap the live rows sit in fragments 2 and 1; fragment 1 is retired.
        let filter = OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([2u32]),
            to_remove: RoaringBitmap::from_iter([1u32]),
        };

        let filtered = state.remap_and_filter_rows(Some(&fri), Some(&filter));

        // Only the relocated, still-live row survives: (0,0) -> (2,0). (0,1) was
        // dropped by remap; (1,0) was dropped by the retired-fragment filter.
        assert_eq!(filtered.tokens.values().to_vec(), vec![10u32]);
        assert_eq!(
            filtered.bitmaps[0].iter().collect::<Vec<_>>(),
            vec![addr(2, 0)]
        );
    }

    #[test_log::test(tokio::test)]
    async fn test_ngram_index_with_spill() {
        let (data, schema) = lance_datagen::gen_batch()
            .col(
                VALUE_COLUMN_NAME,
                lance_datagen::array::rand_utf8(ByteCount::from(50), false),
            )
            .col(ROW_ADDR, lance_datagen::array::step::<UInt64Type>())
            .into_reader_stream(RowCount::from(128), BatchCount::from(4));

        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            data.map_err(|arrow_err| DataFusionError::ArrowError(Box::new(arrow_err), None)),
        ));

        // Spilling is tracked per worker, so pin the worker count and keep the spill
        // threshold well below the tokens each worker sees. That way every worker spills
        // repeatedly and the merge-into-existing-spill path runs, independent of how many
        // partitions the default would pick.
        let builder = NGramIndexBuilder::try_new(NGramIndexBuilderOptions {
            tokens_per_spill: 100,
            num_workers: 8,
            ..Default::default()
        })
        .unwrap();

        let (index, merging_flushes, _tmpdir) = do_train(builder, data).await;

        assert_eq!(index.tokens.len(), 5716);
        assert!(
            merging_flushes > 0,
            "expected repeat spills to merge into existing spill files, got none"
        );
    }

    #[test]
    fn test_spill_state_chunks_by_byte_size() {
        let bitmaps = (0..8u64)
            .map(|i| RoaringTreemap::from_iter(0..(i + 1) * 100))
            .collect::<Vec<_>>();
        let tokens = UInt32Array::from_iter_values(0..8);
        let state = NGramIndexSpillState {
            tokens: tokens.clone(),
            bitmaps: bitmaps.clone(),
        };

        // Small enough that several splits are required, large enough that some
        // batches hold more than one posting
        let max_batch_bytes = bitmaps.iter().map(|b| b.serialized_size()).max().unwrap() * 2;
        let batches = state.try_into_batches_impl(max_batch_bytes).unwrap();
        assert!(batches.len() > 1);

        // Token order and posting contents survive the chunking
        let mut row = 0;
        for batch in &batches {
            let batch_tokens = batch["tokens"].as_primitive::<UInt32Type>();
            let batch_postings = batch["posting_list"].as_binary::<i32>();
            let mut batch_bytes = 0;
            for i in 0..batch.num_rows() {
                assert_eq!(batch_tokens.value(i), tokens.value(row));
                let posting = batch_postings.value(i);
                batch_bytes += posting.len();
                assert_eq!(
                    RoaringTreemap::deserialize_from(posting).unwrap(),
                    bitmaps[row]
                );
                row += 1;
            }
            assert!(batch_bytes <= max_batch_bytes || batch.num_rows() == 1);
        }
        assert_eq!(row, 8);
    }

    #[test_log::test(tokio::test)]
    async fn test_spill_reader_batches_reads_and_preserves_order() {
        let bitmaps = (0..8u64)
            .map(|i| RoaringTreemap::from_iter(0..(i + 1) * 100))
            .collect::<Vec<_>>();
        let tokens = UInt32Array::from_iter_values(0..8);
        let state = NGramIndexSpillState {
            tokens: tokens.clone(),
            bitmaps: bitmaps.clone(),
        };
        let max_batch_bytes = bitmaps.iter().map(|b| b.serialized_size()).max().unwrap() * 2;

        let tmpdir = Arc::new(TempDir::default());
        let store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        );
        let mut writer = store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await
            .unwrap();
        for batch in state.try_into_batches().unwrap() {
            writer.write_record_batch(batch).await.unwrap();
        }
        writer.finish().await.unwrap();

        let reader = store.open_index_file(POSTINGS_FILENAME).await.unwrap();
        // Reads are streamed again (#9881); a range is never forced into a
        // single batch, so the reader rejects `read_range` outright.
        let reader = Arc::new(StreamCountingReader::new(reader));
        let stream_calls = reader.stream_calls.clone();
        let max_rows_seen = reader.max_rows_seen.clone();
        let states = NGramIndexBuilder::stream_spill_reader(reader, max_batch_bytes)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        // The output is still split by the byte cap...
        assert!(states.len() > 1);
        // ...but all 8 rows arrive through one streamed pass.
        assert_eq!(stream_calls.load(Ordering::Relaxed), 1);
        assert!(max_rows_seen.load(Ordering::Relaxed) <= POSTING_LIST_READ_BATCH_ROWS);

        let mut row = 0;
        for state in states {
            let batch_bytes = state
                .bitmaps
                .iter()
                .map(RoaringTreemap::serialized_size)
                .sum::<usize>();
            assert!(batch_bytes <= max_batch_bytes || state.bitmaps.len() == 1);
            for (token, bitmap) in state.tokens.values().iter().zip(state.bitmaps) {
                assert_eq!(*token, tokens.value(row));
                assert_eq!(bitmap, bitmaps[row]);
                row += 1;
            }
        }
        assert_eq!(row, 8);
    }

    // A file with many small postings must be read in a handful of batched reads,
    // not one read per row (the #9881 regression), while preserving every token.
    #[test_log::test(tokio::test)]
    async fn test_spill_reader_batches_large_postings_file() {
        const ROWS: u32 = 5000;
        let bitmaps = (0..ROWS)
            .map(|_| RoaringTreemap::from_iter(0..10u64))
            .collect::<Vec<_>>();
        let tokens = UInt32Array::from_iter_values(0..ROWS);
        let state = NGramIndexSpillState {
            tokens: tokens.clone(),
            bitmaps: bitmaps.clone(),
        };

        let tmpdir = Arc::new(TempDir::default());
        let store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        );
        let mut writer = store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await
            .unwrap();
        for batch in state.try_into_batches().unwrap() {
            writer.write_record_batch(batch).await.unwrap();
        }
        writer.finish().await.unwrap();

        let reader = store.open_index_file(POSTINGS_FILENAME).await.unwrap();
        let reader = Arc::new(StreamCountingReader::new(reader));
        let stream_calls = reader.stream_calls.clone();
        let max_rows_seen = reader.max_rows_seen.clone();
        // Generous byte cap so the output is bounded by the 64-row stream batch,
        // not by bytes; here we only assert on how the input was read.
        let states = NGramIndexBuilder::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let mut row = 0;
        for state in &states {
            for (token, bitmap) in state.tokens.values().iter().zip(state.bitmaps.iter()) {
                assert_eq!(*token, tokens.value(row));
                assert_eq!(bitmap, &bitmaps[row]);
                row += 1;
            }
        }
        assert_eq!(row, ROWS as usize);

        assert_eq!(
            stream_calls.load(Ordering::Relaxed),
            1,
            "the postings file should be read in one streamed pass"
        );
        assert!(
            max_rows_seen.load(Ordering::Relaxed) > 1,
            "a byte-splitting reader (V2.0) should still read multi-row batches"
        );
        assert!(max_rows_seen.load(Ordering::Relaxed) <= POSTING_LIST_READ_BATCH_ROWS);
    }

    // V2.1+ structural decoding splits by row count, not bytes, so batching
    // several huge postings together can overflow i32 offsets. The spill reader
    // must ask for one row per batch from such readers, while still making a
    // single sequential pass over the file.
    #[test_log::test(tokio::test)]
    async fn test_spill_reader_uses_one_row_batches_without_byte_splitting() {
        const ROWS: u32 = 2000;
        let bitmaps = (0..ROWS)
            .map(|_| RoaringTreemap::from_iter(0..10u64))
            .collect::<Vec<_>>();
        let tokens = UInt32Array::from_iter_values(0..ROWS);
        let state = NGramIndexSpillState {
            tokens: tokens.clone(),
            bitmaps: bitmaps.clone(),
        };

        let tmpdir = Arc::new(TempDir::default());
        let store = LanceIndexStore::with_format_version(
            Arc::new(ObjectStore::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        let mut writer = store
            .new_index_file(POSTINGS_FILENAME, POSTINGS_SCHEMA.clone())
            .await
            .unwrap();
        for batch in state.try_into_batches().unwrap() {
            writer.write_record_batch(batch).await.unwrap();
        }
        writer.finish().await.unwrap();

        let reader = store.open_index_file(POSTINGS_FILENAME).await.unwrap();
        assert!(
            !reader.guarantees_byte_splitting(),
            "V2.2 structural reads cannot split batches by bytes"
        );
        let reader = Arc::new(StreamCountingReader::new(reader));
        let stream_calls = reader.stream_calls.clone();
        let max_rows_seen = reader.max_rows_seen.clone();
        let states = NGramIndexBuilder::stream_spill_reader(reader, MAX_POSTING_LIST_BATCH_BYTES)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let mut row = 0;
        for state in &states {
            for (token, bitmap) in state.tokens.values().iter().zip(state.bitmaps.iter()) {
                assert_eq!(*token, tokens.value(row));
                assert_eq!(bitmap, &bitmaps[row]);
                row += 1;
            }
        }
        assert_eq!(row, ROWS as usize);

        assert_eq!(
            stream_calls.load(Ordering::Relaxed),
            1,
            "unsafe readers must still be read in one streamed pass"
        );
        assert_eq!(
            max_rows_seen.load(Ordering::Relaxed),
            1,
            "unsafe readers must be decoded one row per batch"
        );
    }

    #[test]
    fn test_spill_state_rejects_oversized_posting() {
        let bitmap = RoaringTreemap::from_iter(0..1000u64);
        let too_small = bitmap.serialized_size() - 1;
        let state = NGramIndexSpillState {
            tokens: UInt32Array::from_iter_values([42]),
            bitmaps: vec![bitmap],
        };
        let err = state.try_into_batches_impl(too_small).unwrap_err();
        assert!(err.to_string().contains("token 42"), "{}", err);
    }

    #[test]
    fn test_empty_spill_state_yields_one_empty_batch() {
        let state = NGramIndexSpillState {
            tokens: UInt32Array::from_iter_values([]),
            bitmaps: vec![],
        };
        let batches = state.try_into_batches().unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 0);
    }

    // Reproduces https://linear.app/lancedb/issue/ENT-874: serialized posting lists
    // totalling more than i32::MAX bytes used to panic with "byte array offset
    // overflow" when packed into a single Binary array.
    #[test]
    #[ignore = "needs ~8 GiB of RAM and a couple of minutes; run manually"]
    fn test_spill_state_over_i32_max_bytes() {
        // Every 16th value keeps each container an array container (4096 entries,
        // 2 bytes per value, immune to run compression), so the treemap serializes
        // to ~450 MiB.  Six copies exceed i32::MAX total bytes.
        let bitmap = RoaringTreemap::from_sorted_iter((0..225_000_000u64).map(|v| v * 16)).unwrap();
        assert!(bitmap.serialized_size() > 400 * 1024 * 1024);
        let bitmaps = vec![bitmap; 6];
        let tokens = UInt32Array::from_iter_values(0..6);
        let state = NGramIndexSpillState { tokens, bitmaps };

        let batches = state.try_into_batches().unwrap();
        assert!(batches.len() > 1);
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 6);
        for batch in &batches {
            let postings = batch["posting_list"].as_binary::<i32>();
            assert!(postings.value_data().len() <= i32::MAX as usize);
        }
    }
}

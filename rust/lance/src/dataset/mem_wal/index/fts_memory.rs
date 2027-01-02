// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Native DataFusion `MemoryPool` accounting helpers for MemWAL in-memory FTS
//! indexing and search.

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::query::Tokens;
use lance_index::scalar::inverted::{
    FtsSearchMemory, FtsSearchResults, language_model_home, reserve_bytes,
};
use lance_tokenizer::Token;
use serde::Deserialize;
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use super::fts::FtsEntry;

/// Inputs larger than this threshold discard/reset reusable tokenizer buffers
/// under a finite `MemoryPool` so oversized high-water scratch is not retained
/// uncharged across documents or queries.
pub(super) const MAX_REUSED_TOKENIZER_INPUT_BYTES: usize = 4096;

/// Contiguous Han-block length above which Jieba tokenization runs on a scoped
/// short-lived thread under a finite `MemoryPool` so `jieba-rs`'s thread-local
/// `HMM_CONTEXT` drops deterministically before the scratch reservation is
/// released. Blocks at or below this threshold stay inline with bounded
/// (`<= 320 KiB` doubled) thread-local scratch.
pub(super) const MAX_INLINE_JIEBA_HAN_CHARS: usize = 2048;

/// Upper bound on retained heap bytes for `StemmerFilter::cache`
/// (`MAX_CACHED_STEMS = 16_384` ASCII entries).
pub(super) const MAX_ENGLISH_STEM_CACHE_BYTES: usize = 4 * 1024 * 1024;

/// Estimated bytes per newly cached English stem entry.
pub(super) const ENGLISH_STEM_CACHE_ENTRY_BYTES: usize = 256;

/// Incremental flush threshold for the streaming JSON memory pre-admission
/// visitor so deep or wide documents abort promptly before allocating.
const JSON_VISITOR_FLUSH_THRESHOLD: usize = 16 * 1024;

/// Construct a `DataFusionError::ResourcesExhausted` wrapped in `lance_core::Error::External`
/// so `native_search_error` surfaces it directly as `ResourcesExhausted`.
pub(super) fn fts_oom(msg: impl Into<String>) -> Error {
    Error::External {
        source: Box::new(DataFusionError::ResourcesExhausted(msg.into())),
    }
}

#[inline]
pub(super) fn checked_add_bytes(a: usize, b: usize, ctx: &str) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| fts_oom(format!("{ctx}: byte count overflow")))
}

#[inline]
pub(super) fn checked_mul_bytes(a: usize, b: usize, ctx: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| fts_oom(format!("{ctx}: byte count overflow")))
}

pub(super) fn hashmap_table_bytes<K, V>(entries: usize) -> Result<usize> {
    crate::dataset::mem_wal::memtable::scanner::checked_hashbrown_map_bytes::<K, V>(entries)
        .ok_or_else(|| fts_oom("FTS hash table: byte count overflow"))
}

pub(super) fn hashset_table_bytes<K>(entries: usize) -> Result<usize> {
    hashmap_table_bytes::<K, ()>(entries)
}

pub(super) fn doc_index_heap_bytes(doc_index: &Option<Vec<u32>>) -> usize {
    doc_index.as_ref().map_or(0, |v| {
        v.capacity().saturating_mul(std::mem::size_of::<u32>())
    })
}

pub(super) fn vec_doc_index_heap_bytes(doc_index: &[u32], capacity: usize) -> usize {
    capacity
        .max(doc_index.len())
        .saturating_mul(std::mem::size_of::<u32>())
}

/// Reservation-owning search result container using only exported
/// `FtsSearchResults` plus a companion `MemoryReservation` for `doc_index`
/// heap vectors. Zero heap overhead when `memory` is `None`.
#[derive(Debug)]
pub struct ReservedEntries {
    pub entries: FtsSearchResults<FtsEntry>,
    pub doc_index_res: Option<MemoryReservation>,
}

impl ReservedEntries {
    pub(crate) fn empty(memory: Option<&FtsSearchMemory>) -> Self {
        Self {
            entries: FtsSearchResults::from_reserved(
                Vec::new(),
                memory.map(FtsSearchMemory::reservation),
            ),
            doc_index_res: memory.map(FtsSearchMemory::reservation),
        }
    }

    pub(crate) fn unaccounted(rows: Vec<FtsEntry>) -> Self {
        Self {
            entries: FtsSearchResults::unaccounted(rows),
            doc_index_res: None,
        }
    }

    pub(crate) fn with_capacity(capacity: usize, memory: Option<&FtsSearchMemory>) -> Result<Self> {
        if memory.is_none() {
            return Ok(Self::unaccounted(Vec::with_capacity(capacity)));
        }
        checked_mul_bytes(
            capacity,
            std::mem::size_of::<FtsEntry>(),
            "FTS search entries capacity",
        )?;
        Ok(Self {
            entries: FtsSearchResults::with_capacity(capacity, memory)?,
            doc_index_res: memory.map(FtsSearchMemory::reservation),
        })
    }

    #[inline]
    pub(crate) fn push(&mut self, entry: FtsEntry) -> Result<()> {
        if self.doc_index_res.is_some()
            && (entry.doc_index.is_some()
                || self.entries.rows.len() == self.entries.rows.capacity())
        {
            return self.push_slow(entry);
        }
        self.entries.rows.push(entry);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn push_slow(&mut self, entry: FtsEntry) -> Result<()> {
        if let Some(res) = self.doc_index_res.as_ref() {
            if entry.doc_index.is_some() {
                let coord_bytes = doc_index_heap_bytes(&entry.doc_index);
                if coord_bytes > 0 {
                    reserve_bytes(Some(res), coord_bytes)?;
                }
            }
            if self.entries.rows.len() == self.entries.rows.capacity() {
                return self.entries.push(entry);
            }
        }
        self.entries.rows.push(entry);
        Ok(())
    }

    pub(crate) fn extend_from(&mut self, other: Self) -> Result<()> {
        if other.is_empty() {
            return Ok(());
        }
        if self.is_empty() {
            *self = other;
            return Ok(());
        }
        let (rows, _other_mem) = other.entries.into_parts();
        if self.doc_index_res.is_none() {
            self.entries.rows.extend(rows);
            return Ok(());
        }
        let coord_bytes = rows.iter().try_fold(0usize, |acc, entry| {
            checked_add_bytes(
                acc,
                doc_index_heap_bytes(&entry.doc_index),
                "FTS extend_from doc_index",
            )
        })?;
        if coord_bytes > 0 {
            reserve_bytes(self.doc_index_res.as_ref(), coord_bytes)?;
        }
        for entry in rows {
            self.entries.push(entry)?;
        }
        // `_other_mem` and `other.doc_index_res` drop here after transfer.
        Ok(())
    }

    /// Admit entries returned by an external third-party `MemIndex` plugin
    /// post-return so all downstream sorting, materialization, and prefiltering
    /// remain pool-bounded.
    pub(crate) fn from_plugin_results(
        rows: Vec<FtsEntry>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Self> {
        let Some(memory) = memory else {
            return Ok(Self::unaccounted(rows));
        };
        let vec_bytes = checked_mul_bytes(
            rows.capacity(),
            std::mem::size_of::<FtsEntry>(),
            "FTS plugin result entries",
        )?;
        let mut coord_bytes = 0usize;
        for entry in &rows {
            coord_bytes = checked_add_bytes(
                coord_bytes,
                doc_index_heap_bytes(&entry.doc_index),
                "FTS plugin result doc_index",
            )?;
        }
        let entries_res = memory.reservation();
        reserve_bytes(Some(&entries_res), vec_bytes)?;
        let doc_index_res = memory.reservation();
        reserve_bytes(Some(&doc_index_res), coord_bytes)?;
        Ok(Self {
            entries: FtsSearchResults::from_reserved(rows, Some(entries_res)),
            doc_index_res: Some(doc_index_res),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.rows.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.rows.is_empty()
    }

    pub(crate) fn rows_mut(&mut self) -> &mut Vec<FtsEntry> {
        &mut self.entries.rows
    }

    pub(crate) fn rows(&self) -> &[FtsEntry] {
        &self.entries.rows
    }

    /// Shrink `doc_index_res` after in-place `retain` or `truncate`.
    pub(crate) fn reconcile_doc_index_reservation(&self) {
        if let Some(res) = self.doc_index_res.as_ref() {
            let current = res.size();
            if current == 0 {
                return;
            }
            let actual: usize = self
                .entries
                .rows
                .iter()
                .map(|e| doc_index_heap_bytes(&e.doc_index))
                .sum();
            if actual < current {
                res.shrink(current - actual);
            }
        }
    }
}

/// Thread-local pre-admitted credit cache over a `MemoryReservation` to avoid
/// per-token/per-term atomic CAS contention on shared `GreedyMemoryPool`s under
/// concurrent transient indexing while strictly preserving pre-admission before
/// every allocation and exact tight-pool fallback when `< LOCAL_BUDGET_CHUNK`
/// remains in the pool.
pub(super) struct LocalMemoryBudget<'a> {
    res: &'a MemoryReservation,
    credit: usize,
}

impl<'a> LocalMemoryBudget<'a> {
    const CHUNK_BYTES: usize = 32 * 1024;

    pub(super) fn new(res: &'a MemoryReservation) -> Self {
        Self { res, credit: 0 }
    }

    #[inline]
    pub(super) fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if self.credit >= bytes {
            self.credit -= bytes;
            return Ok(());
        }
        self.reserve_slow(bytes)
    }

    #[cold]
    #[inline(never)]
    fn reserve_slow(&mut self, bytes: usize) -> Result<()> {
        let shortfall = bytes - self.credit;
        let chunk = shortfall.max(Self::CHUNK_BYTES);
        if self.res.try_grow(chunk).is_ok() {
            self.credit = self.credit + chunk - bytes;
            return Ok(());
        }
        // Pool has less than `CHUNK_BYTES` left: fall back to exact admission
        // so tight-pool budgets never suffer spurious chunk-rounding OOMs.
        reserve_bytes(Some(self.res), shortfall)?;
        self.credit = 0;
        Ok(())
    }

    #[inline]
    pub(super) fn shrink(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.credit = self.credit.saturating_add(bytes);
        if self.credit > Self::CHUNK_BYTES * 2 {
            let excess = self.credit - Self::CHUNK_BYTES;
            self.credit -= excess;
            self.res.shrink(excess.min(self.res.size()));
        }
    }
}

impl Drop for LocalMemoryBudget<'_> {
    fn drop(&mut self) {
        if self.credit > 0 {
            self.res.shrink(self.credit.min(self.res.size()));
            self.credit = 0;
        }
    }
}

/// Cached tokenizer memory characteristics extracted once at `FtsMemIndex`
/// construction without adding any public API to `lance-index`.
#[derive(Debug, Clone)]
pub struct TokenizerMemoryProfile {
    pub(super) is_json: bool,
    pub(super) base_tokenizer: String,
    pub(super) split_identifiers: bool,
    pub(super) english_stem: bool,
    pub(super) max_ngram_length: usize,
    pub(super) jieba_max_word_chars: Option<usize>,
    pub(super) jieba_dict_disk_bytes: Option<usize>,
    pub(super) config_bytes: Option<usize>,
}

#[derive(Deserialize, Default)]
struct JiebaConfigPeek {
    main: Option<String>,
    users: Option<Vec<String>>,
}

impl TokenizerMemoryProfile {
    pub fn from_params(params: &InvertedIndexParams) -> Self {
        let config_bytes = params.build_configuration_bytes().ok();
        let json = serde_json::to_value(params).ok();
        let is_json = json
            .as_ref()
            .and_then(|v| v.get("lance_tokenizer"))
            .and_then(|v| v.as_str())
            == Some("json");
        let base_tokenizer = json
            .as_ref()
            .and_then(|v| v.get("base_tokenizer"))
            .and_then(|v| v.as_str())
            .unwrap_or("simple")
            .to_string();
        let split_identifiers = json
            .as_ref()
            .and_then(|v| v.get("split_identifiers"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let stem = json
            .as_ref()
            .and_then(|v| v.get("stem"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let language = json
            .as_ref()
            .and_then(|v| v.get("language"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let english_stem = stem && language.eq_ignore_ascii_case("english");
        let max_ngram_length = json
            .as_ref()
            .and_then(|v| v.get("max_ngram_length"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(3)
            .max(1);
        let (jieba_max_word_chars, jieba_dict_disk_bytes) = if base_tokenizer == "jieba" {
            // Built-in jieba-rs default dict max word length is <= 16 chars.
            (Some(32), None)
        } else if let Some(sub) = base_tokenizer.strip_prefix("jieba/") {
            match scan_jieba_dict_stats(sub) {
                Some((max_c, disk_bytes)) => (Some(max_c), Some(disk_bytes)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        Self {
            is_json,
            base_tokenizer,
            split_identifiers,
            english_stem,
            max_ngram_length,
            jieba_max_word_chars,
            jieba_dict_disk_bytes,
            config_bytes,
        }
    }

    pub(super) fn is_jieba(&self) -> bool {
        self.base_tokenizer == "jieba" || self.base_tokenizer.starts_with("jieba/")
    }

    /// Conservative upper bound on heap bytes retained by dictionary-backed
    /// tokenizers (`jieba`, `lindera`, `icu`), excluding base configuration
    /// and custom stop-word storage covered by
    /// `InvertedIndexParams::build_configuration_bytes`.
    fn analyzer_dict_bytes(&self) -> Result<usize> {
        if self.base_tokenizer == "jieba" {
            // Built-in `jieba-rs` default dictionary (~4.9 MB text -> ~24 MiB trie + HMM).
            Ok(24 * 1024 * 1024)
        } else if self.base_tokenizer.starts_with("jieba/") {
            match self.jieba_dict_disk_bytes {
                Some(disk) => {
                    Ok(checked_mul_bytes(disk, 6, "custom jieba dictionary")?.max(1024 * 1024))
                }
                None => Ok(24 * 1024 * 1024),
            }
        } else if self.base_tokenizer.starts_with("lindera") {
            Ok(32 * 1024 * 1024)
        } else if self.base_tokenizer.starts_with("icu") {
            Ok(4 * 1024 * 1024)
        } else {
            Ok(0)
        }
    }

    /// Conservative upper bound on heap bytes required to copy configuration,
    /// construct, and retain a query-local `FtsMemIndex` analyzer (configuration
    /// and custom stop-word storage via
    /// `InvertedIndexParams::build_configuration_bytes`, plus dictionary-backed
    /// tokenizer state).
    pub fn analyzer_build_bytes(&self) -> Result<usize> {
        let config_bytes = self
            .config_bytes
            .ok_or_else(|| fts_oom("FTS analyzer configuration size overflow"))?;
        let dict_bytes = self.analyzer_dict_bytes()?;
        checked_add_bytes(config_bytes, dict_bytes, "FTS analyzer build bytes")
    }

    /// Conservative upper bound on transient tokenizer scratch bytes for a plain
    /// text input `text`, plus whether Jieba should run on a short-lived scoped
    /// thread to avoid retaining oversized thread-local `HMM_CONTEXT`.
    pub(super) fn text_tokenizer_scratch_bytes(&self, text: &str) -> Result<(usize, bool)> {
        let len = text.len();
        if self.base_tokenizer == "code" && self.split_identifiers {
            // Covers WordDelimiterFilter `parts`, `pending: VecDeque<Token>`,
            // `spare_texts`, per-segment Strings, plus CodeLexTokenizer buffers.
            let bytes = checked_add_bytes(
                checked_mul_bytes(len, 224, "code tokenizer scratch")?,
                4096,
                "code tokenizer scratch",
            )?;
            return Ok((bytes, false));
        }
        if self.is_jieba() {
            let (max_c, max_b, dag_bytes) = jieba_han_block_stats(text, self.jieba_max_word_chars)?;
            let route = checked_mul_bytes(
                checked_add_bytes(max_b, 1, "jieba route")?,
                16,
                "jieba route",
            )?;
            // Exact 2x Vec doubling headroom for jieba-rs HMM_CONTEXT
            // (`v: Vec<f64>`, `prev: Vec<usize>`, `best_path`, `chars`).
            let hmm = checked_mul_bytes(max_c, 256, "jieba HMM_CONTEXT")?;
            let tokens_and_filters = checked_add_bytes(
                checked_mul_bytes(len, 298, "jieba tokens")?,
                4096,
                "jieba tokens",
            )?;
            let total = checked_add_bytes(
                checked_add_bytes(dag_bytes, route, "jieba scratch")?,
                checked_add_bytes(hmm, tokens_and_filters, "jieba scratch")?,
                "jieba scratch",
            )?;
            let isolate = max_c > MAX_INLINE_JIEBA_HAN_CHARS;
            return Ok((total, isolate));
        }
        if self.base_tokenizer.starts_with("lindera") {
            let bytes = checked_add_bytes(
                checked_mul_bytes(len, 1024, "lindera tokenizer scratch")?,
                4096,
                "lindera tokenizer scratch",
            )?;
            return Ok((bytes, false));
        }
        if self.base_tokenizer == "ngram" {
            let mg = self.max_ngram_length.max(1);
            let mem_bytes = checked_mul_bytes(
                checked_add_bytes(len.min(mg), 1, "ngram memory")?,
                16,
                "ngram memory",
            )?;
            let filter_bytes =
                checked_mul_bytes(len.min(mg.saturating_mul(4)), 10, "ngram filter scratch")?;
            let bytes = checked_add_bytes(
                checked_add_bytes(mem_bytes, filter_bytes, "ngram scratch")?,
                4096,
                "ngram scratch",
            )?;
            return Ok((bytes, false));
        }
        // Default: simple / whitespace / raw / icu / icu/split / code(!split_identifiers).
        // Covers full single-token copy + Vec doubling before RemoveLong filters,
        // plus LowerCaser / AsciiFolding / Stemmer buffers.
        let bytes = checked_add_bytes(
            checked_mul_bytes(len, 10, "text tokenizer scratch")?,
            4096,
            "text tokenizer scratch",
        )?;
        Ok((bytes, false))
    }

    /// Conservative pre-admission upper bound for `collect_query_tokens` plus
    /// downstream `query_position_groups` and `build_scorer` state on a plain
    /// text query input `text`. Covers the tokenizer scratch, emitted `Tokens`
    /// (`Vec<String>` + cloned `HashMap<String, usize>` lookup map with rehash
    /// overlap + `positions`/`term_groups`), grouping vectors, and scorer map
    /// BEFORE any allocation occurs.
    pub(super) fn query_tokenization_scratch_bytes(&self, text: &str) -> Result<(usize, bool)> {
        let (tok_scratch, isolate) = self.text_tokenizer_scratch_bytes(text)?;
        let n_tok = self.max_emitted_tokens(text)?;
        let emitted_text_bytes = if self.base_tokenizer == "ngram" {
            let max_gram_bytes = text.len().min(self.max_ngram_length.saturating_mul(4));
            checked_mul_bytes(n_tok, max_gram_bytes, "ngram query emitted text")?
        } else if self.base_tokenizer == "code" && self.split_identifiers {
            checked_mul_bytes(text.len(), 4, "code query emitted text")?
        } else {
            checked_mul_bytes(text.len(), 2, "query emitted text")?
        };
        let collection_and_downstream =
            query_tokens_collection_peak_bytes(n_tok, emitted_text_bytes)?;
        let total = checked_add_bytes(
            tok_scratch,
            collection_and_downstream,
            "FTS query tokenization scratch",
        )?;
        Ok((total, isolate))
    }

    pub(super) fn max_emitted_tokens(&self, s: &str) -> Result<usize> {
        if s.is_empty() {
            return Ok(0);
        }
        if self.base_tokenizer == "ngram" {
            checked_mul_bytes(s.len(), self.max_ngram_length.max(1), "ngram token count")
        } else if self.base_tokenizer == "code" && self.split_identifiers {
            checked_mul_bytes(s.len(), 2, "code token count")
        } else {
            Ok(s.len())
        }
    }
}

/// Peak bytes required to construct `Tokens` (`Tokens::with_positions` holds
/// input `Vec<String>`, cloned `tokens_vec`, and `tokens_map: HashMap<String, usize>`
/// simultaneously with rehash overlap) plus downstream `query_position_groups`
/// and `build_scorer` allocations.
pub(super) fn query_tokens_collection_peak_bytes(
    n_tok: usize,
    emitted_text_bytes: usize,
) -> Result<usize> {
    if n_tok == 0 {
        return Ok(0);
    }
    // `Tokens::with_positions` input vec + cloned `tokens_vec` (with 2x doubling)
    // + `positions` + `term_groups` + `query_position_groups` + `build_scorer` vecs.
    let per_tok_shell = std::mem::size_of::<String>()
        .saturating_mul(6)
        .saturating_add(std::mem::size_of::<u32>().saturating_mul(2))
        .saturating_add(64);
    let shells = checked_mul_bytes(n_tok, per_tok_shell, "FTS query tokens shells")?;
    // String payload copies across input, `tokens_vec`, `tokens_map`, groups, and scorer.
    let text_copies = checked_mul_bytes(emitted_text_bytes, 5, "FTS query tokens text copies")?;
    // `tokens_map` (2x for rehash overlap) + `build_scorer` `token_docs` (2x for rehash overlap).
    let single_map = hashmap_table_bytes::<String, usize>(n_tok)?;
    let maps = checked_mul_bytes(single_map, 4, "FTS query tokens maps")?;
    checked_add_bytes(
        checked_add_bytes(shells, text_copies, "FTS query tokens peak")?,
        maps,
        "FTS query tokens peak",
    )
}

/// Exact retained `Tokens` bytes plus downstream `query_position_groups` and
/// `build_scorer` headroom, used to shrink `tok_scratch_res` continuously after
/// `collect_query_tokens` finishes without creating any un-charged gap.
pub(super) fn query_tokens_retained_and_downstream_bytes(tokens: &Tokens) -> Result<usize> {
    let n_tok = tokens.len();
    if n_tok == 0 {
        return Ok(0);
    }
    let mut text_bytes = 0usize;
    for idx in 0..n_tok {
        text_bytes = checked_add_bytes(
            text_bytes,
            tokens.get_token(idx).len(),
            "FTS retained query tokens text",
        )?;
    }
    // Retained `tokens_vec` + `tokens_map` (2x text) + downstream groups & scorer (2x text).
    let text_total = checked_mul_bytes(text_bytes, 4, "FTS retained query tokens text")?;
    let per_tok_shell = std::mem::size_of::<String>()
        .saturating_mul(4)
        .saturating_add(std::mem::size_of::<u32>().saturating_mul(2))
        .saturating_add(48);
    let shells = checked_mul_bytes(n_tok, per_tok_shell, "FTS retained query tokens shells")?;
    // Retained `tokens_map` + downstream `build_scorer` map (with 2x rehash overlap).
    let single_map = hashmap_table_bytes::<String, usize>(n_tok)?;
    let maps = checked_mul_bytes(single_map, 3, "FTS retained query tokens maps")?;
    checked_add_bytes(
        checked_add_bytes(shells, text_total, "FTS retained query tokens")?,
        maps,
        "FTS retained query tokens",
    )
}

fn scan_jieba_dict_stats(sub_path: &str) -> Option<(usize, usize)> {
    let root = language_model_home()?.join("jieba").join(sub_path);
    let root = if root.is_dir() {
        root
    } else {
        language_model_home()?.join(sub_path)
    };
    if !root.is_dir() {
        return None;
    }
    let config_path = root.join("config.json");
    let config: JiebaConfigPeek = if config_path.exists() {
        let file = File::open(&config_path).ok()?;
        serde_json::from_reader(BufReader::new(file)).ok()?
    } else {
        JiebaConfigPeek::default()
    };
    let main_path = match &config.main {
        Some(p) => root.join(p),
        None => root.join("dict.txt"),
    };
    let (mut max_chars, mut total_disk_bytes) = scan_dict_file_stats(&main_path)?;
    if let Some(users) = &config.users {
        for u in users {
            let (user_max, user_bytes) = scan_dict_file_stats(&root.join(u))?;
            max_chars = max_chars.max(user_max);
            total_disk_bytes = total_disk_bytes.saturating_add(user_bytes);
        }
    }
    Some((max_chars.max(1), total_disk_bytes))
}

fn scan_dict_file_stats(path: &Path) -> Option<(usize, usize)> {
    let disk_bytes = std::fs::metadata(path).ok()?.len() as usize;
    let file = File::open(path).ok()?;
    let reader = BufReader::new(file);
    let mut max_chars = 1usize;
    for line in reader.lines() {
        let line = line.ok()?;
        if let Some(word) = line.split_whitespace().next() {
            max_chars = max_chars.max(word.chars().count());
        }
    }
    Some((max_chars, disk_bytes))
}

#[inline]
fn is_han_default(ch: char) -> bool {
    matches!(
        ch,
        '\u{4E00}'..='\u{9FD5}'
            | 'a'..='z'
            | 'A'..='Z'
            | '0'..='9'
            | '+'
            | '#'
            | '&'
            | '.'
            | '_'
            | '%'
            | '-'
    )
}

fn jieba_han_block_stats(
    text: &str,
    max_word_chars: Option<usize>,
) -> Result<(usize, usize, usize)> {
    let mut max_c = 0usize;
    let mut max_b = 0usize;
    let mut dag_bytes = 0usize;

    let mut cur_c = 0usize;
    let mut cur_b = 0usize;
    let mut flush_block = |c_i: usize, b_i: usize| -> Result<()> {
        if c_i == 0 {
            return Ok(());
        }
        max_c = max_c.max(c_i);
        max_b = max_b.max(b_i);
        let w = max_word_chars.map_or(c_i, |m| c_i.min(m));
        let edges = checked_mul_bytes(c_i, w, "jieba DAG edges")?;
        let edge_bytes = checked_mul_bytes(edges, 16, "jieba DAG array")?;
        let pos_bytes = checked_mul_bytes(b_i, 32, "jieba DAG positions")?;
        dag_bytes = checked_add_bytes(
            dag_bytes,
            checked_add_bytes(edge_bytes, pos_bytes, "jieba DAG block")?,
            "jieba DAG total",
        )?;
        Ok(())
    };

    for ch in text.chars() {
        if is_han_default(ch) {
            cur_c += 1;
            cur_b += ch.len_utf8();
        } else if cur_c > 0 {
            flush_block(cur_c, cur_b)?;
            cur_c = 0;
            cur_b = 0;
        }
    }
    if cur_c > 0 {
        flush_block(cur_c, cur_b)?;
    }
    Ok((max_c, max_b, dag_bytes))
}

/// Result of pre-admitting a `DocType::Json` document via the zero-`Value`
/// streaming visitor.
#[derive(Debug)]
pub(super) enum JsonDocAdmission {
    /// Empty or syntactically invalid JSON: MemWAL treats malformed UTF-8 JSON
    /// documents as contributing 0 tokens without failing the query, so caller
    /// skips `JsonTokenizer::token_stream_for_doc` completely (zero un-charged
    /// `serde_json::Value` allocation).
    ZeroTokens,
    /// Valid JSON whose full peak (`Value` tree + recursive path stack +
    /// `flatten_json` doubled `Token.text` + inner tokenizer scratch) is now
    /// reserved in `tok_scratch_res`.
    Valid { isolate_jieba: bool },
}

struct JsonVisitorState<'a> {
    profile: &'a TokenizerMemoryProfile,
    res: &'a MemoryReservation,
    pending: usize,
    active_path_stack_bytes: usize,
    peak_path_stack_bytes: usize,
    isolate_jieba: bool,
    oom: Option<Error>,
}

impl<'a> JsonVisitorState<'a> {
    fn charge(&mut self, bytes: usize) -> std::result::Result<(), ()> {
        let Some(next) = self.pending.checked_add(bytes) else {
            self.oom = Some(fts_oom("JSON tokenizer memory estimate overflow"));
            return Err(());
        };
        self.pending = next;
        if self.pending >= JSON_VISITOR_FLUSH_THRESHOLD {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> std::result::Result<(), ()> {
        if self.pending == 0 {
            return Ok(());
        }
        let amount = self.pending;
        self.pending = 0;
        if let Err(err) = reserve_bytes(Some(self.res), amount) {
            self.oom = Some(err);
            return Err(());
        }
        Ok(())
    }

    fn charge_scalar_leaf(
        &mut self,
        prefix_len: usize,
        display_len: usize,
    ) -> std::result::Result<(), ()> {
        // `flatten_json` uses `format!` starting at capacity 0 and doubling on
        // `,`, retaining up to 2x `Token.text` capacity across all leaves.
        let Some(text_len) = prefix_len
            .checked_add(10)
            .and_then(|v| v.checked_add(display_len))
        else {
            self.oom = Some(fts_oom("JSON scalar leaf size overflow"));
            return Err(());
        };
        let Some(leaf_bytes) = text_len
            .checked_mul(2)
            .and_then(|v| v.checked_add(std::mem::size_of::<Token>().saturating_mul(2)))
        else {
            self.oom = Some(fts_oom("JSON scalar leaf size overflow"));
            return Err(());
        };
        self.charge(leaf_bytes)
    }

    fn charge_string_leaf(&mut self, prefix_len: usize, s: &str) -> std::result::Result<(), ()> {
        // Value::String heap backing + inner tokenizer scratch + flattened Tokens
        // with 2x `format!` String capacity doubling on every emitted token.
        let (tok_scratch, isolate) = match self.profile.text_tokenizer_scratch_bytes(s) {
            Ok(v) => v,
            Err(err) => {
                self.oom = Some(err);
                return Err(());
            }
        };
        self.isolate_jieba |= isolate;
        let n_tok = match self.profile.max_emitted_tokens(s) {
            Ok(v) => v,
            Err(err) => {
                self.oom = Some(err);
                return Err(());
            }
        };
        let Some(per_tok) = prefix_len
            .checked_add(10)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(std::mem::size_of::<Token>().saturating_mul(2)))
        else {
            self.oom = Some(fts_oom("JSON string leaf token size overflow"));
            return Err(());
        };
        let Some(tok_vec_bytes) = n_tok.checked_mul(per_tok) else {
            self.oom = Some(fts_oom("JSON string leaf token vector overflow"));
            return Err(());
        };
        // 1x Value::String + 4x flattened token copy/doubling
        let Some(str_bytes) = s.len().checked_mul(5) else {
            self.oom = Some(fts_oom("JSON string leaf byte size overflow"));
            return Err(());
        };
        let Some(total) = tok_vec_bytes
            .checked_add(str_bytes)
            .and_then(|v| v.checked_add(tok_scratch))
        else {
            self.oom = Some(fts_oom("JSON string leaf total overflow"));
            return Err(());
        };
        self.charge(total)
    }
}

struct JsonBudgetSeed<'a, 'b> {
    state: &'b mut JsonVisitorState<'a>,
    prefix_len: usize,
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for JsonBudgetSeed<'a, 'b> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<(), D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de, 'a, 'b> Visitor<'de> for JsonBudgetSeed<'a, 'b> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_unit<E>(self) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_scalar_leaf(self.prefix_len, 4)
            .map_err(|()| E::custom("oom"))
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_scalar_leaf(self.prefix_len, if v { 4 } else { 5 })
            .map_err(|()| E::custom("oom"))
    }

    fn visit_i64<E>(self, _v: i64) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_scalar_leaf(self.prefix_len, 24)
            .map_err(|()| E::custom("oom"))
    }

    fn visit_u64<E>(self, _v: u64) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_scalar_leaf(self.prefix_len, 24)
            .map_err(|()| E::custom("oom"))
    }

    fn visit_f64<E>(self, _v: f64) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_scalar_leaf(self.prefix_len, 32)
            .map_err(|()| E::custom("oom"))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.state
            .charge_string_leaf(self.prefix_len, v)
            .map_err(|()| E::custom("oom"))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<(), E>
    where
        E: serde::de::Error,
    {
        self.visit_str(&v)
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        loop {
            // Pre-charge Value array slot before descending into element.
            let next = seq.next_element_seed(JsonBudgetSeed {
                state: self.state,
                prefix_len: self.prefix_len,
            })?;
            match next {
                Some(()) => {
                    self.state
                        .charge(64)
                        .map_err(|()| <A::Error as serde::de::Error>::custom("oom"))?;
                }
                None => break,
            }
        }
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            let key_len = key.len();
            // Charge serde_json::Value object map entry (BTreeMap/IndexMap node + key + Value).
            let entry_bytes = key_len
                .checked_add(
                    std::mem::size_of::<String>() + std::mem::size_of::<serde_json::Value>() + 64,
                )
                .ok_or_else(|| {
                    self.state.oom = Some(fts_oom("JSON object entry size overflow"));
                    <A::Error as serde::de::Error>::custom("oom")
                })?;
            self.state
                .charge(entry_bytes)
                .map_err(|()| <A::Error as serde::de::Error>::custom("oom"))?;

            // Track exact recursive path stack across all currently open ancestor
            // frames (`flatten_json` retains one `String` per nesting level).
            let next_prefix_len = if self.prefix_len == 0 {
                key_len
            } else {
                self.prefix_len
                    .checked_add(1)
                    .and_then(|v| v.checked_add(key_len))
                    .ok_or_else(|| {
                        self.state.oom = Some(fts_oom("JSON nested path length overflow"));
                        <A::Error as serde::de::Error>::custom("oom")
                    })?
            };
            self.state.active_path_stack_bytes = self
                .state
                .active_path_stack_bytes
                .checked_add(next_prefix_len)
                .ok_or_else(|| {
                    self.state.oom = Some(fts_oom("JSON recursive path stack overflow"));
                    <A::Error as serde::de::Error>::custom("oom")
                })?;
            if self.state.active_path_stack_bytes > self.state.peak_path_stack_bytes {
                let delta = self.state.active_path_stack_bytes - self.state.peak_path_stack_bytes;
                self.state.peak_path_stack_bytes = self.state.active_path_stack_bytes;
                let stack_charge = delta.checked_mul(2).ok_or_else(|| {
                    self.state.oom = Some(fts_oom("JSON recursive path stack overflow"));
                    <A::Error as serde::de::Error>::custom("oom")
                })?;
                self.state
                    .charge(stack_charge)
                    .map_err(|()| <A::Error as serde::de::Error>::custom("oom"))?;
                if stack_charge >= 4096 {
                    self.state
                        .flush()
                        .map_err(|()| <A::Error as serde::de::Error>::custom("oom"))?;
                }
            }

            let value_res = map.next_value_seed(JsonBudgetSeed {
                state: self.state,
                prefix_len: next_prefix_len,
            });
            self.state.active_path_stack_bytes = self
                .state
                .active_path_stack_bytes
                .saturating_sub(next_prefix_len);
            value_res?;
        }
        Ok(())
    }
}

/// Pre-admit full `JsonTokenizer::token_stream_for_doc` peak into `tok_scratch_res`
/// without allocating `serde_json::Value`.
pub(super) fn pre_admit_json_doc_scratch(
    text: &str,
    profile: &TokenizerMemoryProfile,
    tok_scratch_res: &MemoryReservation,
) -> Result<JsonDocAdmission> {
    if text.is_empty() {
        return Ok(JsonDocAdmission::ZeroTokens);
    }
    // Step 1: pre-admit serde_json string-unescape scratch BEFORE constructing
    // Deserializer (covers huge escaped strings even if truncated before closing `"`).
    let pre_walk_bytes = checked_mul_bytes(text.len(), 2, "JSON unescape pre-walk scratch")?;
    reserve_bytes(Some(tok_scratch_res), pre_walk_bytes)?;

    // Step 2: streaming O(depth) visitor pass with incremental try_grow.
    let mut state = JsonVisitorState {
        profile,
        res: tok_scratch_res,
        pending: 0,
        active_path_stack_bytes: 0,
        peak_path_stack_bytes: 0,
        isolate_jieba: false,
        oom: None,
    };
    let mut de = serde_json::Deserializer::from_str(text);
    let walk_res = JsonBudgetSeed {
        state: &mut state,
        prefix_len: 0,
    }
    .deserialize(&mut de)
    .and_then(|()| de.end());

    // Step 3: OOM takes priority over syntax error (e.g., truncated huge array).
    if let Some(err) = state.oom.take() {
        return Err(err);
    }
    if walk_res.is_err() {
        // Syntactically invalid JSON within budget: MemWAL produces 0 tokens
        // without failing the query and without ever allocating `serde_json::Value`.
        return Ok(JsonDocAdmission::ZeroTokens);
    }
    if state.flush().is_err() {
        if let Some(err) = state.oom.take() {
            return Err(err);
        }
        return Err(fts_oom("JSON tokenizer memory reservation failed"));
    }
    Ok(JsonDocAdmission::Valid {
        isolate_jieba: state.isolate_jieba,
    })
}

#[derive(Deserialize)]
struct JsonStringQueryPeek {
    #[serde(default)]
    json_path: String,
    #[serde(default)]
    query: String,
}

/// Pre-admit `JsonTokenizer::token_stream_for_search` (`flatten_triplet`) peak
/// into `tok_scratch_res`. Returns `isolate_jieba` flag.
pub(super) fn pre_admit_json_query_scratch(
    query_text: &str,
    profile: &TokenizerMemoryProfile,
    tok_scratch_res: &MemoryReservation,
) -> Result<bool> {
    if query_text.is_empty() {
        return Ok(false);
    }
    if let Some(payload) = query_text.strip_prefix(",json,") {
        let parse_scratch = checked_add_bytes(
            checked_mul_bytes(payload.len(), 2, "JSON query parse scratch")?,
            256,
            "JSON query parse scratch",
        )?;
        reserve_bytes(Some(tok_scratch_res), parse_scratch)?;
        let Ok(parsed) = serde_json::from_str::<JsonStringQueryPeek>(payload) else {
            return Ok(false);
        };
        let (tok_scratch, isolate) = profile.text_tokenizer_scratch_bytes(&parsed.query)?;
        let n_tok = profile.max_emitted_tokens(&parsed.query)?;
        let per_tok = checked_add_bytes(
            checked_mul_bytes(
                checked_add_bytes(parsed.json_path.len(), 10, "JSON query path")?,
                2,
                "JSON query token text",
            )?,
            std::mem::size_of::<Token>().saturating_mul(2),
            "JSON query token",
        )?;
        let tokens_bytes = checked_mul_bytes(n_tok, per_tok, "JSON query tokens")?;
        let val_bytes = checked_mul_bytes(parsed.query.len(), 4, "JSON query value")?;
        let path_bytes = checked_add_bytes(
            checked_mul_bytes(parsed.json_path.len(), 2, "JSON query path")?,
            256,
            "JSON query path",
        )?;
        let emitted_text = checked_add_bytes(tokens_bytes, val_bytes, "JSON query emitted text")?;
        let collection_peak = query_tokens_collection_peak_bytes(n_tok, emitted_text)?;
        let total = checked_add_bytes(
            checked_add_bytes(tok_scratch, collection_peak, "JSON query scratch")?,
            checked_add_bytes(emitted_text, path_bytes, "JSON query scratch")?,
            "JSON query scratch",
        )?;
        reserve_bytes(Some(tok_scratch_res), total)?;
        return Ok(isolate);
    }

    // Legacy `field,type,value;...` format: zero-alloc slice walk.
    let mut total = 0usize;
    let mut total_n_tok = 0usize;
    let mut total_emitted = 0usize;
    let mut isolate = false;
    for triple in query_text.split(';') {
        if triple.is_empty() {
            continue;
        }
        let mut parts = triple.splitn(3, ',');
        let field = parts.next().unwrap_or("");
        let _ty = parts.next().unwrap_or("");
        let value = parts.next().unwrap_or("");
        let (tok_scratch, iso) = profile.text_tokenizer_scratch_bytes(value)?;
        isolate |= iso;
        let n_tok = profile.max_emitted_tokens(value)?;
        total_n_tok = checked_add_bytes(total_n_tok, n_tok, "JSON query triplet token count")?;
        let per_tok = checked_add_bytes(
            checked_mul_bytes(
                checked_add_bytes(field.len(), 10, "JSON triplet field")?,
                2,
                "JSON triplet token text",
            )?,
            std::mem::size_of::<Token>().saturating_mul(2),
            "JSON triplet token",
        )?;
        let tokens_bytes = checked_mul_bytes(n_tok, per_tok, "JSON triplet tokens")?;
        let val_bytes = checked_mul_bytes(value.len(), 4, "JSON triplet value")?;
        let field_bytes = checked_add_bytes(
            checked_mul_bytes(field.len(), 2, "JSON triplet field")?,
            128,
            "JSON triplet field",
        )?;
        let emitted = checked_add_bytes(tokens_bytes, val_bytes, "JSON triplet emitted text")?;
        total_emitted = checked_add_bytes(total_emitted, emitted, "JSON query emitted text")?;
        let triple_total = checked_add_bytes(
            checked_add_bytes(tok_scratch, emitted, "JSON triplet scratch")?,
            field_bytes,
            "JSON triplet scratch",
        )?;
        total = checked_add_bytes(total, triple_total, "JSON query triplets")?;
    }
    let collection_peak = query_tokens_collection_peak_bytes(total_n_tok, total_emitted)?;
    total = checked_add_bytes(total, collection_peak, "JSON query collection peak")?;
    reserve_bytes(Some(tok_scratch_res), total)?;
    Ok(isolate)
}

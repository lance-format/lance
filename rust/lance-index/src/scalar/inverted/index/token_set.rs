// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::inverted::remap_budget;
use std::borrow::Cow;
use std::future::Future;
use std::hash::BuildHasher;

use hashbrown::{DefaultHashBuilder, HashTable};
use tokio::sync::oneshot;

use super::*;
use crate::scalar::lance_format::index_payload_budget;

// at indexing, we use HashMap because we need it to be mutable,
// at searching, we use fst::Map because it's more efficient
#[derive(Debug, Clone)]
pub enum TokenMap {
    HashMap(HashMap<String, u32>),
    Fst(fst::Map<Vec<u8>>),
}

impl Default for TokenMap {
    fn default() -> Self {
        Self::HashMap(HashMap::new())
    }
}

impl DeepSizeOf for TokenMap {
    fn deep_size_of_children(&self, ctx: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::HashMap(map) => map.deep_size_of_children(ctx),
            Self::Fst(map) => map.as_fst().size(),
        }
    }
}

impl TokenMap {
    pub fn len(&self) -> usize {
        match self {
            Self::HashMap(map) => map.len(),
            Self::Fst(map) => map.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn for_each_token(&self, mut visit: impl FnMut(&[u8], u32) -> Result<()>) -> Result<()> {
        match self {
            Self::HashMap(map) => {
                for (token, &token_id) in map {
                    visit(token.as_bytes(), token_id)?;
                }
            }
            Self::Fst(map) => {
                let mut stream = map.stream();
                while let Some((token, token_id)) = stream.next() {
                    visit(token, token_id as u32)?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, DeepSizeOf)]
pub(super) enum TokenBacking {
    Owned(TokenMap),
    Admitted(Arc<AdmittedTokenMap>),
}

pub(super) struct AdmittedTokenMap {
    map: TokenMap,
    _reservation: Box<dyn Send + Sync>,
}

impl std::fmt::Debug for AdmittedTokenMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmittedTokenMap")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl DeepSizeOf for AdmittedTokenMap {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.map.deep_size_of_children(context)
    }
}

impl Default for TokenBacking {
    fn default() -> Self {
        Self::Owned(TokenMap::default())
    }
}

impl TokenBacking {
    fn map(&self) -> &TokenMap {
        match self {
            Self::Owned(map) => map,
            Self::Admitted(map) => &map.map,
        }
    }

    fn into_map(self) -> TokenMap {
        match self {
            Self::Owned(map) => map,
            Self::Admitted(map) => match Arc::try_unwrap(map) {
                Ok(map) => map.map,
                Err(map) => map.map.clone(),
            },
        }
    }
}

// TokenSet is a mapping from tokens to token ids
#[derive(Debug, Clone, Default, DeepSizeOf)]
pub struct TokenSet {
    // token -> token_id
    pub(super) tokens: TokenBacking,
    pub(crate) next_id: u32,
    total_length: usize,
}

struct TokenDictionaryLoadKey(String);

impl CacheKey for TokenDictionaryLoadKey {
    type ValueType = TokenSet;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }

    fn type_name() -> &'static str {
        "lance.scalar.inverted.token-dictionary"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.token-dictionary-load-key", 1)
    }
}

impl TokenSet {
    pub(crate) fn token_map(&self) -> &TokenMap {
        self.tokens.map()
    }

    pub fn into_mut(self) -> Self {
        let tokens = match self.tokens.into_map() {
            TokenMap::HashMap(map) => map,
            TokenMap::Fst(map) => {
                let mut new_map = HashMap::with_capacity(map.len());
                let mut stream = map.into_stream();
                while let Some((token, token_id)) = stream.next() {
                    new_map.insert(String::from_utf8_lossy(token).into_owned(), token_id as u32);
                }

                new_map
            }
        };

        Self {
            tokens: TokenBacking::Owned(TokenMap::HashMap(tokens)),
            next_id: self.next_id,
            total_length: self.total_length,
        }
    }

    pub fn len(&self) -> usize {
        self.token_map().len()
    }

    pub(in crate::scalar::inverted) fn total_token_bytes(&self) -> usize {
        self.total_length
    }

    /// Estimate the uncompressed Arrow `RecordBatch` bytes allocated by
    /// [`Self::to_remapped_batch`] for `format`.
    ///
    /// For `TokenSetFormat::Arrow`, an FST-backed dictionary expands to
    /// `self.total_length` raw UTF-8 bytes plus offsets and token IDs.
    /// Note: like `TokenSet::to_batch` and `decode_arrow_batch`, this tracks
    /// data-proportional batch bytes rather than `fst 0.4.7`'s fixed internal
    /// builder registry constant (which `memory_limit_mb(1)` tests such as
    /// `filtered_covering` rely on not triggering false `Backpressure`).
    pub(crate) fn estimated_remapped_batch_bytes(&self, format: TokenSetFormat) -> usize {
        match format {
            TokenSetFormat::Fst => self.deep_size_of(),
            TokenSetFormat::Arrow => self.total_length.saturating_add(
                self.len()
                    .saturating_mul(std::mem::size_of::<i32>() + std::mem::size_of::<u32>()),
            ),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_batch(self, format: TokenSetFormat) -> Result<RecordBatch> {
        match format {
            TokenSetFormat::Arrow => self.into_arrow_batch(),
            TokenSetFormat::Fst => self.into_fst_batch(),
        }
    }

    fn into_arrow_batch(self) -> Result<RecordBatch> {
        let mut token_builder = StringBuilder::with_capacity(self.len(), self.total_length);
        let mut token_id_builder = UInt32Builder::with_capacity(self.len());

        match self.tokens.into_map() {
            TokenMap::Fst(map) => {
                let mut stream = map.stream();
                while let Some((token, token_id)) = stream.next() {
                    token_builder.append_value(String::from_utf8_lossy(token));
                    token_id_builder.append_value(token_id as u32);
                }
            }
            TokenMap::HashMap(map) => {
                for (token, token_id) in map.into_iter().sorted_unstable() {
                    token_builder.append_value(token);
                    token_id_builder.append_value(token_id);
                }
            }
        }

        arrow_token_batch(token_builder, token_id_builder)
    }

    fn into_fst_batch(mut self) -> Result<RecordBatch> {
        let fst_map = match std::mem::take(&mut self.tokens).into_map() {
            TokenMap::Fst(map) => map,
            TokenMap::HashMap(map) => Self::build_fst_from_map(map)?,
        };
        fst_token_batch(fst_map, self.next_id, self.total_length)
    }

    fn build_fst_from_map(map: HashMap<String, u32>) -> Result<fst::Map<Vec<u8>>> {
        let mut entries: Vec<_> = map.into_iter().collect();
        entries.sort_unstable_by(|(lhs, _), (rhs, _)| lhs.cmp(rhs));
        let mut builder = fst::MapBuilder::memory();
        for (token, token_id) in entries {
            builder
                .insert(&token, token_id as u64)
                .map_err(|e| Error::index(format!("failed to insert token {}: {}", token, e)))?;
        }
        Ok(builder.into_map())
    }
}

/// Conservative construction workspace for `fst 0.4.7`'s `fst::MapBuilder`.
///
/// `fst::MapBuilder::new` allocates a fixed 20,000-cell `Registry` (`~1 MiB`
/// base) and retains transition vectors proportional to active dictionary
/// bytes up to its documented `~20 MiB` upper bound.
pub(in crate::scalar::inverted) fn fst_builder_workspace_bytes(
    token_count: usize,
    estimated_token_bytes: usize,
) -> usize {
    if token_count == 0 {
        return 0;
    }
    let base = 1usize << 20;
    let dynamic = estimated_token_bytes.saturating_mul(48).min(19usize << 20);
    base.saturating_add(dynamic)
}

/// Shared dictionary memory budget enforced while opening an `InvertedIndex`
/// under a cgroup memory limit (or test override) so multi-partition dictionary
/// decoding cannot OOM before remap/merge admission begins.
pub(in crate::scalar::inverted) struct DictionaryOpenBudget {
    limit_bytes: usize,
    remap: bool,
    parallel_open: AtomicBool,
    accounted_bytes: std::sync::Mutex<usize>,
}

pub(super) struct DictionaryOpenReservation {
    budget: Arc<DictionaryOpenBudget>,
    reserved: usize,
}

impl DictionaryOpenBudget {
    pub(in crate::scalar::inverted) fn new(limit_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            limit_bytes,
            remap: remap_budget::active(),
            parallel_open: AtomicBool::new(false),
            accounted_bytes: std::sync::Mutex::new(0),
        })
    }

    pub(super) fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    pub(super) fn set_parallel_open(&self, concurrency: usize) {
        self.parallel_open.store(concurrency > 1, Ordering::Relaxed);
    }

    fn refusal(&self, message: impl Into<String>, individual_bytes: Option<usize>) -> Error {
        let serial_open_retry = self.parallel_open.load(Ordering::Relaxed)
            && individual_bytes.is_some_and(|bytes| bytes <= self.limit_bytes);
        remap_budget::scoped_refusal(message, self.remap, serial_open_retry)
    }

    pub(super) fn try_reserve(self: &Arc<Self>, bytes: usize) -> Result<DictionaryOpenReservation> {
        let mut accounted = self
            .accounted_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let next = accounted.saturating_add(bytes);
        if next > self.limit_bytes {
            return Err(self.refusal(
                format!(
                    "FTS index open dictionary allocation requires ~{next} bytes \
                 (resident={}, incoming={bytes}), exceeding strict dictionary budget \
                 of {} bytes",
                    *accounted, self.limit_bytes
                ),
                Some(bytes),
            ));
        }
        *accounted = next;
        Ok(DictionaryOpenReservation {
            budget: self.clone(),
            reserved: bytes,
        })
    }
}

impl DictionaryOpenReservation {
    /// Atomically grow this live reservation to at least `target_bytes` and
    /// hold the increased total until decode completes or drops, preventing
    /// concurrent partition decoders from oversubscribing the shared budget.
    pub(super) fn expand_to(&mut self, target_bytes: usize) -> Result<()> {
        if target_bytes <= self.reserved {
            return Ok(());
        }
        let delta = target_bytes - self.reserved;
        let mut accounted = self
            .budget
            .accounted_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let next = accounted.saturating_add(delta);
        if next > self.budget.limit_bytes {
            return Err(self.budget.refusal(
                format!(
                    "FTS index open decoded dictionary batch requires ~{next} bytes \
                     (reserved={}, delta={delta}), exceeding strict dictionary budget \
                     of {} bytes",
                    *accounted, self.budget.limit_bytes
                ),
                Some(target_bytes),
            ));
        }
        *accounted = next;
        self.reserved = target_bytes;
        Ok(())
    }

    /// Replace the transient decode reservation with the actual resident
    /// `deep_size_of()` of the decoded dictionary. Fails closed with
    /// `Error::Backpressure` if actual resident memory exceeds the budget.
    pub(super) fn commit(mut self, actual_resident_bytes: usize) -> Result<()> {
        let mut accounted = self
            .budget
            .accounted_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let base = accounted.saturating_sub(self.reserved);
        let next = base.saturating_add(actual_resident_bytes);
        if next > self.budget.limit_bytes {
            *accounted = base;
            self.reserved = 0;
            return Err(self.budget.refusal(
                format!(
                    "FTS index open resident dictionaries require {next} bytes \
                 (prior={base}, current={actual_resident_bytes}), exceeding strict \
                 dictionary budget of {} bytes",
                    self.budget.limit_bytes
                ),
                Some(actual_resident_bytes),
            ));
        }
        *accounted = next;
        self.reserved = 0;
        Ok(())
    }
}

impl Drop for DictionaryOpenReservation {
    fn drop(&mut self) {
        if self.reserved > 0 {
            let mut accounted = self
                .budget
                .accounted_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *accounted = accounted.saturating_sub(self.reserved);
            self.reserved = 0;
        }
    }
}

/// `std::io::Write` sink for `fst::MapBuilder` that aborts with
/// `ErrorKind::OutOfMemory` as soon as the serialized FST would exceed
/// `max_bytes`, capping both logical length and `Vec` growth capacity.
struct BoundedFstWriter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl BoundedFstWriter {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_bytes,
        }
    }
}

impl std::io::Write for BoundedFstWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let next = self.buf.len().saturating_add(data.len());
        if next > self.max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!(
                    "remapped FST output ({next} bytes) exceeds strict memory budget ({} bytes)",
                    self.max_bytes
                ),
            ));
        }
        if next > self.buf.capacity() {
            let target = next
                .max(self.buf.capacity().saturating_mul(2))
                .min(self.max_bytes);
            self.buf
                .reserve_exact(target.saturating_sub(self.buf.len()));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn map_fst_build_error(context: &str, err: fst::Error) -> Error {
    match err {
        fst::Error::Io(io_err) if io_err.kind() == std::io::ErrorKind::OutOfMemory => {
            remap_budget::refusal(io_err.to_string())
        }
        other => Error::index(format!("{context}: {other}")),
    }
}

impl TokenSet {
    pub async fn load(reader: Arc<dyn IndexReader>, format: TokenSetFormat) -> Result<Self> {
        let batch = reader.read_range(0..reader.num_rows(), None).await?;
        Self::decode_batch(batch, format).await
    }

    pub(in crate::scalar::inverted) async fn load_with_budget(
        reader: Arc<dyn IndexReader>,
        format: TokenSetFormat,
        dict_budget: Option<&Arc<DictionaryOpenBudget>>,
        uncompressed_bound: Option<Option<u64>>,
    ) -> Result<Self> {
        let Some(budget) = dict_budget else {
            return Self::load(reader, format).await;
        };
        let file_bytes = reader.file_size_bytes();
        let exact_fst_bytes = if format == TokenSetFormat::Fst && reader.num_rows() == 1 {
            match reader
                .try_prepare_binary_value(TOKEN_FST_BYTES_COL, 0)
                .await
            {
                Ok(Some(value)) => Some(value.len()),
                Ok(None) | Err(_) => None,
            }
        } else {
            None
        };
        let est_uncompressed = if reader.num_rows() == 0 {
            0
        } else if let Some(exact) = exact_fst_bytes {
            match uncompressed_bound {
                Some(Some(bound)) => exact.max(bound),
                _ => exact,
            }
        } else if let Some(Some(bound)) = uncompressed_bound {
            file_bytes.map_or(bound, |f| f.max(bound))
        } else {
            return Err(budget.refusal(
                "FTS index open dictionary uncompressed size unavailable under strict dictionary budget",
                None,
            ));
        };
        let est_uncompressed_usize = usize::try_from(est_uncompressed).unwrap_or(usize::MAX);
        let preflight_fst_workspace = if format == TokenSetFormat::Arrow {
            fst_builder_workspace_bytes(reader.num_rows(), est_uncompressed_usize)
        } else {
            0
        };
        let transient_peak = est_uncompressed_usize
            .saturating_mul(2)
            .saturating_add(preflight_fst_workspace);
        let mut reservation = budget.try_reserve(transient_peak)?;
        let batch = reader.read_range(0..reader.num_rows(), None).await?;
        let batch_bytes = batch.get_array_memory_size();
        let decode_fst_workspace = if format == TokenSetFormat::Arrow {
            fst_builder_workspace_bytes(batch.num_rows(), batch_bytes)
        } else {
            0
        };
        let batch_peak = batch_bytes
            .saturating_mul(2)
            .saturating_add(decode_fst_workspace);
        reservation.expand_to(batch_peak)?;
        let tokens = Self::decode_batch(batch, format).await?;
        reservation.commit(tokens.deep_size_of())?;
        Ok(tokens)
    }

    pub(in crate::scalar::inverted) async fn decode_batch(
        batch: RecordBatch,
        format: TokenSetFormat,
    ) -> Result<Self> {
        match format {
            TokenSetFormat::Arrow => Self::decode_arrow_batch(batch).await,
            TokenSetFormat::Fst => Self::decode_fst_batch(batch),
        }
    }

    /// Account for reading and decoding a partition dictionary. The parent
    /// index still owns the returned dictionary and publishes the cache entry.
    #[cfg(test)]
    pub(super) async fn load_partition_dictionary(
        index_cache: &LanceCache,
        store: &dyn IndexStore,
        token_path: &str,
        format: TokenSetFormat,
    ) -> Result<Arc<Self>> {
        Self::load_partition_dictionary_with_budget(index_cache, store, token_path, format, None)
            .await
    }

    /// Account for reading and decoding a partition dictionary, optionally
    /// enforcing a shared `dict_budget` across partitions before and after
    /// decoding.
    pub(super) async fn load_partition_dictionary_with_budget(
        index_cache: &LanceCache,
        store: &dyn IndexStore,
        token_path: &str,
        format: TokenSetFormat,
        dict_budget: Option<&Arc<DictionaryOpenBudget>>,
    ) -> Result<Arc<Self>> {
        let reader = store.open_index_file(token_path).await?;
        if let Some(budget) = index_payload_budget(store) {
            if format != TokenSetFormat::Fst || reader.num_rows() != 1 {
                return Err(remap_budget::refusal(
                    "the admitted dictionary must use the one-row FST layout",
                ));
            }
            // The request owns the FST and its lease. The shared dictionary
            // cache cannot carry that lease into a different request.
            return Ok(Arc::new(Self::load_admitted_fst(reader, budget).await?));
        }
        let key = TokenDictionaryLoadKey(token_path.to_owned());
        let file_bytes = reader.file_size_bytes();
        // A one-row FST file can expose its logical value length using bounded
        // metadata reads. Zero-capacity caches (such as maintenance no_cache)
        // skip the sizing read unless a strict dictionary budget is active.
        let exact_fst_bytes = if format == TokenSetFormat::Fst
            && (dict_budget.is_some() || index_cache.capacity_bytes() != Some(0))
            && reader.num_rows() == 1
        {
            match reader
                .try_prepare_binary_value(TOKEN_FST_BYTES_COL, 0)
                .await
            {
                Ok(Some(value)) => Some(value.len()),
                Ok(None) | Err(_) => None,
            }
        } else {
            None
        };
        let payload_bytes = exact_fst_bytes.or(file_bytes);
        // Cache admission keeps the exact 2x payload estimate expected by
        // `LanceCache` sizing tests; strict dictionary open budgeting
        // requires a reliable decoded upper bound (exact FST value length or
        // bounded page-metadata uncompressed size) before calling `read_range`.
        let cache_estimated_bytes = payload_bytes
            .and_then(|bytes| usize::try_from(bytes).ok())
            .and_then(|bytes| bytes.checked_mul(2));
        let reservation = match dict_budget {
            Some(budget) => {
                let meta_uncompressed =
                    crate::scalar::lance_format::opened_index_file_uncompressed_bound_bytes(
                        store, token_path,
                    );
                let preflight_base = if reader.num_rows() == 0 {
                    0
                } else if let Some(exact) = exact_fst_bytes {
                    match meta_uncompressed {
                        Some(Some(bound)) => exact.max(bound),
                        _ => exact,
                    }
                } else if let Some(Some(bound)) = meta_uncompressed {
                    file_bytes.map_or(bound, |f| f.max(bound))
                } else {
                    return Err(budget.refusal(
                        "FTS index open dictionary uncompressed size unavailable under strict dictionary budget",
                        None,
                    ));
                };
                let preflight_usize = usize::try_from(preflight_base).unwrap_or(usize::MAX);
                let preflight_fst_workspace = if format == TokenSetFormat::Arrow {
                    fst_builder_workspace_bytes(reader.num_rows(), preflight_usize)
                } else {
                    0
                };
                let reserve_bytes = preflight_usize
                    .saturating_mul(2)
                    .saturating_add(preflight_fst_workspace);
                Some(Arc::new(std::sync::Mutex::new(Some(
                    budget.try_reserve(reserve_bytes)?,
                ))))
            }
            None => None,
        };
        let reservation_for_decode = reservation.clone();
        let tokens = finish_started_dictionary_load(
            index_cache.clone(),
            key,
            cache_estimated_bytes,
            async move { reader.read_range(0..reader.num_rows(), None).await },
            move |batch| async move {
                if let Some(res_slot) = &reservation_for_decode {
                    let batch_bytes = batch.get_array_memory_size();
                    let decode_fst_workspace = if format == TokenSetFormat::Arrow {
                        fst_builder_workspace_bytes(batch.num_rows(), batch_bytes)
                    } else {
                        0
                    };
                    let batch_peak = batch_bytes
                        .saturating_mul(2)
                        .saturating_add(decode_fst_workspace);
                    if let Some(res) = res_slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                        res.expand_to(batch_peak)?;
                    }
                }
                match format {
                    TokenSetFormat::Arrow => Self::decode_arrow_batch(batch).await,
                    TokenSetFormat::Fst => Self::decode_fst_batch(batch),
                }
            },
        )
        .await?;
        if let Some(res_slot) = reservation
            && let Some(res) = res_slot.lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            res.commit(tokens.deep_size_of())?;
        }
        Ok(tokens)
    }

    async fn decode_arrow_batch(batch: RecordBatch) -> Result<Self> {
        let (tokens, next_id, total_length) = spawn_blocking(move || {
            let mut next_id = 0;
            let mut total_length = 0;
            let mut tokens = fst::MapBuilder::memory();

            let token_col = batch[TOKEN_COL].as_string::<i32>();
            let token_id_col = batch[TOKEN_ID_COL].as_primitive::<datatypes::UInt32Type>();

            let mut entries = Vec::with_capacity(batch.num_rows());
            for (token, &token_id) in token_col.iter().zip(token_id_col.values().iter()) {
                let token =
                    token.ok_or(Error::index("found null token in token set".to_owned()))?;
                next_id = next_id.max(token_id + 1);
                total_length += token.len();
                entries.push((token, token_id));
            }
            // The FST needs its keys in order. Lance 0.15 and 0.16 wrote the
            // legacy token file in hash map order, so sort what is not sorted.
            if !entries.is_sorted_by(|(lhs, _), (rhs, _)| lhs <= rhs) {
                entries.sort_unstable_by_key(|&(token, _)| token);
            }
            for (token, token_id) in entries {
                tokens.insert(token, token_id as u64).map_err(|e| {
                    Error::index(format!("failed to insert token {}: {}", token, e))
                })?;
            }

            Ok::<_, Error>((tokens.into_map(), next_id, total_length))
        })
        .await
        .map_err(|err| Error::execution(format!("failed to spawn blocking task: {}", err)))??;

        Ok(Self {
            tokens: TokenBacking::Owned(TokenMap::Fst(tokens)),
            next_id,
            total_length,
        })
    }

    async fn load_admitted_fst(
        reader: Arc<dyn IndexReader>,
        budget: &dyn lance_io::scheduler::PayloadReadBudget,
    ) -> Result<Self> {
        let lengths = reader
            .read_range(0..1, Some(&[TOKEN_TOTAL_LENGTH_COL]))
            .await?;
        let total_length = Self::decode_total_length(&lengths)?;
        drop(lengths);
        let reserve_fst = |len: u64| {
            let bytes = len
                .checked_add(
                    (std::mem::size_of::<AdmittedTokenMap>() + 2 * std::mem::size_of::<usize>())
                        as u64,
                )
                .ok_or_else(|| remap_budget::refusal("FST dictionary allocation bound overflow"))?;
            budget.reserve(bytes)
        };
        let (map, reservation) = if let Some(value) = reader
            .try_prepare_binary_value(TOKEN_FST_BYTES_COL, 0)
            .await?
        {
            let reservation = reserve_fst(value.len())?;
            let slices = value.read_slices(&[0..value.len()]).await?;
            let [payload] = slices.as_slice() else {
                return Err(Error::internal("expected one FST dictionary payload"));
            };
            (Self::parse_fst(payload)?, reservation)
        } else {
            // The stock writer can store one FST as a constant binary page.
            // The scoped reader admits supported flat binary codecs before decoding.
            let batch = reader
                .read_range(0..1, Some(&[TOKEN_FST_BYTES_COL]))
                .await?;
            let payload = batch[TOKEN_FST_BYTES_COL].as_binary::<i64>().value(0);
            let reservation = reserve_fst(payload.len() as u64)?;
            (Self::parse_fst(payload)?, reservation)
        };
        let next_id = map.len() as u32;
        Ok(Self {
            next_id,
            total_length,
            tokens: TokenBacking::Admitted(Arc::new(AdmittedTokenMap {
                map: TokenMap::Fst(map),
                _reservation: reservation,
            })),
        })
    }

    fn parse_fst(bytes: &[u8]) -> Result<fst::Map<Vec<u8>>> {
        fst::Map::new(bytes.to_vec())
            .map_err(|error| Error::index(format!("failed to load fst tokens: {error}")))
    }

    fn decode_total_length(batch: &RecordBatch) -> Result<usize> {
        let length = batch[TOKEN_TOTAL_LENGTH_COL]
            .as_primitive::<datatypes::UInt64Type>()
            .values()
            .first()
            .copied()
            .ok_or_else(|| Error::index("token total length column is empty"))?;
        usize::try_from(length)
            .map_err(|_| Error::index(format!("token total length {length} overflows usize")))
    }

    fn decode_fst_batch(batch: RecordBatch) -> Result<Self> {
        if batch.num_rows() == 0 {
            return Err(Error::index("token set batch is empty".to_owned()));
        }

        let fst_col = batch[TOKEN_FST_BYTES_COL].as_binary::<i64>();
        let map = Self::parse_fst(fst_col.value(0))?;

        // Token ids are dense `[0, len)`, so `next_id` must equal the token count. Recompute
        // it instead of trusting the persisted value, which writers before #7115 could leave
        // stale. Mirrors `load_arrow`.
        let next_id = map.len() as u32;

        Ok(Self {
            tokens: TokenBacking::Owned(TokenMap::Fst(map)),
            next_id,
            total_length: Self::decode_total_length(&batch)?,
        })
    }

    pub fn add(&mut self, token: String) -> u32 {
        let next_id = self.next_id();
        let len = token.len();
        let token_id = match &mut self.tokens {
            TokenBacking::Owned(TokenMap::HashMap(map)) => *map.entry(token).or_insert(next_id),
            _ => unreachable!("tokens must be HashMap while indexing"),
        };

        // add token if it doesn't exist
        if token_id == next_id {
            self.next_id += 1;
            self.total_length += len;
        }

        token_id
    }

    pub fn get(&self, token: &str) -> Option<u32> {
        match self.token_map() {
            TokenMap::HashMap(map) => map.get(token).copied(),
            TokenMap::Fst(map) => map.get(token).map(|id| id as u32),
        }
    }

    /// [`Self::get`] for many `(dictionary, token)` pairs, returning results
    /// in input order.
    ///
    /// An FST walk is a chain of dependent reads, and the dictionaries of a
    /// many-partition index far exceed the CPU caches, so resolving one pair
    /// at a time waits on one cache miss at a time. Advancing several
    /// independent walks in rotation, and prefetching each walk's next node,
    /// overlaps those misses.
    pub(super) fn get_many(lookups: &[(&Self, &str)]) -> Vec<Option<u32>> {
        const MAX_WALKS: usize = 16;

        struct Walk<'a> {
            lookup: usize,
            fst: &'a fst::raw::Fst<Vec<u8>>,
            key: &'a [u8],
            depth: usize,
            addr: fst::raw::CompiledAddr,
            output: fst::raw::Output,
        }

        let mut results = vec![None; lookups.len()];
        let mut walks = Vec::with_capacity(MAX_WALKS.min(lookups.len()));
        let mut next_lookup = 0;
        loop {
            while walks.len() < MAX_WALKS && next_lookup < lookups.len() {
                let (dictionary, token) = lookups[next_lookup];
                match dictionary.token_map() {
                    TokenMap::HashMap(map) => results[next_lookup] = map.get(token).copied(),
                    TokenMap::Fst(map) => {
                        let fst = map.as_fst();
                        walks.push(Walk {
                            lookup: next_lookup,
                            fst,
                            key: token.as_bytes(),
                            depth: 0,
                            addr: fst.root().addr(),
                            output: fst::raw::Output::zero(),
                        });
                    }
                }
                next_lookup += 1;
            }
            if walks.is_empty() {
                return results;
            }

            // Mirrors `fst::raw::Fst::get`, one node per walk per round.
            let mut walk_index = 0;
            while walk_index < walks.len() {
                let walk = &mut walks[walk_index];
                let node = walk.fst.node(walk.addr);
                let finished = match walk.key.get(walk.depth) {
                    None => Some(
                        node.is_final()
                            .then(|| walk.output.cat(node.final_output()).value() as u32),
                    ),
                    Some(&byte) => match node.find_input(byte) {
                        None => Some(None),
                        Some(transition_index) => {
                            let transition = node.transition(transition_index);
                            walk.output = walk.output.cat(transition.out);
                            walk.addr = transition.addr;
                            walk.depth += 1;
                            prefetch_fst_node(walk.fst.as_bytes(), transition.addr);
                            None
                        }
                    },
                };
                if let Some(token_id) = finished {
                    results[walk.lookup] = token_id;
                    walks.swap_remove(walk_index);
                } else {
                    walk_index += 1;
                }
            }
        }
    }

    // the `removed_token_ids` must be sorted
    pub fn remap(&mut self, removed_token_ids: &[u32]) {
        if removed_token_ids.is_empty() {
            return;
        }

        let mut map = match std::mem::take(&mut self.tokens).into_map() {
            TokenMap::HashMap(map) => map,
            TokenMap::Fst(map) => {
                let mut new_map = HashMap::with_capacity(map.len());
                let mut stream = map.into_stream();
                while let Some((token, token_id)) = stream.next() {
                    new_map.insert(String::from_utf8_lossy(token).into_owned(), token_id as u32);
                }

                new_map
            }
        };

        let mut retained_length = 0;
        map.retain(
            |token, token_id| match removed_token_ids.binary_search(token_id) {
                Ok(_) => false,
                Err(index) => {
                    *token_id -= index as u32;
                    retained_length += token.len();
                    true
                }
            },
        );

        self.tokens = TokenBacking::Owned(TokenMap::HashMap(map));

        // The retain above compacts the surviving token ids into a dense `[0, len)`
        // range, so `next_id` (handed to the next new token) must follow them down.
        // `total_length` likewise must drop the removed tokens' bytes; it is persisted
        // and feeds memory accounting, so a stale value drifts across remap/merge cycles.
        self.next_id = self.len() as u32;
        self.total_length = retained_length;
    }

    pub fn next_id(&self) -> u32 {
        self.next_id
    }

    /// Build an empty token batch for an all-deleted partition without reading
    /// or constructing any dictionary structures.
    pub(crate) fn empty_batch(format: TokenSetFormat) -> Result<RecordBatch> {
        /// Canonical serialized bytes for an empty `fst` v3 `Map`
        /// (`version = 3`, `type = 0`, 3-byte empty `StateAnyTrans` root at
        /// offset 18, `len = 0`, `root_addr = 18`, masked Castagnoli CRC32C).
        /// Avoids `fst::Map::default()`, which allocates a 20,000-cell
        /// (~960 KiB) builder registry just to emit an empty transducer.
        const EMPTY_FST_V3_BYTES: [u8; 39] = [
            3, 0, 0, 0, 0, 0, 0, 0, // version = 3
            0, 0, 0, 0, 0, 0, 0, 0, // type = 0
            0, 0, 0, // empty StateAnyTrans root node at offset 18
            0, 0, 0, 0, 0, 0, 0, 0, // len = 0
            18, 0, 0, 0, 0, 0, 0, 0, // root_addr = 18
            0x54, 0x6b, 0x2d, 0x0f, // masked CRC32C
        ];
        match format {
            TokenSetFormat::Arrow => arrow_token_batch(StringBuilder::new(), UInt32Builder::new()),
            TokenSetFormat::Fst => {
                let map = fst::Map::new(EMPTY_FST_V3_BYTES.to_vec())
                    .unwrap_or_else(|_| fst::Map::default());
                fst_token_batch(map, 0, 0)
            }
        }
    }

    /// Stream this `TokenSet` directly into a remapped Arrow or FST
    /// `RecordBatch` without building a `HashMap` or `TokenDictionary` or
    /// re-sorting already-lexicographical FST keys.
    ///
    /// `removed_token_ids` must be strictly increasing (sorted and
    /// deduplicated).
    pub(crate) fn remapped_rank_scratch_bytes(removed_len: usize, num_tokens: usize) -> usize {
        if removed_len <= 64 {
            0
        } else {
            let num_words = num_tokens.div_ceil(64);
            num_words.saturating_mul(std::mem::size_of::<u64>() + std::mem::size_of::<u32>())
        }
    }

    #[cfg(test)]
    pub(crate) fn to_remapped_batch(
        &self,
        removed_token_ids: &[u32],
        format: TokenSetFormat,
    ) -> Result<RecordBatch> {
        self.to_remapped_batch_with_budget(removed_token_ids, format, None)
    }

    pub(crate) fn to_remapped_batch_with_budget(
        &self,
        removed_token_ids: &[u32],
        format: TokenSetFormat,
        max_output_bytes: Option<usize>,
    ) -> Result<RecordBatch> {
        let orig_count = self.len();
        for pair in removed_token_ids.windows(2) {
            if pair[0] >= pair[1] {
                return Err(Error::index(format!(
                    "removed_token_ids must be strictly ascending, got {} followed by {}",
                    pair[0], pair[1]
                )));
            }
        }
        if let Some(&last) = removed_token_ids.last()
            && (last as usize) >= orig_count
        {
            return Err(Error::index(format!(
                "removed token id {last} out of range for token set of size {orig_count}"
            )));
        }

        let retained_count = orig_count - removed_token_ids.len();
        if retained_count == 0 {
            return Self::empty_batch(format);
        }
        if let Some(0) = max_output_bytes {
            return Err(remap_budget::refusal(
                "remapped token batch has zero remaining strict memory budget",
            ));
        }

        let rank = RemovedTokenRank::new(removed_token_ids, orig_count);

        match self.token_map() {
            TokenMap::Fst(map) => match format {
                TokenSetFormat::Fst => {
                    if removed_token_ids.is_empty() {
                        let bytes = map.as_fst().as_bytes();
                        if let Some(limit) = max_output_bytes
                            && bytes.len() > limit
                        {
                            return Err(remap_budget::refusal(format!(
                                "remapped FST output ({} bytes) exceeds strict memory budget ({limit} bytes)",
                                bytes.len()
                            )));
                        }
                        return fst_bytes_token_batch(bytes, self.next_id, self.total_length);
                    }
                    let mut stream = map.stream();
                    let mut retained = 0usize;
                    let mut retained_length = 0usize;
                    let bytes = if let Some(limit) = max_output_bytes {
                        let mut builder = fst::MapBuilder::new(BoundedFstWriter::new(limit))
                            .map_err(|e| map_fst_build_error("failed to create FST builder", e))?;
                        while let Some((token_bytes, token_id)) = stream.next() {
                            let token_id = u32::try_from(token_id).map_err(|_| {
                                Error::index(format!("token id {token_id} exceeds u32 range"))
                            })?;
                            if (token_id as usize) >= orig_count {
                                return Err(Error::index(format!(
                                    "token id {token_id} out of range for token set of size {orig_count}"
                                )));
                            }
                            if let Some(new_id) = rank.remap(token_id) {
                                let token = std::str::from_utf8(token_bytes).map_err(|err| {
                                    Error::index(format!(
                                        "token {token_bytes:?} is not valid UTF-8: {err}"
                                    ))
                                })?;
                                if (new_id as usize) >= retained_count {
                                    return Err(Error::index(format!(
                                        "remapped token id {new_id} out of dense range 0..{retained_count}"
                                    )));
                                }
                                builder
                                    .insert(token.as_bytes(), new_id as u64)
                                    .map_err(|e| {
                                        map_fst_build_error(
                                            &format!("failed to insert token {token}"),
                                            e,
                                        )
                                    })?;
                                retained += 1;
                                retained_length += token.len();
                            }
                        }
                        builder
                            .into_inner()
                            .map_err(|e| map_fst_build_error("failed to finish remapped FST", e))?
                            .buf
                    } else {
                        let mut builder = fst::MapBuilder::memory();
                        while let Some((token_bytes, token_id)) = stream.next() {
                            let token_id = u32::try_from(token_id).map_err(|_| {
                                Error::index(format!("token id {token_id} exceeds u32 range"))
                            })?;
                            if (token_id as usize) >= orig_count {
                                return Err(Error::index(format!(
                                    "token id {token_id} out of range for token set of size {orig_count}"
                                )));
                            }
                            if let Some(new_id) = rank.remap(token_id) {
                                let token = std::str::from_utf8(token_bytes).map_err(|err| {
                                    Error::index(format!(
                                        "token {token_bytes:?} is not valid UTF-8: {err}"
                                    ))
                                })?;
                                if (new_id as usize) >= retained_count {
                                    return Err(Error::index(format!(
                                        "remapped token id {new_id} out of dense range 0..{retained_count}"
                                    )));
                                }
                                builder
                                    .insert(token.as_bytes(), new_id as u64)
                                    .map_err(|e| {
                                        Error::index(format!("failed to insert token {token}: {e}"))
                                    })?;
                                retained += 1;
                                retained_length += token.len();
                            }
                        }
                        builder.into_map().into_fst().into_inner()
                    };
                    if retained != retained_count {
                        return Err(Error::index(format!(
                            "remapped FST token count mismatch: expected {retained_count}, got {retained}"
                        )));
                    }
                    fst_owned_bytes_token_batch(bytes, retained_count as u32, retained_length)
                }
                TokenSetFormat::Arrow => {
                    let fixed_overhead = retained_count
                        .saturating_mul(std::mem::size_of::<i32>() + std::mem::size_of::<u32>());
                    if let Some(limit) = max_output_bytes
                        && fixed_overhead > limit
                    {
                        return Err(remap_budget::refusal(format!(
                            "remapped Arrow token batch overhead ({fixed_overhead} bytes) exceeds strict memory budget ({limit} bytes)"
                        )));
                    }
                    let data_cap = match max_output_bytes {
                        Some(limit) => self.total_length.min(limit.saturating_sub(fixed_overhead)),
                        None => self.total_length,
                    };
                    let mut token_builder = StringBuilder::with_capacity(retained_count, data_cap);
                    let mut token_id_builder = UInt32Builder::with_capacity(retained_count);
                    let mut stream = map.stream();
                    let mut retained = 0usize;
                    let mut retained_bytes = fixed_overhead;
                    while let Some((token_bytes, token_id)) = stream.next() {
                        let token_id = u32::try_from(token_id).map_err(|_| {
                            Error::index(format!("token id {token_id} exceeds u32 range"))
                        })?;
                        if (token_id as usize) >= orig_count {
                            return Err(Error::index(format!(
                                "token id {token_id} out of range for token set of size {orig_count}"
                            )));
                        }
                        if let Some(new_id) = rank.remap(token_id) {
                            let token = std::str::from_utf8(token_bytes).map_err(|err| {
                                Error::index(format!(
                                    "token {token_bytes:?} is not valid UTF-8: {err}"
                                ))
                            })?;
                            if (new_id as usize) >= retained_count {
                                return Err(Error::index(format!(
                                    "remapped token id {new_id} out of dense range 0..{retained_count}"
                                )));
                            }
                            retained_bytes = retained_bytes.saturating_add(token.len());
                            if let Some(limit) = max_output_bytes
                                && retained_bytes > limit
                            {
                                return Err(remap_budget::refusal(format!(
                                    "remapped Arrow token batch ({retained_bytes} bytes) exceeds strict memory budget ({limit} bytes)"
                                )));
                            }
                            token_builder.append_value(token);
                            token_id_builder.append_value(new_id);
                            retained += 1;
                        }
                    }
                    if retained != retained_count {
                        return Err(Error::index(format!(
                            "remapped Arrow token count mismatch: expected {retained_count}, got {retained}"
                        )));
                    }
                    arrow_token_batch(token_builder, token_id_builder)
                }
            },
            TokenMap::HashMap(map) => {
                let mut entries: Vec<(&str, u32)> = Vec::with_capacity(retained_count);
                let mut retained_length = 0usize;
                for (token, &token_id) in map {
                    if (token_id as usize) >= orig_count {
                        return Err(Error::index(format!(
                            "token id {token_id} out of range for token set of size {orig_count}"
                        )));
                    }
                    if let Some(new_id) = rank.remap(token_id) {
                        if (new_id as usize) >= retained_count {
                            return Err(Error::index(format!(
                                "remapped token id {new_id} out of dense range 0..{retained_count}"
                            )));
                        }
                        entries.push((token.as_str(), new_id));
                        retained_length += token.len();
                    }
                }
                if entries.len() != retained_count {
                    return Err(Error::index(format!(
                        "remapped HashMap token count mismatch: expected {retained_count}, got {}",
                        entries.len()
                    )));
                }
                entries.sort_unstable_by_key(|(lhs, _)| *lhs);
                match format {
                    TokenSetFormat::Fst => {
                        let bytes = if let Some(limit) = max_output_bytes {
                            let mut builder = fst::MapBuilder::new(BoundedFstWriter::new(limit))
                                .map_err(|e| {
                                    map_fst_build_error("failed to create FST builder", e)
                                })?;
                            for (token, new_id) in entries {
                                builder
                                    .insert(token.as_bytes(), new_id as u64)
                                    .map_err(|e| {
                                        map_fst_build_error(
                                            &format!("failed to insert token {token}"),
                                            e,
                                        )
                                    })?;
                            }
                            builder
                                .into_inner()
                                .map_err(|e| {
                                    map_fst_build_error("failed to finish remapped FST", e)
                                })?
                                .buf
                        } else {
                            let mut builder = fst::MapBuilder::memory();
                            for (token, new_id) in entries {
                                builder
                                    .insert(token.as_bytes(), new_id as u64)
                                    .map_err(|e| {
                                        Error::index(format!("failed to insert token {token}: {e}"))
                                    })?;
                            }
                            builder.into_map().into_fst().into_inner()
                        };
                        fst_owned_bytes_token_batch(bytes, retained_count as u32, retained_length)
                    }
                    TokenSetFormat::Arrow => {
                        let arrow_bytes =
                            retained_length.saturating_add(retained_count.saturating_mul(
                                std::mem::size_of::<i32>() + std::mem::size_of::<u32>(),
                            ));
                        if let Some(limit) = max_output_bytes
                            && arrow_bytes > limit
                        {
                            return Err(remap_budget::refusal(format!(
                                "remapped Arrow token batch ({arrow_bytes} bytes) exceeds strict memory budget ({limit} bytes)"
                            )));
                        }
                        let mut token_builder =
                            StringBuilder::with_capacity(retained_count, retained_length);
                        let mut token_id_builder = UInt32Builder::with_capacity(retained_count);
                        for (token, new_id) in entries {
                            token_builder.append_value(token);
                            token_id_builder.append_value(new_id);
                        }
                        arrow_token_batch(token_builder, token_id_builder)
                    }
                }
            }
        }
    }
}

/// O(1) membership and rank lookup over sorted removed token IDs.
enum RemovedTokenRank<'a> {
    Empty,
    BinarySearch(&'a [u32]),
    BitRank {
        words: Vec<u64>,
        prefix_counts: Vec<u32>,
    },
}

impl<'a> RemovedTokenRank<'a> {
    fn new(removed: &'a [u32], num_tokens: usize) -> Self {
        if removed.is_empty() {
            Self::Empty
        } else if removed.len() <= 64 {
            Self::BinarySearch(removed)
        } else {
            let num_words = num_tokens.div_ceil(64);
            let mut words = vec![0u64; num_words];
            for &id in removed {
                let idx = id as usize;
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
            let mut prefix_counts = Vec::with_capacity(num_words);
            let mut acc = 0u32;
            for &word in &words {
                prefix_counts.push(acc);
                acc += word.count_ones();
            }
            Self::BitRank {
                words,
                prefix_counts,
            }
        }
    }

    #[inline]
    fn remap(&self, token_id: u32) -> Option<u32> {
        match self {
            Self::Empty => Some(token_id),
            Self::BinarySearch(removed) => match removed.binary_search(&token_id) {
                Ok(_) => None,
                Err(idx) => Some(token_id - idx as u32),
            },
            Self::BitRank {
                words,
                prefix_counts,
            } => {
                let idx = token_id as usize;
                let word_idx = idx >> 6;
                let bit = idx & 63;
                let word = words[word_idx];
                if (word & (1u64 << bit)) != 0 {
                    return None;
                }
                let mask = (1u64 << bit) - 1;
                let removed_before = prefix_counts[word_idx] + (word & mask).count_ones();
                Some(token_id - removed_before)
            }
        }
    }
}

fn arrow_token_batch(
    mut token_builder: StringBuilder,
    mut token_id_builder: UInt32Builder,
) -> Result<RecordBatch> {
    let schema = arrow_schema::Schema::new(vec![
        arrow_schema::Field::new(TOKEN_COL, DataType::Utf8, false),
        arrow_schema::Field::new(TOKEN_ID_COL, DataType::UInt32, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(token_builder.finish()) as ArrayRef,
            Arc::new(token_id_builder.finish()) as ArrayRef,
        ],
    )?;
    Ok(batch)
}

fn fst_token_batch(
    fst_map: fst::Map<Vec<u8>>,
    next_id: u32,
    total_length: usize,
) -> Result<RecordBatch> {
    let bytes = fst_map.into_fst().into_inner();
    fst_owned_bytes_token_batch(bytes, next_id, total_length)
}

fn fst_bytes_token_batch(bytes: &[u8], next_id: u32, total_length: usize) -> Result<RecordBatch> {
    fst_owned_bytes_token_batch(bytes.to_vec(), next_id, total_length)
}

/// Transfer an owned FST byte vector directly into a single-row Arrow
/// `LargeBinaryArray` without duplicating the serialized FST buffer.
fn fst_owned_bytes_token_batch(
    bytes: Vec<u8>,
    next_id: u32,
    total_length: usize,
) -> Result<RecordBatch> {
    let len = i64::try_from(bytes.len()).map_err(|_| {
        Error::index(format!(
            "FST byte length {} exceeds LargeBinary offset range",
            bytes.len()
        ))
    })?;
    let offsets =
        arrow::buffer::OffsetBuffer::new(arrow::buffer::ScalarBuffer::from(vec![0_i64, len]));
    let values = arrow::buffer::Buffer::from_vec(bytes);
    let fst_col = arrow_array::LargeBinaryArray::try_new(offsets, values, None)?;

    let mut next_id_builder = UInt32Builder::with_capacity(1);
    next_id_builder.append_value(next_id);
    let next_id_col = next_id_builder.finish();

    let mut total_length_builder = UInt64Builder::with_capacity(1);
    total_length_builder.append_value(total_length as u64);
    let total_length_col = total_length_builder.finish();

    let schema = arrow_schema::Schema::new(vec![
        arrow_schema::Field::new(TOKEN_FST_BYTES_COL, DataType::LargeBinary, false),
        arrow_schema::Field::new(TOKEN_NEXT_ID_COL, DataType::UInt32, false),
        arrow_schema::Field::new(TOKEN_TOTAL_LENGTH_COL, DataType::UInt64, false),
    ]);

    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(fst_col) as ArrayRef,
            Arc::new(next_id_col) as ArrayRef,
            Arc::new(total_length_col) as ArrayRef,
        ],
    )?;
    Ok(batch)
}

/// Token dictionary of a partition that is being built.
///
/// A distinct token costs its bytes in one shared buffer, an end offset and a
/// 4-byte hash-table slot. Keying a `HashMap` by owned `String`s instead costs
/// a separate heap allocation plus a 32-byte slot per token, which dominates
/// build memory for corpora with tens of millions of distinct tokens.
#[derive(Debug, Default)]
pub(in super::super) struct TokenDictionary {
    // Token bytes, concatenated in token id order.
    bytes: Vec<u8>,
    // End offset in `bytes` of each token, indexed by token id.
    ends: Vec<u64>,
    // Token ids, hashed by their token bytes. SipHash dominated build time for
    // dictionaries with tens of millions of distinct tokens, so use hashbrown's
    // default hasher (foldhash) instead.
    ids: HashTable<u32>,
    hasher: DefaultHashBuilder,
}

fn token_bytes<'a>(bytes: &'a [u8], ends: &[u64], token_id: u32) -> &'a [u8] {
    let token_id = token_id as usize;
    let start = match token_id {
        0 => 0,
        _ => ends[token_id - 1] as usize,
    };
    &bytes[start..ends[token_id] as usize]
}

impl TokenDictionary {
    /// Rebuilds a dictionary from a token set, keeping its token ids.
    pub(in super::super) fn try_from_token_set(tokens: TokenSet) -> Result<Self> {
        let num_tokens = tokens.len();
        let mut lengths = vec![None::<usize>; num_tokens];
        tokens.token_map().for_each_token(|token, token_id| {
            std::str::from_utf8(token).map_err(|err| {
                Error::index(format!("token {token:?} is not valid UTF-8: {err}"))
            })?;
            match lengths.get_mut(token_id as usize) {
                Some(length @ None) => {
                    *length = Some(token.len());
                    Ok(())
                }
                _ => Err(Error::index(format!(
                    "token set with {num_tokens} tokens must map them to distinct ids below \
                     {num_tokens}, but token {:?} has id {token_id}",
                    String::from_utf8_lossy(token)
                ))),
            }
        })?;

        let mut ends = Vec::with_capacity(num_tokens);
        let mut end = 0u64;
        for length in lengths {
            end += length.expect("every token id was assigned once") as u64;
            ends.push(end);
        }
        let mut bytes = vec![0u8; end as usize];
        tokens.token_map().for_each_token(|token, token_id| {
            let token_id = token_id as usize;
            let start = match token_id {
                0 => 0,
                _ => ends[token_id - 1] as usize,
            };
            bytes[start..ends[token_id] as usize].copy_from_slice(token);
            Ok(())
        })?;

        let hasher = DefaultHashBuilder::default();
        let mut ids = HashTable::with_capacity(num_tokens);
        for token_id in 0..num_tokens as u32 {
            ids.insert_unique(
                hasher.hash_one(token_bytes(&bytes, &ends, token_id)),
                token_id,
                |&token_id| hasher.hash_one(token_bytes(&bytes, &ends, token_id)),
            );
        }
        Ok(Self {
            bytes,
            ends,
            ids,
            hasher,
        })
    }

    pub(in super::super) fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline]
    pub(in super::super) fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    #[cfg(test)]
    pub(in super::super) fn table_capacity(&self) -> usize {
        self.ids.capacity()
    }

    fn token(&self, token_id: u32) -> &str {
        std::str::from_utf8(token_bytes(&self.bytes, &self.ends, token_id))
            .expect("dictionary tokens are copied from valid UTF-8")
    }

    /// Iterates `(token_id, token)` in token id order.
    pub(in super::super) fn iter(&self) -> impl Iterator<Item = (u32, &str)> + '_ {
        (0..self.len() as u32).map(|token_id| (token_id, self.token(token_id)))
    }

    /// Iterates `(token_id, token_utf8_bytes)` in token id order without
    /// re-running UTF-8 validation on bytes already validated on insertion.
    pub(in super::super) fn iter_bytes(&self) -> impl Iterator<Item = (u32, &[u8])> + '_ {
        (0..self.len() as u32)
            .map(|token_id| (token_id, token_bytes(&self.bytes, &self.ends, token_id)))
    }

    #[inline]
    pub(in super::super) fn get_bytes(&self, token: &[u8]) -> Option<u32> {
        let hash = self.hasher.hash_one(token);
        self.ids
            .find(hash, |&token_id| {
                token_bytes(&self.bytes, &self.ends, token_id) == token
            })
            .copied()
    }

    pub(in super::super) fn get(&self, token: &str) -> Option<u32> {
        self.get_bytes(token.as_bytes())
    }

    /// Returns the id of `token`, assigning the next id if the token is new.
    ///
    /// Performs a read-only `find` before inserting so overlapping tokens NEVER
    /// trigger `hashbrown::HashTable::entry` slot pre-reservation or table
    /// reallocation when the table is at load-factor capacity.
    #[inline]
    pub(in super::super) fn get_or_add_bytes(&mut self, token: &[u8]) -> u32 {
        let Self {
            bytes,
            ends,
            ids,
            hasher,
        } = self;
        let hash = hasher.hash_one(token);
        if let Some(&token_id) = ids.find(hash, |&token_id| {
            token_bytes(bytes, ends, token_id) == token
        }) {
            return token_id;
        }
        let token_id = ends.len() as u32;
        ids.insert_unique(hash, token_id, |&id| {
            hasher.hash_one(token_bytes(bytes, ends, id))
        });
        bytes.extend_from_slice(token);
        ends.push(bytes.len() as u64);
        token_id
    }

    pub(in super::super) fn get_or_add(&mut self, token: &str) -> u32 {
        self.get_or_add_bytes(token.as_bytes())
    }

    /// Drops the tokens with the given sorted ids and compacts the ids of the
    /// remaining tokens.
    pub(in super::super) fn remap(&mut self, removed_token_ids: &[u32]) {
        if removed_token_ids.is_empty() {
            return;
        }
        let surviving_tokens = self.len().saturating_sub(removed_token_ids.len());
        let mut surviving_bytes = 0usize;
        for (token_id, token) in self.iter() {
            if removed_token_ids.binary_search(&token_id).is_err() {
                surviving_bytes += token.len();
            }
        }
        let mut remapped = Self {
            bytes: Vec::with_capacity(surviving_bytes),
            ends: Vec::with_capacity(surviving_tokens),
            ids: HashTable::with_capacity(surviving_tokens),
            hasher: DefaultHashBuilder::default(),
        };
        for (token_id, token) in self.iter() {
            if removed_token_ids.binary_search(&token_id).is_err() {
                remapped.get_or_add(token);
            }
        }
        *self = remapped;
    }

    pub(in super::super) fn memory_size(&self) -> usize {
        self.bytes.capacity()
            + self.ends.capacity() * std::mem::size_of::<u64>()
            + self.ids.allocation_size()
    }

    #[inline]
    pub(in super::super) fn growth_bound_for_new_tokens(
        &self,
        new_tokens: usize,
        new_bytes: usize,
    ) -> usize {
        if new_tokens == 0 {
            return 0;
        }
        let bytes_growth = if new_tokens == 1 {
            super::super::builder::memory_pool::vec_bulk_reserve_growth_bound_bytes::<u8>(
                self.bytes.len(),
                self.bytes.capacity(),
                new_bytes,
            )
        } else {
            super::super::builder::memory_pool::vec_growth_bound_bytes::<u8>(
                self.bytes.len(),
                self.bytes.capacity(),
                new_bytes,
            )
        };
        let ends_growth = super::super::builder::memory_pool::vec_growth_bound_bytes::<u64>(
            self.ends.len(),
            self.ends.capacity(),
            new_tokens,
        );
        let ids_growth = if self.ids.len().saturating_add(new_tokens) <= self.ids.capacity() {
            0
        } else {
            let needed_entries = self.ids.len().saturating_add(new_tokens);
            let min_buckets = (needed_entries.saturating_mul(8) / 7)
                .saturating_add(2)
                .checked_next_power_of_two()
                .unwrap_or(usize::MAX)
                .max(4);
            let cur_alloc = self.ids.allocation_size();
            let est_new_alloc = min_buckets
                .saturating_mul(std::mem::size_of::<u32>() + 1)
                .saturating_add(64)
                .max(cur_alloc.saturating_mul(2).saturating_add(64));
            est_new_alloc.saturating_sub(cur_alloc)
        };
        bytes_growth
            .saturating_add(ends_growth)
            .saturating_add(ids_growth)
    }

    /// Writes the dictionary in the same layout as [`TokenSet::to_batch`].
    pub(in super::super) fn to_batch(&self, format: TokenSetFormat) -> Result<RecordBatch> {
        let mut sorted_ids = (0..self.len() as u32).collect::<Vec<_>>();
        sorted_ids.sort_unstable_by(|&lhs, &rhs| {
            token_bytes(&self.bytes, &self.ends, lhs).cmp(token_bytes(&self.bytes, &self.ends, rhs))
        });
        match format {
            TokenSetFormat::Arrow => {
                let mut token_builder = StringBuilder::with_capacity(self.len(), self.bytes.len());
                let mut token_id_builder = UInt32Builder::with_capacity(self.len());
                for token_id in sorted_ids {
                    token_builder.append_value(self.token(token_id));
                    token_id_builder.append_value(token_id);
                }
                arrow_token_batch(token_builder, token_id_builder)
            }
            TokenSetFormat::Fst => {
                let mut builder = fst::MapBuilder::memory();
                for token_id in sorted_ids {
                    let token = self.token(token_id);
                    builder.insert(token, token_id as u64).map_err(|e| {
                        Error::index(format!("failed to insert token {}: {}", token, e))
                    })?;
                }
                fst_token_batch(builder.into_map(), self.len() as u32, self.bytes.len())
            }
        }
    }
}

struct DictionaryLoadWaiter {
    is_cancelled: Arc<AtomicBool>,
    result: oneshot::Receiver<Result<Arc<TokenSet>>>,
}

impl Drop for DictionaryLoadWaiter {
    fn drop(&mut self) {
        self.is_cancelled.store(true, Ordering::Release);
    }
}

/// `IndexReader::read_range` may dispatch a decoder and the Arrow conversion
/// uses a blocking worker. Either can keep buffers alive if its wait is
/// dropped. After the read starts, drive the source load to completion so its
/// reservation still covers that work. Before it starts, cancel admission.
async fn finish_started_dictionary_load<Decode, Decoded>(
    cache: LanceCache,
    key: TokenDictionaryLoadKey,
    estimated_bytes: Option<usize>,
    read: impl Future<Output = Result<RecordBatch>> + Send + 'static,
    decode: Decode,
) -> Result<Arc<TokenSet>>
where
    Decode: FnOnce(RecordBatch) -> Decoded + Send + 'static,
    Decoded: Future<Output = Result<TokenSet>> + Send + 'static,
{
    let (mut output, result) = oneshot::channel();
    let is_cancelled = Arc::new(AtomicBool::new(false));
    let mut waiter = DictionaryLoadWaiter {
        is_cancelled: is_cancelled.clone(),
        result,
    };
    let started_work = remap_budget::dictionary_work().await;
    let worker = lance_core::utils::tokio::spawn(async move {
        let _started_work = started_work;
        let has_started_read = AtomicBool::new(false);
        let load = cache.load_without_admission_with_key(key, estimated_bytes, || async {
            if is_cancelled.load(Ordering::Acquire) {
                return Err(Error::execution("token dictionary load cancelled"));
            }
            has_started_read.store(true, Ordering::Relaxed);
            let batch = read.await?;
            if is_cancelled.load(Ordering::Acquire) {
                return Err(Error::execution("token dictionary load cancelled"));
            }
            let dictionary = decode(batch).await?;
            if is_cancelled.load(Ordering::Acquire) {
                return Err(Error::execution("token dictionary load cancelled"));
            }
            Ok(dictionary)
        });
        tokio::pin!(load);
        tokio::select! {
            biased;
            _ = output.closed() => {
                if has_started_read.load(Ordering::Relaxed) {
                    let _ = load.await;
                }
            }
            result = &mut load => {
                let _ = output.send(result);
            }
        }
    });
    match (&mut waiter.result).await {
        Ok(result) => result,
        Err(_) => {
            worker.await.map_err(|error| {
                Error::execution(format!("token dictionary load task failed: {error}"))
            })?;
            Err(Error::internal(
                "token dictionary load ended without a result",
            ))
        }
    }
}

/// Hint the cache lines holding the FST node at `addr`. A node is decoded
/// from its state byte at `addr` backwards, so fetch the preceding line too.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn prefetch_fst_node(fst_bytes: &[u8], addr: fst::raw::CompiledAddr) {
    for byte in [fst_bytes.get(addr), fst_bytes.get(addr.saturating_sub(63))]
        .into_iter()
        .flatten()
    {
        // SAFETY: prefetching only hints the cache and cannot fault; the
        // pointer is in bounds of `fst_bytes` regardless. SSE is baseline on
        // x86_64 and `prfm pldl1keep` is a baseline hint instruction on aarch64.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    (byte as *const u8).cast(),
                );
            }
            #[cfg(target_arch = "aarch64")]
            {
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) byte,
                    options(nostack, preserves_flags, readonly),
                );
            }
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
fn prefetch_fst_node(_fst_bytes: &[u8], _addr: fst::raw::CompiledAddr) {}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use lance_core::cache::{
        CacheBackend, CacheEntry, CacheLoader, CacheOperationContext, InternalCacheKey,
    };
    use lance_core::utils::tempfile::TempObjDir;
    use lance_encoding::constants::{STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK};
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Storage;
    use rstest::rstest;
    use tokio::sync::{Notify, Semaphore};

    use super::*;
    use crate::scalar::lance_format::LanceIndexStore;

    #[tokio::test]
    async fn dictionary_retry_requires_parallel_contention_and_an_individually_fitting_load() {
        let budget = remap_budget::ACTIVE
            .scope(false, async { DictionaryOpenBudget::new(8) })
            .await;
        let _other_dictionary = budget.try_reserve(6).unwrap();
        let err = budget.try_reserve(4).err().unwrap();
        assert!(!remap_budget::can_retry_serial_open(&err));

        budget.set_parallel_open(2);
        let err = budget.try_reserve(4).err().unwrap();
        assert!(remap_budget::can_retry_serial_open(&err));
        let err = budget.try_reserve(9).err().unwrap();
        assert!(!remap_budget::can_retry_serial_open(&err));
    }

    #[tokio::test]
    async fn dictionary_reservation_keeps_remap_origin_in_worker() {
        let budget = remap_budget::ACTIVE
            .scope(false, async { DictionaryOpenBudget::new(8) })
            .await;
        let err = tokio::spawn(async move {
            assert!(!remap_budget::active());
            let mut reservation = budget.try_reserve(4).unwrap();
            reservation.expand_to(16).unwrap_err()
        })
        .await
        .unwrap();
        assert!(remap_budget::is_refusal(&err));
        assert!(matches!(remap_budget::terminal(err), Error::Index { .. }));
    }

    #[derive(Debug, Default)]
    struct DictionarySourceCache {
        contexts: std::sync::Mutex<Vec<CacheOperationContext>>,
        budget: Option<Semaphore>,
        attempts: Notify,
    }

    #[async_trait]
    impl CacheBackend for DictionarySourceCache {
        async fn get(&self, _: &InternalCacheKey, _: Option<CacheCodec>) -> Option<CacheEntry> {
            panic!("dictionary loads do not look up their own cache entries");
        }

        async fn insert(
            &self,
            _: &InternalCacheKey,
            _: CacheEntry,
            _: usize,
            _: Option<CacheCodec>,
        ) {
            panic!("dictionary loads do not publish their own entries");
        }

        async fn get_or_insert<'a>(
            &self,
            _: &InternalCacheKey,
            _: CacheLoader<'a>,
            _: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            panic!("the parent index owns the cache entry");
        }

        async fn load_with_context<'a>(
            &self,
            _: &InternalCacheKey,
            loader: CacheLoader<'a>,
            context: CacheOperationContext,
        ) -> Result<(CacheEntry, usize)> {
            self.contexts.lock().unwrap().push(context);
            self.attempts.notify_one();
            let _reservation = if let Some(budget) = &self.budget {
                let bytes = context.expected_size_bytes().unwrap().try_into().unwrap();
                Some(budget.acquire_many(bytes).await.unwrap())
            } else {
                None
            };
            loader.await
        }

        async fn clear(&self) {}

        async fn num_entries(&self) -> usize {
            0
        }

        async fn size_bytes(&self) -> usize {
            0
        }
    }

    #[rstest]
    #[case::fst_lengths(TokenSetFormat::Fst, true)]
    #[case::fst_file_size(TokenSetFormat::Fst, false)]
    #[case::arrow_file_size(TokenSetFormat::Arrow, false)]
    #[tokio::test]
    async fn partition_dictionary_load_passes_source_estimates_without_admission(
        #[case] format: TokenSetFormat,
        #[case] has_binary_length: bool,
    ) {
        let dir = TempObjDir::default();
        let version = if has_binary_length {
            ConcreteFileVersion::V2_1
        } else {
            ConcreteFileVersion::V2_0
        };
        let store = LanceIndexStore::with_format_version(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
            version,
        );
        let mut dictionary = TokenSet::default();
        dictionary.add("bar".to_owned());
        dictionary.add("foo".to_owned());
        let mut batch = dictionary.to_batch(format).unwrap();
        let expected_payload = if has_binary_length {
            let length = batch[TOKEN_FST_BYTES_COL].as_binary::<i64>().value(0).len();
            let fields = batch
                .schema()
                .fields()
                .iter()
                .map(|field| {
                    let field = field.as_ref().clone();
                    if field.name() == TOKEN_FST_BYTES_COL {
                        field.with_metadata(HashMap::from([(
                            STRUCTURAL_ENCODING_META_KEY.to_owned(),
                            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
                        )]))
                    } else {
                        field
                    }
                })
                .collect::<Vec<_>>();
            batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), batch.columns().to_vec())
                .unwrap();
            Some(length)
        } else {
            None
        };
        let mut writer = store
            .new_index_file("tokens.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        let written = writer.finish().await.unwrap();
        let expected_bytes = 2 * expected_payload.unwrap_or(written.size_bytes as usize);

        let backend = Arc::new(DictionarySourceCache::default());
        let cache = LanceCache::with_backend(backend.clone());
        let loaded = TokenSet::load_partition_dictionary(&cache, &store, "tokens.lance", format)
            .await
            .unwrap();
        assert_eq!(loaded.get("bar"), Some(0));
        assert_eq!(loaded.get("foo"), Some(1));
        assert_eq!(cache.size().await, 0);
        let contexts = backend.contexts.lock().unwrap();
        assert_eq!(contexts.len(), 1);
        assert_eq!(
            contexts[0].type_name(),
            Some(TokenDictionaryLoadKey::type_name())
        );
        assert_eq!(contexts[0].expected_size_bytes(), Some(expected_bytes));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CancelDuring {
        Admission,
        Read,
        Conversion,
    }

    #[rstest]
    #[case::waiting_for_admission(CancelDuring::Admission)]
    #[case::reading(CancelDuring::Read)]
    #[case::converting(CancelDuring::Conversion)]
    #[tokio::test]
    async fn dictionary_cancellation_keeps_started_load_charged(#[case] stage: CancelDuring) {
        let backend = Arc::new(DictionarySourceCache {
            budget: Some(Semaphore::new(1)),
            ..Default::default()
        });
        let budget = backend.budget.as_ref().unwrap();
        let cache = LanceCache::with_backend(backend.clone());
        let blocker = if stage == CancelDuring::Admission {
            Some(budget.acquire().await.unwrap())
        } else {
            None
        };
        let entered = Arc::new(Notify::new());
        let read_started = entered.clone();
        let conversion_started = entered.clone();
        let (finish, wait) = oneshot::channel();
        let (read_gate, conversion_gate) = match stage {
            CancelDuring::Admission => (None, None),
            CancelDuring::Read => (Some(wait), None),
            CancelDuring::Conversion => (None, Some(wait)),
        };
        let reads = Arc::new(AtomicU32::new(0));
        let conversions = Arc::new(AtomicU32::new(0));
        let read_count = reads.clone();
        let conversion_count = conversions.clone();
        let open = tokio::spawn(finish_started_dictionary_load(
            cache.clone(),
            TokenDictionaryLoadKey("tokens.lance".to_owned()),
            Some(1),
            async move {
                read_count.fetch_add(1, Ordering::Relaxed);
                if let Some(gate) = read_gate {
                    read_started.notify_one();
                    gate.await.unwrap();
                }
                Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))
            },
            move |_| async move {
                conversion_count.fetch_add(1, Ordering::Relaxed);
                if let Some(gate) = conversion_gate {
                    conversion_started.notify_one();
                    gate.await.unwrap();
                }
                Ok(TokenSet::default())
            },
        ));
        tokio::time::timeout(Duration::from_secs(1), backend.attempts.notified())
            .await
            .unwrap();
        if stage != CancelDuring::Admission {
            tokio::time::timeout(Duration::from_secs(1), entered.notified())
                .await
                .unwrap();
        }
        open.abort();
        assert!(open.await.unwrap_err().is_cancelled());
        assert_eq!(budget.available_permits(), 0);

        let retry_read = Arc::new(AtomicBool::new(false));
        let started = retry_read.clone();
        let retry = tokio::spawn(finish_started_dictionary_load(
            cache,
            TokenDictionaryLoadKey("tokens.lance".to_owned()),
            Some(1),
            async move {
                started.store(true, Ordering::Relaxed);
                Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))
            },
            |_| async { Ok(fst_dictionary(&["available"])) },
        ));
        tokio::time::timeout(Duration::from_secs(1), backend.attempts.notified())
            .await
            .unwrap();
        assert!(!retry_read.load(Ordering::Relaxed));
        if stage == CancelDuring::Admission {
            drop(blocker);
        } else {
            finish.send(()).unwrap();
        }
        let loaded = tokio::time::timeout(Duration::from_secs(1), retry)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(loaded.get("available"), Some(0));
        assert_eq!(budget.available_permits(), 1);
        assert_eq!(
            reads.load(Ordering::Relaxed),
            u32::from(stage != CancelDuring::Admission)
        );
        assert_eq!(
            conversions.load(Ordering::Relaxed),
            u32::from(stage == CancelDuring::Conversion)
        );
    }

    fn fst_dictionary(terms: &[&str]) -> TokenSet {
        let mut terms = terms.to_vec();
        terms.sort_unstable();
        let map = fst::Map::from_iter(
            terms
                .iter()
                .enumerate()
                .map(|(token_id, term)| (*term, token_id as u64)),
        )
        .unwrap();
        TokenSet {
            tokens: TokenBacking::Owned(TokenMap::Fst(map)),
            next_id: terms.len() as u32,
            total_length: terms.iter().map(|term| term.len()).sum(),
        }
    }

    #[test]
    fn test_get_many_matches_get() {
        let mut in_memory = TokenSet::default();
        in_memory.add("a".to_owned());
        in_memory.add("abc".to_owned());
        let dictionaries = [
            fst_dictionary(&["", "a", "ab", "abc", "abd", "b", "banana", "zeta"]),
            fst_dictionary(&["ab", "abcd", "alpha", "b", "bandana"]),
            fst_dictionary(&[]),
            in_memory,
        ];
        // Keys that are prefixes of other keys, extend past a leaf, stop
        // mid-edge, or are empty; more lookups than walks kept in flight.
        let tokens = [
            "", "a", "ab", "abc", "abcd", "abd", "abe", "alpha", "b", "ban", "banana", "bandana",
            "zeta", "zz",
        ];
        let lookups = dictionaries
            .iter()
            .flat_map(|dictionary| tokens.iter().map(move |token| (dictionary, *token)))
            .collect::<Vec<_>>();
        let expected = lookups
            .iter()
            .map(|(dictionary, token)| dictionary.get(token))
            .collect::<Vec<_>>();

        assert_eq!(TokenSet::get_many(&lookups), expected);
        assert!(expected.iter().any(Option::is_some));
        assert!(expected.iter().any(Option::is_none));
    }

    #[test]
    fn test_empty_fst_batch_matches_default() {
        let batch = TokenSet::empty_batch(TokenSetFormat::Fst).unwrap();
        let bytes = batch
            .column_by_name(TOKEN_FST_BYTES_COL)
            .unwrap()
            .as_binary::<i64>()
            .value(0);
        let map = fst::Map::new(bytes.to_vec()).unwrap();
        map.as_fst().verify().unwrap();
        assert_eq!(bytes, fst::Map::default().as_fst().as_bytes());
    }

    #[test]
    fn test_prefetch_fst_node_bounds() {
        let empty: &[u8] = &[];
        let buf = [0u8; 128];
        for addr in [0, 1, 32, 62, 63, 64, 127, 128, usize::MAX] {
            prefetch_fst_node(empty, addr);
            prefetch_fst_node(&buf, addr);
        }
    }
}

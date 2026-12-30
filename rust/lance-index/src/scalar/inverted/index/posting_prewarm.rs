// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::metrics::{Held, get_or_load};
use crate::scalar::inverted::remap_budget;
use lance_core::cache::{CacheLoadOrigin, CacheTier};

/// Extract per-token shared position streams directly from a raw chunk batch
/// and project the batch down to posting columns only, releasing Arrow position
/// column buffers before posting group planning or `shrink_to_fit`.
fn extract_shared_positions_and_strip_columns(
    batch: RecordBatch,
    chunk_start: u32,
    codec: PositionStreamCodec,
) -> Result<(RecordBatch, Vec<(u32, Positions)>)> {
    let num_rows = batch.num_rows();
    let schema = batch.schema_ref();
    let payload_idx = schema.index_of(COMPRESSED_POSITION_COL)?;
    let offsets_idx = schema.index_of(POSITION_BLOCK_OFFSET_COL)?;
    let posting_columns: Vec<usize> = (0..batch.num_columns())
        .filter(|&col| col != payload_idx && col != offsets_idx)
        .collect();
    let posting_batch = batch.project(&posting_columns)?;
    let mut positions = Vec::with_capacity(num_rows);
    if num_rows == 1 {
        let offsets = batch
            .column(offsets_idx)
            .as_list_opt::<i32>()
            .ok_or_else(|| Error::index("position block offsets must be List<UInt32>"))?;
        let values = offsets
            .values()
            .as_primitive_opt::<UInt32Type>()
            .ok_or_else(|| Error::index("position block offsets must contain UInt32 values"))?;
        let start_offset = offsets.value_offsets()[0] as usize;
        let end_offset = offsets.value_offsets()[1] as usize;
        let block_offsets = values.values()[start_offset..end_offset].to_vec();
        let payload = batch
            .column(payload_idx)
            .as_binary_opt::<i64>()
            .ok_or_else(|| Error::index("compressed position column must be LargeBinary"))?
            .clone();
        // Drop `batch` before `from_arrow` so `payload` holds the sole strong
        // reference to its Arrow buffer and can take ownership without copying
        // when compact.
        drop(batch);
        positions.push((
            chunk_start,
            Positions::new(CompressedPositionStorage::SharedStream(
                SharedPositionStream::from_arrow(codec, block_offsets, payload),
            )),
        ));
    } else {
        let payload = batch
            .column(payload_idx)
            .as_binary_opt::<i64>()
            .ok_or_else(|| Error::index("compressed position column must be LargeBinary"))?;
        let offsets = batch
            .column(offsets_idx)
            .as_list_opt::<i32>()
            .ok_or_else(|| Error::index("position block offsets must be List<UInt32>"))?;
        let values = offsets
            .values()
            .as_primitive_opt::<UInt32Type>()
            .ok_or_else(|| Error::index("position block offsets must contain UInt32 values"))?;
        for slot in 0..num_rows {
            let start_offset = offsets.value_offsets()[slot] as usize;
            let end_offset = offsets.value_offsets()[slot + 1] as usize;
            positions.push((
                chunk_start + slot as u32,
                Positions::new(CompressedPositionStorage::SharedStream(
                    SharedPositionStream::new(
                        codec,
                        values.values()[start_offset..end_offset].to_vec(),
                        bytes::Bytes::copy_from_slice(payload.value(slot)),
                    ),
                )),
            ));
        }
        drop(batch);
    }
    Ok((posting_batch, positions))
}

// A disk-only partition can have hundreds of thousands of per-token
// entries. Bound serial lookups during the optional reuse walk, then let the
// ordinary chunk reader warm the partition. The directory, posting groups
// and positions share this budget. Final readiness checks are independent.
const MAX_LOCAL_READS_PER_PARTITION: usize = 32;

async fn probe_cached_value<K: CacheKey>(
    cache: &WeakLanceCache,
    key: &K,
    local_reads_left: &mut usize,
) -> Option<Arc<K::ValueType>>
where
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    let value = match cache.peek_tier_with_key(key).await {
        // A racing eviction must not turn a RAM lookup into unbudgeted I/O.
        CacheTier::Resident => cache.get_resident_with_key(key).await?,
        CacheTier::Local if cache.supports_non_promoting_reads() => {
            *local_reads_left = local_reads_left.checked_sub(1)?;
            cache.get_without_promotion_with_key(key).await?
        }
        _ => return None,
    };
    // A transient rescue entry can disappear during the value read.
    (cache.peek_tier_with_key(key).await != CacheTier::Absent).then_some(value)
}

// Verify lower tiers with an actual read even if the earlier probe exhausted
// its budget. Backends without tier support keep the original warm lookup.
async fn present_after_prewarm<K: CacheKey>(cache: &WeakLanceCache, key: &K) -> bool
where
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    if cache.peek_resident_with_key(key).await {
        return cache.get_resident_with_key(key).await.is_some();
    }
    if cache.supports_non_promoting_reads() {
        return cache.get_without_promotion_with_key(key).await.is_some();
    }
    cache.get_with_key(key).await.is_some()
}

impl PostingListReader {
    pub(super) async fn prewarm_residency_status(
        &self,
        with_position: bool,
    ) -> (bool, Option<bool>) {
        let postings_resident = self.postings_resident_now().await;
        let positions_resident = if with_position {
            Some(self.positions_resident_now().await)
        } else {
            None
        };
        (postings_resident, positions_resident)
    }

    /// Verify query readiness after prewarm without treating an unsupported
    /// non-counting probe as proof that an entry is absent. The fallback reads
    /// through a temporary warm handle because this is still prewarm work.
    pub(super) async fn prewarm_readiness_status(
        &self,
        with_position: bool,
    ) -> (bool, Option<bool>) {
        // Always verify and rebind the RAM-only V2 bulk posting metadata entry
        // during active readiness checks, even when passive probes report
        // residency, so a handle whose old weak pointer died after eviction +
        // repopulation by another mapping rebinds before reporting ready.
        let mut metadata_ready = true;
        if !self.is_empty()
            && self.use_physical_cache
            && self.index_cache.is_enabled()
            && let Some(partition_id) = self.partition_id
        {
            let key = PartitionPostingMetadataKey { partition_id };
            if let Some(actual) = fetch_active_warm_ram_entry(&self.index_cache, &key).await {
                if let PostingMetadata::V2 { shared, .. } = &self.metadata {
                    shared.store(Arc::downgrade(&actual));
                }
            } else {
                metadata_ready = false;
            }
        }
        let (postings_resident, positions_resident) =
            self.prewarm_residency_status(with_position).await;
        let postings_ready =
            metadata_ready && (postings_resident || self.postings_present_after_prewarm().await);
        let positions_ready = match positions_resident {
            Some(false) => Some(self.positions_present_after_prewarm().await),
            ready => ready,
        };
        (postings_ready, positions_ready)
    }

    async fn postings_resident_now(&self) -> bool {
        if self.is_empty() {
            return true;
        }

        if self.use_physical_cache
            && let Some(partition_id) = self.partition_id
            && !self
                .index_cache
                .peek_resident_with_key(&PartitionPostingMetadataKey { partition_id })
                .await
        {
            return false;
        }

        if matches!(&self.grouping, PostingGrouping::Bytes { .. })
            && !self
                .grouping
                .peek_boundaries_resident(&self.index_cache, self.len())
                .await
        {
            return false;
        }

        let pinned_bounds = self.grouping.current_boundaries();
        let mut token_id = 0u32;
        while (token_id as usize) < self.len() {
            if let Some((start, end)) =
                self.group_range_for_token_with_bounds(token_id, pinned_bounds.as_deref())
            {
                if !self
                    .index_cache
                    .peek_resident_with_key(&posting_list_group_cache_key(
                        start,
                        end,
                        self.has_impacts,
                    ))
                    .await
                {
                    return false;
                }
                token_id = end;
            } else {
                if !self
                    .index_cache
                    .peek_resident_with_key(&posting_list_cache_key(token_id, self.has_impacts))
                    .await
                {
                    return false;
                }
                token_id += 1;
            }
        }
        true
    }

    async fn postings_present_after_prewarm(&self) -> bool {
        if self.is_empty() {
            return true;
        }

        // RAM-only V2 bulk metadata: verify strictly in RAM (0 disk reads, 0 promotions).
        if self.use_physical_cache
            && self.index_cache.is_enabled()
            && let Some(partition_id) = self.partition_id
        {
            let key = PartitionPostingMetadataKey { partition_id };
            let Some(actual) = fetch_active_warm_ram_entry(&self.index_cache, &key).await else {
                return false;
            };
            if let PostingMetadata::V2 { shared, .. } = &self.metadata {
                shared.store(Arc::downgrade(&actual));
            }
        }

        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let non_promoting = warm_cache.supports_non_promoting_reads();

        // Codec-backed byte-group boundaries: fetch via non-promoting persistent
        // read when evicted from RAM, pin strictly locally for this loop, and
        // NEVER touch `live_fallback_boundaries` so disk-only tiers release
        // `PostingGroupBoundaries` immediately on return with 0 promotions.
        let local_bounds = if matches!(&self.grouping, PostingGrouping::Bytes { .. }) {
            let Some((bounds, resident)) = self
                .grouping
                .get_boundaries_for_prewarm_check(&warm_cache, self.len(), non_promoting)
                .await
            else {
                return false;
            };
            if bounds.ends.last().copied().map(|end| end as usize) != Some(self.len()) {
                return false;
            }
            self.grouping.mark_boundaries_known();
            if resident {
                self.grouping.set_shared_boundaries(&bounds);
            }
            Some(bounds)
        } else {
            None
        };

        let mut token_id = 0u32;
        while (token_id as usize) < self.len() {
            if let Some((start, end)) =
                self.group_range_for_token_with_bounds(token_id, local_bounds.as_deref())
            {
                let key = posting_list_group_cache_key(start, end, self.has_impacts);
                if !present_after_prewarm(&warm_cache, &key).await {
                    return false;
                }
                token_id = end;
            } else {
                let key = posting_list_cache_key(token_id, self.has_impacts);
                if !present_after_prewarm(&warm_cache, &key).await {
                    return false;
                }
                token_id += 1;
            }
        }
        true
    }

    async fn positions_resident_now(&self) -> bool {
        for token_id in 0..self.len() as u32 {
            if !self
                .index_cache
                .peek_resident_with_key(&PositionKey { token_id })
                .await
            {
                return false;
            }
        }
        true
    }

    async fn positions_present_after_prewarm(&self) -> bool {
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        for token_id in 0..self.len() as u32 {
            if !present_after_prewarm(&warm_cache, &PositionKey { token_id }).await {
                return false;
            }
        }
        true
    }

    /// Passive RAM residency or active serving availability check for an idle
    /// `FtsMappingSnapshotPartition` without requiring a live `IndexStore` or
    /// `PostingListReader`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn prewarm_status_from_snapshot(
        index_cache: &WeakLanceCache,
        partition_id: u64,
        num_rows: usize,
        has_position: bool,
        has_impacts: bool,
        grouping: &PostingGrouping,
        shared_v2_metadata: &Arc<arc_swap::ArcSwapWeak<LoadedPostingMetadata>>,
        with_position: bool,
        passive_only: bool,
    ) -> (bool, Option<bool>) {
        if num_rows == 0 {
            return (true, with_position.then_some(true));
        }

        // Passive RAM residency (strictly peek_resident_with_key only).
        let postings_resident = 'passive: {
            if !index_cache
                .peek_resident_with_key(&PartitionPostingMetadataKey { partition_id })
                .await
            {
                break 'passive false;
            }
            if matches!(grouping, PostingGrouping::Bytes { .. })
                && !grouping
                    .peek_boundaries_resident(index_cache, num_rows)
                    .await
            {
                break 'passive false;
            }
            let pinned_bounds = grouping.current_boundaries();
            let mut token_id = 0u32;
            while (token_id as usize) < num_rows {
                if let Some((start, end)) = grouping.range_for_token_with_bounds(
                    token_id,
                    num_rows,
                    pinned_bounds.as_deref(),
                ) {
                    if !index_cache
                        .peek_resident_with_key(&posting_list_group_cache_key(
                            start,
                            end,
                            has_impacts,
                        ))
                        .await
                    {
                        break 'passive false;
                    }
                    token_id = end;
                } else {
                    if !index_cache
                        .peek_resident_with_key(&posting_list_cache_key(token_id, has_impacts))
                        .await
                    {
                        break 'passive false;
                    }
                    token_id += 1;
                }
            }
            true
        };

        let positions_resident = if with_position {
            if !has_position {
                Some(false)
            } else {
                let mut ok = true;
                for token_id in 0..num_rows as u32 {
                    if !index_cache
                        .peek_resident_with_key(&PositionKey { token_id })
                        .await
                    {
                        ok = false;
                        break;
                    }
                }
                Some(ok)
            }
        } else {
            None
        };

        if passive_only {
            return (postings_resident, positions_resident);
        }

        // Always fetch and rebind the RAM-only V2 bulk posting metadata entry
        // during active verification, including when passive probes report all
        // entries resident, so a dead weak binding is healed before ready.
        let mut metadata_ready = true;
        if index_cache.is_enabled() {
            let mkey = PartitionPostingMetadataKey { partition_id };
            if let Some(actual) = fetch_active_warm_ram_entry(index_cache, &mkey).await {
                shared_v2_metadata.store(std::sync::Arc::downgrade(&actual));
            } else {
                metadata_ready = false;
            }
        }

        let postings_ready = if !metadata_ready {
            false
        } else if postings_resident {
            true
        } else {
            'active: {
                let warm_cache = index_cache.with_load_origin(CacheLoadOrigin::Warm);
                let non_promoting = warm_cache.supports_non_promoting_reads();
                let local_bounds = if matches!(grouping, PostingGrouping::Bytes { .. }) {
                    let Some((bounds, resident)) = grouping
                        .get_boundaries_for_prewarm_check(&warm_cache, num_rows, non_promoting)
                        .await
                    else {
                        break 'active false;
                    };
                    if bounds.ends.last().copied().map(|end| end as usize) != Some(num_rows) {
                        break 'active false;
                    }
                    grouping.mark_boundaries_known();
                    if resident {
                        grouping.set_shared_boundaries(&bounds);
                    }
                    Some(bounds)
                } else {
                    None
                };
                let mut token_id = 0u32;
                while (token_id as usize) < num_rows {
                    if let Some((start, end)) = grouping.range_for_token_with_bounds(
                        token_id,
                        num_rows,
                        local_bounds.as_deref(),
                    ) {
                        let key = posting_list_group_cache_key(start, end, has_impacts);
                        if !present_after_prewarm(&warm_cache, &key).await {
                            break 'active false;
                        }
                        token_id = end;
                    } else {
                        let key = posting_list_cache_key(token_id, has_impacts);
                        if !present_after_prewarm(&warm_cache, &key).await {
                            break 'active false;
                        }
                        token_id += 1;
                    }
                }
                true
            }
        };

        let positions_ready = match positions_resident {
            Some(false) if has_position => {
                let warm_cache = index_cache.with_load_origin(CacheLoadOrigin::Warm);
                let mut ok = true;
                for token_id in 0..num_rows as u32 {
                    if !present_after_prewarm(&warm_cache, &PositionKey { token_id }).await {
                        ok = false;
                        break;
                    }
                }
                Some(ok)
            }
            ready => ready,
        };

        (postings_ready, positions_ready)
    }

    /// Build posting lists for one chunk's token range from `chunk_batch`, rebasing
    /// global offsets to chunk-local rows. Returns `(global token_id, PostingList)`
    /// pairs identical to the whole-file path, only bounded to one chunk.
    fn build_posting_lists_chunk(
        chunk_batch: RecordBatch,
        chunk: PostingChunk<'_>,
        ctx: &PostingBuildCtx<'_>,
        mode: ChunkPostingMode,
    ) -> Result<Vec<(u32, PostingList)>> {
        let mut posting_lists = Vec::with_capacity(chunk.token_count);
        for local in 0..chunk.token_count {
            let global = chunk.tok_start + local;
            let row_batch = if let Some(chunk_offsets) = chunk.offsets {
                // Legacy v1: rebase global offsets to chunk row 0; the last token
                // ends at `chunk.end_row` (no trailing sentinel in chunk_offsets).
                let base = chunk_offsets[0];
                let start = chunk_offsets[local] - base;
                let end = if local + 1 < chunk_offsets.len() {
                    chunk_offsets[local + 1] - base
                } else {
                    chunk.end_row - base
                };
                chunk_batch.slice(start, end - start)
            } else {
                // V2: one posting row per token; row `local` within the chunk.
                chunk_batch.slice(local, 1)
            };
            let row_batch = match mode {
                // Cached posting lists outlive the read chunk and should not
                // retain unrelated token rows through shared Arrow buffers.
                ChunkPostingMode::Prewarm => row_batch.shrink_to_fit()?,
                // Merge consumes chunks in order, so retaining each chunk until
                // its turn avoids a deep copy. Legacy-position reads hold only
                // the caller's bounded concurrent window.
                ChunkPostingMode::Merge => row_batch,
            };
            let posting_list = Self::posting_list_from_batch_parts(
                &row_batch,
                ctx.max_scores.map(|scores| scores[global]),
                ctx.lengths.map(|lengths| lengths[global]),
                ctx.posting_tail_codec,
                ctx.block_size,
                ctx.positions_layout,
            )?;
            posting_lists.push((global as u32, posting_list));
        }

        Ok(posting_lists)
    }

    /// Read the posting rows for token ids `[tok_start, tok_end)` into one RecordBatch.
    /// For v2 the token range is the row range; for v1 it's derived from the offsets.
    async fn read_chunk_batch(
        &self,
        tok_start: usize,
        tok_end: usize,
        with_position: bool,
    ) -> Result<RecordBatch> {
        let columns = self.posting_columns(with_position);
        let row_range = match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let start = offsets[tok_start];
                let end = offsets
                    .get(tok_end)
                    .copied()
                    .unwrap_or_else(|| self.reader.num_rows());
                start..end
            }
            PostingMetadata::V2 { .. } => tok_start..tok_end,
        };
        let batch = self
            .reader
            .get()
            .await?
            .read_range(row_range, Some(&columns))
            .await?;
        Ok(batch)
    }

    pub(super) async fn prewarm_posting_lists(
        &self,
        with_position: bool,
        chunk_concurrency: usize,
    ) -> Result<()> {
        if self.reuse_cached_postings(with_position).await? {
            return Ok(());
        }
        self.prewarm_posting_lists_chunked(with_position, None, chunk_concurrency)
            .await?;
        Ok(())
    }

    /// A new address view can reuse physical postings, but it validates
    /// resident groups against `num_docs` before marking tokens validated.
    /// Also performs pin-proof recovery of `PostingGroupBoundariesKey` when an
    /// active query still pins evicted boundaries (0 source I/O).
    pub(super) async fn reuse_cached_postings(&self, with_position: bool) -> Result<bool> {
        let (Some(num_docs), PostingMetadata::V2 { .. }) = (self.modern_num_docs, &self.metadata)
        else {
            return Ok(false);
        };
        if !self.grouping.is_grouped() || (with_position && !self.has_positions()) {
            return Ok(false);
        }
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let mut local_reads_left = MAX_LOCAL_READS_PER_PARTITION;
        let token_count = self.len();
        let local_bounds = if let PostingGrouping::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = &self.grouping
        {
            let probed = match adaptive_source_cap {
                Some(source_cap) => {
                    let key = AdaptivePostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        source_cap: *source_cap,
                        token_count,
                    };
                    probe_cached_value(&warm_cache, &key, &mut local_reads_left).await
                }
                None => {
                    let key = PostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        token_count,
                    };
                    probe_cached_value(&warm_cache, &key, &mut local_reads_left).await
                }
            };
            let directory = match probed {
                Some(dir) => Some(dir),
                None => {
                    // Pin-proof recovery: if an active query still pins evicted
                    // boundaries, re-insert them into `warm_cache` with 0 source I/O.
                    if let Some(pinned) = self.grouping.pinned_weak_boundaries()
                        && pinned.ends.last().copied().map(|n| n as usize) == Some(token_count)
                    {
                        self.grouping
                            .insert_boundaries(&warm_cache, token_count, pinned.clone())
                            .await;
                        self.grouping
                            .publish_for_cache(pinned.clone(), &warm_cache, token_count)
                            .await;
                        Some(pinned)
                    } else {
                        None
                    }
                }
            };
            let Some(directory) = directory else {
                return Ok(false);
            };
            if directory.ends.last().copied().map(|n| n as usize) != Some(token_count) {
                return Ok(false);
            }
            self.grouping.mark_boundaries_known();
            if self
                .grouping
                .peek_boundaries_resident(&warm_cache, token_count)
                .await
            {
                self.grouping.set_shared_boundaries(&directory);
            }
            Some(directory)
        } else {
            None
        };
        let Some(loaded) = self
            .ensure_v2_metadata_cached_and_pinned(&warm_cache)
            .await?
        else {
            return Ok(false);
        };
        let mut start = 0;
        while (start as usize) < token_count {
            let Some((first, end)) =
                self.group_range_for_token_with_bounds(start, local_bounds.as_deref())
            else {
                return Ok(false);
            };
            if first != start || end <= start || end as usize > token_count {
                return Err(Error::index(format!(
                    "invalid posting range [{first}, {end}) at token {start}"
                )));
            }
            let key = posting_list_group_cache_key(start, end, self.has_impacts);
            let Some(group) = probe_cached_value(&warm_cache, &key, &mut local_reads_left).await
            else {
                return Ok(false);
            };
            let lengths = loaded
                .lengths
                .get(start as usize..end as usize)
                .ok_or_else(|| {
                    Error::index(format!("missing posting lengths for [{start}, {end})"))
                })?;
            if group.len() != lengths.len() {
                return Err(Error::index(format!(
                    "posting group [{start}, {end}) contains {} rows",
                    group.len()
                )));
            }
            group.validate_modern_doc_ids(start, Some(lengths), num_docs)?;
            drop(group);
            for token in start..end {
                self.publish_modern_posting_validated(token).await?;
            }
            start = end;
            tokio::task::consume_budget().await;
        }
        if with_position {
            for token_id in 0..start {
                let key = PositionKey { token_id };
                if !warm_cache.peek_resident_with_key(&key).await
                    && probe_cached_value(&warm_cache, &key, &mut local_reads_left)
                        .await
                        .is_none()
                {
                    return Ok(false);
                }
                tokio::task::consume_budget().await;
            }
        }
        Ok(true)
    }

    fn prewarm_ranges(
        &self,
        grouping: &PostingGrouping,
        chunk_tokens_override: Option<usize>,
        file_size_bytes: u64,
        pinned_v2_metadata: Option<&LoadedPostingMetadata>,
    ) -> (Vec<(usize, usize)>, usize, u64) {
        let token_count = self.len();
        let total_postings = pinned_v2_metadata
            .map(|loaded| loaded.lengths.iter().map(|&len| u64::from(len)).sum())
            .unwrap_or(0);
        if let Some(chunk_tokens) = chunk_tokens_override {
            let chunk_tokens = chunk_tokens.max(1);
            return (
                prewarm_chunk_ranges(grouping, token_count, chunk_tokens),
                chunk_tokens,
                total_postings,
            );
        }
        if let Some(loaded) = pinned_v2_metadata {
            let ranges = prewarm_weighted_chunk_ranges(
                grouping,
                &loaded.lengths,
                file_size_bytes,
                PREWARM_READ_CHUNK_TARGET_BYTES,
            );
            let avg_chunk_tokens = if ranges.is_empty() {
                0
            } else {
                token_count.div_ceil(ranges.len())
            };
            return (ranges, avg_chunk_tokens, total_postings);
        }
        let chunk_tokens = posting_read_chunk_tokens_for_target(
            token_count,
            file_size_bytes,
            PREWARM_READ_CHUNK_TARGET_BYTES,
        )
        .max(1);
        (
            prewarm_chunk_ranges(grouping, token_count, chunk_tokens),
            chunk_tokens,
            total_postings,
        )
    }

    fn should_use_direct_position_read(
        &self,
        token_id: usize,
        file_size_bytes: u64,
        total_postings: u64,
        direct_position_threshold_bytes: u64,
        pinned_v2_metadata: Option<&LoadedPostingMetadata>,
    ) -> bool {
        if !whole_positions::enabled() || self.is_legacy_layout() {
            return false;
        }
        if direct_position_threshold_bytes == 0 {
            return true;
        }
        let Some(loaded) = pinned_v2_metadata else {
            return false;
        };
        let Some(&length) = loaded.lengths.get(token_id) else {
            return false;
        };
        estimated_token_bytes(length, file_size_bytes, total_postings)
            >= direct_position_threshold_bytes
    }

    /// Read one prewarm chunk, extract and publish `SharedStream` positions
    /// directly into `warm_cache`, and return a posting-only `RecordBatch` so
    /// downstream group planning and `shrink_to_fit` never retain or recopy
    /// position columns.
    #[allow(clippy::too_many_arguments)]
    async fn read_and_publish_chunk_positions(
        &self,
        tok_start: usize,
        tok_end: usize,
        with_position: bool,
        file_size_bytes: u64,
        total_postings: u64,
        direct_position_threshold_bytes: u64,
        warm_cache: &WeakLanceCache,
        pinned_v2_metadata: Option<&LoadedPostingMetadata>,
    ) -> Result<RecordBatch> {
        let position_codec = match (with_position, self.positions_layout) {
            (true, PositionsLayout::SharedStream(codec)) => Some(codec),
            _ => None,
        };
        let Some(codec) = position_codec else {
            return self
                .read_chunk_batch(tok_start, tok_end, with_position)
                .await;
        };

        if tok_end - tok_start == 1
            && self.should_use_direct_position_read(
                tok_start,
                file_size_bytes,
                total_postings,
                direct_position_threshold_bytes,
                pinned_v2_metadata,
            )
        {
            let token_id = u32::try_from(tok_start)
                .map_err(|_| Error::index("posting token start exceeds u32"))?;
            let reader = self.reader.get().await?;
            if let Some(stream) =
                whole_positions::try_read(reader.as_ref(), token_id, codec).await?
            {
                warm_cache
                    .insert_with_key(
                        &PositionKey { token_id },
                        Arc::new(Positions::new(CompressedPositionStorage::SharedStream(
                            stream,
                        ))),
                    )
                    .await;
                return self.read_chunk_batch(tok_start, tok_end, false).await;
            }
        }

        let batch = self.read_chunk_batch(tok_start, tok_end, true).await?;
        let chunk_start = u32::try_from(tok_start)
            .map_err(|_| Error::index("posting token start exceeds u32"))?;
        let (posting_batch, positions) = spawn_blocking(move || {
            extract_shared_positions_and_strip_columns(batch, chunk_start, codec)
        })
        .await
        .map_err(|err| {
            Error::internal(format!(
                "Failed to extract prewarm positions in blocking task: {err}"
            ))
        })??;
        for (token_id, positions) in positions {
            warm_cache
                .insert_with_key(&PositionKey { token_id }, Arc::new(positions))
                .await;
        }
        Ok(posting_batch)
    }

    #[allow(clippy::too_many_arguments)]
    async fn prewarm_byte_groups(
        &self,
        max_bytes: usize,
        adaptive_source_cap: Option<usize>,
        with_position: bool,
        chunk_tokens_override: Option<usize>,
        chunk_concurrency: usize,
        direct_position_threshold_bytes: u64,
        pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    ) -> Result<usize> {
        let token_count = self.len();
        let file_size_bytes = self.posting_data_size_bytes();
        let (ranges, _, total_postings) = self.prewarm_ranges(
            &PostingGrouping::None,
            chunk_tokens_override,
            file_size_bytes,
            pinned_v2_metadata.as_deref(),
        );
        let chunk_count = ranges.len();
        let effective_concurrency = chunk_concurrency.clamp(1, PREWARM_MAX_CONCURRENCY);
        let read_concurrency = effective_concurrency.min(2);
        let inline_metadata =
            with_position && matches!(self.positions_layout, PositionsLayout::SharedStream(_));
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let planner = Arc::new(std::sync::Mutex::new(match adaptive_source_cap {
            Some(source_cap) => ByteGroupPlanner::new_adaptive(
                max_bytes,
                source_cap,
                self.posting_tail_codec,
                self.block_size,
            ),
            None => ByteGroupPlanner::new(max_bytes),
        }));
        let warm_cache_for_reads = warm_cache.clone();
        let pinned_for_reads = pinned_v2_metadata.clone();
        let read_chunk: ReadChunkFn<'_> = Arc::new(move |start, end| {
            let warm_cache = warm_cache_for_reads.clone();
            let pinned = pinned_for_reads.clone();
            Box::pin(async move {
                self.read_and_publish_chunk_positions(
                    start,
                    end,
                    with_position,
                    file_size_bytes,
                    total_postings,
                    direct_position_threshold_bytes,
                    &warm_cache,
                    pinned.as_deref(),
                )
                .await
            })
        });
        let warm_cache_for_builds = warm_cache.clone();
        let pinned_for_groups = pinned_v2_metadata.clone();
        let has_impacts = self.has_impacts;
        let build_chunk: BuildChunkFn<'_> = Arc::new(move |planned, permit| {
            let warm_cache = warm_cache_for_builds.clone();
            let pinned = pinned_for_groups.clone();
            Box::pin(async move {
                let groups = self
                    .build_planned_groups(planned, inline_metadata, pinned, permit)
                    .await?;
                // Keep publication inside the buffered future: a spill waiting for
                // backpressure must not stop polling other chunks' reads and builds.
                let mut ends = Vec::with_capacity(groups.len());
                for (start, end, group) in groups {
                    warm_cache
                        .insert_with_key(
                            &posting_list_group_cache_key(start, end, has_impacts),
                            Arc::new(group),
                        )
                        .await;
                    ends.push(end);
                }
                Result::Ok(ends)
            })
        });
        let chunk_ends_list = run_bounded_byte_group_pipeline(
            ranges,
            token_count,
            read_concurrency,
            effective_concurrency,
            planner,
            pinned_v2_metadata,
            inline_metadata,
            self.modern_num_docs,
            read_chunk,
            build_chunk,
        )
        .await?;
        let mut ends = Vec::new();
        for chunk_ends in chunk_ends_list {
            ends.extend(chunk_ends);
        }
        if !ends.is_empty() {
            let bounds = Arc::new(PostingGroupBoundaries { ends });
            // Publish only a complete directory. A missing/evicted group is a
            // normal cache miss; a missing directory retains the cold-read policy.
            self.grouping
                .insert_boundaries(&warm_cache, token_count, bounds.clone())
                .await;
            self.grouping
                .publish_for_cache(bounds, &warm_cache, token_count)
                .await;
        }
        Ok(chunk_count)
    }

    /// Stream the partition's posting lists into the cache in bounded token-row chunks
    /// (read -> build -> insert -> drop), so peak resident set stays bounded. Returns
    /// the chunk count (tests assert it split). `chunk_tokens_override` is test-only.
    pub(super) async fn prewarm_posting_lists_chunked(
        &self,
        with_position: bool,
        chunk_tokens_override: Option<usize>,
        chunk_concurrency: usize,
    ) -> Result<usize> {
        self.prewarm_posting_lists_chunked_with_threshold(
            with_position,
            chunk_tokens_override,
            chunk_concurrency,
            PREWARM_DIRECT_POSITION_THRESHOLD_BYTES,
        )
        .await
    }

    pub(super) async fn prewarm_posting_lists_chunked_with_threshold(
        &self,
        with_position: bool,
        chunk_tokens_override: Option<usize>,
        chunk_concurrency: usize,
        direct_position_threshold_bytes: u64,
    ) -> Result<usize> {
        if with_position && !self.has_positions() {
            return Err(Error::invalid_input(
                "cannot prewarm positions for an inverted index that was built without positions; recreate the index with with_position=true".to_owned(),
            ));
        }

        // Make max_scores/lengths available and pinned for the entire prewarm pass.
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let pinned_v2_metadata = self
            .ensure_v2_metadata_cached_and_pinned(&warm_cache)
            .await?;
        if let PostingGrouping::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = self.grouping
        {
            return self
                .prewarm_byte_groups(
                    max_bytes,
                    adaptive_source_cap,
                    with_position,
                    chunk_tokens_override,
                    chunk_concurrency,
                    direct_position_threshold_bytes,
                    pinned_v2_metadata,
                )
                .await;
        }

        // With grouping the cache stores one entry per group, so a group's
        // posting lists must all be resident at once: align chunk boundaries to
        // whole groups. Without grouping, chunks are plain token ranges.
        let grouping = self.grouping.clone();
        let use_packed_groups = grouping.is_grouped()
            && (!with_position
                || matches!(self.positions_layout, PositionsLayout::SharedStream(_)));
        let inline_metadata =
            with_position && matches!(self.positions_layout, PositionsLayout::SharedStream(_));
        // Packed groups reuse the reader's bulk metadata at query time.
        let state = (!use_packed_groups)
            .then(|| self.chunk_build_state_with_metadata(pinned_v2_metadata.clone()));
        let token_count = self.len();
        let posting_data_size_bytes = self.posting_data_size_bytes();
        let (chunk_ranges, chunk_tokens, total_postings) = self.prewarm_ranges(
            &grouping,
            chunk_tokens_override,
            posting_data_size_bytes,
            pinned_v2_metadata.as_deref(),
        );
        let chunk_count = chunk_ranges.len();
        let chunk_concurrency = chunk_concurrency.clamp(1, PREWARM_MAX_CONCURRENCY);

        let read_build_start = Instant::now();
        let pinned_for_stream = &pinned_v2_metadata;
        stream::iter(chunk_ranges)
            .map(|(tok_start, tok_end)| {
                let state = state.as_ref();
                let grouping = &grouping;
                let warm_cache = &warm_cache;
                async move {
                    if use_packed_groups {
                        let groups = self
                            .build_packed_chunk(
                                tok_start,
                                tok_end,
                                token_count,
                                grouping,
                                with_position,
                                inline_metadata,
                                posting_data_size_bytes,
                                total_postings,
                                direct_position_threshold_bytes,
                                warm_cache,
                                pinned_for_stream.clone(),
                            )
                            .await?;
                        for (start, end, group) in groups {
                            warm_cache
                                .insert_with_key(
                                    &posting_list_group_cache_key(start, end, self.has_impacts),
                                    Arc::new(group),
                                )
                                .await;
                        }
                    } else {
                        let state = state.expect(
                            "materialized prewarm must initialize posting-list build state",
                        );
                        let posting_lists = self
                            .build_chunk_postings(
                                tok_start,
                                tok_end,
                                with_position,
                                state,
                                ChunkPostingMode::Prewarm,
                            )
                            .await?;
                        self.publish_chunk_postings(
                            posting_lists,
                            grouping,
                            tok_start,
                            tok_end,
                            token_count,
                            with_position,
                        )
                        .await;
                    }
                    Result::Ok(())
                }
            })
            .buffer_unordered(chunk_concurrency)
            .try_collect::<()>()
            .await?;
        let read_build_elapsed = read_build_start.elapsed();

        info!(
            legacy_layout = self.is_legacy_layout(),
            with_position,
            token_count,
            chunk_count,
            chunk_tokens,
            chunk_concurrency,
            posting_data_size_bytes,
            read_build_ms = read_build_elapsed.as_secs_f64() * 1000.0,
            "posting list prewarm timing"
        );

        Ok(chunk_count)
    }

    pub(super) fn chunk_build_state_with_metadata(
        &self,
        pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    ) -> ChunkBuildState {
        let (offsets, legacy_max_scores, v2_metadata) = match &self.metadata {
            PostingMetadata::LegacyV1 {
                offsets,
                max_scores,
            } => (Some(offsets.clone()), max_scores.clone(), None),
            PostingMetadata::V2 { .. } => (None, None, pinned_v2_metadata),
        };
        ChunkBuildState {
            offsets: offsets.map(Arc::new),
            legacy_max_scores: legacy_max_scores.map(Arc::new),
            v2_metadata,
            posting_tail_codec: self.posting_tail_codec,
            block_size: self.block_size,
            positions_layout: self.positions_layout,
        }
    }

    /// Read one token-row chunk and build its posting lists off the runtime thread,
    /// returning both the posting lists and the underlying Arrow chunk batch byte
    /// size (which remains shared across Merge-mode slices until the whole chunk
    /// drops).
    pub(super) async fn build_chunk_postings_with_size(
        &self,
        tok_start: usize,
        tok_end: usize,
        with_position: bool,
        state: &ChunkBuildState,
        mode: ChunkPostingMode,
    ) -> Result<(Vec<(u32, PostingList)>, usize)> {
        let chunk_token_count = tok_end - tok_start;
        let chunk_batch = self
            .read_chunk_batch(tok_start, tok_end, with_position)
            .await?;
        let chunk_batch_bytes = chunk_batch.get_array_memory_size();

        let (chunk_offsets, chunk_end_row) = match state.offsets.as_ref() {
            Some(offsets) => {
                let end_row = offsets
                    .get(tok_end)
                    .copied()
                    .unwrap_or_else(|| self.reader.num_rows());
                (Some(offsets[tok_start..tok_end].to_vec()), end_row)
            }
            // V2 doesn't use chunk_end_row (one row per token); pass tok_end.
            None => (None, tok_end),
        };
        let legacy_max_scores = state.legacy_max_scores.clone();
        let v2_metadata = state.v2_metadata.clone();
        let posting_tail_codec = state.posting_tail_codec;
        let block_size = state.block_size;
        let positions_layout = state.positions_layout;
        let num_docs = self.modern_num_docs;
        let posting_lists = spawn_blocking(move || {
            let ctx = PostingBuildCtx {
                max_scores: v2_metadata
                    .as_deref()
                    .map(|m| m.max_scores.as_slice())
                    .or_else(|| legacy_max_scores.as_deref().map(|v| v.as_slice())),
                lengths: v2_metadata.as_deref().map(|m| m.lengths.as_slice()),
                posting_tail_codec,
                block_size,
                positions_layout,
            };
            let chunk = PostingChunk {
                tok_start,
                token_count: chunk_token_count,
                offsets: chunk_offsets.as_deref(),
                end_row: chunk_end_row,
            };
            let posting_lists = Self::build_posting_lists_chunk(chunk_batch, chunk, &ctx, mode)?;
            if let Some(num_docs) = num_docs {
                for (token_id, posting) in &posting_lists {
                    Self::validate_modern_posting(*token_id, posting, num_docs)?;
                }
            }
            Result::Ok(posting_lists)
        })
        .await
        .map_err(|err| {
            Error::internal(format!(
                "Failed to build chunk posting lists in blocking task: {err}"
            ))
        })??;
        for (token_id, _) in &posting_lists {
            self.publish_modern_posting_validated(*token_id).await?;
        }
        // The chunk yields its token range as contiguous ascending ids from
        // `tok_start`; the group publish path relies on this to index the lists.
        debug_assert_eq!(posting_lists.len(), chunk_token_count);
        debug_assert!(
            posting_lists
                .iter()
                .enumerate()
                .all(|(i, (token_id, _))| *token_id as usize == tok_start + i)
        );
        Ok((posting_lists, chunk_batch_bytes))
    }

    /// Read one token-row chunk and build its posting lists off the runtime thread.
    /// Shared buffers are retained only by that chunk's returned posting lists;
    /// callers bound the number of concurrently retained chunks.
    pub(super) async fn build_chunk_postings(
        &self,
        tok_start: usize,
        tok_end: usize,
        with_position: bool,
        state: &ChunkBuildState,
        mode: ChunkPostingMode,
    ) -> Result<Vec<(u32, PostingList)>> {
        self.build_chunk_postings_with_size(tok_start, tok_end, with_position, state, mode)
            .await
            .map(|(posting_lists, _)| posting_lists)
    }

    /// Build compact v2 groups directly from one posting-row chunk. Shared
    /// positions are stripped and published before group slicing so `shrink_to_fit`
    /// only copies posting columns and never retains or recopies position buffers.
    #[allow(clippy::too_many_arguments)]
    async fn build_packed_chunk(
        &self,
        tok_start: usize,
        tok_end: usize,
        token_count: usize,
        grouping: &PostingGrouping,
        with_position: bool,
        inline_metadata: bool,
        file_size_bytes: u64,
        total_postings: u64,
        direct_position_threshold_bytes: u64,
        warm_cache: &WeakLanceCache,
        pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    ) -> Result<Vec<(u32, u32, PostingListGroup)>> {
        debug_assert!(grouping.is_grouped());
        debug_assert!(!self.is_legacy_layout());

        let chunk_batch = self
            .read_and_publish_chunk_positions(
                tok_start,
                tok_end,
                with_position,
                file_size_bytes,
                total_postings,
                direct_position_threshold_bytes,
                warm_cache,
                pinned_v2_metadata.as_deref(),
            )
            .await?;
        let groups = grouping
            .ranges_for_chunk(tok_start, tok_end, token_count)
            .into_iter()
            .map(|(start, end)| {
                (
                    start,
                    end,
                    chunk_batch.slice(start as usize - tok_start, (end - start) as usize),
                )
            })
            .collect();
        self.build_packed_groups(groups, inline_metadata, pinned_v2_metadata)
            .await
    }

    async fn build_planned_groups(
        &self,
        planned: Vec<PlannedPostingGroup>,
        inline_metadata: bool,
        pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
        raw_chunk_permit: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> Result<Vec<(u32, u32, PostingListGroup)>> {
        if planned
            .iter()
            .all(|item| matches!(item, PlannedPostingGroup::Prebuilt(..)))
        {
            drop(raw_chunk_permit);
            let mut groups = Vec::with_capacity(planned.len());
            for item in planned {
                let PlannedPostingGroup::Prebuilt(start, end, group) = item else {
                    unreachable!();
                };
                for token_id in start..end {
                    self.publish_modern_posting_validated(token_id).await?;
                }
                groups.push((start, end, *group));
            }
            return Ok(groups);
        }
        let posting_tail_codec = self.posting_tail_codec;
        let block_size = self.block_size;
        let num_docs = self.modern_num_docs;
        let loaded = pinned_v2_metadata.ok_or_else(|| {
            Error::internal("packed prewarm requires loaded modern posting metadata")
        })?;
        let groups = spawn_blocking(move || {
            let mut groups = Vec::with_capacity(planned.len());
            for item in planned {
                match item {
                    PlannedPostingGroup::Prebuilt(start, end, group) => {
                        groups.push((start, end, *group));
                    }
                    PlannedPostingGroup::RawBatch(start, end, batch) => {
                        let group = PostingListGroup::new_compact_or_packed(
                            batch,
                            posting_tail_codec,
                            block_size,
                            inline_metadata,
                            Some(&loaded.max_scores[start as usize..end as usize]),
                            Some(&loaded.lengths[start as usize..end as usize]),
                            num_docs.map(|n| (start, n)),
                        )?;
                        groups.push((start, end, group));
                    }
                    PlannedPostingGroup::MixedCompact {
                        start,
                        end,
                        data,
                        fallback_batch,
                        num_slots,
                        num_singletons,
                        num_wide_freqs,
                        flags,
                    } => {
                        let group = PostingListGroup::from_compact_data(
                            data,
                            Some(fallback_batch),
                            num_slots,
                            num_singletons,
                            num_wide_freqs,
                            posting_tail_codec,
                            block_size,
                            flags,
                        )?;
                        if let Some(num_docs) = num_docs {
                            group.validate_modern_doc_ids(
                                start,
                                Some(&loaded.lengths[start as usize..end as usize]),
                                num_docs,
                            )?;
                        }
                        groups.push((start, end, group));
                    }
                }
            }
            // All `RawBatch` Arrow slices from this chunk have been deep-copied
            // and dropped; release the shared staging permit immediately.
            drop(raw_chunk_permit);
            Result::Ok(groups)
        })
        .await
        .map_err(|err| {
            Error::internal(format!(
                "Failed to build packed prewarm posting groups in blocking task: {err}"
            ))
        })??;
        for (start, end, _) in &groups {
            for token_id in *start..*end {
                self.publish_modern_posting_validated(token_id).await?;
            }
        }
        Ok(groups)
    }

    async fn build_packed_groups(
        &self,
        batches: Vec<PostingGroupBatch>,
        inline_metadata: bool,
        pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    ) -> Result<Vec<(u32, u32, PostingListGroup)>> {
        let posting_tail_codec = self.posting_tail_codec;
        let block_size = self.block_size;
        let num_docs = self.modern_num_docs;
        let loaded = pinned_v2_metadata.ok_or_else(|| {
            Error::internal("packed prewarm requires loaded modern posting metadata")
        })?;
        let groups = spawn_blocking(move || {
            let mut groups = Vec::with_capacity(batches.len());
            for (start, end, batch) in batches {
                let group = PostingListGroup::new_compact_or_packed(
                    batch,
                    posting_tail_codec,
                    block_size,
                    inline_metadata,
                    Some(&loaded.max_scores[start as usize..end as usize]),
                    Some(&loaded.lengths[start as usize..end as usize]),
                    num_docs.map(|n| (start, n)),
                )?;
                groups.push((start, end, group));
            }
            Result::Ok(groups)
        })
        .await
        .map_err(|err| {
            Error::internal(format!(
                "Failed to build packed prewarm posting groups in blocking task: {err}"
            ))
        })??;
        for (start, end, _) in &groups {
            for token_id in *start..*end {
                self.publish_modern_posting_validated(token_id).await?;
            }
        }
        Ok(groups)
    }

    /// Strip positions into their own per-token cache entries (the posting cache
    /// holds positions-free lists), then populate the same cache keys the read
    /// path uses: grouped entries when grouping is active, per-token entries
    /// otherwise. Called once per chunk; the chunk's lists drop on return.
    async fn publish_chunk_postings(
        &self,
        posting_lists: Vec<(u32, PostingList)>,
        grouping: &PostingGrouping,
        tok_start: usize,
        tok_end: usize,
        token_count: usize,
        with_position: bool,
    ) {
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        match grouping {
            PostingGrouping::None => {
                for (token_id, mut posting_list) in posting_lists {
                    self.cache_positions(&warm_cache, &mut posting_list, token_id, with_position)
                        .await;
                    warm_cache
                        .insert_with_key(
                            &posting_list_cache_key(token_id, self.has_impacts),
                            Arc::new(posting_list),
                        )
                        .await;
                }
            }
            PostingGrouping::SyntheticFixed { .. } | PostingGrouping::Bytes { .. } => {
                let mut chunk_postings = Vec::with_capacity(posting_lists.len());
                for (token_id, mut posting_list) in posting_lists {
                    self.cache_positions(&warm_cache, &mut posting_list, token_id, with_position)
                        .await;
                    chunk_postings.push(posting_list);
                }
                // Chunk is group-aligned, so every group starting in it also ends
                // in it; `chunk_postings[i]` is token `tok_start + i`. The last
                // group's `end` derives from `token_count`, matching the read path
                // so both produce identical `PostingListGroupKey`s.
                for (start, end) in grouping.ranges_for_chunk(tok_start, tok_end, token_count) {
                    let start_usize = start as usize;
                    let lo = start_usize - tok_start;
                    let hi = end as usize - tok_start;
                    let group = PostingListGroup::new(chunk_postings[lo..hi].to_vec());
                    warm_cache
                        .insert_with_key(
                            &posting_list_group_cache_key(start, end, self.has_impacts),
                            Arc::new(group),
                        )
                        .await;
                }
            }
        }
    }

    /// Move a posting list's positions (when present and requested) into the
    /// dedicated per-token position cache, leaving the posting list positions-free.
    async fn cache_positions(
        &self,
        warm_cache: &WeakLanceCache,
        posting_list: &mut PostingList,
        token_id: u32,
        with_position: bool,
    ) {
        if with_position && let Some(positions) = posting_list.take_positions() {
            warm_cache
                .insert_with_key(
                    &PositionKey { token_id },
                    Arc::new(Positions::new(positions)),
                )
                .await;
        }
    }

    /// Cheap `invert.lance` size estimate (file length from object metadata, no
    /// data read), used to size bounded posting-list reads. Falls back to a
    /// row-count proxy when the reader can't surface the length (legacy v1).
    pub(crate) fn posting_data_size_bytes(&self) -> u64 {
        if let Some(size) = self.reader.file_size_bytes() {
            return size;
        }
        // Fallback proxy for readers that don't cache their file length: just needs
        // to be monotonic in partition size.
        const ESTIMATED_BYTES_PER_ROW: u64 = 16;
        (self.reader.num_rows() as u64).saturating_mul(ESTIMATED_BYTES_PER_ROW)
    }

    /// Visit every posting list in ascending token-id order while reading the
    /// partition in bounded chunks. This is used by index merge/finalization:
    /// a whole-partition Arrow batch can overflow 32-bit list offsets even
    /// though every individual posting row is valid.
    pub(super) async fn for_each_posting_list_chunked<F>(
        &self,
        with_position: bool,
        chunk_tokens_override: Option<usize>,
        max_list_children_override: Option<u64>,
        legacy_position_concurrency: usize,
        mut strict_budget: Option<(usize, usize, usize)>,
        mut visit: F,
    ) -> Result<usize>
    where
        F: FnMut(PostingList, usize, usize) -> Result<usize>,
    {
        if let Some((budget, live_bytes, worst_case_chunk_read)) = strict_budget {
            let needed = live_bytes.saturating_add(worst_case_chunk_read);
            if needed > budget {
                return Err(remap_budget::refusal(format!(
                    "FTS legacy posting decode pre-metadata read requires {needed} bytes \
                     (live={live_bytes}, chunk_bound={worst_case_chunk_read}), exceeding \
                     strict budget {budget} bytes"
                )));
            }
        }
        let pinned_v2 = self.ensure_v2_metadata_pinned().await?;
        let token_count = self.len();
        let chunk_tokens = chunk_tokens_override
            .unwrap_or_else(|| {
                posting_read_chunk_tokens(token_count, self.posting_data_size_bytes())
            })
            .max(1);
        let max_list_children = max_list_children_override
            .unwrap_or(POSTING_READ_MAX_LIST_CHILDREN)
            .max(1);
        let chunk_ranges = self.posting_read_chunk_ranges_with_byte_target_and_metadata(
            chunk_tokens,
            max_list_children,
            with_position,
            None,
            pinned_v2.as_deref(),
        )?;
        let chunk_count = chunk_ranges.len();
        let state = self.chunk_build_state_with_metadata(pinned_v2);

        if strict_budget.is_none()
            && legacy_position_concurrency > 1
            && with_position
            && matches!(&self.metadata, PostingMetadata::V2 { .. })
            && matches!(self.positions_layout, PositionsLayout::LegacyPerDoc)
        {
            let read_build_start = Instant::now();
            debug!(
                token_count,
                chunk_count,
                legacy_position_concurrency,
                "legacy per-document posting merge reads started"
            );
            let mut posting_chunks = stream::iter(chunk_ranges)
                .map(|(tok_start, tok_end)| {
                    self.build_chunk_postings(
                        tok_start,
                        tok_end,
                        with_position,
                        &state,
                        ChunkPostingMode::Merge,
                    )
                })
                // Keep token order while allowing singleton remote reads to overlap.
                .buffered(legacy_position_concurrency);
            while let Some(posting_lists) = posting_chunks.try_next().await? {
                for (_, posting_list) in posting_lists {
                    let _ = visit(posting_list, 0, 0)?;
                }
            }
            debug!(
                token_count,
                chunk_count,
                legacy_position_concurrency,
                read_build_ms = read_build_start.elapsed().as_secs_f64() * 1000.0,
                "legacy per-document posting merge reads finished"
            );
            return Ok(chunk_count);
        }

        for (tok_start, tok_end) in chunk_ranges {
            if let Some((budget, live_bytes, worst_case_chunk_read)) = strict_budget {
                let needed = live_bytes.saturating_add(worst_case_chunk_read);
                if needed > budget {
                    return Err(remap_budget::refusal(format!(
                        "FTS legacy posting decode chunk {tok_start}..{tok_end} requires \
                         {needed} bytes (live={live_bytes}, chunk_bound={worst_case_chunk_read}), \
                         exceeding strict budget {budget} bytes"
                    )));
                }
            }
            let (posting_lists, chunk_batch_bytes) = self
                .build_chunk_postings_with_size(
                    tok_start,
                    tok_end,
                    with_position,
                    &state,
                    ChunkPostingMode::Merge,
                )
                .await?;
            // Merge-mode slices share the underlying Arrow chunk backing
            // buffers until the final slice in `posting_lists` drops, so keep
            // the full chunk byte footprint charged across the entire chunk.
            let retained_chunk_bytes = if strict_budget.is_some() {
                let vec_cap = posting_lists
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(u32, PostingList)>());
                let summed_slices = posting_lists
                    .iter()
                    .fold(0usize, |acc, (_, pl)| acc.saturating_add(pl.deep_size_of()));
                vec_cap.saturating_add(chunk_batch_bytes.max(summed_slices))
            } else {
                0
            };
            for (_, posting_list) in posting_lists {
                let live_bytes = strict_budget.map_or(0, |(_, live, _)| live);
                let delta = visit(posting_list, live_bytes, retained_chunk_bytes)?;
                if let Some((_, ref mut live, _)) = strict_budget {
                    *live = live.saturating_add(delta);
                }
            }
        }
        Ok(chunk_count)
    }

    #[cfg(test)]
    pub(super) async fn build_chunk_postings_for_test(
        &self,
        tok_start: usize,
        tok_end: usize,
        with_position: bool,
        mode: ChunkPostingMode,
    ) -> Result<Vec<PostingList>> {
        let pinned_v2 = self.ensure_v2_metadata_pinned().await?;
        let state = self.chunk_build_state_with_metadata(pinned_v2);
        self.build_chunk_postings(tok_start, tok_end, with_position, &state, mode)
            .await
            .map(|postings| postings.into_iter().map(|(_, posting)| posting).collect())
    }

    /// Plan merge reads by both token count and the child-value count of the
    /// widest projected `List<i32>` column. V2/V3 posting lengths determine
    /// posting blocks, position-block offsets, and impact entries exactly.
    /// Compressed V1 positions use nested per-document lists whose child count
    /// is not available in metadata, so those reads stay at one token per batch.
    /// For row-based legacy indexes, persisted posting row offsets provide the
    /// best available bound.
    pub(super) fn posting_read_chunk_ranges_with_byte_target_and_metadata(
        &self,
        max_tokens: usize,
        max_list_children: u64,
        with_position: bool,
        target_chunk_bytes: Option<u64>,
        pinned_v2_metadata: Option<&LoadedPostingMetadata>,
    ) -> Result<Vec<(usize, usize)>> {
        if with_position
            && matches!(&self.metadata, PostingMetadata::V2 { .. })
            && matches!(self.positions_layout, PositionsLayout::LegacyPerDoc)
        {
            return Ok((0..self.len())
                .map(|token_id| (token_id, token_id + 1))
                .collect());
        }

        let weighted_budget = target_chunk_bytes.and_then(|target_bytes| {
            let file_size_bytes = self.posting_data_size_bytes();
            let loaded = pinned_v2_metadata?;
            let total_postings: u64 = loaded.lengths.iter().map(|&len| u64::from(len)).sum();
            (target_bytes > 0 && file_size_bytes > 0 && total_postings > 0).then_some((
                loaded.lengths.as_slice(),
                file_size_bytes,
                total_postings,
                target_bytes,
            ))
        });

        let mut ranges = Vec::new();
        let mut tok_start = 0usize;
        while tok_start < self.len() {
            let mut tok_end = tok_start;
            let mut list_children = 0u64;
            let mut chunk_bytes = 0u64;
            while tok_end < self.len() && tok_end - tok_start < max_tokens {
                let next_children =
                    self.max_list_children_for_token(tok_end, with_position, pinned_v2_metadata);
                if next_children > max_list_children {
                    return Err(Error::index(format!(
                        "posting token {tok_end} requires {next_children} List child values, exceeding the per-batch limit {max_list_children}"
                    )));
                }
                if tok_end > tok_start
                    && list_children.saturating_add(next_children) > max_list_children
                {
                    break;
                }
                if let Some((lengths, file_size_bytes, total_postings, target_bytes)) =
                    weighted_budget
                {
                    let next_bytes =
                        estimated_token_bytes(lengths[tok_end], file_size_bytes, total_postings);
                    if tok_end > tok_start && chunk_bytes.saturating_add(next_bytes) > target_bytes
                    {
                        break;
                    }
                    chunk_bytes = chunk_bytes.saturating_add(next_bytes);
                }
                list_children = list_children.saturating_add(next_children);
                tok_end += 1;
                if list_children >= max_list_children {
                    break;
                }
            }
            ranges.push((tok_start, tok_end));
            tok_start = tok_end;
        }
        Ok(ranges)
    }

    fn max_list_children_for_token(
        &self,
        token_id: usize,
        with_position: bool,
        pinned_v2_metadata: Option<&LoadedPostingMetadata>,
    ) -> u64 {
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let start = offsets[token_id];
                let end = offsets
                    .get(token_id + 1)
                    .copied()
                    .unwrap_or_else(|| self.reader.num_rows());
                (end - start) as u64
            }
            PostingMetadata::V2 { .. } => {
                let loaded = pinned_v2_metadata
                    .expect("v2 metadata must be loaded before planning chunked posting reads");
                let posting_length = u64::from(loaded.lengths[token_id]);
                let posting_blocks = posting_length.div_ceil(self.block_size as u64);
                let impact_entries = self.has_impacts.then(|| {
                    posting_blocks
                        .saturating_add(posting_blocks.div_ceil(IMPACT_LEVEL1_BLOCKS as u64))
                });
                let position_offsets = (with_position
                    && matches!(self.positions_layout, PositionsLayout::SharedStream(_)))
                .then_some(posting_blocks);
                let legacy_position_docs = (with_position
                    && matches!(self.positions_layout, PositionsLayout::LegacyPerDoc))
                .then_some(posting_length);
                impact_entries
                    .into_iter()
                    .chain(position_offsets)
                    .chain(legacy_position_docs)
                    .chain(std::iter::once(posting_blocks))
                    .max()
                    .unwrap_or(0)
            }
        }
    }

    /// Sync lookup of `(max_score, length)` from the bulk-loaded metadata.
    /// Only safe after [`Self::ensure_metadata_loaded`]; callers that hold
    /// the loaded reference (e.g. chunked bulk reads and prewarm) use
    /// this to avoid the per-token IO path.
    #[cfg(test)]
    pub(super) fn bulk_metadata_for_token(&self, token_id: u32) -> (Option<f32>, Option<u32>) {
        match &self.metadata {
            PostingMetadata::LegacyV1 { max_scores, .. } => {
                (max_scores.as_ref().map(|m| m[token_id as usize]), None)
            }
            PostingMetadata::V2 { .. } => {
                let loaded = self.loaded_v2_metadata().expect(
                    "v2 metadata must be bulk-loaded before bulk_metadata_for_token; call ensure_metadata_loaded first",
                );
                (
                    Some(loaded.max_scores[token_id as usize]),
                    Some(loaded.lengths[token_id as usize]),
                )
            }
        }
    }

    /// The columns a token's positions are read from.
    fn position_columns(&self) -> &'static [&'static str] {
        match self.positions_layout {
            PositionsLayout::None => &[],
            PositionsLayout::LegacyPerDoc => &[POSITION_COL],
            PositionsLayout::SharedStream(_) => {
                &[COMPRESSED_POSITION_COL, POSITION_BLOCK_OFFSET_COL]
            }
        }
    }

    pub(super) async fn read_positions(
        &self,
        token_id: u32,
        metrics: &dyn MetricsCollector,
    ) -> Result<Held<Positions>> {
        #[cfg(test)]
        {
            let before = self.position_read_hooks.lock().unwrap().0.clone();
            if let Some(hook) = before {
                hook(token_id).await;
            }
        }
        let estimate = || async {
            if self.position_columns().is_empty() {
                return Ok(0);
            }
            self.reader
                .get()
                .await?
                .estimate_read(
                    &[self.posting_list_range(token_id)],
                    Some(self.position_columns()),
                )
                .await
        };
        let result = get_or_load(&self.index_cache, PositionKey { token_id }, metrics, estimate, || async move {
            let positions = match self.positions_layout {
                PositionsLayout::None => {
                    return Err(Error::invalid_input(
                        "position is not found but required for phrase queries, try recreating the index with position".to_owned(),
                    ));
                }
                PositionsLayout::LegacyPerDoc => {
                    let batch = self
                        .reader
                        .for_query(Some(metrics))
                        .await?
                        .read_range(self.posting_list_range(token_id), Some(self.position_columns()))
                        .await
                        .map_err(|e| match e {
                            Error::Schema { .. } => Error::invalid_input("position is not found but required for phrase queries, try recreating the index with position".to_owned()),
                            e => e,
                        })?;
                    CompressedPositionStorage::LegacyPerDoc(
                        batch[POSITION_COL].as_list::<i32>().value(0).as_list::<i32>().clone(),
                    )
                }
                PositionsLayout::SharedStream(codec) => {
                    let reader = self.reader.for_query(Some(metrics)).await?;
                    if whole_positions::enabled()
                        && !self.is_legacy_layout()
                        && let Some(stream) =
                            whole_positions::try_read(reader.as_ref(), token_id, codec).await?
                    {
                        return Ok(Positions::new(CompressedPositionStorage::SharedStream(stream)));
                    }
                    let batch = reader
                        .read_range(
                            self.posting_list_range(token_id),
                            Some(self.position_columns()),
                        )
                        .await
                        .map_err(|e| match e {
                            Error::Schema { .. } => Error::invalid_input("position is not found but required for phrase queries, try recreating the index with position".to_owned()),
                            e => e,
                        })?;
                    let offsets_list = batch[POSITION_BLOCK_OFFSET_COL]
                        .as_list::<i32>()
                        .value(0);
                    let offsets_slice = offsets_list
                        .as_primitive::<UInt32Type>()
                        .values();
                    let positions = batch[COMPRESSED_POSITION_COL].as_binary::<i64>();
                    let payload = positions.value(0);
                    struct AdmittedArrowPositionPayload {
                        bytes: bytes::Bytes,
                        _reservation: Arc<dyn IndexReader>,
                    }
                    impl AsRef<[u8]> for AdmittedArrowPositionPayload {
                        fn as_ref(&self) -> &[u8] {
                            self.bytes.as_ref()
                        }
                    }
                    let owned_bytes = (2 * std::mem::size_of::<usize>()
                        + std::mem::size_of::<AdmittedArrowPositionPayload>()
                        + std::mem::size_of_val(offsets_slice.as_ref()))
                    .checked_add(payload.len())
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(|| {
                        Error::backpressure("compressed position stream size overflows")
                    })?;
                    if let Some(stream_reservation) = reader.with_decode_budget(owned_bytes)? {
                        let block_offsets: Arc<[u32]> = Arc::from(offsets_slice.as_ref());
                        let copied = bytes::Bytes::copy_from_slice(payload);
                        drop((offsets_list, batch));
                        let bytes = bytes::Bytes::from_owner(AdmittedArrowPositionPayload {
                            bytes: copied,
                            _reservation: stream_reservation,
                        });
                        CompressedPositionStorage::SharedStream(
                            SharedPositionStream::new_admitted(codec, block_offsets, bytes),
                        )
                    } else {
                        let block_offsets = offsets_slice.to_vec();
                        let positions = positions.clone();
                        drop((offsets_list, batch));
                        CompressedPositionStorage::SharedStream(SharedPositionStream::from_arrow(
                            codec,
                            block_offsets,
                            positions,
                        ))
                    }
                }
            };
            Result::Ok(Positions::new(positions))
        }).await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        let (positions, _) = result?;
        #[cfg(test)]
        {
            let after = self.position_read_hooks.lock().unwrap().1.clone();
            if let Some(hook) = after {
                hook(token_id).await;
            }
        }
        Ok(positions)
    }

    fn posting_list_range(&self, token_id: u32) -> Range<usize> {
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let offset = offsets[token_id as usize];
                let posting_len = self.posting_len(token_id);
                offset..offset + posting_len
            }
            PostingMetadata::V2 { .. } => {
                let token_id = token_id as usize;
                token_id..token_id + 1
            }
        }
    }

    pub(super) fn posting_columns(&self, with_position: bool) -> Vec<&'static str> {
        let mut base_columns = if self.is_legacy_layout() {
            vec![ROW_ID, FREQUENCY_COL]
        } else {
            vec![POSTING_COL]
        };
        if with_position {
            match self.positions_layout {
                PositionsLayout::None => {}
                PositionsLayout::LegacyPerDoc => base_columns.push(POSITION_COL),
                PositionsLayout::SharedStream(_) => {
                    base_columns.push(COMPRESSED_POSITION_COL);
                    base_columns.push(POSITION_BLOCK_OFFSET_COL);
                }
            }
        }
        if self.has_impacts {
            base_columns.push(IMPACT_COL);
        }
        base_columns
    }
}

/// Controls whether posting lists retain their read chunk's Arrow buffers.
#[derive(Clone, Copy, Debug)]
pub(super) enum ChunkPostingMode {
    /// Build independently-owned posting lists for the index cache.
    Prewarm,
    /// Share each read chunk until ordered merge consumption; compressed legacy
    /// positions may retain a bounded concurrent window of singleton chunks.
    Merge,
}

/// Loop-invariant state for [`PostingListReader::build_chunk_postings`].
/// Shares the pinned `Arc<LoadedPostingMetadata>` directly without cloning `Vec`s.
pub(super) struct ChunkBuildState {
    offsets: Option<Arc<Vec<usize>>>,
    legacy_max_scores: Option<Arc<Vec<f32>>>,
    v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
    positions_layout: PositionsLayout,
}

/// Chunk-invariant inputs to [`PostingListReader::build_posting_lists_chunk`]:
/// the per-partition codec/layout and the (shared, whole-partition) metadata
/// slices indexed by global token id. These don't change across chunks.
pub(super) struct PostingBuildCtx<'a> {
    max_scores: Option<&'a [f32]>,
    lengths: Option<&'a [u32]>,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
    positions_layout: PositionsLayout,
}

/// Per-chunk inputs to [`PostingListReader::build_posting_lists_chunk`]:
/// the token sub-range `[tok_start, tok_start + token_count)` and, for legacy
/// v1, the rebased offset slice plus the chunk's end row.
pub(super) struct PostingChunk<'a> {
    tok_start: usize,
    token_count: usize,
    /// Legacy v1 only: `offsets[tok_start..tok_start+token_count]` (no sentinel).
    offsets: Option<&'a [usize]>,
    /// Legacy v1 only: global row at which this chunk's posting rows end.
    end_row: usize,
}

type ReadChunkFn<'a> = Arc<
    dyn Fn(usize, usize) -> futures::future::BoxFuture<'a, Result<RecordBatch>> + Send + Sync + 'a,
>;
type BuildChunkFn<'a> = Arc<
    dyn Fn(
            Vec<PlannedPostingGroup>,
            Option<tokio::sync::OwnedSemaphorePermit>,
        ) -> futures::future::BoxFuture<'a, Result<Vec<u32>>>
        + Send
        + Sync
        + 'a,
>;

/// Plan one prewarm chunk in order and carry its staging semaphore permit into
/// the downstream blocking build whenever any emitted group is a
/// [`PlannedPostingGroup::RawBatch`] (whose Arrow slices still retain
/// references to the read chunk's child values buffer until
/// `build_planned_groups` deep-copies them). Otherwise drop the permit
/// immediately after planning.
#[allow(clippy::too_many_arguments)]
async fn plan_byte_group_chunk(
    planner: Arc<std::sync::Mutex<ByteGroupPlanner>>,
    pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    inline_metadata: bool,
    num_docs: Option<usize>,
    start: usize,
    end: usize,
    batch: RecordBatch,
    last: bool,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> Result<(
    Vec<PlannedPostingGroup>,
    Option<tokio::sync::OwnedSemaphorePermit>,
)> {
    spawn_blocking(move || {
        let planned = {
            let mut planner = planner.lock().map_err(|error| {
                Error::internal(format!("posting group planner lock poisoned: {error}"))
            })?;
            let ext_scores = pinned_v2_metadata
                .as_deref()
                .filter(|meta| end <= meta.max_scores.len())
                .map(|meta| &meta.max_scores[start..end]);
            let ext_lens = pinned_v2_metadata
                .as_deref()
                .filter(|meta| end <= meta.lengths.len())
                .map(|meta| &meta.lengths[start..end]);
            planner.push_planned_with_metadata(
                batch,
                last,
                ext_scores,
                ext_lens,
                inline_metadata,
                num_docs,
            )
        }?;
        // `RawBatch` Arrow slices retain references to the read chunk's child
        // values buffer until `build_planned_groups` deep-copies them into
        // packed cache entries; carry the staging permit into blocking build
        // whenever any `RawBatch` is emitted, and drop immediately otherwise.
        let retains_raw = planned
            .iter()
            .any(|group| matches!(group, PlannedPostingGroup::RawBatch(..)));
        let carried_permit = if retains_raw {
            Some(permit)
        } else {
            drop(permit);
            None
        };
        Result::Ok((planned, carried_permit))
    })
    .await
    .map_err(|error| {
        Error::internal(format!(
            "failed to plan byte-bounded posting groups: {error}"
        ))
    })?
}

/// Runs the bounded chunked byte-group prewarm pipeline:
///   reads (buffered `read_concurrency`) -> 1-slot handoff channel -> ordered
///   production `ByteGroupPlanner` + permit carry -> concurrent build/publish
///   (buffered `effective_concurrency`).
///
/// A shared `Semaphore(read_concurrency + 1)` caps live raw chunks across
/// in-flight reads, the 1-slot channel, active planning, and any downstream
/// `RawBatch` blocking build that still retains Arrow slices of the read chunk.
#[allow(clippy::too_many_arguments)]
async fn run_bounded_byte_group_pipeline<'a>(
    ranges: Vec<(usize, usize)>,
    token_count: usize,
    read_concurrency: usize,
    effective_concurrency: usize,
    planner: Arc<std::sync::Mutex<ByteGroupPlanner>>,
    pinned_v2_metadata: Option<Arc<LoadedPostingMetadata>>,
    inline_metadata: bool,
    num_docs: Option<usize>,
    read_chunk: ReadChunkFn<'a>,
    build_chunk: BuildChunkFn<'a>,
) -> Result<Vec<Vec<u32>>> {
    let chunk_budget = Arc::new(tokio::sync::Semaphore::new(read_concurrency + 1));
    let reads = stream::iter(ranges)
        .map(move |(start, end)| {
            let chunk_budget = chunk_budget.clone();
            let read_chunk = read_chunk.clone();
            async move {
                let permit = chunk_budget.acquire_owned().await.map_err(|_| {
                    Error::internal("prewarm chunk budget semaphore closed unexpectedly")
                })?;
                read_chunk(start, end)
                    .await
                    .map(|batch| (start, end, batch, end == token_count, permit))
            }
        })
        .buffered(read_concurrency);
    let (read_tx, read_rx) = tokio::sync::mpsc::channel(1);
    let read_driver = async move {
        futures::pin_mut!(reads);
        loop {
            tokio::select! {
                biased;
                _ = read_tx.closed() => break,
                next = reads.next() => {
                    let Some(item) = next else { break };
                    let is_err = item.is_err();
                    if read_tx.send(item).await.is_err() || is_err {
                        break;
                    }
                }
            }
        }
    };
    let ordered_reads = stream::unfold(read_rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let prepared = ordered_reads.then(move |result| {
        let planner = planner.clone();
        let pinned_v2_metadata = pinned_v2_metadata.clone();
        async move {
            let (start, end, batch, last, permit) = result?;
            plan_byte_group_chunk(
                planner,
                pinned_v2_metadata,
                inline_metadata,
                num_docs,
                start,
                end,
                batch,
                last,
                permit,
            )
            .await
        }
    });
    let consume_driver = async move {
        let published = prepared
            .map(move |result| {
                let build_chunk = build_chunk.clone();
                async move {
                    let (planned, permit) = result?;
                    build_chunk(planned, permit).await
                }
            })
            .buffered(effective_concurrency);
        futures::pin_mut!(published);
        let mut outputs = Vec::new();
        while let Some(out) = published.try_next().await? {
            outputs.push(out);
        }
        Result::Ok(outputs)
    };
    let ((), outputs) = futures::future::join(read_driver, consume_driver).await;
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;
    use tokio::sync::Notify;

    struct ReleaseWatchOnDrop(tokio::sync::watch::Sender<bool>);

    impl Drop for ReleaseWatchOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(true);
        }
    }

    fn make_test_posting_batch(start: usize, rows: usize, singleton: bool) -> RecordBatch {
        let mut posting_builder = ListBuilder::new(LargeBinaryBuilder::new());
        let mut scores = Vec::with_capacity(rows);
        let mut lengths = Vec::with_capacity(rows);
        for offset in 0..rows {
            let doc_id = (start + offset) as u32;
            if singleton {
                let mut block = [0u8; 8];
                block[..4].copy_from_slice(&doc_id.to_le_bytes());
                block[4..].copy_from_slice(&1u32.to_le_bytes());
                posting_builder.values().append_value(block);
                lengths.push(1u32);
            } else {
                // Multi-doc payload that stays on the fallback/RawBatch path.
                let mut block = [0u8; 16];
                block[..4].copy_from_slice(&doc_id.to_le_bytes());
                block[4..8].copy_from_slice(&2u32.to_le_bytes());
                block[8..12].copy_from_slice(&(doc_id + 1).to_le_bytes());
                block[12..16].copy_from_slice(&1u32.to_le_bytes());
                posting_builder.values().append_value(block);
                lengths.push(2u32);
            }
            posting_builder.append(true);
            scores.push(1.0f32);
        }
        let posting_array: ArrayRef = Arc::new(posting_builder.finish());
        let schema = Arc::new(Schema::new(vec![
            Field::new(POSTING_COL, posting_array.data_type().clone(), false),
            Field::new(MAX_SCORE_COL, DataType::Float32, false),
            Field::new(LENGTH_COL, DataType::UInt32, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                posting_array,
                Arc::new(Float32Array::from(scores)),
                Arc::new(UInt32Array::from(lengths)),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_bounded_prewarm_pipeline_caps_live_raw_chunks_under_delayed_build() {
        const CHUNKS: usize = 8;
        const ROWS_PER_CHUNK: usize = 8;
        let token_count = CHUNKS * ROWS_PER_CHUNK;
        let ranges: Vec<(usize, usize)> = (0..CHUNKS)
            .map(|c| (c * ROWS_PER_CHUNK, (c + 1) * ROWS_PER_CHUNK))
            .collect();

        for (read_concurrency, effective_concurrency) in
            [(2usize, 4usize), (2usize, 2usize), (1usize, 1usize)]
        {
            let live = Arc::new(AtomicUsize::new(0));
            let max_live = Arc::new(AtomicUsize::new(0));
            let built_chunks = Arc::new(AtomicUsize::new(0));
            let chunk0_in_build = Arc::new(Notify::new());
            let (release_tx, release_rx) = tokio::sync::watch::channel(false);

            let releaser = {
                let entered = chunk0_in_build.clone();
                let live = live.clone();
                let max_live = max_live.clone();
                tokio::spawn(async move {
                    let release_guard = ReleaseWatchOnDrop(release_tx);
                    tokio::time::timeout(Duration::from_secs(5), entered.notified())
                        .await
                        .expect("timed out waiting for chunk 0 to enter delayed RawBatch build");
                    // Give the read driver ample opportunity to over-allocate if
                    // production `plan_byte_group_chunk` dropped the permit early.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let observed_live = live.load(Ordering::SeqCst);
                    let observed_max_live = max_live.load(Ordering::SeqCst);
                    // Always release all waiting builds before assertions so a
                    // failure cannot leave the pipeline blocked indefinitely.
                    drop(release_guard);
                    assert!(
                        observed_live <= read_concurrency + 1,
                        "live raw chunks ({observed_live}) exceeded cap ({}) while RawBatch builds were delayed (read={}, eff={})",
                        read_concurrency + 1,
                        read_concurrency,
                        effective_concurrency
                    );
                    assert!(
                        observed_max_live <= read_concurrency + 1,
                        "max live raw chunks ({observed_max_live}) exceeded cap ({}) (read={}, eff={})",
                        read_concurrency + 1,
                        read_concurrency,
                        effective_concurrency
                    );
                })
            };

            let live_for_read = live.clone();
            let max_for_read = max_live.clone();
            let read_chunk: ReadChunkFn<'static> = Arc::new(move |start, end| {
                let live = live_for_read.clone();
                let max_live = max_for_read.clone();
                Box::pin(async move {
                    let cur = live.fetch_add(1, Ordering::SeqCst) + 1;
                    max_live.fetch_max(cur, Ordering::SeqCst);
                    Ok(make_test_posting_batch(start, end - start, false))
                })
            });

            let live_for_build = live.clone();
            let built_for_build = built_chunks.clone();
            let entered_for_build = chunk0_in_build.clone();
            let build_chunk: BuildChunkFn<'static> = Arc::new(move |planned, permit| {
                let live = live_for_build.clone();
                let built = built_for_build.clone();
                let entered = entered_for_build.clone();
                let mut release_rx = release_rx.clone();
                Box::pin(async move {
                    let chunk_idx = built.fetch_add(1, Ordering::SeqCst);
                    assert!(
                        planned
                            .iter()
                            .any(|group| matches!(group, PlannedPostingGroup::RawBatch(..))),
                        "expected production planner to emit RawBatch groups for chunk {chunk_idx}"
                    );
                    assert!(
                        permit.is_some(),
                        "production plan_byte_group_chunk must retain staging permit for RawBatch chunk {chunk_idx}"
                    );
                    if chunk_idx == 0 {
                        entered.notify_one();
                    }
                    // Delay all builds until the releaser observes peak live raw
                    // chunks, so any early permit drop in `plan_byte_group_chunk`
                    // immediately overflows `live > read_concurrency + 1`.
                    tokio::time::timeout(
                        Duration::from_secs(5),
                        release_rx.wait_for(|&released| released),
                    )
                    .await
                    .expect("timed out waiting for releaser to unblock RawBatch builds")
                    .expect("release watch channel closed unexpectedly");
                    let ends: Vec<u32> = planned
                        .iter()
                        .map(|group| match group {
                            PlannedPostingGroup::RawBatch(_, end, _)
                            | PlannedPostingGroup::Prebuilt(_, end, _)
                            | PlannedPostingGroup::MixedCompact { end, .. } => *end,
                        })
                        .collect();
                    // Drop RawBatch slices before releasing the carried permit,
                    // matching `build_planned_groups`.
                    drop(planned);
                    live.fetch_sub(1, Ordering::SeqCst);
                    drop(permit);
                    Ok(ends)
                })
            });

            // Fixed-byte planner (`max_bytes = 64`) emits `RawBatch` groups on
            // every chunk through the production `plan_byte_group_chunk` path.
            let planner = Arc::new(std::sync::Mutex::new(ByteGroupPlanner::new(64)));
            let outputs = tokio::time::timeout(
                Duration::from_secs(10),
                run_bounded_byte_group_pipeline(
                    ranges.clone(),
                    token_count,
                    read_concurrency,
                    effective_concurrency,
                    planner,
                    None,
                    true,
                    None,
                    read_chunk,
                    build_chunk,
                ),
            )
            .await
            .expect("bounded prewarm pipeline timed out")
            .unwrap();

            releaser.await.unwrap();
            let flattened: Vec<u32> = outputs.into_iter().flatten().collect();
            assert_eq!(flattened.last().copied(), Some(token_count as u32));
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert!(
                max_live.load(Ordering::SeqCst) <= read_concurrency + 1,
                "max_live={} exceeded cap={} for read_concurrency={}",
                max_live.load(Ordering::SeqCst),
                read_concurrency + 1,
                read_concurrency
            );
        }

        // Verify the adaptive singleton-only path drops the permit immediately
        // after planning (`permit.is_none()`), because no `RawBatch` slices
        // retain the raw read chunk's child values buffer.
        const ADAPTIVE_ROWS_PER_CHUNK: usize = 24;
        let adaptive_token_count = CHUNKS * ADAPTIVE_ROWS_PER_CHUNK;
        let adaptive_ranges: Vec<(usize, usize)> = (0..CHUNKS)
            .map(|c| {
                (
                    c * ADAPTIVE_ROWS_PER_CHUNK,
                    (c + 1) * ADAPTIVE_ROWS_PER_CHUNK,
                )
            })
            .collect();
        let adaptive_chunks = Arc::new(AtomicUsize::new(0));
        let adaptive_for_build = adaptive_chunks.clone();
        let read_singletons: ReadChunkFn<'static> = Arc::new(|start, end| {
            Box::pin(async move { Ok(make_test_posting_batch(start, end - start, true)) })
        });
        let build_singletons: BuildChunkFn<'static> = Arc::new(move |planned, permit| {
            let adaptive_chunks = adaptive_for_build.clone();
            Box::pin(async move {
                assert!(
                    !planned.is_empty()
                        && planned
                            .iter()
                            .all(|group| matches!(group, PlannedPostingGroup::Prebuilt(..))),
                    "expected canonical singleton chunks to emit only Prebuilt groups"
                );
                assert!(
                    permit.is_none(),
                    "production plan_byte_group_chunk must release staging permit immediately when no RawBatch is emitted"
                );
                adaptive_chunks.fetch_add(1, Ordering::SeqCst);
                Ok(planned
                    .into_iter()
                    .map(|group| match group {
                        PlannedPostingGroup::RawBatch(_, end, _)
                        | PlannedPostingGroup::Prebuilt(_, end, _)
                        | PlannedPostingGroup::MixedCompact { end, .. } => end,
                    })
                    .collect())
            })
        });
        // 24 canonical singleton rows/chunk (~672 B logical source > 512 B cap)
        // ensures every chunk emits multi-row Prebuilt compact singleton groups.
        let adaptive_planner = Arc::new(std::sync::Mutex::new(ByteGroupPlanner::new_adaptive(
            512,
            512,
            PostingTailCodec::Fixed32,
            MAX_POSTING_BLOCK_SIZE,
        )));
        let outputs = tokio::time::timeout(
            Duration::from_secs(10),
            run_bounded_byte_group_pipeline(
                adaptive_ranges,
                adaptive_token_count,
                2,
                2,
                adaptive_planner,
                None,
                true,
                None,
                read_singletons,
                build_singletons,
            ),
        )
        .await
        .expect("adaptive prewarm pipeline timed out")
        .unwrap();
        assert_eq!(adaptive_chunks.load(Ordering::SeqCst), CHUNKS);
        let flattened: Vec<u32> = outputs.into_iter().flatten().collect();
        assert_eq!(flattened.last().copied(), Some(adaptive_token_count as u32));
    }

    #[tokio::test]
    async fn test_bounded_prewarm_pipeline_cancels_reads_on_build_error() {
        const CHUNKS: usize = 8;
        const ROWS_PER_CHUNK: usize = 8;
        let token_count = CHUNKS * ROWS_PER_CHUNK;
        let ranges: Vec<(usize, usize)> = (0..CHUNKS)
            .map(|c| (c * ROWS_PER_CHUNK, (c + 1) * ROWS_PER_CHUNK))
            .collect();

        let built_chunks = Arc::new(AtomicUsize::new(0));
        let reads_started = Arc::new(AtomicUsize::new(0));
        let reads_for_read = reads_started.clone();
        let read_chunk: ReadChunkFn<'static> = Arc::new(move |start, end| {
            let reads_started = reads_for_read.clone();
            Box::pin(async move {
                reads_started.fetch_add(1, Ordering::SeqCst);
                Ok(make_test_posting_batch(start, end - start, false))
            })
        });
        let built_for_build = built_chunks.clone();
        let build_chunk: BuildChunkFn<'static> = Arc::new(move |planned, permit| {
            let built_chunks = built_for_build.clone();
            Box::pin(async move {
                let idx = built_chunks.fetch_add(1, Ordering::SeqCst);
                let ends: Vec<u32> = planned
                    .iter()
                    .map(|group| match group {
                        PlannedPostingGroup::RawBatch(_, end, _)
                        | PlannedPostingGroup::Prebuilt(_, end, _)
                        | PlannedPostingGroup::MixedCompact { end, .. } => *end,
                    })
                    .collect();
                drop(planned);
                drop(permit);
                if idx == 1 {
                    Err(Error::internal("injected build failure"))
                } else {
                    Ok(ends)
                }
            })
        });
        let planner = Arc::new(std::sync::Mutex::new(ByteGroupPlanner::new(64)));
        let err = tokio::time::timeout(
            Duration::from_secs(10),
            run_bounded_byte_group_pipeline(
                ranges,
                token_count,
                2,
                2,
                planner,
                None,
                true,
                None,
                read_chunk,
                build_chunk,
            ),
        )
        .await
        .expect("build-error pipeline test timed out")
        .unwrap_err();
        assert!(err.to_string().contains("injected build failure"));
        assert!(reads_started.load(Ordering::SeqCst) >= 2);
    }
}

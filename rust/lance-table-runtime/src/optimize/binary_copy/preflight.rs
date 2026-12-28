// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Zero-I/O metadata fail-fast check and bounded concurrent preflight for
//! binary-copy compaction.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_table::format::index_seed::SEED_META_KEY_PREFIX;
use lance_table::format::{DataFile, Fragment};

use super::{BinaryCopyInput, BinaryCopyInputs, seed_carry};
use crate::Table;
use crate::optimize::budget::ConstrainedCompactionPolicy;
use crate::optimize::io_pool::CompactionIoPool;
use crate::optimize::planning::{CompactionMode, CompactionOptions};

const MAX_PREFLIGHT_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const MAX_PREFLIGHT_WINDOW: usize = 64;
const MIN_BLOCK_SIZE_FLOOR: usize = 64 * 1024;

/// First data file whose Lance file version differs from `target`.
pub(in crate::optimize) fn first_binary_copy_version_mismatch(
    fragments: &[Fragment],
    target: ConcreteFileVersion,
) -> Result<Option<(String, ConcreteFileVersion)>> {
    for fragment in fragments {
        for data_file in fragment.referenced_lance_files() {
            let actual = data_file.file_version()?;
            if actual != target {
                return Ok(Some((data_file.path.clone(), actual)));
            }
        }
    }
    Ok(None)
}

enum PreflightItem<'a> {
    Ready(&'a DataFile, Box<BinaryCopyInput>),
    Disqualified,
    Cancelled,
}

async fn preflight_one_file<'a>(
    dataset: &Table,
    io_pool: &CompactionIoPool,
    cancelled: &AtomicBool,
    idx: usize,
    frag_id: u64,
    data_file: &'a DataFile,
    expected_column_count: usize,
) -> Result<PreflightItem<'a>> {
    if cancelled.load(Ordering::Acquire) {
        return Ok(PreflightItem::Cancelled);
    }
    let (slot, path) = io_pool.slot_for_data_file(dataset, data_file).await?;
    let _permit = slot
        .permits
        .acquire()
        .await
        .map_err(|_| Error::internal("compaction I/O pool semaphore closed"))?;
    if cancelled.load(Ordering::Acquire) {
        return Ok(PreflightItem::Cancelled);
    }
    let (scheduler, metadata) =
        CompactionIoPool::open_in_slot(&slot, &path, data_file, idx as u64).await?;
    if metadata.column_infos.len() != expected_column_count {
        log::debug!(
            "Binary copy disabled: data file '{}' in fragment {} has {} physical columns, expected {} for the current schema",
            data_file.path,
            frag_id,
            metadata.column_infos.len(),
            expected_column_count
        );
        cancelled.store(true, Ordering::Release);
        return Ok(PreflightItem::Disqualified);
    }
    if cancelled.load(Ordering::Acquire) {
        return Ok(PreflightItem::Cancelled);
    }
    // Binary copy only preserves page and column-buffer bytes; the output
    // footer (including global buffers) is regenerated. Extra global buffers
    // are allowed only when every one is a recognized zone write seed.
    if (metadata.file_buffers.len() > 1
        || metadata
            .file_schema
            .metadata
            .keys()
            .any(|key| key.starts_with(SEED_META_KEY_PREFIX)))
        && let Err(err) = seed_carry::extract_source_seeds(&metadata, &scheduler, data_file).await
    {
        log::debug!(
            "Binary copy disabled: extra global buffers cannot be handled safely: {}",
            err
        );
        cancelled.store(true, Ordering::Release);
        return Ok(PreflightItem::Disqualified);
    }
    Ok(PreflightItem::Ready(
        data_file,
        Box::new(BinaryCopyInput {
            scheduler,
            metadata,
        }),
    ))
}

struct PreflightPlan<'a> {
    files: Vec<(u64, &'a DataFile)>,
    base_ids: HashSet<Option<u32>>,
}

fn validate_preflight_metadata<'a>(
    dataset: &Table,
    options: &CompactionOptions,
    version: ConcreteFileVersion,
    fragments: &'a [Fragment],
) -> Result<Option<PreflightPlan<'a>>> {
    if version == ConcreteFileVersion::V1
        || first_binary_copy_version_mismatch(fragments, version)?.is_some()
    {
        return Ok(None);
    }
    if matches!(options.compaction_mode(), CompactionMode::Reencode) {
        log::debug!("Binary copy disabled: compaction mode is Reencode");
        return Ok(None);
    }
    if dataset
        .schema()
        .fields_pre_order()
        .any(|field| field.is_blob())
    {
        log::debug!("Binary copy disabled: dataset contains blob columns");
        return Ok(None);
    }
    if fragments.is_empty() {
        log::debug!("Binary copy disabled: no fragments to compact");
        return Ok(None);
    }
    if let Some(fragment) = fragments.iter().find(|fragment| fragment.files.is_empty()) {
        log::debug!(
            "Binary copy disabled: fragment {} has no data files",
            fragment.id
        );
        return Ok(None);
    }
    let ref_fields = &fragments[0].files[0].fields;
    let ref_cols = &fragments[0].files[0].column_indices;
    let (schema_fields, schema_column_indices) =
        file_versions::data_file_columns(version, dataset.schema());
    if ref_fields.as_ref() != schema_fields.as_slice()
        || ref_cols.as_ref() != schema_column_indices.as_slice()
    {
        log::debug!(
            "Binary copy disabled: data files do not use the dataset schema's physical column order"
        );
        return Ok(None);
    }

    let mut files = Vec::new();
    let mut base_ids = HashSet::new();
    for fragment in fragments {
        if !fragment.overlays.is_empty() {
            log::debug!(
                "Binary copy disabled: fragment {} has data overlays",
                fragment.id
            );
            return Ok(None);
        }
        if fragment.deletion_file.is_some() {
            log::debug!(
                "Binary copy disabled: fragment {} has a deletion file",
                fragment.id
            );
            return Ok(None);
        }
        for data_file in &fragment.files {
            if data_file.fields != *ref_fields || data_file.column_indices != *ref_cols {
                return Ok(None);
            }
            files.push((fragment.id, data_file));
            base_ids.insert(data_file.base_id);
        }
    }
    Ok(Some(PreflightPlan { files, base_ids }))
}

/// Validate binary-copy eligibility with a zero-I/O metadata pre-pass followed
/// by ordered, bounded concurrent preflight over a shared [`CompactionIoPool`].
pub(in crate::optimize) async fn prepare_binary_copy_with_policy<'a>(
    dataset: &Table,
    options: &CompactionOptions,
    fragments: &'a [Fragment],
    budget: usize,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Option<BinaryCopyInputs<'a>> {
    let io_pool = Arc::new(CompactionIoPool::new(constrained_policy));
    let mut inputs = BinaryCopyInputs::new(fragments, budget, io_pool.clone());
    let version = options.write_version(dataset);
    let check = async {
        let Some(PreflightPlan { files, base_ids }) =
            validate_preflight_metadata(dataset, options, version, fragments)?
        else {
            return Ok(false);
        };
        let expected_column_count: usize = dataset
            .schema()
            .fields
            .iter()
            .map(|field| file_versions::physical_column_count(version, field))
            .sum();
        let (max_parallelism, max_block_size) = io_pool.prewarm_bases(dataset, base_ids).await?;
        let preflight_window = if constrained_policy.is_some() {
            1
        } else {
            let mem_budget = budget.min(MAX_PREFLIGHT_MEMORY_BYTES);
            let mem_window = (mem_budget / max_block_size.max(MIN_BLOCK_SIZE_FLOOR)).max(1);
            max_parallelism
                .clamp(1, MAX_PREFLIGHT_WINDOW)
                .min(mem_window)
        };

        let cancelled = AtomicBool::new(false);
        let mut stream = futures::stream::iter(0..files.len())
            .map(|idx| {
                let (frag_id, df) = files[idx];
                preflight_one_file(
                    dataset,
                    &io_pool,
                    &cancelled,
                    idx,
                    frag_id,
                    df,
                    expected_column_count,
                )
            })
            .buffered(preflight_window);
        while let Some(item) = stream.next().await {
            match item {
                Ok(PreflightItem::Ready(df, input)) => inputs.retain(df, *input),
                Ok(PreflightItem::Disqualified) | Ok(PreflightItem::Cancelled) => {
                    return Ok(false);
                }
                Err(err) => {
                    cancelled.store(true, Ordering::Release);
                    return Err(err);
                }
            }
        }
        Ok(true)
    };
    check
        .await
        .unwrap_or_else(|err| {
            log::warn!("Binary copy disabled due to error: {}", err);
            false
        })
        .then_some(inputs)
}

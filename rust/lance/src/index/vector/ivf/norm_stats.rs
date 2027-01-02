// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector norm statistics propagation when synthesizing a root IVF `index.idx`
//! from a merged `auxiliary.idx`.

use std::collections::HashMap;
use std::sync::Arc;

use lance_core::{Error, Result, cache::LanceCache};
use lance_file::{
    reader::{FileReader as V2Reader, FileReaderOptions as V2ReaderOptions},
    writer::FileWriter as V2Writer,
};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME,
    vector::ivf::storage::{
        IVF_METADATA_KEY, IVF_VECTOR_NORM_STATS_KEY, VectorNormStats, reconcile_vector_norm_stats,
    },
};
use lance_io::{
    scheduler::ScanScheduler,
    storage::{Path, Storage},
    utils::CachedFileSize,
};
use prost::Message;

/// Propagates `lance:ivf:vector_norm_stats` onto a synthesized root `index.idx`
/// ONLY when `distance_type` is Dot, `auxiliary.idx` carries valid stats, and
/// every non-empty source shard verifies matching bounds/moments.
pub(super) async fn propagate_root_norm_stats(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    source_index_paths: &[Path],
    distance_type: &str,
    aux_metadata: &HashMap<String, String>,
    final_rows: u64,
    v2_writer: &mut V2Writer,
) -> Result<()> {
    if distance_type.eq_ignore_ascii_case("dot")
        && let Some(aux_stats) = VectorNormStats::try_parse_metadata(aux_metadata)
        && verify_root_norm_stats_against_sources(
            storage,
            scheduler,
            source_index_paths,
            &aux_stats,
            final_rows,
        )
        .await?
    {
        v2_writer.add_schema_metadata(IVF_VECTOR_NORM_STATS_KEY, aux_stats.to_metadata_json()?);
    }
    Ok(())
}

async fn verify_root_norm_stats_against_sources(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    source_index_paths: &[Path],
    aux_stats: &VectorNormStats,
    final_rows: u64,
) -> Result<bool> {
    if source_index_paths.is_empty() || final_rows == 0 {
        return Ok(false);
    }
    let mut source_stats: Vec<Option<VectorNormStats>> =
        Vec::with_capacity(source_index_paths.len());
    for partial_index_path in source_index_paths {
        let partial_aux_path = partial_index_path
            .parent()
            .unwrap_or_default()
            .join(INDEX_AUXILIARY_FILE_NAME);
        if !storage.exists(&partial_aux_path).await? {
            return Ok(false);
        }
        let aux_fh = scheduler
            .open_file(&partial_aux_path, &CachedFileSize::unknown())
            .await?;
        let partial_aux_reader = V2Reader::try_open(
            aux_fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let Some(aux_ivf_idx) = partial_aux_reader
            .metadata()
            .file_schema
            .metadata
            .get(IVF_METADATA_KEY)
        else {
            return Ok(false);
        };
        let aux_ivf_idx: u32 = aux_ivf_idx
            .parse()
            .map_err(|_| Error::index("IVF index parse error".to_string()))?;
        let aux_ivf_bytes = partial_aux_reader.read_global_buffer(aux_ivf_idx).await?;
        let aux_pb_ivf: lance_index::pb::Ivf = Message::decode(aux_ivf_bytes)?;
        let shard_rows: u64 = aux_pb_ivf.lengths.iter().map(|&l| u64::from(l)).sum();
        if shard_rows == 0 {
            continue;
        }
        if !storage.exists(partial_index_path).await? {
            return Ok(false);
        }
        let fh = scheduler
            .open_file(partial_index_path, &CachedFileSize::unknown())
            .await?;
        let partial_reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let idx_stats =
            VectorNormStats::try_parse_metadata(&partial_reader.metadata().file_schema.metadata);
        let partial_aux_stats = VectorNormStats::try_parse_metadata(
            &partial_aux_reader.metadata().file_schema.metadata,
        );
        let verified = match (idx_stats, partial_aux_stats) {
            (Some(s_idx), Some(s_aux))
                if s_idx.approx_eq(&s_aux) && s_idx.count.is_none_or(|c| c == shard_rows) =>
            {
                Some(s_idx)
            }
            _ => None,
        };
        source_stats.push(verified);
    }
    let Some(expected) =
        reconcile_vector_norm_stats(&source_stats, final_rows, aux_stats.count.is_some())
    else {
        return Ok(false);
    };
    Ok(expected.approx_eq(aux_stats))
}

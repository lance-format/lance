// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;

use lance_index::INDEX_FILE_NAME;
use lance_index::pb::Ivf;
use lance_index::vector::hnsw::{HnswMetadata, builder::HNSW_METADATA_KEY};
use lance_index::vector::ivf::storage::IVF_METADATA_KEY;
use lance_table::format::IndexMetadata;
use prost::Message;

use crate::{Dataset, Error, Result};

/// Stored HNSW graphs for one IVF segment.
///
/// See [Dataset::index_scan_statistics].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexScanHnswStatistics {
    /// Graph summaries keyed by IVF partition ID. Omitted IDs lack measurable
    /// graph metadata. A measured empty partition has a summary with zero nodes.
    pub partitions: BTreeMap<u32, IndexScanHnswPartitionStatistics>,
}

/// Physical counts from one partition's HNSW graph, including stale nodes.
///
/// See [Dataset::index_scan_statistics].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexScanHnswPartitionStatistics {
    /// Number of stored nodes at level zero.
    pub num_nodes: u64,
    /// Number of populated levels.
    pub num_levels: u64,
    /// Highest populated zero-based level. Absent for an empty graph.
    pub max_level: Option<u64>,
}

pub(in crate::index) async fn inspect_hnsw(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<IndexScanHnswStatistics>> {
    let store = dataset.object_store_for_index(segment).await?;
    let path = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let reader = match dataset
        .open_vector_index_metadata_reader(&store, &path, &segment.file_size_map())
        .await
    {
        // Legacy root files do not use the current IVF graph metadata layout.
        Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        }) => return Ok(None),
        result => result?,
    };

    let schema = &reader.schema().metadata;
    let Some(raw_graphs) = schema.get(HNSW_METADATA_KEY) else {
        return Ok(None);
    };
    let graphs: Vec<String> = serde_json::from_str(raw_graphs)?;
    let ivf_buffer = schema
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index("HNSW graph metadata is missing its IVF partition layout"))?
        .parse::<u32>()
        .map_err(|error| Error::index(format!("invalid IVF metadata buffer ID: {error}")))?;
    let ivf = Ivf::decode(reader.read_global_buffer(ivf_buffer).await?)?;
    if graphs.len() != ivf.lengths.len()
        || ivf.lengths.iter().map(|&rows| u64::from(rows)).sum::<u64>() != reader.num_rows()
    {
        return Err(Error::index(format!(
            "HNSW metadata has {} graphs for {} IVF partitions in a file with {} graph rows",
            graphs.len(),
            ivf.lengths.len(),
            reader.num_rows()
        )));
    }

    let mut partitions = BTreeMap::new();
    for (id, (graph, rows)) in graphs.into_iter().zip(ivf.lengths).enumerate() {
        let partition_id = u32::try_from(id)
            .map_err(|_| Error::index(format!("IVF partition ID {id} exceeds u32")))?;
        let summary = graph_summary(&graph, rows)
            .map_err(|error| Error::index(format!("IVF partition {partition_id}: {error}")))?;
        if let Some(summary) = summary {
            partitions.insert(partition_id, summary);
        }
    }
    Ok((!partitions.is_empty()).then_some(IndexScanHnswStatistics { partitions }))
}

fn graph_summary(graph: &str, rows: u32) -> Result<Option<IndexScanHnswPartitionStatistics>> {
    let empty = IndexScanHnswPartitionStatistics {
        num_nodes: 0,
        num_levels: 0,
        max_level: None,
    };
    if graph.is_empty() {
        return Ok((rows == 0).then_some(empty));
    }
    let metadata: HnswMetadata = serde_json::from_str(graph)?;
    let offsets = &metadata.level_offsets;
    let Some(&end) = offsets.last() else {
        return Ok((rows == 0).then_some(empty));
    };
    let rows = rows as usize;
    if offsets.first() != Some(&0) || end > rows {
        return Err(Error::index(format!(
            "HNSW level offsets must start at zero and stay within {rows} rows"
        )));
    }
    let mut previous_count = rows;
    let mut num_nodes = 0;
    let mut num_levels = 0;
    for (level, bounds) in offsets.windows(2).enumerate() {
        let count = bounds[1]
            .checked_sub(bounds[0])
            .filter(|count| *count <= previous_count)
            .ok_or_else(|| {
                Error::index(format!("invalid HNSW level {level} offsets {bounds:?}"))
            })?;
        if level == 0 {
            num_nodes = count as u64;
        }
        num_levels += u64::from(count > 0);
        previous_count = count;
    }
    if num_nodes > 0 && u64::from(metadata.entry_point) >= num_nodes {
        return Err(Error::index(format!(
            "HNSW entry point {} exceeds {num_nodes} nodes",
            metadata.entry_point
        )));
    }
    if end < rows {
        let configured_levels = usize::from(metadata.params.max_level);
        // Historical writers omitted the entry point from every upper-level
        // count. Those offsets cannot describe the stored graph exactly.
        if configured_levels > 1
            && offsets.len() == configured_levels + 1
            && rows - end == configured_levels - 1
            && offsets[2] - offsets[1] < offsets[1]
        {
            return Ok(None);
        }
        return Err(Error::index(format!(
            "HNSW level offsets span {end} of {rows} graph rows"
        )));
    }
    Ok(Some(IndexScanHnswPartitionStatistics {
        num_nodes,
        num_levels,
        max_level: num_levels.checked_sub(1),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hnsw_graph_summary_levels_and_validation() {
        let mut metadata = HnswMetadata::default();
        for (offsets, expected) in [
            (vec![0, 5, 7, 8, 8], (5, 3, Some(2))),
            (vec![0, 2, 2], (2, 1, Some(0))),
            (vec![0, 0, 0], (0, 0, None)),
        ] {
            let rows = *offsets.last().unwrap() as u32;
            metadata.level_offsets = offsets;
            let summary = graph_summary(&serde_json::to_string(&metadata).unwrap(), rows)
                .unwrap()
                .unwrap();
            assert_eq!(
                (summary.num_nodes, summary.num_levels, summary.max_level),
                expected
            );
        }
        for offsets in [vec![1, 2, 3], vec![0, 2, 1, 3], vec![0, 1, 3], vec![0, 2]] {
            metadata.level_offsets = offsets;
            let error = graph_summary(&serde_json::to_string(&metadata).unwrap(), 3).unwrap_err();
            assert!(matches!(error, Error::Index { .. }));
            assert!(error.to_string().contains("offsets"));
        }
        assert!(graph_summary("", 2).unwrap().is_none());
    }

    #[test]
    fn test_hnsw_graph_summary_empty_offsets() {
        let mut metadata = HnswMetadata::default();
        metadata.level_offsets.clear();
        let graph = serde_json::to_string(&metadata).unwrap();
        let summary = graph_summary(&graph, 0).unwrap().unwrap();
        assert_eq!(summary.num_nodes, 0);
        assert_eq!(summary.num_levels, 0);
        assert_eq!(summary.max_level, None);
        assert!(graph_summary(&graph, 2).unwrap().is_none());
    }

    #[test]
    fn test_hnsw_graph_summary_historical_offsets() {
        let mut metadata = HnswMetadata::default();
        metadata.params.max_level = 3;
        metadata.level_offsets = vec![0, 5, 6, 6];
        let summarize =
            |metadata: &HnswMetadata| graph_summary(&serde_json::to_string(metadata).unwrap(), 8);
        assert!(summarize(&metadata).unwrap().is_none());

        metadata.entry_point = 5;
        let error = summarize(&metadata).unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        assert!(error.to_string().contains("entry point 5 exceeds 5 nodes"));

        metadata.entry_point = 0;
        for (offsets, expected) in [
            (vec![0, 5, 6, 7], "span 7 of 8"),
            (vec![0, 5, 8, 9], "stay within 8"),
            (vec![0, 5, 4, 6], "invalid HNSW level 1"),
            (vec![0, 2, 4, 6], "span 6 of 8"),
            (vec![0, 5, 6], "span 6 of 8"),
        ] {
            metadata.level_offsets = offsets;
            let error = summarize(&metadata).unwrap_err();
            assert!(matches!(error, Error::Index { .. }));
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

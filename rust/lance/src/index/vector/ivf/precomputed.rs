// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Loaders for precomputed row-id to IVF partition files.
//!
//! `IvfBuildParams::precomputed_partitions_file` points at a dataset with a
//! `row_id`/`partition` pair per row, produced by a separate process. A build
//! loads it once and looks it up for every row it shuffles, so the loaded
//! representation matters more than the file format.

use std::collections::HashMap;

use lance_core::Result;
use lance_index::vector::ivf::{
    IvfBuildParams, builder::load_precomputed_partitions, shuffler::PartitionMap,
};
use log::info;

use crate::dataset::builder::DatasetBuilder;

pub async fn load_precomputed_partitions_if_available(
    ivf_params: &IvfBuildParams,
) -> Result<Option<HashMap<u64, u32>>> {
    match &ivf_params.precomputed_partitions_file {
        Some(file) => {
            info!("Loading precomputed partitions from file: {}", file);
            let mut builder = DatasetBuilder::from_uri(file);
            if let Some(storage_options) = &ivf_params.storage_options {
                builder = builder.with_storage_options(storage_options.clone());
            }
            let ds = builder.load().await?;
            let stream = ds.scan().try_into_stream().await?;
            Ok(Some(
                load_precomputed_partitions(stream, ds.count_rows(None).await?).await?,
            ))
        }
        None => Ok(None),
    }
}

/// Load precomputed partitions as a [`PartitionMap`].
///
/// This is the fast counterpart of [`load_precomputed_partitions_if_available`]:
/// the map indexes most row ids directly instead of hashing them, and records
/// only the rows the file covers.
pub async fn load_precomputed_partition_map_if_available(
    ivf_params: &IvfBuildParams,
) -> Result<Option<PartitionMap>> {
    match &ivf_params.precomputed_partitions_file {
        Some(file) => {
            info!("Loading precomputed partitions from file: {}", file);
            let mut builder = DatasetBuilder::from_uri(file);
            if let Some(storage_options) = &ivf_params.storage_options {
                builder = builder.with_storage_options(storage_options.clone());
            }
            let ds = builder.load().await?;
            let stream = ds.scan().try_into_stream().await?;
            Ok(Some(PartitionMap::from_stream(stream).await?))
        }
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        FixedSizeListArray, RecordBatch, RecordBatchIterator, UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::Error;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::vector::pq::PQBuildParams;
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::generate_random_array;

    use super::*;
    use crate::Dataset;
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;

    /// A row id for `(fragment_id, row_offset)`. The partitions file stores
    /// logical row ids, which encode exactly this pair.
    fn partition_row_id(fragment: u32, offset: u32) -> u64 {
        ((fragment as u64) << 32) | u64::from(offset)
    }

    async fn write_partitions(uri: &str, rows: impl IntoIterator<Item = (u64, u32)>) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("partition", DataType::UInt32, false),
        ]));
        let (row_ids, partitions): (Vec<u64>, Vec<u32>) = rows.into_iter().unzip();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(UInt32Array::from(partitions)),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(reader, uri, None).await.unwrap();
    }

    #[tokio::test]
    async fn test_load_precomputed_partition_map_if_available_merges_batches() {
        let test_dir = TempStrDir::default();
        let partitions_uri = format!("{}/parts", test_dir.as_str());
        write_partitions(
            &partitions_uri,
            [
                (partition_row_id(0, 0), 0),
                (partition_row_id(0, 2), 1),
                (partition_row_id(1, 3), 0),
            ],
        )
        .await;

        let mut ivf_params = IvfBuildParams::new(2);
        ivf_params.precomputed_partitions_file = Some(partitions_uri);
        let map = load_precomputed_partition_map_if_available(&ivf_params)
            .await
            .unwrap()
            .expect("partitions file is configured");

        assert_eq!(map.get(partition_row_id(0, 0)), Some(0));
        assert_eq!(map.get(partition_row_id(0, 1)), None);
        assert_eq!(map.get(partition_row_id(0, 2)), Some(1));
        assert_eq!(map.get(partition_row_id(1, 3)), Some(0));
        assert_eq!(map.get(partition_row_id(2, 0)), None);
    }

    // A logical row id can sit far past the rows the file covers, e.g. after a
    // stable-row-id table overwrote most of a fragment. Loading it must not
    // allocate the offset span.
    #[tokio::test]
    async fn test_load_precomputed_partition_map_accepts_wide_row_ids() {
        let test_dir = TempStrDir::default();
        let partitions_uri = format!("{}/parts", test_dir.as_str());
        write_partitions(&partitions_uri, [(partition_row_id(0, 1 << 30), 1)]).await;

        let mut ivf_params = IvfBuildParams::new(2);
        ivf_params.precomputed_partitions_file = Some(partitions_uri);
        let map = load_precomputed_partition_map_if_available(&ivf_params)
            .await
            .unwrap()
            .expect("partitions file is configured");

        assert_eq!(map.get(partition_row_id(0, 1 << 30)), Some(1));
    }

    #[tokio::test]
    async fn test_load_precomputed_partition_map_rejects_reserved_partition() {
        let test_dir = TempStrDir::default();
        let partitions_uri = format!("{}/parts", test_dir.as_str());
        write_partitions(&partitions_uri, [(partition_row_id(0, 0), u32::MAX)]).await;

        let mut ivf_params = IvfBuildParams::new(2);
        ivf_params.precomputed_partitions_file = Some(partitions_uri);
        let err = load_precomputed_partition_map_if_available(&ivf_params)
            .await
            .expect_err("u32::MAX is reserved as the 'no partition' marker");

        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
    }

    const DIM: usize = 32;
    const NUM_ROWS: usize = 1000;
    const NUM_PARTITIONS: u32 = 2;

    /// A one-column vector dataset, the shape the vector index builders expect.
    async fn write_vector_dataset(uri: &str) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));
        let vectors = Arc::new(
            FixedSizeListArray::try_new_from_values(
                generate_random_array(NUM_ROWS * DIM),
                DIM as i32,
            )
            .unwrap(),
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![vectors]).unwrap();
        Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap()
    }

    // The partitions file need not cover every row: the shuffle drops the rows
    // without a partition, so a partial file must build a smaller index instead
    // of failing the build.
    #[tokio::test]
    async fn test_create_index_with_partial_precomputed_partitions() {
        let test_dir = TempStrDir::default();
        let test_uri = format!("{}/ds", test_dir.as_str());
        let partitions_uri = format!("{}/parts", test_dir.as_str());

        let mut dataset = write_vector_dataset(&test_uri).await;
        // Leave the second half of the rows without a precomputed partition.
        let covered_rows = NUM_ROWS as u64 / 2;
        write_partitions(
            &partitions_uri,
            (0..covered_rows).map(|row_id| (row_id, (row_id % 2) as u32)),
        )
        .await;

        let centroids = generate_random_array(NUM_PARTITIONS as usize * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let mut ivf_params =
            IvfBuildParams::try_with_centroids(NUM_PARTITIONS as usize, Arc::new(ivf_centroids))
                .unwrap();
        ivf_params.precomputed_partitions_file = Some(partitions_uri);
        let pq_params =
            PQBuildParams::with_codebook(4, 8, Arc::new(generate_random_array(256 * DIM)));
        let params = VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        assert_eq!(dataset.load_indices().await.unwrap().len(), 1);
    }
}

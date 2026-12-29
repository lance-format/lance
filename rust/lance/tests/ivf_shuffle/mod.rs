// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array,
    types::{Float32Type, Int32Type},
};
use lance::{
    Dataset, Error, Result,
    dataset::WriteParams,
    index::{DatasetIndexExt, vector::VectorIndexParams},
    session::Session,
};
use lance_arrow::FixedSizeListArrayExt;
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_index::{IndexType, vector::ivf::IvfBuildParams};
use lance_io::spill::LocalSpillStore;
use lance_linalg::distance::DistanceType;

async fn dataset_with_spill(store: LocalSpillStore) -> Result<Dataset> {
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "vector",
            array::cycle_vec(array::step_custom::<Float32Type>(-128., 1.), 4.into()),
        )
        .into_reader_rows(RowCount::from(64), BatchCount::from(1));
    let params = WriteParams {
        session: Some(Arc::new(
            Session::default().with_spill_store(Arc::new(store)),
        )),
        ..Default::default()
    };
    Dataset::write(data, "memory://", Some(params)).await
}

async fn build_index(dataset: &mut Dataset) -> Result<()> {
    // Fixed centroids isolate the shuffle from training.
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![-64., -64., -64., -64., 64., 64., 64., 64.]),
        4,
    )?;
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, Arc::new(centroids))?,
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, false)
        .await?;
    Ok(())
}

#[tokio::test]
async fn ivf_shuffle_honors_session_disk_cap() -> Result<()> {
    let store = LocalSpillStore::with_cap(0)?;
    let metrics = store.metrics();
    let mut dataset = dataset_with_spill(store).await?;
    let error = build_index(&mut dataset).await.unwrap_err();
    assert!(
        matches!(error, Error::DiskCapExceeded { cap_bytes: 0, .. }),
        "{error:?}"
    );
    assert!(metrics.snapshot().quota_failures > 0);
    assert!(dataset.load_indices().await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn ivf_shuffle_reads_session_spills_and_preserves_all_partitions() -> Result<()> {
    let store = LocalSpillStore::new()?;
    let metrics = store.metrics();
    let mut dataset = dataset_with_spill(store).await?;
    build_index(&mut dataset).await?;
    let usage = metrics.snapshot();
    assert_eq!(usage.files_created, 2, "{usage:?}");
    assert!(usage.bytes_written > 0 && usage.bytes_read > 0, "{usage:?}");

    // The closest rows alternate between the two partitions without ties.
    // Probing both partitions of IVF_FLAT must recover the exact flat results.
    let query = Float32Array::from(vec![0.5f32; 4]);
    let mut flat = dataset.scan();
    flat.nearest("vector", &query, 8)?.use_index(false);
    let expected = flat.try_into_batch().await?;
    let mut indexed = dataset.scan();
    indexed
        .nearest("vector", &query, 8)?
        .nprobes(2)
        .fast_search();
    let actual = indexed.try_into_batch().await?;
    assert_eq!(actual.num_rows(), 8);
    assert_eq!(&actual["id"], &expected["id"]);
    Ok(())
}

#[tokio::test]
async fn ivf_shuffle_reclaims_all_spills_after_build_with_isolated_parent_dir() -> Result<()> {
    let spill_parent = tempfile::tempdir()?;
    let store = LocalSpillStore::new()?.with_parent_dir(spill_parent.path());
    let metrics = store.metrics();
    let mut dataset = dataset_with_spill(store).await?;
    build_index(&mut dataset).await?;
    let usage = metrics.snapshot();
    assert_eq!(usage.files_created, 2, "{usage:?}");
    assert_eq!(
        usage.live_files, 0,
        "all shuffle spills must be reclaimed: {usage:?}"
    );
    assert_eq!(
        usage.charged_bytes, 0,
        "charged bytes must return to 0: {usage:?}"
    );
    assert!(usage.bytes_written > 0 && usage.bytes_read > 0, "{usage:?}");
    Ok(())
}

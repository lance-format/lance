// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The vector index's identity domain: which builds store row addresses,
//! which keep storing row ids, and what every consumer of a segment's stored
//! identities owes its callers.
//!
//! Split out of the parent module, which is already at the size GitHub stops
//! syntax highlighting.

use super::*;

/// Every builtin writer that is *not* part of the row-address migration keeps
/// its segment in the row-id domain, and says so in `index_version`.
///
/// A fresh build on a stable-row-id dataset stores row addresses, but only
/// when every identity reaching it is one. The writers below are each handed
/// row ids by something this PR does not change -- the v1 IVF_PQ writer's own
/// scan, or a partition map or shuffle buffer produced by a separate process
/// -- so each stays in the row-id domain. Were the segment labelled
/// address-domain anyway, a search would read every stored row id as a
/// physical address: on these fixtures only fragment 0's rows survive the
/// prefilter, so the assertion below is a count.
mod row_id_domain_writers {
    use super::*;
    use lance_index::IndexType as CoreIndexType;
    use lance_index::vector::ivf::IvfBuildParams;

    const ROWS: usize = 256;

    /// Every row of `dataset` is reachable through its vector index, and the
    /// segment is labelled for the domain its writer actually stored.
    async fn assert_whole_index_is_searchable(
        dataset: &Dataset,
        batch: &RecordBatch,
        index_name: &str,
        index_type: CoreIndexType,
    ) {
        let segments = dataset.load_indices_by_name(index_name).await.unwrap();
        for segment in &segments {
            assert_eq!(
                segment.index_version,
                index_type.row_id_domain_version(),
                "a writer storing row ids must not be labelled address-domain"
            );
            assert!(!segment.results_are_row_addrs());
        }
        let query = batch["vector"].as_fixed_size_list().value(ROWS - 1);
        let found = dataset
            .scan()
            .nearest("vector", query.as_ref(), ROWS)
            .unwrap()
            .minimum_nprobes(1)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(found.num_rows(), ROWS);
    }

    /// Write a one-partition map or shuffle buffer keyed by row id, the way
    /// `lance.indices.compute_partitions` and `compute_pq_codes` do.
    async fn write_row_id_keyed_dataset(uri: &str, batch: RecordBatch) {
        let schema = batch.schema();
        Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
    }

    fn single_centroid_ivf_flat(batch: &RecordBatch) -> (VectorIndexParams, IvfBuildParams) {
        let centroids = Arc::new(batch["vector"].as_fixed_size_list().slice(0, 1));
        let ivf = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
        (
            VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf.clone()),
            ivf,
        )
    }

    /// The v1 IVF_PQ writer scans `_rowid` and is not being migrated.
    #[tokio::test]
    async fn legacy_ivf_pq_keeps_the_row_id_domain() {
        let dir = TempStrDir::default();
        let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
        let mut params = VectorIndexParams::ivf_pq(1, 8, 4, DistanceType::L2, 5);
        params.version(IndexFileVersion::Legacy);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".to_owned()),
                &params,
                false,
            )
            .await
            .unwrap();
        assert_whole_index_is_searchable(&dataset, &batch, "vec_idx", CoreIndexType::IvfPq).await;
    }

    /// `precomputed_partitions_file` maps a logical row id to a partition, so
    /// a build that scanned addresses would find none of its rows in the map.
    #[tokio::test]
    async fn precomputed_partitions_file_keeps_the_row_id_domain() {
        let dir = TempStrDir::default();
        let aux = TempStrDir::default();
        let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
        let map = RecordBatch::try_from_iter(vec![
            (
                "row_id",
                Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
            ),
            (
                "partition",
                Arc::new(UInt32Array::from(vec![0u32; ROWS])) as ArrayRef,
            ),
        ])
        .unwrap();
        write_row_id_keyed_dataset(aux.as_str(), map).await;

        let (mut params, mut ivf) = single_centroid_ivf_flat(&batch);
        ivf.precomputed_partitions_file = Some(aux.as_str().to_owned());
        params.stages[0] = crate::index::vector::StageParams::Ivf(ivf);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".to_owned()),
                &params,
                false,
            )
            .await
            .unwrap();
        assert_whole_index_is_searchable(&dataset, &batch, "vec_idx", CoreIndexType::IvfFlat).await;
    }

    /// A precomputed shuffle buffer carries its own `row_id` column, which the
    /// build stores unchanged.
    #[tokio::test]
    async fn precomputed_shuffle_buffer_keeps_the_row_id_domain() {
        let dir = TempStrDir::default();
        let aux = TempStrDir::default();
        let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
        let shuffled = RecordBatch::try_from_iter(vec![
            (
                "row_id",
                Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
            ),
            ("vector", batch["vector"].clone()),
        ])
        .unwrap();
        write_row_id_keyed_dataset(aux.as_str(), shuffled).await;

        let (mut params, mut ivf) = single_centroid_ivf_flat(&batch);
        ivf.precomputed_shuffle_buffers = Some((
            lance_io::storage::Path::from(format!("{}/data", aux.as_str())),
            vec![],
        ));
        params.stages[0] = crate::index::vector::StageParams::Ivf(ivf);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".to_owned()),
                &params,
                false,
            )
            .await
            .unwrap();
        assert_whole_index_is_searchable(&dataset, &batch, "vec_idx", CoreIndexType::IvfFlat).await;
    }
}

/// A consumer that reads a vector index directly, below the exec boundary
/// that translates a search's hits, still sees the row ids it documents.
mod direct_consumers_report_row_ids {
    use super::*;

    const ROWS: usize = 256;

    /// `initialize_vector_index` rebuilds the model against the *target*
    /// dataset, so the segment stores whatever that build stored. Labelling it
    /// with the source's version instead announces a domain the files are not
    /// in: here a source without stable row ids would stamp version 1 over
    /// stored addresses, and the prefilter would then drop most rows.
    #[tokio::test]
    async fn an_initialized_index_is_labelled_for_the_target() {
        let dir = TempStrDir::default();
        let src_dir = TempStrDir::default();
        let (mut target, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
        let mut source = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            src_dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
        source
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_owned()),
                &params,
                false,
            )
            .await
            .unwrap();
        let source_segments = source.load_indices_by_name("vector_idx").await.unwrap();
        assert!(!source_segments[0].results_are_row_addrs());

        crate::index::vector::initialize_vector_index(
            &mut target,
            &source,
            &source_segments[0],
            &["vector"],
        )
        .await
        .unwrap();

        let segments = target.load_indices_by_name("vector_idx").await.unwrap();
        assert!(
            segments.iter().all(|s| s.results_are_row_addrs()),
            "the target build stored addresses, so the segment must say so"
        );
        let query = batch["vector"].as_fixed_size_list().value(ROWS - 1);
        let found = target
            .scan()
            .nearest("vector", query.as_ref(), ROWS)
            .unwrap()
            .minimum_nprobes(1)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(found.num_rows(), ROWS);
    }

    /// `find_duplicate_pairs` documents `row_id_a`/`row_id_b` as row ids. It
    /// enumerates pairs straight out of a partition's storage, below the exec
    /// that translates a search's hits, so it translates them itself.
    #[tokio::test]
    async fn duplicate_pairs_are_reported_as_row_ids() {
        let dir = TempStrDir::default();
        let (mut dataset, _batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_owned()),
                &VectorIndexParams::ivf_flat(1, DistanceType::L2),
                false,
            )
            .await
            .unwrap();
        let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert!(segments[0].results_are_row_addrs());

        let live_row_ids = dataset
            .scan()
            .with_row_id()
            .project::<&str>(&[])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let live_row_ids: HashSet<u64> = live_row_ids[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect();

        // Every pair qualifies at f32::MAX, and the single partition holds
        // every row, so the whole triangle must come back.
        let mut pairs = crate::index::vector::dedup::find_duplicate_pairs(
            Arc::new(dataset),
            "vector",
            f32::MAX,
        )
        .await
        .unwrap();
        let mut count = 0;
        while let Some(batch) = pairs.try_next().await.unwrap() {
            count += batch.num_rows();
            for column in ["row_id_a", "row_id_b"] {
                for id in batch[column].as_primitive::<UInt64Type>().values() {
                    assert!(
                        live_row_ids.contains(id),
                        "{column} reported {id}, which is not a live row id"
                    );
                }
            }
        }
        assert_eq!(count, ROWS * (ROWS - 1) / 2);
    }

    /// Hamming clustering copies a partition's stored identities into its
    /// `representative` and `duplicates` columns, which are documented as row
    /// ids.
    #[tokio::test]
    async fn hamming_clusters_are_reported_as_row_ids() {
        const HASH_ROWS: usize = 8;
        let dir = TempStrDir::default();
        let hashes = FixedSizeListArray::try_new_from_values(
            arrow_array::UInt8Array::from(vec![0u8; HASH_ROWS * 16]),
            16,
        )
        .unwrap();
        let batch =
            RecordBatch::try_from_iter(vec![("hash", Arc::new(hashes) as ArrayRef)]).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([(
                crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                "true",
            )])
            .await
            .unwrap();
        dataset
            .create_index(
                &["hash"],
                IndexType::Vector,
                Some("hash_idx".to_owned()),
                &VectorIndexParams::ivf_flat(1, DistanceType::Hamming),
                false,
            )
            .await
            .unwrap();
        let segments = dataset.load_indices_by_name("hash_idx").await.unwrap();
        assert!(segments[0].results_are_row_addrs());
        assert!(dataset.get_fragments().len() > 1);

        let results = crate::index::vector::hamming::hamming_clustering_for_ivf_partition(
            &dataset, "hash_idx", 0, 0,
        )
        .await
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
        let duplicates = results[0]["duplicates"].as_list::<i32>().value(0);
        let duplicates = duplicates.as_primitive::<UInt64Type>();
        assert!(
            duplicates.values().iter().all(|id| *id < HASH_ROWS as u64),
            "expected row ids 0..{HASH_ROWS}, got {:?}",
            duplicates.values()
        );
    }
}

/// A caller reading a partition's stored identifiers -- Python's
/// `VectorIndexReader.read_partition`, say -- gets what the file holds, so it
/// has to learn which numbering system that is before reporting a row id or
/// taking a row. The index statistics are where it reads that.
#[tokio::test]
async fn index_statistics_report_each_segment_identity_domain() {
    const ROWS: usize = 128;
    let dir = TempStrDir::default();
    let (batch, schema) = make_seeded_vector_batch(ROWS);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 32,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            "true",
        )])
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_owned()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            false,
        )
        .await
        .unwrap();

    async fn segment_domains(dataset: &Dataset, name: &str) -> Vec<bool> {
        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics(name).await.unwrap()).unwrap();
        let formats = stats["segment_formats"].as_array().unwrap();
        assert!(!formats.is_empty());
        formats
            .iter()
            .map(|segment| segment["results_are_row_addrs"].as_bool().unwrap())
            .collect()
    }
    assert_eq!(
        segment_domains(&dataset, "vec_idx").await,
        vec![true],
        "a fresh build on a stable-row-id dataset stores addresses and must say so"
    );

    // A segment the migration leaves in the row-id domain reports the other
    // answer, so the field tracks the segment rather than the dataset.
    create_row_id_domain_vector_index(&mut dataset, "vector", "legacy_idx").await;
    assert!(
        segment_domains(&dataset, "legacy_idx")
            .await
            .iter()
            .all(|is_addr| !is_addr)
    );
}

/// Translating a partition's stored identifiers answers what a search would,
/// so a deleted row drops out rather than being reported.
///
/// `row_addrs_to_row_ids` is positional by design -- it resolves a deleted
/// slot to the id that slot held, which is what a remap needs. A caller
/// reporting rows to a user needs the other answer, and a whole-fragment
/// deletion does not tell the two apart: the fragment is gone either way. One
/// deleted row among live neighbours does.
#[rstest]
#[tokio::test]
async fn partition_identifiers_translate_to_live_row_ids(
    #[values(false, true)] stable_row_ids: bool,
) {
    const ROWS: usize = 128;
    let dir = TempStrDir::default();
    let (batch, schema) = make_seeded_vector_batch(ROWS);
    // `make_seeded_vector_batch` numbers its rows in `id`, which is what the
    // deletion predicate below selects by.
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 32,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            "true",
        )])
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_owned()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            false,
        )
        .await
        .unwrap();

    let stored: Vec<Option<u64>> = {
        let batches: Vec<_> = dataset
            .read_index_partition("vec_idx", 0, false)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        batches
            .iter()
            .flat_map(|batch| {
                // `read_partition` names the identity column for the domain
                // it holds, so a caller expecting row ids cannot misread
                // addresses as them.
                let identity = if stable_row_ids {
                    lance_core::ROW_ADDR
                } else {
                    ROW_ID
                };
                assert_eq!(batch.schema().field(0).name(), identity);
                batch[identity]
                    .as_primitive::<arrow::datatypes::UInt64Type>()
                    .values()
                    .to_vec()
            })
            .map(Some)
            .collect()
    };
    assert_eq!(stored.len(), ROWS);

    // One row, in a fragment that keeps its other rows.
    dataset.delete("id = 33").await.unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();

    let translated = crate::index::vector::vector_index_row_addrs_to_row_ids(
        &dataset,
        "vec_idx",
        stored.clone(),
    )
    .await
    .unwrap();

    if !stable_row_ids {
        assert_eq!(
            translated, stored,
            "without stable row ids there is nothing to translate"
        );
        return;
    }
    let live: Vec<u64> = translated.iter().copied().flatten().collect();
    assert_eq!(
        live.len(),
        ROWS - 1,
        "the deleted row must not be reported: got {translated:?}"
    );
    assert!(
        !live.contains(&33),
        "row 33 was deleted but came back as a live row id"
    );
    let mut sorted = live.clone();
    sorted.sort_unstable();
    let expected: Vec<u64> = (0..ROWS as u64).filter(|id| *id != 33).collect();
    assert_eq!(sorted, expected);
}

/// A legacy row-id-domain vector index keeps taking new data incrementally,
/// and everything it writes while doing so stays in its own domain.
///
/// Unlike the scalar types, a row-id-domain vector segment is extended rather
/// than rebuilt -- retraining an IVF model is far more expensive than
/// rebuilding a scalar index. The delta `optimize_indices` appends therefore
/// joins a row-id-domain index and inherits its `index_version`, so it has to
/// store row ids and name its identity column `_rowid` to match. Writing a
/// fresh build's `_rowaddr` under that inherited version leaves a segment
/// whose column contradicts its version, which
/// `vector_segments_identity_column_matches_version` refuses at open time.
///
/// This is the Rust half of the Python compat case
/// `VectorRowAddressDomainIndex`, which covers the same sequence against a
/// segment a released build actually wrote. A precomputed partition map is
/// what makes a genuine row-id-domain segment reachable in-process: an
/// in-process relabel would store addresses while claiming ids, which is the
/// shape this very check exists to reject.
#[tokio::test]
async fn legacy_vector_index_is_extended_in_its_own_domain() {
    use lance_index::vector::ivf::IvfBuildParams;

    const ROWS: usize = 512;
    const PER_FRAGMENT: usize = 100;
    let dir = TempStrDir::default();
    let aux = TempStrDir::default();
    let (batch, schema) = make_seeded_vector_batch(ROWS);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: PER_FRAGMENT,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.get_fragments().len() > 1);

    let map = RecordBatch::try_from_iter(vec![
        (
            "row_id",
            Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
        ),
        (
            "partition",
            Arc::new(UInt32Array::from(vec![0u32; ROWS])) as ArrayRef,
        ),
    ])
    .unwrap();
    let map_schema = map.schema();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(map)], map_schema),
        aux.as_str(),
        None,
    )
    .await
    .unwrap();

    let centroids = Arc::new(batch["vector"].as_fixed_size_list().slice(0, 1));
    let mut ivf = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    ivf.precomputed_partitions_file = Some(aux.as_str().to_owned());
    let mut params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
    params.stages[0] = crate::index::vector::StageParams::Ivf(ivf);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_owned()),
            &params,
            false,
        )
        .await
        .unwrap();

    /// Every segment of the index must agree on the row-id domain, in both
    /// what it announces and what its auxiliary file names.
    async fn assert_all_segments_are_row_id_domain(dataset: &Dataset, stage: &str) {
        let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
        assert!(!segments.is_empty());
        for segment in &segments {
            assert!(
                !segment.results_are_row_addrs(),
                "{stage}: segment {} was relabelled address-domain",
                segment.uuid
            );
            let columns = aux_file_columns(dataset, &segment.uuid.to_string()).await;
            assert!(
                columns.contains(&ROW_ID.to_string()),
                "{stage}: segment {} names its identity {columns:?}, not `{ROW_ID}`",
                segment.uuid
            );
        }
    }
    assert_all_segments_are_row_id_domain(&dataset, "after create").await;

    // Opting in afterwards changes only fresh builds: the delta and the
    // compaction remap below take the existing segment's domain, not the key's.
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            "true",
        )])
        .await
        .unwrap();

    // New rows join the legacy index as a delta rather than forcing a retrain.
    let (more, _) = make_seeded_vector_batch(64);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(more)], schema.clone()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .unwrap();
    assert_all_segments_are_row_id_domain(&dataset, "after optimize").await;

    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_all_segments_are_row_id_domain(&dataset, "after compact").await;

    // Opening the index at all is the real assertion: a segment whose column
    // contradicts its version is refused here rather than read as the wrong
    // numbering system.
    let query = batch["vector"].as_fixed_size_list().value(ROWS - 1);
    let found = dataset
        .scan()
        .nearest("vector", query.as_ref(), 8)
        .unwrap()
        .minimum_nprobes(1)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(found.num_rows(), 8);
}

/// A query reads every segment of an index and merges their hits on the stored
/// identifier alone, so a set that disagrees on the domain is refused by name
/// rather than silently comparing a row id against a row address.
#[tokio::test]
async fn test_vector_search_rejects_mixed_identity_domains() {
    const ROWS: usize = 256;
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
            false,
        )
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let mut mixed = segments.clone();
    mixed.push(crate::utils::test::as_legacy_row_id_segment(
        IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            ..segments[0].clone()
        },
    ));

    // Reading just one segment still uses the whole index to translate its identifiers.
    let err =
        crate::index::vector::select_partition_segment(&mixed, "vector_idx", segments[0].uuid)
            .unwrap_err();
    assert!(matches!(err, crate::Error::InvalidInput { .. }));
    assert!(err.to_string().contains("disagree on the identity domain"));

    let index = dataset
        .open_vector_index("vector", &segments[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let error = crate::index::vector::LogicalVectorIndex::try_new(
        "vector_idx".to_string(),
        "vector".to_string(),
        mixed
            .iter()
            .map(|segment| (segment.clone(), index.clone()))
            .collect(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("disagree on the identity domain they store")
            && error.contains("stores row addresses")
            && error.contains("stores row ids"),
        "the error must name both offenders: {error}"
    );

    mixed[1].index_version = segments[0].index_version;
    mixed[1].fields = vec![dataset.schema().field_id("id").unwrap()];
    let err =
        crate::index::vector::select_partition_segment(&mixed, "vector_idx", segments[0].uuid)
            .unwrap_err();
    assert!(matches!(err, crate::Error::InvalidInput { .. }));
    assert!(err.to_string().contains("declare different fields"));
    let _ = batch;
}

/// A filtered vector search consults its prefilter against the identifiers the
/// index stores. A filtered scan produces that mask in the index's domain; a
/// scalar index produces it as addresses, which only a row-id-domain index
/// translates.
/// Getting either wrong admits or excludes a row whose id collides with
/// another row's address.
///
/// The nearest row to the query is deleted after both indices were built, so
/// each still lists it. It sits among live neighbours in its fragment, so only
/// the deletion mask keeps it out: the scalar index's address mask names it.
///
/// In the scan cases the scalar index misses a fragment the vector index
/// covers, so the prefilter joins the scalar index's mask with a scan of that
/// fragment.
///
/// The row-id-domain cases pin the plan a row-id-domain index gets: its
/// prefilter scan projects `_rowid`, never `_rowaddr`. Executors that predate
/// address-domain prefilters can only load a `_rowid` scan, so this is what
/// keeps a plan pushed down to one of them working.
#[rstest]
#[case::filtered_scan(false, false, true)]
#[case::scalar_index(true, false, true)]
#[case::scalar_index_and_scan(true, true, true)]
#[case::filtered_scan_row_id_domain(false, false, false)]
#[case::scalar_index_and_scan_row_id_domain(true, true, false)]
#[tokio::test]
async fn test_filtered_vector_search_matches_the_filter_under_stable_row_ids(
    #[case] has_scalar_index: bool,
    #[case] has_fragment_without_scalar_index: bool,
    #[case] address_domain: bool,
) {
    const ROWS: usize = 256;
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
    if !address_domain {
        dataset
            .update_config([(
                crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                None,
            )])
            .await
            .unwrap();
    }
    if has_scalar_index {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    if has_fragment_without_scalar_index {
        // A second copy of the rows that pass the filter below.
        let copy = batch.slice(ROWS - ROWS / 4, ROWS / 4);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(copy.clone())], copy.schema()),
                None,
            )
            .await
            .unwrap();
    }
    let last_fragment = dataset.get_fragments().last().unwrap().id() as u64;
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
            false,
        )
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert!(
        segments
            .iter()
            .all(|segment| segment.results_are_row_addrs() == address_domain)
    );

    // Only the last fragments' rows pass, which is exactly where a row id and
    // a row address are furthest apart.
    let predicate = format!("id >= {}", ROWS - ROWS / 4);
    let nearest = ROWS - 1;
    let before_delete = row_ids_matching(&dataset, &predicate).await;
    dataset.delete(&format!("id = {nearest}")).await.unwrap();
    let allowed = row_ids_matching(&dataset, &predicate).await;
    let copies = 1 + usize::from(has_fragment_without_scalar_index);
    assert_eq!(allowed.len(), before_delete.len() - copies);

    let mut scan = dataset.scan();
    scan.nearest(
        "vector",
        &batch["vector"].as_fixed_size_list().value(nearest),
        16,
    )
    .unwrap()
    .filter(&predicate)
    .unwrap()
    .prefilter(true)
    .with_row_id()
    .with_row_address();
    let plan = scan.explain_plan(true).await.unwrap();
    // Without it the scalar-index cases silently test the same path as
    // `filtered_scan`.
    assert_eq!(
        plan.contains("ScalarIndexQuery"),
        has_scalar_index,
        "{plan}"
    );
    let prefilter_scans = plan
        .lines()
        .filter(|line| line.contains("LanceRead:") && line.contains("full_filter=id >="))
        .collect::<Vec<_>>();
    assert_eq!(
        !prefilter_scans.is_empty(),
        has_fragment_without_scalar_index || !has_scalar_index,
        "{plan}"
    );
    let identity = format!("row_id={}, row_addr={address_domain}", !address_domain);
    assert!(
        prefilter_scans.iter().all(|line| line.contains(&identity)),
        "a prefilter scan must project only {identity}:\n{plan}"
    );
    let results = scan.try_into_batch().await.unwrap();
    assert!(
        results[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .any(|addr| addr >> 32 == last_fragment),
        "no hit came from the last fragment"
    );
    let hits = results[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    assert_eq!(hits.len(), 16);
    assert!(
        hits.is_subset(&allowed),
        "the prefilter admitted rows outside {predicate}: {:?}",
        hits.difference(&allowed).collect::<Vec<_>>()
    );
}

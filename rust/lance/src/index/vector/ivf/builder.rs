// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::UInt64Type;
use arrow_array::{FixedSizeListArray, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field as ArrowField};
use futures::{StreamExt, TryStreamExt};
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_file::versions as file_versions;
use lance_file::writer::FileWriterOptions;
use lance_index::vector::PART_ID_COLUMN;
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::{ivf::storage::IvfModel, transform::Transformer};
use lance_io::storage::Path;
use lance_io::stream::RecordBatchStreamAdapter;
use log::info;
use tracing::instrument;

use lance_core::{Error, ROW_ID, Result};
use lance_index::vector::ivf::shuffler::shuffle_dataset;
use lance_io::{stream::RecordBatchStream, traits::Writer};
use lance_linalg::distance::{DistanceType, MetricType};

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::index::dataset_format_version;
use crate::index::vector::ivf::io::write_pq_partitions;

/// Build specific partitions of IVF index.
///
///
#[allow(clippy::too_many_arguments)]
#[instrument(level = "debug", skip_all)]
pub(super) async fn build_partitions(
    writer: &mut dyn Writer,
    data: impl RecordBatchStream + Unpin + 'static,
    column: &str,
    ivf: &mut IvfModel,
    pq: ProductQuantizer,
    metric_type: MetricType,
    part_range: Range<u32>,
    precomputed_partitions: Option<HashMap<u64, u32>>,
    shuffle_partition_batches: usize,
    shuffle_partition_concurrency: usize,
    precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,
) -> Result<()> {
    let schema = data.schema();
    if schema.column_with_name(column).is_none() {
        return Err(Error::schema(format!(
            "column {} does not exist in data stream",
            column
        )));
    }
    if schema.column_with_name(ROW_ID).is_none() {
        return Err(Error::schema(
            "ROW ID is not set when building index partitions".to_string(),
        ));
    }

    let ivf_transformer = lance_index::vector::ivf::IvfTransformer::with_pq(
        ivf.centroids.clone().unwrap(),
        metric_type,
        column,
        pq.clone(),
        Some(part_range),
    );

    let stream = shuffle_dataset(
        data,
        ivf_transformer.into(),
        precomputed_partitions,
        ivf.num_partitions() as u32,
        shuffle_partition_batches,
        shuffle_partition_concurrency,
        precomputed_shuffle_buffers,
    )
    .await?;

    write_pq_partitions(writer, ivf, Some(stream), None).await?;

    Ok(())
}

/// The partition of each row in the dataset at `partitions_ds_uri`.
///
/// The keys are row IDs, which do not say where a row is stored when the table
/// has stable row IDs, so they are looked up as they are.
async fn load_precomputed_partitions(partitions_ds_uri: &str) -> Result<HashMap<u64, u32>> {
    let ds = DatasetBuilder::from_uri(partitions_ds_uri).load().await?;
    let stream = ds.scan().try_into_stream().await?;
    lance_index::vector::ivf::builder::load_precomputed_partitions(
        stream,
        ds.count_rows(None).await?,
    )
    .await
}

/// Add the precomputed partition of each row to `batch`.
///
/// Rows without one are left out, as in an index build that reads the same
/// partitions. The assignment skips null and non-finite vectors, which are
/// never indexed.
#[instrument(level = "debug", skip_all)]
fn add_precomputed_partitions(
    batch: RecordBatch,
    partition_map: &HashMap<u64, u32>,
    part_id_field: &ArrowField,
) -> Result<RecordBatch> {
    let row_ids = batch
        .column_by_name(ROW_ID)
        .ok_or(Error::index("column does not exist".to_string()))?;
    let (assigned_rows, part_ids): (Vec<u32>, Vec<u32>) = row_ids
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .enumerate()
        .filter_map(|(row, row_id)| {
            partition_map
                .get(row_id)
                .map(|part_id| (row as u32, *part_id))
        })
        .unzip();
    let batch = if assigned_rows.len() < batch.num_rows() {
        batch.take(&UInt32Array::from(assigned_rows))?
    } else {
        batch
    };
    Ok(batch.try_with_column(part_id_field.clone(), Arc::new(UInt32Array::from(part_ids)))?)
}

async fn apply_precomputed_partitions(
    data: impl RecordBatchStream + Unpin + 'static,
    partitions_ds_uri: &str,
) -> Result<impl RecordBatchStream + Unpin + 'static> {
    let partition_map = load_precomputed_partitions(partitions_ds_uri).await?;
    let part_id_field = ArrowField::new(PART_ID_COLUMN, DataType::UInt32, true);
    let schema_with_part_id = Arc::new(
        data.schema()
            .as_ref()
            .clone()
            .try_with_column(part_id_field.clone())?,
    );
    let mapped = data.map(move |batch| {
        let batch = batch?;
        add_precomputed_partitions(batch, &partition_map, &part_id_field)
    });
    Ok(RecordBatchStreamAdapter::new(schema_with_part_id, mapped))
}

#[allow(clippy::too_many_arguments)]
pub async fn write_vector_storage(
    dataset: &Dataset,
    data: impl RecordBatchStream + Unpin + 'static,
    num_rows: u64,
    centroids: FixedSizeListArray,
    pq: ProductQuantizer,
    distance_type: DistanceType,
    column: &str,
    writer: Box<dyn Writer>,
    precomputed_partitions_ds_uri: Option<&str>,
) -> Result<()> {
    info!("Transforming {} vectors for storage", num_rows);
    let ivf_transformer = Arc::new(lance_index::vector::ivf::IvfTransformer::with_pq(
        centroids,
        distance_type,
        column,
        pq,
        None,
    ));

    let data = if let Some(partitions_ds_uri) = precomputed_partitions_ds_uri {
        apply_precomputed_partitions(data, partitions_ds_uri)
            .await?
            .boxed()
    } else {
        data.boxed()
    };

    let mut writer = file_versions::create_lazy_writer(
        dataset_format_version(dataset),
        writer,
        FileWriterOptions::default(),
    )?;
    let mut transformed_stream = data
        .map_ok(move |batch| {
            let ivf_transformer = ivf_transformer.clone();
            spawn_cpu(move || ivf_transformer.transform(&batch))
        })
        .try_buffer_unordered(get_num_compute_intensive_cpus());
    let mut total_rows_written = 0;
    while let Some(batch) = transformed_stream.next().await {
        let batch = batch?;
        total_rows_written += batch.num_rows();
        writer.write_batch(&batch).await?;
        info!("Transform progress: {}/{}", total_rows_written, num_rows);
    }
    writer.finish().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;

    use arrow::datatypes::{Float32Type, UInt8Type, UInt32Type};
    use arrow_array::{Array, Float32Array, RecordBatchIterator, UInt64Array};
    use arrow_schema::Schema as ArrowSchema;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_index::vector::PQ_CODE_COLUMN;
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Storage;
    use lance_io::utils::CachedFileSize;
    use rstest::rstest;

    use crate::dataset::WriteParams;

    const DIM: i32 = 4;

    fn vectors(values: impl IntoIterator<Item = f32>) -> FixedSizeListArray {
        FixedSizeListArray::try_new_from_values(Float32Array::from_iter_values(values), DIM)
            .unwrap()
    }

    /// Runs `write_vector_storage` over the whole dataset and returns the
    /// partition and PQ code of each row ID it wrote.
    async fn transform(
        dataset: &Dataset,
        centroids: &FixedSizeListArray,
        output: &str,
        partitions_uri: Option<&str>,
    ) -> BTreeMap<u64, (u32, Vec<u8>)> {
        let data = dataset
            .scan()
            .project(&["vector"])
            .unwrap()
            .with_row_id()
            .try_into_stream()
            .await
            .unwrap();
        // 16 codewords of 4 dimensions, for 2 sub-vectors of 4 bits.
        let codebook = vectors((0..16 * DIM).map(|i| (i % 23) as f32 - 11.0));
        let pq = ProductQuantizer::new(2, 4, DIM as usize, codebook, DistanceType::L2);

        let storage = Arc::new(Storage::local());
        let path = Path::from_absolute_path(output).unwrap();
        let writer = storage.create(&path).await.unwrap();
        write_vector_storage(
            dataset,
            data,
            dataset.count_rows(None).await.unwrap() as u64,
            centroids.clone(),
            pq,
            DistanceType::L2,
            "vector",
            writer,
            partitions_uri,
        )
        .await
        .unwrap();

        let scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let mut rows = BTreeMap::new();
        for batch in batches {
            let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
            let part_ids = batch[PART_ID_COLUMN].as_primitive::<UInt32Type>();
            let codes = batch[PQ_CODE_COLUMN].as_fixed_size_list();
            for row in 0..batch.num_rows() {
                let code = codes.value(row);
                let code = code.as_primitive::<UInt8Type>().values().to_vec();
                rows.insert(row_ids.value(row), (part_ids.value(row), code));
            }
        }
        rows
    }

    /// A partitions file must give the rows the partitions it lists, wherever
    /// the rows are stored, and leave out the rows it does not list.
    #[rstest]
    #[case::plain(false, false, false)]
    #[case::stable_row_ids(true, false, false)]
    #[case::null_vectors(false, true, false)]
    #[case::dropped_fragment(false, false, true)]
    #[case::stable_row_ids_nulls_and_dropped_fragment(true, true, true)]
    #[tokio::test]
    async fn test_write_vector_storage_with_precomputed_partitions(
        #[case] enable_stable_row_ids: bool,
        #[case] has_nulls: bool,
        #[case] drop_fragment: bool,
    ) {
        let test_dir = TempStrDir::default();
        let uri_of = |name: &str| format!("{}/{name}", test_dir.as_str());

        let values = vectors((0..60 * DIM).map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0));
        let array = FixedSizeListArray::try_new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIM,
            values.values().clone(),
            has_nulls.then(|| (0..60).map(|row| row % 7 != 0).collect::<Vec<_>>().into()),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "vector",
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &uri_of("dataset"),
            Some(WriteParams {
                max_rows_per_file: 20,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if drop_fragment {
            dataset.delete("_rowid < 20").await.unwrap();
            assert_eq!(dataset.fragments().len(), 2);
        }

        // Assign the rows here, so the expected partitions do not come from
        // the code under test.
        let centroids = vectors((0..3 * DIM).map(|i| (i / DIM) as f32 * 4.0 - 4.0));
        let rows = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let row_ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let row_vectors = rows["vector"].as_fixed_size_list();
        let mut expected = BTreeMap::new();
        for row in (0..rows.num_rows()).filter(|row| row_vectors.is_valid(*row)) {
            let vector = row_vectors.value(row);
            let vector = vector.as_primitive::<Float32Type>().values();
            let distance = |part: u32| {
                let centroid = part as f32 * 4.0 - 4.0;
                vector.iter().map(|v| (v - centroid).powi(2)).sum::<f32>()
            };
            let nearest = (0..3u32)
                .min_by(|a, b| distance(*a).total_cmp(&distance(*b)))
                .unwrap();
            expected.insert(row_ids.value(row), nearest);
        }

        let partitions_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("row_id", DataType::UInt64, true),
            ArrowField::new("partition", DataType::UInt32, true),
        ]));
        let partitions = RecordBatch::try_new(
            partitions_schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values(expected.keys().copied())),
                Arc::new(UInt32Array::from_iter_values(expected.values().copied())),
            ],
        )
        .unwrap();
        let partitions_uri = uri_of("partitions");
        Dataset::write(
            RecordBatchIterator::new([Ok(partitions)], partitions_schema),
            &partitions_uri,
            None,
        )
        .await
        .unwrap();

        let precomputed = transform(
            &dataset,
            &centroids,
            &uri_of("precomputed.lance"),
            Some(&partitions_uri),
        )
        .await;
        let assigned = precomputed
            .iter()
            .map(|(row_id, (part_id, _))| (*row_id, *part_id))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(assigned, expected);

        // The build that assigns the partitions itself writes the same rows.
        let computed = transform(&dataset, &centroids, &uri_of("computed.lance"), None).await;
        assert_eq!(precomputed, computed);
    }
}

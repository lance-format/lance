// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;
use std::{cmp::Reverse, pin::Pin};

use super::IVFIndex;
use crate::dataset::{Dataset, ROW_ID};
use crate::index::DatasetIndexExt;
use crate::index::vector::{open_index_file, pq::PQIndex};
use arrow_array::{
    Array, FixedSizeListArray, PrimitiveArray, RecordBatch, UInt32Array,
    cast::AsArray,
    types::{ArrowPrimitiveType, UInt8Type, UInt64Type},
};
use futures::stream::Peekable;
use futures::{Stream, StreamExt};
use lance_arrow::*;
use lance_core::Error;
use lance_index::INDEX_FILE_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::vector::pq::storage::transpose;
use lance_index::vector::{PART_ID_COLUMN, PQ_CODE_COLUMN};
use lance_io::traits::{Reader, Writer};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::Result;

/// Open the legacy index file that a remap reads from.
///
/// A branch or shallow clone inherits the old index from another base, so it is
/// read from there; the remapped file belongs to `dataset` itself.
pub(super) async fn open_index_to_remap(
    dataset: &Dataset,
    old_uuid: &Uuid,
) -> Result<Arc<dyn Reader>> {
    let old_metadata = dataset.load_index(old_uuid).await?;
    let (storage, indices_dir) = match &old_metadata {
        Some(index) => (
            dataset.storage_for_index(index).await?,
            dataset.indice_files_dir(index)?,
        ),
        None => (dataset.table_state.storage.clone(), dataset.indices_dir()),
    };
    let path = indices_dir.join(old_uuid.to_string()).join(INDEX_FILE_NAME);
    let file_sizes = old_metadata
        .map(|index| index.file_size_map())
        .unwrap_or_default();
    let reader = open_index_file(storage.as_ref(), &path, INDEX_FILE_NAME, &file_sizes).await?;
    Ok(reader.into())
}

async fn write_primitive_values<T: ArrowPrimitiveType>(
    writer: &mut dyn Writer,
    array: &PrimitiveArray<T>,
) -> Result<()> {
    let data = array.to_data();
    let byte_width = std::mem::size_of::<T::Native>();
    let start = array.offset() * byte_width;
    let end = start + array.len() * byte_width;
    writer
        .write_all(&data.buffers()[0].as_slice()[start..end])
        .await?;
    Ok(())
}

async fn write_pq_codes(writer: &mut dyn Writer, arrays: &[&dyn Array]) -> Result<()> {
    for array in arrays {
        // Loaded legacy partitions expose transposed codes as flat UInt8 arrays,
        // while newly shuffled partitions supply FixedSizeList<UInt8>.
        if let Some(values) = array.as_any().downcast_ref::<PrimitiveArray<UInt8Type>>() {
            write_primitive_values(writer, values).await?;
        } else if let Some(codes) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            let value_offset = codes.value_offset(0) as usize;
            let value_len = codes.len() * codes.value_length() as usize;
            let values = codes.values().slice(value_offset, value_len);
            let values = values
                .as_any()
                .downcast_ref::<PrimitiveArray<UInt8Type>>()
                .ok_or_else(|| {
                    Error::index(format!(
                        "legacy IVF PQ code values must be UInt8, found {}",
                        values.data_type()
                    ))
                })?;
            write_primitive_values(writer, values).await?;
        } else {
            return Err(Error::index(format!(
                "legacy IVF PQ codes must be UInt8 or FixedSizeList<UInt8>, found {}",
                array.data_type()
            )));
        }
    }
    Ok(())
}

async fn write_row_ids(writer: &mut dyn Writer, arrays: &[&dyn Array]) -> Result<()> {
    for array in arrays {
        let row_ids = array
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .ok_or_else(|| {
                Error::index(format!(
                    "legacy IVF row ids must be UInt64, found {}",
                    array.data_type()
                ))
            })?;
        write_primitive_values(writer, row_ids).await?;
    }
    Ok(())
}

pub(super) async fn write_pq_partition_payload(
    writer: &mut dyn Writer,
    pq_codes: &[&dyn Array],
    row_ids: &[&dyn Array],
) -> Result<()> {
    write_pq_codes(writer, pq_codes).await?;
    write_row_ids(writer, row_ids).await
}

/// Merge streams with the same partition id and collect PQ codes and row IDs.
async fn merge_streams(
    streams_heap: &mut BinaryHeap<(Reverse<u32>, usize)>,
    new_streams: &mut [Pin<Box<Peekable<impl Stream<Item = Result<RecordBatch>>>>>],
    part_id: u32,
    code_column: Option<&str>,
    code_array: &mut Vec<Arc<dyn Array>>,
    row_id_array: &mut Vec<Arc<dyn Array>>,
) -> Result<()> {
    while let Some((Reverse(stream_part_id), stream_idx)) = streams_heap.pop() {
        if stream_part_id != part_id {
            streams_heap.push((Reverse(stream_part_id), stream_idx));
            break;
        }

        let mut stream = new_streams[stream_idx].as_mut();
        let batch = match stream.next().await {
            Some(Ok(batch)) => batch,
            Some(Err(e)) => {
                return Err(Error::io(format!("failed to read batch: {}", e)));
            }
            None => {
                return Err(Error::io(
                    "failed to read batch: unexpected end of stream".to_string(),
                ));
            }
        };

        let row_ids: Arc<dyn Array> = Arc::new(
            batch
                .column_by_name(ROW_ID)
                .expect("row id column not found")
                .as_primitive::<UInt64Type>()
                .clone(),
        );
        row_id_array.push(row_ids);

        if let Some(column) = code_column {
            let codes = Arc::new(
                batch
                    .column_by_name(column)
                    .ok_or_else(|| Error::index(format!("code column {} not found", column)))?
                    .as_fixed_size_list()
                    .clone(),
            );
            code_array.push(codes);
        }

        match stream.peek().await {
            Some(Ok(batch)) => {
                let part_ids: &UInt32Array = batch
                    .column_by_name(PART_ID_COLUMN)
                    .expect("part id column not found")
                    .as_primitive();
                if !part_ids.is_empty() {
                    streams_heap.push((Reverse(part_ids.value(0)), stream_idx));
                }
            }
            Some(Err(e)) => {
                return Err(Error::io(format!(
                    "IVF Shuffler::failed to read batch: {}",
                    e
                )));
            }
            None => {}
        }
    }
    Ok(())
}

/// Write each partition of IVF_PQ index to the index file.
///
/// Parameters
/// ----------
/// `writer`: Index file writer.
/// `ivf`: IVF index to be written.
/// `streams`: RecordBatch stream of PQ codes and row ids, sorted by PQ code.
/// `existing_partitions`: Existing IVF indices to be merged. Can be zero or more.
///
/// These existing partitions must have the same centroids and PQ codebook.
///
/// TODO: migrate this function to `lance-index` crate.
pub(super) async fn write_pq_partitions(
    writer: &mut dyn Writer,
    ivf: &mut IvfModel,
    streams: Option<Vec<impl Stream<Item = Result<RecordBatch>>>>,
    existing_indices: Option<&[&IVFIndex]>,
) -> Result<()> {
    // build the initial heap
    // TODO: extract heap sort to a separate function.
    let mut streams_heap = BinaryHeap::new();
    let mut new_streams = vec![];

    if let Some(streams) = streams {
        for stream in streams {
            let mut stream = Box::pin(stream.peekable());

            match stream.as_mut().peek().await {
                Some(Ok(batch)) => {
                    let part_ids: &UInt32Array = batch
                        .column_by_name(PART_ID_COLUMN)
                        .expect("part id column not found")
                        .as_primitive();
                    let part_id = part_ids.values()[0];
                    streams_heap.push((Reverse(part_id), new_streams.len()));
                    new_streams.push(stream);
                }
                Some(Err(e)) => {
                    return Err(Error::io(format!("failed to read batch: {}", e)));
                }
                None => {
                    return Err(Error::io("failed to read batch: end of stream".to_string()));
                }
            }
        }
    }

    for part_id in 0..ivf.num_partitions() as u32 {
        let start = Instant::now();
        let mut pq_array: Vec<Arc<dyn Array>> = vec![];
        let mut row_id_array: Vec<Arc<dyn Array>> = vec![];

        if let Some(&previous_indices) = existing_indices.as_ref() {
            for &idx in previous_indices.iter() {
                let sub_index = idx
                    .load_partition(part_id as usize, true, &NoOpMetricsCollector)
                    .await?;
                let pq_index = sub_index
                    .as_any()
                    .downcast_ref::<PQIndex>()
                    .ok_or(Error::index("Invalid sub index".to_string()))?;
                if let Some(pq_code) = pq_index.code.as_ref() {
                    let row_ids = pq_index.row_ids.as_ref().unwrap();
                    let num_vectors = row_ids.len();
                    if num_vectors == 0 || pq_code.is_empty() {
                        continue;
                    }
                    if pq_code.len() % num_vectors != 0 {
                        continue;
                    }
                    let num_bytes_per_code = pq_code.len() / num_vectors;
                    let original_pq_codes = transpose(pq_code, num_bytes_per_code, num_vectors);
                    let fsl = Arc::new(
                        FixedSizeListArray::try_new_from_values(
                            original_pq_codes,
                            num_bytes_per_code as i32,
                        )
                        .unwrap(),
                    );

                    pq_array.push(fsl);
                    row_id_array.push(row_ids.clone());
                }
            }
        }

        // Merge all streams with the same partition id.
        merge_streams(
            &mut streams_heap,
            &mut new_streams,
            part_id,
            Some(PQ_CODE_COLUMN),
            &mut pq_array,
            &mut row_id_array,
        )
        .await?;

        let total_records = row_id_array.iter().map(|a| a.len()).sum::<usize>();
        ivf.add_partition_with_offset(writer.tell().await?, total_records as u32);
        if total_records > 0 {
            let pq_refs = pq_array.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
            let row_ids_refs = row_id_array.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
            write_pq_partition_payload(writer, &pq_refs, &row_ids_refs).await?;
        }
        log::info!(
            "Wrote partition {} in {} ms",
            part_id,
            start.elapsed().as_millis()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::Dataset;
    use crate::index::vector::ivf::v2;
    use crate::index::{
        DatasetIndexExt, loading::DatasetIndexInternalExt, vector::VectorIndexParams,
    };
    use arrow_array::{RecordBatchIterator, UInt8Array, UInt64Array};
    use arrow_schema::{Field, Schema};
    use lance_core::utils::tempfile::{TempObjFile, TempStrDir};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_io::storage::Storage;
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::generate_random_array;

    #[tokio::test]
    async fn pq_partition_payload_preserves_sliced_values() {
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from_iter_values(0..6), 2).unwrap();
        let codes = codes.slice(1, 2);
        let flat_codes = UInt8Array::from_iter_values(6..9).slice(1, 2);
        let row_ids = UInt64Array::from_iter_values([10, 11, 12]).slice(1, 2);
        let flat_row_id = UInt64Array::from_iter_values([13]);

        let path = TempObjFile::default();
        let storage = Storage::local();
        let mut writer = storage.create(&path).await.unwrap();
        write_pq_partition_payload(
            writer.as_mut(),
            &[&codes as &dyn Array, &flat_codes as &dyn Array],
            &[&row_ids as &dyn Array, &flat_row_id as &dyn Array],
        )
        .await
        .unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        let reader = storage.open(&path).await.unwrap();
        let bytes = reader.get_range_u64(0..30).await.unwrap();
        let mut expected = vec![2, 3, 4, 5, 7, 8];
        expected.extend_from_slice(&11_u64.to_le_bytes());
        expected.extend_from_slice(&12_u64.to_le_bytes());
        expected.extend_from_slice(&13_u64.to_le_bytes());
        assert_eq!(bytes.as_ref(), expected);
    }

    #[tokio::test]
    async fn test_merge_multiple_indices() {
        const DIM: usize = 32;
        const TOTAL: usize = 1024;
        let vector_values = generate_random_array(TOTAL * DIM);
        let fsl =
            Arc::new(FixedSizeListArray::try_new_from_values(vector_values, DIM as i32).unwrap());

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![fsl.clone()]).unwrap();
        let batches =
            RecordBatchIterator::new(vec![batch.clone()].into_iter().map(Ok), schema.clone());

        let tmp_uri = TempStrDir::default();

        let mut ds = Dataset::write(batches, tmp_uri.as_str(), Default::default())
            .await
            .unwrap();

        let idx_params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50);
        ds.create_index(&["vector"], IndexType::Vector, None, &idx_params, true)
            .await
            .unwrap();
        let indices = ds.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(ds.get_fragments().len(), 1);

        let batches =
            RecordBatchIterator::new(vec![batch.clone()].into_iter().map(Ok), schema.clone());
        ds.append(batches, None).await.unwrap();
        let indices = ds.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(ds.get_fragments().len(), 2);

        let idx = ds
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let _ivf_idx = idx
            .as_any()
            .downcast_ref::<v2::IvfPq>()
            .expect("Invalid index type");

        //let indices = /ds.
    }
}

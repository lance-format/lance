// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_schema::{Field, Schema};
use lance_index::vector::bq::raw_body::{read_raw_batch, write_raw_batch};
use lance_index::vector::pq::storage::{ProductQuantizationMetadata, ProductQuantizationStorage};

use super::*;

/// Cached PQ partitions own only row IDs, transposed codes and the sub-index.
/// Quantizer buffers are attached from the live index, never retained here.
#[derive(Debug)]
pub(super) struct PqPartitionData<S: IvfSubIndex> {
    index: S,
    batch: RecordBatch,
    index_bytes: OnceLock<usize>,
}

impl<S: IvfSubIndex> DeepSizeOf for PqPartitionData<S> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.index.deep_size_of_children(context) + self.batch.deep_size_of_children(context)
    }
}

impl<S: IvfSubIndex> PqPartitionData<S> {
    pub(super) fn row_id_column(&self) -> Result<ArrayRef> {
        self.batch
            .column_by_name(ROW_ID)
            .cloned()
            .ok_or_else(|| Error::schema(format!("column {ROW_ID} not found")))
    }

    pub(super) fn from_entry<Q: Quantization>(entry: PartitionEntry<S, Q>) -> Result<Self> {
        let mut batches = entry.storage.to_batches()?;
        let batch = batches
            .next()
            .ok_or_else(|| Error::internal("PQ storage has no batch"))?;
        if batches.next().is_some() {
            return Err(Error::internal("PQ storage has more than one batch"));
        }
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::io("PQ cache batch has no row IDs"))?
            .clone();
        let codes = batch
            .column_by_name(lance_index::vector::PQ_CODE_COLUMN)
            .and_then(|codes| codes.as_fixed_size_list_opt())
            .ok_or_else(|| Error::io("PQ cache batch has no fixed-size codes"))?;
        // Rebuild both the schema and list wrapper without file/field metadata.
        let codes = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            codes.value_length(),
            codes.values().clone(),
            codes.nulls().cloned(),
        )?;
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(
                lance_index::vector::PQ_CODE_COLUMN,
                codes.data_type().clone(),
                false,
            ),
        ]));
        let batch = RecordBatch::try_new(schema, vec![row_ids, Arc::new(codes)])?;
        Self::validate_batch(&batch)?;
        Ok(Self {
            index: entry.index,
            batch,
            index_bytes: OnceLock::new(),
        })
    }

    fn validate_batch(batch: &RecordBatch) -> Result<()> {
        let schema = batch.schema();
        let row_ids = schema.field_with_name(ROW_ID)?;
        let codes = schema.field_with_name(lance_index::vector::PQ_CODE_COLUMN)?;
        if batch.num_columns() != 2 || row_ids.data_type() != &DataType::UInt64 {
            return Err(Error::io("invalid PQ cache row-ID columns"));
        }
        if !matches!(codes.data_type(), DataType::FixedSizeList(item, width)
            if item.data_type() == &DataType::UInt8 && *width > 0)
        {
            return Err(Error::io("invalid PQ cache code column"));
        }
        if !schema.metadata().is_empty()
            || !row_ids.metadata().is_empty()
            || !codes.metadata().is_empty()
            || matches!(codes.data_type(), DataType::FixedSizeList(item, _) if !item.metadata().is_empty())
        {
            return Err(Error::io(
                "PQ data cache must not contain field or schema metadata",
            ));
        }
        let codes = batch
            .column_by_name(lance_index::vector::PQ_CODE_COLUMN)
            .unwrap()
            .as_fixed_size_list();
        if batch.columns().iter().any(|array| array.null_count() != 0)
            || codes.values().null_count() != 0
        {
            return Err(Error::io("PQ data cache must not contain null values"));
        }
        Ok(())
    }

    fn attach<Q: Quantization + 'static>(
        &self,
        metadata: &<Q::Storage as QuantizerStorage>::Metadata,
        quantizer: &Quantizer,
        distance_type: DistanceType,
    ) -> Result<PartitionEntry<S, Q>> {
        let metadata = (metadata as &dyn Any)
            .downcast_ref::<ProductQuantizationMetadata>()
            .ok_or_else(|| Error::internal("PQ cache received non-product metadata"))?;
        let Quantizer::Product(pq) = quantizer else {
            return Err(Error::internal("PQ cache received non-product quantizer"));
        };
        if metadata.nbits != pq.num_bits
            || metadata.dimension != pq.dimension
            || metadata.num_sub_vectors != pq.num_sub_vectors
        {
            return Err(Error::internal(
                "PQ metadata does not match the retained quantizer",
            ));
        }
        let width = match self
            .batch
            .schema()
            .field_with_name(lance_index::vector::PQ_CODE_COLUMN)?
            .data_type()
        {
            DataType::FixedSizeList(_, width) => *width as usize,
            _ => return Err(Error::io("invalid PQ cache code column")),
        };
        let expected_width = if metadata.nbits == 4 {
            metadata.num_sub_vectors / 2
        } else {
            metadata.num_sub_vectors
        };
        if width != expected_width {
            return Err(Error::io("PQ cache code width does not match the index"));
        }
        // Cached batches have already been transposed and row-ID remapped.
        let metadata = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits: pq.num_bits,
            dimension: pq.dimension,
            num_sub_vectors: pq.num_sub_vectors,
            codebook: Some(pq.codebook.clone()),
            codebook_tensor: Vec::new(),
            transposed: true,
        };
        let storage = ProductQuantizationStorage::try_from_batch_with_quantizer(
            self.batch.clone(),
            quantizer,
            &metadata,
            distance_type,
            None,
        )?;
        let storage = *(Box::new(storage) as Box<dyn Any>)
            .downcast::<Q::Storage>()
            .map_err(|_| Error::internal("PQ cache received non-product storage"))?;
        let mut entry = PartitionEntry::<S, Q>::new(self.index.clone_for_query()?, storage);
        entry.cache_whole_partition = false;
        let index_bytes = *self.index_bytes.get_or_init(|| {
            self.index
                .deep_size_of_children(&mut lance_core::deepsize::Context::new())
        });
        let immutable_bytes = std::mem::size_of::<PartitionEntry<S, Q>>()
            + index_bytes
            + entry
                .storage
                .deep_size_of_children(&mut lance_core::deepsize::Context::new());
        let _ = entry.immutable_bytes.set(immutable_bytes);
        Ok(entry)
    }
}

impl<S: IvfSubIndex> CacheCodecImpl for PqPartitionData<S> {
    const TYPE_ID: &'static str = "lance.vector.ivf.PQPartitionData";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        if S::name() != FlatIndex::name() {
            writer.write_ipc(&self.index.to_batch()?)?;
        }
        write_raw_batch(writer, &self.batch)
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let index = if S::name() == FlatIndex::name() {
            // Flat has no graph; an empty zero-column IPC stream has no batch.
            S::load(RecordBatch::new_empty(S::schema()))?
        } else {
            // A zero-copy graph would keep the entire entry's raw PQ body alive.
            // Detach only at the codec boundary, never on a warm memory hit.
            S::load(reader.read_ipc()?.shrink_to_fit()?)?
        };
        let batch = read_raw_batch(reader)?;
        Self::validate_batch(&batch)?;
        Ok(Self {
            index,
            batch,
            index_bytes: OnceLock::new(),
        })
    }
}

#[derive(Debug)]
pub(super) struct PqPartitionKey<S: IvfSubIndex> {
    partition: usize,
    marker: PhantomData<S>,
}

impl<S: IvfSubIndex> PqPartitionKey<S> {
    pub(super) fn new(partition: usize) -> Self {
        Self {
            partition,
            marker: PhantomData,
        }
    }
}

impl<S: IvfSubIndex> Clone for PqPartitionKey<S> {
    fn clone(&self) -> Self {
        Self::new(self.partition)
    }
}

impl<S: IvfSubIndex + 'static> CacheKey for PqPartitionKey<S> {
    type ValueType = PqPartitionData<S>;

    fn key(&self) -> Cow<'_, str> {
        format!("ivf-pq-data-{}", self.partition).into()
    }

    fn type_name() -> &'static str {
        "IVFPQPartitionData"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.ivf-pq-partition-data", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(S::name());
        builder.write_u64(self.partition as u64);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<PqPartitionData<S>>())
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> IVFIndex<S, Q> {
    pub(super) fn attach_pq_partition(
        &self,
        data: &PqPartitionData<S>,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        let quantizer = self
            .storage
            .retained_quantizer()
            .ok_or_else(|| Error::internal("PQ index has no retained quantizer"))?;
        Ok(Arc::new(data.attach::<Q>(
            self.storage.metadata(),
            quantizer,
            self.distance_type,
        )?))
    }

    pub(super) async fn load_pq_partition(
        &self,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        let key = PqPartitionKey::<S>::new(partition_id);
        let load = || async {
            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
            metrics.record_part_load();
            PqPartitionData::from_entry(
                self.load_partition_entry(partition_id, metrics.io_stats())
                    .await?,
            )
        };
        let estimate = || self.estimate_partition_load(partition_id);
        let check_eviction = Self::needs_eviction_check(ADMITTED_WHOLE);
        let result = if check_eviction
            && let Some(data) = self.index_cache.get_resident_with_key(&key).await
        {
            // RAM-only hit: skip NVMe/S3 lookup, but still validate via
            // `attach_pq_partition` below.
            Ok((data, true, None))
        } else {
            if check_eviction {
                self.ensure_partition_charged(partition_id).await?;
            }
            if write_cache {
                get_or_load(&self.index_cache, key.clone(), metrics, estimate, load)
                    .await
                    .map(|(held, hit)| {
                        let (data, charge) = held.into_parts();
                        (data, hit, charge)
                    })
            } else if let Some(data) = get_cached(&self.index_cache, &key, metrics).await {
                Ok((data, true, None))
            } else {
                let charge = reserve_index_load(metrics, estimate).await;
                if let Some(data) = get_reserved(&self.index_cache, &key, metrics).await {
                    let charge = unless_resident(&self.index_cache, &key, charge).await;
                    Ok((data, true, charge))
                } else {
                    load().await.map(|data| (Arc::new(data), false, charge))
                }
            }
        };
        let (data, hit, charge) = match result {
            Ok(result) => result,
            Err(error) => {
                metrics.record_index_cache_miss();
                return Err(error);
            }
        };
        match self.attach_pq_partition(&data) {
            Ok(entry) => {
                if hit {
                    metrics.record_index_cache_hit();
                } else {
                    metrics.record_index_cache_miss();
                }
                hold_for_scoring(charge);
                Ok(entry)
            }
            Err(_) if hit => {
                // Live-index validation may reject an otherwise valid cache body
                // (including a RAM-resident entry that bypassed the miss charge).
                // Drop any held `read_budget` reservation BEFORE waiting on IVF
                // eviction admission so we preserve strict resource ordering.
                metrics.record_index_cache_miss();
                drop(charge);
                self.ensure_partition_charged(partition_id).await?;
                let charge = reserve_index_load(metrics, estimate).await;
                let data = Arc::new(load().await?);
                let entry = self.attach_pq_partition(&data)?;
                let charge = if write_cache {
                    self.index_cache.insert_with_key(&key, data).await;
                    unless_resident(&self.index_cache, &key, charge).await
                } else {
                    charge
                };
                hold_for_scoring(charge);
                Ok(entry)
            }
            Err(error) => {
                metrics.record_index_cache_miss();
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests;

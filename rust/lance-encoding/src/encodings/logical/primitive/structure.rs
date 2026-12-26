// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{ArrayRef, make_array};
use arrow_data::ArrayData;
use arrow_schema::DataType;
use bytes::Bytes;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use lance_core::cache::{
    CacheKey, CacheKeySchema, Context, DeepSizeOf, KeyBuilder, WeakLanceCache,
};
use lance_core::{Error, Result};
use std::{borrow::Cow, ops::Range, sync::Arc};

use crate::EncodingsIo;
use crate::{data::DataBlock, decoder::ListReadMode};

/// Bound independent header reads even when a scan selects many list rows/chunks.
pub(super) const METADATA_READ_CONCURRENCY: usize = 32;

/// The planner guarantees that these leaf values cannot be observed. Keep the
/// Arrow type valid while parent decoders reconstruct offsets and validity from
/// structural data. In particular, fixed-size lists and non-nullable map keys
/// must not acquire null children when their parent validity is restored.
#[derive(Debug, Clone)]
pub(super) struct StructuralProjection {
    pub mode: ListReadMode,
    pub data_type: DataType,
}

impl StructuralProjection {
    /// Includes placeholders, restored validity and per-layer Arrow allocation padding.
    pub fn estimate(
        &self,
        max_items: u64,
        structural_layers: usize,
    ) -> Result<crate::decoder::RepeatedSizeEstimate> {
        let bytes = super::field::empty_materialization_bytes(
            &self.data_type,
            max_items,
            super::field::EmptyMaterialization::Projected,
        )?;
        let bytes = (structural_layers as u64)
            .checked_mul(64)
            .and_then(|padding| bytes.checked_add(padding))
            .ok_or_else(|| Error::not_supported("Projected buffers overflowed u64"))?;
        Ok(crate::decoder::RepeatedSizeEstimate { bytes, max_items })
    }

    pub fn placeholder_values(&self, len: u64) -> Result<DataBlock> {
        placeholder_values(&self.data_type, len)
    }
}

/// Build valid, zero-valued slots hidden by an ancestor or a structural projection.
pub(super) fn placeholder_values(data_type: &DataType, len: u64) -> Result<DataBlock> {
    if matches!(data_type, DataType::Struct(fields) if fields.is_empty()) {
        return Ok(DataBlock::AllNull(crate::data::AllNullDataBlock {
            num_values: len,
        }));
    }
    let len = usize::try_from(len)
        .map_err(|_| Error::invalid_input("Structural leaf length exceeds addressable memory"))?;
    let array = new_valid_placeholder(data_type, len)?;
    Ok(DataBlock::from_decoded_array(array))
}

/// Build `len` unobservable slots of the requested Arrow type, keeping nested
/// fields valid even where the file format cannot represent parent nulls.
/// A [`DataType::Null`] slot is always logically null.
///
/// ```
/// # use arrow_schema::DataType;
/// # use lance_encoding::encodings::logical::primitive::new_valid_placeholder;
/// let ty = DataType::new_fixed_size_list(DataType::Float32, 2, false);
/// let bounds = new_valid_placeholder(&ty, 3)?;
/// assert_eq!(bounds.data_type(), &ty);
/// assert_eq!(bounds.null_count(), 0);
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn new_valid_placeholder(data_type: &DataType, len: usize) -> Result<ArrayRef> {
    let data = ArrayData::new_null(data_type, len);
    Ok(make_array(valid_placeholder(data)?))
}

pub(super) fn valid_placeholder(data: ArrayData) -> Result<ArrayData> {
    if data.data_type() == &DataType::Null {
        return Ok(data);
    }
    let children = if let DataType::Dictionary(_, value) = data.data_type() {
        vec![valid_placeholder(ArrayData::new_null(
            value,
            usize::from(!data.is_empty()),
        ))?]
    } else {
        data.child_data()
            .iter()
            .cloned()
            .map(valid_placeholder)
            .collect::<Result<Vec<_>>>()?
    };
    Ok(data
        .into_builder()
        .nulls(None)
        .child_data(children)
        .build()?)
}

struct MetadataBytes(Bytes);

impl DeepSizeOf for MetadataBytes {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        self.0.len()
    }
}

struct MetadataRange(Range<u64>);

impl CacheKey for MetadataRange {
    type ValueType = MetadataBytes;
    fn key(&self) -> Cow<'_, str> {
        format!("list-structure/{}/{}", self.0.start, self.0.end).into()
    }
    fn type_name() -> &'static str {
        "ListStructureMetadata"
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.list-structure-metadata", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.0.start);
        builder.write_u64(self.0.end);
    }
}

/// Only wrap requests already proven to contain list metadata. The supplied
/// cache is file-scoped, and its usual capacity/admission policy bounds these
/// entries. Ordinary value reads never consult this cache namespace.
#[derive(Debug)]
pub(super) struct StructuralMetadataIo {
    inner: Arc<dyn EncodingsIo>,
    cache: WeakLanceCache,
}

impl StructuralMetadataIo {
    pub fn wrap(
        inner: Arc<dyn EncodingsIo>,
        cache: Option<WeakLanceCache>,
    ) -> Arc<dyn EncodingsIo> {
        match cache {
            Some(cache) => Arc::new(Self { inner, cache }),
            None => inner,
        }
    }
}

impl EncodingsIo for StructuralMetadataIo {
    fn has_payload_read_budget(&self) -> bool {
        self.inner.has_payload_read_budget()
    }

    fn supports_whole_page_reads(&self) -> bool {
        self.inner.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        self.inner.max_iop_size()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.inner.decode_reservation()
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(self.inner.with_decode_budget(bytes)?.map(|inner| {
            Arc::new(Self {
                inner,
                cache: self.cache.clone(),
            }) as Arc<dyn EncodingsIo>
        }))
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        self.inner.scoped_io_stats()
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        if self.inner.has_payload_read_budget() {
            return self.inner.submit_request(ranges, priority);
        }
        let io = self.inner.clone();
        let cache = self.cache.clone();
        async move {
            stream::iter(ranges)
                .map(|range| {
                    let io = io.clone();
                    let cache = cache.clone();
                    async move {
                        let value = cache
                            .get_or_insert_with_key(MetadataRange(range.clone()), || async move {
                                let bytes = io.submit_single(range, priority).await?;
                                // A slice may retain a much larger allocation. Own only
                                // the requested bytes so cache accounting stays accurate.
                                Ok(MetadataBytes(Bytes::copy_from_slice(&bytes)))
                            })
                            .await?;
                        Ok(value.0.clone())
                    }
                })
                .buffered(METADATA_READ_CONCURRENCY)
                .try_collect()
                .await
        }
        .boxed()
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_coalesce_gap(gap)?,
            cache: self.cache.clone(),
        }))
    }

    fn with_request_planner(
        &self,
        planner: Arc<lance_core::utils::request_planner::RequestPlanner>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_request_planner(planner)?,
            cache: self.cache.clone(),
        }))
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_bypass_backpressure()?,
            cache: self.cache.clone(),
        }))
    }

    fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_io_stats(stats)?,
            cache: self.cache.clone(),
        }))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::{StructuralMetadataIo, StructuralProjection};
    use crate::EncodingsIo;
    use crate::decoder::ListReadMode;
    use arrow_array::Array;
    use arrow_schema::{DataType, Field};
    use bytes::Bytes;
    use futures::{FutureExt, future::BoxFuture};
    use lance_core::Result;
    use lance_core::cache::LanceCache;
    use std::{
        ops::Range,
        sync::{Arc, Mutex},
    };

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::dictionary(DataType::Dictionary(
        Box::new(DataType::Int8),
        Box::new(DataType::LargeUtf8)
    ))]
    #[case::fsl(DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::LargeUtf8, true)),
        3
    ))]
    #[case::structure(DataType::Struct(vec![Field::new("value", DataType::LargeUtf8, true)].into()))]
    fn test_plan_decoded_bytes_projected_placeholder_capacity(
        #[case] data_type: DataType,
        #[values(0, 1, 100, 1024)] rows: u64,
    ) {
        let projection = StructuralProjection {
            mode: ListReadMode::Length,
            data_type: data_type.clone(),
        };
        let bound = projection.estimate(rows, 0).unwrap().bytes;
        let data = projection.placeholder_values(rows).unwrap();
        let array = arrow_array::make_array(data.into_arrow(data_type, true).unwrap());
        assert!(
            bound >= array.get_buffer_memory_size() as u64,
            "planned {bound}, retained {}",
            array.get_buffer_memory_size()
        );
        assert!(projection.estimate(u64::MAX, 0).is_err());
    }

    #[derive(Debug)]
    pub struct GuardIo {
        pub bytes: Bytes,
        pub payloads: Vec<Range<u64>>,
        pub reads: Mutex<Vec<Range<u64>>>,
    }

    impl EncodingsIo for GuardIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            for range in &ranges {
                assert!(
                    !self
                        .payloads
                        .iter()
                        .any(|p| p.start < range.end && range.start < p.end),
                    "read payload: {range:?}"
                );
            }
            self.reads.lock().unwrap().extend(ranges.iter().cloned());
            futures::future::ready(Ok(ranges
                .into_iter()
                .map(|r| self.bytes.slice(r.start as usize..r.end as usize))
                .collect()))
            .boxed()
        }
    }

    #[tokio::test]
    async fn metadata_cache_preserves_range_order_and_file_scope() {
        let io = Arc::new(GuardIo {
            bytes: Bytes::from((0..48).collect::<Vec<u8>>()),
            payloads: std::iter::once(8..40).collect(),
            reads: Mutex::default(),
        });
        let cache = LanceCache::with_capacity(1024 * 1024);
        let first_cache = cache.with_key_prefix("file-a");
        let first = StructuralMetadataIo::wrap(
            io.clone(),
            Some(lance_core::cache::WeakLanceCache::from(&first_cache)),
        );
        let ranges = vec![0..8, 40..48];
        let before = first.submit_request(ranges.clone(), 0).await.unwrap();
        let after = first
            .submit_request(ranges.into_iter().rev().collect(), 0)
            .await
            .unwrap();
        assert_eq!(before[0], after[1]);
        assert_eq!(before[1], after[0]);
        assert_eq!(io.reads.lock().unwrap().len(), 2);
        let second_cache = cache.with_key_prefix("file-b");
        let second = StructuralMetadataIo::wrap(
            io.clone(),
            Some(lance_core::cache::WeakLanceCache::from(&second_cache)),
        );
        second.submit_single(0..8, 0).await.unwrap();
        assert_eq!(io.reads.lock().unwrap().len(), 3);
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{Array, cast::AsArray};
use arrow_schema::DataType;
use datafusion_common::ScalarValue;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

use super::{IndexReader, btree::OrderableScalarValue};

/// Cardinality and serialized value length of one stored posting.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoredPostingStatistics {
    /// Number of stored row memberships.
    pub count: u64,
    /// Original serialized posting value length.
    pub bytes: u64,
}

#[derive(DeepSizeOf)]
pub(super) struct PostingDictionary {
    pub keys: BTreeMap<OrderableScalarValue, usize>,
    pub has_null: bool,
}

struct PostingDictionaryKey;
impl CacheKey for PostingDictionaryKey {
    type ValueType = PostingDictionary;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "dictionary".into()
    }

    fn type_name() -> &'static str {
        "PostingDictionary"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.scan-posting-dictionary", 1)
    }

    fn write_key(&self, _: &mut KeyBuilder) {}
}

pub(super) async fn dictionary(
    reader: &dyn IndexReader,
    file: &str,
    key_column: &str,
    key_type: &DataType,
    posting_column: &str,
    is_valid_key: fn(&ScalarValue) -> bool,
) -> Result<Arc<PostingDictionary>> {
    let schema = reader.schema();
    if schema
        .field(key_column)
        .is_none_or(|key| key.data_type() != *key_type)
        || schema
            .field(posting_column)
            .is_none_or(|value| value.data_type() != DataType::Binary)
    {
        return Err(Error::corrupt_file_named(
            file,
            format!("expected {key_column} of type {key_type} and binary {posting_column}"),
        ));
    }
    let load = || async {
        let mut keys = BTreeMap::new();
        let mut has_null = false;
        let mut offset = 0;
        if reader.num_rows() != 0 {
            let mut batches = reader
                .read_range_stream(0..reader.num_rows(), Some(&[key_column]), 4096, 2)
                .await?;
            while let Some(batch) = batches.try_next().await? {
                for row in 0..batch.num_rows() {
                    let key = ScalarValue::try_from_array(batch.column(0), row)?;
                    if !is_valid_key(&key) {
                        return Err(Error::corrupt_file_named(
                            file,
                            format!("invalid {key_column} value at row {offset}"),
                        ));
                    }
                    let duplicate = if key.is_null() {
                        std::mem::replace(&mut has_null, true)
                    } else {
                        keys.insert(OrderableScalarValue(key), offset).is_some()
                    };
                    if duplicate {
                        return Err(Error::corrupt_file_named(file, "duplicate posting key"));
                    }
                    offset += 1;
                }
            }
        }
        if offset != reader.num_rows() {
            return Err(Error::corrupt_file_named(
                file,
                "posting dictionary length disagrees with footer",
            ));
        }
        Ok(PostingDictionary { keys, has_null })
    };
    if let Some(cache) = reader.metadata_cache() {
        cache
            .get_or_insert_with_key(PostingDictionaryKey, load)
            .await
    } else {
        Ok(Arc::new(load().await?))
    }
}

pub(super) async fn read_posting_statistics(
    reader: &dyn IndexReader,
    file: &str,
    column: &str,
    offsets: Vec<Option<usize>>,
    parallelism: usize,
    cardinality: impl Fn(&[u8]) -> Result<u64> + Sync,
) -> Result<Vec<StoredPostingStatistics>> {
    let cardinality = &cardinality;
    stream::iter(offsets.into_iter().map(|offset| async move {
        let Some(offset) = offset else {
            return Ok(StoredPostingStatistics::default());
        };
        let batch = reader
            .read_range(offset..offset + 1, Some(&[column]))
            .await?;
        let values = batch
            .column_by_name(column)
            .and_then(|values| values.as_binary_opt::<i32>())
            .filter(|values| values.len() == 1 && !values.is_null(0))
            .ok_or_else(|| {
                Error::corrupt_file_named(file, format!("invalid {column} value at row {offset}"))
            })?;
        let value = values.value(0);
        Ok(StoredPostingStatistics {
            count: cardinality(value)?,
            bytes: value.len() as u64,
        })
    }))
    .buffered(parallelism.max(1))
    .try_collect()
    .await
}

#[cfg(test)]
mod tests {
    use std::{ops::Range, sync::Mutex};

    use arrow_array::{BinaryArray, RecordBatch, StringArray};
    use lance_core::cache::{LanceCache, WeakLanceCache};
    use lance_core::datatypes::Schema;
    use lance_derive::async_trait;

    use super::*;

    struct TrackedReader {
        batch: RecordBatch,
        schema: Schema,
        cache: LanceCache,
        reads: Mutex<Vec<(String, Range<usize>)>>,
    }

    #[async_trait]
    impl IndexReader for TrackedReader {
        fn metadata_cache(&self) -> Option<WeakLanceCache> {
            Some(WeakLanceCache::from(&self.cache))
        }

        async fn read_record_batch(&self, _: u64, _: u64) -> Result<RecordBatch> {
            unreachable!("posting statistics should project columns")
        }

        async fn read_range(
            &self,
            range: Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            let [column] = projection.unwrap() else {
                panic!("expected exactly one projected column")
            };
            self.reads
                .lock()
                .unwrap()
                .push(((*column).into(), range.clone()));
            let index = self.batch.schema().index_of(column).unwrap();
            Ok(self
                .batch
                .slice(range.start, range.len())
                .project(&[index])?)
        }

        async fn num_batches(&self, _: u64) -> u32 {
            1
        }
        fn num_rows(&self) -> usize {
            self.batch.num_rows()
        }
        fn schema(&self) -> &Schema {
            &self.schema
        }
    }

    #[tokio::test]
    async fn test_posting_scan_projection_and_warm_dictionary() {
        let batch = RecordBatch::try_from_iter([
            (
                "keys",
                Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])) as _,
            ),
            (
                "bitmaps",
                Arc::new(BinaryArray::from_vec(vec![&b"one"[..], b"", b"two"])) as _,
            ),
        ])
        .unwrap();
        let reader = TrackedReader {
            schema: Schema::try_from(batch.schema().as_ref()).unwrap(),
            batch,
            cache: LanceCache::with_capacity(1024 * 1024),
            reads: Mutex::new(Vec::new()),
        };
        let keys = dictionary(
            &reader,
            "test.lance",
            "keys",
            &DataType::Utf8,
            "bitmaps",
            |_| true,
        )
        .await
        .unwrap();
        assert!(keys.has_null);
        assert_eq!(keys.keys.len(), 2);
        let warm = dictionary(
            &reader,
            "test.lance",
            "keys",
            &DataType::Utf8,
            "bitmaps",
            |_| true,
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&keys, &warm));
        assert_eq!(&*reader.reads.lock().unwrap(), &[("keys".to_owned(), 0..3)]);

        let key = OrderableScalarValue(ScalarValue::from("a"));
        let stats = read_posting_statistics(
            &reader,
            "test.lance",
            "bitmaps",
            vec![keys.keys.get(&key).copied(), None],
            2,
            |bytes| {
                assert_eq!(bytes, b"one");
                Ok(17)
            },
        )
        .await
        .unwrap();
        assert_eq!((stats[0].count, stats[0].bytes), (17, 3));
        assert_eq!((stats[1].count, stats[1].bytes), (0, 0));
        assert_eq!(
            &*reader.reads.lock().unwrap(),
            &[("keys".to_owned(), 0..3), ("bitmaps".to_owned(), 0..1)]
        );
    }
}

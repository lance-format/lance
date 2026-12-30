// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! LSM reads of a table without a primary key: every row counts, and a flushed
//! generation has no primary-key index to open.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams};
use lance_linalg::distance::DistanceType;
use tempfile::TempDir;
use uuid::Uuid;

use super::LsmScanner;
use crate::Dataset;
use crate::dataset::mem_wal::{DatasetMemWalExt, ShardWriter};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;

const DIM: i32 = 8;

fn vector_of(i: i64) -> Vec<f32> {
    (0..DIM as i64)
        .map(|d| ((i * 7919 + d * i * 331) % 1009) as f32)
        .collect()
}

fn batch(ids: Vec<i64>, text: &str, vectors: Vec<Vec<f32>>) -> RecordBatch {
    let item = Field::new("item", DataType::Float32, true);
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("vec", DataType::FixedSizeList(Arc::new(item), DIM), true),
    ]);
    let texts = StringArray::from(vec![text; ids.len()]);
    let vectors = Float32Array::from(vectors.concat());
    let vectors = FixedSizeListArray::try_new_from_values(vectors, DIM).unwrap();
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(texts),
            Arc::new(vectors),
        ],
    )
    .unwrap()
}

struct Table {
    // Dropped before the directory it writes to.
    writer: ShardWriter,
    dataset: Arc<Dataset>,
    _dir: TempDir,
}

/// Ids `0..rows` in the base table with a full-text index, then ids 0 and 1000
/// in one flushed generation. Both are close to the vector of row 100.
async fn flushed_table(rows: i64) -> Table {
    let table = table(rows).await;
    let mut near = [vector_of(100), vector_of(100)];
    near[0][0] += 1.0;
    near[1][0] += 2.0;
    let rows = batch(vec![0, 1000], "wal", near.to_vec());
    table.writer.put(vec![rows]).await.unwrap();
    table.writer.force_freeze_active().await.unwrap();
    table.writer.wait_for_flush_drain().await.unwrap();
    table
}

async fn table(rows: i64) -> Table {
    let dir = tempfile::tempdir().unwrap();
    let base = batch(
        (0..rows).collect(),
        "base",
        (0..rows).map(vector_of).collect(),
    );
    let schema = base.schema();
    let reader = RecordBatchIterator::new([Ok(base)], schema);
    let mut dataset = Dataset::write(reader, dir.path().to_str().unwrap(), None)
        .await
        .unwrap();
    let fts = InvertedIndexParams::default();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &fts, true)
        .await
        .unwrap();
    // Too few rows to train the codebook means no vector index.
    if rows >= 256 {
        let pq = VectorIndexParams::ivf_pq(1, 8, 2, DistanceType::L2, 10);
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &pq, true)
            .await
            .unwrap();
    }
    dataset.initialize_mem_wal().execute().await.unwrap();
    let writer = dataset
        .mem_wal_writer_builder(Uuid::new_v4())
        .open()
        .await
        .unwrap();
    Table {
        writer,
        dataset: Arc::new(dataset),
        _dir: dir,
    }
}

impl Table {
    /// Two batches that stay in memory.
    async fn put_in_memory(&self) {
        for ids in [vec![2000, 2001], vec![2002, 2000]] {
            let vectors = ids.iter().map(|id| vector_of(*id)).collect();
            let rows = batch(ids, "memory", vectors);
            self.writer.put(vec![rows]).await.unwrap();
        }
    }

    async fn scanner(&self, with_base: bool) -> LsmScanner {
        let details = self.dataset.mem_wal_index_details().await.unwrap().unwrap();
        let snapshots = self.dataset.mem_wal_shard_snapshots().await.unwrap();
        let scanner = if with_base {
            LsmScanner::new(self.dataset.clone(), snapshots, vec![])
        } else {
            let schema = Arc::new(Schema::from(self.dataset.schema()));
            LsmScanner::without_base_table(schema, self.dataset.uri(), snapshots, vec![])
        };
        let memtables = self.writer.in_memory_memtable_refs().await.unwrap();
        scanner
            .with_mem_wal_dir_id(details.dir_id)
            .with_in_memory_memtables(self.writer.shard_id(), memtables)
    }
}

fn sorted_ids(batch: &RecordBatch) -> Vec<i64> {
    let mut ids = batch["id"].as_primitive::<Int64Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn scan_without_primary_key_keeps_every_memtable_row() {
    let table = table(3).await;
    table.put_in_memory().await;

    let scanner = table.scanner(true).await;
    assert_eq!(scanner.count_rows().await.unwrap(), 7);
    let rows = scanner.try_into_batch().await.unwrap();
    assert_eq!(sorted_ids(&rows), [0, 1, 2, 2000, 2000, 2001, 2002]);

    // The newest row of the memtable does not match.
    let scanner = table.scanner(true).await.filter("id = 2001").unwrap();
    assert_eq!(scanner.count_rows().await.unwrap(), 1);
    let rows = scanner.try_into_batch().await.unwrap();
    assert_eq!(sorted_ids(&rows), [2001]);
}

#[tokio::test]
async fn scan_without_primary_key_reads_flushed_rows() {
    let table = flushed_table(3).await;
    table.put_in_memory().await;
    for (with_base, expected) in [
        (true, vec![0, 0, 1, 2, 1000, 2000, 2000, 2001, 2002]),
        (false, vec![0, 1000, 2000, 2000, 2001, 2002]),
    ] {
        let scanner = table.scanner(with_base).await;
        assert_eq!(scanner.count_rows().await.unwrap(), expected.len() as u64);
        let rows = scanner.try_into_batch().await.unwrap();
        assert_eq!(sorted_ids(&rows), expected);
    }
}

#[tokio::test]
async fn full_text_search_without_primary_key_reads_every_source() {
    let table = flushed_table(3).await;
    table.put_in_memory().await;
    let query = FullTextSearchQuery::new("base wal memory".to_string())
        .with_column("text".to_string())
        .unwrap();
    let scanner = table.scanner(true).await.full_text_search(query).unwrap();
    let rows = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        sorted_ids(&rows),
        [0, 0, 1, 2, 1000, 2000, 2000, 2001, 2002]
    );
}

/// Each source must return exact distances, or its approximate ones would be
/// ranked against another source's.
#[tokio::test]
async fn vector_search_without_primary_key_ranks_exact_distances() {
    let table = flushed_table(512).await;
    let query = vector_of(100);
    let rows = table
        .scanner(true)
        .await
        .nearest("vec", &Float32Array::from(query.clone()), 5)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let ids = rows["id"].as_primitive::<Int64Type>().values();
    assert_eq!(ids[..3], [100, 0, 1000]);
    let distances = rows["_distance"].as_primitive::<Float32Type>().values();
    let vectors = rows["vec"].as_fixed_size_list();
    assert_eq!(distances.len(), 5);
    for (row, distance) in distances.iter().enumerate() {
        let vector = vectors.value(row);
        let exact: f32 = vector
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .zip(&query)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        assert!(
            (distance - exact).abs() <= exact * 1e-5,
            "row {row}: {distance} is not {exact}"
        );
    }
}

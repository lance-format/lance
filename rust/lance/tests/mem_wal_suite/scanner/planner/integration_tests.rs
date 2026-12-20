// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Integration tests that verify LSM scanner behavior with real datasets.
//!
//! These tests validate:
//! - Query plan structure for different configurations
//! - Deduplication correctness across multiple LSM levels
//! - Both with and without BTree index optimization

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray, record_batch};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::common::ScalarValue;
use futures::TryStreamExt;
use lance_index::mem_wal::CompactedSsTable;
use uuid::Uuid;

use lance::dataset::mem_wal::DatasetMemWalExt;
use lance::dataset::mem_wal::index::{IndexStore, MemIndexSpec};
use lance::dataset::mem_wal::memtable::batch_store::BatchStore;
use lance::dataset::mem_wal::scanner::ShardSnapshot;
use lance::dataset::mem_wal::scanner::{
    InMemoryMemTableRef, InMemoryMemTables, LsmDataSourceCollector,
};
use lance::dataset::mem_wal::scanner::{LsmPointLookupPlanner, LsmScanner};
use lance::dataset::mem_wal::util::sstable_uri;
use lance::dataset::scanner::ColumnOrdering;
use lance::dataset::write::merge_insert::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
use lance::dataset::{Dataset, WriteParams};
use lance::utils::test::assert_plan_node_equals;
use lance::utils::test::internals::mem_wal::RunOnOpen;
use lance_core::datatypes::Schema as LanceSchema;

/// Create test schema with id as primary key.
fn create_pk_schema() -> Arc<ArrowSchema> {
    let mut id_metadata = HashMap::new();
    id_metadata.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);

    Arc::new(ArrowSchema::new(vec![
        id_field,
        Field::new("name", DataType::Utf8, true),
    ]))
}

/// Create a test batch with given ids and name prefix.
fn create_test_batch(schema: &ArrowSchema, ids: &[i32], name_prefix: &str) -> RecordBatch {
    let names: Vec<String> = ids
        .iter()
        .map(|id| format!("{}_{}", name_prefix, id))
        .collect();
    RecordBatch::try_new(
        Arc::new(schema.clone()),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(StringArray::from(names)),
        ],
    )
    .unwrap()
}

/// Create a dataset at the given URI with the provided batches. Also writes
/// the standalone PK sidecar (on `id`) so an SSTable source can be
/// probed by the block-list; harmless for a base table (never probed).
async fn create_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
    let schema = batches[0].schema();
    let has_id = schema.column_with_name("id").is_some();
    let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema);
    let dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
        .await
        .unwrap();
    if has_id {
        lance::dataset::mem_wal::scanner::write_pk_sidecar(uri, &batches, &["id"])
            .await
            .unwrap();
    }
    dataset
}

/// Build an in-memory memtable's `(batch_store, index_store)` with the PK
/// index enabled and populated (mirrors production — the block-list needs
/// the PK index to dedup in-memory generations).
fn pk_indexed(batches: &[RecordBatch]) -> (Arc<BatchStore>, Arc<IndexStore>) {
    let batch_store = Arc::new(BatchStore::with_capacity(100));
    let mut index = IndexStore::new();
    index.enable_pk_index(&[("id".to_string(), 0)]);
    for b in batches {
        let (bp, off, _) = batch_store.append(b.clone()).unwrap();
        index.insert_with_batch_position(b, off, Some(bp)).unwrap();
    }
    (batch_store, Arc::new(index))
}

/// Setup a multi-level LSM structure with:
/// - Base table: ids 1-5 with "base" prefix
/// - SSTable gen1: ids 3,4 (updates) with "gen1" prefix
/// - SSTable gen2: ids 4,5 (updates) + id 6 (new) with "gen2" prefix
/// - Active memtable: ids 5,6 (updates) + id 7 (new) with "active" prefix
///
/// Expected deduplication results:
/// - id=1: "base_1" (only in base)
/// - id=2: "base_2" (only in base)
/// - id=3: "gen1_3" (updated in gen1)
/// - id=4: "gen2_4" (updated in gen1 then gen2, keep gen2)
/// - id=5: "active_5" (updated in gen2 then active, keep active)
/// - id=6: "active_6" (added in gen2 then updated in active, keep active)
/// - id=7: "active_7" (added in active)
async fn setup_multi_level_lsm() -> (
    Arc<Dataset>,
    Vec<ShardSnapshot>,
    Option<(Uuid, InMemoryMemTables)>,
    Vec<String>,
    String, // temp_dir path for cleanup
) {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_path = temp_dir.path().to_str().unwrap();

    // Create base table
    let base_uri = format!("{}/base", base_path);
    let base_batch = create_test_batch(&schema, &[1, 2, 3, 4, 5], "base");
    let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

    // Create SSTable gen1 as a separate dataset
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    let gen1_batch = create_test_batch(&schema, &[3, 4], "gen1");
    create_dataset(&gen1_uri, vec![gen1_batch]).await;

    // Create SSTable gen2 as a separate dataset
    let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
    let gen2_batch = create_test_batch(&schema, &[4, 5, 6], "gen2");
    create_dataset(&gen2_uri, vec![gen2_batch]).await;

    // Build shard snapshot
    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(3)
        .with_sstable(1, "gen_1".to_string())
        .with_sstable(2, "gen_2".to_string());

    // Create active memtable
    let (batch_store, index_store) =
        pk_indexed(&[create_test_batch(&schema, &[5, 6, 7], "active")]);

    let active_memtable = InMemoryMemTables {
        active: InMemoryMemTableRef {
            batch_store,
            index_store,
            schema: schema.clone(),
            generation: 3,
        },
        frozen: vec![],
    };

    let pk_columns = vec!["id".to_string()];

    // Keep temp_dir alive by storing path
    let temp_path = temp_dir.keep().to_string_lossy().to_string();

    (
        base_dataset,
        vec![shard_snapshot],
        Some((shard_id, active_memtable)),
        pk_columns,
        temp_path,
    )
}

#[tokio::test]
async fn test_lsm_scan_query_plan_without_memtable_gen() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner without requesting _memtable_gen
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();

    // Verify the plan (gen DESC order: active -> gen2 -> gen1 -> base):
    // - plain UnionExec at top
    // - active arm: MemTableDedupScanExec (newest gen, not block-listed)
    // - older arms: PkBlockFilterExec (cross-gen block-list) -> LanceRead
    assert_plan_node_equals(
        plan,
        "ProjectionExec:...
  OrderedConcatExec
UnionExec
MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
PkBlockFilterExec: pk_cols=[id]...
  LanceRead:...gen_2...
PkBlockFilterExec: pk_cols=[id]...
  LanceRead:...gen_1...
PkBlockFilterExec: pk_cols=[id]...
  LanceRead:...base/data...refine_filter=--",
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn test_lsm_scan_query_plan_with_memtable_gen() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner requesting _memtable_gen
    let mut scanner =
        LsmScanner::new(base_dataset, shard_snapshots, pk_columns).with_memtable_gen();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();

    // Verify the plan with `_memtable_gen` tags (gen DESC order):
    // - plain UnionExec at top
    // - each arm: MemtableGenTagExec -> (PkBlockFilterExec ->) data source
    //   - gen3 (active): MemtableGenTagExec -> MemTableDedupScanExec
    //   - gen2/gen1/base: MemtableGenTagExec -> PkBlockFilterExec -> LanceRead
    assert_plan_node_equals(
        plan,
        "ProjectionExec:...
  OrderedConcatExec
UnionExec
MemtableGenTagExec: gen=gen3
  MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
MemtableGenTagExec: gen=gen2
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...gen_2...
MemtableGenTagExec: gen=gen1
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...gen_1...
MemtableGenTagExec: gen=base
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...base/data...refine_filter=--",
    )
    .await
    .unwrap();
}

/// Source scans are built with bounded concurrency and reassembled in
/// source order. With more generations than the concurrency bound, every
/// key's newest version must still win: a misordered zip of sources and
/// scans would attach a block list or generation tag to the wrong arm.
#[tokio::test]
async fn test_lsm_scan_many_generations_keep_newest_per_key() {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
    let base =
        Arc::new(create_dataset(&base_uri, vec![create_test_batch(&schema, &[1], "base")]).await);
    let shard_id = Uuid::new_v4();
    let gens = lance::utils::test::internals::mem_wal::SOURCE_SCAN_BUILD_CONCURRENCY * 2 + 3;
    let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(gens as u64 + 1);
    for g in 1..=gens {
        let uri = format!("{}/_mem_wal/{}/gen_{}", base_uri, shard_id, g);
        // Every generation rewrites key 1 and adds its own key.
        create_dataset(
            &uri,
            vec![create_test_batch(
                &schema,
                &[1, g as i32 + 1],
                &format!("gen{g}"),
            )],
        )
        .await;
        snapshot = snapshot.with_sstable(g as u64, format!("gen_{g}"));
    }
    let scanner = LsmScanner::new(base, vec![snapshot], vec!["id".to_string()]);
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            assert!(
                results
                    .insert(ids.value(i), names.value(i).to_string())
                    .is_none(),
                "key {} returned twice",
                ids.value(i)
            );
        }
    }
    assert_eq!(results.len(), gens + 1);
    assert_eq!(results.get(&1), Some(&format!("gen{gens}_1")));
    for g in 1..=gens {
        assert_eq!(
            results.get(&(g as i32 + 1)),
            Some(&format!("gen{g}_{}", g + 1))
        );
    }
}

#[tokio::test]
async fn test_lsm_scan_deduplication_results() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // Execute and collect results
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Collect all results into a map for easy verification
    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // Verify deduplication kept the newest version of each row
    assert_eq!(results.len(), 7, "Should have 7 unique rows after dedup");

    // id=1: only in base
    assert_eq!(results.get(&1), Some(&"base_1".to_string()));
    // id=2: only in base
    assert_eq!(results.get(&2), Some(&"base_2".to_string()));
    // id=3: updated in gen1
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    // id=4: updated in gen1, then gen2 -> keep gen2
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    // id=5: updated in gen2, then active -> keep active
    assert_eq!(results.get(&5), Some(&"active_5".to_string()));
    // id=6: added in gen2, updated in active -> keep active
    assert_eq!(results.get(&6), Some(&"active_6".to_string()));
    // id=7: only in active
    assert_eq!(results.get(&7), Some(&"active_7".to_string()));
}

/// The filtered-read plan applies the cross-generation block-list (older
/// generations whose PKs are superseded by a newer one are filtered), while
/// results stay newest-per-PK.
#[tokio::test]
async fn test_lsm_scan_filtered_read_applies_block_list() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // base/gen1/gen2 all hold PKs superseded by a newer generation, so each
    // is wrapped in a `PkBlockFilterExec`; the newest (active) arm is not.
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!(
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    assert!(
        plan_str.contains("PkBlockFilterExec"),
        "filtered-read plan must apply the cross-gen block-list, got:\n{}",
        plan_str
    );

    // Results stay correct (newest-per-PK across generations).
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }
    assert_eq!(results.len(), 7);
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    assert_eq!(results.get(&5), Some(&"active_5".to_string()));
    assert_eq!(results.get(&6), Some(&"active_6".to_string()));
}

/// Regression for the concurrent-read-vs-flush hole: a frozen
/// (frozen-awaiting-flush) memtable is not yet recorded as an
/// SSTable, but its rows must still be in the scan's read union and
/// dedup correctly by generation across the active/frozen seam.
///
/// Layout: base(0) ids 1-5, SSTable gen1 ids 3,4, SSTable gen2 ids
/// 4,5,6, frozen memtable gen3 ids 6,7, active memtable gen4 ids 7,8.
#[tokio::test]
async fn test_lsm_scan_frozen_memtable_in_read_union() {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_path = temp_dir.path().to_str().unwrap();

    let base_uri = format!("{}/base", base_path);
    let base_dataset = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&schema, &[1, 2, 3, 4, 5], "base")],
        )
        .await,
    );

    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(&gen1_uri, vec![create_test_batch(&schema, &[3, 4], "gen1")]).await;
    let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
    create_dataset(
        &gen2_uri,
        vec![create_test_batch(&schema, &[4, 5, 6], "gen2")],
    )
    .await;

    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(4)
        .with_sstable(1, "gen_1".to_string())
        .with_sstable(2, "gen_2".to_string());

    // Frozen gen3 (NOT in the manifest) and active gen4.
    let (frozen_store, frozen_index) = pk_indexed(&[create_test_batch(&schema, &[6, 7], "frozen")]);
    let frozen = InMemoryMemTableRef {
        batch_store: frozen_store,
        index_store: frozen_index,
        schema: schema.clone(),
        generation: 3,
    };

    let (active_store, active_index) = pk_indexed(&[create_test_batch(&schema, &[7, 8], "active")]);
    let in_memory = InMemoryMemTables {
        active: InMemoryMemTableRef {
            batch_store: active_store,
            index_store: active_index,
            schema: schema.clone(),
            generation: 4,
        },
        frozen: vec![frozen],
    };

    let scanner = LsmScanner::new(base_dataset, vec![shard_snapshot], vec!["id".to_string()])
        .with_in_memory_memtables(shard_id, in_memory);

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    assert_eq!(results.len(), 8, "ids 1-8 should all be present");
    assert_eq!(results.get(&1), Some(&"base_1".to_string()));
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    assert_eq!(results.get(&5), Some(&"gen2_5".to_string()));
    // id=6: in SSTable gen2 AND frozen gen3 -> frozen wins. This is the
    // bug: pre-fix the frozen memtable fell out of the read union and
    // id=6 resolved to "gen2_6".
    assert_eq!(results.get(&6), Some(&"frozen_6".to_string()));
    // id=7: in frozen gen3 AND active gen4 -> active wins across the seam.
    assert_eq!(results.get(&7), Some(&"active_7".to_string()));
    assert_eq!(results.get(&8), Some(&"active_8".to_string()));
}

#[tokio::test]
async fn test_lsm_scan_with_projection() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner with projection (only id column)
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .project(&["id"])
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // Execute and collect results
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Verify schema only has "id" column
    let schema = batches[0].schema();
    assert_eq!(schema.fields().len(), 1);
    assert_eq!(schema.field(0).name(), "id");

    // Count total rows
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 7, "Should have 7 unique rows after dedup");
}

#[tokio::test]
async fn test_lsm_scan_with_limit() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner with limit
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .limit(Some(3), None)
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // Execute and collect results
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Count total rows
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 3, "Should have 3 rows due to limit");
}

/// Helper: collect the `id` column of a scan result.
async fn scan_ids(scanner: LsmScanner) -> Vec<i32> {
    let batch = scanner.try_into_batch().await.unwrap();
    batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .iter()
        .map(|v| v.unwrap())
        .collect()
}

#[tokio::test]
async fn test_lsm_scan_order_by_ranks_across_sources() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
            "id".to_string(),
        )]))
        .unwrap()
        .limit(Some(3), None)
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    assert_eq!(
        scan_ids(scanner).await,
        vec![7, 6, 5],
        "top-k must rank over every source, not the first source to yield"
    );
}

/// The any-N limit pushdown is unsound under a sort: it hands the sort the
/// first `n` rows in *scan* order. With ids written ascending and a
/// descending sort, a source-level fetch would return the k lowest ids.
#[tokio::test]
async fn test_lsm_scan_order_by_suppresses_any_n_pushdown() {
    let schema = create_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let ids: Vec<i32> = (1..=10).collect();
    let base =
        Arc::new(create_dataset(&base_uri, vec![create_test_batch(&schema, &ids, "base")]).await);

    let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
        .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
            "id".to_string(),
        )]))
        .unwrap()
        .limit(Some(3), None)
        .unwrap();

    assert_eq!(scan_ids(scanner).await, vec![10, 9, 8]);
}

/// The sort sits above the cross-generation block-list, so a stale base row
/// that would have out-ranked the live ones neither appears in the top-k
/// nor consumes one of its slots.
#[tokio::test]
async fn test_lsm_scan_order_by_ranks_live_rows_only() {
    let schema = create_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&schema, &[1, 2, 3], "zzz")],
        )
        .await,
    );

    // id=3's live name sorts last, so descending by name the live top-2 is
    // zzz_2, zzz_1 -- the superseded zzz_3 must not take the first slot.
    let (batch_store, index_store) = pk_indexed(&[create_test_batch(&schema, &[3], "aaa")]);
    let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
        .with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store,
                    schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
            "name".to_string(),
        )]))
        .unwrap()
        .limit(Some(2), None)
        .unwrap();

    assert_eq!(scan_ids(scanner).await, vec![2, 1]);
}

/// Base rows `id=1, meta={a:1, b:9}` and `id=2, meta={a:2, b:0}`.
async fn struct_key_base(uri: &str) -> Arc<Dataset> {
    use arrow_array::StructArray;
    let mut id_metadata = HashMap::new();
    id_metadata.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let meta_fields = vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ];
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(id_metadata),
        Field::new("meta", DataType::Struct(meta_fields.clone().into()), false),
    ]));
    let meta = StructArray::new(
        meta_fields.into(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![9, 0])),
        ],
        None,
    );
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(meta)],
    )
    .unwrap();
    Arc::new(create_dataset(uri, vec![batch]).await)
}

/// Sorting a struct key whose projection prunes its children would compare
/// the pruned struct, ranking by `meta.b` instead of `meta`. Both the scan
/// and the point-lookup entry points must reject it.
#[tokio::test]
async fn test_lsm_scan_order_by_rejects_pruned_struct_key() {
    let temp = tempfile::tempdir().unwrap();
    let base = struct_key_base(&format!("{}/base", temp.path().to_str().unwrap())).await;
    let ordered = |filter: Option<&str>, projection: &[&str]| {
        let mut scanner = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .project(projection)
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                "meta".to_string(),
            )]))
            .unwrap()
            .limit(Some(1), None)
            .unwrap();
        if let Some(filter) = filter {
            scanner = scanner.filter(filter).unwrap();
        }
        scanner
    };

    for filter in [None, Some("id IN (1, 2)")] {
        assert_eq!(
            scan_ids(ordered(filter, &["id", "meta"])).await,
            vec![1],
            "full struct key ranks by meta.a first ({filter:?})"
        );
        let err = ordered(filter, &["id", "meta.b"])
            .try_into_batch()
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("meta"),
            "pruned struct key must be rejected ({filter:?}): {err}"
        );
    }
}

/// An ordered `LIMIT 0` returns no rows with the projected schema, on both
/// the scan and the point-lookup entry points.
#[tokio::test]
async fn test_lsm_scan_order_by_limit_zero() {
    let schema = create_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base = Arc::new(
        create_dataset(&base_uri, vec![create_test_batch(&schema, &[1, 2, 3], "b")]).await,
    );

    for filter in [None, Some("id IN (1, 2)")] {
        let ordered = |limit| {
            let mut scanner = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                .project(&["name"])
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                    "name".to_string(),
                )]))
                .unwrap()
                .limit(Some(limit), None)
                .unwrap();
            if let Some(filter) = filter {
                scanner = scanner.filter(filter).unwrap();
            }
            scanner
        };
        let expected = ordered(1).try_into_batch().await.unwrap().schema();
        let batch = ordered(0).try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 0, "{filter:?}");
        assert_eq!(batch.schema(), expected, "{filter:?}");
    }
}

#[tokio::test]
async fn test_lsm_scan_limit_offset_refills_after_update_shadow_across_fragments() {
    let schema = create_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base_batch = create_test_batch(&schema, &[1, 2, 3, 4], "base");
    let reader = RecordBatchIterator::new([Ok(base_batch)], schema.clone());
    let base = Arc::new(
        Dataset::write(
            reader,
            &base_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        base.get_fragments().len(),
        2,
        "the stale prefix and live rows must occupy separate fragments"
    );

    // The newest values for ids 1 and 2 no longer match the predicate, so
    // their matching base values are shadowed.  The second base fragment
    // still contains the live matches that must fill offset + limit.
    let (batch_store, index_store) = pk_indexed(&[create_test_batch(&schema, &[1, 2], "active")]);
    let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
        .with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store,
                    schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .filter("name LIKE 'base%'")
        .unwrap()
        .limit(Some(1), Some(1))
        .unwrap();

    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        ids.iter().collect::<Vec<_>>(),
        vec![Some(4)],
        "offset=1, limit=1 must skip id=3 after shadow filtering"
    );
}

#[tokio::test]
async fn test_lsm_scan_multi_shard_order_is_deterministic() {
    let schema = create_pk_schema();
    let shards = [(1u128, [1, 2, 3]), (2u128, [4, 5, 6])];
    let scan_ids = |reverse_registration: bool| {
        let schema = schema.clone();
        let mut shards = shards.to_vec();
        if reverse_registration {
            shards.reverse();
        }
        async move {
            let mut scanner = LsmScanner::without_base_table(
                schema.clone(),
                "memory://multi-shard-order",
                vec![],
                vec!["id".to_string()],
            );
            for (shard, ids) in shards {
                let (batch_store, index_store) =
                    pk_indexed(&[create_test_batch(&schema, &ids, "active")]);
                scanner = scanner.with_in_memory_memtables(
                    Uuid::from_u128(shard),
                    InMemoryMemTables {
                        active: InMemoryMemTableRef {
                            batch_store,
                            index_store,
                            schema: schema.clone(),
                            generation: 1,
                        },
                        frozen: vec![],
                    },
                );
            }
            let batch = scanner.try_into_batch().await.unwrap();
            let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
            ids.values().to_vec()
        }
    };

    // Shard memtables are held in hash maps; the scan must not inherit
    // their iteration order, or an offset pages through a different
    // row order on each read.
    for reverse_registration in [false, true] {
        for attempt in 0..10 {
            assert_eq!(
                scan_ids(reverse_registration).await,
                vec![4, 5, 6, 1, 2, 3],
                "reverse_registration={reverse_registration}, attempt={attempt}"
            );
        }
    }
}

#[tokio::test]
async fn test_lsm_scan_with_offset_without_limit() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .limit(Some(3), None)
        .unwrap()
        .limit(None, Some(2))
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(
        total_rows, 5,
        "offset-only scan should skip 2 rows from the 7-row deduped result"
    );
}

#[tokio::test]
async fn test_lsm_scan_base_only() {
    let (base_dataset, _, _, pk_columns, _temp_path) = setup_multi_level_lsm().await;

    // Create scanner with only base table (no shard snapshots or active memtable)
    let scanner = LsmScanner::new(base_dataset.clone(), vec![], pk_columns.clone());

    let plan = scanner.create_plan().await.unwrap();

    // A single source collapses to just its scan: no union, no block-list
    // (nothing supersedes the base), no dedup.
    assert_plan_node_equals(
        plan,
        "ProjectionExec:...
  LanceRead:...base/data...refine_filter=--",
    )
    .await
    .unwrap();

    // A base-only source has no cross-generation block filter, so its
    // finite limit remains safe to push into the physical Lance read.
    let scanner = LsmScanner::new(base_dataset, vec![], pk_columns)
        .limit(Some(3), None)
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    assert_plan_node_equals(
        plan,
        "GlobalLimitExec: skip=0, fetch=3
  ProjectionExec:...
LocalLimitExec: fetch=3
  LanceRead:...base/data...range_before=Some(0..3)...refine_filter=--",
    )
    .await
    .unwrap();

    // Execute and verify all 5 base rows are returned
    let scanner = LsmScanner::new(
        Arc::new(
            Dataset::open(&format!("{}/base", _temp_path))
                .await
                .unwrap(),
        ),
        vec![],
        vec!["id".to_string()],
    );
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 5, "Should have 5 rows from base table");
}

#[tokio::test]
async fn test_lsm_scan_sstable_only_no_active() {
    let (base_dataset, shard_snapshots, _, pk_columns, _temp_path) = setup_multi_level_lsm().await;

    // Create scanner with base + flushed (no active memtable)
    let scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);

    // Execute and collect results
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Collect all results into a map
    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // Verify results (without active memtable)
    assert_eq!(results.len(), 6, "Should have 6 unique rows (no id=7)");
    assert_eq!(results.get(&1), Some(&"base_1".to_string()));
    assert_eq!(results.get(&2), Some(&"base_2".to_string()));
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    // Without active, gen2 is newest
    assert_eq!(results.get(&5), Some(&"gen2_5".to_string()));
    assert_eq!(results.get(&6), Some(&"gen2_6".to_string()));
    // id=7 doesn't exist without active memtable
    assert_eq!(results.get(&7), None);
}

#[tokio::test]
async fn test_lsm_scan_with_row_address() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner requesting _rowaddr
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns).with_row_address();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();

    // Verify plan with keep_addr=true (no _memtable_gen, so no MemtableGenTagExec).
    // Non-base arms wrap their scan in a ProjectionExec that NULLs `_rowaddr`:
    // per-source addresses are not meaningful to the caller. The base arm
    // leaves `_rowaddr` real. Older generations are block-list filtered.
    assert_plan_node_equals(
        plan,
        "ProjectionExec:...
  OrderedConcatExec
UnionExec
ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
  MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...gen_2...
ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...gen_1...
PkBlockFilterExec: pk_cols=[id]...
  LanceRead:...base/data...refine_filter=--",
    )
    .await
    .unwrap();

    // Execute and verify _rowaddr column is present
    let scanner = LsmScanner::new(
        Arc::new(
            Dataset::open(&format!("{}/base", _temp_path))
                .await
                .unwrap(),
        ),
        vec![],
        vec!["id".to_string()],
    )
    .with_row_address();

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Verify schema includes _rowaddr
    let schema = batches[0].schema();
    assert!(
        schema.column_with_name("_rowaddr").is_some(),
        "Schema should include _rowaddr"
    );
}

#[tokio::test]
async fn test_lsm_scan_with_both_memtable_gen_and_row_address() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner requesting both _memtable_gen and _rowaddr
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .with_memtable_gen()
        .with_row_address();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();

    // Verify plan with both with_memtable_gen=true and keep_addr=true.
    // Non-base arms wrap their SortExec in a ProjectionExec that NULLs
    // `_rowaddr`; base leaves it real (so callers can still use it for
    // `take_rows`). MemtableGenTagExec sits above the NULL projection.
    assert_plan_node_equals(
        plan,
        "ProjectionExec:...
  OrderedConcatExec
UnionExec
MemtableGenTagExec: gen=gen3
  ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
    MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
MemtableGenTagExec: gen=gen2
  ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...gen_2...
MemtableGenTagExec: gen=gen1
  ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...gen_1...
MemtableGenTagExec: gen=base
  PkBlockFilterExec: pk_cols=[id]...
    LanceRead:...base/data...refine_filter=--",
    )
    .await
    .unwrap();
}

/// Setup LSM with BTree index on the primary key for filter optimization tests.
///
/// Similar to setup_multi_level_lsm but:
/// - Active memtable has a BTree index on the `id` column
/// - SSTables have BTree index created (enabling ScalarIndexQuery)
async fn setup_multi_level_lsm_with_btree_index() -> (
    Arc<Dataset>,
    Vec<ShardSnapshot>,
    Option<(Uuid, InMemoryMemTables)>,
    Vec<String>,
    String,
) {
    use lance::index::CreateIndexBuilder;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_path = temp_dir.path().to_str().unwrap();

    // Create base table with BTree index
    let base_uri = format!("{}/base", base_path);
    let base_batch = create_test_batch(&schema, &[1, 2, 3, 4, 5], "base");
    let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;

    // Create BTree index on base table
    let params = ScalarIndexParams::default();
    CreateIndexBuilder::new(&mut base_dataset, &["id"], IndexType::BTree, &params)
        .await
        .unwrap();

    // Reload dataset to pick up the index
    let base_dataset = Arc::new(Dataset::open(&base_uri).await.unwrap());

    // Create SSTable gen1 with BTree index
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    let gen1_batch = create_test_batch(&schema, &[3, 4], "gen1");
    let mut gen1_dataset = create_dataset(&gen1_uri, vec![gen1_batch]).await;
    CreateIndexBuilder::new(&mut gen1_dataset, &["id"], IndexType::BTree, &params)
        .await
        .unwrap();

    // Create SSTable gen2 with BTree index
    let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
    let gen2_batch = create_test_batch(&schema, &[4, 5, 6], "gen2");
    let mut gen2_dataset = create_dataset(&gen2_uri, vec![gen2_batch]).await;
    CreateIndexBuilder::new(&mut gen2_dataset, &["id"], IndexType::BTree, &params)
        .await
        .unwrap();

    // Build shard snapshot
    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(3)
        .with_sstable(1, "gen_1".to_string())
        .with_sstable(2, "gen_2".to_string());

    // Create active memtable with BTree index
    let batch_store = Arc::new(BatchStore::with_capacity(100));
    let mut index_store = IndexStore::from_specs(
        &[MemIndexSpec::btree("id_idx", 0, "id")],
        &LanceSchema::try_from(schema.as_ref()).unwrap(),
        100,
        4,
    )
    .unwrap();
    // Reuse it as the PK index so the block-list can dedup this generation.
    index_store.enable_pk_index(&[("id".to_string(), 0)]);

    let active_batch = create_test_batch(&schema, &[5, 6, 7], "active");
    let _ = batch_store.append(active_batch.clone());

    // Index the batch with row offset 0 and batch position 0
    index_store
        .insert_with_batch_position(&active_batch, 0, Some(0))
        .unwrap();

    let index_store = Arc::new(index_store);

    let active_memtable = InMemoryMemTables {
        active: InMemoryMemTableRef {
            batch_store,
            index_store,
            schema: schema.clone(),
            generation: 3,
        },
        frozen: vec![],
    };

    let pk_columns = vec!["id".to_string()];
    let temp_path = temp_dir.keep().to_string_lossy().to_string();

    (
        base_dataset,
        vec![shard_snapshot],
        Some((shard_id, active_memtable)),
        pk_columns,
        temp_path,
    )
}

#[tokio::test]
async fn test_lsm_scan_with_btree_index_filter() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm_with_btree_index().await;

    // Use a range filter that is semantically `id = 5` but is NOT a
    // point-lookup shape, so it exercises the union/block-list/dedup/
    // pushdown structure asserted below. (The `id = 5` *equality* shape now
    // routes to the fast point-lookup node — verified separately at the end
    // of this test.)
    let mut scanner = LsmScanner::new(
        base_dataset.clone(),
        shard_snapshots.clone(),
        pk_columns.clone(),
    )
    .filter("id >= 5 AND id <= 5")
    .unwrap();
    if let Some((shard_id, memtable)) = active_memtable.clone() {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();

    // Verify plan structure with a B-tree on the memtable.
    // Instead of complex pattern matching, verify key components directly:
    use datafusion::physical_plan::displayable;
    let plan_str = format!("{}", displayable(plan.as_ref()).indent(true));

    // 1. Verify overall structure
    assert!(plan_str.contains("UnionExec"), "Should have UnionExec");
    assert!(
        plan_str.contains("PkBlockFilterExec"),
        "older generations should be block-list filtered"
    );
    assert!(
        !plan_str.contains("DeduplicateExec"),
        "filtered read must not use a cross-source DeduplicateExec"
    );

    // 2. The active arm uses the fused dedup scan: it deduplicates to
    //    newest-per-PK *before* applying the predicate, so by default it
    //    forgoes the index route (the dedup must see every version). See
    //    MemTableDedupScanExec.
    assert!(
        plan_str.contains("MemTableDedupScanExec"),
        "Active memtable should use the fused dedup scan"
    );
    assert!(
        !plan_str.contains("ScalarMemIndexExec"),
        "the active memtable's filtered read reads every row unless its filter indexes are turned on"
    );

    // 3. Verify filter pushdown to flushed and base datasets
    assert!(
        plan_str.contains("gen_2") && plan_str.contains("full_filter="),
        "gen_2 should have filter pushed down"
    );
    assert!(
        plan_str.contains("gen_1") && plan_str.contains("full_filter="),
        "gen_1 should have filter pushed down"
    );
    assert!(
        plan_str.contains("base/data") && plan_str.contains("full_filter="),
        "base table should have filter pushed down"
    );

    // Execute and verify result - should return only id=5 (from active, as it's newest)
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Collect results
    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // Should only have id=5 with the active version (newest wins dedup)
    assert_eq!(results.len(), 1, "Filter should return only matching rows");
    assert_eq!(
        results.get(&5),
        Some(&"active_5".to_string()),
        "Should get newest version (active) for id=5"
    );

    // Equality shape `id = 5` routes to the fast point-lookup node and must
    // return the identical newest (active) row across the LSM levels.
    let mut routed = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .filter("id = 5")
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        routed = routed.with_in_memory_memtables(shard_id, memtable);
    }
    let routed_plan = routed.create_plan().await.unwrap();
    assert!(
        format!("{}", displayable(routed_plan.as_ref()).indent(true)).contains("OneShotStream"),
        "id = 5 must route to the fast point-lookup node"
    );
    let routed_batches: Vec<RecordBatch> = routed
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut routed_results: HashMap<i32, String> = HashMap::new();
    for batch in routed_batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            routed_results.insert(ids.value(i), names.value(i).to_string());
        }
    }
    assert_eq!(routed_results.len(), 1);
    assert_eq!(
        routed_results.get(&5),
        Some(&"active_5".to_string()),
        "routed point lookup must also return newest (active) id=5"
    );
}

#[tokio::test]
async fn test_lsm_scan_with_filter_no_index() {
    // Test that filter still works correctly even without BTree index
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Create scanner with SQL filter
    // This tests that type coercion works correctly (Int64 literal -> Int32 column)
    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .filter("id = 3")
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // Execute and verify result
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // id=3 should return gen1 version (base had 3, gen1 updated it)
    assert_eq!(results.len(), 1);
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
}

/// End-to-end regression for the active within-generation phantom: a PK
/// inserted then updated in one memtable so its newest version fails the
/// predicate must NOT leak the older version that still passes.
#[tokio::test]
async fn test_lsm_scan_active_within_gen_phantom_suppressed() {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_path = temp_dir.path().to_str().unwrap();

    // Base has an unrelated matching row, to prove real matches survive.
    let base_uri = format!("{}/base", base_path);
    let base_dataset =
        Arc::new(create_dataset(&base_uri, vec![create_test_batch(&schema, &[1], "base")]).await);

    let shard_id = Uuid::new_v4();
    let shard_snapshot = ShardSnapshot::new(shard_id).with_current_generation(1);

    // Active memtable: id=10 inserted ("keep") then updated to NULL within
    // the same generation; id=20 ("active_20") is a control that matches.
    let active_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 10])),
            Arc::new(StringArray::from(vec![
                Some("keep"),
                Some("active_20"),
                None,
            ])),
        ],
    )
    .unwrap();
    let (batch_store, index_store) = pk_indexed(&[active_batch]);

    let in_memory = InMemoryMemTables {
        active: InMemoryMemTableRef {
            batch_store,
            index_store,
            schema: schema.clone(),
            generation: 1,
        },
        frozen: vec![],
    };

    let scanner = LsmScanner::new(base_dataset, vec![shard_snapshot], vec!["id".to_string()])
        .filter("name IS NOT NULL")
        .unwrap()
        .with_in_memory_memtables(shard_id, in_memory);

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut results: HashMap<i32, Option<String>> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let name = (!names.is_null(i)).then(|| names.value(i).to_string());
            results.insert(ids.value(i), name);
        }
    }

    // id=10's newest version is NULL, so it must be absent. Pre-fix the
    // predicate dropped the NULL before dedup and the stale "keep" leaked.
    assert!(
        !results.contains_key(&10),
        "id=10 newest is NULL; stale 'keep' must not leak under name IS NOT NULL, got {:?}",
        results
    );
    assert_eq!(results.get(&1), Some(&Some("base_1".to_string())));
    assert_eq!(results.get(&20), Some(&Some("active_20".to_string())));
    assert_eq!(results.len(), 2);
}

#[tokio::test]
async fn test_lsm_scan_without_base_table() {
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    // Use the same base URI the SSTables were created under, so
    // relative `gen_N` folders resolve to real datasets on disk.
    let base_uri = base_dataset.uri().to_string();
    let arrow_schema: arrow_schema::Schema = base_dataset.schema().into();
    let schema = Arc::new(arrow_schema);

    let mut scanner = LsmScanner::without_base_table(schema, base_uri, shard_snapshots, pk_columns);
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    // Verify the plan does not include a LanceRead for the base table.
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!(
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    assert!(
        !plan_str.contains("base/data"),
        "Plan must not include base table scan, got: {}",
        plan_str
    );
    assert!(
        plan_str.contains("gen_1") && plan_str.contains("gen_2"),
        "Plan must scan SSTables, got: {}",
        plan_str
    );
    assert!(
        plan_str.contains("MemTableDedupScanExec"),
        "Plan must scan the active memtable, got: {}",
        plan_str
    );

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // Without the base table, ids that only exist in base (1, 2) are gone.
    // The fresh tier (gen1, gen2, active) supplies the rest with newest-wins.
    assert_eq!(results.len(), 5, "Fresh tier should yield 5 unique rows");
    assert_eq!(results.get(&1), None);
    assert_eq!(results.get(&2), None);
    assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    assert_eq!(results.get(&5), Some(&"active_5".to_string()));
    assert_eq!(results.get(&6), Some(&"active_6".to_string()));
    assert_eq!(results.get(&7), Some(&"active_7".to_string()));
}

#[tokio::test]
async fn test_lsm_scan_without_base_table_with_filter() {
    // Exercises filter() on a scanner built via without_base_table(): the
    // filter must parse against the supplied schema (no base dataset to
    // borrow one from) and push down to the fresh-tier sources.
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let base_uri = base_dataset.uri().to_string();
    let arrow_schema: arrow_schema::Schema = base_dataset.schema().into();
    let schema = Arc::new(arrow_schema);

    let mut scanner = LsmScanner::without_base_table(schema, base_uri, shard_snapshots, pk_columns)
        .filter("id > 3")
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut results: HashMap<i32, String> = HashMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..batch.num_rows() {
            results.insert(ids.value(i), names.value(i).to_string());
        }
    }

    // id<=3 excluded by filter; id=1,2 also absent because base is excluded.
    // Fresh tier with newest-wins: gen2_4, active_5, active_6, active_7.
    assert_eq!(results.len(), 4);
    assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
    assert_eq!(results.get(&5), Some(&"active_5".to_string()));
    assert_eq!(results.get(&6), Some(&"active_6".to_string()));
    assert_eq!(results.get(&7), Some(&"active_7".to_string()));
}

#[tokio::test]
async fn test_lsm_scan_without_base_table_no_sstable_no_active() {
    // No base, no SSTable, no active → empty result, valid plan.
    let schema = create_pk_schema();
    let scanner = LsmScanner::without_base_table(
        schema,
        "memory:///fresh-tier-empty",
        vec![],
        vec!["id".to_string()],
    );

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total, 0);
}

#[tokio::test]
async fn test_lsm_scan_projection_with_system_columns() {
    // Regression: system columns in projection used to either error in
    // the active-arm MemTableScanner or get silently dropped. Verify
    // they're now surfaced at the requested position.
    use lance_core::is_system_column;

    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .project(&["id", "_rowoffset", "name", "_rowaddr", "_rowid"])
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .expect("plan must execute when system columns are in projection")
        .try_collect()
        .await
        .expect("collecting batches must not fail");

    assert!(!batches.is_empty(), "expected at least one batch");
    let out_schema = batches[0].schema();
    let names: Vec<&str> = out_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(
        names,
        vec!["id", "_rowoffset", "name", "_rowaddr", "_rowid"],
        "system columns must appear at the user's requested position"
    );
    for sys in ["_rowoffset", "_rowaddr", "_rowid"] {
        assert!(is_system_column(sys));
    }

    // setup_multi_level_lsm: base=[1,2,3,4,5], gen1=[3,4], gen2=[4,5,6],
    // active=[5,6,7]. Dedup picks the newest generation per pk:
    //   id=1,2 → base (2 rows, real `_rowaddr`)
    //   id=3   → gen1   (1 row,  NULL  `_rowaddr`)
    //   id=4   → gen2   (1 row,  NULL  `_rowaddr`)
    //   id=5,6 → active (2 rows, NULL  `_rowaddr`)
    //   id=7   → active (1 row,  NULL  `_rowaddr`)
    // Total 7 rows, 2 real / 5 NULL `_rowaddr`. `_rowid` and
    // `_rowoffset` are NULL everywhere (no opt-in / no scanner support).
    let mut rowaddr_real = 0usize;
    let mut rowaddr_null = 0usize;
    let mut rowid_null = 0usize;
    let mut rowoffset_null = 0usize;
    let mut total = 0usize;
    for batch in &batches {
        let rowaddr = batch.column_by_name("_rowaddr").unwrap();
        let rowid = batch.column_by_name("_rowid").unwrap();
        let rowoffset = batch.column_by_name("_rowoffset").unwrap();
        for i in 0..batch.num_rows() {
            total += 1;
            if rowaddr.is_null(i) {
                rowaddr_null += 1;
            } else {
                rowaddr_real += 1;
            }
            if rowid.is_null(i) {
                rowid_null += 1;
            }
            if rowoffset.is_null(i) {
                rowoffset_null += 1;
            }
        }
    }
    assert_eq!(total, 7, "expected 7 unique pks after dedup");
    assert_eq!(
        rowaddr_real, 2,
        "expected 2 rows (id=1,2) with real `_rowaddr` from base"
    );
    assert_eq!(
        rowaddr_null, 5,
        "expected 5 rows (id=3-7) with NULL `_rowaddr` from non-base sources"
    );
    assert_eq!(rowid_null, total, "_rowid must be NULL for every row");
    assert_eq!(
        rowoffset_null, total,
        "_rowoffset must be NULL for every row"
    );
}

#[tokio::test]
async fn test_lsm_scan_projection_with_rowid_only_no_rowaddr() {
    // Test 4: when only `_rowid` (not `_rowaddr`) is requested, the
    // canonical-projection wrap activates (system column triggers it),
    // but the per-arm `null_columns(_rowaddr)` wrap stays off
    // (`keep_row_address` remains false). `_rowid` ends up NULL for
    // every row because no arm opts into `with_row_id()` in this
    // planner (a base-only opt-in would mismatch the union schema).
    let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
        setup_multi_level_lsm().await;

    let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
        .project(&["id", "_rowid", "name"])
        .unwrap();
    if let Some((shard_id, memtable)) = active_memtable {
        scanner = scanner.with_in_memory_memtables(shard_id, memtable);
    }

    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!(
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    // Canonical wrap activates for the user-requested `_rowid`.
    assert!(
        plan_str.contains("ProjectionExec"),
        "expected canonical projection wrap, got:\n{plan_str}",
    );
    // The per-arm `null_columns(_rowaddr)` wrap is gated on
    // `keep_row_address`, which stays false here. So no
    // `NULL as _rowaddr` projection should appear.
    assert!(
        !plan_str.contains("NULL as _rowaddr"),
        "no per-arm `_rowaddr` NULL'ing expected when caller didn't ask for `_rowaddr`, got:\n{plan_str}",
    );

    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut total = 0usize;
    let mut rowid_null = 0usize;
    for batch in &batches {
        let rowid = batch.column_by_name("_rowid").unwrap();
        for i in 0..batch.num_rows() {
            total += 1;
            if rowid.is_null(i) {
                rowid_null += 1;
            }
        }
    }
    assert_eq!(total, 7, "expected 7 unique pks after dedup");
    assert_eq!(
        rowid_null, total,
        "_rowid must be NULL for every row (no opt-in)"
    );
}

#[tokio::test]
async fn test_lsm_scan_empty_plan_with_system_columns() {
    // Test 5 (planner.rs slice): with no sources, the empty plan must
    // still expose user-requested system columns at the requested
    // position in the canonical schema.
    let temp_dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
    let schema: arrow_schema::SchemaRef = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
    ]));

    let scanner = LsmScanner::without_base_table(schema, base_uri, vec![], vec!["id".to_string()])
        .project(&["id", "_rowaddr", "name", "_rowid"])
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();

    let names: Vec<String> = plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(
        names,
        vec![
            "id".to_string(),
            "_rowaddr".to_string(),
            "name".to_string(),
            "_rowid".to_string(),
        ],
        "empty plan must honor user column order including system columns"
    );
}

#[tokio::test]
async fn test_lsm_scan_filter_referencing_rowaddr_is_rejected() {
    // Test 6 (planner.rs slice): documents that `LsmScanner::filter()`
    // rejects system-column references at parse time. The active-arm
    // `MemTableScanner` couldn't handle `_rowaddr` in a filter anyway,
    // and the higher-level builder validates the filter against the
    // user schema before any per-arm planning happens. Pin this
    // behavior so it doesn't silently regress to a panic deeper in the
    // pipeline.
    let (base_dataset, shard_snapshots, pk_columns, _temp_path) = {
        let (b, s, _a, p, t) = setup_multi_level_lsm().await;
        (b, s, p, t)
    };

    let result = LsmScanner::new(base_dataset, shard_snapshots, pk_columns).filter("_rowaddr > 0");
    let err = result.expect_err("filter referencing `_rowaddr` must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("_rowaddr"),
        "rejection message should mention the offending column, got: {msg}",
    );
}

// ----- tombstone (delete) filtered-read tests -----

/// Memtable / generation schema: base (`id`, `name`) + `_tombstone`.
fn ts_pk_schema() -> Arc<ArrowSchema> {
    let mut id_metadata = HashMap::new();
    id_metadata.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let id = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);
    Arc::new(ArrowSchema::new(vec![
        id,
        Field::new("name", DataType::Utf8, true),
        Field::new(lance::dataset::mem_wal::TOMBSTONE, DataType::Boolean, false),
    ]))
}

/// Build a `_tombstone`-bearing batch from `(id, name, tombstone)` rows.
fn ts_batch(schema: &Arc<ArrowSchema>, rows: &[(i32, Option<&str>, bool)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(i, _, _)| *i).collect();
    let names: Vec<Option<String>> = rows
        .iter()
        .map(|(_, n, _)| n.map(|s| s.to_string()))
        .collect();
    let ts: Vec<bool> = rows.iter().map(|(_, _, t)| *t).collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(names)),
            Arc::new(arrow_array::BooleanArray::from(ts)),
        ],
    )
    .unwrap()
}

fn collect_sorted_ids(batches: &[RecordBatch]) -> Vec<i32> {
    let mut ids: Vec<i32> = Vec::new();
    for b in batches {
        let arr = b
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        ids.extend((0..arr.len()).map(|i| arr.value(i)));
    }
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn test_lsm_scan_active_tombstone_masks_base() {
    // Active gen tombstones id=2 (present in base) and adds real id=4. The
    // result drops id=2 (block-list masks the base row; the active arm's
    // folded `NOT _tombstone` drops the tombstone itself) and never
    // surfaces the tombstone row.
    let base_schema = create_pk_schema();
    let mem_schema = ts_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
        )
        .await,
    );

    let active_batch = ts_batch(
        &mem_schema,
        &[(4, Some("active_4"), false), (2, None, true)],
    );
    let (bs, ix) = pk_indexed(&[active_batch]);
    let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()]).with_in_memory_memtables(
        Uuid::new_v4(),
        InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: bs,
                index_store: ix,
                schema: mem_schema,
                generation: 2,
            },
            frozen: vec![],
        },
    );
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        collect_sorted_ids(&batches),
        vec![1, 3, 4],
        "id=2 deleted; tombstone row not surfaced"
    );
}

/// Across a base table, a flushed generation, and frozen and active
/// memtables, a scan from the memtables' filter indexes returns what
/// reading every row returns, with and without a projection, limit and
/// offset. That the indexes answer like reading every row is checked over
/// many rounds at the memtable seam, in
/// `memtable_filter_indexes_answer_like_reading_every_row`.
#[tokio::test]
async fn test_lsm_scan_from_memtable_filter_indexes_answers_like_a_full_read() {
    use arrow_array::BooleanArray;
    use lance::dataset::mem_wal::TOMBSTONE;
    use lance::dataset::mem_wal::index::MemIndexSpec;
    use lance::utils::test::internals::mem_wal::WriterCursors;
    use lance::utils::test::internals::mem_wal::newest_checks;
    use lance::utils::test::internals::mem_wal::{IndexStoreInternals, WriterCursorsInternals};
    use lance_core::datatypes::Schema as LanceSchema;

    const FILTERS: [&str; 11] = [
        "cat BETWEEN 30 AND 10",
        "cat > 20 AND cat <= 20",
        "cat = 3",
        "cat IN (1, 2)",
        "name = 'n2'",
        "cat > 30 AND name = 'n1'",
        "cat = 3 OR name = 'n4'",
        "name IS NULL",
        "cat < 3",
        "cat = 3 AND id > 100",
        "cat = 3 AND name LIKE 'n%'",
    ];
    let pk_field = || {
        Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]))
    };
    let disk_schema = Arc::new(ArrowSchema::new(vec![
        pk_field(),
        Field::new("name", DataType::Utf8, true),
        Field::new("cat", DataType::Int32, true),
    ]));
    let mem_schema = Arc::new(ArrowSchema::new(vec![
        pk_field(),
        Field::new("name", DataType::Utf8, true),
        Field::new("cat", DataType::Int32, true),
        Field::new(TOMBSTONE, DataType::Boolean, false),
    ]));
    let lance_schema = LanceSchema::try_from(mem_schema.as_ref()).unwrap();

    let mut seed: u64 = 0x15a;
    let mut next = |bound: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % bound
    };
    // (id, name, cat, deleted) rows.
    type Row = (i32, Option<String>, Option<i32>, bool);
    let rows = |next: &mut dyn FnMut(u64) -> u64, count: usize, deletes: bool| -> Vec<Row> {
        (0..count)
            .map(|_| {
                let deleted = deletes && next(6) == 0;
                let name = (!deleted && next(12) != 0).then(|| format!("n{}", next(30)));
                let cat = (!deleted && next(12) != 0).then(|| next(40) as i32);
                (next(400) as i32, name, cat, deleted)
            })
            .collect()
    };
    let disk_batch = |rows: &[Row]| {
        RecordBatch::try_new(
            disk_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1.clone()))),
                Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.2))),
            ],
        )
        .unwrap()
    };
    let mem_batch = |rows: &[Row]| {
        RecordBatch::try_new(
            mem_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1.clone()))),
                Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.2))),
                Arc::new(BooleanArray::from_iter(rows.iter().map(|r| Some(r.3)))),
            ],
        )
        .unwrap()
    };
    let memtable = |batches: &[RecordBatch], durable: Option<usize>| {
        let mut indexes = IndexStore::from_specs(
            &[
                MemIndexSpec::btree("name_idx", 1, "name"),
                MemIndexSpec::btree("cat_idx", 2, "cat"),
            ],
            &lance_schema,
            1024,
            64,
        )
        .unwrap();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let cursors = Arc::new(WriterCursors::new(true));
        indexes.set_durability(cursors.clone(), 0);
        let store = Arc::new(BatchStore::with_capacity(64));
        for (position, batch) in batches.iter().enumerate() {
            let (_, offset, _) = store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(batch, offset, Some(position))
                .unwrap();
        }
        cursors.advance_durable(durable.unwrap_or(batches.len()));
        (store, Arc::new(indexes))
    };

    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base_rows = rows(&mut next, 300, false);
    let base = Arc::new(create_dataset(&base_uri, vec![disk_batch(&base_rows)]).await);
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(&gen1_uri, vec![disk_batch(&rows(&mut next, 100, false))]).await;
    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(3)
        .with_sstable(1, "gen_1".to_string());

    const ROUNDS: usize = 2;
    let (mut checked, mut index_reads) = (0, 0);
    for round in 0..ROUNDS {
        let frozen_batches: Vec<RecordBatch> = (0..4)
            .map(|_| mem_batch(&rows(&mut next, 60, true)))
            .collect();
        let active_count = 1 + next(4) as usize;
        let active_batches: Vec<RecordBatch> = (0..active_count)
            .map(|_| mem_batch(&rows(&mut next, 60, true)))
            .collect();
        let durable = next(active_count as u64 + 1) as usize;
        let (frozen_store, frozen_index) = memtable(&frozen_batches, None);
        let (active_store, active_index) = memtable(&active_batches, Some(durable));
        let in_memory = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: active_store,
                index_store: active_index,
                schema: mem_schema.clone(),
                generation: 3,
            },
            frozen: vec![InMemoryMemTableRef {
                batch_store: frozen_store,
                index_store: frozen_index,
                schema: mem_schema.clone(),
                generation: 2,
            }],
        };

        let projected_limit = [(Some(3), None), (Some(4), Some(2))][round];
        for filter in FILTERS {
            for (projection, (limit, offset)) in [
                (None, (None, None)),
                (Some(vec!["id", "cat"]), projected_limit),
            ] {
                let read = |enabled: bool| {
                    let mut scanner = LsmScanner::new(
                        base.clone(),
                        vec![snapshot.clone()],
                        vec!["id".to_string()],
                    )
                    .with_in_memory_memtables(shard_id, in_memory.clone())
                    .with_memtable_filter_indexes(enabled)
                    .filter(filter)
                    .unwrap();
                    if let Some(columns) = &projection {
                        scanner = scanner.project(columns).unwrap();
                    }
                    let scanner = scanner.limit(limit, offset).unwrap();
                    async move {
                        let plan = scanner.create_plan().await.unwrap();
                        let shown = datafusion::physical_plan::displayable(plan.as_ref())
                            .indent(true)
                            .to_string();
                        assert_eq!(shown.contains("newest_only=true"), enabled, "{shown}");
                        let ctx = datafusion::prelude::SessionContext::new();
                        let batches =
                            datafusion::physical_plan::collect(plan.clone(), ctx.task_ctx())
                                .await
                                .unwrap();
                        let mut out: Vec<(i32, Option<i32>)> = Vec::new();
                        for batch in &batches {
                            let id = batch.column_by_name("id").unwrap();
                            let id = id.as_any().downcast_ref::<Int32Array>().unwrap();
                            let cat = batch.column_by_name("cat").unwrap();
                            let cat = cat.as_any().downcast_ref::<Int32Array>().unwrap();
                            for row in 0..batch.num_rows() {
                                out.push((
                                    id.value(row),
                                    cat.is_valid(row).then(|| cat.value(row)),
                                ));
                            }
                        }
                        out.sort_unstable();
                        (out, newest_checks(&plan))
                    }
                };
                let context = format!(
                    "round {round}, filter {filter}, projection {projection:?}, limit {limit:?}, offset {offset:?}"
                );
                let (full, checks) = read(false).await;
                assert_eq!(checks, 0, "{context}: the setting is off");
                let (from_indexes, checks) = read(true).await;
                if checks > 0 {
                    index_reads += 1;
                }
                if limit.is_none() {
                    assert_eq!(from_indexes, full, "{context}");
                } else {
                    // An unordered limit may return any rows that match,
                    // each key once.
                    assert_eq!(from_indexes.len(), full.len(), "{context}");
                    let mut ids: Vec<i32> = from_indexes.iter().map(|row| row.0).collect();
                    ids.dedup();
                    assert_eq!(ids.len(), from_indexes.len(), "{context}: a key twice");
                    let mut all = read_all(&base, &snapshot, shard_id, &in_memory, filter).await;
                    all.sort_unstable();
                    for row in &from_indexes {
                        assert!(all.contains(row), "{context}: {row:?} does not match");
                    }
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, ROUNDS * FILTERS.len() * 2);
    assert!(
        index_reads * 2 > checked,
        "most reads must take the index route: {index_reads} of {checked}"
    );

    async fn read_all(
        base: &Arc<Dataset>,
        snapshot: &ShardSnapshot,
        shard_id: Uuid,
        in_memory: &InMemoryMemTables,
        filter: &str,
    ) -> Vec<(i32, Option<i32>)> {
        let batches: Vec<RecordBatch> =
            LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".to_string()])
                .with_in_memory_memtables(shard_id, in_memory.clone())
                .filter(filter)
                .unwrap()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
        let mut out = Vec::new();
        for batch in &batches {
            let id = batch.column_by_name("id").unwrap();
            let id = id.as_any().downcast_ref::<Int32Array>().unwrap();
            let cat = batch.column_by_name("cat").unwrap();
            let cat = cat.as_any().downcast_ref::<Int32Array>().unwrap();
            for row in 0..batch.num_rows() {
                out.push((id.value(row), cat.is_valid(row).then(|| cat.value(row))));
            }
        }
        out
    }
}

#[tokio::test]
async fn test_lsm_scan_limit_refills_after_active_tombstone_shadows_base() {
    let base_schema = create_pk_schema();
    let mem_schema = ts_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
        )
        .await,
    );

    let active_batch = ts_batch(&mem_schema, &[(1, None, true)]);
    let (batch_store, index_store) = pk_indexed(&[active_batch]);
    let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
        .with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store,
                    schema: mem_schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .limit(Some(2), None)
        .unwrap();

    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        collect_sorted_ids(&[batch]),
        vec![2, 3],
        "the base scan must continue past the shadowed row to fill the limit"
    );
}

#[tokio::test]
async fn test_lsm_scan_sstable_tombstone_masks_base() {
    // A tombstone living in an SSTable masks the older base row by
    // PK presence (block-list) and is itself dropped by the folded predicate.
    let base_schema = create_pk_schema();
    let mem_schema = ts_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_path = temp.path().to_str().unwrap();
    let base_uri = format!("{}/base", base_path);
    let base = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
        )
        .await,
    );

    // SSTable gen 1 holds only a tombstone for id=2 (written with the
    // `_tombstone` schema, so the SSTable arm folds `NOT _tombstone`).
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(&gen1_uri, vec![ts_batch(&mem_schema, &[(2, None, true)])]).await;
    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, "gen_1".to_string());

    let scanner = LsmScanner::new(base, vec![shard_snapshot], vec!["id".to_string()]);
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        collect_sorted_ids(&batches),
        vec![1, 3],
        "id=2 deleted via an SSTable tombstone"
    );
}

/// `count_rows` plans its own scan, without the caller's projection; it
/// must count what the scan returns across base, an SSTable and the
/// active memtable: an overwritten key once, a deleted key not at all,
/// and a filter on a column the projection leaves out.
#[tokio::test]
async fn test_lsm_count_rows_matches_scan_across_sources() {
    let base_schema = create_pk_schema();
    let mem_schema = ts_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());
    let base = Arc::new(
        create_dataset(
            &base_uri,
            vec![create_test_batch(&base_schema, &[1, 2, 3, 4, 5], "base")],
        )
        .await,
    );
    // SSTable gen 1 overwrites id=3 and deletes id=4.
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(
        &gen1_uri,
        vec![ts_batch(
            &mem_schema,
            &[(3, Some("gen1_3"), false), (4, None, true)],
        )],
    )
    .await;
    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, "gen_1".to_string());
    // The active memtable overwrites id=1, deletes id=5 and adds id=6.
    let active_batch = ts_batch(
        &mem_schema,
        &[
            (1, Some("active_1"), false),
            (5, None, true),
            (6, Some("active_6"), false),
        ],
    );
    let (bs, ix) = pk_indexed(&[active_batch]);
    let scanner = |filter: &str, offset: Option<i64>| {
        LsmScanner::new(
            base.clone(),
            vec![shard_snapshot.clone()],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: bs.clone(),
                    index_store: ix.clone(),
                    schema: mem_schema.clone(),
                    generation: 2,
                },
                frozen: vec![],
            },
        )
        .project(&["name"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .limit(None, offset)
        .unwrap()
    };

    // Live keys: 1 (active), 2 (base), 3 (gen 1), 6 (active). The
    // projection leaves out the key.
    for (filter, offset, expected) in [
        ("id > 0", None, 4),
        ("name != 'base_2'", None, 3),
        ("name LIKE 'base%'", None, 1),
        ("id = 3", None, 1),
        ("id IN (1, 4, 5, 6)", None, 2),
        ("id > 0", Some(1), 3),
    ] {
        if filter.starts_with("id =") || filter.starts_with("id IN") {
            let plan = scanner(filter, offset).create_plan().await.unwrap();
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(
                plan.contains("OneShotStream"),
                "{filter} must take the point-lookup route:\n{plan}"
            );
        }
        let batches: Vec<RecordBatch> = scanner(filter, offset)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, expected, "scan, {filter}, offset {offset:?}");
        assert_eq!(
            scanner(filter, offset).count_rows().await.unwrap(),
            expected as u64,
            "count_rows, {filter}, offset {offset:?}"
        );
    }
}

#[tokio::test]
async fn test_lsm_scan_tombstone_does_not_consume_limit() {
    // A single (newest) SSTable holds both tombstones and live
    // rows. With LIMIT 2 the folded `NOT _tombstone` runs *before* the
    // per-source pushdown limit, so the limit counts only live rows — we get
    // 2 live rows, not 0 (which is what a post-limit tombstone filter, or a
    // limit that counted the tombstones, would yield).
    let base_schema = create_pk_schema();
    let mem_schema = ts_pk_schema();
    let temp = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp.path().to_str().unwrap());

    // gen_1 file order: two tombstones first, then two live rows.
    let shard_id = Uuid::new_v4();
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(
        &gen1_uri,
        vec![ts_batch(
            &mem_schema,
            &[
                (1, None, true),
                (2, None, true),
                (3, Some("live_3"), false),
                (4, Some("live_4"), false),
            ],
        )],
    )
    .await;
    let shard_snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, "gen_1".to_string());

    let scanner = LsmScanner::without_base_table(
        base_schema,
        base_uri,
        vec![shard_snapshot],
        vec!["id".to_string()],
    )
    .limit(Some(2), None)
    .unwrap();
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let ids = collect_sorted_ids(&batches);
    assert_eq!(
        ids.len(),
        2,
        "limit honored with live rows only, got {:?}",
        ids
    );
    assert!(
        !ids.contains(&1) && !ids.contains(&2),
        "deleted ids must not appear, got {:?}",
        ids
    );
}

/// A row that becomes visible in the active memtable while a scan is being
/// planned must not be returned alongside the older copy it replaces: the
/// block lists and the memtable arm read the memtable at one count.
#[tokio::test]
async fn test_lsm_scan_write_during_planning_returns_key_once() {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
    let shard_id = Uuid::new_v4();

    // Gen 1 (SSTable) holds id=1; the active gen 2 holds only id=2.
    let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
    create_dataset(&gen1_uri, vec![create_test_batch(&schema, &[1], "gen1")]).await;
    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, "gen_1".to_string());
    let (batch_store, index_store) = pk_indexed(&[create_test_batch(&schema, &[2], "active")]);
    let memtables = InMemoryMemTables {
        active: InMemoryMemTableRef {
            batch_store: batch_store.clone(),
            index_store: index_store.clone(),
            schema: schema.clone(),
            generation: 2,
        },
        frozen: vec![],
    };

    // The concurrent write: a new version of id=1, appended and indexed so
    // the active memtable's visible count grows mid-plan.
    let update = create_test_batch(&schema, &[1], "update");
    let write = {
        let batch_store = batch_store.clone();
        let index_store = index_store.clone();
        move || {
            let (position, offset, _) = batch_store.append(update.clone()).unwrap();
            index_store
                .insert_with_batch_position(&update, offset, Some(position))
                .unwrap();
        }
    };
    let cache = Arc::new(RunOnOpen::new(1, write));

    let batches: Vec<RecordBatch> = LsmScanner::without_base_table(
        schema.clone(),
        base_uri,
        vec![snapshot],
        vec!["id".to_string()],
    )
    .with_in_memory_memtables(shard_id, memtables)
    .with_sstable_cache(cache.clone())
    .try_into_stream()
    .await
    .unwrap()
    .try_collect()
    .await
    .unwrap();
    assert!(cache.has_run(), "the write must land during planning");
    assert_eq!(
        collect_sorted_ids(&batches),
        vec![1, 2],
        "each key must be returned once"
    );
}

/// What a scan, a count, a fresh-tier membership check and a point lookup
/// over `base` and `snapshot` return for keys 1, 2 and 3.
async fn read_lsm(
    base: Arc<Dataset>,
    snapshot: &ShardSnapshot,
    dir_id: &str,
) -> (Vec<(i32, String)>, u64, Vec<bool>, Option<String>) {
    let pk_columns = vec!["id".to_string()];
    let scanner = LsmScanner::new(base.clone(), vec![snapshot.clone()], pk_columns.clone())
        .with_mem_wal_dir_id(dir_id);
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let names = batch["name"].as_string::<i32>();
    let mut rows: Vec<_> = (0..batch.num_rows())
        .map(|i| (ids.value(i), names.value(i).to_string()))
        .collect();
    rows.sort();
    let count = scanner.count_rows().await.unwrap();
    let shadowed = scanner
        .contains_pks(&record_batch!(("id", Int32, [1, 2, 3])).unwrap())
        .await
        .unwrap();

    let collector = LsmDataSourceCollector::new(base.clone(), vec![snapshot.clone()])
        .with_mem_wal_dir_id(dir_id);
    let planner = LsmPointLookupPlanner::new(collector, pk_columns, create_pk_schema()).unwrap();
    let looked_up = planner
        .lookup(&[ScalarValue::Int32(Some(1))], None)
        .await
        .unwrap()
        .map(|batch| batch["name"].as_string::<i32>().value(0).to_string());
    (rows, count, shadowed, looked_up)
}

/// A compactor records in the base table's MemWAL index the newest
/// generation it merged from each shard. The shard manifest keeps listing
/// that SSTable until it is garbage collected, but reads must skip it: its
/// rows are in the base table, and its positive generation would let them
/// outrank later base-table changes to the same keys.
#[tokio::test]
async fn test_lsm_reads_skip_compacted_sstables() {
    let schema = create_pk_schema();
    let temp_dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
    let mut base = create_dataset(
        &base_uri,
        vec![create_test_batch(&schema, &[1, 2, 3], "base")],
    )
    .await;
    base.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let before_compaction = Arc::new(base);

    let shard_id = Uuid::new_v4();
    let gen1 = create_test_batch(&schema, &[1, 2], "gen1");
    let gen1_uri = sstable_uri(&base_uri, &dir_id, &shard_id, "gen_1");
    create_dataset(&gen1_uri, vec![gen1.clone()]).await;
    let gen2_uri = sstable_uri(&base_uri, &dir_id, &shard_id, "gen_2");
    create_dataset(&gen2_uri, vec![create_test_batch(&schema, &[2], "gen2")]).await;
    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(3)
        .with_sstable(1, "gen_1".to_string())
        .with_sstable(2, "gen_2".to_string());

    // Compact generation 1, then delete one of its keys in the base table.
    MergeInsertBuilder::try_new(before_compaction.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .mark_sstables_as_compacted(dir_id.clone(), vec![CompactedSsTable::new(shard_id, 1)])
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(gen1)],
            schema.clone(),
        )))
        .await
        .unwrap();
    let mut after_compaction = Dataset::open(&base_uri).await.unwrap();
    after_compaction.delete("id = 1").await.unwrap();

    // The base version read before compaction still needs generation 1.
    assert_eq!(
        Box::pin(read_lsm(before_compaction, &snapshot, &dir_id)).await,
        (
            vec![
                (1, "gen1_1".to_string()),
                (2, "gen2_2".to_string()),
                (3, "base_3".to_string()),
            ],
            3,
            vec![true, true, false],
            Some("gen1_1".to_string()),
        )
    );
    assert_eq!(
        Box::pin(read_lsm(Arc::new(after_compaction), &snapshot, &dir_id)).await,
        (
            vec![(2, "gen2_2".to_string()), (3, "base_3".to_string())],
            2,
            vec![false, true, false],
            None,
        )
    );
}

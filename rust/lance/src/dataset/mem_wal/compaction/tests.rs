// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use chrono::Utc;
use datafusion::common::ScalarValue;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use futures::TryStreamExt;
use lance_arrow::json::{JsonArray, json_field};
use lance_core::datatypes::BlobKind;
use lance_core::{Error, ROW_ID};
use lance_datafusion::utils::ROWS_SCANNED_METRIC;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::mem_wal::{CompactedSsTable, SsTable};
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};
use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams};
use lance_table::feature_flags::{FLAG_MEM_WAL_GENERATION_ROOT_BASES, MANAGED_BLOBS_META_KEY};
use serde_json::{Value, json};
use uuid::Uuid;

use super::*;
use crate::dataset::cleanup::{CleanupPolicyBuilder, RemovalStats, cleanup_old_versions};
use crate::dataset::mem_wal::scanner::{LsmDataSourceCollector, LsmPointLookupPlanner};
use crate::dataset::mem_wal::util::sstable_uri;
use crate::dataset::mem_wal::{
    DatasetMemWalExt, LsmScanner, ShardManifestStore, ShardWriterConfig, WalTailer,
};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::write::merge_insert::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
use crate::dataset::{NewColumnTransform, WriteDestination, WriteMode, WriteParams};
use crate::index::scalar::inverted::load_segment_params;
use crate::index::{CreateIndexBuilder, DatasetIndexExt};

fn base_schema() -> Arc<ArrowSchema> {
    let id = Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    )]));
    Arc::new(ArrowSchema::new(vec![
        id,
        Field::new("name", DataType::Utf8, true),
    ]))
}

fn base_batch(ids: &[i32], prefix: &str) -> RecordBatch {
    RecordBatch::try_new(
        base_schema(),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(StringArray::from(
                ids.iter()
                    .map(|id| format!("{prefix}_{id}"))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

/// A write applied through a [`ShardWriter`]: a put of rows or a delete of keys.
enum Op {
    Put(RecordBatch),
    Delete(RecordBatch),
}

/// `rows` in order, as puts of `(id, Some(name))` and deletes of `(id, None)`.
fn ops(rows: &[(i32, Option<&str>)]) -> Vec<Op> {
    rows.chunk_by(|a, b| a.1.is_some() == b.1.is_some())
        .map(|run| {
            let ids: ArrayRef = Arc::new(Int32Array::from(
                run.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            ));
            if run[0].1.is_some() {
                let names: ArrayRef = Arc::new(StringArray::from(
                    run.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
                ));
                Op::Put(RecordBatch::try_new(base_schema(), vec![ids, names]).unwrap())
            } else {
                let keys = Arc::new(ArrowSchema::new(vec![base_schema().field(0).clone()]));
                Op::Delete(RecordBatch::try_new(keys, vec![ids]).unwrap())
            }
        })
        .collect()
}

/// Apply `ops` to shard `shard_id` of `base` through a [`ShardWriter`] and
/// flush them as the shard's next generation, `generation`. Tests read the
/// SSTable the MemWAL itself writes, not one built to resemble it.
async fn flush(base: &Dataset, shard_id: Uuid, generation: u64, ops: Vec<Op>) -> SsTable {
    let recorded = flush_recorded(base, shard_id, generation, ops).await;
    // Unmeasured, so batching follows the key counts the tests state.
    SsTable::unmeasured(generation, recorded.path)
}

/// [`flush`], returning the SSTable as the MemWAL records it, with its sizes:
/// a pass whose SSTables record them can let the tasks resolve the batch.
async fn flush_recorded(base: &Dataset, shard_id: Uuid, generation: u64, ops: Vec<Op>) -> SsTable {
    let config =
        ShardWriterConfig::new(shard_id).with_max_wal_flush_interval(Duration::from_millis(5));
    let writer = base.mem_wal_writer(shard_id, config).await.unwrap();
    for op in ops {
        match op {
            Op::Put(batch) => writer.put(vec![batch]).await.unwrap(),
            Op::Delete(keys) => writer.delete(vec![keys]).await.unwrap(),
        };
    }
    let fence = writer.force_freeze_active().await.unwrap();
    assert_eq!(fence.frozen_generation(), Some(generation));
    fence.wait().await.unwrap();
    let manifest = writer.manifest().await.unwrap().unwrap();
    writer.close().await.unwrap();
    manifest
        .sstables
        .iter()
        .find(|sstable| sstable.generation == generation)
        .unwrap()
        .clone()
}

async fn write(uri: &str, batch: RecordBatch, params: Option<WriteParams>) -> Dataset {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, uri, params).await.unwrap()
}

struct Fixture {
    _dir: tempfile::TempDir,
    base_uri: String,
    dir_id: String,
    shard_id: Uuid,
}

impl Fixture {
    async fn new(base_ids: &[i32]) -> Self {
        Self::new_with(base_ids, None).await
    }

    async fn new_with(base_ids: &[i32], params: Option<WriteParams>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", dir.path().to_str().unwrap());
        let mut base = write(&base_uri, base_batch(base_ids, "base"), params).await;
        base.initialize_mem_wal().execute().await.unwrap();
        let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
        Self {
            _dir: dir,
            base_uri,
            dir_id,
            shard_id: Uuid::new_v4(),
        }
    }

    /// Flush `rows` as generation `generation` of the fixture's shard.
    async fn sstable(&self, generation: u64, rows: &[(i32, Option<&str>)]) -> SsTable {
        let base = self.base().await;
        flush(&base, self.shard_id, generation, ops(rows)).await
    }

    /// [`Self::sstable`], with the sizes the MemWAL records.
    async fn recorded_sstable(&self, generation: u64, rows: &[(i32, Option<&str>)]) -> SsTable {
        let base = self.base().await;
        flush_recorded(&base, self.shard_id, generation, ops(rows)).await
    }

    async fn base(&self) -> Arc<Dataset> {
        Arc::new(Dataset::open(&self.base_uri).await.unwrap())
    }

    async fn compact(&self, sstables: Vec<SsTable>) -> Result<CompactByReferenceOutcome> {
        CompactSsTablesByReference::new(self.base().await, &self.dir_id, self.shard_id, sstables)
            .execute()
            .await
    }

    async fn rows(&self) -> Vec<(i32, Option<String>)> {
        let batch = self.base().await.scan().try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let names = batch["name"].as_string::<i32>();
        let mut rows: Vec<_> = (0..batch.num_rows())
            .map(|i| {
                (
                    ids.value(i),
                    names.is_valid(i).then(|| names.value(i).to_string()),
                )
            })
            .collect();
        rows.sort();
        rows
    }

    async fn base_data_files(&self) -> usize {
        std::fs::read_dir(format!("{}/data", self.base_uri))
            .map(|entries| entries.count())
            .unwrap_or(0)
    }
}

fn named(rows: &[(i32, &str)]) -> Vec<(i32, Option<String>)> {
    rows.iter()
        .map(|(id, name)| (*id, Some(name.to_string())))
        .collect()
}

#[tokio::test]
async fn test_adopts_sstables_with_upserts_and_deletes() {
    let fixture = Fixture::new(&[1, 2, 3, 4, 5]).await;
    let gen1 = fixture
        .sstable(
            1,
            &[
                (1, Some("gen1_1")),
                (2, Some("gen1_2")),
                (3, None),
                (6, Some("gen1_6")),
            ],
        )
        .await;
    let gen2 = fixture
        .sstable(2, &[(2, Some("gen2_2")), (6, None), (7, Some("gen2_7"))])
        .await;
    let data_files_before = fixture.base_data_files().await;

    let outcome = fixture.compact(vec![gen2, gen1]).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.compacted_generation, 2);
    assert_eq!(stats.adopted_fragments, 2);
    // gen1 keeps 1; gen2 keeps 2 and 7. 2 and 6 of gen1 are superseded, and
    // both tombstones are hidden.
    assert_eq!(stats.adopted_rows, 3);
    assert_eq!(stats.deleted_sstable_rows, 4);
    // Base rows 1, 2, and 3 are replaced or deleted.
    assert_eq!(stats.deleted_base_rows, 3);

    assert_eq!(
        fixture.rows().await,
        named(&[
            (1, "gen1_1"),
            (2, "gen2_2"),
            (4, "base_4"),
            (5, "base_5"),
            (7, "gen2_7"),
        ])
    );
    // No row was rewritten into the base's own data directory.
    assert_eq!(fixture.base_data_files().await, data_files_before);

    let base = fixture.base().await;
    let adopted: Vec<_> = base
        .manifest()
        .fragments
        .iter()
        .filter(|fragment| fragment.files[0].base_id.is_some())
        .collect();
    assert_eq!(adopted.len(), 2);
    for fragment in adopted {
        let file = &fragment.files[0];
        let base_path = &base.manifest().base_paths[&file.base_id.unwrap()];
        assert!(is_mem_wal_base(base_path), "{base_path:?}");
        assert!(
            base_path.path.ends_with("/data")
                && base_path.path.contains(&fixture.shard_id.to_string()),
            "{base_path:?}"
        );
        assert!(!file.path.contains('/'), "{}", file.path);
        // `_tombstone` is hidden from the base.
        assert_eq!(file.fields.last(), Some(&TOMBSTONE_FIELD_ID));
    }
    let details = base.mem_wal_index_details().await.unwrap().unwrap();
    assert_eq!(
        details.compacted_sstables,
        vec![CompactedSsTable::new(fixture.shard_id, 2)]
    );
}

#[tokio::test]
async fn test_skips_generations_already_compacted() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(1, Some("gen1_1"))]).await;
    fixture.compact(vec![gen1.clone()]).await.unwrap();
    let rows = fixture.rows().await;

    let outcome = fixture.compact(vec![gen1]).await.unwrap();
    assert_eq!(
        outcome,
        CompactByReferenceOutcome::Skipped {
            compacted_generation: 1
        }
    );
    assert_eq!(fixture.rows().await, rows);
}

#[tokio::test]
async fn test_second_pass_replaces_adopted_rows() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    fixture.compact(vec![gen1]).await.unwrap();
    let gen2 = fixture.sstable(2, &[(2, Some("gen2_2")), (1, None)]).await;
    fixture.compact(vec![gen2]).await.unwrap();
    assert_eq!(fixture.rows().await, named(&[(2, "gen2_2")]));
}

#[tokio::test]
async fn test_rejects_generation_gap() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(1, Some("gen1_1"))]).await;
    fixture.sstable(2, &[(1, Some("gen2_1"))]).await;
    let gen3 = fixture.sstable(3, &[(1, Some("gen3_1"))]).await;
    let error = fixture.compact(vec![gen1, gen3]).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
}

#[tokio::test]
async fn test_rejects_stable_row_ids() {
    let dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", dir.path().to_str().unwrap());
    let params = WriteParams {
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut base = write(&base_uri, base_batch(&[1], "base"), Some(params)).await;
    base.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let error = CompactSsTablesByReference::new(
        Arc::new(base),
        dir_id,
        Uuid::new_v4(),
        vec![SsTable::unmeasured(1, "abcd0123_gen_1".to_string())],
    )
    .execute()
    .await
    .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
}

const PAYLOAD_BYTES: usize = 100 * 1024;

fn managed_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        base_schema().field(0).clone(),
        crate::blob_field("blob", true),
    ]))
}

/// Rows `(id, fill)`, each with a payload above the inline cutoff and below the
/// dedicated one, so a table write stores it as a Managed object under
/// `_blobs/` and a MemWAL flush packs it into a sidecar under `data/`.
fn managed_batch(rows: &[(i32, u8)]) -> RecordBatch {
    let mut blobs = crate::BlobArrayBuilder::new(rows.len());
    for (_, fill) in rows {
        blobs.push_bytes(vec![*fill; PAYLOAD_BYTES]).unwrap();
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(
            rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        )),
        blobs.finish().unwrap(),
    ];
    RecordBatch::try_new(managed_schema(), columns).unwrap()
}

fn v2_2() -> Option<WriteParams> {
    Some(WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    })
}

/// A base table holding `(1, 1)` and `(5, 5)` with `managed` blobs, and a
/// MemWAL on it.
async fn blob_fixture(managed: bool) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", dir.path().to_str().unwrap());
    let batch = managed_batch(&[(1, 1), (5, 5)]);
    let schema = Arc::new(
        managed_schema()
            .as_ref()
            .clone()
            .with_metadata(HashMap::from([(
                MANAGED_BLOBS_META_KEY.to_string(),
                managed.to_string(),
            )])),
    );
    let batch = RecordBatch::try_new(schema, batch.columns().to_vec()).unwrap();
    let mut base = write(&base_uri, batch, v2_2()).await;
    assert_eq!(base.manifest().has_managed_blobs(), managed);
    base.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    Fixture {
        _dir: dir,
        base_uri,
        dir_id,
        shard_id: Uuid::new_v4(),
    }
}

impl Fixture {
    /// Flush `rows` of `(id, fill)` as generation `generation`.
    async fn blob_sstable(&self, generation: u64, rows: &[(i32, u8)]) -> SsTable {
        let base = self.base().await;
        flush(
            &base,
            self.shard_id,
            generation,
            vec![Op::Put(managed_batch(rows))],
        )
        .await
    }
}

/// A Managed base table holding `(1, 1)` and `(5, 5)` and the generation 1
/// the MemWAL flushed for `(1, 3)` and `(2, 2)`.
async fn managed_fixture() -> (Fixture, SsTable) {
    let fixture = blob_fixture(true).await;
    let gen1 = fixture.blob_sstable(1, &[(1, 3), (2, 2)]).await;
    let sstable = Dataset::open(&fixture.sstable_uri(&gen1.path))
        .await
        .unwrap();
    assert!(sstable.manifest().has_managed_blobs());
    // The MemWAL packs payloads beside the data file, never under `_blobs/`.
    let payloads = fixture.payloads(&fixture.sstable_uri(&gen1.path));
    assert!(!payloads.is_empty());
    assert!(
        payloads.iter().all(|name| name.starts_with("data/")),
        "{payloads:?}"
    );
    (fixture, gen1)
}

impl Fixture {
    fn sstable_uri(&self, folder: &str) -> String {
        sstable_uri(&self.base_uri, &self.dir_id, &self.shard_id, folder)
    }

    /// Blob payload objects under `dir`, relative to it: everything under
    /// `_blobs/`, and the `.blob` sidecars under `data/`.
    fn payloads(&self, dir: &str) -> Vec<String> {
        let root = std::path::Path::new(dir);
        let mut names = Vec::new();
        let mut pending = vec![root.join("_blobs"), root.join("data")];
        while let Some(dir) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                    continue;
                }
                let name = path.strip_prefix(root).unwrap().display().to_string();
                if name.starts_with("_blobs/") || name.ends_with(".blob") {
                    names.push(name);
                }
            }
        }
        names.sort();
        names
    }

    /// `(id, descriptor kind, descriptor blob_id)` of every visible row.
    async fn descriptors(&self) -> Vec<(i32, u8, u32)> {
        let batch = self
            .base()
            .await
            .scan()
            .project(&["id", "blob"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let blob = batch["blob"].as_struct();
        let kinds = blob.column(0).as_primitive::<UInt8Type>();
        let blob_ids = blob.column(3).as_primitive::<UInt32Type>();
        let mut rows = (0..batch.num_rows())
            .map(|i| (ids.value(i), kinds.value(i), blob_ids.value(i)))
            .collect::<Vec<_>>();
        rows.sort();
        rows
    }

    /// `(id, first payload byte, payload length)` of every visible row.
    async fn blobs(&self) -> Vec<(i32, u8, usize)> {
        blobs_of(&self.base().await).await
    }

    async fn clean(&self) -> RemovalStats {
        let base = self.base().await;
        cleanup_old_versions(
            &base,
            CleanupPolicyBuilder::default()
                .before_timestamp(Utc::now())
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap()
    }
}

/// `(id, first payload byte, payload length)` of every visible row of `base`.
async fn blobs_of(base: &Arc<Dataset>) -> Vec<(i32, u8, usize)> {
    let mut scanner = base.scan();
    scanner.with_row_id().project(&["id"]).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
    let mut rows = Vec::new();
    for i in 0..batch.num_rows() {
        let blob = base.take_blobs(&[row_ids.value(i)], "blob").await.unwrap();
        let bytes = blob
            .into_iter()
            .next()
            .flatten()
            .unwrap()
            .read()
            .await
            .unwrap();
        rows.push((ids.value(i), bytes[0], bytes.len()));
    }
    rows.sort();
    rows
}

/// The MemWAL packs payloads into sidecars beside the data file, and a rewrite
/// turns their descriptors into Managed references to the same sidecars. The
/// sidecars must then outlive the adopted data file: cleanup after the rewrite
/// once deleted them with it.
#[tokio::test]
async fn test_rewrite_and_cleanup_keep_adopted_blob_sidecars() {
    let (fixture, gen1) = managed_fixture().await;
    let sstable_dir = fixture.sstable_uri(&gen1.path);
    let base_payloads = fixture.payloads(&fixture.base_uri);
    let sstable_payloads = fixture.payloads(&sstable_dir);
    assert!(!base_payloads.is_empty());
    assert!(!sstable_payloads.is_empty());

    fixture.compact(vec![gen1]).await.unwrap();
    let expected = vec![
        (1, 3, PAYLOAD_BYTES),
        (2, 2, PAYLOAD_BYTES),
        (5, 5, PAYLOAD_BYTES),
    ];
    assert_eq!(fixture.blobs().await, expected);
    // No payload was copied: descriptors resolve to the SSTable's sidecars.
    assert_eq!(fixture.payloads(&fixture.base_uri), base_payloads);
    let base = fixture.base().await;
    let generation_bases: Vec<_> = base
        .manifest()
        .base_paths
        .values()
        .filter(|base| is_mem_wal_base(base))
        .collect();
    let [generation] = generation_bases.as_slice() else {
        panic!("{generation_bases:?}");
    };
    assert!(generation.is_dataset_root, "{generation:?}");
    assert!(generation.remove_when_unreferenced, "{generation:?}");
    assert_ne!(
        base.manifest().writer_feature_flags & FLAG_MEM_WAL_GENERATION_ROOT_BASES,
        0
    );
    assert_eq!(
        base.manifest().reader_feature_flags & FLAG_MEM_WAL_GENERATION_ROOT_BASES,
        0
    );

    let generation_id = generation.id;
    let packed = BlobKind::Packed as u8;
    let managed = BlobKind::Managed as u8;
    let kinds = |descriptors: Vec<(i32, u8, u32)>| {
        descriptors
            .iter()
            .map(|(id, kind, _)| (*id, *kind))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        kinds(fixture.descriptors().await),
        vec![(1, packed), (2, packed), (5, managed)]
    );

    // A rewrite moves the rows into the base's own `data/`. Their descriptors
    // keep naming the generation base, which the rewritten file lists, so the
    // commit that drops the adopted data file keeps the base.
    let mut base = (*base).clone();
    compact_files(&mut base, CompactionOptions::default(), None)
        .await
        .unwrap();
    let base = fixture.base().await;
    let files: Vec<_> = base
        .manifest()
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .collect();
    assert!(files.iter().all(|file| file.base_id.is_none()), "{files:?}");
    assert!(
        files
            .iter()
            .any(|file| file.managed_base_ids == vec![generation_id]),
        "{files:?}"
    );
    assert!(base.manifest().base_paths.contains_key(&generation_id));
    assert_eq!(fixture.blobs().await, expected);
    // Generation rows now name their base explicitly; the root row does not.
    let with_base = BlobKind::ManagedWithBase as u8;
    let descriptors = fixture.descriptors().await;
    assert_eq!(
        kinds(descriptors.clone()),
        vec![(1, with_base), (2, with_base), (5, managed)]
    );
    assert_eq!(descriptors[0].2, generation_id);
    assert_eq!(descriptors[1].2, generation_id);

    // Cleanup of every older version leaves the adopted data file
    // unreferenced, and keeps the sidecars the rewritten descriptors name.
    fixture.clean().await;
    assert_eq!(fixture.payloads(&sstable_dir), sstable_payloads);
    assert_eq!(fixture.blobs().await, expected);
    let rewritten = fixture.base().await.version().version;

    // Once no file lists it, the commit that rewrites the last one removes
    // the base, and cleanup then reclaims the generation's payloads.
    let mut base = (*fixture.base().await).clone();
    base.delete("id IN (1, 2)").await.unwrap();
    compact_files(&mut base, CompactionOptions::default(), None)
        .await
        .unwrap();
    let base = fixture.base().await;
    assert!(
        base.manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .all(|file| file.managed_base_ids.is_empty())
    );
    assert!(!base.manifest().base_paths.contains_key(&generation_id));
    let remaining = vec![(5, 5, PAYLOAD_BYTES)];
    assert_eq!(fixture.blobs().await, remaining);

    // A retained older version still names the base through its kind 5
    // descriptors, so cleanup of every other version keeps the payloads.
    let latest = base.version().version;
    let others: Vec<u64> = base
        .versions()
        .await
        .unwrap()
        .iter()
        .map(|version| version.version)
        .filter(|version| *version != rewritten && *version != latest)
        .collect();
    assert!(!others.is_empty());
    cleanup_old_versions(
        &base,
        CleanupPolicyBuilder::default()
            .versions(others)
            .unwrap()
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(fixture.payloads(&sstable_dir), sstable_payloads);
    let retained = Arc::new(base.checkout_version(rewritten).await.unwrap());
    assert_eq!(blobs_of(&retained).await, expected);

    fixture.clean().await;
    assert!(fixture.payloads(&sstable_dir).is_empty());
    assert_eq!(fixture.blobs().await, remaining);
}

/// A generation flushed before the table enabled Managed blobs keeps the
/// `data/` binding next to a managed generation's root binding.
#[tokio::test]
async fn test_adopts_managed_and_unmanaged_generations_together() {
    let fixture = blob_fixture(false).await;
    let gen1 = fixture.blob_sstable(1, &[(1, 3), (2, 2)]).await;
    let mut base = (*fixture.base().await).clone();
    base.update_schema_metadata([(MANAGED_BLOBS_META_KEY, "true")])
        .await
        .unwrap();
    assert!(base.manifest().has_managed_blobs());
    let gen2 = fixture.blob_sstable(2, &[(6, 6)]).await;
    for (sstable, managed) in [(&gen1, false), (&gen2, true)] {
        let dataset = Dataset::open(&fixture.sstable_uri(&sstable.path))
            .await
            .unwrap();
        assert_eq!(dataset.manifest().has_managed_blobs(), managed);
    }

    fixture
        .compact(vec![gen1.clone(), gen2.clone()])
        .await
        .unwrap();
    assert_eq!(
        fixture.blobs().await,
        vec![
            (1, 3, PAYLOAD_BYTES),
            (2, 2, PAYLOAD_BYTES),
            (5, 5, PAYLOAD_BYTES),
            (6, 6, PAYLOAD_BYTES),
        ]
    );
    let base = fixture.base().await;
    let binding = |folder: &str| {
        let name = mem_wal_base_name(&fixture.dir_id, &fixture.shard_id, folder);
        base.manifest()
            .base_paths
            .values()
            .find(|base| base.name.as_deref() == Some(name.as_str()))
            .cloned()
            .unwrap()
    };
    let managed = binding(&gen2.path);
    assert!(managed.is_dataset_root, "{managed:?}");
    assert!(managed.path.ends_with(gen2.path.as_str()), "{managed:?}");
    let unmanaged = binding(&gen1.path);
    assert!(!unmanaged.is_dataset_root, "{unmanaged:?}");
    assert!(
        unmanaged.path.ends_with(&format!("{}/data", gen1.path)),
        "{unmanaged:?}"
    );
    assert!(unmanaged.remove_when_unreferenced, "{unmanaged:?}");
}

/// A base bound to a managed SSTable's `data/` directory, as an earlier build
/// registered it, cannot resolve its Managed blobs and is not adopted into.
#[tokio::test]
async fn test_rejects_data_binding_for_managed_sstable() {
    let (fixture, gen1) = managed_fixture().await;
    let name = mem_wal_base_name(&fixture.dir_id, &fixture.shard_id, &gen1.path);
    let base = fixture.base().await;
    base.add_bases(
        vec![BasePath::new(
            0,
            format!("{}/data", fixture.sstable_uri(&gen1.path)),
            Some(name),
            false,
        )],
        None,
    )
    .await
    .unwrap();
    let error = fixture.compact(vec![gen1]).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
}

#[tokio::test]
async fn test_cleanup_reclaims_payloads_of_merged_generation() {
    let (fixture, gen1) = managed_fixture().await;
    let sstable_dir = fixture.sstable_uri(&gen1.path);
    let gen2 = fixture.blob_sstable(2, &[(3, 4)]).await;
    let gen2_dir = fixture.sstable_uri(&gen2.path);
    let gen2_payloads = fixture.payloads(&gen2_dir);
    assert!(!gen2_payloads.is_empty());

    // Merge generation 1 by copy, as `merge_insert` does, then mark it compacted.
    let sstable = Arc::new(Dataset::open(&sstable_dir).await.unwrap());
    let batches: Vec<RecordBatch> = sstable
        .scan_blobs_as_logical()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let batches: Vec<RecordBatch> = batches
        .into_iter()
        .map(|batch| {
            let schema = batch.schema();
            batch
                .project(&[
                    schema.index_of("id").unwrap(),
                    schema.index_of("blob").unwrap(),
                ])
                .unwrap()
        })
        .collect();
    let schema = batches[0].schema();
    let mut job =
        MergeInsertBuilder::try_new(fixture.base().await, vec!["id".to_string()]).unwrap();
    job.when_matched(WhenMatched::UpdateAll);
    job.try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            batches.into_iter().map(Ok),
            schema,
        )))
        .await
        .unwrap();
    let base = fixture.base().await;
    let transaction = Transaction::new(
        base.manifest().version,
        Operation::UpdateMemWalState {
            dir_id: fixture.dir_id.clone(),
            compacted_sstables: vec![CompactedSsTable::new(fixture.shard_id, 1)],
        },
        None,
    );
    CommitBuilder::new(base).execute(transaction).await.unwrap();
    assert_eq!(
        fixture.blobs().await,
        vec![
            (1, 3, PAYLOAD_BYTES),
            (2, 2, PAYLOAD_BYTES),
            (5, 5, PAYLOAD_BYTES),
        ]
    );

    // Generation 1's sidecars are no longer referenced; generation 2 is not
    // yet covered, so its sidecar stays.
    fixture.clean().await;
    assert!(fixture.payloads(&sstable_dir).is_empty());
    assert_eq!(fixture.payloads(&gen2_dir), gen2_payloads);
    assert_eq!(
        fixture.blobs().await,
        vec![
            (1, 3, PAYLOAD_BYTES),
            (2, 2, PAYLOAD_BYTES),
            (5, 5, PAYLOAD_BYTES),
        ]
    );
}

#[tokio::test]
async fn test_column_added_after_flush_reads_null() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    // The new column takes the next field id, the one `_tombstone` has in the
    // SSTable, so it must not read the tombstone flags.
    let mut base = (*fixture.base().await).clone();
    let added = ArrowSchema::new(vec![Field::new("score", DataType::Int32, true)]);
    base.add_columns(NewColumnTransform::AllNulls(Arc::new(added)), None, None)
        .await
        .unwrap();

    fixture.compact(vec![gen1]).await.unwrap();
    let batch = fixture
        .base()
        .await
        .scan()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch["score"].null_count(), 1);
}

#[tokio::test]
async fn test_adopts_compatible_btree_segment() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["name"],
        IndexType::BTree,
        Some("name_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // The writer builds the generation's segment when it flushes.
    base.update_mem_wal_maintained_indexes(Some(vec!["name_idx".to_string()]))
        .await
        .unwrap();

    let gen1 = fixture
        .sstable(1, &[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;

    let outcome = fixture.compact(vec![gen1]).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_index_segments, 1);
    assert_eq!(
        stats.index_adoption,
        IndexAdoptionOutcomes {
            adopted: 1,
            ..Default::default()
        }
    );
    // The adoption is its own commit, right after the pass's.
    assert_eq!(stats.index_version, Some(stats.version + 1));

    let base = fixture.base().await;
    assert_eq!(base.version().version, stats.version + 1);
    let segments: Vec<_> = base
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "name_idx")
        .cloned()
        .collect();
    assert_eq!(segments.len(), 2);
    let covered: RoaringBitmap = segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap);
    let all: RoaringBitmap = base
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    assert_eq!(covered, all);

    let batch = base
        .scan()
        .filter("name = 'gen1_4'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().to_vec(),
        vec![4]
    );
}

/// Rows `node` and every node below it report reading.
fn rows_scanned(node: &Arc<dyn ExecutionPlan>) -> usize {
    let own = node
        .metrics()
        .and_then(|metrics| metrics.sum_by_name(ROWS_SCANNED_METRIC))
        .map_or(0, |count| count.as_usize());
    own + node.children().into_iter().map(rows_scanned).sum::<usize>()
}

/// A key lookup finds a row of an adopted fragment through the key index
/// segment adopted with it, reading only that row.
#[tokio::test]
async fn test_key_lookup_reads_an_adopted_fragment_through_its_segment() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["id"],
        IndexType::BTree,
        Some("id_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    base.update_mem_wal_maintained_indexes(Some(vec!["id_idx".to_string()]))
        .await
        .unwrap();
    let rows: Vec<_> = (3..=202).map(|id| (id, Some("gen1"))).collect();
    let gen1 = fixture.sstable(1, &rows).await;
    let outcome = fixture.compact(vec![gen1]).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_index_segments, 1);

    let base = fixture.base().await;
    let planner = LsmPointLookupPlanner::new(
        LsmDataSourceCollector::new(base.clone(), vec![]),
        vec!["id".to_string()],
        Arc::new(ArrowSchema::from(base.schema())),
    )
    .unwrap();
    let plan = planner
        .plan_lookup(&[ScalarValue::Int32(Some(150))], None)
        .await
        .unwrap();
    let batches: Vec<RecordBatch> = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert_eq!(
        batches
            .iter()
            .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect::<Vec<_>>(),
        vec![150],
        "{text}"
    );
    assert_eq!(rows_scanned(&plan), 1, "{text}");
}

#[tokio::test]
async fn test_merges_a_pass_s_btree_segments_into_one() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["name"],
        IndexType::BTree,
        Some("name_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // The writer builds the generation's segment when it flushes.
    base.update_mem_wal_maintained_indexes(Some(vec!["name_idx".to_string()]))
        .await
        .unwrap();

    let mut sstables = Vec::new();
    for (generation, rows) in [
        (1, vec![(3, Some("gen1_3")), (4, Some("gen1_4"))]),
        (2, vec![(5, Some("gen2_5")), (6, Some("gen2_6"))]),
    ] {
        sstables.push(fixture.sstable(generation, &rows).await);
    }

    let outcome = fixture.compact(sstables).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_fragments, 2);
    assert_eq!(stats.adopted_index_segments, 2);

    // The base segment plus one segment for the whole pass.
    let base = fixture.base().await;
    let segments = base.load_indices_by_name("name_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    let covered: RoaringBitmap = segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap);
    let all: RoaringBitmap = base
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    assert_eq!(covered, all);

    for (name, id) in [("gen1_4", 4), ("gen2_5", 5), ("base_1", 1)] {
        let batch = base
            .scan()
            .filter(&format!("name = '{name}'"))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().to_vec(),
            vec![id],
            "{name}"
        );
    }
}

impl Fixture {
    /// Index `name` as `name_idx`, a MemWAL-maintained index.
    async fn index_names(&self) {
        let mut base = (*self.base().await).clone();
        base.create_index(
            &["name"],
            IndexType::BTree,
            Some("name_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        base.update_mem_wal_maintained_indexes(Some(vec!["name_idx".to_string()]))
            .await
            .unwrap();
    }

    /// Append base rows that no index covers yet, returning that version.
    async fn append_unindexed(&self, ids: &[i32]) -> Dataset {
        let params = WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        };
        write(&self.base_uri, base_batch(ids, "late"), Some(params)).await
    }

    /// Commit a pass over generation 1 holding `rows` without adopting its
    /// index segments. Returns the plan and the pass's version, from which a
    /// test adopts them after a concurrent commit.
    async fn commit_without_adoption(
        &self,
        rows: &[(i32, Option<&str>)],
    ) -> (ByReferenceCompactionPlan, Dataset) {
        let gen1 = self.sstable(1, rows).await;
        let plan = plan_for(self, self.base().await, vec![gen1])
            .adopt_indexes(false)
            .plan()
            .await
            .unwrap()
            .unwrap();
        let results = run_tasks(self, &plan).await;
        let outcome = commit_compaction_by_reference(self.base().await, plan.clone(), results)
            .await
            .unwrap();
        let CompactByReferenceOutcome::Committed(stats) = outcome else {
            panic!("expected a commit, got {outcome:?}");
        };
        assert_eq!(stats.adopted_index_segments, 0);
        let pass = self
            .base()
            .await
            .checkout_version(stats.version)
            .await
            .unwrap();
        (plan, pass)
    }
}

/// Adopt `plan`'s index segments as the pass would have right after it
/// committed `pass`.
async fn adopt_late(plan: &ByReferenceCompactionPlan, pass: Dataset) -> IndexAdoptionOutcomes {
    let mut outcomes = IndexAdoptionOutcomes::default();
    let adopted: Vec<usize> = (0..plan.sstables.len()).collect();
    adopt_index_segments(
        pass,
        &plan.sstables,
        &adopted,
        Duration::from_secs(30),
        &mut outcomes,
    )
    .await
    .unwrap();
    outcomes
}

/// No fragment is in two segments of `name_idx`, and an indexed query for
/// each name finds exactly its row.
async fn assert_indexed_once(base: &Dataset, rows: &[(i32, &str)]) {
    let mut covered = RoaringBitmap::new();
    for segment in base.load_indices_by_name("name_idx").await.unwrap() {
        let bitmap = segment.fragment_bitmap.clone().unwrap();
        assert!(covered.is_disjoint(&bitmap), "{covered:?} and {bitmap:?}");
        covered |= bitmap;
    }
    for (id, name) in rows {
        let mut scan = base.scan();
        scan.filter(&format!("name = '{name}'")).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().to_vec(),
            vec![*id],
            "{name}"
        );
    }
    assert_eq!(base.count_rows(None).await.unwrap(), rows.len(), "{rows:?}");
}

#[tokio::test]
async fn test_adoption_commutes_with_a_disjoint_catch_up() {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let before = fixture.append_unindexed(&[5]).await;
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;
    // A catch-up planned before the pass indexes only the appended fragment,
    // and commits a same-name CreateIndex between the pass and its adoption.
    // The two cover disjoint fragments, so the adoption rebases over it.
    let mut catch_up = before;
    catch_up
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let outcomes = adopt_late(&plan, pass).await;
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            adopted: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert_eq!(
        base.load_indices_by_name("name_idx").await.unwrap().len(),
        3
    );
    assert_indexed_once(
        &base,
        &[
            (1, "base_1"),
            (2, "base_2"),
            (3, "gen1_3"),
            (4, "gen1_4"),
            (5, "late_5"),
        ],
    )
    .await;
}

#[tokio::test]
async fn test_two_adoptions_of_one_index_commute() {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let (plan1, pass1) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3"))])
        .await;
    let gen2 = fixture.sstable(2, &[(4, Some("gen2_4"))]).await;
    let plan2 = plan_for(&fixture, fixture.base().await, vec![gen2])
        .adopt_indexes(false)
        .plan()
        .await
        .unwrap()
        .unwrap();
    let results = run_tasks(&fixture, &plan2).await;
    let outcome = commit_compaction_by_reference(fixture.base().await, plan2.clone(), results)
        .await
        .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    let pass2 = fixture
        .base()
        .await
        .checkout_version(stats.version)
        .await
        .unwrap();

    // The second pass adopts first; the first pass's adoption, read before
    // it, rebases over its same-name CreateIndex without a retry.
    let adopted_once = IndexAdoptionOutcomes {
        adopted: 1,
        ..Default::default()
    };
    assert_eq!(adopt_late(&plan2, pass2).await, adopted_once);
    assert_eq!(adopt_late(&plan1, pass1).await, adopted_once);
    let base = fixture.base().await;
    assert_eq!(
        base.load_indices_by_name("name_idx").await.unwrap().len(),
        3
    );
    assert_indexed_once(
        &base,
        &[(1, "base_1"), (2, "base_2"), (3, "gen1_3"), (4, "gen2_4")],
    )
    .await;
}

/// An adoption races a merge of the index's other segments, in either order.
async fn adoption_against_a_merge(merge_first: bool) {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let mut merger = fixture.append_unindexed(&[5]).await;
    merger
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    // Read before the pass: the merge has no unindexed rows to add.
    let merge = OptimizeOptions::merge(2).index_names(vec!["name_idx".to_string()]);
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3"))])
        .await;
    let outcomes = if merge_first {
        merger.optimize_indices(&merge).await.unwrap();
        adopt_late(&plan, pass).await
    } else {
        let outcomes = adopt_late(&plan, pass).await;
        merger.optimize_indices(&merge).await.unwrap();
        outcomes
    };
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            adopted: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert_eq!(
        base.load_indices_by_name("name_idx").await.unwrap().len(),
        2
    );
    assert_indexed_once(
        &base,
        &[(1, "base_1"), (2, "base_2"), (3, "gen1_3"), (5, "late_5")],
    )
    .await;
}

#[tokio::test]
async fn test_adoption_commutes_with_an_earlier_merge() {
    adoption_against_a_merge(true).await;
}

#[tokio::test]
async fn test_a_merge_commutes_with_an_earlier_adoption() {
    adoption_against_a_merge(false).await;
}

#[tokio::test]
async fn test_adoption_keeps_a_btree_index_within_its_segment_bound() {
    let fixture = Fixture::new(&[1]).await;
    fixture.index_names().await;
    let mut rows = vec![(1, "base_1".to_string())];
    for generation in 1..=8u64 {
        let id = generation as i32 + 1;
        let name = format!("gen{generation}_{id}");
        let sstable = fixture.sstable(generation, &[(id, Some(&name))]).await;
        let outcome = fixture.compact(vec![sstable]).await.unwrap();
        let CompactByReferenceOutcome::Committed(stats) = outcome else {
            panic!("expected a commit, got {outcome:?}");
        };
        rows.push((id, name));
        // The eighth pass would make nine segments, so it merges with the
        // four smallest.
        let (merged, segments) = if generation == 8 {
            (4, 5)
        } else {
            (0, generation as usize + 1)
        };
        assert_eq!(stats.index_adoption.adopted, 1);
        assert_eq!(stats.index_adoption.merged_segments, merged, "{generation}");
        let base = fixture.base().await;
        assert_eq!(
            base.load_indices_by_name("name_idx").await.unwrap().len(),
            segments,
            "{generation}"
        );
    }
    let rows: Vec<(i32, &str)> = rows.iter().map(|(id, name)| (*id, name.as_str())).collect();
    assert_indexed_once(&*fixture.base().await, &rows).await;
}

/// A segment whose only fragment was deleted whole leaves the index with the
/// delete, so it neither counts toward the bound nor joins a merge.
#[tokio::test]
async fn test_a_segment_whose_fragment_is_gone_leaves_the_bound() {
    let fixture = Fixture::new(&[1]).await;
    fixture.index_names().await;
    for id in 10..17 {
        let mut late = fixture.append_unindexed(&[id]).await;
        late.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    let mut base = (*fixture.base().await).clone();
    base.delete("id = 10").await.unwrap();
    let segments = |base: Arc<Dataset>| async move {
        base.load_indices_by_name("name_idx").await.unwrap().len()
    };
    assert_eq!(segments(fixture.base().await).await, 7);

    let mut rows = vec![(1, "base_1".to_string())];
    rows.extend((11..17).map(|id| (id, format!("late_{id}"))));
    for (generation, (merged, after)) in [(1u64, (0, 8)), (2, (4, 5))] {
        let id = generation as i32 + 1;
        let name = format!("gen{generation}_{id}");
        let sstable = fixture.sstable(generation, &[(id, Some(&name))]).await;
        let outcome = fixture.compact(vec![sstable]).await.unwrap();
        let CompactByReferenceOutcome::Committed(stats) = outcome else {
            panic!("expected a commit, got {outcome:?}");
        };
        rows.push((id, name));
        assert_eq!(stats.index_adoption.adopted, 1);
        assert_eq!(stats.index_adoption.merged_segments, merged, "{generation}");
        assert_eq!(segments(fixture.base().await).await, after, "{generation}");
    }
    let rows: Vec<(i32, &str)> = rows.iter().map(|(id, name)| (*id, name.as_str())).collect();
    assert_indexed_once(&*fixture.base().await, &rows).await;
}

#[tokio::test]
async fn test_adoption_appends_when_its_merge_loses_a_race() {
    let fixture = Fixture::new(&[1]).await;
    fixture.index_names().await;
    let mut rows = vec![(1, "base_1".to_string())];
    for id in 10..17 {
        let mut late = fixture.append_unindexed(&[id]).await;
        late.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        rows.push((id, format!("late_{id}")));
    }
    let mut merger = (*fixture.base().await).clone();
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3"))])
        .await;
    rows.push((3, "gen1_3".to_string()));
    // The adoption reads eight segments and would merge four of them with
    // its own. A merge of all eight lands first, so the adoption conflicts
    // and retries as a plain append.
    merger
        .optimize_indices(&OptimizeOptions::merge(8).index_names(vec!["name_idx".to_string()]))
        .await
        .unwrap();

    let outcomes = adopt_late(&plan, pass).await;
    assert_eq!(outcomes.adopted, 1);
    assert_eq!(outcomes.retries, 1);
    assert_eq!(outcomes.merged_segments, 0);
    let base = fixture.base().await;
    assert_eq!(
        base.load_indices_by_name("name_idx").await.unwrap().len(),
        2
    );
    let rows: Vec<(i32, &str)> = rows.iter().map(|(id, name)| (*id, name.as_str())).collect();
    assert_indexed_once(&base, &rows).await;
}

/// A table whose `name` column has a B-tree and a full-text index, both
/// maintained, with three full-text segments: the base rows', and one each for
/// rows 5 and 6.
async fn text_fixture() -> Fixture {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["name"],
        IndexType::BTree,
        Some("name_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    base.create_index(
        &["name"],
        IndexType::Inverted,
        Some("name_fts".to_string()),
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    base.update_mem_wal_maintained_indexes(Some(vec![
        "name_idx".to_string(),
        "name_fts".to_string(),
    ]))
    .await
    .unwrap();
    for id in [5, 6] {
        let mut late = fixture.append_unindexed(&[id]).await;
        late.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    fixture
}

/// Rebuild `segments` of `name_fts` into one by tokenizing their fragments
/// again, as a maintenance host consolidates small full-text segments.
async fn consolidate_fts(dataset: &Dataset, segments: Vec<IndexMetadata>) -> Transaction {
    let fragments: Vec<u32> = segments
        .iter()
        .flat_map(|segment| segment.fragment_bitmap.clone().unwrap())
        .collect();
    let mut builder = dataset.clone();
    let rebuilt = CreateIndexBuilder::new(
        &mut builder,
        &["name"],
        IndexType::Inverted,
        &InvertedIndexParams::default(),
    )
    .name("name_fts".to_string())
    .replace(true)
    .fragments(fragments)
    .execute_uncommitted()
    .await
    .unwrap();
    Transaction::new(
        dataset.manifest().version,
        Operation::CreateIndex {
            new_indices: vec![rebuilt],
            removed_indices: segments,
        },
        None,
    )
}

/// No fragment is in two segments of `name_fts`, and a full-text query for
/// each row's id token finds exactly that row.
async fn assert_text_indexed_once(base: &Dataset, ids: &[i32]) {
    let mut covered = RoaringBitmap::new();
    for segment in base.load_indices_by_name("name_fts").await.unwrap() {
        let bitmap = segment.fragment_bitmap.clone().unwrap();
        assert!(covered.is_disjoint(&bitmap), "{covered:?} and {bitmap:?}");
        covered |= bitmap;
    }
    let fragments: RoaringBitmap = base
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    assert!(
        fragments.is_subset(&covered),
        "{fragments:?} and {covered:?}"
    );
    for id in ids {
        let query = FullTextSearchQuery::new(id.to_string())
            .with_column("name".to_string())
            .unwrap();
        let batch = base
            .scan()
            .full_text_search(query)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().to_vec(),
            vec![*id],
            "{id}"
        );
    }
}

/// Consolidating the small full-text segments and adopting a pass's segments
/// commute in either order: they touch disjoint fragments and different
/// segments of the index.
#[rstest::rstest]
#[case::consolidation_first(true)]
#[case::adoption_first(false)]
#[tokio::test]
async fn test_fts_consolidation_commutes_with_adoption(#[case] consolidation_first: bool) {
    let fixture = text_fixture().await;
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3"))])
        .await;
    let small: Vec<IndexMetadata> = pass
        .load_indices_by_name("name_fts")
        .await
        .unwrap()
        .into_iter()
        .filter(|segment| !segment.fragment_bitmap.as_ref().unwrap().contains(0))
        .collect();
    assert_eq!(small.len(), 2);
    let consolidation = consolidate_fts(&pass, small).await;
    let commit = |transaction| {
        let pass = pass.clone();
        async move {
            CommitBuilder::new(Arc::new(pass))
                .execute(transaction)
                .await
                .unwrap()
        }
    };

    let outcomes = if consolidation_first {
        commit(consolidation).await;
        adopt_late(&plan, pass.clone()).await
    } else {
        let outcomes = adopt_late(&plan, pass.clone()).await;
        commit(consolidation).await;
        outcomes
    };
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            adopted: 2,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert_eq!(
        base.load_indices_by_name("name_fts").await.unwrap().len(),
        3
    );
    assert_text_indexed_once(&base, &[1, 2, 3, 5, 6]).await;
    assert_indexed_once(
        &base,
        &[
            (1, "base_1"),
            (2, "base_2"),
            (3, "gen1_3"),
            (5, "late_5"),
            (6, "late_6"),
        ],
    )
    .await;
}

#[tokio::test]
async fn test_adoption_skips_an_index_the_catch_up_covered() {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;
    // A catch-up after the pass indexes the adopted fragment itself.
    let mut catch_up = (*fixture.base().await).clone();
    catch_up
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let caught_up = catch_up.manifest().version;

    let outcomes = adopt_late(&plan, pass).await;
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            skipped_overlap: 1,
            retries: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert_eq!(base.manifest().version, caught_up);
    assert_indexed_once(
        &base,
        &[(1, "base_1"), (2, "base_2"), (3, "gen1_3"), (4, "gen1_4")],
    )
    .await;
}

#[tokio::test]
async fn test_adoption_skips_an_index_whose_fragment_is_gone() {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let before = fixture.append_unindexed(&[5]).await;
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;
    // Deleting every row of the adopted fragment removes it. The adoption
    // commutes with the disjoint catch-up but not with a removal of the
    // fragment it covers, so it retries and finds the fragment gone.
    let mut latest = (*fixture.base().await).clone();
    latest.delete("id IN (3, 4)").await.unwrap();
    let mut catch_up = before;
    catch_up
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let outcomes = adopt_late(&plan, pass).await;
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            skipped_stale: 1,
            retries: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert_indexed_once(&base, &[(1, "base_1"), (2, "base_2"), (5, "late_5")]).await;
}

#[tokio::test]
async fn test_adoption_skips_a_dropped_index() {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let (plan, pass) = fixture
        .commit_without_adoption(&[(3, Some("gen1_3"))])
        .await;
    // A drop removes the segments without naming what it removes from, so
    // the adoption retries and finds no index left to extend.
    let mut latest = (*fixture.base().await).clone();
    latest.drop_index("name_idx").await.unwrap();

    let outcomes = adopt_late(&plan, pass).await;
    assert_eq!(
        outcomes,
        IndexAdoptionOutcomes {
            skipped_stale: 1,
            retries: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    assert!(
        base.load_indices_by_name("name_idx")
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn test_table_without_primary_key_adopts_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", dir.path().to_str().unwrap());
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "v",
        DataType::Int32,
        true,
    )]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))]).unwrap();
    let mut base = write(&base_uri, batch.clone(), None).await;
    base.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let shard_id = Uuid::new_v4();
    let gen1 = flush(&base, shard_id, 1, vec![Op::Put(batch)]).await;

    let outcome = CompactSsTablesByReference::new(Arc::new(base), dir_id, shard_id, vec![gen1])
        .execute()
        .await
        .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_rows, 1);
    assert_eq!(stats.deleted_base_rows, 0);
    let base = Dataset::open(&base_uri).await.unwrap();
    assert_eq!(base.count_rows(None).await.unwrap(), 2);
}

/// The id of the base registered for generation `sstable`, if it is still
/// registered.
fn generation_base(fixture: &Fixture, base: &Dataset, sstable: &SsTable) -> Option<u32> {
    let name = mem_wal_base_name(&fixture.dir_id, &fixture.shard_id, &sstable.path);
    base.manifest()
        .base_paths
        .values()
        .find(|base| base.name.as_deref() == Some(name.as_str()))
        .map(|base| base.id)
}

#[tokio::test]
async fn test_superseding_a_generation_removes_its_base() {
    let fixture = Fixture::new(&[1]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["name"],
        IndexType::BTree,
        Some("name_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // The writer builds the generation's segment when it flushes; with its
    // sizes recorded, the tasks stage it for the commit to reference.
    base.update_mem_wal_maintained_indexes(Some(vec!["name_idx".to_string()]))
        .await
        .unwrap();
    let gen1 = fixture
        .recorded_sstable(1, &[(2, Some("gen1_2")), (3, Some("gen1_3"))])
        .await;
    let CompactByReferenceOutcome::Committed(stats) =
        fixture.compact(vec![gen1.clone()]).await.unwrap()
    else {
        panic!("expected a commit");
    };
    assert_eq!(stats.adopted_index_segments, 1);
    let base = fixture.base().await;
    let gen1_base = generation_base(&fixture, &base, &gen1).unwrap();
    assert!(base.manifest().base_paths[&gen1_base].remove_when_unreferenced);
    // The adopted segment stays where the SSTable wrote it, under the
    // generation base.
    let referencing: Vec<Option<u32>> = base
        .load_indices_by_name("name_idx")
        .await
        .unwrap()
        .iter()
        .filter_map(|segment| segment.base_id)
        .map(Some)
        .collect();
    assert_eq!(referencing, vec![Some(gen1_base)]);
    let adopted_version = base.manifest().version;

    // Generation 2 replaces key 2 and deletes key 3, superseding every row
    // generation 1 contributed, so its fragment goes, with the segment that
    // covers only that fragment, and then its base.
    let gen2 = fixture.sstable(2, &[(2, Some("gen2_2")), (3, None)]).await;
    let CompactByReferenceOutcome::Committed(stats) =
        fixture.compact(vec![gen2.clone()]).await.unwrap()
    else {
        panic!("expected a commit");
    };
    assert_eq!(stats.removed_bases, 1);
    let base = fixture.base().await;
    assert_eq!(generation_base(&fixture, &base, &gen1), None);
    let gen2_base = generation_base(&fixture, &base, &gen2).unwrap();
    assert!(base.manifest().max_allocated_base_id >= Some(gen2_base));
    assert_ne!(
        base.manifest().writer_feature_flags
            & lance_table::feature_flags::FLAG_NON_REUSABLE_BASE_IDS,
        0
    );
    assert_eq!(fixture.rows().await, named(&[(1, "base_1"), (2, "gen2_2")]));

    // The version that adopted generation 1 still reads it through its own base.
    let old = base.checkout_version(adopted_version).await.unwrap();
    assert_eq!(old.count_rows(None).await.unwrap(), 3);

    // A later generation never takes the removed generation's id.
    let gen3 = fixture.sstable(3, &[(4, Some("gen3_4"))]).await;
    fixture.compact(vec![gen3.clone()]).await.unwrap();
    let base = fixture.base().await;
    let gen3_base = generation_base(&fixture, &base, &gen3).unwrap();
    assert!(gen3_base > gen1_base.max(gen2_base), "{gen3_base}");
}

/// The table references an adopted segment where the SSTable wrote it, and
/// cleanup keeps its files while a retained version names them. Once index
/// maintenance merges the segment, cleanup reclaims them, and keeps the
/// generation's data, which the adopted fragment still names.
#[tokio::test]
async fn test_cleanup_reclaims_replaced_generation_files() {
    let fixture = Fixture::new(&[1]).await;
    fixture.index_names().await;
    // The flush hides the first row of key 2 with the SSTable's own deletion
    // vector.
    let gen1 = flush_recorded(
        &*fixture.base().await,
        fixture.shard_id,
        1,
        vec![
            Op::Put(base_batch(&[2, 3, 4], "gen1")),
            Op::Put(base_batch(&[2], "gen1b")),
        ],
    )
    .await;
    let tasks = ByReferenceCommitWork::Tasks;
    let stats = compact_with(&fixture, fixture.shard_id, vec![gen1.clone()], tasks).await;
    assert_eq!(stats.referenced_index_segments, 1);
    let base = fixture.base().await;
    let gen1_base = generation_base(&fixture, &base, &gen1).unwrap();
    let adopted = |base: &Dataset| {
        base.manifest()
            .fragments
            .iter()
            .find(|fragment| fragment.files[0].base_id == Some(gen1_base))
            .unwrap()
            .clone()
    };
    let deletion = adopted(&base).deletion_file.unwrap();
    assert_eq!(deletion.base_id, None);
    let expected = named(&[(1, "base_1"), (2, "gen1b_2"), (3, "gen1_3"), (4, "gen1_4")]);
    assert_eq!(fixture.rows().await, expected);
    assert!(filtered_ids(&base, "name = 'gen1_2'").await.is_empty());
    assert_eq!(filtered_ids(&base, "name = 'gen1b_2'").await, vec![2]);
    let gen1_dir = std::path::PathBuf::from(fixture.sstable_uri(&gen1.path));
    let index_files = files_under(&gen1_dir.join("_indices"));
    let data_files = files_under(&gen1_dir.join("data"));
    assert!(!index_files.is_empty());
    assert_eq!(files_under(&gen1_dir.join("_deletions")).len(), 1);

    // Generation 2 supersedes one more row of generation 1.
    let gen2 = fixture.recorded_sstable(2, &[(3, Some("gen2_3"))]).await;
    let stats = compact_with(&fixture, fixture.shard_id, vec![gen2], tasks).await;
    assert_eq!(stats.removed_bases, 0);
    let base = fixture.base().await;
    assert_eq!(adopted(&base).deletion_file.unwrap().base_id, None);
    let expected = named(&[(1, "base_1"), (2, "gen1b_2"), (3, "gen2_3"), (4, "gen1_4")]);
    assert_eq!(fixture.rows().await, expected);
    assert!(filtered_ids(&base, "name = 'gen1_3'").await.is_empty());
    let before_merge = base.version().version;

    fixture.clean().await;
    assert_eq!(files_under(&gen1_dir.join("_indices")), index_files);
    // The SSTable's own deletion vector stays with the MemWAL.
    assert_eq!(files_under(&gen1_dir.join("_deletions")).len(), 1);
    assert_eq!(files_under(&gen1_dir.join("data")), data_files);

    let mut base = (*fixture.base().await).clone();
    base.optimize_indices(&OptimizeOptions::merge(8))
        .await
        .unwrap();
    let base = fixture.base().await;
    assert!(
        base.load_indices_by_name("name_idx")
            .await
            .unwrap()
            .iter()
            .all(|segment| segment.base_id.is_none())
    );
    assert_eq!(generation_base(&fixture, &base, &gen1), Some(gen1_base));
    // A retained version from before the merge still reads through the
    // generation's segment.
    let retained = base.checkout_version(before_merge).await.unwrap();
    assert_eq!(filtered_ids(&retained, "name = 'gen1_4'").await, vec![4]);

    fixture.clean().await;
    assert!(files_under(&gen1_dir.join("_indices")).is_empty());
    assert_eq!(files_under(&gen1_dir.join("data")), data_files);
    assert_eq!(fixture.rows().await, expected);
    let base = fixture.base().await;
    assert_eq!(filtered_ids(&base, "name = 'gen1_4'").await, vec![4]);
    assert_eq!(filtered_ids(&base, "name = 'gen2_3'").await, vec![3]);
}

#[tokio::test]
async fn test_rewriting_adopted_fragments_removes_their_bases() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    fixture.compact(vec![gen1.clone()]).await.unwrap();
    let gen2 = fixture.sstable(2, &[(3, Some("gen2_3"))]).await;
    fixture.compact(vec![gen2.clone()]).await.unwrap();
    let mut base = (*fixture.base().await).clone();
    assert_eq!(base.manifest().base_paths.len(), 2);
    let adopted_version = base.manifest().version;

    let metrics = compact_files(&mut base, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 3);
    assert!(base.manifest().base_paths.is_empty());
    assert!(base.manifest().max_allocated_base_id.is_some());
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "gen1_2"), (3, "gen2_3")])
    );
    // Earlier versions keep their bases and read the adopted files.
    let old = base.checkout_version(adopted_version).await.unwrap();
    assert_eq!(old.count_rows(None).await.unwrap(), 3);
    assert!(generation_base(&fixture, &old, &gen1).is_some());
}

#[tokio::test]
async fn test_a_backlog_compacts_in_bounded_batches() {
    let fixture = Fixture::new(&[1, 2]).await;
    let gen1 = fixture
        .sstable(1, &[(1, Some("gen1_1")), (3, Some("gen1_3"))])
        .await;
    let gen2 = fixture
        .sstable(2, &[(2, Some("gen2_2")), (4, Some("gen2_4"))])
        .await;
    let gen3 = fixture.sstable(3, &[(3, None), (5, Some("gen3_5"))]).await;
    let outcomes = CompactSsTablesByReference::new(
        fixture.base().await,
        &fixture.dir_id,
        fixture.shard_id,
        vec![gen1, gen2, gen3],
    )
    // Each generation holds 2 keys, so a batch takes one.
    .max_batch_keys(3)
    .execute_all()
    .await
    .unwrap();
    let batches: Vec<_> = outcomes
        .iter()
        .map(|outcome| match outcome {
            CompactByReferenceOutcome::Committed(stats) => (
                stats.compacted_generation,
                stats.batch_sstables,
                stats.batch_keys,
                stats.remaining_sstables,
            ),
            other => panic!("expected a commit, got {other:?}"),
        })
        .collect();
    assert_eq!(batches, vec![(1, 1, 2, 2), (2, 1, 2, 1), (3, 1, 2, 0)]);
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "gen1_1"), (2, "gen2_2"), (4, "gen2_4"), (5, "gen3_5")])
    );
}

#[tokio::test]
async fn test_measured_key_bytes_bound_a_batch_of_unmeasured_sstables() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture
        .sstable(1, &[(1, Some("gen1_1")), (2, Some("gen1_2"))])
        .await;
    let gen2 = fixture
        .sstable(2, &[(3, Some("gen2_3")), (4, Some("gen2_4"))])
        .await;
    // A non-null Int32 key encodes to 5 bytes, so 2 rows take 10.
    let outcome = CompactSsTablesByReference::new(
        fixture.base().await,
        &fixture.dir_id,
        fixture.shard_id,
        vec![gen1, gen2],
    )
    .max_batch_key_bytes(15)
    .execute()
    .await
    .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(
        (
            stats.compacted_generation,
            stats.batch_sstables,
            stats.remaining_sstables
        ),
        (1, 1, 1)
    );
}

#[tokio::test]
async fn test_distributed_plan_tasks_and_commit() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    for ids in [[3, 4], [5, 6], [7, 8]] {
        base.append(
            RecordBatchIterator::new(vec![Ok(base_batch(&ids, "base"))], base_schema()),
            None,
        )
        .await
        .unwrap();
    }
    let gen1 = fixture
        .sstable(1, &[(2, Some("gen1_2")), (5, None), (8, Some("gen1_8"))])
        .await;
    let plan = CompactSsTablesByReference::new(
        fixture.base().await,
        &fixture.dir_id,
        fixture.shard_id,
        vec![gen1],
    )
    .split_rows(4)
    .plan()
    .await
    .unwrap()
    .unwrap();
    assert_eq!(plan.tasks().len(), 2);
    assert_eq!(plan.batch_keys(), 3);
    // Plans, tasks and results cross processes as JSON.
    let plan: ByReferenceCompactionPlan =
        serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
    let worker = Dataset::open(&fixture.base_uri).await.unwrap();
    let mut results = Vec::new();
    for task in plan.tasks() {
        let task: ByReferenceCompactionTask =
            serde_json::from_str(&serde_json::to_string(task).unwrap()).unwrap();
        let result = task.execute(&worker).await.unwrap();
        results.push(serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap());
    }
    // One process may run every task, sharing one read of the keys.
    let mut shared = plan.execute_tasks(&worker, plan.tasks(), 2).await.unwrap();
    shared.sort_by_key(|result| result.task_index);
    assert_eq!(
        shared
            .iter()
            .map(|result| (result.task_index, result.deleted_rows.clone()))
            .collect::<Vec<_>>(),
        results
            .iter()
            .map(|result: &ByReferenceTaskResult| (result.task_index, result.deleted_rows.clone()))
            .collect::<Vec<_>>()
    );
    let missing =
        commit_compaction_by_reference(fixture.base().await, plan.clone(), results[..1].to_vec())
            .await
            .unwrap_err();
    assert!(matches!(missing, Error::InvalidInput { .. }), "{missing}");

    let outcome = commit_compaction_by_reference(fixture.base().await, plan, results)
        .await
        .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!((stats.join_tasks, stats.deleted_base_rows), (2, 3));
    assert_eq!(stats.scanned_base_rows, 8);
    assert_eq!(
        fixture.rows().await,
        named(&[
            (1, "base_1"),
            (2, "gen1_2"),
            (3, "base_3"),
            (4, "base_4"),
            (6, "base_6"),
            (7, "base_7"),
            (8, "gen1_8"),
        ])
    );
    // The commit carries the batch's keys as an exact set.
    let transaction = fixture
        .base()
        .await
        .read_transaction_by_version(stats.version)
        .await
        .unwrap()
        .unwrap();
    let Operation::Update {
        inserted_rows_filter: Some(filter),
        ..
    } = transaction.operation
    else {
        panic!("expected an update with a key filter");
    };
    assert!(matches!(&filter.filter, FilterType::Xxh64Set(hashes) if hashes.len() == 3));
}

fn plan_for(
    fixture: &Fixture,
    base: Arc<Dataset>,
    sstables: Vec<SsTable>,
) -> CompactSsTablesByReference {
    CompactSsTablesByReference::new(base, &fixture.dir_id, fixture.shard_id, sstables)
}

#[tokio::test]
async fn test_passes_of_two_shards_commit_without_conflict() {
    let fixture = Fixture::new(&[1, 2]).await;
    let gen1 = fixture
        .sstable(1, &[(1, Some("a_1")), (3, Some("a_3"))])
        .await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let other_gen1 = flush(&base, other, 1, ops(&[(2, Some("b_2")), (4, Some("b_4"))])).await;
    let first = plan_for(&fixture, fixture.base().await, vec![gen1])
        .plan()
        .await
        .unwrap()
        .unwrap();
    let second = CompactSsTablesByReference::new(
        fixture.base().await,
        &fixture.dir_id,
        other,
        vec![other_gen1],
    )
    .plan()
    .await
    .unwrap()
    .unwrap();
    for plan in [first, second] {
        let results = run_tasks(&fixture, &plan).await;
        let outcome = commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap();
        let CompactByReferenceOutcome::Committed(stats) = outcome else {
            panic!("expected a commit, got {outcome:?}");
        };
        // Disjoint exact key sets: the second rebases over the first.
        assert_eq!(stats.attempts, 1);
    }
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "a_1"), (2, "b_2"), (3, "a_3"), (4, "b_4")])
    );
}

async fn run_tasks(
    fixture: &Fixture,
    plan: &ByReferenceCompactionPlan,
) -> Vec<ByReferenceTaskResult> {
    let worker = fixture.base().await;
    let mut results = Vec::new();
    for task in plan.tasks() {
        results.push(task.execute(&worker).await.unwrap());
    }
    results
}

/// Plan generation 1 holding `rows`, run its tasks, and return the plan and
/// results to commit after a concurrent change.
async fn planned(
    fixture: &Fixture,
    rows: &[(i32, Option<&str>)],
) -> (
    SsTable,
    ByReferenceCompactionPlan,
    Vec<ByReferenceTaskResult>,
) {
    let gen1 = fixture.sstable(1, rows).await;
    let plan = plan_for(fixture, fixture.base().await, vec![gen1.clone()])
        .plan()
        .await
        .unwrap()
        .unwrap();
    let results = run_tasks(fixture, &plan).await;
    (gen1, plan, results)
}

#[tokio::test]
async fn test_a_concurrent_keyed_insert_of_a_batch_key_is_a_retryable_conflict() {
    let fixture = Fixture::new(&[1]).await;
    let (gen1, plan, results) = planned(&fixture, &[(2, Some("gen1_2"))]).await;
    // A keyed upsert inserts key 2 after the plan.
    let (merged, _) = MergeInsertBuilder::try_new(fixture.base().await, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(base_batch(&[2], "upsert"))],
            base_schema(),
        ))
        .await
        .unwrap();
    assert!(merged.manifest().version > plan.read_version());

    let error = commit_compaction_by_reference(fixture.base().await, plan, results)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "upsert_2")])
    );

    // Planned again, the pass replaces the upserted row.
    fixture.compact(vec![gen1]).await.unwrap();
    assert_eq!(fixture.rows().await, named(&[(1, "base_1"), (2, "gen1_2")]));
}

#[tokio::test]
async fn test_fragments_added_after_the_plan_are_joined_before_retrying() {
    let fixture = Fixture::new(&[1]).await;
    let (_, plan, results) = planned(&fixture, &[(1, Some("gen1_1")), (2, Some("gen1_2"))]).await;
    // An unkeyed append adds a row holding key 2 after the plan.
    let mut base = (*fixture.base().await).clone();
    base.append(
        RecordBatchIterator::new(vec![Ok(base_batch(&[2, 3], "late"))], base_schema()),
        None,
    )
    .await
    .unwrap();

    let outcome = commit_compaction_by_reference(fixture.base().await, plan, results)
        .await
        .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.attempts, 2);
    // The plan's task scanned the one base row; the retry joined only the
    // appended fragment.
    assert_eq!(stats.scanned_base_rows, 3);
    assert_eq!(stats.deleted_base_rows, 2);
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "gen1_1"), (2, "gen1_2"), (3, "late_3")])
    );
}

#[tokio::test]
async fn test_fragments_rewritten_after_the_plan_are_joined_again() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.append(
        RecordBatchIterator::new(vec![Ok(base_batch(&[3, 4], "base"))], base_schema()),
        None,
    )
    .await
    .unwrap();
    let (_, plan, results) = planned(&fixture, &[(2, Some("gen1_2")), (3, None)]).await;
    // Compaction of small fragments moves the rows the plan found.
    let mut base = (*fixture.base().await).clone();
    let metrics = compact_files(&mut base, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 2);

    let outcome = commit_compaction_by_reference(fixture.base().await, plan, results)
        .await
        .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.attempts, 2);
    assert_eq!(stats.deleted_base_rows, 2);
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "gen1_2"), (4, "base_4")])
    );
}

#[tokio::test]
async fn test_an_abandoned_plan_s_base_goes_when_another_batch_covers_it() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    let abandoned = plan_for(&fixture, fixture.base().await, vec![gen1.clone()])
        .plan()
        .await
        .unwrap()
        .unwrap();
    let abandoned_results = run_tasks(&fixture, &abandoned).await;
    assert!(generation_base(&fixture, fixture.base().await.as_ref(), &gen1).is_some());

    // Generation 2 supersedes every row of generation 1, so a batch of both
    // adopts nothing from generation 1 and never references its base.
    let gen2 = fixture.sstable(2, &[(2, Some("gen2_2"))]).await;
    fixture.compact(vec![gen1.clone(), gen2]).await.unwrap();
    let base = fixture.base().await;
    assert_eq!(generation_base(&fixture, &base, &gen1), None);
    assert_eq!(fixture.rows().await, named(&[(1, "base_1"), (2, "gen2_2")]));

    let outcome = commit_compaction_by_reference(base, abandoned, abandoned_results)
        .await
        .unwrap();
    assert!(
        matches!(
            outcome,
            CompactByReferenceOutcome::Skipped {
                compacted_generation: 2
            }
        ),
        "{outcome:?}"
    );
}

#[tokio::test]
async fn test_a_plan_s_base_goes_when_merge_insert_compaction_covers_it() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    let plan = plan_for(&fixture, fixture.base().await, vec![gen1.clone()])
        .plan()
        .await
        .unwrap()
        .unwrap();
    let results = run_tasks(&fixture, &plan).await;
    assert!(generation_base(&fixture, fixture.base().await.as_ref(), &gen1).is_some());

    // The shard switches to merge-insert compaction, which advances the
    // watermark without referencing the generation's base.
    let base = fixture.base().await;
    let transaction = Transaction::new(
        base.manifest().version,
        Operation::UpdateMemWalState {
            dir_id: fixture.dir_id.clone(),
            compacted_sstables: vec![CompactedSsTable::new(fixture.shard_id, 1)],
        },
        None,
    );
    let base = CommitBuilder::new(base).execute(transaction).await.unwrap();
    assert_eq!(generation_base(&fixture, &base, &gen1), None);

    let outcome = commit_compaction_by_reference(Arc::new(base), plan, results)
        .await
        .unwrap();
    assert!(
        matches!(
            outcome,
            CompactByReferenceOutcome::Skipped {
                compacted_generation: 1
            }
        ),
        "{outcome:?}"
    );
}

/// The batch's single task, executed on a fresh handle, and its plan.
async fn run_one_task(
    fixture: &Fixture,
    sstables: Vec<SsTable>,
    join_strategy: ByReferenceJoinStrategy,
) -> (ByReferenceCompactionPlan, ByReferenceTaskResult) {
    let plan = plan_for(fixture, fixture.base().await, sstables)
        .split_rows(1 << 20)
        .join_strategy(join_strategy)
        .plan()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(plan.tasks().len(), 1);
    let worker = Dataset::open(&fixture.base_uri).await.unwrap();
    let result = plan.tasks()[0].execute(&worker).await.unwrap();
    (plan, result)
}

async fn index_ids(fixture: &Fixture) {
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn test_a_sparse_batch_is_joined_through_the_key_index() {
    let fixture = Fixture::new(&(1..=400).collect::<Vec<_>>()).await;
    index_ids(&fixture).await;
    let mut base = (*fixture.base().await).clone();
    // The index still lists the deleted row, and no segment covers the
    // appended fragment.
    base.delete("id = 5").await.unwrap();
    base.append(
        RecordBatchIterator::new(
            vec![Ok(base_batch(&(401..=460).collect::<Vec<_>>(), "base"))],
            base_schema(),
        ),
        None,
    )
    .await
    .unwrap();
    let gen1 = fixture
        .sstable(
            1,
            &[
                (3, Some("gen1_3")),
                (5, Some("gen1_5")),
                (450, Some("gen1_450")),
                (999, Some("gen1_999")),
            ],
        )
        .await;
    let (plan, result) = run_one_task(&fixture, vec![gen1], ByReferenceJoinStrategy::Auto).await;
    let stats = result.stats();
    assert_eq!(stats.index_fragments, 1);
    assert_eq!(stats.index_segments, 1);
    assert_eq!(stats.index_covered_rows, 400);
    assert_eq!(stats.index_hits, 2);
    assert_eq!(stats.scanned_rows, 60);
    assert_eq!(stats.deleted_rows, 2);

    let outcome = commit_compaction_by_reference(fixture.base().await, plan, vec![result])
        .await
        .unwrap();
    assert!(matches!(outcome, CompactByReferenceOutcome::Committed(_)));
    let expected: Vec<(i32, Option<String>)> = (1..=460)
        .filter(|id| *id != 5)
        .chain([5, 999])
        .map(|id| {
            let prefix = if [3, 5, 450, 999].contains(&id) {
                "gen1"
            } else {
                "base"
            };
            (id, Some(format!("{prefix}_{id}")))
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(fixture.rows().await, expected);
}

#[tokio::test]
async fn test_a_dense_batch_scans_the_key_column() {
    let fixture = Fixture::new(&(1..=20).collect::<Vec<_>>()).await;
    index_ids(&fixture).await;
    fixture
        .append_unindexed(&(21..=2_020).collect::<Vec<_>>())
        .await;
    // 14 keys cost less to look up than the whole split costs to scan, so the
    // task loads the index, but more than the 20 rows the index covers.
    let values: Vec<(i32, String)> = (2..=14)
        .chain([5_000])
        .map(|id| (id, format!("gen1_{id}")))
        .collect();
    let rows: Vec<(i32, Option<&str>)> = values
        .iter()
        .map(|(id, value)| (*id, Some(value.as_str())))
        .collect();
    let gen1 = fixture.sstable(1, &rows).await;
    let (_, result) = run_one_task(&fixture, vec![gen1], ByReferenceJoinStrategy::Auto).await;
    let stats = result.stats();
    assert_eq!(stats.index_fragments, 0);
    assert_eq!(stats.index_covered_rows, 20);
    assert_eq!(stats.scanned_rows, 2_020);
    assert_eq!(stats.deleted_rows, 13);
}

/// The sparse batch's task and the rows after its commit, joined through the
/// key index when `indexed`, by a scan otherwise.
async fn sparse_batch(indexed: bool) -> (ByReferenceTaskResult, Vec<(i32, Option<String>)>) {
    let join_strategy = if indexed {
        ByReferenceJoinStrategy::Probe
    } else {
        ByReferenceJoinStrategy::Scan
    };
    let fixture = Fixture::new(&(1..=200).collect::<Vec<_>>()).await;
    if indexed {
        index_ids(&fixture).await;
    }
    let mut base = (*fixture.base().await).clone();
    base.delete("id = 5 OR id = 7").await.unwrap();
    base.append(
        RecordBatchIterator::new(
            vec![Ok(base_batch(&(201..=260).collect::<Vec<_>>(), "base"))],
            base_schema(),
        ),
        None,
    )
    .await
    .unwrap();
    let gen1 = fixture
        .sstable(
            1,
            &[
                (1, Some("gen1_1")),
                (5, Some("gen1_5")),
                (7, None),
                (120, Some("gen1_120")),
                (200, None),
                (250, Some("gen1_250")),
                (999, Some("gen1_999")),
            ],
        )
        .await;
    let (plan, result) = run_one_task(&fixture, vec![gen1], join_strategy).await;
    let outcome = commit_compaction_by_reference(fixture.base().await, plan, vec![result.clone()])
        .await
        .unwrap();
    assert!(matches!(outcome, CompactByReferenceOutcome::Committed(_)));
    (result, fixture.rows().await)
}

#[tokio::test]
async fn test_the_index_and_the_scan_replace_the_same_rows() {
    let (probed, probed_rows) = sparse_batch(true).await;
    let (scanned, scanned_rows) = sparse_batch(false).await;
    assert_eq!(probed.stats().index_fragments, 1);
    assert_eq!(scanned.stats().index_fragments, 0);
    assert_eq!(probed.deleted_rows, scanned.deleted_rows);
    assert_eq!(probed.stats().deleted_rows, 4);
    assert_eq!(probed_rows, scanned_rows);
}

/// The last two cases scale measured joins over 16 segments down, keeping
/// keys x segments against covered rows x (16 + key bytes): with 100K keys
/// over 195M rows the lookup was faster, and with 9.06M keys over 159M rows
/// it took 5.8-8.2 times the scan.
#[rstest::rstest]
#[case::one_segment_sparse(100, 4, 1, 10_000, true)]
#[case::one_segment_dense(100, 4, 1, 4_000, false)]
#[case::four_segments_sparse(100, 4, 4, 50_000, true)]
#[case::many_segments(100, 4, 64, 50_000, false)]
#[case::round_at_100k_keys(100, 19, 16, 195_000, true)]
#[case::round_at_9m_keys(1_000, 19, 16, 17_500, false)]
#[tokio::test]
async fn test_the_index_probe_pays_by_keys_segments_and_covered_rows(
    #[case] key_count: u32,
    #[case] key_bytes: usize,
    #[case] segments: u64,
    #[case] covered_rows: u64,
    #[case] pays: bool,
) {
    let fixture = Fixture::new(&[1]).await;
    let base = fixture.base().await;
    let id = base.schema().field("id").unwrap().id;
    let mut keys = BatchKeys::new(&base, &[id]).unwrap();
    for key in 0..key_count {
        let mut bytes = vec![0u8; key_bytes];
        bytes[..4].copy_from_slice(&key.to_be_bytes());
        keys.keys.insert(bytes.into(), 0);
    }
    assert_eq!(index_probe_pays(&keys, segments, covered_rows), pays);
}

/// A table at `{dir}/table` whose MemWAL root is the base registered at
/// `{dir}/memwal`, so every MemWAL file must resolve through that base.
struct StorageBaseFixture {
    dir: tempfile::TempDir,
    shard_id: Uuid,
}

impl StorageBaseFixture {
    async fn new(base_ids: &[i32]) -> Self {
        let fixture = Self {
            dir: tempfile::tempdir().unwrap(),
            shard_id: Uuid::new_v4(),
        };
        let table = Arc::new(write(&fixture.table_uri(), base_batch(base_ids, "base"), None).await);
        let wal_base = BasePath::new(0, fixture.mem_wal_uri(), Some("wal".to_string()), true);
        let mut table = table.add_bases(vec![wal_base], None).await.unwrap();
        table
            .initialize_mem_wal()
            .storage_base("wal")
            .execute()
            .await
            .unwrap();
        fixture
    }

    fn table_uri(&self) -> String {
        format!("{}/table", self.dir.path().display())
    }

    fn mem_wal_uri(&self) -> String {
        format!("{}/memwal", self.dir.path().display())
    }

    async fn base(&self) -> Arc<Dataset> {
        Arc::new(Dataset::open(&self.table_uri()).await.unwrap())
    }

    async fn location(&self) -> MemWalLocation {
        self.base().await.mem_wal_location().await.unwrap().unwrap()
    }

    async fn sstable(&self, generation: u64, rows: &[(i32, Option<&str>)]) -> SsTable {
        flush(&*self.base().await, self.shard_id, generation, ops(rows)).await
    }

    fn writer_config(&self) -> ShardWriterConfig {
        ShardWriterConfig::new(self.shard_id)
            .with_durable_write(true)
            .with_max_wal_flush_interval(Duration::from_millis(5))
    }

    /// Every file under `{dir}/{subdir}`, relative to it.
    fn files(&self, subdir: &str) -> Vec<String> {
        fn walk(dir: &std::path::Path, root: &std::path::Path, files: &mut Vec<String>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, root, files);
                } else {
                    let relative = path.strip_prefix(root).unwrap();
                    files.push(relative.to_string_lossy().into_owned());
                }
            }
        }
        let root = self.dir.path().join(subdir);
        let mut files = Vec::new();
        walk(&root, &root, &mut files);
        files.sort();
        files
    }

    /// The newest row per key across the table and its flushed SSTables.
    async fn lsm_rows(&self, filter: Option<&str>) -> Vec<(i32, Option<String>)> {
        let mut scanner = LsmScanner::latest(self.base().await).await.unwrap();
        if let Some(filter) = filter {
            scanner = scanner.filter(filter).unwrap();
        }
        id_name_rows(&scanner.try_into_batch().await.unwrap())
    }
}

fn id_name_rows(batch: &RecordBatch) -> Vec<(i32, Option<String>)> {
    let ids = batch["id"].as_primitive::<Int32Type>();
    let names = batch["name"].as_string::<i32>();
    let mut rows: Vec<_> = (0..batch.num_rows())
        .map(|i| {
            (
                ids.value(i),
                names.is_valid(i).then(|| names.value(i).to_string()),
            )
        })
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn test_storage_base_holds_the_wal_and_serves_reads() {
    let fixture = StorageBaseFixture::new(&[1, 2, 3]).await;
    let location = fixture.location().await;
    assert!(location.base_id().is_some());
    assert_eq!(location.root_uri(), fixture.mem_wal_uri());

    let base = fixture.base().await;
    let writer = base
        .mem_wal_writer(fixture.shard_id, fixture.writer_config())
        .await
        .unwrap();
    writer.put(vec![base_batch(&[2, 7], "wal")]).await.unwrap();

    // An independent reader given only the location finds the WAL and the
    // shard manifest the writer keeps on the storage base.
    let tailer = WalTailer::new(
        location.object_store().clone(),
        location.root_path().clone(),
        location.dir_id(),
        fixture.shard_id,
    );
    let entry = tailer.read_entry(1).await.unwrap().unwrap();
    assert_eq!(entry.batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    let manifests = ShardManifestStore::new(
        location.object_store().clone(),
        location.root_path(),
        location.dir_id(),
        fixture.shard_id,
        2,
    );
    assert!(manifests.latest().await.unwrap().is_some());

    let fence = writer.force_freeze_active().await.unwrap();
    assert_eq!(fence.frozen_generation(), Some(1));
    fence.wait().await.unwrap();
    writer.close().await.unwrap();

    assert_eq!(
        fixture.lsm_rows(None).await,
        named(&[(1, "base_1"), (2, "wal_2"), (3, "base_3"), (7, "wal_7")])
    );
    assert_eq!(
        fixture.lsm_rows(Some("id = 7")).await,
        named(&[(7, "wal_7")])
    );

    let mem_wal_dir = format!("_{}_mem_wal/{}/", location.dir_id(), fixture.shard_id);
    let mem_wal_files = fixture.files("memwal");
    for part in ["/wal/", "/manifest/", "_gen_1/"] {
        assert!(
            mem_wal_files
                .iter()
                .any(|file| file.starts_with(&mem_wal_dir) && file.contains(part)),
            "no {part} file in {mem_wal_files:?}"
        );
    }
    let table_files = fixture.files("table");
    assert!(
        !table_files.iter().any(|file| file.contains("_mem_wal")),
        "{table_files:?}"
    );
}

#[tokio::test]
async fn test_merge_insert_compaction_reads_sstables_from_the_storage_base() {
    let fixture = StorageBaseFixture::new(&[1, 2, 3]).await;
    let gen1 = fixture
        .sstable(1, &[(2, Some("gen1_2")), (8, Some("gen1_8"))])
        .await;
    let location = fixture.location().await;
    let mut builder = DatasetBuilder::from_uri(location.sstable_uri(&fixture.shard_id, &gen1.path));
    if let Some(params) = location.store_params() {
        builder = builder.with_store_params(params.clone());
    }
    let sstable = builder.load().await.unwrap();
    let mut scanner = sstable.scan();
    scanner.project(&["id", "name"]).unwrap();
    let rows = scanner.try_into_batch().await.unwrap();

    MergeInsertBuilder::try_new(fixture.base().await, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .mark_sstables_as_compacted(
            location.dir_id().to_string(),
            vec![CompactedSsTable::new(fixture.shard_id, 1)],
        )
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(RecordBatch::try_new(
                base_schema(),
                rows.columns().to_vec(),
            )
            .unwrap())],
            base_schema(),
        )))
        .await
        .unwrap();

    // The merged rows land in the table's own storage.
    let reopened = fixture.base().await;
    assert!(
        reopened
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.files)
            .all(|file| file.base_id.is_none())
    );
    let expected = named(&[(1, "base_1"), (2, "gen1_2"), (3, "base_3"), (8, "gen1_8")]);
    let batch = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(id_name_rows(&batch), expected);
    assert_eq!(fixture.lsm_rows(None).await, expected);
}

/// Recorded sizes let the tasks resolve the batch; unmeasured SSTables are
/// resolved by the plan.
#[rstest::rstest]
#[case::committer(false)]
#[case::tasks(true)]
#[tokio::test]
async fn test_compaction_by_reference_adopts_from_the_storage_base(#[case] recorded: bool) {
    let fixture = StorageBaseFixture::new(&[1, 2, 3]).await;
    let rows = [(2, Some("gen1_2")), (3, None), (8, Some("gen1_8"))];
    let gen1 = if recorded {
        flush_recorded(&*fixture.base().await, fixture.shard_id, 1, ops(&rows)).await
    } else {
        fixture.sstable(1, &rows).await
    };
    let location = fixture.location().await;
    let outcome = CompactSsTablesByReference::new(
        fixture.base().await,
        location.dir_id(),
        fixture.shard_id,
        vec![gen1],
    )
    .execute()
    .await
    .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    let expected_work = if recorded {
        ByReferenceCommitWork::Tasks
    } else {
        ByReferenceCommitWork::Committer
    };
    assert_eq!(stats.commit_work, expected_work);

    let base = fixture.base().await;
    let adopted: Vec<_> = base
        .manifest()
        .base_paths
        .values()
        .filter(|base| is_mem_wal_base(base))
        .collect();
    let [adopted] = adopted.as_slice() else {
        panic!("{adopted:?}");
    };
    assert!(
        adopted.path.starts_with(&format!(
            "{}/_{}_mem_wal/",
            fixture.mem_wal_uri(),
            location.dir_id()
        )),
        "{adopted:?}"
    );
    let expected = named(&[(1, "base_1"), (2, "gen1_2"), (8, "gen1_8")]);
    let batch = base.scan().try_into_batch().await.unwrap();
    assert_eq!(id_name_rows(&batch), expected);

    // Cleanup reclaims nothing on the storage base, and the adopted rows still read.
    let mem_wal_files = fixture.files("memwal");
    cleanup_old_versions(
        &base,
        CleanupPolicyBuilder::default()
            .before_timestamp(Utc::now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(fixture.files("memwal"), mem_wal_files);
    let batch = fixture.base().await.scan().try_into_batch().await.unwrap();
    assert_eq!(id_name_rows(&batch), expected);
}

#[tokio::test]
async fn test_takeover_replays_the_wal_from_the_storage_base() {
    let fixture = StorageBaseFixture::new(&[1]).await;
    let base = fixture.base().await;
    let first = base
        .mem_wal_writer(fixture.shard_id, fixture.writer_config())
        .await
        .unwrap();
    first.put(vec![base_batch(&[4, 5], "first")]).await.unwrap();

    // The successor claims the shard through the storage base, fencing the
    // first writer, and recovers its rows from the WAL there.
    let second = base
        .mem_wal_writer(fixture.shard_id, fixture.writer_config())
        .await
        .unwrap();
    assert!(second.epoch() > first.epoch());
    let error = first.check_fenced().await.unwrap_err();
    assert!(error.to_string().contains("Writer fenced"), "{error}");

    second.put(vec![base_batch(&[5], "second")]).await.unwrap();
    let fence = second.force_freeze_active().await.unwrap();
    fence.wait().await.unwrap();
    second.close().await.unwrap();

    assert_eq!(
        fixture.lsm_rows(None).await,
        named(&[(1, "base_1"), (4, "first_4"), (5, "second_5")])
    );
}

/// A base of four 50-row fragments with an indexed key column, row 5 deleted,
/// an overlay on fragment 1 that rewrites the names of keys 60 and 71, and an
/// appended fragment (201-250) that no index segment covers. Generation 1 puts
/// keys in indexed fragments, the overlaid key 60, a key of the unindexed
/// fragment and a new key, and tombstones a live and a deleted key.
/// Generation 1 of the overlaid fixture: upserts in an indexed, an overlaid
/// and an unindexed fragment, deletes of a live and an already deleted row,
/// and a new key.
const OVERLAID_GEN1: &[(i32, Option<&str>)] = &[
    (3, Some("gen1_3")),
    (5, None),
    (60, Some("gen1_60")),
    (120, Some("gen1_120")),
    (150, None),
    (230, Some("gen1_230")),
    (999, Some("gen1_999")),
];

async fn overlaid_fixture() -> (Fixture, SsTable) {
    let fixture = overlaid_base().await;
    let gen1 = fixture.sstable(1, OVERLAID_GEN1).await;
    (fixture, gen1)
}

/// A base of four indexed fragments of 50 rows, with a deleted row and an
/// overlay on fragment 1, and a fifth fragment no index covers.
async fn overlaid_base() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", dir.path().to_str().unwrap());
    let params = WriteParams {
        max_rows_per_file: 50,
        ..Default::default()
    };
    let ids: Vec<i32> = (1..=200).collect();
    let mut base = write(&base_uri, base_batch(&ids, "base"), Some(params)).await;
    base.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    base.delete("id = 5").await.unwrap();
    let base = Arc::new(base);
    let fragment = base.get_fragment(1).unwrap();
    let mut writer = fragment
        .write_overlay(&base.schema().project(&["name"]).unwrap())
        .await
        .unwrap();
    let overlay = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new("name", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![
                u64::from(RowAddress::new_from_parts(1, 9)),
                u64::from(RowAddress::new_from_parts(1, 20)),
            ])),
            Arc::new(StringArray::from(vec!["overlay_60", "overlay_71"])),
        ],
    )
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let mut base = Dataset::commit(
        WriteDestination::Dataset(base.clone()),
        Operation::DataOverlay {
            groups: vec![group],
        },
        Some(base.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    base.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let fixture = Fixture {
        _dir: dir,
        base_uri,
        dir_id,
        shard_id: Uuid::new_v4(),
    };
    fixture
        .append_unindexed(&(201..=250).collect::<Vec<_>>())
        .await;
    fixture
}

/// Join and commit the overlaid fixture's batch with `strategy`, returning the
/// task's result and the rows after the commit.
async fn overlaid_batch(
    strategy: ByReferenceJoinStrategy,
) -> (ByReferenceTaskResult, Vec<(i32, Option<String>)>) {
    let (fixture, gen1) = overlaid_fixture().await;
    let plan = plan_for(&fixture, fixture.base().await, vec![gen1])
        .split_rows(1 << 20)
        .join_strategy(strategy)
        .plan()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(plan.tasks().len(), 1);
    // The strategy crosses processes with the task.
    let task: ByReferenceCompactionTask =
        serde_json::from_str(&serde_json::to_string(&plan.tasks()[0]).unwrap()).unwrap();
    let worker = Dataset::open(&fixture.base_uri).await.unwrap();
    let result = task.execute(&worker).await.unwrap();
    assert_eq!(result.stats().join_strategy, strategy);
    let outcome = commit_compaction_by_reference(fixture.base().await, plan, vec![result.clone()])
        .await
        .unwrap();
    assert!(matches!(outcome, CompactByReferenceOutcome::Committed(_)));
    (result, fixture.rows().await)
}

#[tokio::test]
async fn test_probe_and_scan_strategies_replace_the_same_rows() {
    let (probed, probed_rows) = overlaid_batch(ByReferenceJoinStrategy::Probe).await;
    let (scanned, scanned_rows) = overlaid_batch(ByReferenceJoinStrategy::Scan).await;
    // The probe answers the four indexed fragments, the overlaid one included,
    // and scans the appended one.
    assert_eq!(probed.stats().index_fragments, 4);
    assert_eq!(probed.stats().scanned_rows, 50);
    assert_eq!(scanned.stats().index_fragments, 0);
    assert_eq!(scanned.stats().scanned_rows, 249);
    let expected: RoaringTreemap = [(0, 2), (1, 9), (2, 19), (2, 49), (4, 29)]
        .into_iter()
        .map(|(fragment, offset)| u64::from(RowAddress::new_from_parts(fragment, offset)))
        .collect();
    assert_eq!(probed.deleted_rows, expected);
    assert_eq!(scanned.deleted_rows, expected);
    assert_eq!(probed_rows, scanned_rows);
    let expected_rows: Vec<(i32, Option<String>)> = (1..=250)
        .filter(|id| ![3, 5, 60, 120, 150, 230].contains(id))
        .map(|id| {
            let name = match id {
                71 => "overlay_71".to_string(),
                201..=250 => format!("late_{id}"),
                _ => format!("base_{id}"),
            };
            (id, Some(name))
        })
        .chain(
            [3, 60, 120, 230, 999]
                .into_iter()
                .map(|id| (id, Some(format!("gen1_{id}")))),
        )
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(probed_rows, expected_rows);
}

#[tokio::test]
async fn test_join_strategy_overrides_the_cost_model() {
    let fixture = Fixture::new(&(1..=20).collect::<Vec<_>>()).await;
    index_ids(&fixture).await;
    fixture
        .append_unindexed(&(21..=40).collect::<Vec<_>>())
        .await;
    // 14 keys: the cost model scans the 20 indexed rows rather than look the
    // keys up.
    let rows: Vec<(i32, Option<String>)> = (2..=14)
        .chain([50])
        .map(|id| (id, Some(format!("gen1_{id}"))))
        .collect();
    let rows: Vec<(i32, Option<&str>)> = rows
        .iter()
        .map(|(id, value)| (*id, value.as_deref()))
        .collect();
    let gen1 = fixture.sstable(1, &rows).await;
    let mut deleted = Vec::new();
    for (strategy, index_fragments, scanned_rows) in [
        (ByReferenceJoinStrategy::Auto, 0, 40),
        (ByReferenceJoinStrategy::Probe, 1, 20),
        (ByReferenceJoinStrategy::Scan, 0, 40),
    ] {
        let plan = plan_for(&fixture, fixture.base().await, vec![gen1.clone()])
            .split_rows(1 << 20)
            .join_strategy(strategy)
            .plan()
            .await
            .unwrap()
            .unwrap();
        let worker = Dataset::open(&fixture.base_uri).await.unwrap();
        let result = plan.tasks()[0].execute(&worker).await.unwrap();
        assert_eq!(
            result.stats().index_fragments,
            index_fragments,
            "{strategy:?}"
        );
        assert_eq!(result.stats().scanned_rows, scanned_rows, "{strategy:?}");
        deleted.push(result.deleted_rows);
    }
    assert_eq!(deleted[0].len(), 13);
    assert!(deleted.iter().all(|rows| *rows == deleted[0]));
}

/// Run every task of `plan` on a fresh handle, the plan, tasks and results
/// crossing processes as JSON.
async fn run_as_json(
    fixture: &Fixture,
    plan: &ByReferenceCompactionPlan,
) -> Vec<ByReferenceTaskResult> {
    let plan: ByReferenceCompactionPlan =
        serde_json::from_str(&serde_json::to_string(plan).unwrap()).unwrap();
    let worker = Dataset::open(&fixture.base_uri).await.unwrap();
    let mut results = Vec::new();
    for task in plan.tasks() {
        let task: ByReferenceCompactionTask =
            serde_json::from_str(&serde_json::to_string(task).unwrap()).unwrap();
        let result = task.execute(&worker).await.unwrap();
        results.push(serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap());
    }
    results
}

fn committed(outcome: CompactByReferenceOutcome) -> CompactByReferenceStats {
    match outcome {
        CompactByReferenceOutcome::Committed(stats) => *stats,
        outcome => panic!("expected a commit, got {outcome:?}"),
    }
}

async fn plan_shard(
    fixture: &Fixture,
    shard_id: Uuid,
    sstables: Vec<SsTable>,
    commit_work: ByReferenceCommitWork,
) -> ByReferenceCompactionPlan {
    CompactSsTablesByReference::new(fixture.base().await, &fixture.dir_id, shard_id, sstables)
        .split_rows(30)
        .commit_work(commit_work)
        .plan()
        .await
        .unwrap()
        .unwrap()
}

/// Plan, run and commit `sstables` of `shard_id` as a coordinator does,
/// registering the bases after the tasks ran.
async fn compact_with(
    fixture: &Fixture,
    shard_id: Uuid,
    sstables: Vec<SsTable>,
    commit_work: ByReferenceCommitWork,
) -> CompactByReferenceStats {
    let plan = plan_shard(fixture, shard_id, sstables, commit_work).await;
    let results = run_as_json(fixture, &plan).await;
    plan.register_bases(fixture.base().await.as_ref())
        .await
        .unwrap();
    committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    )
}

/// The ids a filtered scan returns, sorted.
async fn filtered_ids(base: &Dataset, filter: &str) -> Vec<i32> {
    let mut scan = base.scan();
    scan.filter(filter).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort();
    ids
}

/// Every lookup of an id in `ids` or a name in `names` returns the rows of
/// `rows` holding it.
async fn assert_lookups(
    base: &Dataset,
    rows: &[(i32, Option<String>)],
    ids: &[i32],
    names: &[String],
) {
    for id in ids {
        let expected: Vec<i32> = rows.iter().map(|(i, _)| *i).filter(|i| i == id).collect();
        assert_eq!(filtered_ids(base, &format!("id = {id}")).await, expected);
    }
    for name in names {
        let expected: Vec<i32> = rows
            .iter()
            .filter(|(_, n)| n.as_deref() == Some(name.as_str()))
            .map(|(i, _)| *i)
            .collect();
        assert_eq!(
            filtered_ids(base, &format!("name = '{name}'")).await,
            expected,
            "{name}"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Batch {
    InsertsOnly,
    UpsertsAndTombstones,
    SupersededByANewerGeneration,
    OverlaidAndUnindexed,
    RemovesABaseFragment,
    SsTableWithItsOwnDeletions,
}

/// The base and the generations of `batch`: four fragments of 25 rows with
/// `name` indexed and maintained, or the overlaid base.
async fn equivalence_case(batch: Batch) -> (Fixture, Vec<Vec<(i32, Option<&'static str>)>>) {
    let generations: Vec<Vec<(i32, Option<&'static str>)>> = match batch {
        Batch::InsertsOnly => vec![
            vec![(101, Some("gen1_101")), (102, Some("gen1_102"))],
            vec![(103, Some("gen2_103"))],
        ],
        Batch::UpsertsAndTombstones => vec![vec![
            (2, Some("gen1_2")),
            (50, None),
            (99, Some("gen1_99")),
            (150, Some("gen1_150")),
            (151, None),
        ]],
        Batch::SupersededByANewerGeneration => vec![
            vec![
                (1, Some("gen1_1")),
                (2, Some("gen1_2")),
                (3, None),
                (106, Some("gen1_106")),
            ],
            vec![(2, Some("gen2_2")), (106, None), (107, Some("gen2_107"))],
            vec![(1, None), (107, Some("gen3_107"))],
        ],
        Batch::OverlaidAndUnindexed => vec![OVERLAID_GEN1.to_vec()],
        Batch::RemovesABaseFragment => {
            vec![vec![(201, None), (202, None), (5, Some("gen1_5"))]]
        }
        // The flush hides the older row of key 2 with the SSTable's own
        // deletion vector.
        Batch::SsTableWithItsOwnDeletions => {
            vec![vec![(2, Some("gen1_2a")), (7, None), (2, Some("gen1_2b"))]]
        }
    };
    if matches!(batch, Batch::OverlaidAndUnindexed) {
        return (overlaid_base().await, generations);
    }
    let params = WriteParams {
        max_rows_per_file: 25,
        ..Default::default()
    };
    let fixture = Fixture::new_with(&(1..=100).collect::<Vec<_>>(), Some(params)).await;
    fixture.index_names().await;
    if matches!(batch, Batch::RemovesABaseFragment) {
        let mut late = fixture.append_unindexed(&[201, 202]).await;
        late.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    (fixture, generations)
}

/// `before` with each generation's puts and deletes applied in order.
fn expected_rows(
    before: &[(i32, Option<String>)],
    generations: &[Vec<(i32, Option<&str>)>],
) -> Vec<(i32, Option<String>)> {
    let mut rows: BTreeMap<i32, Option<String>> = before.iter().cloned().collect();
    for (id, name) in generations.iter().flatten() {
        match name {
            Some(name) => rows.insert(*id, Some(name.to_string())),
            None => rows.remove(id),
        };
    }
    rows.into_iter().collect()
}

/// Every adopted segment that names a base is the SSTable's own: its files
/// lie under the generation it names, none under the table's `_indices/`.
async fn assert_referenced_where_written(base: &Dataset) -> usize {
    let mut referenced = 0;
    for segment in base.load_indices().await.unwrap().iter() {
        let Some(base_id) = segment.base_id else {
            continue;
        };
        let generation = &base.manifest().base_paths[&base_id];
        assert!(is_mem_wal_base(generation), "{generation:?}");
        assert!(generation.is_dataset_root, "{generation:?}");
        let uuid = segment.uuid.to_string();
        let own = std::path::Path::new(&generation.path)
            .join("_indices")
            .join(&uuid);
        assert!(own.is_dir(), "{own:?}");
        let copied = std::path::Path::new(base.uri())
            .join("_indices")
            .join(&uuid);
        assert!(!copied.exists(), "{copied:?}");
        referenced += 1;
    }
    referenced
}

/// The tasks' pass adopts, deletes and indexes exactly what the committer's
/// pass does.
#[rstest::rstest]
#[case::inserts_only(Batch::InsertsOnly)]
#[case::upserts_and_tombstones(Batch::UpsertsAndTombstones)]
#[case::superseded_by_a_newer_generation(Batch::SupersededByANewerGeneration)]
#[case::overlaid_and_unindexed(Batch::OverlaidAndUnindexed)]
#[case::removes_a_base_fragment(Batch::RemovesABaseFragment)]
#[case::sstable_with_its_own_deletions(Batch::SsTableWithItsOwnDeletions)]
#[tokio::test]
async fn test_tasks_match_the_committer(#[case] batch: Batch) {
    let mut outcomes = Vec::new();
    for commit_work in [
        ByReferenceCommitWork::Committer,
        ByReferenceCommitWork::Tasks,
    ] {
        let (fixture, generations) = equivalence_case(batch).await;
        let before = fixture.rows().await;
        let last_fragment = fixture.base().await.manifest().fragments.last().unwrap().id;
        let mut sstables = Vec::new();
        for (index, rows) in generations.iter().enumerate() {
            sstables.push(fixture.recorded_sstable(index as u64 + 1, rows).await);
        }
        let stats = compact_with(&fixture, fixture.shard_id, sstables, commit_work).await;
        assert_eq!(stats.commit_work, commit_work);
        assert!(!stats.committer_fallback);
        assert!(!stats.bases_registered_in_commit);
        assert_eq!(stats.attempts, 1);
        let base = fixture.base().await;
        let rows = fixture.rows().await;
        assert_eq!(rows, expected_rows(&before, &generations), "{batch:?}");
        let adopted = base
            .manifest()
            .fragments
            .iter()
            .filter(|fragment| fragment.files[0].base_id.is_some())
            .count();
        assert_eq!(adopted, stats.adopted_fragments);
        let mut names: Vec<String> = before
            .iter()
            .chain(&rows)
            .filter_map(|(_, name)| name.clone())
            .chain(
                generations
                    .iter()
                    .flatten()
                    .filter_map(|(_, n)| n.map(String::from)),
            )
            .collect();
        names.sort();
        names.dedup();
        let ids: Vec<i32> = before.iter().chain(&rows).map(|(id, _)| *id).collect();
        assert_lookups(&base, &rows, &ids, &names).await;
        if matches!(batch, Batch::RemovesABaseFragment) {
            // Every row of the appended fragment is deleted: it is removed.
            assert!(
                base.manifest()
                    .fragments
                    .iter()
                    .all(|fragment| fragment.id != last_fragment)
            );
        }
        if commit_work == ByReferenceCommitWork::Tasks && stats.adopted_index_segments > 0 {
            // Referenced unchanged where the SSTable wrote them, reading the
            // SSTable's fragment id as the adopted fragment's through aliases.
            assert_eq!(
                assert_referenced_where_written(&base).await,
                stats.adopted_index_segments
            );
            assert_eq!(
                stats.referenced_index_segments,
                stats.adopted_index_segments
            );
            assert_eq!(stats.written_index_segments, 0);
            assert_eq!(
                stats.aliased_index_segments, stats.adopted_index_segments,
                "{batch:?}"
            );
        }
        outcomes.push((
            rows,
            base.count_rows(None).await.unwrap(),
            (
                stats.compacted_generation,
                stats.batch_keys,
                stats.adopted_fragments,
                stats.adopted_rows,
                stats.deleted_base_rows,
                stats.deleted_sstable_rows,
                stats.adopted_index_segments,
            ),
        ));
    }
    assert_eq!(outcomes[0], outcomes[1]);
}

/// Several shards' batches compacted into one base give the same table with
/// either path.
#[tokio::test]
async fn test_tasks_match_the_committer_across_shards() {
    let mut outcomes = Vec::new();
    for commit_work in [
        ByReferenceCommitWork::Committer,
        ByReferenceCommitWork::Tasks,
    ] {
        let params = WriteParams {
            max_rows_per_file: 25,
            ..Default::default()
        };
        let fixture = Fixture::new_with(&(1..=100).collect::<Vec<_>>(), Some(params)).await;
        fixture.index_names().await;
        let base = fixture.base().await;
        let mut passes = Vec::new();
        for (index, shard) in [fixture.shard_id, Uuid::new_v4(), Uuid::new_v4()]
            .into_iter()
            .enumerate()
        {
            let first = index as i32 * 30;
            let named: Vec<(i32, Option<String>)> = (first + 1..=first + 3)
                .map(|id| (id, Some(format!("s{index}_{id}"))))
                .chain([
                    (first + 10, None),
                    (200 + first, Some(format!("s{index}_new"))),
                ])
                .collect();
            let rows: Vec<(i32, Option<&str>)> = named
                .iter()
                .map(|(id, name)| (*id, name.as_deref()))
                .collect();
            passes.push((shard, flush_recorded(&base, shard, 1, ops(&rows)).await));
        }
        for (shard, sstable) in passes {
            let stats = compact_with(&fixture, shard, vec![sstable], commit_work).await;
            assert_eq!(stats.commit_work, commit_work);
            assert_eq!(stats.attempts, 1);
        }
        let rows = fixture.rows().await;
        assert_eq!(rows.len(), 100 - 3 + 3);
        let names: Vec<String> = rows.iter().filter_map(|(_, name)| name.clone()).collect();
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        assert_lookups(fixture.base().await.as_ref(), &rows, &ids, &names).await;
        outcomes.push(rows);
    }
    assert_eq!(outcomes[0], outcomes[1]);
}

#[tokio::test]
async fn test_tasks_match_the_committer_without_a_primary_key() {
    let mut outcomes = Vec::new();
    for commit_work in [
        ByReferenceCommitWork::Committer,
        ByReferenceCommitWork::Tasks,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", dir.path().to_str().unwrap());
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Int32,
            true,
        )]));
        let values = |values: &[i32]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(values.to_vec()))],
            )
            .unwrap()
        };
        let mut base = write(&base_uri, values(&[1, 2]), None).await;
        base.initialize_mem_wal().execute().await.unwrap();
        let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
        let shard_id = Uuid::new_v4();
        let gen1 = flush_recorded(&base, shard_id, 1, vec![Op::Put(values(&[2, 3]))]).await;
        let gen2 = flush_recorded(&base, shard_id, 2, vec![Op::Put(values(&[4]))]).await;
        let stats = committed(
            CompactSsTablesByReference::new(Arc::new(base), dir_id, shard_id, vec![gen1, gen2])
                .commit_work(commit_work)
                .execute()
                .await
                .unwrap(),
        );
        assert_eq!(stats.commit_work, commit_work);
        assert_eq!((stats.adopted_rows, stats.deleted_base_rows), (3, 0));
        let batch = Dataset::open(&base_uri)
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        let mut values = batch["v"].as_primitive::<Int32Type>().values().to_vec();
        values.sort();
        outcomes.push(values);
    }
    assert_eq!(outcomes[0], vec![1, 2, 2, 3, 4]);
    assert_eq!(outcomes[0], outcomes[1]);
}

/// Two shards' passes delete rows of one base fragment. The pass committing
/// second, whose bases were registered while its tasks ran and after another
/// pass committed, rebases: Lance merges its deletion vector with the other
/// pass's, and nothing is joined or written again.
#[tokio::test]
async fn test_concurrent_passes_merge_deletions_in_one_fragment() {
    let fixture = Fixture::new(&(1..=10).collect::<Vec<_>>()).await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let gen_a = flush_recorded(
        &base,
        fixture.shard_id,
        1,
        ops(&[(2, Some("a_2")), (3, Some("a_3"))]),
    )
    .await;
    let gen_b = flush_recorded(&base, other, 1, ops(&[(7, Some("b_7")), (8, None)])).await;
    let tasks = ByReferenceCommitWork::Tasks;
    let plan_a = plan_shard(&fixture, fixture.shard_id, vec![gen_a], tasks).await;
    let plan_b = plan_shard(&fixture, other, vec![gen_b], tasks).await;
    let results_a = run_as_json(&fixture, &plan_a).await;
    let results_b = run_as_json(&fixture, &plan_b).await;
    plan_a
        .register_bases(fixture.base().await.as_ref())
        .await
        .unwrap();
    // B's caller leaves its bases to the commit.
    let stats_b = committed(
        commit_compaction_by_reference(fixture.base().await, plan_b, results_b)
            .await
            .unwrap(),
    );
    let stats_a = committed(
        commit_compaction_by_reference(fixture.base().await, plan_a, results_a)
            .await
            .unwrap(),
    );
    assert!(stats_b.bases_registered_in_commit);
    assert!(!stats_a.bases_registered_in_commit);
    for stats in [&stats_a, &stats_b] {
        assert_eq!(stats.attempts, 1);
        assert!(!stats.committer_fallback);
        assert_eq!(stats.deleted_base_rows, 2);
    }
    assert_eq!(
        fixture.rows().await,
        named(&[
            (1, "base_1"),
            (2, "a_2"),
            (3, "a_3"),
            (4, "base_4"),
            (5, "base_5"),
            (6, "base_6"),
            (7, "b_7"),
            (9, "base_9"),
            (10, "base_10"),
        ])
    );
    let base = fixture.base().await;
    let deleted = base
        .get_fragment(0)
        .unwrap()
        .get_deletion_vector()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(deleted.len(), 4);
}

/// A pass that deletes a row a concurrent pass replaced is a retryable
/// conflict; planned again, it replaces the newer row.
#[tokio::test]
async fn test_a_concurrent_pass_over_the_same_row_is_a_retryable_conflict() {
    let fixture = Fixture::new(&[1, 2, 3]).await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let gen_a = flush_recorded(&base, fixture.shard_id, 1, ops(&[(2, Some("a_2"))])).await;
    let gen_b = flush_recorded(&base, other, 1, ops(&[(2, Some("b_2"))])).await;
    let tasks = ByReferenceCommitWork::Tasks;
    let plan_a = plan_shard(&fixture, fixture.shard_id, vec![gen_a.clone()], tasks).await;
    let results_a = run_as_json(&fixture, &plan_a).await;
    compact_with(&fixture, other, vec![gen_b], tasks).await;

    let error = commit_compaction_by_reference(fixture.base().await, plan_a, results_a)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "b_2"), (3, "base_3")])
    );
    compact_with(&fixture, fixture.shard_id, vec![gen_a], tasks).await;
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "a_2"), (3, "base_3")])
    );
}

/// A base row a concurrent append adds after the tasks ran is joined by the
/// committer, which then writes the pass's deletion vectors itself.
#[tokio::test]
async fn test_a_retried_task_pass_falls_back_to_the_committer() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture
        .recorded_sstable(1, &[(1, Some("gen1_1")), (2, Some("gen1_2"))])
        .await;
    let tasks = ByReferenceCommitWork::Tasks;
    let plan = plan_shard(&fixture, fixture.shard_id, vec![gen1], tasks).await;
    let results = run_as_json(&fixture, &plan).await;
    let mut base = (*fixture.base().await).clone();
    base.append(
        RecordBatchIterator::new(vec![Ok(base_batch(&[2, 3], "late"))], base_schema()),
        None,
    )
    .await
    .unwrap();

    let stats = committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    );
    assert_eq!(stats.attempts, 2);
    assert!(stats.committer_fallback);
    // Only the appended fragment's vector is written again.
    assert_eq!(stats.rejoined_fragments, 1);
    assert_eq!(stats.dv_rewritten_fragments, 1);
    assert_eq!(stats.deleted_base_rows, 2);
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "gen1_1"), (2, "gen1_2"), (3, "late_3")])
    );
}

/// A failed task leaves the table as it was, and the pass, run again,
/// commits.
#[tokio::test]
async fn test_a_failed_task_commits_nothing() {
    let fixture = Fixture::new(&[1, 2, 3]).await;
    let gen1 = fixture
        .recorded_sstable(1, &[(2, Some("gen1_2")), (3, None)])
        .await;
    let tasks = ByReferenceCommitWork::Tasks;
    let plan = plan_shard(&fixture, fixture.shard_id, vec![gen1.clone()], tasks).await;
    let version = fixture.base().await.manifest().version;
    let mut task = plan.tasks()[0].clone();
    task.sstable_uris[0] = format!("{}/missing", fixture.base_uri);
    let worker = Dataset::open(&fixture.base_uri).await.unwrap();
    assert!(task.execute(&worker).await.is_err());
    assert_eq!(fixture.base().await.manifest().version, version);
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "base_2"), (3, "base_3")])
    );

    compact_with(&fixture, fixture.shard_id, vec![gen1], tasks).await;
    assert_eq!(fixture.rows().await, named(&[(1, "base_1"), (2, "gen1_2")]));
}

/// Paths of every file under `dir`, recursively.
fn files_under(dir: &std::path::Path) -> std::collections::BTreeSet<String> {
    let mut files = std::collections::BTreeSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            files.insert(path.to_string_lossy().to_string());
        }
    }
    files
}

/// A pass another compactor overtook is skipped, and cleanup removes the
/// deletion vectors its tasks wrote. The tasks stage the SSTable's segments
/// without writing any index file.
#[tokio::test]
async fn test_cleanup_removes_the_files_of_an_overtaken_pass() {
    let fixture = Fixture::new(&[1, 2, 3]).await;
    fixture.index_names().await;
    let gen1 = fixture
        .recorded_sstable(1, &[(2, Some("gen1_2")), (3, Some("gen1_3")), (9, None)])
        .await;
    let tasks = ByReferenceCommitWork::Tasks;
    let plan = plan_shard(&fixture, fixture.shard_id, vec![gen1.clone()], tasks).await;
    let root = std::path::PathBuf::from(&fixture.base_uri);
    let before = files_under(&root);
    let results = run_as_json(&fixture, &plan).await;
    let work = results[0].work.as_ref().unwrap();
    assert_eq!(work.updated_fragments.len(), 1);
    assert_eq!(work.sstables[0].segments.len(), 1);
    let written: Vec<String> = files_under(&root).difference(&before).cloned().collect();
    assert!(!written.is_empty());
    assert!(
        written.iter().all(|path| path.contains("/_deletions/")),
        "{written:?}"
    );

    compact_with(&fixture, fixture.shard_id, vec![gen1], tasks).await;
    let outcome = commit_compaction_by_reference(fixture.base().await, plan, results)
        .await
        .unwrap();
    assert!(
        matches!(
            outcome,
            CompactByReferenceOutcome::Skipped {
                compacted_generation: 1
            }
        ),
        "{outcome:?}"
    );
    fixture.clean().await;
    let remaining = files_under(&root);
    for path in &written {
        assert!(!remaining.contains(path), "{path}");
    }
    assert_indexed_once(
        fixture.base().await.as_ref(),
        &[(1, "base_1"), (2, "gen1_2"), (3, "gen1_3")],
    )
    .await;
}

/// The commit refuses task work that disagrees on the batch, or is missing.
#[tokio::test]
async fn test_task_work_that_disagrees_is_refused() {
    let params = WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    };
    let fixture = Fixture::new_with(&[1, 2, 3, 4], Some(params)).await;
    let gen1 = fixture
        .recorded_sstable(1, &[(2, Some("gen1_2")), (3, Some("gen1_3"))])
        .await;
    let plan = plan_for(&fixture, fixture.base().await, vec![gen1])
        .split_rows(2)
        .plan()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(plan.tasks().len(), 2);
    let results = run_as_json(&fixture, &plan).await;
    // Each task hashes the keys of its own partition only.
    assert_eq!(
        results
            .iter()
            .map(|result| result.stats().hashed_keys)
            .sum::<u64>(),
        2
    );

    let mut tampered = results.clone();
    tampered[1].work.as_mut().unwrap().resolution ^= 1;
    let mut missing = results.clone();
    missing[1].work = None;
    for results in [tampered, missing] {
        let error = commit_compaction_by_reference(fixture.base().await, plan.clone(), results)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
    committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    );
    assert_eq!(
        fixture.rows().await,
        named(&[(1, "base_1"), (2, "gen1_2"), (3, "gen1_3"), (4, "base_4")])
    );
}

/// The tasks adopt each SSTable's segment unchanged where the SSTable wrote
/// it, reading the SSTable's fragment id as the adopted fragment's; lookups
/// skip the rows the adopted
/// fragments' deletion vectors hide, and index maintenance consolidates the
/// segments under the table's `_indices/`, through `optimize_indices` or by
/// merging the segments directly (an off-path consolidator).
#[rstest::rstest]
#[case::optimize(false)]
#[case::merge_segments(true)]
#[tokio::test]
async fn test_referenced_segments_answer_lookups_and_consolidate(#[case] merge_segments: bool) {
    let fixture = Fixture::new(&[1, 2]).await;
    fixture.index_names().await;
    let gen1 = fixture
        .recorded_sstable(1, &[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;
    let gen2 = fixture
        .recorded_sstable(2, &[(4, Some("gen2_4")), (5, Some("gen2_5")), (1, None)])
        .await;
    let tasks = ByReferenceCommitWork::Tasks;
    let stats = compact_with(&fixture, fixture.shard_id, vec![gen1, gen2], tasks).await;
    assert_eq!(stats.adopted_index_segments, 2);
    assert_eq!(
        stats.index_adoption,
        IndexAdoptionOutcomes {
            adopted: 1,
            ..Default::default()
        }
    );
    let base = fixture.base().await;
    let segments = base.load_indices_by_name("name_idx").await.unwrap();
    assert_eq!(segments.len(), 3);
    assert_eq!(assert_referenced_where_written(&base).await, 2);
    for segment in segments.iter().filter(|segment| segment.base_id.is_some()) {
        let bitmap = segment.fragment_bitmap.clone().unwrap();
        let committed: Vec<u32> = segment.local_fragment_aliases.values().copied().collect();
        assert_eq!(committed, bitmap.iter().collect::<Vec<_>>());
    }
    let expected = [(2, "base_2"), (3, "gen1_3"), (4, "gen2_4"), (5, "gen2_5")];
    assert_indexed_once(&base, &expected).await;
    for hidden in ["base_1", "gen1_4"] {
        assert!(
            filtered_ids(&base, &format!("name = '{hidden}'"))
                .await
                .is_empty()
        );
    }

    let mut base = (*base).clone();
    if merge_segments {
        let merged = base
            .merge_existing_index_segments(segments.clone())
            .await
            .unwrap();
        let transaction = Transaction::new(
            base.manifest().version,
            Operation::CreateIndex {
                new_indices: vec![merged],
                removed_indices: segments,
            },
            None,
        );
        base = CommitBuilder::new(Arc::new(base.clone()))
            .execute(transaction)
            .await
            .unwrap();
    } else {
        base.optimize_indices(&OptimizeOptions::merge(3))
            .await
            .unwrap();
    }
    let segments = base.load_indices_by_name("name_idx").await.unwrap();
    assert_eq!(segments.len(), 1, "{segments:?}");
    assert!(segments[0].local_fragment_aliases.is_empty());
    assert_eq!(segments[0].base_id, None);
    assert_indexed_once(&base, &expected).await;
}

/// Full-text segments adopted by the tasks answer queries as the committer's
/// remapped segments do.
#[tokio::test]
async fn test_tasks_adopt_full_text_segments() {
    for commit_work in [
        ByReferenceCommitWork::Committer,
        ByReferenceCommitWork::Tasks,
    ] {
        let fixture = text_fixture().await;
        let gen1 = fixture
            .recorded_sstable(1, &[(3, Some("gen1_3")), (2, Some("gen1_2"))])
            .await;
        let stats = compact_with(&fixture, fixture.shard_id, vec![gen1], commit_work).await;
        assert_eq!(stats.commit_work, commit_work);
        assert_eq!(stats.index_adoption.adopted, 2, "{commit_work:?}");
        let base = fixture.base().await;
        assert_text_indexed_once(&base, &[1, 2, 3, 5, 6]).await;
        assert_indexed_once(
            &base,
            &[
                (1, "base_1"),
                (2, "gen1_2"),
                (3, "gen1_3"),
                (5, "late_5"),
                (6, "late_6"),
            ],
        )
        .await;
    }
}

#[test]
fn test_base64_round_trips() {
    for length in 0..10 {
        let bytes: Vec<u8> = (0..length).map(|i| (i * 37 + 250) as u8).collect();
        let text = base64_text::encode(&bytes);
        assert_eq!(text.len() % 4, 0);
        assert_eq!(base64_text::decode(&text), Some(bytes));
    }
    assert_eq!(base64_text::encode(b"Man"), "TWFu");
    assert_eq!(base64_text::encode(b"Ma"), "TWE=");
    assert_eq!(base64_text::decode("TWE="), Some(b"Ma".to_vec()));
    for invalid in ["TWE", "TW=u", "T===", "TWE=TWFu", "TW!u"] {
        assert_eq!(base64_text::decode(invalid), None, "{invalid}");
    }
}

/// The passes of a round over `shards`, each with its SSTables.
fn round_passes(
    fixture: &Fixture,
    base: Arc<Dataset>,
    shards: &[(Uuid, Vec<SsTable>)],
) -> Vec<CompactSsTablesByReference> {
    shards
        .iter()
        .map(|(shard_id, sstables)| {
            CompactSsTablesByReference::new(
                base.clone(),
                &fixture.dir_id,
                *shard_id,
                sstables.clone(),
            )
            .split_rows(30)
        })
        .collect()
}

async fn plan_round(
    fixture: &Fixture,
    shards: &[(Uuid, Vec<SsTable>)],
) -> ByReferenceCompactionPlan {
    plan_compaction_round(round_passes(fixture, fixture.base().await, shards))
        .await
        .unwrap()
        .unwrap()
}

/// Plan, run and commit a round over `shards` as a coordinator does.
async fn compact_round(
    fixture: &Fixture,
    shards: &[(Uuid, Vec<SsTable>)],
) -> CompactByReferenceStats {
    let plan = plan_round(fixture, shards).await;
    let results = run_as_json(fixture, &plan).await;
    plan.register_bases(fixture.base().await.as_ref())
        .await
        .unwrap();
    committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    )
}

/// The offsets each of the base fragments `ids` deletes.
async fn deleted_offsets(base: &Dataset, ids: &[usize]) -> Vec<Vec<u32>> {
    let mut deleted = Vec::new();
    for id in ids {
        let vector = base
            .get_fragment(*id)
            .unwrap()
            .get_deletion_vector()
            .await
            .unwrap();
        deleted.push(
            vector
                .map(|vector| RoaringBitmap::from(vector.as_ref()).iter().collect())
                .unwrap_or_default(),
        );
    }
    deleted
}

/// The watermark of each of `shards`.
async fn watermarks(base: &Dataset, dir_id: &str, shards: &[Uuid]) -> Vec<Option<u64>> {
    let details = mem_wal_details(base, dir_id).await.unwrap();
    shards
        .iter()
        .map(|shard| compacted_generation(&details, shard))
        .collect()
}

/// A round of one shard adopts, deletes and indexes what a pass does.
#[rstest::rstest]
#[case::inserts_only(Batch::InsertsOnly)]
#[case::upserts_and_tombstones(Batch::UpsertsAndTombstones)]
#[case::superseded_by_a_newer_generation(Batch::SupersededByANewerGeneration)]
#[case::removes_a_base_fragment(Batch::RemovesABaseFragment)]
#[tokio::test]
async fn test_a_round_of_one_shard_matches_a_pass(#[case] batch: Batch) {
    let mut outcomes = Vec::new();
    for round in [false, true] {
        let (fixture, generations) = equivalence_case(batch).await;
        let mut sstables = Vec::new();
        for (index, rows) in generations.iter().enumerate() {
            sstables.push(fixture.recorded_sstable(index as u64 + 1, rows).await);
        }
        let stats = if round {
            compact_round(&fixture, &[(fixture.shard_id, sstables)]).await
        } else {
            compact_with(
                &fixture,
                fixture.shard_id,
                sstables,
                ByReferenceCommitWork::Tasks,
            )
            .await
        };
        assert_eq!(stats.attempts, 1);
        assert_eq!(
            stats.compacted_sstables,
            vec![CompactedSsTable::new(
                fixture.shard_id,
                generations.len() as u64
            )]
        );
        let base = fixture.base().await;
        let rows = fixture.rows().await;
        let names: Vec<String> = rows.iter().filter_map(|(_, name)| name.clone()).collect();
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        assert_lookups(&base, &rows, &ids, &names).await;
        outcomes.push((
            rows,
            (
                stats.batch_keys,
                stats.adopted_fragments,
                stats.adopted_rows,
                stats.deleted_base_rows,
                stats.deleted_sstable_rows,
                stats.adopted_index_segments,
            ),
        ));
    }
    assert_eq!(outcomes[0], outcomes[1]);
}

/// Two generations of each of four shards whose keys interleave in every
/// base fragment: upserts, tombstones, inserts, and rows a newer generation
/// supersedes.
async fn interleaved_shards(fixture: &Fixture) -> Vec<(Uuid, Vec<SsTable>)> {
    let base = fixture.base().await;
    let mut shards = Vec::new();
    for s in 0..4i32 {
        let shard = if s == 0 {
            fixture.shard_id
        } else {
            Uuid::new_v4()
        };
        let gen1: Vec<(i32, Option<String>)> = vec![
            (s + 4, Some(format!("s{s}g1_{}", s + 4))),
            (s + 12, None),
            (s + 28, Some(format!("s{s}g1_{}", s + 28))),
            (s + 52, Some(format!("s{s}g1_{}", s + 52))),
            (s + 76, Some(format!("s{s}g1_{}", s + 76))),
            (200 + s, Some(format!("s{s}g1_{}", 200 + s))),
        ];
        let gen2: Vec<(i32, Option<String>)> = vec![
            (s + 4, Some(format!("s{s}g2_{}", s + 4))),
            (s + 28, None),
            (204 + s, Some(format!("s{s}g2_{}", 204 + s))),
        ];
        let mut sstables = Vec::new();
        for (generation, rows) in [gen1, gen2].iter().enumerate() {
            let rows: Vec<(i32, Option<&str>)> = rows
                .iter()
                .map(|(id, name)| (*id, name.as_deref()))
                .collect();
            sstables.push(flush_recorded(&base, shard, generation as u64 + 1, ops(&rows)).await);
        }
        shards.push((shard, sstables));
    }
    shards
}

/// A round of four shards and four passes, one per shard, leave the same
/// table: the same rows, base deletion vectors, watermarks and lookups. The
/// round scans the base once, commits once, and adopts every shard's index
/// segments in one commit, which a merge of the segments then consolidates.
#[tokio::test]
async fn test_a_round_matches_sequential_passes() {
    let mut outcomes = Vec::new();
    for round in [false, true] {
        let params = WriteParams {
            max_rows_per_file: 25,
            ..Default::default()
        };
        let fixture = Fixture::new_with(&(1..=100).collect::<Vec<_>>(), Some(params)).await;
        fixture.index_names().await;
        let shards = interleaved_shards(&fixture).await;
        let shard_ids: Vec<Uuid> = shards.iter().map(|(shard, _)| *shard).collect();
        if round {
            let before = fixture.base().await.manifest().version;
            let stats = compact_round(&fixture, &shards).await;
            assert_eq!(stats.attempts, 1);
            assert!(!stats.committer_fallback);
            assert!(stats.dropped_shards.is_empty());
            assert_eq!(stats.compacted_sstables.len(), 4);
            assert_eq!(stats.batch_sstables, 8);
            assert_eq!(stats.adopted_fragments, 8);
            assert_eq!(stats.scanned_base_rows, 100);
            assert_eq!(stats.adopted_index_segments, 8);
            assert_eq!(stats.index_adoption.adopted, 1);
            // Every segment stays where its SSTable wrote it, read through
            // aliases.
            assert_eq!(stats.referenced_index_segments, 8);
            assert_eq!(stats.aliased_index_segments, 8);
            // Bases, the update, and the adoption.
            assert_eq!(stats.index_version, Some(before + 3));
        } else {
            for (shard, sstables) in &shards {
                compact_with(
                    &fixture,
                    *shard,
                    sstables.clone(),
                    ByReferenceCommitWork::Tasks,
                )
                .await;
            }
        }
        let base = fixture.base().await;
        let rows = fixture.rows().await;
        assert_eq!(rows.len(), 100 - 8 + 8);
        let names: Vec<String> = rows.iter().filter_map(|(_, name)| name.clone()).collect();
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        assert_lookups(&base, &rows, &ids, &names).await;
        if round {
            let mut merged = (*base).clone();
            let segments = merged.load_indices_by_name("name_idx").await.unwrap();
            assert_eq!(segments.len(), 9);
            let consolidated = merged
                .merge_existing_index_segments(segments.clone())
                .await
                .unwrap();
            let transaction = Transaction::new(
                merged.manifest().version,
                Operation::CreateIndex {
                    new_indices: vec![consolidated],
                    removed_indices: segments,
                },
                None,
            );
            merged = CommitBuilder::new(Arc::new(merged.clone()))
                .execute(transaction)
                .await
                .unwrap();
            let segments = merged.load_indices_by_name("name_idx").await.unwrap();
            assert_eq!(segments.len(), 1);
            assert!(segments[0].local_fragment_aliases.is_empty());
            assert_eq!(segments[0].base_id, None);
            assert_lookups(&merged, &rows, &ids, &names).await;
        }
        outcomes.push((
            rows,
            deleted_offsets(&base, &[0, 1, 2, 3]).await,
            watermarks(&base, &fixture.dir_id, &shard_ids).await,
        ));
    }
    assert_eq!(outcomes[0].2, vec![Some(2); 4]);
    assert_eq!(outcomes[0], outcomes[1]);
}

/// Two shards holding one key break the MemWAL's sharding: the tasks refuse
/// the round, and nothing is committed.
#[tokio::test]
async fn test_a_key_in_two_shards_fails_the_round() {
    let fixture = Fixture::new(&(1..=10).collect::<Vec<_>>()).await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let gen_a = flush_recorded(&base, fixture.shard_id, 1, ops(&[(5, Some("a_5"))])).await;
    let gen_b = flush_recorded(&base, other, 1, ops(&[(5, Some("b_5"))])).await;
    let plan = plan_round(
        &fixture,
        &[(fixture.shard_id, vec![gen_a]), (other, vec![gen_b])],
    )
    .await;
    let before = fixture.base().await.manifest().version;
    let worker = fixture.base().await;
    for task in plan.tasks() {
        let error = task.execute(&worker).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
    assert_eq!(fixture.base().await.manifest().version, before);
}

/// A round writes one deletion vector per base fragment, holding every
/// shard's deletions, and two rounds over disjoint shards commit
/// concurrently: the later one rebases onto the earlier one's vectors.
#[tokio::test]
async fn test_rounds_over_disjoint_shards_share_fragments() {
    let fixture = Fixture::new(&(1..=12).collect::<Vec<_>>()).await;
    let base = fixture.base().await;
    let shard_ids = [
        fixture.shard_id,
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
    ];
    let mut shards = Vec::new();
    for (s, shard) in shard_ids.iter().enumerate() {
        let id = s as i32 + 1;
        let rows = [(id, Some(format!("s{s}_{id}"))), (id + 4, None)];
        let rows: Vec<(i32, Option<&str>)> = rows
            .iter()
            .map(|(id, name)| (*id, name.as_deref()))
            .collect();
        shards.push((
            *shard,
            vec![flush_recorded(&base, *shard, 1, ops(&rows)).await],
        ));
    }
    let first = plan_round(&fixture, &shards[..2]).await;
    let second = plan_round(&fixture, &shards[2..]).await;
    let first_results = run_as_json(&fixture, &first).await;
    let second_results = run_as_json(&fixture, &second).await;
    for (plan, results) in [(second, second_results), (first, first_results)] {
        let stats = committed(
            commit_compaction_by_reference(fixture.base().await, plan, results)
                .await
                .unwrap(),
        );
        assert_eq!(stats.attempts, 1);
        assert!(!stats.committer_fallback);
        assert_eq!(stats.compacted_sstables.len(), 2);
        assert_eq!(stats.deleted_base_rows, 4);
    }
    let base = fixture.base().await;
    assert_eq!(
        deleted_offsets(&base, &[0]).await,
        vec![(0..8).collect::<Vec<u32>>()]
    );
    assert_eq!(
        fixture.rows().await,
        named(&[
            (1, "s0_1"),
            (2, "s1_2"),
            (3, "s2_3"),
            (4, "s3_4"),
            (9, "base_9"),
            (10, "base_10"),
            (11, "base_11"),
            (12, "base_12"),
        ])
    );
    assert_eq!(
        watermarks(&base, &fixture.dir_id, &shard_ids).await,
        vec![Some(1); 4]
    );
}

/// A round retried after a concurrent append and delete joins only the
/// appended fragment again and writes only the vectors that changed: the
/// appended fragment's and the one the delete changed. The tasks' vectors of
/// the other fragments are kept.
#[tokio::test]
async fn test_a_retried_round_rewrites_only_the_vectors_that_changed() {
    let params = WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    };
    let fixture = Fixture::new_with(&(1..=8).collect::<Vec<_>>(), Some(params)).await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let gen_a = flush_recorded(
        &base,
        fixture.shard_id,
        1,
        ops(&[(2, Some("a_2")), (7, Some("a_7"))]),
    )
    .await;
    let gen_b = flush_recorded(&base, other, 1, ops(&[(4, Some("b_4"))])).await;
    let plan = plan_round(
        &fixture,
        &[(fixture.shard_id, vec![gen_a]), (other, vec![gen_b])],
    )
    .await;
    let results = run_as_json(&fixture, &plan).await;
    let mut base = (*fixture.base().await).clone();
    base.delete("id = 8").await.unwrap();
    fixture.append_unindexed(&[4]).await;

    let stats = committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    );
    assert_eq!(stats.attempts, 2);
    assert_eq!(stats.rejoined_fragments, 1);
    assert_eq!(stats.dv_rewritten_fragments, 2);
    assert!(stats.committer_fallback);
    assert_eq!(stats.deleted_base_rows, 4);
    assert_eq!(
        fixture.rows().await,
        named(&[
            (1, "base_1"),
            (2, "a_2"),
            (3, "base_3"),
            (4, "b_4"),
            (5, "base_5"),
            (6, "base_6"),
            (7, "a_7"),
        ])
    );
}

/// A shard that another compactor covers, or whose watermark it moves, while
/// the round's tasks run leaves the round; the other shard commits, with the
/// base rows only its keys replaced, and the shard's batch stays for its next
/// pass.
#[rstest::rstest]
#[case::covered(true)]
#[case::moved(false)]
#[tokio::test]
async fn test_a_shard_changed_concurrently_leaves_the_round(#[case] covered: bool) {
    let fixture = Fixture::new(&(1..=10).collect::<Vec<_>>()).await;
    let other = Uuid::new_v4();
    let base = fixture.base().await;
    let gen_a = flush_recorded(&base, fixture.shard_id, 1, ops(&[(2, Some("a_2"))])).await;
    let b1 = flush_recorded(&base, other, 1, ops(&[(7, Some("b1_7"))])).await;
    let b2 = flush_recorded(&base, other, 2, ops(&[(8, None), (9, Some("b2_9"))])).await;
    let plan = plan_round(
        &fixture,
        &[
            (fixture.shard_id, vec![gen_a]),
            (other, vec![b1.clone(), b2.clone()]),
        ],
    )
    .await;
    let results = run_as_json(&fixture, &plan).await;
    // Another compactor compacts shard B: all of it, or its first generation.
    let concurrent = CompactSsTablesByReference::new(
        fixture.base().await,
        &fixture.dir_id,
        other,
        vec![b1, b2.clone()],
    )
    .max_batch_sstables(if covered { 2 } else { 1 });
    committed(concurrent.execute().await.unwrap());

    let stats = committed(
        commit_compaction_by_reference(fixture.base().await, plan, results)
            .await
            .unwrap(),
    );
    assert_eq!(stats.attempts, 2);
    assert_eq!(stats.dropped_shards, vec![other]);
    assert_eq!(
        stats.compacted_sstables,
        vec![CompactedSsTable::new(fixture.shard_id, 1)]
    );
    assert_eq!(stats.deleted_base_rows, 1);
    assert!(stats.rejoined_fragments >= 1);
    let expected_b = if covered {
        vec![(7, "b1_7"), (9, "b2_9")]
    } else {
        vec![(7, "b1_7"), (8, "base_8"), (9, "base_9")]
    };
    let mut expected = vec![(1, "base_1"), (2, "a_2")];
    expected.extend([(3, "base_3"), (4, "base_4"), (5, "base_5"), (6, "base_6")]);
    expected.extend(expected_b);
    expected.push((10, "base_10"));
    assert_eq!(fixture.rows().await, named(&expected));
    let base = fixture.base().await;
    assert_eq!(
        watermarks(&base, &fixture.dir_id, &[fixture.shard_id, other]).await,
        vec![Some(1), Some(if covered { 2 } else { 1 })]
    );
    if !covered {
        compact_with(&fixture, other, vec![b2], ByReferenceCommitWork::Tasks).await;
        assert_eq!(
            fixture.rows().await,
            named(&[
                (1, "base_1"),
                (2, "a_2"),
                (3, "base_3"),
                (4, "base_4"),
                (5, "base_5"),
                (6, "base_6"),
                (7, "b1_7"),
                (9, "b2_9"),
                (10, "base_10"),
            ])
        );
    }
}

/// The document tokenizer each segment of index `name` persisted, in manifest order.
async fn persisted_document_tokenizers(dataset: &Dataset, name: &str) -> Vec<Value> {
    let mut tokenizers = Vec::new();
    for segment in dataset.load_indices_by_name(name).await.unwrap() {
        let params = load_segment_params(dataset, &segment).await.unwrap();
        tokenizers.push(serde_json::to_value(&params).unwrap()["lance_tokenizer"].clone());
    }
    tokenizers
}

/// A base full-text index built with the default parameters persists the
/// document tokenizer it inferred from the column, and so does the segment an
/// SSTable flushed, though the base index's details do not carry it: an
/// adopted segment merges with another adopted segment and with the base's.
#[tokio::test]
async fn test_adopted_fts_segments_merge_with_each_other_and_the_base() {
    let fixture = Fixture::new(&[1, 2]).await;
    let mut base = (*fixture.base().await).clone();
    base.create_index(
        &["name"],
        IndexType::Inverted,
        Some("name_fts".to_string()),
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    base.update_mem_wal_maintained_indexes(Some(vec!["name_fts".to_string()]))
        .await
        .unwrap();

    let gen1 = fixture.sstable(1, &[(3, Some("gen1_3"))]).await;
    let gen2 = fixture.sstable(2, &[(4, Some("gen2_4"))]).await;
    for sstable in [gen1, gen2] {
        let outcome = fixture.compact(vec![sstable]).await.unwrap();
        let CompactByReferenceOutcome::Committed(stats) = outcome else {
            panic!("expected a commit, got {outcome:?}");
        };
        assert_eq!(stats.adopted_index_segments, 1);
    }
    let base = fixture.base().await;
    // Every fragment is searched through a segment: none is read flat.
    let plan = LsmScanner::latest(base.clone())
        .await
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new("gen2_4".to_string())
                .with_columns(&["name".to_string()])
                .unwrap(),
        )
        .unwrap()
        .create_plan()
        .await
        .unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(!text.contains("FlatMatch"), "{text}");
    let segments = base.load_indices_by_name("name_fts").await.unwrap();
    assert_eq!(segments.len(), 3);
    assert_eq!(
        persisted_document_tokenizers(&base, "name_fts").await,
        vec![json!("text"); 3]
    );
    // The base rows' segment comes first, so a merge of the trailing two takes
    // only the adopted segments.
    assert!(
        segments[0].fragment_bitmap.as_ref().unwrap().contains(0),
        "{segments:?}"
    );
    let base_segment = segments[0].uuid;

    let mut merged = (*base).clone();
    let merge_two = OptimizeOptions::merge(2).index_names(vec!["name_fts".to_string()]);
    merged.optimize_indices(&merge_two).await.unwrap();
    let segments = merged.load_indices_by_name("name_fts").await.unwrap();
    assert_eq!(segments.len(), 2);
    assert!(
        segments.iter().any(|segment| segment.uuid == base_segment),
        "{segments:?}"
    );
    assert_text_indexed_once(&merged, &[1, 2, 3, 4]).await;

    merged.optimize_indices(&merge_two).await.unwrap();
    assert_eq!(
        persisted_document_tokenizers(&merged, "name_fts").await,
        vec![json!("text")]
    );
    assert_text_indexed_once(&merged, &[1, 2, 3, 4]).await;
}

fn json_doc_schema() -> Arc<ArrowSchema> {
    let id = Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    )]));
    Arc::new(ArrowSchema::new(vec![id, json_field("doc", true)]))
}

fn json_doc_batch(rows: &[(i32, &str)]) -> RecordBatch {
    RecordBatch::try_new(
        json_doc_schema(),
        vec![
            Arc::new(Int32Array::from(
                rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            )),
            Arc::new(
                JsonArray::try_from_iter(rows.iter().map(|(_, doc)| Some(*doc)))
                    .unwrap()
                    .into_inner(),
            ),
        ],
    )
    .unwrap()
}

/// The ids of `batch`, sorted.
fn sorted_ids(batch: &RecordBatch) -> Vec<i32> {
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort();
    ids
}

/// A JSON column is tokenized as JSON in the MemTable, in the segment its
/// SSTable flushes and in the base, so a JSON-path query finds the same row at
/// every stage of the row's life, and the adopted segment merges with the
/// base's. Tokenized as text, the MemTable would also match row 3, whose
/// `cherry` sits under another path.
#[tokio::test]
async fn test_json_fts_tokenizes_alike_from_memtable_to_base() {
    let dir = tempfile::tempdir().unwrap();
    let base_uri = format!("{}/base", dir.path().to_str().unwrap());
    let mut base = write(
        &base_uri,
        json_doc_batch(&[(1, r#"{"title": "apple tart"}"#)]),
        None,
    )
    .await;
    base.create_index(
        &["doc"],
        IndexType::Inverted,
        Some("doc_fts".to_string()),
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    base.initialize_mem_wal()
        .maintained_indexes(["doc_fts"])
        .execute()
        .await
        .unwrap();
    assert_eq!(
        persisted_document_tokenizers(&base, "doc_fts").await,
        vec![json!("json")]
    );
    let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let shard_id = Uuid::new_v4();
    let query = || {
        FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("title,str,cherry".to_string()).with_column(Some("doc".to_string())),
        ))
    };

    let config =
        ShardWriterConfig::new(shard_id).with_max_wal_flush_interval(Duration::from_millis(5));
    let base = Dataset::open(&base_uri).await.unwrap();
    let writer = base.mem_wal_writer(shard_id, config).await.unwrap();
    writer
        .put(vec![json_doc_batch(&[
            (2, r#"{"title": "cherry pie"}"#),
            (3, r#"{"other": "cherry"}"#),
        ])])
        .await
        .unwrap();
    let mut memtable = writer.scan().await.unwrap();
    memtable.full_text_search(query()).unwrap();
    assert_eq!(
        sorted_ids(&memtable.try_into_batch().await.unwrap()),
        vec![2]
    );

    let fence = writer.force_freeze_active().await.unwrap();
    assert_eq!(fence.frozen_generation(), Some(1));
    fence.wait().await.unwrap();
    let manifest = writer.manifest().await.unwrap().unwrap();
    writer.close().await.unwrap();
    let sstable = manifest
        .sstables
        .iter()
        .find(|sstable| sstable.generation == 1)
        .unwrap()
        .clone();
    let flushed = Dataset::open(&sstable_uri(&base_uri, &dir_id, &shard_id, &sstable.path))
        .await
        .unwrap();
    assert_eq!(
        persisted_document_tokenizers(&flushed, "doc_fts").await,
        vec![json!("json")]
    );
    let batch = flushed
        .scan()
        .full_text_search(query())
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(sorted_ids(&batch), vec![2]);

    let base = Arc::new(Dataset::open(&base_uri).await.unwrap());
    let outcome = CompactSsTablesByReference::new(
        base,
        &dir_id,
        shard_id,
        vec![SsTable::unmeasured(1, sstable.path)],
    )
    .execute()
    .await
    .unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_index_segments, 1);
    let mut base = Dataset::open(&base_uri).await.unwrap();
    let batch = base
        .scan()
        .full_text_search(query())
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(sorted_ids(&batch), vec![2]);

    base.optimize_indices(&OptimizeOptions::merge(2).index_names(vec!["doc_fts".to_string()]))
        .await
        .unwrap();
    assert_eq!(
        persisted_document_tokenizers(&base, "doc_fts").await,
        vec![json!("json")]
    );
    let batch = base
        .scan()
        .full_text_search(query())
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(sorted_ids(&batch), vec![2]);
}

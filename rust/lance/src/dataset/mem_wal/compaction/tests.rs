// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{BooleanArray, Int32Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use lance_core::Error;
use lance_index::IndexType;
use lance_index::mem_wal::{CompactedSsTable, SsTable};
use lance_index::scalar::ScalarIndexParams;
use uuid::Uuid;

use super::*;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::mem_wal::util::sstable_uri;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{NewColumnTransform, WriteParams};
use crate::index::DatasetIndexExt;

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

fn sstable_schema() -> Arc<ArrowSchema> {
    let base = base_schema();
    let mut fields: Vec<Field> = base.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields.push(Field::new(TOMBSTONE, DataType::Boolean, false));
    Arc::new(ArrowSchema::new(fields))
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

/// `rows` are `(id, Some(name))` for an upsert and `(id, None)` for a delete.
fn sstable_batch(rows: &[(i32, Option<&str>)]) -> RecordBatch {
    RecordBatch::try_new(
        sstable_schema(),
        vec![
            Arc::new(Int32Array::from(
                rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
            )),
            Arc::new(BooleanArray::from(
                rows.iter()
                    .map(|(_, name)| name.is_none())
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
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
        let dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", dir.path().to_str().unwrap());
        let mut base = write(&base_uri, base_batch(base_ids, "base"), None).await;
        base.initialize_mem_wal().execute().await.unwrap();
        let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
        Self {
            _dir: dir,
            base_uri,
            dir_id,
            shard_id: Uuid::new_v4(),
        }
    }

    /// Write generation `generation` as an SSTable dataset holding `rows` in
    /// insert order.
    async fn sstable(&self, generation: u64, rows: &[(i32, Option<&str>)]) -> SsTable {
        let folder = format!("abcd0123_gen_{generation}");
        let uri = sstable_uri(&self.base_uri, &self.dir_id, &self.shard_id, &folder);
        write(&uri, sstable_batch(rows), None).await;
        SsTable::unmeasured(generation, folder)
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

#[tokio::test]
async fn test_rejects_managed_blobs() {
    let fixture = Fixture::new(&[1]).await;
    let gen1 = fixture.sstable(1, &[(2, Some("gen1_2"))]).await;
    let uri = sstable_uri(
        &fixture.base_uri,
        &fixture.dir_id,
        &fixture.shard_id,
        "abcd0123_gen_1",
    );
    let mut sstable = Dataset::open(&uri).await.unwrap();
    sstable
        .update_schema_metadata([("lance.blob.managed", "true")])
        .await
        .unwrap();
    assert!(sstable.manifest().has_managed_blobs());

    let error = fixture.compact(vec![gen1]).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert_eq!(fixture.base_data_files().await, 1);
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

    let gen1 = fixture
        .sstable(1, &[(3, Some("gen1_3")), (4, Some("gen1_4"))])
        .await;
    let uri = sstable_uri(
        &fixture.base_uri,
        &fixture.dir_id,
        &fixture.shard_id,
        &gen1.path,
    );
    let mut sstable = Dataset::open(&uri).await.unwrap();
    sstable
        .create_index(
            &["name"],
            IndexType::BTree,
            Some("name_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let outcome = fixture.compact(vec![gen1]).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.adopted_index_segments, 1);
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

    let mut sstables = Vec::new();
    for (generation, rows) in [
        (1, vec![(3, Some("gen1_3")), (4, Some("gen1_4"))]),
        (2, vec![(5, Some("gen2_5")), (6, Some("gen2_6"))]),
    ] {
        let sstable = fixture.sstable(generation, &rows).await;
        let uri = sstable_uri(
            &fixture.base_uri,
            &fixture.dir_id,
            &fixture.shard_id,
            &sstable.path,
        );
        Dataset::open(&uri)
            .await
            .unwrap()
            .create_index(
                &["name"],
                IndexType::BTree,
                Some("name_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        sstables.push(sstable);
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
    let uri = sstable_uri(&base_uri, &dir_id, &shard_id, "abcd0123_gen_1");
    write(&uri, batch, None).await;

    let outcome = CompactSsTablesByReference::new(
        Arc::new(base),
        dir_id,
        shard_id,
        vec![SsTable::unmeasured(1, "abcd0123_gen_1".to_string())],
    )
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
    let gen1 = fixture
        .sstable(1, &[(2, Some("gen1_2")), (3, Some("gen1_3"))])
        .await;
    Dataset::open(&sstable_uri(
        &fixture.base_uri,
        &fixture.dir_id,
        &fixture.shard_id,
        &gen1.path,
    ))
    .await
    .unwrap()
    .create_index(
        &["name"],
        IndexType::BTree,
        Some("name_idx".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let CompactByReferenceOutcome::Committed(stats) =
        fixture.compact(vec![gen1.clone()]).await.unwrap()
    else {
        panic!("expected a commit");
    };
    assert_eq!(stats.adopted_index_segments, 1);
    let base = fixture.base().await;
    let gen1_base = generation_base(&fixture, &base, &gen1).unwrap();
    assert!(base.manifest().base_paths[&gen1_base].remove_when_unreferenced);
    // Adopted and merged segments live under the table's own `_indices/`, so
    // the data file is the generation base's only reference.
    for segment in base.load_indices_by_name("name_idx").await.unwrap() {
        assert_eq!(segment.base_id, None);
    }
    let adopted_version = base.manifest().version;

    // Generation 2 replaces key 2 and deletes key 3, superseding every row
    // generation 1 contributed, so its fragment and base go.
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
async fn test_a_pass_with_few_keys_for_the_base_probes_the_index() {
    // 2 keys against 200 base rows probe through `IN` lists; the passes above,
    // whose keys are a large share of the base, read the key column instead.
    let ids: Vec<i32> = (0..200).collect();
    let fixture = Fixture::new(&ids).await;
    let gen1 = fixture
        .sstable(1, &[(7, Some("gen1_7")), (1000, Some("gen1_1000"))])
        .await;

    let outcome = fixture.compact(vec![gen1]).await.unwrap();
    let CompactByReferenceOutcome::Committed(stats) = outcome else {
        panic!("expected a commit, got {outcome:?}");
    };
    assert_eq!(stats.deleted_base_rows, 1);
    assert_eq!(stats.adopted_rows, 2);
    let rows = fixture.rows().await;
    assert_eq!(rows.len(), 201);
    assert!(rows.contains(&(7, Some("gen1_7".to_string()))));
    assert!(!rows.contains(&(7, Some("base_7".to_string()))));
    assert!(rows.contains(&(1000, Some("gen1_1000".to_string()))));
}

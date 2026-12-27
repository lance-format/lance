// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP9 follow-up end-to-end tests for the PR-review follow-ups on the B layout:
//!
//! * a deferred compaction of grouped data, followed by `remap_column_index`:
//!   the remapped group-owned segment keeps its owner, base and content
//!   identity, the fragment reuse history survives and both the current and the
//!   old version keep reading through their index;
//! * `create_group_index` over a grouped vector column: placement on the group
//!   base, KNN search through the group-owned index, relocation to an explicit
//!   fast base and the read-only artifact listing;
//! * R-16c: a segment UUID that survives only in a tag is refused for new
//!   writes and a rebuild mints a fresh UUID; the raw V2 path that reuses the
//!   tagged UUID without any retained/tag scan is pinned as the documented
//!   trusted/internal residual, and a UUID that is currently live is refused;
//! * `#12768`: an unknown Manifest field 28 is tolerated on a non-empty LB
//!   manifest while bit 27 is refused as `FLAG_TYPE_PROMOTION`.
//!
//! Tests that pin a documented limitation say so in their doc comment instead
//! of pretending the capability is enforced.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path as StdPath;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::Error;
use lance_index::IndexType;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::scalar::ScalarIndexParams;
use lance_io::storage::StorageParams;
use lance_linalg::distance::MetricType;
use lance_table::feature_flags::{
    FLAG_COLUMN_GROUP_LAYOUT, FLAG_TYPE_PROMOTION, ensure_can_read_manifest,
};
use lance_table::format::{BasePath, ColumnManifest, IndexMetadata, Manifest, content_digest_of};
use lance_table::io::column_manifest::read_column_manifest_checked;
use lance_table::transaction::action::{
    Action, AddIndexSegment, AddIndexSegmentParts, CompositeOperation, Ref, UserStep,
};
use prost::Message;
use rstest::rstest;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    ColumnGroupInfo, ColumnGroupMode, CommitBuilder, CreateColumnGroupSpec, WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::artifacts::{ArtifactWarningCode, ChangeKind};
use crate::index::vector::{IndexFileVersion, VectorIndexParams};

const ROWS: usize = 8;

fn spec(name: &str, columns: &[&str], base_id: Option<u32>) -> CreateColumnGroupSpec {
    CreateColumnGroupSpec {
        name: Some(name.to_string()),
        version: Some("v1".to_string()),
        columns: columns.iter().map(|column| (*column).to_string()).collect(),
        base_id,
    }
}

fn int_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Int32, true),
        ArrowField::new("spare", DataType::Int32, true),
    ]))
}

/// `id = offset + row`, `val = id * 10`, `spare = 42` for every row.
fn int_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let ids = (0..ROWS as i32).map(|row| offset + row).collect::<Vec<_>>();
    let vals = ids.iter().map(|id| id * 10).collect::<Vec<_>>();
    let spares = vec![42; ROWS];
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(vals)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(spares)) as ArrayRef,
        ],
    )
    .unwrap()
}

/// A grouped B table whose single group `g` owns every column on the
/// registered `is_dataset_root=false` base 1.
async fn grouped_fixture(uri: &str, base: &StdPath, fragments: usize) -> Dataset {
    let schema = int_schema();
    let batches = (0..fragments)
        .map(|fragment| int_batch(&schema, (fragment * ROWS) as i32))
        .collect::<Vec<_>>();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("g", &["id", "val", "spare"], Some(1))],
            initial_bases: Some(vec![BasePath::new(
                1,
                format!("file://{}", base.display()),
                Some("base-1".into()),
                false,
            )]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn group_info(dataset: &Dataset, name: &str) -> ColumnGroupInfo {
    dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing column group `{name}`"))
}

async fn single_index(dataset: &Dataset, name: &str) -> IndexMetadata {
    let mut found = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(found.len(), 1, "index `{name}` should have one segment");
    found.remove(0)
}

async fn group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let reference = dataset
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("every definition has a reference");
    let (store, path) = dataset
        .table_view()
        .group_manifest_location(reference)
        .await
        .unwrap();
    read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap()
}

fn files_under(root: &StdPath) -> BTreeSet<String> {
    fn walk(dir: &StdPath, root: &StdPath, out: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, root, out);
            } else if let Ok(relative) = path.strip_prefix(root) {
                out.insert(relative.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(root, root, &mut out);
    out
}

/// The `val` values selected by `filter`, sorted; `use_index = false` disables
/// scalar-index planning so a lookup through the index can be compared with a
/// plain scan.
async fn scan_vals(dataset: &Dataset, filter: Option<&str>, use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["val"]).unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
    }
    scan.use_scalar_index(use_index);
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch["val"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    values
}

async fn assert_uses_val_index(dataset: &Dataset, index_name: &str, trace: &str) {
    let mut scan = dataset.scan();
    scan.filter("val < 100").unwrap().project(&["val"]).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    let needle = format!("@{index_name}(");
    assert!(
        plan.contains(&needle),
        "{trace}: `val < 100` should use {index_name}, plan:\n{plan}"
    );
}

/// Every lookup through the index must return exactly the rows a plain scan
/// selects, and the index must actually appear in the plan.
async fn assert_val_index_matches_scan(dataset: &Dataset, index_name: &str, trace: &str) {
    assert_uses_val_index(dataset, index_name, trace).await;
    let expected_all = scan_vals(dataset, None, false).await;
    assert_eq!(
        scan_vals(dataset, None, true).await,
        expected_all,
        "{trace}"
    );
    for filter in [
        "val = 10",
        "val = 170",
        "val < 100",
        "val >= 100 AND val < 200",
        "val IN (0, 90, 310)",
    ] {
        let expected = scan_vals(dataset, Some(filter), false).await;
        let actual = scan_vals(dataset, Some(filter), true).await;
        assert_eq!(actual, expected, "{trace}: {filter}");
        let counted = dataset.count_rows(Some(filter.to_string())).await.unwrap();
        assert_eq!(counted, expected.len(), "{trace}: count_rows({filter})");
    }
}

// ---------------------------------------------------------------------------
// 1. Deferred compaction then remap on the B layout (FRI end-to-end)
// ---------------------------------------------------------------------------

/// Compact four grouped fragments into one with deferred index remap, then
/// remap the group-owned BTree index through the recorded fragment reuse
/// history.
///
/// The remapped segment must keep the group's ownership and base (it must not
/// fall back to the dataset root or become root/global), record a fresh server
/// UUID with matching per-file digests and `content_digest`, cover the
/// compacted fragments, and answer the same lookups as a scan. The reuse
/// history survives, the pre-compaction version still reads through the old
/// segment on its base, and the read-only artifact listing agrees at both
/// versions.
#[tokio::test]
async fn deferred_compaction_then_remap_preserves_group_owned_index() {
    let root = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();

    let mut dataset = grouped_fixture(uri, base.path(), 4).await;
    let group_id = group_info(&dataset, "g").group_id;
    let created = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("val_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.column_group_id, Some(group_id));
    assert_eq!(created.base_id, Some(1));
    assert!(created.content_digest.is_some());
    let before_compact = dataset.version_id();
    let old_uuid = created.uuid;
    let old_files = created.files.clone().unwrap();
    let old_dir = base.path().join(old_uuid.to_string());
    assert!(
        old_files
            .iter()
            .all(|file| old_dir.join(file.path.as_str()).is_file()),
        "the created segment's files must exist on base 1"
    );

    // Deferred compaction records the row-address moves in a fragment reuse
    // index instead of remapping eagerly.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let history = dataset
        .frag_reuse_index()
        .await
        .unwrap()
        .expect("deferred compaction must record a fragment reuse history");
    assert_eq!(history.details.versions.len(), 1);
    let old_frags = history.details.versions[0].old_frag_ids();
    let new_frags = history.details.versions[0].new_frag_ids();
    assert_eq!(old_frags, vec![0, 1, 2, 3]);
    assert_eq!(new_frags.len(), 1, "four fragments compact into one");
    let compacted_version = dataset.version_id();

    // Remap through the recorded history.
    remap_column_index(&mut dataset, &["val"], Some("val_idx".to_string()))
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), compacted_version + 1);

    let remapped = single_index(&dataset, "val_idx").await;
    assert_ne!(
        remapped.uuid, old_uuid,
        "a remap writes fresh files under a new UUID"
    );
    assert_eq!(
        remapped.column_group_id,
        Some(group_id),
        "remap must keep the group ownership"
    );
    assert_eq!(
        remapped.base_id,
        Some(1),
        "remap must keep the segment on its writable group base"
    );
    let files = remapped
        .files
        .as_deref()
        .expect("a B-layout segment persists its file list");
    assert!(!files.is_empty());
    assert!(
        files.iter().all(|file| file
            .digest
            .as_ref()
            .is_some_and(|digest| digest.len() == 32)),
        "every remapped file must record a 32-byte digest"
    );
    assert_eq!(
        remapped.content_digest.as_deref(),
        Some(content_digest_of(files).unwrap().as_slice()),
        "the remapped content_digest must match the new file list"
    );
    assert_eq!(
        remapped.dataset_version, compacted_version,
        "the remapped segment records the version it was built against"
    );
    let mut covered = remapped
        .fragment_bitmap
        .clone()
        .expect("a remapped segment records its coverage")
        .iter()
        .collect::<Vec<_>>();
    covered.sort_unstable();
    let mut current_frags = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    current_frags.sort_unstable();
    assert_eq!(
        covered, current_frags,
        "remap must move coverage onto the compacted fragments"
    );

    // The new files live on the group base, never under the dataset root.
    let new_uuid = remapped.uuid;
    let new_dir = base.path().join(new_uuid.to_string());
    assert!(
        files
            .iter()
            .all(|file| new_dir.join(file.path.as_str()).is_file()),
        "remapped files must be written on base 1"
    );
    assert!(
        !root
            .path()
            .join("_indices")
            .join(new_uuid.to_string())
            .exists(),
        "a group-owned remap must not write under the dataset root"
    );

    // The reuse history is left intact for the old version.
    let history_after = dataset
        .frag_reuse_index()
        .await
        .unwrap()
        .expect("remap must not drop the fragment reuse history");
    assert_eq!(history_after.details.versions.len(), 1);
    assert_eq!(history_after.details.versions[0].old_frag_ids(), old_frags);
    assert_eq!(history_after.details.versions[0].new_frag_ids(), new_frags);

    // Current reads use the remapped index and match a plain scan.
    assert_val_index_matches_scan(&dataset, "val_idx", "after remap").await;

    // The pre-compaction version stays readable through its old segment.
    let old = dataset.checkout_version(before_compact).await.unwrap();
    assert_eq!(old.count_rows(None).await.unwrap(), 4 * ROWS);
    assert_val_index_matches_scan(&old, "val_idx", "old version").await;
    let old_index = single_index(&old, "val_idx").await;
    assert_eq!(old_index.uuid, old_uuid);
    assert_eq!(old_index.base_id, Some(1));
    assert_eq!(old_index.column_group_id, Some(group_id));
    assert!(
        old_files
            .iter()
            .all(|file| old_dir.join(file.path.as_str()).is_file()),
        "the old segment's files must stay on the base for the old version"
    );

    // The read-only artifact listing agrees with both versions.
    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_eq!(artifacts.dataset.layout.as_str(), "LB");
    let logical = artifacts
        .logical_index("val_idx")
        .expect("current artifacts list val_idx");
    assert_eq!(logical.column_group_id, Some(group_id));
    assert_eq!(logical.base_id, Some(1));
    assert_eq!(logical.segments.len(), 1);
    assert_eq!(logical.segments[0].uuid, new_uuid.to_string());
    assert_eq!(logical.segments[0].base_id, Some(1));
    let expected_digest = hex::encode(content_digest_of(files).unwrap());
    assert_eq!(
        logical.segments[0].content_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert!(
        logical.segments[0]
            .files
            .as_ref()
            .is_some_and(|files| files.iter().all(|file| file.digest.is_some())),
        "artifacts must report the remapped files' digests"
    );
    let group_artifact = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == group_id)
        .expect("artifacts list the group");
    assert!(
        group_artifact
            .index_names
            .iter()
            .any(|name| name == "val_idx"),
        "the group artifact must name its owned index: {:?}",
        group_artifact.index_names
    );
    assert!(
        artifacts
            .system_indices
            .iter()
            .any(|index| index.name == FRAG_REUSE_INDEX_NAME),
        "artifacts must list the fragment reuse history separately"
    );
    assert!(
        artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::DigestUnavailable),
        "remapped segments must not be reported as digest-less: {:?}",
        artifacts.warnings
    );

    let old_artifacts = dataset.index_artifacts(Some(before_compact)).await.unwrap();
    let old_logical = old_artifacts
        .logical_index("val_idx")
        .expect("old artifacts list val_idx");
    assert_eq!(old_logical.column_group_id, Some(group_id));
    assert_eq!(old_logical.base_id, Some(1));
    assert_eq!(old_logical.segments[0].uuid, old_uuid.to_string());

    let diff = dataset
        .index_artifact_diff(before_compact, dataset.version_id())
        .await
        .unwrap();
    assert!(diff.from_available);
    let added = diff
        .added
        .iter()
        .find(|entry| entry.uuid == new_uuid.to_string())
        .expect("the remapped segment is added");
    assert_eq!(added.column_group_id, Some(group_id));
    assert_eq!(added.base_id, Some(1));
    assert!(
        diff.removed
            .iter()
            .any(|entry| entry.uuid == old_uuid.to_string()),
        "the replaced segment is removed"
    );
    assert!(
        diff.rebuilt.iter().any(|entry| entry.name == "val_idx"),
        "a rebuild under a new UUID is reported as rebuilt: {:?}",
        diff.rebuilt
    );
    let plan = diff.prewarm_plan();
    assert!(plan.prewarm.contains(&new_uuid.to_string()));
    assert!(plan.invalidate.contains(&old_uuid.to_string()));
}

// ---------------------------------------------------------------------------
// 2. Group-owned vector index: create, search, relocate
// ---------------------------------------------------------------------------

const VEC_ROWS: usize = 384;
const VEC_DIM: usize = 8;
const VEC_FRAGMENT_ROWS: usize = 96;

fn vector_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                VEC_DIM as i32,
            ),
            true,
        ),
    ]))
}

/// Row `r` has the vector `[r, r + 0.01, r + 0.02, ...]`, so the exact nearest
/// neighbours of a row are its nearest row numbers.
fn vector_values() -> Vec<Vec<f32>> {
    (0..VEC_ROWS)
        .map(|row| {
            (0..VEC_DIM)
                .map(|dim| row as f32 + dim as f32 * 0.01)
                .collect()
        })
        .collect()
}

fn vector_batches(schema: &Arc<ArrowSchema>) -> Vec<RecordBatch> {
    let values = vector_values();
    (0..VEC_ROWS.div_ceil(VEC_FRAGMENT_ROWS))
        .map(|fragment| {
            let start = fragment * VEC_FRAGMENT_ROWS;
            let end = (start + VEC_FRAGMENT_ROWS).min(VEC_ROWS);
            let ids = Arc::new(Int32Array::from_iter_values(start as i32..end as i32)) as ArrayRef;
            let flat = Float32Array::from_iter_values(values[start..end].iter().flatten().copied());
            let vectors =
                Arc::new(FixedSizeListArray::try_new_from_values(flat, VEC_DIM as i32).unwrap())
                    as ArrayRef;
            RecordBatch::try_new(schema.clone(), vec![ids, vectors]).unwrap()
        })
        .collect()
}

/// A grouped B table whose group `embedding` owns `id` and `vec` on the
/// registered `is_dataset_root=false` base 1; base 2 is a second false base
/// available as an explicit fast base.
async fn vector_fixture(uri: &str, base1: &StdPath, base2: &StdPath) -> Dataset {
    let schema = vector_schema();
    let batches = vector_batches(&schema);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: VEC_FRAGMENT_ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("embedding", &["id", "vec"], Some(1))],
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", base1.display()),
                    Some("base-1".into()),
                    false,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", base2.display()),
                    Some("base-2".into()),
                    false,
                ),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn exact_top_k(values: &[Vec<f32>], query: &[f32], k: usize) -> HashSet<i32> {
    let mut ranked = values
        .iter()
        .enumerate()
        .map(|(row, vector)| {
            let distance = vector
                .iter()
                .zip(query)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>();
            (distance, row as i32)
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    ranked.into_iter().take(k).map(|(_, row)| row).collect()
}

/// Run one KNN query through the scanner, assert the plan actually uses an ANN
/// index, and return the matched `id` values.
async fn knn_ids(dataset: &Dataset, query: &[f32], k: usize) -> Vec<i32> {
    let query = Float32Array::from(query.to_vec());
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, k)
        .unwrap()
        .minimum_nprobes(2)
        .project(&["id"])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNSubIndex"),
        "KNN must use the ANN index: {plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    batch["id"].as_primitive::<Int32Type>().values().to_vec()
}

async fn assert_knn_recall(dataset: &Dataset, values: &[Vec<f32>], index_type: IndexType) {
    let k = 10;
    let mut hits = 0usize;
    let mut total = 0usize;
    for row in [0usize, 37, 96, 191, 300, 383] {
        let query = &values[row];
        let expected = exact_top_k(values, query, k);
        let returned = knn_ids(dataset, query, k).await;
        assert_eq!(returned.len(), k, "KNN must return {k} rows for row {row}");
        hits += returned.iter().filter(|id| expected.contains(id)).count();
        total += k;
    }
    // Flat IVF probes both partitions and is exact; the PQ codebook is
    // approximate, so it only has to clear the project-wide 0.5 recall floor.
    let minimum = if index_type == IndexType::IvfFlat {
        0.9
    } else {
        0.5
    };
    let recall = hits as f64 / total as f64;
    assert!(
        recall >= minimum,
        "{index_type:?}: recall@{k} = {recall} ({hits}/{total}), expected >= {minimum}"
    );
}

fn assert_vector_artifacts(
    artifacts: &crate::index::artifacts::IndexArtifacts,
    group_id: u32,
    base_id: u32,
    uuid: &Uuid,
    digest: Option<&[u8]>,
) {
    assert_eq!(artifacts.dataset.layout.as_str(), "LB");
    let logical = artifacts
        .logical_index("vec_idx")
        .expect("artifacts list the vector index");
    assert_eq!(logical.column_group_id, Some(group_id));
    assert_eq!(logical.base_id, Some(base_id));
    assert_eq!(logical.segments.len(), 1);
    assert_eq!(logical.segments[0].uuid, uuid.to_string());
    assert_eq!(logical.segments[0].base_id, Some(base_id));
    assert!(
        logical.segments[0].content_digest.is_some(),
        "a B-layout vector segment records a content_digest"
    );
    let expected_digest = digest.map(hex::encode);
    assert_eq!(
        logical.segments[0].content_digest.as_deref(),
        expected_digest.as_deref()
    );
    assert!(
        logical.segments[0]
            .files
            .as_ref()
            .is_some_and(|files| !files.is_empty() && files.iter().all(|f| f.digest.is_some())),
        "the vector segment's files must record digests"
    );
    let group_artifact = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == group_id)
        .expect("artifacts list the embedding group");
    assert!(
        group_artifact
            .index_names
            .iter()
            .any(|name| name == "vec_idx")
    );
    assert!(
        artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::DigestUnavailable),
        "a fresh vector segment must not be reported digest-less: {:?}",
        artifacts.warnings
    );
}

/// Build a group-owned IVF index over a grouped vector column, verify KNN
/// recall through it, then relocate it to an explicit fast base (a same-UUID,
/// same-digest relocation) and search again. A non-root group's index may not
/// move to the dataset root.
#[rstest]
#[case::ivf_flat(IndexType::IvfFlat)]
#[case::ivf_pq(IndexType::IvfPq)]
#[tokio::test]
async fn group_owned_vector_index_is_placed_searched_and_relocated(#[case] index_type: IndexType) {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let mut dataset = vector_fixture(uri, base1.path(), base2.path()).await;
    let group_id = group_info(&dataset, "embedding").group_id;
    let params = match index_type {
        IndexType::IvfFlat => VectorIndexParams::ivf_flat(2, MetricType::L2),
        IndexType::IvfPq => VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50),
        _ => unreachable!("only IVF Flat and IVF PQ are exercised"),
    };

    let created = dataset
        .create_group_index(
            group_id,
            &["vec"],
            index_type,
            Some("vec_idx".to_string()),
            &params,
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.column_group_id, Some(group_id));
    assert_eq!(
        created.base_id,
        Some(1),
        "create_group_index defaults to the group's data base"
    );
    let created_files = created
        .files
        .clone()
        .expect("a B-layout vector segment persists its file list");
    assert!(!created_files.is_empty());
    assert!(
        created_files.iter().all(|file| file
            .digest
            .as_ref()
            .is_some_and(|digest| digest.len() == 32)),
        "vector segment files must record 32-byte digests"
    );
    assert_eq!(
        created.content_digest.as_deref(),
        Some(content_digest_of(&created_files).unwrap().as_slice())
    );
    let uuid = created.uuid;
    let digest = created.content_digest.clone();

    // Group object and placement on base 1; nothing on the root or base 2.
    let group_object = group_object(&dataset, group_id).await;
    let owned = group_object
        .indices
        .iter()
        .find(|index| index.name == "vec_idx")
        .expect("the group object carries the group-owned vector index");
    assert_eq!(owned.uuid, uuid);
    assert_eq!(owned.base_id, Some(1));
    assert_eq!(owned.column_group_id, Some(group_id));
    let base1_dir = base1.path().join(uuid.to_string());
    assert!(
        created_files
            .iter()
            .all(|file| base1_dir.join(file.path.as_str()).is_file()),
        "vector index files must be written on base 1"
    );
    assert!(
        !root.path().join("_indices").join(uuid.to_string()).exists(),
        "a base-local vector build must not write under the dataset root"
    );
    assert!(!base2.path().join(uuid.to_string()).exists());

    let values = vector_values();
    assert_knn_recall(&dataset, &values, index_type).await;

    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_vector_artifacts(&artifacts, group_id, 1, &uuid, digest.as_deref());

    // Relocate to an explicit fast base: same UUID, owner, files and digest.
    let before_move = dataset.version_id();
    dataset.move_index_to_base("vec_idx", 2).await.unwrap();
    assert_eq!(dataset.version_id(), before_move + 1);
    let moved = single_index(&dataset, "vec_idx").await;
    assert_eq!(moved.uuid, uuid, "relocation keeps the segment UUID");
    assert_eq!(moved.column_group_id, Some(group_id));
    assert_eq!(moved.base_id, Some(2));
    assert_eq!(moved.content_digest, digest);
    assert_eq!(moved.files, created.files);
    assert!(
        created_files.iter().all(|file| base2
            .path()
            .join(uuid.to_string())
            .join(file.path.as_str())
            .is_file()),
        "relocation copies the same files to base 2"
    );
    assert!(
        created_files
            .iter()
            .all(|file| base1_dir.join(file.path.as_str()).is_file()),
        "relocation leaves the old files for the previous version"
    );

    // Searching uses the relocated index and still matches a scan.
    assert_knn_recall(&dataset, &values, index_type).await;

    let moved_artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_vector_artifacts(&moved_artifacts, group_id, 2, &uuid, digest.as_deref());
    let diff = dataset
        .index_artifact_diff(before_move, dataset.version_id())
        .await
        .unwrap();
    let change = diff
        .changed
        .iter()
        .find(|entry| entry.uuid == uuid.to_string())
        .expect("the relocation shows up as a changed segment");
    assert_eq!(change.change_kind, ChangeKind::Relocation);
    assert_eq!(change.old.base_id, Some(1));
    assert_eq!(change.new.base_id, Some(2));
    assert_eq!(change.new_owner, Some(group_id));
    assert!(
        diff.prewarm_plan().prewarm.contains(&uuid.to_string()),
        "a relocation suggests a prewarm"
    );

    // A non-root group's index has no root placement.
    let version_before_root = dataset.version_id();
    let error = dataset.move_index_to_root("vec_idx").await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("non-root column group"),
        "unexpected error: {error}"
    );
    assert_eq!(dataset.version_id(), version_before_root);
    let unchanged = single_index(&dataset, "vec_idx").await;
    assert_eq!(unchanged.base_id, Some(2));

    // The relocated index reads back after reopening.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), dataset.version_id());
    assert_knn_recall(&reopened, &values, index_type).await;
}

// ---------------------------------------------------------------------------
// 3. R-16c: retained/tag UUID collision
// ---------------------------------------------------------------------------

/// R-16c on the supported write surface: the tagged UUID is not reusable.
///
/// A caller-supplied UUID is refused before any write (even though `X` is no
/// longer in the current manifest), and rebuilding the index mints a fresh
/// server-generated UUID, so the tagged segment's directory is never reused or
/// overwritten and the tagged version keeps reading its own index. No
/// retained/tag scan is needed or performed for this.
#[tokio::test]
async fn tag_only_index_uuid_is_refused_for_new_writes() {
    let root = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let mut dataset = grouped_fixture(uri, base.path(), 4).await;
    let group_id = group_info(&dataset, "g").group_id;
    let created = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("base_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    let uuid = created.uuid;
    let tagged_version = dataset.version_id();
    let index_dir = base.path().join(uuid.to_string());
    let files_before = files_under(&index_dir);
    assert!(!files_before.is_empty());
    dataset.tags().create("keep", tagged_version).await.unwrap();
    dataset.drop_index("base_idx").await.unwrap();
    let dropped_version = dataset.version_id();
    assert!(
        dataset
            .load_indices_by_name("base_idx")
            .await
            .unwrap()
            .is_empty()
    );

    // 1) Through the supported API, asking for the tagged UUID is refused
    //    before anything is written or committed.
    let error = dataset
        .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
        .name("base_idx".to_string())
        .index_uuid(uuid)
        .await
        .expect_err("a caller-supplied UUID must be refused on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error.to_string().contains("caller-supplied index UUID"),
        "unexpected error: {error}"
    );
    assert_eq!(dataset.version_id(), dropped_version);
    assert_eq!(
        files_under(&index_dir),
        files_before,
        "a refused caller-UUID write must not touch the tagged directory"
    );
    assert!(
        dataset
            .load_indices_by_name("base_idx")
            .await
            .unwrap()
            .is_empty()
    );

    // 2) A rebuild of the same logical index mints a fresh UUID: the tagged
    //    UUID's directory is neither reused nor overwritten.
    let rebuilt = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("base_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    assert_ne!(
        rebuilt.uuid, uuid,
        "a rebuild must mint a fresh server-generated UUID"
    );
    assert_eq!(rebuilt.base_id, Some(1));
    assert_eq!(rebuilt.column_group_id, Some(group_id));
    assert!(rebuilt.content_digest.is_some());
    assert!(
        base.path().join(rebuilt.uuid.to_string()).is_dir(),
        "the rebuilt segment writes its own directory"
    );
    assert_eq!(
        files_under(&index_dir),
        files_before,
        "the tagged UUID's directory must stay untouched by the rebuild"
    );

    // 3) The tagged version still reads through segment X, while the current
    //    version reads through the rebuilt segment.
    let tagged = dataset.checkout_version("keep").await.unwrap();
    let tagged_index = single_index(&tagged, "base_idx").await;
    assert_eq!(tagged_index.uuid, uuid);
    assert_eq!(tagged_index.column_group_id, Some(group_id));
    assert_val_index_matches_scan(&tagged, "base_idx", "tagged version").await;
    assert_eq!(single_index(&dataset, "base_idx").await.uuid, rebuilt.uuid);
    assert_val_index_matches_scan(&dataset, "base_idx", "current version").await;

    // 4) Artifacts agree: the tag names X and the current version names the
    //    rebuilt UUID; the dropped version in between had no such index.
    let tagged_artifacts = dataset.index_artifacts(Some(tagged_version)).await.unwrap();
    let tagged_logical = tagged_artifacts
        .logical_index("base_idx")
        .expect("tagged artifacts list base_idx");
    assert_eq!(tagged_logical.segments[0].uuid, uuid.to_string());
    assert_eq!(tagged_logical.column_group_id, Some(group_id));
    assert_eq!(tagged_logical.base_id, Some(1));

    let dropped_artifacts = dataset
        .index_artifacts(Some(dropped_version))
        .await
        .unwrap();
    assert!(
        dropped_artifacts.logical_index("base_idx").is_none(),
        "the current manifest had no base_idx after the drop"
    );

    let artifacts = dataset.index_artifacts(None).await.unwrap();
    let logical = artifacts
        .logical_index("base_idx")
        .expect("current artifacts list base_idx");
    assert_eq!(logical.segments.len(), 1);
    assert_eq!(logical.segments[0].uuid, rebuilt.uuid.to_string());
    assert_eq!(logical.column_group_id, Some(group_id));
    assert_eq!(logical.base_id, Some(1));
    let rebuilt_digest = rebuilt.content_digest.as_deref().map(hex::encode);
    assert_eq!(
        logical.segments[0].content_digest.as_deref(),
        rebuilt_digest.as_deref()
    );
}

/// R-16c residual, pinned as documented: with the retained/tag scan removed
/// (B-16 A), a raw V2 `AddIndexSegment` is trusted/internal -- it can publish a
/// new logical segment under a UUID that is only live in a tag, because apply
/// and commit check the current manifest and never scan retained/tag versions
/// (nor the target directory, which only the supported write path checks).
///
/// The raw path is not a public surface: the supported API refuses
/// caller-supplied UUIDs (previous test), and server-minted UUIDs never reuse a
/// directory that has objects. This test pins the actual residual behavior and
/// the one guard that still applies: a UUID that is *currently* live is
/// refused unless it is a same-content relocation.
#[tokio::test]
async fn raw_v2_segment_reusing_a_tag_only_uuid_is_a_documented_residual() {
    let root = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let mut dataset = grouped_fixture(uri, base.path(), 4).await;
    let group_id = group_info(&dataset, "g").group_id;
    let created = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("base_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    let tagged_uuid = created.uuid;
    let tagged_version = dataset.version_id();
    let index_dir = base.path().join(tagged_uuid.to_string());
    let files_before = files_under(&index_dir);
    assert!(!files_before.is_empty());
    dataset.tags().create("keep", tagged_version).await.unwrap();
    dataset.drop_index("base_idx").await.unwrap();
    assert!(
        dataset
            .load_indices_by_name("base_idx")
            .await
            .unwrap()
            .is_empty()
    );

    // Build the raw action from the tagged segment: same UUID and bytes, a new
    // logical name, the current fragments and the current read version. The
    // tagged directory is still on the base.
    let tagged = dataset.checkout_version("keep").await.unwrap();
    let old = single_index(&tagged, "base_idx").await;
    let mut parts = AddIndexSegmentParts::try_from(&old).unwrap();
    parts.name = "revived_idx".to_string();
    let current_fragments = dataset
        .get_fragments()
        .iter()
        .map(|fragment| Ref::Committed(fragment.id() as u64))
        .collect::<Vec<_>>();
    parts.covered_fragments = Some(current_fragments);
    parts.dataset_version = Some(dataset.version_id());
    let segment = AddIndexSegment::try_new_unchecked(parts).unwrap();

    let read_version = dataset.version_id();
    let transaction = Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "reuse_tagged_uuid",
            vec![Action::AddIndexSegment(segment)],
        )])),
        None,
    );
    let committed = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .expect("the raw V2 path is trusted/internal: no retained/tag scan rejects the reuse");
    dataset = committed;
    assert_eq!(dataset.version_id(), read_version + 1);

    // The current manifest now names the tagged UUID under a new logical name.
    let revived = single_index(&dataset, "revived_idx").await;
    assert_eq!(revived.uuid, tagged_uuid);
    assert_eq!(revived.column_group_id, Some(group_id));
    assert_eq!(revived.base_id, Some(1));
    assert_eq!(revived.files, old.files);
    assert_eq!(revived.content_digest, old.content_digest);

    // The tagged version keeps its own metadata and files: the raw commit
    // published metadata only and did not overwrite the directory.
    let tagged_again = dataset.checkout_version("keep").await.unwrap();
    let tagged_index = single_index(&tagged_again, "base_idx").await;
    assert_eq!(tagged_index.uuid, tagged_uuid);
    assert_eq!(tagged_index.name, "base_idx");
    assert_eq!(
        files_under(&index_dir),
        files_before,
        "the raw metadata commit must not touch the tagged directory"
    );
    assert_val_index_matches_scan(&tagged_again, "base_idx", "tagged version").await;

    // The one UUID rule still enforced: a UUID that is live in the current
    // manifest may not be reused for different metadata or content.
    let mut reused_parts = AddIndexSegmentParts::try_from(&revived).unwrap();
    reused_parts.name = "alias_idx".to_string();
    reused_parts.dataset_version = Some(dataset.version_id());
    let reused = AddIndexSegment::try_new_unchecked(reused_parts).unwrap();
    let current_uuid_error = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "reuse_current_uuid",
                vec![Action::AddIndexSegment(reused)],
            )])),
            None,
        ))
        .await
        .expect_err("a live UUID cannot be reused for a different logical segment");
    assert!(
        matches!(current_uuid_error, Error::InvalidInput { .. }),
        "{current_uuid_error:?}"
    );
    assert!(
        current_uuid_error
            .to_string()
            .contains("is already part of the dataset and cannot be replaced"),
        "unexpected error: {current_uuid_error}"
    );
    assert_eq!(dataset.version_id(), read_version + 1);
}

// ---------------------------------------------------------------------------
// 4. #12768: non-empty LB + unknown field 28, bit 27 refused as promotion
// ---------------------------------------------------------------------------

/// Encode the current non-empty LB manifest as its wire root with extra
/// `flags` and append an unknown length-delimited field 28.
///
/// The in-memory manifest is reassembled (its fragments already carry the group
/// data files, and reassembly rejects a root that repeats them), so the wire
/// root is rebuilt by dropping the group files from the root fragments; the
/// group object supplies them on reassembly.
///
/// PROVISIONAL (#12768): upstream `#12768` claims Manifest field 28 for
/// `field_promotions` and feature bit 27 for `FLAG_TYPE_PROMOTION`; neither is
/// implemented or allocated in this build. The helper therefore only encodes
/// field 28 as an unknown wire field (a tiny message with field 1 = 1) to pin
/// protobuf unknown-field tolerance on an existing manifest; it makes no claim
/// about the field's schema.
fn manifest_with_unknown_field_28(dataset: &Dataset, flags: u64) -> Vec<u8> {
    let mut manifest = dataset.manifest().clone();
    for fragment in Arc::make_mut(&mut manifest.fragments).iter_mut() {
        fragment.files.clear();
    }
    manifest.reader_feature_flags |= flags;
    manifest.writer_feature_flags |= flags;
    let mut bytes = lance_table::format::pb::Manifest::from(&manifest).encode_to_vec();
    // Field 28, wire type 2 (length-delimited), payload `08 01`.
    bytes.extend_from_slice(&[0xE2, 0x01, 0x02, 0x08, 0x01]);
    bytes
}

/// `#12768` coexistence: an unknown field 28 is tolerated on a *non-empty* LB
/// manifest while bit 27 is still refused as the reserved
/// `FLAG_TYPE_PROMOTION` bit (never diagnosed as the retired 7A prototype).
///
/// `DatasetBuilder::with_serialized_manifest` deliberately refuses a non-empty
/// LB manifest ("must be reassembled with its group objects before it can be
/// passed by bytes"), so the non-empty case is exercised at the decode layers
/// the real loader uses: protobuf decode tolerates field 28, `Manifest::try_from`
/// validates the B invariants, `ensure_can_read_manifest` validates the paired
/// layout flag, and reassembly rebuilds the full fragment list from the group
/// objects. The empty-LB `with_serialized_manifest` end-to-end case lives in
/// `column_group_wp9_gaps`.
#[tokio::test]
async fn unknown_field_28_is_tolerated_on_a_non_empty_lb_manifest() {
    let root = tempfile::tempdir().unwrap();
    let base = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let mut dataset = grouped_fixture(uri, base.path(), 2).await;
    let group_id = group_info(&dataset, "g").group_id;
    dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("val_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    assert!(!dataset.manifest().column_groups.is_empty());
    assert!(!dataset.manifest().column_manifests.is_empty());
    let groups = dataset.manifest().column_groups.clone();
    let refs = dataset.manifest().column_manifests.clone();
    let high_water = dataset.manifest().max_column_group_id;
    let before = files_under(root.path());

    // Non-empty LB (layout flag set, definitions/refs/group object present)
    // plus an unknown field 28: the message decodes, validates and reassembles.
    let bytes = manifest_with_unknown_field_28(&dataset, 0);
    let proto = lance_table::format::pb::Manifest::decode(bytes.as_slice()).unwrap();
    let decoded = Manifest::try_from(proto).unwrap();
    ensure_can_read_manifest(&decoded).unwrap();
    assert!(
        decoded.has_column_groups(),
        "the paired layout flag classifies the manifest as the B layout"
    );
    assert_eq!(decoded.column_groups, groups);
    assert_eq!(decoded.column_manifests, refs);
    assert_eq!(decoded.max_column_group_id, high_water);

    let group = group_object(&dataset, group_id).await;
    assert!(!group.fragments.is_empty());
    let reassembled = decoded.reassemble_column_groups(&[group]).unwrap();
    assert_eq!(
        reassembled.fragments,
        dataset.manifest().fragments,
        "reassembly from the decoded manifest must rebuild every grouped data file"
    );
    assert_eq!(reassembled.column_groups, groups);
    assert_eq!(reassembled.column_manifests, refs);

    // Round-tripping the known fields is unaffected by the dropped unknown field.
    let reencoded = lance_table::format::pb::Manifest::from(&decoded).encode_to_vec();
    let roundtrip = Manifest::try_from(
        lance_table::format::pb::Manifest::decode(reencoded.as_slice()).unwrap(),
    )
    .unwrap();
    assert_eq!(roundtrip, decoded);

    // The stored dataset is untouched and reads through its group-owned index.
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2 * ROWS);
    assert_val_index_matches_scan(&dataset, "val_idx", "non-empty LB + field 28").await;

    // Bit 27 on the same non-empty LB manifest is refused as #12768's reserved
    // bit, never as an old prototype layout.
    for flags in [
        FLAG_TYPE_PROMOTION,
        FLAG_TYPE_PROMOTION | FLAG_COLUMN_GROUP_LAYOUT,
    ] {
        let bytes = manifest_with_unknown_field_28(&dataset, flags);
        let proto = lance_table::format::pb::Manifest::decode(bytes.as_slice()).unwrap();
        let decoded = Manifest::try_from(proto).unwrap();
        let error = ensure_can_read_manifest(&decoded).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("2^27") || message.contains("FLAG_TYPE_PROMOTION"),
            "the error must name the reserved bit: {message}"
        );
        assert!(
            !message.contains("prototype") && !message.contains("retired"),
            "bit 27 is #12768's reserved bit and must not be diagnosed as an old port: {message}"
        );
    }

    assert_eq!(
        files_under(root.path()),
        before,
        "a refused load must not touch objects"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), dataset.version_id());
    assert_eq!(reopened.count_rows(None).await.unwrap(), 2 * ROWS);
}

/// Build a grouped vector table whose dataset root and two registered bases
/// live in separate object-store locations. With different `shared-memory://`
/// or `oss://` buckets, one location cannot read another's objects, which
/// mirrors the multi-bucket cloud layout where root and base credentials and
/// endpoints differ.
async fn vector_fixture_for_uris(root_uri: &str, base1_uri: &str, base2_uri: &str) -> Dataset {
    let schema = vector_schema();
    let batches = vector_batches(&schema);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        root_uri,
        Some(WriteParams {
            max_rows_per_file: VEC_FRAGMENT_ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("embedding", &["id", "vec"], Some(1))],
            initial_bases: Some(vec![
                BasePath::new(1, base1_uri.to_string(), Some("base-1".into()), false),
                BasePath::new(2, base2_uri.to_string(), Some("base-2".into()), false),
            ]),
            // Different authorities are independent buckets; authorize both
            // explicitly, as a deployment would with per-bucket credentials.
            base_store_params: Some(HashMap::from([
                (base1_uri.to_string(), StorageParams::default()),
                (base2_uri.to_string(), StorageParams::default()),
            ])),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn shared_memory_vector_fixture() -> (Dataset, String, String, String) {
    let id = Uuid::new_v4();
    let root_uri = format!("shared-memory://cg-root-{id}/table");
    let base1_uri = format!("shared-memory://cg-base1-{id}/base");
    let base2_uri = format!("shared-memory://cg-base2-{id}/base");
    let dataset = vector_fixture_for_uris(&root_uri, &base1_uri, &base2_uri).await;
    (dataset, root_uri, base1_uri, base2_uri)
}

/// Real OSS locations under the deployment's three buckets, scoped by a unique
/// run prefix so repeated runs and tests never share keys. Returns `None` when
/// the real-OSS environment is not configured.
fn real_oss_uris(tag: &str) -> Option<(String, String, String)> {
    let root = std::env::var("LANCE_OSS_ROOT").ok()?;
    let base1 = std::env::var("LANCE_OSS_BASE_1").ok()?;
    let base2 = std::env::var("LANCE_OSS_BASE_2").ok()?;
    let run = Uuid::new_v4();
    let leaf = |base: &str, role: &str| {
        format!("{}/real-oss-{tag}-{run}/{role}", base.trim_end_matches('/'))
    };
    Some((
        leaf(&root, "root"),
        leaf(&base1, "base1"),
        leaf(&base2, "base2"),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn run_base_local_ivf_build(
    dataset: &mut Dataset,
    root_uri: &str,
    base1_uri: &str,
    base2_uri: &str,
    explicit_base: Option<u32>,
    expected_base: u32,
    index_type: IndexType,
    label: &str,
) {
    let group_id = group_info(dataset, "embedding").group_id;
    let params = match index_type {
        IndexType::IvfFlat => VectorIndexParams::ivf_flat(2, MetricType::L2),
        IndexType::IvfPq => VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50),
        _ => unreachable!("only IVF Flat and IVF PQ are exercised"),
    };

    let created = match explicit_base {
        None => {
            dataset
                .create_group_index(
                    group_id,
                    &["vec"],
                    index_type,
                    Some("vec_idx".to_string()),
                    &params,
                    false,
                    None,
                )
                .await
        }
        Some(base) => {
            dataset
                .create_index_on_base(
                    &["vec"],
                    index_type,
                    Some("vec_idx".to_string()),
                    &params,
                    false,
                    base,
                )
                .await
        }
    }
    .unwrap_or_else(|error| {
        panic!(
            "{label}: base-local {index_type:?} build on bucket {expected_base} must succeed \
             with isolated object stores, got: {error}"
        )
    });
    assert_eq!(created.base_id, Some(expected_base));
    assert_eq!(
        created.column_group_id,
        Some(group_id),
        "the complete dependency set belongs to the embedding group"
    );
    let created_files = created
        .files
        .as_deref()
        .expect("a B-layout vector segment persists its file list");
    assert!(!created_files.is_empty());

    // Every file must exist on the target base's bucket and not at the same key
    // in the root bucket (the two bases share the path prefix `base` in their
    // own buckets, so a root-store write would land under the root bucket).
    let base_store = dataset.storage(Some(expected_base)).await.unwrap();
    let base_dir = dataset
        .index_dir_for_base(Some(expected_base))
        .unwrap()
        .join(created.uuid.to_string());
    let root_store = dataset.storage(None).await.unwrap();
    for file in created_files {
        let path = base_dir.clone().join(file.path.as_str());
        assert!(
            base_store.exists(&path).await.unwrap(),
            "{label}: file '{}' must be written through base {expected_base}'s store",
            file.path
        );
        assert!(
            !root_store.exists(&path).await.unwrap(),
            "{label}: file '{}' must not be written into the root bucket at '{}'",
            file.path,
            path
        );
        assert!(
            file.digest
                .as_ref()
                .is_some_and(|digest| digest.len() == 32),
            "{label}: the digest pass must read the file back from the target base store"
        );
    }

    // Reopen from the root bucket with the per-bucket bindings: the reader
    // resolves the segment's base store from metadata, so the files must be
    // readable through that base alone.
    let reopened = crate::dataset::DatasetBuilder::from_uri(root_uri)
        .with_base_store_params(base1_uri, StorageParams::default())
        .with_base_store_params(base2_uri, StorageParams::default())
        .load()
        .await
        .unwrap();
    assert_knn_recall(&reopened, &vector_values(), index_type).await;

    // Even without populated details, the fallback inference must read the
    // segment's files from the owning base rather than the root store.
    let inferred = crate::index::vector::details::infer_vector_index_details(&reopened, &created)
        .await
        .unwrap_or_else(|error| {
            panic!(
                "{label}: inferring details for a base-owned vector segment must read its \
                 base store: {error}"
            )
        });
    assert!(!inferred.value.is_empty());
}

async fn run_base_owned_vector_remap(
    dataset: &mut Dataset,
    root_uri: &str,
    base1_uri: &str,
    base2_uri: &str,
    label: &str,
) {
    let group_id = group_info(dataset, "embedding").group_id;
    let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
    let created = dataset
        .create_group_index(
            group_id,
            &["vec"],
            IndexType::IvfFlat,
            Some("vec_idx".to_string()),
            &params,
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.base_id, Some(1));

    // Defer the remap through a fragment reuse history, then run the explicit
    // column remap that rewrites the segment on its base.
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 1_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset.frag_reuse_index().await.unwrap().is_some(),
        "{label}: deferred compaction must record a fragment reuse history"
    );
    remap_column_index(dataset, &["vec"], Some("vec_idx".to_string()))
        .await
        .unwrap();

    let remapped = single_index(dataset, "vec_idx").await;
    assert_ne!(
        remapped.uuid, created.uuid,
        "{label}: remap writes a fresh segment"
    );
    assert_eq!(remapped.column_group_id, Some(group_id));
    assert_eq!(remapped.base_id, Some(1));
    let files = remapped
        .files
        .as_deref()
        .expect("the remapped segment records its files");
    assert!(!files.is_empty());
    assert!(
        files.iter().all(|file| file
            .digest
            .as_ref()
            .is_some_and(|digest| digest.len() == 32)),
        "{label}: the remap's digest pass must read the replacement from the base store"
    );
    assert_eq!(
        remapped.content_digest.as_deref(),
        Some(content_digest_of(files).unwrap().as_slice())
    );
    let base_store = dataset.storage(Some(1)).await.unwrap();
    let base_dir = dataset
        .index_dir_for_base(Some(1))
        .unwrap()
        .join(remapped.uuid.to_string());
    let root_store = dataset.storage(None).await.unwrap();
    for file in files {
        let path = base_dir.clone().join(file.path.as_str());
        assert!(
            base_store.exists(&path).await.unwrap(),
            "{label}: remapped file '{}' must live in base 1's bucket",
            file.path
        );
        assert!(
            !root_store.exists(&path).await.unwrap(),
            "{label}: remapped file '{}' must not be written into the root bucket",
            file.path
        );
    }

    let reopened = crate::dataset::DatasetBuilder::from_uri(root_uri)
        .with_base_store_params(base1_uri, StorageParams::default())
        .with_base_store_params(base2_uri, StorageParams::default())
        .load()
        .await
        .unwrap();
    assert_knn_recall(&reopened, &vector_values(), IndexType::IvfFlat).await;
}

async fn run_base_local_legacy_ivf_pq_build(
    dataset: &mut Dataset,
    root_uri: &str,
    base1_uri: &str,
    base2_uri: &str,
    label: &str,
) {
    let group_id = group_info(dataset, "embedding").group_id;
    let mut params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50);
    params.version(IndexFileVersion::Legacy);
    let created = dataset
        .create_group_index(
            group_id,
            &["vec"],
            IndexType::IvfPq,
            Some("legacy_vec_idx".to_string()),
            &params,
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.base_id, Some(1));
    assert_eq!(created.column_group_id, Some(group_id));
    let files = created
        .files
        .as_deref()
        .expect("the legacy segment records its file list");
    assert!(!files.is_empty());
    let base_store = dataset.storage(Some(1)).await.unwrap();
    let base_dir = dataset
        .index_dir_for_base(Some(1))
        .unwrap()
        .join(created.uuid.to_string());
    let root_store = dataset.storage(None).await.unwrap();
    for file in files {
        let path = base_dir.clone().join(file.path.as_str());
        assert!(
            base_store.exists(&path).await.unwrap(),
            "{label}: legacy IVF_PQ file '{}' must live in base 1's bucket",
            file.path
        );
        assert!(
            !root_store.exists(&path).await.unwrap(),
            "{label}: legacy IVF_PQ file '{}' must not be written into the root bucket",
            file.path
        );
        assert!(
            file.digest
                .as_ref()
                .is_some_and(|digest| digest.len() == 32),
            "{label}: the legacy build still passes the target-base digest pass"
        );
    }
    let reopened = crate::dataset::DatasetBuilder::from_uri(root_uri)
        .with_base_store_params(base1_uri, StorageParams::default())
        .with_base_store_params(base2_uri, StorageParams::default())
        .load()
        .await
        .unwrap();
    assert_knn_recall(&reopened, &vector_values(), IndexType::IvfPq).await;
}

/// A base-local vector build must write its files through the target base's
/// object store, not the dataset root's. The local-filesystem tests above pass
/// either way because a root `LocalFileSystem` store can read and write any
/// absolute local path; in a multi-bucket deployment the root store would write
/// the IVF files into the root bucket, and the digest pass on the target base
/// would then fail with not-found.
#[rstest]
#[case::group_index_ivf_flat(None, 1, IndexType::IvfFlat)]
#[case::group_index_ivf_pq(None, 1, IndexType::IvfPq)]
#[case::index_on_base_ivf_flat(Some(2), 2, IndexType::IvfFlat)]
#[case::index_on_base_ivf_pq(Some(2), 2, IndexType::IvfPq)]
#[tokio::test]
async fn base_local_ivf_build_writes_to_the_target_bucket(
    #[case] explicit_base: Option<u32>,
    #[case] expected_base: u32,
    #[case] index_type: IndexType,
) {
    let (mut dataset, root_uri, base1_uri, base2_uri) = shared_memory_vector_fixture().await;
    run_base_local_ivf_build(
        &mut dataset,
        &root_uri,
        &base1_uri,
        &base2_uri,
        explicit_base,
        expected_base,
        index_type,
        "shared-memory",
    )
    .await;
}

/// Remapping a base-owned vector index must write its replacement on the same
/// base. This exercises the incremental/remap vector builder (`new_remapper`)
/// on isolated buckets: with a root-store writer the replacement lands in the
/// root bucket and the merge/digest pass on the base store cannot find it.
#[tokio::test]
async fn base_owned_vector_remap_writes_to_the_target_bucket() {
    let (mut dataset, root_uri, base1_uri, base2_uri) = shared_memory_vector_fixture().await;
    run_base_owned_vector_remap(
        &mut dataset,
        &root_uri,
        &base1_uri,
        &base2_uri,
        "shared-memory",
    )
    .await;
}

/// The legacy `IndexFileVersion::Legacy` IVF_PQ writer is still publicly
/// selectable through `VectorIndexParams::version`. It must follow the same
/// base-local write target as the current format instead of writing the index
/// directory into the root bucket.
#[tokio::test]
async fn base_local_legacy_ivf_pq_build_writes_to_the_target_bucket() {
    let (mut dataset, root_uri, base1_uri, base2_uri) = shared_memory_vector_fixture().await;
    run_base_local_legacy_ivf_pq_build(
        &mut dataset,
        &root_uri,
        &base1_uri,
        &base2_uri,
        "shared-memory",
    )
    .await;
}

/// Real-OSS counterpart of the four `base_local_ivf_build_writes_to_the_target_bucket`
/// cases. Requires `LANCE_OSS_ROOT`, `LANCE_OSS_BASE_1`, `LANCE_OSS_BASE_2` and
/// OSS credentials (`OSS_ACCESS_KEY_ID`/`OSS_ACCESS_KEY_SECRET`/`OSS_REGION`/
/// `OSS_ENDPOINT`).
#[ignore = "real OSS multi-bucket; requires LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 and OSS_* credentials"]
#[allow(clippy::print_stdout, clippy::print_stderr)]
#[tokio::test]
async fn real_oss_base_local_ivf_builds_write_to_the_target_buckets() {
    for (explicit_base, expected_base, index_type) in [
        (None, 1, IndexType::IvfFlat),
        (None, 1, IndexType::IvfPq),
        (Some(2), 2, IndexType::IvfFlat),
        (Some(2), 2, IndexType::IvfPq),
    ] {
        let Some((root_uri, base1_uri, base2_uri)) = real_oss_uris("build") else {
            eprintln!("skipped: LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 are not set");
            return;
        };
        println!(
            "REAL_OSS vector build case explicit_base={explicit_base:?} expected_base={expected_base} type={index_type:?} root={root_uri}"
        );
        let mut dataset = vector_fixture_for_uris(&root_uri, &base1_uri, &base2_uri).await;
        run_base_local_ivf_build(
            &mut dataset,
            &root_uri,
            &base1_uri,
            &base2_uri,
            explicit_base,
            expected_base,
            index_type,
            "real-oss",
        )
        .await;
    }
}

/// Real-OSS counterpart of the base-owned vector remap test.
#[ignore = "real OSS multi-bucket; requires LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 and OSS_* credentials"]
#[allow(clippy::print_stdout, clippy::print_stderr)]
#[tokio::test]
async fn real_oss_base_owned_vector_remap_writes_to_the_target_bucket() {
    let Some((root_uri, base1_uri, base2_uri)) = real_oss_uris("remap") else {
        eprintln!("skipped: LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 are not set");
        return;
    };
    println!("REAL_OSS vector remap root={root_uri}");
    let mut dataset = vector_fixture_for_uris(&root_uri, &base1_uri, &base2_uri).await;
    run_base_owned_vector_remap(&mut dataset, &root_uri, &base1_uri, &base2_uri, "real-oss").await;
}

/// Real-OSS counterpart of the Legacy IVF_PQ base-local build test.
#[ignore = "real OSS multi-bucket; requires LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 and OSS_* credentials"]
#[allow(clippy::print_stdout, clippy::print_stderr)]
#[tokio::test]
async fn real_oss_base_local_legacy_ivf_pq_build_writes_to_the_target_bucket() {
    let Some((root_uri, base1_uri, base2_uri)) = real_oss_uris("legacy") else {
        eprintln!("skipped: LANCE_OSS_ROOT/LANCE_OSS_BASE_1/2 are not set");
        return;
    };
    println!("REAL_OSS legacy IVF_PQ build root={root_uri}");
    let mut dataset = vector_fixture_for_uris(&root_uri, &base1_uri, &base2_uri).await;
    run_base_local_legacy_ivf_pq_build(&mut dataset, &root_uri, &base1_uri, &base2_uri, "real-oss")
        .await;
}

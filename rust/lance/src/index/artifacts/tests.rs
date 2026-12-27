// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP6 C6 tests: read-only index artifact listing, version diff, cache key
//! fields and prewarm mapping.
//!
//! The grouped fixtures use three column groups over multiple false bases and
//! the dataset root, plus ungrouped columns, so every ownership/placement shape
//! (root group, non-root co-located, explicit fast base, root/global) is
//! exercised against a real `Dataset`. One legacy (L0) fixture covers digest-less
//! read-only compatibility and the `unknown` change kind.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::*;

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    StringArray, StructArray,
};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, InvertedIndexParams, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use lance_table::format::{
    BasePath, DataFile, DataStorageFormat, Fragment, IndexMetadata, Manifest, ManifestBuildConfig,
    is_detached_version,
};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use lance_table::transaction::action::{
    Action, AdjustIndexCoverage, AdjustIndexCoverageParts, CompositeOperation, FieldRef, UserStep,
};

use crate::Dataset;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::refs::Ref;
use crate::dataset::transaction::{Operation, Transaction, UpdateMap, UpdateMapEntry};
use crate::dataset::{ColumnGroupMode, CommitBuilder, CreateColumnGroupSpec, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;

const ROWS: usize = 8;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn test_schema() -> Arc<ArrowSchema> {
    let nested = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
    ]);
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a1", DataType::Int32, true),
        ArrowField::new("a2", DataType::Int32, true),
        ArrowField::new("b1", DataType::Int32, true),
        ArrowField::new("b2", DataType::Int32, true),
        ArrowField::new("c1", DataType::Int32, true),
        ArrowField::new("c2", DataType::Int32, true),
        ArrowField::new("s", DataType::Struct(nested), true),
        ArrowField::new("u", DataType::Int32, true),
        ArrowField::new("v", DataType::Int32, true),
        complete_blob_v2_field("blob", true),
    ]))
}

fn test_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let ints = |offset: i32| -> ArrayRef {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(move |row| (fragment * 100) as i32 + offset + row as i32),
                ))
            };
            let nested = Fields::from(vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ]);
            let s = Arc::new(StructArray::new(nested, vec![ints(0), ints(1)], None)) as ArrayRef;
            let blob = complete_blob_v2_array(
                (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
                vec![None; ROWS],
                vec![None; ROWS],
                vec![None; ROWS],
                None,
            );
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    ints(0),
                    ints(10),
                    ints(20),
                    ints(30),
                    ints(40),
                    ints(50),
                    s,
                    ints(60),
                    ints(70),
                    blob,
                ],
            )
            .unwrap()
        })
        .collect()
}

fn open_base(base_id: u32, path: &Path, is_dataset_root: bool) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(format!("wp6-c6-base-{base_id}")),
        is_dataset_root,
    )
}

/// A grouped table with three groups and five registered bases:
///
/// * `nonroot` owns `a1`, `a2` on false base 1;
/// * `rootgroup` owns `b1`, `b2` at the dataset root;
/// * `far` owns `c1`, `c2`, `s`, `u`, `v` on false base 2;
/// * false bases 4 and 5 are additional Q4 targets;
/// * true base 3 (`is_dataset_root=true`) must never receive a write;
/// * `blob` is a blob column, which stays ungrouped at the root.
struct GroupedFixture {
    dataset: Dataset,
    base1: tempfile::TempDir,
    base2: tempfile::TempDir,
    base3: tempfile::TempDir,
    base4: tempfile::TempDir,
    base5: tempfile::TempDir,
}

async fn grouped_dataset(uri: &str, fragments: usize) -> GroupedFixture {
    grouped_dataset_with(uri, fragments, false).await
}

async fn grouped_dataset_with(
    uri: &str,
    fragments: usize,
    enable_table_uuid: bool,
) -> GroupedFixture {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base3 = tempfile::tempdir().unwrap();
    let base4 = tempfile::tempdir().unwrap();
    let base5 = tempfile::tempdir().unwrap();
    let schema = test_schema();
    let batches = test_batches(&schema, fragments);
    let spec = |name: &str, columns: &[&str], base_id: Option<u32>| CreateColumnGroupSpec {
        name: Some(name.to_string()),
        version: Some("v1".to_string()),
        columns: columns.iter().map(|column| column.to_string()).collect(),
        base_id,
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                spec("nonroot", &["a1", "a2"], Some(1)),
                spec("rootgroup", &["b1", "b2"], None),
                spec("far", &["c1", "c2", "s", "u", "v"], Some(2)),
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), false),
                open_base(2, base2.path(), false),
                open_base(3, base3.path(), true),
                open_base(4, base4.path(), false),
                open_base(5, base5.path(), false),
            ]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            enable_table_uuid,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    GroupedFixture {
        dataset,
        base1,
        base2,
        base3,
        base4,
        base5,
    }
}

async fn l0_dataset(uri: &str, fragments: usize) -> (Dataset, tempfile::TempDir) {
    let base = tempfile::tempdir().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]));
    let batches: Vec<RecordBatch> = (0..fragments)
        .map(|fragment| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + row) as i32),
                    )) as ArrayRef,
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + row * 10) as i32),
                    )) as ArrayRef,
                ],
            )
            .unwrap()
        })
        .collect();
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            initial_bases: Some(vec![open_base(1, base.path(), false)]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (dataset, base)
}

fn group_id(dataset: &Dataset, name: &str) -> u32 {
    dataset
        .manifest
        .column_groups
        .iter()
        .find(|definition| definition.name == name)
        .unwrap_or_else(|| panic!("missing column group {name}"))
        .group_id
}

fn field_id(dataset: &Dataset, name: &str) -> i32 {
    dataset
        .schema()
        .field(name)
        .unwrap_or_else(|| panic!("missing field {name}"))
        .id
}

async fn create_btree(dataset: &mut Dataset, columns: &[&str], name: &str) -> IndexMetadata {
    dataset
        .create_index(
            columns,
            IndexType::BTree,
            Some(name.to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap()
}

async fn create_btree_on_base(
    dataset: &mut Dataset,
    columns: &[&str],
    name: &str,
    base: u32,
) -> IndexMetadata {
    dataset
        .create_index_on_base(
            columns,
            IndexType::BTree,
            Some(name.to_string()),
            &ScalarIndexParams::default(),
            true,
            base,
        )
        .await
        .unwrap()
}

async fn create_group_btree(
    dataset: &mut Dataset,
    group_id: u32,
    columns: &[&str],
    name: &str,
    base: Option<u32>,
) -> IndexMetadata {
    dataset
        .create_group_index(
            group_id,
            columns,
            IndexType::BTree,
            Some(name.to_string()),
            &ScalarIndexParams::default(),
            true,
            base,
        )
        .await
        .unwrap()
}

/// Snapshot every file under the given roots (path -> size), for read-only
/// assertions that no object was written or removed.
fn snapshot_files(roots: &[&Path]) -> BTreeMap<PathBuf, u64> {
    fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, u64>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if metadata.is_dir() {
                walk(&path, out);
            } else {
                out.insert(path, metadata.len());
            }
        }
    }
    let mut out = BTreeMap::new();
    for root in roots {
        walk(root, &mut out);
    }
    out
}

/// Write a raw manifest version directly, bypassing commit-time index guards.
/// Used only to construct read-side fixtures (system indices, duplicate UUIDs)
/// that the normal write paths cannot produce on a valid table.
async fn commit_raw_manifest(
    dataset: &Dataset,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
) -> crate::Result<()> {
    let naming_scheme = dataset.table_state.manifest_location.naming_scheme;
    crate::dataset::write_manifest_file(
        dataset.table_state.storage.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        manifest,
        indices,
        &ManifestBuildConfig::default(),
        naming_scheme,
        None,
        false,
    )
    .await
    .map(|_| ())
    .map_err(|error| {
        let error: Error = error.into();
        error
    })
}

async fn commit_actions(dataset: &Dataset, actions: Vec<Action>) -> Dataset {
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "wp6-c6", actions,
        )])),
        None,
    );
    CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .unwrap()
}

fn system_index_meta(name: &str, uuid: Uuid, dataset_version: u64) -> IndexMetadata {
    IndexMetadata {
        uuid,
        name: name.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version,
        fragment_bitmap: Some(roaring::RoaringBitmap::new()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        column_group_id: None,
        content_digest: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    }
}

// ---------------------------------------------------------------------------
// Listing
// ---------------------------------------------------------------------------

/// A real grouped table with root/global indices, co-located group indices, an
/// explicit fast base, a root-group index and ungrouped columns is listed
/// completely, deterministically, and round-trips through JSON.
#[tokio::test]
async fn artifacts_list_groups_bases_indices_and_roundtrip_json() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 3).await;
    let dataset = &mut fixture.dataset;
    let nonroot = group_id(dataset, "nonroot");
    let rootgroup = group_id(dataset, "rootgroup");
    let far = group_id(dataset, "far");

    let global_u = create_btree(dataset, &["u"], "global_u").await;
    let root_on_group = create_btree(dataset, &["b2"], "root_on_group").await;
    let a_coloc = create_btree_on_base(dataset, &["a1"], "a_coloc", 1).await;
    let a_fast = create_group_btree(dataset, nonroot, &["a2"], "a_fast", Some(2)).await;
    let b_owned = create_group_btree(dataset, rootgroup, &["b1"], "b_owned", None).await;
    let c_coloc = create_group_btree(dataset, far, &["c1"], "c_coloc", Some(2)).await;

    assert_eq!(global_u.column_group_id, None);
    assert_eq!(global_u.base_id, None);
    assert_eq!(root_on_group.column_group_id, None);
    assert_eq!(root_on_group.base_id, None);
    assert_eq!(a_coloc.column_group_id, Some(nonroot));
    assert_eq!(a_coloc.base_id, Some(1));
    assert_eq!(a_fast.column_group_id, Some(nonroot));
    assert_eq!(a_fast.base_id, Some(2), "explicit fast base");
    assert_eq!(b_owned.column_group_id, Some(rootgroup));
    assert_eq!(b_owned.base_id, None, "root group at the root");
    assert_eq!(c_coloc.column_group_id, Some(far));
    assert_eq!(c_coloc.base_id, Some(2));

    let expected_fragments = dataset.manifest().fragments.len() as u64;
    assert!(
        expected_fragments >= 2,
        "fixture must have several fragments"
    );

    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_eq!(artifacts.schema_version, 1);

    // Dataset identity, layout and flags.
    let expected_uri = normalize_root_uri(uri);
    assert_eq!(artifacts.dataset.version, dataset.version_id());
    assert_eq!(artifacts.dataset.layout, LayoutArtifact::ColumnGroup);
    assert_eq!(artifacts.dataset.layout.as_str(), "LB");
    assert_eq!(artifacts.dataset.uri, expected_uri);
    assert_eq!(artifacts.dataset.table_uuid, None);
    assert_eq!(
        artifacts.dataset.inline_fallback_namespace.as_deref(),
        Some(expected_uri.as_str())
    );
    assert!(artifacts.dataset.generated_by.starts_with("lance "));
    assert!(artifacts.dataset.generated_at.ends_with('Z'));
    let flags = &artifacts.dataset.manifest_flags;
    assert!(flags.column_group_layout);
    assert!(!flags.table_uuid);
    assert_eq!(
        flags.reader_feature_flags,
        dataset.manifest().reader_feature_flags
    );
    assert_eq!(
        flags.writer_feature_flags,
        dataset.manifest().writer_feature_flags
    );

    // Bases: root first, then registered false/true bases by id.
    let base_ids: Vec<Option<u32>> = artifacts
        .dataset
        .bases
        .iter()
        .map(|base| base.base_id)
        .collect();
    assert_eq!(
        base_ids,
        vec![None, Some(1), Some(2), Some(3), Some(4), Some(5)]
    );
    let root_base = &artifacts.dataset.bases[0];
    assert!(root_base.is_dataset_root && root_base.registered);
    assert_eq!(root_base.uri.as_deref(), Some(expected_uri.as_str()));
    assert!(root_base.fast_role.is_none());
    let true_base = artifacts
        .dataset
        .bases
        .iter()
        .find(|base| base.base_id == Some(3))
        .unwrap();
    assert!(true_base.is_dataset_root && true_base.registered);
    let false_base = artifacts
        .dataset
        .bases
        .iter()
        .find(|base| base.base_id == Some(1))
        .unwrap();
    assert!(!false_base.is_dataset_root && false_base.registered);
    assert_eq!(false_base.name.as_deref(), Some("wp6-c6-base-1"));

    // Groups: sorted by id, with their owned logical index names.
    assert_eq!(artifacts.groups.len(), 3);
    let mut expected_group_ids = vec![nonroot, rootgroup, far];
    expected_group_ids.sort_unstable();
    assert_eq!(
        artifacts
            .groups
            .iter()
            .map(|group| group.group_id)
            .collect::<Vec<_>>(),
        expected_group_ids
    );
    let nonroot_group = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == nonroot)
        .unwrap();
    assert_eq!(nonroot_group.name.as_deref(), Some("nonroot"));
    assert_eq!(nonroot_group.version.as_deref(), Some("v1"));
    assert_eq!(nonroot_group.base_id, Some(1));
    assert_eq!(nonroot_group.index_names, vec!["a_coloc", "a_fast"]);
    assert_eq!(
        nonroot_group.field_ids,
        vec![field_id(dataset, "a1"), field_id(dataset, "a2")]
    );
    let rootgroup_group = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == rootgroup)
        .unwrap();
    assert_eq!(rootgroup_group.base_id, None);
    assert_eq!(rootgroup_group.index_names, vec!["b_owned"]);
    let far_group = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == far)
        .unwrap();
    assert_eq!(far_group.base_id, Some(2));
    assert_eq!(far_group.index_names, vec!["c_coloc"]);
    assert_eq!(
        far_group.field_ids,
        vec![
            field_id(dataset, "c1"),
            field_id(dataset, "c2"),
            field_id(dataset, "s"),
            field_id(dataset, "u"),
            field_id(dataset, "v")
        ]
    );

    // The blob column stays ungrouped at the root.
    assert_eq!(
        artifacts.ungrouped_field_ids,
        Some(vec![field_id(dataset, "blob")])
    );

    // Logical indices: sorted by name, fully described, with digests and
    // coverage.
    let names: Vec<&str> = artifacts
        .logical_indices
        .iter()
        .map(|logical| logical.name.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "a_coloc",
            "a_fast",
            "b_owned",
            "c_coloc",
            "global_u",
            "root_on_group"
        ]
    );
    for logical in &artifacts.logical_indices {
        assert_eq!(logical.index_type, "BTree");
        assert_eq!(logical.segments.len(), 1, "{}", logical.name);
        assert_eq!(
            logical.segments[0].uuid,
            logical.segments[0].uuid.to_lowercase()
        );
        assert_eq!(logical.segments[0].uuid.len(), 36);
        assert_eq!(logical.index_version, 0);
        assert_eq!(logical.minor_version, 0);
        assert_eq!(logical.fields.len(), 1, "{}", logical.name);
        assert_eq!(logical.covering_fields, Vec::<i32>::new());
        assert_eq!(logical.dependency_fields, logical.fields);
        let segment = &logical.segments[0];
        assert_eq!(
            segment.content_digest, logical.content_digest,
            "{}",
            logical.name
        );
        assert_eq!(
            segment.content_digest.as_ref().map(|digest| digest.len()),
            Some(64),
            "{}",
            logical.name
        );
        let files = segment.files.as_ref().unwrap();
        assert!(!files.is_empty(), "{}", logical.name);
        for file in files {
            assert!(!file.path.is_empty());
            assert!(file.size_bytes > 0);
            assert_eq!(file.digest.as_ref().map(|digest| digest.len()), Some(64));
        }
        assert_eq!(
            segment.index_details_type_url,
            logical.index_details_type_url
        );
        assert!(segment.index_details_digest.is_some());
        assert!(segment.coverage.known);
        assert_eq!(segment.coverage.fragment_count, expected_fragments);
        assert!(segment.coverage.fragment_bitmap_digest.is_some());
        assert!(logical.coverage.known);
        assert_eq!(logical.coverage.covered_fragment_count, expected_fragments);
        assert_eq!(logical.coverage.current_fragment_count, expected_fragments);
        assert_eq!(logical.coverage.missing_fragment_count, Some(0));
        assert_eq!(logical.coverage.stale_fragment_count, Some(0));
        assert!(logical.coverage.digest.is_some());
        if let Some(created_at) = &logical.created_at {
            assert!(created_at.ends_with('Z'));
        }
    }

    let logical = |name: &str| artifacts.logical_index(name).unwrap();
    assert_eq!(logical("a_coloc").column_group_id, Some(nonroot));
    assert_eq!(
        logical("a_coloc").owner,
        OwnerArtifact::Group {
            group_id: nonroot,
            name: Some("nonroot".to_string()),
            version: Some("v1".to_string())
        }
    );
    assert_eq!(logical("a_coloc").base_id, Some(1));
    assert_eq!(
        logical("a_coloc").segments[0].uuid,
        a_coloc.uuid.to_string()
    );
    assert_eq!(logical("a_fast").column_group_id, Some(nonroot));
    assert_eq!(logical("a_fast").base_id, Some(2));
    assert_eq!(logical("a_fast").segments[0].uuid, a_fast.uuid.to_string());
    assert_eq!(
        logical("b_owned").owner,
        OwnerArtifact::Group {
            group_id: rootgroup,
            name: Some("rootgroup".to_string()),
            version: Some("v1".to_string())
        }
    );
    assert_eq!(logical("b_owned").base_id, None);
    assert_eq!(logical("c_coloc").column_group_id, Some(far));
    assert_eq!(logical("c_coloc").base_id, Some(2));
    assert_eq!(
        logical("c_coloc").segments[0].uuid,
        c_coloc.uuid.to_string()
    );
    assert_eq!(logical("global_u").owner, OwnerArtifact::Global);
    assert_eq!(logical("global_u").column_group_id, None);
    assert_eq!(logical("global_u").base_id, None);
    assert_eq!(
        logical("global_u").segments[0].uuid,
        global_u.uuid.to_string()
    );
    assert_eq!(logical("global_u").fields, vec![field_id(dataset, "u")]);
    assert_eq!(logical("root_on_group").owner, OwnerArtifact::Global);
    assert_eq!(logical("root_on_group").column_group_id, None);
    assert_eq!(logical("root_on_group").base_id, None);
    assert_eq!(
        logical("root_on_group").fields,
        vec![field_id(dataset, "b2")]
    );

    assert!(artifacts.system_indices.is_empty());
    assert!(
        artifacts.warnings.is_empty(),
        "a clean column-group table must not warn: {:?}",
        artifacts.warnings
    );

    // Cache keys: dataset identity, logical name, UUID, relpath, size, digest.
    let identity = artifacts.cache_identity();
    assert_eq!(
        identity,
        DatasetCacheIdentity::RootUri {
            normalized_root_uri: expected_uri.clone()
        }
    );
    let keys = artifacts.cache_keys();
    let expected_key_count: usize = artifacts
        .logical_indices
        .iter()
        .flat_map(|logical| logical.segments.iter())
        .map(|segment| segment.files.as_ref().map_or(0, Vec::len))
        .sum();
    assert_eq!(keys.len(), expected_key_count);
    assert!(keys.len() >= 6);
    for key in &keys {
        assert_eq!(key.dataset, identity);
        let owner = artifacts.logical_index(&key.logical_name).unwrap();
        assert!(
            owner
                .segments
                .iter()
                .any(|segment| segment.uuid == key.segment_uuid)
        );
        assert!(!key.rel_path.is_empty());
        assert!(key.size_bytes > 0);
        assert_eq!(key.digest.as_ref().map(|digest| digest.len()), Some(64));
        assert!(!key.digest_unavailable);
    }

    // JSON round-trip and readable shape.
    let json = serde_json::to_string(&artifacts).unwrap();
    let roundtripped: IndexArtifacts = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtripped, artifacts);
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["dataset"]["layout"], "LB");
    assert_eq!(
        value["dataset"]["bases"][0]["base_id"],
        serde_json::Value::Null
    );
    assert_eq!(value["groups"][0]["name"], "nonroot");
    assert_eq!(value["ungrouped_field_ids"].as_array().unwrap().len(), 1);
    let json_logical = |name: &str| {
        value["logical_indices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap()
    };
    assert_eq!(json_logical("a_coloc")["owner"]["kind"], "group");
    assert_eq!(json_logical("a_coloc")["owner"]["group_id"], nonroot);
    assert_eq!(json_logical("global_u")["owner"]["kind"], "global");
    assert_eq!(
        json_logical("global_u")["segments"][0]["uuid"],
        global_u.uuid.to_string()
    );

    // Reopening produces the same listing (apart from the timestamp).
    let reopened = Dataset::open(uri).await.unwrap();
    let reopened_artifacts = reopened.index_artifacts(None).await.unwrap();
    assert_eq!(
        reopened_artifacts.logical_indices,
        artifacts.logical_indices
    );
    assert_eq!(reopened_artifacts.groups, artifacts.groups);
    assert_eq!(reopened_artifacts.dataset.bases, artifacts.dataset.bases);
    assert_eq!(reopened_artifacts.warnings, artifacts.warnings);
}

/// System indices are listed separately (never as user logical indices, cache
/// keys or diff entries), and the legacy L0 layout is readable with warnings.
#[tokio::test]
async fn artifacts_list_system_indices_separately_on_the_legacy_layout() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = l0_dataset(uri, 2).await;
    let user = create_btree(&mut dataset, &["a"], "user_idx").await;
    assert_eq!(user.content_digest, None, "legacy writes stay digest-less");

    let mut indices = read_manifest_indexes(
        dataset.table_state.storage.as_ref(),
        dataset.manifest_location(),
        dataset.manifest(),
    )
    .await
    .unwrap();
    assert_eq!(indices.len(), 1);
    let v_before = dataset.version_id();
    let fri = system_index_meta(FRAG_REUSE_INDEX_NAME, Uuid::new_v4(), dataset.version_id());
    let mem_wal = system_index_meta(MEM_WAL_INDEX_NAME, Uuid::new_v4(), dataset.version_id());
    indices.push(fri.clone());
    indices.push(mem_wal.clone());
    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    commit_raw_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect("raw system-index fixture should publish");
    let opened = Dataset::open(uri).await.unwrap();

    let artifacts = opened.index_artifacts(None).await.unwrap();
    assert_eq!(artifacts.dataset.layout, LayoutArtifact::Legacy);
    assert_eq!(artifacts.dataset.layout.as_str(), "L0");
    assert!(artifacts.groups.is_empty());
    assert_eq!(artifacts.ungrouped_field_ids, None);
    assert_eq!(
        artifacts
            .logical_indices
            .iter()
            .map(|logical| logical.name.as_str())
            .collect::<Vec<_>>(),
        vec!["user_idx"],
        "system indices must not appear as logical indices"
    );
    assert_eq!(
        artifacts
            .system_indices
            .iter()
            .map(|system| system.name.as_str())
            .collect::<Vec<_>>(),
        vec![FRAG_REUSE_INDEX_NAME, MEM_WAL_INDEX_NAME]
    );
    for system in &artifacts.system_indices {
        assert_eq!(system.segments.len(), 1);
        assert!(
            system.index_type == "FragmentReuse" || system.index_type == "MemWal",
            "unexpected system index type {}",
            system.index_type
        );
        assert!(system.segments[0].files.is_none());
        assert!(system.segments[0].content_digest.is_none());
    }

    // L0 is flagged, and only the digest-less user index warns about digests.
    assert!(
        artifacts
            .warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::LegacyL0)
    );
    let digest_warnings: Vec<&ArtifactWarning> = artifacts
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::DigestUnavailable)
        .collect();
    assert_eq!(
        digest_warnings.len(),
        1,
        "only the user index warns: {:?}",
        artifacts.warnings
    );
    assert_eq!(digest_warnings[0].index.as_deref(), Some("user_idx"));
    for system in &artifacts.system_indices {
        assert!(
            digest_warnings
                .iter()
                .all(|warning| warning.index.as_deref() != Some(system.name.as_str())),
            "system indices must not emit digest_unavailable"
        );
    }

    // Cache keys cover only user logical indices.
    let keys = artifacts.cache_keys();
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|key| key.logical_name == "user_idx"));
    assert!(
        keys.iter()
            .all(|key| key.digest.is_none() && key.digest_unavailable),
        "a digest-less legacy file key must be flagged"
    );

    let value = serde_json::to_value(&artifacts).unwrap();
    assert_eq!(value["dataset"]["layout"], "L0");
    assert_eq!(value["system_indices"].as_array().unwrap().len(), 2);
    assert_eq!(value["logical_indices"].as_array().unwrap().len(), 1);

    // The diff of two L0 versions is plain and never lists system indices.
    let v2 = opened.version_id();
    assert_eq!(v2, v_before + 1);
    let diff = opened.index_artifact_diff(v_before, v2).await.unwrap();
    assert!(diff.added.is_empty() && diff.removed.is_empty() && diff.changed.is_empty());
    assert_eq!(diff.unchanged.len(), 1);
    assert_eq!(diff.unchanged[0].uuid, user.uuid.to_string());
    assert!(
        diff.warnings
            .iter()
            .all(|warning| warning.uuid.as_deref() != Some(fri.uuid.to_string().as_str()))
    );
}

/// Reading artifacts never writes, deletes, pins or recomputes versions, and an
/// older version is listed with its historical placement.
#[tokio::test]
async fn artifacts_are_read_only_and_keep_historical_placements() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let global_u = create_btree(&mut fixture.dataset, &["u"], "global_u").await;
    let v1 = fixture.dataset.version_id();
    let roots = [
        dir.path(),
        fixture.base1.path(),
        fixture.base2.path(),
        fixture.base3.path(),
        fixture.base4.path(),
        fixture.base5.path(),
    ];
    let before = snapshot_files(&roots);

    let artifacts_v1 = fixture.dataset.index_artifacts(Some(v1)).await.unwrap();
    assert_eq!(artifacts_v1.dataset.version, v1);
    assert_eq!(
        artifacts_v1.logical_index("a_coloc").unwrap().base_id,
        Some(1)
    );
    let after_reads = snapshot_files(&roots);
    assert_eq!(
        after_reads, before,
        "reading artifacts must not write or delete any object"
    );
    assert_eq!(
        Dataset::open(uri).await.unwrap().version_id(),
        v1,
        "reading artifacts must not commit a version"
    );

    // Move the co-located index; the old version keeps its old placement and
    // neither read changes the store.
    fixture
        .dataset
        .move_index_to_base("a_coloc", 2)
        .await
        .unwrap();
    let v2 = fixture.dataset.version_id();
    assert_eq!(v2, v1 + 1);
    let after_move = snapshot_files(&roots);
    assert_ne!(after_move, before);

    let artifacts_v2 = fixture.dataset.index_artifacts(None).await.unwrap();
    assert_eq!(artifacts_v2.dataset.version, v2);
    assert_eq!(
        artifacts_v2.logical_index("a_coloc").unwrap().base_id,
        Some(2)
    );
    assert_eq!(
        artifacts_v2.logical_index("a_coloc").unwrap().segments[0].uuid,
        a_coloc.uuid.to_string()
    );
    assert_eq!(
        artifacts_v2.logical_index("global_u").unwrap().segments[0].uuid,
        global_u.uuid.to_string()
    );

    let old_v1 = fixture.dataset.index_artifacts(Some(v1)).await.unwrap();
    assert_eq!(old_v1.dataset.version, v1);
    assert_eq!(old_v1.logical_index("a_coloc").unwrap().base_id, Some(1));
    assert_eq!(
        snapshot_files(&roots),
        after_move,
        "reading both versions must not write or delete objects"
    );
    assert_eq!(fixture.dataset.version_id(), v2);
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), v2);
}

// ---------------------------------------------------------------------------
// Diff: relocation, ABA, unchanged
// ---------------------------------------------------------------------------

#[tokio::test]
async fn diff_reports_relocation_and_handles_aba_and_equal_versions() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let nonroot = group_id(&fixture.dataset, "nonroot");
    let rootgroup = group_id(&fixture.dataset, "rootgroup");
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let b_owned =
        create_group_btree(&mut fixture.dataset, rootgroup, &["b1"], "b_owned", None).await;
    let global_u = create_btree(&mut fixture.dataset, &["u"], "global_u").await;

    let v1 = fixture.dataset.version_id();
    let art1 = fixture.dataset.index_artifacts(None).await.unwrap();
    fixture
        .dataset
        .move_index_to_base("a_coloc", 2)
        .await
        .unwrap();
    let v2 = fixture.dataset.version_id();
    let art2 = fixture.dataset.index_artifacts(None).await.unwrap();
    fixture
        .dataset
        .move_index_to_base("a_coloc", 1)
        .await
        .unwrap();
    let v3 = fixture.dataset.version_id();
    fixture
        .dataset
        .move_index_to_base("global_u", 1)
        .await
        .unwrap();
    let v4 = fixture.dataset.version_id();
    assert_eq!((v2, v3, v4), (v1 + 1, v1 + 2, v1 + 3));

    // v1 -> v2: a_coloc relocates from base 1 to base 2, nothing else changes.
    let diff12 = fixture.dataset.index_artifact_diff(v1, v2).await.unwrap();
    assert_eq!(diff12.from_version, v1);
    assert_eq!(diff12.to_version, v2);
    assert!(diff12.from_available);
    assert!(diff12.added.is_empty());
    assert!(diff12.removed.is_empty());
    assert!(diff12.rebuilt.is_empty());
    assert!(diff12.group_changes.is_empty());
    assert_eq!(diff12.changed.len(), 1);
    let change = &diff12.changed[0];
    assert_eq!(change.uuid, a_coloc.uuid.to_string());
    assert_eq!(change.name, "a_coloc");
    assert_eq!(change.change_kind, ChangeKind::Relocation);
    assert_eq!(change.old.base_id, Some(1));
    assert_eq!(change.new.base_id, Some(2));
    assert_eq!(change.old_owner, Some(nonroot));
    assert_eq!(change.new_owner, Some(nonroot));
    assert_eq!(
        change.old_content_digest,
        a_coloc.content_digest.as_deref().map(hex::encode)
    );
    assert_eq!(change.old_content_digest, change.new_content_digest);
    assert_eq!(change.old.files, change.new.files);
    assert_eq!(change.coverage_before, change.coverage_after);
    assert_eq!(change.suggested_action, PrewarmAction::Prewarm);
    assert!(change.note.is_none());
    let unchanged: BTreeSet<String> = diff12
        .unchanged
        .iter()
        .map(|entry| entry.uuid.clone())
        .collect();
    assert_eq!(
        unchanged,
        BTreeSet::from([b_owned.uuid.to_string(), global_u.uuid.to_string()])
    );
    assert!(diff12.warnings.is_empty(), "{:?}", diff12.warnings);
    let plan = diff12.prewarm_plan();
    assert_eq!(plan.prewarm, vec![a_coloc.uuid.to_string()]);
    assert!(plan.no_prewarm.is_empty());
    assert!(plan.invalidate.is_empty());
    assert_eq!(
        plan.keep.iter().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from([b_owned.uuid.to_string(), global_u.uuid.to_string()])
    );
    // Relocation keeps every cache-key field: only the placement block changed.
    assert_eq!(art1.cache_keys(), art2.cache_keys());

    // v2 -> v3: a_coloc relocates back.
    let diff23 = fixture.dataset.index_artifact_diff(v2, v3).await.unwrap();
    assert_eq!(diff23.changed.len(), 1);
    assert_eq!(diff23.changed[0].change_kind, ChangeKind::Relocation);
    assert_eq!(diff23.changed[0].old.base_id, Some(2));
    assert_eq!(diff23.changed[0].new.base_id, Some(1));

    // ABA: v1 and v3 are the same state, so nothing changed and nothing needs
    // prewarming.
    let diff13 = fixture.dataset.index_artifact_diff(v1, v3).await.unwrap();
    assert!(diff13.changed.is_empty() && diff13.added.is_empty() && diff13.removed.is_empty());
    assert_eq!(diff13.unchanged.len(), 3);
    let plan13 = diff13.prewarm_plan();
    assert!(plan13.prewarm.is_empty());
    assert_eq!(plan13.keep.len(), 3);

    // from > to is supported: the state function is not monotonic.
    let diff31 = fixture.dataset.index_artifact_diff(v3, v1).await.unwrap();
    assert_eq!(diff31.from_version, v3);
    assert_eq!(diff31.to_version, v1);
    assert!(diff31.from_available);
    assert!(diff31.changed.is_empty());
    assert_eq!(diff31.unchanged.len(), 3);
    assert!(diff31.prewarm_plan().prewarm.is_empty());

    // from == to is an empty diff.
    let same = fixture.dataset.index_artifact_diff(v2, v2).await.unwrap();
    assert!(same.from_available);
    assert_eq!(same.from_version, v2);
    assert_eq!(same.to_version, v2);
    assert!(same.added.is_empty());
    assert!(same.changed.is_empty());
    assert!(same.removed.is_empty());
    assert!(same.unchanged.is_empty());
    assert!(same.rebuilt.is_empty());
    assert!(same.group_changes.is_empty());
    assert!(same.warnings.is_empty());
    let empty_plan = same.prewarm_plan();
    assert!(empty_plan.prewarm.is_empty());
    assert!(empty_plan.keep.is_empty());
    assert!(empty_plan.no_prewarm.is_empty());
    assert!(empty_plan.invalidate.is_empty());

    // v3 -> v4: root/global relocation from the root to base 1.
    let diff34 = fixture.dataset.index_artifact_diff(v3, v4).await.unwrap();
    assert_eq!(diff34.changed.len(), 1);
    let change = &diff34.changed[0];
    assert_eq!(change.uuid, global_u.uuid.to_string());
    assert_eq!(change.name, "global_u");
    assert_eq!(change.change_kind, ChangeKind::Relocation);
    assert_eq!(change.old.base_id, None);
    assert_eq!(change.new.base_id, Some(1));
    assert_eq!(change.old_owner, None);
    assert_eq!(change.new_owner, None);
    assert_eq!(change.suggested_action, PrewarmAction::Prewarm);
    assert!(diff34.warnings.is_empty(), "{:?}", diff34.warnings);
}

// ---------------------------------------------------------------------------
// Diff: added / removed / rebuilt / prewarm plan
// ---------------------------------------------------------------------------

#[tokio::test]
async fn diff_reports_added_removed_rebuilt_and_prewarm_plan() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let far = group_id(&fixture.dataset, "far");
    let rootgroup = group_id(&fixture.dataset, "rootgroup");
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let b_owned =
        create_group_btree(&mut fixture.dataset, rootgroup, &["b1"], "b_owned", None).await;
    let c_coloc_old =
        create_group_btree(&mut fixture.dataset, far, &["c1"], "c_coloc", Some(2)).await;
    let global_u = create_btree(&mut fixture.dataset, &["u"], "global_u").await;
    let v1 = fixture.dataset.version_id();

    // v2: add an index on the ungrouped column v.
    let v_idx = create_btree(&mut fixture.dataset, &["v"], "v_idx").await;
    let v2 = fixture.dataset.version_id();
    // v3: drop c_coloc.
    fixture.dataset.drop_index("c_coloc").await.unwrap();
    let v3 = fixture.dataset.version_id();
    // v4: rebuild c_coloc under a new UUID.
    let c_coloc_new =
        create_group_btree(&mut fixture.dataset, far, &["c1"], "c_coloc", Some(2)).await;
    let v4 = fixture.dataset.version_id();
    assert_eq!((v2, v3, v4), (v1 + 1, v1 + 2, v1 + 3));
    assert_ne!(
        c_coloc_old.uuid, c_coloc_new.uuid,
        "a rebuild uses a new UUID"
    );

    let diff14 = fixture.dataset.index_artifact_diff(v1, v4).await.unwrap();
    assert_eq!(
        diff14
            .added
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        vec!["c_coloc", "v_idx"]
    );
    assert_eq!(diff14.added[0].uuid, c_coloc_new.uuid.to_string());
    assert_eq!(diff14.added[0].column_group_id, Some(far));
    assert_eq!(diff14.added[0].base_id, Some(2));
    assert!(diff14.added[0].files.is_some());
    assert_eq!(diff14.added[1].uuid, v_idx.uuid.to_string());
    assert_eq!(diff14.added[1].column_group_id, None);
    assert_eq!(diff14.removed.len(), 1);
    assert_eq!(diff14.removed[0].uuid, c_coloc_old.uuid.to_string());
    assert_eq!(diff14.removed[0].name, "c_coloc");
    assert_eq!(diff14.removed[0].column_group_id, Some(far));
    assert_eq!(diff14.removed[0].base_id, Some(2));
    assert!(diff14.removed[0].files.is_some());
    assert_eq!(diff14.rebuilt.len(), 1);
    assert_eq!(diff14.rebuilt[0].name, "c_coloc");
    assert_eq!(
        diff14.rebuilt[0].old_uuids,
        vec![c_coloc_old.uuid.to_string()]
    );
    assert_eq!(
        diff14.rebuilt[0].new_uuids,
        vec![c_coloc_new.uuid.to_string()]
    );
    let unchanged: BTreeSet<String> = diff14
        .unchanged
        .iter()
        .map(|entry| entry.uuid.clone())
        .collect();
    assert_eq!(
        unchanged,
        BTreeSet::from([
            a_coloc.uuid.to_string(),
            b_owned.uuid.to_string(),
            global_u.uuid.to_string()
        ])
    );
    assert!(diff14.changed.is_empty());
    assert!(diff14.group_changes.is_empty());

    let plan = diff14.prewarm_plan();
    assert_eq!(
        plan.prewarm.iter().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from([c_coloc_new.uuid.to_string(), v_idx.uuid.to_string()]),
        "added and rebuilt segments are prewarmed"
    );
    assert_eq!(
        plan.keep.iter().cloned().collect::<BTreeSet<_>>(),
        unchanged
    );
    assert_eq!(plan.invalidate, vec![c_coloc_old.uuid.to_string()]);
    assert!(plan.no_prewarm.is_empty());

    // v1 -> v2 only adds v_idx.
    let diff12 = fixture.dataset.index_artifact_diff(v1, v2).await.unwrap();
    assert_eq!(diff12.added.len(), 1);
    assert_eq!(diff12.added[0].uuid, v_idx.uuid.to_string());
    assert!(diff12.removed.is_empty() && diff12.rebuilt.is_empty());

    // v2 -> v3 removes c_coloc and suggests invalidation.
    let diff23 = fixture.dataset.index_artifact_diff(v2, v3).await.unwrap();
    assert_eq!(diff23.removed.len(), 1);
    assert_eq!(diff23.removed[0].uuid, c_coloc_old.uuid.to_string());
    assert_eq!(
        diff23.prewarm_plan().invalidate,
        vec![c_coloc_old.uuid.to_string()]
    );

    // v3 -> v2 (rollback) adds c_coloc back.
    let diff32 = fixture.dataset.index_artifact_diff(v3, v2).await.unwrap();
    let added: BTreeSet<String> = diff32
        .added
        .iter()
        .map(|entry| entry.uuid.clone())
        .collect();
    assert_eq!(added, BTreeSet::from([c_coloc_old.uuid.to_string()]));
    assert!(diff32.removed.is_empty() && diff32.rebuilt.is_empty());
    assert_eq!(
        diff32.prewarm_plan().prewarm,
        vec![c_coloc_old.uuid.to_string()]
    );
}

// ---------------------------------------------------------------------------
// Diff: coverage-only, digest-less unknown, unreachable baseline
// ---------------------------------------------------------------------------

/// A coverage-only adjustment keeps files, digest, placement and owner; the diff
/// classifies it `coverage_only` and does not suggest rebuilding the cache.
#[tokio::test]
async fn diff_reports_coverage_only_without_prewarm() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 3).await;
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let global_u = create_btree(&mut fixture.dataset, &["u"], "global_u").await;
    let fragments = fixture.dataset.manifest().fragments.len();
    assert!(fragments >= 2, "coverage-only needs at least two fragments");
    let before_bitmap: Vec<u32> = fixture
        .dataset
        .load_indices_by_name("a_coloc")
        .await
        .unwrap()[0]
        .fragment_bitmap
        .as_ref()
        .unwrap()
        .iter()
        .collect();
    assert!(before_bitmap.contains(&0));

    let v1 = fixture.dataset.version_id();
    let a1_field = field_id(&fixture.dataset, "a1");
    let committed = commit_actions(
        &fixture.dataset,
        vec![Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid: a_coloc.uuid,
                name: "a_coloc".to_string(),
                add_fragments: vec![],
                remove_fragments: vec![0],
                fields: vec![FieldRef::Committed(a1_field)],
                covering_fields: vec![],
            })
            .unwrap(),
        )],
    )
    .await;
    fixture.dataset = committed;
    let v2 = fixture.dataset.version_id();
    assert_eq!(v2, v1 + 1);

    let diff = fixture.dataset.index_artifact_diff(v1, v2).await.unwrap();
    assert_eq!(diff.changed.len(), 1);
    let change = &diff.changed[0];
    assert_eq!(change.uuid, a_coloc.uuid.to_string());
    assert_eq!(change.name, "a_coloc");
    assert_eq!(change.change_kind, ChangeKind::CoverageOnly);
    assert_eq!(change.old, change.new, "placement and files are unchanged");
    assert_eq!(change.old_owner, change.new_owner);
    assert_eq!(change.old_content_digest, change.new_content_digest);
    assert_eq!(
        change.coverage_before.fragment_count,
        before_bitmap.len() as u64
    );
    assert_eq!(
        change.coverage_after.fragment_count,
        before_bitmap.len() as u64 - 1
    );
    assert_ne!(
        change.coverage_before.fragment_bitmap_digest,
        change.coverage_after.fragment_bitmap_digest
    );
    assert_eq!(change.suggested_action, PrewarmAction::NoPrewarm);
    assert!(change.note.is_none());
    let plan = diff.prewarm_plan();
    assert!(
        plan.prewarm.is_empty(),
        "coverage-only must not trigger a re-warm: {:?}",
        plan.prewarm
    );
    assert_eq!(plan.no_prewarm, vec![a_coloc.uuid.to_string()]);
    assert!(plan.keep.contains(&global_u.uuid.to_string()));
    assert!(diff.warnings.is_empty(), "{:?}", diff.warnings);
    // The logical coverage digest changes even though files and placement do not.
    let art1 = fixture.dataset.index_artifacts(Some(v1)).await.unwrap();
    let art2 = fixture.dataset.index_artifacts(Some(v2)).await.unwrap();
    assert_ne!(
        art1.logical_index("a_coloc").unwrap().coverage.digest,
        art2.logical_index("a_coloc").unwrap().coverage.digest
    );
    assert_eq!(
        art1.logical_index("a_coloc").unwrap().segments[0].content_digest,
        art2.logical_index("a_coloc").unwrap().segments[0].content_digest
    );
}

/// A digest-less legacy segment changing base is `unknown` (content cannot be
/// proven); a missing baseline degrades to a complete listing with a warning,
/// while an unreachable target is an error.
#[tokio::test]
async fn diff_marks_digest_less_changes_unknown_and_degrades_missing_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = l0_dataset(uri, 2).await;
    let index = create_btree(&mut dataset, &["a"], "l0_idx").await;
    assert_eq!(index.content_digest, None);
    assert!(
        index
            .files
            .as_deref()
            .is_some_and(|files| files.iter().all(|file| file.digest.is_none()))
    );
    let v1 = dataset.version_id();
    dataset.move_index_to_base("l0_idx", 1).await.unwrap();
    let v2 = dataset.version_id();
    assert_eq!(v2, v1 + 1);

    let art1 = dataset.index_artifacts(Some(v1)).await.unwrap();
    assert_eq!(art1.dataset.layout, LayoutArtifact::Legacy);
    assert_eq!(art1.logical_index("l0_idx").unwrap().base_id, None);
    let art2 = dataset.index_artifacts(Some(v2)).await.unwrap();
    assert_eq!(art2.logical_index("l0_idx").unwrap().base_id, Some(1));

    let diff = dataset.index_artifact_diff(v1, v2).await.unwrap();
    assert_eq!(diff.changed.len(), 1);
    let change = &diff.changed[0];
    assert_eq!(change.uuid, index.uuid.to_string());
    assert_eq!(change.change_kind, ChangeKind::Unknown);
    assert_eq!(change.old.base_id, None);
    assert_eq!(change.new.base_id, Some(1));
    assert_eq!(change.old_content_digest, None);
    assert_eq!(change.new_content_digest, None);
    assert!(
        change
            .note
            .as_deref()
            .is_some_and(|note| note.contains("content_digest")),
        "note: {:?}",
        change.note
    );
    assert_eq!(change.suggested_action, PrewarmAction::Prewarm);
    assert_eq!(
        diff.prewarm_plan().prewarm,
        vec![index.uuid.to_string()],
        "an unprovable change must still be prewarmed"
    );
    assert!(
        diff.warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::LegacyL0)
    );
    assert!(diff.warnings.iter().any(|warning| {
        warning.code == ArtifactWarningCode::DigestUnavailable
            && warning.uuid.as_deref() == Some(index.uuid.to_string().as_str())
    }));

    // Missing baseline -> complete listing of the target.
    let full = dataset.index_artifact_diff(9999, v2).await.unwrap();
    assert!(!full.from_available);
    assert_eq!(full.from_version, 9999);
    assert_eq!(full.to_version, v2);
    assert_eq!(full.added.len(), 1);
    assert_eq!(full.added[0].uuid, index.uuid.to_string());
    assert_eq!(full.added[0].base_id, Some(1));
    assert!(full.changed.is_empty());
    assert!(full.removed.is_empty());
    assert!(full.unchanged.is_empty());
    assert!(full.rebuilt.is_empty());
    assert!(
        full.warnings.iter().any(|warning| {
            warning.code == ArtifactWarningCode::VersionUnreachable && warning.version == Some(9999)
        }),
        "warnings: {:?}",
        full.warnings
    );
    assert!(
        full.warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::LegacyL0)
    );
    assert!(
        full.warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::DigestUnavailable)
    );
    assert_eq!(full.prewarm_plan().prewarm, vec![index.uuid.to_string()]);

    // An unreachable target is an error, never a degraded listing.
    let error = dataset.index_artifact_diff(v1, 9999).await.unwrap_err();
    assert!(
        matches!(
            error,
            Error::NotFound { .. }
                | Error::VersionNotFound { .. }
                | Error::DatasetNotFound { .. }
                | Error::RefNotFound { .. }
        ),
        "{error:?}"
    );
}

/// Classification of `metadata_only`, `owner_changed` and same-UUID digest
/// mismatches is a pure function of two listings; cross-dataset diffs are
/// refused.
#[tokio::test]
async fn pure_diff_classifies_metadata_owner_and_unknown_from_listings() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let rootgroup = group_id(&fixture.dataset, "rootgroup");
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let global_u = create_btree(&mut fixture.dataset, &["u"], "global_u").await;
    let artifacts = fixture.dataset.index_artifacts(None).await.unwrap();
    let logical_position = |artifacts: &IndexArtifacts, name: &str| {
        artifacts
            .logical_indices
            .iter()
            .position(|logical| logical.name == name)
            .unwrap_or_else(|| panic!("missing logical index {name}"))
    };

    // metadata_only: same files, digest, base and owner; metadata changed.
    let mut to = artifacts.clone();
    to.dataset.version += 1;
    let position = logical_position(&to, "global_u");
    to.logical_indices[position].segments[0]
        .metadata
        .insert("purpose".to_string(), "warm".to_string());
    let diff = artifacts.diff(&to).unwrap();
    assert_eq!(diff.changed.len(), 1);
    let change = &diff.changed[0];
    assert_eq!(change.uuid, global_u.uuid.to_string());
    assert_eq!(change.change_kind, ChangeKind::MetadataOnly);
    assert_eq!(change.old, change.new);
    assert_eq!(change.old_content_digest, change.new_content_digest);
    assert_eq!(change.suggested_action, PrewarmAction::NoPrewarm);
    let plan = diff.prewarm_plan();
    assert_eq!(plan.no_prewarm, vec![global_u.uuid.to_string()]);
    assert!(plan.prewarm.is_empty());
    assert!(diff.warnings.is_empty(), "{:?}", diff.warnings);

    // owner_changed: same files, digest and base; owner moved to the root group
    // (which is also at the root, so this is not a Q4 intermediate state).
    let mut to = artifacts.clone();
    to.dataset.version += 1;
    let position = logical_position(&to, "global_u");
    to.logical_indices[position].column_group_id = Some(rootgroup);
    to.logical_indices[position].owner = OwnerArtifact::Group {
        group_id: rootgroup,
        name: Some("rootgroup".to_string()),
        version: Some("v1".to_string()),
    };
    let diff = artifacts.diff(&to).unwrap();
    assert_eq!(diff.changed.len(), 1);
    let change = &diff.changed[0];
    assert_eq!(change.change_kind, ChangeKind::OwnerChanged);
    assert_eq!(change.old_owner, None);
    assert_eq!(change.new_owner, Some(rootgroup));
    assert_eq!(change.old, change.new);
    assert_eq!(change.suggested_action, PrewarmAction::Prewarm);
    assert_eq!(diff.prewarm_plan().prewarm, vec![global_u.uuid.to_string()]);
    assert!(diff.warnings.is_empty(), "{:?}", diff.warnings);

    // Same UUID with a different content_digest is `unknown`, never relocation.
    let mut to = artifacts.clone();
    to.dataset.version += 1;
    let position = logical_position(&to, "a_coloc");
    let other_digest = "aa".repeat(32);
    to.logical_indices[position].segments[0].content_digest = Some(other_digest.clone());
    to.logical_indices[position].content_digest = Some(other_digest);
    let diff = artifacts.diff(&to).unwrap();
    assert_eq!(diff.changed.len(), 1);
    let change = &diff.changed[0];
    assert_eq!(change.uuid, a_coloc.uuid.to_string());
    assert_eq!(change.change_kind, ChangeKind::Unknown);
    assert!(
        change
            .note
            .as_deref()
            .is_some_and(|note| note.contains("content_digest"))
    );
    assert_eq!(change.suggested_action, PrewarmAction::Prewarm);
    assert_eq!(diff.prewarm_plan().prewarm, vec![a_coloc.uuid.to_string()]);

    // Digest-less metadata change is `unknown`: content identity cannot be
    // proven, and a digest warning is emitted.
    let mut from_plain = artifacts.clone();
    let mut to_plain = artifacts.clone();
    to_plain.dataset.version += 1;
    for listing in [&mut from_plain, &mut to_plain] {
        let position = logical_position(listing, "global_u");
        let segment = &mut listing.logical_indices[position].segments[0];
        segment.content_digest = None;
        if let Some(files) = segment.files.as_mut() {
            for file in files {
                file.digest = None;
            }
        }
        listing.logical_indices[position].content_digest = None;
    }
    let position = logical_position(&to_plain, "global_u");
    to_plain.logical_indices[position].segments[0]
        .metadata
        .insert("purpose".to_string(), "warm".to_string());
    let diff = from_plain.diff(&to_plain).unwrap();
    let change = diff
        .changed
        .iter()
        .find(|change| change.name == "global_u")
        .expect("global_u must be reported as changed");
    assert_eq!(change.change_kind, ChangeKind::Unknown);
    assert!(diff.warnings.iter().any(|warning| {
        warning.code == ArtifactWarningCode::DigestUnavailable
            && warning.uuid.as_deref() == Some(global_u.uuid.to_string().as_str())
    }));

    // Two listings of different datasets cannot be diffed.
    let mut other = artifacts.clone();
    other.dataset.uri = "s3://other-bucket/table".to_string();
    other.dataset.inline_fallback_namespace = Some("s3://other-bucket/table".to_string());
    let error = artifacts.diff(&other).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("same dataset"), "{error}");
}

// ---------------------------------------------------------------------------
// Diff: Q4 intermediate states and explicit fast bases
// ---------------------------------------------------------------------------

#[tokio::test]
async fn diff_and_listing_report_q4_intermediate_without_flagging_explicit_fast_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let nonroot = group_id(&fixture.dataset, "nonroot");
    let far = group_id(&fixture.dataset, "far");
    let rootgroup = group_id(&fixture.dataset, "rootgroup");
    let a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let a_fast =
        create_group_btree(&mut fixture.dataset, nonroot, &["a2"], "a_fast", Some(2)).await;
    let c_coloc = create_group_btree(&mut fixture.dataset, far, &["c1"], "c_coloc", Some(2)).await;
    let b_owned =
        create_group_btree(&mut fixture.dataset, rootgroup, &["b1"], "b_owned", None).await;
    let v0 = fixture.dataset.version_id();

    // Move the non-root `far` group from base 2 to false base 4 (two commits).
    fixture
        .dataset
        .move_column_group("far", "v1", 4)
        .await
        .unwrap();
    let v_intermediate = fixture.dataset.version_id() - 1;
    let v_final = fixture.dataset.version_id();
    assert_eq!(v_final, v0 + 2);

    // A single-version listing cannot distinguish a non-root group's Q4
    // intermediate version from an explicit fast placement (both have the
    // segment on a different registered false base), so it must not guess.
    let intermediate = fixture
        .dataset
        .index_artifacts(Some(v_intermediate))
        .await
        .unwrap();
    assert!(
        intermediate
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate),
        "a single version must not guess a non-root Q4 intermediate state: {:?}",
        intermediate.warnings
    );
    assert!(
        intermediate.warnings.is_empty(),
        "{:?}",
        intermediate.warnings
    );
    let inter_c = intermediate.logical_index("c_coloc").unwrap();
    assert_eq!(inter_c.base_id, Some(2), "still on the old base");
    assert_eq!(inter_c.column_group_id, Some(far));
    assert_eq!(
        intermediate.logical_index("a_coloc").unwrap().segments[0].uuid,
        a_coloc.uuid.to_string()
    );
    assert_eq!(
        intermediate
            .groups
            .iter()
            .find(|group| group.group_id == far)
            .unwrap()
            .base_id,
        Some(4),
        "definition already names the target base"
    );
    assert_eq!(
        intermediate.logical_index("a_fast").unwrap().base_id,
        Some(2)
    );

    // v0 -> intermediate: the index itself did not change; the group definition
    // moved; the co-located index warns as Q4 intermediate, never as changed.
    let diff_inter = fixture
        .dataset
        .index_artifact_diff(v0, v_intermediate)
        .await
        .unwrap();
    assert!(
        diff_inter.changed.is_empty(),
        "changed: {:?}",
        diff_inter.changed
    );
    assert_eq!(diff_inter.group_changes.len(), 1);
    assert_eq!(diff_inter.group_changes[0].group_id, far);
    assert_eq!(
        diff_inter.group_changes[0].changes,
        vec![GroupChangeKind::BaseChanged]
    );
    assert_eq!(
        diff_inter.group_changes[0].old.as_ref().unwrap().base_id,
        Some(2)
    );
    assert_eq!(
        diff_inter.group_changes[0].new.as_ref().unwrap().base_id,
        Some(4)
    );
    let q4: Vec<&ArtifactWarning> = diff_inter
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::Q4Intermediate)
        .collect();
    assert_eq!(q4.len(), 1, "warnings: {:?}", diff_inter.warnings);
    assert_eq!(
        q4[0].uuid.as_deref(),
        Some(c_coloc.uuid.to_string().as_str())
    );
    assert_eq!(q4[0].version, Some(v_intermediate));
    assert!(
        q4.iter()
            .all(|warning| { warning.uuid.as_deref() != Some(a_fast.uuid.to_string().as_str()) })
    );
    assert!(
        diff_inter
            .warnings
            .iter()
            .all(|warning| warning.index.as_deref() != Some("a_fast")),
        "explicit fast index must not be flagged: {:?}",
        diff_inter.warnings
    );
    assert_eq!(diff_inter.unchanged.len(), 4);
    assert!(diff_inter.prewarm_plan().prewarm.is_empty());

    // v0 -> final: c_coloc relocated to base 4; no Q4 warning remains.
    let diff_final = fixture
        .dataset
        .index_artifact_diff(v0, v_final)
        .await
        .unwrap();
    assert_eq!(diff_final.changed.len(), 1);
    let change = &diff_final.changed[0];
    assert_eq!(change.uuid, c_coloc.uuid.to_string());
    assert_eq!(change.change_kind, ChangeKind::Relocation);
    assert_eq!(change.old.base_id, Some(2));
    assert_eq!(change.new.base_id, Some(4));
    assert_eq!(change.old_owner, Some(far));
    assert_eq!(change.new_owner, Some(far));
    assert_eq!(
        diff_final.prewarm_plan().prewarm,
        vec![c_coloc.uuid.to_string()]
    );
    assert!(
        diff_final
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate),
        "{:?}",
        diff_final.warnings
    );
    assert_eq!(diff_final.group_changes.len(), 1);

    // intermediate -> final: relocation only, no definition change, no Q4.
    let diff_second = fixture
        .dataset
        .index_artifact_diff(v_intermediate, v_final)
        .await
        .unwrap();
    assert_eq!(diff_second.changed.len(), 1);
    assert_eq!(diff_second.changed[0].change_kind, ChangeKind::Relocation);
    assert_eq!(diff_second.changed[0].old.base_id, Some(2));
    assert_eq!(diff_second.changed[0].new.base_id, Some(4));
    assert!(diff_second.group_changes.is_empty());
    assert!(
        diff_second
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate)
    );

    // The explicit fast index stayed on base 2 throughout, and the final listing
    // has no Q4 warning.
    let final_artifacts = fixture.dataset.index_artifacts(None).await.unwrap();
    assert!(
        final_artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate)
    );
    let a_fast_art = final_artifacts.logical_index("a_fast").unwrap();
    assert_eq!(a_fast_art.base_id, Some(2));
    assert_eq!(a_fast_art.column_group_id, Some(nonroot));

    // Root-group Q4: moving the root group to false base 5 keeps its co-located
    // index at the root in the intermediate version (the explicit Q4 exception).
    let r_v0 = fixture.dataset.version_id();
    fixture
        .dataset
        .move_column_group("rootgroup", "v1", 5)
        .await
        .unwrap();
    let r_intermediate = fixture.dataset.version_id() - 1;
    let r_final = fixture.dataset.version_id();
    assert_eq!(r_final, r_v0 + 2);

    let r_inter = fixture
        .dataset
        .index_artifacts(Some(r_intermediate))
        .await
        .unwrap();
    let q4: Vec<&ArtifactWarning> = r_inter
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::Q4Intermediate)
        .collect();
    assert_eq!(q4.len(), 1, "warnings: {:?}", r_inter.warnings);
    assert_eq!(
        q4[0].uuid.as_deref(),
        Some(b_owned.uuid.to_string().as_str())
    );
    let b_inter = r_inter.logical_index("b_owned").unwrap();
    assert_eq!(
        b_inter.base_id, None,
        "root-group intermediate keeps the index at the root"
    );
    assert_eq!(b_inter.column_group_id, Some(rootgroup));
    assert_eq!(
        r_inter
            .groups
            .iter()
            .find(|group| group.group_id == rootgroup)
            .unwrap()
            .base_id,
        Some(5)
    );

    let r_diff = fixture
        .dataset
        .index_artifact_diff(r_v0, r_intermediate)
        .await
        .unwrap();
    assert!(r_diff.changed.is_empty(), "changed: {:?}", r_diff.changed);
    assert_eq!(r_diff.group_changes.len(), 1);
    assert_eq!(r_diff.group_changes[0].group_id, rootgroup);
    assert_eq!(
        r_diff.group_changes[0].changes,
        vec![GroupChangeKind::BaseChanged]
    );
    assert_eq!(r_diff.group_changes[0].old.as_ref().unwrap().base_id, None);
    assert_eq!(
        r_diff.group_changes[0].new.as_ref().unwrap().base_id,
        Some(5)
    );
    let q4: Vec<&ArtifactWarning> = r_diff
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::Q4Intermediate)
        .collect();
    assert_eq!(q4.len(), 1, "warnings: {:?}", r_diff.warnings);
    assert_eq!(
        q4[0].uuid.as_deref(),
        Some(b_owned.uuid.to_string().as_str())
    );
    assert_eq!(q4[0].version, Some(r_intermediate));
    assert!(r_diff.prewarm_plan().prewarm.is_empty());

    // Root-group final version: a None -> Some(5) relocation, no Q4 warning.
    let r_diff_final = fixture
        .dataset
        .index_artifact_diff(r_v0, r_final)
        .await
        .unwrap();
    assert_eq!(r_diff_final.changed.len(), 1);
    let change = &r_diff_final.changed[0];
    assert_eq!(change.uuid, b_owned.uuid.to_string());
    assert_eq!(change.change_kind, ChangeKind::Relocation);
    assert_eq!(change.old.base_id, None);
    assert_eq!(change.new.base_id, Some(5));
    assert_eq!(change.old_owner, Some(rootgroup));
    assert_eq!(change.new_owner, Some(rootgroup));
    assert_eq!(
        r_diff_final.prewarm_plan().prewarm,
        vec![b_owned.uuid.to_string()]
    );
    assert!(
        r_diff_final
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate),
        "{:?}",
        r_diff_final.warnings
    );
    let r_final_artifacts = fixture.dataset.index_artifacts(None).await.unwrap();
    assert!(
        r_final_artifacts
            .warnings
            .iter()
            .all(|warning| warning.code != ArtifactWarningCode::Q4Intermediate)
    );
    assert_eq!(
        r_final_artifacts.logical_index("b_owned").unwrap().base_id,
        Some(5)
    );
}

// ---------------------------------------------------------------------------
// Rejections: LP, old ports, duplicate UUIDs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn artifacts_reject_lp_old_ports_and_duplicate_uuids() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;

    // Retired prototype (LP): bits 26-28, including bit 26 in the reader word.
    let mut lp = fixture.dataset.clone();
    {
        let manifest = Arc::make_mut(&mut lp.manifest);
        manifest.reader_feature_flags |= (1 << 26) | (1 << 27) | (1 << 28);
        manifest.writer_feature_flags |= (1 << 26) | (1 << 27) | (1 << 28);
    }
    let error = lp
        .index_artifacts(None)
        .await
        .expect_err("LP flags must be rejected");
    assert!(
        matches!(
            error,
            Error::CorruptFile { .. } | Error::NotSupported { .. }
        ),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("prototype") || error.to_string().contains("column-group"),
        "{error}"
    );

    // Old 7A port: retired bits 27-28 are reserved/gap in this layout.
    let mut port = fixture.dataset.clone();
    {
        let manifest = Arc::make_mut(&mut port.manifest);
        manifest.reader_feature_flags |= (1 << 27) | (1 << 28);
        manifest.writer_feature_flags |= (1 << 27) | (1 << 28);
    }
    let error = port
        .index_artifacts(None)
        .await
        .expect_err("old port bits must be rejected");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("2^27") || message.contains("2^28"),
        "{message}"
    );

    // Duplicate UUID across the root index section and a group object: the
    // listing and the diff must fail closed rather than pick one segment.
    let nonroot = group_id(&fixture.dataset, "nonroot");
    let root = create_btree(&mut fixture.dataset, &["u"], "root_u_idx").await;
    let owned = create_btree_on_base(&mut fixture.dataset, &["a1"], "owned_a_idx", 1).await;
    assert_eq!(owned.column_group_id, Some(nonroot));
    let mut duplicate = root.clone();
    duplicate.name = "dup_owned_idx".to_string();
    duplicate.column_group_id = Some(nonroot);
    duplicate.base_id = Some(1);
    let mut indices = fixture
        .dataset
        .load_indices()
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(duplicate);
    let mut manifest = fixture.dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    commit_raw_manifest(&fixture.dataset, &mut manifest, Some(indices))
        .await
        .expect("duplicate-UUID read fixture should publish");
    let opened = Dataset::open(uri).await.unwrap();

    let error = opened
        .index_artifacts(None)
        .await
        .expect_err("duplicate UUIDs must fail closed in the listing");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("must name one logical index") || message.contains("duplicate"),
        "{message}"
    );
    assert!(message.contains(&root.uuid.to_string()), "{message}");

    let current = opened.version_id();
    let error = opened
        .index_artifact_diff(current - 1, current)
        .await
        .expect_err("duplicate UUIDs must fail closed in the diff target");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("must name one logical index") || message.contains("duplicate"),
        "{message}"
    );
}

/// A table written with a persistent `table_uuid` uses it as the cache namespace
/// instead of the root URI fallback.
#[tokio::test]
async fn artifacts_and_cache_keys_use_table_uuid_when_enabled() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset_with(uri, 1, true).await;
    let dataset = &mut fixture.dataset;
    let rootgroup = group_id(dataset, "rootgroup");
    let table_uuid = dataset
        .manifest()
        .table_uuid
        .expect("enable_table_uuid must record a table UUID");
    let owned = create_group_btree(dataset, rootgroup, &["b1"], "owned", None).await;

    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_eq!(
        artifacts.dataset.table_uuid.as_deref(),
        Some(table_uuid.to_string().as_str())
    );
    assert_eq!(artifacts.dataset.inline_fallback_namespace, None);
    assert!(artifacts.dataset.manifest_flags.table_uuid);
    let identity = artifacts.cache_identity();
    assert_eq!(
        identity,
        DatasetCacheIdentity::TableUuid {
            table_uuid: table_uuid.to_string()
        }
    );
    let keys = artifacts.cache_keys();
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|key| {
        key.dataset == identity
            && key.logical_name == "owned"
            && key.segment_uuid == owned.uuid.to_string()
    }));
    let value = serde_json::to_value(&artifacts).unwrap();
    assert_eq!(value["dataset"]["table_uuid"], table_uuid.to_string());
    assert!(value["dataset"]["inline_fallback_namespace"].is_null());
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

#[test]
fn normalize_root_uri_is_stable_and_idempotent() {
    assert_eq!(
        normalize_root_uri("file:///tmp/table/"),
        "file:///tmp/table"
    );
    assert_eq!(normalize_root_uri("file:///tmp/table"), "file:///tmp/table");
    assert_eq!(
        normalize_root_uri("s3://bucket/prefix/"),
        "s3://bucket/prefix"
    );
    assert_eq!(normalize_root_uri("s3://bucket/"), "s3://bucket");
    assert_eq!(normalize_root_uri("s3://bucket"), "s3://bucket");
    assert_eq!(normalize_root_uri("memory://"), "memory://");
    assert_eq!(normalize_root_uri("/tmp/table/"), "/tmp/table");
    assert_eq!(normalize_root_uri("/tmp/table"), "/tmp/table");
    assert_eq!(normalize_root_uri("/"), "/");
    assert_eq!(normalize_root_uri("  /tmp/table/  "), "/tmp/table");
    for uri in [
        "file:///tmp/table/",
        "s3://bucket/prefix/",
        "memory://",
        "/tmp/table/",
        "/",
    ] {
        let normalized = normalize_root_uri(uri);
        assert_eq!(
            normalize_root_uri(&normalized),
            normalized,
            "normalization must be idempotent for {uri}"
        );
    }
}

#[test]
fn lineage_only_file_fields_recognize_hidden_lineage_remnants() {
    assert_eq!(lineage_only_fields(&[]), None);
    assert_eq!(
        lineage_only_fields(&[ROW_ID_FIELD_ID]),
        Some(vec![ROW_ID_FIELD_ID])
    );
    assert_eq!(
        lineage_only_fields(&[
            TOMBSTONE_FIELD_ID,
            ROW_ID_FIELD_ID,
            ROW_CREATED_AT_VERSION_FIELD_ID
        ]),
        Some(vec![ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID])
    );
    assert_eq!(lineage_only_fields(&[TOMBSTONE_FIELD_ID]), None);
    assert_eq!(lineage_only_fields(&[0, ROW_ID_FIELD_ID]), None);
    assert_eq!(lineage_only_fields(&[-9]), None);
}

/// A lineage-only data file on a registered false base is reported as a
/// `hidden_lineage_residual` warning; one at the root or carrying a live field
/// is not.
#[test]
fn hidden_lineage_residuals_scan_manifest_fragments() {
    let arrow_schema = ArrowSchema::new(vec![ArrowField::new("a", DataType::Int32, true)]);
    let schema = LanceSchema::try_from(&arrow_schema).unwrap();
    let mut manifest = Manifest::new(
        schema,
        Arc::new(vec![]),
        DataStorageFormat::default(),
        HashMap::from([(1, open_base(1, Path::new("/tmp/unused-base"), false))]),
    );
    manifest.reader_feature_flags |= 1 << 29;
    manifest.writer_feature_flags |= 1 << 29;

    let mut root_fragment = Fragment::new(0);
    root_fragment.files.push(DataFile::new_legacy_from_fields(
        "data/root.lance",
        vec![ROW_ID_FIELD_ID],
        None,
    ));
    let mut moved_fragment = Fragment::new(1);
    moved_fragment.files.push(DataFile::new_legacy_from_fields(
        "old.lance",
        vec![ROW_ID_FIELD_ID, TOMBSTONE_FIELD_ID],
        Some(1),
    ));
    let mut live_fragment = Fragment::new(2);
    live_fragment.files.push(DataFile::new_legacy_from_fields(
        "live.lance",
        vec![0, ROW_ID_FIELD_ID],
        Some(1),
    ));
    manifest.fragments = Arc::new(vec![root_fragment, moved_fragment, live_fragment]);

    let warnings = hidden_lineage_residuals(&manifest);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0].code, ArtifactWarningCode::HiddenLineageResidual);
    assert_eq!(warnings[0].path.as_deref(), Some("old.lance"));
    assert!(
        warnings[0].message.contains("fragment 1"),
        "{}",
        warnings[0].message
    );
}

/// A grouped commit must leave the in-memory handle with the same index
/// section offset it wrote to storage. Otherwise a raw root-section read on
/// the handle that performed the commit misses root/global indices, while the
/// session cache still serves them to query-side listings.
#[tokio::test]
async fn in_process_handle_exposes_root_index_section_after_split_commit() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 1).await;
    let created = create_btree(&mut fixture.dataset, &["u"], "in_process_root").await;
    assert_eq!(
        created.column_group_id, None,
        "a default root build stays root/global even over a group field"
    );

    assert!(
        fixture.dataset.manifest.index_section.is_some(),
        "the committed in-memory manifest must carry the written index section offset"
    );
    let root = read_manifest_indexes(
        fixture.dataset.table_state.storage.as_ref(),
        fixture.dataset.manifest_location(),
        fixture.dataset.manifest(),
    )
    .await
    .unwrap();
    assert!(
        root.iter().any(|index| index.uuid == created.uuid),
        "root section on the committing handle: {root:?}"
    );
    let metadata = fixture
        .dataset
        .table_state
        .read_index_metadata(&fixture.dataset.manifest)
        .await
        .unwrap();
    assert!(
        metadata.iter().any(|index| index.uuid == created.uuid),
        "raw index metadata on the committing handle: {metadata:?}"
    );
    let artifacts = fixture.dataset.index_artifacts(None).await.unwrap();
    assert!(
        artifacts
            .logical_indices
            .iter()
            .any(|index| index.name == "in_process_root")
    );
}

// ---------------------------------------------------------------------------
// C7 close-out: tagged/detached/staged snapshots, real index types, Q4 residual
// ---------------------------------------------------------------------------

/// Compare two listings ignoring the per-call `generated_at` timestamp. Every
/// other field must be identical for the same snapshot.
fn assert_listings_equal(left: &IndexArtifacts, right: &IndexArtifacts) {
    let mut left = serde_json::to_value(left).unwrap();
    let mut right = serde_json::to_value(right).unwrap();
    left["dataset"]["generated_at"] = serde_json::Value::Null;
    right["dataset"]["generated_at"] = serde_json::Value::Null;
    assert_eq!(left, right);
}

/// A tag pins a snapshot: the listing read through the tag reports the pinned
/// version rather than the latest one, and the diff from the tag to the latest
/// version reports only the post-tag index. A detached manifest version (outside
/// the main history) is readable by number and lists the same index state.
#[tokio::test]
async fn artifacts_read_tagged_and_detached_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let dataset = &mut fixture.dataset;
    let rootgroup = group_id(dataset, "rootgroup");

    let pinned_global = create_btree(dataset, &["u"], "tag_global").await;
    let pinned_owned = create_group_btree(dataset, rootgroup, &["b1"], "tag_owned", None).await;
    let tagged_version = dataset.version_id();
    dataset
        .tags()
        .create("artifacts-v1", tagged_version)
        .await
        .unwrap();

    // A later commit adds a root/global index; the tag keeps pointing at the
    // earlier snapshot.
    let post_tag = create_btree(dataset, &["v"], "post_tag_global").await;
    let latest_version = dataset.version_id();
    assert!(latest_version > tagged_version);

    // Reading through the tag lists the pinned snapshot and matches reading the
    // numeric version directly.
    let tagged = dataset
        .checkout_version(Ref::Tag("artifacts-v1".to_string()))
        .await
        .unwrap();
    assert_eq!(tagged.version_id(), tagged_version);
    let by_tag = tagged.index_artifacts(None).await.unwrap();
    let by_number = dataset.index_artifacts(Some(tagged_version)).await.unwrap();
    assert_listings_equal(&by_tag, &by_number);
    assert_eq!(by_tag.dataset.version, tagged_version);
    assert!(by_tag.logical_index("tag_global").is_some());
    assert!(by_tag.logical_index("tag_owned").is_some());
    assert!(
        by_tag.logical_index("post_tag_global").is_none(),
        "the tag must not list indices committed after it"
    );

    let latest_artifacts = dataset.index_artifacts(None).await.unwrap();
    assert_eq!(latest_artifacts.dataset.version, latest_version);
    assert!(latest_artifacts.logical_index("post_tag_global").is_some());
    let diff = dataset
        .index_artifact_diff(tagged_version, latest_version)
        .await
        .unwrap();
    assert_eq!(
        diff.added.len(),
        1,
        "only the post-tag index is added: {:?}",
        diff.added
    );
    assert_eq!(diff.added[0].name, "post_tag_global");
    assert_eq!(diff.added[0].uuid, post_tag.uuid.to_string());
    assert!(diff.removed.is_empty() && diff.changed.is_empty());
    let unchanged_uuids: BTreeSet<String> = diff
        .unchanged
        .iter()
        .map(|entry| entry.uuid.clone())
        .collect();
    assert!(unchanged_uuids.contains(&pinned_global.uuid.to_string()));
    assert!(unchanged_uuids.contains(&pinned_owned.uuid.to_string()));

    // A detached manifest version carries the same index state; it is readable
    // by version number without becoming the dataset's latest version.
    let detached_tx = Transaction::new(
        latest_version,
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(UpdateMap {
                update_entries: vec![UpdateMapEntry::from((
                    "artifacts.detached".to_string(),
                    Some("yes".to_string()),
                ))],
                replace: false,
            }),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
        None,
    );
    let detached_version = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_detached(true)
        .execute(detached_tx)
        .await
        .unwrap()
        .version_id();
    assert!(is_detached_version(detached_version));
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version_id(),
        latest_version,
        "a detached commit must not advance the history"
    );
    let detached = reopened.checkout_version(detached_version).await.unwrap();
    assert_eq!(detached.version_id(), detached_version);
    let detached_artifacts = detached.index_artifacts(None).await.unwrap();
    let detached_by_number = reopened
        .index_artifacts(Some(detached_version))
        .await
        .unwrap();
    assert_listings_equal(&detached_artifacts, &detached_by_number);
    assert_eq!(detached_artifacts.dataset.version, detached_version);
    assert_eq!(
        detached_artifacts.logical_indices, latest_artifacts.logical_indices,
        "a metadata-only detached snapshot leaves the index artifacts unchanged"
    );
    let detached_diff = reopened
        .index_artifact_diff(latest_version, detached_version)
        .await
        .unwrap();
    assert!(
        detached_diff.added.is_empty()
            && detached_diff.removed.is_empty()
            && detached_diff.changed.is_empty(),
        "detached index state must equal the parent: {:?}",
        detached_diff
    );
}

/// Staged/uncommitted snapshots are never index artifacts. The public API cannot
/// hand a staged `Dataset` to the listing (staged writes refuse a column-group
/// base), so the guard is exercised on a handle whose manifest carries the
/// staged version marker, and a committed handle keeps listing normally.
#[tokio::test]
async fn artifacts_reject_staged_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let fixture = grouped_dataset(uri, 1).await;

    let mut staged = fixture.dataset.clone();
    let mut manifest = (*staged.manifest).clone();
    manifest.version = lance_table::format::STAGED_VERSION;
    staged.manifest = Arc::new(manifest);
    let error = staged.index_artifacts(None).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("staged"), "{message}");
    assert!(message.contains("committed"), "{message}");

    // The committed handle on the same table still lists.
    let artifacts = fixture.dataset.index_artifacts(None).await.unwrap();
    assert_eq!(artifacts.dataset.version, fixture.dataset.version_id());
    assert_eq!(artifacts.dataset.layout, LayoutArtifact::ColumnGroup);
}

/// A grouped table with real FTS+covering, IVF_FLAT vector and zone-map indexes:
/// the listing derives each type from the persisted details, reports covering
/// and dependency fields, and pins complete file/content digests that match the
/// files on the recorded base.
struct IndexTypesFixture {
    dataset: Dataset,
    base1: tempfile::TempDir,
    base2: tempfile::TempDir,
}

async fn index_types_fixture(uri: &str) -> IndexTypesFixture {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("doc", DataType::Utf8, true),
        ArrowField::new("tag", DataType::Int32, true),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        ),
    ]));
    let batches = (0..2)
        .map(|fragment| {
            let rows = fragment * ROWS..(fragment + 1) * ROWS;
            let ids = Int32Array::from_iter_values(rows.clone().map(|row| row as i32));
            let docs = StringArray::from_iter_values(
                rows.clone()
                    .map(|row| format!("document {row} contains needle")),
            );
            let tags = Int32Array::from_iter_values(rows.clone().map(|row| (row % 5) as i32));
            let values = Float32Array::from_iter_values(
                (0..ROWS * 4).map(|value| ((fragment * ROWS * 4 + value) % 17) as f32),
            );
            let vector = FixedSizeListArray::try_new_from_values(values, 4).unwrap();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(ids) as ArrayRef,
                    Arc::new(docs) as ArrayRef,
                    Arc::new(tags) as ArrayRef,
                    Arc::new(vector) as ArrayRef,
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                CreateColumnGroupSpec {
                    name: Some("docs".to_string()),
                    version: Some("v1".to_string()),
                    columns: vec!["id".to_string(), "doc".to_string(), "tag".to_string()],
                    base_id: Some(1),
                },
                CreateColumnGroupSpec {
                    name: Some("embs".to_string()),
                    version: Some("v1".to_string()),
                    columns: vec!["vec".to_string()],
                    base_id: Some(2),
                },
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), false),
                open_base(2, base2.path(), false),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    IndexTypesFixture {
        dataset,
        base1,
        base2,
    }
}

#[tokio::test]
async fn artifacts_list_real_vector_fts_covering_and_zone_map_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = index_types_fixture(uri).await;
    let dataset = &mut fixture.dataset;
    let docs_group = group_id(dataset, "docs");
    let embs_group = group_id(dataset, "embs");
    let doc_field = field_id(dataset, "doc");
    let tag_field = field_id(dataset, "tag");
    let vec_field = field_id(dataset, "vec");

    let fts_params = InvertedIndexParams::default().with_covering_columns(vec!["tag".to_string()]);
    let fts = dataset
        .create_group_index(
            docs_group,
            &["doc"],
            IndexType::Inverted,
            Some("doc_fts".to_string()),
            &fts_params,
            true,
            Some(1),
        )
        .await
        .unwrap();
    assert_eq!(fts.column_group_id, Some(docs_group));
    assert_eq!(fts.base_id, Some(1));

    let vector = dataset
        .create_group_index(
            embs_group,
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
            Some(2),
        )
        .await
        .unwrap();
    assert_eq!(vector.column_group_id, Some(embs_group));
    assert_eq!(vector.base_id, Some(2));

    let zone = dataset
        .create_group_index(
            docs_group,
            &["tag"],
            IndexType::ZoneMap,
            Some("tag_zone".to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            true,
            Some(1),
        )
        .await
        .unwrap();
    assert_eq!(zone.column_group_id, Some(docs_group));
    assert_eq!(zone.base_id, Some(1));

    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert!(
        !artifacts
            .warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::DigestUnavailable),
        "new B-layout segments must carry complete content identity: {:?}",
        artifacts.warnings
    );
    assert_eq!(artifacts.logical_indices.len(), 3);

    let fts_artifact = artifacts
        .logical_index("doc_fts")
        .expect("FTS index in listing");
    assert_eq!(fts_artifact.index_type, "Inverted");
    assert_eq!(fts_artifact.column_group_id, Some(docs_group));
    assert_eq!(fts_artifact.base_id, Some(1));
    assert_eq!(fts_artifact.fields, vec![doc_field]);
    assert!(
        fts_artifact.covering_fields.contains(&tag_field),
        "covering column must be reported: {:?}",
        fts_artifact.covering_fields
    );
    assert!(
        fts_artifact.dependency_fields.contains(&doc_field)
            && fts_artifact.dependency_fields.contains(&tag_field),
        "dependency fields must include keyed and covering columns: {:?}",
        fts_artifact.dependency_fields
    );
    assert!(!fts_artifact.segments.is_empty());

    let vec_artifact = artifacts
        .logical_index("vec_idx")
        .expect("vector index in listing");
    assert_eq!(vec_artifact.index_type, "IVF_FLAT");
    assert_eq!(vec_artifact.column_group_id, Some(embs_group));
    assert_eq!(vec_artifact.base_id, Some(2));
    assert_eq!(vec_artifact.fields, vec![vec_field]);

    let zone_artifact = artifacts
        .logical_index("tag_zone")
        .expect("zone map index in listing");
    assert_eq!(zone_artifact.index_type, "ZoneMap");
    assert_eq!(zone_artifact.column_group_id, Some(docs_group));
    assert_eq!(zone_artifact.base_id, Some(1));

    // Every segment pins its files and content digests, and the files exist on
    // the recorded base.
    for logical in &artifacts.logical_indices {
        for segment in &logical.segments {
            let files = segment.files.as_ref().unwrap_or_else(|| {
                panic!(
                    "{}: segment {} records no files",
                    logical.name, segment.uuid
                )
            });
            assert!(
                !files.is_empty(),
                "{}: segment {} records an empty file list",
                logical.name,
                segment.uuid
            );
            for file in files {
                let digest = file.digest.as_deref().unwrap_or_else(|| {
                    panic!("{}: file '{}' has no digest", logical.name, file.path)
                });
                assert_eq!(digest.len(), 64, "{}: digest hex length", logical.name);
            }
            let content = segment.content_digest.as_deref().unwrap_or_else(|| {
                panic!(
                    "{}: segment {} has no content_digest",
                    logical.name, segment.uuid
                )
            });
            assert_eq!(
                content.len(),
                64,
                "{}: content digest hex length",
                logical.name
            );
            let base_dir = match segment.base_id {
                Some(1) => fixture.base1.path().to_path_buf(),
                Some(2) => fixture.base2.path().to_path_buf(),
                other => panic!("{}: unexpected segment base {other:?}", logical.name),
            };
            for file in files {
                assert!(
                    base_dir.join(&segment.uuid).join(&file.path).is_file(),
                    "{}: file '{}' missing on disk under base {}",
                    logical.name,
                    file.path,
                    segment.base_id.unwrap_or(0)
                );
            }
        }
    }

    // Group artifacts attribute each logical index to its owner group.
    let docs = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == docs_group)
        .expect("docs group");
    assert_eq!(
        docs.index_names,
        vec!["doc_fts".to_string(), "tag_zone".to_string()]
    );
    let embs = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == embs_group)
        .expect("embs group");
    assert_eq!(embs.index_names, vec!["vec_idx".to_string()]);

    // The JSON shape carries the real index type strings.
    let value = serde_json::to_value(&artifacts).unwrap();
    let types: BTreeSet<&str> = value["logical_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["index_type"].as_str().unwrap())
        .collect();
    assert!(
        types.contains("Inverted") && types.contains("IVF_FLAT") && types.contains("ZoneMap"),
        "unexpected JSON index types: {types:?}"
    );
}

/// After a real Q4 move of a non-root group, a lineage-only file left on the old
/// base is reported as a `hidden_lineage_residual` warning on a real grouped
/// dataset/manifest, while the group definitions report the new base. The
/// stable-row-id column-backed variant of this state is still a documented
/// residual (see the WP6-C7 report).
#[tokio::test]
async fn artifacts_report_hidden_lineage_residual_after_a_q4_move() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let dataset = &mut fixture.dataset;
    let nonroot = group_id(dataset, "nonroot");
    assert_eq!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .find(|definition| definition.group_id == nonroot)
            .and_then(|definition| definition.base_id),
        Some(1),
        "precondition: the nonroot group starts on false base 1"
    );

    // Q4: move the group's data from base 1 to false base 5.
    dataset.move_column_group("nonroot", "v1", 5).await.unwrap();
    let moved_version = dataset.version_id();
    let moved = Dataset::open(uri).await.unwrap();

    // A Q4 move with column-backed hidden row lineage can leave a lineage-only
    // data file on the old base. Inject that state through the direct-write
    // path (the public move does not create it in this fixture).
    let mut manifest = (*moved.manifest).clone();
    manifest.version += 1;
    let fragment_id = manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .max()
        .unwrap_or(0)
        + 1;
    let mut residual = Fragment::new(fragment_id);
    // Reuse a written file's exact format version so the injected V2 file does
    // not break the manifest's storage-version contract; only its fields,
    // location and base identify it as a hidden-lineage residual.
    let mut residual_file = manifest
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .next()
        .cloned()
        .expect("fixture has at least one data file");
    residual_file.path = "residual-lineage.lance".to_string();
    residual_file.fields = Arc::from([ROW_ID_FIELD_ID]);
    residual_file.column_indices = Arc::from([] as [i32; 0]);
    residual_file.base_id = Some(1);
    residual.files.push(residual_file);
    let mut fragments = manifest.fragments.as_ref().clone();
    fragments.push(residual);
    manifest.fragments = Arc::new(fragments);
    commit_raw_manifest(&moved, &mut manifest, None)
        .await
        .expect("direct write must publish the residual lineage fragment");

    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.version_id() > moved_version);
    let artifacts = reopened.index_artifacts(None).await.unwrap();
    let residual_warnings: Vec<_> = artifacts
        .warnings
        .iter()
        .filter(|warning| warning.code == ArtifactWarningCode::HiddenLineageResidual)
        .collect();
    assert_eq!(residual_warnings.len(), 1, "{:?}", artifacts.warnings);
    let warning = residual_warnings[0];
    assert_eq!(warning.path.as_deref(), Some("residual-lineage.lance"));
    assert!(
        warning.message.contains(&format!("fragment {fragment_id}")),
        "{}",
        warning.message
    );
    assert!(
        warning.message.contains("false base 1"),
        "{}",
        warning.message
    );

    // The listing itself stays valid: the group reports its new base and no
    // index is invented for the residual file.
    let group = artifacts
        .groups
        .iter()
        .find(|group| group.group_id == nonroot)
        .expect("nonroot group");
    assert_eq!(group.base_id, Some(5));
    assert!(artifacts.logical_indices.is_empty());
}

// ---------------------------------------------------------------------------
// JSON schema v1 contract
// ---------------------------------------------------------------------------

/// The sorted field names of a JSON object.
fn sorted_keys(value: &serde_json::Value) -> Vec<&str> {
    let object = value
        .as_object()
        .unwrap_or_else(|| panic!("expected a JSON object, got {value}"));
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    keys
}

/// The published `schema_version = 1` JSON shape is a contract: every object's
/// field set, the enum spellings and the reserved warning vocabulary are pinned
/// here so a rename, removal or accidental serialization of a method field
/// fails loudly. `fast_role` stays `null` (Lance persists no fast-role marker)
/// and the explicit-fast / co-located / root-global placement roles are derived
/// from the existing `logical_indices` fields instead.
#[tokio::test]
async fn artifacts_json_shape_is_stable_contract_v1() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut fixture = grouped_dataset(uri, 2).await;
    let nonroot = group_id(&fixture.dataset, "nonroot");
    let far = group_id(&fixture.dataset, "far");
    let v_before = fixture.dataset.version_id();

    // Root/global, co-located and explicit-fast indices over two groups.
    let _global = create_btree(&mut fixture.dataset, &["u"], "global_u").await;
    let _a_coloc = create_btree_on_base(&mut fixture.dataset, &["a1"], "a_coloc", 1).await;
    let _a_fast =
        create_group_btree(&mut fixture.dataset, nonroot, &["a2"], "a_fast", Some(2)).await;
    let _c_coloc = create_group_btree(&mut fixture.dataset, far, &["c1"], "c_coloc", Some(2)).await;
    let v_after = fixture.dataset.version_id();

    let listing = fixture.dataset.index_artifacts(None).await.unwrap();
    assert_eq!(listing.schema_version, INDEX_ARTIFACTS_SCHEMA_VERSION);
    let value = serde_json::to_value(&listing).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["dataset"]["layout"], "LB");
    assert_eq!(
        sorted_keys(&value),
        vec![
            "dataset",
            "groups",
            "logical_indices",
            "schema_version",
            "system_indices",
            "ungrouped_field_ids",
            "warnings"
        ]
    );
    assert_eq!(
        sorted_keys(&value["dataset"]),
        vec![
            "bases",
            "generated_at",
            "generated_by",
            "inline_fallback_namespace",
            "layout",
            "manifest_flags",
            "table_uuid",
            "uri",
            "version"
        ]
    );
    assert_eq!(
        sorted_keys(&value["dataset"]["manifest_flags"]),
        vec![
            "column_group_layout",
            "independent_covering_fields",
            "index_minor_versions",
            "reader_feature_flags",
            "stable_row_ids",
            "table_uuid",
            "writer_feature_flags"
        ]
    );
    assert_eq!(
        sorted_keys(&value["groups"][0]),
        vec![
            "base_id",
            "field_ids",
            "group_id",
            "index_names",
            "name",
            "version"
        ]
    );

    // Every base is described by the same fields; `fast_role` is always null
    // because Lance persists no fast-role marker.
    for base in value["dataset"]["bases"].as_array().unwrap() {
        assert_eq!(
            sorted_keys(base),
            vec![
                "base_id",
                "fast_role",
                "is_dataset_root",
                "name",
                "registered",
                "uri"
            ]
        );
        assert!(base["fast_role"].is_null(), "unexpected fast_role: {base}");
    }

    // Logical indices and their segments/files.
    let logical_json = |name: &str| {
        value["logical_indices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap()
    };
    for name in ["global_u", "a_coloc", "a_fast", "c_coloc"] {
        assert_eq!(
            sorted_keys(logical_json(name)),
            vec![
                "base_id",
                "column_group_id",
                "content_digest",
                "coverage",
                "covering_fields",
                "created_at",
                "dependency_fields",
                "fields",
                "index_details_type_url",
                "index_type",
                "index_version",
                "minor_version",
                "name",
                "owner",
                "segments"
            ]
        );
    }
    assert_eq!(
        sorted_keys(&logical_json("global_u")["owner"]),
        vec!["kind"]
    );
    assert_eq!(logical_json("global_u")["owner"]["kind"], "global");
    assert_eq!(
        sorted_keys(&logical_json("a_fast")["owner"]),
        vec!["group_id", "kind", "name", "version"]
    );
    assert_eq!(logical_json("a_fast")["owner"]["kind"], "group");
    let segment = &logical_json("a_coloc")["segments"][0];
    assert_eq!(
        sorted_keys(segment),
        vec![
            "base_id",
            "clustering_id",
            "content_digest",
            "coverage",
            "created_at",
            "dataset_version",
            "files",
            "index_details_digest",
            "index_details_type_url",
            "index_version",
            "local_fragment_aliases",
            "metadata",
            "minor_version",
            "uuid"
        ]
    );
    assert_eq!(
        sorted_keys(&segment["files"][0]),
        vec!["digest", "file_metadata_size_bytes", "path", "size_bytes"]
    );
    assert_eq!(
        sorted_keys(&segment["coverage"]),
        vec![
            "fragment_bitmap_digest",
            "fragment_bitmap_size_bytes",
            "fragment_count",
            "known"
        ]
    );
    assert_eq!(
        sorted_keys(&logical_json("a_coloc")["coverage"]),
        vec![
            "covered_fragment_count",
            "current_fragment_count",
            "digest",
            "fragment_bitmap_size_bytes",
            "known",
            "missing_fragment_count",
            "stale_fragment_count"
        ]
    );
    // Both a missing-prefix list and a legacy segment serialize `files` as a
    // nullable field; the key itself is always present.
    assert!(segment.as_object().unwrap().contains_key("files"));

    // Placement roles are derivable from the existing fields; `fast_role` is
    // not overloaded with them.
    let group_base = |group_id: u32| {
        listing
            .groups
            .iter()
            .find(|group| group.group_id == group_id)
            .unwrap()
            .base_id
    };
    let a_coloc = listing.logical_index("a_coloc").unwrap();
    let a_fast = listing.logical_index("a_fast").unwrap();
    let global = listing.logical_index("global_u").unwrap();
    assert_eq!(global.column_group_id, None);
    assert_eq!(global.owner, OwnerArtifact::Global);
    assert_eq!(a_coloc.column_group_id, Some(nonroot));
    assert_eq!(a_coloc.base_id, group_base(nonroot), "co-located");
    assert_eq!(a_fast.column_group_id, Some(nonroot));
    assert_ne!(a_fast.base_id, group_base(nonroot), "explicit fast base");
    assert!(listing.dataset.bases.iter().all(|b| b.fast_role.is_none()));

    // Diff shape: `added` for the index creation, then `removed`/`rebuilt`,
    // `changed`/`unchanged`/`group_changes` after a Q4 move and a rebuild.
    let added_diff = fixture
        .dataset
        .index_artifact_diff(v_before, v_after)
        .await
        .unwrap();
    let added_value = serde_json::to_value(&added_diff).unwrap();
    assert_eq!(
        sorted_keys(&added_value),
        vec![
            "added",
            "changed",
            "from_available",
            "from_version",
            "group_changes",
            "rebuilt",
            "removed",
            "schema_version",
            "to_version",
            "unchanged",
            "warnings"
        ]
    );
    assert!(
        !added_value
            .as_object()
            .unwrap()
            .contains_key("prewarm_plan"),
        "prewarm_plan is a method, not a serialized field"
    );
    assert_eq!(
        sorted_keys(&added_value["added"][0]),
        vec![
            "base_id",
            "column_group_id",
            "content_digest",
            "coverage",
            "dataset_version",
            "files",
            "index_version",
            "minor_version",
            "name",
            "uuid"
        ]
    );

    // Move `far` (co-located `c_coloc`) to false base 4: relocation changed,
    // other indices unchanged, group base_changed.
    fixture
        .dataset
        .move_column_group("far", "v1", 4)
        .await
        .unwrap();
    let v_moved = fixture.dataset.version_id();
    let moved_diff = fixture
        .dataset
        .index_artifact_diff(v_after, v_moved)
        .await
        .unwrap();
    let moved_value = serde_json::to_value(&moved_diff).unwrap();
    assert_eq!(
        sorted_keys(&moved_value["changed"][0]),
        vec![
            "change_kind",
            "coverage_after",
            "coverage_before",
            "name",
            "new",
            "new_content_digest",
            "new_owner",
            "note",
            "old",
            "old_content_digest",
            "old_owner",
            "suggested_action",
            "uuid"
        ]
    );
    assert_eq!(moved_value["changed"][0]["change_kind"], "relocation");
    assert_eq!(moved_value["changed"][0]["suggested_action"], "prewarm");
    assert_eq!(
        sorted_keys(&moved_value["changed"][0]["old"]),
        vec!["base_id", "files"]
    );
    assert_eq!(
        sorted_keys(&moved_value["changed"][0]["new"]),
        vec!["base_id", "files"]
    );
    assert_eq!(
        sorted_keys(&moved_value["unchanged"][0]),
        vec![
            "base_id",
            "column_group_id",
            "content_digest",
            "coverage",
            "files",
            "name",
            "uuid"
        ]
    );
    assert_eq!(
        sorted_keys(&moved_value["group_changes"][0]),
        vec!["changes", "group_id", "new", "old"]
    );
    assert_eq!(
        moved_value["group_changes"][0]["changes"][0],
        "base_changed"
    );

    // Drop and recreate `c_coloc`: removed old UUID, added new UUID, rebuilt.
    fixture.dataset.drop_index("c_coloc").await.unwrap();
    let _c_coloc = create_group_btree(&mut fixture.dataset, far, &["c1"], "c_coloc", Some(4)).await;
    let v_rebuilt = fixture.dataset.version_id();
    let rebuilt_diff = fixture
        .dataset
        .index_artifact_diff(v_moved, v_rebuilt)
        .await
        .unwrap();
    let rebuilt_value = serde_json::to_value(&rebuilt_diff).unwrap();
    assert_eq!(
        sorted_keys(&rebuilt_value["removed"][0]),
        vec![
            "base_id",
            "column_group_id",
            "content_digest",
            "coverage",
            "dataset_version",
            "files",
            "index_version",
            "minor_version",
            "name",
            "uuid"
        ]
    );
    assert_eq!(
        sorted_keys(&rebuilt_value["rebuilt"][0]),
        vec!["name", "new_uuids", "old_uuids"]
    );
    assert_eq!(rebuilt_value["rebuilt"][0]["name"], "c_coloc");

    // Warning shape and the reserved warning vocabulary. `object_missing` and
    // `LP_unsupported` serialize as documented but are never emitted.
    let warning = ArtifactWarning {
        code: ArtifactWarningCode::ObjectMissing,
        message: "reserved".to_string(),
        index: None,
        uuid: None,
        path: None,
        version: None,
    };
    assert_eq!(
        sorted_keys(&serde_json::to_value(&warning).unwrap()),
        vec!["code", "index", "message", "path", "uuid", "version"]
    );
    for (code, expected) in [
        (ArtifactWarningCode::LpUnsupported, "LP_unsupported"),
        (ArtifactWarningCode::LegacyL0, "legacy_L0"),
        (ArtifactWarningCode::DigestUnavailable, "digest_unavailable"),
        (ArtifactWarningCode::ObjectMissing, "object_missing"),
        (
            ArtifactWarningCode::VersionUnreachable,
            "version_unreachable",
        ),
        (ArtifactWarningCode::Q4Intermediate, "q4_intermediate"),
        (
            ArtifactWarningCode::HiddenLineageResidual,
            "hidden_lineage_residual",
        ),
    ] {
        assert_eq!(
            serde_json::to_string(&code).unwrap(),
            format!("\"{expected}\"")
        );
        let decoded: ArtifactWarningCode =
            serde_json::from_str(&format!("\"{expected}\"")).unwrap();
        assert_eq!(decoded, code);
    }
    for warning in listing
        .warnings
        .iter()
        .chain(added_diff.warnings.iter())
        .chain(moved_diff.warnings.iter())
        .chain(rebuilt_diff.warnings.iter())
    {
        assert_ne!(warning.code, ArtifactWarningCode::ObjectMissing);
        assert_ne!(warning.code, ArtifactWarningCode::LpUnsupported);
    }

    // System index entries carry only name, type and segments.
    let system = SystemIndexArtifact {
        name: FRAG_REUSE_INDEX_NAME.to_string(),
        index_type: "FragmentReuse".to_string(),
        segments: Vec::new(),
    };
    assert_eq!(
        sorted_keys(&serde_json::to_value(&system).unwrap()),
        vec!["index_type", "name", "segments"]
    );

    // Enum spellings pinned by the contract.
    assert_eq!(
        serde_json::to_string(&LayoutArtifact::ColumnGroup).unwrap(),
        "\"LB\""
    );
    assert_eq!(
        serde_json::to_string(&LayoutArtifact::Legacy).unwrap(),
        "\"L0\""
    );
    for (kind, expected) in [
        (ChangeKind::Relocation, "relocation"),
        (ChangeKind::CoverageOnly, "coverage_only"),
        (ChangeKind::MetadataOnly, "metadata_only"),
        (ChangeKind::OwnerChanged, "owner_changed"),
        (ChangeKind::Unknown, "unknown"),
    ] {
        assert_eq!(
            serde_json::to_string(&kind).unwrap(),
            format!("\"{expected}\"")
        );
    }
    for (action, expected) in [
        (PrewarmAction::Prewarm, "prewarm"),
        (PrewarmAction::NoPrewarm, "no_prewarm"),
        (PrewarmAction::Keep, "keep"),
        (PrewarmAction::Invalidate, "invalidate"),
    ] {
        assert_eq!(
            serde_json::to_string(&action).unwrap(),
            format!("\"{expected}\"")
        );
    }
    for (kind, expected) in [
        (GroupChangeKind::Added, "added"),
        (GroupChangeKind::Removed, "removed"),
        (GroupChangeKind::Renamed, "renamed"),
        (GroupChangeKind::BaseChanged, "base_changed"),
        (GroupChangeKind::MembersChanged, "members_changed"),
    ] {
        assert_eq!(
            serde_json::to_string(&kind).unwrap(),
            format!("\"{expected}\"")
        );
    }
}

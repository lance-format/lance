// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP6 C4: explicit index ownership and explicit fast-base placement.
//!
//! These tests drive the public index APIs on a grouped table (B layout) whose
//! groups live on two registered `is_dataset_root=false` bases and at the
//! dataset root, plus one registered `is_dataset_root=true` (true) base:
//!
//! * `CreateIndexBuilder::column_group_id(Option<u32>)` selects an explicit
//!   owner, overrides the automatic single-group inference, and rejects a
//!   group whose members do not cover the complete dependency set;
//! * `create_group_index` creates an explicitly owned index, defaulting to the
//!   group's data base and accepting any registered false base (an explicit
//!   fast base);
//! * `create_index_on_base` keeps the automatic owner rule, now computed from
//!   the complete dependency set (covering and nested dependencies included),
//!   and stays root/global for cross-group sets;
//! * a group-owned index may live on a false base that is not its group's data
//!   base, and `move_index_to_base` / `move_index_to_root` relocate it while
//!   preserving owner, UUID and `content_digest`;
//! * a true (`is_dataset_root=true`) or unregistered base is always rejected as
//!   a write or relocation target, and the legacy (L0) layout keeps its
//!   root/global behavior.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, StructArray,
};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};

use lance_core::Error;
use lance_index::IndexType;
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::ScalarIndexParams;
use lance_table::format::{BasePath, ColumnManifest, IndexMetadata};
use lance_table::io::column_manifest::read_column_manifest_checked;
use lance_table::io::manifest::read_manifest_indexes;

use crate::Dataset;
use crate::dataset::{ColumnGroupMode, CreateColumnGroupSpec, WriteParams};
use crate::index::DatasetIndexExt;

const ROWS: usize = 8;

fn c4_schema() -> Arc<ArrowSchema> {
    let nested = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
    ]);
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
        ArrowField::new("c", DataType::Int32, true),
        ArrowField::new("d", DataType::Utf8, true),
        ArrowField::new("e", DataType::Utf8, true),
        ArrowField::new("s", DataType::Struct(nested), true),
    ]))
}

fn c4_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let ints = |offset: i32| {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(|row| (fragment * 100) as i32 + offset + row as i32),
                )) as ArrayRef
            };
            let texts = |first: &'static str, second: &'static str| {
                Arc::new(StringArray::from_iter_values(
                    (0..ROWS).map(move |row| if row % 2 == 0 { first } else { second }),
                )) as ArrayRef
            };
            let nested = Fields::from(vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ]);
            let s = Arc::new(StructArray::new(nested, vec![ints(0), ints(1)], None)) as ArrayRef;
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    ints(0),
                    ints(10),
                    ints(20),
                    texts("alpha", "beta"),
                    texts("gamma", "delta"),
                    s,
                ],
            )
            .unwrap()
        })
        .collect()
}

fn open_base(base_id: u32, path: &std::path::Path, is_dataset_root: bool) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(format!("wp6-c4-base-{base_id}")),
        is_dataset_root,
    )
}

/// A grouped table with three groups and three registered bases:
///
/// * `nonroot` owns `a` and `d` on false base 1;
/// * `rootgroup` owns `b` at the dataset root and has no false data base;
/// * `far` owns `c`, `e` and `s` (with children `x`/`y`) on false base 2;
/// * base 3 is a `true` (`is_dataset_root=true`) base that must never be a
///   write or relocation target.
async fn c4_dataset(
    uri: &str,
) -> (
    Dataset,
    tempfile::TempDir,
    tempfile::TempDir,
    tempfile::TempDir,
) {
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let schema = c4_schema();
    let batches = c4_batches(&schema, 2);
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
                spec("nonroot", &["a", "d"], Some(1)),
                spec("rootgroup", &["b"], None),
                spec("far", &["c", "e", "s"], Some(2)),
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), false),
                open_base(2, base2.path(), false),
                open_base(3, true_base.path(), true),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (dataset, base1, base2, true_base)
}

/// A plain (legacy L0) table with one registered false base (id 1).
async fn l0_dataset(uri: &str) -> (Dataset, tempfile::TempDir) {
    let base = tempfile::tempdir().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS as i32).map(|row| row * 10),
                )) as ArrayRef,
            ],
        )
        .unwrap(),
    ];
    let written = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let base_id = 1;
    assert!(
        !written.manifest.base_paths.contains_key(&base_id),
        "the fixture starts without a registered false base"
    );
    let dataset = Arc::new(written)
        .add_bases(vec![open_base(base_id, base.path(), false)], None)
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

async fn read_root_indices(dataset: &Dataset) -> Vec<IndexMetadata> {
    read_manifest_indexes(
        dataset.table_state.storage.as_ref(),
        dataset.manifest_location(),
        dataset.manifest(),
    )
    .await
    .unwrap()
}

async fn read_group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let reference = dataset
        .manifest
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("every group definition has a reference");
    let (store, path) = crate::dataset::group_manifest_location(
        dataset.table_state.storage.as_ref(),
        &dataset.table_state.base,
        dataset.manifest(),
        reference,
    )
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

async fn loaded_index(dataset: &Dataset, name: &str) -> IndexMetadata {
    let mut indices = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(indices.len(), 1, "index {name} should have one segment");
    indices.remove(0)
}

fn assert_owned(index: &IndexMetadata, owner: Option<u32>, base: Option<u32>) {
    assert_eq!(index.column_group_id, owner, "{} owner", index.name);
    assert_eq!(index.base_id, base, "{} base", index.name);
}

/// Entries of a false base's root directory: index UUID directories plus
/// `_column_manifests`.
async fn base_root_entries(dataset: &Dataset, base_id: u32) -> Vec<String> {
    let store = dataset.storage(Some(base_id)).await.unwrap();
    let root = dataset.index_dir_for_base(Some(base_id)).unwrap();
    let mut entries = store.read_dir(root).await.unwrap();
    entries.sort();
    entries
}

fn true_base_is_empty(base: &tempfile::TempDir) -> bool {
    std::fs::read_dir(base.path())
        .map(|mut entries| entries.find_map(Result::ok).is_none())
        .unwrap_or(true)
}

async fn filtered_rows(dataset: &Dataset, filter: &str) -> usize {
    use futures::TryStreamExt;

    dataset
        .scan()
        .filter(filter)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .iter()
        .map(|batch| batch.num_rows())
        .sum()
}

fn nonroot_fts_params(covering: &[&str]) -> InvertedIndexParams {
    InvertedIndexParams::default()
        .with_covering_columns(covering.iter().map(|name| name.to_string()).collect())
}

// ---------------------------------------------------------------------------
// Explicit owner API: builder `column_group_id` and `create_group_index`
// ---------------------------------------------------------------------------

/// The explicit owner request wins over the automatic inference, requires the
/// complete dependency set to belong to the group, and places the index on the
/// requested false base (including an explicit fast base and the root for a
/// root group).
#[tokio::test]
async fn explicit_owner_builder_and_create_group_index() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base1, _base2, _true_base) = c4_dataset(uri).await;
    let nonroot = group_id(&dataset, "nonroot");
    let rootgroup = group_id(&dataset, "rootgroup");
    let far = group_id(&dataset, "far");

    // Builder explicit owner on the group's data base.
    let index = dataset
        .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
        .name("a_explicit".to_string())
        .replace(true)
        .column_group_id(Some(nonroot))
        .base_id(Some(1))
        .await
        .unwrap();
    assert_owned(&index, Some(nonroot), Some(1));
    assert!(
        dataset
            .manifest()
            .column_groups
            .iter()
            .any(|definition| definition.group_id == nonroot),
        "non-root group must exist"
    );

    // Builder explicit owner for a root group, placed at the dataset root.
    let index = dataset
        .create_index_builder(&["b"], IndexType::BTree, &ScalarIndexParams::default())
        .name("b_explicit".to_string())
        .replace(true)
        .column_group_id(Some(rootgroup))
        .await
        .unwrap();
    assert_owned(&index, Some(rootgroup), None);

    // Explicit `None` forces root/global even when the single group covers the
    // fields and the build is pinned to a false base.
    let index = dataset
        .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
        .name("a_global".to_string())
        .replace(true)
        .column_group_id(None)
        .base_id(Some(2))
        .await
        .unwrap();
    assert_owned(&index, None, Some(2));

    let reopened = Dataset::open(uri).await.unwrap();
    let root_names: HashSet<String> = read_root_indices(&reopened)
        .await
        .into_iter()
        .map(|index| index.name)
        .collect();
    assert!(
        root_names.contains("a_global"),
        "root/global index stays in the root section"
    );
    assert!(
        !root_names.contains("a_explicit") && !root_names.contains("b_explicit"),
        "explicitly owned indices must not be duplicated into the root index section"
    );
    let nonroot_object = read_group_object(&reopened, nonroot).await;
    let names: Vec<&str> = nonroot_object
        .indices
        .iter()
        .map(|index| index.name.as_str())
        .collect();
    assert_eq!(names, vec!["a_explicit"]);
    assert_eq!(nonroot_object.indices[0].base_id, Some(1));
    let root_object = read_group_object(&reopened, rootgroup).await;
    assert_eq!(
        root_object
            .indices
            .iter()
            .map(|index| index.name.as_str())
            .collect::<Vec<_>>(),
        vec!["b_explicit"]
    );
    assert!(filtered_rows(&reopened, "a = 0").await > 0);
    assert!(filtered_rows(&reopened, "b = 10").await > 0);

    // `create_group_index`: the default base is the group's data base.
    let index = dataset
        .create_group_index(
            nonroot,
            &["a"],
            IndexType::BTree,
            Some("a_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    assert_owned(&index, Some(nonroot), Some(1));

    // A nested dependency is attributed to its top-level parent's group.
    let index = dataset
        .create_group_index(
            far,
            &["s.x"],
            IndexType::BTree,
            Some("sx_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    assert_owned(&index, Some(far), Some(2));

    // A root group may use an explicit fast base.
    let index = dataset
        .create_group_index(
            rootgroup,
            &["b"],
            IndexType::BTree,
            Some("b_fast".to_string()),
            &ScalarIndexParams::default(),
            true,
            Some(2),
        )
        .await
        .unwrap();
    assert_owned(&index, Some(rootgroup), Some(2));
    assert!(filtered_rows(&dataset, "b = 10").await > 0);
}

/// An explicit owner that does not cover the requested columns, a missing
/// group, a non-root group at the dataset root, and true/unregistered bases all
/// fail closed without advancing the dataset version.
#[tokio::test]
async fn explicit_owner_rejections_do_not_commit() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base1, _base2, true_base) = c4_dataset(uri).await;
    let nonroot = group_id(&dataset, "nonroot");
    let version = dataset.version_id();

    // `b` belongs to the root group, not to `nonroot`.
    let error = dataset
        .create_group_index(
            nonroot,
            &["b"],
            IndexType::BTree,
            Some("wrong_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("is not a member of column group"),
        "{error}"
    );

    // A group that does not exist.
    let error = dataset
        .create_group_index(
            99,
            &["a"],
            IndexType::BTree,
            Some("missing_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("does not exist"), "{error}");

    // A non-root group has no root placement.
    let error = dataset
        .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
        .name("root_owned".to_string())
        .column_group_id(Some(nonroot))
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("must be placed on an explicit registered is_dataset_root=false base"),
        "{error}"
    );

    // A true base is never a write target.
    let error = dataset
        .create_group_index(
            nonroot,
            &["a"],
            IndexType::BTree,
            Some("true_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            Some(3),
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    let error = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("true_global".to_string()),
            &ScalarIndexParams::default(),
            true,
            3,
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );

    // An unregistered base is refused too.
    let error = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("missing_base".to_string()),
            &ScalarIndexParams::default(),
            true,
            99,
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("not registered"), "{error}");
    let error = dataset
        .create_group_index(
            nonroot,
            &["a"],
            IndexType::BTree,
            Some("missing_base_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            Some(99),
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("not registered"), "{error}");

    assert!(
        true_base_is_empty(&true_base),
        "rejected builds must not write to the true base"
    );
    assert_eq!(
        dataset.version_id(),
        version,
        "rejected explicit-owner builds must not commit"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(
        reopened.load_indices().await.unwrap().is_empty(),
        "rejected builds must not publish any index"
    );
}

// ---------------------------------------------------------------------------
// Automatic owner: complete dependency set and explicit fast base
// ---------------------------------------------------------------------------

/// `create_index_on_base` infers an owner from the complete dependency set,
/// accepts an explicit fast base that differs from the group's data base, and
/// keeps root/global ownership for cross-group or incomplete dependency sets.
#[tokio::test]
async fn auto_owner_uses_the_complete_dependency_set_and_explicit_fast_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base1, base2, _true_base) = c4_dataset(uri).await;
    let nonroot = group_id(&dataset, "nonroot");
    let rootgroup = group_id(&dataset, "rootgroup");
    let far = group_id(&dataset, "far");

    // Co-located auto owner.
    let index = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("a_auto".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_owned(&index, Some(nonroot), Some(1));

    // Explicit fast base: the group's data base is 1, but the index is built on
    // false base 2 and stays owned by the group.
    let fast = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("a_fast".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_owned(&fast, Some(nonroot), Some(2));
    assert!(
        base2.path().join(fast.uuid.to_string()).is_dir(),
        "explicit fast base index files must be written to the fast base"
    );
    assert!(
        !base1.path().join(fast.uuid.to_string()).exists(),
        "the index must not also be materialized on the group's data base"
    );

    // A root group inferred from a false base keeps the root group as owner.
    let root_fast = dataset
        .create_index_on_base(
            &["b"],
            IndexType::BTree,
            Some("b_auto".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_owned(&root_fast, Some(rootgroup), Some(2));

    // A nested dependency is attributed to its top-level parent's group.
    let nested = dataset
        .create_index_on_base(
            &["s.x"],
            IndexType::BTree,
            Some("sx_auto".to_string()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_owned(&nested, Some(far), Some(2));

    // Covering dependencies inside one group keep that group as owner.
    let fts = dataset
        .create_index_on_base(
            &["d"],
            IndexType::Inverted,
            Some("d_fts_own".to_string()),
            &nonroot_fts_params(&["a"]),
            true,
            1,
        )
        .await
        .unwrap();
    assert_owned(&fts, Some(nonroot), Some(1));

    // A covering dependency from another group makes the dependency set span
    // groups: the index stays root/global on the false base (no rejection).
    let fts_cross = dataset
        .create_index_on_base(
            &["d"],
            IndexType::Inverted,
            Some("d_fts_cross".to_string()),
            &nonroot_fts_params(&["c"]),
            true,
            1,
        )
        .await
        .unwrap();
    assert_owned(&fts_cross, None, Some(1));

    // The default root build is root/global even for fields of a group (2A).
    let root_default = dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            Some("a_root_default".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_owned(&root_default, None, None);

    // Reopen and verify placement, group-object ownership and reads.
    let reopened = Dataset::open(uri).await.unwrap();
    let root_names: HashSet<String> = read_root_indices(&reopened)
        .await
        .into_iter()
        .map(|index| index.name)
        .collect();
    assert!(
        root_names.contains("d_fts_cross") && root_names.contains("a_root_default"),
        "root/global indices must be in the root index section"
    );
    for owned in ["a_auto", "a_fast", "sx_auto", "d_fts_own"] {
        assert!(
            !root_names.contains(owned),
            "group-owned index {owned} must not be in the root index section"
        );
    }
    assert!(
        !root_names.contains("b_auto"),
        "a root group's index lives in the group object, not the root section"
    );

    // The group object lives on the group's data base and records the fast
    // placement.
    let object = read_group_object(&reopened, nonroot).await;
    let fast_meta = object
        .indices
        .iter()
        .find(|index| index.name == "a_fast")
        .expect("the group object records the explicit fast-base index");
    assert_eq!(fast_meta.base_id, Some(2));
    assert_eq!(fast_meta.column_group_id, Some(nonroot));
    let object_auto = object
        .indices
        .iter()
        .find(|index| index.name == "a_auto")
        .expect("the group object records the co-located index");
    assert_eq!(object_auto.base_id, Some(1));

    // The root group object at the dataset root records the false-base
    // placement.
    let root_object = read_group_object(&reopened, rootgroup).await;
    let root_meta = root_object
        .indices
        .iter()
        .find(|index| index.name == "b_auto")
        .expect("the root group object records its index");
    assert_eq!(root_meta.base_id, Some(2));

    // Reads go through the recorded placement.
    assert!(filtered_rows(&reopened, "a = 0").await > 0);
    assert!(filtered_rows(&reopened, "b = 10").await > 0);
    assert!(filtered_rows(&reopened, "s.x = 0").await > 0);
}

/// An explicit owner is checked against the complete dependency set after the
/// build: covering dependencies that fall outside the group are rejected, the
/// version does not advance and the minted build directory is reclaimed.
#[tokio::test]
async fn explicit_owner_rejects_a_cross_group_covering_dependency() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base1, _base2, _true_base) = c4_dataset(uri).await;
    let nonroot = group_id(&dataset, "nonroot");
    let version = dataset.version_id();
    let entries_before = base_root_entries(&dataset, 1).await;

    // `d` is in `nonroot`, but the covering column `c` is in `far`.
    let error = dataset
        .create_index_builder(&["d"], IndexType::Inverted, &nonroot_fts_params(&["c"]))
        .name("d_fts_wrong_group".to_string())
        .replace(true)
        .column_group_id(Some(nonroot))
        .base_id(Some(1))
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("is not a member of column group"),
        "{error}"
    );
    assert_eq!(
        dataset.version_id(),
        version,
        "a rejected index must not commit"
    );
    assert_eq!(
        base_root_entries(&dataset, 1).await,
        entries_before,
        "the rejected build must reclaim its minted base-local index directory"
    );
}

// ---------------------------------------------------------------------------
// Relocation: move_index_to_base / move_index_to_root
// ---------------------------------------------------------------------------

/// A group-owned index may move to another false base (an explicit fast base)
/// and back, preserving owner, UUID, files and `content_digest`; the root
/// counterpart accepts root groups and root/global indices only. True and
/// unregistered targets fail closed.
#[tokio::test]
async fn relocation_preserves_owner_uuid_and_digest() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base1, base2, true_base) = c4_dataset(uri).await;
    let nonroot = group_id(&dataset, "nonroot");
    let rootgroup = group_id(&dataset, "rootgroup");

    // A co-located group-owned index, moved to a different false base.
    let index = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("a_reloc".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_owned(&index, Some(nonroot), Some(1));
    let uuid = index.uuid;
    let digest = index
        .content_digest
        .clone()
        .expect("B new write records a digest");
    let files = index.files.clone().expect("B new write records files");

    dataset.move_index_to_base("a_reloc", 2).await.unwrap();
    let moved = loaded_index(&dataset, "a_reloc").await;
    assert_owned(&moved, Some(nonroot), Some(2));
    assert_eq!(moved.uuid, uuid, "a relocation keeps the segment UUID");
    assert_eq!(
        moved.content_digest.as_ref(),
        Some(&digest),
        "and its content digest"
    );
    assert_eq!(moved.files.as_ref(), Some(&files), "and its file list");
    assert!(
        base2.path().join(uuid.to_string()).is_dir(),
        "relocation must materialize the files on the fast base"
    );
    assert!(filtered_rows(&dataset, "a = 0").await > 0);

    // The group object on the group's data base records the new placement.
    let reopened = Dataset::open(uri).await.unwrap();
    let object = read_group_object(&reopened, nonroot).await;
    let recorded = object
        .indices
        .iter()
        .find(|index| index.name == "a_reloc")
        .expect("the group object keeps the relocated index");
    assert_eq!(recorded.base_id, Some(2));
    assert_eq!(recorded.column_group_id, Some(nonroot));

    // Repeating the move is an idempotent no-op that commits no version.
    let version = dataset.version_id();
    dataset.move_index_to_base("a_reloc", 2).await.unwrap();
    assert_eq!(dataset.version_id(), version);

    // A non-root group's index cannot return to the dataset root.
    let error = dataset.move_index_to_root("a_reloc").await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("non-root column group"),
        "{error}"
    );
    let stayed = loaded_index(&dataset, "a_reloc").await;
    assert_owned(&stayed, Some(nonroot), Some(2));

    // And it can move back to its group's data base, still preserving identity.
    dataset.move_index_to_base("a_reloc", 1).await.unwrap();
    let back = loaded_index(&dataset, "a_reloc").await;
    assert_owned(&back, Some(nonroot), Some(1));
    assert_eq!(back.uuid, uuid);
    assert_eq!(back.content_digest, Some(digest));
    assert!(filtered_rows(&dataset, "a = 0").await > 0);

    // A root group's index may move to a false base and back to the root.
    let root_index = dataset
        .create_group_index(
            rootgroup,
            &["b"],
            IndexType::BTree,
            Some("b_reloc".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    assert_owned(&root_index, Some(rootgroup), None);
    let root_uuid = root_index.uuid;
    let root_digest = root_index.content_digest.clone().unwrap();
    dataset.move_index_to_base("b_reloc", 2).await.unwrap();
    let moved = loaded_index(&dataset, "b_reloc").await;
    assert_owned(&moved, Some(rootgroup), Some(2));
    assert_eq!(moved.uuid, root_uuid);
    assert_eq!(moved.content_digest, Some(root_digest.clone()));
    dataset.move_index_to_root("b_reloc").await.unwrap();
    let back = loaded_index(&dataset, "b_reloc").await;
    assert_owned(&back, Some(rootgroup), None);
    assert_eq!(back.uuid, root_uuid);
    assert_eq!(back.content_digest, Some(root_digest));

    // A root/global index on a false base may also return to the root and move
    // between false bases without gaining an owner.
    let global = dataset
        .create_index_builder(&["c"], IndexType::BTree, &ScalarIndexParams::default())
        .name("c_global".to_string())
        .replace(true)
        .column_group_id(None)
        .base_id(Some(2))
        .await
        .unwrap();
    assert_owned(&global, None, Some(2));
    let global_uuid = global.uuid;
    let global_digest = global.content_digest.clone().unwrap();
    dataset.move_index_to_root("c_global").await.unwrap();
    let back = loaded_index(&dataset, "c_global").await;
    assert_owned(&back, None, None);
    assert_eq!(back.uuid, global_uuid);
    assert_eq!(back.content_digest, Some(global_digest));
    dataset.move_index_to_base("c_global", 1).await.unwrap();
    let moved = loaded_index(&dataset, "c_global").await;
    assert_owned(&moved, None, Some(1));
    assert_eq!(moved.uuid, global_uuid);
    assert!(filtered_rows(&dataset, "c = 20").await > 0);

    // True and unregistered targets fail closed and leave the index in place.
    let version = dataset.version_id();
    let error = dataset.move_index_to_base("a_reloc", 3).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    let error = dataset.move_index_to_base("a_reloc", 99).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("not registered"), "{error}");
    assert!(
        true_base_is_empty(&true_base),
        "rejected relocations must not write to the true base"
    );
    assert_eq!(dataset.version_id(), version);
    let stayed = loaded_index(&dataset, "a_reloc").await;
    assert_owned(&stayed, Some(nonroot), Some(1));
}

// ---------------------------------------------------------------------------
// Legacy layout compatibility
// ---------------------------------------------------------------------------

/// The legacy (L0) layout keeps root/global ownership, accepts base-local
/// builds, and refuses explicit group ownership because there are no column
/// groups to own an index.
#[tokio::test]
async fn legacy_layout_keeps_root_global_ownership() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, base) = l0_dataset(uri).await;

    let index = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("a_l0_base".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_owned(&index, None, Some(1));
    assert!(
        base.path().join(index.uuid.to_string()).is_dir(),
        "the legacy base-local build still writes to its base"
    );

    let index = dataset
        .create_index(
            &["b"],
            IndexType::BTree,
            Some("b_l0_root".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_owned(&index, None, None);

    // Caller-supplied UUIDs keep working on L0.
    let caller_uuid = uuid::Uuid::new_v4();
    let index = dataset
        .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
        .name("a_l0_caller_uuid".to_string())
        .index_uuid(caller_uuid)
        .replace(true)
        .await
        .unwrap();
    assert_eq!(index.uuid, caller_uuid);
    assert_owned(&index, None, None);

    // Explicit group ownership is refused instead of silently ignored.
    let version = dataset.version_id();
    let error = dataset
        .create_index_builder(&["a"], IndexType::BTree, &ScalarIndexParams::default())
        .name("a_l0_owned".to_string())
        .column_group_id(Some(0))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("column-group layout"), "{error}");
    let error = dataset
        .create_group_index(
            0,
            &["a"],
            IndexType::BTree,
            Some("a_l0_group".to_string()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("column-group layout"), "{error}");
    assert_eq!(dataset.version_id(), version);
    assert!(filtered_rows(&dataset, "a = 0").await > 0);
    assert!(
        !Dataset::open(uri)
            .await
            .unwrap()
            .manifest()
            .has_column_groups()
    );
}

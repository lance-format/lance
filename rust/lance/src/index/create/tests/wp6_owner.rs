// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP6 C4: unit coverage for explicit index ownership and the complete
//! dependency set.
//!
//! The end-to-end paths are covered by `dataset::tests::column_group_wp6_c4`.
//! These tests drive [`resolve_index_owner`] with synthetic segment metadata so
//! every dependency shape can be checked without a storage build: a single
//! group, an explicit fast base, a root group, nested fields, covering
//! dependencies, cross-group sets, and reserved/unresolved field ids such as
//! `_rowid`.

use super::*;
use crate::dataset::CreateColumnGroupSpec;
use arrow_schema::{DataType, Field as ArrowField, Fields};
use lance_core::ROW_ID_FIELD_ID;
use lance_table::format::BasePath;

fn c4_schema() -> Arc<arrow_schema::Schema> {
    let nested = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
    ]);
    Arc::new(arrow_schema::Schema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
        ArrowField::new("s", DataType::Struct(nested), true),
    ]))
}

fn c4_batches(
    schema: &Arc<arrow_schema::Schema>,
    fragments: usize,
) -> Vec<arrow_array::RecordBatch> {
    use arrow_array::{ArrayRef, Int32Array, RecordBatch, StructArray};

    (0..fragments)
        .map(|fragment| {
            let rows = 8;
            let column = |offset: i32| {
                Arc::new(Int32Array::from_iter_values(
                    (0..rows).map(|row| (fragment * 100) as i32 + offset + row),
                )) as ArrayRef
            };
            let nested_fields = Fields::from(vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ]);
            let s = Arc::new(StructArray::new(
                nested_fields,
                vec![column(10), column(20)],
                None,
            )) as ArrayRef;
            RecordBatch::try_new(schema.clone(), vec![column(0), column(40), s]).unwrap()
        })
        .collect()
}

fn open_base(base_id: u32, path: &std::path::Path, is_dataset_root: bool) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(format!("wp6-owner-base-{base_id}")),
        is_dataset_root,
    )
}

/// A grouped table with three groups and three registered bases:
///
/// * group 0 (`left`) owns `a` on false base 1;
/// * group 1 (`rootgroup`) owns `b` at the dataset root;
/// * group 2 (`nested`) owns `s` (with children `x`/`y`) on false base 2;
/// * base 3 is a `true` (`is_dataset_root=true`) base that must never be a
///   write target.
async fn ownership_dataset(uri: &str) -> (Dataset, Vec<tempfile::TempDir>) {
    use crate::dataset::ColumnGroupMode;
    use arrow_array::RecordBatchIterator;

    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let base3 = tempfile::tempdir().unwrap();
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
            max_rows_per_file: 8,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![
                spec("left", &["a"], Some(1)),
                spec("rootgroup", &["b"], None),
                spec("nested", &["s"], Some(2)),
            ],
            initial_bases: Some(vec![
                open_base(1, base1.path(), false),
                open_base(2, base2.path(), false),
                open_base(3, base3.path(), true),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (dataset, vec![base1, base2, base3])
}

fn index_with(name: &str, fields: Vec<i32>, covering_fields: Vec<i32>) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_string(),
        fields,
        covering_fields,
        dataset_version: 1,
        fragment_bitmap: Some([0u32].into_iter().collect()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: None,
        content_digest: None,
    }
}

#[tokio::test]
async fn auto_owner_uses_top_level_dependencies_and_explicit_fast_bases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (dataset, _bases) = ownership_dataset(uri).await;
    let field = |name: &str| dataset.schema().field(name).unwrap().id;
    let (a, b, sx) = (field("a"), field("b"), field("s.x"));

    // Single-group dependencies: one group, including a false base that is not
    // the group's data base (an explicit fast base).
    for base in [Some(1), Some(2)] {
        let index = index_with("by_a", vec![a], vec![]);
        assert_eq!(
            resolve_index_owner(&dataset, &index, IndexOwnerRequest::Auto, base).unwrap(),
            Some(0),
            "single-group dependency on {base:?} belongs to group 0"
        );
    }
    // A nested child is attributed to its top-level field's group.
    let index = index_with("by_sx", vec![sx], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        Some(2),
        "a nested dependency belongs to the group of its top-level parent"
    );
    // A root group is inferred too when the build is pinned to a false base.
    let index = index_with("by_b", vec![b], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Auto, Some(2)).unwrap(),
        Some(1)
    );
    // A root build (no base) stays root/global by default.
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Auto, None).unwrap(),
        None
    );

    // A cross-group key set or a cross-group covering dependency cannot be
    // attributed to one group and stays root/global.
    let cross = index_with("cross", vec![a, b], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &cross, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        None
    );
    let covering_cross = index_with("covering_cross", vec![a], vec![b]);
    assert_eq!(
        resolve_index_owner(&dataset, &covering_cross, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        None
    );

    // A reserved hidden dependency (`_rowid`) has no top-level group owner, so
    // the set is incomplete and never yields a group.
    let hidden = index_with("with_rowid", vec![a, ROW_ID_FIELD_ID], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &hidden, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        None
    );

    // Explicit global ownership overrides the single-group inference.
    let index = index_with("global_by_a", vec![a], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Global, Some(2)).unwrap(),
        None
    );
}

#[tokio::test]
async fn explicit_owner_requires_complete_dependencies_group_and_placement() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (dataset, _bases) = ownership_dataset(uri).await;
    let field = |name: &str| dataset.schema().field(name).unwrap().id;
    let (a, b, sx) = (field("a"), field("b"), field("s.x"));

    let index = index_with("by_a", vec![a], vec![]);
    // Co-located on the group's base and on an explicit fast base.
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Group(0), Some(1)).unwrap(),
        Some(0)
    );
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Group(0), Some(2)).unwrap(),
        Some(0),
        "a group-owned index may sit on any registered false base"
    );
    // A root group stays at the root or uses a false base.
    let root_index = index_with("by_b", vec![b], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &root_index, IndexOwnerRequest::Group(1), None).unwrap(),
        Some(1)
    );
    assert_eq!(
        resolve_index_owner(&dataset, &root_index, IndexOwnerRequest::Group(1), Some(2)).unwrap(),
        Some(1)
    );
    // Nested dependency belongs to group 2.
    let nested = index_with("by_sx", vec![sx], vec![]);
    assert_eq!(
        resolve_index_owner(&dataset, &nested, IndexOwnerRequest::Group(2), Some(1)).unwrap(),
        Some(2)
    );

    // A non-root group has no root placement.
    let error =
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Group(0), None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot be owned by column group 0 at the dataset root"),
        "{error}"
    );

    // Cross-group or covering dependencies are rejected, not downgraded.
    let cross = index_with("cross", vec![a, b], vec![]);
    let error =
        resolve_index_owner(&dataset, &cross, IndexOwnerRequest::Group(0), Some(1)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("is not a member of column group 0"),
        "{error}"
    );
    let covering_cross = index_with("covering_cross", vec![a], vec![b]);
    let error = resolve_index_owner(
        &dataset,
        &covering_cross,
        IndexOwnerRequest::Group(0),
        Some(1),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("is not a member of column group 0"),
        "{error}"
    );

    // An unresolved dependency cannot be covered by a group.
    let hidden = index_with("with_rowid", vec![a, ROW_ID_FIELD_ID], vec![]);
    let error =
        resolve_index_owner(&dataset, &hidden, IndexOwnerRequest::Group(0), Some(1)).unwrap_err();
    assert!(
        error.to_string().contains("is not a schema field"),
        "{error}"
    );

    // The group must exist; an index without dependencies is not a group index.
    let error =
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Group(99), Some(1)).unwrap_err();
    assert!(error.to_string().contains("does not exist"), "{error}");
    let empty = index_with("empty", vec![], vec![]);
    let error =
        resolve_index_owner(&dataset, &empty, IndexOwnerRequest::Group(0), Some(1)).unwrap_err();
    assert!(
        error.to_string().contains("declares no field dependencies"),
        "{error}"
    );

    // System indices never belong to a group.
    let mut system = index_with("__lance_mem_wal", vec![a], vec![]);
    system.column_group_id = None;
    let error =
        resolve_index_owner(&dataset, &system, IndexOwnerRequest::Group(0), Some(1)).unwrap_err();
    assert!(error.to_string().contains("system index"), "{error}");
    assert_eq!(
        resolve_index_owner(&dataset, &system, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        None
    );
}

#[tokio::test]
async fn legacy_layout_keeps_root_global_ownership_for_every_request() {
    use arrow_array::RecordBatchIterator;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = c4_schema();
    let batches = c4_batches(&schema, 1);
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 8,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(!dataset.manifest.has_column_groups());
    let a = dataset.schema().field("a").unwrap().id;
    let index = index_with("by_a", vec![a], vec![]);

    // L0 builds stay root/global for the automatic and explicit-global rules.
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Auto, Some(1)).unwrap(),
        None
    );
    assert_eq!(
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Global, Some(1)).unwrap(),
        None
    );
    // Naming an owner on a legacy table is refused instead of silently ignored.
    let error =
        resolve_index_owner(&dataset, &index, IndexOwnerRequest::Group(0), Some(1)).unwrap_err();
    assert!(
        error.to_string().contains("no column groups")
            && error.to_string().contains("legacy layout"),
        "{error}"
    );
}

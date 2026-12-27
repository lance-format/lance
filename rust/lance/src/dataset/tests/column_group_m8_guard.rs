// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: The Lance Authors

//! WP4-M8 write-gate activation and P0 guards.
//!
//! These tests pin the guards that turn the dormant column-group write gate on
//! and close the remaining P0 holes on a B-layout table:
//!
//! * legacy schema/table post-image operations (`Merge`, `MergeDelta`,
//!   `Project`, `Overwrite`, `Clone`, `Unknown`) are refused on a B table while
//!   data, config, index and restore operations stay admitted;
//! * the `#12148` placement policy (`table_metadata["lance.column_groups.placement"]`)
//!   is refused whenever the table is (or becomes) a B table, and stays on the
//!   legacy layout untouched;
//! * a root data file carrying a field of a group placed on a false base is
//!   refused at publish, while root groups, ungrouped fields and legacy root
//!   cross-group layouts are not caught by the narrow check;
//! * `UpdateColumnGroup` no-ops are refused and `name_column_group` to the
//!   current key publishes nothing;
//! * an empty B layout refuses copies and keeps its state on append; empty
//!   (S2) groups drop, data/index-bearing groups do not;
//! * index ownership guards (default root/global, base-pinned auto owner,
//!   explicit owner rejections, wire-level legacy `CreateIndex` /
//!   `AddIndexSegment` negatives);
//! * a cast on a B table is refused with an actionable message.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use lance_core::Error;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::utils::CachedFileSize;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::column_manifest::COLUMN_GROUP_PLACEMENT_POLICY_KEY;
use lance_table::format::{
    BasePath, CONTENT_DIGEST_LEN, DataFile, Fragment, IndexFile, IndexMetadata, Manifest,
    content_digest_of,
};
use lance_table::transaction::action::{
    Action, AddColumnGroup, AddDataFile, AddIndexSegment, CompositeOperation, DropColumnGroup,
    FieldRef, Ref, TombstoneFieldData, UpdateColumnGroup, UserStep,
};
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    ColumnAlteration, CommitBuilder, CreateColumnGroupSpec, RegroupColumnGroupsRequest,
    RegroupGroup, WriteDestination, WriteParams,
};
use crate::index::DatasetIndexExt;

const ROWS: usize = 8;

fn flat_schema(columns: &[&str]) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(
        columns
            .iter()
            .map(|name| ArrowField::new(*name, DataType::Int32, true))
            .collect::<Vec<_>>(),
    ))
}

/// One batch whose `column` values are `offset + column * 100 + row`.
fn flat_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let columns = (0..schema.fields().len())
        .map(|column| {
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + (column * 100 + row) as i32),
            )) as ArrayRef
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(schema.clone(), columns).unwrap()
}

fn flat_batches(schema: &Arc<ArrowSchema>, fragments: usize, offset: i32) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| flat_batch(schema, offset + (fragment * 1000) as i32))
        .collect()
}

fn spec(
    name: Option<&str>,
    version: Option<&str>,
    columns: &[&str],
    base_id: Option<u32>,
) -> CreateColumnGroupSpec {
    CreateColumnGroupSpec {
        name: name.map(str::to_string),
        version: version.map(str::to_string),
        columns: columns.iter().map(|column| column.to_string()).collect(),
        base_id,
    }
}

fn grouped_params(specs: Vec<CreateColumnGroupSpec>, bases: Option<Vec<BasePath>>) -> WriteParams {
    WriteParams {
        max_rows_per_file: ROWS,
        column_group_specs: specs,
        initial_bases: bases,
        skip_auto_cleanup: true,
        ..Default::default()
    }
}

async fn create_table(
    uri: &str,
    schema: Arc<ArrowSchema>,
    batches: Vec<RecordBatch>,
    params: WriteParams,
) -> Result<Dataset, Error> {
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
}

async fn create_grouped(
    uri: &str,
    columns: &[&str],
    specs: Vec<CreateColumnGroupSpec>,
    fragments: usize,
    bases: Option<Vec<BasePath>>,
) -> Dataset {
    let schema = flat_schema(columns);
    let batches = flat_batches(&schema, fragments, 0);
    create_table(uri, schema, batches, grouped_params(specs, bases))
        .await
        .unwrap()
}

async fn column_values(dataset: &Dataset, column: &str) -> Vec<i32> {
    let batch = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec()
}

fn group_id(dataset: &Dataset, name: &str) -> u32 {
    dataset
        .manifest()
        .column_groups
        .iter()
        .find(|definition| definition.name == name)
        .unwrap_or_else(|| panic!("missing column group `{name}`"))
        .group_id
}

fn field_id(dataset: &Dataset, name: &str) -> i32 {
    dataset
        .schema()
        .field(name)
        .unwrap_or_else(|| panic!("missing field `{name}`"))
        .id
}

async fn commit_transaction(dataset: &mut Dataset, operation: Operation) -> Result<(), Error> {
    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
}

fn composite_transaction(read_version: u64, actions: Vec<Action>) -> Transaction {
    Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "m8 guard", actions,
        )])),
        None,
    )
}

async fn commit_actions(
    dataset: &Dataset,
    actions: Vec<Action>,
    properties: Option<HashMap<String, String>>,
) -> Result<Dataset, Error> {
    let mut builder = CommitBuilder::new(WriteDestination::Dataset(Arc::new(dataset.clone())))
        .with_experimental_composite_operations(true);
    if let Some(properties) = properties {
        builder = builder.with_transaction_properties(properties);
    }
    builder
        .execute(composite_transaction(dataset.manifest.version, actions))
        .await
}

/// The stored root manifest location of `version`, which must still be readable.
async fn version_location(
    dataset: &Dataset,
    version: u64,
) -> (
    Arc<lance_io::storage::Storage>,
    lance_table::io::commit::ManifestLocation,
) {
    let snapshot = dataset
        .checkout_version(version)
        .await
        .expect("the snapshot is readable before it is rewritten");
    (
        snapshot.table_state.storage.clone(),
        snapshot.table_state.manifest_location.clone(),
    )
}

/// Rewrite a stored root manifest in place, bypassing publish validation, so a
/// test can plant a state a writer must refuse to read or restore.
async fn rewrite_stored_manifest(
    store: &lance_io::storage::Storage,
    location: &lance_table::io::commit::ManifestLocation,
    edit: impl FnOnce(&mut Manifest),
) {
    let mut manifest =
        lance_table::io::manifest::read_manifest_root(store, &location.path, location.size)
            .await
            .expect("the stored root manifest decodes");
    edit(&mut manifest);
    lance_table::io::commit::write_manifest_file_to_path(
        store,
        &mut manifest,
        None,
        &location.path,
        None,
    )
    .await
    .expect("the raw manifest write succeeds");
}

/// Write one V2_1 file covering `columns` with the dataset field ids, returning
/// the `DataFile` metadata (with `fields`/`base_id` unset, as `AddDataFile`
/// requires).
async fn write_data_file(
    dataset: &Dataset,
    relative: &str,
    columns: &[&str],
    batch: RecordBatch,
) -> DataFile {
    use lance_file::versions::v2_1;

    let path = dataset.data_dir().join(relative);
    let object_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let mut group_schema = dataset.schema().clone();
    group_schema.fields = columns
        .iter()
        .map(|name| dataset.schema().field(name).unwrap().clone())
        .collect();
    let mut writer =
        v2_1::create_writer(object_writer, group_schema, FileWriterOptions::default()).unwrap();
    for (column_idx, array) in batch.columns().iter().enumerate() {
        writer
            .write_column(column_idx, array.clone())
            .await
            .unwrap();
    }
    let summary = writer.finish().await.unwrap();
    let mut data_file = DataFile::new_unstarted(relative, ConcreteFileVersion::V2_1);
    data_file.column_indices = (0..batch.num_columns() as i32).collect::<Vec<_>>().into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
    data_file
}

/// Commit a legacy `Operation::Append` whose single fragment is one root file
/// covering `columns` (an old/imported all-column root file).
async fn append_legacy_root_fragment(
    dataset: &Dataset,
    columns: &[&str],
    batch: RecordBatch,
) -> Result<Dataset, Error> {
    let relative = "legacy-root-cross-group.lance";
    let mut data_file = write_data_file(dataset, relative, columns, batch).await;
    data_file.fields = columns
        .iter()
        .map(|name| field_id(dataset, name))
        .collect::<Vec<_>>()
        .into();
    let mut fragment = Fragment::new(0);
    fragment.physical_rows = Some(ROWS);
    fragment.files = vec![data_file];
    let before: Vec<u64> = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .collect();
    let committed = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Operation::Append {
            fragments: vec![fragment],
        },
        Some(dataset.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await?;
    assert!(
        committed
            .manifest()
            .fragments
            .iter()
            .any(|fragment| !before.contains(&fragment.id)),
        "the legacy root fragment is published"
    );
    Ok(committed)
}

// ---------------------------------------------------------------------------
// Write-gate activation
// ---------------------------------------------------------------------------

/// Legacy post-image operations cannot express explicit group definitions and
/// are refused on a B table; nothing is published and the table stays intact.
#[tokio::test]
async fn write_gate_refuses_legacy_schema_operations_on_a_b_layout() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(None, None, &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let version = dataset.version_id();
    let schema = dataset.schema().clone();
    let current_fragments = dataset.manifest().fragments.as_ref().clone();
    let operations = vec![
        (
            "merge",
            Operation::Merge {
                fragments: current_fragments,
                schema: schema.clone(),
                preserves_nullability: true,
            },
        ),
        (
            "merge_delta",
            Operation::MergeDelta {
                fragments: vec![],
                schema: schema.clone(),
                preserves_nullability: true,
            },
        ),
        (
            "project",
            Operation::Project {
                schema: schema.clone(),
                preserves_nullability: true,
            },
        ),
        (
            "overwrite",
            Operation::Overwrite {
                fragments: vec![],
                schema: schema.clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
        ),
        (
            "clone",
            Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: 1,
                ref_path: "memory://m8-clone".into(),
                branch_name: None,
            },
        ),
    ];
    for (name, operation) in operations {
        let error = commit_transaction(&mut dataset, operation)
            .await
            .expect_err("a legacy post-image operation is refused on a B table");
        assert!(
            matches!(error, Error::NotSupported { .. }),
            "{name}: unexpected error: {error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("column-group"), "{name}: {message}");
    }
    assert_eq!(
        dataset.version_id(),
        version,
        "a refused operation must publish nothing"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert_eq!(reopened.manifest().column_groups.len(), 1);
    assert_eq!(column_values(&reopened, "a").await.len(), ROWS);
}

/// Data, config, index and restore operations remain admitted on a B table.
#[tokio::test]
async fn write_gate_admits_data_config_index_and_restore_operations() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(None, None, &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let definitions = dataset.manifest().column_groups.clone();

    // Append.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let appended_version = dataset.version_id() + 1;
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 10_000))], schema),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), appended_version);
    assert_eq!(dataset.manifest().column_groups, definitions);

    // UpdateConfig (legacy) with unrelated metadata.
    dataset
        .update_metadata([("m8.allowed", "yes")])
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest().table_metadata.get("m8.allowed"),
        Some(&"yes".to_string())
    );

    // Legacy CreateIndex on a grouped field stays root/global.
    let index = dataset
        .create_index(
            &["b"],
            IndexType::BTree,
            Some("m8_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(index.column_group_id, None);

    // Delete.
    let rows_before = column_values(&dataset, "a").await.len();
    dataset.delete("a = 0").await.unwrap();
    let rows_after = column_values(&dataset, "a").await.len();
    assert!(
        rows_after < rows_before,
        "the delete is admitted on a B table"
    );

    // Restore of an earlier grouped version.
    let mut old = dataset.checkout_version(appended_version).await.unwrap();
    old.restore().await.unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups, definitions);
    assert_eq!(
        reopened
            .manifest()
            .table_metadata
            .get("m8.allowed")
            .map(String::as_str),
        None,
        "the restore reinstates the target version's metadata"
    );
}

// ---------------------------------------------------------------------------
// #12148 placement policy
// ---------------------------------------------------------------------------

/// On the L0 layout the `#12148` policy is left alone (it is not interpreted as
/// definitions); switching the table to the B layout while the policy is
/// present is refused. Removing the policy on L0 is the migration path and
/// lets the switch land.
#[tokio::test]
async fn placement_policy_stays_legacy_on_l0_and_blocks_a_layout_switch() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(&["a", "b"]);
    let mut dataset = create_table(
        uri,
        schema,
        flat_batches(&flat_schema(&["a", "b"]), 1, 0),
        WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(!dataset.manifest().has_column_groups());
    dataset
        .update_metadata([(COLUMN_GROUP_PLACEMENT_POLICY_KEY, "{\"version\":1}")])
        .await
        .unwrap();

    // Reading an L0 table with the policy is normal; the key is not interpreted
    // as column-group state.
    let mut dataset = Dataset::open(uri).await.unwrap();
    let manifest = dataset.manifest();
    assert!(!manifest.has_column_groups());
    assert!(manifest.column_groups.is_empty());
    assert!(manifest.column_manifests.is_empty());
    assert_eq!(
        manifest
            .table_metadata
            .get(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
            .map(String::as_str),
        Some("{\"version\":1}")
    );

    // Ordinary L0 writes still work with the policy present.
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&arrow_schema, 10_000))], arrow_schema),
            None,
        )
        .await
        .unwrap();
    dataset.update_metadata([("m8.other", "v")]).await.unwrap();
    assert!(!dataset.manifest().has_column_groups());

    // Switching to B while the policy is present is refused before any version.
    let version = dataset.version_id();
    let a_id = field_id(&dataset, "a");
    let b_id = field_id(&dataset, "b");
    let group = || {
        AddColumnGroup::try_new(
            0,
            "all".into(),
            "v1".into(),
            vec![FieldRef::Committed(a_id), FieldRef::Committed(b_id)],
            None,
        )
        .unwrap()
    };
    let error = commit_actions(&dataset, vec![Action::AddColumnGroup(group())], None)
        .await
        .expect_err("switching to B while the #12148 policy is present must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{message}"
    );
    assert!(message.contains("only placement authority"), "{message}");
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert!(!reopened.manifest().has_column_groups());
    assert!(
        reopened
            .manifest()
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );

    // Removing the policy on L0 and then switching lands: the definitions are
    // the single placement authority once the B layout is active.
    let mut dataset = Dataset::open(uri).await.unwrap();
    dataset
        .update_metadata([(COLUMN_GROUP_PLACEMENT_POLICY_KEY, None::<&str>)])
        .await
        .unwrap();
    assert!(
        !dataset
            .manifest()
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );
    let committed = commit_actions(&dataset, vec![Action::AddColumnGroup(group())], None)
        .await
        .unwrap();
    assert!(committed.manifest().has_column_groups());
    assert_eq!(committed.manifest().column_groups.len(), 1);
    assert_eq!(
        committed.manifest().column_groups[0].field_ids,
        vec![a_id, b_id]
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(column_values(&reopened, "a").await.len(), 2 * ROWS);
}

/// A B table refuses `UpdateConfig` (table metadata) that sets or keeps the
/// `#12148` placement policy; unrelated metadata updates remain admitted.
#[tokio::test]
async fn b_layout_update_metadata_guards_the_placement_policy() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(None, None, &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let version = dataset.version_id();

    let error = dataset
        .update_metadata([(COLUMN_GROUP_PLACEMENT_POLICY_KEY, "{\"version\":1}")])
        .await
        .expect_err("setting the #12148 policy on a B table must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{message}"
    );
    assert!(message.contains("only placement authority"), "{message}");
    assert_eq!(dataset.version_id(), version);
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(
        !reopened
            .manifest()
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );

    // Metadata updates that do not introduce the policy are admitted.
    dataset.update_metadata([("m8.note", "ok")]).await.unwrap();
    assert_eq!(
        dataset.manifest().table_metadata.get("m8.note"),
        Some(&"ok".to_string())
    );
    dataset
        .update_metadata([("m8.only", "x")])
        .replace()
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest().table_metadata.get("m8.only"),
        Some(&"x".to_string())
    );
    assert!(
        !dataset
            .manifest()
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );
}

/// A stored B-layout manifest that carries the placement policy is unreadable:
/// the definitions and the policy would be two placement authorities.
#[tokio::test]
async fn reading_a_b_layout_with_the_placement_policy_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(Some("g"), Some("v1"), &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let store = dataset.table_state.storage.clone();
    let location = dataset.table_state.manifest_location.clone();
    rewrite_stored_manifest(store.as_ref(), &location, |manifest| {
        manifest
            .table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
    })
    .await;

    let error = Dataset::open(uri)
        .await
        .expect_err("reading a B table with the #12148 policy must fail closed");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{message}"
    );
    assert!(message.contains("only placement authority"), "{message}");

    // Removing the key from the stored manifest makes the B table readable again.
    rewrite_stored_manifest(store.as_ref(), &location, |manifest| {
        manifest
            .table_metadata
            .remove(COLUMN_GROUP_PLACEMENT_POLICY_KEY);
    })
    .await;
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.manifest().column_groups.len(), 1);
}

/// `Restore` refuses a B+policy target and refuses a restore whose result would
/// combine B state (sticky layout flag + high-water mark) with the policy.
#[tokio::test]
async fn restore_refuses_b_layout_policy_targets_and_results() {
    // Target B version + policy: the target read fails closed.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(Some("g"), Some("v1"), &["a", "b"], None)],
        1,
        None,
    )
    .await;
    for offset in [10_000, 20_000] {
        let schema = Arc::new(ArrowSchema::from(dataset.schema()));
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(flat_batch(&schema, offset))], schema),
                None,
            )
            .await
            .unwrap();
    }
    assert_eq!(dataset.version_id(), 3);
    let (store, v2) = version_location(&dataset, 2).await;
    rewrite_stored_manifest(store.as_ref(), &v2, |manifest| {
        manifest
            .table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
    })
    .await;
    let mut current = Dataset::open(uri).await.unwrap();
    assert_eq!(current.version_id(), 3);
    let error = commit_transaction(&mut current, Operation::Restore { version: 2 })
        .await
        .expect_err("restoring a B+policy target must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{error}"
    );
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), 3);

    // Result validation: current is a B table (empty B layout) and the target
    // is a pre-group legacy version that still carries the policy. Restoring it
    // would publish an empty B layout together with the policy.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(&["a", "b"]);
    let mut dataset = create_table(
        uri,
        schema,
        flat_batches(&flat_schema(&["a", "b"]), 1, 0),
        WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&arrow_schema, 10_000))], arrow_schema),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), 2);
    let (store1, v1) = version_location(&dataset, 1).await;
    rewrite_stored_manifest(store1.as_ref(), &v1, |manifest| {
        manifest
            .table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
    })
    .await;
    let (store2, v2) = version_location(&dataset, 2).await;
    rewrite_stored_manifest(store2.as_ref(), &v2, |manifest| {
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.max_column_group_id = Some(0);
    })
    .await;
    let mut current = Dataset::open(uri).await.unwrap();
    assert!(current.manifest().has_column_groups());
    assert_eq!(current.version_id(), 2);
    let error = commit_transaction(&mut current, Operation::Restore { version: 1 })
        .await
        .expect_err("a restore result combining B state with the policy must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{message}"
    );
    assert!(message.contains("only placement authority"), "{message}");
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), 2);
}

// ---------------------------------------------------------------------------
// Root file carrying a false-base group's field
// ---------------------------------------------------------------------------

/// A root data file that carries a field of a group placed on a false base is
/// refused at publish. Normal grouped appends (per-group files) and legacy
/// root cross-group layouts over root groups are unaffected.
#[tokio::test]
async fn root_file_carrying_false_base_group_fields_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());
    let dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![
            spec(Some("root_group"), Some("v1"), &["a"], None),
            spec(Some("fast_group"), Some("v1"), &["b"], Some(1)),
        ],
        1,
        Some(vec![BasePath::new(1, base_uri, Some("fast".into()), false)]),
    )
    .await;
    let version = dataset.version_id();
    let schema = flat_schema(&["a", "b"]);
    let batch = flat_batch(&schema, 50_000);
    let error = append_legacy_root_fragment(&dataset, &["a", "b"], batch)
        .await
        .expect_err("a root file carrying a false-base group's field must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("at the dataset root"), "{message}");
    assert!(message.contains("column group"), "{message}");
    assert!(
        message.contains("move_column_group") || message.contains("RegroupColumnGroupsRequest"),
        "{message}"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert_eq!(reopened.manifest().column_groups.len(), 2);

    // The normal grouped append writes one root file for the root group and one
    // file on the false base for the other group; the root check does not fire.
    let mut dataset = reopened;
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let appended = dataset.version_id() + 1;
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 60_000))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), appended);
    let fragment = dataset.manifest().fragments.last().unwrap();
    assert_eq!(fragment.files.len(), 2);
    assert_eq!(
        fragment
            .files
            .iter()
            .filter(|file| file.base_id.is_none())
            .count(),
        1,
        "the root group's file stays at the root"
    );
    assert_eq!(
        fragment
            .files
            .iter()
            .filter(|file| file.base_id == Some(1))
            .count(),
        1,
        "the false-base group's file goes to its base"
    );

    // Legacy/imported root cross-group files over root groups remain tolerated:
    // no group is on a false base, so the narrow check does not fire.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![
            spec(None, None, &["a"], None),
            spec(None, None, &["b"], None),
        ],
        1,
        None,
    )
    .await;
    let version = dataset.version_id();
    let committed = append_legacy_root_fragment(&dataset, &["a", "b"], flat_batch(&schema, 50_000))
        .await
        .expect("a legacy root cross-group file over root groups is tolerated");
    assert_eq!(committed.version_id(), version + 1);
    assert_eq!(committed.manifest().column_groups.len(), 2);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    assert_eq!(reopened.manifest().column_groups.len(), 2);
}

// ---------------------------------------------------------------------------
// UpdateColumnGroup no-ops and same-key renames
// ---------------------------------------------------------------------------

/// An `UpdateColumnGroup` with nothing to change is refused by the constructor,
/// and one that resolves to the current definition is rejected by apply. A
/// same-key rename and a repeated move publish nothing.
#[tokio::test]
async fn update_column_group_noop_and_same_key_rename_are_refused_or_skipped() {
    // Constructor: all defaults / empty lists have no change.
    let error =
        UpdateColumnGroup::try_new(Ref::Committed(0), None, None, vec![], vec![], None, false)
            .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("UpdateColumnGroup has no change"),
        "{error}"
    );

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(Some("price"), Some("v1"), &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let group = group_id(&dataset, "price");
    let high_water = dataset.manifest().max_column_group_id;
    let version = dataset.version_id();

    // Same-key rename: returns without committing an empty version.
    dataset
        .name_column_group(group, "price", "v1")
        .await
        .unwrap();
    assert_eq!(
        dataset.version_id(),
        version,
        "renaming a group to its current key must publish nothing"
    );
    dataset
        .name_column_group(group, "cost", "v2")
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    dataset
        .name_column_group(group, "cost", "v2")
        .await
        .unwrap();
    assert_eq!(
        dataset.version_id(),
        version + 1,
        "repeating the completed rename must publish nothing"
    );

    // An update that resolves to the current definition is rejected.
    let unchanged = UpdateColumnGroup::try_new(
        Ref::Committed(u64::from(group)),
        Some("cost".into()),
        Some("v2".into()),
        vec![],
        vec![],
        None,
        false,
    )
    .unwrap();
    let error = commit_actions(&dataset, vec![Action::UpdateColumnGroup(unchanged)], None)
        .await
        .expect_err("an unchanged UpdateColumnGroup must be rejected");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("unchanged"), "{error}");
    assert_eq!(dataset.version_id(), version + 1);

    // Clearing a base that is already the root resolves to the current
    // definition as well.
    let same_base = UpdateColumnGroup::try_new(
        Ref::Committed(u64::from(group)),
        None,
        None,
        vec![],
        vec![],
        None,
        true,
    )
    .unwrap();
    let error = commit_actions(&dataset, vec![Action::UpdateColumnGroup(same_base)], None)
        .await
        .expect_err("clearing an already-root base must be rejected");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("unchanged"), "{error}");
    assert_eq!(dataset.version_id(), version + 1);

    // 3A identity plan after the rename publishes nothing either.
    let identity = RegroupColumnGroupsRequest {
        source_groups: vec![group],
        groups: vec![RegroupGroup::retain(group, ["a", "b"]).with_key("cost", "v2")],
    };
    assert!(
        dataset
            .regroup_column_groups(identity)
            .await
            .unwrap()
            .is_none(),
        "an identity plan returns None without a version"
    );
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(dataset.manifest().max_column_group_id, high_water);

    // Q4 retry: a move to the base the group already has publishes nothing.
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(Some("move_me"), Some("v1"), &["a", "b"], None)],
        1,
        Some(vec![BasePath::new(1, base_uri, Some("fast".into()), false)]),
    )
    .await;
    let moved_version = dataset.version_id() + 1;
    dataset.move_column_group("move_me", "v1", 1).await.unwrap();
    assert_eq!(dataset.version_id(), moved_version);
    dataset.move_column_group("move_me", "v1", 1).await.unwrap();
    assert_eq!(
        dataset.version_id(),
        moved_version,
        "repeating a completed group move must publish nothing"
    );
}

// ---------------------------------------------------------------------------
// Empty B layout, copies, append
// ---------------------------------------------------------------------------

/// After every group is dropped the empty B layout still refuses copies and
/// `without_column_groups`, keeps its high-water mark and sticky flag, and
/// accepts root appends without rebuilding definitions or references.
#[tokio::test]
async fn empty_b_layout_refuses_copies_and_keeps_its_state_on_append() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let blob_field = complete_blob_v2_field("blob", true);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
        blob_field,
    ]));
    let make_batch = |offset: i32| {
        let blobs = complete_blob_v2_array(
            (0..ROWS).map(|_| Some(b"hello".to_vec())).collect(),
            vec![None; ROWS],
            vec![None; ROWS],
            vec![None; ROWS],
            None,
        );
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + row as i32),
            )) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|row| offset + 100 + row as i32),
            )) as ArrayRef,
            blobs,
        ];
        RecordBatch::try_new(schema.clone(), columns).unwrap()
    };
    let mut dataset = create_table(
        uri,
        schema.clone(),
        vec![make_batch(0)],
        WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: ROWS,
            column_group_specs: vec![
                spec(Some("left"), Some("v1"), &["a"], None),
                spec(Some("right"), Some("v1"), &["b"], None),
            ],
            skip_auto_cleanup: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_groups.len(), 2);
    let blob_id = field_id(&dataset, "blob");
    let high_water = dataset.manifest().max_column_group_id;
    let group_version = dataset.version_id();

    dataset.drop_column_group("left", "v1").await.unwrap();
    dataset.drop_column_group("right", "v1").await.unwrap();
    let mut dataset = Dataset::open(uri).await.unwrap();
    let manifest = dataset.manifest();
    assert!(manifest.has_column_groups(), "an empty B layout is still B");
    assert!(manifest.column_groups.is_empty());
    assert!(manifest.column_manifests.is_empty());
    assert_eq!(manifest.max_column_group_id, high_water);
    assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);

    // Copy paths refuse before touching the destination.
    let copy_dir = tempfile::tempdir().unwrap();
    let branch_source = dataset.version_id();
    let error = dataset
        .create_branch("empty", branch_source, None)
        .await
        .expect_err("branch of an empty B layout is refused");
    assert_copy_refused(error, "branch");
    let error = dataset
        .reserve_branch("empty-reserved", branch_source)
        .await
        .expect_err("branch reservation on an empty B layout is refused");
    assert_copy_refused(error, "branch");
    let target = copy_dir.path().join("deep");
    let error = dataset
        .deep_clone(target.to_str().unwrap(), 1, None)
        .await
        .expect_err("deep clone of an empty B layout is refused");
    assert_copy_refused(error, "deep clone");
    assert!(!target.exists());
    let target = copy_dir.path().join("deep-resume");
    let error = dataset
        .deep_clone_with_resume(target.to_str().unwrap(), 1, None, true)
        .await
        .expect_err("resumable deep clone of an empty B layout is refused");
    assert_copy_refused(error, "deep clone");
    let target = copy_dir.path().join("shallow");
    let error = dataset
        .shallow_clone(target.to_str().unwrap(), 1, None)
        .await
        .expect_err("shallow clone of an empty B layout is refused");
    assert_copy_refused(error, "shallow clone");
    let error = dataset
        .manifest()
        .without_column_groups()
        .expect_err("without_column_groups must refuse an empty B layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(error.to_string().contains("column-group"), "{error}");

    // Append: files stay at the root, no definitions or references are rebuilt,
    // and the high-water mark and sticky flag survive. Dropping the groups also
    // dropped their fields, so the appended batch carries the remaining blob
    // column only.
    let append_schema = Arc::new(ArrowSchema::from(dataset.schema()));
    assert_eq!(append_schema.fields().len(), 1);
    let appended = dataset.version_id() + 1;
    let blobs = complete_blob_v2_array(
        (0..ROWS).map(|_| Some(b"world".to_vec())).collect(),
        vec![None; ROWS],
        vec![None; ROWS],
        vec![None; ROWS],
        None,
    );
    let batch = RecordBatch::try_new(append_schema.clone(), vec![blobs]).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], append_schema),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), appended);
    let manifest = dataset.manifest();
    assert!(manifest.has_column_groups());
    assert!(manifest.column_groups.is_empty());
    assert!(manifest.column_manifests.is_empty());
    assert_eq!(manifest.max_column_group_id, high_water);
    assert_ne!(manifest.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    assert_ne!(manifest.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT, 0);
    let fragment = manifest.fragments.last().unwrap();
    assert!(
        fragment.files.iter().all(|file| file.base_id.is_none()),
        "empty-B appends keep their data files at the root"
    );
    assert!(
        fragment
            .files
            .iter()
            .any(|file| file.fields.contains(&blob_id)),
        "the appended row carries the remaining ungrouped blob column"
    );

    // Both versions stay readable.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 2 * ROWS);
    let old = reopened.checkout_version(group_version).await.unwrap();
    assert_eq!(old.manifest().column_groups.len(), 2);
    assert_eq!(column_values(&old, "a").await.len(), ROWS);
}

fn assert_copy_refused(error: Error, operation: &str) {
    assert!(
        matches!(error, Error::NotSupported { .. }),
        "unexpected error: {error:?}"
    );
    let message = error.to_string();
    assert!(message.contains("column-group"), "{message}");
    assert!(message.contains(operation), "{message}");
}

// ---------------------------------------------------------------------------
// DropColumnGroup: empty groups, data and index guards, tombstone + rebind
// ---------------------------------------------------------------------------

/// Empty (S2) groups drop on the root and on a false base; a group with data or
/// with an owned index refuses; tombstoning and re-binding the group's fields
/// in the same operation lets the drop land.
#[tokio::test]
async fn drop_column_group_guards_empty_data_index_and_tombstoned_groups() {
    // Empty (S2) groups on the root and on a false base drop on a complete
    // commit: the loaded group-object signal certifies the false-base group is
    // empty.
    let dir = tempfile::tempdir().unwrap();
    let base_dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_dir.path().display());
    let schema = flat_schema(&["a", "b"]);
    let empty: Vec<Result<RecordBatch, arrow_schema::ArrowError>> = Vec::new();
    let dataset = Dataset::write(
        RecordBatchIterator::new(empty, schema),
        uri,
        Some(WriteParams {
            column_group_specs: vec![
                spec(Some("empty_root"), Some("v1"), &["a"], None),
                spec(Some("empty_base"), Some("v1"), &["b"], Some(1)),
            ],
            initial_bases: Some(vec![BasePath::new(1, base_uri, Some("fast".into()), false)]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest().column_groups.len(), 2);
    let root_group = group_id(&dataset, "empty_root");
    let base_group = group_id(&dataset, "empty_base");
    let high_water = dataset.manifest().max_column_group_id;
    let committed = commit_actions(
        &dataset,
        vec![Action::DropColumnGroup(DropColumnGroup::new(
            Ref::Committed(u64::from(root_group)),
        ))],
        None,
    )
    .await
    .unwrap();
    assert!(
        committed
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.group_id != root_group)
    );
    let committed = commit_actions(
        &committed,
        vec![Action::DropColumnGroup(DropColumnGroup::new(
            Ref::Committed(u64::from(base_group)),
        ))],
        None,
    )
    .await
    .expect("an empty group on a false base drops when the group objects are loaded");
    assert!(committed.manifest().column_groups.is_empty());
    assert!(committed.manifest().has_column_groups());
    assert_eq!(committed.manifest().max_column_group_id, high_water);
    // The dropped groups' fields become ungrouped and stay in the schema.
    let reopened = Dataset::open(uri).await.unwrap();
    assert!(reopened.schema().field("a").is_some());
    assert!(reopened.schema().field("b").is_some());

    // A group that still has data refuses; tombstoning and re-binding its
    // fields with `TombstoneFieldData` + `AddDataFile` lets the drop land.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(&["a", "b"]);
    let dataset = create_table(
        uri,
        schema.clone(),
        flat_batches(&schema, 1, 0),
        grouped_params(
            vec![
                spec(Some("gone"), Some("v1"), &["a"], None),
                spec(Some("keep"), Some("v1"), &["b"], None),
            ],
            None,
        ),
    )
    .await
    .unwrap();
    let gone = group_id(&dataset, "gone");
    let keep = group_id(&dataset, "keep");
    let a_id = field_id(&dataset, "a");
    let fragment_id = dataset.manifest().fragments[0].id;
    let version = dataset.version_id();
    let error = commit_actions(
        &dataset,
        vec![Action::DropColumnGroup(DropColumnGroup::new(
            Ref::Committed(u64::from(gone)),
        ))],
        None,
    )
    .await
    .expect_err("a group that still has data must refuse to drop");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("still has data files"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);

    let expected_a = column_values(&dataset, "a").await;
    let expected_b = column_values(&dataset, "b").await;
    // The rebound file carries the same values as the current `a` column
    // (both are rows 0..ROWS), so the new version reads identical data.
    let a_batch = flat_batch(&flat_schema(&["a"]), 0);
    let rebound = write_data_file(&dataset, "rebound-a.lance", &["a"], a_batch).await;
    let committed = commit_actions(
        &dataset,
        vec![
            Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
                Ref::Committed(fragment_id),
                vec![FieldRef::Committed(a_id)],
                false,
            )),
            Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(u64::from(gone)))),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(fragment_id),
                    rebound,
                    vec![FieldRef::Committed(a_id)],
                    None,
                    false,
                )
                .unwrap(),
            ),
        ],
        None,
    )
    .await
    .expect("tombstoning and re-binding the group's data lets the drop land");
    assert!(
        committed
            .manifest()
            .column_groups
            .iter()
            .all(|definition| definition.group_id != gone)
    );
    assert_eq!(committed.manifest().column_groups.len(), 1);
    assert_eq!(committed.manifest().column_groups[0].group_id, keep);
    assert_eq!(
        committed.manifest().max_column_group_id,
        Some(gone.max(keep))
    );
    assert_eq!(column_values(&committed, "a").await, expected_a);
    assert_eq!(column_values(&committed, "b").await, expected_b);
    let old = committed.checkout_version(version).await.unwrap();
    assert_eq!(old.manifest().column_groups.len(), 2);
    assert_eq!(column_values(&old, "a").await, expected_a);

    // A group that still owns an index refuses to drop.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = flat_schema(&["a", "b"]);
    let mut dataset = create_table(
        uri,
        schema.clone(),
        flat_batches(&schema, 1, 0),
        grouped_params(
            vec![
                spec(Some("indexed"), Some("v1"), &["a"], None),
                spec(Some("plain"), Some("v1"), &["b"], None),
            ],
            None,
        ),
    )
    .await
    .unwrap();
    let indexed = group_id(&dataset, "indexed");
    dataset
        .create_group_index(
            indexed,
            &["a"],
            IndexType::BTree,
            Some("indexed_idx".into()),
            &ScalarIndexParams::default(),
            true,
            None,
        )
        .await
        .unwrap();
    let version = dataset.version_id();
    let error = commit_actions(
        &dataset,
        vec![Action::DropColumnGroup(DropColumnGroup::new(
            Ref::Committed(u64::from(indexed)),
        ))],
        None,
    )
    .await
    .expect_err("a group that owns index metadata must refuse to drop");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("still owns index metadata"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);
}

// ---------------------------------------------------------------------------
// CreateIndex guards (option 1: legacy CreateIndex stays admitted)
// ---------------------------------------------------------------------------

fn manual_index(
    name: &str,
    dataset_version: u64,
    fields: Vec<i32>,
    base_id: Option<u32>,
    owner: Option<u32>,
    digest: Option<u8>,
) -> IndexMetadata {
    let files = vec![IndexFile {
        path: format!("{name}.idx"),
        size_bytes: 8,
        file_metadata_size_bytes: None,
        digest: digest.map(|byte| vec![byte; CONTENT_DIGEST_LEN]),
    }];
    let content_digest = digest.map(|_| content_digest_of(&files).unwrap());
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_string(),
        fields,
        covering_fields: vec![],
        dataset_version,
        fragment_bitmap: Some([0u32].into_iter().collect()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id,
        files: Some(files),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: owner,
        content_digest,
    }
}

/// Ownership rules on the public builders and wire-level negatives for the
/// legacy `CreateIndex` operation and V2 `AddIndexSegment` actions.
#[tokio::test]
async fn create_index_ownership_and_wire_guards_on_a_b_layout() {
    let dir = tempfile::tempdir().unwrap();
    let base_dirs = [
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    ];
    let uri = dir.path().to_str().unwrap();
    let bases = vec![
        BasePath::new(
            1,
            format!("file://{}", base_dirs[0].path().display()),
            Some("fast-1".into()),
            false,
        ),
        BasePath::new(
            2,
            format!("file://{}", base_dirs[1].path().display()),
            Some("fast-2".into()),
            false,
        ),
        BasePath::new(
            3,
            format!("file://{}", base_dirs[2].path().display()),
            Some("true-3".into()),
            true,
        ),
    ];
    let mut dataset = create_grouped(
        uri,
        &["a", "b", "c", "d"],
        vec![
            spec(Some("left"), Some("v1"), &["a", "b"], Some(1)),
            spec(Some("right"), Some("v1"), &["c", "d"], Some(2)),
        ],
        1,
        Some(bases),
    )
    .await;
    let left = group_id(&dataset, "left");

    // 1) Default root build: root/global owner even though the field is grouped.
    let default_index = dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            Some("default_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(default_index.column_group_id, None);
    assert_eq!(default_index.base_id, None);

    // 2) Base-pinned single-group build: auto owner Some(g), on the group's base.
    let pinned = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("pinned_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(pinned.column_group_id, Some(left));
    assert_eq!(pinned.base_id, Some(1));

    // 3) Explicit fast base: the auto owner follows the dependency set, not the base.
    let fast = dataset
        .create_index_on_base(
            &["b"],
            IndexType::Bitmap,
            Some("fast_idx".into()),
            &ScalarIndexParams::default(),
            true,
            2,
        )
        .await
        .unwrap();
    assert_eq!(fast.column_group_id, Some(left));
    assert_eq!(fast.base_id, Some(2));

    // 4) Explicit Some(g) for a field outside the group is refused as an
    // incomplete dependency set. (Cross-group/ungrouped auto ownership falling
    // back to None is covered by the WP6-C4 auto-owner test over a covering
    // dependency set.)
    let error = dataset
        .create_index_builder(&["c"], IndexType::BTree, &ScalarIndexParams::default())
        .name("explicit_cross".into())
        .base_id(Some(1))
        .column_group_id(Some(left))
        .await
        .expect_err("an explicit owner must cover the complete dependency set");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("not a member of column group"),
        "{error}"
    );

    // 5) A true (dataset-root-layout) extra base is never an index write target.
    let error = dataset
        .create_index_on_base(
            &["a"],
            IndexType::BTree,
            Some("true_base_idx".into()),
            &ScalarIndexParams::default(),
            true,
            3,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );

    // Wire-level legacy `CreateIndex` negatives (bypassing the builders).
    let version = dataset.version_id();
    let a_id = field_id(&dataset, "a");
    let c_id = field_id(&dataset, "c");

    // Owner names a group that has no definition.
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![manual_index(
                "orphan_idx",
                version,
                vec![a_id],
                Some(1),
                Some(99),
                Some(0x11),
            )],
            removed_indices: vec![],
        },
    )
    .await
    .expect_err("an index owned by a missing group must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("no column-group definition"),
        "{error}"
    );

    // A non-root group's index at the root (outside a Q4 intermediate version).
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![manual_index(
                "root_owned_idx",
                version,
                vec![a_id],
                None,
                Some(left),
                Some(0x12),
            )],
            removed_indices: vec![],
        },
    )
    .await
    .expect_err("a non-root group's index at the root must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("stored at the dataset root") || message.contains("root group"),
        "{message}"
    );

    // An unregistered base.
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![manual_index(
                "unregistered_base_idx",
                version,
                vec![a_id],
                Some(99),
                None,
                Some(0x13),
            )],
            removed_indices: vec![],
        },
    )
    .await
    .expect_err("an unregistered index base must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("not registered in base_paths"),
        "{error}"
    );

    // A digest-less new segment on the B layout.
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![manual_index(
                "digestless_idx",
                version,
                vec![a_id],
                None,
                None,
                None,
            )],
            removed_indices: vec![],
        },
    )
    .await
    .expect_err("a digest-less new segment must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("digest"), "{error}");

    // Wire-level V2 `AddIndexSegment`: an explicit owner over a cross-group
    // dependency set is refused by apply.
    let wrong_owner = manual_index(
        "seg_bad_owner",
        version,
        vec![a_id, c_id],
        Some(1),
        Some(left),
        Some(0x21),
    );
    let segment = AddIndexSegment::from_metadata_unchecked(&wrong_owner).unwrap();
    let error = commit_actions(&dataset, vec![Action::AddIndexSegment(segment)], None)
        .await
        .expect_err("a V2 segment owned by a group must only depend on its members");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("not a member of column group"),
        "{error}"
    );
    // The refused wire commits published nothing.
    assert_eq!(dataset.version_id(), version);
    let reopened = Dataset::open(uri).await.unwrap();
    let names: Vec<String> = reopened
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|index| index.name.clone())
        .collect();
    assert!(!names.contains(&"orphan_idx".to_string()), "{names:?}");
    assert!(!names.contains(&"root_owned_idx".to_string()), "{names:?}");
    assert!(!names.contains(&"digestless_idx".to_string()), "{names:?}");
    assert!(!names.contains(&"seg_bad_owner".to_string()), "{names:?}");
}

// ---------------------------------------------------------------------------
// Cast on a B table
// ---------------------------------------------------------------------------

/// A cast on a B table is refused with the actionable message; a rename keeps
/// the group and uses the V2 `AlterField` path.
#[tokio::test]
async fn cast_on_a_b_layout_is_refused_with_an_actionable_message() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(None, None, &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let version = dataset.version_id();
    let definitions = dataset.manifest().column_groups.clone();
    let error = dataset
        .alter_columns(&[ColumnAlteration::new("a".into()).cast_to(DataType::Int64)])
        .await
        .expect_err("a cast on a B table is not supported");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("Casting columns on a table with column-group state"),
        "{message}"
    );
    assert!(
        message.contains("Rename or change nullability instead"),
        "{message}"
    );
    assert_eq!(dataset.version_id(), version);
    assert_eq!(dataset.manifest().column_groups, definitions);

    // Rename only: admitted via V2 `AlterField`, group definitions unchanged.
    dataset
        .alter_columns(&[ColumnAlteration::new("a".into()).rename("a2".into())])
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    assert_eq!(dataset.manifest().column_groups, definitions);
    assert!(dataset.schema().field("a2").is_some());
}

/// Expiry verifies the held snapshot through root identity and must therefore
/// work on a grouped table: it deletes only old manifests and never needs the
/// group objects themselves.
#[tokio::test]
async fn grouped_table_expire_verifies_root_identity_and_keeps_group_objects() {
    use crate::dataset::expire::{ExpireVersionsPolicyBuilder, expire_versions};

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = create_grouped(
        uri,
        &["a", "b"],
        vec![spec(Some("g"), Some("v1"), &["a", "b"], None)],
        1,
        None,
    )
    .await;
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let mut dataset = dataset;
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(flat_batch(&schema, 10_000))], schema),
            None,
        )
        .await
        .unwrap();
    let latest = dataset.version_id();
    assert!(latest > 1);
    let stats = expire_versions(
        &dataset,
        ExpireVersionsPolicyBuilder::default()
            .before_version(latest)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(stats.versions_removed, latest - 1);
    assert_eq!(stats.failed_deletes, 0);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), latest);
    assert_eq!(reopened.manifest().column_groups.len(), 1);
    assert_eq!(reopened.count_rows(None).await.unwrap(), ROWS * 2);
}

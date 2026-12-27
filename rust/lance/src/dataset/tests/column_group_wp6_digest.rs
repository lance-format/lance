// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP6 C1–C3: column-group layout digest enforcement, write-time digest
//! production, and UUID / directory guards.
//!
//! These tests drive the public write and read paths on a grouped table (B
//! layout) and assert:
//!
//! * every new segment — root/global and group-owned — records a digest for
//!   each file and a matching `content_digest` computed from the bytes on
//!   storage;
//! * the legacy `CreateIndex` commit path refuses new digest-less segments and
//!   refuses same-UUID content replacement while allowing same-content
//!   relocation;
//! * caller-supplied UUIDs, uncommitted builds and caller-supplied segment
//!   commits are refused on the column-group layout while the legacy layout
//!   keeps working;
//! * relocation (`move_index_to_base`) reuses the same UUID and digest, resumes
//!   an identical partial copy, and refuses mismatched or extra target objects;
//! * duplicate index segment UUIDs fail closed on read.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use lance_core::Error;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::format::{
    BasePath, CONTENT_DIGEST_LEN, ColumnGroupDefinition, ColumnManifestRef, IndexFile,
    IndexMetadata, Manifest, ManifestBuildConfig, content_digest_of, file_digest,
};
use lance_table::io::column_manifest::read_column_manifest_checked;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode, NewColumnTransform,
    WriteParams,
};
use crate::index::DatasetIndexExt;

const ROWS: usize = 8;

fn ab_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]))
}

fn ab_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let columns = (0..2)
                .map(|column| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|row| (fragment * 100 + column * 10 + row) as i32),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        })
        .collect()
}

fn open_file_base(base_id: u32, path: &std::path::Path) -> BasePath {
    BasePath::new(
        base_id,
        format!("file://{}", path.display()),
        Some(format!("wp6-base-{base_id}")),
        false,
    )
}

fn group_spec(name: &str, column: &str, base_id: Option<u32>) -> ColumnGroupSpec {
    ColumnGroupSpec {
        key: ColumnGroupKey {
            name: name.to_string(),
            version: "v1".to_string(),
        },
        mode: ColumnGroupWriteMode::NewGeneration,
        columns: vec![column.to_string()],
        base_id,
    }
}

/// A grouped (B layout) table with a named group on a registered false base 1.
async fn grouped_dataset_on_base(uri: &str) -> (Dataset, tempfile::TempDir) {
    let base = tempfile::tempdir().unwrap();
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(2),
            initial_bases: Some(vec![open_file_base(1, base.path())]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            group_spec("traffic_light", "tl_red", Some(1)),
        )
        .await
        .unwrap();
    (dataset, base)
}

/// A plain (legacy L0) table.
async fn plain_dataset(uri: &str) -> Dataset {
    let schema = ab_schema();
    let batches = ab_batches(&schema, 2);
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// Read the bytes of every file of `index` from the store its `base_id` names.
async fn read_index_files(dataset: &Dataset, index: &IndexMetadata) -> Vec<(IndexFile, Vec<u8>)> {
    let store = dataset.storage(index.base_id).await.unwrap();
    let dir = dataset
        .index_dir_for_base(index.base_id)
        .unwrap()
        .join(index.uuid.to_string());
    let files = index
        .files
        .as_deref()
        .expect("a column-group layout index must persist its files");
    let mut out = Vec::with_capacity(files.len());
    for file in files {
        let bytes = store
            .read_one_all(&dir.clone().join(file.path.as_str()))
            .await
            .unwrap();
        out.push((file.clone(), bytes.to_vec()));
    }
    out
}

/// Assert the digest invariants a column-group layout write must satisfy.
async fn assert_full_digests(dataset: &Dataset, index: &IndexMetadata) {
    assert!(
        !index.uuid.is_nil(),
        "{}: a server-generated UUID must not be nil",
        index.name
    );
    let files = index.files.as_deref().expect("must persist the file list");
    for file in files {
        let digest = file
            .digest
            .as_deref()
            .unwrap_or_else(|| panic!("{}: file {} has no digest", index.name, file.path));
        assert_eq!(
            digest.len(),
            CONTENT_DIGEST_LEN,
            "{}: file {} digest must be 32 bytes",
            index.name,
            file.path
        );
    }
    let recorded = index
        .content_digest
        .as_deref()
        .expect("must record content_digest");
    assert_eq!(recorded.len(), CONTENT_DIGEST_LEN);
    assert_eq!(
        recorded,
        content_digest_of(files).unwrap().as_slice(),
        "{}: content_digest must match the canonical encoding of its files",
        index.name
    );
    for (file, bytes) in read_index_files(dataset, index).await {
        assert_eq!(
            bytes.len() as u64,
            file.size_bytes,
            "{}: recorded size must match storage",
            index.name
        );
        assert_eq!(
            file.digest.as_deref(),
            Some(file_digest(&bytes).as_slice()),
            "{}: file digest must be the BLAKE3-256 of the stored bytes",
            index.name
        );
    }
}

async fn commit_transaction(dataset: &mut Dataset, operation: Operation) -> crate::Result<()> {
    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
}

fn manual_index(
    name: &str,
    uuid: Uuid,
    fields: Vec<i32>,
    base_id: Option<u32>,
    owner: Option<u32>,
    files: Option<Vec<IndexFile>>,
    content_digest: Option<Vec<u8>>,
) -> IndexMetadata {
    IndexMetadata {
        uuid,
        name: name.to_string(),
        fields,
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some([0u32].into_iter().collect()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id,
        files,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: owner,
        content_digest,
    }
}

// ---------------------------------------------------------------------------
// C2: write-time digest production
// ---------------------------------------------------------------------------

/// Both root/global and group-owned index writes record per-file digests and a
/// matching `content_digest`, and the digests are the BLAKE3-256 of the bytes
/// actually stored.
#[tokio::test]
async fn write_paths_record_digests_for_root_global_and_group_owned_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;

    // Default create_index: root placement and explicit `None` owner.
    let root = dataset
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            Some("root_tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(root.base_id, None);
    assert_eq!(root.column_group_id, None);

    // create_index_on_base: pinned to the group's base, owner follows the group.
    let owned = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("owned_tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    assert_eq!(owned.base_id, Some(1));
    assert!(
        owned.column_group_id.is_some(),
        "a single-group build on its base is group-owned"
    );

    // A second scalar type on a plain column: root/global Bitmap index.
    let bitmap = dataset
        .create_index(
            &["b"],
            IndexType::Bitmap,
            Some("b_bitmap_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(bitmap.column_group_id, None);

    for index in [&root, &owned, &bitmap] {
        assert_full_digests(&dataset, index).await;
    }

    // Reopening reads the persisted digests back unchanged.
    let reopened = Dataset::open(uri).await.unwrap();
    for index in [&root, &owned, &bitmap] {
        let loaded = reopened.load_indices_by_name(&index.name).await.unwrap();
        assert_eq!(loaded.len(), 1, "{}", index.name);
        assert_eq!(
            loaded[0].content_digest, index.content_digest,
            "{}",
            index.name
        );
        assert_eq!(loaded[0].files, index.files, "{}", index.name);
    }
}

/// The write path reads the fresh files back; a pre-existing directory or
/// tampered file cannot sneak in under a server-generated UUID. This test
/// exercises the relocation target guard directly through `move_index_to_base`,
/// which is the public write path that may legitimately see an existing target
/// directory.
#[tokio::test]
async fn relocation_reuses_same_uuid_and_digest_and_guards_the_target_directory() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;

    // A root/global index (owner None) placed directly on a group's base: the
    // move must keep `None` ownership and the same UUID/content.
    let created = dataset
        .create_index(
            &["tl_red"],
            IndexType::BTree,
            Some("root_tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_full_digests(&dataset, &created).await;
    let uuid = created.uuid;
    let content_digest = created.content_digest.clone();
    let files = created.files.clone().unwrap();

    let target_store = dataset.storage(Some(1)).await.unwrap();
    let target_dir = dataset
        .index_dir_for_base(Some(1))
        .unwrap()
        .join(uuid.to_string());
    let expected_path = files[0].path.clone();

    // 1) A target directory with an unexpected object must be refused, and the
    //    unexpected object must not be deleted.
    let extra = target_dir.clone().join("stale-extra.idx");
    target_store
        .put(&extra, &bytes::Bytes::from_static(b"unexpected"))
        .await
        .unwrap();
    let error = dataset
        .move_index_to_base("root_tl_idx", 1)
        .await
        .expect_err("extra target objects must fail closed");
    assert!(
        error.to_string().contains("unexpected object"),
        "unexpected error: {error}"
    );
    assert!(target_store.exists(&extra).await.unwrap());
    target_store.delete(&extra).await.unwrap();

    // 2) A target file with different content must be refused, not overwritten.
    let target_file = target_dir.clone().join(expected_path.as_str());
    target_store
        .put(&target_file, &bytes::Bytes::from_static(b"not the index"))
        .await
        .unwrap();
    let error = dataset
        .move_index_to_base("root_tl_idx", 1)
        .await
        .expect_err("a mismatched target file must fail closed");
    assert!(
        error.to_string().contains("different content"),
        "unexpected error: {error}"
    );
    assert_eq!(
        target_store
            .read_one_all(&target_file)
            .await
            .unwrap()
            .as_ref(),
        b"not the index",
        "a mismatched target file must not be overwritten"
    );
    // Clear the mismatched target: a partial copy whose file is already
    // identical is what a resumed relocation is allowed to see.
    target_store.delete(&target_file).await.unwrap();

    // 3) A partial identical copy is resumed: the missing files are written and
    //    the existing identical file is reused.
    let first_bytes = dataset
        .storage(None)
        .await
        .unwrap()
        .read_one_all(
            &dataset
                .indices_dir()
                .join(uuid.to_string())
                .join(expected_path.as_str()),
        )
        .await
        .unwrap();
    target_store.put(&target_file, &first_bytes).await.unwrap();
    dataset.move_index_to_base("root_tl_idx", 1).await.unwrap();

    let moved = dataset.load_indices_by_name("root_tl_idx").await.unwrap();
    assert_eq!(moved.len(), 1);
    assert_eq!(moved[0].uuid, uuid, "relocation keeps the segment UUID");
    assert_eq!(moved[0].base_id, Some(1));
    assert_eq!(moved[0].column_group_id, None, "owner is preserved");
    assert_eq!(
        moved[0].content_digest, content_digest,
        "relocation keeps the content digest"
    );
    assert_eq!(moved[0].files, Some(files));
    for (_, bytes) in read_index_files(&dataset, &moved[0]).await {
        assert!(!bytes.is_empty());
    }
    // Repeating the move is a no-op.
    dataset.move_index_to_base("root_tl_idx", 1).await.unwrap();
    let again = dataset.load_indices_by_name("root_tl_idx").await.unwrap();
    assert_eq!(again[0].uuid, uuid);
    assert_eq!(again[0].base_id, Some(1));
}

// ---------------------------------------------------------------------------
// C3: caller UUID / uncommitted / existing-segment guards
// ---------------------------------------------------------------------------

#[tokio::test]
async fn caller_uuid_and_uncommitted_builds_are_rejected_on_column_group_layout() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;
    let caller_uuid = Uuid::from_u128(0xDEAD_BEEF);

    // create_index with a caller UUID.
    let error = dataset
        .create_index_builder(&["b"], IndexType::BTree, &ScalarIndexParams::default())
        .name("caller_uuid_idx".to_string())
        .index_uuid(caller_uuid)
        .await
        .expect_err("caller UUIDs are refused on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error.to_string().contains("caller-supplied index UUID"),
        "{error}"
    );

    // create_index_on_base with a caller UUID.
    let error = dataset
        .create_index_builder(&["tl_red"], IndexType::BTree, &ScalarIndexParams::default())
        .name("caller_uuid_base_idx".to_string())
        .base_id(Some(1))
        .index_uuid(caller_uuid)
        .await
        .expect_err("caller UUIDs are refused for base-local builds");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(error.to_string().contains("index UUID"), "{error}");

    // The standalone segment builder refuses caller UUIDs too.
    let error = dataset
        .index_segment_builder(&["b"], IndexType::BTree, &ScalarIndexParams::default())
        .index_uuid(caller_uuid)
        .execute()
        .await
        .expect_err("IndexSegmentBuilder refuses caller UUIDs on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error.to_string().contains("caller-supplied index UUID"),
        "{error}"
    );

    // create_index_uncommitted is refused outright on the column-group layout.
    let error = dataset
        .create_index_builder(&["b"], IndexType::BTree, &ScalarIndexParams::default())
        .name("uncommitted_idx".to_string())
        .execute_uncommitted()
        .await
        .expect_err("create_index_uncommitted is refused on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("create_index_uncommitted is not supported"),
        "{error}"
    );

    // Committing caller-supplied existing segments is refused too.
    let error = dataset
        .commit_existing_index_segments("existing_idx", "b", Vec::<IndexMetadata>::new())
        .await
        .expect_err("commit_existing_index_segments is refused on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("commit_existing_index_segments is not supported"),
        "{error}"
    );
    let error = dataset
        .merge_existing_index_segments(Vec::<IndexMetadata>::new())
        .await
        .expect_err("merge_existing_index_segments is refused on the column-group layout");
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("merge_existing_index_segments is not supported"),
        "{error}"
    );

    // The failed attempts did not publish anything.
    assert!(dataset.load_indices().await.unwrap().is_empty());
}

/// The legacy layout keeps accepting caller UUIDs and stays digest-less on
/// write, so the column-group layout's refusals do not leak into L0.
#[tokio::test]
async fn legacy_layout_still_accepts_caller_uuids_without_digests() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = plain_dataset(uri).await;
    let caller_uuid = Uuid::from_u128(0x1234_5678);
    let created = dataset
        .create_index_builder(&["b"], IndexType::BTree, &ScalarIndexParams::default())
        .name("l0_idx".to_string())
        .index_uuid(caller_uuid)
        .await
        .unwrap();
    assert_eq!(created.uuid, caller_uuid);
    let files = created.files.as_deref().unwrap_or_default();
    assert!(files.iter().all(|file| file.digest.is_none()));
    assert_eq!(created.content_digest, None);
}

// ---------------------------------------------------------------------------
// C1: legacy CreateIndex commit enforcement on the column-group layout
// ---------------------------------------------------------------------------

#[tokio::test]
async fn legacy_create_index_commit_requires_digests_but_allows_relocation() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;
    let existing = dataset
        .create_index(
            &["b"],
            IndexType::BTree,
            Some("b_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let field_id = dataset.schema().field("b").unwrap().id;

    // A brand-new segment without digests is refused by the commit path.
    let digestless = manual_index(
        "digestless_idx",
        Uuid::new_v4(),
        vec![field_id],
        None,
        None,
        Some(vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 8,
            file_metadata_size_bytes: None,
            digest: None,
        }]),
        None,
    );
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![digestless],
            removed_indices: vec![],
        },
    )
    .await
    .expect_err("a new digest-less segment must be refused on the column-group layout");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("column-group layout requires new index"),
        "{error}"
    );
    assert!(error.to_string().contains("digest"), "{error}");

    // Reusing a committed UUID for different content is refused; the error
    // names the relocation rule.
    let replacement_files = vec![IndexFile {
        path: "index.idx".into(),
        size_bytes: 32,
        file_metadata_size_bytes: None,
        digest: Some(vec![0xAB; CONTENT_DIGEST_LEN]),
    }];
    let replaced = manual_index(
        "b_idx",
        existing.uuid,
        vec![field_id],
        existing.base_id,
        existing.column_group_id,
        Some(replacement_files.clone()),
        Some(content_digest_of(&replacement_files).unwrap()),
    );
    let error = commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![replaced],
            removed_indices: vec![existing.clone()],
        },
    )
    .await
    .expect_err("reusing a committed UUID for new content must be refused");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("does not allow replacing"),
        "{error}"
    );
    assert!(error.to_string().contains("content_digest"), "{error}");

    // A same-UUID same-content relocation (only `base_id` changes) is accepted.
    let mut relocated = existing.clone();
    relocated.base_id = Some(1);
    commit_transaction(
        &mut dataset,
        Operation::CreateIndex {
            new_indices: vec![relocated],
            removed_indices: vec![existing.clone()],
        },
    )
    .await
    .expect("a same-content relocation is the one allowed UUID reuse");
    let reloaded = dataset.load_indices_by_name("b_idx").await.unwrap();
    assert_eq!(reloaded.len(), 1);
    assert_eq!(reloaded[0].uuid, existing.uuid);
    assert_eq!(reloaded[0].base_id, Some(1));
    assert_eq!(reloaded[0].content_digest, existing.content_digest);
}

// ---------------------------------------------------------------------------
// C3: read-side duplicate UUID fail-closed
// ---------------------------------------------------------------------------

async fn commit_manifest(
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

async fn read_group_object(
    dataset: &Dataset,
    reference: &ColumnManifestRef,
) -> lance_table::format::ColumnManifest {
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

/// A root/global index and a column-group index that share one UUID must make
/// every read path fail closed with a duplicate-UUID error, not silently keep
/// one of the two.
#[tokio::test]
async fn read_rejects_duplicate_uuid_across_root_and_group_objects() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;

    // Keep the group-owned index and a root/global index live.
    let root = dataset
        .create_index(
            &["b"],
            IndexType::BTree,
            Some("root_b_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let owned = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("owned_tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    let group_id = owned.column_group_id.expect("owned index has an owner");

    // Inject a group-owned duplicate of the root/global segment under a
    // different logical name and the group's base, then let publish write the
    // group object directly.
    let mut duplicate = root.clone();
    duplicate.name = "dup_owned_idx".to_string();
    duplicate.column_group_id = Some(group_id);
    duplicate.base_id = Some(1);
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    indices.push(duplicate);

    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    commit_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect("direct write should publish the duplicate for the read test");

    // The group object now carries the duplicated UUID; read must fail closed.
    let opened = Dataset::open(uri).await.unwrap();
    let (_, reference) = group_for_field(&opened, "tl_red");
    let group = read_group_object(&opened, reference).await;
    assert!(
        group.indices.iter().any(|index| index.uuid == root.uuid),
        "precondition: the group object carries the duplicated UUID"
    );
    let error = opened
        .load_indices()
        .await
        .expect_err("duplicate segment UUIDs must fail closed on read");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("must name one logical index"),
        "{error}"
    );
    assert!(
        error.to_string().contains(&root.uuid.to_string()),
        "{error}"
    );

    // describe_indices goes through the same read path and fails too.
    let Err(error) = opened.describe_indices(None).await else {
        panic!("describe_indices must fail closed on duplicate UUIDs");
    };
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("must name one logical index"),
        "{error}"
    );
}

fn group_for_field<'a>(
    dataset: &'a Dataset,
    field_name: &str,
) -> (ColumnGroupDefinition, &'a ColumnManifestRef) {
    let field_id = dataset
        .schema()
        .field(field_name)
        .unwrap_or_else(|| panic!("missing field {field_name}"))
        .id;
    let manifest = dataset.manifest();
    let definition = manifest
        .column_groups
        .iter()
        .find(|definition| definition.field_ids.contains(&field_id))
        .unwrap_or_else(|| panic!("no column group owns field {field_name}"))
        .clone();
    let reference = manifest
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == definition.group_id)
        .expect("every definition has a reference");
    (definition, reference)
}

/// Duplicate UUIDs within one group object are rejected too.
#[tokio::test]
async fn read_rejects_duplicate_uuid_within_one_group_object() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let (mut dataset, _base) = grouped_dataset_on_base(uri).await;

    let owned = dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("owned_tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    // A second copy of the same segment in the same group object.
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    indices.push(owned.clone());

    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    commit_manifest(&dataset, &mut manifest, Some(indices))
        .await
        .expect("direct write should publish the duplicate for the read test");

    let opened = Dataset::open(uri).await.unwrap();
    let error = opened
        .load_indices()
        .await
        .expect_err("duplicate segment UUIDs within one group must fail closed");
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
    assert!(
        error.to_string().contains(&owned.uuid.to_string()),
        "{error}"
    );
}

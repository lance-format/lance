// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{num::NonZero, sync::Arc};

use arrow_array::record_batch;
use lance_core::{Error, Result, cache::LanceCache, datatypes::Schema, utils::address::RowAddress};
use lance_file::{version::ConcreteFileVersion, versions};
use lance_io::object_store::ObjectStore;
use lance_table::{
    feature_flags::{Feature, apply_feature_flags},
    format::{
        BasePath, DataFile, DataStorageFormat, Fragment, Manifest, ROW_ID_FIELD_ID, RowIdMeta,
    },
    io::commit::{ManifestNamingScheme, write_manifest_file_to_path},
};
use lance_table_runtime::{
    Table, TableBuilder,
    rowids::{get_row_id_index_with_cache, load_row_id_sequence},
};

async fn table_with_spilled_ids(tmp: &tempfile::TempDir) -> Result<Table> {
    let uri = tmp.path().to_str().unwrap();
    let (store, root) = ObjectStore::from_uri(uri).await?;
    let original = tmp.path().join("original");
    let version = ConcreteFileVersion::V2_1;
    let write = async |folder: &str, nested: bool, start: u64| -> Result<_> {
        let mut path = root.clone().join(folder);
        if nested {
            path = path.join("data");
        }
        let batch = record_batch!(
            ("values", UInt64, vec![10_u64, 11, 12]),
            ("ids", UInt64, vec![start, start + 1, start + 2])
        )?;
        let schema = Schema::try_from(batch.schema_ref().as_ref())?;
        let out = store.create(&path.join("shared.lance")).await?;
        let mut writer = versions::create_writer(version, out, schema.clone(), Default::default())?;
        writer.write_batch(&batch).await?;
        Ok((schema, writer.finish().await?.size_bytes))
    };
    let (mut schema, size) = write("original", true, 0).await?;
    write("other", true, 100).await?;
    write("original", false, 100).await?;
    schema.fields.truncate(1);
    let mut fragment = Fragment::new(0);
    fragment.physical_rows = Some(3);
    fragment.row_id_meta = Some(RowIdMeta::Column);
    fragment.files.push(DataFile::new(
        "shared.lance",
        vec![0, ROW_ID_FIELD_ID],
        vec![0, 1],
        version,
        NonZero::new(size),
        Some(7),
    ));
    let mut manifest = Manifest::new(
        schema,
        Arc::new(vec![fragment]),
        DataStorageFormat::new(version),
        [(
            7,
            BasePath::new(7, original.to_str().unwrap().into(), None, true),
        )]
        .into(),
    );
    manifest.next_row_id = 103;
    manifest.enable_features(&[Feature::SpilledRowLineage]);
    apply_feature_flags(&mut manifest, false, false)?;
    let path = ManifestNamingScheme::V2.manifest_path(&root, 1);
    write_manifest_file_to_path(&store, &mut manifest, None, &path, None).await?;
    TableBuilder::from_uri(uri).load().await
}

#[rstest::rstest]
#[case::rebound_base("other", true, 1, 100)]
#[case::flat_base("original", false, 1, 100)]
#[case::different_column("original", true, 0, 10)]
#[tokio::test]
async fn spilled_sequences_follow_the_manifest_view(
    #[case] directory: &str,
    #[case] dataset_root: bool,
    #[case] column: i32,
    #[case] first: u64,
) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let table = table_with_spilled_ids(&tmp).await?;
    let mut view = table.manifest.as_ref().clone();
    let base = view.base_paths.get_mut(&7).unwrap();
    base.path = tmp.path().join(directory).to_str().unwrap().into();
    base.is_dataset_root = dataset_root;
    let carrier = &mut Arc::make_mut(&mut view.fragments)[0].files[0];
    carrier.column_indices = vec![1 - column, column].into();
    let view = table.with_manifest_view(Arc::new(view));

    // Share the metadata cache, but make both index builds read their inputs.
    let uncached = LanceCache::no_cache();
    let cold = get_row_id_index_with_cache(&view, true, &uncached)
        .await?
        .unwrap();
    assert_eq!(cold.get(first)?, Some(RowAddress::new_from_parts(0, 0)));
    let old = load_row_id_sequence(&table, &table.manifest.fragments[0]).await?;
    assert_eq!(old.iter().next(), Some(0));
    let rebuilt = get_row_id_index_with_cache(&view, true, &uncached)
        .await?
        .unwrap();
    assert_eq!(rebuilt.get(first)?, cold.get(first)?);
    assert_eq!(rebuilt.get(0)?, None);
    let current = load_row_id_sequence(&view, &view.manifest.fragments[0]).await?;
    assert_eq!(current.iter().next(), Some(first));
    Ok(())
}

#[rstest::rstest]
#[case::major(u32::MAX, 1)]
#[case::minor(2, u32::MAX)]
#[tokio::test]
async fn a_warm_sequence_still_checks_the_carrier_version(
    #[case] major: u32,
    #[case] minor: u32,
) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let table = table_with_spilled_ids(&tmp).await?;
    let mut view = table.manifest.as_ref().clone();
    let file = &mut Arc::make_mut(&mut view.fragments)[0].files[0];
    file.file_major_version = major;
    file.file_minor_version = minor;
    let view = table.with_manifest_view(Arc::new(view));
    let uncached = LanceCache::no_cache();
    let cold = get_row_id_index_with_cache(&view, true, &uncached)
        .await
        .unwrap_err();
    let original = load_row_id_sequence(&table, &table.manifest.fragments[0]).await?;
    assert_eq!(original.iter().next(), Some(0));

    let expected = format!("Unknown Lance storage version: {major}.{minor}");
    for error in [
        cold,
        get_row_id_index_with_cache(&view, true, &uncached)
            .await
            .unwrap_err(),
        load_row_id_sequence(&view, &view.manifest.fragments[0])
            .await
            .unwrap_err(),
    ] {
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&expected), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn a_warm_sequence_still_checks_the_fragment_length() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let table = table_with_spilled_ids(&tmp).await?;
    let mut shorter = table.manifest.as_ref().clone();
    Arc::make_mut(&mut shorter.fragments)[0].physical_rows = Some(2);
    let shorter = table.with_manifest_view(Arc::new(shorter));
    let uncached = LanceCache::no_cache();
    assert!(
        get_row_id_index_with_cache(&shorter, true, &uncached)
            .await
            .is_err()
    );
    load_row_id_sequence(&table, &table.manifest.fragments[0]).await?;
    assert!(
        get_row_id_index_with_cache(&shorter, true, &uncached)
            .await
            .is_err()
    );
    assert!(
        load_row_id_sequence(&shorter, &shorter.manifest.fragments[0])
            .await
            .is_err()
    );
    Ok(())
}

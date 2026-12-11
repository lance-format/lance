// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[derive(Debug)]
struct RootedLocalProvider {
    roots: HashMap<String, PathBuf>,
}

#[lance_derive::async_trait]
impl lance_io::object_store::ObjectStoreProvider for RootedLocalProvider {
    async fn new_store(&self, uri: url::Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let root = self
            .roots
            .get(uri.authority())
            .ok_or_else(|| Error::invalid_input(format!("Unknown test store {uri}")))?;
        lance_io::object_store::providers::local::rooted_local_store_for_test(
            root,
            self.calculate_object_store_prefix(&uri, params.storage_options())?,
        )
    }
}

enum RootedOutput {
    DirectoryAlias,
    BranchDirectoryAlias,
    FileAlias,
    BranchExternalDirectory,
}

#[rstest]
#[case::local_directory_alias(RootedOutput::DirectoryAlias)]
#[case::branch_directory_alias(RootedOutput::BranchDirectoryAlias)]
#[case::external_file_alias(RootedOutput::FileAlias)]
#[case::branch_external_directory(RootedOutput::BranchExternalDirectory)]
#[tokio::test]
async fn cleanup_keeps_compacted_output_mapped_through_rooted_stores(#[case] output: RootedOutput) {
    let temp = TempStrDir::default();
    let primary = PathBuf::from(temp.as_str()).join("primary");
    let secondary = PathBuf::from(temp.as_str()).join("secondary");
    let archive = primary.join("events.lance/data/archive");
    let alternate = secondary.join("rewrite");
    std::fs::create_dir_all(&archive).unwrap();
    std::fs::create_dir_all(&secondary).unwrap();
    std::fs::create_dir(&alternate).unwrap();

    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert(
        "file",
        Arc::new(RootedLocalProvider {
            roots: HashMap::from([
                ("primary".to_string(), primary),
                ("secondary".to_string(), secondary),
            ]),
        }),
    );
    let session = Arc::new(Session::new(0, 0, registry));
    let uri = "file://primary/events.lance";
    let base_id = 7;
    let rows = arrow_array::record_batch!(("id", Int32, [10, 20, 30, 40])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        uri,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(
                base_id,
                "file://secondary/rewrite".into(),
                None,
                false,
            )]),
            max_rows_per_file: 2,
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let source_version = dataset.version_id();
    assert_eq!(dataset.table_state.base, Path::from("events.lance"));
    assert!(!dataset.table_state.object_store.has_direct_local_paths());
    let compact_branch = matches!(
        output,
        RootedOutput::BranchDirectoryAlias | RootedOutput::BranchExternalDirectory
    );
    let mut writer = if compact_branch {
        dataset
            .create_branch("experiment", source_version, None)
            .await
            .unwrap();
        // Open the branch with the test session's rooted store registry.
        dataset.checkout_branch("experiment").await.unwrap()
    } else {
        dataset.clone()
    };
    let group = CompactionGroup {
        fragments: writer.fragments().to_vec(),
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let plan = DefaultCompactionPlanner::new(CompactionOptions {
        target_rows_per_fragment: 4,
        ..Default::default()
    })
    .unwrap()
    .plan_groups_with_output_bases(&writer, vec![(group, Some(base_id))])
    .await
    .unwrap()
    .plan;
    execute_compaction_plan_with_output_bases(&mut writer, plan, None)
        .await
        .unwrap();
    assert_eq!(writer.fragments().len(), 1);
    let file = &writer.fragments()[0].files[0];
    assert_eq!(file.base_id, Some(base_id));
    let file_name = file.path.clone();
    assert_eq!(writer.scan().try_into_batch().await.unwrap(), rows);
    let external_directory = matches!(output, RootedOutput::BranchExternalDirectory);
    let live_path = if external_directory {
        alternate.join(&file_name)
    } else {
        archive.join(&file_name)
    };
    match output {
        RootedOutput::FileAlias => {
            let from = alternate.join(&file_name);
            std::fs::rename(&from, &live_path).unwrap();
            std::os::unix::fs::symlink(&live_path, &from).unwrap();
        }
        RootedOutput::DirectoryAlias | RootedOutput::BranchDirectoryAlias => {
            std::fs::rename(&alternate, &archive).unwrap();
            std::os::unix::fs::symlink(&archive, &alternate).unwrap();
        }
        RootedOutput::BranchExternalDirectory => {}
    }
    assert!(live_path.is_file());
    if !external_directory {
        assert!(writer.scan().try_into_batch().await.is_err());
    }
    let orphan = archive.join("unused.lance");
    std::fs::write(&orphan, b"unreferenced").unwrap();
    if matches!(output, RootedOutput::BranchExternalDirectory) {
        // With older branch manifests gone, its new output does not own
        // any of the parent's files or pin its source version.
        cleanup_old_versions(&writer, expire_below(writer.version_id(), true))
            .await
            .unwrap();
        dataset.update_config([("after", "branch")]).await.unwrap();
    }
    let cleanup_owner = if compact_branch { &dataset } else { &writer };
    let cutoff = if matches!(output, RootedOutput::BranchExternalDirectory) {
        cleanup_owner.version_id()
    } else {
        source_version
    };
    let stats = cleanup_old_versions(cleanup_owner, expire_below(cutoff, true))
        .await
        .unwrap();
    assert_eq!(stats.data_files_removed, 1);
    if matches!(output, RootedOutput::BranchExternalDirectory) {
        assert_eq!(stats.old_versions, 1);
    }
    assert!(!orphan.exists());
    assert!(live_path.is_file());

    match output {
        RootedOutput::FileAlias => {
            let original = alternate.join(file_name);
            std::fs::remove_file(&original).unwrap();
            std::fs::rename(&live_path, original).unwrap();
        }
        RootedOutput::DirectoryAlias | RootedOutput::BranchDirectoryAlias => {
            std::fs::remove_file(&alternate).unwrap();
            std::fs::rename(&archive, &alternate).unwrap();
        }
        RootedOutput::BranchExternalDirectory => {}
    }
    let reopened = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_base_store_params("file://secondary/rewrite", Default::default())
        .load()
        .await
        .unwrap();
    let reopened = if compact_branch {
        reopened.checkout_branch("experiment").await.unwrap()
    } else {
        reopened
    };
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), rows);
}

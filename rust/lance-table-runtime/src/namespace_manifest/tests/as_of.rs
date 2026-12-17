// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[derive(Debug)]
struct AsOfHistory {
    uri: String,
    branch: Option<String>,
    exact: TableVersion,
    storage: bool,
    options: Option<HashMap<String, String>>,
    pages: std::sync::Mutex<std::collections::VecDeque<ListTableVersionsResponse>>,
}

#[async_trait]
impl LanceNamespace for AsOfHistory {
    fn namespace_id(&self) -> String {
        "as-of".into()
    }

    fn versions_derived_from_storage(&self) -> bool {
        self.storage
    }

    async fn describe_table_version(
        &self,
        request: DescribeTableVersionRequest,
    ) -> Result<DescribeTableVersionResponse> {
        assert_eq!(request.branch, self.branch);
        assert_eq!(request.version, Some(self.exact.version));
        Ok(DescribeTableVersionResponse::new(self.exact.clone()))
    }

    async fn describe_table(
        &self,
        request: DescribeTableRequest,
    ) -> Result<lance_namespace::models::DescribeTableResponse> {
        assert_eq!(request.id.unwrap(), ["t"]);
        Ok(lance_namespace::models::DescribeTableResponse {
            location: Some(self.uri.clone()),
            storage_options: self.options.clone(),
            managed_versioning: Some(true),
            ..Default::default()
        })
    }

    async fn list_table_versions(
        &self,
        request: ListTableVersionsRequest,
    ) -> Result<ListTableVersionsResponse> {
        assert_eq!(request.id.unwrap(), ["t"]);
        assert_eq!(request.branch, self.branch);
        assert_eq!(request.descending, Some(true));
        assert!(matches!(request.limit, Some(1..=16)));
        let mut pages = self.pages.lock().unwrap();
        let second_page = pages.len() == 1 && pages[0].page_token.is_some();
        assert_eq!(
            request.page_token.as_deref(),
            second_page.then_some("older")
        );
        Ok(pages.pop_front().unwrap())
    }
}

#[rstest::rstest]
#[case::managed("managed", false, false)]
#[case::explicit("explicit", true, false)]
#[case::relocated("changed", true, true)]
#[tokio::test]
async fn managed_as_of_keeps_caller_storage_options(
    #[case] authority: &str,
    #[case] explicit: bool,
    #[case] relocated: bool,
) {
    use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
    let uri = format!("shared-memory://asof-{authority}/t.lance");
    let source = crate::test_util::test_commit_table_at_uri(&uri, 2, 2).await;
    let exact = TableVersion::new(1, source.manifest_location().path.to_string());
    let catalog = Arc::new(AsOfHistory {
        uri: uri.clone(),
        branch: None,
        exact: exact.clone(),
        storage: false,
        options: relocated.then(|| HashMap::from([("endpoint".into(), "changed".into())])),
        pages: std::sync::Mutex::new([ListTableVersionsResponse::new(vec![exact])].into()),
    });
    let id = vec!["t".into()];
    let builder = if explicit {
        // Bindings can merge the two sets of options before creating a handler.
        let external =
            LanceNamespaceExternalManifestStore::for_table_uri(catalog, id, &uri).unwrap();
        crate::TableBuilder::from_uri(&uri).with_commit_handler(Arc::new(
            ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(external),
            },
        ))
    } else {
        crate::TableBuilder::from_namespace(catalog, id)
            .await
            .unwrap()
    };
    let table = builder
        .with_storage_option("scheduler_error_mode", "fail_fast")
        .with_version(1)
        .load()
        .await
        .unwrap();
    let actual = table
        .state
        .version_as_of_matching(|_| Ok::<_, ()>(true))
        .await;
    if relocated {
        let error = actual.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("opened location"), "{error}");
    } else {
        assert_eq!(actual.unwrap(), Ok(Some(1)));
    }
}

#[derive(Clone, Copy)]
enum HistoryCase {
    Registered,
    Sibling,
    Migrated,
    Mismatch,
    Predicate,
    Storage,
    Token,
    Pruned,
    Staged,
    Missing,
    WrongBranch,
    WrongVersion,
    Repeated,
    Relocated,
}

use ManifestNamingScheme::{V1, V2};

#[rstest::rstest]
#[case::main(HistoryCase::Registered, None, V1, Ok(2))]
#[case::dev(HistoryCase::Registered, Some("dev"), V2, Ok(2))]
#[case::sibling(HistoryCase::Sibling, Some("dev"), V2, Ok(2))]
#[case::migrated(HistoryCase::Migrated, None, V2, Ok(2))]
#[case::pruned(HistoryCase::Pruned, None, V2, Ok(1))]
#[case::staged(HistoryCase::Staged, None, V2, Err("committed manifest"))]
#[case::missing(HistoryCase::Missing, None, V2, Err("2.manifest"))]
#[case::branch(HistoryCase::WrongBranch, Some("dev"), V2, Err("branch"))]
#[case::version(HistoryCase::WrongVersion, None, V2, Err("version"))]
#[case::repeated(HistoryCase::Repeated, None, V2, Err("descending"))]
#[case::relocated(HistoryCase::Relocated, None, V2, Err("opened location"))]
#[case::token(HistoryCase::Token, None, V2, Err("did not advance"))]
#[case::storage(HistoryCase::Storage, None, V2, Ok(1))]
#[case::predicate(HistoryCase::Predicate, None, V2, Err("predicate"))]
#[case::mismatch(HistoryCase::Mismatch, None, V2, Err("does not match"))]
#[tokio::test]
async fn managed_as_of(
    #[case] case: HistoryCase,
    #[case] branch: Option<&str>,
    #[case] scheme: ManifestNamingScheme,
    #[case] expected: std::result::Result<u64, &str>,
) {
    use lance_table::io::commit::{
        external_manifest::ExternalManifestCommitHandler, write_manifest_file_to_path,
    };

    let uri = "memory:///data/t.lance";
    let table = crate::test_util::test_commit_table_at_uri(uri, 2, 2).await;
    let root = table.branch_location();
    let target = root.find_branch(branch).unwrap();
    let mut state = table.state;
    let store = &state.object_store;
    store
        .inner
        .delete(&state.manifest_location.path)
        .await
        .unwrap();
    state.uri = target.uri;
    state.base = target.path;
    let mut records = Vec::new();
    for version in (1..=3).rev() {
        let mut manifest = table.manifest.as_ref().clone();
        manifest.branch = target.branch.clone();
        manifest.version = version;
        manifest.set_timestamp(version as u128);
        let mut path = scheme.manifest_path(&state.base, version);
        if version == 2 {
            path = root.path.clone().join("registered").join("2.manifest");
            match case {
                HistoryCase::Pruned => continue,
                HistoryCase::Sibling | HistoryCase::Mismatch => {
                    path = Path::from("sibling/2.manifest")
                }
                HistoryCase::Migrated => path = scheme.manifest_path(&state.base, version),
                HistoryCase::Staged => path = Path::from(format!("{path}-stage")),
                HistoryCase::WrongBranch => manifest.branch = None,
                HistoryCase::WrongVersion => manifest.version = 1,
                _ => (),
            }
        }
        if version != 2 || !matches!(case, HistoryCase::Missing) {
            write_manifest_file_to_path(store, &mut manifest, None, &path, None)
                .await
                .unwrap();
        }
        if version == 2 && matches!(case, HistoryCase::Migrated) {
            path = V1.manifest_path(&state.base, version);
        }
        records.push(TableVersion::new(version as i64, path.to_string()));
    }
    let mut first = ListTableVersionsResponse::new(vec![records.remove(0)]);
    first
        .versions
        .insert(0, TableVersion::new(-2, "detached.manifest".into()));
    first.page_token = Some("older".into());
    let mut second = ListTableVersionsResponse::new(vec![records.remove(0)]);
    if matches!(case, HistoryCase::Repeated) {
        second.versions[0].version = 3;
    }
    // A hit on this page must not fetch the remaining history.
    second.page_token = Some(
        if matches!(case, HistoryCase::Token) {
            "older"
        } else {
            "unused"
        }
        .into(),
    );
    let mut exact = second.versions[0].clone();
    if matches!(case, HistoryCase::Mismatch) {
        exact.manifest_path = "different/2.manifest".into();
    }
    let preserved = if matches!(case, HistoryCase::Staged) {
        let canonical = scheme.manifest_path(&state.base, 2);
        store.put(&canonical, b"already published").await.unwrap();
        canonical
    } else {
        scheme.manifest_path(&state.base, 3)
    };
    let before = store.read_one_all(&preserved).await.unwrap();
    let catalog = Arc::new(AsOfHistory {
        uri: if matches!(case, HistoryCase::Relocated) {
            format!("{uri}-other")
        } else {
            uri.into()
        },
        branch: target.branch,
        exact,
        options: None,
        storage: matches!(case, HistoryCase::Storage),
        pages: std::sync::Mutex::new([first, second].into()),
    });
    state.commit_handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
            catalog,
            vec!["t".into()],
            root.path,
        )),
    });
    let physical = if matches!(case, HistoryCase::Migrated | HistoryCase::Staged) {
        3
    } else {
        2
    };
    assert_eq!(state.count_versions().await.unwrap(), physical);
    if matches!(case, HistoryCase::Predicate) {
        let actual = state
            .version_as_of_matching(|_| Err("predicate"))
            .await
            .unwrap();
        assert_eq!(actual, Err(expected.unwrap_err()));
        return;
    }
    let actual = state
        .version_as_of_matching(|time| Ok::<_, ()>(time.timestamp_subsec_nanos() < 3))
        .await;
    assert_eq!(store.read_one_all(&preserved).await.unwrap(), before);
    match expected {
        Ok(version) => assert_eq!(actual.unwrap(), Ok(Some(version))),
        Err(message) => {
            let error = actual.unwrap_err();
            assert!(
                matches!(error, Error::InvalidInput { .. }) || error.is_not_found(),
                "{error}"
            );
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}

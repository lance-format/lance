// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_table::format::pb;

type ExpectedPage = (Option<&'static str>, Result<ListTableVersionsResponse>);

#[derive(Debug)]
struct AsOfHistory {
    uri: String,
    branch: Option<String>,
    exact: TableVersion,
    storage: bool,
    options: Option<HashMap<String, String>>,
    pages: std::sync::Mutex<std::collections::VecDeque<ExpectedPage>>,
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
        let (token, page) = self
            .pages
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected page request");
        assert_eq!(request.page_token.as_deref(), token);
        page
    }
}

#[rstest::rstest]
#[case::staged_sentinel(vec![(vec![-1], None)], Err("version -1"))]
#[case::zero_version(vec![(vec![0], None)], Err("version 0"))]
#[case::leading_empty(
    vec![(vec![], Some("p2")), (vec![3], None)],
    Ok(vec![3]),
)]
#[case::filtered_page(
    vec![(vec![3], Some("p2")), (vec![], Some("p3")), (vec![2], None)],
    Ok(vec![3, 2]),
)]
#[case::trailing_empty(
    vec![(vec![3], Some("p2")), (vec![], Some(""))],
    Ok(vec![3]),
)]
#[case::detached_pages(
    vec![(vec![-2], Some("p2")), (vec![3, -5, 2], None)],
    Ok(vec![3, 2]),
)]
#[case::empty_cycle(
    vec![(vec![], Some("p2")), (vec![], Some("p3")), (vec![], Some("p2"))],
    Err("did not advance"),
)]
#[case::detached_cycle(
    vec![(vec![-2], Some("p2")), (vec![-3], Some("p2"))],
    Err("did not advance"),
)]
#[case::cycle_across_nonempty_pages(
    vec![(vec![3], Some("p2")), (vec![2], Some("p3")), (vec![1], Some("p2"))],
    Err("did not advance"),
)]
#[tokio::test]
async fn registered_pages_validate_versions_and_tokens(
    #[case] raw_pages: Vec<(Vec<i64>, Option<&'static str>)>,
    #[case] expected: std::result::Result<Vec<u64>, &str>,
) {
    let uri = "memory:///data/t.lance";
    let (storage, base) = Storage::from_uri(uri).await.unwrap();
    let pages = raw_pages
        .into_iter()
        .scan(None, |token, (versions, next)| {
            let records = versions
                .into_iter()
                .map(|version| {
                    TableVersion::new(version, format!("data/t.lance/{version}.manifest"))
                })
                .collect();
            let mut page = ListTableVersionsResponse::new(records);
            page.page_token = next.map(str::to_string);
            let request_token = *token;
            *token = next;
            Some((request_token, Ok(page)))
        })
        .collect();
    let catalog = Arc::new(AsOfHistory {
        uri: uri.into(),
        branch: None,
        exact: TableVersion::new(1, "unused.manifest".into()),
        storage: false,
        options: None,
        pages: std::sync::Mutex::new(pages),
    });
    let store =
        LanceNamespaceExternalManifestStore::new(catalog.clone(), vec!["t".into()], base.clone());
    let actual = store
        .registered_pages(
            &base,
            uri,
            &storage,
            Arc::new(StorageRegistry::default()),
            None,
        )
        .unwrap()
        .try_flatten()
        // Manifest reads stay lazy: these checks only need catalog records.
        .map_ok(|(version, _)| version)
        .try_collect::<Vec<_>>()
        .await;
    match expected {
        Ok(versions) => assert_eq!(actual.unwrap(), versions),
        Err(message) => {
            let error = actual.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }
    assert!(catalog.pages.lock().unwrap().is_empty());
}

#[rstest::rstest]
#[case::managed(false, ("user_agent", "asof-review"), None, false)]
#[case::explicit(true, ("user_agent", "asof-review"), None, false)]
#[case::scheduler(true, ("scheduler_error_mode", "fail_fast"), None, false)]
#[case::timeout(true, ("connect_timeout", "5s"), None, false)]
#[case::content_type(true, ("default_content_type", "application/octet-stream"), None, false)]
#[case::pool(true, ("pool_idle_timeout", "30s"), None, false)]
#[case::block_size(true, ("block_size", "2048"), None, false)]
#[case::refresh(true, ("refresh_offset_millis", "60000"), None, false)]
#[case::http2(true, ("http2_only", "true"), None, false)]
#[case::fsync(true, ("local_fsync", "true"), None, false)]
#[case::coordination(true, ("local_tag_external_coordination", "true"), None, false)]
#[case::relocated(true, ("user_agent", "asof-review"), Some("changed"), true)]
#[case::withdrawn(true, ("endpoint", "original"), None, true)]
#[case::caller_endpoint(false, ("endpoint", "original"), None, false)]
#[case::proxy(true, ("proxy_url", "original"), None, true)]
#[tokio::test]
async fn managed_as_of_keeps_caller_storage_options(
    #[case] explicit: bool,
    #[case] option: (&str, &str),
    #[case] catalog_endpoint: Option<&str>,
    #[case] relocated: bool,
) {
    use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
    let local = option
        .0
        .starts_with("local_")
        .then(|| tempfile::tempdir().unwrap());
    let uri = match &local {
        Some(dir) => dir.path().join("t.lance").to_str().unwrap().to_owned(),
        None => format!("shared-memory://asof-{}/t.lance", uuid::Uuid::new_v4()),
    };
    let source = crate::test_util::test_commit_table_at_uri(&uri, 2, 2).await;
    let exact = TableVersion::new(1, source.manifest_location().path.to_string());
    let catalog = Arc::new(AsOfHistory {
        uri: uri.clone(),
        branch: None,
        exact: exact.clone(),
        storage: false,
        options: catalog_endpoint.map(|value| HashMap::from([("endpoint".into(), value.into())])),
        pages: std::sync::Mutex::new(
            [(None, Ok(ListTableVersionsResponse::new(vec![exact])))].into(),
        ),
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
        .with_storage_option(option.0, option.1)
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
    FilteredPages,
    DetachedPages,
    DetachedCycle,
    Pruned,
    Unboarded,
    UnregisteredBranch,
    LostBranch,
    Sparse,
    Empty,
    Shadowed,
    Archive,
    StaleArchive,
    Duplicate,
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
#[case::unboarded(HistoryCase::Unboarded, None, V1, Ok(2))]
#[case::unregistered_branch(HistoryCase::UnregisteredBranch, Some("dev"), V2, Ok(2))]
#[case::lost_branch(HistoryCase::LostBranch, Some("dev"), V2, Err("missing chain"))]
#[case::sparse(HistoryCase::Sparse, Some("dev"), V2, Ok(2))]
#[case::sparse_main(HistoryCase::Sparse, None, V2, Ok(2))]
#[case::empty(HistoryCase::Empty, None, V2, Ok(2))]
#[case::shadowed(HistoryCase::Shadowed, None, V2, Ok(1))]
#[case::archive(HistoryCase::Archive, None, V1, Ok(1))]
#[case::stale_archive(HistoryCase::StaleArchive, None, V2, Ok(1))]
#[case::duplicate(HistoryCase::Duplicate, None, V2, Ok(1))]
#[case::staged(HistoryCase::Staged, None, V2, Err("committed manifest"))]
#[case::missing(HistoryCase::Missing, None, V2, Err("2.manifest"))]
#[case::branch(HistoryCase::WrongBranch, Some("dev"), V2, Err("branch"))]
#[case::version(HistoryCase::WrongVersion, None, V2, Err("version"))]
#[case::repeated(HistoryCase::Repeated, None, V2, Err("descending"))]
#[case::relocated(HistoryCase::Relocated, None, V2, Err("opened location"))]
#[case::token(HistoryCase::Token, None, V2, Err("did not advance"))]
#[case::filtered_pages(HistoryCase::FilteredPages, None, V2, Ok(2))]
#[case::detached_pages(HistoryCase::DetachedPages, None, V2, Ok(2))]
#[case::detached_cycle(HistoryCase::DetachedCycle, None, V2, Err("did not advance"))]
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
    let store = &state.storage;
    store.delete(&state.manifest_location.path).await.unwrap();
    state.uri = target.uri;
    state.base = target.path;
    let mut records = Vec::new();
    for version in (1..=3).rev() {
        let mut manifest = table.manifest.as_ref().clone();
        manifest.branch = target.branch.clone();
        manifest.version = version;
        manifest.transaction_section = None;
        manifest.transaction_file = None;
        manifest.set_timestamp(version as u128);
        let mut path = scheme.manifest_path(&state.base, version);
        if version == 3 && matches!(case, HistoryCase::Unboarded) {
            // This V2 registration sorts before the physical V1 history.
            let nested = state.base.clone().join("_versions").join("0");
            path = nested.join(V2.manifest_path(&state.base, version).filename().unwrap());
        }
        if version == 2 {
            path = root.path.clone().join("registered").join("2.manifest");
            match case {
                HistoryCase::Pruned => continue,
                HistoryCase::Archive | HistoryCase::StaleArchive | HistoryCase::Duplicate => {
                    // Numbered lookup ignores recursive listings and prefers V2 to V1.
                    let extra = if matches!(case, HistoryCase::Duplicate) {
                        V1.manifest_path(&state.base, version)
                    } else {
                        state
                            .base
                            .clone()
                            .join("_versions")
                            .join("archive")
                            .join("2.manifest")
                    };
                    write_manifest_file_to_path(store, &mut manifest, None, &extra, None)
                        .await
                        .unwrap();
                    if !matches!(case, HistoryCase::Archive) {
                        let canonical = V2.manifest_path(&state.base, version);
                        manifest.set_timestamp(4);
                        write_manifest_file_to_path(store, &mut manifest, None, &canonical, None)
                            .await
                            .unwrap();
                    }
                    continue;
                }
                HistoryCase::Sibling | HistoryCase::Mismatch => {
                    path = Path::from("sibling/2.manifest")
                }
                HistoryCase::Migrated
                | HistoryCase::Unboarded
                | HistoryCase::UnregisteredBranch
                | HistoryCase::LostBranch
                | HistoryCase::Sparse
                | HistoryCase::Empty => path = scheme.manifest_path(&state.base, version),
                HistoryCase::Shadowed => {
                    let canonical = scheme.manifest_path(&state.base, version);
                    write_manifest_file_to_path(store, &mut manifest, None, &canonical, None)
                        .await
                        .unwrap();
                    manifest.set_timestamp(4);
                }
                HistoryCase::Staged => path = Path::from(format!("{path}-stage")),
                HistoryCase::WrongBranch => manifest.branch = None,
                HistoryCase::WrongVersion => manifest.version = 1,
                _ => (),
            }
        }
        if version != 2 || !matches!(case, HistoryCase::Missing) {
            let inline = (version == 2 && matches!(case, HistoryCase::Shadowed)).then(|| {
                pb::Transaction {
                    read_version: 1,
                    operation: Some(pb::transaction::Operation::Append(Default::default())),
                    ..Default::default()
                }
                .into()
            });
            write_manifest_file_to_path(store, &mut manifest, None, &path, inline)
                .await
                .unwrap();
        }
        if version == 2 && matches!(case, HistoryCase::Sparse) {
            continue;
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
    if matches!(case, HistoryCase::Sparse) {
        // An unreadable older registration must not hide v2 in the gap.
        second.versions[0].manifest_path = root.path.clone().join("missing/1.manifest").to_string();
    }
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
        Path::from(first.versions[1].manifest_path.as_str())
    };
    let mut pages = std::collections::VecDeque::new();
    let absent = || {
        Err(NamespaceError::TableBranchNotFound {
            message: "missing chain".into(),
        }
        .into())
    };
    if matches!(case, HistoryCase::Unboarded | HistoryCase::Empty) {
        first.page_token = None;
        if matches!(case, HistoryCase::Empty) {
            first.versions.clear();
        }
        pages.push_back((None, Ok(first)));
    } else if matches!(case, HistoryCase::UnregisteredBranch) {
        pages.push_back((None, absent()));
    } else if matches!(case, HistoryCase::LostBranch) {
        pages.push_back((None, Ok(first)));
        pages.push_back((Some("older"), absent()));
    } else if matches!(case, HistoryCase::Shadowed) {
        pages.push_back((None, Ok(first)));
        second.versions.extend(records);
        second.page_token = None;
        pages.push_back((Some("older"), Ok(second)));
    } else if matches!(
        case,
        HistoryCase::FilteredPages | HistoryCase::DetachedPages | HistoryCase::DetachedCycle
    ) {
        pages.push_back((None, Ok(first)));
        let filtered_page = |next: &str| {
            let versions = if matches!(case, HistoryCase::FilteredPages) {
                vec![]
            } else {
                vec![TableVersion::new(-2, "detached.manifest".into())]
            };
            let mut page = ListTableVersionsResponse::new(versions);
            page.page_token = Some(next.into());
            page
        };
        pages.push_back((Some("older"), Ok(filtered_page("middle"))));
        if matches!(case, HistoryCase::DetachedCycle) {
            // A fourth request would revisit the first detached page.
            pages.push_back((Some("middle"), Ok(filtered_page("older"))));
        } else {
            pages.push_back((Some("middle"), Ok(filtered_page("attached"))));
            pages.push_back((Some("attached"), Ok(second)));
        }
    } else {
        pages.push_back((None, Ok(first)));
        pages.push_back((Some("older"), Ok(second)));
    }
    if matches!(case, HistoryCase::Unboarded) {
        // An unpublished physical version above the catalog head is ineligible.
        let mut future = table.manifest.as_ref().clone();
        future.version = 4;
        future.set_timestamp(1);
        let path = scheme.manifest_path(&state.base, 4);
        write_manifest_file_to_path(store, &mut future, None, &path, None)
            .await
            .unwrap();
    }
    // Reuse the catalog fixture for a bounded read before the timestamp lookup.
    let page_expected = match case {
        HistoryCase::Unboarded => Some((5, 3, 3)),
        HistoryCase::Migrated | HistoryCase::Sparse if branch.is_none() => Some((3, 2, 2)),
        HistoryCase::FilteredPages => Some((3, 2, 2)),
        HistoryCase::Archive => Some((3, 1, 1)),
        HistoryCase::Shadowed | HistoryCase::Duplicate => Some((3, 2, 4)),
        _ => None,
    };
    if page_expected.is_some() {
        let replay: Vec<_> = pages
            .iter()
            .map(|(token, page)| (*token, page.as_ref().unwrap().clone()))
            .collect();
        for _ in 0..2 {
            pages.extend(
                replay
                    .iter()
                    .map(|(token, page)| (*token, Ok(page.clone()))),
            );
        }
    }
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
        pages: std::sync::Mutex::new(pages),
    });
    state.commit_handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
            catalog,
            vec!["t".into()],
            root.path,
        )),
    });
    let physical = if matches!(
        case,
        HistoryCase::Unboarded | HistoryCase::StaleArchive | HistoryCase::Duplicate
    ) {
        4
    } else if matches!(
        case,
        HistoryCase::Migrated
            | HistoryCase::Staged
            | HistoryCase::Sparse
            | HistoryCase::Empty
            | HistoryCase::UnregisteredBranch
            | HistoryCase::LostBranch
            | HistoryCase::Shadowed
            | HistoryCase::Archive
    ) {
        3
    } else {
        2
    };
    assert_eq!(state.count_versions().await.unwrap(), physical);
    if let Some((upper, version, nanos)) = page_expected {
        let view = crate::TableView::new(&state, &table.manifest, &table.refs);
        let page = futures::FutureExt::boxed(view.versions_before(upper, Some(1)))
            .await
            .unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].version, version);
        assert_eq!(page[0].timestamp.timestamp_subsec_nanos(), nanos);

        let mut head = table.manifest.as_ref().clone();
        head.version = 3;
        let head = Arc::new(head);
        let view = crate::TableView::new(&state, &head, &table.refs);
        let audit = view
            .transaction_history(1, Some(upper.min(4)), &[])
            .await
            .unwrap();
        assert_eq!(audit.entries.len(), 1);
        let entry = &audit.entries[0];
        assert_eq!(entry.version, version);
        assert_eq!(entry.timestamp, page[0].timestamp);
        if matches!(case, HistoryCase::Shadowed) {
            assert_eq!(entry.operation.as_deref(), Some("Append"));
        } else {
            assert!(entry.operation.is_none());
        }
        if version == 1 {
            assert_eq!(audit.gaps, [2..=2]);
        } else {
            assert!(audit.gaps.is_empty());
        }
    }
    if matches!(case, HistoryCase::Predicate) {
        let actual = state
            .version_as_of_matching(|_| Err("predicate"))
            .await
            .unwrap();
        assert_eq!(actual, Err(expected.unwrap_err()));
        return;
    }
    // The Python executor requires a Send future for the embedded predicate.
    let lookup =
        state.version_as_of_matching(|time| Ok::<_, ()>(time.timestamp_subsec_nanos() < 3));
    let actual = futures::FutureExt::boxed(lookup).await;
    assert_eq!(store.read_one_all(&preserved).await.unwrap(), before);
    match expected {
        Ok(version) => assert_eq!(actual.unwrap(), Ok(Some(version))),
        Err(message) => {
            let error = actual.unwrap_err();
            assert!(
                matches!(error, Error::InvalidInput { .. })
                    || error.is_not_found()
                    || is_chain_not_found(&error),
                "{error}"
            );
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}

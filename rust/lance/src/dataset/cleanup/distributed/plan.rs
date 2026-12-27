// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Freeze global retention decisions before handing out independent scans.
use super::super::expiry::{ThinningSurvivors, Verdict};
use super::super::inspection::read_listed_manifest;
use super::super::locations::remove_prefix;
use super::*;
use crate::dataset::refs::{BranchContents, MAIN_BRANCH};
use crate::dataset::version_retention::cleanup_generation;

fn owner_id(dataset: &Dataset) -> Result<Uuid> {
    let state = &dataset.table_state;
    let digest = Sha256::digest(serde_json::to_vec(&(
        &state.uri,
        state.storage.scheme(),
        &state.storage.store_prefix,
        state.base.as_ref(),
        &dataset.manifest.branch,
        state.branch_identifier.as_ref(),
        dataset.version_id(),
        dataset.manifest.timestamp(),
        dataset.manifest.table_uuid,
        &dataset.manifest.transaction_file,
        &dataset.manifest_location().identity,
        cleanup_generation(dataset).map(|loc| {
            (
                loc.path.as_ref(),
                dataset.table_view().manifest_generation(loc),
            )
        }),
    ))?);
    Uuid::from_slice(&digest[..16]).map_err(|e| Error::internal(e.to_string()))
}

impl Owner {
    pub(super) fn validate(&self, dataset: &Dataset) -> Result<()> {
        if owner_id(dataset)? != self.id
            || self.read_version != dataset.version_id()
            || self.base != dataset.table_state.base.as_ref()
            || self.branch != dataset.manifest.branch
        {
            return Err(Error::invalid_input(
                "Cleanup owner or read version changed",
            ));
        }
        Ok(())
    }
    pub(super) async fn open(&self, root: &Dataset) -> Result<Dataset> {
        let dataset = if root.manifest.branch == self.branch {
            root.clone()
        } else {
            branches::checkout(root, self.branch.as_deref().unwrap_or(MAIN_BRANCH)).await?
        };
        self.validate(&dataset)?;
        Ok(dataset)
    }
}

// Manifest locations identify immutable objects. Include storage generations and
// staging objects separately: a commit handler need not list every physical root.
pub(super) async fn protection(
    dataset: &Dataset,
    tags: Arc<RetentionTags>,
    branches: &HashMap<String, BranchContents>,
    capture: impl Fn(&Path, u64) -> bool,
) -> Result<([u8; 32], HashMap<Path, Vec<ManifestLocation>>)> {
    let mut inventory = HashMap::new();
    let mut task = CleanupTask::new(
        &dataset.cleanup(Default::default()),
        CleanupAction::CascadePreflight,
    )?;
    task.tags = tags;
    let mut digests = Vec::new();
    for (branch, versions) in task.tags.versions() {
        for (version, names) in versions {
            for name in names {
                digests.push(Sha256::digest(serde_json::to_vec(&(
                    "tag", branch, version, name,
                ))?));
            }
        }
    }
    let mut roots = vec![(
        dataset.manifest.branch.clone(),
        dataset.table_state.base.clone(),
    )];
    for (name, branch) in branches {
        digests.push(Sha256::digest(serde_json::to_vec(&(
            "branch",
            &name,
            &branch.identifier,
            &branch.parent_branch,
            branch.parent_version,
            branch.create_at,
        ))?));
        if dataset.manifest.branch.as_ref() != Some(name) {
            roots.push((
                Some(name.clone()),
                dataset.branch_location().find_branch(Some(name))?.path,
            ));
        }
    }
    for (name, base) in roots {
        let mut captured = Vec::new();
        let mut listed_staging = HashSet::new();
        let mut locations = task.manifest_locations(&base, name.as_deref());
        while let Some(loc) = locations.try_next().await? {
            digests.push(Sha256::digest(serde_json::to_vec(&(
                "manifest",
                &name,
                loc.version,
                loc.path.as_ref(),
                loc.size,
                &loc.identity,
                &loc.e_tag,
                loc.last_modified,
            ))?));
            if loc.path.extension() != Some("manifest") {
                listed_staging.insert(loc.path.clone());
            }
            if capture(&base, loc.version) {
                captured.push(loc);
            }
        }
        drop(locations);
        let mut physical = dataset
            .table_state
            .storage
            .list(Some(&base.clone().join("_versions")));
        while let Some(result) = physical.next().await {
            let meta = result?;
            // External handlers without bulk enumeration list only canonical
            // attached names. Bind staging authority to the snapshot too.
            if let Some(version) = staging_manifest_version(&remove_prefix(&meta.location, &base))
                && !is_detached_version(version)
                && !listed_staging.contains(&meta.location)
            {
                let state = &dataset.table_state;
                if state
                    .commit_handler
                    .is_manifest_path_authoritative(
                        &base,
                        version,
                        &meta.location,
                        state.storage.as_ref(),
                    )
                    .await?
                {
                    let mut loc =
                        ManifestLocation::from_external_path(version, meta.location.as_ref())?;
                    loc.size = Some(meta.size);
                    loc.last_modified = Some(meta.last_modified);
                    loc.e_tag = meta.e_tag.clone();
                    loc.identity = state
                        .commit_handler
                        .resolve_identity(&base, &state.storage, version)
                        .await?
                        .map(|id| id.identity);
                    digests.push(Sha256::digest(serde_json::to_vec(&(
                        "attached staging",
                        &name,
                        version,
                        loc.path.as_ref(),
                        &loc.identity,
                    ))?));
                    if capture(&base, loc.version) {
                        captured.push(loc);
                    }
                }
            }
            digests.push(Sha256::digest(serde_json::to_vec(&(
                "physical",
                meta.location.as_ref(),
                meta.size,
                meta.last_modified,
                meta.e_tag,
                meta.version,
            ))?));
        }
        inventory.insert(base, captured);
    }
    digests.sort_unstable();
    let mut hash = Sha256::new();
    for digest in digests {
        hash.update(digest);
    }
    Ok((hash.finalize().into(), inventory))
}

impl CleanupOperation<'_> {
    /// Freeze retention, discovery time, owner stores and manifest work. Use
    /// [`InventoryLayout`] here instead of attaching a single-node inventory.
    /// No scan or merge step deletes objects.
    pub async fn plan_distributed(
        &self,
        partitions: NonZeroU32,
        inventory: Option<InventoryLayout>,
    ) -> Result<DistributedCleanupPlan> {
        wire::validate_layout(partitions, inventory)?;
        // Base-scoped column-group and index references are not part of the
        // scan/reduce protocol. Refuse grouped or data-only-base tables before
        // any work is planned so the finalizer can never sweep them blindly.
        ensure_distributed_cleanup_supported(self.dataset)?;
        if self.inventory.is_some() {
            return Err(Error::invalid_input(
                "Use InventoryLayout and supply inventory shards to scan_partition",
            ));
        }
        #[cfg(feature = "metrics")]
        telemetry::describe_metrics();
        let _phase = telemetry::PhaseTimer::start("discovery");
        let mut root = CleanupTask::new(self, CleanupAction::DistributedScan)?;
        root.fast_path &= inventory.is_none();
        root.tags = Arc::new(RetentionTags::resolve(self.dataset).await?);
        let concurrency = self
            .delete_concurrency
            .unwrap_or_else(|| self.dataset.table_state.storage.io_parallelism());
        validate_delete_concurrency(concurrency)?;
        // Inspect MemWAL before capturing the manifest snapshot so any
        // subsequent compaction is reflected in `manifests` or rejected by the
        // finalizer's protection check.
        let root_mem_wal = mem_wal::MemWalBlobsGuard::inspect(
            self.dataset,
            root.discovery_start,
            root.unverified_min_age,
        )
        .await;
        // Build all work from the exact enumeration covered by the digest.
        let branches = self.dataset.branches().list().await?;
        let (protection, manifests) =
            protection(self.dataset, root.tags.clone(), &branches, |_, _| true).await?;
        let mut plan = DistributedCleanupPlan {
            header: CleanupPlanHeader {
                id: Uuid::new_v4(),
                owners: Vec::new(),
                options: PlanOptions {
                    work_count: 0,
                    partitions,
                    protection,
                    discovery_start: root.discovery_start,
                    age: self.unverified_min_age,
                    merge: self.payload_merge,
                    concurrency,
                    rate: self.delete_rate_limit.or(self.policy.delete_rate_limit),
                    payload_limit: self.max_isolated_payload_delete_failures,
                },
            },
            tags: root.tags.clone(),
            work: Vec::new(),
            error_if_tagged: self.policy.error_if_tagged_old_versions,
        };
        let snapshot = |base: &Path| -> Result<_> {
            Ok(DiscoverySnapshot {
                branches: &branches,
                locations: manifests.get(base).ok_or_else(|| {
                    Error::invalid_input(format!("Missing cleanup branch: {base}"))
                })?,
            })
        };
        let discovery = root
            .discover_at(
                root.discovery_start,
                Some(snapshot(&self.dataset.table_state.base)?),
            )
            .await?;
        if self.policy.clean_referenced_branches {
            for (name, version) in &discovery.referenced_branches {
                if !discovery.expiring_sources.contains(version) {
                    continue;
                }
                let dataset = branches::checkout(self.dataset, name).await?;
                ensure_distributed_cleanup_supported(&dataset)?;
                let child_snapshot = snapshot(&dataset.table_state.base)?;
                let Some(op) = policy::build_cleanup_operation_at(
                    &dataset,
                    &dataset.manifest,
                    true,
                    root.discovery_start,
                    Some(child_snapshot.locations),
                )
                .await?
                else {
                    continue;
                };
                let mut child = cascade_branch_task(
                    op,
                    root.action,
                    root.ignored_manifests.clone(),
                    None,
                    None,
                    Some(root.manifest_budget.clone()),
                )?;
                child.tags = root.tags.clone();
                child.fast_path = root.fast_path && !child.policy.delete_unverified;
                child.discovery_start = root.discovery_start;
                child.unverified_min_age = root.unverified_min_age;
                child.payload_merge = root.payload_merge;
                let child_discovery = child
                    .discover_at(root.discovery_start, Some(child_snapshot))
                    .await?;
                let expired = plan
                    .add_owner(&child, child_discovery, &manifests, inventory, None)
                    .await?;
                root.ignored_manifests.append(&expired);
            }
        }
        plan.add_owner(&root, discovery, &manifests, inventory, Some(root_mem_wal))
            .await?;
        // The root is planned last so it can exclude expiring child manifests.
        // Its broadcast binding is always the first owner.
        plan.header.owners.rotate_right(1);
        plan.header.options.work_count = plan.work.len();
        plan.header.validate()?;
        Ok(plan)
    }
}

impl DistributedCleanupPlan {
    async fn add_owner(
        &mut self,
        task: &CleanupTask<'_>,
        discovery: Discovery,
        manifests: &HashMap<Path, Vec<ManifestLocation>>,
        inventory: Option<InventoryLayout>,
        mem_wal_guard: Option<mem_wal::MemWalBlobsGuard>,
    ) -> Result<HashSet<Path>> {
        let Discovery {
            expiry,
            verification_threshold: threshold,
            referenced_branches: branches,
            expiring_sources: sources,
        } = discovery;
        let locations = |root: &Path| {
            manifests.get(root).ok_or_else(|| {
                Error::invalid_input(format!("Cleanup branch changed during planning: {root}"))
            })
        };
        let dataset = task.dataset;
        ensure_distributed_cleanup_supported(dataset)?;
        crate::dataset::version_retention::verify_cleanup_snapshot(
            dataset,
            locations(&dataset.table_state.base)?,
        )
        .await?;
        let id = owner_id(dataset)?;
        let mode = match inventory {
            Some(layout) => Mode::Inventory(layout),
            None if task.fast_path => Mode::FastPath,
            None => Mode::Listing,
        };
        let guard = match mem_wal_guard {
            Some(guard) => guard,
            None => {
                mem_wal::MemWalBlobsGuard::inspect(
                    dataset,
                    task.discovery_start,
                    task.unverified_min_age,
                )
                .await
            }
        };
        self.header.owners.push(Owner {
            id,
            branch: dataset.manifest.branch.clone(),
            base: dataset.table_state.base.to_string(),
            read_version: task.read_version,
            mode,
            delete_unverified: task.policy.delete_unverified,
            verification_threshold: threshold,
            mem_wal_dir_id: guard.dir_id,
            mem_wal_blobs_watermark: guard.watermark,
            mem_wal_skip_blobs_orphan_gc: guard.skip_orphan_gc,
        });
        let branch = dataset.manifest.branch.as_deref();
        let lineage = CleanupInspection::default();
        lineage.payloads.lock().await.config = task.payload_merge;
        let lineage = std::sync::Mutex::new(lineage);
        let branch_io = dataset.table_state.storage.io_parallelism().max(1);
        let is_branch_referenced = |version: u64| -> Result<bool> {
            Ok(lineage
                .lock()
                .map_err(|e| Error::internal(e.to_string()))?
                .branch_referenced_versions
                .contains(&version))
        };
        for (name, version) in branches {
            let root = dataset.branch_location().find_branch(Some(&name))?.path;
            let mut to_inspect: Vec<ManifestLocation> = Vec::new();
            for location in locations(&root)? {
                if task.ignored_manifests.contains(&location.path) {
                    continue;
                }
                let inspect = sources.contains(&version)
                    || task.tags.is_tagged(Some(&name), location.version);
                if inspect {
                    to_inspect.push(location.clone());
                }
                self.work.push((
                    id,
                    Scan::Lineage {
                        root: root.clone(),
                        location: location.clone(),
                        version,
                        inspect,
                    },
                ));
            }
            // Resolve only the dependencies needed to classify the source.
            // Each lineage worker contributes the actual file references.
            // Check the first manifest before fanning out: newly forked
            // branches usually still reference the parent version there.
            if let Some((first, rest)) = to_inspect.split_first() {
                let mut branch_referenced = is_branch_referenced(version)?;
                if !branch_referenced {
                    branch_referenced = task
                        .process_branch_referenced_manifests(
                            &root,
                            first.clone(),
                            version,
                            true,
                            &lineage,
                        )
                        .await?;
                }
                for wave in rest.chunks(branch_io) {
                    if branch_referenced {
                        break;
                    }
                    // Own each location: rustc cannot prove fan-out futures over
                    // borrowed locations `Send`, which boxed callers require.
                    let mut pending = stream::iter(wave.iter().cloned().map(|location| {
                        let root = &root;
                        let lineage = &lineage;
                        async move {
                            task.process_branch_referenced_manifests(
                                root, location, version, true, lineage,
                            )
                            .await
                        }
                    }))
                    .buffered(branch_io);
                    while let Some(referenced) = pending.try_next().await? {
                        if referenced {
                            branch_referenced = true;
                            break;
                        }
                    }
                }
            }
        }
        if task.fast_path {
            task.scan_branch_lineage(&lineage).await?;
        }
        let lineage = lineage
            .into_inner()
            .map_err(|e| Error::internal(e.to_string()))?;
        let expiry = Arc::new(
            expiry
                .with_tagged(task.tags.on_branch(branch).map(|(&v, _)| v).collect())
                .with_branch_held(lineage.branch_referenced_versions),
        );
        let first_manifest = self.work.len();
        let mut survivors = ThinningSurvivors::default();
        let mut expired = HashSet::new();
        // Only thinning and child cascades require cross-manifest decisions.
        // In the common case the coordinator never opens a listed manifest.
        let non_ignored: Vec<ManifestLocation> = locations(&dataset.table_state.base)?
            .iter()
            .filter(|location| !task.ignored_manifests.contains(&location.path))
            .cloned()
            .collect();
        let needs_classify = expiry.needs_thinning()
            || (task.track_removed_manifests && !task.include_referenced_branches);
        if needs_classify {
            let cap = dataset.table_state.storage.io_parallelism().max(1);
            let store = &dataset.table_state.storage;
            let base = &dataset.table_state.base;
            let budget = task.manifest_budget.as_ref();
            let table_storage = dataset.table_state.to_storage();
            // Own the locations, as in the branch fan-out above.
            let candidates: Vec<ManifestLocation> = non_ignored
                .iter()
                .filter(|location| location.version < task.read_version)
                .cloned()
                .collect();
            let mut classified = stream::iter(candidates.into_iter().map(|location| {
                let table_storage = &table_storage;
                async move {
                    let (_, result) = read_listed_manifest(
                        store,
                        location.clone(),
                        base,
                        false,
                        Some(table_storage),
                        Some(budget),
                    )
                    .await;
                    let (manifest, _, permit) = result?;
                    let version = manifest.version;
                    let timestamp = manifest.timestamp();
                    // Drop `manifest` and `permit` immediately so `ManifestBudget`
                    // is released before yielding into `.buffered(cap)`.
                    drop(manifest);
                    drop(permit);
                    Ok::<_, Error>((location, version, timestamp))
                }
            }))
            .buffered(cap);
            while let Some((location, version, timestamp)) = classified.try_next().await? {
                let verdict = expiry.classify(version, timestamp);
                if let Verdict::Thinned(candidate) = verdict {
                    survivors.offer(candidate, location.version);
                }
                if !verdict.is_retained() {
                    expired.insert(location.path.clone());
                }
            }
        }
        for location in non_ignored {
            self.work.push((
                id,
                Scan::Manifest {
                    expiry: expiry.clone(),
                    location,
                    survivor: false,
                },
            ));
        }
        // A commit can have both a canonical copy and an authoritative staging copy.
        // Thinning retains the logical version, scoped to this owner.
        if expiry.needs_thinning() {
            let versions: HashSet<_> = survivors.into_survivors().collect();
            for (_, scan) in &mut self.work[first_manifest..] {
                if let Scan::Manifest {
                    survivor, location, ..
                } = scan
                    && versions.contains(&location.version)
                {
                    *survivor = true;
                    expired.remove(&location.path);
                }
            }
        }
        let base = &dataset.table_state.base;
        for dir in [
            dataset.versions_dir(),
            dataset.transactions_dir(),
            dataset.indices_dir(),
            base.clone().join("_column_manifests"),
            dataset.deletions_dir(),
            base.clone().join("_fri"),
        ] {
            self.work.push((id, Scan::List(dir)));
        }
        match mode {
            Mode::Listing => {
                for dir in [dataset.data_dir(), base.clone().join("_blobs")] {
                    self.work.push((id, Scan::List(dir)));
                }
            }
            Mode::Inventory(layout) => self
                .work
                .extend((0..layout.shards.get()).map(|n| (id, Scan::Inventory(n)))),
            Mode::FastPath => {}
        }
        if !task.fast_path {
            self.work.push((id, Scan::Staging));
        }
        Ok(expired)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use futures::future::BoxFuture;

    use super::*;

    // Schedulers drive planning from `Send` futures, such as `#[async_trait]`
    // methods; this fails to compile if planning holds a non-`Send` borrow.
    #[allow(dead_code)]
    fn plan_distributed_is_send<'a>(
        operation: &'a CleanupOperation<'_>,
        partitions: NonZeroU32,
    ) -> BoxFuture<'a, Result<DistributedCleanupPlan>> {
        Box::pin(operation.plan_distributed(partitions, None))
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn inline_only_cleanup_azure_generation() -> Result<()> {
        use crate::dataset::WriteParams;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::storage::{Storage, StorageParams, storage_options::StorageOptionsAccessor};
        use lance_testing::datagen::some_batch;

        let dir = TempStrDir::default();
        let params = WriteParams {
            enable_table_uuid: false,
            disable_transaction_file: true,
            ..Default::default()
        };
        Dataset::write(some_batch(), dir.as_str(), Some(params)).await?;
        let ds = Dataset::open(dir.as_str()).await?;
        let options = StorageParams {
            storage_options_accessor: Some(std::sync::Arc::new(
                StorageOptionsAccessor::with_static_options(std::collections::HashMap::from([
                    ("account_name".to_owned(), "account-a".to_owned()),
                    ("account_key".to_owned(), "dGVzdA==".to_owned()),
                ])),
            )),
            ..Default::default()
        };
        // Compare the two representations without issuing any Azure requests.
        let (store, _) = Storage::from_uri_and_params(
            ds.session.store_registry(),
            "az://container@account-a.dfs.core.windows.net/orders",
            &options,
        )
        .await?;
        let mut ds = ds.with_storage(store, Some(options));
        let mut listed = ds.manifest_location().clone();
        listed.e_tag = Some("0x123".into());
        let manifest = ds.manifest.clone();
        ds.table_state
            .set_manifest(&mut ds.manifest, manifest, listed.clone());
        let id = owner_id(&ds)?;
        ds.table_state.manifest_location.e_tag = Some("\"0x123\"".into());
        assert_eq!(id, owner_id(&ds)?);
        assert_eq!(ds.table_view().manifest_generation(&listed), Some("0x123"));
        ds.table_state.manifest_location.e_tag = Some("\"0x456\"".into());
        assert_ne!(id, owner_id(&ds)?);
        assert!(ds.table_view().manifest_generation(&listed).is_none());
        Ok(())
    }
}

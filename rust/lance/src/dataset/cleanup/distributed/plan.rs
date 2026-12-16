// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Freeze global retention decisions before handing out independent scans.
use super::super::expiry::{ThinningSurvivors, Verdict};
use super::super::inspection::read_listed_manifest;
use super::*;
use crate::dataset::refs::MAIN_BRANCH;

fn owner_id(dataset: &Dataset) -> Result<Uuid> {
    let state = &dataset.table_state;
    let digest = Sha256::digest(serde_json::to_vec(&(
        &state.uri,
        state.object_store.scheme(),
        &state.object_store.store_prefix,
        state.base.as_ref(),
        &dataset.manifest.branch,
        dataset.version_id(),
        dataset.manifest.timestamp(),
        &dataset.manifest_location().identity,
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
            root.checkout_branch(self.branch.as_deref().unwrap_or(MAIN_BRANCH))
                .await?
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
    mut inventory: Option<&mut HashMap<Path, Vec<ManifestLocation>>>,
) -> Result<[u8; 32]> {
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
    let branches = dataset.branches().list().await?;
    let mut roots = vec![(
        dataset.manifest.branch.clone(),
        dataset.table_state.base.clone(),
    )];
    for (name, branch) in branches {
        digests.push(Sha256::digest(serde_json::to_vec(&(
            "branch",
            &name,
            branch.identifier,
            branch.parent_branch,
            branch.parent_version,
            branch.create_at,
        ))?));
        if dataset.manifest.branch.as_ref() != Some(&name) {
            roots.push((
                Some(name.clone()),
                dataset.branch_location().find_branch(Some(&name))?.path,
            ));
        }
    }
    for (name, base) in roots {
        let mut captured = Vec::new();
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
            if inventory.is_some() {
                captured.push(loc);
            }
        }
        if let Some(map) = &mut inventory {
            map.insert(base.clone(), captured);
        }
        let mut physical = dataset
            .table_state
            .object_store
            .read_dir_all(&base.clone().join("_versions"), None);
        while let Some(result) = physical.next().await {
            let meta = match result {
                Err(e) if e.is_not_found() => continue,
                other => other?,
            };
            digests.push(Sha256::digest(serde_json::to_vec(&(
                "physical",
                meta.location.as_ref(),
                meta.size,
                meta.last_modified,
                meta.e_tag,
                meta.version,
            ))?));
        }
    }
    digests.sort_unstable();
    let mut hash = Sha256::new();
    for digest in digests {
        hash.update(digest);
    }
    Ok(hash.finalize().into())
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
        if self.inventory.is_some() {
            return Err(Error::invalid_input(
                "Use InventoryLayout and supply inventory shards to scan_partition",
            ));
        }
        #[cfg(feature = "metrics")]
        telemetry::describe_metrics();
        let _phase = telemetry::PhaseTimer::start("discovery");
        let mut root = CleanupTask::new(
            self,
            CleanupAction::Explain {
                max_candidate_files: 0,
            },
        )?;
        root.fast_path &= inventory.is_none();
        root.tags = Arc::new(RetentionTags::resolve(self.dataset).await?);
        let concurrency = self
            .delete_concurrency
            .unwrap_or_else(|| self.dataset.table_state.object_store.io_parallelism());
        validate_delete_concurrency(concurrency)?;
        // Build all work from the exact enumeration covered by the digest.
        let mut manifests = HashMap::new();
        let protection = protection(self.dataset, root.tags.clone(), Some(&mut manifests)).await?;
        let mut plan = DistributedCleanupPlan {
            header: CleanupPlanHeader {
                id: Uuid::new_v4(),
                partitions,
                owners: Vec::new(),
                protection,
                discovery_start: root.discovery_start,
                age: self.unverified_min_age,
                merge: self.payload_merge,
                concurrency,
                rate: self.delete_rate_limit.or(self.policy.delete_rate_limit),
                payload_limit: self.max_isolated_payload_delete_failures,
            },
            tags: root.tags.clone(),
            work: Vec::new(),
            error_if_tagged: self.policy.error_if_tagged_old_versions,
        };
        let discovery = root.discover_at(root.discovery_start).await?;
        if self.policy.clean_referenced_branches {
            for (name, version) in &discovery.referenced_branches {
                if !discovery.expiring_sources.contains(version) {
                    continue;
                }
                let dataset = self.dataset.checkout_branch(name).await?;
                let Some(op) = build_cleanup_operation(&dataset, &dataset.manifest, true).await?
                else {
                    continue;
                };
                let mut child = cascade_branch_task(
                    op,
                    root.action,
                    root.ignored_manifests.clone(),
                    None,
                    None,
                )?;
                child.tags = root.tags.clone();
                child.fast_path = root.fast_path && !child.policy.delete_unverified;
                child.discovery_start = root.discovery_start;
                child.unverified_min_age = root.unverified_min_age;
                child.payload_merge = root.payload_merge;
                let child_discovery = child.discover_at(root.discovery_start).await?;
                let expired = plan
                    .add_owner(&child, child_discovery, &manifests, inventory)
                    .await?;
                root.ignored_manifests.append(&expired);
            }
        }
        plan.add_owner(&root, discovery, &manifests, inventory)
            .await?;
        // The root is planned last so it can exclude expiring child manifests.
        // Its broadcast binding is always the first owner.
        plan.header.owners.rotate_right(1);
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
        let id = owner_id(dataset)?;
        let mode = match inventory {
            Some(layout) => Mode::Inventory(layout),
            None if task.fast_path => Mode::FastPath,
            None => Mode::Listing,
        };
        self.header.owners.push(Owner {
            id,
            branch: dataset.manifest.branch.clone(),
            base: dataset.table_state.base.to_string(),
            read_version: task.read_version,
            mode,
            delete_unverified: task.policy.delete_unverified,
            verification_threshold: threshold,
        });
        let branch = dataset.manifest.branch.as_deref();
        let lineage = CleanupInspection::default();
        lineage.payloads.lock().await.config = task.payload_merge;
        let lineage = std::sync::Mutex::new(lineage);
        for (name, version) in branches {
            let root = dataset.branch_location().find_branch(Some(&name))?.path;
            for location in locations(&root)? {
                if task.ignored_manifests.contains(&location.path) {
                    continue;
                }
                let inspect = sources.contains(&version)
                    || task.tags.is_tagged(Some(&name), location.version);
                // Resolve only the dependencies needed to classify the source.
                // Each lineage worker contributes the actual file references.
                if inspect
                    && !lineage
                        .lock()
                        .map_err(|e| Error::internal(e.to_string()))?
                        .branch_referenced_versions
                        .contains(&version)
                {
                    task.process_branch_referenced_manifests(
                        &root,
                        location.clone(),
                        version,
                        true,
                        &lineage,
                    )
                    .await?;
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
        let mut survivors = ThinningSurvivors::default();
        let mut expired = HashSet::new();
        // Only thinning and child cascades require cross-manifest decisions.
        // In the common case the coordinator never opens a listed manifest.
        for location in locations(&dataset.table_state.base)? {
            if task.ignored_manifests.contains(&location.path) {
                continue;
            }
            if (expiry.needs_thinning()
                || task.track_removed_manifests && !task.include_referenced_branches)
                && location.version < task.read_version
            {
                let (_, result) = read_listed_manifest(
                    &dataset.table_state.object_store,
                    location.clone(),
                    &dataset.table_state.base,
                    false,
                )
                .await;
                match result {
                    Ok((manifest, _)) => {
                        let verdict = expiry.classify(manifest.version, manifest.timestamp());
                        if let Verdict::Thinned(candidate) = verdict {
                            survivors.offer(candidate, self.work.len());
                        }
                        if !verdict.is_retained() {
                            expired.insert(location.path.clone());
                        }
                    }
                    Err(e) if e.is_not_found() && !expiry.is_tagged(location.version) => {}
                    Err(e) => return Err(e),
                }
            }
            self.work.push((
                id,
                Scan::Manifest {
                    expiry: expiry.clone(),
                    location: location.clone(),
                    survivor: false,
                },
            ));
        }
        for index in survivors.into_survivors() {
            if let Scan::Manifest {
                survivor, location, ..
            } = &mut self.work[index].1
            {
                *survivor = true;
                expired.remove(&location.path);
            }
        }
        let base = &dataset.table_state.base;
        for dir in [
            dataset.versions_dir(),
            dataset.transactions_dir(),
            dataset.indices_dir(),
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

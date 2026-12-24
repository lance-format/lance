// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Convert the ordinary inspection's references and admitted objects into join facts.
use super::super::{
    external_merge::{Entry, LISTED, LIVE, OLD, VERIFIED},
    locations::relative_local_data_path,
};
use super::*;
use lance_table::cleanup::file_verdict::FileReference;
use lance_table_runtime::blob::is_local_scheme;

use std::sync::Mutex;

/// Inspect one work item on a handle opened at the planned root version. Drain
/// to EOF and commit the entire output atomically, including the last control.
pub fn scan_partition<'a>(
    dataset: &'a impl AsTableView,
    header: &'a CleanupPlanHeader,
    work: CleanupWork,
    inventory_shard: Option<Box<dyn InventoryStream>>,
) -> BoxStream<'a, Result<CleanupRecord>> {
    let dataset = dataset.as_table_view();
    let (tx, rx) = async_channel::bounded(64);
    let producer = stream::once(async move {
        let mut output = Output {
            header,
            owner: work.owner,
            tx,
            completion: Completion {
                index: work.index,
                ..Default::default()
            },
        };
        output.scan(dataset, work, inventory_shard).await?;
        output
            .tx
            .send(CleanupRecord {
                plan: header.id,
                owner: output.owner,
                body: Body::Complete(Box::new(output.completion)),
            })
            .await
            .map_err(|_| Error::internal("Cleanup scan cancelled"))
    })
    .filter_map(|result| std::future::ready(result.err().map(Err)));
    stream::select(rx.map(Ok), producer).boxed()
}

struct Output<'a> {
    header: &'a CleanupPlanHeader,
    owner: Uuid,
    tx: async_channel::Sender<CleanupRecord>,
    completion: Completion,
}

impl Output<'_> {
    async fn emit(&mut self, mut fact: Fact) -> Result<()> {
        fact.group = format!("{}{}", self.owner.simple(), fact.group);
        let record = CleanupRecord {
            plan: self.header.id,
            owner: self.owner,
            body: Body::Fact(fact),
        };
        if let Some(part) = record.partition(self.header)?
            && let Body::Fact(fact) = &record.body
        {
            self.completion
                .partitions
                .entry(part)
                .or_default()
                .add(fact)?;
        }
        self.tx
            .send(record)
            .await
            .map_err(|_| Error::internal("Cleanup scan cancelled"))
    }

    async fn scan(
        &mut self,
        root: TableView<'_>,
        work: CleanupWork,
        shard: Option<Box<dyn InventoryStream>>,
    ) -> Result<()> {
        self.header.validate_id(work.plan)?;
        self.header.owners[0].validate(root)?;
        let owner = self.header.owner(work.owner)?;
        let table = owner.open(root).await?;
        let dataset = TableView::from(&table);
        let task = self.header.task(dataset, owner)?;
        if shard.is_some() != work.inventory_shard().is_some() {
            return Err(Error::invalid_input(
                "Expected one inventory stream per inventory task only",
            ));
        }
        let store = &dataset.state().storage;
        let mut state = CleanupInspection {
            inspected_mem_wal_dir_id: owner.mem_wal_dir_id.clone(),
            mem_wal_blobs_watermark: owner.mem_wal_blobs_watermark,
            mem_wal_skip_blobs_orphan_gc: owner.mem_wal_skip_blobs_orphan_gc,
            ..Default::default()
        };
        state.payloads.lock().await.config = task.payload_merge;
        let admission = Admission::default();
        match work.scan {
            Scan::Manifest {
                location,
                expiry,
                survivor,
            } => {
                let _phase = telemetry::PhaseTimer::start("manifest_sweep");
                let inspection = Mutex::new(state);
                // `DistributedScan` always reads every expired manifest.
                task.process_manifest_file(location.clone(), &inspection, &expiry, None, survivor)
                    .await?;
                if task.fast_path {
                    task.scan_partition_columns(&inspection).await?;
                }
                state = inspection
                    .into_inner()
                    .map_err(|e| Error::internal(e.to_string()))?;
                // The listing worker may see a transiently missing external record.
                // Only the manifest stage may remove a planned staging copy.
                if location.path.extension() != Some("manifest") {
                    self.emit(Fact::reference(
                        format!("t{}", location.path),
                        Member::Group,
                        LIVE,
                    ))
                    .await?;
                }
                if let Some(manifest) = state.old_manifests.remove(&location.path) {
                    let identity = state.retired_records.remove(&location.version);
                    let size = if task.fast_path {
                        manifest.size_bytes.unwrap_or_default()
                    } else {
                        deletion::expired_manifest_size(store, &location.path, manifest.size_bytes)
                            .await?
                    };
                    self.emit(Fact {
                        group: format!("m{}", location.path),
                        member: Member::Manifest(ManifestRecord {
                            version: location.version,
                            identity,
                        }),
                        flags: LISTED | VERIFIED,
                        path: location.path.to_string(),
                        size,
                        modified: None,
                    })
                    .await?;
                }
                self.completion.tagged = state.tagged_old_versions.iter().next().copied();
            }
            Scan::Lineage {
                root,
                location,
                version,
                inspect,
            } => {
                let inspection = Mutex::new(state);
                let _ = task
                    .process_branch_referenced_manifests(
                        &root,
                        location,
                        version,
                        inspect,
                        &inspection,
                    )
                    .await?;
                if task.fast_path {
                    task.scan_branch_lineage(&inspection).await?;
                    task.scan_partition_columns(&inspection).await?;
                }
                state = inspection
                    .into_inner()
                    .map_err(|e| Error::internal(e.to_string()))?;
            }
            Scan::Inventory(index) => {
                let (Mode::Inventory(layout), Some(source)) = (owner.mode, shard) else {
                    return Err(Error::invalid_input("Missing cleanup inventory shard"));
                };
                if index >= layout.shards.get()
                    || source.completion_watermark() != layout.completion_watermark
                {
                    return Err(Error::invalid_input("Invalid inventory shard or watermark"));
                }
                let mut payloads = state.payloads.lock().await;
                let blobs_dir = dataset.state().base.clone().join("_blobs");
                let mut stream = inventory::Inventory::new(source)
                    .entries(task.unverified_min_age, task.discovery_start, &mut payloads)
                    .await?;
                while let Some((file, last_modified)) = stream.try_next().await? {
                    let is_blob = file.path.prefix_matches(&blobs_dir);
                    let young = is_blob
                        && last_modified.is_none_or(|ts| {
                            mem_wal::MemWalBlobsGuard::protects_blob(
                                owner.mem_wal_blobs_watermark,
                                owner.mem_wal_skip_blobs_orphan_gc,
                                ts,
                            )
                        });
                    let guarded = is_blob
                        && match last_modified {
                            Some(ts) => owner.vetoes_verified(ts),
                            None => {
                                owner.mem_wal_dir_id.is_some() || owner.mem_wal_skip_blobs_orphan_gc
                            }
                        };
                    if let Some(fact) = admission
                        .admit(
                            &task,
                            file.path,
                            file.size_bytes,
                            Source::Snapshot { young, guarded },
                        )
                        .await?
                    {
                        self.emit(fact).await?;
                    }
                }
                telemetry::record_spill(payloads.spill_bytes(), 0);
                return Ok(());
            }
            Scan::List(dir) => {
                let mut listing = store.list(Some(&dir));
                let blobs_dir = dataset.state().base.clone().join("_blobs");
                let is_blobs = dir == blobs_dir;
                let limited = dir == dataset.state().transactions_dir()
                    || dir == dataset.state().deletions_dir()
                    || dir == dataset.state().data_dir()
                    || is_blobs;
                while let Some(item) = listing.next().await {
                    let meta = match item {
                        Err(lance_io::storage::Error::NotFound { .. }) => continue,
                        other => other?,
                    };
                    telemetry::record_listed_object();
                    let young = if is_blobs {
                        task.maybe_in_progress_for_blobs(
                            meta.last_modified,
                            owner.verification_threshold,
                            owner.mem_wal_blobs_watermark,
                            owner.mem_wal_skip_blobs_orphan_gc,
                        )
                    } else {
                        task.maybe_in_progress(meta.last_modified, owner.verification_threshold)
                    };
                    let guarded = is_blobs && owner.vetoes_verified(meta.last_modified);
                    if let Some(fact) = admission
                        .admit(
                            &task,
                            meta.location,
                            meta.size,
                            Source::Listing {
                                modified: limited.then_some(meta.last_modified),
                                young,
                                guarded,
                            },
                        )
                        .await?
                    {
                        self.emit(fact).await?;
                    }
                }
                return Ok(());
            }
            Scan::Staging => {
                let mut files = task
                    .local_staging_files(
                        owner.verification_threshold,
                        owner.mem_wal_blobs_watermark,
                        owner.mem_wal_skip_blobs_orphan_gc,
                    )
                    .await?;
                while let Some(file) = files.try_next().await? {
                    self.emit(Fact {
                        group: format!("t{}", file.path),
                        member: Member::File(file.kind),
                        flags: LISTED | OLD,
                        path: file.path.to_string(),
                        size: file.size_bytes,
                        modified: None,
                    })
                    .await?;
                }
                return Ok(());
            }
        }
        let fri = !state.skip_frag_reuse_gc && task.resolve_frag_reuse_map_ids(&mut state).await;
        let mut payloads = std::mem::take(&mut *state.payloads.lock().await);
        let safety = &mut self.completion.safety;
        safety.skip_fri = !fri;
        safety.unresolved = payloads.unresolved_local_reference;
        safety.skip_local = state.skip_local_data_gc;
        safety.skip_mem_wal_blobs_orphan_gc = state.mem_wal_skip_blobs_orphan_gc;
        safety.earliest_retained = state.earliest_retained_manifest_time;
        safety.latest_deleted = state.latest_deleted_manifest_time;
        if is_local_scheme(store.scheme()) {
            if let Some(dir) = store
                .canonicalize_local_path(&dataset.state().data_dir())
                .await?
            {
                let paths = task.load_local_data_references(&state, &dir).await?;
                safety.skip_descriptors = paths.is_none();
                for path in paths.into_iter().flatten() {
                    if let Some(path) = relative_local_data_path(&dir, &path)? {
                        state.referenced_files.data_paths.entry(path).or_default();
                    }
                }
                for path in task.load_local_sidecar_references(&state, &dir).await? {
                    if let Some(path) = relative_local_data_path(&dir, &path)? {
                        state
                            .referenced_files
                            .sidecar_owners
                            .insert(Path::parse(format!("{path}.lance"))?);
                    }
                }
            }
            safety.retain_dirs(
                state
                    .referenced_files
                    .data_paths
                    .keys()
                    .chain(&state.referenced_files.sidecar_owners)
                    .map(ToString::to_string),
                state.referenced_files.index_uuids.iter().cloned(),
            );
        }
        for (refs, flags) in [
            (state.referenced_files, LIVE),
            (state.verified_files, VERIFIED),
        ] {
            for (path, size) in refs.data_paths {
                self.emit(Fact::reference(
                    data_group(store, &path),
                    Member::Group,
                    flags,
                ))
                .await?;
                if task.fast_path && flags == VERIFIED {
                    let mut full = dataset.state().base.clone();
                    full.extend(path.parts());
                    if let Some(fact) = admission
                        .admit(&task, full, size, Source::snapshot())
                        .await?
                    {
                        self.emit(fact).await?;
                    }
                }
            }
            for path in refs.sidecar_owners {
                self.emit(Fact::reference(
                    data_group(store, &path),
                    Member::Sidecars,
                    flags,
                ))
                .await?;
            }
            for path in refs.delete_paths.into_iter().chain(refs.tx_paths) {
                self.emit(Fact::reference(format!("f{path}"), Member::Group, flags))
                    .await?;
            }
            for uuid in refs.index_uuids {
                self.emit(Fact::reference(format!("i{uuid}"), Member::Group, flags))
                    .await?;
            }
            for map in refs.frag_reuse_map_ids {
                self.emit(Fact::reference(format!("r{map}"), Member::Group, flags))
                    .await?;
            }
        }
        let mut expired = std::mem::take(&mut payloads.expired).stream();
        let blobs_dir = dataset.state().base.clone().join("_blobs");
        while let Some(file) = expired.try_next().await? {
            let guarded = if file.path.prefix_matches(&blobs_dir) {
                let Some(guarded) = owner.vetoes_verified_stored(store, &file.path).await? else {
                    continue;
                };
                guarded
            } else {
                false
            };
            if let Some(fact) = admission
                .admit(
                    &task,
                    file.path,
                    file.size_bytes,
                    Source::Snapshot {
                        young: false,
                        guarded,
                    },
                )
                .await?
            {
                self.emit(fact).await?;
            }
        }
        let (_, mut entries) = payloads.entries().await?;
        while let Some(entry) = entries.try_next().await? {
            self.emit(Fact::reference(
                admission.payload_group(&task, &entry.key).await?,
                Member::Payload(entry.key),
                entry.flags,
            ))
            .await?;
        }
        Ok(())
    }
}

impl Fact {
    fn reference(group: String, member: Member, flags: u8) -> Self {
        Self {
            group,
            member,
            flags,
            path: String::new(),
            size: 0,
            modified: None,
        }
    }
}

fn data_group(store: &Storage, path: &Path) -> String {
    format!("d{}", store.object_key(path))
}

// The producer is an object-store key even when its sidecar is a native path.
fn producer_group(relative: &str, separator: char) -> Option<String> {
    let (producer, _) = relative.split_once(separator)?;
    Some(format!("ddata/{producer}.lance"))
}

// `guarded`: MemWAL protection keeps the object even if an expired manifest
// verifies it.
enum Source {
    Listing {
        modified: Option<DateTime<Utc>>,
        young: bool,
        guarded: bool,
    },
    // Inventory entries have passed the watermark check (except MemWAL `_blobs/`
    // protection carried in `young`). Fast-path objects come from expired manifests.
    Snapshot {
        young: bool,
        guarded: bool,
    },
}

impl Owner {
    fn vetoes_verified(&self, last_modified: DateTime<Utc>) -> bool {
        mem_wal::MemWalBlobsGuard::vetoes_verified(
            self.mem_wal_dir_id.as_deref(),
            self.mem_wal_blobs_watermark,
            self.mem_wal_skip_blobs_orphan_gc,
            last_modified,
        )
    }

    /// [`Self::vetoes_verified`] for a fast-path `_blobs/` object, reading its
    /// `last_modified` only when the guard needs it. `None` if it is gone.
    async fn vetoes_verified_stored(&self, store: &Storage, path: &Path) -> Result<Option<bool>> {
        if self.mem_wal_dir_id.is_none() || self.mem_wal_skip_blobs_orphan_gc {
            return Ok(Some(self.mem_wal_skip_blobs_orphan_gc));
        }
        match store.stat(path).await {
            Ok(meta) => Ok(Some(self.vetoes_verified(meta.last_modified))),
            Err(lance_io::storage::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(Error::io(format!(
                "failed to read last_modified of {path} for MemWAL blob protection: {error}"
            ))),
        }
    }
}

impl Source {
    fn snapshot() -> Self {
        Self::Snapshot {
            young: false,
            guarded: false,
        }
    }
}

#[derive(Default)]
struct Admission {
    empty: CleanupInspection,
    local_root: OnceCell<Option<PathBuf>>,
    local_data: OnceCell<Option<HashSet<PathBuf>>>,
    local_sidecars: OnceCell<HashSet<PathBuf>>,
}
impl Admission {
    async fn payload_group(&self, task: &CleanupTask<'_>, key: &str) -> Result<String> {
        let store = &task.dataset.state().storage;
        let data = task.dataset.state().data_dir();
        if is_local_scheme(store.scheme()) {
            if let Some(root) = self
                .local_root
                .get_or_try_init(|| store.canonicalize_local_path(&task.dataset.state().base))
                .await?
                && let Ok(relative) = std::path::Path::new(key).strip_prefix(root.join("data"))
                && let Some(group) = relative
                    .to_str()
                    .and_then(|path| producer_group(path, std::path::MAIN_SEPARATOR))
            {
                return Ok(group);
            }
        } else if let Some(relative) = key
            .strip_prefix(store.object_key(&data).as_ref())
            .and_then(|k| k.strip_prefix('/'))
            && let Some(group) = producer_group(relative, '/')
        {
            return Ok(group);
        }
        Ok(format!("p{key}"))
    }
    async fn admit(
        &self,
        task: &CleanupTask<'_>,
        path: Path,
        size: u64,
        source: Source,
    ) -> Result<Option<Fact>> {
        let dataset = task.dataset;
        let store = &dataset.state().storage;
        let (modified, young, guarded, verified) = match source {
            Source::Listing {
                modified,
                young,
                guarded,
            } => (modified, young, guarded, false),
            Source::Snapshot { young, guarded } => {
                if !task
                    .in_data_scope(
                        &path,
                        &dataset.state().data_dir(),
                        &dataset.state().base.clone().join("_blobs"),
                    )
                    .await?
                {
                    return Ok(None);
                }
                (None, young, guarded, task.fast_path)
            }
        };
        // Apply authority, path-encoding and local alias checks here. References
        // and the in-progress verdict are joined only after the shuffle.
        let Some(listed) = task.classify_path(&path) else {
            return Ok(None);
        };
        if matches!(listed.reference, FileReference::StagingManifest { .. }) && young {
            return Ok(None);
        }
        let Some(file) = task
            .cleanup_file_if_not_referenced(
                path,
                size,
                false,
                &self.empty,
                &self.local_data,
                &self.local_sidecars,
            )
            .await?
        else {
            return Ok(None);
        };
        let mut member = Member::File(file.kind);
        let group = match listed.reference {
            FileReference::DataFile(path) => data_group(store, &path),
            FileReference::BlobSidecar { .. } | FileReference::ManagedBlob(_) => {
                let Some(key) = task.listed_payload_key(&file, &self.local_root).await? else {
                    return Ok(None);
                };
                let group = self.payload_group(task, &key).await?;
                member = Member::Payload(key);
                group
            }
            FileReference::IndexUuid(uuid) => format!("i{uuid}"),
            FileReference::RowMapId(map) => format!("r{map}"),
            FileReference::DeletionFile(path) | FileReference::TransactionFile(path) => {
                format!("f{path}")
            }
            _ => format!("t{}", file.path),
        };
        let flags = Entry::listed_flags(!verified, young, guarded);
        Ok(Some(Fact {
            group,
            member,
            flags,
            path: file.path.to_string(),
            size: file.size_bytes,
            modified,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_sidecars_join_the_storage_producer() {
        for (relative, separator) in [(r"abc\0001.blob", '\\'), ("abc/0001.blob", '/')] {
            assert_eq!(
                producer_group(relative, separator).as_deref(),
                Some("ddata/abc.lance")
            );
        }
    }
}

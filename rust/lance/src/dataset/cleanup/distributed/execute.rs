// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! One finalizer owns the stage barriers across all cleanup owners.
use super::super::deletion::{BULK_DELETE_BATCH_FILES, DeleteState};
use super::*;
use crate::dataset::version_retention::ensure_storage_cleanup_supported;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, BufReader, BufWriter};

struct Sweep<'a> {
    task: CleanupTask<'a>,
    state: DeleteState,
    inspection: CleanupInspection,
    threshold: DateTime<Utc>,
}

// A one-shot stream cannot be reopened after verification. Replay only the
// exact frames we checked, in stage order, from a private temporary file.
async fn verify_outputs(
    header: &CleanupPlanHeader,
    mut streams: CleanupDeleteStreams<'_>,
) -> Result<(BufReader<tokio::fs::File>, [u64; 3])> {
    let mut expected = BTreeMap::new();
    while let Some(receipt) = streams.receipts.try_next().await? {
        receipt.validate(header)?;
        if expected.insert(receipt.partition, receipt.stages).is_some() {
            return Err(Error::invalid_input("Duplicate cleanup reducer receipt"));
        }
    }
    if expected.len() != header.partitions().get() as usize {
        return Err(Error::invalid_input("Missing cleanup reducer receipt"));
    }
    let file = tokio::task::spawn_blocking(tempfile::tempfile).await??;
    let mut spool = BufWriter::new(tokio::fs::File::from_std(file));
    let mut counts = [0u64; 3];
    for (stage, mut records) in [
        (DeleteStage::Payloads, streams.payloads),
        (DeleteStage::DescriptorsAndAux, streams.descriptors_and_aux),
        (DeleteStage::Manifests, streams.manifests),
    ] {
        let mut actual = BTreeMap::<u32, Fingerprint>::new();
        while let Some(record) = records.try_next().await? {
            record.validate(header)?;
            if record.stage != stage {
                return Err(Error::invalid_input("Cleanup record in wrong delete stage"));
            }
            let bytes = record.encode()?;
            let fingerprint = actual.entry(record.partition).or_default();
            fingerprint.add_bytes(&bytes)?;
            if fingerprint.count > expected[&record.partition][stage as usize].count {
                return Err(Error::invalid_input(
                    "Unexpected or replayed cleanup deletion",
                ));
            }
            spool.write_u32(bytes.len() as u32).await?;
            spool.write_all(&bytes).await?;
            counts[stage as usize] += 1;
        }
        for (partition, stages) in &expected {
            if actual.remove(partition).unwrap_or_default() != stages[stage as usize] {
                return Err(Error::invalid_input(format!(
                    "Incomplete or replayed cleanup deletions for {stage:?} partition {partition}"
                )));
            }
        }
    }
    spool.flush().await?;
    let mut file = spool.into_inner();
    file.rewind().await?;
    Ok((BufReader::new(file), counts))
}

/// Validate every receipt and stage before issuing any deletion. The finalizer
/// needs local temporary space for one copy of the encoded delete records.
/// Revalidate the protection snapshot under the caller's fence, then delete
/// payloads, descriptors and finally manifests. A fence error stops dispatch.
/// Already issued requests may still complete. Replan after a failed attempt.
pub async fn execute_delete_plan(
    dataset: &Dataset,
    header: &CleanupPlanHeader,
    summary: &CleanupScanSummary,
    streams: CleanupDeleteStreams<'_>,
    fence: Arc<dyn CleanupDeleteFence>,
) -> Result<CleanupReport> {
    fence.check().await?;
    let _phase = telemetry::PhaseTimer::start("total");
    summary.validate(header)?;
    header.owners[0].validate(dataset)?;
    let (mut spool, counts) = verify_outputs(header, streams).await?;
    let tags = Arc::new(RetentionTags::resolve(dataset).await?);
    let branches = dataset.branches().list().await?;
    // Retain only the owners' read versions from the same listing we fence.
    let versions: HashMap<_, _> = header
        .owners
        .iter()
        .map(|owner| (owner.base.as_str(), owner.read_version))
        .collect();
    let (protection, anchors) =
        plan::protection(dataset, tags.clone(), &branches, |base, version| {
            versions.get(base.as_ref()) == Some(&version)
        })
        .await?;
    if protection != header.options.protection {
        return Err(Error::Cleanup {
            message: "Cleanup protection snapshot changed since planning".into(),
        });
    }
    let execution = Arc::new(DeleteExecution {
        concurrency: header.options.concurrency,
        permits: Semaphore::new(header.options.concurrency),
        limiter: create_delete_limiter(header.options.rate),
        fence: Some(fence),
        submitted: std::sync::atomic::AtomicBool::new(false),
    });
    let mut guard = lance_table_runtime::refs::BranchGuard::new(&dataset.refs)?;
    let result = async {
        let mut datasets = Vec::with_capacity(header.owners.len());
        for owner in &header.owners {
            let ds = owner.open(dataset).await?;
            guard
                .protect(
                    ds.manifest.branch.as_deref(),
                    &ds.table_state.branch_identifier,
                )
                .await?;
            let locations = anchors
                .get(&ds.table_state.base)
                .map(Vec::as_slice)
                .unwrap_or_default();
            crate::dataset::version_retention::verify_cleanup_snapshot(&ds, locations).await?;
            datasets.push(ds);
        }
        let mut sweeps = BTreeMap::new();
        for (owner, ds) in header.owners.iter().zip(&datasets) {
            let mut task = header.task(ds, owner)?;
            task.action = CleanupAction::Execute;
            task.delete_execution = Some(execution.clone());
            task.tags = tags.clone();
            let safety = &summary.owners[&owner.id];
            let mut inspection = CleanupInspection {
                skip_empty_dir_prune: safety.skip_empty_dir_prune,
                mem_wal_skip_blobs_orphan_gc: safety.skip_mem_wal_blobs_orphan_gc,
                ..Default::default()
            };
            inspection.referenced_files.sidecar_owners = safety
                .data_dirs
                .iter()
                .map(Path::parse)
                .collect::<std::result::Result<_, _>>()?;
            inspection
                .referenced_files
                .index_uuids
                .extend(safety.index_dirs.iter().cloned());
            let state = task.delete_state(&inspection, safety.unresolved)?;
            sweeps.insert(
                owner.id,
                Sweep {
                    task,
                    state,
                    inspection,
                    threshold: owner.verification_threshold,
                },
            );
        }
        let mut bytes = Vec::new();
        for stage in [
            DeleteStage::Payloads,
            DeleteStage::DescriptorsAndAux,
            DeleteStage::Manifests,
        ] {
            let _phase = telemetry::PhaseTimer::start(stage.name());
            execution.check().await?;
            let mut remaining = counts[stage as usize];
            while remaining > 0 {
                let mut batches = BTreeMap::<Uuid, Vec<_>>::new();
                let batch_size = remaining.min(BULK_DELETE_BATCH_FILES as u64);
                remaining -= batch_size;
                for _ in 0..batch_size {
                    let len = spool.read_u32().await? as usize;
                    if len > wire::MAX_FRAME_BYTES {
                        return Err(Error::invalid_input("Invalid cleanup spool frame size"));
                    }
                    bytes.resize(len, 0);
                    spool.read_exact(&mut bytes).await?;
                    let record = CleanupDeleteRecord::decode(header, &bytes)?;
                    let sweep = sweeps
                        .get_mut(&record.owner)
                        .ok_or_else(|| Error::invalid_input("Unknown cleanup sweep"))?;
                    let path = Path::parse(&record.path)?;
                    let classified = sweep.task.classify_path(&path).map(|f| f.reference);
                    let domain = match &classified {
                        Some(file_verdict::FileReference::RowMapId(_)) => b'r',
                        Some(file_verdict::FileReference::DataFile(_)) => b'd',
                        Some(
                            file_verdict::FileReference::ManagedBlob(_)
                            | file_verdict::FileReference::BlobSidecar { .. },
                        ) => b'p',
                        _ => b'f',
                    };
                    let safety = &summary.owners[&record.owner];
                    let blobs_dir = sweep.task.dataset.table_state.base.clone().join("_blobs");
                    if safety.vetoes(domain, stage)
                        || (safety.skip_mem_wal_blobs_orphan_gc
                            && record.unverified
                            && (matches!(
                                classified,
                                Some(file_verdict::FileReference::ManagedBlob(_))
                            ) || path.prefix_matches(&blobs_dir)))
                    {
                        continue;
                    }
                    if let Some(manifest) = record.manifest {
                        let ds = sweep.task.dataset;
                        if let Some(identity) = manifest.identity {
                            ensure_storage_cleanup_supported(ds)?;
                            sweep
                                .inspection
                                .retired_records
                                .insert(manifest.version, identity);
                        }
                        sweep.inspection.old_manifests.insert(
                            path.clone(),
                            ExpiredManifest {
                                version: manifest.version,
                                size_bytes: Some(record.size),
                                cache_location: None,
                            },
                        );
                    }
                    batches
                        .entry(record.owner)
                        .or_default()
                        .push(Ok(CleanupFile {
                            path,
                            kind: record.kind,
                            size_bytes: record.size,
                            unverified: record.unverified,
                        }));
                }
                for (id, files) in batches {
                    let sweep = &sweeps[&id];
                    sweep
                        .task
                        .delete_stage(
                            &sweep.state,
                            &sweep.inspection,
                            stage,
                            stream::iter(files).boxed(),
                        )
                        .await?;
                }
            }
        }
        execution.check().await?;
        for sweep in sweeps.values() {
            sweep
                .task
                .forget_versions(&sweep.state, &sweep.inspection)
                .await?;
        }
        let mut result = CleanupRunResult::default();
        for (id, sweep) in sweeps {
            if ensure_storage_cleanup_supported(sweep.task.dataset).is_err() {
                // An empty sweep is allowed in a catalog-managed namespace.
                result.unresolved_local_reference |= summary.owners[&id].unresolved;
                result.mem_wal_blobs_orphan_gc_skipped |=
                    summary.owners[&id].skip_mem_wal_blobs_orphan_gc;
                continue;
            }
            result.merge(
                sweep
                    .task
                    .finish_deletion(sweep.state, sweep.threshold)
                    .await?,
                None,
            );
        }
        Ok(CleanupReport {
            warnings: result.warnings(),
            stats: result.stats,
        })
    }
    .await;
    let uncertain = match &result {
        Ok(report) => report.stats.failed_deletes > 0,
        Err(_) => execution.has_submitted(),
    };
    guard.finish(result, uncertain).await
}

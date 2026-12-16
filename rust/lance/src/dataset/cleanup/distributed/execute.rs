// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! One finalizer owns the stage barriers across all cleanup owners.
use super::super::deletion::{BULK_DELETE_BATCH_FILES, DeleteState};
use super::*;
use crate::dataset::version_retention::ensure_storage_cleanup_supported;

struct Sweep<'a> {
    task: CleanupTask<'a>,
    state: DeleteState,
    inspection: CleanupInspection,
    threshold: DateTime<Utc>,
}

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
    let tags = Arc::new(RetentionTags::resolve(dataset).await?);
    if plan::protection(dataset, tags.clone(), None).await? != header.protection {
        return Err(Error::Cleanup {
            message: "Cleanup protection snapshot changed since planning".into(),
        });
    }
    let execution = Arc::new(DeleteExecution {
        concurrency: header.concurrency,
        permits: Semaphore::new(header.concurrency),
        limiter: create_delete_limiter(header.rate),
        fence: Some(fence),
    });
    let mut datasets = Vec::with_capacity(header.owners.len());
    for owner in &header.owners {
        datasets.push(owner.open(dataset).await?);
    }
    let mut sweeps = BTreeMap::new();
    for (owner, ds) in header.owners.iter().zip(&datasets) {
        let mut task = header.task(ds, owner)?;
        task.action = CleanupAction::Execute;
        task.delete_execution = Some(execution.clone());
        task.tags = tags.clone();
        let safety = &summary.owners[&owner.id];
        let mut inspection = CleanupInspection::default();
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
    for (stage, stream) in [
        (DeleteStage::Payloads, streams.payloads),
        (DeleteStage::DescriptorsAndAux, streams.descriptors_and_aux),
        (DeleteStage::Manifests, streams.manifests),
    ] {
        execution.check().await?;
        let mut chunks = stream.try_chunks(BULK_DELETE_BATCH_FILES);
        while let Some(records) = chunks.try_next().await.map_err(|e| e.1)? {
            let mut batches = BTreeMap::<Uuid, Vec<_>>::new();
            for record in records {
                record.validate(header)?;
                if record.stage != stage {
                    return Err(Error::invalid_input("Cleanup record in wrong delete stage"));
                }
                let sweep = sweeps
                    .get_mut(&record.owner)
                    .ok_or_else(|| Error::invalid_input("Unknown cleanup sweep"))?;
                let path = Path::parse(&record.path)?;
                let domain = match sweep.task.classify_path(&path).map(|f| f.reference) {
                    Some(file_verdict::FileReference::RowMapId(_)) => b'r',
                    Some(file_verdict::FileReference::DataFile(_)) => b'd',
                    Some(
                        file_verdict::FileReference::ManagedBlob(_)
                        | file_verdict::FileReference::BlobSidecar { .. },
                    ) => b'p',
                    _ => b'f',
                };
                if summary.owners[&record.owner].vetoes(domain, stage) {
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
                    if manifest.absent {
                        if ds.table_state.object_store.exists(&path).await? {
                            return Err(Error::Cleanup {
                                message: format!("Previously absent manifest {path} is present"),
                            });
                        }
                        continue;
                    }
                    sweep.inspection.old_manifests.insert(
                        path.clone(),
                        ExpiredManifest {
                            version: manifest.version,
                            size_bytes: Some(record.size),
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

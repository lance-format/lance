// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use lance_core::utils::backoff::Backoff;
use lance_core::{Error, Result};
use lance_io::storage::Storage;
use lance_table::feature_flags::ensure_can_write_manifest;
use lance_table::format::{
    BasePath, DETACHED_VERSION_MASK, Manifest, operation_may_change_schema, pb,
};
use lance_table::io::commit::{CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme};
use lance_table::transaction::action::Action;
use lance_table::transaction::{
    FragReuseUpdate, Operation, Transaction, canonicalize_non_reusable_field_ids,
    validate_detached_non_reusable_field_ids, validate_operation,
};
use prost::Message;
use rand::{Rng, rng};
use tokio::time::Instant;

use crate::Table;
use crate::frag_reuse::history::ReadSnapshot;

use super::artifacts::BaseArtifactPath;
use super::create::reclaim_group_objects_after_failed_publish;
use super::publish::{
    CommitOutcome, cleanup_transaction_file, verify_commit_outcome,
    write_manifest_file_for_transaction, write_transaction_file,
};
use super::retry::{maybe_timeout, timeout_error};
use super::transaction::{
    ReclaimOnLoss, build_config_for_attempt, cleanup_minted_index_dirs, commit_attempt_budget,
    finish_built_manifest, minted_index_dirs, prepare_attempt, prepare_manifest_for_commit,
};
use super::{CommitHooks, CommitTransactionOptions, ManifestPublication};

#[derive(Default)]
struct DetachedAttemptState {
    publication: ManifestPublication,
    uncertain_version: Option<u64>,
    /// Content-addressed column-group objects this invocation wrote and a
    /// failed attempt may reclaim once publication is confirmed absent.
    written_group_objects: Vec<BaseArtifactPath>,
    /// Base bindings of the last manifest built (published or not), so a
    /// reclaim of base-local group objects can resolve their stores.
    last_attempt_base_paths: HashMap<u32, BasePath>,
}

async fn do_commit_detached_transaction(
    dataset: &Table,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
    attempt: &mut DetachedAttemptState,
) -> Result<(Manifest, ManifestLocation)> {
    let CommitTransactionOptions {
        build_config,
        commit_config,
        retry_timeout,
        ..
    } = options;
    let DetachedAttemptState {
        publication,
        uncertain_version,
        written_group_objects,
        last_attempt_base_paths,
    } = attempt;
    *publication = ManifestPublication::NotPublished;
    commit_handler.check_can_commit()?;
    ensure_can_write_manifest(&dataset.manifest)?;
    // Definitions are allocated against the version chain: a detached
    // manifest's ids and field-identity activation would be invisible to it.
    if build_config.clustering_definitions().is_some() {
        return Err(Error::invalid_input(
            "a clustering definitions list cannot be committed detached",
        ));
    }
    if let Operation::CompositeOperation(composite) = &transaction.operation
        && composite
            .iter_actions()
            .any(|action| matches!(action, Action::AddClustering(_)))
    {
        return Err(Error::invalid_input(
            "AddClustering cannot be committed detached; allocate clustering definitions \
             on the main version chain",
        ));
    }
    let mut transaction = transaction.clone();
    canonicalize_non_reusable_field_ids(Some(&dataset.manifest), &mut transaction.operation, None)?;
    let transaction = &transaction;
    validate_detached_non_reusable_field_ids(&dataset.manifest, &transaction.operation)?;
    validate_operation(Some(&dataset.manifest), &transaction.operation)?;
    // Detached commits skip the rebase pipeline, so a rewrite's transition
    // intent would never be assembled or validated (a dummy intent plus a
    // hand-built entry would satisfy the manifest chokepoint unvalidated).
    // A detached manifest is also outside the main version chain, where an
    // appended fragment-reuse history has no meaning. Reject both shapes
    // outright.
    if let Operation::Rewrite {
        frag_reuse_index: Some(entry),
        ..
    } = &transaction.operation
        && lance_table::system_index::frag_reuse::metadata::is_tagged(entry)
    {
        return Err(Error::not_supported(
            "Detached commits cannot carry fragment reuse transition intent or a tagged \
             fragment reuse entry; commit the rewrite on the main version chain",
        ));
    }
    let pb_transaction = pb::Transaction::try_from(transaction)?;
    let inline_transaction = hooks.inlines_transaction(
        pb_transaction.encoded_len(),
        build_config.disable_transaction_file(),
    )?;
    // Classified from the operation itself. Reading it back off the inline
    // copy would tie the verdict to the payload size instead.
    let may_change_schema = operation_may_change_schema(&pb_transaction);

    // We don't strictly need a transaction file but we go ahead and create one for
    // record-keeping if nothing else.
    let transaction_file = if !build_config.disable_transaction_file() {
        write_transaction_file(storage, &dataset.state.base, &pb_transaction).await?
    } else {
        String::new()
    };

    // The inline copy is moved into the first commit attempt; a retry (only on
    // a random-version collision) rebuilds it instead of cloning up front.
    let mut inline_tx: Option<lance_table::format::Transaction> =
        inline_transaction.then(|| pb_transaction.into());

    // We still do a loop since we may have conflicts in the random version we pick
    let mut backoff = Backoff::default();
    let start = Instant::now();
    // Whether verification ever observed CommitOutcome::Absent for an attempt:
    // an outstanding manifest write may still complete after that observation,
    // so the transaction file cannot be reclaimed — a landed manifest
    // references it by path, and deleting it would corrupt that version.
    // Sticky: a later attempt's definitive outcome says nothing about an
    // earlier attempt whose write is still outstanding.
    let mut may_still_land = false;
    let cleanup_if_unpublished = async |may_still_land: bool| {
        if !may_still_land {
            cleanup_transaction_file(storage, &dataset.state.base, &transaction_file).await;
        }
    };
    let num_attempts = commit_attempt_budget(commit_config);
    // Verification reads a foreign or own manifest at the attempted version
    // through the same base bindings as the commit itself.
    let verify_storage = dataset.state.to_storage();
    while backoff.attempt() < num_attempts {
        let random_version = draw_detached_version(|| rng().random::<u64>());

        let staged = Box::pin(async {
            let attempt_build_config =
                build_config_for_attempt(dataset, transaction, build_config, hooks).await?;
            let (mut manifest, mut indices) = match transaction.operation {
                Operation::Restore { version } => {
                    super::transactions::restore_manifest(
                        dataset,
                        dataset,
                        storage,
                        commit_handler,
                        version,
                        &attempt_build_config,
                        &transaction_file,
                    )
                    .await?
                }
                _ => {
                    // Nothing is settled about a tagged fragment reuse entry
                    // on a detached commit: a tagged rewrite entry was refused
                    // above and a trim never commits detached.
                    let prepared = prepare_attempt(
                        dataset,
                        transaction,
                        &attempt_build_config,
                        FragReuseUpdate::None,
                        hooks.index,
                    )
                    .await?;
                    let (manifest, mut indices) = transaction.build_manifest_prepared(
                        Some(dataset.manifest.as_ref()),
                        prepared,
                        &transaction_file,
                        &attempt_build_config,
                        None,
                    )?;
                    finish_built_manifest(dataset, transaction, &mut indices).await?;
                    (manifest, indices)
                }
            };

            // recompute_stats is always false so far because detached manifests are newer than
            // the old stats bug.
            prepare_manifest_for_commit(
                dataset,
                &mut manifest,
                &mut indices,
                random_version,
                /*recompute_stats=*/ false,
                &transaction.operation,
                &transaction.operation,
                ReadSnapshot::Version {
                    base: dataset,
                    version: transaction.read_version,
                },
                hooks.index,
            )
            .await?;
            dataset.view().ensure_branch_exists().await?;
            Ok((attempt_build_config, manifest, indices))
        })
        .await;
        let (attempt_build_config, mut manifest, indices) = match staged {
            Ok(staged) => staged,
            Err(error) => {
                cleanup_if_unpublished(may_still_land).await;
                return Err(error);
            }
        };

        // Remember the base bindings this attempt published against so a later
        // reclaim can resolve base-local group objects even when the manifest
        // never landed.
        last_attempt_base_paths.clone_from(&manifest.base_paths);

        // Try to commit the manifest
        let prior_publication = *publication;
        *publication = ManifestPublication::Unknown;
        let mut submitted = false;
        let result = write_manifest_file_for_transaction(
            || dataset.state.to_storage(),
            storage,
            commit_handler,
            &dataset.state.base,
            &mut manifest,
            Some(&dataset.manifest),
            if indices.is_empty() {
                None
            } else {
                Some(indices.clone())
            },
            Some(indices.iter().map(|index| index.uuid).collect()),
            &attempt_build_config,
            ManifestNamingScheme::V2,
            inline_tx.take(),
            transaction,
            &mut submitted,
            None,
            may_change_schema,
            Some(dataset.state.metadata_cache.as_ref()),
            hooks,
            Some(written_group_objects),
        )
        .await;

        match result {
            Ok(location) => {
                *publication = ManifestPublication::Published(manifest.version);
                return Ok((manifest, location));
            }
            Err(error) if !submitted => {
                *publication = if may_still_land {
                    ManifestPublication::Unknown
                } else {
                    prior_publication
                };
                cleanup_if_unpublished(may_still_land).await;
                return Err(error.into());
            }
            Err(CommitError::CommitConflict) => {
                // Either an (extremely unlikely) random-version collision, or
                // our own write landed but returned an ambiguous error.
                // Verify before retrying with a new random version.
                match verify_commit_outcome(
                    storage,
                    commit_handler,
                    &dataset.state.base,
                    manifest.version,
                    Some(ManifestNamingScheme::V2),
                    transaction,
                    None,
                    &verify_storage,
                )
                .await
                {
                    CommitOutcome::Ours {
                        manifest: committed_manifest,
                        location,
                    } => {
                        *publication = ManifestPublication::Published(committed_manifest.version);
                        return Ok((*committed_manifest, location));
                    }
                    CommitOutcome::Foreign { .. } if commit_handler.is_manifest_write_once() => {
                        if !may_still_land {
                            *publication = prior_publication;
                        }
                    }
                    CommitOutcome::Absent => {
                        may_still_land = true;
                        uncertain_version.get_or_insert(manifest.version);
                    }
                    CommitOutcome::Foreign { .. } | CommitOutcome::Unknown => {
                        return Err(Error::commit_status_unknown_source(
                            manifest.version,
                            "detached commit reported a conflict but the manifest could \
                             not be read back for verification"
                                .to_string()
                                .into(),
                        ));
                    }
                }
                if backoff.attempt() + 1 == num_attempts {
                    break;
                }
                if start.elapsed() > retry_timeout {
                    cleanup_if_unpublished(may_still_land).await;
                    return Err(timeout_error(retry_timeout, backoff.attempt() + 1));
                }
                let sleep_fut = tokio::time::sleep(backoff.next_backoff());
                if let Err(error) =
                    maybe_timeout(backoff.attempt(), start, retry_timeout, sleep_fut).await
                {
                    cleanup_if_unpublished(may_still_land).await;
                    return Err(error);
                }
                // The inline copy was moved into the failed attempt; rebuild
                // it for the retry with a new random version.
                inline_tx = if inline_transaction {
                    Some(lance_table::format::Transaction::try_from(transaction)?)
                } else {
                    None
                };
            }
            Err(CommitError::OtherError(err)) => {
                match verify_commit_outcome(
                    storage,
                    commit_handler,
                    &dataset.state.base,
                    manifest.version,
                    Some(ManifestNamingScheme::V2),
                    transaction,
                    None,
                    &verify_storage,
                )
                .await
                {
                    CommitOutcome::Ours {
                        manifest: committed_manifest,
                        location,
                    } => {
                        *publication = ManifestPublication::Published(committed_manifest.version);
                        if commit_handler.propagate_commit_error_after_success() {
                            return Err(err);
                        }
                        return Ok((*committed_manifest, location));
                    }
                    CommitOutcome::Foreign { .. } if commit_handler.is_manifest_write_once() => {
                        if !may_still_land {
                            *publication = prior_publication;
                        }
                    }
                    CommitOutcome::Absent => {
                        may_still_land = true;
                        uncertain_version.get_or_insert(manifest.version);
                    }
                    CommitOutcome::Foreign { .. } | CommitOutcome::Unknown => {
                        return Err(Error::commit_status_unknown_source(
                            manifest.version,
                            Box::new(err),
                        ));
                    }
                }
                cleanup_if_unpublished(may_still_land).await;
                return Err(err);
            }
        }
    }

    // This should be extremely unlikely.  There should not be *that* many detached commits.  If
    // this happens then it seems more likely there is a bug in our random u64 generation.
    if !may_still_land {
        *publication = ManifestPublication::NotPublished;
    }
    cleanup_if_unpublished(may_still_land).await;
    Err(Error::commit_conflict_source(
        0,
        format!(
            "Failed find unused random u64 after {} retries.",
            commit_config.num_retries
        )
        .into(),
    ))
}

pub(super) async fn commit_detached_transaction(
    dataset: &Table,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    mut options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
) -> Result<(Manifest, ManifestLocation)> {
    super::transaction::ensure_prepared_on_published(transaction)?;
    dataset.view().ensure_branch_exists().await?;
    let caller_publication = options.publication.take();
    let reclaim_on_loss = options.reclaim_on_loss;
    let minted_dirs = minted_index_dirs(&transaction.operation);
    let mut attempt = DetachedAttemptState::default();
    let result = do_commit_detached_transaction(
        dataset,
        storage,
        commit_handler,
        transaction,
        options,
        hooks,
        &mut attempt,
    )
    .await;
    // Keep RefNotFound as a refusal, but turn any other post-publish branch
    // read error into CommitStatusUnknown instead of a plain error. Preserve
    // the publication evidence already recorded by the detached attempt.
    let branch_check = dataset.view().ensure_branch_exists().await;
    let result = match (result, branch_check) {
        (result, Ok(())) => result,
        (_, Err(error @ Error::RefNotFound { .. })) => Err(error),
        (Ok((manifest, _)), Err(error)) => Err(Error::commit_status_unknown_source(
            manifest.version,
            Box::new(error),
        )),
        (Err(commit_error), Err(_)) if commit_error.is_commit_status_unknown() => Err(commit_error),
        (Err(_), Err(error)) => match attempt.publication {
            ManifestPublication::Published(version) => Err(Error::commit_status_unknown_source(
                version,
                Box::new(error),
            )),
            ManifestPublication::Unknown => Err(Error::commit_status_unknown_source(
                attempt.uncertain_version.unwrap_or(0),
                Box::new(error),
            )),
            ManifestPublication::NotPublished => Err(error),
        },
    };
    // A detached manifest is outside the main version chain, so a failed
    // attempt's content-addressed objects are reclaimed only once publication
    // is confirmed not to have landed: every attempt's write is known absent.
    if result.is_err() && attempt.publication == ManifestPublication::NotPublished {
        if reclaim_on_loss == ReclaimOnLoss::MintedIndexDirs {
            cleanup_minted_index_dirs(dataset, &minted_dirs).await;
        }
        if !attempt.written_group_objects.is_empty() {
            let table_storage = dataset.state.to_storage();
            reclaim_group_objects_after_failed_publish(
                &table_storage,
                storage,
                &dataset.state.base,
                commit_handler,
                &dataset.state.session,
                &attempt.last_attempt_base_paths,
                None,
                ManifestNamingScheme::V2,
                &attempt.written_group_objects,
            )
            .await;
        }
    }
    if let Some(caller_publication) = caller_publication {
        *caller_publication = attempt.publication;
    }
    result
}

fn draw_detached_version(mut draw: impl FnMut() -> u64) -> u64 {
    loop {
        let version = draw() | DETACHED_VERSION_MASK;
        if version != lance_table::format::STAGED_VERSION {
            return version;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detached_commit_draws_again_on_the_staged_version() {
        let mut draws = [u64::MAX, 42].into_iter();
        let version = draw_detached_version(|| draws.next().unwrap());
        assert_eq!(version, 42 | DETACHED_VERSION_MASK);
        assert_ne!(version, lance_table::format::STAGED_VERSION);
    }
}

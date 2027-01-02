// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Publish a reviewed range of a direct child's append history on main.

use std::collections::HashSet;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::{DataFile, Fragment};
use lance_table::transaction::{Operation, Transaction};
use serde::{Deserialize, Serialize};

use super::{BranchIntent, Operation as Intent, standardize_branch};
use crate::commit::index::data_file_identity;
use crate::commit::{CommitArtifacts, CommitBuilder, CommitLifecycleHook, ManifestPublication};
use crate::fragment::write::generate_random_filename;
use crate::{Table, TableView};

// A key alone cannot distinguish a replay from a different reviewed range.
pub const BRANCH_APPENDS: &str = "lance.branch_appends";

#[derive(Serialize, Deserialize, PartialEq)]
struct Publication {
    request_id: String,
    fork: u64,
    generation: String,
    after: u64,
    through: u64,
    source_transaction: String,
}

impl Publication {
    fn validate(&self, version: u64) -> Result<()> {
        if self.request_id.trim().is_empty()
            || self.generation.is_empty()
            || self.source_transaction.is_empty()
            || self.fork == 0
            || self.fork >= version
            || self.after < self.fork
            || self.after >= self.through
        {
            return Err(Error::invalid_input(format!(
                "invalid {BRANCH_APPENDS} identity or range at main version {version}"
            )));
        }
        Ok(())
    }

    fn parse(raw: &str, version: u64) -> Result<Self> {
        // Serde also accepts a positional array for a named struct. Decode
        // the object directly to retain duplicate-field checks.
        if !raw.trim_start().starts_with('{') {
            return Err(Error::invalid_input(format!(
                "expected a {BRANCH_APPENDS} object at main version {version}"
            )));
        }
        let record: Self = serde_json::from_str(raw).map_err(|err| {
            Error::invalid_input(format!(
                "invalid {BRANCH_APPENDS} at main version {version}: {err}"
            ))
        })?;
        record.validate(version)?;
        Ok(record)
    }
}

impl CommitBuilder<'_> {
    /// Publish one conditional attempt. The dataset adapter retries with a
    /// fresh target and the same reviewed source when main advances.
    #[doc(hidden)]
    pub async fn execute_branch_appends(
        self,
        source: TableView<'_>,
        after: u64,
        request_id: &str,
        lifecycle: &dyn CommitLifecycleHook,
    ) -> Result<Table> {
        let table = self.decision_table().await?;
        let target = table.view();
        let name = source
            .manifest
            .branch
            .as_deref()
            .ok_or_else(|| Error::invalid_input("merge_appends requires a source branch"))?;
        if target.manifest.branch.is_some() || request_id.trim().is_empty() {
            return Err(Error::invalid_input(
                "merge_appends requires main and a nonempty request_id",
            ));
        }
        target.refs.verify_publication_snapshot(target).await?;
        super::check_valid_branch(name)?;
        let intent = BranchIntent::acquire(target.refs, name, Intent::Publish).await?;
        let mut publication = ManifestPublication::NotPublished;
        let result = async {
            target.refs.verify_publication_snapshot(source).await?;
            let Some((range, selected)) = plan(target, source, name, after, request_id).await?
            else {
                return Ok(table.clone());
            };
            let version = target.manifest.version;
            // Copying files can outlive the table that owned this version number.
            let builder = self
                .with_read_snapshot(target.read_snapshot().await?)
                .with_branch_appends(version, serde_json::to_string(&range)?)?;
            let (fragments, artifacts) = stage(target, source, selected).await?;
            let tx = Transaction::new(version, Operation::Append { fragments }, None);
            builder
                .with_artifacts(artifacts)
                .execute_with_publication(tx, Some(lifecycle), Some(&mut publication))
                .await
        }
        .await;
        // A failed response may leave a PUT in flight. Do not let branch
        // deletion remove the only retention root for a reused file.
        intent.finish_publication(publication, result).await
    }
}

async fn transaction(table: &Table, version: u64) -> Result<Arc<Transaction>> {
    match crate::commit::retained_transaction(table, version).await {
        Ok(Some(tx)) => Ok(tx),
        Err(err)
            if !err.is_not_found()
                && !matches!(
                    err,
                    Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
                ) =>
        {
            Err(err)
        }
        _ => Err(Error::invalid_input(format!(
            "missing append history for {} version {version}",
            super::normalize_branch(table.manifest.branch.as_deref())
        ))),
    }
}

fn history(
    table: &Table,
    fork: u64,
) -> impl futures::Stream<Item = Result<(u64, Arc<Transaction>)>> {
    stream::iter(fork + 1..=table.manifest.version)
        .map(move |version| async move { Ok((version, transaction(table, version).await?)) })
        .buffered(table.state.storage.io_parallelism().clamp(1, 8))
}

// The transaction is encoded before manifest migration fills missing row
// counts and file sizes. Never disregard a statistic the writer supplied.
fn matches_append(recorded: &Fragment, committed: &Fragment) -> bool {
    recorded
        .physical_rows
        .is_none_or(|rows| committed.physical_rows == Some(rows))
        && recorded.files.len() == committed.files.len()
        && recorded
            .files
            .iter()
            .zip(&committed.files)
            .all(|(before, after)| {
                data_file_identity(before) == data_file_identity(after)
                    && before.file_metadata_size_bytes == after.file_metadata_size_bytes
                    && before
                        .file_size_bytes
                        .get()
                        .is_none_or(|size| after.file_size_bytes.get() == Some(size))
            })
}

async fn plan<'a>(
    target: TableView<'_>,
    source: TableView<'a>,
    name: &str,
    after: u64,
    request_id: &str,
) -> Result<Option<(Publication, &'a [Fragment])>> {
    let branch = target.branches().get(name).await?;
    let fork = branch.parent_version;
    let main = target.manifest;
    let child = source.manifest;
    let [(version, generation)] = branch.identifier.version_mapping.as_slice() else {
        return Err(Error::invalid_input(
            "merge_appends requires a direct child of main",
        ));
    };
    if *version != fork
        || fork == 0
        || branch
            .parent_branch
            .as_deref()
            .and_then(standardize_branch)
            .is_some()
        || &branch.identifier != source.state.branch_identifier.as_ref()
        || child.table_uuid != main.table_uuid
    {
        return Err(Error::invalid_input("unverified or replaced source branch"));
    }
    if after < fork || after >= child.version || main.version < fork {
        return Err(Error::invalid_input(format!(
            "invalid append range ({after}, {}] for fork {fork} and main version {}",
            child.version, main.version
        )));
    }
    if child.schema != main.schema
        || child.schema.metadata != main.schema.metadata
        || child.uses_stable_row_ids() != main.uses_stable_row_ids()
        || child.data_storage_format != main.data_storage_format
        || child.data_storage_format.version == ConcreteFileVersion::V1
        || !child.clustering.is_empty()
        || !main.clustering.is_empty()
        || child
            .schema
            .fields_pre_order()
            .any(|f| f.is_blob() || f.is_blob_v2())
    {
        return Err(Error::not_supported(
            "merge_appends requires matching schemas, row ID policies and self-contained, unclustered V2 data",
        ));
    }
    let source_table = source.to_table();
    let clone = transaction(&source_table, fork).await?;
    if !matches!(&clone.operation, Operation::Clone {
        is_shallow: true, ref_version, ref_name, ref_path, branch_name,
    } if *ref_version == fork && ref_name.as_deref().and_then(standardize_branch).is_none()
        && *ref_path == target.state.uri && branch_name.as_deref() == Some(name))
    {
        return Err(Error::invalid_input(
            "source does not identify the expected fork of main",
        ));
    }
    let parent = target.checkout_version(fork).await?;
    let parent = parent.as_ref().map(Table::view).unwrap_or(target);
    target.refs.verify_publication_snapshot(parent).await?;
    let mut offset = parent.manifest.fragments.len();
    let mut start = offset;
    let mut tail_matches = true;
    let mut tip = String::new();
    let source_history = history(&source_table, fork);
    futures::pin_mut!(source_history);
    while let Some((version, tx)) = source_history.try_next().await? {
        let Operation::Append { fragments } = &tx.operation else {
            return Err(Error::invalid_input(format!(
                "source version {version} is not an append"
            )));
        };
        // Transaction fragments have not been assigned committed IDs. Use
        // their file descriptors to locate the exact committed fragment tail.
        for fragment in fragments {
            // A later delete can remove an earlier fragment. Report that
            // operation before diagnosing a malformed append history.
            tail_matches &= child
                .fragments
                .get(offset)
                .is_some_and(|committed| matches_append(fragment, committed));
            offset += 1;
        }
        if version == after {
            start = offset;
        }
        tip.clone_from(&tx.uuid);
    }
    if !tail_matches || offset != child.fragments.len() || start == offset {
        return Err(Error::invalid_input(
            "source append range is empty or inconsistent with the reviewed snapshot",
        ));
    }
    let range = Publication {
        request_id: request_id.into(),
        fork,
        generation: generation.clone(),
        after,
        through: child.version,
        source_transaction: tip,
    };
    range.validate(main.version + 1)?;
    let target_table = target.to_table();
    let target_history = history(&target_table, fork);
    futures::pin_mut!(target_history);
    let mut replay = false;
    while let Some((version, tx)) = target_history.try_next().await? {
        if !matches!(tx.operation, Operation::Append { .. }) {
            return Err(Error::invalid_input(format!(
                "main version {version} is not an append"
            )));
        }
        let Some(raw) = tx
            .transaction_properties
            .as_ref()
            .and_then(|p| p.get(BRANCH_APPENDS))
        else {
            continue;
        };
        let previous = Publication::parse(raw, version)?;
        if previous == range {
            replay = true;
        } else if (previous.fork == fork && previous.request_id == range.request_id)
            || (previous.generation == range.generation
                && previous.after < range.through
                && range.after < previous.through)
        {
            return Err(Error::invalid_input(format!(
                "request_id or source range conflicts with main version {version}"
            )));
        }
    }
    Ok((!replay).then_some((range, &child.fragments[start..offset])))
}

async fn stage(
    target: TableView<'_>,
    source: TableView<'_>,
    selected: &[Fragment],
) -> Result<(Vec<Fragment>, CommitArtifacts)> {
    let mut paths = HashSet::new();
    let fields: HashSet<_> = target.manifest.schema.field_ids().into_iter().collect();
    for fragment in selected {
        if fragment.deletion_file.is_some()
            || !fragment.overlays.is_empty()
            || fragment.has_spilled_row_lineage()
            || fragment.clustering_id.is_some()
            || fragment.physical_rows.is_none()
            || fragment.files.is_empty()
        {
            return Err(Error::not_supported(format!(
                "source fragment {} is not a self-contained append",
                fragment.id
            )));
        }
        for file in &fragment.files {
            if !paths.insert(&file.path)
                || file.path.contains(['/', '\\'])
                || !file.path.ends_with(".lance")
                || file.fields.iter().any(|id| !fields.contains(id))
            {
                return Err(Error::not_supported(format!(
                    "invalid, repeated or dependent source file {}",
                    file.path
                )));
            }
        }
    }
    // Even a second reference with a different fragment ID would duplicate rows.
    if let Some(file) = target
        .iter_fragments()
        .flat_map(Fragment::referenced_lance_files)
        .find(|f| paths.contains(&f.path))
    {
        return Err(Error::invalid_input(format!(
            "file {} is already in main",
            file.path
        )));
    }

    let destination = &target.state.storage;
    let storage = source.state.to_storage();
    let mut artifacts = CommitArtifacts::new();
    let mut fragments = Vec::with_capacity(selected.len());
    let mut pending = futures::stream::FuturesOrdered::new();
    let mut files = selected.iter().flat_map(|fragment| fragment.files.iter());
    let mut failure = None;
    for original in selected {
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = original.physical_rows;
        fragment.metadata.clone_from(&original.metadata);
        for _ in &original.files {
            while failure.is_none() && pending.len() < destination.io_parallelism().clamp(1, 8) {
                let Some(file) = files.next() else { break };
                pending.push_back(stage_file(target, source, &storage, file));
            }
            // Drain in-flight writes on failure. Never reclaim a reused file.
            match pending.next().await {
                Some(Ok((file, copied))) => {
                    if copied {
                        artifacts.data_files.push(file.clone());
                    }
                    fragment.files.push(file);
                }
                Some(Err(err)) => {
                    failure.get_or_insert(err);
                }
                None => break,
            }
        }
        fragments.push(fragment);
    }
    if let Some(err) = failure {
        artifacts.reclaim(destination, &target.state.base).await;
        return Err(err);
    }
    Ok((fragments, artifacts))
}

async fn stage_file(
    target: TableView<'_>,
    source: TableView<'_>,
    storage: &crate::TableStorage,
    file: &DataFile,
) -> Result<(DataFile, bool)> {
    let destination = &target.state.storage;
    let (store, path) = storage
        .resolve_data_file_location(file, &source.manifest.base_paths)
        .await?;
    let mut output = file.clone();
    output.base_id = None;
    let directory = target.state.data_dir();
    if let Some(id) = file.base_id {
        let binding = &source.manifest.base_paths[&id];
        if !binding.is_dataset_root
            || binding.path != target.state.uri
            || target.manifest.base_paths.contains_key(&id)
        {
            return Err(Error::not_supported(format!(
                "source base {id} is not the inherited main root"
            )));
        }
        // A base-specific client can point the same key at another endpoint.
        // A local symlink can lead back inside the deletable branch.
        let same_key = path == output.path_in(directory.clone(), destination);
        let owned = if store.has_direct_local_paths() && destination.has_direct_local_paths() {
            let root = destination.canonicalize_local_path(&directory).await?;
            let actual = store.canonicalize_local_path(&path).await?;
            same_key && root.is_some_and(|root| Some(root.join(&file.path)) == actual)
        } else {
            same_key && !store.is_local() && store.same_backend(destination)
        };
        if owned {
            let size = store.size(&path).await?;
            if file.file_size_bytes.get().is_some_and(|n| n.get() != size) {
                return Err(Error::invalid_input(format!(
                    "source file {path} changed size"
                )));
            }
            return Ok((output, false));
        }
    }
    output.path = format!("{}.lance", generate_random_filename());
    let to = output.path_in(directory, destination);
    let failure = match store.copy_bulk(&path, destination, &to).await {
        Ok(written)
            if file
                .file_size_bytes
                .get()
                .is_some_and(|n| n.get() != written.size as u64) =>
        {
            Error::invalid_input(format!("source file {path} changed size"))
        }
        Ok(_) => return Ok((output, true)),
        // Preserve the copy API's I/O error contract and the storage error's
        // not-found kind instead of reclassifying a missing source file.
        Err(err) => Error::from(std::io::Error::from(err)),
    };
    // The copy may have written its destination before validation failed.
    // This fresh path has not yet been handed to CommitArtifacts.
    if let Err(err) = destination.delete(&to).await.map_err(Error::from)
        && !err.is_not_found()
    {
        log::warn!("Failed to remove unpublished branch copy {to}: {err}");
    }
    Err(failure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZero;

    #[test]
    fn append_requires_matching_files_and_known_statistics() {
        let mut recorded = Fragment::new(0);
        recorded.physical_rows = Some(2);
        recorded.files = ["a.lance", "b.lance"]
            .into_iter()
            .map(|path| {
                DataFile::new(
                    path,
                    vec![0],
                    vec![0],
                    ConcreteFileVersion::V2_1,
                    NonZero::new(10),
                    None,
                )
            })
            .collect();
        let mut committed = recorded.clone();
        committed.physical_rows = Some(3);
        assert!(!matches_append(&recorded, &committed));
        committed.physical_rows = Some(2);
        committed.files[1].file_size_bytes = NonZero::new(11).into();
        assert!(!matches_append(&recorded, &committed));

        committed.files[1].file_size_bytes = Default::default();
        assert!(!matches_append(&recorded, &committed));
        recorded.files[1].file_size_bytes = Default::default();
        assert!(matches_append(&recorded, &committed));
        committed.files[1].file_size_bytes = NonZero::new(10).into();
        assert!(matches_append(&recorded, &committed));
        committed.files[1].base_id = Some(1);
        assert!(!matches_append(&recorded, &committed));
        committed.files[1].base_id = None;
        committed.files.swap(0, 1);
        assert!(!matches_append(&recorded, &committed));
        committed.files.swap(0, 1);
        committed.files.pop();
        assert!(!matches_append(&recorded, &committed));
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_core::{Error, Result};
use lance_io::storage::Storage;
use lance_table::format::{Manifest, is_detached_version};
use lance_table::io::manifest::read_manifest;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::transaction::ensure_same_table_uuid;
use super::transactions::read_rebase_parent_manifest;
use crate::manifest::{read_record_at, same_transaction_snapshot};
use crate::refs::normalize_branch;
use crate::{Table, TableView};

/// Identifies the table version a reader saw.
///
/// A version number alone does not. If a table or branch is deleted and
/// recreated under the same name, its new history reuses the old numbers.
///
/// The transaction identity also distinguishes a version number reused after
/// a namespace deletes the latest version within the same history.
///
/// Take a snapshot with [`Table::read_snapshot`] and pass it to
/// [`CommitBuilder::with_read_snapshot`](crate::CommitBuilder::with_read_snapshot).
/// It can be serialized and sent to the process that commits.
///
/// ```
/// use lance_table_runtime::{ReadSnapshot, Table};
/// # async fn send(table: &Table) -> Result<(), Box<dyn std::error::Error>> {
/// let message = serde_json::to_string(&table.read_snapshot().await?)?;
/// // In the process that commits:
/// let snapshot: ReadSnapshot = serde_json::from_str(&message)?;
/// assert_eq!(snapshot.version(), table.version_id());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadSnapshot {
    version: u64,
    history: History,
    // Keep snapshot-bearing commit futures small.
    identity: Box<VersionIdentity>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VersionIdentity {
    timestamp_nanos: u128,
    transaction: TransactionIdentity,
}

/// The sidecar name contains the transaction UUID. When sidecars are disabled,
/// the inline record supplies it instead; a timestamp alone can be reused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum TransactionIdentity {
    File(String),
    Inline(String),
}

/// The version history a snapshot belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum History {
    Main {
        table_uuid: Uuid,
    },
    /// The main branch of a table without a UUID, known by the transaction file
    /// of the version that was read. Every commit gives that file a new name.
    /// This is a stopgap until every table has a UUID.
    MainWithoutUuid {
        transaction_file: String,
    },
    Branch {
        name: String,
        branch_uuid: Uuid,
        table_uuid: Option<Uuid>,
    },
}

impl ReadSnapshot {
    /// The version number that was read.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The branch that was read, or `None` for the main branch.
    pub fn branch(&self) -> Option<&str> {
        match &self.history {
            History::Branch { name, .. } => Some(name),
            History::Main { .. } | History::MainWithoutUuid { .. } => None,
        }
    }

    fn table_uuid(&self) -> Option<Uuid> {
        match &self.history {
            History::Main { table_uuid } => Some(*table_uuid),
            History::MainWithoutUuid { .. } => None,
            History::Branch { table_uuid, .. } => *table_uuid,
        }
    }

    fn ensure_same_table(&self, uri: &str, manifest: &Manifest) -> Result<()> {
        ensure_same_table_uuid(
            uri,
            (self.version, self.table_uuid()),
            (manifest.version, manifest.table_uuid),
        )
    }

    /// Open the version that was read, for a commit to build on.
    ///
    /// `table` can have been opened at any version, from another store, or before
    /// the table or branch was recreated. So the manifest is read again, from
    /// `store`, which is where the commit writes. The returned table also reads
    /// its branch metadata from there.
    ///
    /// A manifest does not record its branch UUID. The one in `table` was stored
    /// before this reads the manifest. If it is still stored afterwards, which
    /// the caller must check, the manifest is not from before the branch was
    /// recreated.
    pub(super) async fn checkout(&self, table: &Table, store: Arc<Storage>) -> Result<Table> {
        let held = table.manifest();
        self.ensure_same_table(table.uri(), held)?;
        if self.branch() != held.branch.as_deref() {
            return Err(Error::invalid_input(format!(
                "the read snapshot was taken on branch {}, but the commit targets branch {}",
                normalize_branch(self.branch()),
                normalize_branch(held.branch.as_deref())
            )));
        }
        if let History::Branch { branch_uuid, .. } = &self.history
            && *branch_uuid != table.view().branch_uuid()?
        {
            return Err(table.view().recreated());
        }

        let mut opened = table.clone();
        let handler = opened.state.commit_handler.clone();
        opened.refs.rebind(store.clone(), handler);
        opened.state.storage = store;
        let (manifest, location) = match read_rebase_parent_manifest(&opened, self.version).await {
            Err(Error::NotFound { .. } | Error::VersionNotFound { .. }) => {
                self.ensure_history_exists(&opened).await?;
                return Err(Error::VersionNotFound {
                    message: format!("version {} of {} not found", self.version, table.uri()),
                });
            }
            read => read?,
        };
        self.ensure_same_table(table.uri(), &manifest)?;
        if let History::MainWithoutUuid { transaction_file } = &self.history
            && manifest.transaction_file.as_ref() != Some(transaction_file)
        {
            return Err(table.view().recreated());
        }
        // The caller can have prepared the transaction from the held manifest.
        if held.version == self.version
            && (held.timestamp_nanos != manifest.timestamp_nanos
                || held.transaction_file != manifest.transaction_file)
        {
            return Err(table.view().recreated());
        }
        opened.set_manifest(Arc::new(manifest), location);
        if self.identity.timestamp_nanos != opened.manifest().timestamp_nanos
            || opened.view().transaction_identity().await?.as_ref()
                != Some(&self.identity.transaction)
        {
            // Prefer the branch-recreation error if its UUID changed too.
            opened.view().ensure_branch_exists().await?;
            return Err(Error::RefConflict {
                message: format!(
                    "version {} of {} was replaced since the read snapshot was taken",
                    self.version,
                    table.uri()
                ),
            });
        }
        Ok(opened)
    }

    /// Revalidate the read version after catching up or retrying. Branch metadata
    /// alone cannot detect version reuse within the same branch history.
    pub(super) async fn recheck(&self, table: &Table) -> Result<()> {
        let store = table.state.storage.clone();
        self.checkout(table, store).await?;
        Ok(())
    }

    /// The error for a commit to a URI where there is no table or branch.
    pub(super) fn missing_destination(&self, uri: &str) -> Error {
        match self.branch() {
            Some(branch) => Error::RefNotFound {
                message: format!("branch {branch} no longer exists"),
            },
            None => Error::dataset_not_found(uri, "the table no longer exists".into()),
        }
    }

    /// Tell a removed version from a table or branch that was deleted or recreated.
    async fn ensure_history_exists(&self, table: &Table) -> Result<()> {
        table.view().ensure_branch_exists().await?;
        let state = &table.state;
        let latest = state
            .commit_handler
            .resolve_latest_location(&state.base, &state.storage)
            .await
            .map_err(|err| match err {
                Error::NotFound { .. } => Error::dataset_not_found(table.uri(), Box::new(err)),
                err => err,
            })?;
        let latest = read_manifest(&state.storage, &latest.path, latest.size).await?;
        self.ensure_same_table(table.uri(), &latest)
    }
}

impl TableView<'_> {
    async fn transaction_identity(&self) -> Result<Option<TransactionIdentity>> {
        if let Some(file) = &self.manifest.transaction_file {
            return Ok(Some(TransactionIdentity::File(file.clone())));
        }
        if self.manifest.transaction_section.is_none() {
            return Ok(None);
        }
        // Read the inline UUID and its manifest from one response, without a
        // version-keyed cache that could still contain the old publication.
        let record = read_record_at(self.state, &self.state.manifest_location, |manifest, _| {
            if !same_transaction_snapshot(self.manifest, manifest) {
                return Err(Error::RefConflict {
                    message: format!(
                        "version {} of {} was replaced while reading its transaction identity",
                        self.manifest.version, self.state.uri
                    ),
                });
            }
            Ok(())
        })
        .await?;
        Ok(record
            .transaction
            .map(|transaction| TransactionIdentity::Inline(transaction.uuid)))
    }

    /// The UUID minted when the open branch was created.
    fn branch_uuid(&self) -> Result<Uuid> {
        // Earlier entries name the ancestors of a nested branch.
        let uuid = match self.state.branch_identifier.version_mapping.last() {
            Some((_, uuid)) => uuid.as_str(),
            None => "",
        };
        Uuid::parse_str(uuid).map_err(|err| {
            Error::invalid_input(format!(
                "branch {} has an invalid UUID {uuid:?}: {err}",
                normalize_branch(self.manifest.branch.as_deref())
            ))
        })
    }

    fn history(&self) -> Result<History> {
        let manifest = self.manifest;
        if let Some(name) = &manifest.branch {
            return Ok(History::Branch {
                name: name.clone(),
                branch_uuid: self.branch_uuid()?,
                table_uuid: manifest.table_uuid,
            });
        }
        if let Some(table_uuid) = manifest.table_uuid {
            return Ok(History::Main { table_uuid });
        }
        if let Some(transaction_file) = &manifest.transaction_file {
            return Ok(History::MainWithoutUuid {
                transaction_file: transaction_file.clone(),
            });
        }
        Err(Error::invalid_input(
            "a read snapshot of the main branch needs a table UUID or a transaction file, because \
             a table recreated at the same location would otherwise look the same. Enable the \
             table UUID when creating the table, or commit with a plain read version, which does \
             not detect a recreated table",
        ))
    }

    fn recreated(&self) -> Error {
        match self.manifest.branch.as_deref() {
            Some(branch) => Error::RefNotFound {
                message: format!("branch {branch} was deleted and recreated"),
            },
            None => Error::dataset_not_found(
                self.state.uri.as_str(),
                "the table was deleted and recreated".into(),
            ),
        }
    }

    /// Identify the version this handle has open. See [`Table::read_snapshot`].
    pub async fn read_snapshot(&self) -> Result<ReadSnapshot> {
        let version = self.manifest.version;
        if is_detached_version(version) {
            return Err(Error::invalid_input(format!(
                "a read snapshot cannot describe detached version {version}, because a commit \
                 cannot build on it"
            )));
        }
        let snapshot = ReadSnapshot {
            version,
            history: self.history()?,
            identity: Box::new(VersionIdentity {
                timestamp_nanos: self.manifest.timestamp_nanos,
                transaction: self.transaction_identity().await?.ok_or_else(|| {
                    Error::invalid_input(format!(
                        "a read snapshot of version {version} needs a transaction record to detect \
                         a reused version number"
                    ))
                })?,
            }),
        };
        if self.manifest.branch.is_some() {
            // Opening a branch reads its manifest first and its UUID second. If
            // it was recreated in between, they do not belong together.
            let store = self.state.storage.clone();
            snapshot.checkout(&self.to_table(), store).await?;
            self.ensure_branch_exists().await?;
        }
        Ok(snapshot)
    }
}

impl Table {
    /// Identify the version this handle has open, to pass to
    /// [`CommitBuilder::with_read_snapshot`](crate::CommitBuilder::with_read_snapshot).
    ///
    /// On a branch other than main, this reads the manifest and the branch
    /// metadata again, in case the branch was recreated while it was opened.
    /// If transaction files are disabled, it also reads the inline transaction
    /// to identify the publication independently of its version and timestamp.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] for a detached version, a missing transaction
    ///   record, and for the main branch of a table that has neither a table UUID
    ///   nor a transaction file.
    /// - [`Error::RefNotFound`] if the open branch was deleted or recreated.
    /// - [`Error::VersionNotFound`] if the open version of a branch was removed.
    /// - [`Error::RefConflict`] if the open version was replaced.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_core::Result;
    /// use lance_table::transaction::{Operation, Transaction};
    /// use lance_table_runtime::{CommitBuilder, Table};
    ///
    /// # async fn commit(table: Table, operation: Operation) -> Result<Table> {
    /// let snapshot = table.read_snapshot().await?;
    /// let transaction = Transaction::new(snapshot.version(), operation, None);
    /// CommitBuilder::new(Arc::new(table))
    ///     .with_read_snapshot(snapshot)
    ///     .execute(transaction)
    ///     .await
    /// # }
    /// ```
    pub async fn read_snapshot(&self) -> Result<ReadSnapshot> {
        self.view().read_snapshot().await
    }
}

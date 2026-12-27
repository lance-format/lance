// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_table::transaction::{Operation as TransactionOperation, Transaction};

use super::{
    BranchIdentifier, BranchReservation, Branches, Error, Path, REFS_DIR, Refs, Result, Storage,
    Uuid,
};
use crate::Table;
use crate::commit::{CommitBuilder, CommitLifecycleHook, ManifestPublication};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Operation {
    Publish,
    Delete,
}

/// Each writer publishes its own object before looking for incompatible
/// operations. With strongly consistent LIST, the later publication sees
/// the earlier one or the earlier operation has already finished. Both
/// writers may back off, but neither ever removes the other's object.
pub(super) struct BranchIntent<'a> {
    store: &'a Storage,
    directory: Path,
    paths: Vec<Path>,
    uncertain: bool,
}

impl<'a> BranchIntent<'a> {
    fn new(refs: &'a Refs) -> Result<Self> {
        Ok(Self {
            store: &refs.storage,
            directory: refs.root()?.path.join(REFS_DIR).join("intents"),
            paths: Vec::new(),
            uncertain: false,
        })
    }

    pub(super) async fn acquire(
        refs: &'a Refs,
        branch: &str,
        operation: Operation,
    ) -> Result<Self> {
        let mut intent = Self::new(refs)?;
        if let Err(error) = intent.register(branch, operation).await {
            return intent.finish(Err(error)).await;
        }
        Ok(intent)
    }

    // A trailing slash cannot occur in a valid branch name. The subtree
    // scope excludes new reservations while cleanup can remove an ancestor.
    pub(super) async fn subtree(&mut self, branch: &str, operation: Operation) -> Result<()> {
        let first = branch.split('/').next().unwrap();
        self.register(&format!("{first}/"), operation).await
    }

    pub(super) async fn register(&mut self, branch: &str, operation: Operation) -> Result<()> {
        let directory = self
            .directory
            .clone()
            .join(blake3::hash(branch.as_bytes()).to_hex().as_str());
        let prefix = match operation {
            Operation::Publish => "publish",
            Operation::Delete => "delete",
        };
        let path = directory
            .clone()
            .join(format!("{prefix}-{}", Uuid::new_v4()));
        self.store.put(&path, branch.as_bytes()).await?;
        self.paths.push(path.clone());
        let files = self.store.list_with_delimiter(Some(&directory)).await?;
        for file in files.objects {
            if file.location != path
                && (operation == Operation::Delete
                    || file
                        .location
                        .filename()
                        .is_some_and(|name| name.starts_with("delete-")))
            {
                return Err(Error::RefConflict {
                    message: format!(
                        "branch {branch} has a conflicting operation at {}. Retry when it finishes",
                        file.location
                    ),
                });
            }
        }
        Ok(())
    }

    pub(super) async fn write(&mut self, write: impl Future<Output = Result<()>>) -> Result<()> {
        self.uncertain = true;
        let result = write.await;
        // A timeout can leave a request in flight. Only a definite outcome
        // allows a competing writer to proceed.
        if matches!(
            result,
            Ok(()) | Err(Error::RefConflict { .. } | Error::NotSupported { .. })
        ) {
            self.uncertain = false;
        }
        result
    }

    pub(super) async fn finish<T>(self, result: Result<T>) -> Result<T> {
        for path in self.paths {
            if self.uncertain {
                log::warn!("Uncertain ref mutation, retaining branch intent {path}");
            } else if let Err(error) = self.store.delete(&path).await {
                // A successful publication must not appear to have failed.
                log::warn!("Failed to remove branch intent {path}: {error}");
            }
        }
        result
    }
}

/// Holds publish intents that stop named branches from being replaced during cleanup.
#[doc(hidden)]
pub struct BranchGuard<'a> {
    refs: &'a Refs,
    intent: BranchIntent<'a>,
}

impl<'a> BranchGuard<'a> {
    #[doc(hidden)]
    pub fn new(refs: &'a Refs) -> Result<Self> {
        Ok(Self {
            refs,
            intent: BranchIntent::new(refs)?,
        })
    }

    /// Register protection, then confirm that the branch still has the expected generation.
    #[doc(hidden)]
    pub async fn protect(
        &mut self,
        branch: Option<&str>,
        expected: &BranchIdentifier,
    ) -> Result<()> {
        let Some(branch) = branch else {
            return Ok(());
        };
        self.intent.register(branch, Operation::Publish).await?;
        let current = self.refs.branches().get(branch).await?;
        if &current.identifier != expected {
            return Err(Error::RefNotFound {
                message: format!("branch {branch} no longer matches the cleaned-up generation"),
            });
        }
        Ok(())
    }

    /// Release protection only after a definite result with no failed deletes.
    #[doc(hidden)]
    pub async fn finish<T>(mut self, result: Result<T>, uncertain: bool) -> Result<T> {
        self.intent.uncertain = uncertain;
        self.intent.finish(result).await
    }
}

impl Branches<'_> {
    /// Validate ownership and protect the reservation through the clone commit.
    ///
    /// ```
    /// # use lance_table_runtime::{CommitBuilder, Table, refs::{BranchReservation, Refs}};
    /// # async fn example(refs: &Refs, reservation: &BranchReservation,
    /// #     destination: CommitBuilder<'_>) -> lance_core::Result<Table> {
    /// refs.branches().complete_reservation(reservation, destination, None).await
    /// # }
    /// ```
    #[doc(hidden)]
    pub async fn complete_reservation(
        &self,
        reservation: &BranchReservation,
        destination: CommitBuilder<'_>,
        lifecycle: Option<&dyn CommitLifecycleHook>,
    ) -> Result<Table> {
        let branch = reservation.branch();
        let source = self
            .refs
            .base_location
            .find_branch(reservation.source_branch())?;
        let clone = TransactionOperation::Clone {
            is_shallow: true,
            ref_name: reservation.source_branch().map(ToOwned::to_owned),
            ref_version: reservation.source_version(),
            ref_path: reservation
                .checkout
                .as_deref()
                .map_or(source.uri, |table| table.uri().to_owned()),
            branch_name: Some(branch.to_owned()),
        };
        let transaction = Transaction::new(reservation.source_version(), clone, None);
        let mut intent = BranchIntent::acquire(self.refs, branch, Operation::Publish).await?;
        let mut publication = ManifestPublication::NotPublished;
        let result = async {
            if &self.get(branch).await?.identifier != reservation.identifier() {
                return Err(Error::RefConflict {
                    message: format!(
                        "branch {branch} was deleted and recreated after it was reserved"
                    ),
                });
            }
            destination
                .execute_commit(
                    transaction,
                    lifecycle,
                    Some(&mut publication),
                    reservation.checkout.as_deref(),
                )
                .await
                .map(|(table, _)| table)
        }
        .await;
        // An ordinary I/O error or timeout can leave a manifest PUT in flight
        // even when immediate readback found no manifest.
        intent.uncertain = publication == ManifestPublication::Unknown;
        intent.finish(result).await
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{Error, ObjectStore, Path, REFS_DIR, Refs, Result, Uuid};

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
    store: &'a ObjectStore,
    directory: Path,
    paths: Vec<Path>,
    uncertain: bool,
}

impl<'a> BranchIntent<'a> {
    pub(super) async fn acquire(
        refs: &'a Refs,
        branch: &str,
        operation: Operation,
    ) -> Result<Self> {
        let mut intent = Self {
            store: &refs.object_store,
            directory: refs.root()?.path.join(REFS_DIR).join("intents"),
            paths: Vec::new(),
            uncertain: false,
        };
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
        let uncertain =
            self.uncertain || result.as_ref().is_err_and(Error::is_commit_status_unknown);
        for path in self.paths {
            if uncertain {
                log::warn!("Uncertain ref mutation, retaining branch intent {path}");
            } else if let Err(error) = self.store.delete(&path).await {
                // A successful publication must not appear to have failed.
                log::warn!("Failed to remove branch intent {path}: {error}");
            }
        }
        result
    }
}

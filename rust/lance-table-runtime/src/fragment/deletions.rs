// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Result, utils::deletion::DeletionVector};

use crate::FileFragment;
use crate::write::{FragmentDeletion, merge_fragment_deletions, write_fragment_deletions};

impl FileFragment {
    /// Stage deletions by physical row offset, merging with existing deletions.
    ///
    /// Returns `None` when the entire fragment is deleted. Publish the resulting
    /// metadata with a delete transaction to make the changes visible.
    pub async fn extend_deletions(
        self,
        new_deletions: impl IntoIterator<Item = u32>,
    ) -> Result<Option<Self>> {
        let deletion_vector =
            merge_fragment_deletions(self.table().view(), self.metadata(), new_deletions).await?;

        self.write_deletions(deletion_vector).await
    }

    #[doc(hidden)]
    pub async fn write_deletions(
        mut self,
        deletion_vector: DeletionVector,
    ) -> Result<Option<Self>> {
        let physical_rows = self.physical_rows().await?;
        let outcome = write_fragment_deletions(
            self.table().view(),
            self.metadata().id,
            physical_rows,
            &deletion_vector,
        )
        .await?;
        match outcome {
            FragmentDeletion::Updated(deletion_file) => {
                self.metadata_mut().deletion_file = deletion_file;
                Ok(Some(self))
            }
            FragmentDeletion::Removed => Ok(None),
        }
    }
}

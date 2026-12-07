// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Error, Result, utils::deletion::DeletionVector};
use lance_table::io::deletion::write_deletion_file;
use std::sync::Arc;

use crate::FileFragment;
use crate::caches::DeletionFileKey;
use crate::io::deletion::inline_deletions_max_bytes;

impl FileFragment {
    /// Stage deletions by physical row offset, merging with existing deletions.
    ///
    /// Returns `None` when the entire fragment is deleted. Publish the resulting
    /// metadata with a delete transaction to make the changes visible.
    pub async fn extend_deletions(
        self,
        new_deletions: impl IntoIterator<Item = u32>,
    ) -> Result<Option<Self>> {
        let mut deletion_vector = self
            .get_deletion_vector()
            .await?
            .unwrap_or_default()
            .as_ref()
            .clone();

        deletion_vector.extend(new_deletions);

        self.write_deletions(deletion_vector).await
    }

    #[doc(hidden)]
    pub async fn write_deletions(
        mut self,
        deletion_vector: DeletionVector,
    ) -> Result<Option<Self>> {
        let physical_rows = self.physical_rows().await?;
        // Check every offset, not just vectors as long as the fragment: a short
        // vector with an offset past the end would otherwise be written and
        // counted as a deleted row.
        let examples: Vec<u32> = deletion_vector
            .iter()
            .filter(|x| *x as usize >= physical_rows)
            .take(5)
            .collect();
        if !examples.is_empty() {
            return Err(Error::invalid_input(format!(
                "Deletion vector includes rows that aren't in the fragment. \
            Offsets are out of range for fragment {} with {} physical rows; \
            Deletion vector length: {}; Examples: {:?}",
                self.metadata().id,
                physical_rows,
                deletion_vector.len(),
                examples
            )));
        }
        // Every offset is in range, so a full-length vector deletes every row.
        if deletion_vector.len() == physical_rows {
            return Ok(None);
        }

        let deletion_file = write_deletion_file(
            &self.table().state.base,
            self.metadata().id,
            self.table().version_id(),
            &deletion_vector,
            self.table().state.object_store.as_ref(),
            inline_deletions_max_bytes(self.table().manifest())?,
        )
        .await?;
        // The new file is immutable. Commit validation and subsequent readers
        // can reuse the vector we just wrote instead of fetching it again.
        if let Some(file) = &deletion_file
            && file.inline.is_none()
        {
            self.table()
                .state
                .metadata_cache
                .insert_with_key(
                    &DeletionFileKey {
                        fragment_id: self.metadata().id,
                        deletion_file: file,
                    },
                    Arc::new(deletion_vector),
                )
                .await;
        }
        self.metadata_mut().deletion_file = deletion_file;

        Ok(Some(self))
    }
}

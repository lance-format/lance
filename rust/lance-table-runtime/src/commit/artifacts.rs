// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_io::object_store::ObjectStore;
use lance_table::format::Fragment;
use object_store::path::Path;

use crate::blob::BlobPayloadInventory;
use crate::write::{TargetBaseInfo, cleanup_data_fragments};

/// Uncommitted storage artifacts attached to a commit attempt.
///
/// Reclaimed best-effort only when publication is confirmed
/// `ManifestPublication::NotPublished`; ambiguous failures and timeouts leave
/// every artifact untouched.
#[derive(Default, Clone)]
pub struct CommitArtifacts {
    pub data_fragments: Vec<Fragment>,
    pub target_bases: Option<Vec<TargetBaseInfo>>,
    pub blob_payloads: Option<BlobPayloadInventory>,
    pub minted_index_dirs: Vec<Path>,
    pub reclaim_minted_index_dirs: bool,
}

impl std::fmt::Debug for CommitArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommitArtifacts")
            .field("data_fragments", &self.data_fragments.len())
            .field("target_bases", &self.target_bases.as_ref().map(|b| b.len()))
            .field("has_blob_payloads", &self.blob_payloads.is_some())
            .field("minted_index_dirs", &self.minted_index_dirs)
            .field("reclaim_minted_index_dirs", &self.reclaim_minted_index_dirs)
            .finish()
    }
}

impl CommitArtifacts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_data_fragments(mut self, fragments: Vec<Fragment>) -> Self {
        self.data_fragments = fragments;
        self
    }

    pub fn with_target_bases(mut self, target_bases: Option<Vec<TargetBaseInfo>>) -> Self {
        self.target_bases = target_bases;
        self
    }

    pub fn with_blob_payloads(mut self, blob_payloads: Option<BlobPayloadInventory>) -> Self {
        self.blob_payloads = blob_payloads;
        self
    }

    pub fn with_minted_index_dirs(mut self, dirs: Vec<Path>) -> Self {
        self.minted_index_dirs = dirs;
        self
    }

    pub fn push_minted_index_dir(&mut self, dir: Path) {
        self.minted_index_dirs.push(dir);
    }

    pub fn with_reclaim_minted_index_dirs(mut self, reclaim: bool) -> Self {
        self.reclaim_minted_index_dirs = reclaim;
        self
    }

    pub fn is_empty(&self) -> bool {
        self.data_fragments.is_empty()
            && self.blob_payloads.is_none()
            && self.minted_index_dirs.is_empty()
            && !self.reclaim_minted_index_dirs
    }

    /// Best-effort deletion of all owned uncommitted artifacts.
    ///
    /// Callers must only invoke this before attempting publication or after
    /// publication is confirmed `ManifestPublication::NotPublished`.
    pub async fn reclaim(self, object_store: &ObjectStore, base_path: &Path) {
        if !self.data_fragments.is_empty() {
            cleanup_data_fragments(
                object_store,
                base_path,
                self.target_bases.as_deref(),
                &self.data_fragments,
            )
            .await;
        }
        if let Some(payloads) = self.blob_payloads {
            payloads.delete_all().await;
        }
        for directory in self.minted_index_dirs {
            if let Err(error) = object_store.remove_dir_all(directory.clone()).await
                && !error.is_not_found()
            {
                log::warn!("Failed to remove uncommitted index directory '{directory}': {error}");
            }
        }
    }
}

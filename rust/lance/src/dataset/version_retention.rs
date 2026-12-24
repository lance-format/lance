// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which versions of a dataset must survive, and which may be discarded.

pub use lance_table_runtime::version_retention::{ProtectedVersions, thin_to_one_per};
pub(super) use lance_table_runtime::version_retention::{
    RetentionTags, calculate_duration, check_cleanup_snapshot, cleanup_generation,
    ensure_storage_cleanup_supported, invalid_cleanup_snapshot, verify_cleanup_snapshot,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::Dataset;

    // Callers passed these to `resolve(&Dataset)`; this fails to compile if a
    // signature change rejects them.
    #[allow(dead_code)]
    async fn resolve_accepts_dataset_pointers(owned: &mut Dataset, shared: Arc<Dataset>) {
        let _ = ProtectedVersions::resolve(owned).await;
        let _ = ProtectedVersions::resolve(&shared).await;
    }
}

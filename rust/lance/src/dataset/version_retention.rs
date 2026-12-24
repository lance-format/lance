// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which versions of a dataset must survive, and which may be discarded.

pub(super) use lance_table_runtime::version_retention::RetentionTags;
pub use lance_table_runtime::version_retention::{ProtectedVersions, thin_to_one_per};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{Dataset, dataset::cleanup::CleanupPolicyBuilder};

    // Callers passed these where `&Dataset` was expected; this fails to compile if a
    // signature change rejects them.
    #[allow(dead_code)]
    async fn released_functions_accept_dataset_pointers(owned: &mut Dataset, shared: Arc<Dataset>) {
        let _ = ProtectedVersions::resolve(owned).await;
        let _ = ProtectedVersions::resolve(&shared).await;
        let _ = CleanupPolicyBuilder::default()
            .retain_n_versions(owned, 1)
            .await;
        let _ = CleanupPolicyBuilder::default()
            .retain_n_versions(&shared, 1)
            .await;
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_io::storage::{BackendWrapper, StorageBackend};
use lance_io::utils::testing::{DelayConfig, DelayedBackend};

#[derive(Debug, Clone, Default)]
pub struct ThrottledStoreWrapper {
    pub config: DelayConfig,
}

impl BackendWrapper for ThrottledStoreWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        let throttle_store = DelayedBackend::new(original, self.config);
        Arc::new(throttle_store)
    }
}

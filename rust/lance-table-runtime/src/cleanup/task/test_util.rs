// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Failure and race injection for cleanup tests.

use std::sync::Arc;

tokio::task_local! {
    pub static FAIL_CHILD_SPILL: Arc<tokio::sync::Notify>;
    pub static FULL_BLOB_CACHES: ();
    pub static FAIL_CHILD_PLAN: Arc<tokio::sync::Notify>;
}

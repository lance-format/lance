// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A task to clean up a lance dataset, removing files that are no longer
//! needed.
//!
//! Currently we try and be rather conservative about what we delete.
//!
//! The following types of files may be deleted by the cleanup function:
//!
//! * Old manifest files - If a manifest file is older than the threshold
//!   and is not the latest manifest then it will be deleted.
//! * Unreferenced data files - If a data file is not referenced by any
//!   fragment in a valid manifest file then it will be deleted.
//! * Unreferenced delete files - If a delete file is not referenced by
//!   any fragment in a valid manifest file then it will be deleted.
//! * Unreferenced transaction files - If a transaction file is not referenced
//!   by any valid manifest file then it will be deleted.
//! * Unreferenced index files - If an index file is not referenced by
//!   any valid manifest file then it will be deleted.
//! * Orphaned staging manifests - If a staging manifest is not recorded by
//!   the commit handler then it will be deleted after the unverified-file
//!   retention period.
//! * Local object-store staging files - Files ending in `#<digits>` left by
//!   interrupted writes are deleted after the unverified-file retention period.
//!
//! It is also difficult to distinguish between a data/tx/idx file which was
//! leftover from an abandoned transaction and a data file which is part
//! of an ongoing operation (both will look like unreferenced data files).
//!
//! If the file is referenced by at least one manifest (even if that manifest
//! is old and being deleted) then we assume it is not part of an ongoing
//! operation and can be safely deleted.
//!
//! If the data is not referenced by any manifest then we look at the age of
//! the file.  If the file is at least 7 days old then we assume it is probably
//! not part of any ongoing operation and we will delete it.
//!
//! Otherwise we will leave the file unless delete_unverified is set to true.
//! (which should only be done if the caller can guarantee there are no updates
//! happening at the same time)
//!
//! When a version policy expires a manifest that the listing shows was written
//! before that 7-day threshold, cleanup does not read it: every file it names is
//! older still, so the age rule already covers them. If copying or migrating a
//! manifest made it look older than a file it names, that file is kept until it
//! reaches the threshold itself.

#[doc(hidden)]
pub mod blob_protection;
/// Rules that expire and thin versions.
pub mod retention {
    #[allow(deprecated)]
    pub use lance_table::cleanup::retention::{
        CleanupPolicy, CleanupRule, RetentionPolicy, parse_cleanup_policy,
    };
}
mod task;

/// What the `Dataset`-level cleanup tests in `lance` check beyond the public API.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod internals {
    pub use super::task::*;
}

pub use blob_protection::{MemWalBlobProtection, MemWalBlobs};
pub use lance_table::cleanup::{CleanupFileKind, CleanupPolicy};
pub use retention::{CleanupRule, RetentionPolicy, parse_cleanup_policy};
pub use task::{
    CleanupCandidateFile, CleanupExplanation, CleanupOperation, CleanupPolicyBuilder,
    CleanupReferencedBranch, CleanupReport, Clock, InventoryEntry, InventoryStream,
    PayloadMergeConfig, RemovalStats, distributed,
};

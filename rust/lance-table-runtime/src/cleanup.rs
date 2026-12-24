// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Removal of files that no retained version references.

#[doc(hidden)]
pub mod blob_protection;

pub use blob_protection::{MemWalBlobProtection, MemWalBlobs};

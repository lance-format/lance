// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Prototype: Lance's own indices behind the pluggable index contract.
//!
//! ```
//! # use std::sync::Arc;
//! # fn example() -> lance_core::Result<()> {
//! use lance_index_api::IndexStorage;
//! use lance_index_plugins::{BTreePlugin, FtsPlugin, IvfRqPlugin, RTreePlugin};
//!
//! assert_eq!(BTreePlugin::default().descriptor().name, "BTree");
//! assert_eq!(FtsPlugin::default().descriptor().name, "Inverted");
//! assert_eq!(IvfRqPlugin::default().descriptor().name, "IVF_RQ");
//! assert_eq!(RTreePlugin::default().descriptor().name, "RTree");
//! # Ok(())
//! # }
//! # example().unwrap();
//! ```

mod btree;
mod fts;
mod ivf_rq;
mod lent;
mod rows;
mod rtree;
mod scalar;

pub use btree::BTreePlugin;
pub use fts::FtsPlugin;
pub use ivf_rq::IvfRqPlugin;
pub use rtree::RTreePlugin;

use lance_index_api::Error;

/// Lance's errors have no counterpart in the contract, so only their text crosses.
fn plugin_error(error: impl std::fmt::Display) -> Error {
    Error::Internal(error.to_string())
}

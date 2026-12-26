// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Directory-based Lance Namespace implementation.
//!
//! This module provides a directory-based implementation of the Lance namespace
//! that stores tables as Lance datasets in a filesystem directory structure.

pub mod manifest;
pub mod manifest_feature_flags;

mod builder;
mod index_params;
mod load;
mod marker;
mod namespace;
mod query;
mod resolve;
mod snapshot;
mod transactions;
mod versions;

pub use builder::DirectoryNamespaceBuilder;
pub(crate) use marker::{MarkerFileError, put_marker_file_atomic};

use lance::session::Session;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::sync::OnceCell;

use lance_core::{Error, Result};
use lance_namespace::LanceNamespace;

use crate::context::DynamicContextProvider;
use crate::credentials::CredentialVendor;

/// Thread-safe metrics tracker for namespace operations.
///
/// Tracks the count of each API operation when `ops_metrics_enabled` is true.
/// Use `retrieve()` to get a snapshot of all operation counts.
#[derive(Debug, Default)]
pub struct OpsMetrics {
    counters: Mutex<HashMap<String, u64>>,
}

impl OpsMetrics {
    /// Increment the counter for an operation.
    pub fn increment(&self, operation: &str) {
        if let Ok(mut counters) = self.counters.lock() {
            *counters.entry(operation.to_string()).or_insert(0) += 1;
        }
    }

    /// Get a snapshot of all operation counts.
    pub fn retrieve(&self) -> HashMap<String, u64> {
        self.counters.lock().map(|c| c.clone()).unwrap_or_default()
    }

    /// Reset all counters to zero.
    pub fn reset(&self) {
        if let Ok(mut counters) = self.counters.lock() {
            counters.clear();
        }
    }
}

/// Build SQL expression list for the add_columns operation.
/// Returns an explicit error when the expression is missing, instead of silently using an empty string.
pub(crate) fn build_sql_expressions(
    new_columns: &[lance_namespace::models::AddColumnsEntry],
) -> Result<Vec<(String, String)>> {
    new_columns
        .iter()
        .map(|col| {
            // expression is Option<Option<String>>: outer Option means whether the
            // field is present, inner Option means whether the value is JSON null.
            let expression = col.expression.clone().and_then(|opt| opt).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Expression is required for new column '{}'",
                    col.name
                ))
            })?;
            Ok((col.name.clone(), expression))
        })
        .collect()
}

/// Build column alteration list for the alter_columns operation.
/// Returns an explicit error when data_type conversion fails, instead of silently ignoring it.
pub(crate) fn build_column_alterations(
    alterations: &[lance_namespace::models::AlterColumnsEntry],
) -> Result<Vec<lance::dataset::ColumnAlteration>> {
    alterations
        .iter()
        .map(|entry| {
            let mut alteration = lance::dataset::ColumnAlteration::new(entry.path.clone());
            // rename is Option<Option<String>>: flatten to get the actual rename value.
            if let Some(Some(rename)) = &entry.rename {
                alteration = alteration.rename(rename.clone());
            }
            // nullable is Option<Option<bool>>: flatten to get the actual nullable value.
            if let Some(Some(nullable)) = entry.nullable {
                alteration = alteration.set_nullable(nullable);
            }
            // data_type is Option<serde_json::Value>: only process when present and not null.
            if let Some(data_type) = &entry.data_type
                && !data_type.is_null()
            {
                // The spec's form is a type object. A bare string is only its type name.
                let json_type = match data_type.as_str() {
                    Some(type_name) => {
                        lance_namespace::models::JsonArrowDataType::new(type_name.to_string())
                    }
                    None => serde_json::from_value(data_type.clone()).map_err(|e| {
                        Error::invalid_input(format!(
                            "data_type for column '{}' must be a JSON Arrow data type, got {}: {}",
                            entry.path, data_type, e
                        ))
                    })?,
                };
                let dt =
                    lance_namespace::schema::convert_json_arrow_type(&json_type).map_err(|e| {
                        Error::invalid_input(format!(
                            "Failed to parse data_type {} for column '{}': {}",
                            data_type, entry.path, e
                        ))
                    })?;
                alteration = alteration.cast_to(dt);
            }
            Ok(alteration)
        })
        .collect()
}

/// Result of checking table status atomically.
///
/// This struct captures the state of a table directory in a single snapshot,
/// avoiding race conditions between checking existence and other status flags.
pub(crate) struct TableStatus {
    /// Whether the table directory exists (has any files)
    pub(crate) exists: bool,
    /// Effective deregistered state: true when a `.lance-deregistered` marker
    /// file exists and, in manifest modes, no own-path manifest row overrides it.
    pub(crate) is_deregistered: bool,
    /// Whether the table has a `.lance-reserved` marker file (declared but not written)
    pub(crate) has_reserved_file: bool,
}

/// How a [`DirectoryNamespace`] discovers tables for reads.
///
/// The builder keeps its three compatibility flags, but their supported
/// combinations collapse into these modes. Migration only applies when both
/// manifest and directory listing are enabled and is ignored otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableDiscoveryMode {
    /// Neither source is enabled. Reads find no tables, while writes still
    /// target the directory because manifest writes are disabled.
    NoDiscovery,
    /// Directory listing is the only read source.
    DirectoryOnly,
    /// The manifest is the only read source.
    ManifestOnly,
    /// Both are enabled without migration: root tables use directory listing,
    /// while child namespaces use the manifest.
    DirectoryFirst,
    /// Both are enabled with migration: root tables probe the manifest first
    /// and fall back to directory listing, and root listings merge both.
    ManifestFirst,
}

impl TableDiscoveryMode {
    fn from_flags(
        manifest_enabled: bool,
        dir_listing_enabled: bool,
        migration_enabled: bool,
    ) -> Self {
        match (manifest_enabled, dir_listing_enabled, migration_enabled) {
            (false, false, _) => Self::NoDiscovery,
            (false, true, _) => Self::DirectoryOnly,
            (true, false, _) => Self::ManifestOnly,
            (true, true, false) => Self::DirectoryFirst,
            (true, true, true) => Self::ManifestFirst,
        }
    }

    fn has_manifest(self) -> bool {
        matches!(
            self,
            Self::ManifestOnly | Self::DirectoryFirst | Self::ManifestFirst
        )
    }

    fn has_directory_listing(self) -> bool {
        matches!(
            self,
            Self::DirectoryOnly | Self::DirectoryFirst | Self::ManifestFirst
        )
    }

    fn uses_manifest_for_root(self) -> bool {
        matches!(self, Self::ManifestOnly | Self::ManifestFirst)
    }

    fn merges_manifest_listing(self) -> bool {
        matches!(self, Self::ManifestFirst)
    }
}

/// Directory-based implementation of Lance Namespace.
///
/// This implementation stores tables as Lance datasets in a directory structure.
/// It supports local filesystems and cloud storage backends through Lance's object store.
///
/// ## Manifest-based Listing
///
/// When `manifest_enabled=true`, the namespace uses a special `__manifest` Lance table to track tables
/// instead of scanning the filesystem. This provides:
/// - Better performance for listing operations
/// - Ability to track table metadata
/// - Foundation for future features like namespaces and table renaming
///
/// When both `manifest_enabled` and `dir_listing_enabled` are set, root-level tables are
/// discovered through directory listing. Child namespaces always use the manifest. Set
/// `dir_listing_to_manifest_migration_enabled=true` to make the manifest authoritative for
/// root-level tables while directory listing supplies tables that have not been migrated yet.
///
/// A deregistered root table stays hidden and keeps its data. Creating or declaring
/// the same name returns `TableAlreadyExists`. Register it at its own location to
/// restore it.
///
/// ## Credential Vending
///
/// When credential vendor properties are configured, `describe_table` will vend temporary
/// credentials based on the table location URI. The vendor type is auto-selected:
/// - `s3://` locations use AWS STS AssumeRole
/// - `gs://` locations use GCP OAuth2 tokens
/// - `az://` locations use Azure SAS tokens
pub struct DirectoryNamespace {
    /// The root the returned locations are built from: the root as given, or for
    /// a relative or `~` root, the absolute path it resolved to at build time.
    root: String,
    /// `root` resolved once at build time; the store, the catalog and the tables are
    /// opened from it.
    resolved_root: String,
    storage_options: Option<HashMap<String, String>>,
    session: Option<Arc<Session>>,
    storage: Arc<Storage>,
    base_path: Path,
    manifest_ns: OnceCell<Arc<manifest::ManifestNamespace>>,
    write_manifest_ns: OnceCell<Arc<manifest::ManifestNamespace>>,
    table_discovery_mode: TableDiscoveryMode,
    inline_optimization_enabled: bool,
    commit_retries: Option<u32>,
    /// When true, `describe_table` returns `managed_versioning: true` to indicate
    /// commits should go through namespace table version APIs.
    table_version_tracking_enabled: bool,
    /// Credential vendor created once during initialization.
    /// Used to vend temporary credentials for table access.
    credential_vendor: Option<Arc<dyn CredentialVendor>>,
    /// Retained for the lifetime of the namespace. DirectoryNamespace does not
    /// call the provider, but dropping it earlier would release resources owned
    /// by it, such as a Python object or Java global reference.
    _context_provider: Option<Arc<dyn DynamicContextProvider>>,
    /// When true, returns input storage options in responses when no credential vendor is configured.
    vend_input_storage_options: bool,
    /// Refresh interval in milliseconds for vended input storage options.
    /// When set, expires_at_millis is added to storage options.
    vend_input_storage_options_refresh_interval_millis: Option<u64>,
    /// Operation metrics tracker, created when ops_metrics_enabled is true.
    ops_metrics: Option<Arc<OpsMetrics>>,
}

impl std::fmt::Debug for DirectoryNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.namespace_id())
    }
}

impl std::fmt::Display for DirectoryNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.namespace_id())
    }
}

impl DirectoryNamespace {
    /// Retrieve a snapshot of operation metrics.
    ///
    /// Returns a HashMap where keys are operation names (e.g., "list_tables", "describe_table")
    /// and values are the number of times each operation was called.
    ///
    /// Returns an empty HashMap if `ops_metrics_enabled` was false when building the namespace.
    pub fn retrieve_ops_metrics(&self) -> HashMap<String, u64> {
        self.ops_metrics
            .as_ref()
            .map(|m| m.retrieve())
            .unwrap_or_default()
    }

    /// Reset all operation metrics counters to zero.
    ///
    /// Does nothing if `ops_metrics_enabled` was false when building the namespace.
    pub fn reset_ops_metrics(&self) {
        if let Some(ref metrics) = self.ops_metrics {
            metrics.reset();
        }
    }

    /// Increment the counter for an operation.
    fn record_op(&self, operation: &str) {
        if let Some(ref metrics) = self.ops_metrics {
            metrics.increment(operation);
        }
    }
}

#[cfg(test)]
mod tests;

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use dashmap::{DashMap, DashSet};
use datafusion::catalog::SchemaProvider;
use datafusion::datasource::TableProvider;
use datafusion::error::Result;
use lance_derive::async_trait;

use crate::error::to_datafusion_error;
use crate::namespace_level::NamespaceLevel;
use lance::datafusion::LanceTableProvider;
use lance_namespace::error::NamespaceError;

/// A dynamic [`SchemaProvider`] backed directly by a [`NamespaceLevel`].
///
/// Exposes Lance tables in the namespace as [`LanceTableProvider`] instances,
/// loaded on demand and cached by table name.
#[derive(Debug, Clone)]
pub struct LanceSchemaProvider {
    ns_level: NamespaceLevel,
    /// Names of the tables in the namespace when this provider was created,
    /// plus every table loaded since.
    ///
    /// Note: like the catalogs' schema lists, this may become stale over time.
    /// A table created later is still loaded on demand by [`Self::table`].
    /// Listing tables is optional for a namespace: when it is not supported,
    /// this starts empty and tables are still read by name.
    table_names: DashSet<String>,
    tables: DashMap<String, Arc<LanceTableProvider>>,
}

impl LanceSchemaProvider {
    pub async fn try_new(namespace: NamespaceLevel) -> Result<Self> {
        let table_names = match namespace.tables().await {
            Ok(names) => names.into_iter().collect(),
            Err(error) if is_not_supported(&error) => DashSet::new(),
            Err(error) => return Err(to_datafusion_error(error)),
        };
        Ok(Self {
            ns_level: namespace,
            table_names,
            tables: DashMap::new(),
        })
    }

    async fn load_and_cache_table(
        &self,
        table_name: &str,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        let dataset = match self.ns_level.load_dataset(table_name).await {
            Ok(dataset) => dataset,
            // DataFusion asks the schema about every relation name in a query,
            // table functions included, and expects `None` for a missing table.
            Err(error) if is_table_not_found(&error) => return Ok(None),
            Err(error) => return Err(to_datafusion_error(error)),
        };
        let dataset = Arc::new(dataset);
        let table_provider = Arc::new(LanceTableProvider::new(dataset, false, false));
        self.table_names.insert(table_name.to_string());
        self.tables
            .insert(table_name.to_string(), Arc::clone(&table_provider));
        Ok(Some(table_provider as Arc<dyn TableProvider>))
    }
}

/// Whether `error` reports an operation the namespace does not implement.
fn is_not_supported(error: &lance::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = source {
        if let Some(lance::Error::NotSupported { .. }) = error.downcast_ref::<lance::Error>() {
            return true;
        }
        if let Some(NamespaceError::Unsupported { .. }) = error.downcast_ref::<NamespaceError>() {
            return true;
        }
        source = error.source();
    }
    false
}

/// Whether `error` is the namespace reporting that the table does not exist.
fn is_table_not_found(error: &lance::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = source {
        if let Some(error) = error.downcast_ref::<NamespaceError>() {
            return matches!(error, NamespaceError::TableNotFound { .. });
        }
        source = error.source();
    }
    false
}

#[async_trait]
impl SchemaProvider for LanceSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.table_names
            .iter()
            .map(|name| name.key().clone())
            .collect()
    }

    async fn table(&self, table_name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        // Only the handle leaves the map here. Checking the version is a remote
        // read and reloading takes the map's write lock, so the read guard must
        // not be held across either.
        let cached = self
            .tables
            .get(table_name)
            .map(|existing| Arc::clone(existing.value()));
        let Some(existing) = cached else {
            return self.load_and_cache_table(table_name).await;
        };
        let ds = existing.dataset();
        let latest = ds.latest_version_id().await.map_err(to_datafusion_error)?;
        if latest == ds.version().version {
            return Ok(Some(existing as Arc<dyn TableProvider>));
        }
        // The cached provider fell behind: replace it.
        self.tables.remove(table_name);
        self.load_and_cache_table(table_name).await
    }

    fn table_exist(&self, name: &str) -> bool {
        self.table_names.contains(name)
    }
}

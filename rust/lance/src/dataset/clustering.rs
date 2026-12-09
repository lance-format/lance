// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use lance_table::format::clustering::{
    ENFORCED_CLUSTERING_KEY, IDENTITY_CLUSTERING_CONFIG_KEY, IdentityClusteringProvider,
};

use super::transaction::{Operation, Transaction, UpdateMap, UpdateMapEntry};
use super::{CommitBuilder, Dataset};
use crate::Result;

impl Dataset {
    /// Enable enforced identity clustering on an empty V2 dataset.
    ///
    /// Every row in a committed fragment must share a single non-null value of
    /// the bound top-level key column (`Utf8`, `Int32`, or `Int64`). `routes`
    /// optionally maps canonical key strings to distinct registered non-zero
    /// base IDs; pass an empty map with `allow_unrouted_values = true` for pure
    /// logical clustering on primary storage.
    ///
    /// ```
    /// use std::collections::BTreeMap;
    /// use lance::{Dataset, Result};
    ///
    /// # async fn configure(dataset: &mut Dataset, collection_field_id: i32) -> Result<()> {
    /// dataset
    ///     .enable_identity_clustering(
    ///         collection_field_id,
    ///         BTreeMap::from([("manuals".into(), 1), ("tickets".into(), 2)]),
    ///         false,
    ///     )
    ///     .await?;
    /// # Ok(()) }
    /// ```
    pub async fn enable_identity_clustering(
        &mut self,
        field_id: i32,
        routes: BTreeMap<String, u32>,
        allow_unrouted_values: bool,
    ) -> Result<()> {
        let manifest = self.manifest();
        let (definition, config) = IdentityClusteringProvider::prepare_registration(
            manifest,
            field_id,
            routes,
            allow_unrouted_values,
        )?;
        let mut definitions = manifest.clustering.clone();
        let active_ids = format!("[{}]", definition.id);
        definitions.push(definition);
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(UpdateMap {
                update_entries: vec![
                    UpdateMapEntry::from((ENFORCED_CLUSTERING_KEY.to_string(), Some(active_ids))),
                    UpdateMapEntry::from((
                        IDENTITY_CLUSTERING_CONFIG_KEY.to_string(),
                        Some(config),
                    )),
                ],
                replace: false,
            }),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        *self = CommitBuilder::new(Arc::new(self.clone()))
            .with_clustering_definitions(definitions)
            .execute(transaction)
            .await?;
        Ok(())
    }

    /// Monotonically add new `(canonical_key -> registered base_id)` routes to
    /// an active enforced identity clustering configuration.
    ///
    /// Existing routes and the active clustering definition stay immutable.
    ///
    /// ```
    /// use std::collections::BTreeMap;
    /// use lance::{Dataset, Result};
    ///
    /// # async fn extend(dataset: &mut Dataset) -> Result<()> {
    /// dataset
    ///     .add_identity_clustering_routes(BTreeMap::from([("faqs".into(), 3)]))
    ///     .await?;
    /// # Ok(()) }
    /// ```
    pub async fn add_identity_clustering_routes(
        &mut self,
        new_routes: BTreeMap<String, u32>,
    ) -> Result<()> {
        let manifest = self.manifest();
        let updated = IdentityClusteringProvider::prepare_route_additions(manifest, new_routes)?;
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(UpdateMap {
                update_entries: vec![UpdateMapEntry::from((
                    IDENTITY_CLUSTERING_CONFIG_KEY.to_string(),
                    Some(updated),
                ))],
                replace: false,
            }),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        *self = CommitBuilder::new(Arc::new(self.clone()))
            .execute(transaction)
            .await?;
        Ok(())
    }
}

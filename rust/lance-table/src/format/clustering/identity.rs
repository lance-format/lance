// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use arrow_schema::DataType;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Error as _, MapAccess, Visitor},
};

use crate::feature_flags::{FLAG_ENFORCED_CLUSTERING, FLAG_OBJECT_METADATA};

use crate::format::{ClusteringDefinition, Fragment, Manifest};

/// Table metadata key holding the JSON array of active enforced definition IDs.
pub const ENFORCED_CLUSTERING_KEY: &str = "lance.clustering.enforced";
/// Built-in clustering provider enforcing single-value fragments on one key column.
pub const IDENTITY_PROVIDER_NAME: &str = "lance.clustering.identity";
/// Table metadata key storing the active identity clustering definition ID and routes.
pub const IDENTITY_CLUSTERING_CONFIG_KEY: &str = "lance.clustering.identity";
/// Fragment metadata key storing a fragment's canonical identity key value.
pub const IDENTITY_VALUE_KEY: &str = "lance.clustering.identity.value";

/// Scalar column types supported by `lance.clustering.identity` version 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdentityKeyType {
    /// Non-null UTF-8 string ordered byte-wise.
    Utf8,
    /// Non-null signed 32-bit integer ordered numerically.
    Int32,
    /// Non-null signed 64-bit integer ordered numerically.
    Int64,
}

impl IdentityKeyType {
    /// Resolve a supported key type from an Arrow `DataType`.
    pub fn from_data_type(data_type: &DataType) -> Result<Self> {
        match data_type {
            DataType::Utf8 => Ok(Self::Utf8),
            DataType::Int32 => Ok(Self::Int32),
            DataType::Int64 => Ok(Self::Int64),
            other => Err(Error::invalid_input(format!(
                "Identity clustering key must be Utf8, Int32, or Int64, got {other}"
            ))),
        }
    }
}

/// Typed, canonically ordered key value for an identity-clustered fragment.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityKeyValue {
    /// UTF-8 key value.
    Utf8(String),
    /// Signed 32-bit integer key value.
    Int32(i32),
    /// Signed 64-bit integer key value.
    Int64(i64),
}

impl IdentityKeyValue {
    /// Parse a canonical string representation according to `key_type`.
    pub fn parse_canonical(key_type: IdentityKeyType, raw: &str) -> Result<Self> {
        match key_type {
            IdentityKeyType::Utf8 => Ok(Self::Utf8(raw.to_owned())),
            IdentityKeyType::Int32 => {
                let value: i32 = raw.parse().map_err(|_| {
                    Error::invalid_input(format!("Invalid Int32 identity clustering key '{raw}'"))
                })?;
                if value.to_string() != raw {
                    return Err(Error::invalid_input(format!(
                        "Int32 identity clustering key '{raw}' is not in canonical base-10 form '{}'",
                        value
                    )));
                }
                Ok(Self::Int32(value))
            }
            IdentityKeyType::Int64 => {
                let value: i64 = raw.parse().map_err(|_| {
                    Error::invalid_input(format!("Invalid Int64 identity clustering key '{raw}'"))
                })?;
                if value.to_string() != raw {
                    return Err(Error::invalid_input(format!(
                        "Int64 identity clustering key '{raw}' is not in canonical base-10 form '{}'",
                        value
                    )));
                }
                Ok(Self::Int64(value))
            }
        }
    }

    /// Encode the key value in canonical string form for manifest/fragment metadata.
    pub fn to_canonical_string(&self) -> String {
        match self {
            Self::Utf8(value) => value.clone(),
            Self::Int32(value) => value.to_string(),
            Self::Int64(value) => value.to_string(),
        }
    }

    /// Return the scalar type of this key value.
    pub fn key_type(&self) -> IdentityKeyType {
        match self {
            Self::Utf8(_) => IdentityKeyType::Utf8,
            Self::Int32(_) => IdentityKeyType::Int32,
            Self::Int64(_) => IdentityKeyType::Int64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct IdentityConfiguration {
    clustering_id: u32,
    #[serde(default, deserialize_with = "deserialize_routes")]
    routes: BTreeMap<String, u32>,
    #[serde(default)]
    allow_unrouted_values: bool,
}

fn deserialize_routes<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, u32>, D::Error>
where
    D: Deserializer<'de>,
{
    struct RouteVisitor;

    impl<'de> Visitor<'de> for RouteVisitor {
        type Value = BTreeMap<String, u32>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an object mapping identity keys to unique base IDs")
        }

        fn visit_map<M: MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<Self::Value, M::Error> {
            let mut routes = BTreeMap::new();
            while let Some((key, base)) = map.next_entry::<String, u32>()? {
                match routes.entry(key) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(base);
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        return Err(M::Error::custom(format!(
                            "duplicate identity clustering route for key '{}'",
                            entry.key()
                        )));
                    }
                }
            }
            Ok(routes)
        }
    }

    deserializer.deserialize_map(RouteVisitor)
}

fn active_definitions(manifest: &Manifest) -> Result<Vec<&ClusteringDefinition>> {
    let flags = manifest.writer_feature_flags;
    let required = FLAG_ENFORCED_CLUSTERING | FLAG_OBJECT_METADATA;
    let active = manifest.table_metadata.get(ENFORCED_CLUSTERING_KEY);
    if (flags | manifest.reader_feature_flags) & FLAG_ENFORCED_CLUSTERING == 0
        && active.is_none()
        && !manifest
            .table_metadata
            .contains_key(IDENTITY_CLUSTERING_CONFIG_KEY)
    {
        return Ok(Vec::new());
    }
    if flags & required != required || manifest.reader_feature_flags & FLAG_ENFORCED_CLUSTERING != 0
    {
        return Err(Error::invalid_input(
            "Enforced clustering requires both writer feature flags and no enforced reader bit",
        ));
    }
    let raw = active.ok_or_else(|| {
        Error::invalid_input(format!(
            "Missing {ENFORCED_CLUSTERING_KEY} active provider list"
        ))
    })?;
    let ids: Vec<u32> = serde_json::from_str(raw).map_err(|error| {
        Error::invalid_input(format!(
            "Invalid {ENFORCED_CLUSTERING_KEY} metadata: {error}"
        ))
    })?;
    if ids.is_empty() {
        return Err(Error::invalid_input(format!(
            "{ENFORCED_CLUSTERING_KEY} must list at least one active provider"
        )));
    }
    let mut seen = HashSet::with_capacity(ids.len());
    ids.into_iter()
        .map(|id| {
            if id == 0 || !seen.insert(id) || id > manifest.max_clustering_id {
                return Err(Error::invalid_input(format!(
                    "Invalid or duplicate active clustering definition ID {id}"
                )));
            }
            let mut matching = manifest
                .clustering
                .iter()
                .filter(|definition| definition.id == id);
            let definition = matching.next().ok_or_else(|| {
                Error::invalid_input(format!("Missing active clustering definition {id}"))
            })?;
            if matching.next().is_some() {
                return Err(Error::invalid_input(format!(
                    "Duplicate definition for active clustering ID {id}"
                )));
            }
            definition.validate()?;
            Ok(definition)
        })
        .collect()
}

/// An enforced identity clustering provider for a Lance table.
///
/// The key column is bound by immutable `field_id`. Every labelled fragment
/// guarantees that all of its physical rows share the recorded key value.
/// Physical storage routing (`routes`) is optional and orthogonal to per-column
/// file placement: individual `DataFile`s inside a fragment may reside in
/// different registered bases without invalidating the clustering guarantee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityClusteringProvider {
    config: IdentityConfiguration,
    field_id: i32,
    key_type: IdentityKeyType,
    routes: BTreeMap<IdentityKeyValue, u32>,
}

impl IdentityClusteringProvider {
    /// Prepare an identity clustering definition and serialized table metadata
    /// for an empty V2 dataset.
    ///
    /// ```
    /// # use std::collections::BTreeMap;
    /// # use lance_core::Result;
    /// # use lance_table::format::{Manifest, clustering::IdentityClusteringProvider};
    /// # fn configure(manifest: &Manifest, field_id: i32, base_id: u32) -> Result<()> {
    /// let (definition, config) = IdentityClusteringProvider::prepare_registration(
    ///     manifest,
    ///     field_id,
    ///     BTreeMap::from([("manuals".into(), base_id)]),
    ///     false,
    /// )?;
    /// # let _ = (definition, config);
    /// # Ok(()) }
    /// ```
    pub fn prepare_registration(
        manifest: &Manifest,
        field_id: i32,
        routes: BTreeMap<String, u32>,
        allow_unrouted_values: bool,
    ) -> Result<(ClusteringDefinition, String)> {
        if !manifest.fragments.is_empty() || Self::from_manifest_for_write(manifest)?.is_some() {
            return Err(Error::invalid_input(
                "Identity clustering can only be enabled once, on an empty dataset",
            ));
        }
        let clustering_id = manifest.max_clustering_id.checked_add(1).ok_or_else(|| {
            Error::invalid_input("The dataset has exhausted its clustering definition IDs")
        })?;
        let definition = ClusteringDefinition {
            id: clustering_id,
            columns: vec![field_id],
            provider: IDENTITY_PROVIDER_NAME.into(),
            version: 1,
        };
        let config = IdentityConfiguration {
            clustering_id,
            routes,
            allow_unrouted_values,
        };
        Self::validate(manifest, &definition, &config)?;
        Ok((definition, serde_json::to_string(&config)?))
    }

    /// Prepare an updated table metadata payload that monotonically adds new
    /// `(canonical_key -> registered base_id)` routes to an active provider.
    pub fn prepare_route_additions(
        manifest: &Manifest,
        new_routes: BTreeMap<String, u32>,
    ) -> Result<String> {
        let Some(current) = Self::from_manifest_for_write(manifest)? else {
            return Err(Error::invalid_input(
                "Cannot add identity clustering routes because identity clustering is not enabled",
            ));
        };
        if new_routes.is_empty() {
            return Err(Error::invalid_input(
                "Route additions must include at least one new route",
            ));
        }
        let mut merged_routes = current.config.routes.clone();
        for (raw_key, base_id) in new_routes {
            if let Some(existing) = merged_routes.get(&raw_key) {
                return Err(Error::invalid_input(format!(
                    "Identity clustering route for key '{raw_key}' is already bound to base ID {existing} and cannot be modified"
                )));
            }
            merged_routes.insert(raw_key, base_id);
        }
        let updated = IdentityConfiguration {
            clustering_id: current.config.clustering_id,
            routes: merged_routes,
            allow_unrouted_values: current.config.allow_unrouted_values,
        };
        let definition = manifest
            .clustering
            .iter()
            .find(|entry| entry.id == updated.clustering_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Missing identity clustering definition {}",
                    updated.clustering_id
                ))
            })?;
        Self::validate(manifest, definition, &updated)?;
        Ok(serde_json::to_string(&updated)?)
    }

    /// Resolve a verified identity v1 definition in a selected snapshot.
    ///
    /// Readers that cannot validate this metadata must keep its fragments.
    /// Unrelated active providers may coexist with an identity v1 definition.
    pub fn from_manifest(manifest: &Manifest) -> Result<Option<Self>> {
        let definitions = active_definitions(manifest)?;
        Self::from_active_definitions(manifest, &definitions)
    }

    /// Resolve the identity provider after requiring support for every active
    /// provider and version on a snapshot being mutated.
    pub fn from_manifest_for_write(manifest: &Manifest) -> Result<Option<Self>> {
        let definitions = active_definitions(manifest)?;
        for definition in &definitions {
            if definition.provider != IDENTITY_PROVIDER_NAME || definition.version != 1 {
                return Err(Error::not_supported(format!(
                    "Cannot write with active clustering provider {} version {}",
                    definition.provider, definition.version
                )));
            }
        }
        Self::from_active_definitions(manifest, &definitions)
    }

    fn from_active_definitions(
        manifest: &Manifest,
        definitions: &[&ClusteringDefinition],
    ) -> Result<Option<Self>> {
        let mut identity = definitions.iter().copied().filter(|definition| {
            definition.provider == IDENTITY_PROVIDER_NAME && definition.version == 1
        });
        let configuration = manifest.table_metadata.get(IDENTITY_CLUSTERING_CONFIG_KEY);
        let (definition, raw) = match (identity.next(), configuration) {
            (None, None) => return Ok(None),
            (Some(definition), Some(raw)) if identity.next().is_none() => (definition, raw),
            _ => {
                return Err(Error::invalid_input(
                    "Identity clustering requires exactly one matching active provider definition and configuration",
                ));
            }
        };
        if !raw.trim_start().starts_with('{') {
            return Err(Error::invalid_input(format!(
                "{IDENTITY_CLUSTERING_CONFIG_KEY} must be a JSON object"
            )));
        }
        let config: IdentityConfiguration = serde_json::from_str(raw).map_err(|error| {
            Error::invalid_input(format!(
                "Invalid {IDENTITY_CLUSTERING_CONFIG_KEY} metadata: {error}"
            ))
        })?;
        if config.clustering_id != definition.id {
            return Err(Error::invalid_input(format!(
                "Identity clustering configuration names ID {} instead of active definition {}",
                config.clustering_id, definition.id
            )));
        }
        let (field_id, key_type, routes) = Self::validate(manifest, definition, &config)?;
        Ok(Some(Self {
            config,
            field_id,
            key_type,
            routes,
        }))
    }

    fn validate(
        manifest: &Manifest,
        definition: &ClusteringDefinition,
        config: &IdentityConfiguration,
    ) -> Result<(i32, IdentityKeyType, BTreeMap<IdentityKeyValue, u32>)> {
        if definition.provider != IDENTITY_PROVIDER_NAME || definition.version != 1 {
            return Err(Error::not_supported(format!(
                "Unsupported identity clustering provider {} version {}",
                definition.provider, definition.version
            )));
        }
        let [field_id] = definition.columns.as_slice() else {
            return Err(Error::invalid_input(
                "Identity clustering requires exactly one key field ID",
            ));
        };
        if manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1 {
            return Err(Error::not_supported(
                "Identity clustering requires V2 data files",
            ));
        }
        let Some(field) = manifest
            .schema
            .fields
            .iter()
            .find(|field| field.id == *field_id)
        else {
            return Err(Error::invalid_input(format!(
                "Identity clustering key field ID {field_id} is not a top-level field in the schema"
            )));
        };
        if field.is_blob() {
            return Err(Error::invalid_input(format!(
                "Identity clustering key field '{}' (id {field_id}) cannot be a Blob column",
                field.name
            )));
        }
        let key_type = IdentityKeyType::from_data_type(&field.data_type())?;

        if config.routes.is_empty() && !config.allow_unrouted_values {
            return Err(Error::invalid_input(
                "Identity clustering requires either non-empty routes or allow_unrouted_values = true",
            ));
        }

        let mut parsed_routes = BTreeMap::new();
        let mut seen_bases = HashSet::with_capacity(config.routes.len());
        for (raw_key, &base_id) in &config.routes {
            let parsed_key = IdentityKeyValue::parse_canonical(key_type, raw_key)?;
            if base_id == 0 {
                return Err(Error::invalid_input(format!(
                    "Identity clustering route for key '{raw_key}' cannot use primary base ID 0; omit the route and set allow_unrouted_values = true instead"
                )));
            }
            if !manifest.base_paths.contains_key(&base_id) {
                return Err(Error::invalid_input(format!(
                    "Identity clustering route for key '{raw_key}' references unregistered base ID {base_id}"
                )));
            }
            if !seen_bases.insert(base_id) {
                return Err(Error::invalid_input(format!(
                    "Identity clustering routes cannot share base ID {base_id}"
                )));
            }
            if parsed_routes.insert(parsed_key, base_id).is_some() {
                return Err(Error::invalid_input(format!(
                    "Duplicate canonical identity clustering key '{raw_key}'"
                )));
            }
        }
        Ok((*field_id, key_type, parsed_routes))
    }

    /// Verify that `next` is a legal monotonic evolution of `previous`:
    /// `clustering_id`, `field_id`, `key_type`, `allow_unrouted_values`, and all
    /// previously bound routes must stay identical; only new routes may be added.
    pub fn validate_evolution(previous: &Self, next: &Self) -> Result<()> {
        if previous.config.clustering_id != next.config.clustering_id
            || previous.field_id != next.field_id
            || previous.key_type != next.key_type
            || previous.config.allow_unrouted_values != next.config.allow_unrouted_values
        {
            return Err(Error::invalid_input(
                "Active identity clustering definition, key field, and unrouted-value policy cannot change",
            ));
        }
        for (key, base_id) in &previous.config.routes {
            if next.config.routes.get(key) != Some(base_id) {
                return Err(Error::invalid_input(format!(
                    "Existing identity clustering route for key '{key}' (base ID {base_id}) cannot be modified or removed"
                )));
            }
        }
        Ok(())
    }

    /// The active clustering definition ID.
    pub fn clustering_id(&self) -> u32 {
        self.config.clustering_id
    }

    /// The bound top-level key field ID.
    pub fn field_id(&self) -> i32 {
        self.field_id
    }

    /// The key column's scalar type.
    pub fn key_type(&self) -> IdentityKeyType {
        self.key_type
    }

    /// Whether key values absent from `routes` are allowed (defaulting to primary storage).
    pub fn allow_unrouted_values(&self) -> bool {
        self.config.allow_unrouted_values
    }

    /// Parsed key-to-base-ID routing table.
    pub fn routes(&self) -> &BTreeMap<IdentityKeyValue, u32> {
        &self.routes
    }

    /// Raw canonical-string-to-base-ID routing table.
    pub fn raw_routes(&self) -> &BTreeMap<String, u32> {
        &self.config.routes
    }

    /// Resolve the default output base ID for `value`, or `None` for primary storage.
    pub fn route_for(&self, value: &IdentityKeyValue) -> Result<Option<u32>> {
        if value.key_type() != self.key_type {
            return Err(Error::invalid_input(format!(
                "Identity clustering key type mismatch: expected {:?}, got {:?}",
                self.key_type,
                value.key_type()
            )));
        }
        if let Some(&base_id) = self.routes.get(value) {
            return Ok(Some(base_id));
        }
        if self.config.allow_unrouted_values {
            return Ok(None);
        }
        Err(Error::invalid_input(format!(
            "Identity clustering value '{}' has no registered route and allow_unrouted_values is false",
            value.to_canonical_string()
        )))
    }

    /// Extract and validate the identity clustering key declared on `fragment`.
    ///
    /// Note: this intentionally does NOT require all `DataFile`s in `fragment` to
    /// share a single `base_id`, so per-column hot/cold placement remains valid.
    pub fn fragment_value(&self, fragment: &Fragment) -> Result<IdentityKeyValue> {
        if fragment.clustering_id != Some(self.config.clustering_id) {
            return Err(Error::invalid_input(format!(
                "Fragment {} must reference active identity clustering ID {}, got {:?}",
                fragment.id, self.config.clustering_id, fragment.clustering_id
            )));
        }
        let raw = fragment.metadata.get(IDENTITY_VALUE_KEY).ok_or_else(|| {
            Error::invalid_input(format!(
                "Fragment {} is missing required metadata entry '{IDENTITY_VALUE_KEY}'",
                fragment.id
            ))
        })?;
        let value = IdentityKeyValue::parse_canonical(self.key_type, raw)?;
        // Verify the value is permitted under the active routing policy.
        let _ = self.route_for(&value)?;
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use crate::format::BasePath;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::Schema;

    use super::*;
    use crate::format::{DataFile, DataStorageFormat};

    fn test_manifest(key_type: DataType) -> Manifest {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("doc_id", DataType::Int64, false),
            ArrowField::new("key", key_type, false),
            ArrowField::new("full_text", DataType::Utf8, true),
        ]);
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.base_paths.insert(
            1,
            BasePath::new(
                1,
                "file:///hot-manuals".into(),
                Some("manuals".into()),
                true,
            ),
        );
        manifest.base_paths.insert(
            2,
            BasePath::new(
                2,
                "file:///hot-tickets".into(),
                Some("tickets".into()),
                true,
            ),
        );
        manifest.base_paths.insert(
            3,
            BasePath::new(3, "file:///cold-archive".into(), Some("cold".into()), true),
        );
        manifest
    }

    #[test]
    fn test_utf8_registration_dynamic_routes_and_mixed_file_bases() {
        let mut manifest = test_manifest(DataType::Utf8);
        let key_field_id = manifest.schema.field("key").unwrap().id;
        let (def, config) = IdentityClusteringProvider::prepare_registration(
            &manifest,
            key_field_id,
            BTreeMap::from([("manuals".into(), 1)]),
            false,
        )
        .unwrap();
        manifest.clustering.push(def);
        manifest.max_clustering_id = 1;
        manifest.writer_feature_flags |= FLAG_OBJECT_METADATA | FLAG_ENFORCED_CLUSTERING;
        manifest
            .table_metadata
            .insert(ENFORCED_CLUSTERING_KEY.into(), "[1]".into());
        manifest
            .table_metadata
            .insert(IDENTITY_CLUSTERING_CONFIG_KEY.into(), config);

        let provider = IdentityClusteringProvider::from_manifest(&manifest)
            .unwrap()
            .unwrap();
        assert_eq!(provider.clustering_id(), 1);
        assert_eq!(provider.field_id(), key_field_id);
        assert_eq!(provider.key_type(), IdentityKeyType::Utf8);
        assert_eq!(
            provider
                .route_for(&IdentityKeyValue::Utf8("manuals".into()))
                .unwrap(),
            Some(1)
        );
        assert!(
            provider
                .route_for(&IdentityKeyValue::Utf8("tickets".into()))
                .is_err()
        );

        // Fragment with hot columns on base 1 and cold columns on base 3 is valid!
        let mut fragment = Fragment::new(0);
        fragment.clustering_id = Some(1);
        fragment
            .metadata
            .insert(IDENTITY_VALUE_KEY.into(), "manuals".into());
        fragment.files.push(DataFile::new(
            "hot.lance",
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_1,
            None,
            Some(1),
        ));
        fragment.files.push(DataFile::new(
            "cold.lance",
            vec![2],
            vec![0],
            ConcreteFileVersion::V2_1,
            None,
            Some(3),
        ));
        assert_eq!(
            provider.fragment_value(&fragment).unwrap(),
            IdentityKeyValue::Utf8("manuals".into())
        );

        // Monotonic route addition succeeds; modifying existing route fails.
        let updated = IdentityClusteringProvider::prepare_route_additions(
            &manifest,
            BTreeMap::from([("tickets".into(), 2)]),
        )
        .unwrap();
        let mut next_manifest = manifest.clone();
        next_manifest
            .table_metadata
            .insert(IDENTITY_CLUSTERING_CONFIG_KEY.into(), updated);
        let next_provider = IdentityClusteringProvider::from_manifest(&next_manifest)
            .unwrap()
            .unwrap();
        IdentityClusteringProvider::validate_evolution(&provider, &next_provider).unwrap();
        assert_eq!(
            next_provider
                .route_for(&IdentityKeyValue::Utf8("tickets".into()))
                .unwrap(),
            Some(2)
        );

        let err = IdentityClusteringProvider::prepare_route_additions(
            &manifest,
            BTreeMap::from([("manuals".into(), 2)]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("cannot be modified"), "{err}");
    }

    #[test]
    fn test_enforced_clustering_active_list_and_writer_support() {
        let mut manifest = test_manifest(DataType::Utf8);
        let field_id = manifest.schema.field("key").unwrap().id;
        let (identity, config) = IdentityClusteringProvider::prepare_registration(
            &manifest,
            field_id,
            BTreeMap::from([("manuals".into(), 1)]),
            false,
        )
        .unwrap();
        manifest.clustering.push(identity);
        manifest.clustering.push(ClusteringDefinition {
            id: 2,
            columns: vec![field_id],
            provider: "example.unrelated".into(),
            version: 1,
        });
        manifest.max_clustering_id = 2;
        manifest
            .table_metadata
            .insert(IDENTITY_CLUSTERING_CONFIG_KEY.into(), config);
        manifest
            .table_metadata
            .insert(ENFORCED_CLUSTERING_KEY.into(), "[1,2]".into());
        assert!(IdentityClusteringProvider::from_manifest(&manifest).is_err());
        manifest.writer_feature_flags |= FLAG_OBJECT_METADATA | FLAG_ENFORCED_CLUSTERING;
        assert!(
            IdentityClusteringProvider::from_manifest(&manifest)
                .unwrap()
                .is_some()
        );
        let error = IdentityClusteringProvider::from_manifest_for_write(&manifest).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("example.unrelated"));

        for invalid in ["[]", "[0,1]", "[1,1]", "[1,3]", "[2]"] {
            manifest
                .table_metadata
                .insert(ENFORCED_CLUSTERING_KEY.into(), invalid.into());
            let error = IdentityClusteringProvider::from_manifest(&manifest).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        }
        manifest
            .table_metadata
            .insert(ENFORCED_CLUSTERING_KEY.into(), "[1]".into());
        manifest.table_metadata.insert(
            IDENTITY_CLUSTERING_CONFIG_KEY.into(),
            r#"{"clustering_id":1,"routes":{"manuals":1,"manuals":2}}"#.into(),
        );
        let error = IdentityClusteringProvider::from_manifest_for_write(&manifest).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("duplicate identity clustering route")
        );
    }

    #[test]
    fn test_int64_logical_only_and_canonical_parsing() {
        let mut manifest = test_manifest(DataType::Int64);
        let key_field_id = manifest.schema.field("key").unwrap().id;
        // Empty routes allowed when allow_unrouted_values = true
        let (def, config) = IdentityClusteringProvider::prepare_registration(
            &manifest,
            key_field_id,
            BTreeMap::new(),
            true,
        )
        .unwrap();
        manifest.clustering.push(def);
        manifest.max_clustering_id = 1;
        manifest.writer_feature_flags |= FLAG_OBJECT_METADATA | FLAG_ENFORCED_CLUSTERING;
        manifest
            .table_metadata
            .insert(ENFORCED_CLUSTERING_KEY.into(), "[1]".into());
        manifest
            .table_metadata
            .insert(IDENTITY_CLUSTERING_CONFIG_KEY.into(), config);

        let provider = IdentityClusteringProvider::from_manifest(&manifest)
            .unwrap()
            .unwrap();
        assert_eq!(
            provider.route_for(&IdentityKeyValue::Int64(42)).unwrap(),
            None
        );
        assert_eq!(
            IdentityKeyValue::parse_canonical(IdentityKeyType::Int64, "-7").unwrap(),
            IdentityKeyValue::Int64(-7)
        );
        assert!(IdentityKeyValue::parse_canonical(IdentityKeyType::Int64, "+7").is_err());
        assert!(IdentityKeyValue::parse_canonical(IdentityKeyType::Int64, "07").is_err());
    }
}

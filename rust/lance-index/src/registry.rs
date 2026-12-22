// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex, OnceLock},
};

use lance_core::{Error, Result};
use lance_table::format::{
    IndexDetailsCapabilities, index_details_type_name, register_plugin_details_capabilities_lookup,
};
use prost::Name;

use crate::{
    pb, pbold,
    scalar::{
        BuiltinIndexType,
        bitmap::{BITMAP_ROW_ADDR_DOMAIN_VERSION, BitmapIndexPlugin},
        bloomfilter::BloomFilterIndexPlugin,
        btree::{BTREE_ROW_ADDR_DOMAIN_VERSION, BTreeIndexPlugin},
        fmindex::FMIndexPlugin,
        inverted::{INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedIndexPlugin},
        json::{JSON_ROW_ADDR_DOMAIN_VERSION, JsonIndexPlugin},
        label_list::{LABEL_LIST_ROW_ADDR_DOMAIN_VERSION, LabelListIndexPlugin},
        list_element::{LIST_ELEMENT_INDEX_VERSION, ListElementIndexPlugin},
        minhash_lsh::{MINHASH_LSH_INDEX_VERSION, MinHashLshIndexPlugin},
        ngram::{NGRAM_ROW_ADDR_DOMAIN_VERSION, NGramIndexPlugin},
        registry::ScalarIndexPlugin,
        zonemap::{ZoneMapIndexPlugin, ZoneMapIndexVersion},
    },
};

/// Scalar detail package emitted by Lance 0.36 before the messages moved back
/// to `lance.table` for forward compatibility.
const V036_SCALAR_DETAILS_PACKAGE: &str = "lance.index.pb";

struct BuiltinScalarIndex {
    plugin_name: &'static str,
    details_package: &'static str,
    details_name: &'static str,
    max_version: u32,
    capabilities: IndexDetailsCapabilities,
    install: fn(&mut IndexPluginRegistry),
}

impl BuiltinScalarIndex {
    const fn new<
        Details: prost::Message + prost::Name,
        Plugin: ScalarIndexPlugin + Default + 'static,
    >(
        plugin_name: &'static str,
        max_version: u32,
        row_address_version: Option<i32>,
        supports_eager_remap: bool,
    ) -> Self {
        Self {
            plugin_name,
            details_package: Details::PACKAGE,
            details_name: Details::NAME,
            max_version,
            capabilities: IndexDetailsCapabilities {
                row_address_version,
                supports_eager_remap,
            },
            install: |registry| registry.add_plugin::<Details, Plugin>(),
        }
    }
}

// Manifest inspection uses this metadata without constructing scalar plugins.
// The registry tests check it against with_builtin_plugins, including aliases.
const BUILTIN_SCALAR_INDICES: &[BuiltinScalarIndex] = &[
    BuiltinScalarIndex::new::<pbold::BTreeIndexDetails, BTreeIndexPlugin>(
        "btree",
        BTREE_ROW_ADDR_DOMAIN_VERSION,
        Some(BTREE_ROW_ADDR_DOMAIN_VERSION as i32),
        true,
    ),
    BuiltinScalarIndex::new::<pbold::BitmapIndexDetails, BitmapIndexPlugin>(
        "bitmap",
        BITMAP_ROW_ADDR_DOMAIN_VERSION,
        Some(BITMAP_ROW_ADDR_DOMAIN_VERSION as i32),
        true,
    ),
    BuiltinScalarIndex::new::<pbold::LabelListIndexDetails, LabelListIndexPlugin>(
        "labellist",
        LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
        Some(LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32),
        true,
    ),
    BuiltinScalarIndex::new::<pbold::NGramIndexDetails, NGramIndexPlugin>(
        "ngram",
        NGRAM_ROW_ADDR_DOMAIN_VERSION,
        Some(NGRAM_ROW_ADDR_DOMAIN_VERSION as i32),
        true,
    ),
    BuiltinScalarIndex::new::<pbold::ZoneMapIndexDetails, ZoneMapIndexPlugin>(
        "zonemap",
        ZoneMapIndexVersion::CURRENT as u32,
        Some(0),
        false,
    ),
    BuiltinScalarIndex::new::<pb::BloomFilterIndexDetails, BloomFilterIndexPlugin>(
        "bloomfilter",
        0,
        Some(0),
        false,
    ),
    BuiltinScalarIndex::new::<pbold::InvertedIndexDetails, InvertedIndexPlugin>(
        "inverted",
        INVERTED_ROW_ADDR_DOMAIN_VERSION,
        Some(INVERTED_ROW_ADDR_DOMAIN_VERSION as i32),
        true,
    ),
    BuiltinScalarIndex::new::<pb::JsonIndexDetails, JsonIndexPlugin>(
        "json",
        JSON_ROW_ADDR_DOMAIN_VERSION,
        Some(JSON_ROW_ADDR_DOMAIN_VERSION as i32),
        false,
    ),
    BuiltinScalarIndex::new::<pb::ListElementIndexDetails, ListElementIndexPlugin>(
        "listelement",
        LIST_ELEMENT_INDEX_VERSION,
        Some(0),
        true,
    ),
    BuiltinScalarIndex::new::<pb::FmIndexDetails, FMIndexPlugin>("fm", 10, Some(0), true),
    BuiltinScalarIndex::new::<pb::MinHashLshIndexDetails, MinHashLshIndexPlugin>(
        "minhashlsh",
        MINHASH_LSH_INDEX_VERSION,
        Some(MINHASH_LSH_INDEX_VERSION as i32),
        true,
    ),
];

struct PluginRegistration {
    name: String,
    details_type_name: String,
    install: fn(&mut IndexPluginRegistry),
}

#[derive(Default)]
struct PluginRegistrations {
    plugins: Vec<PluginRegistration>,
    is_frozen: bool,
    registry: Option<fn() -> &'static IndexPluginRegistry>,
}

impl PluginRegistrations {
    fn register<
        DetailsType: prost::Message + prost::Name,
        PluginType: ScalarIndexPlugin + Default + 'static,
    >(
        &mut self,
        builtins: &IndexPluginRegistry,
    ) -> Result<()> {
        if self.is_frozen {
            return Err(Error::invalid_input(
                "scalar index plugins must be registered before the first plugin registry is built",
            ));
        }
        let name = plugin_name_from_details_url(DetailsType::NAME);
        let details_type_name = DetailsType::full_name().to_ascii_lowercase();
        if name.is_empty() {
            return Err(Error::invalid_input(
                "scalar index plugin name must not be empty",
            ));
        }
        // `lance` installs this plugin from `lance-geo`, so it is not a builtin here, yet the
        // rest of Lance reads any details message of this name as the R-tree index.
        if name == BuiltinIndexType::RTree.as_str() {
            return Err(Error::invalid_input(format!(
                "scalar index plugin name '{name}' is reserved for Lance's R-tree index"
            )));
        }
        if builtins.plugins.contains_key(&name)
            || builtins.details_type_names.contains_key(&details_type_name)
            || self
                .plugins
                .iter()
                .any(|plugin| plugin.name == name || plugin.details_type_name == details_type_name)
        {
            return Err(Error::invalid_input(format!(
                "scalar index plugin '{name}' or details type '{}' is already registered",
                DetailsType::full_name()
            )));
        }
        self.plugins.push(PluginRegistration {
            name,
            details_type_name,
            install: |registry| registry.add_plugin::<DetailsType, PluginType>(),
        });
        Ok(())
    }

    fn freeze(&mut self) -> Self {
        self.is_frozen = true;
        Self {
            plugins: std::mem::take(&mut self.plugins),
            is_frozen: true,
            registry: self.registry,
        }
    }
}

static PLUGIN_REGISTRATIONS: Mutex<PluginRegistrations> = Mutex::new(PluginRegistrations {
    plugins: Vec::new(),
    is_frozen: false,
    registry: None,
});

fn frozen_registrations() -> &'static PluginRegistrations {
    static FROZEN: OnceLock<PluginRegistrations> = OnceLock::new();
    FROZEN.get_or_init(|| {
        PLUGIN_REGISTRATIONS
            .lock()
            .expect("scalar index plugin registration lock poisoned")
            .freeze()
    })
}

fn builtin_scalar_details_are_known(details_type_name: &str) -> bool {
    let Some((package, name)) = details_type_name.rsplit_once('.') else {
        return false;
    };
    BUILTIN_SCALAR_INDICES.iter().any(|index| {
        name.eq_ignore_ascii_case(index.details_name)
            && (package.eq_ignore_ascii_case(index.details_package)
                || (index.details_package == pbold::BTreeIndexDetails::PACKAGE
                    && package.eq_ignore_ascii_case(V036_SCALAR_DETAILS_PACKAGE)))
    })
}

/// Ensure `lance-table` can query capability metadata for built-in and
/// startup-registered plugins without duplicating plugin lists in `IndexDetailsType`.
#[doc(hidden)]
pub fn ensure_table_details_capabilities_registered() {
    register_plugin_details_capabilities_lookup(plugin_details_capabilities);
}

fn plugin_details_capabilities(type_url: &str) -> Option<IndexDetailsCapabilities> {
    let type_name = index_details_type_name(type_url)?;
    if let Some((package, name)) = type_name.rsplit_once('.')
        && let Some(builtin) = BUILTIN_SCALAR_INDICES.iter().find(|index| {
            name.eq_ignore_ascii_case(index.details_name)
                && (package.eq_ignore_ascii_case(index.details_package)
                    || (index.details_package == pbold::BTreeIndexDetails::PACKAGE
                        && package.eq_ignore_ascii_case(V036_SCALAR_DETAILS_PACKAGE)))
        })
    {
        return Some(builtin.capabilities);
    }
    let registrations = frozen_registrations();
    let plugin_reg = registrations
        .plugins
        .iter()
        .find(|plugin| type_name.eq_ignore_ascii_case(&plugin.details_type_name))?;
    let registry = registrations.registry?;
    let plugin = registry().get_plugin_by_name(&plugin_reg.name).ok()?;
    Some(IndexDetailsCapabilities {
        row_address_version: plugin
            .row_address_version()
            .and_then(|v| i32::try_from(v).ok()),
        supports_eager_remap: plugin.supports_eager_remap(),
    })
}

/// Check scalar reader availability without constructing a plugin registry.
#[doc(hidden)]
pub fn scalar_index_details_are_known(type_url: &str) -> bool {
    ensure_table_details_capabilities_registered();
    let Some(type_name) = index_details_type_name(type_url) else {
        return false;
    };
    // Scalar index metadata used to construct the registry on first access.
    // Keep registration frozen at that point without building any readers.
    let registrations = frozen_registrations();
    builtin_scalar_details_are_known(type_name)
        || registrations
            .plugins
            .iter()
            .any(|plugin| type_name.eq_ignore_ascii_case(&plugin.details_type_name))
}

fn builtin_scalar_index_version(plugin_name: &str) -> Option<u32> {
    let normalized = normalize_plugin_name(plugin_name);
    BUILTIN_SCALAR_INDICES
        .iter()
        .find(|index| index.plugin_name == normalized)
        .map(|index| index.max_version)
}

/// Maximum manifest version for a built-in or startup-registered plugin name.
#[doc(hidden)]
pub fn scalar_index_version(plugin_name: &str) -> Option<u32> {
    ensure_table_details_capabilities_registered();
    let normalized = normalize_plugin_name(plugin_name);
    let registrations = frozen_registrations();
    if let Some(version) = builtin_scalar_index_version(&normalized) {
        return Some(version);
    }
    registrations
        .plugins
        .iter()
        .find(|plugin| plugin.name == normalized)?;
    let registry = registrations.registry?;

    // Only an application that registers a plugin installs this callback.
    // Its version can depend on the completed registry, so call outside the
    // registration lock and after the plugin has been attached to the registry.
    registry()
        .get_plugin_by_name(&normalized)
        .ok()
        .map(|plugin| plugin.version())
}

fn default_registry() -> &'static IndexPluginRegistry {
    ensure_table_details_capabilities_registered();
    static REGISTRY: LazyLock<Arc<IndexPluginRegistry>> =
        LazyLock::new(IndexPluginRegistry::with_default_plugins);
    &REGISTRY
}

/// Register a statically linked scalar index plugin before using any datasets.
///
/// The details message determines the creation name, as in
/// [`IndexPluginRegistry::add_plugin`]. Every subsequently constructed default
/// registry includes the plugin. Registrations are frozen at the first scalar
/// index metadata lookup or when the first registry is built. Late registrations
/// and name or details-type collisions return an error. Register each plugin
/// once at process startup. The name
/// `rtree` is reserved for Lance's R-tree index, whether or not the application
/// links it.
///
/// A custom index must persist its details message in [`crate::scalar::CreatedIndex`]
/// so another process can select the registered reader. This registers Rust
/// implementations linked into the application, not dynamic libraries.
///
/// This is an unstable Rust extension interface: plugins must use the same
/// Lance version as the application. Each process must register its plugins;
/// registration is not persisted in the dataset. Parallel tests sharing a
/// process should use a shared `std::sync::LazyLock` to register all plugins
/// once, before any test constructs a default registry or uses a dataset.
/// Racing registry construction either includes the registration or rejects it
/// as late; it never silently omits a successful registration.
///
/// ```
/// # use lance_core::Result;
/// # use lance_index::scalar::registry::ScalarIndexPlugin;
/// # fn register<D, P>() -> Result<()>
/// # where D: prost::Message + prost::Name,
/// #       P: ScalarIndexPlugin + Default + 'static,
/// # {
/// lance_index::registry::register_scalar_index_plugin::<D, P>()?;
/// # Ok(())
/// # }
/// ```
pub fn register_scalar_index_plugin<
    DetailsType: prost::Message + prost::Name,
    PluginType: ScalarIndexPlugin + Default + 'static,
>() -> Result<()> {
    register_scalar_index_plugin_with_registry::<DetailsType, PluginType>(None)
}

/// Register a startup plugin for a caller that composes its own default registry.
#[doc(hidden)]
pub fn register_scalar_index_plugin_with_registry<
    DetailsType: prost::Message + prost::Name,
    PluginType: ScalarIndexPlugin + Default + 'static,
>(
    registry: Option<fn() -> &'static IndexPluginRegistry>,
) -> Result<()> {
    ensure_table_details_capabilities_registered();
    let builtins = IndexPluginRegistry::with_builtin_plugins();
    let mut registrations = PLUGIN_REGISTRATIONS
        .lock()
        .map_err(|_| Error::internal("scalar index plugin registration lock poisoned"))?;
    registrations.register::<DetailsType, PluginType>(&builtins)?;
    // Prefer the registry composed by the caller (for example, Lance with geo).
    // Save the factory only here so metadata readers do not link the registry.
    registrations.registry = registry
        .or(registrations.registry)
        .or(Some(default_registry));
    Ok(())
}

/// Derive the scalar index plugin name from a details type URL.
///
/// Takes the last `.`-separated segment, lowercases it, and strips any trailing
/// `"indexdetails"` suffix so the result matches the plugin name used in
/// [`IndexPluginRegistry`]. For example, `/lance.index.pb.ZoneMapIndexDetails`
/// yields `"zonemap"`.
pub fn plugin_name_from_details_url(type_url: &str) -> String {
    let segment = type_url.split('.').next_back().unwrap_or(type_url);
    let lower = segment.to_lowercase();
    lower
        .strip_suffix("indexdetails")
        .map(|s| s.to_string())
        .unwrap_or(lower)
}

/// Derive a human-readable index type name from a details type URL.
///
/// The display name is the final `.`-separated segment of the type URL with any
/// trailing `IndexDetails` removed. For example, `/lance.index.pb.VectorIndexDetails`
/// yields `Vector`. Used as a best-effort fallback when no plugin is registered
/// for the type URL, so the index type is never reported as opaque "Unknown"
/// while valid index details exist.
pub fn display_type_from_url(type_url: &str) -> &str {
    let segment = type_url.rsplit('.').next().unwrap_or(type_url);
    segment
        .strip_suffix("IndexDetails")
        .filter(|stripped| !stripped.is_empty())
        .unwrap_or(segment)
}

/// Normalize a scalar index plugin name for case-insensitive lookup.
pub fn normalize_plugin_name(name: &str) -> String {
    name.to_lowercase()
}

/// A registry of index plugins
pub struct IndexPluginRegistry {
    plugins: HashMap<String, Box<dyn ScalarIndexPlugin>>,
    details_type_names: HashMap<String, String>,
}

impl IndexPluginRegistry {
    fn normalize_plugin_name(name: &str) -> String {
        normalize_plugin_name(name)
    }

    fn get_plugin_name_from_details_name(&self, details_name: &str) -> String {
        plugin_name_from_details_url(details_name)
    }

    /// Adds a plugin to the registry, using the name of the details message to determine
    /// the plugin name.
    ///
    /// The plugin name will be the lowercased name of the details message with any trailing
    /// "indexdetails" removed.
    ///
    /// For example, if the details message is `BTreeIndexDetails`, the plugin name will be
    /// `btree`.
    pub fn add_plugin<
        DetailsType: prost::Message + prost::Name,
        PluginType: ScalarIndexPlugin + std::default::Default + 'static,
    >(
        &mut self,
    ) {
        let plugin_name = self.get_plugin_name_from_details_name(DetailsType::NAME);
        let canonical = DetailsType::full_name();
        self.details_type_names
            .insert(canonical.to_ascii_lowercase(), canonical);
        self.plugins
            .insert(plugin_name, Box::new(PluginType::default()));
    }

    fn add_details_type_alias<DetailsType: prost::Name>(&mut self, package: &str) {
        self.details_type_names.insert(
            format!("{}.{}", package, DetailsType::NAME).to_ascii_lowercase(),
            DetailsType::full_name(),
        );
    }

    /// Create a registry with builtin and startup-registered plugins.
    ///
    /// The first call freezes [`register_scalar_index_plugin`]. Later calls
    /// construct independent registries with the same registered plugin types.
    ///
    /// The R-tree plugin is not among the builtins: it lives in `lance-geo`, and
    /// `lance` adds it to the registry its datasets use. Add it to a registry of
    /// your own with [`Self::with_default_plugins_and`].
    pub fn with_default_plugins() -> Arc<Self> {
        Self::with_default_plugins_and(|_| {})
    }

    /// Create a registry with the default plugins and the ones `install` adds.
    ///
    /// This composes plugins from crates that depend on this one, as `lance`
    /// does for the R-tree plugin in `lance-geo`. Unlike
    /// [`register_scalar_index_plugin`], it works after the first registry was
    /// built and affects only the registry it returns. It freezes registration
    /// just as [`Self::with_default_plugins`] does.
    ///
    /// `install` runs after the startup-registered plugins. Give what it adds a
    /// name no other plugin uses: [`Self::add_plugin`] replaces a plugin of the
    /// same name but leaves the details type of the old one registered.
    ///
    /// This takes a closure because the finished registry is shared through
    /// [`ScalarIndexPlugin::attach_registry`]: plugins that wrap another index,
    /// like the JSON index, need to see what `install` added.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index::registry::IndexPluginRegistry;
    /// # use lance_index::scalar::registry::ScalarIndexPlugin;
    /// # fn build<D, P>() -> Arc<IndexPluginRegistry>
    /// # where D: prost::Message + prost::Name,
    /// #       P: ScalarIndexPlugin + Default + 'static,
    /// # {
    /// IndexPluginRegistry::with_default_plugins_and(|registry| {
    ///     registry.add_plugin::<D, P>();
    /// })
    /// # }
    /// ```
    pub fn with_default_plugins_and(install: impl FnOnce(&mut Self)) -> Arc<Self> {
        let mut registry = Self::with_builtin_plugins();
        // Freeze atomically with registration, but run plugin constructors
        // outside the lock so they cannot deadlock registration.
        for plugin in &frozen_registrations().plugins {
            (plugin.install)(&mut registry);
        }
        install(&mut registry);

        let registry = Arc::new(registry);
        for plugin in registry.plugins.values() {
            plugin.attach_registry(registry.clone());
        }
        registry
    }

    fn with_builtin_plugins() -> Self {
        ensure_table_details_capabilities_registered();
        let mut registry = Self {
            plugins: HashMap::new(),
            details_type_names: HashMap::new(),
        };
        for index in BUILTIN_SCALAR_INDICES {
            (index.install)(&mut registry);
        }

        // Lance 0.36 released these scalar detail messages in the index package.
        // Register only those historical identities, not arbitrary packages
        // carrying the same terminal message names.
        registry.add_details_type_alias::<pbold::BTreeIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);
        registry.add_details_type_alias::<pbold::BitmapIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);
        registry
            .add_details_type_alias::<pbold::LabelListIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);
        registry.add_details_type_alias::<pbold::NGramIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);
        registry.add_details_type_alias::<pbold::ZoneMapIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);
        registry.add_details_type_alias::<pbold::InvertedIndexDetails>(V036_SCALAR_DETAILS_PACKAGE);

        registry
    }

    /// Returns whether the complete protobuf type name in `details` belongs to
    /// a registered scalar index reader.
    ///
    /// Type URL authorities may vary, so matching uses the fully qualified
    /// message name after the final slash. The table format requires index type
    /// URL comparisons to be case-insensitive.
    pub fn supports_details(&self, details: &prost_types::Any) -> bool {
        self.canonical_details_type_name(&details.type_url)
            .is_some()
    }

    /// Return the canonical protobuf message name for a registered type URL.
    /// An authority or an explicitly registered alias does not change this identity.
    pub fn canonical_details_type_name(&self, type_url: &str) -> Option<&str> {
        let name = index_details_type_name(type_url)?;
        self.details_type_names
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    /// The names of the registered plugins, sorted.
    pub fn plugin_names(&self) -> Vec<&str> {
        let mut names = self
            .plugins
            .values()
            .map(|plugin| plugin.name())
            .collect::<Vec<_>>();
        names.sort_unstable();
        names
    }

    /// Iterate over all registered scalar index plugins.
    pub fn plugins(&self) -> impl Iterator<Item = &dyn ScalarIndexPlugin> {
        self.plugins.values().map(Box::as_ref)
    }

    /// Get an index plugin suitable for training an index with the given parameters
    pub fn get_plugin_by_name(&self, name: &str) -> Result<&dyn ScalarIndexPlugin> {
        let plugin_name = Self::normalize_plugin_name(name);
        self.plugins
            .get(&plugin_name)
            .map(|plugin| plugin.as_ref())
            .ok_or_else(|| {
                let hint = if plugin_name == BuiltinIndexType::RTree.as_str() {
                    ". The 'rtree' plugin lives in `lance-geo`: build `lance` with its `geo` \
                     feature, or add `lance_geo::rtree::RTreeIndexPlugin` through \
                     `IndexPluginRegistry::with_default_plugins_and` if you built this registry"
                } else {
                    ""
                };
                Error::invalid_input_source(
                    format!("No scalar index plugin found for name '{name}'{hint}").into(),
                )
            })
    }

    pub fn get_plugin_by_details(
        &self,
        details: &prost_types::Any,
    ) -> Result<&dyn ScalarIndexPlugin> {
        let details_name = details.type_url.split('.').next_back().unwrap();
        let plugin_name = self.get_plugin_name_from_details_name(details_name);
        self.get_plugin_by_name(&plugin_name)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Barrier;

    use arrow_schema::{DataType, Field};

    use super::*;

    #[derive(Clone, PartialEq, prost::Message)]
    struct ExampleIndexDetails {}

    impl prost::Name for ExampleIndexDetails {
        const NAME: &'static str = "ExampleIndexDetails";
        const PACKAGE: &'static str = "example.index";
    }

    #[derive(Clone, PartialEq, prost::Message)]
    struct ConflictingIndexDetails {}

    impl prost::Name for ConflictingIndexDetails {
        const NAME: &'static str = "EXAMPLEIndexDetails";
        const PACKAGE: &'static str = "another.index";
    }

    #[derive(Clone, PartialEq, prost::Message)]
    struct ForeignRTreeIndexDetails {}

    impl prost::Name for ForeignRTreeIndexDetails {
        const NAME: &'static str = "RTREEIndexDetails";
        const PACKAGE: &'static str = "another.index";
    }

    #[test]
    fn test_builtin_scalar_manifest_metadata_matches_registry() {
        let registry = IndexPluginRegistry::with_builtin_plugins();
        assert_eq!(BUILTIN_SCALAR_INDICES.len(), registry.plugins.len());
        for (name, plugin) in &registry.plugins {
            assert_eq!(
                builtin_scalar_index_version(name),
                Some(plugin.version()),
                "{name}"
            );
            let builtin = BUILTIN_SCALAR_INDICES
                .iter()
                .find(|entry| entry.plugin_name == name)
                .expect(name);
            assert_eq!(
                builtin.capabilities.row_address_version,
                plugin
                    .row_address_version()
                    .and_then(|v| i32::try_from(v).ok()),
                "{name} row_address_version"
            );
            assert_eq!(
                builtin.capabilities.supports_eager_remap,
                plugin.supports_eager_remap(),
                "{name} supports_eager_remap"
            );
        }

        let mut details_names = HashSet::new();
        for index in BUILTIN_SCALAR_INDICES {
            for package in [index.details_package, V036_SCALAR_DETAILS_PACKAGE] {
                let details_name = format!("{package}.{}", index.details_name);
                if builtin_scalar_details_are_known(&details_name) {
                    details_names.insert(details_name.to_ascii_lowercase());
                }
            }
        }
        assert_eq!(
            details_names,
            registry
                .details_type_names
                .keys()
                .cloned()
                .collect::<HashSet<_>>()
        );
    }

    #[test]
    fn test_external_registration_installs_name_and_details() {
        let mut registrations = PluginRegistrations::default();
        let mut registry = IndexPluginRegistry::with_builtin_plugins();
        registrations
            .register::<ExampleIndexDetails, ZoneMapIndexPlugin>(&registry)
            .unwrap();
        for plugin in registrations.freeze().plugins {
            (plugin.install)(&mut registry);
        }
        assert!(registry.get_plugin_by_name("EXAMPLE").is_ok());
        let details = prost_types::Any::from_msg(&ExampleIndexDetails {}).unwrap();
        assert!(registry.supports_details(&details));
        assert!(registry.get_plugin_by_details(&details).is_ok());
        assert!(registry.get_plugin_by_name("btree").is_ok());
        assert!(!registry.supports_details(&prost_types::Any {
            type_url: "/another.package.ExampleIndexDetails".to_string(),
            value: Vec::new(),
        }));
    }

    #[test]
    fn test_external_registration_rejects_collisions() {
        let mut registrations = PluginRegistrations::default();
        let builtins = IndexPluginRegistry::with_builtin_plugins();
        let err = registrations
            .register::<pbold::ZoneMapIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("already registered"));

        registrations
            .register::<ExampleIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap();
        let err = registrations
            .register::<ExampleIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("already registered"));
        let err = registrations
            .register::<ConflictingIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("already registered"));

        let err = registrations
            .register::<pb::RTreeIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("reserved"));
        let err = registrations
            .register::<ForeignRTreeIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("reserved"));
        assert_eq!(registrations.plugins.len(), 1);
    }

    #[test]
    fn test_with_default_plugins_and_adds_to_that_registry_only() {
        let registry = IndexPluginRegistry::with_default_plugins_and(|registry| {
            registry.add_plugin::<ExampleIndexDetails, ZoneMapIndexPlugin>();
        });
        let details = prost_types::Any::from_msg(&ExampleIndexDetails {}).unwrap();
        assert!(registry.get_plugin_by_name("example").is_ok());
        assert!(registry.supports_details(&details));
        assert!(registry.get_plugin_by_details(&details).is_ok());
        assert!(registry.get_plugin_by_name("btree").is_ok());

        let plain = IndexPluginRegistry::with_default_plugins();
        let err = plain.get_plugin_by_name("example").unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("No scalar index plugin found"));
        assert!(!plain.supports_details(&details));
    }

    #[test]
    fn test_with_default_plugins_and_reaches_wrapping_plugins() {
        let train_json_on_example = |registry: &IndexPluginRegistry| {
            registry
                .get_plugin_by_name("json")
                .unwrap()
                .basic_trainer()
                .unwrap()
                .new_training_request(
                    r#"{"target_index_type": "example", "path": "x"}"#,
                    &Field::new("value", DataType::LargeBinary, true),
                )
        };

        let plain = IndexPluginRegistry::with_default_plugins();
        let err = train_json_on_example(&plain).err().unwrap();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("No scalar index plugin found"));

        let registry = IndexPluginRegistry::with_default_plugins_and(|registry| {
            registry.add_plugin::<ExampleIndexDetails, ZoneMapIndexPlugin>();
        });
        assert!(train_json_on_example(&registry).is_ok());
    }

    #[test]
    fn test_missing_rtree_plugin_names_both_ways_to_get_it() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let err = registry.get_plugin_by_name("RTREE").unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        let message = err.to_string();
        for expected in ["`geo` feature", "with_default_plugins_and"] {
            assert!(
                message.contains(expected),
                "expected {expected} in: {message}"
            );
        }
    }

    #[test]
    fn test_registration_racing_freeze_is_included_or_rejected() {
        let registrations = Arc::new(Mutex::new(PluginRegistrations::default()));
        let barrier = Arc::new(Barrier::new(2));
        let register = std::thread::spawn({
            let registrations = registrations.clone();
            let barrier = barrier.clone();
            move || {
                let builtins = IndexPluginRegistry::with_builtin_plugins();
                barrier.wait();
                registrations
                    .lock()
                    .unwrap()
                    .register::<ExampleIndexDetails, ZoneMapIndexPlugin>(&builtins)
            }
        });
        barrier.wait();
        let plugins = registrations.lock().unwrap().freeze().plugins;
        let result = register.join().unwrap();
        assert_eq!(plugins.len(), usize::from(result.is_ok()));
        if let Err(err) = result {
            assert!(matches!(err, Error::InvalidInput { .. }));
            assert!(err.to_string().contains("before the first plugin registry"));
        }
    }

    #[test]
    fn test_external_registration_rejects_late_registration() {
        let mut registrations = PluginRegistrations::default();
        let builtins = IndexPluginRegistry::with_builtin_plugins();
        assert!(registrations.freeze().plugins.is_empty());
        let err = registrations
            .register::<ExampleIndexDetails, ZoneMapIndexPlugin>(&builtins)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("before the first plugin registry"));
        assert!(registrations.plugins.is_empty());
    }

    #[test]
    fn test_display_type_from_url() {
        assert_eq!(
            display_type_from_url("/lance.index.pb.VectorIndexDetails"),
            "Vector"
        );
        assert_eq!(display_type_from_url("BTreeIndexDetails"), "BTree");
        // Segment without the IndexDetails suffix is returned verbatim.
        assert_eq!(
            display_type_from_url("/lance.pb.SomethingElse"),
            "SomethingElse"
        );
        // A bare "IndexDetails" segment has nothing left after stripping, so it
        // is returned as-is rather than an empty string.
        assert_eq!(display_type_from_url("IndexDetails"), "IndexDetails");
        assert_eq!(display_type_from_url(""), "");
    }

    #[test]
    fn test_get_plugin_by_name_accepts_case_insensitive_builtin_names() {
        let registry = IndexPluginRegistry::with_default_plugins();

        for (requested_name, expected_name) in [
            ("BTREE", "BTree"),
            ("Bitmap", "Bitmap"),
            ("INVERTED", "Inverted"),
            ("NGRAM", "NGram"),
            ("ZONEMAP", "ZoneMap"),
            ("BLOOMFILTER", "BloomFilter"),
            ("FM", "Fm"),
            ("JSON", "Json"),
            ("MINHASHLSH", "MinHashLsh"),
        ] {
            let plugin = registry.get_plugin_by_name(requested_name).unwrap();
            assert_eq!(plugin.name(), expected_name);
        }
    }

    #[test]
    fn test_supports_details_matches_complete_type_name_case_insensitively() {
        let registry = IndexPluginRegistry::with_default_plugins();

        for type_url in [
            "/lance.table.BTreeIndexDetails",
            "type.googleapis.com/LANCE.TABLE.BTREEINDEXDETAILS",
            "/lance.index.pb.BTreeIndexDetails",
            "/lance.index.pb.BitmapIndexDetails",
            "/lance.index.pb.LabelListIndexDetails",
            "/lance.index.pb.NGramIndexDetails",
            "/lance.index.pb.ZoneMapIndexDetails",
            "/lance.index.pb.InvertedIndexDetails",
        ] {
            assert!(registry.supports_details(&prost_types::Any {
                type_url: type_url.to_string(),
                value: Vec::new(),
            }));
        }

        for type_url in [
            "type.googleapis.com/example.BTreeIndexDetails",
            "BTreeIndexDetails",
            "/.lance.table.BTreeIndexDetails",
        ] {
            assert!(!registry.supports_details(&prost_types::Any {
                type_url: type_url.to_string(),
                value: Vec::new(),
            }));
        }
    }

    #[test]
    fn test_plugin_details_capabilities_bridge_serves_builtins_from_lance_index() {
        ensure_table_details_capabilities_registered();
        let btree_caps = plugin_details_capabilities("/lance.table.BTreeIndexDetails").unwrap();
        assert_eq!(
            btree_caps.row_address_version,
            Some(BTREE_ROW_ADDR_DOMAIN_VERSION as i32)
        );
        assert!(btree_caps.supports_eager_remap);
        assert!(plugin_details_capabilities("/example.UnknownIndexDetails").is_none());
    }

    #[test]
    fn test_custom_plugin_with_underscore_remains_reachable() {
        #[derive(Clone, PartialEq, prost::Message)]
        struct CustomDetails {}
        impl prost::Name for CustomDetails {
            const NAME: &'static str = "Foo_BarIndexDetails";
            const PACKAGE: &'static str = "example.index";
        }

        let registry = IndexPluginRegistry::with_default_plugins_and(|registry| {
            registry.add_plugin::<CustomDetails, BTreeIndexPlugin>();
        });
        let details = prost_types::Any::from_msg(&CustomDetails {}).unwrap();
        assert!(registry.supports_details(&details));
        assert!(registry.get_plugin_by_name("foo_bar").is_ok());
        assert!(registry.get_plugin_by_details(&details).is_ok());
    }
}

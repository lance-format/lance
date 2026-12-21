// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_io::object_store::ObjectStore;
use object_store::path::Path;

use super::{ManifestLocation, ManifestNamingScheme, write_version_hint};

/// The final destination of an object-store commit, even when the writer
/// stages the manifest elsewhere first.
pub(super) struct ManifestTarget<'a> {
    pub(super) object_store: &'a ObjectStore,
    base_path: &'a Path,
    version: u64,
    naming_scheme: ManifestNamingScheme,
    pub(super) path: Path,
}

impl<'a> ManifestTarget<'a> {
    pub(super) fn new(
        object_store: &'a ObjectStore,
        base_path: &'a Path,
        version: u64,
        naming_scheme: ManifestNamingScheme,
    ) -> Self {
        Self {
            object_store,
            base_path,
            version,
            naming_scheme,
            path: naming_scheme.manifest_path(base_path, version),
        }
    }

    /// Only advance the hint after the handler has published the final object.
    pub(super) async fn finish(self, size: usize, e_tag: Option<String>) -> ManifestLocation {
        write_version_hint(self.object_store, self.base_path, self.version).await;
        ManifestLocation {
            version: self.version,
            path: self.path,
            size: Some(size as u64),
            naming_scheme: self.naming_scheme,
            e_tag,
            identity: None,
            last_modified: None,
        }
    }
}

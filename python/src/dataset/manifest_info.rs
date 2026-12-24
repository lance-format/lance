// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Structured manifest fields exposed to Python.

use lance_table::format::{Manifest, WriterVersion};
use pyo3::prelude::*;

/// Writer library that produced a manifest.
///
/// `None` on [`ManifestInfo::writer_version`] means the manifest was written
/// before this field existed. Physical row counts from those older writers are
/// not trustworthy.
#[pyclass(name = "ManifestWriterVersion", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct ManifestWriterVersion {
    /// Writer library name, such as `"lance"`.
    #[pyo3(get)]
    pub library: String,
    /// Writer release, without prerelease or build metadata.
    #[pyo3(get)]
    pub version: String,
    /// Prerelease tag, when the writer version has one.
    #[pyo3(get)]
    pub prerelease: Option<String>,
    /// Build metadata, when the writer version has some.
    #[pyo3(get)]
    pub build_metadata: Option<String>,
}

fn py_opt_debug<T: std::fmt::Debug>(value: &Option<T>) -> String {
    match value {
        Some(value) => format!("{value:?}"),
        None => "None".to_string(),
    }
}

#[pymethods]
impl ManifestWriterVersion {
    fn __repr__(&self) -> String {
        let prerelease = py_opt_debug(&self.prerelease);
        let build_metadata = py_opt_debug(&self.build_metadata);
        format!(
            "ManifestWriterVersion(library={:?}, version={:?}, prerelease={prerelease}, build_metadata={build_metadata})",
            self.library, self.version,
        )
    }
}

impl From<&WriterVersion> for ManifestWriterVersion {
    fn from(version: &WriterVersion) -> Self {
        Self {
            library: version.library.clone(),
            version: version.version.clone(),
            prerelease: version.prerelease.clone(),
            build_metadata: version.build_metadata.clone(),
        }
    }
}

/// Selected fields from the manifest of one opened dataset snapshot.
///
/// Schema, fragments, and the table UUID are omitted. [`Manifest::uses_fragment_tree`]
/// reports reader feature flag bit 12 only; this runtime does not keep the
/// fragment tree.
#[pyclass(name = "ManifestInfo", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct ManifestInfo {
    /// Writer that produced this manifest, or `None` for an older manifest.
    #[pyo3(get)]
    pub writer_version: Option<ManifestWriterVersion>,
    /// Reader feature flags from the manifest.
    #[pyo3(get)]
    pub reader_feature_flags: u64,
    /// Writer feature flags from the manifest.
    #[pyo3(get)]
    pub writer_feature_flags: u64,
    /// Highest fragment id allocated so far. `None` means it was never set.
    #[pyo3(get)]
    pub max_fragment_id: Option<u32>,
    /// Next stable row id to allocate. Zero when stable row ids are off.
    #[pyo3(get)]
    pub next_row_id: u64,
    /// File position of the index metadata. `None` when this snapshot has no index section.
    #[pyo3(get)]
    pub index_section: Option<usize>,
    /// Reader feature flag bit 12: fragment records live in a fragment tree.
    ///
    /// The in-memory manifest does not keep that tree.
    #[pyo3(get)]
    pub uses_fragment_tree: bool,
}

#[pymethods]
impl ManifestInfo {
    fn __repr__(&self) -> String {
        let writer_version = match &self.writer_version {
            Some(version) => version.__repr__(),
            None => "None".to_string(),
        };
        let max_fragment_id = py_opt_debug(&self.max_fragment_id);
        let index_section = py_opt_debug(&self.index_section);
        let uses_fragment_tree = if self.uses_fragment_tree {
            "True"
        } else {
            "False"
        };
        format!(
            "ManifestInfo(writer_version={writer_version}, reader_feature_flags={}, writer_feature_flags={}, max_fragment_id={max_fragment_id}, next_row_id={}, index_section={index_section}, uses_fragment_tree={uses_fragment_tree})",
            self.reader_feature_flags, self.writer_feature_flags, self.next_row_id,
        )
    }
}

impl From<&Manifest> for ManifestInfo {
    // Python exposes the stored integers.
    #[allow(deprecated)]
    fn from(manifest: &Manifest) -> Self {
        Self {
            writer_version: manifest
                .writer_version
                .as_ref()
                .map(ManifestWriterVersion::from),
            reader_feature_flags: manifest.reader_feature_flags(),
            writer_feature_flags: manifest.writer_feature_flags(),
            max_fragment_id: manifest.max_fragment_id,
            next_row_id: manifest.next_row_id,
            index_section: manifest.index_section,
            uses_fragment_tree: manifest.uses_fragment_tree(),
        }
    }
}

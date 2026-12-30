// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_table::feature_flags::{Edition, FeatureSet};
use pyo3::prelude::*;

/// The features that a version of a dataset has enabled.
#[pyclass(name = "FeatureSet", module = "lance.lance", frozen, eq)]
#[derive(PartialEq)]
pub struct PyFeatureSet(pub(super) FeatureSet);

#[pymethods]
impl PyFeatureSet {
    #[getter]
    fn edition(&self) -> Option<&'static str> {
        self.0.edition().map(Edition::name)
    }

    #[getter]
    fn names(&self) -> Vec<&'static str> {
        self.0.names().collect()
    }

    #[getter]
    fn min_lance_version(&self) -> Option<String> {
        self.0.min_lance_version()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!("<FeatureSet: {}>", self.0)
    }
}

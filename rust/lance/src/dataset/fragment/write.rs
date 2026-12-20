// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Result, datatypes::Schema};
use lance_datafusion::utils::StreamingWriteSource;
use lance_table::format::Fragment;
use lance_table_runtime::fragment::FragmentCreateBuilder as RuntimeFragmentCreateBuilder;

use crate::dataset::WriteParams;
use crate::dataset::write::{DataFusionWriteSource, into_runtime_write_params};

pub(crate) use lance_table_runtime::fragment::generate_random_filename;

/// Builder for writing a new fragment.
///
/// This builder can be re-used to write multiple fragments.
pub struct FragmentCreateBuilder<'a> {
    dataset_uri: &'a str,
    schema: Option<&'a Schema>,
    write_params: Option<&'a WriteParams>,
}

impl<'a> FragmentCreateBuilder<'a> {
    pub fn new(dataset_uri: &'a str) -> Self {
        Self {
            dataset_uri,
            schema: None,
            write_params: None,
        }
    }

    /// Set the schema of the fragment. If it is not known, it will be inferred.
    ///
    /// If the schema isn't provided, but the `write_mode` is `WriteMode::Append`,
    /// the schema will be inferred from the existing dataset.
    ///
    /// If that fails, the schema will be inferred from the first batch.
    pub fn schema(mut self, schema: &'a Schema) -> Self {
        self.schema = Some(schema);
        self
    }

    /// Set the write parameters.
    pub fn write_params(mut self, params: &'a WriteParams) -> Self {
        self.write_params = Some(params);
        self
    }

    /// Write a fragment.
    pub async fn write(
        &self,
        source: impl StreamingWriteSource,
        id: Option<u64>,
    ) -> Result<Fragment> {
        let params = self.write_params.cloned().map(into_runtime_write_params);
        Box::pin(
            self.runtime_builder(params.as_ref())
                .write(DataFusionWriteSource(Box::new(source)), id),
        )
        .await
    }

    /// Write fragments split by the configured row count.
    pub async fn write_fragments(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<Vec<Fragment>> {
        let params = self.write_params.cloned().map(into_runtime_write_params);
        Box::pin(
            self.runtime_builder(params.as_ref())
                .write_fragments(DataFusionWriteSource(Box::new(source))),
        )
        .await
    }

    fn runtime_builder<'b>(
        &'b self,
        params: Option<&'b lance_table_runtime::WriteParams>,
    ) -> RuntimeFragmentCreateBuilder<'b> {
        let mut builder = RuntimeFragmentCreateBuilder::new(self.dataset_uri);
        if let Some(schema) = self.schema {
            builder = builder.schema(schema);
        }
        if let Some(params) = params {
            builder = builder.write_params(params);
        }
        builder
    }
}

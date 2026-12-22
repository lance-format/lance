// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::SchemaRef;
use lance_core::datatypes::Schema;

use crate::dataset::Dataset;
use crate::dataset::fragment::FragmentOpenCache;
use lance_core::datatypes::Projection;

/// Schemas derived from one read projection of a scan, shared by every
/// fragment read with it.
pub(super) struct FragmentReadSchemas {
    pub(super) output_schema: SchemaRef,
    pub(super) output_read_schema: Arc<Schema>,
    // What fragments open; also the projection `open_cache` is built for
    pub(super) read_schema: Arc<Schema>,
    pub(super) has_blob_v2_binary: bool,
    pub(super) materialize_blob_v2_binary: bool,
    pub(super) open_cache: Arc<FragmentOpenCache>,
}

impl FragmentReadSchemas {
    pub(super) fn new(
        dataset: &Arc<Dataset>,
        read_projection: &Projection,
        output_schema: SchemaRef,
        materialize_blob_v2_binary: bool,
    ) -> Self {
        let output_read_schema = Arc::new(read_projection.to_schema());
        let bare_read_schema = read_projection.to_bare_schema();
        let has_blob_v2_binary =
            crate::dataset::blob::schema_has_blob_v2_binary_view(&bare_read_schema);
        let read_schema = Arc::new(if has_blob_v2_binary {
            crate::dataset::blob::blob_v2_descriptor_schema(&bare_read_schema)
        } else {
            bare_read_schema
        });
        Self {
            output_schema,
            output_read_schema,
            open_cache: Arc::new(FragmentOpenCache::new(
                dataset.manifest.clone(),
                read_schema.clone(),
            )),
            read_schema,
            has_blob_v2_binary,
            materialize_blob_v2_binary: materialize_blob_v2_binary && has_blob_v2_binary,
        }
    }
}

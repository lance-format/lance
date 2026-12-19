// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::Schema as ArrowSchema;
use futures::StreamExt;
use lance_core::datatypes::Schema;
use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::v1::writer::FileWriter as V1FileWriter;
use lance_io::object_store::ObjectStore;
use lance_io::stream::chunker::{break_stream, chunk_stream};
use lance_io::stream::{SendableRecordBatchStream, StreamingWriteSource};
use lance_table::format::{DataFile, Fragment};
use lance_table::io::manifest::ManifestDescribing;
use object_store::path::Path;
use std::sync::Arc;
use uuid::Uuid;

use crate::blob::prepared_to_logical_blob_schema;
use crate::paths::DATA_DIR;
use crate::write::schema::{
    check_write_schema_compatible, convert_stream_to_table_representation,
    promote_legacy_blob_schema_for_version, resolve_effective_write_version,
    validate_external_blob_write_params, validate_format_and_blob_schema,
};
use crate::write::{
    SeedCollector, TargetBaseInfo, WriteMode, WriteParams, WriterOptions, open_writer,
    validate_and_resolve_target_bases_with_primary, validate_row_limits, write_fragments_direct,
    writes_blob_v2,
};
use crate::{Table, TableBuilder};

/// Generates a filename optimized for S3 throughput using a UUID-based approach.
///
/// This approach follows Apache Iceberg's ObjectStoreLocationProvider pattern:
/// - Takes a UUID (16 bytes total)
/// - Uses first 3 bytes (24 bits) as binary string prefix for S3 distribution
/// - Uses remaining 13 bytes as hex string for uniqueness
///
/// Format: `<24-bit-binary><remaining-hex>`
/// Example: "101100101101010011010110a1b2c3d4e5f6g7h8i9j0"
///
/// We use binary instead of hex for the prefix because it helps S3 scale up on the
/// prefix faster with fewer throttling and retries. Binary provides maximum entropy per character
/// (1 bit) compared to hex (4 bits), allowing S3's internal partitioning to more
/// quickly recognize the access pattern and scale appropriately.
///
/// The binary prefix ensures files are distributed evenly across S3 prefixes,
/// minimizing throttling and maximizing throughput, while maintaining uniqueness.
#[doc(hidden)]
pub fn generate_random_filename() -> String {
    let uuid = Uuid::new_v4();
    let bytes = uuid.as_bytes();

    let mut out = String::with_capacity(50);

    // Convert first 3 bytes to binary string (24 bits)
    for &b in &bytes[..3] {
        for i in (0..8).rev() {
            out.push(if (b >> i) & 1 == 1 { '1' } else { '0' });
        }
    }

    // Convert remaining 13 bytes to hex string (26 chars)
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in &bytes[3..] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }

    out
}

/// Builder for writing a new fragment.
///
/// This builder can be re-used to write multiple fragments.
pub struct FragmentCreateBuilder<'a> {
    dataset_uri: &'a str,
    schema: Option<&'a Schema>,
    write_params: Option<&'a WriteParams>,
}

struct PreparedFragmentWrite {
    existing_dataset: Option<Table>,
    version: ConcreteFileVersion,
    stream: SendableRecordBatchStream,
    schema: Schema,
    object_store: Arc<ObjectStore>,
    base_path: Path,
    params: WriteParams,
}

impl<'a> FragmentCreateBuilder<'a> {
    /// Create a fragment writer for the given table URI.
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
        let scope = OperationScope::start(ObservedOperation::Write, || None)?;
        let stage = scope.stages().start("write_fragments");
        let prepared = self.prepare_write(source).await?;
        let id = id.unwrap_or_default();
        let fragment = if prepared.version == ConcreteFileVersion::V1 {
            self.write_v1_impl(prepared, id).await
        } else {
            Box::pin(self.write_current_impl(prepared, id)).await
        }?;
        stage.complete();
        scope.finish();
        Ok(fragment)
    }

    /// Write multi fragment which separated by max_rows_per_file.
    pub async fn write_fragments(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<Vec<Fragment>> {
        let scope = OperationScope::start(ObservedOperation::Write, || None)?;
        let stage = scope.stages().start("write_fragments");
        let mut prepared = self.prepare_write(source).await?;
        let target_bases_info = self
            .resolve_target_bases(
                &mut prepared.params,
                prepared.existing_dataset.as_ref(),
                &prepared.object_store,
                &prepared.base_path,
            )
            .await?;
        let fragments = write_fragments_direct(
            prepared.version,
            prepared.existing_dataset.as_ref(),
            prepared.object_store,
            &prepared.base_path,
            &prepared.schema,
            prepared.stream,
            prepared.params,
            target_bases_info,
            SeedCollector::disabled(),
            None,
            None,
            None,
            false,
            None,
        )
        .await?;
        stage.complete();
        scope.finish();
        Ok(fragments)
    }

    async fn prepare_write(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<PreparedFragmentWrite> {
        let mut params = self.write_params.cloned().unwrap_or_default();
        let (mut existing_dataset, version, stream, target_schema) =
            self.resolve_destination(source, &params).await?;
        let (stream, mut schema) = Self::prepare_input(version, stream, target_schema, &params)?;
        let has_blob_v2 = matches!(
            version,
            ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
        ) && schema.fields_pre_order().any(|field| field.is_blob_v2());
        if has_blob_v2 {
            lance_table::feature_flags::managed_blobs_enabled(&schema)?;
            if existing_dataset.is_none() {
                existing_dataset = self.existing_dataset(&params).await?;
            }
            if let Some(dataset) = &existing_dataset {
                if !matches!(params.mode, WriteMode::Overwrite) {
                    match dataset
                        .schema()
                        .metadata
                        .get(lance_table::feature_flags::MANAGED_BLOBS_META_KEY)
                    {
                        Some(value) => {
                            schema.metadata.insert(
                                lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
                                value.clone(),
                            );
                        }
                        None => {
                            schema
                                .metadata
                                .remove(lance_table::feature_flags::MANAGED_BLOBS_META_KEY);
                        }
                    }
                }
            } else if matches!(params.mode, WriteMode::Create | WriteMode::Overwrite) {
                lance_table::feature_flags::enable_managed_blobs_for_new_table(
                    &mut schema,
                    version,
                )?;
            }
        }
        params.max_rows_per_group = params.max_rows_per_group.min(params.max_rows_per_file);
        let (object_store, base_path) = self.open_store(&params).await?;
        Ok(PreparedFragmentWrite {
            existing_dataset,
            version,
            stream,
            schema,
            object_store,
            base_path,
            params,
        })
    }

    async fn resolve_destination(
        &self,
        source: impl StreamingWriteSource,
        params: &WriteParams,
    ) -> Result<(
        Option<Table>,
        ConcreteFileVersion,
        SendableRecordBatchStream,
        Schema,
    )> {
        let needs_target_bases = params.target_base_names_or_paths.is_some()
            || params.target_bases.is_some()
            || params.target_all_bases.is_some()
            || params.initial_bases.is_some();
        let is_append = matches!(params.mode, WriteMode::Append);
        let (existing_dataset, stream, target_schema) = if let Some(explicit) = self.schema {
            let has_blobs = explicit
                .fields_pre_order()
                .any(|field| field.is_blob() || field.is_blob_v2());
            // Distributed callers supply explicit schema and version; only load
            // the manifest when bases or inherited settings must be discovered.
            let existing_dataset = if needs_target_bases
                || (is_append && (params.data_storage_version.is_none() || has_blobs))
            {
                self.existing_dataset(params).await?
            } else {
                None
            };
            (existing_dataset, source.into_stream(), explicit.clone())
        } else {
            let existing_dataset = if is_append || needs_target_bases {
                self.existing_dataset(params).await?
            } else {
                None
            };
            let existing_schema = if is_append {
                existing_dataset
                    .as_ref()
                    .map(|dataset| dataset.schema().clone())
            } else {
                None
            };
            let (stream, schema) = match existing_schema {
                Some(dataset_schema) => (source.into_stream(), dataset_schema),
                None => source.into_stream_and_schema().await?,
            };
            (existing_dataset, stream, schema)
        };
        let version = resolve_effective_write_version(existing_dataset.as_ref(), params);
        Ok((existing_dataset, version, stream, target_schema))
    }

    fn prepare_input(
        version: ConcreteFileVersion,
        stream: SendableRecordBatchStream,
        schema: Schema,
        params: &WriteParams,
    ) -> Result<(SendableRecordBatchStream, Schema)> {
        validate_row_limits(version, params)?;
        validate_external_blob_write_params(params)?;
        let schema = prepared_to_logical_blob_schema(&schema)?;
        let (stream, _) = convert_stream_to_table_representation(stream, &schema, version)?;
        Self::validate_schema(&schema, stream.schema().as_ref(), version)?;
        let schema = promote_legacy_blob_schema_for_version(version, schema)?;
        validate_format_and_blob_schema(&schema, version)?;
        Ok((stream, schema))
    }

    async fn open_store(&self, params: &WriteParams) -> Result<(Arc<ObjectStore>, Path)> {
        ObjectStore::from_uri_and_params(
            params.store_registry(),
            self.dataset_uri,
            &params.store_params.clone().unwrap_or_default(),
        )
        .await
    }

    async fn resolve_target_bases(
        &self,
        params: &mut WriteParams,
        existing_dataset: Option<&Table>,
        object_store: &Arc<ObjectStore>,
        base_path: &Path,
    ) -> Result<Option<Vec<TargetBaseInfo>>> {
        let needs_target_bases = params.target_base_names_or_paths.is_some()
            || params.target_bases.is_some()
            || params.target_all_bases.is_some()
            || params.initial_bases.is_some();
        if !needs_target_bases {
            return Ok(None);
        }
        let existing_base_paths = existing_dataset.map(|dataset| &dataset.manifest.base_paths);
        validate_and_resolve_target_bases_with_primary(
            params,
            existing_base_paths,
            object_store,
            base_path,
            self.dataset_uri,
        )
        .await
    }

    async fn write_current_impl(
        &self,
        prepared: PreparedFragmentWrite,
        id: u64,
    ) -> Result<Fragment> {
        let PreparedFragmentWrite {
            existing_dataset,
            version,
            stream,
            schema,
            object_store,
            base_path,
            params,
        } = prepared;
        let progress = params.progress.as_ref();

        // The dataset's writer, not a raw file writer: it carries the version's
        // write policies, such as preparing Blob v2 columns for the encoders.
        let external_base_resolver = if writes_blob_v2(version) {
            crate::write::bases::blob_base_resolver(
                existing_dataset.as_ref(),
                &params,
                &schema,
                Some((&object_store, &base_path)),
            )
            .await?
        } else {
            None
        };
        let mut writer = open_writer(
            version,
            &object_store,
            &schema,
            &base_path,
            WriterOptions::from_params(&params, external_base_resolver),
        )
        .await?;
        let mut fragment = Fragment::new(id);
        let (filename, _) = writer.data_file_path();
        fragment
            .files
            .push(DataFile::new_unstarted(filename.to_string(), version));

        progress.begin(&fragment).await?;

        let break_limit = (128 * 1024).min(params.max_rows_per_file);

        let mut broken_stream = break_stream(stream, break_limit);
        let mut any_batch_written = false;
        while let Some(batch) = broken_stream.next().await {
            writer.write(&[batch?]).await?;
            any_batch_written = true;
        }

        // With zero batches the writer has not uploaded anything, so dropping
        // it leaves nothing behind; finalizing would persist an empty data
        // file that no manifest references. Mirrors the V1 path's `is_empty`
        // check, which also precedes `finish`.
        if !any_batch_written {
            return Err(Error::invalid_input("Input data was empty."));
        }

        let (num_rows, data_file) = writer.finish().await?;
        fragment.physical_rows = Some(num_rows as usize);

        if matches!(fragment.physical_rows, Some(0)) {
            return Err(Error::invalid_input("Input data was empty."));
        }

        fragment.files[0] = data_file;

        progress.complete(&fragment).await?;

        Ok(fragment)
    }

    async fn write_v1_impl(&self, prepared: PreparedFragmentWrite, id: u64) -> Result<Fragment> {
        let PreparedFragmentWrite {
            stream,
            schema,
            object_store,
            base_path,
            params,
            ..
        } = prepared;
        let progress = params.progress.as_ref();
        let filename = format!("{}.lance", generate_random_filename());
        let mut fragment = Fragment::with_file_legacy(id, &filename, &schema, None);
        let full_path = base_path.clone().join(DATA_DIR).join(filename.clone());
        let mut writer = V1FileWriter::<ManifestDescribing>::try_new(
            &object_store,
            &full_path,
            schema,
            &Default::default(),
        )
        .await?;

        progress.begin(&fragment).await?;

        let mut buffered_reader = chunk_stream(stream, params.max_rows_per_group);
        while let Some(batched_chunk) = buffered_reader.next().await {
            let batch = batched_chunk?;
            writer.write(&batch).await?;
        }

        if writer.is_empty() {
            return Err(Error::invalid_input("Input data was empty."));
        }

        fragment.physical_rows = Some(writer.finish().await?.num_rows as usize);

        progress.complete(&fragment).await?;

        Ok(fragment)
    }

    async fn existing_dataset(&self, params: &WriteParams) -> Result<Option<Table>> {
        match self.load_existing_dataset(params).await {
            Ok(dataset) => Ok(Some(dataset)),
            Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn load_existing_dataset(&self, params: &WriteParams) -> Result<Table> {
        let mut builder = TableBuilder::from_uri(self.dataset_uri);
        if let Some(store_params) = &params.store_params {
            builder = builder.with_store_params(store_params.clone());
        }
        if let Some(commit_handler) = &params.commit_handler {
            builder = builder.with_commit_handler(commit_handler.clone());
        }
        if let Some(session) = &params.session {
            builder = builder.with_session(session.clone());
        }
        if let Some(base_store_params) = &params.base_store_params {
            for (base_path, store_params) in base_store_params {
                builder = builder.with_base_store_params(base_path, store_params.clone());
            }
        }
        builder.load().await
    }

    fn validate_schema(
        expected: &Schema,
        actual: &ArrowSchema,
        version: ConcreteFileVersion,
    ) -> Result<()> {
        let actual_lance = prepared_to_logical_blob_schema(&Schema::try_from(actual)?)?;
        crate::write::schema::validate_write_input_schema(&actual_lance, false)?;
        check_write_schema_compatible(&actual_lance, expected, version, &Default::default(), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    /// Recursively collect every `.lance` file under `dir`.
    fn lance_files(dir: &Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(current) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "lance") {
                    files.push(path);
                }
            }
        }
        files
    }

    #[tokio::test]
    async fn empty_input_persists_no_data_file() {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )]));
        let tmp = tempfile::TempDir::new().unwrap();
        let empty_reader = RecordBatchIterator::new(
            vec![] as Vec<std::result::Result<RecordBatch, _>>,
            arrow_schema,
        );

        let error = FragmentCreateBuilder::new(tmp.path().to_str().unwrap())
            .write(
                Box::new(empty_reader) as Box<dyn RecordBatchReader + Send>,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("Input data was empty."),
            "{error}"
        );

        let leaked = lance_files(tmp.path());
        assert!(
            leaked.is_empty(),
            "empty input must not persist data files, found: {leaked:?}"
        );
    }
}

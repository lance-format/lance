// Copyright 2024 Lance Developers.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::blob::{PyDedicatedBlobWriter, PyManagedBlobWriter, PyPackedBlobWriter};
use crate::namespace::extract_namespace_arc;
use crate::session::Session;
use crate::{error::PythonErrorExt, rt};
use arrow::pyarrow::PyArrowType;
use arrow_array::{RecordBatch, RecordBatchReader, UInt32Array};
use arrow_schema::Schema as ArrowSchema;
use bytes::Bytes;
use futures::stream::StreamExt;
use lance::io::{RecordBatchStream, Storage};
use lance_arrow::json::convert_json_columns;
use lance_core::cache::LanceCache;
use lance_core::utils::path::LancePathExt;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{
    BufferDescriptor, CachedFileMetadata, FileReader, FileReaderOptions, FileStatistics,
};
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_file::{LanceEncodingsIo, version::LanceFileVersion, versions as file_versions};
use lance_io::storage::Path;
use lance_io::storage::{LanceNamespaceStorageOptionsProvider, StorageParams};
use lance_io::{
    ReadBatchParams,
    scheduler::{ScanScheduler, SchedulerConfig},
    traits::Writer,
    utils::CachedFileSize,
};
use percent_encoding::percent_decode_str;
use pyo3::{
    Bound, IntoPyObjectExt, Py, PyErr, PyResult, Python,
    exceptions::{PyIOError, PyRuntimeError, PyValueError},
    pyclass, pyfunction, pymethods,
    types::PyAny,
};
use serde::Serialize;
use std::collections::HashMap;
use std::{pin::Pin, sync::Arc};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceBufferDescriptor {
    /// The byte offset of the buffer in the file
    pub position: u64,
    /// The size (in bytes) of the buffer
    pub size: u64,
}

impl LanceBufferDescriptor {
    fn new(inner: &BufferDescriptor) -> Self {
        Self {
            position: inner.position,
            size: inner.size,
        }
    }

    fn new_from_parts(position: u64, size: u64) -> Self {
        Self { position, size }
    }
}

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LancePageMetadata {
    /// The buffers in the page
    pub buffers: Vec<LanceBufferDescriptor>,
    /// A description of the encoding used to encode the page
    pub encoding: String,
}

impl LancePageMetadata {
    fn new(inner: &lance_file::format::pbfile::column_metadata::Page) -> Self {
        let buffers = inner
            .buffer_offsets
            .iter()
            .zip(inner.buffer_sizes.iter())
            .map(|(pos, size)| LanceBufferDescriptor::new_from_parts(*pos, *size))
            .collect();
        Self {
            buffers,
            encoding: lance_file::reader::describe_encoding(inner),
        }
    }
}

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceColumnMetadata {
    /// The column-wide buffers
    pub column_buffers: Vec<LanceBufferDescriptor>,
    /// The data pages in the column
    pub pages: Vec<LancePageMetadata>,
}

impl LanceColumnMetadata {
    fn new(inner: &lance_file::format::pbfile::ColumnMetadata) -> Self {
        let column_buffers = inner
            .buffer_offsets
            .iter()
            .zip(inner.buffer_sizes.iter())
            .map(|(pos, size)| LanceBufferDescriptor::new_from_parts(*pos, *size))
            .collect();
        Self {
            column_buffers,
            pages: inner.pages.iter().map(LancePageMetadata::new).collect(),
        }
    }
}

/// Statistics summarize some of the file metadata for quick summary info
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceFileStatistics {
    /// Statistics about each of the columns in the file
    columns: Vec<LanceColumnStatistics>,
}

#[pymethods]
impl LanceFileStatistics {
    fn __repr__(&self) -> String {
        let column_reprs: Vec<String> = self.columns.iter().map(|col| col.__repr__()).collect();
        format!("FileStatistics(columns=[{}])", column_reprs.join(", "))
    }
}

/// Summary information describing a column
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceColumnStatistics {
    /// The number of pages in the column
    num_pages: usize,
    /// The total number of data & metadata bytes in the column
    ///
    /// This is the compressed on-disk size
    size_bytes: u64,
}

#[pymethods]
impl LanceColumnStatistics {
    fn __repr__(&self) -> String {
        format!(
            "ColumnStatistics(num_pages={}, size_bytes={})",
            self.num_pages, self.size_bytes
        )
    }
}

impl LanceFileStatistics {
    fn new(inner: &FileStatistics) -> Self {
        let columns = inner
            .columns
            .iter()
            .map(|column_stat| LanceColumnStatistics {
                num_pages: column_stat.num_pages,
                size_bytes: column_stat.size_bytes,
            })
            .collect();
        Self { columns }
    }
}

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceFileMetadata {
    /// The schema of the file
    #[serde(skip)]
    pub schema: Option<Py<PyAny>>,
    /// The major version of the file
    pub major_version: u16,
    /// The minor version of the file
    pub minor_version: u16,
    /// The number of rows in the file
    pub num_rows: u64,
    /// The number of bytes in the data section of the file
    pub num_data_bytes: u64,
    /// The number of bytes in the column metadata section of the file
    pub num_column_metadata_bytes: u64,
    /// The number of bytes in the global buffer section of the file
    pub num_global_buffer_bytes: u64,
    /// The global buffers
    pub global_buffers: Vec<LanceBufferDescriptor>,
    /// The column metadata, an entry might be None if the metadata for a column
    /// was not loaded into memory when the file was opened.
    pub columns: Vec<Option<LanceColumnMetadata>>,
}

impl LanceFileMetadata {
    fn new(inner: &CachedFileMetadata, py: Python) -> Self {
        let arrow_schema = arrow_schema::Schema::from(inner.file_schema.as_ref());
        let schema = PyArrowType(arrow_schema).into_py_any(py).ok();
        Self {
            major_version: inner.major_version,
            minor_version: inner.minor_version,
            schema,
            num_rows: inner.num_rows,
            num_data_bytes: inner.num_data_bytes,
            num_column_metadata_bytes: inner.num_column_metadata_bytes,
            num_global_buffer_bytes: inner.num_global_buffer_bytes,
            global_buffers: inner
                .file_buffers
                .iter()
                .map(LanceBufferDescriptor::new)
                .collect(),
            columns: inner
                .column_metadatas
                .iter()
                .map(LanceColumnMetadata::new)
                .map(Some)
                .collect(),
        }
    }
}

#[pymethods]
impl LanceFileMetadata {
    pub fn __repr__(&self) -> PyResult<String> {
        yaml_serde::to_string(self).map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

/// Summary of a completed Lance file write
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug, Serialize)]
pub struct LanceFileWriteSummary {
    /// The number of rows written to the file
    pub num_rows: u64,
    /// The final size of the file, in bytes
    pub size_bytes: u64,
}

#[pymethods]
impl LanceFileWriteSummary {
    fn __repr__(&self) -> String {
        format!(
            "FileWriteSummary(num_rows={}, size_bytes={})",
            self.num_rows, self.size_bytes
        )
    }
}

#[pyclass]
pub struct LanceFileWriter {
    inner: Arc<Mutex<Box<FileWriter>>>,
}

impl LanceFileWriter {
    #[allow(clippy::too_many_arguments)]
    async fn open(
        uri_or_path: String,
        schema: Option<PyArrowType<ArrowSchema>>,
        data_cache_bytes: Option<u64>,
        version: Option<String>,
        storage_options: Option<HashMap<String, String>>,
        storage_options_provider: Option<Arc<dyn lance_io::storage::StorageOptionsProvider>>,
        keep_original_array: Option<bool>,
        max_page_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let (storage, path) = storage_from_uri_or_path_with_provider(
            uri_or_path,
            storage_options,
            storage_options_provider,
        )
        .await?;
        Self::open_with_store(
            storage,
            path,
            schema,
            data_cache_bytes,
            version,
            keep_original_array,
            max_page_bytes,
        )
        .await
    }

    async fn open_with_store(
        storage: Arc<Storage>,
        path: Path,
        schema: Option<PyArrowType<ArrowSchema>>,
        data_cache_bytes: Option<u64>,
        version: Option<String>,
        keep_original_array: Option<bool>,
        max_page_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let object_writer = storage
            .create(&path)
            .await
            .map_err(lance_core::Error::from)
            .infer_error()?;
        let version = version
            .map(|value| value.parse::<LanceFileVersion>())
            .transpose()
            .infer_error()?
            .unwrap_or_default()
            .resolve();
        let options = FileWriterOptions {
            data_cache_bytes,
            keep_original_array,
            max_page_bytes,
        };
        let inner = if let Some(schema) = schema {
            let lance_schema = lance_core::datatypes::Schema::try_from(&schema.0).infer_error()?;
            file_versions::create_writer(version, object_writer, lance_schema, options)
                .infer_error()
        } else {
            file_versions::create_lazy_writer(version, object_writer, options).infer_error()
        }?;
        Ok(Self {
            inner: Arc::new(Mutex::new(Box::new(inner))),
        })
    }
}

#[pymethods]
impl LanceFileWriter {
    #[new]
    #[pyo3(signature=(path, schema=None, data_cache_bytes=None, version=None, storage_options=None, namespace_client=None, table_id=None, keep_original_array=None, max_page_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: String,
        schema: Option<PyArrowType<ArrowSchema>>,
        data_cache_bytes: Option<u64>,
        version: Option<String>,
        storage_options: Option<HashMap<String, String>>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        keep_original_array: Option<bool>,
        max_page_bytes: Option<u64>,
    ) -> PyResult<Self> {
        // Create storage options provider from namespace_client and table_id if both are provided
        let provider = if let (Some(ns_client), Some(tid)) = (&namespace_client, &table_id) {
            let ns_client = extract_namespace_arc(ns_client.py(), ns_client)?;
            Some(Arc::new(LanceNamespaceStorageOptionsProvider::new(
                ns_client,
                tid.clone(),
            ))
                as Arc<dyn lance_io::storage::StorageOptionsProvider>)
        } else {
            None
        };

        rt().block_on(
            None,
            Self::open(
                path,
                schema,
                data_cache_bytes,
                version,
                storage_options,
                provider,
                keep_original_array,
                max_page_bytes,
            ),
        )?
    }

    pub fn write_batch(&self, batch: PyArrowType<RecordBatch>) -> PyResult<()> {
        let batch = convert_json_columns(&batch.0)
            .map_err(lance_core::Error::from)
            .infer_error()?;
        rt().block_on(None, async {
            self.inner.lock().await.write_batch(&batch).await
        })?
        .infer_error()
    }

    /// Finish the file and return the row count and the final file size
    ///
    /// The size is reported by the object writer once the file has been closed
    /// and so it is accurate for object stores as well as local filesystems.
    pub fn finish(&self) -> PyResult<LanceFileWriteSummary> {
        let summary = rt()
            .block_on(None, async { self.inner.lock().await.finish().await })?
            .infer_error()?;
        Ok(LanceFileWriteSummary {
            num_rows: summary.num_rows,
            size_bytes: summary.size_bytes,
        })
    }

    pub fn add_global_buffer(&self, bytes: Vec<u8>) -> PyResult<u32> {
        rt().block_on(None, async {
            self.inner
                .lock()
                .await
                .add_global_buffer(Bytes::from(bytes))
                .await
        })?
        .infer_error()
    }

    pub fn add_schema_metadata(&self, key: String, value: String) -> PyResult<()> {
        rt().block_on(None, async {
            self.inner.lock().await.add_schema_metadata(key, value)
        })?;
        Ok(())
    }
}

impl Drop for LanceFileWriter {
    fn drop(&mut self) {
        rt().runtime.block_on(async {
            let mut inner = self.inner.lock().await;
            inner.abort().await;
        });
    }
}

pub async fn storage_from_uri_or_path_no_options(
    uri_or_path: impl AsRef<str>,
) -> PyResult<(Arc<Storage>, Path)> {
    storage_from_uri_or_path(uri_or_path, None).await
}

pub async fn storage_from_uri_or_path(
    uri_or_path: impl AsRef<str>,
    storage_options: Option<HashMap<String, String>>,
) -> PyResult<(Arc<Storage>, Path)> {
    storage_from_uri_or_path_with_provider(uri_or_path, storage_options, None).await
}

pub async fn storage_from_uri_or_path_with_provider(
    uri_or_path: impl AsRef<str>,
    storage_options: Option<HashMap<String, String>>,
    storage_options_provider: Option<Arc<dyn lance_io::storage::StorageOptionsProvider>>,
) -> PyResult<(Arc<Storage>, Path)> {
    let storage_registry = Arc::new(lance::io::StorageRegistry::default());

    let accessor = match (storage_options, storage_options_provider) {
        (Some(opts), Some(provider)) => Some(Arc::new(
            lance::io::StorageOptionsAccessor::with_initial_and_provider(opts, provider),
        )),
        (None, Some(provider)) => Some(Arc::new(lance::io::StorageOptionsAccessor::with_provider(
            provider,
        ))),
        (Some(opts), None) => Some(Arc::new(
            lance::io::StorageOptionsAccessor::with_static_options(opts),
        )),
        (None, None) => None,
    };

    let storage_params = StorageParams {
        storage_options_accessor: accessor,
        ..Default::default()
    };

    let (storage, path) =
        Storage::from_uri_and_params(storage_registry, uri_or_path.as_ref(), &storage_params)
            .await
            .map_err(lance_core::Error::from)
            .infer_error()?;

    Ok((storage, path))
}

/// The path of `location` relative to `base_path`, as the session's methods take it.
///
/// The session's methods encode the paths they are given with `Path::from`,
/// which percent-encodes characters such as `#` and `%` in each part. The
/// decoded parts are returned only when that encoding maps them back to
/// `location`. Otherwise, as for a file created outside the session with a
/// literal escape such as `a%2Fb`, no session path names the object: the
/// decoded name would address a different file and the stored spelling can be
/// the name of a sibling the session wrote, so listing it is an error.
fn relative_display_path(location: &Path, base_path: &Path) -> PyResult<String> {
    let relative_parts = location
        .prefix_match(base_path)
        .ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Path '{}' does not start with base path '{}'",
                location.as_ref(),
                base_path.as_ref()
            ))
        })?
        .collect::<Vec<_>>();
    let decoded = relative_parts
        .iter()
        .map(|part| percent_decode_str(part.as_ref()).decode_utf8().ok())
        .collect::<Option<Vec<_>>>()
        .map(|parts| parts.join("/"));
    if let Some(decoded) = decoded
        && Path::from(decoded.as_str())
            .parts()
            .eq(relative_parts.iter().cloned())
    {
        return Ok(decoded);
    }
    Err(PyErr::new::<pyo3::exceptions::PyOSError, _>(format!(
        "Cannot list '{}': its name has no session path, so a listed name \
         would address a different file",
        location.as_ref()
    )))
}

#[pyclass]
pub struct LanceFileSession {
    storage: Arc<Storage>,
    base_path: Path,
    session: Option<Session>,
}

impl LanceFileSession {
    pub async fn try_new(
        uri_or_path: String,
        storage_options: Option<HashMap<String, String>>,
        storage_options_provider: Option<Arc<dyn lance_io::storage::StorageOptionsProvider>>,
        session: Option<Session>,
    ) -> PyResult<Self> {
        let (storage, base_path) = storage_from_uri_or_path_with_provider(
            uri_or_path,
            storage_options,
            storage_options_provider,
        )
        .await?;
        Ok(Self {
            storage,
            base_path,
            session,
        })
    }
}

#[pymethods]
impl LanceFileSession {
    #[new]
    #[pyo3(signature=(uri_or_path, storage_options=None, namespace_client=None, table_id=None, session=None))]
    pub fn new(
        uri_or_path: String,
        storage_options: Option<HashMap<String, String>>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        session: Option<Session>,
    ) -> PyResult<Self> {
        // Create storage options provider from namespace_client and table_id if both are provided
        let provider = if let (Some(ns_client), Some(tid)) = (&namespace_client, &table_id) {
            let ns_client = extract_namespace_arc(ns_client.py(), ns_client)?;
            Some(Arc::new(LanceNamespaceStorageOptionsProvider::new(
                ns_client,
                tid.clone(),
            ))
                as Arc<dyn lance_io::storage::StorageOptionsProvider>)
        } else {
            None
        };
        rt().block_on(
            None,
            Self::try_new(uri_or_path, storage_options, provider, session),
        )?
    }

    #[pyo3(signature=(path, columns=None))]
    pub fn open_reader(
        &self,
        path: String,
        columns: Option<Vec<String>>,
    ) -> PyResult<LanceFileReader> {
        let path = self.base_path.child_path(&Path::from(path));
        rt().block_on(
            None,
            LanceFileReader::open_with_store(
                self.storage.clone(),
                path,
                columns,
                self.session.clone(),
            ),
        )?
    }

    #[pyo3(signature=(
        path,
        schema=None,
        data_cache_bytes=None,
        version=None,
        keep_original_array=None,
        max_page_bytes=None
    ))]
    pub fn open_writer(
        &self,
        path: String,
        schema: Option<PyArrowType<ArrowSchema>>,
        data_cache_bytes: Option<u64>,
        version: Option<String>,
        keep_original_array: Option<bool>,
        max_page_bytes: Option<u64>,
    ) -> PyResult<LanceFileWriter> {
        let path = self.base_path.child_path(&Path::from(path));
        rt().block_on(
            None,
            LanceFileWriter::open_with_store(
                self.storage.clone(),
                path,
                schema,
                data_cache_bytes,
                version,
                keep_original_array,
                max_page_bytes,
            ),
        )?
    }

    /// Create an independently addressed packed object under this session's base.
    ///
    /// Open the session at the table root, or at a registered base's root and
    /// pass its ``base_id``. Finish the upload before writing its descriptors
    /// with ``lance.write_dataset`` (newly created v2.2+ Blob v2 tables enable
    /// ``lance.blob.managed=true`` automatically unless opted out with ``false``;
    /// existing unflagged tables must opt in with ``lance.blob.managed=true``).
    /// Reuse descriptors with
    /// ``BlobDescriptorArrayBuilder.append`` to share payloads across rows and
    /// fragments. This does not register bases or commit a dataset version.
    #[pyo3(signature=(*, base_id=None))]
    pub fn open_managed_blob_writer(&self, base_id: Option<u32>) -> PyResult<PyManagedBlobWriter> {
        rt().block_on(
            None,
            PyManagedBlobWriter::try_new(self.storage.clone(), self.base_path.clone(), base_id),
        )?
    }

    pub fn open_packed_blob_writer(
        &self,
        path: String,
        blob_id: u32,
    ) -> PyResult<PyPackedBlobWriter> {
        let path = self.base_path.child_path(&Path::from(path));
        rt().block_on(
            None,
            PyPackedBlobWriter::try_new(self.storage.clone(), path, blob_id),
        )?
    }

    pub fn open_dedicated_blob_writer(
        &self,
        path: String,
        blob_id: u32,
    ) -> PyResult<PyDedicatedBlobWriter> {
        let path = self.base_path.child_path(&Path::from(path));
        rt().block_on(
            None,
            PyDedicatedBlobWriter::try_new(self.storage.clone(), path, blob_id),
        )?
    }

    pub fn contains(&self, path: String) -> PyResult<bool> {
        let full_path = self.base_path.child_path(&Path::from(path));
        rt().block_on(None, async {
            self.storage
                .exists(&full_path)
                .await
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{}", e)))
        })?
    }

    pub fn list(&self, path: Option<String>) -> PyResult<Vec<String>> {
        use futures::stream::StreamExt;

        rt().block_on(None, async {
            // Construct the full path to list from
            let list_path = if let Some(prefix) = path {
                self.base_path.child_path(&Path::from(prefix))
            } else {
                self.base_path.clone()
            };

            // List all files under the specified path
            let stream = self.storage.list(Some(&list_path));
            let results: Vec<_> = stream.collect().await;

            let mut paths: Vec<String> = Vec::new();
            for meta_result in results {
                let meta = meta_result.map_err(|e| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{}", e))
                })?;

                paths.push(relative_display_path(&meta.location, &self.base_path)?);
            }

            Ok(paths)
        })?
    }

    /// Non-recursive, delimited list of a single directory level.
    ///
    /// Returns a tuple `(common_prefixes, objects)` of paths relative to the
    /// session's `base_path`, where `common_prefixes` are the immediate child
    /// "directories" and `objects` are the immediate child files. Unlike
    /// `list`, this does not recurse into the subtree.
    #[pyo3(signature=(path=None))]
    pub fn list_with_delimiter(
        &self,
        path: Option<String>,
    ) -> PyResult<(Vec<String>, Vec<String>)> {
        rt().block_on(None, async {
            let list_path = if let Some(prefix) = path {
                self.base_path.child_path(&Path::from(prefix))
            } else {
                self.base_path.clone()
            };

            // The outer store restores listed files to the paths that reopen them;
            // the inner OpenDAL store can return decoded display names instead.
            let result = self
                .storage
                .list_with_delimiter(Some(&list_path))
                .await
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{}", e)))?;

            let relativize = |location: &Path| relative_display_path(location, &self.base_path);

            let common_prefixes = result
                .common_prefixes
                .iter()
                .map(relativize)
                .collect::<PyResult<Vec<String>>>()?;
            let objects = result
                .objects
                .iter()
                .map(|meta| relativize(&meta.location))
                .collect::<PyResult<Vec<String>>>()?;

            Ok((common_prefixes, objects))
        })?
    }

    /// Upload a file from local filesystem to the object store
    ///
    /// Parameters
    /// ----------
    /// local_path : str
    ///     Local file path to upload
    /// remote_path : str
    ///     Remote path relative to session's base_path
    pub fn upload_file(&self, local_path: String, remote_path: String) -> PyResult<()> {
        rt().block_on(None, async {
            let local_file = tokio::fs::File::open(&local_path).await.map_err(|e| {
                PyIOError::new_err(format!("Failed to open local file {}: {}", local_path, e))
            })?;
            let mut reader = tokio::io::BufReader::new(local_file);
            let full_path = self.base_path.child_path(&Path::from(remote_path));

            let mut writer =
                self.storage.create(&full_path).await.map_err(|e| {
                    PyIOError::new_err(format!("Failed to create remote file: {}", e))
                })?;

            tokio::io::copy(&mut reader, &mut writer)
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to upload file: {}", e)))?;
            Writer::shutdown(writer.as_mut())
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to finalize upload: {}", e)))?;

            Ok(())
        })?
    }

    /// Delete a file from the object store.
    ///
    /// The path is interpreted relative to the session's `base_path`, matching
    /// `contains`/`upload_file`/`download_file`. Deleting a missing object
    /// raises `OSError`, consistent with `download_file`.
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path relative to `base_path` to delete.
    pub fn delete_file(&self, path: String) -> PyResult<()> {
        rt().block_on(None, async {
            let full_path = self.base_path.child_path(&Path::from(path));
            self.storage
                .delete(&full_path)
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to delete remote file: {}", e)))?;
            Ok(())
        })?
    }

    /// Return the size in bytes of a file in the object store.
    ///
    /// The path is interpreted relative to the session's `base_path`, matching
    /// the other session methods. This issues a single metadata (HEAD) request
    /// and reads no data. A missing object raises `OSError`, consistent with
    /// `read_range` and `download_file`.
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path relative to `base_path`.
    ///
    /// Returns
    /// -------
    /// int
    ///     The object size in bytes.
    pub fn size(&self, path: String) -> PyResult<u64> {
        rt().block_on(None, async {
            let full_path = self.base_path.child_path(&Path::from(path));
            self.storage
                .size(&full_path)
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to get remote file size: {}", e)))
        })?
    }

    /// Read a byte range from a file in the object store.
    ///
    /// The path is interpreted relative to the session's `base_path`, matching
    /// the other session methods. This issues a single ranged GET. Reading a
    /// missing object raises `OSError`, consistent with `download_file`.
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path relative to `base_path` to read from.
    /// offset : int
    ///     Byte offset at which to start reading.
    /// length : int
    ///     Number of bytes to read.
    ///
    /// Returns
    /// -------
    /// bytes
    ///     The requested byte range.
    pub fn read_range(&self, path: String, offset: usize, length: usize) -> PyResult<Vec<u8>> {
        let end = offset.checked_add(length).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Byte range overflow: offset={offset}, length={length}"
            ))
        })?;
        rt().block_on(None, async {
            let full_path = self.base_path.child_path(&Path::from(path));
            let bytes = self
                .storage
                .read_range(&full_path, offset as u64..end as u64)
                .await
                .map_err(|e| {
                    PyIOError::new_err(format!("Failed to read range from remote file: {}", e))
                })?;
            Ok(bytes.to_vec())
        })?
    }

    /// Download a file from object store to local filesystem
    ///
    /// Parameters
    /// ----------
    /// remote_path : str
    ///     Remote path relative to session's base_path
    /// local_path : str
    ///     Local file path where the file will be saved
    pub fn download_file(&self, remote_path: String, local_path: String) -> PyResult<()> {
        rt().block_on(None, async {
            let full_path = self.base_path.child_path(&Path::from(remote_path));
            let get_result = self
                .storage
                .read_object(&full_path)
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to get remote file: {}", e)))?;

            let mut stream = get_result.into_stream();
            let mut writer = tokio::fs::File::create(&local_path).await.map_err(|e| {
                PyIOError::new_err(format!("Failed to create local file {}: {}", local_path, e))
            })?;
            while let Some(chunk_result) = stream.next().await {
                let chunk = chunk_result.map_err(|e| {
                    PyIOError::new_err(format!("Failed to read chunk from remote: {}", e))
                })?;
                writer.write_all(&chunk).await.map_err(|e| {
                    PyIOError::new_err(format!("Failed to write chunk to local file: {}", e))
                })?;
            }

            writer
                .flush()
                .await
                .map_err(|e| PyIOError::new_err(format!("Failed to flush local file: {}", e)))?;

            Ok(())
        })?
    }
}

#[pyclass]
pub struct LanceFileReader {
    inner: Arc<FileReader>,
}

/// Unique id for cache scopes that must not be shared between readers.
static READER_CACHE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Namespace for metadata cache entries read through `object_store`.
///
/// Entries are scoped to the reader and never shared with other readers. An
/// immutable version returned by HEAD does not pin the footer and page GETs
/// that populate the cache, S3's `"null"` version is mutable, and ETags,
/// mtimes, and reused in-memory store addresses are not stable identities.
/// Reader-local entries cannot poison a later reader after a concurrent
/// replacement or version rollback.
fn metadata_cache_namespace(storage: &Storage) -> String {
    format!(
        "{}/reader:{}",
        storage.store_prefix,
        READER_CACHE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

impl LanceFileReader {
    async fn open(
        uri_or_path: String,
        storage_options: Option<HashMap<String, String>>,
        storage_options_provider: Option<Arc<dyn lance_io::storage::StorageOptionsProvider>>,
        columns: Option<Vec<String>>,
        session: Option<Session>,
    ) -> PyResult<Self> {
        let (storage, path) = storage_from_uri_or_path_with_provider(
            uri_or_path,
            storage_options,
            storage_options_provider,
        )
        .await?;
        Self::open_with_store(storage, path, columns, session).await
    }

    async fn open_with_store(
        storage: Arc<Storage>,
        path: Path,
        columns: Option<Vec<String>>,
        session: Option<Session>,
    ) -> PyResult<Self> {
        let no_cache;
        let scoped_cache;
        let cache = match &session {
            Some(session) => {
                let namespace = metadata_cache_namespace(&storage);
                scoped_cache = session
                    .inner
                    .file_metadata_cache()
                    .with_key_prefix(&namespace);
                &scoped_cache
            }
            None => {
                no_cache = LanceCache::no_cache();
                &no_cache
            }
        };

        let scheduler = ScanScheduler::new(
            storage.clone(),
            SchedulerConfig::new(2 * 1024 * 1024 * 1024),
        );
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .infer_error()?;
        let file_metadata = FileReader::read_all_metadata(&file)
            .await
            .map_err(|e| PyIOError::new_err(format!("Error reading file metadata: {}", e)))?;

        let mut base_projection = None;
        if let Some(columns) = columns {
            base_projection = Some(
                file_versions::reader_projection_from_column_names(
                    file_metadata.version(),
                    &file_metadata.file_schema,
                    &columns.iter().map(|s| s.as_str()).collect::<Vec<&str>>(),
                )
                .map_err(|e| PyIOError::new_err(format!("Error creating projection: {}", e)))?,
            );
        }

        let inner = FileReader::try_open_with_file_metadata(
            Arc::new(LanceEncodingsIo::new(file.clone())),
            path,
            base_projection,
            Arc::<DecoderPlugins>::default(),
            Arc::new(file_metadata),
            cache,
            FileReaderOptions::default(),
        )
        .await
        .infer_error()?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}

struct LanceReaderAdapter {
    stream: Pin<Box<dyn RecordBatchStream>>,
    is_finished: bool,
}

impl LanceReaderAdapter {
    fn finish_read(
        &mut self,
        result: PyResult<Option<lance::Result<RecordBatch>>>,
    ) -> Option<std::result::Result<RecordBatch, arrow::error::ArrowError>> {
        let batch = match result {
            Ok(batch) => batch,
            Err(error) => {
                self.is_finished = true;
                return Some(Err(arrow::error::ArrowError::ComputeError(format!(
                    "File read interrupted: {}",
                    crate::executor::error_message(error)
                ))));
            }
        };
        if batch.is_none() {
            self.is_finished = true;
        }
        batch.map(|b| b.map_err(|e| e.into()))
    }
}

impl Iterator for LanceReaderAdapter {
    type Item = std::result::Result<RecordBatch, arrow::error::ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_finished {
            return None;
        }
        let result = rt().block_on(None, self.stream.next());
        self.finish_read(result)
    }
}

impl RecordBatchReader for LanceReaderAdapter {
    fn schema(&self) -> std::sync::Arc<arrow_schema::Schema> {
        self.stream.schema().clone()
    }
}

impl LanceFileReader {
    fn read_stream(
        &mut self,
        params: ReadBatchParams,
        batch_size: u32,
        batch_readahead: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let inner = self.inner.clone();
        let stream = rt().block_on(None, async move {
            inner
                .read_stream(
                    params,
                    batch_size,
                    batch_readahead,
                    FilterExpression::no_filter(),
                )
                .await
                .infer_error()
        })??;
        Ok(PyArrowType(Box::new(LanceReaderAdapter {
            stream,
            is_finished: false,
        })))
    }
}

#[pymethods]
impl LanceFileReader {
    #[new]
    #[pyo3(signature=(path, storage_options=None, namespace_client=None, table_id=None, columns=None, session=None))]
    pub fn new(
        path: String,
        storage_options: Option<HashMap<String, String>>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        columns: Option<Vec<String>>,
        session: Option<Session>,
    ) -> PyResult<Self> {
        // Create storage options provider from namespace_client and table_id if both are provided
        let provider = if let (Some(ns_client), Some(tid)) = (&namespace_client, &table_id) {
            let ns_client = extract_namespace_arc(ns_client.py(), ns_client)?;
            Some(Arc::new(LanceNamespaceStorageOptionsProvider::new(
                ns_client,
                tid.clone(),
            ))
                as Arc<dyn lance_io::storage::StorageOptionsProvider>)
        } else {
            None
        };
        rt().block_on(
            None,
            Self::open(path, storage_options, provider, columns, session),
        )?
    }

    pub fn read_all(
        &mut self,
        batch_size: u32,
        batch_readahead: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        self.read_stream(
            lance_io::ReadBatchParams::RangeFull,
            batch_size,
            batch_readahead,
        )
    }

    pub fn read_range(
        &mut self,
        offset: u64,
        num_rows: u64,
        batch_size: u32,
        batch_readahead: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let end = offset.checked_add(num_rows).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Row range overflow: offset={offset}, num_rows={num_rows}"
            ))
        })?;
        let start = usize::try_from(offset).map_err(|_| {
            PyValueError::new_err(format!("Row offset {offset} does not fit in usize"))
        })?;
        let end = usize::try_from(end).map_err(|_| {
            PyValueError::new_err(format!("Row range end {end} does not fit in usize"))
        })?;
        self.read_stream(
            lance_io::ReadBatchParams::Range(start..end),
            batch_size,
            batch_readahead,
        )
    }

    pub fn take_rows(
        &mut self,
        row_indices: Vec<u64>,
        batch_size: u32,
        batch_readahead: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        // The reader takes u32 indices; reject larger values instead of letting
        // them wrap around to a different, valid row.
        let indices = row_indices
            .into_iter()
            .map(|idx| {
                u32::try_from(idx).map_err(|_| {
                    PyValueError::new_err(format!(
                        "take_rows supports row indices up to {}, got {idx}; use read_range \
                         for rows beyond that",
                        u32::MAX
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let indices_arr = UInt32Array::from(indices);
        self.read_stream(
            lance_io::ReadBatchParams::Indices(indices_arr),
            batch_size,
            batch_readahead,
        )
    }

    pub fn metadata(&mut self, py: Python) -> LanceFileMetadata {
        let inner_meta = self.inner.metadata();
        LanceFileMetadata::new(inner_meta, py)
    }

    pub fn file_statistics(&self) -> LanceFileStatistics {
        let inner_stat = self.inner.file_statistics();
        LanceFileStatistics::new(&inner_stat)
    }

    pub fn read_global_buffer(&mut self, index: u32) -> PyResult<Vec<u8>> {
        let buffer_bytes = rt()
            .runtime
            .block_on(self.inner.read_global_buffer(index))
            .infer_error()?;
        Ok(buffer_bytes.to_vec())
    }

    pub fn num_rows(&mut self) -> u64 {
        self.inner.num_rows()
    }
}

#[pyfunction(name = "stable_version")]
pub fn stable_version() -> PyResult<String> {
    Ok(LanceFileVersion::Stable.resolve().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_file_read_is_terminal_error() {
        Python::initialize();
        let stream = lance_io::stream::RecordBatchStreamAdapter::new(
            Arc::new(arrow_schema::Schema::empty()),
            futures::stream::pending(),
        );
        let mut reader = LanceReaderAdapter {
            stream: Box::pin(stream),
            is_finished: false,
        };
        let error = reader
            .finish_read(Err(pyo3::exceptions::PyKeyboardInterrupt::new_err(
                "injected interrupt",
            )))
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("interrupted"));
        assert!(reader.next().is_none());
    }

    #[test]
    fn test_lance_file_statistics_repr_empty() {
        let stats = LanceFileStatistics { columns: vec![] };

        let repr_str = stats.__repr__();
        assert_eq!(repr_str, "FileStatistics(columns=[])");
    }

    #[test]
    fn test_lance_file_statistics_repr_single_column() {
        let stats = LanceFileStatistics {
            columns: vec![LanceColumnStatistics {
                num_pages: 5,
                size_bytes: 1024,
            }],
        };

        let repr_str = stats.__repr__();
        assert_eq!(
            repr_str,
            "FileStatistics(columns=[ColumnStatistics(num_pages=5, size_bytes=1024)])"
        );
    }

    #[test]
    fn test_lance_file_statistics_repr_multiple_columns() {
        let stats = LanceFileStatistics {
            columns: vec![
                LanceColumnStatistics {
                    num_pages: 5,
                    size_bytes: 1024,
                },
                LanceColumnStatistics {
                    num_pages: 3,
                    size_bytes: 512,
                },
            ],
        };

        let repr_str = stats.__repr__();
        assert_eq!(
            repr_str,
            "FileStatistics(columns=[ColumnStatistics(num_pages=5, size_bytes=1024), ColumnStatistics(num_pages=3, size_bytes=512)])"
        );
    }

    #[test]
    fn test_lance_column_statistics_repr() {
        let column_stats = LanceColumnStatistics {
            num_pages: 10,
            size_bytes: 2048,
        };

        let repr_str = column_stats.__repr__();
        assert_eq!(repr_str, "ColumnStatistics(num_pages=10, size_bytes=2048)");
    }
}

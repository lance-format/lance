// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::conversions::extract_namespace_info;
use super::refs::transform_jref_to_ref;
use super::{BlockingDataset, NATIVE_DATASET};
use crate::arrow_compat::{
    has_narrowable_decimal, narrow_reader_for_lance, reject_java_narrow_decimals,
};
use crate::block_on;
use crate::error::{Error, Result, catch_panic};
use crate::ffi::JNIEnvExt;
use crate::session::session_from_handle;
use crate::traits::{FromJObjectWithEnv, FromJString, IntoJava, import_vec_to_rust};
use crate::utils::{
    extract_base_store_params, extract_storage_options, extract_write_params, to_rust_map,
};
use arrow::array::RecordBatchReader;
use arrow::datatypes::Schema;
use arrow::ffi::FFI_ArrowSchema;
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::ffi_stream::FFI_ArrowArrayStream;
use arrow::record_batch::RecordBatchIterator;
use jni::JNIEnv;
use jni::objects::{JMap, JObject, JString, JValue};
use jni::sys::{jboolean, jlong};
use lance::Error as LanceError;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::refs::Ref;
use lance::dataset::transaction::Operation;
use lance::dataset::{
    Dataset, FeatureChange, ReadParams, WriteDestination, WriteMode, WriteParams,
};
use lance::io::commit::namespace_manifest::LanceNamespaceExternalManifestStore;
use lance::io::{Storage, StorageParams};
use lance::session::Session as LanceSession;
use lance_io::storage::StorageRegistry;
use lance_io::storage::{LanceNamespaceStorageOptionsProvider, StorageOptionsProvider};
use lance_namespace::LanceNamespace;
use lance_table::io::commit::CommitHandler;
use lance_table::io::commit::ManifestLocation;
use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
use std::collections::HashMap;
use std::iter::empty;
use std::sync::Arc;

impl BlockingDataset {
    /// Get the initial storage options used to open this dataset.
    ///
    /// Returns the options that were provided when the dataset was opened,
    /// without any refresh from the provider. Returns None if no storage options
    /// were provided.
    pub fn initial_storage_options(&self) -> Option<HashMap<String, String>> {
        self.inner.initial_storage_options().cloned()
    }

    /// Get the latest storage options, potentially refreshed from the provider.
    ///
    /// If a storage options provider was configured and credentials are expiring,
    /// this will refresh them.
    pub fn latest_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
        block_on(async { self.inner.latest_storage_options().await })
            .map(|opt| opt.map(|opts| opts.0))
            .map_err(|e| Error::io_error(e.to_string()))
    }

    pub fn drop(uri: &str, storage_options: HashMap<String, String>) -> Result<()> {
        block_on(async move {
            let registry = Arc::new(StorageRegistry::default());
            let storage_params = StorageParams {
                storage_options_accessor: Some(Arc::new(
                    lance::io::StorageOptionsAccessor::with_static_options(storage_options),
                )),
                ..Default::default()
            };
            let (storage, path) = Storage::from_uri_and_params(registry, uri, &storage_params)
                .await
                .map_err(|e| Error::io_error(e.to_string()))?;
            lance::dataset::validate_dataset_root_for_drop(&storage, &path)
                .await
                .map_err(|e| Error::input_error(e.to_string()))?;
            storage
                .remove_dir_all(path)
                .await
                .map_err(|e| Error::io_error(e.to_string()))
        })
    }

    pub fn list_manifest_locations(
        uri: &str,
        storage_options: HashMap<String, String>,
    ) -> Result<Vec<ManifestLocation>> {
        let accessor = (!storage_options.is_empty()).then(|| {
            Arc::new(lance::io::StorageOptionsAccessor::with_static_options(
                storage_options,
            ))
        });
        let params = ReadParams {
            store_params: Some(StorageParams {
                storage_options_accessor: accessor,
                ..Default::default()
            }),
            ..Default::default()
        };
        Ok(block_on(
            DatasetBuilder::from_uri(uri)
                .with_read_params(params)
                .list_manifest_locations(),
        )?)
    }

    pub fn write<'a>(
        reader: impl RecordBatchReader + Send + 'static,
        dest: impl Into<WriteDestination<'a>>,
        params: Option<WriteParams>,
    ) -> Result<Self> {
        let inner = block_on(Dataset::write(reader, dest, params))?;
        Ok(Self { inner })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open(
        uri: &str,
        reference: Option<Ref>,
        block_size: Option<i32>,
        index_cache_size_bytes: i64,
        metadata_cache_size_bytes: i64,
        storage_options: HashMap<String, String>,
        base_store_params: HashMap<String, StorageParams>,
        serialized_manifest: Option<&[u8]>,
        storage_options_provider: Option<Arc<dyn StorageOptionsProvider>>,
        session: Option<Arc<LanceSession>>,
        namespace: Option<Arc<dyn LanceNamespace>>,
        table_id: Option<Vec<String>>,
        namespace_client_managed_versioning: bool,
    ) -> Result<Self> {
        // Create storage options accessor from storage_options and provider
        let accessor = match (storage_options.is_empty(), storage_options_provider) {
            (false, Some(provider)) => Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_initial_and_provider(
                    storage_options,
                    provider,
                ),
            )),
            (false, None) => Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_static_options(storage_options),
            )),
            (true, Some(provider)) => Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_provider(provider),
            )),
            (true, None) => None,
        };

        let store_params = StorageParams {
            block_size: block_size.map(|size| size as usize),
            storage_options_accessor: accessor,
            ..Default::default()
        };
        let params = ReadParams {
            index_cache_size_bytes: index_cache_size_bytes as usize,
            metadata_cache_size_bytes: metadata_cache_size_bytes as usize,
            store_params: Some(store_params),
            session,
            ..Default::default()
        };

        let mut builder = DatasetBuilder::from_uri(uri).with_read_params(params);

        for (base_path, store_params) in base_store_params {
            builder = builder.with_base_store_params(base_path, store_params);
        }

        builder = match reference {
            Some(Ref::VersionNumber(version)) | Some(Ref::Version(None, Some(version))) => {
                builder.with_version(version)
            }
            Some(Ref::Version(Some(branch), version)) => builder.with_branch(&branch, version),
            Some(Ref::Tag(tag)) => builder.with_tag(&tag),
            Some(Ref::Version(None, None)) | None => builder,
        };

        if let Some(serialized_manifest) = serialized_manifest {
            builder = builder.with_serialized_manifest(serialized_manifest)?;
        }

        // Set up namespace commit handler only if namespace manages versioning
        if namespace_client_managed_versioning
            && let (Some(namespace_client), Some(tid)) = (namespace, table_id)
        {
            let external_store =
                LanceNamespaceExternalManifestStore::for_table_uri(namespace_client, tid, uri)?;
            let commit_handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(external_store),
            });
            builder = builder.with_commit_handler(commit_handler);
        }

        let inner = block_on(builder.load())?;
        Ok(Self { inner })
    }

    pub fn commit(
        uri: &str,
        operation: Operation,
        read_version: Option<u64>,
        storage_options: HashMap<String, String>,
    ) -> Result<Self> {
        let accessor = if storage_options.is_empty() {
            None
        } else {
            Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_static_options(storage_options),
            ))
        };
        let inner = block_on(Dataset::commit(
            uri,
            operation,
            read_version,
            Some(StorageParams {
                storage_options_accessor: accessor,
                ..Default::default()
            }),
            None,
            Default::default(),
            false,
        ))?;
        Ok(Self { inner })
    }
}

///////////////////
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_org_lance_Dataset_createWithFfiSchema<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    arrow_schema_addr: jlong,
    path: JString,
    max_rows_per_file: JObject,        // Optional<Integer>
    max_rows_per_group: JObject,       // Optional<Integer>
    max_bytes_per_file: JObject,       // Optional<Long>
    mode: JObject,                     // Optional<String>
    enable_stable_row_ids: JObject,    // Optional<Boolean>
    enable_table_uuid: jboolean,       // Assign a UUID on creation only
    edition: JObject,                  // Optional<String>
    features: JObject,                 // List<String>
    data_storage_version: JObject,     // Optional<String>
    enable_v2_manifest_paths: JObject, // Optional<Boolean>
    storage_options_obj: JObject,      // Map<String, String>
    base_store_params_obj: JObject,    // Map<String, Map<String, String>>
    initial_bases: JObject,
    target_bases: JObject,
    allow_external_blob_outside_bases: JObject, // Optional<Boolean>
    blob_pack_file_size_threshold: JObject,     // Optional<Long>
    file_write_options: JObject,                // FileWriteOptions
    namespace_obj: JObject,                     // LanceNamespace (can be null)
    table_id_obj: JObject,                      // List<String> (can be null)
    namespace_client_managed_versioning: jboolean, // Whether namespace manages versioning
    enable_namespace_storage_options: jboolean, // Whether to install namespace storage options provider
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_create_with_ffi_schema(
            &mut env,
            arrow_schema_addr,
            path,
            max_rows_per_file,
            max_rows_per_group,
            max_bytes_per_file,
            mode,
            enable_stable_row_ids,
            enable_table_uuid,
            edition,
            features,
            data_storage_version,
            enable_v2_manifest_paths,
            storage_options_obj,
            base_store_params_obj,
            initial_bases,
            target_bases,
            allow_external_blob_outside_bases,
            blob_pack_file_size_threshold,
            file_write_options,
            namespace_obj,
            table_id_obj,
            namespace_client_managed_versioning != 0,
            enable_namespace_storage_options != 0,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_create_with_ffi_schema<'local>(
    env: &mut JNIEnv<'local>,
    arrow_schema_addr: jlong,
    path: JString,
    max_rows_per_file: JObject,        // Optional<Integer>
    max_rows_per_group: JObject,       // Optional<Integer>
    max_bytes_per_file: JObject,       // Optional<Long>
    mode: JObject,                     // Optional<String>
    enable_stable_row_ids: JObject,    // Optional<Boolean>
    enable_table_uuid: jboolean,       // Assign a UUID on creation only
    edition: JObject,                  // Optional<String>
    features: JObject,                 // List<String>
    data_storage_version: JObject,     // Optional<String>
    enable_v2_manifest_paths: JObject, // Optional<Boolean>
    storage_options_obj: JObject,      // Map<String, String>
    base_store_params_obj: JObject,    // Map<String, Map<String, String>>
    initial_bases: JObject,
    target_bases: JObject,
    allow_external_blob_outside_bases: JObject, // Optional<Boolean>
    blob_pack_file_size_threshold: JObject,     // Optional<Long>
    file_write_options: JObject,                // FileWriteOptions
    namespace_obj: JObject,                     // LanceNamespace (can be null)
    table_id_obj: JObject,                      // List<String> (can be null)
    namespace_client_managed_versioning: bool,  // Whether namespace manages versioning
    enable_namespace_storage_options: bool, // Whether to install namespace storage options provider
) -> Result<JObject<'local>> {
    let c_schema_ptr = arrow_schema_addr as *mut FFI_ArrowSchema;
    let c_schema = unsafe { FFI_ArrowSchema::from_raw(c_schema_ptr) };
    let schema = Schema::try_from(&c_schema)?;

    // Create the namespace wrapper for commit handling and credential refresh (if provided)
    let namespace_info = extract_namespace_info(env, &namespace_obj, &table_id_obj)?;

    let reader = RecordBatchIterator::new(empty(), Arc::new(schema));
    create_dataset(
        env,
        path,
        max_rows_per_file,
        max_rows_per_group,
        max_bytes_per_file,
        mode,
        enable_stable_row_ids,
        enable_table_uuid,
        edition,
        features,
        data_storage_version,
        enable_v2_manifest_paths,
        storage_options_obj,
        base_store_params_obj,
        initial_bases,
        target_bases,
        allow_external_blob_outside_bases,
        blob_pack_file_size_threshold,
        file_write_options,
        reader,
        false, // Schema only, no Java-produced data to narrow or reject
        namespace_info,
        namespace_client_managed_versioning,
        enable_namespace_storage_options,
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_drop<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    path: JString<'local>,
    storage_options_obj: JObject<'local>,
) -> JObject<'local> {
    let path_str = ok_or_throw!(env, path.extract(&mut env));
    let storage_options =
        ok_or_throw!(env, extract_storage_options(&mut env, &storage_options_obj));
    ok_or_throw!(env, BlockingDataset::drop(&path_str, storage_options));
    JObject::null()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMigrateManifestPathsV2(
    mut env: JNIEnv,
    java_dataset: JObject,
) {
    ok_or_throw_without_return!(
        env,
        inner_native_migrate_manifest_paths_v2(&mut env, java_dataset)
    )
}

fn inner_native_migrate_manifest_paths_v2(env: &mut JNIEnv, java_dataset: JObject) -> Result<()> {
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.migrate_manifest_paths_v2())?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddBases(
    mut env: JNIEnv,
    java_dataset: JObject,
    new_bases: JObject,              // List<BasePath>
    transaction_properties: JObject, // Optional<Map<String, String>>
) {
    ok_or_throw_without_return!(
        env,
        inner_native_add_bases(&mut env, java_dataset, new_bases, transaction_properties)
    )
}

fn inner_native_add_bases(
    env: &mut JNIEnv,
    java_dataset: JObject,
    new_bases: JObject,
    transaction_properties: JObject,
) -> Result<()> {
    let new_bases = import_vec_to_rust(env, &new_bases, |env, base| base.extract_object(env))?;
    let transaction_properties = env.get_optional(&transaction_properties, |env, map_obj| {
        let jmap = JMap::from_env(env, &map_obj)?;
        to_rust_map(env, &jmap)
    })?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    let new_dataset = block_on(
        Arc::new(dataset_guard.inner.clone()).add_bases(new_bases, transaction_properties),
    )?;
    dataset_guard.inner = new_dataset;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMigrateToStableRowIds(
    mut env: JNIEnv,
    java_dataset: JObject,
) {
    ok_or_throw_without_return!(
        env,
        inner_native_migrate_to_stable_row_ids(&mut env, java_dataset)
    )
}

fn inner_native_migrate_to_stable_row_ids(env: &mut JNIEnv, java_dataset: JObject) -> Result<()> {
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.migrate_to_stable_row_ids())?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeUpdateFeatures(
    mut env: JNIEnv,
    java_dataset: JObject,
    edition: JObject, // Optional<String>
    enable: JObject,  // List<String>
    disable: JObject, // List<String>
) {
    ok_or_throw_without_return!(
        env,
        inner_native_update_features(&mut env, java_dataset, edition, enable, disable)
    )
}

fn inner_native_update_features(
    env: &mut JNIEnv,
    java_dataset: JObject,
    edition: JObject,
    enable: JObject,
    disable: JObject,
) -> Result<()> {
    let edition = env.get_string_opt(&edition)?;
    let enable = env.get_strings(&enable)?;
    let disable = env.get_strings(&disable)?;
    let change = FeatureChange::parse(edition.as_deref(), &enable, &disable)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.update_features(&change))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetFeatures<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_native_features(&mut env, java_dataset))
}

fn inner_native_features<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let features = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.features()
    };
    let to_java = |value: Option<&str>| -> Result<JObject<'local>> {
        Ok(match value {
            Some(value) => env.new_string(value)?.into(),
            None => JObject::null(),
        })
    };
    let summary = to_java(Some(&features.to_string()))?;
    let edition = to_java(features.edition().map(|edition| edition.name()))?;
    let min_lance_version = to_java(features.min_lance_version().as_deref())?;
    let names = env.new_object("java/util/ArrayList", "()V", &[])?;
    for name in features.names() {
        let name = env.new_string(name)?;
        env.call_method(
            &names,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&name)],
        )?;
    }
    Ok(env.new_object(
        "org/lance/FeatureSet",
        "(Ljava/lang/String;Ljava/lang/String;Ljava/util/List;Ljava/lang/String;)V",
        &[
            JValue::Object(&summary),
            JValue::Object(&edition),
            JValue::Object(&names),
            JValue::Object(&min_lance_version),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMigrateToNonReusableFieldIds(
    mut env: JNIEnv,
    java_dataset: JObject,
) {
    ok_or_throw_without_return!(
        env,
        inner_native_migrate_to_non_reusable_field_ids(&mut env, java_dataset)
    )
}

fn inner_native_migrate_to_non_reusable_field_ids(
    env: &mut JNIEnv,
    java_dataset: JObject,
) -> Result<()> {
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.migrate_to_non_reusable_field_ids())?;
    Ok(())
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_org_lance_Dataset_createWithFfiStream<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    arrow_array_stream_addr: jlong,
    path: JString,
    max_rows_per_file: JObject,                    // Optional<Integer>
    max_rows_per_group: JObject,                   // Optional<Integer>
    max_bytes_per_file: JObject,                   // Optional<Long>
    mode: JObject,                                 // Optional<String>
    enable_stable_row_ids: JObject,                // Optional<Boolean>
    enable_table_uuid: jboolean,                   // Assign a UUID on creation only
    edition: JObject,                              // Optional<String>
    features: JObject,                             // List<String>
    data_storage_version: JObject,                 // Optional<String>
    enable_v2_manifest_paths: JObject,             // Optional<Boolean>
    storage_options_obj: JObject,                  // Map<String, String>
    base_store_params_obj: JObject,                // Map<String, Map<String, String>>
    initial_bases: JObject,                        // Optional<List<BasePath>>
    target_bases: JObject,                         // Optional<List<String>>
    allow_external_blob_outside_bases: JObject,    // Optional<Boolean>
    blob_pack_file_size_threshold: JObject,        // Optional<Long>
    file_write_options: JObject,                   // FileWriteOptions
    namespace_obj: JObject,                        // LanceNamespace (can be null)
    table_id_obj: JObject,                         // List<String> (can be null)
    namespace_client_managed_versioning: jboolean, // Whether namespace manages versioning
    enable_namespace_storage_options: jboolean, // Whether to install namespace storage options provider
) -> JObject<'local> {
    // Schema inference resumes worker panics here; unwinding across JNI would abort the JVM.
    let result = catch_panic("creating a dataset from an Arrow FFI stream", || {
        inner_create_with_ffi_stream(
            &mut env,
            arrow_array_stream_addr,
            path,
            max_rows_per_file,
            max_rows_per_group,
            max_bytes_per_file,
            mode,
            enable_stable_row_ids,
            enable_table_uuid,
            edition,
            features,
            data_storage_version,
            enable_v2_manifest_paths,
            storage_options_obj,
            base_store_params_obj,
            initial_bases,
            target_bases,
            allow_external_blob_outside_bases,
            blob_pack_file_size_threshold,
            file_write_options,
            namespace_obj,
            table_id_obj,
            namespace_client_managed_versioning != 0,
            enable_namespace_storage_options != 0,
        )
    });
    ok_or_throw!(env, result)
}

#[allow(clippy::too_many_arguments)]
fn inner_create_with_ffi_stream<'local>(
    env: &mut JNIEnv<'local>,
    arrow_array_stream_addr: jlong,
    path: JString,
    max_rows_per_file: JObject,                 // Optional<Integer>
    max_rows_per_group: JObject,                // Optional<Integer>
    max_bytes_per_file: JObject,                // Optional<Long>
    mode: JObject,                              // Optional<String>
    enable_stable_row_ids: JObject,             // Optional<Boolean>
    enable_table_uuid: jboolean,                // Assign a UUID on creation only
    edition: JObject,                           // Optional<String>
    features: JObject,                          // List<String>
    data_storage_version: JObject,              // Optional<String>
    enable_v2_manifest_paths: JObject,          // Optional<Boolean>
    storage_options_obj: JObject,               // Map<String, String>
    base_store_params_obj: JObject,             // Map<String, Map<String, String>>
    initial_bases: JObject,                     // Optional<List<BasePath>>
    target_bases: JObject,                      // Optional<List<String>>
    allow_external_blob_outside_bases: JObject, // Optional<Boolean>
    blob_pack_file_size_threshold: JObject,     // Optional<Long>
    file_write_options: JObject,                // FileWriteOptions
    namespace_obj: JObject,                     // LanceNamespace (can be null)
    table_id_obj: JObject,                      // List<String> (can be null)
    namespace_client_managed_versioning: bool,  // Whether namespace manages versioning
    enable_namespace_storage_options: bool, // Whether to install namespace storage options provider
) -> Result<JObject<'local>> {
    let stream_ptr = arrow_array_stream_addr as *mut FFI_ArrowArrayStream;
    let reader = unsafe { ArrowArrayStreamReader::from_raw(stream_ptr) }?;

    // Create the namespace wrapper for commit handling (if provided)
    let namespace_info = extract_namespace_info(env, &namespace_obj, &table_id_obj)?;

    create_dataset(
        env,
        path,
        max_rows_per_file,
        max_rows_per_group,
        max_bytes_per_file,
        mode,
        enable_stable_row_ids,
        enable_table_uuid,
        edition,
        features,
        data_storage_version,
        enable_v2_manifest_paths,
        storage_options_obj,
        base_store_params_obj,
        initial_bases,
        target_bases,
        allow_external_blob_outside_bases,
        blob_pack_file_size_threshold,
        file_write_options,
        reader,
        true,
        namespace_info,
        namespace_client_managed_versioning,
        enable_namespace_storage_options,
    )
}

type BoxedReader = Box<dyn RecordBatchReader + Send>;

/// Resolves the stream a Java caller wants to write, before it reaches the Lance writer.
///
/// Arrow Java has no 32/64-bit decimal vector, so a Java stream never carries real
/// Decimal32/64 data. For an append, Decimal128 values, top-level or nested, that line up with
/// Decimal32/64 values of the existing dataset are narrowed to them. Every other mode, and an
/// append that creates the dataset, rejects Decimal32/64 in the stream.
///
/// Returns the stream to write and, when the dataset exists, the handle to write into so it is
/// not opened twice.
fn prepare_java_stream(
    reader: BoxedReader,
    path: &str,
    params: &WriteParams,
) -> Result<(BoxedReader, Option<Arc<Dataset>>)> {
    let source = reader.schema();
    reject_java_narrow_decimals(&source)?;
    if !matches!(params.mode, WriteMode::Append)
        || !has_narrowable_decimal(&source)
        // The URI writer checks that s3+ddb and a custom commit handler
        // are mutually exclusive; the dataset-handle writer skips that check.
        || (params.commit_handler.is_some() && path.starts_with("s3+ddb"))
    {
        return Ok((reader, None));
    }

    let existing = block_on(
        DatasetBuilder::from_uri(path)
            .with_write_params(params.clone())
            .load(),
    );
    match existing {
        Ok(dataset) => {
            let target: Schema = dataset.schema().into();
            let reader = narrow_reader_for_lance(reader, &target)?;
            Ok((reader, Some(Arc::new(dataset))))
        }
        Err(LanceError::DatasetNotFound { .. } | LanceError::NotFound { .. }) => Ok((reader, None)),
        Err(err) => Err(err.into()),
    }
}

/// Creates a dataset from a record batch reader.
///
/// When `namespace_info` is provided and `enable_namespace_storage_options` is true, sets up the
/// storage options provider for credential refresh. When `namespace_client_managed_versioning` is
/// true, sets up the commit handler for namespace-managed versioning.
#[allow(clippy::too_many_arguments)]
fn create_dataset<'local>(
    env: &mut JNIEnv<'local>,
    path: JString,
    max_rows_per_file: JObject,
    max_rows_per_group: JObject,
    max_bytes_per_file: JObject,
    mode: JObject,
    enable_stable_row_ids: JObject,
    enable_table_uuid: jboolean, // Assign a UUID on creation only
    edition: JObject,            // Optional<String>
    features: JObject,           // List<String>
    data_storage_version: JObject,
    enable_v2_manifest_paths: JObject,
    storage_options_obj: JObject,
    base_store_params_obj: JObject,
    initial_bases: JObject,
    target_bases: JObject,
    allow_external_blob_outside_bases: JObject,
    blob_pack_file_size_threshold: JObject,
    file_write_options: JObject,
    reader: impl RecordBatchReader + Send + 'static,
    is_java_stream: bool, // Whether `reader` carries data produced by Arrow Java
    namespace_info: Option<(Arc<dyn LanceNamespace>, Vec<String>)>,
    namespace_client_managed_versioning: bool,
    enable_namespace_storage_options: bool,
) -> Result<JObject<'local>> {
    let path_str = path.extract(env)?;

    let mut write_params = extract_write_params(
        env,
        &max_rows_per_file,
        &max_rows_per_group,
        &max_bytes_per_file,
        &mode,
        &enable_stable_row_ids,
        &data_storage_version,
        Some(&enable_v2_manifest_paths),
        &storage_options_obj,
        &base_store_params_obj,
        &initial_bases,
        &target_bases,
        &allow_external_blob_outside_bases,
        &blob_pack_file_size_threshold,
        &file_write_options,
    )?;

    write_params.enable_table_uuid = enable_table_uuid != 0;
    let edition = env.get_string_opt(&edition)?;
    let features = env.get_strings(&features)?;
    let disabled: &[String] = &[];
    write_params.features = FeatureChange::parse(edition.as_deref(), &features, disabled)?;

    // Set up namespace commit handler and storage options provider if namespace is provided
    if let Some((namespace, table_id)) = namespace_info {
        // Set up commit handler only if namespace manages versioning
        if namespace_client_managed_versioning {
            let external_store = LanceNamespaceExternalManifestStore::for_table_uri(
                namespace.clone(),
                table_id.clone(),
                &path_str,
            )?;
            let commit_handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(external_store),
            });
            write_params.commit_handler = Some(commit_handler);
        }

        // Set up storage options provider for credential refresh only when requested
        if enable_namespace_storage_options {
            let provider: Arc<dyn StorageOptionsProvider> = Arc::new(
                LanceNamespaceStorageOptionsProvider::new(namespace, table_id),
            );

            // Get existing storage options to combine with provider
            let storage_options: HashMap<String, String> =
                extract_storage_options(env, &storage_options_obj)?;

            let accessor = if storage_options.is_empty() {
                Arc::new(lance::io::StorageOptionsAccessor::with_provider(provider))
            } else {
                Arc::new(
                    lance::io::StorageOptionsAccessor::with_initial_and_provider(
                        storage_options,
                        provider,
                    ),
                )
            };
            let existing_params = write_params.store_params.take().unwrap_or_default();
            write_params.store_params = Some(StorageParams {
                storage_options_accessor: Some(accessor),
                ..existing_params
            });
        }
    }

    let dataset = if is_java_stream {
        let (reader, existing) = prepare_java_stream(Box::new(reader), &path_str, &write_params)?;
        match existing {
            Some(existing) => BlockingDataset::write(reader, existing, Some(write_params))?,
            None => BlockingDataset::write(reader, &path_str, Some(write_params))?,
        }
    } else {
        BlockingDataset::write(reader, &path_str, Some(write_params))?
    };
    dataset.into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_releaseNativeDataset(mut env: JNIEnv, obj: JObject) {
    ok_or_throw_without_return!(env, inner_release_native_dataset(&mut env, obj))
}

fn inner_release_native_dataset(env: &mut JNIEnv, obj: JObject) -> Result<()> {
    let dataset: BlockingDataset = unsafe { env.take_rust_field(obj, NATIVE_DATASET)? };
    dataset.close();
    Ok(())
}

//////////////////
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_openNative<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    path: JString,
    version_obj: JObject,    // Optional<Long>
    ref_obj: JObject,        // Optional<Ref>
    block_size_obj: JObject, // Optional<Integer>
    index_cache_size_bytes: jlong,
    metadata_cache_size_bytes: jlong,
    storage_options_obj: JObject,                  // Map<String, String>
    base_store_params_obj: JObject,                // Map<String, Map<String, String>>
    serialized_manifest: JObject,                  // Optional<ByteBuffer>
    session_handle: jlong,                         // Session handle, 0 means no session
    namespace_obj: JObject,                        // LanceNamespace object, null if no namespace
    table_id_obj: JObject,                         // List<String>, null if no namespace
    namespace_client_managed_versioning: jboolean, // Whether namespace manages versioning
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_open_native(
            &mut env,
            path,
            version_obj,
            ref_obj,
            block_size_obj,
            index_cache_size_bytes,
            metadata_cache_size_bytes,
            storage_options_obj,
            base_store_params_obj,
            serialized_manifest,
            session_handle,
            namespace_obj,
            table_id_obj,
            namespace_client_managed_versioning != 0,
        )
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_listManifestLocationsNative<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    path: JString,
    storage_options_obj: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_list_manifest_locations(&mut env, path, storage_options_obj)
    )
}

fn inner_list_manifest_locations<'local>(
    env: &mut JNIEnv<'local>,
    path: JString,
    storage_options_obj: JObject,
) -> Result<JObject<'local>> {
    let path: String = path.extract(env)?;
    let storage_options = JMap::from_env(env, &storage_options_obj)?;
    let storage_options = to_rust_map(env, &storage_options)?;
    let locations = BlockingDataset::list_manifest_locations(&path, storage_options)?;
    let list = env.new_object("java/util/ArrayList", "()V", &[])?;
    for location in locations {
        env.with_local_frame(8, |env| {
            let java_location = location.into_java(env)?;
            env.call_method(
                &list,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValue::Object(&java_location)],
            )?;
            Ok::<(), Error>(())
        })?;
    }
    Ok(list)
}

#[allow(clippy::too_many_arguments)]
fn inner_open_native<'local>(
    env: &mut JNIEnv<'local>,
    path: JString,
    version_obj: JObject,    // Optional<Long>
    ref_obj: JObject,        // Optional<Ref>
    block_size_obj: JObject, // Optional<Integer>
    index_cache_size_bytes: jlong,
    metadata_cache_size_bytes: jlong,
    storage_options_obj: JObject,              // Map<String, String>
    base_store_params_obj: JObject,            // Map<String, Map<String, String>>
    serialized_manifest: JObject,              // Optional<ByteBuffer>
    session_handle: jlong,                     // Session handle, 0 means no session
    namespace_obj: JObject,                    // LanceNamespace object, null if no namespace
    table_id_obj: JObject,                     // List<String>, null if no namespace
    namespace_client_managed_versioning: bool, // Whether namespace manages versioning
) -> Result<JObject<'local>> {
    let path_str: String = path.extract(env)?;
    let version = env.get_u64_bits_opt(&version_obj)?;
    // ReadOptions.Builder rejects setting both, so at most one of them is present.
    let reference = env
        .get_optional(&ref_obj, |env, jref| transform_jref_to_ref(jref, env))?
        .or(version.map(Ref::from));
    let block_size = env.get_int_opt(&block_size_obj)?;
    let jmap = JMap::from_env(env, &storage_options_obj)?;
    let storage_options = to_rust_map(env, &jmap)?;
    let base_store_params = extract_base_store_params(env, &base_store_params_obj)?;

    // Extract namespace and table_id if provided (before get_bytes_opt which holds borrow)
    let namespace_info = extract_namespace_info(env, &namespace_obj, &table_id_obj)?;
    let (namespace, table_id) = match namespace_info {
        Some((ns, tid)) => (Some(ns), Some(tid)),
        None => (None, None),
    };

    // When namespace is provided, automatically create a storage options provider
    // for credential refresh
    let storage_options_provider_arc: Option<Arc<dyn StorageOptionsProvider>> =
        if let (Some(ns), Some(tid)) = (namespace.clone(), table_id.clone()) {
            Some(Arc::new(LanceNamespaceStorageOptionsProvider::new(ns, tid)))
        } else {
            None
        };

    let serialized_manifest = env.get_bytes_opt(&serialized_manifest)?;

    // Convert session handle to Arc<LanceSession> if provided
    let session = session_from_handle(session_handle);

    let dataset = BlockingDataset::open(
        &path_str,
        reference,
        block_size,
        index_cache_size_bytes,
        metadata_cache_size_bytes,
        storage_options,
        base_store_params,
        serialized_manifest,
        storage_options_provider_arc,
        session,
        namespace,
        table_id,
        namespace_client_managed_versioning,
    )?;
    dataset.into_java(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field};
    use lance_table::io::commit::RenameCommitHandler;

    #[test]
    fn append_with_conflicting_commit_handlers_leaves_validation_to_uri_writer() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "amount",
            DataType::Decimal128(18, 2),
            true,
        )]));
        let reader = Box::new(RecordBatchIterator::new(std::iter::empty(), schema));
        let params = WriteParams {
            mode: WriteMode::Append,
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            ..Default::default()
        };
        // An incomplete URI makes an early dataset open fail without network I/O.
        let (_, existing) = prepare_java_stream(reader, "s3+ddb://", &params).unwrap();
        assert!(existing.is_none());
    }
}

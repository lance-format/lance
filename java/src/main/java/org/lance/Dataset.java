/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.lance;

import org.lance.cleanup.CleanupExplanation;
import org.lance.cleanup.CleanupPolicy;
import org.lance.cleanup.RemovalStats;
import org.lance.compaction.CompactionOptions;
import org.lance.compaction.PackEvacuationMetrics;
import org.lance.compaction.PackEvacuationOptions;
import org.lance.delta.DatasetDelta;
import org.lance.expire.ExpireVersionsPlan;
import org.lance.expire.ExpireVersionsPolicy;
import org.lance.expire.ExpireVersionsStats;
import org.lance.file.FileWriteOptions;
import org.lance.index.DistanceType;
import org.lance.index.Index;
import org.lance.index.IndexBuildProgress;
import org.lance.index.IndexCriteria;
import org.lance.index.IndexDescription;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexSegmentStatistics;
import org.lance.index.IndexType;
import org.lance.index.OptimizeOptions;
import org.lance.index.PrewarmOptions;
import org.lance.index.scalar.ZoneStats;
import org.lance.index.vector.IvfPartitionAssignments;
import org.lance.index.vector.RefinedVectorCandidate;
import org.lance.index.vector.VectorIndexCandidates;
import org.lance.ipc.DataStatistics;
import org.lance.ipc.FragmentSlice;
import org.lance.ipc.FtsGlobalStatistics;
import org.lance.ipc.FtsQueryOptions;
import org.lance.ipc.FullTextQuery;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.ScanOptions;
import org.lance.memwal.InitializeMemWalParams;
import org.lance.memwal.MemWalIndexDetails;
import org.lance.memwal.ShardWriter;
import org.lance.memwal.ShardWriterConfig;
import org.lance.merge.MergeInsertAnalysis;
import org.lance.merge.MergeInsertParams;
import org.lance.merge.MergeInsertResult;
import org.lance.merge.UncommittedMergeInsertResult;
import org.lance.namespace.LanceNamespace;
import org.lance.operation.UpdateConfig;
import org.lance.operation.UpdateMap;
import org.lance.schema.BatchUdf;
import org.lance.schema.BatchUdfBridge;
import org.lance.schema.ColumnAlteration;
import org.lance.schema.LanceSchema;
import org.lance.schema.SqlExpressions;
import org.lance.update.UpdateParams;
import org.lance.update.UpdateResult;
import org.lance.util.JsonUtils;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.Text;

import java.io.ByteArrayInputStream;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.ReadableByteChannel;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import java.util.stream.Collectors;

/**
 * Class representing a Lance dataset, interfacing with the native lance library. This class
 * provides functionality to open and manage datasets with native code. The native library is loaded
 * statically and utilized through native methods. It implements the {@link java.io.Closeable}
 * interface to ensure proper resource management.
 *
 * <p>Arrow Java has no 32 or 64-bit decimal vector. Data read from Lance (scans, take, sample,
 * namespace queries) carries Decimal32 and Decimal64 columns as Decimal128 with the same precision
 * and scale. Appending to an existing dataset, merge insert, fragment column updates, {@link
 * ShardWriter#put(ArrowReader, long)}, and data overlays ({@link
 * org.lance.fragment.OverlayWriter#writeBatch(org.apache.arrow.vector.VectorSchemaRoot)}) accept
 * Decimal128 values for Decimal32 and Decimal64 values of the same scale, at the top level or
 * inside structs, lists, large lists, fixed-size lists and maps. Struct children are matched by
 * name. Fragment writes also accept these values when the target schema is supplied through {@link
 * WriteFragmentBuilder#schema(LanceSchema)}. Adding columns from an Arrow stream accepts Decimal128
 * values for new top-level Decimal32 and Decimal64 columns declared through {@link
 * #addColumns(ArrowArrayStream, Schema, Optional)}. A value outside the target precision throws
 * {@link IllegalArgumentException}. Input data that declares a Decimal32 or Decimal64 field throws
 * {@link UnsupportedOperationException}.
 */
public class Dataset implements Closeable {
  static {
    JniLoader.ensureLoaded();
  }

  private long nativeDatasetHandle;

  private volatile BufferAllocator allocator;
  // Default opens give checkouts independent allocation budgets. Direct commits share the source's.
  private boolean separateDerivedAllocators;
  private OwnedAllocator ownedAllocator;
  private Session session;
  private boolean ownsSession = false;
  private final Object sessionLock = new Object();

  /**
   * Serializes index builds that commit on this handle. Acquire the lifecycle read lock first so a
   * queued close cannot deadlock a reentrant read-lock owner.
   */
  private final ReentrantLock indexBuildLock = new ReentrantLock();

  private final LockManager lockManager = new LockManager(this);

  private Dataset() {}

  private static final class OwnedAllocator {
    final BufferAllocator root;
    final AtomicInteger references = new AtomicInteger(1);

    OwnedAllocator(BufferAllocator root) {
      this.root = root;
    }
  }

  /**
   * Creates a builder for writing a dataset.
   *
   * <p>This builder supports writing datasets either directly to a URI or through a LanceNamespace.
   * Data can be provided via reader() or stream() methods.
   *
   * <p>Example usage with URI and reader:
   *
   * <pre>{@code
   * Dataset dataset = Dataset.write()
   *     .reader(myReader)
   *     .uri("s3://bucket/table.lance")
   *     .mode(WriteMode.CREATE)
   *     .execute();
   * }</pre>
   *
   * <p>Example usage with namespaceClient and empty table:
   *
   * <pre>{@code
   * Dataset dataset = Dataset.write()
   *     .schema(mySchema)
   *     .namespaceClient(myNamespaceClient)
   *     .tableId(Arrays.asList("my_table"))
   *     .mode(WriteMode.CREATE)
   *     .execute();
   * }</pre>
   *
   * @return A new WriteDatasetBuilder instance
   */
  public static WriteDatasetBuilder write() {
    return new WriteDatasetBuilder();
  }

  /**
   * Creates an empty dataset.
   *
   * @param allocator the buffer allocator
   * @param path dataset uri
   * @param schema dataset schema
   * @param params write params
   * @return Dataset
   * @deprecated Use {@link #write()} builder instead. For example: {@code
   *     Dataset.write().allocator(allocator).schema(schema).uri(path)
   *     .mode(WriteMode.CREATE).execute()}
   */
  @Deprecated
  public static Dataset create(
      BufferAllocator allocator, String path, Schema schema, WriteParams params) {
    return create(allocator, path, schema, params, null, null, false, false);
  }

  /**
   * Creates an empty dataset with optional namespace client support for managed versioning and
   * credential refresh.
   *
   * <p>When namespaceClient and tableId are provided and enableNamespaceStorageOptions is true, the
   * Rust side creates a storage options provider for credential refresh. When
   * namespaceClientManagedVersioning is true, the commit handler uses the namespace client's
   * create_table_version method for version tracking.
   *
   * @param allocator the buffer allocator
   * @param path dataset uri
   * @param schema dataset schema
   * @param params write params
   * @param namespaceClient optional namespace client for managed versioning and credential refresh
   *     (can be null)
   * @param tableId optional table identifier within the namespace client (can be null)
   * @param namespaceClientManagedVersioning whether namespace manages versioning (commits go
   *     through namespace API)
   * @param enableNamespaceStorageOptions whether to install a storage options provider backed by
   *     the namespace client
   * @return Dataset
   */
  static Dataset create(
      BufferAllocator allocator,
      String path,
      Schema schema,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning,
      boolean enableNamespaceStorageOptions) {
    Preconditions.checkNotNull(allocator);
    Preconditions.checkNotNull(path);
    Preconditions.checkNotNull(schema);
    Preconditions.checkNotNull(params);
    try (ArrowSchema arrowSchema = Utils.toFfi(schema, allocator)) {
      Dataset dataset =
          createWithFfiSchema(
              arrowSchema.memoryAddress(),
              path,
              params.getMaxRowsPerFile(),
              params.getMaxRowsPerGroup(),
              params.getMaxBytesPerFile(),
              params.getMode(),
              params.getEnableStableRowIds(),
              params.getEnableTableUUID(),
              params.getDataStorageVersion(),
              params.getEnableV2ManifestPaths(),
              params.getStorageOptions(),
              params.getBaseStoreParams(),
              params.getInitialBases(),
              params.getTargetBases(),
              params.getAllowExternalBlobOutsideBases(),
              params.getBlobPackFileSizeThreshold(),
              params.getFileWriteOptions(),
              namespaceClient,
              tableId,
              namespaceClientManagedVersioning,
              enableNamespaceStorageOptions,
              params.getColumnGroups().map(ColumnGroupMode::toRustString),
              params.getRegroupColumnGroups(),
              params.getColumnGroupSpecs());
      dataset.allocator = allocator;
      return dataset;
    }
  }

  /**
   * Create a dataset with given stream.
   *
   * @param allocator buffer allocator
   * @param stream arrow stream
   * @param path dataset uri
   * @param params write parameters
   * @return Dataset
   * @deprecated Use {@link #write()} builder instead.
   */
  @Deprecated
  public static Dataset create(
      BufferAllocator allocator, ArrowArrayStream stream, String path, WriteParams params) {
    return create(allocator, stream, path, params, null, null, false, false);
  }

  private static native Dataset createWithFfiSchema(
      long arrowSchemaMemoryAddress,
      String path,
      Optional<Integer> maxRowsPerFile,
      Optional<Integer> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<String> mode,
      Optional<Boolean> enableStableRowIds,
      boolean enableTableUUID,
      Optional<String> dataStorageVersion,
      Optional<Boolean> enableV2ManifestPaths,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<List<BasePath>> initialBases,
      Optional<List<String>> targetBases,
      Optional<Boolean> allowExternalBlobOutsideBases,
      Optional<Long> blobPackFileSizeThreshold,
      FileWriteOptions fileWriteOptions,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning,
      boolean enableNamespaceStorageOptions,
      Optional<String> columnGroups,
      Optional<Boolean> regroupColumnGroups,
      Optional<List<CreateColumnGroupSpec>> columnGroupSpecs);

  /**
   * Creates a dataset from an FFI arrow stream.
   *
   * @param arrowStreamMemoryAddress memory address of the arrow stream
   * @param path dataset uri
   * @param maxRowsPerFile max rows per file
   * @param maxRowsPerGroup max rows per group
   * @param maxBytesPerFile max bytes per file
   * @param mode write mode
   * @param enableStableRowIds whether to enable stable row ids
   * @param enableTableUUID whether to assign a persistent UUID on creation
   * @param dataStorageVersion data storage version
   * @param enableV2ManifestPaths whether to enable v2 manifest paths
   * @param storageOptions storage options
   * @param baseStoreParams runtime-only object store parameters keyed by base path URI
   * @param initialBases initial bases
   * @param targetBases target bases
   * @param allowExternalBlobOutsideBases whether blobs may reference paths outside registered bases
   * @param blobPackFileSizeThreshold blob pack file size threshold
   * @param fileWriteOptions file write options
   * @param namespaceClient optional namespace client for managed versioning and credential refresh
   *     (can be null)
   * @param tableId optional table identifier within the namespace client (can be null)
   * @param namespaceClientManagedVersioning whether namespace manages versioning (commits go
   *     through namespace API)
   * @param enableNamespaceStorageOptions whether to install a storage options provider backed by
   *     the namespace client
   * @param columnGroups column group layout, if any
   * @param regroupColumnGroups legacy automatic-regroup flag (rejected on grouped tables)
   * @param columnGroupSpecs explicit column-group layout for a create or grouped overwrite
   * @return Dataset
   */
  private static native Dataset createWithFfiStream(
      long arrowStreamMemoryAddress,
      String path,
      Optional<Integer> maxRowsPerFile,
      Optional<Integer> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<String> mode,
      Optional<Boolean> enableStableRowIds,
      boolean enableTableUUID,
      Optional<String> dataStorageVersion,
      Optional<Boolean> enableV2ManifestPaths,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<List<BasePath>> initialBases,
      Optional<List<String>> targetBases,
      Optional<Boolean> allowExternalBlobOutsideBases,
      Optional<Long> blobPackFileSizeThreshold,
      FileWriteOptions fileWriteOptions,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning,
      boolean enableNamespaceStorageOptions,
      Optional<String> columnGroups,
      Optional<Boolean> regroupColumnGroups,
      Optional<List<CreateColumnGroupSpec>> columnGroupSpecs);

  /**
   * Creates a dataset with optional namespace client support for managed versioning.
   *
   * <p>When namespaceClient and tableId are provided and enableNamespaceStorageOptions is true, the
   * Rust side will automatically create a storage options provider for credential refresh. When
   * namespaceClientManagedVersioning is true, the commit handler will use the namespace client's
   * create_table_version method for version tracking.
   *
   * @param allocator buffer allocator
   * @param stream arrow stream
   * @param path dataset uri
   * @param params write parameters
   * @param namespaceClient optional namespace client for managed versioning and credential refresh
   *     (can be null)
   * @param tableId optional table identifier within the namespace client (can be null)
   * @param namespaceClientManagedVersioning whether namespace manages versioning (commits go
   *     through namespace API)
   * @param enableNamespaceStorageOptions whether to install a storage options provider backed by
   *     the namespace client
   * @return Dataset
   */
  static Dataset create(
      BufferAllocator allocator,
      ArrowArrayStream stream,
      String path,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning,
      boolean enableNamespaceStorageOptions) {
    Preconditions.checkNotNull(allocator);
    Preconditions.checkNotNull(stream);
    Preconditions.checkNotNull(path);
    Preconditions.checkNotNull(params);
    Dataset dataset =
        createWithFfiStream(
            stream.memoryAddress(),
            path,
            params.getMaxRowsPerFile(),
            params.getMaxRowsPerGroup(),
            params.getMaxBytesPerFile(),
            params.getMode(),
            params.getEnableStableRowIds(),
            params.getEnableTableUUID(),
            params.getDataStorageVersion(),
            params.getEnableV2ManifestPaths(),
            params.getStorageOptions(),
            params.getBaseStoreParams(),
            params.getInitialBases(),
            params.getTargetBases(),
            params.getAllowExternalBlobOutsideBases(),
            params.getBlobPackFileSizeThreshold(),
            params.getFileWriteOptions(),
            namespaceClient,
            tableId,
            namespaceClientManagedVersioning,
            enableNamespaceStorageOptions,
            params.getColumnGroups().map(ColumnGroupMode::toRustString),
            params.getRegroupColumnGroups(),
            params.getColumnGroupSpecs());
    dataset.allocator = allocator;
    return dataset;
  }

  /**
   * Open a dataset from the specified path.
   *
   * @param path file path
   * @return Dataset
   * @deprecated Use {@link #open()} builder instead: {@code Dataset.open().uri(path).build()}
   */
  @Deprecated
  public static Dataset open(String path) {
    return open(null, true, path, new ReadOptions.Builder().build(), new HashMap<>(), null);
  }

  /**
   * Open a dataset from the specified path.
   *
   * @param path file path
   * @param options the open options
   * @return Dataset
   * @deprecated Use {@link #open()} builder instead: {@code
   *     Dataset.open().uri(path).readOptions(options).build()}
   */
  @Deprecated
  public static Dataset open(String path, ReadOptions options) {
    return open(null, true, path, options, options.getBaseStoreParams(), null);
  }

  /**
   * Open a dataset from the specified path.
   *
   * @param path file path
   * @param allocator Arrow buffer allocator
   * @return Dataset
   * @deprecated Use {@link #open()} builder instead: {@code
   *     Dataset.open().allocator(allocator).uri(path).build()}
   */
  @Deprecated
  public static Dataset open(String path, BufferAllocator allocator) {
    return open(allocator, path, new ReadOptions.Builder().build());
  }

  /**
   * Open a dataset from the specified path with additional options.
   *
   * @param allocator Arrow buffer allocator
   * @param path file path
   * @param options the open options
   * @return Dataset
   * @deprecated Use {@link #open()} builder instead: {@code
   *     Dataset.open().allocator(allocator).uri(path).readOptions(options).build()}
   */
  @Deprecated
  public static Dataset open(BufferAllocator allocator, String path, ReadOptions options) {
    return open(allocator, false, path, options, options.getBaseStoreParams(), null);
  }

  /**
   * Open a dataset from the specified path with additional options.
   *
   * @param path file path
   * @param options the open options
   * @return Dataset
   */
  static Dataset open(
      BufferAllocator allocator,
      boolean selfManagedAllocator,
      String path,
      ReadOptions options,
      Session session) {
    return open(
        allocator, selfManagedAllocator, path, options, options.getBaseStoreParams(), session);
  }

  static Dataset open(
      BufferAllocator allocator,
      boolean selfManagedAllocator,
      String path,
      ReadOptions options,
      Map<String, Map<String, String>> baseStoreParams,
      Session session) {
    return open(
        allocator,
        selfManagedAllocator,
        path,
        options,
        baseStoreParams,
        session,
        null,
        null,
        false);
  }

  /**
   * Open a dataset from the specified path with additional options and namespace client.
   *
   * <p>When namespaceClient and tableId are provided, the Rust side will automatically create a
   * storage options provider for credential refresh.
   *
   * @param path file path
   * @param options the open options
   * @param namespaceClient the LanceNamespace to use for managed versioning and credential refresh
   *     (null if not using namespace client)
   * @param tableId table identifier (null if not using namespace client)
   * @param namespaceClientManagedVersioning whether namespace manages versioning (commits go
   *     through namespace API)
   * @return Dataset
   */
  static Dataset open(
      BufferAllocator allocator,
      boolean selfManagedAllocator,
      String path,
      ReadOptions options,
      Map<String, Map<String, String>> baseStoreParams,
      Session session,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning) {
    Preconditions.checkNotNull(path);
    if (!selfManagedAllocator) {
      Preconditions.checkNotNull(allocator);
    }
    Preconditions.checkNotNull(options);

    Session effectiveSession = session;
    if (effectiveSession == null && options.getSession().isPresent()) {
      effectiveSession = options.getSession().get();
    }
    Dataset dataset;
    boolean usedProvidedSession;
    // Pin the session so a concurrent close() cannot free the handle during the native call.
    try (Session pinnedSession = effectiveSession == null ? null : effectiveSession.pin()) {
      usedProvidedSession = pinnedSession != null;
      long sessionHandle = usedProvidedSession ? pinnedSession.getNativeHandle() : 0;
      dataset =
          openNative(
              path,
              options.getVersion(),
              options.getRef(),
              options.getBlockSize(),
              options.getIndexCacheSizeBytes(),
              options.getMetadataCacheSizeBytes(),
              options.getStorageOptions(),
              baseStoreParams,
              options.getSerializedManifest(),
              sessionHandle,
              namespaceClient,
              tableId,
              namespaceClientManagedVersioning);
    }
    dataset.separateDerivedAllocators = selfManagedAllocator;
    if (selfManagedAllocator) {
      dataset.ownAllocator(allocator == null ? new RootAllocator(Long.MAX_VALUE) : allocator);
    } else {
      dataset.allocator = allocator;
    }
    if (usedProvidedSession) {
      dataset.session = effectiveSession;
    } else {
      dataset.initializeSession();
    }
    return dataset;
  }

  private static native Dataset openNative(
      String path,
      Optional<Long> version,
      Optional<Ref> ref,
      Optional<Integer> blockSize,
      long indexCacheSize,
      long metadataCacheSizeBytes,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<ByteBuffer> serializedManifest,
      long sessionHandle,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning);

  /**
   * List manifest locations without reading or deserializing the manifest contents.
   *
   * <p>The returned locations are not guaranteed to be ordered. This operation may list and
   * materialize the full manifest history.
   *
   * <p>This method is for datasets whose committed manifests can be listed authoritatively from the
   * object store. Namespace-managed tables, external version stores such as {@code s3+ddb}, and
   * tables using a custom commit handler are not supported.
   *
   * @param uri dataset URI
   * @return manifest locations
   */
  public static List<ManifestLocation> listManifestLocations(String uri) {
    return listManifestLocations(uri, new HashMap<>());
  }

  /**
   * List manifest locations without reading or deserializing the manifest contents.
   *
   * <p>The returned locations are not guaranteed to be ordered. This operation may list and
   * materialize the full manifest history.
   *
   * <p>This method is for datasets whose committed manifests can be listed authoritatively from the
   * object store. Namespace-managed tables, external version stores such as {@code s3+ddb}, and
   * tables using a custom commit handler are not supported.
   *
   * @param uri dataset URI
   * @param storageOptions object-store credentials and connection options
   * @return manifest locations
   */
  public static List<ManifestLocation> listManifestLocations(
      String uri, Map<String, String> storageOptions) {
    Preconditions.checkNotNull(uri, "uri must not be null");
    Preconditions.checkNotNull(storageOptions, "storageOptions must not be null");
    return listManifestLocationsNative(uri, storageOptions);
  }

  private static native List<ManifestLocation> listManifestLocationsNative(
      String uri, Map<String, String> storageOptions);

  /**
   * Creates a builder for opening a dataset.
   *
   * <p>This builder supports opening datasets either directly from a URI or from a LanceNamespace.
   *
   * <p>Example usage with URI:
   *
   * <pre>{@code
   * Dataset dataset = Dataset.open()
   *     .uri("s3://bucket/table.lance")
   *     .readOptions(options)
   *     .build();
   * }</pre>
   *
   * <p>Example usage with namespaceClient:
   *
   * <pre>{@code
   * Dataset dataset = Dataset.open()
   *     .namespaceClient(myNamespaceClient)
   *     .tableId(Arrays.asList("my_table"))
   *     .build();
   * }</pre>
   *
   * @return A new OpenDatasetBuilder instance
   */
  public static OpenDatasetBuilder open() {
    return new OpenDatasetBuilder();
  }

  /**
   * Create a new version of the dataset. The returned dataset borrows the caller's allocator. Use
   * {@link Transaction} instead.
   *
   * @param allocator the buffer allocator
   * @param path The file path of the dataset to open.
   * @param operation The operation to apply to the dataset.
   * @param readVersion The version of the dataset that was used as the base for the changes. This
   *     is not needed for overwrite or restore operations.
   * @return A new instance of {@link Dataset} linked to the opened dataset.
   */
  @Deprecated
  public static Dataset commit(
      BufferAllocator allocator,
      String path,
      FragmentOperation operation,
      Optional<Long> readVersion) {
    return commit(allocator, path, operation, readVersion, new HashMap<>());
  }

  @Deprecated
  public static Dataset commit(
      BufferAllocator allocator,
      String path,
      FragmentOperation operation,
      Optional<Long> readVersion,
      Map<String, String> storageOptions) {
    Preconditions.checkNotNull(allocator);
    Preconditions.checkNotNull(path);
    Preconditions.checkNotNull(operation);
    Preconditions.checkNotNull(readVersion);
    Dataset dataset = operation.commit(allocator, path, readVersion, storageOptions);
    // Readers opened by a custom operation can still hold buffers from the original root.
    dataset.allocator = allocator;
    return dataset;
  }

  /**
   * Append fragments and return a dataset that owns its allocator and session. Use {@link
   * Transaction} instead.
   */
  @Deprecated
  public static Dataset commitAppend(
      String path,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions) {
    return commitAppend(null, path, readVersion, fragmentsMetadata, storageOptions);
  }

  static Dataset commitAppend(
      BufferAllocator allocator,
      String path,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions) {
    return nativeCommitAppend(path, readVersion, fragmentsMetadata, storageOptions)
        .initializeFragmentCommit(allocator);
  }

  private static native Dataset nativeCommitAppend(
      String path,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions);

  /**
   * Overwrite with fragments and return a dataset that owns its allocator and session. Use {@link
   * Transaction} instead.
   */
  @Deprecated
  public static Dataset commitOverwrite(
      String path,
      long arrowSchemaMemoryAddress,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions) {
    return commitOverwrite(
        null, path, arrowSchemaMemoryAddress, readVersion, fragmentsMetadata, storageOptions);
  }

  static Dataset commitOverwrite(
      BufferAllocator allocator,
      String path,
      long arrowSchemaMemoryAddress,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions) {
    return nativeCommitOverwrite(
            path, arrowSchemaMemoryAddress, readVersion, fragmentsMetadata, storageOptions)
        .initializeFragmentCommit(allocator);
  }

  private static native Dataset nativeCommitOverwrite(
      String path,
      long arrowSchemaMemoryAddress,
      Optional<Long> readVersion,
      List<FragmentMetadata> fragmentsMetadata,
      Map<String, String> storageOptions);

  public BufferAllocator allocator() {
    return allocator;
  }

  private Dataset initializeFragmentCommit(BufferAllocator callerAllocator) {
    try {
      if (callerAllocator == null) {
        ownAllocator(new RootAllocator(Long.MAX_VALUE));
      } else {
        allocator = callerAllocator;
      }
      initializeSession();
      return this;
    } catch (RuntimeException | Error e) {
      close();
      throw e;
    }
  }

  /** Package-private setter for allocator, used by {@link CommitBuilder}. */
  void setAllocator(BufferAllocator allocator) {
    this.allocator = allocator;
  }

  private void ownAllocator(BufferAllocator allocator) {
    this.allocator = allocator;
    ownedAllocator = new OwnedAllocator(allocator);
  }

  void ownAllocator(BufferAllocator allocator, boolean separateDerivedAllocators) {
    this.separateDerivedAllocators = separateDerivedAllocators;
    ownAllocator(allocator);
  }

  void shareAllocator(Dataset source) {
    initializeDerivedAllocator(source, false);
  }

  void initializeDerivedAllocator(Dataset source) {
    initializeDerivedAllocator(source, source.separateDerivedAllocators);
  }

  private void initializeDerivedAllocator(Dataset source, boolean separateIfOwned) {
    allocator = source.allocator;
    if (source.ownedAllocator == null || source.ownedAllocator.root != allocator) {
      return;
    }
    if (separateIfOwned) {
      ownAllocator(new RootAllocator(Long.MAX_VALUE));
    } else {
      ownedAllocator = source.ownedAllocator;
      ownedAllocator.references.incrementAndGet();
    }
  }

  /**
   * Create a new transaction builder at current version for the dataset. The dataset itself will
   * not refresh after the transaction committed.
   *
   * @return A new instance of {@link SourcedTransaction.Builder} linked to the opened dataset.
   */
  public SourcedTransaction.Builder newTransactionBuilder() {
    return new SourcedTransaction.Builder(this);
  }

  /**
   * Commit a single transaction and return a new Dataset with the new version. Original dataset
   * version will not be refreshed.
   *
   * @param transaction The transaction to commit
   * @return A new instance of {@link Dataset} linked to committed version.
   */
  public Dataset commitTransaction(Transaction transaction) {
    return commitTransaction(transaction, false, true);
  }

  /**
   * Commit a single transaction and return a new Dataset with the new version. Original dataset
   * version will not be refreshed.
   *
   * @param transaction The transaction to commit
   * @param detached If true, the commit will not be part of the main dataset lineage.
   * @param enableV2ManifestPaths If true, and this is a new dataset, uses the new V2 manifest
   *     paths. These paths provide more efficient opening of datasets with many versions on object
   *     stores. This parameter has no effect if the dataset already exists. To migrate an existing
   *     dataset, instead use the `migrateManifestPathsV2` method. Default is true. WARNING: turning
   *     this on will make the dataset unreadable for older versions of Lance (prior to 0.17.0).
   * @return A new instance of {@link Dataset} linked to committed version.
   */
  public Dataset commitTransaction(
      Transaction transaction, boolean detached, boolean enableV2ManifestPaths) {
    Preconditions.checkNotNull(transaction);
    return new CommitBuilder(this)
        .detached(detached)
        .enableV2ManifestPaths(enableV2ManifestPaths)
        .execute(transaction, true);
  }

  /**
   * Commit a prepared merge insert and return a new dataset at the committed version.
   *
   * @param result the result of {@link #mergeInsertUncommitted}
   * @return the committed dataset
   */
  public Dataset commitTransaction(UncommittedMergeInsertResult result) {
    return commitTransaction(result, false, true);
  }

  /**
   * Commit a prepared merge insert with the options of {@link #commitTransaction(Transaction,
   * boolean, boolean)}.
   *
   * @param result the result of {@link #mergeInsertUncommitted}
   * @param detached whether to commit outside the main dataset lineage
   * @param enableV2ManifestPaths whether to use v2 manifest paths when creating a dataset
   * @return the committed dataset
   */
  public Dataset commitTransaction(
      UncommittedMergeInsertResult result, boolean detached, boolean enableV2ManifestPaths) {
    Preconditions.checkNotNull(result, "Merge insert result must not be null");
    return commitTransaction(result.transaction(), detached, enableV2ManifestPaths);
  }

  /**
   * Drop a Dataset, deleting everything under {@code path} recursively.
   *
   * <p>To limit the damage a mistyped or misconfigured path can do, {@code path} must be a dataset
   * root, meaning it holds a manifest that can be read, or a namespace declare/deregister marker.
   * Anything else throws {@link IllegalArgumentException}, including a path that holds only data
   * files or only unreadable manifests: such leftovers need an explicit storage-level delete.
   *
   * <p>Note that a path which passes this check is deleted in full, including any unmanaged files
   * kept next to the dataset.
   *
   * @param path The file path of the dataset
   * @param storageOptions Storage options
   * @throws IllegalArgumentException if {@code path} is not a Lance dataset root
   */
  public static native void drop(String path, Map<String, String> storageOptions);

  /**
   * Migrate the manifest paths to the new format.
   *
   * <p>This will update the manifest to use the new v2 format for paths.
   *
   * <p>This function is idempotent, and can be run multiple times without changing the state of the
   * object store.
   *
   * <p>DANGER: this should not be run while other concurrent operations are happening. And it
   * should also run until completion before resuming other operations.
   */
  public void migrateManifestPathsV2() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMigrateManifestPathsV2();
    }
  }

  private native void nativeMigrateManifestPathsV2();

  /**
   * Register additional base paths on this dataset.
   *
   * <p>The base paths are added to the manifest in a new version and can be targeted by later
   * writes through {@link WriteParams.Builder#withTargetBases(List)}. See {@link #getBasePaths()}
   * for the registered bases.
   *
   * @param newBases the base paths to register
   * @throws IllegalArgumentException if {@code newBases} is null or the dataset is closed
   */
  public void addBases(List<BasePath> newBases) {
    addBases(newBases, null);
  }

  /**
   * Register additional base paths on this dataset.
   *
   * @param newBases the base paths to register
   * @param transactionProperties optional key-value pairs recorded on the transaction, may be null
   * @throws IllegalArgumentException if {@code newBases} is null or the dataset is closed
   * @see #addBases(List)
   */
  public void addBases(List<BasePath> newBases, Map<String, String> transactionProperties) {
    Preconditions.checkArgument(newBases != null, "newBases can not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeAddBases(newBases, Optional.ofNullable(transactionProperties));
    }
  }

  private native void nativeAddBases(
      List<BasePath> newBases, Optional<Map<String, String>> transactionProperties);

  /**
   * Enable stable row IDs on an existing dataset.
   *
   * <p>Passing {@code enableStableRowIds} to a later write does not migrate an existing dataset;
   * this method does. It commits a new version and refreshes this dataset to it. It does nothing
   * when the dataset already uses stable row IDs.
   *
   * <p>Before calling it:
   *
   * <ul>
   *   <li>Stop all index builds and index commits and keep them stopped until the migration
   *       finishes; drop every secondary index and recreate it afterwards. A build started on the
   *       old snapshot could otherwise commit later with stale row addresses.
   *   <li>Quiesce data writers. The migration is one atomic commit that is not retried on a
   *       conflict; retry it yourself.
   *   <li>If the current manifest has no writer version, first commit a no-op {@code
   *       delete("false")} with this version of Lance and reopen the latest version, so physical
   *       row counts are recomputed.
   * </ul>
   *
   * <p>After migration, re-read {@code _rowid} from the dataset instead of reusing IDs saved
   * earlier: they were not stable and may differ.
   *
   * <p>See the stable row ID migration protocol at
   * https://lance.org/format/table/row_id_lineage/#enabling-stable-row-ids.
   */
  public void migrateToStableRowIds() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMigrateToStableRowIds();
    }
  }

  private native void nativeMigrateToStableRowIds();

  /**
   * Stop reusing field IDs in this dataset.
   *
   * <p>By default, the highest field ID can be reused after its column is dropped. The migration
   * records the largest currently referenced field ID as a persistent high-water mark. Later schema
   * changes assign new IDs above this mark and advance it as needed.
   *
   * <p>Activation commits a new version and updates this dataset handle. The migration is one-way
   * and idempotent.
   *
   * <p>WARNING: before running this, make sure every client that writes to the dataset enforces
   * writer feature flags. A client that ignores them may discard the high-water mark and reuse
   * field IDs.
   *
   * <pre>{@code
   * try (Dataset dataset = Dataset.open(path)) {
   *   dataset.migrateToNonReusableFieldIds();
   * }
   * }</pre>
   */
  public void migrateToNonReusableFieldIds() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMigrateToNonReusableFieldIds();
    }
  }

  private native void nativeMigrateToNonReusableFieldIds();

  /**
   * Add columns to the dataset.
   *
   * @param sqlExpressions The SQL expressions to add columns
   * @param batchSize The number of rows to read at a time from the source dataset when applying the
   *     transform.
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; nothing is committed
   */
  public void addColumns(SqlExpressions sqlExpressions, Optional<Long> batchSize) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeAddColumnsBySqlExpressions(sqlExpressions, batchSize);
    }
  }

  private native void nativeAddColumnsBySqlExpressions(
      SqlExpressions sqlExpressions, Optional<Long> batchSize);

  /**
   * Add columns to the dataset.
   *
   * <p>The stream can also add a child to a stored list of structs. Each new list must have the
   * same length as the stored list in that row. If all stored lists or all new lists of a fragment
   * are null, the others can have items only if the null side has no required (non-nullable) field
   * in them.
   *
   * <p>A child can be added to a stored struct as well. In a row where the stored struct is null
   * and the new one is not, a required field of the stored struct would have no value, so the new
   * struct has to be null there too. The same holds the other way round for a required new field,
   * and for a struct in a list. Making the required field nullable with {@link #alterColumns(List)}
   * before the child is added lifts the limit.
   *
   * @param stream The Arrow Array Stream generated by arrow reader to add columns.
   * @param batchSize The number of rows to read at a time from the source dataset when applying the
   *     transform.
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; nothing is committed
   */
  public void addColumns(ArrowArrayStream stream, Optional<Long> batchSize) {
    addColumnsFromStream(stream, null, batchSize);
  }

  /**
   * Add columns, for example {@code dataset.addColumns(values, target, Optional.empty())}. The
   * target schema declares a subset of new top-level Decimal32 or Decimal64 columns and the stream
   * supplies same-scale Decimal128 values. Empty targets infer all types from the input. Narrow
   * decimals require data storage version 2.3 or later.
   *
   * <p>The caller owns the Arrow C stream until JNI imports it. If the call fails before import,
   * the caller must release the stream. In a {@code finally} block before closing the wrapper, call
   * {@link ArrowArrayStream#release()} if {@code stream.snapshot().release != 0}.
   *
   * @param stream one row per live row in fragment order, then row address order
   * @param targetDecimalSchema names and types of the new narrow decimal columns
   * @param batchSize read batch size, or empty for the default
   * @throws IllegalArgumentException if the target is invalid or a value cannot be narrowed
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; nothing is committed
   */
  public void addColumns(
      ArrowArrayStream stream, Schema targetDecimalSchema, Optional<Long> batchSize) {
    addColumnsFromStream(stream, validateTargetDecimalSchema(targetDecimalSchema), batchSize);
  }

  private void addColumnsFromStream(
      ArrowArrayStream stream, Schema targetDecimalSchema, Optional<Long> batchSize) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeAddColumnsByReader(stream.memoryAddress(), batchSize, targetDecimalSchema);
    }
  }

  private native void nativeAddColumnsByReader(
      long arrowStreamMemoryAddress, Optional<Long> batchSize, Schema targetDecimalSchema);

  static Schema validateTargetDecimalSchema(Schema targetDecimalSchema) {
    Preconditions.checkArgument(targetDecimalSchema != null, "targetDecimalSchema is required");
    CharsetEncoder utf8 = StandardCharsets.UTF_8.newEncoder();
    for (Field field : targetDecimalSchema.getFields()) {
      String name = field.getName();
      Preconditions.checkArgument(
          name != null && name.indexOf(0) < 0 && utf8.canEncode(name),
          "Target decimal field names must be valid UTF-8 without NUL");
      Preconditions.checkArgument(
          field.getType() instanceof ArrowType.Decimal
              && field.getDictionary() == null
              && field.getChildren().isEmpty(),
          "Target decimal field '" + name + "' must be a plain top-level decimal");
    }
    return targetDecimalSchema;
  }

  /**
   * Add columns computed by a user-defined function applied to each batch of existing rows.
   *
   * @param udf The function mapping a batch of input rows to the new columns
   * @param outputSchema The schema of the batches returned by {@code udf}
   * @param readColumns The columns passed to {@code udf}; all columns if empty
   * @param batchSize The number of rows to read at a time from the source dataset
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; nothing is committed
   */
  public void addColumns(
      BatchUdf udf,
      Schema outputSchema,
      Optional<List<String>> readColumns,
      Optional<Long> batchSize) {
    Preconditions.checkNotNull(udf, "udf cannot be null");
    Preconditions.checkNotNull(outputSchema, "outputSchema cannot be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      try (ArrowSchema arrowSchema = Utils.toFfi(outputSchema, allocator)) {
        try {
          nativeAddColumnsByBatchUdf(
              new BatchUdfBridge(udf, allocator),
              arrowSchema.memoryAddress(),
              readColumns,
              batchSize);
        } finally {
          if (arrowSchema.snapshot().release != 0) {
            arrowSchema.release();
          }
        }
      }
    }
  }

  private native void nativeAddColumnsByBatchUdf(
      BatchUdfBridge bridge,
      long outputSchemaAddress,
      Optional<List<String>> readColumns,
      Optional<Long> batchSize);

  /**
   * Add columns to the dataset.
   *
   * @param schema The Arrow schema definitions to add columns.
   */
  public void addColumns(Schema schema) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(schema != null, "Schema is empty");
      try (ArrowSchema arrowSchema = Utils.toFfi(schema, allocator)) {
        nativeAddColumnsBySchema(arrowSchema.memoryAddress());
      }
    }
  }

  /**
   * Add columns to the dataset.
   *
   * @param fields The Arrow field definitions to add columns.
   */
  public void addColumns(List<Field> fields) {
    Preconditions.checkArgument(fields != null && !fields.isEmpty(), "Fields are empty");
    addColumns(new Schema(fields));
  }

  private native void nativeAddColumnsBySchema(long schemaPtr);

  /**
   * Add new columns into several business column groups in one atomic commit.
   *
   * <p>Every new column produced by {@code sqlExpressions} must be listed in exactly one group
   * spec's columns. New columns are appended in expression order. Each group can select its own
   * registered base via {@link ColumnGroupSpec#getBaseId()}.
   *
   * @param sqlExpressions SQL expressions for the new columns
   * @param groupSpecs group specifications covering every new column exactly once
   * @param batchSize rows read at a time when applying the expressions
   */
  public void addColumnsWithGroupSpecs(
      SqlExpressions sqlExpressions, List<ColumnGroupSpec> groupSpecs, Optional<Long> batchSize) {
    Preconditions.checkArgument(sqlExpressions != null, "sqlExpressions must not be null");
    Preconditions.checkArgument(
        groupSpecs != null && !groupSpecs.isEmpty(), "groupSpecs must not be null or empty");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeAddColumnsBySqlExpressionsWithGroups(sqlExpressions, groupSpecs, batchSize);
    }
  }

  private native void nativeAddColumnsBySqlExpressionsWithGroups(
      SqlExpressions sqlExpressions, List<ColumnGroupSpec> groupSpecs, Optional<Long> batchSize);

  /**
   * Add new columns into one business column group in one commit.
   *
   * <p>Convenience overload for a single {@link ColumnGroupSpec}. Every column produced by {@code
   * sqlExpressions} belongs to the group; an empty {@link ColumnGroupSpec#getColumns()} means all
   * of them, matching the Python and Rust single-group semantics.
   */
  public void addColumnsWithGroups(
      SqlExpressions sqlExpressions, ColumnGroupSpec groupSpec, Optional<Long> batchSize) {
    Preconditions.checkArgument(groupSpec != null, "groupSpec must not be null");
    addColumnsWithGroupSpecs(sqlExpressions, List.of(groupSpec), batchSize);
  }

  /**
   * Add new columns read from an Arrow stream into several business column groups in one commit.
   *
   * <p>Every column in the stream must be listed in exactly one group spec's columns. The reader is
   * aligned with the current dataset rows in the same order as {@link #addColumns(ArrowArrayStream,
   * Optional)}.
   *
   * @param stream Arrow array stream carrying the new columns
   * @param groupSpecs group specifications covering every new column exactly once
   * @param batchSize rows read at a time while applying the new columns
   */
  public void addColumnsWithGroupSpecs(
      ArrowArrayStream stream, List<ColumnGroupSpec> groupSpecs, Optional<Long> batchSize) {
    Preconditions.checkArgument(stream != null, "stream must not be null");
    Preconditions.checkArgument(
        groupSpecs != null && !groupSpecs.isEmpty(), "groupSpecs must not be null or empty");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeAddColumnsByReaderWithGroups(stream.memoryAddress(), groupSpecs, batchSize);
    }
  }

  private native void nativeAddColumnsByReaderWithGroups(
      long arrowStreamMemoryAddress, List<ColumnGroupSpec> groupSpecs, Optional<Long> batchSize);

  /**
   * Add new columns read from an Arrow stream into one business column group in one commit.
   *
   * <p>Convenience overload for a single {@link ColumnGroupSpec}. Every column in the stream
   * belongs to the group; an empty {@link ColumnGroupSpec#getColumns()} means all of them.
   */
  public void addColumnsWithGroups(
      ArrowArrayStream stream, ColumnGroupSpec groupSpec, Optional<Long> batchSize) {
    Preconditions.checkArgument(groupSpec != null, "groupSpec must not be null");
    addColumnsWithGroupSpecs(stream, List.of(groupSpec), batchSize);
  }

  /**
   * List persisted column groups.
   *
   * <p>Named groups report their business name/version; groups created by width packing report
   * empty name/version. Each group reports the registered base holding its data/manifest, or empty
   * for primary storage, along with field ids/names and manifest location.
   */
  public List<ColumnGroupInfo> listColumnGroups() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeListColumnGroups();
    }
  }

  private native List<ColumnGroupInfo> nativeListColumnGroups();

  /** Drop every field of a business-named column group. */
  public void dropColumnGroup(String name, String version) {
    Preconditions.checkArgument(name != null, "name must not be null");
    Preconditions.checkArgument(version != null, "version must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeDropColumnGroup(name, version);
    }
  }

  private native void nativeDropColumnGroup(String name, String version);

  /** Give an anonymous group a business name/version. */
  public void nameColumnGroup(int groupId, String name, String version) {
    Preconditions.checkArgument(name != null, "name must not be null");
    Preconditions.checkArgument(version != null, "version must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeNameColumnGroup(groupId, name, version);
    }
  }

  private native void nativeNameColumnGroup(int groupId, String name, String version);

  /**
   * Move an existing group's data and co-located indices to another registered base.
   *
   * <p>Data and index relocation are two idempotent commits; old versions keep reading the old
   * base, and root/global indices stay in place. If the process is interrupted between the two
   * commits, call this method again to finish the index relocation.
   *
   * <p>Only indices whose explicit owner is this group and whose files are co-located on the
   * group's current data base follow the move. A group-owned index on an explicit fast base
   * (created with a different {@code is_dataset_root=false} base) stays where it is, and the
   * version between the data commit and the index relocation commit is a readable Q4 intermediate
   * state in which the co-located index still records the old base. The target must be a registered
   * {@code is_dataset_root=false} base; a {@code true} ({@code is_dataset_root=true}) base is
   * rejected.
   */
  public void moveColumnGroup(String name, String version, int targetBase) {
    Preconditions.checkArgument(name != null, "name must not be null");
    Preconditions.checkArgument(version != null, "version must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMoveColumnGroup(name, version, targetBase);
    }
  }

  private native void nativeMoveColumnGroup(String name, String version, int targetBase);

  /**
   * Apply an explicit regroup/split/merge/rename/rebase plan.
   *
   * <p>Automatic regrouping was removed: a column-group table changes its group layout only through
   * a caller-stated plan. {@code request} names the existing groups taking part and how their
   * fields are partitioned into result groups; nothing is inferred (no default retention, no
   * width-based packing, no derived names). The whole change commits as one atomic version:
   * fragments whose files are not already one file per result group on the result group's base are
   * rewritten without moving rows, and the definitions are updated, added and dropped in the same
   * commit. A plain (un-grouped) table has no groups to regroup and is rejected.
   *
   * <p>A group-owned index keeps its owner group, all of its dependency columns and its base:
   * dropping the owner, moving a dependency column to another result group, or changing the owner's
   * base is rejected. Root/global indices are untouched. A rejected plan leaves the dataset
   * untouched.
   *
   * @param request explicit regroup plan
   * @return empty for an identity plan (nothing changes and no version is committed), otherwise the
   *     fragment and file counts of the rewrite
   * @throws IllegalArgumentException if the request is invalid or an index would change
   */
  public Optional<RegroupMetrics> regroupColumnGroups(RegroupColumnGroupsRequest request) {
    Preconditions.checkNotNull(request, "request must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return Optional.ofNullable(nativeRegroupColumnGroups(request));
    }
  }

  private native RegroupMetrics nativeRegroupColumnGroups(RegroupColumnGroupsRequest request);

  /**
   * Create an index explicitly owned by one column group.
   *
   * <p>The complete dependency set of the built index (key, covering and plugin dependencies, with
   * nested fields counted through their top-level ancestor) must belong to {@code groupId}, or the
   * build is rejected. The index is recorded in the group's object rather than the root index
   * section, uses a server-generated UUID and carries a content digest.
   *
   * @param groupId stable group id as unsigned int bits
   * @param columns columns to index
   * @param indexType index type
   * @param params index parameters
   * @param name optional index name; generated from the column when omitted
   * @param replace whether to replace an existing index of the same name
   * @param baseId optional registered {@code is_dataset_root=false} base; empty uses the group's
   *     data base (the dataset root for a root group), and any other false base is an explicit fast
   *     base. A {@code true} ({@code is_dataset_root=true}) base or an unregistered base is
   *     rejected.
   * @return the metadata of the created index
   */
  public Index createGroupIndex(
      int groupId,
      List<String> columns,
      IndexType indexType,
      IndexParams params,
      Optional<String> name,
      boolean replace,
      Optional<Integer> baseId) {
    Preconditions.checkNotNull(columns, "columns must not be null");
    Preconditions.checkNotNull(indexType, "indexType must not be null");
    Preconditions.checkNotNull(params, "params must not be null");
    IndexOptions.Builder builder =
        IndexOptions.builder(columns, indexType, params)
            .replace(replace)
            .withColumnGroupId(groupId);
    name.ifPresent(builder::withIndexName);
    baseId.ifPresent(builder::withBaseId);
    return createIndex(builder.build());
  }

  /**
   * Move an existing index's files to another registered base.
   *
   * <p>This is a same-UUID relocation taken with one commit: the logical index keeps its ownership,
   * UUID, content digest, coverage and metadata, and only its placement changes. A root/global
   * index stays root/global and a group-owned index stays owned by its group (moving a co-located
   * index to another false base makes it an explicit fast index; moving it back makes it co-located
   * again).
   *
   * <p>The target must be a registered {@code is_dataset_root=false} base; a {@code true} ({@code
   * is_dataset_root=true}) base is rejected. A digest-less legacy/imported segment cannot prove
   * unchanged content and is rejected. Old files stay for older versions and are reclaimed by
   * cleanup.
   *
   * @param name logical index name
   * @param targetBase target base id as unsigned int bits
   */
  public void moveIndexToBase(String name, int targetBase) {
    Preconditions.checkArgument(name != null, "name must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMoveIndexToBase(name, targetBase);
    }
  }

  private native void nativeMoveIndexToBase(String name, int targetBase);

  /**
   * Move an existing index's files back to the dataset root.
   *
   * <p>A root/global index or a root group's co-located index may return to the root, while a
   * non-root group's index has no root placement and is rejected. Ownership, UUID and content
   * digest are preserved.
   *
   * @param name logical index name
   */
  public void moveIndexToRoot(String name) {
    Preconditions.checkArgument(name != null, "name must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeMoveIndexToRoot(name);
    }
  }

  private native void nativeMoveIndexToRoot(String name);

  /**
   * Read-only inventory of the dataset's index artifacts for one version, as JSON.
   *
   * <p>The JSON document is the Rust {@code IndexArtifacts} serde shape with {@code schema_version
   * = 1}: dataset identity, layout, bases, column groups, logical indices and their segments/files
   * with ownership ({@code column_group_id}), placement ({@code base_id}), content digests,
   * coverage and advisory {@code warnings}. It is metadata-only: it never reads index file
   * contents, writes objects, commits versions, pins objects, changes GC/tag/retention state or
   * prewarms caches.
   *
   * <p>The retired prototype and old port layouts are rejected, and a duplicate committed segment
   * UUID on the column-group layout is reported as corrupt metadata rather than silently
   * deduplicated.
   *
   * <p>Cache consumption is advisory: use the dataset {@code table_uuid} (or its normalized-URI
   * fallback), logical index name, segment UUID, relative file path, size and digest to build
   * content-addressed cache keys; treat {@code added} and changed {@code relocation}/{@code
   * owner_changed}/{@code unknown} entries as warmup hints, {@code coverage_only}/{@code
   * metadata_only} as mapping updates without re-warming, and {@code removed} as invalidation
   * hints. Lance does not execute storage warmup or invalidation; the Java binding exposes no
   * separate storage-warmup API.
   *
   * @param version committed version to inspect; empty reads the current snapshot. The version is
   *     not pinned against GC.
   * @return JSON document string
   */
  public String indexArtifactsJson(Optional<Long> version) {
    Preconditions.checkNotNull(version, "version must not be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeIndexArtifactsJson(version);
    }
  }

  private native String nativeIndexArtifactsJson(Optional<Long> version);

  /**
   * Read-only diff of index artifacts between two committed versions, as JSON.
   *
   * <p>The JSON document is the Rust {@code IndexArtifactDiff} serde shape with {@code
   * schema_version = 1}: {@code added}, {@code changed} (with {@code change_kind} and {@code
   * suggested_action}), {@code removed}, {@code unchanged}, {@code rebuilt}, {@code group_changes},
   * and {@code warnings}. The baseline may be later than the target (rollback) and may equal it
   * (empty diff); an unreachable baseline degrades to a full listing with a warning. The call is
   * advisory and read-only: it never writes, pins objects, triggers storage warmup/invalidation or
   * touches a cache.
   *
   * @param fromVersion baseline committed version
   * @param toVersion target committed version
   * @return JSON document string
   */
  public String indexArtifactDiffJson(long fromVersion, long toVersion) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeIndexArtifactDiffJson(fromVersion, toVersion);
    }
  }

  private native String nativeIndexArtifactDiffJson(long fromVersion, long toVersion);

  /**
   * Drop columns from the dataset.
   *
   * <p>A field under a column with an Arrow extension type (for example a coordinate of a GeoArrow
   * point) cannot be dropped while the column stays. Drop the whole column instead. Dropping a map
   * column's key, value, or the only field of a key or value struct is also rejected while the map
   * stays; drop the whole map or its entries field instead.
   *
   * @param columns The columns to drop
   * @throws IllegalArgumentException if a column is a field under an Arrow extension type column
   *     that stays in the dataset, or if the drop leaves a map column without both key and value
   *     fields
   */
  public void dropColumns(List<String> columns) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeDropColumns(columns);
    }
  }

  private native void nativeDropColumns(List<String> columns);

  /**
   * Alter columns in the dataset.
   *
   * <p>A column cannot be cast to another type while an index depends on it, on a field nested
   * inside it, or on a column that contains it: the call throws {@code IllegalArgumentException}.
   * Drop the index, cast the column, then create the index again.
   *
   * @param columnAlterations The list of columns need to be altered.
   * @throws IllegalArgumentException if an alteration renames a field under a column with an Arrow
   *     extension type, or makes a map column's entries or key field nullable
   */
  public void alterColumns(List<ColumnAlteration> columnAlterations) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      // Cast target types are carried across the FFI boundary through the Arrow C Data
      // Interface rather than ArrowType#toString(), which does not round-trip reliably on
      // the native side (parameterized types such as Int(64, true) fail to parse and the
      // cast would otherwise be silently dropped). One field is exported per alteration that
      // requests a type change, in the same order as {@code columnAlterations}.
      List<Field> castFields = new ArrayList<>();
      int castIndex = 0;
      for (ColumnAlteration alteration : columnAlterations) {
        if (alteration.getDataType().isPresent()) {
          castFields.add(new Field("f" + castIndex++, castFieldType(alteration), null));
        }
      }
      try (ArrowSchema castSchema = Utils.toFfi(new Schema(castFields), allocator)) {
        try {
          nativeAlterColumns(columnAlterations, castSchema.memoryAddress());
        } finally {
          if (castSchema.snapshot().release != 0) {
            castSchema.release();
          }
        }
      }
    }
  }

  private static FieldType castFieldType(ColumnAlteration alteration) {
    boolean nullable = alteration.getNullable().orElse(true);
    return new FieldType(nullable, alteration.getDataType().get(), null);
  }

  private native void nativeAlterColumns(List<ColumnAlteration> columnAlterations, long castAddr);

  /**
   * Create a new Dataset Scanner.
   *
   * @return a dataset scanner
   */
  public LanceScanner newScan() {
    return newScan(new ScanOptions.Builder().build());
  }

  /**
   * Create a new Dataset Scanner.
   *
   * @param batchSize the scan options with batch size, columns filter, and substrait
   * @return a dataset scanner
   */
  public LanceScanner newScan(long batchSize) {
    return newScan(new ScanOptions.Builder().batchSize(batchSize).build());
  }

  /**
   * Create a new Dataset Scanner.
   *
   * @param options the scan options
   * @return a dataset scanner
   */
  public LanceScanner newScan(ScanOptions options) {
    Preconditions.checkNotNull(options);
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return LanceScanner.create(this, options, allocator);
    }
  }

  /**
   * Select rows of data by index.
   *
   * @param indices the indices to take
   * @param columns the columns to take
   * @return an ArrowReader
   */
  public ArrowReader take(List<Long> indices, List<String> columns) throws IOException {
    try (LockManager.ReadLock readLock = acquireReadLock()) {
      byte[] arrowData = nativeTake(indices, columns);
      ByteArrayInputStream byteArrayInputStream = new ByteArrayInputStream(arrowData);
      ReadableByteChannel readChannel = Channels.newChannel(byteArrayInputStream);
      return new ArrowStreamReader(readChannel, allocator) {
        @Override
        public void close() throws IOException {
          super.close();
          readChannel.close();
          byteArrayInputStream.close();
        }
      };
    }
  }

  private native byte[] nativeTake(List<Long> indices, List<String> columns);

  /**
   * Select rows of data by their physical row IDs.
   *
   * @param rowIds the physical row IDs to retrieve (from the _rowid column)
   * @param columns the columns to include in the result
   * @return an ArrowReader containing the requested rows in input order
   * @throws IOException if a row ID does not exist or an I/O error occurs
   */
  public ArrowReader takeRows(List<Long> rowIds, List<String> columns) throws IOException {
    Preconditions.checkArgument(
        rowIds != null && !rowIds.isEmpty(), "rowIds cannot be null or empty");
    try (LockManager.ReadLock readLock = acquireReadLock()) {
      byte[] arrowData = nativeTakeRows(rowIds, columns);
      ByteArrayInputStream byteArrayInputStream = new ByteArrayInputStream(arrowData);
      ReadableByteChannel readChannel = Channels.newChannel(byteArrayInputStream);
      return new ArrowStreamReader(readChannel, allocator) {
        @Override
        public void close() throws IOException {
          super.close();
          readChannel.close();
          byteArrayInputStream.close();
        }
      };
    }
  }

  private native byte[] nativeTakeRows(List<Long> rowIds, List<String> columns);

  /**
   * Resolve row IDs (from the {@code _rowid} column) to their current row addresses.
   *
   * <p>A row address is {@code (fragmentId << 32) | rowOffset}, so callers can tell which fragment
   * holds each row without scanning. With stable row IDs, a row keeps its ID when compaction or an
   * update moves it, so its address can differ between versions. Without stable row IDs, a row ID
   * is its row address, and each input is returned unchanged without checking that the row exists.
   *
   * <p>Reading stable row IDs may access row-id metadata and deletion files; I/O failures surface
   * as {@link IOException}.
   *
   * @param rowIds the row IDs to resolve
   * @return one entry per input ID, in input order, including duplicates; {@code null} where the ID
   *     is unknown or its row was deleted
   * @throws RuntimeException if a row ID is live in more than one fragment, which means the stable
   *     row IDs are corrupt
   */
  public List<Long> getRowAddresses(List<Long> rowIds) {
    Preconditions.checkArgument(rowIds != null, "rowIds cannot be null");
    long[] addresses;
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      addresses = nativeGetRowAddresses(rowIds);
    }
    List<Long> result = new ArrayList<>(addresses.length);
    for (long address : addresses) {
      result.add(address == -1L ? null : address);
    }
    return result;
  }

  private native long[] nativeGetRowAddresses(List<Long> rowIds);

  /**
   * Rank IVF partitions for a batch of queries on one index segment in this dataset snapshot.
   *
   * <p>The assignments carry Lance's query-to-centroid distances along with the partition IDs. A
   * distributed caller can assign a subset of each query's partitions to each worker, retaining the
   * matching distances and using the same numbered snapshot to search them.
   *
   * <pre>{@code
   * IvfPartitionAssignments assignments =
   *     dataset.planVectorIndexPartitions("embedding", segmentId, queryVectors, 8);
   * }</pre>
   *
   * @param column the fixed-size Float32 vector column
   * @param segmentId the UUID of the committed index segment
   * @param queryVectors a nonempty batch of vectors matching the column dimension
   * @param nprobes the positive maximum number of partitions to select per query
   * @return ranked assignments in query order, bound to the dataset's current numbered snapshot
   * @throws IllegalArgumentException if the segment, query shape, or probe count is invalid
   * @throws IOException if reading the index fails
   */
  public IvfPartitionAssignments planVectorIndexPartitions(
      String column, UUID segmentId, float[][] queryVectors, int nprobes) throws IOException {
    Preconditions.checkArgument(column != null && !column.isEmpty(), "column cannot be empty");
    Preconditions.checkNotNull(segmentId, "segmentId cannot be null");
    Preconditions.checkArgument(
        queryVectors != null && queryVectors.length > 0, "queryVectors cannot be empty");
    Preconditions.checkArgument(nprobes > 0, "nprobes must be positive");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativePlanVectorIndexPartitions(column, segmentId.toString(), queryVectors, nprobes);
    }
  }

  private native IvfPartitionAssignments nativePlanVectorIndexPartitions(
      String column, String segmentId, float[][] queryVectors, int nprobes) throws IOException;

  /**
   * Search preselected IVF partitions in one index segment on this dataset snapshot.
   *
   * <p>This is a candidate search for callers that assign partitions to separate workers. Each
   * assignment belongs to one query and carries that query's centroid distances. An empty
   * assignment produces an empty result for that query. The result carries distances in native
   * index units and retains logical row IDs for refinement.
   *
   * <pre>{@code
   * IvfPartitionAssignments assignments =
   *     new IvfPartitionAssignments(version, segmentId, partitionIds, centroidDistances);
   * VectorIndexCandidates candidates =
   *     dataset.searchVectorIndexPartitions("embedding", queryVectors, assignments, 32);
   * }</pre>
   *
   * @param column the fixed-size Float32 vector column
   * @param queryVectors a nonempty batch of vectors matching the column dimension
   * @param assignments the snapshot, index segment, and partition assignments in query order
   * @param k the positive candidate limit per query
   * @return candidate row IDs and distances grouped in input query order
   * @throws IllegalArgumentException if the snapshot, segment, query shape, or assignments are
   *     invalid
   * @throws IOException if reading the index fails
   */
  public VectorIndexCandidates searchVectorIndexPartitions(
      String column, float[][] queryVectors, IvfPartitionAssignments assignments, int k)
      throws IOException {
    Preconditions.checkArgument(column != null && !column.isEmpty(), "column cannot be empty");
    Preconditions.checkArgument(
        queryVectors != null && queryVectors.length > 0, "queryVectors cannot be empty");
    Preconditions.checkNotNull(assignments, "assignments cannot be null");
    Preconditions.checkArgument(k > 0, "k must be positive");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeSearchVectorIndexPartitions(
          column,
          queryVectors,
          assignments.getVersion(),
          assignments.getSegmentId().toString(),
          assignments.getPartitionIds(),
          assignments.getCentroidDistances(),
          k);
    }
  }

  private native VectorIndexCandidates nativeSearchVectorIndexPartitions(
      String column,
      float[][] queryVectors,
      long version,
      String segmentId,
      int[][] partitionIds,
      float[][] centroidDistances,
      int k)
      throws IOException;

  /**
   * Refine a batch of vector queries against their supplied candidate row IDs on this snapshot.
   *
   * <p>The queries must match the dimension of the fixed-size Float32 vector column. Candidate rows
   * shared between queries are fetched once per call. Unresolved stable row IDs, deleted rows, null
   * stored vectors, and candidates with non-finite computed distances are omitted. A non-finite
   * distance can occur even when the stored vector contains only finite values. Invalid physical
   * row addresses can cause a read error. Each query's results are sorted by distance, with ties
   * broken by unsigned row ID. Duplicate candidate IDs within a query appear at most once.
   *
   * <pre>{@code
   * RefinedVectorCandidate[][] results = dataset.refineVectorCandidates(
   *     "vector", DistanceType.L2,
   *     new float[][] {{1.0f, 2.0f}, {3.0f, 4.0f}},
   *     new long[][] {{firstRowId, secondRowId}, {secondRowId}}, 10);
   * }</pre>
   *
   * @param column the vector column
   * @param metric the exact distance metric, one of L2, Cosine, or Dot
   * @param queryVectors the nonempty batch of query vectors
   * @param rowIds one array of logical row IDs per query, which may be empty
   * @param k the positive maximum number of results per query
   * @return one result array per input query in the original query order, each containing between
   *     zero and {@code k} results
   * @throws IllegalArgumentException if the metric, query shape, or result limit is invalid
   * @throws IOException if reading the candidate vectors fails
   */
  public RefinedVectorCandidate[][] refineVectorCandidates(
      String column, DistanceType metric, float[][] queryVectors, long[][] rowIds, int k)
      throws IOException {
    Preconditions.checkArgument(column != null && !column.isEmpty(), "column cannot be empty");
    Preconditions.checkArgument(metric != null, "metric cannot be null");
    Preconditions.checkArgument(
        queryVectors != null && queryVectors.length > 0, "queryVectors cannot be empty");
    Preconditions.checkArgument(
        rowIds != null && rowIds.length == queryVectors.length,
        "rowIds must have one array per query vector");
    Preconditions.checkArgument(k > 0, "k must be positive");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeRefineVectorCandidates(column, metric.name(), queryVectors, rowIds, k);
    }
  }

  private native RefinedVectorCandidate[][] nativeRefineVectorCandidates(
      String column, String metric, float[][] queryVectors, long[][] rowIds, int k)
      throws IOException;

  /**
   * Randomly sample n rows from the dataset.
   *
   * <p>The returned rows are in row-id order (not random order), which allows the underlying take
   * operation to use an efficient sorted code path.
   *
   * @param n the number of rows to sample
   * @param columns the columns to include in the result
   * @return an ArrowReader containing the sampled rows
   * @throws IOException if an I/O error occurs
   */
  public ArrowReader sample(long n, List<String> columns) throws IOException {
    return sample(n, columns, Optional.empty());
  }

  /**
   * Randomly sample n rows from specific fragments of the dataset.
   *
   * <p>The returned rows are in row-id order (not random order), which allows the underlying take
   * operation to use an efficient sorted code path.
   *
   * @param n the number of rows to sample
   * @param columns the columns to include in the result
   * @param fragmentIds optional list of fragment IDs to restrict sampling to
   * @return an ArrowReader containing the sampled rows
   * @throws IOException if an I/O error occurs
   */
  public ArrowReader sample(long n, List<String> columns, Optional<List<Integer>> fragmentIds)
      throws IOException {
    Preconditions.checkArgument(n > 0, "n must be greater than 0");
    Preconditions.checkNotNull(columns, "columns cannot be null");
    Preconditions.checkArgument(!columns.isEmpty(), "columns cannot be empty");
    try (LockManager.ReadLock readLock = acquireReadLock()) {
      byte[] arrowData = nativeSample(n, columns, fragmentIds);
      ByteArrayInputStream byteArrayInputStream = new ByteArrayInputStream(arrowData);
      ReadableByteChannel readChannel = Channels.newChannel(byteArrayInputStream);
      return new ArrowStreamReader(readChannel, allocator) {
        @Override
        public void close() throws IOException {
          super.close();
          readChannel.close();
          byteArrayInputStream.close();
        }
      };
    }
  }

  private native byte[] nativeSample(
      long n, List<String> columns, Optional<List<Integer>> fragmentIds);

  /**
   * Delete rows of data by predicate.
   *
   * @param predicate the predicate to delete
   */
  public void delete(String predicate) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeDelete(predicate);
    }
  }

  private native void nativeDelete(String predicate);

  /**
   * Truncate the dataset by deleting all rows. The schema is preserved and a new version is
   * created.
   */
  public void truncateTable() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeTruncateTable();
    }
  }

  private native void nativeTruncateTable();

  /**
   * Gets the URI of the dataset.
   *
   * @return the URI of the dataset
   */
  public String uri() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeUri();
    }
  }

  private native String nativeUri();

  /**
   * Get the currently checked out version id of the dataset
   *
   * @return the version id of the dataset
   */
  public long version() {
    return getVersion().getId();
  }

  /**
   * Gets the currently checked out version of the dataset.
   *
   * @return the version of the dataset
   */
  public Version getVersion() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetVersion();
    }
  }

  private native Version nativeGetVersion();

  /**
   * Gets the table UUID from the opened snapshot without accessing storage. Versions and branches
   * share a UUID. Independent clones have their own UUID.
   *
   * <pre>{@code
   * Optional<UUID> tableUUID = dataset.uuid();
   * }</pre>
   *
   * @return the table UUID, or empty if the table was created without one
   */
  public Optional<UUID> uuid() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return Optional.ofNullable(nativeGetUUID());
    }
  }

  private native UUID nativeGetUUID();

  /**
   * Identifies the opened version, to pass to {@link CommitBuilder#readSnapshot(ReadSnapshot)}.
   *
   * <p>The commit then fails if the table or branch was deleted and recreated under the same name
   * since it was read. A {@link ReadSnapshot} can be serialized, so one process can read and
   * another can commit.
   *
   * <p>On a branch other than main, this reads the manifest and the branch metadata again, in case
   * the branch was recreated while it was opened.
   *
   * @return the snapshot of the opened version
   * @throws IllegalArgumentException if the version is detached, or if this is the main branch of a
   *     table that has neither a table UUID (see {@link #uuid()}) nor a transaction file
   * @throws RuntimeException if the opened branch was deleted or recreated, or its opened version
   *     was removed
   */
  public ReadSnapshot readSnapshot() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeReadSnapshot();
    }
  }

  private native ReadSnapshot nativeReadSnapshot();

  /**
   * Get the version history of the dataset.
   *
   * @return the version history of the dataset
   */
  public List<Version> listVersions() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeListVersions();
    }
  }

  private native List<Version> nativeListVersions();

  /**
   * Get one page of the version history of the dataset.
   *
   * <p>Versions are ordered ascending by version, or descending when {@code descending} is true.
   * Detached versions are never part of the history, and only the manifests in the returned page
   * are read.
   *
   * <p>On a lexically ordered store with V2 manifest paths, a descending page stops listing once
   * {@code offset + limit} manifest entries have been observed. Ascending pages, V1 manifest paths,
   * and stores without lexically ordered listings enumerate every manifest location before
   * selecting the page.
   *
   * @param offset the number of versions to skip; an offset past the end of the history returns an
   *     empty list
   * @param limit the maximum number of versions to return, or empty for every remaining version;
   *     zero returns an empty list without listing or reading any manifest
   * @param descending whether to return the newest version first
   * @return the requested page of versions
   */
  public List<Version> listVersions(long offset, Optional<Long> limit, boolean descending) {
    Preconditions.checkArgument(offset >= 0, "offset must be non-negative, got %s", offset);
    Preconditions.checkNotNull(limit, "limit must not be null");
    limit.ifPresent(
        value ->
            Preconditions.checkArgument(value >= 0, "limit must be non-negative, got %s", value));
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeListVersionsWithOptions(offset, limit.orElse(-1L), descending);
    }
  }

  private native List<Version> nativeListVersionsWithOptions(
      long offset, long limit, boolean descending);

  /**
   * Read retained versions strictly below a version number, newest first.
   *
   * <p>Pass the last version of a descending page on the same dataset handle. New commits do not
   * shift the next page. The boundary may have been removed. A number does not identify a branch
   * across reopens. Concurrent cleanup may remove versions or cause a read error.
   *
   * <p>Only selected manifests are read. Each call starts a fresh listing and may revisit newer
   * entries. V1 and unordered stores list the full history.
   *
   * <pre>{@code
   * List<Version> page = dataset.listVersionsBefore(7, Optional.of(3L));
   * }</pre>
   *
   * @param beforeVersion exclusive upper bound on version numbers
   * @param limit maximum results, empty for all matches or zero for no I/O
   * @return a descending page of versions
   */
  public List<Version> listVersionsBefore(long beforeVersion, Optional<Long> limit) {
    Preconditions.checkArgument(
        beforeVersion >= 0, "beforeVersion must be non-negative, got %s", beforeVersion);
    Preconditions.checkNotNull(limit, "limit must not be null");
    limit.ifPresent(
        value ->
            Preconditions.checkArgument(value >= 0, "limit must be non-negative, got %s", value));
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeListVersionsBefore(beforeVersion, limit.orElse(-1L));
    }
  }

  private native List<Version> nativeListVersionsBefore(long beforeVersion, long limit);

  /**
   * Audit retained transactions on this branch, newest first.
   *
   * <p>Start at the checked-out attached version. To continue, pass the last version as the
   * exclusive bound on the same handle. Gaps cover unlisted numbers below the bound through the
   * last entry, and down to 1 on a short page. Cleanup can change later pages. Unreadable
   * references fail the call. Use this for audit only.
   *
   * <pre>{@code
   * TransactionHistoryPage page = dataset.transactionHistory(10, Optional.empty(), List.of());
   * }</pre>
   *
   * @param limit maximum entries, zero for no I/O
   * @param beforeVersion exclusive bound, at most the checked-out version plus one
   * @param propertyKeys transaction properties to include, empty for none
   * @return retained entries and inclusive gaps
   */
  public TransactionHistoryPage transactionHistory(
      long limit, Optional<Long> beforeVersion, List<String> propertyKeys) {
    Preconditions.checkArgument(limit >= 0, "limit must be non-negative, got %s", limit);
    Preconditions.checkNotNull(beforeVersion, "beforeVersion must not be null");
    beforeVersion.ifPresent(
        value ->
            Preconditions.checkArgument(
                value >= 0, "beforeVersion must be non-negative, got %s", value));
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeTransactionHistory(limit, beforeVersion.orElse(-1L), List.copyOf(propertyKeys));
    }
  }

  private native TransactionHistoryPage nativeTransactionHistory(
      long limit, long beforeVersion, List<String> propertyKeys);

  /**
   * Get the number of versions in the current version history.
   *
   * <p>Unlike {@link #listVersions()}, this method does not read or deserialize every manifest.
   * Detached versions are not included.
   *
   * @return the number of versions
   */
  public long getVersionCount() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetVersionCount();
    }
  }

  private native long nativeGetVersionCount();

  /**
   * @return the latest version of the dataset.
   */
  public long latestVersion() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetLatestVersionId();
    }
  }

  private native long nativeGetLatestVersionId();

  /**
   * Get the initial storage options used to open this dataset.
   *
   * <p>This returns the options that were provided when the dataset was opened, without any refresh
   * from the provider. Returns null if no storage options were provided.
   *
   * @return the initial storage options, or null if none were provided
   */
  public Map<String, String> getInitialStorageOptions() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetInitialStorageOptions();
    }
  }

  private native Map<String, String> nativeGetInitialStorageOptions();

  /**
   * Get the latest storage options, potentially refreshed from the provider.
   *
   * <p>If a storage options provider was configured and credentials are expiring, this will refresh
   * them.
   *
   * @return the latest storage options (static or refreshed from provider), or null if no storage
   *     options were configured for this dataset
   * @throws RuntimeException if an error occurs while fetching/refreshing options from the provider
   */
  public Map<String, String> getLatestStorageOptions() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetLatestStorageOptions();
    }
  }

  private native Map<String, String> nativeGetLatestStorageOptions();

  /** Checkout the dataset to the latest version. */
  public void checkoutLatest() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeCheckoutLatest();
    }
  }

  private native void nativeCheckoutLatest();

  /**
   * Checks out a specific version of the dataset. If the version is already checked out, it returns
   * a new Java Dataset object pointing to the same underlying Rust Dataset object
   *
   * @param version the version to check out
   * @return a new Dataset instance with the specified version checked out
   */
  public Dataset checkoutVersion(long version) {
    Preconditions.checkArgument(version > 0, "version number must be greater than 0");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return initializeCheckoutDataset(nativeCheckoutVersion(version));
    }
  }

  private native Dataset nativeCheckoutVersion(long version);

  /**
   * Checks out a specific tag of the dataset. If the underlying version is already checked out, it
   * returns a new Java Dataset object pointing to the same underlying Rust Dataset object
   *
   * @param tag the tag to check out
   * @return a new Dataset instance with the specified tag checked out
   */
  public Dataset checkoutTag(String tag) {
    Preconditions.checkArgument(tag != null, "Tag can not be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return initializeCheckoutDataset(nativeCheckoutTag(tag));
    }
  }

  private native Dataset nativeCheckoutTag(String tag);

  private Dataset initializeCheckoutDataset(Dataset checkedOutDataset) {
    checkedOutDataset.initializeDerivedAllocator(this);
    checkedOutDataset.initializeSession();
    return checkedOutDataset;
  }

  private void initializeSession() {
    session = Session.fromHandle(nativeGetSessionHandle());
    ownsSession = true;
  }

  private Dataset initializeIndependentDataset(Dataset result) {
    result.initializeDerivedAllocator(this, true);
    result.initializeSession();
    return result;
  }

  /**
   * Restore the currently checked out version of the dataset as the latest version. This operation
   * produces a new version and doesn't influence any old versions and tags.
   */
  public void restore() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeRestore();
    }
  }

  private native void nativeRestore();

  /**
   * Restore the currently checked out version of the dataset as the latest version, but only if
   * {@code expectedLatestVersion} is still the latest version. The argument is a fence, not the
   * version to restore from: the version restored is the one this dataset is checked out at.
   *
   * <p>Unlike {@link #restore()}, this never rebases over commits that landed after the caller
   * inspected the table. If the latest version has advanced, or another writer publishes while the
   * restore is being committed, a {@link RuntimeException} reporting a retryable commit conflict is
   * thrown and this dataset is left unchanged. Reload the latest version, validate it again and
   * retry. The restore is published through the commit handler of this dataset, including
   * namespace-managed version registration.
   *
   * @param expectedLatestVersion the latest version the caller observed and validated before
   *     deciding to restore; must not be negative
   * @throws IllegalArgumentException if {@code expectedLatestVersion} is negative
   * @throws RuntimeException if the latest version is not {@code expectedLatestVersion}
   */
  public void restoreFrom(long expectedLatestVersion) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeRestoreFrom(expectedLatestVersion);
    }
  }

  private native void nativeRestoreFrom(long expectedLatestVersion);

  /**
   * Creates a new index on the dataset
   *
   * @param columns the columns to index from
   * @param indexType the index type
   * @param name the name of the created index
   * @param params index params
   * @param replace whether to replace the existing index
   * @return the metadata of the created index
   * @deprecated please use {@link Dataset#createIndex(IndexOptions)} instead.
   */
  @Deprecated
  public Index createIndex(
      List<String> columns,
      IndexType indexType,
      Optional<String> name,
      IndexParams params,
      boolean replace) {
    return createIndex(
        IndexOptions.builder(columns, indexType, params)
            .replace(replace)
            .withIndexName(name.orElse(null))
            .build());
  }

  /**
   * Creates a new index on the dataset.
   *
   * <p>Concurrent {@link #createIndex} calls that commit on the same Dataset handle are serialized.
   * Uncommitted builds (with fragment ids, or a BTree build from preprocessed data) only read this
   * handle's snapshot and may run concurrently.
   *
   * @param options options for building index
   * @return the metadata of the created index
   */
  public Index createIndex(IndexOptions options) {
    Preconditions.checkNotNull(options, "options cannot be null");
    return createIndexInternal(options, null);
  }

  /**
   * Creates a new index on the dataset while reporting stage-level progress.
   *
   * <p>Stage names, work units, and whether a total is available depend on the index type. The
   * callback must be thread-safe because Lance may invoke it concurrently from native runtime
   * threads. Callbacks may re-enter read-only methods on this Dataset. Conflicting write re-entry
   * from a callback is rejected; unrelated concurrent callers keep their normal wait behavior.
   * Concurrent {@link #createIndex} calls that commit on the same Dataset handle are serialized;
   * uncommitted builds may run concurrently.
   *
   * <pre>{@code
   * Index index = dataset.createIndex(options, new IndexBuildProgress() {
   *   public void stageStart(String stage, Optional<Long> total, String unit) { }
   *   public void stageProgress(String stage, long completed) { }
   *   public void stageComplete(String stage) { }
   * });
   * }</pre>
   *
   * @param options options for building index
   * @param progress thread-safe progress callback
   * @return the metadata of the created index
   */
  public Index createIndex(IndexOptions options, IndexBuildProgress progress) {
    Preconditions.checkNotNull(options, "options cannot be null");
    Preconditions.checkNotNull(progress, "progress cannot be null");
    return createIndexInternal(options, progress);
  }

  private Index createIndexInternal(IndexOptions options, IndexBuildProgress progress) {
    if (ContextIndexBuildProgress.isActive(this)) {
      throw new IllegalStateException("Dataset is busy in an index progress callback");
    }
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      // Uncommitted builds only read this handle's snapshot and never publish a new version, so
      // they skip the build lock. Mirrors skip_commit in the JNI layer.
      boolean commits =
          !options.getFragmentIds().isPresent()
              && !(options.getIndexType() == IndexType.BTREE
                  && options.getPreprocessedData().isPresent());
      if (commits) {
        acquireIndexBuildLock();
      }
      try {
        if (progress == null) {
          return nativeCreateIndex(
              options.getColumns(),
              options.getIndexType().getValue(),
              options.getIndexName(),
              options.getIndexParams(),
              options.isReplace(),
              options.isTrain(),
              options.getFragmentIds(),
              options.getIndexUUID(),
              options.getPreprocessedData().map(ArrowArrayStream::memoryAddress),
              options.getBaseId(),
              options.getColumnGroupId(),
              options.isGlobalOwnership());
        }
        return nativeCreateIndexWithProgress(
            options.getColumns(),
            options.getIndexType().getValue(),
            options.getIndexName(),
            options.getIndexParams(),
            options.isReplace(),
            options.isTrain(),
            options.getFragmentIds(),
            options.getIndexUUID(),
            options.getPreprocessedData().map(ArrowArrayStream::memoryAddress),
            new ContextIndexBuildProgress(this, progress),
            options.getBaseId(),
            options.getColumnGroupId(),
            options.isGlobalOwnership());
      } finally {
        if (commits) {
          indexBuildLock.unlock();
        }
      }
    }
  }

  private void acquireIndexBuildLock() {
    if (ContextIndexBuildProgress.isCallbackActive()) {
      // An outer index build waits for its callback to return, so waiting here could create a
      // cross-Dataset lock cycle between two concurrent builds.
      if (!indexBuildLock.tryLock()) {
        throw new IllegalStateException(
            "Dataset is busy with an index build and cannot start another build "
                + "from an index progress callback");
      }
    } else {
      indexBuildLock.lock();
    }
  }

  private native Index nativeCreateIndex(
      List<String> columns,
      int indexTypeCode,
      Optional<String> name,
      IndexParams params,
      boolean replace,
      boolean train,
      Optional<List<Integer>> fragments,
      Optional<String> indexUUID,
      Optional<Long> arrowStreamMemoryAddress,
      Optional<Integer> baseId,
      Optional<Integer> columnGroupId,
      boolean globalOwnership);

  private native Index nativeCreateIndexWithProgress(
      List<String> columns,
      int indexTypeCode,
      Optional<String> name,
      IndexParams params,
      boolean replace,
      boolean train,
      Optional<List<Integer>> fragments,
      Optional<String> indexUUID,
      Optional<Long> arrowStreamMemoryAddress,
      IndexBuildProgress progress,
      Optional<Integer> baseId,
      Optional<Integer> columnGroupId,
      boolean globalOwnership);

  /**
   * Drop an index by name.
   *
   * @param name the index name to drop
   */
  public void dropIndex(String name) {
    Preconditions.checkArgument(name != null && !name.isEmpty(), "name cannot be null or empty");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeDropIndex(name);
    }
  }

  private native void nativeDropIndex(String name);

  /**
   * Prewarm an index by name.
   *
   * <p>This loads the whole index into memory and caches it, which avoids cold start latency on
   * index queries. If the index does not fit in the index cache, the extra I/O is wasted.
   *
   * @param name the name of the index to prewarm
   */
  public void prewarmIndex(String name) {
    prewarmIndex(name, PrewarmOptions.builder().build());
  }

  /**
   * Prewarm an index by name with additional options.
   *
   * <pre>{@code
   * dataset.prewarmIndex(
   *     "text_idx", PrewarmOptions.builder().withPosition(true).build());
   * }</pre>
   *
   * @param name the name of the index to prewarm
   * @param options which segments to prewarm and what to load
   */
  public void prewarmIndex(String name, PrewarmOptions options) {
    Preconditions.checkArgument(name != null && !name.isEmpty(), "name cannot be null or empty");
    Preconditions.checkArgument(options != null, "options cannot be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativePrewarmIndex(name, options.isWithPosition(), options.getIndexSegments().orElse(null));
    }
  }

  private native void nativePrewarmIndex(
      String name, boolean withPosition, List<UUID> indexSegments);

  /**
   * @deprecated Call {@link #createIndex(IndexOptions)} with {@link
   *     IndexOptions.Builder#withFragmentIds(List)} to build each uncommitted segment. Optionally
   *     combine segments with {@link #mergeExistingIndexSegments}, then publish them with {@link
   *     #commitExistingIndexSegments}.
   */
  @Deprecated
  public void mergeIndexMetadata(
      String indexUUID, IndexType indexType, Optional<Integer> batchReadHead) {
    throw new IllegalArgumentException(
        indexType
            + " distributed indexing no longer supports merge_index_metadata. "
            + "Use createIndex with IndexOptions.Builder.withFragmentIds to build segments, "
            + "optionally merge them with mergeExistingIndexSegments, then call "
            + "commitExistingIndexSegments.");
  }

  /**
   * @deprecated Call {@link #createIndex(IndexOptions, IndexBuildProgress)} with {@link
   *     IndexOptions.Builder#withFragmentIds(List)} to build each uncommitted segment. Optionally
   *     combine segments with {@link #mergeExistingIndexSegments}, then publish them with {@link
   *     #commitExistingIndexSegments}.
   */
  @Deprecated
  public void mergeIndexMetadata(
      String indexUUID,
      IndexType indexType,
      Optional<Integer> batchReadHead,
      IndexBuildProgress progress) {
    mergeIndexMetadata(indexUUID, indexType, batchReadHead);
  }

  /** Merge uncommitted index segments into one segment. */
  public Index mergeExistingIndexSegments(List<Index> segments) {
    Preconditions.checkNotNull(segments, "segments cannot be null");
    Preconditions.checkArgument(!segments.isEmpty(), "segments cannot be empty");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeMergeExistingIndexSegments(segments);
    }
  }

  private native Index nativeMergeExistingIndexSegments(List<Index> segments);

  /**
   * Publish one or more existing physical index segments as a logical index.
   *
   * @param indexName logical index name
   * @param column indexed column name
   * @param segments physical segment metadata to publish
   * @return committed manifest metadata
   */
  public List<Index> commitExistingIndexSegments(
      String indexName, String column, List<Index> segments) {
    Preconditions.checkArgument(
        indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
    Preconditions.checkArgument(
        column != null && !column.isEmpty(), "column cannot be null or empty");
    Preconditions.checkNotNull(segments, "segments cannot be null");
    Preconditions.checkArgument(!segments.isEmpty(), "segments cannot be empty");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeCommitExistingIndexSegments(indexName, column, segments);
    }
  }

  private native List<Index> nativeCommitExistingIndexSegments(
      String indexName, String column, List<Index> segments);

  /**
   * Count the number of rows in the dataset.
   *
   * @return num of rows
   */
  public long countRows() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeCountRows(Optional.empty());
    }
  }

  /**
   * Count the number of rows in the dataset.
   *
   * @param filter the filter expr to count row
   * @return num of rows
   */
  public long countRows(String filter) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          null != filter && !filter.isEmpty(), "filter cannot be null or empty");
      return nativeCountRows(Optional.of(filter));
    }
  }

  private native long nativeCountRows(Optional<String> filter);

  /**
   * Find fragment IDs that may contain rows matching a SQL filter in this dataset snapshot.
   *
   * <p>This uses manifest and index metadata. Scan the returned candidates in the same snapshot and
   * apply the same filter to the rows. Bind query-scoped values such as {@code now()} once before
   * passing the filter to this method and the workers. Some fragments may contain no matching rows.
   *
   * <p>Fragment IDs are unsigned 32-bit values. IDs at or above 2^31 are returned as negative ints
   * with the same bit pattern; pass them unchanged to {@link ScanOptions.Builder#fragmentIds(List)}
   * and use {@link Integer#toUnsignedLong(int)} to display them.
   *
   * <pre>
   * int[] candidates = dataset.candidateFragmentIds("collection = 'manuals'");
   * </pre>
   *
   * @param filter a SQL boolean expression
   * @return candidate fragment IDs in ascending unsigned order
   */
  public int[] candidateFragmentIds(String filter) {
    Preconditions.checkArgument(
        filter != null && !filter.isEmpty(), "filter cannot be null or empty");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeCandidateFragmentIds(filter);
    }
  }

  private native int[] nativeCandidateFragmentIds(String filter);

  /**
   * Experimental: encodes one split of this snapshot for {@link LanceScanner#scanPartialState}. The
   * state holds only the fragments that {@code slices} name, so a worker reads the split without
   * downloading the full manifest. Use a split from {@link LanceScanner#planSplits} and send the
   * worker the bytes, this table's URI, and the planning scan's columns and SQL filter.
   *
   * <p>The bytes are opaque and valid only for the same Lance version. See {@link
   * LanceScanner#scanPartialState} for the limits of this step.
   *
   * <pre>{@code
   * List<List<FragmentSlice>> splits;
   * try (LanceScanner planner = dataset.newScan(scan)) {
   *   splits = planner.planSplits(SplitOptions.builder().maxRows(1_000_000).build());
   * }
   * byte[] state = dataset.serializePartialState(splits.get(0));
   * }</pre>
   *
   * @param slices the split to encode
   * @return the encoded state
   * @throws IllegalArgumentException if the dataset is closed or unpublished, or a slice names a
   *     fragment that is not in this snapshot, its end overflows, or it ends past the fragment's
   *     trusted physical row count, which needs a manifest writer version. Without a trusted count,
   *     the worker checks the range.
   * @throws UnsupportedOperationException for legacy (v1) storage
   */
  public byte[] serializePartialState(List<FragmentSlice> slices) {
    // Copy before taking the lock: reading a lazy list can call back into this dataset.
    List<FragmentSlice> split = new ArrayList<>(Preconditions.checkNotNull(slices, "slices"));
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeSerializePartialState(Optional.of(split));
    }
  }

  private native byte[] nativeSerializePartialState(Optional<List<FragmentSlice>> slices);

  /**
   * Returns the session associated with this dataset.
   *
   * <p>The session holds runtime state for the dataset, including index and metadata caches. If a
   * session was open when the dataset was opened with it, that session is returned. Otherwise, a
   * new session was created automatically.
   *
   * <p>The returned session can be used to open other datasets to share caches.
   *
   * @return the session associated with this dataset
   */
  public Session session() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      // Many native calls return a dataset without its session, so read it on first use. Concurrent
      // readers hold the lifecycle lock together, so this needs its own lock.
      synchronized (sessionLock) {
        if (session == null) {
          initializeSession();
        }
        return session;
      }
    }
  }

  private native long nativeGetSessionHandle();

  /**
   * Count rows matching a filter using a specific scalar index. This directly queries the index and
   * counts matching row addresses, which is more efficient than scanning when the index covers the
   * filter column.
   *
   * <p>Planning is pinned to {@code indexName}. A filter that cannot be answered by that scalar
   * index is rejected instead of scanning the table or selecting another index. Deleted rows are
   * excluded.
   *
   * @param indexName the name of the scalar index to use
   * @param filter the filter expression (e.g., "column = 5")
   * @param fragmentIds optional list of fragment IDs to restrict the count to
   * @return count of matching rows
   */
  public long countIndexedRows(
      String indexName, String filter, Optional<List<Integer>> fragmentIds) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
      Preconditions.checkArgument(
          filter != null && !filter.isEmpty(), "filter cannot be null or empty");
      return nativeCountIndexedRows(indexName, filter, fragmentIds);
    }
  }

  /**
   * Count rows matching a filter using explicit physical segments of a scalar index.
   *
   * <p>Only {@code segmentUuids} are opened. Their current fragment coverage defines the count
   * scope: matching deleted rows inside that scope are excluded, and rows outside it are not
   * counted. When {@code fragmentIds} is omitted, the scope is derived from that coverage. When it
   * is present, its set must equal the coverage; order does not matter. A mismatch is rejected with
   * an error that reports both sets.
   *
   * <p>The selection is accepted only when it includes every segment that contributes to that
   * coverage. After fragment reuse, one source segment can advertise every destination fragment
   * while still depending on its siblings. An incomplete selection is rejected, and the error names
   * the missing segment UUIDs. A segment whose coverage does not overlap the selection can be
   * queried alone.
   *
   * <p>An empty segment list, duplicate segment UUIDs, an unknown UUID, a UUID from a different
   * index, or a segment without fragment coverage is rejected. The existing three-argument method
   * remains available and does not take a segment list.
   *
   * @param indexName the logical scalar index name that every selected segment must belong to
   * @param filter the filter expression (e.g., "column = 5")
   * @param segmentUuids physical segment UUIDs to open; must be non-empty and contain no duplicates
   * @param fragmentIds optional fragment IDs that must match the selected segments' current
   *     coverage
   * @return count of matching rows in the selected segment scope
   */
  public long countIndexedRows(
      String indexName,
      String filter,
      List<UUID> segmentUuids,
      Optional<List<Integer>> fragmentIds) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
      Preconditions.checkArgument(
          filter != null && !filter.isEmpty(), "filter cannot be null or empty");
      Preconditions.checkNotNull(segmentUuids, "segmentUuids cannot be null");
      Preconditions.checkArgument(!segmentUuids.isEmpty(), "segmentUuids cannot be empty");
      return nativeCountIndexedRowsWithSegments(indexName, filter, segmentUuids, fragmentIds);
    }
  }

  private native long nativeCountIndexedRows(
      String indexName, String filter, Optional<List<Integer>> fragmentIds);

  private native long nativeCountIndexedRowsWithSegments(
      String indexName,
      String filter,
      List<UUID> segmentUuids,
      Optional<List<Integer>> fragmentIds);

  /**
   * Sum the encoded page-buffer sizes reported for the snapshot's fields.
   *
   * @return field bytes on disk
   */
  public long calculateDataSize() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetDataStatistics().getDataSize();
    }
  }

  /**
   * Calculate the statistics of the dataset.
   *
   * @return the statistics of the dataset
   */
  private native DataStatistics nativeGetDataStatistics();

  /**
   * Read the I/O counters of this dataset without resetting them.
   *
   * <p>This includes the primary store and only base stores already opened through this handle.
   * Stores shared with other handles include their activity too. For example, {@code
   * dataset.ioStatsSnapshot().getReadBytes()} is the number of bytes read so far.
   *
   * @return the I/O counted so far
   */
  public IoStats ioStatsSnapshot() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeIoStats(false);
    }
  }

  /**
   * Read and reset the I/O counters that {@link #ioStatsSnapshot()} reads.
   *
   * <p>Use this to measure one operation: call it once to clear the counters, run the operation,
   * and call it again. A reset affects every handle that shares a store with this dataset, and each
   * store is reset separately.
   *
   * @return the I/O counted since the counters were last reset
   */
  public IoStats ioStatsIncremental() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeIoStats(true);
    }
  }

  private native IoStats nativeIoStats(boolean reset);

  /**
   * Count distinct Lance-owned Blob v2 objects referenced by live rows of this snapshot. Each
   * shared object's full length is included once per resolved storage client and path. Inline
   * values and external objects are excluded. This scans descriptors, may spill object keys to
   * disk, and requests the length of each distinct object.
   *
   * <pre>{@code
   * try (Dataset snapshot = Dataset.open(uri, allocator)) {
   *   long blobBytes = snapshot.getReferencedBlobObjectBytes();
   * }
   * }</pre>
   *
   * @return the sum of the referenced object lengths in bytes
   */
  public long getReferencedBlobObjectBytes() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeReferencedBlobObjectBytes();
    }
  }

  private native long nativeReferencedBlobObjectBytes();

  /**
   * Get all fragments in this dataset.
   *
   * @return A list of {@link Fragment}.
   */
  public List<Fragment> getFragments() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      // Set a pointer in Fragment to dataset, to make it is easier to issue IOs
      // later.
      //
      // We do not need to close Fragments.
      return this.getFragmentsNative().stream()
          .map(metadata -> new Fragment(this, metadata))
          .collect(Collectors.toList());
    }
  }

  private native List<FragmentMetadata> getFragmentsNative();

  /**
   * Returns the storage bases registered by the current manifest.
   *
   * <p>Files without a base id resolve against this dataset's own URI. Files with a base id resolve
   * against the matching entry in this list.
   */
  public List<BasePath> getBasePaths() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetBasePaths();
    }
  }

  private native List<BasePath> nativeGetBasePaths();

  /**
   * Get per-fragment statistics for all fragments in this dataset version.
   *
   * <p>Unlike {@link #getFragments()}, this is a metadata-only bulk operation: no per-fragment Java
   * objects are materialized, and native code fills the returned primitive arrays directly. This
   * makes it suitable for planning over datasets with a very large number of fragments. Row counts
   * match {@link FragmentMetadata#getNumRows()} (physical rows minus deleted rows).
   *
   * @return per-fragment statistics as parallel arrays, in manifest order
   */
  public FragmentStatistics getFragmentStatistics() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetFragmentStatistics();
    }
  }

  private native FragmentStatistics nativeGetFragmentStatistics();

  /**
   * Get per-fragment physical row counts, base data-file sizes, and row slicing eligibility for
   * scan planning. Like {@link #getFragmentStatistics()}, this reads only the open snapshot's
   * metadata and returns arrays in manifest order.
   *
   * @return planning statistics including the basic fragment statistics from the same snapshot
   */
  public FragmentPlanningStatistics getFragmentPlanningStatistics() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetFragmentPlanningStatistics();
    }
  }

  private native FragmentPlanningStatistics nativeGetFragmentPlanningStatistics();

  /**
   * Get per-fragment column-layout statistics for this dataset version: how many data files hold a
   * column of the schema, each file's size and schema field count, the share of dead field slots,
   * and how many overlay files each fragment carries. Only manifest metadata is read.
   *
   * <p>This is an experimental API. It may change at any time.
   *
   * @return column-layout statistics as parallel arrays, in manifest order
   */
  public ColumnLayoutStatistics getColumnLayoutStatistics() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetColumnLayoutStatistics();
    }
  }

  private native ColumnLayoutStatistics nativeGetColumnLayoutStatistics();

  /**
   * Gets the arrow schema of the dataset. Decimal32 and Decimal64 fields keep their stored type
   * here, while data read from them arrives as Decimal128 (see {@link Dataset}).
   *
   * <p>Dictionary fields use Arrow's message format. For example, a string dictionary with 16-bit
   * indices has {@code field.getType()} equal to {@code Utf8} and {@code
   * field.getDictionary().getIndexType()} equal to {@code Int16}.
   *
   * @return the arrow schema
   */
  public Schema getSchema() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      try (ArrowSchema ffiArrowSchema = ArrowSchema.allocateNew(allocator)) {
        importFfiSchema(ffiArrowSchema.memoryAddress());
        return Utils.fromFfi(ffiArrowSchema, allocator);
      }
    }
  }

  private native void importFfiSchema(long arrowSchemaMemoryAddress);

  /**
   * Get the {@link org.lance.schema.LanceSchema} of the dataset with field ids. Dictionary fields
   * expose the same value and index types as {@link #getSchema()}.
   *
   * @return the LanceSchema
   */
  public LanceSchema getLanceSchema() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetLanceSchema();
    }
  }

  private native LanceSchema nativeGetLanceSchema();

  /**
   * Get the {@link org.lance.Transaction} of the dataset at the current version.
   *
   * @return the Transaction
   */
  public Optional<Transaction> readTransaction() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return Optional.ofNullable(nativeReadTransaction());
    }
  }

  private native Transaction nativeReadTransaction();

  /**
   * Optimize index metadata and segments for this dataset.
   *
   * @param options options controlling index optimization behavior
   */
  public void optimizeIndices(OptimizeOptions options) {
    Preconditions.checkNotNull(options);
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeOptimizeIndices(options);
    }
  }

  private native void nativeOptimizeIndices(OptimizeOptions options);

  /**
   * Record the minor version of the layout each new index segment is written in, so {@link
   * OptimizeOptions.Builder#maxRowsToUpgrade(long)} can rebuild segments that are behind. This
   * refuses writers that do not record minor versions, and cannot be undone.
   */
  public void startTrackingIndexMinorVersions() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeStartTrackingIndexMinorVersions();
    }
  }

  private native void nativeStartTrackingIndexMinorVersions();

  /**
   * @return all the created indexes names
   */
  public List<String> listIndexes() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeListIndexes();
    }
  }

  private native List<String> nativeListIndexes();

  /**
   * Get all indexes with full metadata.
   *
   * @return list of Index objects with complete metadata including index type and fragment coverage
   */
  public List<Index> getIndexes() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetIndexes();
    }
  }

  private native List<Index> nativeGetIndexes();

  /**
   * Get statistics for a specific index in JSON form.
   *
   * <p>The JSON structure matches the Rust/Python index_statistics API.
   *
   * @param indexName the name of the index
   * @return JSON string with index statistics
   */
  public Map<String, Object> getIndexStatistics(String indexName) {
    Preconditions.checkArgument(
        indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      String jsonDesc = nativeGetIndexStatistics(indexName);
      return JsonUtils.fromJson(jsonDesc);
    }
  }

  private native String nativeGetIndexStatistics(String indexName);

  /**
   * Returns results in UUID request order at this dataset's read version.
   *
   * <p>UUIDs must be nonempty, unique, non-null, and belong to {@code indexName}. System indices
   * are unsupported.
   *
   * <pre>{@code
   * List<IndexSegmentStatistics> segments =
   *     dataset.getIndexSegmentStatistics("vector_idx", segmentUuids);
   * Map<String, Object> statistics =
   *     dataset.getIndexStatisticsFromSegments("vector_idx", segments);
   * }</pre>
   */
  public List<IndexSegmentStatistics> getIndexSegmentStatistics(
      String indexName, List<UUID> indexUuids) {
    Preconditions.checkArgument(
        indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
    Preconditions.checkArgument(
        indexUuids != null && !indexUuids.isEmpty(), "indexUuids cannot be null or empty");
    Preconditions.checkArgument(
        indexUuids.stream().allMatch(indexUuid -> indexUuid != null),
        "indexUuids cannot contain null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetIndexSegmentStatistics(indexName, indexUuids);
    }
  }

  private native List<IndexSegmentStatistics> nativeGetIndexSegmentStatistics(
      String indexName, List<UUID> indexUuids);

  /**
   * Requires exactly one result per segment from this dataset and read version.
   *
   * <p>Input order is ignored; output follows manifest order. Coverage comes from dataset metadata.
   * Statistics are not recomputed. Outdated fragment metadata is rejected instead of migrated.
   *
   * <p>See {@link #getIndexSegmentStatistics} for a collection example.
   */
  public Map<String, Object> getIndexStatisticsFromSegments(
      String indexName, List<IndexSegmentStatistics> segmentStatistics) {
    Preconditions.checkArgument(
        indexName != null && !indexName.isEmpty(), "indexName cannot be null or empty");
    Preconditions.checkArgument(
        segmentStatistics != null && !segmentStatistics.isEmpty(),
        "segmentStatistics cannot be null or empty");
    Preconditions.checkArgument(
        segmentStatistics.stream().allMatch(statistics -> statistics != null),
        "segmentStatistics cannot contain null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return JsonUtils.fromJson(nativeGetIndexStatisticsFromSegments(indexName, segmentStatistics));
    }
  }

  private native String nativeGetIndexStatisticsFromSegments(
      String indexName, List<IndexSegmentStatistics> segmentStatistics);

  /**
   * Build global BM25 statistics for a full-text query across every committed segment of its
   * logical FTS index.
   *
   * <p>The returned opaque protobuf is bound to this dataset version and the exact segment set. It
   * also preserves every scoring query leaf's prepared vocabulary, Match term groups, or Phrase
   * token positions, including fuzzy expansions. It does not include documents in unindexed
   * fragments. Queries spanning more than one indexed column are not supported. V1 emits one
   * DOCUMENT-counted corpus with prepared Match/Phrase leaves. The caller must attach the payload
   * only to the same query used to produce it because V1 consumers cannot independently verify the
   * source query identity.
   *
   * <pre>{@code
   * FtsGlobalStatistics statistics =
   *     dataset.getFtsGlobalStatistics(FullTextQuery.match("hello", "text"));
   * byte[] transportPayload = statistics.toBytes();
   * }</pre>
   *
   * @param query full-text query whose token statistics should be collected
   * @return opaque, protobuf-encoded global FTS statistics
   */
  public FtsGlobalStatistics getFtsGlobalStatistics(FullTextQuery query) {
    return getFtsGlobalStatistics(query, FtsQueryOptions.builder().build());
  }

  /**
   * Builds global BM25 statistics using the requested logical FTS index. The index must match the
   * query's single field and document granularity. Statistics cover all its committed segments,
   * excluding unindexed data, with the same transport contract as {@link
   * #getFtsGlobalStatistics(FullTextQuery)}.
   *
   * <pre>{@code
   * FtsQueryOptions options = FtsQueryOptions.builder().indexName("text_raw").build();
   * FtsGlobalStatistics statistics = dataset.getFtsGlobalStatistics(query, options);
   * }</pre>
   *
   * @param query query whose token statistics should be collected
   * @param options logical FTS index selection; must not be null
   * @return opaque, protobuf-encoded global FTS statistics
   */
  public FtsGlobalStatistics getFtsGlobalStatistics(FullTextQuery query, FtsQueryOptions options) {
    Preconditions.checkNotNull(query, "query must not be null");
    Preconditions.checkNotNull(options, "options must not be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return FtsGlobalStatistics.fromBytes(
          nativeGetFtsGlobalStatistics(query, options.getIndexName()));
    }
  }

  private native byte[] nativeGetFtsGlobalStatistics(
      FullTextQuery query, Optional<String> indexName);

  /**
   * Describe indices on this dataset filtered by criteria.
   *
   * @param criteria filter options such as column, name or index capabilities
   * @return list of index descriptions
   */
  public List<IndexDescription> describeIndices(IndexCriteria criteria) {
    Preconditions.checkNotNull(criteria, "criteria cannot be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeDescribeIndices(Optional.of(criteria));
    }
  }

  /**
   * Describe all indices on this dataset.
   *
   * @return list of index descriptions
   */
  public List<IndexDescription> describeIndices() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeDescribeIndices(Optional.empty());
    }
  }

  private native List<IndexDescription> nativeDescribeIndices(Optional<IndexCriteria> criteria);

  /**
   * Describe indices on this dataset without materializing per-segment metadata.
   *
   * <p>The returned descriptions contain the same logical index properties and aggregate fragment
   * coverage as {@link #describeIndices(IndexCriteria)}, but their segment lists are empty. Use
   * this method when only summary information is needed, especially for indices covering many
   * fragments.
   *
   * @param criteria filter options such as column, name or index capabilities
   * @return list of index descriptions with empty segment lists
   */
  public List<IndexDescription> describeIndexSummaries(IndexCriteria criteria) {
    Preconditions.checkNotNull(criteria, "criteria cannot be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeDescribeIndexSummaries(Optional.of(criteria));
    }
  }

  /**
   * Describe all indices on this dataset without materializing per-segment metadata.
   *
   * <p>The returned descriptions contain aggregate fragment coverage and have empty segment lists.
   *
   * @return list of index descriptions with empty segment lists
   */
  public List<IndexDescription> describeIndexSummaries() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeDescribeIndexSummaries(Optional.empty());
    }
  }

  private native List<IndexDescription> nativeDescribeIndexSummaries(
      Optional<IndexCriteria> criteria);

  /**
   * Read zonemap statistics for a column.
   *
   * <p>Returns per-zone min/max/null_count/nan_count statistics for the given column, if a zonemap
   * index exists. Returns an empty list if no zonemap index exists for the column, or if the
   * column's type has no faithful {@link Comparable} representation: decimal, binary and nested
   * types, or an unsigned 64-bit column holding a value above {@link Long#MAX_VALUE}. A null min or
   * max means the zone has no comparable value: every value is null or, for a floating-point
   * column, every non-null value is NaN. A zone is known to be all null only when its null count
   * equals its zone length.
   *
   * <p>String bounds follow Arrow's UTF-8 byte ordering, which is not the same as {@link
   * String#compareTo(String)}: that method compares UTF-16 code units and orders some supplementary
   * characters differently.
   *
   * <p>The zonemap index file is typically small (one row per zone), so this is a lightweight
   * metadata-only operation suitable for calling on the driver during scan planning.
   *
   * @param columnName the column name
   * @return list of per-zone statistics, ordered by (fragment_id, zone_start)
   */
  public List<ZoneStats> getZonemapStats(String columnName) {
    Preconditions.checkArgument(
        columnName != null && !columnName.isEmpty(), "columnName cannot be null or empty");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      try (BufferAllocator zoneAllocator = new RootAllocator();
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(zoneAllocator)) {
        nativeGetZonemapStats(columnName, stream.memoryAddress());
        return readZoneStats(zoneAllocator, stream);
      }
    }
  }

  private native void nativeGetZonemapStats(String columnName, long streamAddress);

  /**
   * Builds the zones from the Arrow columns they cross JNI in. Creating them on the native side
   * takes several JNI calls per zone, which dominates the read of a large index.
   *
   * <p>The allocator must have no limit: an import that fails on one leaks the native zones.
   */
  private static List<ZoneStats> readZoneStats(
      BufferAllocator zoneAllocator, ArrowArrayStream stream) {
    List<ZoneStats> stats = new ArrayList<>();
    try (ArrowReader reader = Data.importArrayStream(zoneAllocator, stream)) {
      VectorSchemaRoot zones = reader.getVectorSchemaRoot();
      while (reader.loadNextBatch()) {
        BigIntVector fragmentIds = (BigIntVector) zones.getVector("fragment_id");
        BigIntVector zoneStarts = (BigIntVector) zones.getVector("zone_start");
        BigIntVector zoneLengths = (BigIntVector) zones.getVector("zone_length");
        FieldVector mins = zones.getVector("min");
        FieldVector maxs = zones.getVector("max");
        BigIntVector nullCounts = (BigIntVector) zones.getVector("null_count");
        BigIntVector nanCounts = (BigIntVector) zones.getVector("nan_count");
        for (int i = 0; i < zones.getRowCount(); i++) {
          stats.add(
              new ZoneStats(
                  (int) fragmentIds.get(i),
                  zoneStarts.get(i),
                  zoneLengths.get(i),
                  zoneBound(mins, i),
                  zoneBound(maxs, i),
                  nullCounts.get(i),
                  nanCounts.get(i)));
        }
      }
    } catch (IOException e) {
      throw new UncheckedIOException("Failed to read zonemap statistics", e);
    }
    return stats;
  }

  private static Comparable<?> zoneBound(FieldVector bounds, int zone) {
    // getObject returns an empty string for a null when Arrow's null check is turned off.
    Object bound = bounds.isNull(zone) ? null : bounds.getObject(zone);
    return bound instanceof Text ? bound.toString() : (Comparable<?>) bound;
  }

  /**
   * Get the table config of the dataset.
   *
   * @return the table config
   */
  public Map<String, String> getConfig() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetConfig();
    }
  }

  private native Map<String, String> nativeGetConfig();

  /**
   * Check whether the dataset uses stable row IDs.
   *
   * <p>Stable row IDs remain constant when a row is relocated or rewritten, whether by compaction,
   * an update, or a merge insert. This reads the manifest feature flag directly rather than the
   * user-facing config map.
   *
   * @return true if the dataset uses stable row IDs, whether enabled at creation or by a later
   *     migration
   */
  public boolean hasStableRowIds() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeHasStableRowIds();
    }
  }

  private native boolean nativeHasStableRowIds();

  /**
   * Get the library version that wrote the current manifest.
   *
   * <p>Older manifests may not contain writer version metadata.
   *
   * @return the current manifest writer version, or empty if unavailable
   */
  public Optional<WriterVersion> getWriterVersion() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return Optional.ofNullable(nativeGetWriterVersion());
    }
  }

  private native WriterVersion nativeGetWriterVersion();

  /**
   * Get the Lance file format version of this dataset.
   *
   * <p>The returned string will be one of: "0.1" (legacy), "2.0", "2.1", or "2.2".
   *
   * @return the Lance file format version string
   */
  public String getLanceFileFormatVersion() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetLanceFileFormatVersion();
    }
  }

  private native String nativeGetLanceFileFormatVersion();

  /**
   * Compact the dataset to improve performance.
   *
   * <p>This operation performs several optimizations:
   *
   * <ul>
   *   <li>Removes deleted rows from fragments
   *   <li>Removes dropped columns from fragments
   *   <li>Merges fragments that are too small
   * </ul>
   *
   * @param options compaction options to control the behavior
   */
  public void compact(CompactionOptions options) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeCompact(options);
    }
  }

  /** Compact the dataset with default options. */
  public void compact() {
    compact(CompactionOptions.builder().build());
  }

  private native void nativeCompact(CompactionOptions options);

  /**
   * Repack sparse Managed Blob payloads at the current branch head without moving rows.
   *
   * <p>Routine mode skips objects protected by tags, branch heads or fork points, detached
   * snapshots, and version hints. Ordinary unpinned history can expire normally.
   *
   * <p>When {@link PackEvacuationOptions#getForce()} is {@code true}, targeted Managed or Packed
   * payloads are moved and deleted slots are cleared at the current branch head only, ignoring cost
   * thresholds, {@code maxBytesToRewrite}, and snapshot pins. This may temporarily increase
   * storage. Physical deletion still requires removing any remaining references, expiring old
   * snapshots, and running cleanup.
   *
   * <p>On Lance file format 2.2, a rewrite that would separate a nested Blob column from its
   * siblings is rejected before staging to preserve compatibility with older readers (format 2.3
   * supports nested sibling splits). A concurrent commit rejects evacuation so a retry can reassess
   * liveness.
   *
   * @param options pack evacuation options to control selection and purge mode
   * @return payload accounting metrics for the committed evacuation
   */
  public PackEvacuationMetrics evacuateBlobPacks(PackEvacuationOptions options) {
    Preconditions.checkNotNull(options, "options cannot be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeEvacuateBlobPacks(options);
    }
  }

  /** Repack sparse Managed Blob payloads with default options. */
  public PackEvacuationMetrics evacuateBlobPacks() {
    return evacuateBlobPacks(PackEvacuationOptions.builder().build());
  }

  private native PackEvacuationMetrics nativeEvacuateBlobPacks(PackEvacuationOptions options);

  /**
   * Update the config of the dataset. This operation will only overwrite and NOT delete the
   * existing config.
   *
   * @param tableConfig the config to update
   * @deprecated Use {@link #newTransactionBuilder()} with {@link UpdateConfig} operation instead
   */
  @Deprecated
  public void updateConfig(Map<String, String> tableConfig) {
    if (ContextIndexBuildProgress.isActive(this)) {
      throw new IllegalStateException("Dataset is busy in an index progress callback");
    }
    commitConfigUpdate(UpdateMap.builder().updates(tableConfig).replace(false).build());
  }

  /**
   * Delete the config keys of the dataset.
   *
   * @param deleteKeys the config keys to delete
   * @deprecated Use {@link #newTransactionBuilder()} with {@link UpdateConfig} operation instead
   */
  @Deprecated
  public void deleteConfigKeys(Set<String> deleteKeys) {
    if (ContextIndexBuildProgress.isActive(this)) {
      throw new IllegalStateException("Dataset is busy in an index progress callback");
    }
    Map<String, String> deleteMap = new HashMap<>();
    deleteKeys.forEach(key -> deleteMap.put(key, null));
    commitConfigUpdate(UpdateMap.builder().updates(deleteMap).replace(false).build());
  }

  /**
   * Commits a config update and advances this handle without closing resources held by its readers.
   */
  private void commitConfigUpdate(UpdateMap updates) {
    UpdateConfig operation = UpdateConfig.builder().configUpdates(updates).build();
    try (Transaction transaction =
            new Transaction.Builder().readVersion(version()).operation(operation).build();
        Dataset newDataset = new CommitBuilder(this).execute(transaction);
        LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      // Another config commit or close can finish while this commit is returning.
      if (nativeDatasetHandle != 0 && nativeGetVersion().getId() < newDataset.version()) {
        long previous = nativeDatasetHandle;
        nativeDatasetHandle = newDataset.nativeDatasetHandle;
        newDataset.nativeDatasetHandle = previous;
      }
    }
  }

  /**
   * Acquires a shared read lock that pins the native dataset handle, blocking a concurrent {@link
   * #close()} until the lock is released.
   *
   * <p>Any code that passes this {@link Dataset} into a native method must hold this lock for the
   * whole native call; otherwise {@code close()} can release the native dataset mid-call and crash
   * the JVM. The lock is reentrant and intended for try-with-resources use.
   *
   * @return the acquired read lock
   * @throws IllegalArgumentException if the dataset is already closed
   */
  public LockManager.ReadLock acquireReadLock() {
    LockManager.ReadLock readLock = lockManager.acquireReadLock();
    if (nativeDatasetHandle == 0) {
      readLock.close();
      throw new IllegalArgumentException("Dataset is closed");
    }
    return readLock;
  }

  /**
   * Closes this dataset and releases any system resources associated with it. If the dataset is
   * already closed, then invoking this method has no effect.
   */
  @Override
  public void close() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      if (nativeDatasetHandle != 0) {
        releaseNativeDataset(nativeDatasetHandle);
        nativeDatasetHandle = 0;
      }
      if (ownsSession && session != null) {
        session.close();
        session = null;
        ownsSession = false;
      }
      if (ownedAllocator != null) {
        OwnedAllocator owner = ownedAllocator;
        ownedAllocator = null;
        if (owner.references.decrementAndGet() == 0) {
          owner.root.close();
        }
      }
    }
  }

  /**
   * Native method to release the Lance dataset resources associated with the given handle.
   *
   * @param handle The native handle to the dataset resource.
   */
  private native void releaseNativeDataset(long handle);

  // ===== BlobFile / Blob dataset entry points (JNI) =====
  private native List<BlobFile> nativeTakeBlobs(List<Long> rowIds, String column);

  private native List<BlobFile> nativeTakeBlobsByAddresses(List<Long> rowAddresses, String column);

  private native List<BlobFile> nativeTakeBlobsByIndices(List<Long> rowIndices, String column);

  private static void checkReadBufferSize(long bufferSize) {
    if (bufferSize < 0) {
      throw new IllegalArgumentException("bufferSize must be non-negative");
    }
  }

  static void setBlobReadBufferSize(List<BlobFile> blobs, long bufferSize) throws IOException {
    try {
      for (BlobFile blob : blobs) {
        if (blob != null) {
          blob.setReadBufferSize(bufferSize);
        }
      }
    } catch (IOException | RuntimeException e) {
      for (BlobFile blob : blobs) {
        if (blob != null) {
          try {
            blob.close();
          } catch (IOException | RuntimeException closeError) {
            e.addSuppressed(closeError);
          }
        }
      }
      throw e;
    }
  }

  /**
   * Open {@link BlobFile} handles for given row IDs on a blob column. Names and semantics align
   * with Rust/Python.
   *
   * <p>Pass logical row IDs read from {@code _rowid}, not physical row addresses from {@code
   * _rowaddr}. Use {@link #takeBlobsByAddresses(List, String)} for physical addresses.
   *
   * <p>Results preserve request order and duplicates. Valid empty blobs have size zero. Missing or
   * deleted row IDs fail the entire call.
   *
   * <pre>{@code
   * long rowId = 42L; // Example value from the _rowid column.
   * List<BlobFile> blobs = dataset.takeBlobs(List.of(rowId), "images");
   * for (BlobFile blob : blobs) {
   *   if (blob != null) {
   *     try (BlobFile file = blob) {
   *       byte[] data = file.read();
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param rowIds logical row IDs from the {@code _rowid} column
   * @param column blob column name
   * @return one {@link BlobFile} per row ID; null blob values are represented by null elements
   */
  public List<BlobFile> takeBlobs(List<Long> rowIds, String column) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          rowIds != null && !rowIds.isEmpty(), "rowIds cannot be null or empty");
      Preconditions.checkArgument(
          column != null && !column.isEmpty(), "column cannot be null or empty");
      return nativeTakeBlobs(rowIds, column);
    }
  }

  /**
   * Open {@link BlobFile} handles and set sequential read-ahead size.
   *
   * @param bufferSize sequential read-ahead size in bytes. {@code 0} disables read-ahead
   */
  public List<BlobFile> takeBlobs(List<Long> rowIds, String column, long bufferSize)
      throws IOException {
    checkReadBufferSize(bufferSize);
    List<BlobFile> blobs = takeBlobs(rowIds, column);
    setBlobReadBufferSize(blobs, bufferSize);
    return blobs;
  }

  /**
   * Open {@link BlobFile} handles for physical row addresses on a blob column.
   *
   * <p>Pass addresses read from {@code _rowaddr} in this dataset snapshot. Each address encodes
   * {@code (fragmentId << 32) | rowOffset}; the {@code long} carries the unsigned 64-bit bit
   * pattern unchanged. Addresses can change after compaction. Use {@link #takeBlobs(List, String)}
   * for logical {@code _rowid} values or {@link #takeBlobsByIndices(List, String)} for row offsets
   * in dataset order.
   *
   * <p>Results preserve request order and duplicates. Null blobs produce null list elements; valid
   * empty blobs produce handles with size zero. Missing or deleted addresses fail the entire call.
   * Callers must close every non-null handle.
   *
   * <pre>{@code
   * List<BlobFile> blobs = dataset.takeBlobsByAddresses(List.of(rowAddress), "images");
   * for (BlobFile blob : blobs) {
   *   if (blob != null) {
   *     try (BlobFile file = blob) {
   *       byte[] data = file.read();
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param rowAddresses non-empty list of physical addresses from the {@code _rowaddr} column
   * @param column blob column name
   * @return one element per requested address, including duplicates and null blobs
   * @throws IllegalArgumentException if the dataset is closed, the selector list is null, empty, or
   *     contains null, or the column name is null or empty
   */
  public List<BlobFile> takeBlobsByAddresses(List<Long> rowAddresses, String column) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          rowAddresses != null && !rowAddresses.isEmpty(), "rowAddresses cannot be null or empty");
      for (int i = 0; i < rowAddresses.size(); i++) {
        Preconditions.checkArgument(
            rowAddresses.get(i) != null, "rowAddresses[%s] cannot be null", i);
      }
      Preconditions.checkArgument(
          column != null && !column.isEmpty(), "column cannot be null or empty");
      return nativeTakeBlobsByAddresses(rowAddresses, column);
    }
  }

  /**
   * Open {@link BlobFile} handles by physical address and set sequential read-ahead size.
   *
   * <p>Uses the selector and result semantics of {@link #takeBlobsByAddresses(List, String)}.
   *
   * <pre>{@code
   * List<BlobFile> blobs = dataset.takeBlobsByAddresses(List.of(rowAddress), "images", 4096L);
   * for (BlobFile blob : blobs) {
   *   if (blob != null) {
   *     try (BlobFile file = blob) {
   *       byte[] data = file.read();
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param rowAddresses non-empty list of physical addresses from the {@code _rowaddr} column
   * @param column blob column name
   * @param bufferSize sequential read-ahead size in bytes. {@code 0} disables read-ahead
   * @return one element per requested address, including duplicates and null blobs
   * @throws IllegalArgumentException if {@code bufferSize} is negative or selection is invalid
   * @throws IOException if configuring read-ahead fails; all opened handles are closed on failure
   */
  public List<BlobFile> takeBlobsByAddresses(
      List<Long> rowAddresses, String column, long bufferSize) throws IOException {
    checkReadBufferSize(bufferSize);
    List<BlobFile> blobs = takeBlobsByAddresses(rowAddresses, column);
    setBlobReadBufferSize(blobs, bufferSize);
    return blobs;
  }

  /**
   * Open {@link BlobFile} handles for given row indices on a blob column.
   *
   * <p>Indices are zero-based offsets among live rows in dataset order. Results preserve request
   * order and duplicates. Valid empty blobs have size zero. Out-of-range indices fail the entire
   * call.
   *
   * <pre>{@code
   * List<BlobFile> blobs = dataset.takeBlobsByIndices(List.of(0L), "images");
   * for (BlobFile blob : blobs) {
   *   if (blob != null) {
   *     try (BlobFile file = blob) {
   *       byte[] data = file.read();
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param rowIndices row offsets within dataset
   * @param column blob column name
   * @return one {@link BlobFile} per row index; null blob values are represented by null elements
   */
  public List<BlobFile> takeBlobsByIndices(List<Long> rowIndices, String column) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Preconditions.checkArgument(
          rowIndices != null && !rowIndices.isEmpty(), "rowIndices cannot be null or empty");
      Preconditions.checkArgument(
          column != null && !column.isEmpty(), "column cannot be null or empty");
      return nativeTakeBlobsByIndices(rowIndices, column);
    }
  }

  /**
   * Open {@link BlobFile} handles by row index and set sequential read-ahead size.
   *
   * @param bufferSize sequential read-ahead size in bytes. {@code 0} disables read-ahead
   */
  public List<BlobFile> takeBlobsByIndices(List<Long> rowIndices, String column, long bufferSize)
      throws IOException {
    checkReadBufferSize(bufferSize);
    List<BlobFile> blobs = takeBlobsByIndices(rowIndices, column);
    setBlobReadBufferSize(blobs, bufferSize);
    return blobs;
  }

  /**
   * Checks if the dataset is closed.
   *
   * @return true if the dataset is closed, false otherwise.
   */
  public boolean closed() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      return nativeDatasetHandle == 0;
    }
  }

  /**
   * Returns the fragment with the given ID.
   *
   * @param fragmentId the ID of the fragment
   * @return the fragment
   * @throws NullPointerException if this version of the dataset has no such fragment
   * @throws IllegalArgumentException if the dataset is closed
   */
  public Fragment getFragment(int fragmentId) {
    try (LockManager.ReadLock readLock = acquireReadLock()) {
      FragmentMetadata metadata = getFragmentNative(fragmentId);
      Preconditions.checkNotNull(metadata, "Fragment %s does not exist", fragmentId);
      return new Fragment(this, metadata);
    }
  }

  private native FragmentMetadata getFragmentNative(int fragmentId);

  /**
   * Returns a {@link Tags} instance for performing tag-related operations on the dataset.
   *
   * @return new {@code Tags} instance for dataset tag operations
   * @see Tags
   */
  public Tags tags() {
    return new Tags();
  }

  /** Branch operations aligned with Rust's Dataset branch APIs. */
  public Branches branches() {
    return new Branches();
  }

  /**
   * Create a branch at a specified version. The returned Dataset points to the created branch's
   * initial version. The branch name {@code "main"} is reserved for the default branch and cannot
   * be used as a new branch name.
   *
   * @param branch the branch name to create
   * @param ref the reference to create branch from. In reference contexts, {@code "main"} is an
   *     alias for the default branch.
   * @return a new Dataset of the branch
   */
  public Dataset createBranch(String branch, Ref ref) {
    Preconditions.checkArgument(branch != null && ref != null, "branch and ref cannot be null");
    return innerCreateBranch(branch, ref, Optional.empty());
  }

  /**
   * Create a branch at a specified version. The returned Dataset points to the created branch's
   * initial version. The branch name {@code "main"} is reserved for the default branch and cannot
   * be used as a new branch name.
   *
   * @param branch the branch name to create
   * @param ref the reference to create branch from. In reference contexts, {@code "main"} is an
   *     alias for the default branch.
   * @param storageOptions the storage options to create branch with
   * @return a new Dataset of the branch
   */
  public Dataset createBranch(String branch, Ref ref, Map<String, String> storageOptions) {
    Preconditions.checkArgument(branch != null && ref != null, "branch and ref cannot be null");
    Preconditions.checkArgument(
        storageOptions != null && !storageOptions.isEmpty(), "storageOptions cannot be null");
    return innerCreateBranch(branch, ref, Optional.of(storageOptions));
  }

  private Dataset innerCreateBranch(
      String branch, Ref ref, Optional<Map<String, String>> storageOptions) {
    Preconditions.checkArgument(branch != null, "Branch cannot be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Dataset created = nativeCreateBranch(branch, ref, storageOptions);
      created.initializeDerivedAllocator(this, true);
      created.initializeSession();
      return created;
    }
  }

  /**
   * Checkout using a unified {@link Ref} which can be a tag, the latest version on the default
   * branch or a named branch, or a specified (branch_name, version_number). In reference contexts,
   * {@code "main"} is an alias for the default branch.
   *
   * @param ref the checkout reference
   * @return a new Dataset instance checked out to the specified reference
   */
  public Dataset checkout(Ref ref) {
    Preconditions.checkNotNull(ref);
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return initializeCheckoutDataset(nativeCheckout(ref));
    }
  }

  /**
   * Get the table metadata of the dataset.
   *
   * @return the table metadata as a map of key-value pairs
   */
  public Map<String, String> getTableMetadata() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetTableMetadata();
    }
  }

  private native Map<String, String> nativeGetTableMetadata();

  /**
   * Get the clustering definitions recorded in the manifest of this version.
   *
   * <p>Change them with {@link CommitBuilder#clusteringDefinitions(List)}.
   *
   * @return the clustering definitions, in manifest order; empty if the table has none
   */
  public List<ClusteringDefinition> getClusteringDefinitions() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetClusteringDefinitions();
    }
  }

  private native List<ClusteringDefinition> nativeGetClusteringDefinitions();

  /**
   * Get the highest clustering definition id ever allocated in this table's lineage.
   *
   * <p>A new definition takes an id above this value. Ids are never reused, so the value stays when
   * definitions are removed.
   *
   * @return the highest allocated clustering id, within the unsigned 32-bit range; 0 if the table
   *     never had a definition
   */
  public long getMaxClusteringId() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeGetMaxClusteringId();
    }
  }

  private native long nativeGetMaxClusteringId();

  /** Tag operations of the dataset. */
  public class Tags {

    /**
     * Observe a canonical tag for a later generation-checked update. Supported by native memory,
     * supported Unix filesystems, and native GCS and Azure stores using the default HTTP transport.
     * Local writers must use Lance's inode coordination. Cloud updates must fit the single PUT
     * threshold (LANCE_INITIAL_UPLOAD_SIZE). Keep the observation in a try-with-resources block to
     * release any local file descriptor.
     *
     * <pre>{@code
     * try (TagSnapshot release = dataset.tags().observe("release")) {
     *   if (release.getContents().getVersion() == 1) {
     *     release.update(Ref.ofMain(2));
     *   }
     * }
     * }</pre>
     */
    public TagSnapshot observe(String tag) {
      Preconditions.checkNotNull(tag, "tag");
      try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        return nativeObserveTag(tag);
      }
    }

    /**
     * Create a new tag on the default branch. This is left for compatibility. We should use {@link
     * #create(String, Ref)} instead.
     *
     * @param tag the tag name
     * @param versionNumber the version number to tag
     */
    public void create(String tag, long versionNumber) {
      Preconditions.checkArgument(versionNumber > 0, "versionNumber must be greater than 0");
      create(tag, Ref.ofMain(versionNumber));
    }

    /**
     * Create a new tag on a specified branch.
     *
     * @param tag the tag name
     * @param ref the referenced version to tag. In reference contexts, {@code "main"} is an alias
     *     for the default branch.
     */
    public void create(String tag, Ref ref) {
      Preconditions.checkArgument(tag != null, "Tag name cannot be null");
      Preconditions.checkArgument(ref != null, "ref cannot be null");
      try (LockManager.WriteLock readLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeCreateTag(tag, ref);
      }
    }

    /**
     * Creates a new tag on the specified branch. This method will be removed in version 2.0.0. Use
     * {@link #create(String, Ref)} instead.
     *
     * @param tag the name of the tag to create
     * @param versionNumber the version number (or commit reference) to associate with the tag
     * @param targetBranch the branch to tag. In reference contexts, {@code "main"} is an alias for
     *     the default branch.
     */
    @Deprecated
    public void create(String tag, long versionNumber, String targetBranch) {
      create(tag, Ref.ofBranch(targetBranch, versionNumber));
    }

    /**
     * Delete a tag from this dataset.
     *
     * @param tag the tag name
     */
    public void delete(String tag) {
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeDeleteTag(tag);
      }
    }

    /**
     * Update a tag to a new version_number on the default branch. This is left for compatibility.
     * We should use {@link #update(String, Ref)} instead.
     *
     * @param tag the tag name
     * @param versionNumber the versionNumber on the default branch.
     */
    public void update(String tag, long versionNumber) {
      Preconditions.checkArgument(versionNumber > 0, "version_number must be greater than 0");
      update(tag, Ref.ofMain(versionNumber));
    }

    /**
     * Update a tag to a new reference.
     *
     * @param tag the tag name
     * @param ref the referenced version to tag. In reference contexts, {@code "main"} is an alias
     *     for the default branch.
     */
    public void update(String tag, Ref ref) {
      Preconditions.checkArgument(tag != null, "tag cannot be null");
      Preconditions.checkArgument(ref != null, "ref cannot be null");
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeUpdateTag(tag, ref);
      }
    }

    public void replaceMetadata(String tag, Map<String, String> metadata) {
      Preconditions.checkArgument(tag != null, "tag cannot be null");
      Preconditions.checkArgument(metadata != null, "metadata cannot be null");
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeReplaceTagMetadata(tag, metadata);
      }
    }

    /**
     * List all tags of the dataset.
     *
     * @return a list of tags
     */
    public List<Tag> list() {
      try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        return nativeListTags();
      }
    }

    /**
     * Get the version of a tag in the dataset.
     *
     * @param tag the tag name
     * @return the version of the tag
     */
    public long getVersion(String tag) {
      try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        return nativeGetVersionByTag(tag);
      }
    }
  }

  /** Branch operations of the dataset. */
  public class Branches {

    /**
     * Delete a branch and its metadata.
     *
     * @param branchName the branch to delete. {@code "main"} is reserved for the default branch and
     *     cannot be deleted as a named branch.
     */
    public void delete(String branchName) {
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeDeleteBranch(branchName);
      }
    }

    /**
     * Delete only the generation returned by {@link #list()}, rechecking tags and descendants.
     * Commits and metadata changes preserve the generation. Coordinate writers separately. Inspect
     * the current state before retrying if cleanup fails after ref removal.
     *
     * <pre>{@code
     * dataset.branches().deleteIfMatches(inspectedBranch);
     * }</pre>
     *
     * @throws UnsupportedOperationException if the target has only a synthetic legacy identifier
     * @throws RuntimeException if the branch is missing, replaced or blocked
     */
    public void deleteIfMatches(Branch expected) {
      Preconditions.checkNotNull(expected, "expected cannot be null");
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeDeleteBranchIfMatches(expected.getName(), expected.getBranchIdentifier());
      }
    }

    /**
     * List all branches in this dataset.
     *
     * @return a list of Branch objects
     */
    public List<Branch> list() {
      try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        return nativeListBranches();
      }
    }

    public void replaceMetadata(String branchName, Map<String, String> metadata) {
      Preconditions.checkArgument(branchName != null, "branchName cannot be null");
      Preconditions.checkArgument(metadata != null, "metadata cannot be null");
      try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
        Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
        nativeReplaceBranchMetadata(branchName, metadata);
      }
    }
  }

  /**
   * Execute SQL query on the dataset. The underlying SQL engine is DataFusion. Please refer to the
   * DataFusion documentation for supported SQL syntax. The {@code hybrid} table function combines
   * vector and full-text search on this snapshot using the configured SQL table name.
   *
   * @param sql SELECT statement to execute. The default FROM table name is `dataset`, for example:
   *     SELECT * FROM `dataset` LIMIT 10. If FROM table name is a custom value, the {@link
   *     SqlQuery#tableName(String)} should be invoked to set the custom table name.
   * @return a SqlQuery instance.
   */
  public SqlQuery sql(String sql) {
    return new SqlQuery(this, sql);
  }

  /**
   * Compute the delta between current version and this version.
   *
   * @param comparedAgainst the version to compare the current dataset against
   * @return a DatasetDelta view
   * @throws IllegalArgumentException if mutual exclusivity or completeness rules are violated
   */
  public DatasetDelta delta(long comparedAgainst) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeBuildDelta(Optional.of(comparedAgainst), Optional.empty(), Optional.empty());
    }
  }

  /**
   * Compute the delta between both {@code beginVersion} (exclusive) and {@code endVersion}
   * (inclusive).
   *
   * @param beginVersion the beginning version (exclusive) for explicit range
   * @param endVersion the ending version (inclusive) for explicit range
   * @return a DatasetDelta view
   * @throws IllegalArgumentException if mutual exclusivity or completeness rules are violated
   */
  public DatasetDelta delta(long beginVersion, long endVersion) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeBuildDelta(Optional.empty(), Optional.of(beginVersion), Optional.of(endVersion));
    }
  }

  private native DatasetDelta nativeBuildDelta(
      Optional<Long> comparedAgainst, Optional<Long> beginVersion, Optional<Long> endVersion);

  /**
   * Merge source data with the existing target data.
   *
   * <p>This will take in the source, merge it with the existing target data, and insert new rows,
   * update existing rows, and delete existing rows.
   *
   * <p>It is important that after merge insert, the current dataset is changed and should be
   * closed. The merged new dataset is contained in the MergeInsertResult.
   *
   * @param mergeInsert merge insert options
   * @param source ArrowArrayStream source data
   * @return MergeInsertResult containing the new merged Dataset.
   */
  public MergeInsertResult mergeInsert(MergeInsertParams mergeInsert, ArrowArrayStream source) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      MergeInsertResult result = nativeMergeInsert(mergeInsert, source.memoryAddress());

      result.dataset().initializeDerivedAllocator(this);

      return result;
    }
  }

  private native MergeInsertResult nativeMergeInsert(
      MergeInsertParams mergeInsert, long arrowStreamMemoryAddress);

  /**
   * Execute a merge insert and prepare its transaction for a later commit.
   *
   * <p>Preparation consumes the source stream and may write data and deletion files. The prepared
   * transaction publishes a new version when committed. Use the returned transaction with {@link
   * CommitBuilder#execute(Transaction)} or {@link #commitTransaction(Transaction)} to retain the
   * row information needed for conflict resolution. In case of a conflict, prepare again against
   * the latest version with a new source stream.
   *
   * <pre>{@code
   * try (UncommittedMergeInsertResult result = dataset.mergeInsertUncommitted(params, source);
   *     Dataset committed = dataset.commitTransaction(result.transaction())) {
   *   // Read the committed dataset.
   * }
   * }</pre>
   *
   * @param mergeInsert merge insert options
   * @param source source data, consumed by this call
   * @return the prepared transaction and execution statistics
   */
  public UncommittedMergeInsertResult mergeInsertUncommitted(
      MergeInsertParams mergeInsert, ArrowArrayStream source) {
    try (LockManager.ReadLock readLock = acquireReadLock()) {
      return nativeMergeInsertUncommitted(mergeInsert, source.memoryAddress());
    }
  }

  private native UncommittedMergeInsertResult nativeMergeInsertUncommitted(
      MergeInsertParams mergeInsert, long arrowStreamMemoryAddress);

  /**
   * Analyze one streaming merge without committing a dataset version.
   *
   * <p>The stream has no materialized statistics and is consumed once. Analysis can write temporary
   * data, deletion and replay files, then cleans up uncommitted data. Execution errors return
   * partial reports; planning/validation errors throw. Cleanup failures are logged for orphan
   * cleanup. Cancelling execution can interrupt cleanup. Join and write times overlap; pool peaks
   * measure DataFusion reservations rather than process memory.
   *
   * <p>For example, inspect {@code report.getReplaySpills().getBytesWritten()} to diagnose staging,
   * and {@code report.getExecution().getError()} for an execution failure.
   *
   * @param mergeInsert the same options accepted by {@link #mergeInsert}
   * @param source streaming source, consumed by this call
   * @return an operation-owned protobuf-backed diagnostic snapshot
   */
  public MergeInsertAnalysis analyzeMergeInsert(
      MergeInsertParams mergeInsert, ArrowArrayStream source) {
    try (LockManager.ReadLock ignored = acquireReadLock()) {
      return nativeAnalyzeMergeInsert(mergeInsert, source.memoryAddress());
    }
  }

  private native MergeInsertAnalysis nativeAnalyzeMergeInsert(
      MergeInsertParams mergeInsert, long arrowStreamMemoryAddress);

  /**
   * Update column values for rows matching an optional predicate.
   *
   * <p>This is similar to SQL's {@code UPDATE} statement: the entries of {@link
   * UpdateParams#updates()} map target column names to SQL expressions evaluated for every row that
   * satisfies {@link UpdateParams#whereClause()}. If no predicate is provided, every row is
   * updated.
   *
   * <p>The predicate may reference dataset columns as well as the system columns {@code _rowid},
   * {@code _rowaddr}, and {@code _rowoffset}, allowing rows to be targeted by stable row id (e.g.
   * {@code "_rowid IN (1, 2, 3)"}).
   *
   * <p>This call does not mutate the current {@code Dataset} instance: it still references the
   * pre-update version. Callers should close this {@code Dataset} and switch to {@link
   * UpdateResult#getDataset()}, which holds the newly committed version.
   *
   * @param params update parameters
   * @return UpdateResult containing the new committed Dataset and the number of rows updated.
   */
  public UpdateResult update(UpdateParams params) {
    Preconditions.checkNotNull(params, "params must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      UpdateResult result = nativeUpdate(params);

      result.getDataset().initializeDerivedAllocator(this);

      return result;
    }
  }

  private native UpdateResult nativeUpdate(UpdateParams params);

  /**
   * Initialize MemWAL on this dataset.
   *
   * <p>Must be called once before any call to {@link #memWalWriter}. Append-only tables may omit
   * primary-key metadata; primary keys are only required for primary-key lookup and last-write-wins
   * deduplication workflows.
   *
   * @param params MemWAL initialization parameters
   */
  public void initializeMemWal(InitializeMemWalParams params) {
    Preconditions.checkNotNull(params, "params must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      nativeInitializeMemWal(params);
    }
  }

  private native void nativeInitializeMemWal(InitializeMemWalParams params);

  /**
   * Return the MemWAL index details for this dataset, or {@link Optional#empty()} if MemWAL has not
   * been initialized.
   *
   * @return the MemWAL index details, if any
   */
  public Optional<MemWalIndexDetails> memWalIndexDetails() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return Optional.ofNullable(nativeMemWalIndexDetails());
    }
  }

  private native MemWalIndexDetails nativeMemWalIndexDetails();

  /**
   * Get a {@link ShardWriter} for the specified shard.
   *
   * <p>{@link #initializeMemWal} must be called before using this method.
   *
   * @param shardId UUID string identifying the write shard
   * @param config overrides for this writer. Pass {@code null} to use the table defaults.
   * @return a ShardWriter for the shard
   */
  public ShardWriter memWalWriter(String shardId, ShardWriterConfig config) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return ShardWriter.create(this, shardId, config);
    }
  }

  /** Get a {@link ShardWriter} for the specified shard using the table defaults. */
  public ShardWriter memWalWriter(String shardId) {
    return memWalWriter(shardId, null);
  }

  private native void nativeCreateTag(String tag, Ref ref);

  private native void nativeDeleteTag(String tag);

  private native void nativeUpdateTag(String tag, Ref ref);

  private native TagSnapshot nativeObserveTag(String tag);

  private native void nativeReplaceTagMetadata(String tag, Map<String, String> metadata);

  private native List<Tag> nativeListTags();

  private native long nativeGetVersionByTag(String tag);

  // ===== Branch native methods =====
  private native Dataset nativeCheckout(Ref ref);

  private native Dataset nativeCreateBranch(
      String branch, Ref ref, Optional<Map<String, String>> storageOptions);

  private native void nativeDeleteBranch(String branch);

  private native void nativeDeleteBranchIfMatches(
      String branch, List<Branch.BranchVersionMapping> branchIdentifier);

  private native List<Branch> nativeListBranches();

  private native void nativeReplaceBranchMetadata(String branch, Map<String, String> metadata);

  public Dataset shallowClone(String targetPath, Ref ref) {
    return shallowClone(targetPath, ref, null);
  }

  /**
   * Shallow clone the specified tag into a new dataset at the target path.
   *
   * <p>This creates a new dataset that references the data files from the source dataset without
   * copying them. Only metadata is written at the destination.
   *
   * @param targetPath the URI to clone the dataset into
   * @param ref the referred version of the current dataset
   * @param storageOptions Optional object store options for the destination dataset; empty uses
   *     default store parameters
   * @return a new Dataset instance at the target path
   */
  public Dataset shallowClone(String targetPath, Ref ref, Map<String, String> storageOptions) {
    Preconditions.checkArgument(targetPath != null, "Target path can not be null");
    Preconditions.checkArgument(ref != null, "globalVersion can not be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      Dataset newDataset = nativeShallowClone(targetPath, ref, Optional.ofNullable(storageOptions));
      newDataset.initializeDerivedAllocator(this);
      return newDataset;
    }
  }

  private native Dataset nativeShallowClone(
      String targetPath, Ref ref, Optional<Map<String, String>> storageOptions);

  /**
   * Deep clone the specified version into a new dataset at the target path, using default store
   * parameters.
   *
   * @param targetPath the URI to clone the dataset into
   * @param ref the referred version of the current dataset
   * @return a new Dataset instance at the target path
   * @see #deepClone(String, Ref, Map)
   */
  public Dataset deepClone(String targetPath, Ref ref) {
    return deepClone(targetPath, ref, null);
  }

  /**
   * Deep clone the specified version into a new dataset at the target path.
   *
   * <p>Unlike {@link #shallowClone(String, Ref, Map)}, this copies the data files, so the new
   * dataset does not depend on the source. The target can live in a different object store. Other
   * reads on this handle can continue during the copy. The returned handle can be used after the
   * source is closed.
   *
   * @param targetPath the URI to clone the dataset into
   * @param ref the referred version of the current dataset
   * @param storageOptions Optional object store options for the destination dataset; empty uses
   *     default store parameters
   * @return a new Dataset instance at the target path
   */
  public Dataset deepClone(String targetPath, Ref ref, Map<String, String> storageOptions) {
    Preconditions.checkArgument(targetPath != null, "Target path can not be null");
    Preconditions.checkArgument(ref != null, "ref can not be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return initializeIndependentDataset(
          nativeDeepClone(targetPath, ref, Optional.ofNullable(storageOptions)));
    }
  }

  private native Dataset nativeDeepClone(
      String targetPath, Ref ref, Optional<Map<String, String>> storageOptions);

  /**
   * Create a cleanup operation for the specified policy.
   *
   * <p>Use {@link CleanupOperation#explain()} to inspect what cleanup would remove without deleting
   * files, or {@link CleanupOperation#execute()} to perform cleanup.
   *
   * @param policy cleanup policy
   * @return cleanup operation
   */
  public CleanupOperation cleanup(CleanupPolicy policy) {
    Preconditions.checkNotNull(policy, "policy cannot be null");
    return new CleanupOperation(this, policy);
  }

  /**
   * Cleanup dataset based on a specified policy.
   *
   * @param policy cleanup policy
   * @return removal stats
   */
  public RemovalStats cleanupWithPolicy(CleanupPolicy policy) {
    return cleanup(policy).execute();
  }

  RemovalStats executeCleanup(
      CleanupPolicy policy,
      Optional<Long> deleteConcurrency,
      Optional<Long> deleteRateLimit,
      Optional<String> retentionPolicyJson) {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeCleanupWithPolicy(
          policy, deleteConcurrency, deleteRateLimit, retentionPolicyJson);
    }
  }

  private native RemovalStats nativeCleanupWithPolicy(
      CleanupPolicy policy,
      Optional<Long> deleteConcurrency,
      Optional<Long> deleteRateLimit,
      Optional<String> retentionPolicyJson);

  /**
   * Remove version history without deleting any data files.
   *
   * <p>Unlike {@link #cleanupWithPolicy}, this does not compute the set of live data files, so it
   * does not read the manifests it expires. Data files that only an expired version referenced are
   * left behind as unreferenced; the next cleanup reclaims them, and is cheaper for having fewer
   * manifests to read. The intended order is expire, then clean up.
   *
   * <p>The newest version, tags on the current branch, and versions a branch is rooted at are never
   * removed.
   *
   * @param policy expiry policy
   * @return expiry stats; a non-zero {@code failedDeletes} means the run completed without removing
   *     everything it selected
   */
  public ExpireVersionsStats expireVersions(ExpireVersionsPolicy policy) {
    Preconditions.checkNotNull(policy, "policy cannot be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeExpireVersions(policy);
    }
  }

  private native ExpireVersionsStats nativeExpireVersions(ExpireVersionsPolicy policy);

  /**
   * Report what {@link #expireVersions} would remove, without removing it.
   *
   * <p>A dry run: no manifest is deleted to produce this.
   *
   * @param policy expiry policy, the same one you would pass to {@link #expireVersions}
   * @return the versions that would be removed and the stats that would result
   */
  public ExpireVersionsPlan explainExpireVersions(ExpireVersionsPolicy policy) {
    Preconditions.checkNotNull(policy, "policy cannot be null");
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeExplainExpireVersions(policy);
    }
  }

  private native ExpireVersionsPlan nativeExplainExpireVersions(ExpireVersionsPolicy policy);

  CleanupExplanation explainCleanup(
      CleanupPolicy policy,
      Optional<Long> maxCandidateFiles,
      Optional<String> retentionPolicyJson) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDatasetHandle != 0, "Dataset is closed");
      return nativeExplainCleanupWithPolicy(policy, maxCandidateFiles, retentionPolicyJson);
    }
  }

  private native CleanupExplanation nativeExplainCleanupWithPolicy(
      CleanupPolicy policy, Optional<Long> maxCandidateFiles, Optional<String> retentionPolicyJson);
}

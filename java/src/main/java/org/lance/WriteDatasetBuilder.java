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

import org.lance.file.FileWriteOptions;
import org.lance.namespace.LanceNamespace;
import org.lance.namespace.model.DeclareTableRequest;
import org.lance.namespace.model.DeclareTableResponse;
import org.lance.namespace.model.DescribeTableRequest;
import org.lance.namespace.model.DescribeTableResponse;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Builder for writing datasets.
 *
 * <p>This builder provides a fluent API for creating or writing to datasets either directly to a
 * URI or through a LanceNamespace. When using a namespace, the table location and storage options
 * are automatically managed with credential vending support.
 *
 * <p>Example usage with URI and reader:
 *
 * <pre>{@code
 * Dataset dataset = Dataset.write(allocator)
 *     .reader(myReader)
 *     .uri("s3://bucket/table.lance")
 *     .mode(WriteMode.CREATE)
 *     .execute();
 * }</pre>
 *
 * <p>Example usage with namespace client:
 *
 * <pre>{@code
 * Dataset dataset = Dataset.write(allocator)
 *     .reader(myReader)
 *     .namespaceClient(myNamespaceClient)
 *     .tableId(Arrays.asList("my_table"))
 *     .mode(WriteMode.CREATE)
 *     .execute();
 * }</pre>
 */
public class WriteDatasetBuilder {
  private BufferAllocator allocator;
  private ArrowReader reader;
  private ArrowArrayStream stream;
  private String uri;
  private LanceNamespace namespaceClient;
  private List<String> tableId;
  private WriteParams.WriteMode mode = WriteParams.WriteMode.CREATE;
  private Schema schema;
  private Map<String, String> storageOptions = new HashMap<>();
  private Map<String, String> properties = new HashMap<>();
  private Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
  private boolean ignoreNamespaceStorageOptions = false;
  private Optional<Integer> maxRowsPerFile = Optional.empty();
  private Optional<Integer> maxRowsPerGroup = Optional.empty();
  private Optional<Long> maxBytesPerFile = Optional.empty();
  private FileWriteOptions fileWriteOptions = FileWriteOptions.builder().build();
  private Optional<Boolean> enableStableRowIds = Optional.empty();
  private boolean enableTableUUID;
  private Optional<String> dataStorageVersion = Optional.empty();
  private Optional<List<BasePath>> initialBases = Optional.empty();
  private Optional<List<String>> targetBases = Optional.empty();
  private Optional<Boolean> allowExternalBlobOutsideBases = Optional.empty();
  private Optional<Long> blobPackFileSizeThreshold = Optional.empty();
  private Optional<ColumnGroupMode> columnGroups = Optional.empty();
  private Optional<List<CreateColumnGroupSpec>> columnGroupSpecs = Optional.empty();
  private Optional<Boolean> regroupColumnGroups = Optional.empty();
  private Session session;

  /** Creates a new builder instance. Package-private, use Dataset.write() instead. */
  WriteDatasetBuilder() {
    // allocator is optional and can be set via allocator() method
  }

  /**
   * Sets the buffer allocator to use for Arrow operations.
   *
   * <p>If not provided, a default RootAllocator is created automatically and closed when the
   * returned dataset closes or if execution fails.
   *
   * @param allocator The buffer allocator
   * @return this builder instance
   */
  public WriteDatasetBuilder allocator(BufferAllocator allocator) {
    Preconditions.checkNotNull(allocator, "allocator must not be null");
    this.allocator = allocator;
    return this;
  }

  /**
   * Sets the ArrowReader containing the data to write.
   *
   * <p>Either reader() or stream() or schema() (for empty tables) must be provided.
   *
   * @param reader ArrowReader containing the data
   * @return this builder instance
   */
  public WriteDatasetBuilder reader(ArrowReader reader) {
    Preconditions.checkNotNull(reader);
    this.reader = reader;
    return this;
  }

  /**
   * Sets the ArrowArrayStream containing the data to write.
   *
   * <p>Either reader() or stream() or schema() (for empty tables) must be provided.
   *
   * @param stream ArrowArrayStream containing the data
   * @return this builder instance
   */
  public WriteDatasetBuilder stream(ArrowArrayStream stream) {
    Preconditions.checkNotNull(stream);
    this.stream = stream;
    return this;
  }

  /**
   * Sets the dataset URI.
   *
   * <p>Either uri() or namespaceClient()+tableId() must be specified, but not both.
   *
   * @param uri The dataset URI (e.g., "s3://bucket/table.lance" or "file:///path/to/table.lance")
   * @return this builder instance
   */
  public WriteDatasetBuilder uri(String uri) {
    this.uri = uri;
    return this;
  }

  /**
   * Sets the namespace client.
   *
   * <p>Must be used together with tableId(). Either uri() or namespaceClient()+tableId() must be
   * specified, but not both.
   *
   * @param namespaceClient The namespace implementation to use for table operations
   * @return this builder instance
   */
  public WriteDatasetBuilder namespaceClient(LanceNamespace namespaceClient) {
    this.namespaceClient = namespaceClient;
    return this;
  }

  /**
   * Sets the table identifier.
   *
   * <p>Must be used together with namespaceClient(). Either uri() or namespaceClient()+tableId()
   * must be specified, but not both.
   *
   * @param tableId The table identifier (e.g., Arrays.asList("my_table"))
   * @return this builder instance
   */
  public WriteDatasetBuilder tableId(List<String> tableId) {
    this.tableId = tableId;
    return this;
  }

  /**
   * Sets the write mode.
   *
   * @param mode The write mode (CREATE, APPEND, or OVERWRITE)
   * @return this builder instance
   */
  public WriteDatasetBuilder mode(WriteParams.WriteMode mode) {
    Preconditions.checkNotNull(mode);
    this.mode = mode;
    return this;
  }

  /**
   * Sets the schema for the dataset.
   *
   * <p>With no reader or stream, this creates an empty dataset. Use a schema in Arrow message
   * format, such as {@link Dataset#getSchema()}. For dictionary fields the field type describes the
   * values and the dictionary encoding describes the indices.
   *
   * @param schema The dataset schema
   * @return this builder instance
   */
  public WriteDatasetBuilder schema(Schema schema) {
    this.schema = schema;
    return this;
  }

  /**
   * Sets storage options for the dataset.
   *
   * @param storageOptions Storage configuration options
   * @return this builder instance
   */
  public WriteDatasetBuilder storageOptions(Map<String, String> storageOptions) {
    this.storageOptions = new HashMap<>(storageOptions);
    return this;
  }

  /**
   * Sets the table properties to forward to the namespace on table creation.
   *
   * <p>These are Lance-namespace <b>properties</b>: catalog-level key-value metadata stored by the
   * namespace outside the Lance table (available even if the table manifest does not exist), as
   * distinct from the manifest-stored {@code config} (read/write behavior) and {@code metadata}
   * (business metadata), and from non-persisted {@code storageOptions}. They are attached to the
   * underlying declareTable request via its {@code properties} field.
   *
   * <p>Only used when a namespace client is configured via namespaceClient()+tableId() and the
   * write creates the table (CREATE mode). Ignored for direct-URI writes and for APPEND/OVERWRITE
   * modes.
   *
   * @param properties Table properties to forward on declareTable
   * @return this builder instance
   */
  public WriteDatasetBuilder properties(Map<String, String> properties) {
    this.properties = new HashMap<>(properties);
    return this;
  }

  /**
   * Sets runtime-only object store parameters for registered base paths.
   *
   * <p>Entries are keyed by the exact {@link BasePath#getPath()} value persisted in the manifest.
   * Each value is used as-is for that base. These params are not persisted in the manifest. If a
   * base has no explicit entry, the write-level storage options are used as a fallback.
   *
   * @param baseStoreParams object store parameters keyed by base path URI
   * @return this builder instance
   */
  public WriteDatasetBuilder baseStoreParams(Map<String, Map<String, String>> baseStoreParams) {
    this.baseStoreParams = new HashMap<>(baseStoreParams);
    return this;
  }

  /**
   * Sets whether to ignore storage options from the namespace client's describeTable() or
   * declareTable().
   *
   * @param ignoreNamespaceStorageOptions If true, storage options returned from namespace client
   *     will be ignored
   * @return this builder instance
   */
  public WriteDatasetBuilder ignoreNamespaceStorageOptions(boolean ignoreNamespaceStorageOptions) {
    this.ignoreNamespaceStorageOptions = ignoreNamespaceStorageOptions;
    return this;
  }

  /**
   * Sets the maximum number of rows per file.
   *
   * @param maxRowsPerFile Maximum rows per file
   * @return this builder instance
   */
  public WriteDatasetBuilder maxRowsPerFile(int maxRowsPerFile) {
    this.maxRowsPerFile = Optional.of(maxRowsPerFile);
    return this;
  }

  /**
   * Sets the maximum number of rows per group.
   *
   * @param maxRowsPerGroup Maximum rows per group
   * @return this builder instance
   */
  public WriteDatasetBuilder maxRowsPerGroup(int maxRowsPerGroup) {
    this.maxRowsPerGroup = Optional.of(maxRowsPerGroup);
    return this;
  }

  /**
   * Sets the maximum number of bytes per file.
   *
   * @param maxBytesPerFile Maximum bytes per file
   * @return this builder instance
   */
  public WriteDatasetBuilder maxBytesPerFile(long maxBytesPerFile) {
    this.maxBytesPerFile = Optional.of(maxBytesPerFile);
    return this;
  }

  /**
   * Sets options for configuring the current-format file writer.
   *
   * @param fileWriteOptions file writer options
   * @return this builder instance
   */
  public WriteDatasetBuilder fileWriteOptions(FileWriteOptions fileWriteOptions) {
    this.fileWriteOptions =
        Preconditions.checkNotNull(fileWriteOptions, "fileWriteOptions must not be null");
    return this;
  }

  /**
   * Sets whether to enable stable row IDs.
   *
   * @param enableStableRowIds Whether to enable stable row IDs
   * @return this builder instance
   */
  public WriteDatasetBuilder enableStableRowIds(boolean enableStableRowIds) {
    this.enableStableRowIds = Optional.of(enableStableRowIds);
    return this;
  }

  /**
   * Assign a persistent UUID on creation. Existing tables keep their setting. Defaults to false.
   * Upgrade all writers before enabling this feature.
   *
   * <p>Example: {@code Dataset.write().enableTableUUID(true)}
   */
  public WriteDatasetBuilder enableTableUUID(boolean enabled) {
    this.enableTableUUID = enabled;
    return this;
  }

  /**
   * Sets the data storage version.
   *
   * @param dataStorageVersion The Lance file version to use (e.g., "legacy", "stable", "2.0")
   * @return this builder instance
   */
  public WriteDatasetBuilder dataStorageVersion(String dataStorageVersion) {
    this.dataStorageVersion = Optional.of(dataStorageVersion);
    return this;
  }

  public WriteDatasetBuilder initialBases(List<BasePath> bases) {
    this.initialBases = Optional.of(bases);
    return this;
  }

  public WriteDatasetBuilder targetBases(List<String> targetBases) {
    this.targetBases = Optional.of(targetBases);
    return this;
  }

  /**
   * Sets whether to allow external blob URIs outside registered base paths.
   *
   * @param allowExternalBlobOutsideBases Whether to allow external blob URIs outside bases
   * @return this builder instance
   */
  public WriteDatasetBuilder allowExternalBlobOutsideBases(boolean allowExternalBlobOutsideBases) {
    this.allowExternalBlobOutsideBases = Optional.of(allowExternalBlobOutsideBases);
    return this;
  }

  /**
   * Sets the maximum size in bytes for blob v2 pack (.blob) sidecar files.
   *
   * <p>When a pack file reaches this size, a new one is started. If not set, defaults to 1 GiB.
   *
   * @param blobPackFileSizeThreshold maximum pack file size in bytes
   * @return this builder instance
   */
  public WriteDatasetBuilder blobPackFileSizeThreshold(long blobPackFileSizeThreshold) {
    this.blobPackFileSizeThreshold = Optional.of(blobPackFileSizeThreshold);
    return this;
  }

  /**
   * Sets the column-group layout for a CREATE write.
   *
   * <p>For example, {@code columnGroups(ColumnGroupMode.fixed(8))} creates a grouped dataset whose
   * initial write is split into groups of eight top-level columns. The mode applies to CREATE only;
   * a grouped overwrite takes its complete layout from {@link #columnGroupSpecs(List)}.
   *
   * @param columnGroups column-group mode
   * @return this builder instance
   */
  public WriteDatasetBuilder columnGroups(ColumnGroupMode columnGroups) {
    this.columnGroups =
        Optional.of(Preconditions.checkNotNull(columnGroups, "columnGroups must not be null"));
    return this;
  }

  /**
   * Sets the explicit column-group layout for a grouped create or grouped overwrite.
   *
   * <p>A grouped overwrite requires this list: the overwrite resets the table, clears the old
   * groups and indices, and rebuilds definitions and per-group data files from the specs. A plain
   * (un-grouped) table overwrites without groups and rejects specs. On a create a non-empty list
   * defines the initial layout.
   *
   * @param columnGroupSpecs complete column-group layout
   * @return this builder instance
   */
  public WriteDatasetBuilder columnGroupSpecs(List<CreateColumnGroupSpec> columnGroupSpecs) {
    this.columnGroupSpecs =
        Optional.of(
            Preconditions.checkNotNull(columnGroupSpecs, "columnGroupSpecs must not be null"));
    return this;
  }

  /**
   * Legacy automatic-regroup flag.
   *
   * <p>Automatic regrouping was removed. On a grouped table the flag is rejected for appends and
   * overwrites (use an explicit {@link RegroupColumnGroupsRequest} or {@link
   * #columnGroupSpecs(List)}); on a plain table it is ignored.
   *
   * @param regroupColumnGroups legacy flag value
   * @return this builder instance
   */
  public WriteDatasetBuilder regroupColumnGroups(boolean regroupColumnGroups) {
    this.regroupColumnGroups = Optional.of(regroupColumnGroups);
    return this;
  }

  /**
   * Sets the session to share caches with other datasets.
   *
   * <p>Note: For write operations, the session is currently not used during the write itself, but
   * is stored for future use when the resulting dataset needs to be reopened with the same session.
   * This is a placeholder for future session support in write operations.
   *
   * @param session The session to use
   * @return this builder instance
   */
  public WriteDatasetBuilder session(Session session) {
    this.session = session;
    return this;
  }

  /**
   * Executes the write operation and returns the created dataset.
   *
   * <p>If a namespace client is configured via namespaceClient()+tableId(), this automatically
   * handles table creation or retrieval through the namespace client API with credential vending
   * support.
   *
   * @return Dataset
   * @throws IllegalArgumentException if required parameters are missing or invalid
   * @throws DatasetAlreadyExistsException if the mode is {@link WriteParams.WriteMode#CREATE} and a
   *     dataset already exists at the target location
   */
  public Dataset execute() {
    // Validate that exactly one of uri or namespaceClient is provided
    boolean hasUri = uri != null;
    boolean hasNamespaceClient = namespaceClient != null && tableId != null;

    if (hasUri && hasNamespaceClient) {
      throw new IllegalArgumentException(
          "Cannot specify both uri() and namespaceClient()+tableId(). Use one or the other.");
    }
    if (!hasUri && !hasNamespaceClient) {
      if (namespaceClient != null) {
        throw new IllegalArgumentException(
            "namespaceClient() is set but tableId() is missing. Both must be provided together.");
      } else if (tableId != null) {
        throw new IllegalArgumentException(
            "tableId() is set but namespaceClient() is missing. Both must be provided together.");
      } else {
        throw new IllegalArgumentException(
            "Either uri() or namespaceClient()+tableId() must be called.");
      }
    }

    // Validate data source - exactly one of reader, stream, or schema must be provided
    int dataSourceCount = 0;
    if (reader != null) dataSourceCount++;
    if (stream != null) dataSourceCount++;
    if (schema != null && reader == null && stream == null) dataSourceCount++;

    if (dataSourceCount == 0) {
      throw new IllegalArgumentException(
          "Must provide data via reader(), stream(), or schema() (for empty tables).");
    }
    if (dataSourceCount > 1) {
      throw new IllegalArgumentException(
          "Cannot specify multiple data sources. "
              + "Use only one of: reader(), stream(), or schema().");
    }

    boolean ownsAllocator = (this.allocator == null);
    BufferAllocator effectiveAllocator =
        ownsAllocator ? new RootAllocator(Long.MAX_VALUE) : this.allocator;
    Dataset dataset;
    try {
      dataset =
          hasNamespaceClient
              ? executeWithNamespaceClient(effectiveAllocator)
              : executeWithUri(effectiveAllocator);
    } catch (Throwable t) {
      if (ownsAllocator) {
        try {
          effectiveAllocator.close();
        } catch (Throwable closeError) {
          t.addSuppressed(closeError);
        }
      }
      throw t;
    }
    if (ownsAllocator) {
      dataset.ownAllocator(effectiveAllocator, true);
    }
    return dataset;
  }

  private Dataset executeWithNamespaceClient(BufferAllocator effectiveAllocator) {
    String tableUri;
    Map<String, String> namespaceStorageOptions = null;
    boolean namespaceClientManagedVersioning = false;

    // Mode-specific namespace client operations
    if (mode == WriteParams.WriteMode.CREATE) {
      DeclareTableRequest declareRequest = new DeclareTableRequest();
      declareRequest.setId(tableId);
      if (!ignoreNamespaceStorageOptions) {
        // The namespace spec lets a server skip credentials unless they are requested.
        declareRequest.setVendCredentials(true);
      }
      if (properties != null && !properties.isEmpty()) {
        declareRequest.setProperties(properties);
      }
      DeclareTableResponse declareResponse = namespaceClient.declareTable(declareRequest);

      tableUri = declareResponse.getLocation();
      if (tableUri == null || tableUri.isEmpty()) {
        throw new IllegalArgumentException("Namespace client did not return a table location");
      }

      namespaceClientManagedVersioning =
          Boolean.TRUE.equals(declareResponse.getManagedVersioning());
      namespaceStorageOptions =
          ignoreNamespaceStorageOptions ? null : declareResponse.getStorageOptions();
    } else {
      // For APPEND/OVERWRITE modes, call namespaceClient.describeTable()
      DescribeTableRequest request = new DescribeTableRequest();
      request.setId(tableId);
      if (!ignoreNamespaceStorageOptions) {
        request.setVendCredentials(true);
      }

      DescribeTableResponse response = namespaceClient.describeTable(request);

      tableUri = response.getLocation();
      if (tableUri == null || tableUri.isEmpty()) {
        throw new IllegalArgumentException("Namespace client did not return a table location");
      }

      namespaceStorageOptions = ignoreNamespaceStorageOptions ? null : response.getStorageOptions();
      namespaceClientManagedVersioning = Boolean.TRUE.equals(response.getManagedVersioning());
    }

    // Merge storage options (namespace client options + user options, with namespace client taking
    // precedence)
    Map<String, String> mergedStorageOptions = new HashMap<>(storageOptions);
    if (namespaceStorageOptions != null && !namespaceStorageOptions.isEmpty()) {
      mergedStorageOptions.putAll(namespaceStorageOptions);
    }

    // Build WriteParams with merged storage options
    WriteParams.Builder paramsBuilder =
        new WriteParams.Builder()
            .withMode(mode)
            .withEnableTableUUID(enableTableUUID)
            .withStorageOptions(mergedStorageOptions)
            .withBaseStoreParams(baseStoreParams)
            .withFileWriteOptions(fileWriteOptions);

    maxRowsPerFile.ifPresent(paramsBuilder::withMaxRowsPerFile);
    maxRowsPerGroup.ifPresent(paramsBuilder::withMaxRowsPerGroup);
    maxBytesPerFile.ifPresent(paramsBuilder::withMaxBytesPerFile);
    enableStableRowIds.ifPresent(paramsBuilder::withEnableStableRowIds);
    dataStorageVersion.ifPresent(paramsBuilder::withDataStorageVersion);

    initialBases.ifPresent(paramsBuilder::withInitialBases);
    targetBases.ifPresent(paramsBuilder::withTargetBases);
    allowExternalBlobOutsideBases.ifPresent(paramsBuilder::withAllowExternalBlobOutsideBases);
    blobPackFileSizeThreshold.ifPresent(paramsBuilder::withBlobPackFileSizeThreshold);
    columnGroups.ifPresent(paramsBuilder::withColumnGroups);
    columnGroupSpecs.ifPresent(paramsBuilder::withColumnGroupSpecs);
    regroupColumnGroups.ifPresent(paramsBuilder::withRegroupColumnGroups);

    WriteParams params = paramsBuilder.build();

    // Pass namespaceClient, tableId, namespaceClientManagedVersioning, and
    // enableNamespaceStorageOptions to JNI.
    // Rust installs ExternalManifestCommitHandler when namespaceClientManagedVersioning is true,
    // and installs LanceNamespaceStorageOptionsProvider only when enableNamespaceStorageOptions is
    // true. Managed-versioning writes keep credential refresh enabled even when the initial
    // response omits storageOptions, unless the caller explicitly sets
    // ignoreNamespaceStorageOptions(true).
    boolean enableNamespaceStorageOptions =
        !ignoreNamespaceStorageOptions
            && (namespaceClientManagedVersioning || namespaceStorageOptions != null);
    if (namespaceClientManagedVersioning || enableNamespaceStorageOptions) {
      return createDatasetWithStreamAndNamespaceClient(
          effectiveAllocator,
          tableUri,
          params,
          namespaceClient,
          tableId,
          namespaceClientManagedVersioning,
          enableNamespaceStorageOptions);
    }
    return createDatasetWithStream(effectiveAllocator, tableUri, params);
  }

  private Dataset executeWithUri(BufferAllocator effectiveAllocator) {
    WriteParams.Builder paramsBuilder =
        new WriteParams.Builder()
            .withMode(mode)
            .withEnableTableUUID(enableTableUUID)
            .withStorageOptions(storageOptions)
            .withBaseStoreParams(baseStoreParams)
            .withFileWriteOptions(fileWriteOptions);

    maxRowsPerFile.ifPresent(paramsBuilder::withMaxRowsPerFile);
    maxRowsPerGroup.ifPresent(paramsBuilder::withMaxRowsPerGroup);
    maxBytesPerFile.ifPresent(paramsBuilder::withMaxBytesPerFile);
    enableStableRowIds.ifPresent(paramsBuilder::withEnableStableRowIds);
    dataStorageVersion.ifPresent(paramsBuilder::withDataStorageVersion);
    initialBases.ifPresent(paramsBuilder::withInitialBases);
    targetBases.ifPresent(paramsBuilder::withTargetBases);
    allowExternalBlobOutsideBases.ifPresent(paramsBuilder::withAllowExternalBlobOutsideBases);
    blobPackFileSizeThreshold.ifPresent(paramsBuilder::withBlobPackFileSizeThreshold);
    columnGroups.ifPresent(paramsBuilder::withColumnGroups);
    columnGroupSpecs.ifPresent(paramsBuilder::withColumnGroupSpecs);
    regroupColumnGroups.ifPresent(paramsBuilder::withRegroupColumnGroups);

    WriteParams params = paramsBuilder.build();

    return createDatasetWithStream(effectiveAllocator, uri, params);
  }

  private Dataset createDatasetWithStream(
      BufferAllocator effectiveAllocator, String path, WriteParams params) {
    // If stream is directly provided, use it
    if (stream != null) {
      return Dataset.create(effectiveAllocator, stream, path, params);
    }

    // If reader is provided, convert to stream
    if (reader != null) {
      BufferAllocator exportAllocator = resolveReaderExportAllocator(reader, effectiveAllocator);
      try (ArrowArrayStream tempStream = ArrowArrayStream.allocateNew(effectiveAllocator)) {
        Data.exportArrayStream(exportAllocator, reader, tempStream);
        return Dataset.create(effectiveAllocator, tempStream, path, params);
      }
    }

    // If only schema is provided (empty table), use Dataset.create with schema
    if (schema != null) {
      return Dataset.create(effectiveAllocator, path, schema, params);
    }

    throw new IllegalStateException("No data source provided");
  }

  private Dataset createDatasetWithStreamAndNamespaceClient(
      BufferAllocator effectiveAllocator,
      String path,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId,
      boolean namespaceClientManagedVersioning,
      boolean enableNamespaceStorageOptions) {
    // If stream is directly provided, use it
    if (stream != null) {
      return Dataset.create(
          effectiveAllocator,
          stream,
          path,
          params,
          namespaceClient,
          tableId,
          namespaceClientManagedVersioning,
          enableNamespaceStorageOptions);
    }

    // If reader is provided, convert to stream
    if (reader != null) {
      BufferAllocator exportAllocator = resolveReaderExportAllocator(reader, effectiveAllocator);
      try (ArrowArrayStream tempStream = ArrowArrayStream.allocateNew(effectiveAllocator)) {
        Data.exportArrayStream(exportAllocator, reader, tempStream);
        return Dataset.create(
            effectiveAllocator,
            tempStream,
            path,
            params,
            namespaceClient,
            tableId,
            namespaceClientManagedVersioning,
            enableNamespaceStorageOptions);
      }
    }

    // If only schema is provided (empty table), use Dataset.create with schema
    if (schema != null) {
      return Dataset.create(
          effectiveAllocator,
          path,
          schema,
          params,
          namespaceClient,
          tableId,
          namespaceClientManagedVersioning,
          enableNamespaceStorageOptions);
    }

    throw new IllegalStateException("No data source provided");
  }

  private static BufferAllocator resolveReaderExportAllocator(
      ArrowReader reader, BufferAllocator fallbackAllocator) {
    try {
      return Utils.resolveExportAllocator(reader.getVectorSchemaRoot(), fallbackAllocator);
    } catch (IOException e) {
      throw new RuntimeException("Failed to initialize ArrowReader schema root", e);
    }
  }
}

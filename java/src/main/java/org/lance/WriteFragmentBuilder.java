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
import org.lance.schema.LanceSchema;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.types.pojo.Schema;

import java.util.List;
import java.util.Map;

/**
 * Builder for writing fragments.
 *
 * <p>This builder provides a fluent API for creating fragments with various configuration options.
 * It supports both VectorSchemaRoot and ArrowArrayStream as data sources.
 *
 * <p>Example usage:
 *
 * <pre>{@code
 * List<FragmentMetadata> fragments = Fragment.write()
 *     .datasetUri("s3://bucket/dataset.lance")
 *     .allocator(allocator)
 *     .data(vectorSchemaRoot)
 *     .storageOptions(storageOptions)
 *     .execute();
 * }</pre>
 */
public class WriteFragmentBuilder {
  private String datasetUri;
  private BufferAllocator allocator;
  private VectorSchemaRoot vectorSchemaRoot;
  private DictionaryProvider dictionaryProvider;
  private ArrowArrayStream arrowArrayStream;
  private LanceSchema schema;
  private WriteParams writeParams;
  private WriteParams.Builder writeParamsBuilder;
  private LanceNamespace namespaceClient;
  private List<String> tableId;
  private Session session;

  WriteFragmentBuilder() {}

  /**
   * Set the dataset URI where fragments will be written.
   *
   * @param datasetUri the dataset URI
   * @return this builder
   */
  public WriteFragmentBuilder datasetUri(String datasetUri) {
    this.datasetUri = datasetUri;
    return this;
  }

  /**
   * Set the buffer allocator for Arrow operations.
   *
   * @param allocator the buffer allocator
   * @return this builder
   */
  public WriteFragmentBuilder allocator(BufferAllocator allocator) {
    this.allocator = allocator;
    return this;
  }

  /**
   * Set a batch without dictionary-encoded columns. For encoded columns, use {@link
   * #data(VectorSchemaRoot, DictionaryProvider)}.
   *
   * @param root the vector schema root containing the data
   * @return this builder
   */
  public WriteFragmentBuilder data(VectorSchemaRoot root) {
    return data(root, null);
  }

  /**
   * Set a batch and the dictionaries referenced by its index vectors. The caller retains ownership
   * of both and must keep them valid until {@link #execute()} returns.
   *
   * <p>Use Arrow's in-memory format for the batch. For example, a string dictionary with 16-bit
   * indices uses a {@code SmallIntVector} in the root and a {@code VarCharVector} in the provider.
   * The standalone schema returned by {@link Dataset#getSchema()} uses message format and describes
   * the values. Passing it directly to {@link VectorSchemaRoot#create} would create a string vector
   * for that column instead of an index vector.
   *
   * <p>Supply the dictionaries for the current batch, including any referenced by nested fields.
   * Fields can share a dictionary ID within a batch. The same ID may refer to different values in
   * the next batch, so finish {@link #execute()} before advancing the reader.
   *
   * <p>An Arrow reader provides the dictionaries for its current batch:
   *
   * <pre>{@code
   * if (reader.loadNextBatch()) {
   *   List<FragmentMetadata> fragments = Fragment.write()
   *       .datasetUri(uri)
   *       .allocator(allocator)
   *       .data(reader.getVectorSchemaRoot(), reader)
   *       .execute();
   * }
   * }</pre>
   *
   * @param root the vector schema root containing the data
   * @param dictionaryProvider dictionaries for the batch, or null if it has no encoded columns
   * @return this builder
   */
  public WriteFragmentBuilder data(VectorSchemaRoot root, DictionaryProvider dictionaryProvider) {
    Preconditions.checkState(
        this.arrowArrayStream == null, "Cannot set both VectorSchemaRoot and ArrowArrayStream");
    this.vectorSchemaRoot = root;
    this.dictionaryProvider = dictionaryProvider;
    return this;
  }

  /**
   * Set the data to write using an ArrowArrayStream.
   *
   * @param stream the arrow array stream containing the data
   * @return this builder
   */
  public WriteFragmentBuilder data(ArrowArrayStream stream) {
    Preconditions.checkState(
        this.vectorSchemaRoot == null, "Cannot set both VectorSchemaRoot and ArrowArrayStream");
    this.arrowArrayStream = stream;
    return this;
  }

  /**
   * Set the Lance dataset schema to use when writing fragments.
   *
   * <p>This is useful for distributed writes where workers create uncommitted fragments and a
   * coordinator commits them later. When this schema is supplied, lance-core does not need to open
   * the existing dataset to infer the schema in APPEND mode. The schema should come from the target
   * dataset so Lance field IDs are preserved.
   *
   * <p>Decimal128 input for a Decimal32 or Decimal64 value with the same scale, at the top level or
   * nested in a struct, list or map, is converted to the target type. Use {@link
   * #dataStorageVersion(String)} to select version 2.3 or later. {@link #execute()} throws {@link
   * IllegalArgumentException} if a value exceeds the target precision.
   *
   * @param schema the target Lance dataset schema
   * @return this builder
   */
  public WriteFragmentBuilder schema(LanceSchema schema) {
    this.schema = schema;
    return this;
  }

  /**
   * Set the target schema as an Arrow schema whose fields carry Lance field IDs in their {@code
   * lance:field_id} metadata, as returned by {@link LanceSchema#asArrowSchemaWithFieldIds()}.
   *
   * <p>Use this instead of {@link #schema(LanceSchema)} when the schema is resolved on a driver and
   * the write runs on other workers. {@link LanceSchema} is not serializable, while an Arrow {@link
   * Schema} serializes to Arrow IPC bytes with {@link Schema#toByteArray()} or {@link
   * Schema#serializeAsMessage()}, so the driver can read the schema of the pinned version once and
   * pass those bytes to every task, instead of reopening the dataset at each one.
   *
   * <p>Every field must carry a Lance field ID: an Arrow schema rebuilt from column names alone
   * gets fresh positional IDs, which only match the target dataset if its IDs happen to be {@code
   * 0..n-1}.
   *
   * @param schema the target schema, with a Lance field ID in the metadata of every field
   * @return this builder
   * @throws IllegalArgumentException if a field carries no Lance field ID, or one that is not an
   *     integer
   * @see LanceSchema#fromArrowSchemaWithFieldIds(Schema)
   */
  public WriteFragmentBuilder schema(Schema schema) {
    this.schema = LanceSchema.fromArrowSchemaWithFieldIds(schema);
    return this;
  }

  /**
   * Set the write parameters.
   *
   * @param params the write parameters
   * @return this builder
   */
  public WriteFragmentBuilder writeParams(WriteParams params) {
    this.writeParams = params;
    return this;
  }

  /**
   * Set storage options for object store access.
   *
   * @param storageOptions the storage options
   * @return this builder
   */
  public WriteFragmentBuilder storageOptions(Map<String, String> storageOptions) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withStorageOptions(storageOptions);
    return this;
  }

  /**
   * Set runtime-only object store parameters for registered base paths.
   *
   * <p>Entries are keyed by the exact {@link BasePath#getPath()} value persisted in the manifest.
   * Each value is the storage options map used for that base. Bases without an explicit entry use
   * {@link #storageOptions(Map)} as the fallback.
   *
   * @param baseStoreParams object store parameters keyed by base path URI
   * @return this builder
   */
  public WriteFragmentBuilder baseStoreParams(Map<String, Map<String, String>> baseStoreParams) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withBaseStoreParams(baseStoreParams);
    return this;
  }

  /**
   * Set the namespace client for automatic credential refresh.
   *
   * <p>When provided with `tableId`, a storage options provider will be created automatically to
   * refresh credentials via the namespace client. Must be provided together with `tableId`. The
   * caller should provide initial/merged storage options via the `storageOptions` method.
   *
   * @param namespaceClient the LanceNamespace client instance
   * @return this builder
   */
  public WriteFragmentBuilder namespaceClient(LanceNamespace namespaceClient) {
    this.namespaceClient = namespaceClient;
    return this;
  }

  /**
   * Set the table ID for namespace client-based credential refresh.
   *
   * <p>Must be provided together with `namespaceClient`.
   *
   * @param tableId the table identifier (e.g., ["workspace", "table_name"])
   * @return this builder
   */
  public WriteFragmentBuilder tableId(List<String> tableId) {
    this.tableId = tableId;
    return this;
  }

  /**
   * Set a session to reuse across operations.
   *
   * <p>The session holds shared caches (metadata and index) and the object store registry.
   *
   * @param session the session to share
   * @return this builder
   */
  public WriteFragmentBuilder session(Session session) {
    this.session = session;
    return this;
  }

  /**
   * Set the maximum number of rows per file.
   *
   * @param maxRowsPerFile maximum rows per file
   * @return this builder
   */
  public WriteFragmentBuilder maxRowsPerFile(int maxRowsPerFile) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withMaxRowsPerFile(maxRowsPerFile);
    return this;
  }

  /**
   * Set the maximum number of rows per group.
   *
   * @param maxRowsPerGroup maximum rows per group
   * @return this builder
   */
  public WriteFragmentBuilder maxRowsPerGroup(int maxRowsPerGroup) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withMaxRowsPerGroup(maxRowsPerGroup);
    return this;
  }

  /**
   * Set the maximum number of bytes per file.
   *
   * @param maxBytesPerFile maximum bytes per file
   * @return this builder
   */
  public WriteFragmentBuilder maxBytesPerFile(long maxBytesPerFile) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withMaxBytesPerFile(maxBytesPerFile);
    return this;
  }

  /**
   * Set options for configuring the current-format file writer.
   *
   * @param fileWriteOptions file writer options
   * @return this builder
   */
  public WriteFragmentBuilder fileWriteOptions(FileWriteOptions fileWriteOptions) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withFileWriteOptions(fileWriteOptions);
    return this;
  }

  /**
   * Set the write mode.
   *
   * @param mode the write mode
   * @return this builder
   */
  public WriteFragmentBuilder mode(WriteParams.WriteMode mode) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withMode(mode);
    return this;
  }

  /**
   * Enable or disable stable row IDs.
   *
   * @param enable whether to enable stable row IDs
   * @return this builder
   */
  public WriteFragmentBuilder enableStableRowIds(boolean enable) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withEnableStableRowIds(enable);
    return this;
  }

  /**
   * Set the data storage version.
   *
   * @param version the data storage version (e.g., "legacy", "stable", "2.0")
   * @return this builder
   */
  public WriteFragmentBuilder dataStorageVersion(String version) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withDataStorageVersion(version);
    return this;
  }

  /**
   * Register base paths when creating a new dataset from fragments.
   *
   * @param bases base paths to register
   * @return this builder
   */
  public WriteFragmentBuilder initialBases(List<BasePath> bases) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withInitialBases(bases);
    return this;
  }

  /**
   * Set base names or paths where new fragment files should be written.
   *
   * @param targetBases base names or exact paths
   * @return this builder
   */
  public WriteFragmentBuilder targetBases(List<String> targetBases) {
    ensureWriteParamsBuilder();
    this.writeParamsBuilder.withTargetBases(targetBases);
    return this;
  }

  /**
   * Execute the fragment write operation.
   *
   * @return the list of fragment metadata for the created fragments
   * @throws IllegalArgumentException if a batch references a missing dictionary
   */
  public List<FragmentMetadata> execute() {
    validate();

    // Build the write params
    WriteParams finalWriteParams = buildWriteParams();

    // Pass namespaceClient and tableId to JNI - Rust will automatically create a
    // storage options provider when these are non-null for credential refresh
    if (vectorSchemaRoot != null) {
      return Fragment.create(
          datasetUri,
          allocator,
          vectorSchemaRoot,
          dictionaryProvider,
          finalWriteParams,
          namespaceClient,
          tableId,
          schema,
          session);
    } else {
      return Fragment.create(
          datasetUri,
          allocator,
          arrowArrayStream,
          finalWriteParams,
          namespaceClient,
          tableId,
          schema,
          session);
    }
  }

  private void ensureWriteParamsBuilder() {
    if (this.writeParamsBuilder == null) {
      this.writeParamsBuilder = new WriteParams.Builder();
    }
  }

  private WriteParams buildWriteParams() {
    if (writeParams != null) {
      return writeParams;
    } else if (writeParamsBuilder != null) {
      return writeParamsBuilder.build();
    } else {
      return new WriteParams.Builder().build();
    }
  }

  private void validate() {
    Preconditions.checkNotNull(datasetUri, "datasetUri is required");
    Preconditions.checkState(
        vectorSchemaRoot != null || arrowArrayStream != null,
        "Either VectorSchemaRoot or ArrowArrayStream must be provided");
    Preconditions.checkState(
        vectorSchemaRoot == null || arrowArrayStream == null,
        "Cannot set both VectorSchemaRoot and ArrowArrayStream");
    Preconditions.checkState(
        vectorSchemaRoot == null || allocator != null,
        "allocator is required when using VectorSchemaRoot");
    Preconditions.checkState(
        schema == null || allocator != null, "allocator is required with schema");
    Preconditions.checkState(
        writeParams == null || writeParamsBuilder == null,
        "Cannot use both writeParams() and individual parameter methods");
    Preconditions.checkState(
        (namespaceClient == null && tableId == null)
            || (namespaceClient != null && tableId != null),
        "Both 'namespaceClient' and 'tableId' must be provided together");
  }
}

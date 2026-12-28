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
import org.lance.fragment.FragmentMergeResult;
import org.lance.fragment.FragmentUpdateResult;
import org.lance.fragment.OverlayWriter;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.ScanOptions;
import org.lance.namespace.LanceNamespace;
import org.lance.schema.LanceSchema;

import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Fragment operations. */
public class Fragment {
  static {
    JniLoader.ensureLoaded();
  }

  private static final DictionaryProvider NO_DICTIONARIES = checkedDictionaries(null);

  /** Pointer to the {@link Dataset} instance in Java. */
  private final Dataset dataset;

  private final FragmentMetadata fragmentMetadata;

  public Fragment(Dataset dataset, int fragmentId) {
    Preconditions.checkNotNull(dataset);
    this.dataset = dataset;
    this.fragmentMetadata = dataset.getFragment(fragmentId).fragmentMetadata;
  }

  public Fragment(Dataset dataset, FragmentMetadata fragmentMetadata) {
    Preconditions.checkNotNull(dataset);
    Preconditions.checkNotNull(fragmentMetadata);
    this.dataset = dataset;
    this.fragmentMetadata = fragmentMetadata;
  }

  public FragmentMetadata metadata() {
    return fragmentMetadata;
  }

  /**
   * Create a new Dataset Scanner.
   *
   * @return a dataset scanner
   */
  public LanceScanner newScan() {
    return LanceScanner.create(
        dataset,
        new ScanOptions.Builder().fragmentIds(Arrays.asList(fragmentMetadata.getId())).build(),
        dataset.allocator());
  }

  /**
   * Create a new Dataset Scanner.
   *
   * @param batchSize scan batch size
   * @return a dataset scanner
   */
  public LanceScanner newScan(long batchSize) {
    return LanceScanner.create(
        dataset,
        new ScanOptions.Builder()
            .fragmentIds(Arrays.asList(fragmentMetadata.getId()))
            .batchSize(batchSize)
            .build(),
        dataset.allocator());
  }

  /**
   * Create a new Dataset Scanner.
   *
   * @param options the scan options
   * @return a dataset scanner
   */
  public LanceScanner newScan(ScanOptions options) {
    Preconditions.checkNotNull(options);
    return LanceScanner.create(
        dataset,
        new ScanOptions.Builder(options)
            .fragmentIds(Arrays.asList(fragmentMetadata.getId()))
            .build(),
        dataset.allocator());
  }

  /**
   * Delete rows by row indexes.
   *
   * @param rowIndexes The row indexes to delete.
   * @return The fragment metadata after deletion. If all rows are deleted, return Null. Otherwise,
   *     returns a new fragment with the updated deletion vector.
   */
  public FragmentMetadata deleteRows(List<Integer> rowIndexes) {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativeDeleteRows(dataset, fragmentMetadata.getId(), rowIndexes);
    }
  }

  private static native FragmentMetadata nativeDeleteRows(
      Dataset dataset, int fragmentId, List<Integer> rowIndexes);

  private native int countRowsNative(Dataset dataset, long fragmentId);

  public int getId() {
    return fragmentMetadata.getId();
  }

  /**
   * @return row counts in this Fragment
   */
  public int countRows() {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return countRowsNative(dataset, fragmentMetadata.getId());
    }
  }

  /**
   * Left-join new columns into this fragment. The right side must have unique keys. Unmatched left
   * rows receive nulls and require nullable source value fields. Commit the returned fragment
   * metadata and schema to publish the new columns.
   *
   * <p>A table with a MemWAL refuses this method with an {@link IllegalArgumentException}, because
   * rows still in the WAL would read null for the new columns. Either add the columns as all nulls
   * with {@link Dataset#addColumns(Schema)} and write the full rows with their values through
   * {@link Dataset#memWalWriter}, or stop all writers, compact their SSTables into the table, drop
   * the MemWAL with {@code dropIndex("__lance_mem_wal")}, merge, and call {@link
   * Dataset#initializeMemWal} again. Dropping the MemWAL discards rows that were not compacted.
   *
   * @param stream the input data stream
   * @param leftOn column name of current fragment to be joined on.
   * @param rightOn column name of new data to be joined on.
   * @return the fragment metadata and new schema.
   */
  public FragmentMergeResult mergeColumns(ArrowArrayStream stream, String leftOn, String rightOn) {
    return mergeColumnsFromStream(stream, leftOn, rightOn, null);
  }

  /**
   * Left-join new columns, for example {@code fragment.mergeColumns(values, "id", "key", target)}.
   * Follow the decimal target and stream ownership rules in {@link
   * Dataset#addColumns(ArrowArrayStream, Schema, Optional)}. Exclude the right join key from the
   * target. Commit the result using the schema from {@link
   * LanceSchema#asArrowSchemaWithFieldIds()}.
   *
   * @param stream the source values and right join key
   * @param leftOn the column name of the fragment's join key
   * @param rightOn the column name of the stream's join key
   * @param targetDecimalSchema names and types of the new narrow decimal columns
   * @return the fragment metadata and new schema to commit
   */
  public FragmentMergeResult mergeColumns(
      ArrowArrayStream stream, String leftOn, String rightOn, Schema targetDecimalSchema) {
    return mergeColumnsFromStream(
        stream, leftOn, rightOn, Dataset.validateTargetDecimalSchema(targetDecimalSchema));
  }

  private FragmentMergeResult mergeColumnsFromStream(
      ArrowArrayStream stream, String leftOn, String rightOn, Schema targetDecimalSchema) {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativeMergeColumns(
          dataset,
          fragmentMetadata.getId(),
          stream.memoryAddress(),
          leftOn,
          rightOn,
          targetDecimalSchema);
    }
  }

  private native FragmentMergeResult nativeMergeColumns(
      Dataset dataset,
      long fragmentId,
      long arrowStreamMemoryAddress,
      String leftOn,
      String rightOn,
      Schema targetDecimalSchema);

  /**
   * Update existed columns into this Fragment, will return the new fragment with the same
   * FragmentId and updated field ids. This operation will perform a left-outer-hash-join with the
   * right table (new data in stream) on the column specified by leftOn and rightOn. For every row
   * in current fragment, the updated column value is:
   *
   * <ol>
   *   <li>if no matched row on the right side, column value of the left side row.
   *   <li>if there is exactly one corresponding row on the right side, column value of the matching
   *       row.
   *   <li>if there are multiple corresponding rows, column value of a random row.
   * </ol>
   *
   * The returned Result will be further committed.
   *
   * @param stream the input data stream
   * @param leftOn column name of current fragment to be joined on.
   * @param rightOn column name of new data to be joined on.
   * @return the fragment metadata.
   */
  public FragmentUpdateResult updateColumns(
      ArrowArrayStream stream, String leftOn, String rightOn) {
    return updateColumns(stream, leftOn, rightOn, false);
  }

  /**
   * Same as {@link #updateColumns(ArrowArrayStream, String, String)}, optionally skipping nulls in
   * the new data.
   *
   * @param stream the input data stream
   * @param leftOn column name of current fragment to be joined on.
   * @param rightOn column name of new data to be joined on.
   * @param skipNull if true, a null value in the new data keeps the existing value of the matched
   *     row instead of overwriting it. Only top-level nulls are skipped: a non-null struct replaces
   *     the old struct as a whole, including its null children. A row of new data whose columns
   *     other than {@code rightOn} are all null changes nothing and is treated as unmatched.
   * @return the fragment metadata.
   */
  public FragmentUpdateResult updateColumns(
      ArrowArrayStream stream, String leftOn, String rightOn, boolean skipNull) {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativeUpdateColumns(
          dataset, fragmentMetadata.getId(), stream.memoryAddress(), leftOn, rightOn, skipNull);
    }
  }

  public FragmentUpdateResult updateColumns(ArrowArrayStream stream) {
    return updateColumns(stream, MetadataColumns.ROWID, MetadataColumns.ROWID);
  }

  private native FragmentUpdateResult nativeUpdateColumns(
      Dataset dataset,
      long fragmentId,
      long arrowStreamMemoryAddress,
      String leftOn,
      String rightOn,
      boolean skipNull);

  /**
   * Append new columns to this Fragment from a stream of new-column values. This is the
   * fragment-level equivalent of {@link Dataset#addColumns(ArrowArrayStream, Optional)}: the stream
   * is zipped positionally against the fragment, so it must contain exactly one row for every live
   * (non-deleted) row of this fragment, in row address order, and only the new columns. A stream
   * with too few or too many rows fails; use {@link #mergeColumns} for inputs that cover a subset
   * of the rows.
   *
   * <p>Unlike {@link #mergeColumns}, the stream is never buffered in full, so it can backfill
   * columns far larger than memory.
   *
   * <p>The returned Result will be further committed.
   *
   * @param stream the new column values, one row per live row in row address order
   * @param batchSize read batch size for zipping, or empty for the default
   * @return the fragment metadata and new schema
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; the new data file is removed
   */
  public FragmentMergeResult addColumns(ArrowArrayStream stream, Optional<Long> batchSize) {
    return addColumnsFromStream(stream, null, batchSize);
  }

  /**
   * Append columns, for example {@code fragment.addColumns(values, target, Optional.empty())}.
   * Follow the decimal target and stream ownership rules in {@link
   * Dataset#addColumns(ArrowArrayStream, Schema, Optional)}. Commit the result using the schema
   * from {@link LanceSchema#asArrowSchemaWithFieldIds()}.
   *
   * @param stream one row per live fragment row in row address order
   * @param targetDecimalSchema names and types of the new narrow decimal columns
   * @param batchSize read batch size, or empty for the default
   * @return the fragment metadata and new schema to commit
   * @throws IllegalArgumentException if a child added to a stored list of structs has lists of
   *     other lengths than the stored column, or if a row of a struct would have no value for a
   *     required field; the new data file is removed
   */
  public FragmentMergeResult addColumns(
      ArrowArrayStream stream, Schema targetDecimalSchema, Optional<Long> batchSize) {
    return addColumnsFromStream(
        stream, Dataset.validateTargetDecimalSchema(targetDecimalSchema), batchSize);
  }

  private FragmentMergeResult addColumnsFromStream(
      ArrowArrayStream stream, Schema targetDecimalSchema, Optional<Long> batchSize) {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativeAddColumnsByReader(
          dataset,
          fragmentMetadata.getId(),
          stream.memoryAddress(),
          batchSize,
          targetDecimalSchema);
    }
  }

  private native FragmentMergeResult nativeAddColumnsByReader(
      Dataset dataset,
      long fragmentId,
      long arrowStreamMemoryAddress,
      Optional<Long> batchSize,
      Schema targetDecimalSchema);

  /**
   * Open a writer that stages new values for selected cells of this fragment.
   *
   * <p>Read {@code _rowaddr}, open the writer, and set the transaction's {@code readVersion} from
   * the same dataset snapshot. If the {@link Dataset} instance is shared, keep it on that snapshot
   * while capturing the read version and opening the scanner and writer.
   *
   * <p>Release builds require the {@code LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES} environment
   * variable to be set to commit or read overlays.
   *
   * <p>This example sets up to ten values of an Int32 column named {@code value} to zero.
   *
   * <pre>{@code
   * var columns = List.of("value");
   * var scanOptions = new ScanOptions.Builder()
   *     .columns(columns)
   *     .withRowAddress(true)
   *     .limit(10)
   *     .build();
   * var transaction = dataset.newTransactionBuilder(); // Captures the snapshot's read version.
   * try (var scanner = fragment.newScan(scanOptions);
   *     var writer = fragment.writeOverlay(columns);
   *     var reader = scanner.scanBatches()) {
   *   while (reader.loadNextBatch()) {
   *     var batch = reader.getVectorSchemaRoot();
   *     var source = (UInt8Vector) batch.getVector(MetadataColumns.ROWADDR);
   *     try (var updates = VectorSchemaRoot.of(
   *         new UInt8Vector(MetadataColumns.ROWADDR, dataset.allocator()),
   *         new IntVector("value", dataset.allocator()))) {
   *       updates.allocateNew();
   *       var addresses = (UInt8Vector) updates.getVector(0);
   *       var values = (IntVector) updates.getVector(1);
   *       for (int row = 0; row < batch.getRowCount(); row++) {
   *         addresses.setSafe(row, source.get(row));
   *         values.setSafe(row, 0);
   *       }
   *       updates.setRowCount(batch.getRowCount());
   *       writer.writeBatch(updates);
   *     }
   *   }
   *   var group = writer.finish();
   *   if (group.isPresent()) {
   *     var operation = DataOverlay.builder().groups(List.of(group.get())).build();
   *     try (var staged = transaction.operation(operation).build();
   *         var committed = staged.commit()) {
   *       // Read the committed overlay.
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param columns existing top-level dataset columns the writer may update
   * @return a writer for one overlay file
   * @throws IOException if the staged file cannot be opened
   */
  public OverlayWriter writeOverlay(List<String> columns) throws IOException {
    List<String> selectedColumns = List.copyOf(columns);
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativeWriteOverlay(dataset, fragmentMetadata.getId(), selectedColumns);
    }
  }

  private static native OverlayWriter nativeWriteOverlay(
      Dataset dataset, int fragmentId, List<String> columns) throws IOException;

  /**
   * Create a new fragment writer builder.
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
   *
   * @return a new fragment writer builder
   */
  public static WriteFragmentBuilder write() {
    return new WriteFragmentBuilder();
  }

  /**
   * Create a fragment from the given data.
   *
   * @param datasetUri the dataset uri
   * @param allocator the buffer allocator
   * @param root the vector schema root
   * @param params the write params
   * @return the fragment metadata
   * @deprecated Use {@link #write()} builder instead. For example: {@code Fragment.write()
   *     .datasetUri(uri).allocator(allocator).data(root).writeParams(params).execute()}
   */
  @Deprecated
  public static List<FragmentMetadata> create(
      String datasetUri, BufferAllocator allocator, VectorSchemaRoot root, WriteParams params) {
    return create(datasetUri, allocator, root, params, null, null);
  }

  /**
   * Create a fragment from the given arrow stream.
   *
   * @param datasetUri the dataset uri
   * @param stream the arrow stream
   * @param params the write params
   * @return the fragment metadata
   * @deprecated Use {@link #write()} builder instead.
   */
  @Deprecated
  public static List<FragmentMetadata> create(
      String datasetUri, ArrowArrayStream stream, WriteParams params) {
    return create(datasetUri, stream, params, null, null);
  }

  /** Create a fragment from the given arrow array and schema. */
  static List<FragmentMetadata> create(
      String datasetUri,
      BufferAllocator allocator,
      VectorSchemaRoot root,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId) {
    return create(datasetUri, allocator, root, null, params, namespaceClient, tableId, null, null);
  }

  /** Create a fragment from the given arrow array and schema. */
  static List<FragmentMetadata> create(
      String datasetUri,
      BufferAllocator allocator,
      VectorSchemaRoot root,
      DictionaryProvider dictionaryProvider,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId,
      LanceSchema schema,
      Session session) {
    Preconditions.checkNotNull(datasetUri);
    Preconditions.checkNotNull(allocator);
    Preconditions.checkNotNull(root);
    Preconditions.checkNotNull(params);
    try (Session pinnedSession = pinSession(session);
        ArrowSchema arrowSchema = ArrowSchema.allocateNew(allocator);
        ArrowArray arrowArray = ArrowArray.allocateNew(allocator);
        ArrowSchema lanceSchema =
            schema == null ? null : Utils.toFfi(schema.asArrowSchemaWithFieldIds(), allocator)) {
      try {
        DictionaryProvider dictionaries =
            dictionaryProvider == null ? NO_DICTIONARIES : checkedDictionaries(dictionaryProvider);
        Data.exportVectorSchemaRoot(allocator, root, dictionaries, arrowArray, arrowSchema);
        return createWithFfiArray(
            datasetUri,
            arrowArray.memoryAddress(),
            arrowSchema.memoryAddress(),
            params.getMaxRowsPerFile(),
            params.getMaxRowsPerGroup(),
            params.getMaxBytesPerFile(),
            params.getMode(),
            params.getEnableStableRowIds(),
            params.getDataStorageVersion(),
            params.getStorageOptions(),
            params.getBaseStoreParams(),
            params.getInitialBases(),
            params.getTargetBases(),
            namespaceClient,
            tableId,
            params.getAllowExternalBlobOutsideBases(),
            params.getBlobPackFileSizeThreshold(),
            params.getFileWriteOptions(),
            lanceSchema == null ? 0L : lanceSchema.memoryAddress(),
            getSessionHandle(pinnedSession));
      } catch (Throwable failure) {
        // A failed export or import can leave some release callbacks owned by Java.
        if (arrowArray.snapshot().release != 0) {
          arrowArray.release();
        }
        if (arrowSchema.snapshot().release != 0) {
          arrowSchema.release();
        }
        if (lanceSchema != null && lanceSchema.snapshot().release != 0) {
          lanceSchema.release();
        }
        throw failure;
      }
    }
  }

  // Check each ID as Arrow requests it, including IDs in nested fields.
  private static DictionaryProvider checkedDictionaries(DictionaryProvider provider) {
    return new DictionaryProvider() {
      @Override
      public Dictionary lookup(long id) {
        Dictionary dictionary = provider == null ? null : provider.lookup(id);
        if (dictionary == null) {
          throw new IllegalArgumentException(
              "Missing dictionary ID "
                  + id
                  + " for fragment write. Use data(root, dictionaryProvider).");
        }
        return dictionary;
      }

      @Override
      public Set<Long> getDictionaryIds() {
        return provider == null ? Set.of() : provider.getDictionaryIds();
      }
    };
  }

  /** Create a fragment from the given arrow stream. */
  static List<FragmentMetadata> create(
      String datasetUri,
      ArrowArrayStream stream,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId) {
    return create(datasetUri, null, stream, params, namespaceClient, tableId, null, null);
  }

  /** Create a fragment from the given arrow stream. */
  static List<FragmentMetadata> create(
      String datasetUri,
      BufferAllocator allocator,
      ArrowArrayStream stream,
      WriteParams params,
      LanceNamespace namespaceClient,
      List<String> tableId,
      LanceSchema schema,
      Session session) {
    Preconditions.checkNotNull(datasetUri);
    Preconditions.checkNotNull(stream);
    Preconditions.checkNotNull(params);
    try (Session pinnedSession = pinSession(session)) {
      long sessionHandle = getSessionHandle(pinnedSession);
      if (schema != null) {
        Preconditions.checkNotNull(allocator, "allocator is required with schema");
        try (ArrowSchema lanceSchema = Utils.toFfi(schema.asArrowSchemaWithFieldIds(), allocator)) {
          try {
            return createWithFfiStream(
                datasetUri,
                stream.memoryAddress(),
                params.getMaxRowsPerFile(),
                params.getMaxRowsPerGroup(),
                params.getMaxBytesPerFile(),
                params.getMode(),
                params.getEnableStableRowIds(),
                params.getDataStorageVersion(),
                params.getStorageOptions(),
                params.getBaseStoreParams(),
                params.getInitialBases(),
                params.getTargetBases(),
                namespaceClient,
                tableId,
                params.getAllowExternalBlobOutsideBases(),
                params.getBlobPackFileSizeThreshold(),
                params.getFileWriteOptions(),
                lanceSchema.memoryAddress(),
                sessionHandle);
          } finally {
            if (lanceSchema.snapshot().release != 0) {
              lanceSchema.release();
            }
          }
        }
      }
      return createWithFfiStream(
          datasetUri,
          stream.memoryAddress(),
          params.getMaxRowsPerFile(),
          params.getMaxRowsPerGroup(),
          params.getMaxBytesPerFile(),
          params.getMode(),
          params.getEnableStableRowIds(),
          params.getDataStorageVersion(),
          params.getStorageOptions(),
          params.getBaseStoreParams(),
          params.getInitialBases(),
          params.getTargetBases(),
          namespaceClient,
          tableId,
          params.getAllowExternalBlobOutsideBases(),
          params.getBlobPackFileSizeThreshold(),
          params.getFileWriteOptions(),
          0L,
          sessionHandle);
    }
  }

  /**
   * Resolves the native handle of an optional session. A closed session has a zero handle and is
   * treated as absent, matching how Dataset handles closed sessions.
   */
  private static long getSessionHandle(Session session) {
    return session == null ? 0L : session.getNativeHandle();
  }

  /**
   * Pins an optional session so a concurrent close() cannot free its native handle during a native
   * call. Returns null when there is no session or it is already closed.
   */
  private static Session pinSession(Session session) {
    return session == null ? null : session.pin();
  }

  /** Create a fragment from the given arrow array and schema. */
  private static native List<FragmentMetadata> createWithFfiArray(
      String datasetUri,
      long arrowArrayMemoryAddress,
      long arrowSchemaMemoryAddress,
      Optional<Integer> maxRowsPerFile,
      Optional<Integer> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<String> mode,
      Optional<Boolean> enableStableRowIds,
      Optional<String> dataStorageVersion,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<List<BasePath>> initialBases,
      Optional<List<String>> targetBases,
      LanceNamespace namespaceClient,
      List<String> tableId,
      Optional<Boolean> allowExternalBlobOutsideBases,
      Optional<Long> blobPackFileSizeThreshold,
      FileWriteOptions fileWriteOptions,
      long schemaMemoryAddress,
      long sessionHandle);

  /** Create a fragment from the given arrow stream. */
  private static native List<FragmentMetadata> createWithFfiStream(
      String datasetUri,
      long arrowStreamMemoryAddress,
      Optional<Integer> maxRowsPerFile,
      Optional<Integer> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<String> mode,
      Optional<Boolean> enableStableRowIds,
      Optional<String> dataStorageVersion,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<List<BasePath>> initialBases,
      Optional<List<String>> targetBases,
      LanceNamespace namespaceClient,
      List<String> tableId,
      Optional<Boolean> allowExternalBlobOutsideBases,
      Optional<Long> blobPackFileSizeThreshold,
      FileWriteOptions fileWriteOptions,
      long schemaMemoryAddress,
      long sessionHandle);
}

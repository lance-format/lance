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
package org.lance.ipc;

import org.lance.Dataset;
import org.lance.JniLoader;
import org.lance.LanceException;
import org.lance.LockManager;
import org.lance.ReadOptions;
import org.lance.Session;
import org.lance.Utils;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.dataset.scanner.ScanTask;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/** Scanner over a Fragment. */
public class LanceScanner implements org.apache.arrow.dataset.scanner.Scanner {
  static {
    JniLoader.ensureLoaded();
  }

  Dataset dataset;

  ScanOptions options;

  BufferAllocator allocator;

  private long nativeScannerHandle;

  private final LockManager lockManager = new LockManager();

  private LanceScanner() {}

  /**
   * Create a Scanner.
   *
   * @param dataset the dataset to scan
   * @param options scan options
   * @param allocator allocator
   * @return a Scanner
   */
  public static LanceScanner create(
      Dataset dataset, ScanOptions options, BufferAllocator allocator) {
    Preconditions.checkNotNull(dataset);
    Preconditions.checkNotNull(options);
    Preconditions.checkNotNull(allocator);
    LanceScanner scanner;
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      scanner =
          createScanner(
              dataset,
              options.getFragmentIds(),
              options.getFragmentSlices(),
              options.getRowFilters(),
              options.getIndexSegments(),
              options.getColumns(),
              options.getSubstraitFilter(),
              options.getFilter(),
              options.getBatchSize(),
              options.getBatchSizeBytes(),
              options.getIoBufferSize(),
              options.getLimit(),
              options.getOffset(),
              options.getNearest(),
              options.getFullTextQuery(),
              options.getFullTextIndexName(),
              options.isPrefilter(),
              options.isWithRowId(),
              options.isWithRowAddress(),
              options.batchReadahead,
              options.getFragmentReadahead(),
              options.isScanInOrder(),
              options.getLateMaterialization(),
              options.getColumnOrderings(),
              options.isUseScalarIndex(),
              options.getScalarIndexPolicy().toRustString(),
              options.getIgnoredScalarIndices(),
              options.getOrderedIndex().toRustString(),
              options.isFastSearch(),
              options.getSubstraitAggregate(),
              options.isCollectStats(),
              options.isIncludeDeletedRows(),
              options.isStrictBatchSize(),
              options.isDisableScoringAutoprojection());
    }
    scanner.allocator = allocator;
    scanner.dataset = dataset;
    scanner.options = options;
    return scanner;
  }

  static native LanceScanner createScanner(
      Dataset dataset,
      Optional<List<Integer>> fragmentIds,
      Optional<List<FragmentSlice>> fragmentSlices,
      ScanOptions.RowFilters rowFilters,
      Optional<List<UUID>> indexSegments,
      Optional<List<String>> columns,
      Optional<ByteBuffer> substraitFilter,
      Optional<String> filter,
      Optional<Long> batchSize,
      Optional<Long> batchSizeBytes,
      Optional<Long> ioBufferSize,
      Optional<Long> limit,
      Optional<Long> offset,
      Optional<Query> query,
      Optional<FullTextQuery> fullTextQuery,
      Optional<String> fullTextIndexName,
      boolean prefilter,
      boolean withRowId,
      boolean withRowAddress,
      Optional<Integer> batchReadahead,
      Optional<Integer> fragmentReadahead,
      boolean scanInOrder,
      Optional<MaterializationStyle> lateMaterialization,
      Optional<List<ColumnOrdering>> columnOrderings,
      boolean useScalarIndex,
      String scalarIndexPolicy,
      Optional<List<String>> ignoredScalarIndices,
      String orderedIndex,
      boolean fastSearch,
      Optional<ByteBuffer> substraitAggregate,
      boolean collectStats,
      boolean includeDeletedRows,
      boolean strictBatchSize,
      boolean disableScoringAutoprojection);

  /**
   * Closes this scanner and releases any system resources associated with it. If the scanner is
   * already closed, then invoking this method has no effect.
   */
  @Override
  public void close() throws Exception {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      if (nativeScannerHandle != 0) {
        releaseNativeScanner(nativeScannerHandle);
        nativeScannerHandle = 0;
      }
    }
  }

  /**
   * Native method to release the Lance scanner resources associated with the given handle.
   *
   * @param handle The native handle to the scanner resource.
   */
  private native void releaseNativeScanner(long handle);

  @Override
  public ArrowReader scanBatches() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      try (ArrowArrayStream s = ArrowArrayStream.allocateNew(allocator)) {
        openStream(s.memoryAddress());
        return importStream(allocator, s);
      } catch (IOException e) {
        throw new LanceException("Failed to open scan stream", e);
      }
    }
  }

  /**
   * Opens a page and counts all visible matches on the same snapshot before offset and limit.
   * Supports deterministic scalar scans and single-column, row-level exact term or positive OR text
   * queries with an optional scalar prefilter. Exact counting may read additional data. Use {@link
   * #scanBatches()} to skip counting.
   *
   * <p>Read through the end of the stream, even for a zero limit, before calling {@link
   * ScanResult#getTotalHits()}. For example, to request only a count:
   *
   * <pre>{@code
   * ScanOptions scan = new ScanOptions.Builder().filter("id > 0").limit(0).build();
   * try (LanceScanner scanner = dataset.newScan(scan);
   *      ScanResult result = scanner.scanBatchesWithTotalHits()) {
   *   while (result.getReader().loadNextBatch()) {
   *     // Advance to the end of the empty page.
   *   }
   *   long count = result.getTotalHits().getValue();
   * }
   * }</pre>
   *
   * @throws UnsupportedOperationException if the scan cannot provide a total, e.g. vector search
   */
  public ScanResult scanBatchesWithTotalHits() {
    return openWithTotalHits(0);
  }

  /**
   * Like {@link #scanBatchesWithTotalHits()}, but counts only up to a positive threshold. This does
   * not change the page. For example, {@code scanner.scanBatchesWithTotalHits(100)} reports the
   * exact count below 100 and {@code (100, GREATER_THAN_OR_EQUAL)} for 100 or more matches.
   *
   * @throws IllegalArgumentException if upTo is not positive
   * @throws UnsupportedOperationException if the scan cannot provide a total
   */
  public ScanResult scanBatchesWithTotalHits(long upTo) {
    Preconditions.checkArgument(upTo > 0, "upTo must be positive, got %s", upTo);
    return openWithTotalHits(upTo);
  }

  private ScanResult openWithTotalHits(long upTo) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      return new ScanResult(this, upTo);
    } catch (IOException e) {
      throw new LanceException("Failed to open scan with total hits", e);
    }
  }

  /**
   * Export this scan's results into a caller-owned Arrow C stream identified by its memory address,
   * using the Arrow C Data Interface release callback to transfer ownership.
   *
   * <p>This method intentionally takes a raw {@code streamAddress} (an {@code ArrowArrayStream}
   * memory address) rather than a Java {@link ArrowArrayStream} object. A typed parameter would be
   * an {@code org.apache.arrow.c.ArrowArrayStream} loaded by <em>Lance's</em> classloader / Arrow
   * version; a caller running a different Arrow version (or under a different classloader, e.g.
   * Spark + a native engine bundling its own Arrow) cannot construct that exact type and would hit
   * a {@code ClassCastException}/{@code NoSuchMethodError} at the very boundary this method exists
   * to cross. The C Data Interface ABI is stable across Arrow versions, so passing the C struct's
   * address keeps the two sides fully decoupled: the caller allocates the stream with <em>its
   * own</em> Arrow runtime and only the {@code long} address crosses into Lance. See gluten#12263
   * for the cross-Arrow-version integration that motivated this.
   *
   * <p>Unlike {@link #scanBatches()}, no Java Arrow {@link ArrowReader} is created on Lance's side:
   * Lance writes the C struct directly at {@code streamAddress} and the caller drives the read loop
   * with its own Arrow runtime.
   *
   * <p>The {@code streamAddress} must point to a freshly-allocated, empty {@code ArrowArrayStream}
   * (its {@code release} callback must be null). Exporting into a stream that already holds a
   * producer is rejected with an {@link IllegalArgumentException}, because overwriting the struct
   * would drop the existing {@code release} callback and leak the first producer. The caller owns
   * the stream and is responsible for closing it; the release callback installed by this call
   * routes back through Lance's native side.
   *
   * <p>The provided stream must not be shared across concurrent exports. An {@code
   * ArrowArrayStream} is a plain C struct in caller-owned memory with no internal synchronization,
   * so a single stream must be exported into, then drained, by one thread at a time. The
   * already-populated check above guards the sequential "export twice" mistake, but it cannot make
   * two concurrent exports into the same struct safe — that is a caller-side data race on
   * caller-owned memory, the same contract as Arrow's C Data Interface itself. Use a separate
   * stream per concurrent export.
   *
   * <p>Example (caller on its own Arrow version / allocator):
   *
   * <pre>{@code
   * try (ArrowArrayStream stream = ArrowArrayStream.allocateNew(callerAllocator)) {
   *   scanner.exportArrowStream(stream.memoryAddress());
   *   try (ArrowReader reader = Data.importArrayStream(callerAllocator, stream)) {
   *     while (reader.loadNextBatch()) {
   *       VectorSchemaRoot batch = reader.getVectorSchemaRoot();
   *       // ...
   *     }
   *   }
   * }
   * }</pre>
   *
   * @param streamAddress the memory address of a freshly-allocated, empty {@code ArrowArrayStream}
   *     to populate
   * @throws IllegalArgumentException if the scanner is closed or the stream is already populated
   * @throws IOException if the native scan fails to start
   */
  public void exportArrowStream(long streamAddress) throws IOException {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      openStream(streamAddress);
    }
  }

  private native void openStream(long streamAddress) throws IOException;

  @Override
  public Iterable<? extends ScanTask> scan() {
    // Marked as deprecated in Scanner
    throw new UnsupportedOperationException();
  }

  /**
   * Get the projected schema. Dictionary fields expose their value type as in {@link
   * Dataset#getSchema()}. The reader returned by {@link #scanBatches()} provides the index vectors
   * and dictionaries separately.
   */
  @Override
  public Schema schema() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      try (ArrowSchema ffiArrowSchema = ArrowSchema.allocateNew(allocator)) {
        importFfiSchema(ffiArrowSchema.memoryAddress());
        return Utils.fromFfi(ffiArrowSchema, allocator);
      }
    }
  }

  private native void importFfiSchema(long arrowSchemaMemoryAddress);

  /**
   * Scan and return the number of matching rows (fulfill the given scan options).
   *
   * @return num of rows.
   */
  public long countRows() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      return nativeCountRows();
    }
  }

  /**
   * Get scan execution statistics for the most recently executed scan.
   *
   * <p>Statistics are only collected when {@link ScanOptions.Builder#collectStats(boolean)} is set
   * to true. The values are populated when the scan stream is fully consumed and closed.
   *
   * <p>If statistics collection is disabled, or the scan has not finished yet, this method returns
   * {@link Optional#empty()}.
   */
  public Optional<ScanStats> getStats() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      return Optional.ofNullable(nativeGetStats());
    }
  }

  /**
   * Divide this scan into splits of fragment slices that workers scan independently.
   *
   * <p>The splits cover, in manifest order and each physical row once, the fragments of the {@link
   * ScanOptions.Builder#fragmentIds} scope that {@link Dataset#candidateFragmentIds} keeps for the
   * filter. With {@link ScanOptions.Builder#includeDeletedRows}, scoped fragments with a deletion
   * file are kept even when pruning rules them out. Consecutive fragments share a split while they
   * fit the {@link SplitOptions} caps, and a larger fragment is cut into cap-sized ranges. Beyond
   * that pruning, planning reads only the manifest, and a data file's length for a fragment whose
   * row count the manifest cannot vouch for.
   *
   * <p>Each worker scans a split with {@link ScanOptions.Builder#fragmentSlices} on a scanner with
   * the same dataset version, filter, columns and row ID mask. The splits contain only physical
   * ranges. Searches, limits, offsets, orderings, aggregates, fragment slices, filters or
   * projections calling functions such as {@code now()} that can change between planning and the
   * scans, and legacy (v1) storage are refused with {@link UnsupportedOperationException}.
   * Candidate fragments that share an ID, a data file without a recorded size when a byte cap
   * applies, and a plan of more than 100,000 splits are refused with {@link
   * IllegalArgumentException}.
   *
   * <pre>{@code
   * ScanOptions scan = new ScanOptions.Builder()
   *     .columns(Arrays.asList("id", "score"))
   *     .filter("score >= 0.9")
   *     .build();
   * SplitOptions caps = SplitOptions.builder().maxRows(1_000_000).maxBytes(256L << 20).build();
   * List<List<FragmentSlice>> splits;
   * try (LanceScanner planner = dataset.newScan(scan)) {
   *   splits = planner.planSplits(caps);
   * }
   * // On a worker, with the dataset opened at the same version:
   * ScanOptions task = new ScanOptions.Builder(scan).fragmentSlices(splits.get(0)).build();
   * }</pre>
   *
   * @param options caps on the size of each split
   * @return the splits, each a list of fragment slices
   * @throws IllegalArgumentException if the scanner is closed, the caps are invalid, or the plan is
   *     refused as described above
   * @throws UnsupportedOperationException if the scan sets an option refused above
   */
  public List<List<FragmentSlice>> planSplits(SplitOptions options) {
    long[] plan;
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      Preconditions.checkNotNull(options, "options");
      plan = nativePlanSplitsWithOptions(options);
    }
    return decodeSplits(plan);
  }

  static List<List<FragmentSlice>> decodeSplits(long[] plan) {
    List<List<FragmentSlice>> splits = new ArrayList<>();
    int position = 0;
    while (position < plan.length) {
      long count = plan[position++];
      Preconditions.checkArgument(
          count > 0 && count <= (plan.length - position) / 3, "Invalid split size: %s", count);
      int sliceCount = (int) count;
      List<FragmentSlice> split = new ArrayList<>(sliceCount);
      for (int slice = 0; slice < sliceCount; slice++, position += 3) {
        // Narrowing keeps the unsigned fragment ID's bit pattern.
        split.add(new FragmentSlice((int) plan[position], plan[position + 1], plan[position + 2]));
      }
      splits.add(split);
    }
    return splits;
  }

  /**
   * Plans a distributed aggregate configured with {@link ScanOptions.Builder#substraitAggregate}.
   * The caps and scan restrictions of {@link #planSplits} apply, except that an aggregate is
   * required. The byte estimate includes grouping, argument, sort and filter columns.
   *
   * <p>Use COUNT, SUM, MIN, MAX and AVG with or without DISTINCT, or FIRST_VALUE and LAST_VALUE
   * with ORDER BY. VAR_SAMP, VAR_POP, STDDEV_SAMP, STDDEV_POP, CORR, COVAR_SAMP and COVAR_POP
   * accept neither DISTINCT nor ORDER BY in split scans. CORR requires a global aggregate (no GROUP
   * BY), while covariance also supports grouping. Pairwise measures skip rows where either argument
   * is null. A cap bounds the scan input per task. Distinct states and the final merge can require
   * more memory as the number of distinct values grows.
   *
   * <p>The plan can outlive this scanner. Keep the dataset's allocator open until the plan and all
   * readers have closed. See {@link AggregateSplitPlan} for a complete example.
   *
   * @throws IllegalArgumentException for a closed scanner, a missing aggregate or invalid caps
   * @throws UnsupportedOperationException for unsupported scans or aggregates, including averages
   *     over decimals with a negative scale
   */
  public AggregateSplitPlan planAggregateSplits(SplitOptions options) {
    Preconditions.checkNotNull(options, "options");
    try (LockManager.ReadLock ignored = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
      return nativePlanAggregateSplitsWithOptions(allocator, options);
    } catch (IOException e) {
      throw new LanceException("Failed to plan aggregate splits", e);
    }
  }

  /**
   * Opens the intermediate batches for one assignment from {@link AggregateSplitPlan#getSplits}.
   * Use the planner's dataset version and scan options, including any row ID mask, and leave {@code
   * fragmentSlices} unset. The mask applies before aggregation. An empty assignment selects no
   * rows. The reader can outlive the scanner. When enabled, {@link #getStats()} reports the worker
   * scan.
   *
   * <pre>{@code
   * try (ArrowReader batches = worker.executeAggregateSplit(split)) {
   *   while (batches.loadNextBatch()) {
   *     sendToCoordinator(batches.getVectorSchemaRoot());
   *   }
   * }
   * }</pre>
   *
   * @throws IllegalArgumentException if the scanner is closed, the aggregate is missing or the
   *     assignment is invalid
   * @throws UnsupportedOperationException for unsupported scans or aggregates, including averages
   *     over decimals with a negative scale
   */
  public ArrowReader executeAggregateSplit(List<FragmentSlice> split) {
    // Copy caller-owned lists before taking the scanner lock. Reading a lazy list
    // can call back into this scanner, including close().
    List<FragmentSlice> assignment = new ArrayList<>(Preconditions.checkNotNull(split, "split"));
    try (ArrowArrayStream output = ArrowArrayStream.allocateNew(allocator)) {
      try (LockManager.ReadLock ignored = lockManager.acquireReadLock()) {
        Preconditions.checkArgument(nativeScannerHandle != 0, "Scanner is closed");
        nativeExecuteAggregateSplit(Optional.of(assignment), output.memoryAddress());
      }
      return importStream(allocator, output);
    } catch (IOException e) {
      throw new LanceException("Failed to open aggregate split", e);
    }
  }

  static ArrowReader importStream(BufferAllocator allocator, ArrowArrayStream stream) {
    try {
      return Data.importArrayStream(allocator, stream);
    } catch (RuntimeException | Error e) {
      // Import moves the producer on success. Allocation can fail before the move.
      if (stream.snapshot().release != 0) {
        stream.release();
      }
      throw e;
    }
  }

  private native AggregateSplitPlan nativePlanAggregateSplitsWithOptions(
      BufferAllocator allocator, SplitOptions options) throws IOException;

  private native void nativeExecuteAggregateSplit(
      Optional<List<FragmentSlice>> split, long streamAddress) throws IOException;

  /**
   * Experimental: reads a split encoded by {@link Dataset#serializePartialState} without loading
   * the full manifest. The rows are those that {@link ScanOptions.Builder#fragmentSlices} would
   * return from a scanner with the same columns and filter on the encoded snapshot.
   *
   * <p>{@code readOptions} supplies the storage options, the base store parameters and an optional
   * session. The encoded snapshot replaces any version, ref or serialized manifest on it. The block
   * size and cache sizes are not used.
   *
   * <p>Known limits:
   *
   * <ul>
   *   <li>Filters do not use scalar indices.
   *   <li>Tasks that share a session cache the metadata of data files, as full opens of the table
   *       do. Deletion files, row ID sequences and the partial manifest are not cached. Without a
   *       session, nothing is cached.
   *   <li>The bytes are valid only for the same Lance version. They are not a stable format.
   *   <li>The caller is responsible for sending the bytes to the table they were created from, as
   *       with {@link ReadOptions.Builder#setSerializedManifest}.
   *   <li>{@code _rowoffset} counts rows in fragments outside the state, so it is rejected in
   *       {@code columns} and {@code filter}.
   * </ul>
   *
   * <pre>{@code
   * // On the coordinator:
   * byte[] state = dataset.serializePartialState(split);
   *
   * // On a worker, without opening the dataset:
   * PartialScanOptions options = new PartialScanOptions.Builder().batchSize(1024).build();
   * try (ArrowReader reader =
   *     LanceScanner.scanPartialState(
   *         allocator, uri, state, columns, Optional.of("label = 2"), readOptions, options)) {
   *   while (reader.loadNextBatch()) {
   *     consume(reader.getVectorSchemaRoot());
   *   }
   * }
   * }</pre>
   *
   * @param allocator allocator for the returned reader
   * @param uri URI of the table the state came from
   * @param state bytes from {@link Dataset#serializePartialState}
   * @param columns the planning scan's columns
   * @param filter the planning scan's SQL filter
   * @param readOptions storage options, base store parameters and session
   * @param options worker-local read options
   * @return a reader over the split's rows, which the caller must close
   * @throws IllegalArgumentException if {@code state} cannot be decoded or comes from another Lance
   *     version
   * @throws UnsupportedOperationException if {@code columns} or {@code filter} refers to {@code
   *     _rowoffset}
   */
  public static ArrowReader scanPartialState(
      BufferAllocator allocator,
      String uri,
      byte[] state,
      List<String> columns,
      Optional<String> filter,
      ReadOptions readOptions,
      PartialScanOptions options) {
    Preconditions.checkNotNull(allocator, "allocator");
    Preconditions.checkNotNull(uri, "uri");
    Preconditions.checkNotNull(state, "state");
    Preconditions.checkNotNull(columns, "columns");
    Preconditions.checkNotNull(filter, "filter");
    Preconditions.checkNotNull(readOptions, "readOptions");
    Preconditions.checkNotNull(options, "options");
    try (ArrowArrayStream output = ArrowArrayStream.allocateNew(allocator)) {
      nativeScanPartialState(
          uri,
          state,
          columns,
          filter,
          readOptions.getStorageOptions(),
          readOptions.getBaseStoreParams(),
          readOptions.getSession().orElse(null),
          options,
          output.memoryAddress());
      return importStream(allocator, output);
    } catch (IOException e) {
      throw new LanceException("Failed to scan a partial table state", e);
    }
  }

  // The native side pins the session, which is package-private API of org.lance.
  private static native void nativeScanPartialState(
      String uri,
      byte[] state,
      List<String> columns,
      Optional<String> filter,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Session session,
      PartialScanOptions options,
      long streamAddress)
      throws IOException;

  /**
   * Serialize physical row addresses ({@code (fragment_id << 32) | row_offset}) into the compact
   * {@code RowAddrTreeMap} binary format accepted by {@link
   * ScanOptions.Builder#physicalRowAddresses(byte[])}.
   *
   * @param rowAddresses array of 64-bit physical row addresses (must not be null)
   * @return serialized {@code RowAddrTreeMap} bytes
   */
  public static byte[] serializeRowAddresses(long[] rowAddresses) {
    Preconditions.checkNotNull(rowAddresses, "rowAddresses must not be null");
    return nativeSerializeRowAddresses(rowAddresses);
  }

  /**
   * Serialize logical {@code _rowid} values for a scan or aggregate. Both row IDs and physical
   * addresses use the same binary encoding, but their values may differ on stable-ID datasets.
   *
   * <pre>{@code
   * ScanOptions options = new ScanOptions.Builder()
   *     .rowIdAllowlist(LanceScanner.serializeRowIds(new long[] {2, 5, 7}))
   *     .rowIdBlocklist(LanceScanner.serializeRowIds(new long[] {5}))
   *     .build();
   * }</pre>
   *
   * @param rowIds logical row IDs from the dataset snapshot being scanned. Each long preserves the
   *     bit pattern of an unsigned 64-bit ID.
   * @return serialized {@code RowAddrTreeMap} bytes, including for an empty set
   */
  public static byte[] serializeRowIds(long[] rowIds) {
    Preconditions.checkNotNull(rowIds, "rowIds must not be null");
    return nativeSerializeRowAddresses(rowIds);
  }

  private static native byte[] nativeSerializeRowAddresses(long[] rowAddresses);

  private native long[] nativePlanSplitsWithOptions(SplitOptions options);

  private native ScanStats nativeGetStats();

  private native long nativeCountRows();
}

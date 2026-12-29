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

import org.lance.JniLoader;

import com.google.common.base.MoreObjects;
import org.apache.arrow.util.Preconditions;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

/** Lance scan options. */
public class ScanOptions {
  /** Coverage required for an expression filter. See {@link Builder#scalarIndexPolicy}. */
  public enum ScalarIndexPolicy {
    /** Allow fallback scans, subject to the fast search setting. */
    AUTO("auto"),
    /** Require an exact index result on all selected fragments. */
    REQUIRE_FULL("require_full");

    private final String rustValue;

    ScalarIndexPolicy(String rustValue) {
      this.rustValue = rustValue;
    }

    /** Returns the name the Rust binding parses. */
    public String toRustString() {
      return rustValue;
    }
  }

  /** Coverage required for vector and full-text search. See {@link Builder#searchIndexPolicy}. */
  public enum SearchIndexPolicy {
    /** Allow flat-search fallback, subject to the fast search setting. */
    AUTO("auto"),
    /** Require index coverage on every selected fragment without stale-row replay. */
    REQUIRE_FULL("require_full");

    private final String rustValue;

    SearchIndexPolicy(String rustValue) {
      this.rustValue = rustValue;
    }

    /** Returns the name the Rust binding parses. */
    public String toRustString() {
      return rustValue;
    }
  }

  /** Whether a scan may read a B-tree index in key order to serve the column orderings. */
  public enum OrderedIndexMode {
    /** Always sort. */
    OFF("off"),
    /** Read the index in key order when it can serve the orderings, and sort otherwise. */
    AUTO("auto"),
    /**
     * Read the index in key order as {@link #AUTO} does, and throw {@link IllegalArgumentException}
     * when the scan cannot.
     */
    REQUIRED("required");

    private final String rustValue;

    OrderedIndexMode(String rustValue) {
      this.rustValue = rustValue;
    }

    /** Returns the name the Rust binding parses. */
    public String toRustString() {
      return rustValue;
    }
  }

  // JNI reads these arrays directly. The builder copies inputs and never mutates them.
  static final class RowFilters {
    private final byte[] physicalRowAddresses;
    private final byte[] rowIdAllowlist;
    private final byte[] rowIdBlocklist;

    private RowFilters(byte[] physicalRowAddresses, byte[] rowIdAllowlist, byte[] rowIdBlocklist) {
      this.physicalRowAddresses = physicalRowAddresses;
      this.rowIdAllowlist = rowIdAllowlist;
      this.rowIdBlocklist = rowIdBlocklist;
    }
  }

  private final Optional<List<Integer>> fragmentIds;
  private final Optional<List<FragmentSlice>> fragmentSlices;
  private final RowFilters rowFilters;
  private final Optional<List<UUID>> indexSegments;
  private final Optional<Long> batchSize;
  private final Optional<Long> batchSizeBytes;
  private final Optional<Long> ioBufferSize;
  private final Optional<List<String>> columns;
  private final Optional<String> filter;
  private final Optional<ByteBuffer> substraitFilter;
  private final Optional<Long> limit;
  private final Optional<Long> offset;
  private final Optional<Query> nearest;
  private final Optional<FullTextQuery> fullTextQuery;
  private final Optional<String> fullTextIndexName;
  private final boolean prefilter;
  private final boolean withRowId;
  private final boolean withRowAddress;
  final Optional<Integer> batchReadahead;
  private final Optional<Integer> fragmentReadahead;
  private final boolean scanInOrder;
  private final Optional<MaterializationStyle> lateMaterialization;
  private final Optional<List<ColumnOrdering>> columnOrderings;
  private final boolean useScalarIndex;
  private final ScalarIndexPolicy scalarIndexPolicy;
  private final SearchIndexPolicy searchIndexPolicy;
  private final Optional<List<String>> ignoredScalarIndices;
  private final OrderedIndexMode orderedIndex;
  private final Optional<ByteBuffer> substraitAggregate;
  private final boolean collectStats;
  private final boolean fastSearch;
  private final boolean includeDeletedRows;
  private final boolean strictBatchSize;
  private final boolean disableScoringAutoprojection;

  public ScanOptions(
      Optional<List<Integer>> fragmentIds,
      Optional<Long> batchSize,
      Optional<List<String>> columns,
      Optional<String> filter,
      Optional<ByteBuffer> substraitFilter,
      Optional<Long> limit,
      Optional<Long> offset,
      Optional<Query> nearest,
      Optional<FullTextQuery> fullTextQuery,
      boolean prefilter,
      boolean withRowId,
      boolean withRowAddress,
      int batchReadahead,
      Optional<List<ColumnOrdering>> columnOrderings,
      boolean useScalarIndex,
      Optional<ByteBuffer> substraitAggregate,
      boolean collectStats) {
    this(
        fragmentIds,
        Optional.empty(),
        batchSize,
        columns,
        filter,
        substraitFilter,
        limit,
        offset,
        nearest,
        fullTextQuery,
        prefilter,
        withRowId,
        withRowAddress,
        batchReadahead,
        columnOrderings,
        useScalarIndex,
        substraitAggregate,
        collectStats,
        false,
        false,
        false,
        false);
  }

  /**
   * Constructor for LanceScanOptions.
   *
   * @param fragmentIds the id of the fragments to scan
   * @param batchSize Maximum row number of each returned ArrowRecordBatch. Optional, use
   *     Optional.empty() if unspecified.
   * @param columns (Optional) Projected columns. Optional.empty() for scanning all columns.
   *     Otherwise, only columns present in the List will be scanned.
   * @param filter (Optional) Filter expression. Optional.empty() for no filter.
   * @param substraitFilter (Optional) Substrait filter expression.
   * @param filter (Optional) Filter expression. Optional.empty() for no filter.
   * @param limit (Optional) Maximum number of rows to return.
   * @param offset (Optional) Number of rows to skip before returning results.
   * @param withRowId Whether to include the row ID in the results.
   * @param withRowAddress Whether to include the row address in the results.
   * @param nearest (Optional) Nearest neighbor query.
   * @param batchReadahead Number of batches to read ahead.
   * @param columnOrderings (Optional) Column orderings for result sorting.
   * @param useScalarIndex Whether to use scalar indices for the scan. Default is true.
   * @param substraitAggregate (Optional) Substrait aggregate expression for aggregate pushdown.
   * @param collectStats Whether to collect scan execution statistics. Default is false.
   * @param fastSearch Whether to only search indexed fragments. Default is false.
   * @deprecated Use the overload that adds {@code indexSegments} for vector index segment
   *     selection.
   */
  @Deprecated
  public ScanOptions(
      Optional<List<Integer>> fragmentIds,
      Optional<Long> batchSize,
      Optional<List<String>> columns,
      Optional<String> filter,
      Optional<ByteBuffer> substraitFilter,
      Optional<Long> limit,
      Optional<Long> offset,
      Optional<Query> nearest,
      Optional<FullTextQuery> fullTextQuery,
      boolean prefilter,
      boolean withRowId,
      boolean withRowAddress,
      int batchReadahead,
      Optional<List<ColumnOrdering>> columnOrderings,
      boolean useScalarIndex,
      Optional<ByteBuffer> substraitAggregate,
      boolean collectStats,
      boolean fastSearch,
      boolean includeDeletedRows,
      boolean strictBatchSize,
      boolean disableScoringAutoprojection) {
    this(
        fragmentIds,
        Optional.empty(),
        batchSize,
        columns,
        filter,
        substraitFilter,
        limit,
        offset,
        nearest,
        fullTextQuery,
        prefilter,
        withRowId,
        withRowAddress,
        batchReadahead,
        columnOrderings,
        useScalarIndex,
        substraitAggregate,
        collectStats,
        fastSearch,
        includeDeletedRows,
        strictBatchSize,
        disableScoringAutoprojection);
  }

  /**
   * Constructor for LanceScanOptions.
   *
   * @param fragmentIds the id of the fragments to scan
   * @param indexSegments (Optional) Vector index segment UUIDs to restrict the search to. Only
   *     valid for nearest-neighbor search. Empty list is rejected by the engine. When combined with
   *     {@code fragmentIds}, fragments outside the selected segments still fall back to flat KNN.
   * @param batchSize Maximum row number of each returned ArrowRecordBatch. Optional, use
   *     Optional.empty() if unspecified.
   * @param columns (Optional) Projected columns. Optional.empty() for scanning all columns.
   *     Otherwise, only columns present in the List will be scanned.
   * @param filter (Optional) Filter expression. Optional.empty() for no filter.
   * @param substraitFilter (Optional) Substrait filter expression.
   * @param filter (Optional) Filter expression. Optional.empty() for no filter.
   * @param limit (Optional) Maximum number of rows to return.
   * @param offset (Optional) Number of rows to skip before returning results.
   * @param withRowId Whether to include the row ID in the results.
   * @param withRowAddress Whether to include the row address in the results.
   * @param nearest (Optional) Nearest neighbor query.
   * @param batchReadahead Number of batches to read ahead.
   * @param columnOrderings (Optional) Column orderings for result sorting.
   * @param useScalarIndex Whether to use scalar indices for the scan. Default is true.
   * @param substraitAggregate (Optional) Substrait aggregate expression for aggregate pushdown.
   * @param collectStats Whether to collect scan execution statistics. Default is false.
   * @param fastSearch Whether to only search indexed fragments. Default is false.
   * @param includeDeletedRows Whether to include deleted rows in scan results. Default is false.
   * @param strictBatchSize Whether to enforce strict batch sizing. Default is false.
   * @param disableScoringAutoprojection Whether to disable scoring column autoprojection. Default
   *     is false.
   */
  public ScanOptions(
      Optional<List<Integer>> fragmentIds,
      Optional<List<UUID>> indexSegments,
      Optional<Long> batchSize,
      Optional<List<String>> columns,
      Optional<String> filter,
      Optional<ByteBuffer> substraitFilter,
      Optional<Long> limit,
      Optional<Long> offset,
      Optional<Query> nearest,
      Optional<FullTextQuery> fullTextQuery,
      boolean prefilter,
      boolean withRowId,
      boolean withRowAddress,
      int batchReadahead,
      Optional<List<ColumnOrdering>> columnOrderings,
      boolean useScalarIndex,
      Optional<ByteBuffer> substraitAggregate,
      boolean collectStats,
      boolean fastSearch,
      boolean includeDeletedRows,
      boolean strictBatchSize,
      boolean disableScoringAutoprojection) {
    this(
        fragmentIds,
        Optional.empty(),
        new RowFilters(null, null, null),
        indexSegments,
        batchSize,
        Optional.empty(),
        Optional.empty(),
        columns,
        filter,
        substraitFilter,
        limit,
        offset,
        nearest,
        fullTextQuery,
        Optional.empty(),
        prefilter,
        withRowId,
        withRowAddress,
        Optional.of(batchReadahead),
        Optional.empty(),
        true,
        Optional.empty(),
        columnOrderings,
        useScalarIndex,
        ScalarIndexPolicy.AUTO,
        SearchIndexPolicy.AUTO,
        Optional.empty(),
        OrderedIndexMode.AUTO,
        substraitAggregate,
        collectStats,
        fastSearch,
        includeDeletedRows,
        strictBatchSize,
        disableScoringAutoprojection);
  }

  private ScanOptions(
      Optional<List<Integer>> fragmentIds,
      Optional<List<FragmentSlice>> fragmentSlices,
      RowFilters rowFilters,
      Optional<List<UUID>> indexSegments,
      Optional<Long> batchSize,
      Optional<Long> batchSizeBytes,
      Optional<Long> ioBufferSize,
      Optional<List<String>> columns,
      Optional<String> filter,
      Optional<ByteBuffer> substraitFilter,
      Optional<Long> limit,
      Optional<Long> offset,
      Optional<Query> nearest,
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
      ScalarIndexPolicy scalarIndexPolicy,
      SearchIndexPolicy searchIndexPolicy,
      Optional<List<String>> ignoredScalarIndices,
      OrderedIndexMode orderedIndex,
      Optional<ByteBuffer> substraitAggregate,
      boolean collectStats,
      boolean fastSearch,
      boolean includeDeletedRows,
      boolean strictBatchSize,
      boolean disableScoringAutoprojection) {
    Preconditions.checkArgument(
        !(filter.isPresent() && substraitFilter.isPresent()),
        "cannot set both substrait filter and string filter");
    batchReadahead.ifPresent(
        value ->
            Preconditions.checkArgument(
                value > 0, "batchReadahead must be greater than 0, got %s", value));
    batchSizeBytes.ifPresent(
        value ->
            Preconditions.checkArgument(
                value > 0, "batchSizeBytes must be greater than 0, got %s", value));
    ioBufferSize.ifPresent(
        value ->
            Preconditions.checkArgument(
                value > 0, "ioBufferSize must be greater than 0, got %s", value));
    fragmentReadahead.ifPresent(
        value ->
            Preconditions.checkArgument(
                value > 0, "fragmentReadahead must be greater than 0, got %s", value));
    Preconditions.checkArgument(
        !(strictBatchSize && batchSizeBytes.isPresent()),
        "strictBatchSize=true cannot be combined with batchSizeBytes");
    Preconditions.checkArgument(
        !(fragmentSlices.isPresent() && rowFilters.physicalRowAddresses != null),
        "Cannot set both fragmentSlices and physicalRowAddresses");
    this.fragmentIds = fragmentIds;
    this.fragmentSlices = fragmentSlices;
    this.rowFilters = rowFilters;
    this.indexSegments = indexSegments;
    this.batchSize = batchSize;
    this.batchSizeBytes = batchSizeBytes;
    this.ioBufferSize = ioBufferSize;
    this.columns = columns;
    this.filter = filter;
    this.substraitFilter = substraitFilter;
    this.limit = limit;
    this.offset = offset;
    this.nearest = nearest;
    this.fullTextQuery = fullTextQuery;
    this.fullTextIndexName = fullTextIndexName;
    this.prefilter = prefilter;
    this.withRowId = withRowId;
    this.withRowAddress = withRowAddress;
    this.batchReadahead = batchReadahead;
    this.fragmentReadahead = fragmentReadahead;
    this.scanInOrder = scanInOrder;
    this.lateMaterialization = lateMaterialization;
    this.columnOrderings = columnOrderings;
    this.useScalarIndex = useScalarIndex;
    this.scalarIndexPolicy = scalarIndexPolicy;
    this.searchIndexPolicy = searchIndexPolicy;
    ignoredScalarIndices.ifPresent(
        names -> {
          for (String name : names) {
            Preconditions.checkArgument(
                name != null && !name.isEmpty(),
                "ignoredScalarIndices cannot contain null or empty names");
          }
        });
    this.ignoredScalarIndices =
        ignoredScalarIndices.map(names -> Collections.unmodifiableList(new ArrayList<>(names)));
    this.orderedIndex = orderedIndex;
    this.substraitAggregate = substraitAggregate;
    this.collectStats = collectStats;
    this.fastSearch = fastSearch;
    this.includeDeletedRows = includeDeletedRows;
    this.strictBatchSize = strictBatchSize;
    this.disableScoringAutoprojection = disableScoringAutoprojection;
  }

  /**
   * Get the fragment ids.
   *
   * @return Optional containing the fragment ids if specified, otherwise empty.
   */
  public Optional<List<Integer>> getFragmentIds() {
    return fragmentIds;
  }

  /**
   * Get the physical row slices to scan.
   *
   * <p>When fragment IDs are also specified, both restrictions are applied. Overlapping slices use
   * set semantics and do not duplicate rows.
   *
   * @return Optional containing the fragment slices if specified, otherwise empty.
   */
  public Optional<List<FragmentSlice>> getFragmentSlices() {
    return fragmentSlices;
  }

  /**
   * Get the serialized physical row-address prefilter ({@code RowAddrTreeMap} binary format).
   *
   * <p>Addresses are physical {@code (fragment_id, row_offset)} pairs, including on datasets with
   * stable row IDs. During scan planning, the set is intersected with fragment scope, deletion
   * vectors, and any scalar-index result.
   *
   * @return Optional containing a defensive copy of the serialized bytes if specified, otherwise
   *     empty.
   */
  public Optional<byte[]> getPhysicalRowAddresses() {
    return Optional.ofNullable(rowFilters.physicalRowAddresses).map(byte[]::clone);
  }

  /** Returns a copy of the serialized logical row IDs to keep, if specified. */
  public Optional<byte[]> getRowIdAllowlist() {
    return Optional.ofNullable(rowFilters.rowIdAllowlist).map(byte[]::clone);
  }

  /** Returns a copy of the serialized logical row IDs to exclude, if specified. */
  public Optional<byte[]> getRowIdBlocklist() {
    return Optional.ofNullable(rowFilters.rowIdBlocklist).map(byte[]::clone);
  }

  // Share the immutable arrays across split workers, but honor subclasses that supply
  // their own selection through the public getters.
  RowFilters getRowFilters() {
    if (getClass() == ScanOptions.class) {
      return rowFilters;
    }
    return new RowFilters(
        getPhysicalRowAddresses().map(byte[]::clone).orElse(null),
        getRowIdAllowlist().map(byte[]::clone).orElse(null),
        getRowIdBlocklist().map(byte[]::clone).orElse(null));
  }

  /**
   * Get the index segment UUIDs.
   *
   * @return Optional containing the index segment UUIDs if specified, otherwise empty.
   */
  public Optional<List<UUID>> getIndexSegments() {
    return indexSegments;
  }

  /**
   * Get the batch size.
   *
   * @return Optional containing the batch size if specified, otherwise empty.
   */
  public Optional<Long> getBatchSize() {
    return batchSize;
  }

  /**
   * Get the target batch size in bytes.
   *
   * @return Optional containing the target batch size in bytes if specified, otherwise empty.
   */
  public Optional<Long> getBatchSizeBytes() {
    return batchSizeBytes;
  }

  /**
   * Get the I/O buffer size in bytes.
   *
   * @return Optional containing the I/O buffer size if specified, otherwise empty.
   */
  public Optional<Long> getIoBufferSize() {
    return ioBufferSize;
  }

  /**
   * Get the columns.
   *
   * @return Optional containing the columns if specified, otherwise empty.
   */
  public Optional<List<String>> getColumns() {
    return columns;
  }

  /**
   * Get the filter.
   *
   * @return Optional containing the filter if specified, otherwise empty.
   */
  public Optional<String> getFilter() {
    return filter;
  }

  /**
   * Get the substrait filter.
   *
   * @return Optional containing the substrait filter if specified, otherwise empty.
   */
  public Optional<ByteBuffer> getSubstraitFilter() {
    return substraitFilter;
  }

  /**
   * Get the limit.
   *
   * @return Optional containing the limit if specified, otherwise empty.
   */
  public Optional<Long> getLimit() {
    return limit;
  }

  /**
   * Get the offset.
   *
   * @return Optional containing the offset if specified, otherwise empty.
   */
  public Optional<Long> getOffset() {
    return offset;
  }

  /**
   * Get the nearest neighbor query.
   *
   * @return Optional containing the nearest neighbor query if specified, otherwise empty.
   */
  public Optional<Query> getNearest() {
    return nearest;
  }

  /**
   * Get the full text search query.
   *
   * @return Optional containing the full text search query if specified, otherwise empty.
   */
  public Optional<FullTextQuery> getFullTextQuery() {
    return fullTextQuery;
  }

  /** Returns the logical FTS index selected for the query, or empty for implicit selection. */
  public Optional<String> getFullTextIndexName() {
    return fullTextIndexName;
  }

  /**
   * Get whether to prefilter before nearest neighbor search.
   *
   * @return true if prefilter should be applied, false otherwise.
   */
  public boolean isPrefilter() {
    return prefilter;
  }

  /**
   * Get whether to include the row ID.
   *
   * @return true if row ID should be included, false otherwise.
   */
  public boolean isWithRowId() {
    return withRowId;
  }

  /**
   * Get whether to include the row address.
   *
   * @return true if row address should be included, false otherwise.
   */
  public boolean isWithRowAddress() {
    return withRowAddress;
  }

  /**
   * Gets the effective number of batches to read ahead.
   *
   * @return the configured count, or the native scanner default if unset.
   */
  public int getBatchReadahead() {
    if (batchReadahead.isPresent()) {
      return batchReadahead.get();
    }
    JniLoader.ensureLoaded();
    return nativeDefaultBatchReadahead();
  }

  private static native int nativeDefaultBatchReadahead();

  /**
   * Get the number of fragments to read ahead concurrently.
   *
   * @return Optional containing the fragment readahead if specified, otherwise empty.
   */
  public Optional<Integer> getFragmentReadahead() {
    return fragmentReadahead;
  }

  /**
   * Get whether batches should be returned in fragment and batch order.
   *
   * @return true to preserve scan order, false to return batches as soon as they are ready.
   */
  public boolean isScanInOrder() {
    return scanInOrder;
  }

  /**
   * Get the materialization policy for projected columns.
   *
   * @return Optional containing the materialization policy if specified, otherwise empty.
   */
  public Optional<MaterializationStyle> getLateMaterialization() {
    return lateMaterialization;
  }

  public Optional<List<ColumnOrdering>> getColumnOrderings() {
    return columnOrderings;
  }

  /**
   * Get whether to use scalar indices for the scan.
   *
   * @return true if scalar indices should be used, false otherwise.
   */
  public boolean isUseScalarIndex() {
    return useScalarIndex;
  }

  /** Returns the scalar index coverage policy. */
  public ScalarIndexPolicy getScalarIndexPolicy() {
    return scalarIndexPolicy;
  }

  /** Returns the vector and full-text index coverage policy. */
  public SearchIndexPolicy getSearchIndexPolicy() {
    return searchIndexPolicy;
  }

  /**
   * Get scalar index names ignored during expression-filter planning.
   *
   * @return ignored scalar index names, or empty when no names are configured.
   */
  public Optional<List<String>> getIgnoredScalarIndices() {
    return ignoredScalarIndices;
  }

  /**
   * Get whether a B-tree index may be read in key order to serve the column orderings.
   *
   * @return the ordered index mode.
   */
  public OrderedIndexMode getOrderedIndex() {
    return orderedIndex;
  }

  /**
   * Get whether to only search indexed fragments.
   *
   * @return true if unindexed fragments should be skipped, false otherwise.
   */
  public boolean isFastSearch() {
    return fastSearch;
  }

  /**
   * Get the substrait aggregate expression.
   *
   * @return Optional containing the substrait aggregate if specified, otherwise empty.
   */
  public Optional<ByteBuffer> getSubstraitAggregate() {
    return substraitAggregate;
  }

  public boolean isCollectStats() {
    return collectStats;
  }

  /**
   * Get whether to include deleted rows in scan results.
   *
   * @return true if deleted rows should be included, false otherwise.
   */
  public boolean isIncludeDeletedRows() {
    return includeDeletedRows;
  }

  /**
   * Get whether to enforce strict batch sizing.
   *
   * @return true if batch sizes must be strictly enforced, false otherwise.
   */
  public boolean isStrictBatchSize() {
    return strictBatchSize;
  }

  /**
   * Get whether to disable scoring autoprojection.
   *
   * @return true if scoring column autoprojection is disabled, false otherwise.
   */
  public boolean isDisableScoringAutoprojection() {
    return disableScoringAutoprojection;
  }

  private static String byteCount(byte[] bytes) {
    return bytes == null ? null : bytes.length + " bytes";
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("fragmentIds", fragmentIds.orElse(null))
        .add("fragmentSlices", fragmentSlices.orElse(null))
        .add("physicalRowAddresses", byteCount(rowFilters.physicalRowAddresses))
        .add("rowIdAllowlist", byteCount(rowFilters.rowIdAllowlist))
        .add("rowIdBlocklist", byteCount(rowFilters.rowIdBlocklist))
        .add("indexSegments", indexSegments.orElse(null))
        .add("batchSize", batchSize.orElse(null))
        .add("batchSizeBytes", batchSizeBytes.orElse(null))
        .add("ioBufferSize", ioBufferSize.orElse(null))
        .add("columns", columns.orElse(null))
        .add("filter", filter.orElse(null))
        .add(
            "substraitFilter",
            substraitFilter.map(buf -> "ByteBuffer[" + buf.remaining() + " bytes]").orElse(null))
        .add("limit", limit.orElse(null))
        .add("offset", offset.orElse(null))
        .add("nearest", nearest.orElse(null))
        .add("fullTextQuery", fullTextQuery.orElse(null))
        .add("fullTextIndexName", fullTextIndexName.orElse(null))
        .add("prefilter", prefilter)
        .add("withRowId", withRowId)
        .add("WithRowAddress", withRowAddress)
        .add("batchReadahead", batchReadahead)
        .add("fragmentReadahead", fragmentReadahead.orElse(null))
        .add("scanInOrder", scanInOrder)
        .add("lateMaterialization", lateMaterialization.orElse(null))
        .add("columnOrdering", columnOrderings)
        .add("useScalarIndex", useScalarIndex)
        .add("scalarIndexPolicy", scalarIndexPolicy)
        .add("searchIndexPolicy", searchIndexPolicy)
        .add("ignoredScalarIndices", ignoredScalarIndices.orElse(null))
        .add("orderedIndex", orderedIndex)
        .add("fastSearch", fastSearch)
        .add(
            "substraitAggregate",
            substraitAggregate.map(buf -> "ByteBuffer[" + buf.remaining() + " bytes]").orElse(null))
        .add("collectStats", collectStats)
        .add("includeDeletedRows", includeDeletedRows)
        .add("strictBatchSize", strictBatchSize)
        .add("disableScoringAutoprojection", disableScoringAutoprojection)
        .toString();
  }

  /** Builder for constructing LanceScanOptions. */
  public static class Builder {
    private Optional<List<Integer>> fragmentIds = Optional.empty();
    private Optional<List<FragmentSlice>> fragmentSlices = Optional.empty();
    private byte[] physicalRowAddresses;
    private byte[] rowIdAllowlist;
    private byte[] rowIdBlocklist;
    private Optional<List<UUID>> indexSegments = Optional.empty();
    private Optional<Long> batchSize = Optional.empty();
    private Optional<Long> batchSizeBytes = Optional.empty();
    private Optional<Long> ioBufferSize = Optional.empty();
    private Optional<List<String>> columns = Optional.empty();
    private Optional<String> filter = Optional.empty();
    private Optional<ByteBuffer> substraitFilter = Optional.empty();
    private Optional<Long> limit = Optional.empty();
    private Optional<Long> offset = Optional.empty();
    private Optional<Query> nearest = Optional.empty();
    private Optional<FullTextQuery> fullTextQuery = Optional.empty();
    private Optional<String> fullTextIndexName = Optional.empty();
    private boolean prefilter = false;
    private boolean withRowId = false;
    private boolean withRowAddress = false;
    private Optional<Integer> batchReadahead = Optional.empty();
    private Optional<Integer> fragmentReadahead = Optional.empty();
    private boolean scanInOrder = true;
    private Optional<MaterializationStyle> lateMaterialization = Optional.empty();
    private Optional<List<ColumnOrdering>> columnOrderings = Optional.empty();
    private boolean useScalarIndex = true;
    private ScalarIndexPolicy scalarIndexPolicy = ScalarIndexPolicy.AUTO;
    private SearchIndexPolicy searchIndexPolicy = SearchIndexPolicy.AUTO;
    private Optional<List<String>> ignoredScalarIndices = Optional.empty();
    private OrderedIndexMode orderedIndex = OrderedIndexMode.AUTO;
    private boolean fastSearch = false;
    private Optional<ByteBuffer> substraitAggregate = Optional.empty();
    private boolean collectStats = false;
    private boolean includeDeletedRows = false;
    private boolean strictBatchSize = false;
    private boolean disableScoringAutoprojection = false;

    public Builder() {}

    /**
     * Create a builder from another scan options.
     *
     * @param options another scan options
     */
    public Builder(ScanOptions options) {
      this.fragmentIds = options.getFragmentIds();
      this.fragmentSlices = options.getFragmentSlices();
      RowFilters filters = options.getRowFilters();
      this.physicalRowAddresses = filters.physicalRowAddresses;
      this.rowIdAllowlist = filters.rowIdAllowlist;
      this.rowIdBlocklist = filters.rowIdBlocklist;
      this.indexSegments = options.getIndexSegments();
      this.batchSize = options.getBatchSize();
      this.batchSizeBytes = options.getBatchSizeBytes();
      this.ioBufferSize = options.getIoBufferSize();
      this.columns = options.getColumns();
      this.filter = options.getFilter();
      this.substraitFilter = options.getSubstraitFilter();
      this.limit = options.getLimit();
      this.offset = options.getOffset();
      this.nearest = options.getNearest();
      this.fullTextQuery = options.getFullTextQuery();
      this.fullTextIndexName = options.getFullTextIndexName();
      this.prefilter = options.isPrefilter();
      this.withRowId = options.isWithRowId();
      this.withRowAddress = options.isWithRowAddress();
      this.batchReadahead = options.batchReadahead;
      this.fragmentReadahead = options.getFragmentReadahead();
      this.scanInOrder = options.isScanInOrder();
      this.lateMaterialization = options.getLateMaterialization();
      this.columnOrderings = options.getColumnOrderings();
      this.useScalarIndex = options.isUseScalarIndex();
      this.scalarIndexPolicy = options.getScalarIndexPolicy();
      this.searchIndexPolicy = options.getSearchIndexPolicy();
      this.ignoredScalarIndices = options.getIgnoredScalarIndices();
      this.orderedIndex = options.getOrderedIndex();
      this.fastSearch = options.isFastSearch();
      this.substraitAggregate = options.getSubstraitAggregate();
      this.collectStats = options.isCollectStats();
      this.includeDeletedRows = options.isIncludeDeletedRows();
      this.strictBatchSize = options.isStrictBatchSize();
      this.disableScoringAutoprojection = options.isDisableScoringAutoprojection();
    }

    /**
     * Set the fragment ids.
     *
     * @param fragmentIds the id of the fragments to scan
     * @return Builder instance for method chaining.
     */
    public Builder fragmentIds(List<Integer> fragmentIds) {
      this.fragmentIds = Optional.of(fragmentIds);
      return this;
    }

    /**
     * Restrict the scan to physical row slices within fragments.
     *
     * <p>Each slice is interpreted against the dataset snapshot used to create the scanner. When
     * {@link #fragmentIds(List)} is also set, both restrictions are applied. Slice order is not an
     * output ordering contract; results follow the scanner's fragment and physical-row order.
     * Fragment slices require V2 storage; legacy V1 storage throws {@link
     * UnsupportedOperationException} when the scan is executed. Fragment slices currently cannot be
     * combined with nearest-neighbor or full-text search.
     *
     * @param fragmentSlices physical fragment slices to scan
     * @return Builder instance for method chaining.
     */
    public Builder fragmentSlices(List<FragmentSlice> fragmentSlices) {
      this.fragmentSlices = Optional.of(fragmentSlices);
      return this;
    }

    /**
     * Restrict the scan to an arbitrary set of physical row addresses serialized in the {@code
     * RowAddrTreeMap} binary format (little-endian).
     *
     * <p>Addresses are always interpreted as physical {@code (fragment_id, row_offset)} pairs,
     * including on datasets with stable row IDs. During scan planning, the set is intersected with
     * {@link #fragmentIds(List)}, deletion vectors, and any scalar-index result. Results follow the
     * scanner's fragment and physical-row order.
     *
     * <p>Cannot be combined with {@link #fragmentSlices(List)}. Requires V2 storage and cannot be
     * combined with nearest-neighbor, full-text, or MinHash search.
     *
     * @param physicalRowAddresses serialized {@code RowAddrTreeMap} bytes (must not be null)
     * @return Builder instance for method chaining.
     */
    public Builder physicalRowAddresses(byte[] physicalRowAddresses) {
      Preconditions.checkNotNull(physicalRowAddresses, "physicalRowAddresses must not be null");
      this.physicalRowAddresses = physicalRowAddresses.clone();
      return this;
    }

    /**
     * Keep only rows whose {@code _rowid} is in the serialized set. An empty set selects no rows.
     * Read the IDs from the same dataset snapshot. With stable IDs enabled, {@code _rowid} can
     * differ from {@code _rowaddr}. The mask intersects with physical selection and filters before
     * aggregation. Plain scans with a row ID mask require V2 storage and cannot require full scalar
     * index coverage.
     *
     * <p>For split scans, copy these options to every worker with {@link
     * Builder#Builder(ScanOptions)}. Splits contain only physical slices. A {@link
     * #rowIdBlocklist(byte[])} takes precedence.
     *
     * @param rowIdAllowlist bytes from {@link LanceScanner#serializeRowIds(long[])}
     * @return this builder
     */
    public Builder rowIdAllowlist(byte[] rowIdAllowlist) {
      Preconditions.checkNotNull(rowIdAllowlist, "rowIdAllowlist must not be null");
      this.rowIdAllowlist = rowIdAllowlist.clone();
      return this;
    }

    /**
     * Exclude rows whose {@code _rowid} is in the serialized set, even if they also appear in the
     * {@link #rowIdAllowlist(byte[])}. Without an allowlist, all other eligible rows are kept. An
     * empty blocklist excludes no rows. The same storage and index restrictions apply to both
     * lists. Apply the same blocklist on each split worker.
     *
     * @param rowIdBlocklist bytes from {@link LanceScanner#serializeRowIds(long[])}
     * @return this builder
     */
    public Builder rowIdBlocklist(byte[] rowIdBlocklist) {
      Preconditions.checkNotNull(rowIdBlocklist, "rowIdBlocklist must not be null");
      this.rowIdBlocklist = rowIdBlocklist.clone();
      return this;
    }

    /**
     * Restrict vector search to the specified index segment UUIDs from a single logical index.
     *
     * <p>By default, no segment restriction is applied. The engine rejects empty lists, unknown
     * segments, and use without a nearest-neighbor query. When {@link #fragmentIds(List)} is also
     * set, selected fragments outside these segments are searched with flat KNN; otherwise,
     * fragments outside the selected segments are excluded.
     *
     * <pre>{@code
     * ScanOptions options = new ScanOptions.Builder()
     *     .nearest(query)
     *     .indexSegments(List.of(segment.uuid()))
     *     .build();
     * }</pre>
     *
     * @param indexSegments the index segment UUIDs to use
     * @return Builder instance for method chaining.
     */
    public Builder indexSegments(List<UUID> indexSegments) {
      this.indexSegments = Optional.of(indexSegments);
      return this;
    }

    /**
     * Set the batch size.
     *
     * @param batchSize Maximum row number of each returned ArrowRecordBatch.
     * @return Builder instance for method chaining.
     */
    public Builder batchSize(long batchSize) {
      this.batchSize = Optional.of(batchSize);
      return this;
    }

    /**
     * Set the approximate target size of each returned Arrow record batch in bytes.
     *
     * <p>If {@link #batchSize(long)} is also set, the limit reached first determines the batch
     * size. This option cannot be combined with {@link #strictBatchSize(boolean)}.
     *
     * @param batchSizeBytes target batch size in bytes; must be greater than zero.
     * @return Builder instance for method chaining.
     */
    public Builder batchSizeBytes(long batchSizeBytes) {
      this.batchSizeBytes = Optional.of(batchSizeBytes);
      return this;
    }

    /**
     * Set the amount of memory reserved for buffering storage I/O.
     *
     * <p>This controls scanner backpressure but is not a hard upper bound on total scanner memory.
     * It currently applies only to v2 files.
     *
     * @param ioBufferSize I/O buffer size in bytes; must be greater than zero.
     * @return Builder instance for method chaining.
     */
    public Builder ioBufferSize(long ioBufferSize) {
      this.ioBufferSize = Optional.of(ioBufferSize);
      return this;
    }

    /**
     * Set the columns.
     *
     * @param columns Projected columns.
     * @return Builder instance for method chaining.
     */
    public Builder columns(List<String> columns) {
      this.columns = Optional.of(columns);
      return this;
    }

    /**
     * Set the filter.
     *
     * @param filter Filter expression.
     * @return Builder instance for method chaining.
     */
    public Builder filter(String filter) {
      this.filter = Optional.of(filter);
      return this;
    }

    /**
     * Set the substrait filter.
     *
     * @param substraitFilter Substrait filter expression.
     * @return Builder instance for method chaining.
     */
    public Builder substraitFilter(ByteBuffer substraitFilter) {
      this.substraitFilter = Optional.of(substraitFilter);
      return this;
    }

    /**
     * Set the limit.
     *
     * @param limit Maximum number of rows to return.
     * @return Builder instance for method chaining.
     */
    public Builder limit(long limit) {
      this.limit = Optional.of(limit);
      return this;
    }

    /**
     * Set the offset.
     *
     * @param offset Number of rows to skip before returning results.
     * @return Builder instance for method chaining.
     */
    public Builder offset(long offset) {
      this.offset = Optional.of(offset);
      return this;
    }

    /**
     * Set the nearest neighbor query.
     *
     * @param nearest The nearest neighbor query.
     * @return Builder instance for method chaining.
     */
    public Builder nearest(Query nearest) {
      this.nearest = Optional.of(nearest);
      return this;
    }

    /**
     * Set the full text search query.
     *
     * @param fullTextQuery full text search query definition.
     * @return Builder instance for method chaining.
     */
    public Builder fullTextQuery(FullTextQuery fullTextQuery) {
      return fullTextQuery(fullTextQuery, FtsQueryOptions.builder().build());
    }

    /**
     * Sets the full-text query and its logical index selection together. Calling the one-argument
     * overload clears a previous index selection.
     *
     * <pre>{@code
     * builder.fullTextQuery(query, FtsQueryOptions.builder().indexName("text_raw").build());
     * }</pre>
     *
     * @param fullTextQuery full-text query definition
     * @param options index selection options; must not be null
     * @return this builder
     */
    public Builder fullTextQuery(FullTextQuery fullTextQuery, FtsQueryOptions options) {
      Preconditions.checkNotNull(options, "options must not be null");
      this.fullTextQuery = Optional.ofNullable(fullTextQuery);
      this.fullTextIndexName = options.getIndexName();
      return this;
    }

    /**
     * Set whether to prefilter during nearest neighbor search.
     *
     * @param prefilter true to apply prefilter, false otherwise.
     * @return Builder instance for method chaining.
     */
    public Builder prefilter(boolean prefilter) {
      this.prefilter = prefilter;
      return this;
    }

    /**
     * Set whether to include the row ID.
     *
     * @param withRowId true to include row ID, false otherwise.
     * @return Builder instance for method chaining.
     */
    public Builder withRowId(boolean withRowId) {
      this.withRowId = withRowId;
      return this;
    }

    /**
     * Set whether to include the row addr.
     *
     * @param withRowAddress true to include row ID, false otherwise.
     * @return Builder instance for method chaining.
     */
    public Builder withRowAddress(boolean withRowAddress) {
      this.withRowAddress = withRowAddress;
      return this;
    }

    /**
     * Set the batch readahead.
     *
     * @param batchReadahead Number of batches to read ahead.
     * @return Builder instance for method chaining.
     */
    public Builder batchReadahead(int batchReadahead) {
      this.batchReadahead = Optional.of(batchReadahead);
      return this;
    }

    /**
     * Set the number of fragments to read ahead concurrently.
     *
     * @param fragmentReadahead number of fragments to read ahead; must be greater than zero.
     * @return Builder instance for method chaining.
     */
    public Builder fragmentReadahead(int fragmentReadahead) {
      this.fragmentReadahead = Optional.of(fragmentReadahead);
      return this;
    }

    /**
     * Set whether batches are returned in fragment and batch order.
     *
     * <p>Disabling ordering can increase scan concurrency at the cost of additional memory. This
     * option is ignored for v2 files, which always scan in order. It is also ignored when a column
     * ordering or nearest-neighbor query is configured; the query determines the result order.
     *
     * @param scanInOrder true to preserve scan order, false to return ready batches immediately.
     * @return Builder instance for method chaining.
     */
    public Builder scanInOrder(boolean scanInOrder) {
      this.scanInOrder = scanInOrder;
      return this;
    }

    /**
     * Set when projected columns that are not used by the filter should be materialized.
     *
     * <p>This option only affects regular scans. Vector search and full-text search always use late
     * materialization.
     *
     * @param lateMaterialization materialization policy.
     * @return Builder instance for method chaining.
     */
    public Builder lateMaterialization(MaterializationStyle lateMaterialization) {
      this.lateMaterialization = Optional.of(lateMaterialization);
      return this;
    }

    public Builder setColumnOrderings(List<ColumnOrdering> columnOrderings) {
      this.columnOrderings = Optional.of(columnOrderings);
      return this;
    }

    /**
     * Set whether to use scalar indices for the scan.
     *
     * <p>Scans will use scalar indices, when available, to optimize queries with filters. However,
     * in some corner cases, scalar indices may make performance worse. This parameter allows users
     * to disable scalar indices in these cases.
     *
     * @param useScalarIndex true to use scalar indices, false otherwise. Default is true.
     * @return Builder instance for method chaining.
     */
    public Builder useScalarIndex(boolean useScalarIndex) {
      this.useScalarIndex = useScalarIndex;
      return this;
    }

    /**
     * Set the scalar index coverage policy. The default is {@link ScalarIndexPolicy#AUTO}.
     *
     * <p>For example, {@code filter("id = 42").scalarIndexPolicy(ScalarIndexPolicy.REQUIRE_FULL)}
     * fails planning if any selected fragment needs a fallback scan, recheck or overlay replay.
     * Fetching matching rows can still be expensive. Requires an ordinary filtered V2 scan with
     * scalar indices enabled. Searches, ordering, row masks, fragment slices, deleted-row inclusion
     * and fast search are incompatible with this mode.
     */
    public Builder scalarIndexPolicy(ScalarIndexPolicy policy) {
      this.scalarIndexPolicy =
          Preconditions.checkNotNull(policy, "scalarIndexPolicy cannot be null");
      return this;
    }

    /**
     * Set the vector and full-text index coverage policy. The default is {@link
     * SearchIndexPolicy#AUTO}.
     *
     * <p>{@link SearchIndexPolicy#REQUIRE_FULL} fails planning if any selected fragment is
     * unindexed or stale index rows need replay. It does not make approximate vector search exact.
     * Full-text statistics and vocabulary expansion use only the selected index domain, which can
     * change full-text {@code _score} values and ranking relative to AUTO and its corpus-aware
     * statistics. Do not reuse score thresholds or cached rankings across the two policies. Fast
     * search, pagination, query filters, deleted-row inclusion and vector search with index use
     * disabled are incompatible with this mode.
     */
    public Builder searchIndexPolicy(SearchIndexPolicy policy) {
      this.searchIndexPolicy =
          Preconditions.checkNotNull(policy, "searchIndexPolicy cannot be null");
      return this;
    }

    /**
     * Ignore named scalar indices from expression-filter planning and ordered reads.
     *
     * <p>Other scalar indices remain eligible, and the original filter is still evaluated for rows
     * selected by the remaining scan plan. Names that do not identify an available scalar index
     * have no effect. This option is ignored when {@link #useScalarIndex(boolean)} is false.
     * Inverted index names are also honored for expression filters such as {@code contains_tokens},
     * which fall back to evaluating the function without that index. This does not control vector
     * index segments or explicit full-text search queries.
     *
     * <p>An ignored index never serves an ordered read for {@link #setColumnOrderings(List)}. See
     * {@link #orderedIndex(OrderedIndexMode)}.
     *
     * <p>With {@link #fastSearch(boolean)}, only a filter plan that still uses an index skips
     * unindexed fragments. If ignoring indices removes every index query, the scan falls back to
     * evaluating the filter over all selected fragments, potentially returning more matching rows.
     * Explicit fragment selections still apply; use them to preserve a caller-defined scan scope.
     *
     * <pre>{@code
     * ScanOptions options = new ScanOptions.Builder()
     *     .filter("id = 42")
     *     .ignoredScalarIndices(Collections.singletonList("id_zonemap"))
     *     .build();
     * }</pre>
     *
     * @param indexNames logical scalar index names to ignore.
     * @return Builder instance for method chaining.
     */
    public Builder ignoredScalarIndices(List<String> indexNames) {
      this.ignoredScalarIndices = Optional.of(indexNames);
      return this;
    }

    /**
     * Set whether a B-tree index may be read in key order to serve the column orderings.
     *
     * <p>With {@link OrderedIndexMode#AUTO}, the default, a scan with a limit that orders by one
     * column with a B-tree index reads that index in key order and stops after {@code offset +
     * limit} live rows, instead of sorting every row. This applies when the scan has no filter or a
     * filter that the same index answers exactly. An index named in {@link
     * #ignoredScalarIndices(List)} never serves the read. {@link OrderedIndexMode#OFF} always
     * sorts. {@link OrderedIndexMode#REQUIRED} plans as {@code AUTO} does, but when the scan cannot
     * serve the column orderings from an index, it throws {@link IllegalArgumentException} instead
     * of sorting. The message says why, for example that the scan has no limit. A scan without
     * column orderings is not affected. Other uses of scalar indices are not affected.
     *
     * @param orderedIndex the ordered index mode. Default is {@link OrderedIndexMode#AUTO}.
     * @return Builder instance for method chaining.
     */
    public Builder orderedIndex(OrderedIndexMode orderedIndex) {
      this.orderedIndex = Preconditions.checkNotNull(orderedIndex, "orderedIndex cannot be null");
      return this;
    }

    /**
     * Set whether to only search indexed fragments.
     *
     * <p>This is a weak-consistency mode for vector search, full text search, and scalar-indexed
     * filters. It can reduce latency by skipping recently appended fragments that are not covered
     * by the relevant index.
     *
     * <p>For scalar expression filters, this applies only when the filter plan uses an index. If no
     * index query remains, including after {@link #ignoredScalarIndices(List)}, the scan falls back
     * to all selected fragments while retaining the original filter.
     *
     * @param fastSearch true to skip unindexed fragments, false otherwise. Default is false.
     * @return Builder instance for method chaining.
     */
    public Builder fastSearch(boolean fastSearch) {
      this.fastSearch = fastSearch;
      return this;
    }

    /**
     * Set a Substrait plan rooted at an aggregate. The scanner supplies the rows, so omit the
     * aggregate input or read the scanned table without filtering or remapping fields. Apply WHERE
     * with {@link #filter(String)}. Filters on individual measures stay in the plan.
     *
     * @param substraitAggregate direct buffer containing the serialized plan
     * @return Builder instance for method chaining.
     */
    public Builder substraitAggregate(ByteBuffer substraitAggregate) {
      this.substraitAggregate = Optional.of(substraitAggregate);
      return this;
    }

    /**
     * Enable or disable scan execution statistics collection.
     *
     * <p>When enabled, the native scanner will collect statistics (see {@link ScanStats}) for the
     * scan and make them available via {@link LanceScanner#getStats()} after the scan stream is
     * fully consumed and closed.
     *
     * <p>Default is false.
     */
    public Builder collectStats(boolean collectStats) {
      this.collectStats = collectStats;
      return this;
    }

    /**
     * Set whether to include deleted rows in scan results. Default is false.
     *
     * @param includeDeletedRows whether to include deleted rows
     * @return Builder instance for method chaining.
     */
    public Builder includeDeletedRows(boolean includeDeletedRows) {
      this.includeDeletedRows = includeDeletedRows;
      return this;
    }

    /**
     * Set whether to enforce strict batch sizing. Default is false.
     *
     * @param strictBatchSize whether to enforce strict batch sizing
     * @return Builder instance for method chaining.
     */
    public Builder strictBatchSize(boolean strictBatchSize) {
      this.strictBatchSize = strictBatchSize;
      return this;
    }

    /**
     * Set whether to disable scoring column autoprojection. Default is false.
     *
     * @param disableScoringAutoprojection whether to disable autoprojection
     * @return Builder instance for method chaining.
     */
    public Builder disableScoringAutoprojection(boolean disableScoringAutoprojection) {
      this.disableScoringAutoprojection = disableScoringAutoprojection;
      return this;
    }

    /**
     * Build the LanceScanOptions instance.
     *
     * @return LanceScanOptions instance with the specified parameters.
     */
    public ScanOptions build() {
      if (fragmentSlices.isPresent() && physicalRowAddresses != null) {
        throw new IllegalArgumentException(
            "Cannot set both fragmentSlices and physicalRowAddresses");
      }
      return new ScanOptions(
          fragmentIds,
          fragmentSlices,
          new RowFilters(physicalRowAddresses, rowIdAllowlist, rowIdBlocklist),
          indexSegments,
          batchSize,
          batchSizeBytes,
          ioBufferSize,
          columns,
          filter,
          substraitFilter,
          limit,
          offset,
          nearest,
          fullTextQuery,
          fullTextIndexName,
          prefilter,
          withRowId,
          withRowAddress,
          batchReadahead,
          fragmentReadahead,
          scanInOrder,
          lateMaterialization,
          columnOrderings,
          useScalarIndex,
          scalarIndexPolicy,
          searchIndexPolicy,
          ignoredScalarIndices,
          orderedIndex,
          substraitAggregate,
          collectStats,
          fastSearch,
          includeDeletedRows,
          strictBatchSize,
          disableScoringAutoprojection);
    }
  }
}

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
package org.lance.index;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * High-level description of an index, aggregating metadata across all segments.
 *
 * <p>This mirrors the Rust {@code IndexDescription} trait and is returned from {@code
 * Dataset.describeIndices} and {@code Dataset.describeIndexSummaries}.
 */
public final class IndexDescription {

  private final String name;
  private final List<Integer> fieldIds;
  private final String typeUrl;
  private final String indexType;
  private final long rowsIndexed;
  private final List<Index> metadata;
  private final String detailsJson;
  private final Long totalSizeBytes;
  private final IndexFragmentCoverage fragmentCoverage;
  private final Integer columnGroupId;
  private final byte[] contentDigest;

  public IndexDescription(
      String name,
      List<Integer> fieldIds,
      String typeUrl,
      String indexType,
      long rowsIndexed,
      List<Index> metadata,
      String detailsJson) {
    this(name, fieldIds, typeUrl, indexType, rowsIndexed, metadata, detailsJson, null, null);
  }

  public IndexDescription(
      String name,
      List<Integer> fieldIds,
      String typeUrl,
      String indexType,
      long rowsIndexed,
      List<Index> metadata,
      String detailsJson,
      Long totalSizeBytes) {
    this(
        name,
        fieldIds,
        typeUrl,
        indexType,
        rowsIndexed,
        metadata,
        detailsJson,
        totalSizeBytes,
        null);
  }

  public IndexDescription(
      String name,
      List<Integer> fieldIds,
      String typeUrl,
      String indexType,
      long rowsIndexed,
      List<Index> metadata,
      String detailsJson,
      Long totalSizeBytes,
      IndexFragmentCoverage fragmentCoverage) {
    this(
        name,
        fieldIds,
        typeUrl,
        indexType,
        rowsIndexed,
        metadata,
        detailsJson,
        totalSizeBytes,
        fragmentCoverage,
        null,
        null);
  }

  public IndexDescription(
      String name,
      List<Integer> fieldIds,
      String typeUrl,
      String indexType,
      long rowsIndexed,
      List<Index> metadata,
      String detailsJson,
      Long totalSizeBytes,
      IndexFragmentCoverage fragmentCoverage,
      Integer columnGroupId,
      byte[] contentDigest) {
    this.name = Objects.requireNonNull(name, "name must not be null");
    this.fieldIds = Objects.requireNonNull(fieldIds, "fieldIds must not be null");
    this.typeUrl = Objects.requireNonNull(typeUrl, "typeUrl must not be null");
    this.indexType = Objects.requireNonNull(indexType, "indexType must not be null");
    this.rowsIndexed = rowsIndexed;
    this.metadata = Objects.requireNonNull(metadata, "metadata must not be null");
    this.detailsJson = detailsJson;
    this.totalSizeBytes = totalSizeBytes;
    this.fragmentCoverage = fragmentCoverage;
    this.columnGroupId = columnGroupId;
    this.contentDigest = contentDigest == null ? null : contentDigest.clone();
  }

  /** The logical name of the index. */
  public String getName() {
    return name;
  }

  /** Field ids that this index is built on. */
  public List<Integer> getFieldIds() {
    return fieldIds;
  }

  /** Underlying protobuf type URL for the index details. */
  public String getTypeUrl() {
    return typeUrl;
  }

  /** Human-readable index type identifier (e.g. BTREE, INVERTED, IVF_PQ). */
  public String getIndexType() {
    return indexType;
  }

  /** Approximate number of rows covered by this index. */
  public long getRowsIndexed() {
    return rowsIndexed;
  }

  /**
   * Per-segment metadata objects for this index.
   *
   * <p>Each entry corresponds to a single {@link Index} segment in the manifest. The list is empty
   * for descriptions returned by {@code Dataset.describeIndexSummaries}.
   */
  public List<Index> getMetadata() {
    return metadata;
  }

  /**
   * Physical index segments for this logical index.
   *
   * <p>This is an alias for {@link #getMetadata()} with a less ambiguous name.
   */
  public List<Index> getSegments() {
    return metadata;
  }

  /**
   * JSON representation of index-specific details.
   *
   * <p>The exact structure depends on the index implementation. System indices return {@code {}}.
   */
  public String getDetailsJson() {
    return detailsJson;
  }

  /**
   * Total size of all files across all physical index segments.
   *
   * <p>The size is unavailable if any segment predates index file size tracking.
   *
   * @return the logical index size in bytes, or empty if unavailable
   */
  public Optional<Long> getTotalSizeBytes() {
    return Optional.ofNullable(totalSizeBytes);
  }

  /**
   * Aggregate fragment coverage for this logical index.
   *
   * <p>Counts and the bitmap-size estimate describe the fragment bitmaps exposed for the current
   * query view. Those bitmaps may be derived and need not match the original manifest entries or
   * physical provenance.
   *
   * @return coverage counts and bitmap size, or empty when fragment coverage is unknown or not
   *     applicable, including for system indexes and externally maintained indices that use an
   *     empty bitmap for coverage stored in their payload, or when the index plugin needed to
   *     interpret the segment metadata is unavailable
   */
  public Optional<IndexFragmentCoverage> getFragmentCoverage() {
    return Optional.ofNullable(fragmentCoverage);
  }

  /**
   * Owning column group shared by every segment, as unsigned int bits; empty for root/global
   * indices and for a logical index whose segments disagree on ownership or when segment metadata
   * was omitted (summary-only descriptions).
   */
  public Optional<Integer> getColumnGroupId() {
    return Optional.ofNullable(columnGroupId);
  }

  /**
   * Content digest shared by every segment (BLAKE3-256, 32 bytes), when all segments record the
   * same digest; empty for digest-less segments, disagreeing segments, or summary-only
   * descriptions. Per-segment digests are available from {@link Index#contentDigest()}.
   */
  public Optional<byte[]> getContentDigest() {
    return Optional.ofNullable(contentDigest).map(byte[]::clone);
  }
}

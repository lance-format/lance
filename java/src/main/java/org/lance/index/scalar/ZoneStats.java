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
package org.lance.index.scalar;

import java.io.Serializable;
import java.util.UUID;

/**
 * Per-zone statistics from a zonemap index.
 *
 * <p>Each zone covers a contiguous range of row offsets within a single fragment. The min/max
 * values are represented as {@link Comparable} objects (Long, Double, String, etc.) matching the
 * column's data type. Columns whose type has no such representation yield no {@code ZoneStats} at
 * all, so a null min or max always means the zone has no comparable value: every value is null or,
 * for a floating-point column, every non-null value is NaN.
 *
 * <p>String min/max values follow Arrow's UTF-8 byte ordering, which is not the same as {@link
 * String#compareTo(String)}: that method compares UTF-16 code units and orders some supplementary
 * characters differently.
 *
 * <p>A zone never spans fragment boundaries: if a fragment has more rows than the zone size,
 * multiple zones are created within that fragment.
 *
 * <p>This class is populated from the Rust {@code ZoneMapStatistics} via JNI. See {@code
 * lance-index/src/scalar/zonemap.rs} for the on-disk format.
 */
public class ZoneStats implements Serializable {
  private static final long serialVersionUID = 1L;

  private final int fragmentId;
  private final long zoneStart;
  private final long zoneLength;
  private final Comparable<?> min;
  private final Comparable<?> max;
  private final long nullCount;
  private final long nanCount;
  private final String indexName;
  private final UUID segmentUuid;
  private final boolean current;

  /**
   * Constructs a zone read from an index segment.
   *
   * @param fragmentId the fragment this zone belongs to
   * @param zoneStart the starting row offset within the fragment
   * @param zoneLength the span of row offsets (last_offset - first_offset + 1); may differ from
   *     physical row count if rows have been deleted
   * @param min the minimum value in the zone, or null if the zone has no comparable value
   * @param max the maximum value in the zone, or null if the zone has no comparable value
   * @param nullCount the number of null values in the zone
   * @param nanCount the number of NaN values in the zone; see {@link #getNanCount()}
   * @param indexName the name of the zonemap index the zone was read from
   * @param segmentUuid the UUID of the index segment the zone was read from
   * @param current whether the zone still describes the data; see {@link #isCurrent()}
   */
  public ZoneStats(
      int fragmentId,
      long zoneStart,
      long zoneLength,
      Comparable<?> min,
      Comparable<?> max,
      long nullCount,
      long nanCount,
      String indexName,
      UUID segmentUuid,
      boolean current) {
    this.fragmentId = fragmentId;
    this.zoneStart = zoneStart;
    this.zoneLength = zoneLength;
    this.min = min;
    this.max = max;
    this.nullCount = nullCount;
    this.nanCount = nanCount;
    this.indexName = indexName;
    this.segmentUuid = segmentUuid;
    this.current = current;
  }

  /**
   * Constructs a new ZoneStats instance.
   *
   * @param fragmentId the fragment this zone belongs to
   * @param zoneStart the starting row offset within the fragment
   * @param zoneLength the span of row offsets (last_offset - first_offset + 1); may differ from
   *     physical row count if rows have been deleted
   * @param min the minimum value in the zone, or null if the zone has no comparable value
   * @param max the maximum value in the zone, or null if the zone has no comparable value
   * @param nullCount the number of null values in the zone
   * @param nanCount the number of NaN values in the zone; see {@link #getNanCount()}
   */
  public ZoneStats(
      int fragmentId,
      long zoneStart,
      long zoneLength,
      Comparable<?> min,
      Comparable<?> max,
      long nullCount,
      long nanCount) {
    this(fragmentId, zoneStart, zoneLength, min, max, nullCount, nanCount, null, null, false);
  }

  /** Constructs a zone with no NaN values; see {@link #getNanCount()}. */
  public ZoneStats(
      int fragmentId,
      long zoneStart,
      long zoneLength,
      Comparable<?> min,
      Comparable<?> max,
      long nullCount) {
    this(fragmentId, zoneStart, zoneLength, min, max, nullCount, 0);
  }

  /** Returns the fragment ID this zone belongs to. */
  public int getFragmentId() {
    return fragmentId;
  }

  /** Returns the starting row offset within the fragment. */
  public long getZoneStart() {
    return zoneStart;
  }

  /**
   * Returns the span of row offsets covered by this zone.
   *
   * <p>This is (last_row_offset - first_row_offset + 1), not the count of physical rows. Deletions
   * may create gaps within the span.
   */
  public long getZoneLength() {
    return zoneLength;
  }

  /**
   * Returns the minimum value in the zone.
   *
   * @return the min value, or null if the zone has no comparable value: every value is null, or
   *     every non-null value is NaN; {@link #getNullCount()} and {@link #getNanCount()} tell the
   *     two apart
   */
  public Comparable<?> getMin() {
    return min;
  }

  /**
   * Returns the maximum value in the zone.
   *
   * @return the max value, or null if the zone has no comparable value: every value is null, or
   *     every non-null value is NaN; {@link #getNullCount()} and {@link #getNanCount()} tell the
   *     two apart
   */
  public Comparable<?> getMax() {
    return max;
  }

  /** Returns the number of null values in the zone. */
  public long getNullCount() {
    return nullCount;
  }

  /**
   * Returns the number of NaN values in the zone. Always 0 for non-floating-point columns.
   *
   * <p>Indexes written at zone map version 1 or later keep NaN out of {@link #getMin()} and {@link
   * #getMax()}, so this count is the only trace of a NaN in the zone. A predicate that orders NaN
   * relative to other values (Spark, for example, treats NaN as greater than any other value) must
   * keep a zone with a positive NaN count regardless of its bounds. Older indexes also mark such a
   * zone with a NaN max.
   */
  public long getNanCount() {
    return nanCount;
  }

  /**
   * Returns the name of the zonemap index this zone was read from.
   *
   * @return the index name, or null if the zone was not read from an index
   */
  public String getIndexName() {
    return indexName;
  }

  /**
   * Returns the UUID of the index segment this zone was read from.
   *
   * @return the segment UUID, or null if the zone was not read from an index
   */
  public UUID getSegmentUuid() {
    return segmentUuid;
  }

  /**
   * Returns whether the bounds still hold in the dataset version the zone was read from: its
   * fragment is in the dataset, its segment covers the fragment, and no data overlay committed
   * after the segment was built changed the column in the fragment. Pruning on a zone that is not
   * current can skip matching rows.
   *
   * <p>All zones of a fragment in the same segment are current or none is, so dropping the others
   * never leaves a fragment partly described. Deleted rows do not matter here: the bounds hold for
   * the remaining rows, but the null and NaN counts can include deleted ones.
   *
   * @return true if the zone can be used for pruning; false if it cannot, or if the zone was not
   *     read from an index
   */
  public boolean isCurrent() {
    return current;
  }

  @Override
  public String toString() {
    return String.format(
        "ZoneStats{fragmentId=%d, zoneStart=%d, zoneLength=%d,"
            + " min=%s, max=%s, nullCount=%d, nanCount=%d, indexName=%s, segmentUuid=%s,"
            + " current=%b}",
        fragmentId,
        zoneStart,
        zoneLength,
        min,
        max,
        nullCount,
        nanCount,
        indexName,
        segmentUuid,
        current);
  }
}

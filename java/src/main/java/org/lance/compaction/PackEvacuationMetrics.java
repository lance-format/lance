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
package org.lance.compaction;

import com.google.common.base.MoreObjects;

import java.io.Serializable;
import java.util.Objects;

/**
 * Payload accounting for a committed {@link org.lance.Dataset#evacuateBlobPacks} operation.
 *
 * <p>File metadata is excluded from byte counters.
 */
public class PackEvacuationMetrics implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long fragmentsRewritten;
  private final long objectsEvacuated;
  private final long liveBytesRewritten;
  private final long estimatedBytesReclaimed;
  private final long packsWritten;

  /**
   * Creates a metrics instance with the recorded evacuation counts and byte totals.
   *
   * @param fragmentsRewritten distinct fragments with replacement files
   * @param objectsEvacuated distinct source objects selected, including fully dead objects
   * @param liveBytesRewritten relocated pack bytes after coalescing shared ranges, excluding Inline
   *     values
   * @param estimatedBytesReclaimed source bytes minus copied bytes, assuming all old references
   *     expire
   * @param packsWritten new independently addressed payload objects
   */
  public PackEvacuationMetrics(
      long fragmentsRewritten,
      long objectsEvacuated,
      long liveBytesRewritten,
      long estimatedBytesReclaimed,
      long packsWritten) {
    this.fragmentsRewritten = fragmentsRewritten;
    this.objectsEvacuated = objectsEvacuated;
    this.liveBytesRewritten = liveBytesRewritten;
    this.estimatedBytesReclaimed = estimatedBytesReclaimed;
    this.packsWritten = packsWritten;
  }

  /** Returns distinct fragments with replacement files. */
  public long getFragmentsRewritten() {
    return fragmentsRewritten;
  }

  /** Returns distinct source objects selected, including fully dead objects. */
  public long getObjectsEvacuated() {
    return objectsEvacuated;
  }

  /** Returns relocated pack bytes after coalescing shared ranges, excluding Inline values. */
  public long getLiveBytesRewritten() {
    return liveBytesRewritten;
  }

  /** Returns source bytes minus copied bytes, assuming all old references expire. */
  public long getEstimatedBytesReclaimed() {
    return estimatedBytesReclaimed;
  }

  /** Returns the number of new independently addressed payload objects written. */
  public long getPacksWritten() {
    return packsWritten;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (!(o instanceof PackEvacuationMetrics)) {
      return false;
    }
    PackEvacuationMetrics that = (PackEvacuationMetrics) o;
    return fragmentsRewritten == that.fragmentsRewritten
        && objectsEvacuated == that.objectsEvacuated
        && liveBytesRewritten == that.liveBytesRewritten
        && estimatedBytesReclaimed == that.estimatedBytesReclaimed
        && packsWritten == that.packsWritten;
  }

  @Override
  public int hashCode() {
    return Objects.hash(
        fragmentsRewritten,
        objectsEvacuated,
        liveBytesRewritten,
        estimatedBytesReclaimed,
        packsWritten);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("fragmentsRewritten", fragmentsRewritten)
        .add("objectsEvacuated", objectsEvacuated)
        .add("liveBytesRewritten", liveBytesRewritten)
        .add("estimatedBytesReclaimed", estimatedBytesReclaimed)
        .add("packsWritten", packsWritten)
        .toString();
  }
}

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
import com.google.common.base.Preconditions;

import javax.annotation.Nullable;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A caller-chosen set of fragments allowed to compact together, and only together. A group is a
 * boundary, not an order to rewrite every member: Lance applies its ordinary compaction rules
 * inside the group and leaves the rest untouched. See {@link
 * Compaction#planCompactionGroups(org.lance.Dataset, List, CompactionOptions)}.
 */
public final class CompactionGroup {
  private final List<Integer> fragmentIds;
  @Nullable private final Long outputClusteringId;
  private final Map<String, String> outputMetadata;

  /**
   * @param fragmentIds the ids of the group's fragments, in unsigned ascending order
   */
  public CompactionGroup(List<Integer> fragmentIds) {
    this(fragmentIds, null, Map.of());
  }

  private CompactionGroup(
      List<Integer> fragmentIds,
      @Nullable Long outputClusteringId,
      Map<String, String> outputMetadata) {
    Preconditions.checkNotNull(fragmentIds, "fragmentIds must not be null");
    for (Integer id : fragmentIds) {
      Preconditions.checkNotNull(id, "fragmentIds must not contain null");
    }
    this.fragmentIds = Collections.unmodifiableList(new ArrayList<>(fragmentIds));
    this.outputClusteringId = outputClusteringId;
    this.outputMetadata = Map.copyOf(outputMetadata);
  }

  /**
   * Creates a group whose newly written fragments carry the supplied metadata.
   *
   * <pre>{@code
   * CompactionGroup group = new CompactionGroup(List.of(0, 2))
   *     .withOutputProperties(null, Map.of("example.region", "west"));
   * }</pre>
   *
   * @param clusteringId a nonzero unsigned 32-bit id of an existing clustering definition, or null
   *     for no definition
   * @param metadata arbitrary metadata for each output fragment, independent of the definition
   * @return a new group carrying the output properties
   */
  public CompactionGroup withOutputProperties(
      @Nullable Long clusteringId, Map<String, String> metadata) {
    return new CompactionGroup(fragmentIds, clusteringId, metadata);
  }

  /** The ids of the group's fragments, in unsigned ascending order. */
  public List<Integer> getFragmentIds() {
    return fragmentIds;
  }

  /** The clustering definition to attach to each output fragment, or null for none. */
  @Nullable
  public Long getOutputClusteringId() {
    return outputClusteringId;
  }

  /** The metadata to attach to each output fragment. */
  public Map<String, String> getOutputMetadata() {
    return outputMetadata;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (o == null || getClass() != o.getClass()) {
      return false;
    }
    CompactionGroup group = (CompactionGroup) o;
    return fragmentIds.equals(group.fragmentIds)
        && Objects.equals(outputClusteringId, group.outputClusteringId)
        && outputMetadata.equals(group.outputMetadata);
  }

  @Override
  public int hashCode() {
    return Objects.hash(fragmentIds, outputClusteringId, outputMetadata);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("fragmentIds", fragmentIds)
        .add("outputClusteringId", outputClusteringId)
        .add("outputMetadataEntries", outputMetadata.size())
        .toString();
  }
}

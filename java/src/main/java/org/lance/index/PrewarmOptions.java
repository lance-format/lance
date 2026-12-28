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

import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

/** Options for {@link org.lance.Dataset#prewarmIndex(String, PrewarmOptions)}. */
public class PrewarmOptions {
  private final boolean withPosition;
  private final Optional<List<UUID>> indexSegments;

  private PrewarmOptions(boolean withPosition, Optional<List<UUID>> indexSegments) {
    this.withPosition = withPosition;
    this.indexSegments = indexSegments;
  }

  /** Returns whether positions are loaded along with posting lists. */
  public boolean isWithPosition() {
    return withPosition;
  }

  /**
   * Returns the physical index segments to prewarm. An empty {@code Optional} means every segment.
   * An empty list means no segment.
   */
  public Optional<List<UUID>> getIndexSegments() {
    return indexSegments;
  }

  public static Builder builder() {
    return new Builder();
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("withPosition", withPosition)
        .add("indexSegments", indexSegments.orElse(null))
        .toString();
  }

  /** Builder for {@link PrewarmOptions}. */
  public static class Builder {
    private boolean withPosition = false;
    private Optional<List<UUID>> indexSegments = Optional.empty();

    private Builder() {}

    /**
     * Load positions into the cache as well, so phrase queries do not need a separate lazy
     * positions read. This is only supported for inverted indices. Prewarming any other index with
     * this set throws {@link IllegalArgumentException}.
     *
     * @param withPosition whether to prewarm positions
     * @return this builder
     */
    public Builder withPosition(boolean withPosition) {
      this.withPosition = withPosition;
      return this;
    }

    /**
     * Prewarm only these physical index segments of the named logical index. Segment UUIDs come
     * from {@link Index#uuid()}. An empty list checks that the index exists and prewarms nothing.
     * Without this option every segment is prewarmed.
     *
     * @param indexSegments the segment UUIDs to prewarm
     * @return this builder
     */
    public Builder indexSegments(List<UUID> indexSegments) {
      Preconditions.checkArgument(indexSegments != null, "indexSegments cannot be null");
      Preconditions.checkArgument(
          indexSegments.stream().allMatch(segment -> segment != null),
          "indexSegments cannot contain null");
      this.indexSegments =
          Optional.of(Collections.unmodifiableList(new ArrayList<>(indexSegments)));
      return this;
    }

    public PrewarmOptions build() {
      return new PrewarmOptions(withPosition, indexSegments);
    }
  }
}

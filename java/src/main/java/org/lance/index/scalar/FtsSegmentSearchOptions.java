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

import java.util.Objects;
import java.util.Optional;

/** Options for searching the committed segments of one named full-text index. */
public final class FtsSegmentSearchOptions {
  private final int limit;
  private final Bm25Scorer globalScorer;

  private FtsSegmentSearchOptions(Builder builder) {
    this.limit = builder.limit;
    this.globalScorer = builder.globalScorer;
  }

  /** Sets the positive local candidate limit. Scores use local index statistics by default. */
  public static Builder builder(int limit) {
    return new Builder(limit);
  }

  public int getLimit() {
    return limit;
  }

  public Optional<Bm25Scorer> getGlobalScorer() {
    return Optional.ofNullable(globalScorer);
  }

  /** Builder for a bounded search. */
  public static final class Builder {
    private final int limit;
    private Bm25Scorer globalScorer;

    private Builder(int limit) {
      if (limit <= 0) {
        throw new IllegalArgumentException("limit must be positive");
      }
      this.limit = limit;
    }

    /** Apply the supplied corpus statistics before selecting the local top candidates. */
    public Builder globalScorer(Bm25Scorer globalScorer) {
      this.globalScorer = Objects.requireNonNull(globalScorer, "globalScorer");
      return this;
    }

    public FtsSegmentSearchOptions build() {
      return new FtsSegmentSearchOptions(this);
    }
  }
}

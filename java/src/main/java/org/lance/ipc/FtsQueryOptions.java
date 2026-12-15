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

import java.util.Optional;

/**
 * Optional selection of the logical index used by a dataset full-text query.
 *
 * <p>A selected index must be an FTS index for the query's single input field and compatible
 * document granularity. Missing or incompatible names fail rather than selecting another index.
 * Empty index coverage remains valid: its analyzer is also used for unindexed rows. Without a name,
 * existing implicit selection is preserved. These options do not apply to MemWAL queries.
 *
 * <pre>{@code
 * FtsQueryOptions options = FtsQueryOptions.builder().indexName("text_raw").build();
 * ScanOptions scan = new ScanOptions.Builder().fullTextQuery(query, options).build();
 * }</pre>
 */
public final class FtsQueryOptions {
  private final Optional<String> indexName;

  private FtsQueryOptions(Builder builder) {
    this.indexName = builder.indexName;
  }

  /** Returns a builder with implicit index selection. */
  public static Builder builder() {
    return new Builder();
  }

  /** Returns the selected logical index name, or empty for implicit selection. */
  public Optional<String> getIndexName() {
    return indexName;
  }

  /** Builder for dataset FTS selection options. */
  public static final class Builder {
    private Optional<String> indexName = Optional.empty();

    private Builder() {}

    /**
     * Selects one logical FTS index. A null value restores implicit selection; an empty name is
     * rejected by the query engine.
     *
     * @param indexName logical index name, or null to clear the selection
     * @return this builder
     */
    public Builder indexName(String indexName) {
      this.indexName = Optional.ofNullable(indexName);
      return this;
    }

    /** Returns immutable selection options. */
    public FtsQueryOptions build() {
      return new FtsQueryOptions(this);
    }
  }
}

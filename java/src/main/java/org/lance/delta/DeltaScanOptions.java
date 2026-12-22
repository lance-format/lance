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
package org.lance.delta;

import java.util.List;
import java.util.Optional;

/**
 * Options for a single {@link DatasetDelta#getInsertedRows(DeltaScanOptions)}, {@link
 * DatasetDelta#getUpdatedRows(DeltaScanOptions)}, or {@link
 * DatasetDelta#getUpsertedRows(DeltaScanOptions)} call. By default the reader includes all user
 * columns from the end snapshot.
 *
 * <pre>{@code
 * DeltaScanOptions options = DeltaScanOptions.builder().columns(List.of("id")).build();
 * }</pre>
 */
public final class DeltaScanOptions {
  private final Optional<List<String>> columns;

  private DeltaScanOptions(Builder builder) {
    this.columns = builder.columns;
  }

  /** Creates a builder that reads all user columns by default. */
  public static Builder builder() {
    return new Builder();
  }

  /** Returns the requested user columns, or an empty optional for all user columns. */
  public Optional<List<String>> getColumns() {
    return columns;
  }

  /** Builder for {@link DeltaScanOptions}. */
  public static final class Builder {
    private Optional<List<String>> columns = Optional.empty();

    private Builder() {}

    /**
     * Selects user columns in the requested order. An empty list returns only the row ID and the
     * two row version columns.
     */
    public Builder columns(List<String> columns) {
      this.columns = Optional.of(List.copyOf(columns));
      return this;
    }

    /** Builds immutable options that can be reused across scans. */
    public DeltaScanOptions build() {
      return new DeltaScanOptions(this);
    }
  }
}

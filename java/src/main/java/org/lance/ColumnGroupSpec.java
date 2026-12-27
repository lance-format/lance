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
package org.lance;

import org.apache.arrow.util.Preconditions;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Specification for one business column group in a multi-group add-columns call.
 *
 * <p>Every new column added by {@link
 * Dataset#addColumnsWithGroupSpecs(org.lance.schema.SqlExpressions, List, Optional)} or {@link
 * Dataset#addColumnsWithGroupSpecs(org.apache.arrow.c.ArrowArrayStream, List, Optional)} must be
 * listed in exactly one spec's {@code columns}. For the single-group convenience overloads, an
 * empty {@code columns} list is accepted and means every new column produced by the call.
 */
public final class ColumnGroupSpec {
  private final String name;
  private final String version;
  private final List<String> columns;
  private final ColumnGroupWriteMode mode;
  private final Optional<Integer> baseId;

  private ColumnGroupSpec(Builder builder) {
    this.name = builder.name;
    this.version = builder.version;
    this.columns = List.copyOf(builder.columns);
    this.mode = builder.mode;
    this.baseId = Optional.ofNullable(builder.baseId);
  }

  public String getName() {
    return name;
  }

  public String getVersion() {
    return version;
  }

  public List<String> getColumns() {
    return columns;
  }

  public ColumnGroupWriteMode getMode() {
    return mode;
  }

  /**
   * Registered base holding the group's data and co-located indices, as unsigned int bits; empty
   * keeps the group on primary storage.
   */
  public Optional<Integer> getBaseId() {
    return baseId;
  }

  public static Builder builder(String name, String version, List<String> columns) {
    return new Builder(name, version, columns);
  }

  /** Builder for {@link ColumnGroupSpec}. */
  public static final class Builder {
    private final String name;
    private final String version;
    private final List<String> columns;
    private ColumnGroupWriteMode mode = ColumnGroupWriteMode.ENSURE;
    private Integer baseId;

    private Builder(String name, String version, List<String> columns) {
      this.name = Preconditions.checkNotNull(name, "name must not be null");
      this.version = Preconditions.checkNotNull(version, "version must not be null");
      this.columns = List.copyOf(Preconditions.checkNotNull(columns, "columns must not be null"));
    }

    public Builder mode(ColumnGroupWriteMode mode) {
      this.mode = Preconditions.checkNotNull(mode, "mode must not be null");
      return this;
    }

    /**
     * Store this group's data on a registered base.
     *
     * @param baseId base ID as unsigned int bits (pass {@link BasePath#getId()} unchanged)
     */
    public Builder baseId(int baseId) {
      this.baseId = baseId;
      return this;
    }

    public ColumnGroupSpec build() {
      return new ColumnGroupSpec(this);
    }
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof ColumnGroupSpec)) {
      return false;
    }
    ColumnGroupSpec that = (ColumnGroupSpec) other;
    return Objects.equals(name, that.name)
        && Objects.equals(version, that.version)
        && Objects.equals(columns, that.columns)
        && mode == that.mode
        && Objects.equals(baseId, that.baseId);
  }

  @Override
  public int hashCode() {
    return Objects.hash(name, version, columns, mode, baseId);
  }

  @Override
  public String toString() {
    return "ColumnGroupSpec{"
        + "name='"
        + name
        + '\''
        + ", version='"
        + version
        + '\''
        + ", columns="
        + columns
        + ", mode="
        + mode
        + ", baseId="
        + baseId
        + '}';
  }
}
